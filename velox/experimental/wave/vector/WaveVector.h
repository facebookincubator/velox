/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include "velox/experimental/wave/common/Buffer.h"
#include "velox/experimental/wave/common/GpuArena.h"
#include "velox/experimental/wave/vector/Operand.h"
#include "velox/vector/BaseVector.h"

namespace facebook::velox::wave {

class Loader {
 public:
  virtual ~Loader() = default;

  virtual void load(WaveBufferPtr indexBuffer, int32_t begin, int32_t end) = 0;

  /// Notifies 'this' that a load should load, in ddition to the requested rows,
  /// all rows above the last position given in the load indices.
  void loadTailOnLoad() {
    loadTail_ = true;
  }

 protected:
  bool loadTail_{false};
};

int32_t waveTypeKindSize(WaveTypeKind kind);

/// Represents a vector of device side intermediate results. Vector is
/// a host side only structure, the WaveBufferPtrs own the device
/// memory. Unlike Velox vectors, these are statically owned by Wave
/// operators and represent their last computed output. Buffers may be
/// shared between these, as with Velox vectors. the values in buffers
/// become well defined on return of the kernel that computes these.
class WaveVector {
 public:
  static std::unique_ptr<WaveVector> create(
      const TypePtr& type,
      GpuArena& arena) {
    return std::make_unique<WaveVector>(type, arena);
  }

  // Constructs a vector. Resize can be used to create buffers for a given size.
  WaveVector(const TypePtr& type, GpuArena& arena, bool notNull = false)
      : type_(type),
        kind_(type_->kind()),
        encoding_(encodingOf(kind_)),
        arena_(&arena),
        notNull_(notNull) {}

  WaveVector(
      const TypePtr& type,
      GpuArena& arena,
      std::vector<std::unique_ptr<WaveVector>> children,
      bool notNull = false);

  const TypePtr& type() const {
    return type_;
  }

  vector_size_t size() const {
    return size_;
  }

  /// Sets the size to 'size'. Allocates the backing memory from
  /// 'arena_'. If 'backing' is non-nullptr, uses '*backing' for
  /// backing store, starting at offset *backingOffset'. Returns the
  /// offset of the first unused byte in '*backingOffset'. Leaves
  /// contents uninitialized in all cases.
  void resize(
      vector_size_t size,
      bool nullable = true,
      WaveBufferPtr* backing = nullptr,
      int64_t* backingOffset = nullptr);

  /// Returns the needed alignment for backing memory.
  static int32_t alignment(const TypePtr& type);

  /// Returns the size in bytes for 'size' elements of 'type', including nulls
  /// if 'nullable' is true. Does not include string buffers.
  static int64_t backingSize(const TypePtr& type, int32_t size, bool nullable);

  bool mayHaveNulls() const {
    return nulls_ != nullptr;
  }

  // Frees all allocated buffers. resize() can be used to populate the buffers
  // with a selected size.
  void clear();

  /// Starts computation for a kLazy state vector.
  void load();

  WaveVector& childAt(int32_t index) {
    return *children_[index];
  }

  int32_t numChildren() const {
    return static_cast<int32_t>(children_.size());
  }

  /// Sets the elements of an array, the keys and values of a map or the
  /// fields of a struct.
  void setChildren(std::vector<std::unique_ptr<WaveVector>> children) {
    children_ = std::move(children);
  }

  /// Start of the elements of each row of an array or map in its children.
  int32_t* offsets() {
    return values_->as<int32_t>();
  }

  /// Number of elements of each row of an array or map.
  int32_t* sizes() {
    return values_->as<int32_t>() + bits::roundUp(size_, kBlockSize);
  }

  template <typename T>
  T* values() {
    return values_->as<T>();
  }

  uint8_t* nulls() {
    return nulls_;
  }

  /// Keeps 'buffer' alive with 'this'. Used for the bytes of non-inline
  /// strings copied from host.
  void addStringBuffer(WaveBufferPtr buffer) {
    stringBuffers_.push_back(std::move(buffer));
  }

  /// Allocates the per row child overrides of an ARRAY or MAP vector that is
  /// written by expressions. See Operand::childOverride.
  void ensureOverrides();

  /// Makes the field vectors of a ROW vector that is written by expressions,
  /// with the size of 'this'. Fields that are arrays or maps get child
  /// overrides, fields that are structs get their fields.
  void ensureFields();

  /// Prepares the allocators of a variable length result for a launch. If
  /// 'isRetry' is false, resets the allocation and outcome and makes sure
  /// each level has an installment for at least 'unitsPerRow' units per row.
  /// If 'isRetry' is true, keeps the state of the previous launch. Level 0
  /// allocates the bytes or elements of the rows, level 1 those of the
  /// elements of the rows and so on, 'numLevels' levels. A result that only
  /// references its inputs below the top level has one level, e.g. concat of
  /// arrays of arrays. A function that gives up but allocates nothing has one
  /// level for the give up state.
  ///
  /// 'body' has the call sites that allocate in the lambda bodies of the
  /// function computing the vector. Each gets its own levels after the
  /// levels of the result, see VarlenAllocator::body.
  struct BodySite {
    const Type* type;
    int32_t levels;
    int64_t unitsPerRow;

    bool operator==(const BodySite& other) const {
      return type == other.type && levels == other.levels &&
          unitsPerRow == other.unitsPerRow;
    }
  };

  void prepareVarlen(
      int64_t unitsPerRow,
      bool isRetry,
      int32_t numLevels,
      const std::vector<BodySite>& body = {});

  /// Adds an installment of at least 'units' units to 'level' and makes it
  /// the level's allocation target. Called on host between launches.
  void addInstallment(int32_t level, int64_t units);

  /// Adds an installment to each level that rows did not fit in during the
  /// last launch, large enough for these rows. Returns true if any.
  bool growVarlen();

  /// True if rows gave up or did not fit at any level in the last launch.
  bool varlenNeedsRetry() const;

  /// Installments added to variable length results in the process. For
  /// tests.
  static int64_t numVarlenInstallments();

  /// Clears the outcome counters of the allocators before a retry.
  void clearVarlenOutcome();

  /// Adds the units allocated in the current installments since the last
  /// call to numVarlenUnitsAllocated(). Attempts that did not fit and space
  /// left unused because another level did not fit are not counted. Called
  /// on host between launches.
  void countVarlenUnits();

  /// Units allocated by all variable length results in the process. For
  /// tests.
  static int64_t numVarlenUnitsAllocated();

  /// The allocator of 'level' of a variable length result, nullptr if none.
  /// Level 0 has the row states and is the one in Operand::varlen.
  VarlenAllocator* varlen(int32_t level = 0) const;

  /// Returns a Velox vector giving a view on device side data. The device
  /// buffers stay live while referenced by Velox. If there is a selection,
  /// numBlocks is the number of kBlockSize blocks the vector was allocated for,
  /// BlockStatus gives the row counts per block and Operand gives the
  /// dictionary indices representing the selection.
  VectorPtr toVelox(
      memory::MemoryPool* pool,
      int32_t numBlocks = -1,
      const BlockStatus* status = nullptr,
      const Operand* operand = nullptr);

  /// Sets 'operand' to point to the buffers of 'this'.
  void toOperand(Operand* operand) const;

  std::string toString() const;

 private:
  static VectorEncoding::Simple encodingOf(TypeKind kind);

  // Returns a Velox vector of the first 'size' rows. If 'selected' is given,
  // only the rows set in it are read. The others may never have been
  // written.
  VectorPtr toVeloxBase(
      memory::MemoryPool* pool,
      int32_t size,
      const std::vector<bool>* selected = nullptr);

  // Returns a Velox vector of the first 'size' rows copied from device by
  // reading the Operand of 'this'. Handles child overrides and string
  // results in several buffers.
  VectorPtr copyToVelox(
      memory::MemoryPool* pool,
      int32_t size,
      const std::vector<bool>* selected);

  // Returns a view on the null flags of the first 'size' rows as a bitmap.
  // The flags are converted to bits in place.
  BufferPtr veloxNulls(int32_t size);

  // Returns a Velox vector of strings with the bytes copied from device.
  VectorPtr stringsToVelox(
      memory::MemoryPool* pool,
      int32_t size,
      const std::vector<bool>* selected);

  // Type of the content.
  TypePtr type_;
  TypeKind kind_;

  // Encoding. FLAT, CONSTANT, DICTIONARY, ROW, ARRAY, MAP are possible
  // values.
  VectorEncoding::Simple encoding_{VectorEncoding::Simple::FLAT};

  // The arena for allocating buffers.
  GpuArena* arena_;

  std::unique_ptr<Loader> loader_;

  vector_size_t size_{0};

  // Values array, cast to pod type or StringView. For an array or map, the
  // offsets followed by the sizes, each rounded up to kBlockSize entries. If
  // there are nulls, the null flags are in this buffer after the values,
  // starting at 'null_'
  WaveBufferPtr values_;

  // Nulls, points to the tail of 'values'. nullptr if no nulls.
  uint8_t* nulls_{nullptr};

  // If dictionary or if wrapped in a selection, vector of indices into
  // 'values'.
  WaveBufferPtr indices_;

  // Lengths and offsets for array/map elements.
  WaveBufferPtr lengths_;
  WaveBufferPtr offsets_;

  // Members of a array/map/struct vector.
  std::vector<std::unique_ptr<WaveVector>> children_;

  // Buffers referenced by non-inline strings in 'values_'.
  std::vector<WaveBufferPtr> stringBuffers_;

  // Operands of 'children_', pointed to by Operand::children.
  mutable WaveBufferPtr childOperands_;

  // Per row Operand* for Operand::childOverride. nullptr if not written by
  // expressions.
  WaveBufferPtr overrides_;

  // Allocation state of one level of a variable length result.
  struct VarlenLevel {
    // The type whose bytes or elements the level allocates.
    const Type* type{nullptr};

    // VarlenAllocator, for level 0 followed by row states, give up rows and
    // their work.
    WaveBufferPtr allocator;

    // Buffers of the installments, including the element Operands of arrays
    // and maps.
    std::vector<WaveBufferPtr> installments;

    // Index in 'installments' of the first buffer of the current
    // installment.
    int32_t currentInstallment{0};

    // Units used per row in the last batch, for sizing the first installment
    // of the next batch.
    double lastUnitsPerRow{0};

    // Units of the current installment already added by countVarlenUnits().
    int64_t unitsCounted{0};

    // True for a level of a call site in a lambda body. A row that does not
    // fit is computed again from its start, so it needs all of its units in
    // the next installment, not only the ones that did not fit.
    bool isBody{false};

    // Expected units per row of a body level.
    int64_t unitsPerRow{0};
  };

  // Makes 'numLevels' levels and the levels of 'body' for the current size.
  void setupVarlenLevels(int32_t numLevels, const std::vector<BodySite>& body);

  // Sets up 'op' as 'units' rows of 'type' in new buffers added to
  // 'buffers'. Rows of arrays and maps reference their elements through
  // Operand::childOverride, rows of structs have their fields.
  void allocateElements(
      const Type& type,
      int64_t units,
      Operand& op,
      std::vector<WaveBufferPtr>& buffers);

  std::vector<VarlenLevel> varlenLevels_;

  // The 'body' of the last setupVarlenLevels().
  std::vector<BodySite> varlenBody_;

  // Number of rows covered by the row states of level 0.
  int32_t varlenRows_{0};

  bool notNull_{false};
};

using WaveVectorPtr = std::unique_ptr<WaveVector>;

struct WaveReleaser {
  WaveReleaser(WaveBufferPtr buffer) : buffer(std::move(buffer)) {}

  void addRef() const {}

  void release() const {
    buffer.reset();
  }

  // BufferView inlines the releaser as const, hence this must have const
  // methods but must mutate the controlled object.
  mutable WaveBufferPtr buffer;
};

// A BufferView for velox::BaseVector for a view on unified memory.
class VeloxWaveBufferView : public BufferView<WaveReleaser> {
 public:
  /// Takes an additional reference to buffer. 'offset' and 'size'
  /// allow sharing one allocation for many views. This is done when many
  /// vectors have to be moved as a unit between device and host.
  static BufferPtr
  create(WaveBufferPtr buffer, int64_t offset = 0, int32_t size = -1) {
    return BufferView<WaveReleaser>::create(
        buffer->as<uint8_t>() + offset,
        size == -1 ? buffer->capacity() - offset : size,
        WaveReleaser(buffer));
  }
};

} // namespace facebook::velox::wave
