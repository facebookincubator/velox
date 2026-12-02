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

#include <folly/Range.h>
#include "velox/common/base/Semaphore.h"
#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/file/Region.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/dwio/common/TypeWithId.h"
#include "velox/experimental/wave/dwio/decode/DecodeStep.h"
#include "velox/experimental/wave/exec/OperandSet.h"
#include "velox/experimental/wave/vector/WaveVector.h"

namespace facebook::velox::wave {

class ReadStream;
class WaveStream;

/// Use generic bit set to track depemdemce pon staging.
using StagingSet = OperandSet;

// Describes how a column is staged on GPU, for example, copy from host RAM,
// direct read, already on device etc.
struct Staging {
  Staging(const void* hostData, int32_t size, const common::Region& region)
      : hostData(hostData),
        size(hostData ? size : region.length),
        fileOffset(region.offset) {}

  // Pointer to data in pageable host memory, if applicable.
  const void* hostData{nullptr};

  //  Size in bytes.
  size_t size;

  /// If 'hostData' is nullptr, this is the start offset for 'size'
  /// bytes in 'fileInfo_' of containing SplitStaging.
  int64_t fileOffset{0};

  /// True if 'hostData' is in pinned host memory. It is then copied to the
  /// device as is, without a copy to the pinned buffer of the SplitStaging.
  /// It must stay alive until the transfer arrives.
  bool pinned{false};
};

/// Returns the shared pool of pinned host memory for transfers to device.
GpuArena& getTransferArena();

struct FileInfo {
  ReadFile* file{nullptr};
  StringIdLease* fileId{nullptr};
  cache::AsyncDataCache* cache{nullptr};
};

/// Describes how columns to be read together are staged on device. This is
/// anything from a set of host to device copies, GPU direct IO, or no-op if
/// data already on device.
class SplitStaging {
 public:
  /// id indicating no dependence on other staging.
  static constexpr int32_t kNoStaging = ~0;

  SplitStaging(FileInfo& fileInfo, int32_t id) : id_(id), fileInfo_(fileInfo) {}

  /// Adds a transfer described by 'staging'. Returns an id of the
  /// device side buffer. The id will be mapped to an actual buffer
  /// when the transfers are queud. At this time, pointers that
  /// are registered to the id are patched to the actual device side
  /// address.
  BufferId add(Staging& staging);

  /// Registers '*ptr' to be patched to the device side address of the transfer
  /// identified by 'id'. The *ptr is an offset into the buffer identified by
  /// id, so that the actual start of the area is added to the offset at *ptr.
  /// If 'clear' is true, *ptr is set to nullptr first. This may not be called
  /// after transfer().
  template <typename T>
  void registerPointer(BufferId id, T pointer, bool clear) {
    registerPointerInternal(
        id,
        reinterpret_cast<void**>(reinterpret_cast<uint64_t>(pointer)),
        clear);
  }

  int64_t bytesToDevice() const {
    return fill_ + pinnedFill_;
  }
  // Starts the transfers registered with add( on 'stream'). Does
  // nothing after first call or if no pointers are registered. If
  // 'recordEvent' is true, records an event that is completed after
  // the transfer arrives. Use event() to access the event. If
  // 'asyncTail' is non-nullptr, it is called after the data transfer
  // is enqueued. The call is on an executor and transfer() returns as
  // soon as the work is enqueud. If asyncTail is not given,
  // transfer() returns after the transfer is enqueued on
  // 'stream'. event() is not set until the transfer is enqueued.
  void transfer(
      WaveStream& waveStream,
      Stream& stream,
      bool recordEvent = false,
      std::function<void(WaveStream&, Stream&)> asyncTail = nullptr);

  Event* event() const {
    return event_.get();
  }

  int32_t id() const {
    return id_;
  }

  void addDependency(int32_t id) {
    dependsOn_.add(id);
  }

  const StagingSet& dependsOn() {
    return dependsOn_;
  }

 private:
  void registerPointerInternal(BufferId id, void** ptr, bool clear);

  void copyColumns(int32_t begin, int32_t end, char* destination, bool release);

  // Queues the copies of the pinned buffer of 'this' and of the pinned
  // stagings to the device on 'stream' and resets 'this' for the next
  // transfer.
  void copyToDevice(Stream& stream, bool recordEvent);

  // Sets the device offsets of the pinned stagings after the others, in host
  // address order.
  void layOutPinned();

  const int32_t id_;

  // Pinned host memory for transfer to device. May be nullptr if using unified
  // memory.
  WaveBufferPtr hostBuffer_;

  // Device accessible memory (device or unified) with the data to read.
  WaveBufferPtr deviceBuffer_;

  std::vector<Staging> staging_;
  // Offsets into device buffer for each id returned by add().
  std::vector<int64_t> offsets_;

  // List of pointers to patch to places inside deviceBuffer once this is
  // allocated.
  std::vector<std::pair<int32_t, void**>> patch_;

  // Device side space reserved so far for the stagings that are not pinned.
  int64_t fill_{0};

  // Device side space reserved so far for the pinned stagings. Their device
  // offsets are after 'fill_'.
  int64_t pinnedFill_{0};

  // Optional event recorded after end of transfer. Use to sync dependent
  // kernels on other streams.
  std::unique_ptr<Event> event_;

  // Synchronizes arrival of multithreaded memcpy
  Semaphore sem_{0};

  FileInfo& fileInfo_;

  // Set of other SplitStaging ids of which 'this' is a
  // duplicate. These need to be complete efore dependents of 'this'
  // can run. A staging can both have transfers and dependencies.
  StagingSet dependsOn_;
};

using RowSet = folly::Range<const int32_t*>;
class ColumnReader;

/// Information that allows a column to be read in parallel independent thread
/// blocks. This represents an array of starting points inside the encoded
/// column.
struct ColumnGridInfo {
  /// Number of independently schedulable blocks.
  int32_t numBlocks;

  ///
  BlockStatus* status{nullptr};

  /// Device readable nulls as a flat bitmap. 1 is non-null. nullptr means
  /// non-null.
  char* nulls{nullptr};

  /// Device side array of non-null counts. Decoding for values for the ith
  /// block starts at index 'nonNullCount[i - 1]' in encoded values. nullptr if
  /// non nulls.
  int32_t* numNonNull{nullptr};
};

// Specifies an action on a column. A column is not indivisible. It
// has parts and another column's decode may depend on one part of
// another column but not another., e.g. a child of a nullable struct
// needs the nulls of the struct but no other parts to decode.
enum class ColumnAction { kNulls = 1, kLengths = 2, kFilter = 4, kValues = 8 };

/// A generic description of a decode step. The actual steps are
/// provided by FormatData specializations but this captures
/// dependences, e.g. filters before non-filters, nulls and lengths
/// of repeated containers before decoding the values. A dependency
/// can be device side only or may need host decision. Items that
/// depend device side can be made into consecutive decode ops in
/// one kernel launch or can be in consecutively queued
/// kernels. dependences which need host require the prerequisite
/// kernel to ship data to host, which will sync on the stream and
/// only then may schedule the dependents in another kernel.
struct ColumnOp {
  static constexpr int32_t kNoPrerequisite = -1;
  static constexpr int32_t kNoOperand = -1;

  // Is the op completed after this? If so, any dependent action can be
  // queued as soon as this is set.
  bool isFinal{false};
  // True if needs a result on the host before proceeding.
  bool needsResult{false};
  OperandId producesOperand{kNoOperand};
  // Index of another op in column ops array in ReadStream.
  int32_t prerequisite{kNoPrerequisite};
  ColumnAction action;
  // Non-owning view on rows to read.
  RowSet rows;
  ColumnReader* reader{nullptr};
  // Vector completed by arrival of this. nullptr if no vector.
  WaveVector* waveVector{nullptr};

  // Host side result size. 0 for unconditional decoding. Can be buffer size for
  // passing rows, length/offset array etc.
  int32_t resultSize{0};

  // Device side non-vector result, like set of passing rows, array of
  // lengths/starts etc.
  int32_t* deviceResult{nullptr};

  // Id of 'deviceResult' from resultStaging. A subsequent op must refer to the
  // result of the previous one before the former is allocated.
  BufferId deviceResultId{kNoBufferId};

  // Id of extra filter passing row count. Needed for aligning values from
  // non-last filtered columns to final.
  int32_t* extraRowCount{nullptr};

  BufferId extraRowCountId{kNoBufferId};

  int32_t* hostResult{nullptr};

  // Arrays and maps: the number of elements of the rows of each TB, written
  // by device and read by host after a sync.
  int32_t* totals{nullptr};
};

/// Read of the rows of a column below an array or map. The rows are the
/// elements of the enclosing array or map, from 0 to 'numRows'.
struct NestedOp {
  ColumnReader* reader{nullptr};
  int32_t numRows{0};
  // Device side row of each element in the stream of the enclosing array's
  // elements.
  const int32_t* elementRows{nullptr};
  // Values and nulls of the elements. For a struct, the nulls.
  WaveVector* vector{nullptr};
  // Arrays and maps: see ColumnOp::totals.
  int32_t* totals{nullptr};
};

/// Role of a FormatData in the reader tree.
enum class ColumnRole {
  /// Values of a scalar column.
  kValues,
  /// Nulls of a struct, or what acts as the nulls of a struct, e.g. the
  /// in-map flags of a key of a Nimble flat map.
  kStructNulls,
  /// Lengths of an array or map.
  kLengths,
};

/// Host buffers of a column that are copied to the device once per split.
/// The first stage() adds them to a SplitStaging. Later stage() calls add a
/// dependency on that staging. The device addresses are known after the first
/// staging is transferred.
class StagedBuffers {
 public:
  /// Adds a buffer and returns its index.
  int32_t add(const Staging& staging) {
    buffers_.push_back({staging});
    return static_cast<int32_t>(buffers_.size() - 1);
  }

  bool empty() const {
    return buffers_.empty();
  }

  /// Removes the buffers. Keeps the capacity for the buffers of the next
  /// stripe.
  void clear() {
    buffers_.clear();
    staged_ = false;
    stagingId_ = SplitStaging::kNoStaging;
  }

  /// Adds the buffers to 'staging' on the first call. A later call with
  /// another staging adds a dependency on the staging of the first call.
  /// Several columns may share the buffers, e.g. the pinned buffer of a stripe.
  /// Returns true on the first call.
  bool stage(SplitStaging& staging);

  /// Sets 'pointer' to the device address of buffer 'index' plus 'offset'. If
  /// the buffers are added to 'staging' and not transferred yet, registers
  /// 'pointer' to be patched when 'staging' is transferred.
  template <typename T>
  void setPointer(
      int32_t index,
      T*& pointer,
      int64_t offset,
      SplitStaging& staging) const {
    const auto& buffer = buffers_[index];
    if (buffer.device == nullptr) {
      VELOX_CHECK_EQ(stagingId_, staging.id());
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      pointer = reinterpret_cast<T*>(offset);
      staging.registerPointer(buffer.id, &pointer, false);
    } else {
      VELOX_CHECK_NOT_NULL(buffer.device);
      pointer = reinterpret_cast<T*>(buffer.device + offset);
    }
  }

  /// Device address of buffer 'index', nullptr before the first staging is
  /// transferred.
  char* deviceAddress(int32_t index) const {
    return buffers_[index].device;
  }

 private:
  struct Buffer {
    Staging staging;
    BufferId id{kNoBufferId};
    char* device{nullptr};
  };

  std::vector<Buffer> buffers_;
  bool staged_{false};
  // Id of the SplitStaging the buffers are added to.
  int32_t stagingId_{SplitStaging::kNoStaging};
};

/// Returns the index of the chunk of 'chunks' that contains 'row'. 'chunks'
/// are in row order.
int32_t chunkIndex(const std::vector<ChunkDesc>& chunks, int32_t row);

/// Device form of an IN or NOT IN filter on integers. See IntSet.h.
struct BigintSetLayout {
  /// kBigintBitmap, kBigintHash or their negations.
  WaveFilterKind kind{WaveFilterKind::kAlwaysTrue};
  /// Lowest value of a bitmap.
  int64_t min{0};
  /// The bitmap covers [min, min + range].
  uint64_t range{0};
  /// Size of the bitmap or hash table in 64 bit words.
  int64_t numWords{0};
};

/// Returns the layout of a [Negated]BigintValuesUsingBitmask or
/// [Negated]BigintValuesUsingHashTable filter, nullopt for other filters. A
/// bitmask filter, which Velox makes for a small range, gets a bitmap, a hash
/// table filter a hash table.
std::optional<BigintSetLayout> bigintSetLayout(const common::Filter& filter);

/// Returns the bounds of a [Negated]BytesRange filter as a string array or the
/// values of a [Negated]BytesValues filter as a string set, nullopt for other
/// filters. See StringFunctions.h.
std::optional<std::string> stringFilterData(const common::Filter& filter);

/// Returns the bitmap or hash table of 'filter' with 'layout' from
/// bigintSetLayout().
std::vector<int64_t> bigintSetWords(
    const common::Filter& filter,
    const BigintSetLayout& layout);

/// Operations on the encoded data of a column. This is specialized for each
/// file format. The format independent parts of making decode steps are here:
/// the TBs of an op, the nulls of enclosing structs, reading lengths and
/// struct nulls below the top level, and data made by prepare ops that lives
/// as long as 'this'.
///
/// A FormatData is bound to one stripe at a time. A StripeBinding keeps the
/// FormatDatas of the readers of a tree and binds them to the next stripe in
/// place, so that a FormatData lives as long as its binding, across stripes.
class FormatData {
 public:
  explicit FormatData(ColumnRole role = ColumnRole::kValues) : role_(role) {}

  virtual ~FormatData() = default;

  /// Sets the FormatDatas of the nulls of the nullable structs between the
  /// column and the enclosing array or map or the top level that have nulls
  /// in the stripe, outermost first. Called before the format specific data
  /// of a stripe is set.
  void setStripeLevels(std::vector<const FormatData*> levels);

  /// Drops the data of the stripe: references to the stripe's host memory and
  /// the device memory made for the stripe. Keeps capacity for the next
  /// stripe.
  virtual void clear();

  ColumnRole role() const {
    return role_;
  }

  virtual int32_t totalRows() const = 0;

  virtual bool hasNulls() const = 0;

  /// Number of rows of the encoded data of 'this'. Differs from totalRows() in
  /// a nullable struct, where the rows are the non-null rows of the struct,
  /// and below an array or map, where the rows are elements.
  virtual int32_t numEncodedRows() const {
    return totalRows();
  }

  /// Device address of the data made by the prepare ops of 'this' in
  /// griddize(). For struct nulls, this starts with the RankBitmap of non-null
  /// rows. nullptr before griddize() or if there are no prepare ops.
  const char* deviceAux() const {
    return deviceAux_;
  }

  /// Prepares a new batch of reads. The batch starts at 'startRow', which is a
  /// row number in terms of the column of 'this'. The row number for a nested
  /// column is in terms of the column, not in terms of top level rows.
  virtual void newBatch(int32_t startRow) {
    currentRow_ = startRow;
  }

  /// Schedules operations for preparing the encoded data to be
  /// consumed in 'numBlocks' parallel blocks of 'blockSize' rows. For
  /// example, for a column of 11M nullable varints, this with 1024
  /// blocksize and 2048 blocks, this would count 2M bits and write a
  /// prefix sum every 1K bits, so that we know the corresponding
  /// position in the varints for non-nulls. Then for the varints, we
  /// write the starting offset every 1K nulls, e.g, supposing 2 bytes
  /// per varint and 800 non-nulls for every 1K bits, we get 0, 1600,
  /// 3600, ... as starts for the varints. The FormatData stores the
  /// intermediates. This is a no-op for encodings that are random
  /// access capable, e.g. non-null bit packings. this is a also a
  /// no-op if there are less than 'blockSize' rows left.
  /// The bytes of device memory that griddize() takes with allocateAux() for
  /// the stripe of 'this'.
  virtual int32_t auxBytes() const {
    return 0;
  }

  virtual void griddize(
      ColumnOp& op,
      int32_t blockSize,
      int32_t numBlocks,
      ResultStaging& deviceStaging,
      ResultStaging& resultStaging,
      SplitStaging& staging,
      DecodePrograms& program,
      ReadStream& stream) = 0;

  /// Adds the TBs that read the rows of 'op'. If the column is a filter
  /// depending on another filter, the previous filter is given on the first
  /// call. Updates status of 'op'. Stages the encoded data with stage() and
  /// sets the format specific fields of each TB's step with setDecode(). For
  /// an array or map, the step reads the lengths into the offsets and sizes of
  /// op.waveVector and sets op.totals.
  virtual void startOp(
      ColumnOp& op,
      const ColumnOp* previousFilter,
      ResultStaging& deviceStaging,
      ResultStaging& resultStaging,
      SplitStaging& staging,
      DecodePrograms& program,
      ReadStream& stream);

  /// Adds the TBs that read the rows of 'op' below an array or map. Values go
  /// to op.vector. An array or map writes its element starts and sizes and
  /// sets op.totals. A struct writes its nulls. Sets the format specific
  /// fields of each TB's step with setNestedDecode().
  virtual void startNestedOp(
      NestedOp& op,
      ResultStaging& deviceStaging,
      SplitStaging& staging,
      DecodePrograms& program,
      ReadStream& stream);

 protected:
  // Adds the encoded data of 'this' to 'staging'. Called at the start of
  // startOp() and startNestedOp().
  virtual void stage(
      ResultStaging& /*deviceStaging*/,
      SplitStaging& /*staging*/) {}

  // Type of the values that the steps of startOp() produce.
  virtual WaveTypeKind stepKind() const = 0;

  // Sets the format specific fields of the step of TB 'blockIdx' of 'op'.
  virtual void setDecode(
      GpuDecode& step,
      ColumnOp& op,
      int32_t blockIdx,
      SplitStaging& staging) = 0;

  // Sets the format specific fields of a TB of startNestedOp(), i.e. where
  // the encoded data is. The other fields are set by startNestedOp().
  virtual void setNestedDecode(GpuDecode& /*step*/, SplitStaging& /*staging*/) {
    VELOX_NYI("Columns below arrays and maps are not supported");
  }

  // Sets the fields of 'column' for the nulls of the enclosing structs.
  void setLevels(ColumnAccess& column) const;

  // Makes 'step' a kNested step that reads the lengths or struct nulls of
  // 'this' from the aux data.
  void setNested(GpuDecode& step) const;

  // Takes 'bytes' of device memory for the data made by prepare ops from the
  // aux buffer of the stripe. See ReadStream::allocateAux().
  void allocateAux(ReadStream& stream, int32_t bytes);

  // Returns the first chunk and the number of chunks of 'chunks' that a TB
  // reading rows 'firstRow' to 'lastRow' needs. Without enclosing struct
  // nulls, these are the chunks of the rows. Otherwise the rows depend on the
  // nulls and all chunks are needed.
  std::pair<int32_t, int32_t> tbChunks(
      const std::vector<ChunkDesc>& chunks,
      int32_t firstRow,
      int32_t lastRow) const;

  std::unique_ptr<GpuDecode> makeStep(
      ColumnOp& op,
      const ColumnOp* previousFilter,
      ResultStaging& deviceStaging,
      SplitStaging& splitStaging,
      ReadStream& stream,
      WaveTypeKind columnKind,
      int32_t blockIdx);

  std::unique_ptr<GpuDecode> makeAlphabetStep(
      ColumnOp& op,
      ResultStaging& deviceStaging,
      SplitStaging& splitStaging,
      ReadStream& stream,
      WaveTypeKind columnKind,
      int32_t blockIdx,
      int32_t numRows);

  // Makes a step of a prepare op that runs in one TB. If 'withFilter' is
  // true, the step has the filter of the column, e.g. for testing the
  // alphabet of a dictionary.
  std::unique_ptr<GpuDecode> makePrepareStep(
      ColumnOp& op,
      bool withFilter,
      ResultStaging& deviceStaging,
      SplitStaging& splitStaging,
      ReadStream& stream);

  const ColumnRole role_;

  // The FormatDatas of the nulls of the enclosing nullable structs that have
  // nulls in the stripe, outermost first.
  std::vector<const FormatData*> levels_;

  // Offset in the aux data of the element starts and null flags of the rows
  // of an array or map. See nestedRows() in ColumnOps.cuh.
  int32_t lengthsAux_{0};

  // Device address of the aux data. Set by allocateAux().
  char* deviceAux_{nullptr};

  // A format with a flat nulls bitmap stages it separately from the values.
  // Staging id for nulls.
  int32_t nullsStagingId_{SplitStaging::kNoStaging};
  // Id for nulls buffer. The nulls buffer has no address at time of scheduling
  // if nulls decode is in the same kernel as decoding.
  BufferId nullsBufferId_{kNoBufferId};

  // First unaccessed row number relative to start of 'this'.
  int32_t currentRow_{0};

  ColumnGridInfo grid_;
  bool griddized_{false};
};

/// How the struct nulls of a reader apply to the readers below it in a stripe.
enum class LevelRule {
  /// The nulls apply if the FormatData of the struct has nulls and rows.
  kIfNulls,
  /// The nulls apply if the FormatData of the struct has rows, e.g. the in-map
  /// flags of a key of a Nimble flat map.
  kIfRows,
};

/// The nulls of a nullable struct between a column and the top level or the
/// enclosing array or map.
struct LevelSlot {
  /// Index of the FormatSlot of the struct.
  int32_t index;
  LevelRule rule;
};

/// The part of the FormatData of a reader that is the same for all stripes,
/// made when the reader tree is made. A format adds what it needs to make the
/// FormatData of a stripe, e.g. where the stream of the column is.
struct FormatSlot {
  virtual ~FormatSlot() = default;

  /// Position of the FormatData in a StripeBinding. The slots of a tree are
  /// numbered in the order the readers are made, parents before children.
  int32_t index{0};

  /// The nullable structs between the column and the enclosing array or map
  /// or the top level, outermost first. The ones whose nulls apply in a
  /// stripe are the levels of the FormatData of the stripe.
  std::vector<LevelSlot> levels;

  /// Index of the slot of the lengths of the innermost enclosing array or
  /// map, kNotNested at the top level.
  int32_t nestedLengths{kNotNested};

  static constexpr int32_t kNotNested = -1;
};

/// Makes the FormatDatas of a reader tree. When the tree is made, each reader
/// adds a FormatSlot with addSlot(). When a StripeBinding binds the tree to a
/// stripe, bindSlot() makes or rebinds the FormatData of each slot. A format
/// subclasses this for both.
class FormatParams {
 public:
  explicit FormatParams(
      memory::MemoryPool& pool,
      dwio::common::ColumnRuntimeStats& stats)
      : pool_(pool), stats_(stats) {}

  virtual ~FormatParams() = default;

  /// Adds the slot of the FormatData of the column given by 'type' to the
  /// slots of the tree being made. 'scanSpec' is given as extra context.
  /// Returns the index of the slot.
  int32_t addSlot(
      const std::shared_ptr<const dwio::common::TypeWithId>& type,
      const velox::common::ScanSpec& scanSpec,
      OperandId operand);

  /// Returns the slots made with addSlot() and clears them in 'this'.
  std::vector<std::unique_ptr<FormatSlot>> releaseSlots() {
    return std::move(slots_);
  }

  /// Makes 'data' the FormatData of 'slot' for the stripe of 'this'. 'data'
  /// is the FormatData of 'slot' for an earlier stripe, which may be bound to
  /// the new stripe in place, or nullptr. 'levels' are the FormatDatas of the
  /// enclosing structs whose nulls apply in the stripe. 'nestedLengths' is the
  /// FormatData of the lengths of the enclosing array or map, nullptr at the
  /// top level. The FormatDatas of the slots before 'slot' are bound to the
  /// stripe.
  virtual void bindSlot(
      const FormatSlot& slot,
      std::vector<const FormatData*> levels,
      const FormatData* nestedLengths,
      std::unique_ptr<FormatData>& data) = 0;

  memory::MemoryPool& pool() {
    return pool_;
  }

  dwio::common::ColumnRuntimeStats& runtimeStatistics() {
    return stats_;
  }

  /// Adds the nulls of the struct of slot 'index' for the columns made next.
  void pushLevel(int32_t index, LevelRule rule) {
    levels_.push_back({index, rule});
  }

  void popLevel() {
    levels_.pop_back();
  }

  /// Starts the columns below an array or map. Their rows are elements. The
  /// nulls of structs above the array or map do not apply. 'lengths' is the
  /// slot of the array or map.
  void pushNested(int32_t lengths);

  /// Ends the columns below the array or map of the latest pushNested().
  void popNested();

  /// True if the next column is below an array or map.
  bool isNested() const {
    return !nestedLengths_.empty();
  }

 protected:
  /// Makes the format specific slot of the column given by 'type' for
  /// addSlot(). addSlot() sets the fields of FormatSlot.
  virtual std::unique_ptr<FormatSlot> makeSlot(
      const std::shared_ptr<const dwio::common::TypeWithId>& type,
      const velox::common::ScanSpec& scanSpec,
      OperandId operand) = 0;

 private:
  memory::MemoryPool& pool_;
  dwio::common::ColumnRuntimeStats& stats_;
  std::vector<std::unique_ptr<FormatSlot>> slots_;
  std::vector<LevelSlot> levels_;
  // 'levels_' of the columns above each enclosing array or map.
  std::vector<std::vector<LevelSlot>> nestedLevels_;
  // The slot of the lengths of each enclosing array or map.
  std::vector<int32_t> nestedLengths_;
};

}; // namespace facebook::velox::wave
