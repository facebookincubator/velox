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

#include "velox/vector/arrow/Bridge.h"

#include <folly/Synchronized.h>
#include <charconv>
#include <cstring>
#include <limits>

#include "velox/buffer/Buffer.h"
#include "velox/common/EnumDefine.h"
#include "velox/common/base/BitUtil.h"
#include "velox/common/base/CheckedArithmetic.h"
#include "velox/common/base/Exceptions.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DictionaryVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/VectorTypeUtils.h"
#include "velox/vector/arrow/Abi.h"

namespace {

const auto& varTypeLayoutNames() {
  static const folly::F14FastMap<ArrowOptions::VarTypeLayout, std::string_view>
      kNames = {
          {ArrowOptions::VarTypeLayout::kDefault, "Default"},
          {ArrowOptions::VarTypeLayout::kStringView, "StringView"},
          {ArrowOptions::VarTypeLayout::kLarge, "Large"},
      };
  return kNames;
}

} // namespace

VELOX_DEFINE_EMBEDDED_ENUM_NAME(ArrowOptions, VarTypeLayout, varTypeLayoutNames)

namespace facebook::velox {

namespace {

using ArrowHugeintSerdes =
    std::unordered_map<std::string, std::shared_ptr<const ArrowHugeintSerde>>;

folly::Synchronized<ArrowHugeintSerdes>& arrowHugeintSerdes() {
  static folly::Synchronized<ArrowHugeintSerdes> serdes;
  return serdes;
}

std::shared_ptr<const ArrowHugeintSerde> getArrowHugeintSerde(
    const TypePtr& type) {
  if (!type->isHugeint() || type->isLongDecimal() ||
      type->equivalent(*HUGEINT())) {
    return nullptr;
  }
  auto serdes = arrowHugeintSerdes().rlock();
  for (const auto& entry : *serdes) {
    if (type->equivalent(*entry.second->type())) {
      return entry.second;
    }
  }
  VELOX_USER_FAIL("No Arrow mapping registered for {}", type->toString());
}

bool containsCustomHugeint(const Type& type) {
  if (type.isHugeint() && !type.isLongDecimal() &&
      !type.equivalent(*HUGEINT())) {
    return true;
  }
  for (size_t i = 0; i < type.size(); ++i) {
    if (containsCustomHugeint(*type.childAt(i))) {
      return true;
    }
  }
  return false;
}

// The supported conversions use one buffer for nulls (0), one for values (1),
// and one for offsets (2).
static constexpr size_t kMaxBuffers{3};

void clearNullableFlag(int64_t& flags) {
  flags = flags & (~ARROW_FLAG_NULLABLE);
}

// Structure that will hold the buffers needed by ArrowArray. This is opaquely
// carried by ArrowArray.private_data
class VeloxToArrowBridgeHolder {
 public:
  VeloxToArrowBridgeHolder() = default;

  // Call to this method may require a call to `getArrowBuffers()` in order to
  // re-acquire the underlying buffer
  void resizeBuffers(size_t bufferCount) {
    if (bufferCount <= numBuffers_) {
      return;
    }
    buffers_.resize(bufferCount);
    bufferPtrs_.resize(bufferCount);
    for (size_t i = numBuffers_; i < bufferCount; i++) {
      buffers_[i] = nullptr;
    }
    numBuffers_ = bufferCount;
  }

  // Acquires a buffer at index `idx`.
  void setBuffer(size_t idx, const BufferPtr& buffer) {
    bufferPtrs_[idx] = buffer;
    if (buffer) {
      buffers_[idx] = buffer->as<void>();
    }
  }

  template <typename T>
  T* getBufferAs(size_t idx) {
    return bufferPtrs_[idx]->asMutable<T>();
  }

  const void** getArrowBuffers() {
    return reinterpret_cast<const void**>(&(buffers_[0]));
  }

  // Allocates space for `numChildren` ArrowArray pointers.
  void resizeChildren(size_t numChildren) {
    childrenPtrs_.resize(numChildren);
    children_ = (numChildren > 0)
        ? std::make_unique<ArrowArray*[]>(sizeof(ArrowArray*) * numChildren)
        : nullptr;
  }

  // Allocates and properly acquires buffers for a child ArrowArray structure.
  ArrowArray* allocateChild(size_t i) {
    VELOX_CHECK_LT(i, childrenPtrs_.size());
    childrenPtrs_[i] = std::make_unique<ArrowArray>();
    children_[i] = childrenPtrs_[i].get();
    return children_[i];
  }

  // Returns the pointer to be used in the parent ArrowArray structure.
  ArrowArray** getChildrenArrays() {
    return children_.get();
  }

  ArrowArray* allocateDictionary() {
    dictionary_ = std::make_unique<ArrowArray>();
    return dictionary_.get();
  }

  // Holds a constant that only the array refers to: the export points at its
  // value without holding a buffer.
  void setVector(VectorPtr vector) {
    vector_ = std::move(vector);
  }

 private:
  // Holds the count of total buffers
  size_t numBuffers_ = kMaxBuffers;

  // Holds the pointers to the arrow buffers.
  std::vector<const void*> buffers_{numBuffers_, nullptr};

  // Holds ownership over the Buffers being referenced by the buffers vector
  // above.
  std::vector<BufferPtr> bufferPtrs_{numBuffers_};

  // Auxiliary buffers to hold ownership over ArrowArray children structures.
  std::vector<std::unique_ptr<ArrowArray>> childrenPtrs_;

  // Array that will hold pointers to the structures above - to be used by
  // ArrowArray.children
  std::unique_ptr<ArrowArray*[]> children_;

  std::unique_ptr<ArrowArray> dictionary_;

  VectorPtr vector_;
};

// Structure that will hold buffers needed by ArrowSchema. This is opaquely
// carried by ArrowSchema.private_data
struct VeloxToArrowSchemaBridgeHolder {
  // Unfortunately, we need two vectors here since ArrowSchema takes a
  // ArrowSchema** pointer for children (so we can't just cast the
  // vector<unique_ptr<>>), but we also need a member to control the
  // lifetime of the children objects. The following invariable should always
  // hold:
  //   childrenRaw[i] == childrenOwned[i].get()
  std::vector<ArrowSchema*> childrenRaw;
  std::vector<std::unique_ptr<ArrowSchema>> childrenOwned;

  // If the input type is a RowType, we keep the shared_ptr alive so we can set
  // ArrowSchema.name pointer to the internal string that contains the column
  // name.
  RowTypePtr rowType;

  std::unique_ptr<ArrowSchema> dictionary;

  // Buffer required to generate a decimal format or timestamp with timezone
  // format.
  std::string formatBuffer;

  // Buffer required to keep ArrowSchema.metadata alive.
  std::string metadataBuffer;

  void setChildAtIndex(
      size_t index,
      std::unique_ptr<ArrowSchema>&& child,
      ArrowSchema& schema) {
    if (index >= childrenOwned.size()) {
      childrenOwned.resize(index + 1);
    }
    if (index >= childrenRaw.size()) {
      childrenRaw.resize(index + 1);
    }
    childrenOwned[index] = std::move(child);
    schema.children = childrenRaw.data();
    schema.n_children = childrenOwned.size();
    schema.children[index] = childrenOwned[index].get();
  }
};

constexpr std::string_view kVeloxTimestampTypeMetadataKey{
    "velox.logical_timestamp"};
constexpr std::string_view kVeloxTimestampUtcMetadataValue{"utc"};

void appendInt32(std::string& metadata, int32_t value) {
  constexpr auto kInt32Size = sizeof(int32_t);
  const auto start = metadata.size();
  metadata.resize(start + kInt32Size);
  std::memcpy(metadata.data() + start, &value, kInt32Size);
}

const std::string& timestampUtcMetadataBlob() {
  static const std::string metadata = [] {
    std::string encoded;
    appendInt32(encoded, 1);
    appendInt32(
        encoded, static_cast<int32_t>(kVeloxTimestampTypeMetadataKey.size()));
    encoded.append(kVeloxTimestampTypeMetadataKey);
    appendInt32(
        encoded, static_cast<int32_t>(kVeloxTimestampUtcMetadataValue.size()));
    encoded.append(kVeloxTimestampUtcMetadataValue);
    return encoded;
  }();
  return metadata;
}

bool hasTimestampUtcMetadata(const char* metadata) {
  if (metadata == nullptr) {
    return false;
  }

  // Keep this decoding behavior in sync with arrow/c/bridge.cc::DecodeMetadata.
  auto readInt32 = [&](int32_t* out) -> bool {
    int32_t value;
    std::memcpy(&value, metadata, sizeof(int32_t));
    metadata += sizeof(int32_t);
    *out = value;
    return *out >= 0;
  };

  auto readStringView = [&](std::string_view* out) -> bool {
    int32_t length;
    if (!readInt32(&length)) {
      return false;
    }
    *out = std::string_view{metadata, static_cast<size_t>(length)};
    metadata += length;
    return true;
  };

  int32_t numPairs;
  if (!readInt32(&numPairs) || numPairs == 0) {
    return false;
  }

  for (int32_t i = 0; i < numPairs; ++i) {
    std::string_view key;
    if (!readStringView(&key)) {
      return false;
    }

    std::string_view value;
    if (!readStringView(&value)) {
      return false;
    }

    if (key == kVeloxTimestampTypeMetadataKey &&
        value == kVeloxTimestampUtcMetadataValue) {
      return true;
    }
  }

  return false;
}

TypePtr importTimestampTypeFromArrow(const ArrowSchema& arrowSchema) {
  if (hasTimestampUtcMetadata(arrowSchema.metadata)) {
    return TIMESTAMP_UTC();
  }
  return TIMESTAMP();
}

// Release function for ArrowArray. Arrow standard requires it to recurse down
// to children and dictionary arrays, and set release and private_data to null
// to signal it has been released.
static void releaseArrowArray(ArrowArray* arrowArray) {
  if (!arrowArray || !arrowArray->release) {
    return;
  }

  // Recurse down to release children arrays.
  for (int64_t i = 0; i < arrowArray->n_children; ++i) {
    ArrowArray* child = arrowArray->children[i];
    if (child != nullptr && child->release != nullptr) {
      child->release(child);
      VELOX_CHECK_NULL(child->release);
    }
  }

  // Release dictionary.
  ArrowArray* dict = arrowArray->dictionary;
  if (dict != nullptr && dict->release != nullptr) {
    dict->release(dict);
    VELOX_CHECK_NULL(dict->release);
  }

  // Destroy the current holder.
  auto* bridgeHolder =
      static_cast<VeloxToArrowBridgeHolder*>(arrowArray->private_data);
  delete bridgeHolder;

  // Finally, mark the array as released.
  arrowArray->release = nullptr;
  arrowArray->private_data = nullptr;
}

// Release function for ArrowSchema. Arrow standard requires it to recurse down
// to all children, and set release and private_data to null to signal it has
// been released.
static void releaseArrowSchema(ArrowSchema* arrowSchema) {
  if (!arrowSchema || !arrowSchema->release) {
    return;
  }

  // Recurse down to release children arrays.
  for (int64_t i = 0; i < arrowSchema->n_children; ++i) {
    ArrowSchema* child = arrowSchema->children[i];
    if (child != nullptr && child->release != nullptr) {
      child->release(child);
      VELOX_CHECK_NULL(child->release);
    }
  }

  // Release dictionary.
  ArrowSchema* dict = arrowSchema->dictionary;
  if (dict != nullptr && dict->release != nullptr) {
    dict->release(dict);
    VELOX_CHECK_NULL(dict->release);
  }

  // Destroy the current holder.
  auto* bridgeHolder =
      static_cast<VeloxToArrowSchemaBridgeHolder*>(arrowSchema->private_data);
  delete bridgeHolder;

  // Finally, mark the array as released.
  arrowSchema->release = nullptr;
  arrowSchema->private_data = nullptr;
}

const char* exportArrowFormatTimestampStr(
    const TypePtr& type,
    const ArrowOptions& options,
    std::string& formatBuffer) {
  switch (options.timestampUnit) {
    case TimestampUnit::kSecond:
      formatBuffer = "tss:";
      break;
    case TimestampUnit::kMilli:
      formatBuffer = "tsm:";
      break;
    case TimestampUnit::kMicro:
      formatBuffer = "tsu:";
      break;
    case TimestampUnit::kNano:
      formatBuffer = "tsn:";
      break;
    default:
      VELOX_UNREACHABLE();
  }

  // TimestampUtcType is timezone-agnostic, which never carries timezone
  // information. The TimestampType represents local time, so we include the
  // timezone information if it's provided in options.
  if (type->equivalent(*TIMESTAMP()) && options.timestampTimeZone.has_value()) {
    formatBuffer += options.timestampTimeZone.value();
  }

  return formatBuffer.c_str();
}

// Returns the Arrow C data interface format type for a given Velox type.
const char* exportArrowFormatStr(
    const TypePtr& type,
    const ArrowOptions& options,
    std::string& formatBuffer) {
  if (type->isDecimal()) {
    // Decimal types encode the precision and scale values.
    const auto& [precision, scale] = getDecimalPrecisionScale(*type);
    if (options.useDecimalTypeWidth) {
      // Add the (optional) bit-width suffix.
      const int bitWidth = type->isShortDecimal() ? 64 : 128;
      formatBuffer = fmt::format("d:{},{},{}", precision, scale, bitWidth);
    } else {
      // Assume default 128.
      formatBuffer = fmt::format("d:{},{}", precision, scale);
    }
    return formatBuffer.c_str();
  }

  if (auto serde = getArrowHugeintSerde(type)) {
    formatBuffer = serde->format();
    return formatBuffer.c_str();
  }

  switch (type->kind()) {
    // Scalar types.
    case TypeKind::BOOLEAN:
      return "b"; // boolean
    case TypeKind::TINYINT:
      return "c"; // int8
    case TypeKind::SMALLINT:
      return "s"; // int16
    case TypeKind::INTEGER:
      if (type->isDate()) {
        return "tdD";
      }
      if (type->isIntervalYearMonth()) {
        return "tiM";
      }
      return "i"; // int32
    case TypeKind::BIGINT:
      if (type->isTime()) {
        if (type->equivalent(*TIME())) {
          // TIME is stored as milliseconds since midnight in Velox.
          // Export as Arrow time32 with milliseconds unit.
          return "ttm";
        }
        VELOX_DCHECK(type->equivalent(*TIME_MICRO_UTC()));
        // TIME MICRO UTC is stored as microseconds since midnight in Velox.
        // Export as Arrow time64 with microseconds unit.
        return "ttu";
      }
      return "l"; // int64
    case TypeKind::REAL:
      return "f"; // float32
    case TypeKind::DOUBLE:
      return "g"; // float64
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY: {
      const bool asString =
          type->kind() == TypeKind::VARCHAR || options.exportVarbinaryAsString;
      switch (options.varTypeLayout) {
        case ArrowOptions::VarTypeLayout::kDefault:
          return asString ? "u" : "z";
        case ArrowOptions::VarTypeLayout::kStringView:
          return asString ? "vu" : "vz";
        case ArrowOptions::VarTypeLayout::kLarge:
          return asString ? "U" : "Z";
      }
      VELOX_UNREACHABLE();
    }
    case TypeKind::UNKNOWN:
      return "n"; // NullType
    case TypeKind::HUGEINT:
      VELOX_NYI(
          "Unable to map HUGEINT type '{}' to ArrowSchema.", type->kind());
    case TypeKind::TIMESTAMP:
      return exportArrowFormatTimestampStr(type, options, formatBuffer);
    // Complex/nested types.
    case TypeKind::ARRAY:
      static_assert(sizeof(vector_size_t) == 4);
      return "+l"; // list
    case TypeKind::MAP:
      return "+m"; // map
    case TypeKind::ROW:
      return "+s"; // struct

    default:
      VELOX_NYI("Unable to map type '{}' to ArrowSchema.", type->kind());
  }
}

std::unique_ptr<ArrowSchema> newArrowSchema(
    const char* format = nullptr,
    const char* name = nullptr) {
  auto arrowSchema = std::make_unique<ArrowSchema>();
  arrowSchema->format = format;
  arrowSchema->name = name;
  arrowSchema->metadata = nullptr;
  arrowSchema->flags = 0;
  arrowSchema->n_children = 0;
  arrowSchema->children = nullptr;
  arrowSchema->dictionary = nullptr;
  arrowSchema->release = releaseArrowSchema;
  return arrowSchema;
}

// A filter representation that can also keep the order.
struct Selection {
  explicit Selection(vector_size_t total) : total_(total) {}

  // Whether filtering or reorder should be applied to the original elements.
  bool changed() const {
    return static_cast<bool>(ranges_);
  }

  template <typename F>
  void apply(F&& f) const {
    if (changed()) {
      for (auto [offset, size] : *ranges_) {
        for (vector_size_t i = 0; i < size; ++i) {
          f(offset + i);
        }
      }
    } else {
      for (vector_size_t i = 0; i < total_; ++i) {
        f(i);
      }
    }
  }

  bool hasNonNull(const uint64_t* nulls) const {
    if (!changed()) {
      return bits::findFirstBit(nulls, 0, total_) != -1;
    }
    for (auto [offset, size] : *ranges_) {
      if (size > 0 && bits::findFirstBit(nulls, offset, offset + size) != -1) {
        return true;
      }
    }
    return false;
  }

  vector_size_t count() const {
    if (!changed()) {
      return total_;
    }
    vector_size_t ans = 0;
    for (auto [_, size] : *ranges_) {
      ans += size;
    }
    return ans;
  }

  // Returns one past the last selected row. An empty range selects no row,
  // whatever its offset: an empty array can have any.
  vector_size_t end() const {
    if (!changed()) {
      return total_;
    }
    vector_size_t ans = 0;
    for (auto [offset, size] : *ranges_) {
      if (size > 0) {
        ans = std::max(ans, offset + size);
      }
    }
    return ans;
  }

  void clearAll() {
    ranges_ = std::vector<std::pair<vector_size_t, vector_size_t>>();
  }

  void addRange(vector_size_t offset, vector_size_t size) {
    VELOX_DCHECK(ranges_);
    ranges_->emplace_back(offset, size);
  }

 private:
  std::optional<std::vector<std::pair<vector_size_t, vector_size_t>>> ranges_;
  vector_size_t total_;
};

// Returns true if 'nulls' marks 'row' null. 'nulls' may be nullptr.
inline bool isNull(const uint64_t* nulls, vector_size_t row) {
  return nulls != nullptr && bits::isBitNull(nulls, row);
}

// Gather values from time buffer. Rows that 'nulls' marks null are skipped.
// TIME is stored as int64_t milliseconds in Velox, converted to int32_t
// milliseconds for Arrow time32.
void gatherFromTimeBuffer(
    const BaseVector& vec,
    const Selection& rows,
    const uint64_t* nulls,
    Buffer& out) {
  auto src = (*vec.values()).as<int64_t>();
  auto dst = out.asMutable<int32_t>();
  vector_size_t j = 0;
  if (nulls == nullptr) {
    // Convert int64 milliseconds to int32 milliseconds.
    rows.apply(
        [&](vector_size_t i) { dst[j++] = static_cast<int32_t>(src[i]); });
    return;
  }
  rows.apply([&](vector_size_t i) {
    if (!bits::isBitNull(nulls, i)) {
      dst[j] = static_cast<int32_t>(src[i]); // int64 to int32 milliseconds.
    }
    j++;
  });
}

// Gather values from timestamp buffer. Rows that 'nulls' marks null are
// skipped.
void gatherFromTimestampBuffer(
    const BaseVector& vec,
    const Selection& rows,
    TimestampUnit unit,
    const uint64_t* nulls,
    Buffer& out) {
  auto src = (*vec.values()).as<Timestamp>();
  auto dst = out.asMutable<int64_t>();
  vector_size_t j = 0; // index into dst
  if (nulls == nullptr) {
    switch (unit) {
      case TimestampUnit::kSecond:
        rows.apply([&](vector_size_t i) { dst[j++] = src[i].getSeconds(); });
        break;
      case TimestampUnit::kMilli:
        rows.apply([&](vector_size_t i) { dst[j++] = src[i].toMillis(); });
        break;
      case TimestampUnit::kMicro:
        rows.apply([&](vector_size_t i) { dst[j++] = src[i].toMicros(); });
        break;
      case TimestampUnit::kNano:
        rows.apply([&](vector_size_t i) { dst[j++] = src[i].toNanos(); });
        break;
      default:
        VELOX_UNREACHABLE();
    }
    return;
  }
  switch (unit) {
    case TimestampUnit::kSecond:
      rows.apply([&](vector_size_t i) {
        if (!bits::isBitNull(nulls, i)) {
          dst[j] = src[i].getSeconds();
        }
        j++;
      });
      break;
    case TimestampUnit::kMilli:
      rows.apply([&](vector_size_t i) {
        if (!bits::isBitNull(nulls, i)) {
          dst[j] = src[i].toMillis();
        }
        j++;
      });
      break;
    case TimestampUnit::kMicro:
      rows.apply([&](vector_size_t i) {
        if (!bits::isBitNull(nulls, i)) {
          dst[j] = src[i].toMicros();
        };
        j++;
      });
      break;
    case TimestampUnit::kNano:
      rows.apply([&](vector_size_t i) {
        if (!bits::isBitNull(nulls, i)) {
          dst[j] = src[i].toNanos();
        }
        j++;
      });
      break;
    default:
      VELOX_UNREACHABLE();
  }
}

void gatherFromBuffer(
    const Type& type,
    const Buffer& buf,
    const Selection& rows,
    const ArrowOptions& options,
    Buffer& out) {
  auto src = buf.as<uint8_t>();
  auto dst = out.asMutable<uint8_t>();
  vector_size_t j = 0; // index into dst

  if (type.kind() == TypeKind::BOOLEAN) {
    rows.apply([&](vector_size_t i) {
      bits::setBit(dst, j++, bits::isBitSet(src, i));
    });
  } else if (type.isShortDecimal() && !options.useDecimalTypeWidth) {
    rows.apply([&](vector_size_t i) {
      int128_t value = buf.as<int64_t>()[i];
      memcpy(dst + (j++) * sizeof(int128_t), &value, sizeof(int128_t));
    });
  } else {
    auto typeSize = type.cppSizeInBytes();
    rows.apply([&](vector_size_t i) {
      memcpy(dst + (j++) * typeSize, src + i * typeSize, typeSize);
    });
  }
}

// Optionally, holds shared_ptrs pointing to the ArrowArray object that
// holds the buffer and the ArrowSchema object that describes the ArrowArray,
// which will be released to signal that we will no longer hold on to the data
// and the shared_ptr deleters should run the release procedures if no one
// else is referencing the objects.
struct BufferViewReleaser {
  BufferViewReleaser() : BufferViewReleaser(nullptr, nullptr) {}
  BufferViewReleaser(
      std::shared_ptr<ArrowSchema> arrowSchema,
      std::shared_ptr<ArrowArray> arrowArray)
      : schemaReleaser_(std::move(arrowSchema)),
        arrayReleaser_(std::move(arrowArray)) {}

  void addRef() const {}
  void release() const {}

 private:
  const std::shared_ptr<ArrowSchema> schemaReleaser_;
  const std::shared_ptr<ArrowArray> arrayReleaser_;
};

// Wraps a naked pointer using a Velox buffer view, without copying it. Adding a
// dummy releaser as the buffer lifetime is fully controlled by the client of
// the API.
BufferPtr wrapInBufferViewAsViewer(const void* buffer, size_t length) {
  static const BufferViewReleaser kViewerReleaser;
  return BufferView<BufferViewReleaser>::create(
      static_cast<const uint8_t*>(buffer), length, kViewerReleaser);
}

// Wraps a naked pointer using a Velox buffer view, without copying it. This
// buffer view uses shared_ptr to manage reference counting and releasing for
// the ArrowSchema object and the ArrowArray object.
BufferPtr wrapInBufferViewAsOwner(
    const void* buffer,
    size_t length,
    std::shared_ptr<ArrowSchema> schemaReleaser,
    std::shared_ptr<ArrowArray> arrayReleaser) {
  return BufferView<BufferViewReleaser>::create(
      static_cast<const uint8_t*>(buffer),
      length,
      {std::move(schemaReleaser), std::move(arrayReleaser)});
}

std::optional<int64_t> optionalNullCount(int64_t value) {
  return value == -1 ? std::nullopt : std::optional<int64_t>(value);
}

// Dispatch based on the type.
template <TypeKind kind>
VectorPtr createFlatVector(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    vector_size_t length,
    BufferPtr values,
    int64_t nullCount,
    std::vector<BufferPtr> stringBuffers = {}) {
  using T = typename TypeTraits<kind>::NativeType;
  return std::make_shared<FlatVector<T>>(
      pool,
      type,
      std::move(nulls),
      length,
      values,
      std::move(stringBuffers),
      SimpleVectorStats<T>{},
      std::nullopt,
      optionalNullCount(nullCount));
}

using WrapInBufferViewFunc =
    std::function<BufferPtr(const void* buffer, size_t length)>;

VectorPtr createStringFlatVectorFromUtf8View(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    const ArrowArray& arrowArray,
    WrapInBufferViewFunc wrapInBufferView) {
  int64_t num_buffers = arrowArray.n_buffers;
  VELOX_USER_CHECK_GE(
      num_buffers,
      3,
      "Expecting three or more buffers as input for string view types.");

  // The last C data buffer stores buffer sizes
  auto* bufferSizes =
      reinterpret_cast<const uint64_t*>(arrowArray.buffers[num_buffers - 1]);
  std::vector<BufferPtr> stringViewBuffers(num_buffers - 3);

  // Skipping buffer_id = 0 (nulls buffer) and buffer_id = 1 (values buffer)
  for (int32_t buffer_id = 2; buffer_id < num_buffers - 1; ++buffer_id) {
    stringViewBuffers[buffer_id - 2] = wrapInBufferView(
        arrowArray.buffers[buffer_id], bufferSizes[buffer_id - 2]);
  }

  BufferPtr stringViews =
      AlignedBuffer::allocate<StringView>(arrowArray.length, pool);
  auto* rawStringViews = stringViews->asMutable<uint64_t>();

  // Full copy for inline strings (length <= 12). For non-inline strings,
  // convert 16-byte Arrow Utf8View [4-byte length, 4-byte prefix, 4-byte
  // buffer-index, 4-byte buffer-offset] to 16-byte Velox StringView [4-byte
  // length, 4-byte prefix, 8-byte buffer-ptr]
  for (int32_t idx_64 = 0; idx_64 < arrowArray.length; ++idx_64) {
    auto* view = reinterpret_cast<const uint32_t*>(&(
        reinterpret_cast<const uint64_t*>(arrowArray.buffers[1]))[2 * idx_64]);
    rawStringViews[2 * idx_64] = *reinterpret_cast<const uint64_t*>(view);
    if (view[0] > 12) {
      const auto bufferIndex = view[2];
      VELOX_CHECK_LT(
          bufferIndex,
          num_buffers - 3,
          "Arrow Utf8View buffer index out of range");
      rawStringViews[2 * idx_64 + 1] =
          reinterpret_cast<uint64_t>(arrowArray.buffers[2 + bufferIndex]) +
          view[3];
    } else {
      rawStringViews[2 * idx_64 + 1] =
          *reinterpret_cast<const uint64_t*>(&view[2]);
    }
  }

  return std::make_shared<FlatVector<StringView>>(
      pool,
      type,
      nulls,
      arrowArray.length,
      std::move(stringViews),
      std::move(stringViewBuffers),
      SimpleVectorStats<StringView>{},
      std::nullopt,
      optionalNullCount(arrowArray.null_count));
}

template <typename TOffset>
VectorPtr createStringFlatVector(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    vector_size_t length,
    const TOffset* offsets,
    const char* values,
    int64_t nullCount,
    WrapInBufferViewFunc wrapInBufferView) {
  BufferPtr stringViews = AlignedBuffer::allocate<StringView>(length, pool);
  auto rawStringViews = stringViews->asMutable<StringView>();
  bool shouldAcquireStringBuffer = false;

  for (size_t i = 0; i < length; ++i) {
    const auto rowBytes = offsets[i + 1] - offsets[i];
    if constexpr (!std::is_same_v<TOffset, int32_t>) {
      VELOX_CHECK(
          rowBytes >= 0 && rowBytes <= std::numeric_limits<int32_t>::max(),
          "Offset difference (rowBytes = {}) is negative or out of int32_t range at index {}",
          rowBytes,
          i);
    }

    rawStringViews[i] = StringView(values + offsets[i], rowBytes);
    shouldAcquireStringBuffer |= !rawStringViews[i].isInline();
  }

  std::vector<BufferPtr> stringViewBuffers;
  if (shouldAcquireStringBuffer) {
    stringViewBuffers.emplace_back(wrapInBufferView(values, offsets[length]));
  }

  return std::make_shared<FlatVector<StringView>>(
      pool,
      type,
      std::move(nulls),
      length,
      stringViews,
      std::move(stringViewBuffers),
      SimpleVectorStats<StringView>{},
      std::nullopt,
      optionalNullCount(nullCount));
}

// Every value of a fixed-size binary array is `width` bytes of one data buffer.
VectorPtr createStringFlatVectorFromFixedSizeBinary(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    const ArrowArray& arrowArray,
    int32_t width,
    const WrapInBufferViewFunc& wrapInBufferView) {
  VELOX_USER_CHECK_EQ(
      arrowArray.n_buffers,
      2,
      "Expecting two buffers as input for fixed-size binary.");
  const auto length = static_cast<vector_size_t>(arrowArray.length);
  const auto* values = static_cast<const char*>(arrowArray.buffers[1]);
  VELOX_USER_CHECK(
      length == 0 || values != nullptr,
      "Fixed-size binary values buffer can't be null.");

  BufferPtr stringViews = AlignedBuffer::allocate<StringView>(length, pool);
  auto* rawStringViews = stringViews->asMutable<StringView>();
  for (vector_size_t i = 0; i < length; ++i) {
    rawStringViews[i] =
        StringView(values + static_cast<int64_t>(i) * width, width);
  }

  std::vector<BufferPtr> stringViewBuffers;
  if (length > 0 && !StringView::isInline(width)) {
    stringViewBuffers.emplace_back(
        wrapInBufferView(values, static_cast<int64_t>(length) * width));
  }

  return std::make_shared<FlatVector<StringView>>(
      pool,
      type,
      std::move(nulls),
      length,
      stringViews,
      std::move(stringViewBuffers),
      SimpleVectorStats<StringView>{},
      std::nullopt,
      optionalNullCount(arrowArray.null_count));
}

// Returns the nulls to export for 'vec'. Values under a null struct are
// undefined, so the rows under one are exported as null, like the vector's own
// null rows: 'parentNulls', the nulls of the enclosing structs at 'rows' (may
// be nullptr), are merged with the vector's own. A constant has no nulls per
// row and gets only 'parentNulls'. They apply when it is flattened; exported
// run-end encoded, it has no validity buffer, and its value is defined.
BufferPtr nullsToExport(
    const BaseVector& vec,
    const Selection& rows,
    const BufferPtr& parentNulls,
    memory::MemoryPool* pool) {
  if (vec.encoding() == VectorEncoding::Simple::CONSTANT) {
    return parentNulls;
  }
  // A dictionary's own nulls, not the nulls of its base. A nulls buffer in
  // which no row is null is the same as none: it must not make the children of
  // a struct, or the base of a dictionary, export differently.
  const auto* rawOwnNulls = vec.rawNulls();
  if (rawOwnNulls == nullptr ||
      bits::isAllSet(rawOwnNulls, 0, vec.size(), bits::kNotNull)) {
    return parentNulls;
  }
  if (parentNulls == nullptr) {
    return vec.nulls();
  }
  const auto* rawParentNulls = parentNulls->as<uint64_t>();
  auto nulls = allocateNulls(vec.size(), pool);
  auto* rawNulls = nulls->asMutable<uint64_t>();
  if (!rows.changed()) {
    bits::andBits(rawNulls, rawParentNulls, rawOwnNulls, 0, rows.count());
  } else {
    rows.apply([&](vector_size_t row) {
      if (bits::isBitNull(rawParentNulls, row) ||
          bits::isBitNull(rawOwnNulls, row)) {
        bits::setNull(rawNulls, row);
      }
    });
  }
  return nulls;
}

// This functions does two things: (a) sets the value of null_count, and (b)
// the validity buffer (if there is at least one null row). 'nulls' are the
// nulls to export for 'vec', see nullsToExport().
void exportValidityBitmap(
    const BaseVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const BufferPtr& nulls) {
  if (!nulls) {
    out.null_count = 0;
    return;
  }

  // A constant is exported as a run-end encoded array, which has no validity
  // buffer: the null of a null constant is in the values child. A flattened
  // constant gets its validity from the flat vector.
  if (vec.encoding() == VectorEncoding::Simple::CONSTANT) {
    out.null_count = 0;
    return;
  }

  auto validity = nulls;

  // If we're only exporting a subset, create a new validity buffer.
  if (rows.changed()) {
    validity = AlignedBuffer::allocate<bool>(out.length, pool);
    gatherFromBuffer(*BOOLEAN(), *nulls, rows, options, *validity);
  }

  // Count the nulls. The null count stored in the vector may be out of date.
  out.null_count = BaseVector::countNulls(validity, rows.count());

  if (out.null_count > 0) {
    holder.setBuffer(0, validity);
  }
}

bool isFlatScalarZeroCopy(const TypePtr& type, const ArrowOptions& options) {
  // - Velox's Timestamp representation (2x 64bit values) does not have an
  // equivalent in Arrow.
  // - Velox's TIME (millisecond precision) is exported as Arrow time32, which
  // is narrower than the underlying BIGINT and therefore requires conversion.
  // TIME_MICRO_UTC matches Arrow time64 in width and is zero-copy.
  const bool needsTimeConversion = type->isTime() && type->equivalent(*TIME());
  if (options.useDecimalTypeWidth) {
    // Short decimal is zero-copy.
    return !type->isTimestamp() && !needsTimeConversion;
  }
  // Short decimal requires conversion.
  return !type->isShortDecimal() && !type->isTimestamp() &&
      !needsTimeConversion;
}

// Returns the size of a single element of a given `type` in the target arrow
// buffer.
size_t getArrowElementSize(const TypePtr& type, const ArrowOptions& options) {
  if (type->isShortDecimal() && !options.useDecimalTypeWidth) {
    return sizeof(int128_t);
  } else if (type->isTimestamp()) {
    return sizeof(int64_t);
  } else if (type->isTime()) {
    if (type->equivalent(*TIME())) {
      // TIME is exported as Arrow time32 (int32_t).
      return sizeof(int32_t);
    }
    VELOX_DCHECK(type->equivalent(*TIME_MICRO_UTC()));
    // TIME MICRO UTC is exported as Arrow time64 (int64_t).
    return sizeof(int64_t);
  }
  return type->cppSizeInBytes();
}

void exportValues(
    const BaseVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  const auto& type = vec.type();
  const auto serde = getArrowHugeintSerde(type);
  out.n_buffers = 2;

  if (vec.values() && !rows.changed() && !serde &&
      isFlatScalarZeroCopy(type, options)) {
    holder.setBuffer(1, vec.values());
    return;
  }

  // Allocate a C Data-compatible values buffer or gather into it.
  auto size = getArrowElementSize(type, options);
  auto values = type->isBoolean()
      ? AlignedBuffer::allocate<bool>(out.length, pool)
      : AlignedBuffer::allocate<uint8_t>(
            checkedMultiply<size_t>(out.length, size), pool);
  if (!vec.values()) {
    VELOX_CHECK_EQ(
        out.null_count,
        out.length,
        "Missing values buffer is only supported for all-null vectors.");
    std::memset(values->asMutable<uint8_t>(), 0, values->size());
  } else if (type->kind() == TypeKind::TIMESTAMP) {
    gatherFromTimestampBuffer(vec, rows, options.timestampUnit, nulls, *values);
  } else if (
      type->kind() == TypeKind::BIGINT && type->isTime() &&
      type->equivalent(*TIME())) {
    gatherFromTimeBuffer(vec, rows, nulls, *values);
  } else if (serde) {
    auto* rawOutput = values->asMutable<int128_t>();
    const auto* rawInput = vec.values()->as<int128_t>();
    vector_size_t j = 0;
    rows.apply([&](vector_size_t i) {
      if (!isNull(nulls, i)) {
        rawOutput[j++] = serde->toArrow(rawInput[i]);
      } else {
        rawOutput[j++] = 0;
      }
    });
  } else {
    gatherFromBuffer(*type, *vec.values(), rows, options, *values);
  }
  holder.setBuffer(1, values);
}

void exportViews(
    const FlatVector<StringView>& vec,
    const Selection& rows,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  auto stringBuffers = vec.stringBuffers();
  size_t numStringBuffers = stringBuffers.size();
  // Buffers for nulls, values, variadic_buffer_sizes, and all stringBuffers.
  size_t numBuffers = 3 + numStringBuffers;

  // Resize and reassign holder buffers.
  holder.resizeBuffers(numBuffers);
  out.buffers = holder.getArrowBuffers();

  // Given the difference b/w structures of the non-inline Arrow Utf8View and
  // Velox::StringView as
  //
  // Velox: [4-byte len, 4-byte prefix, 8-byte pointer]
  // Arrow: [4-byte len, 4-byte prefix, 4-byte buffer_idx, 4-byte buffer_offset]
  //
  // Velox::StringView only has a pointer to the buffer but Arrow requires the
  // exact index to the string buffer for that value the offset from the start
  // of this buffer. Hence, we must obtain this buffer's index and offset from
  // stringBuffers_. This is done in two parts:
  // 1. Create a vector to store stringBuffer indices and sort this vector by
  //    lowest to highest buffer pointer address to prepare for binary search.
  // 2. Find the correct string buffer with binary search using the velox
  //    buffer-pointer as key on the sorted vector of buffer indices.
  //    We optimize further by caching the previous buffer's address and index
  //    and only search again if the key pointer does not lie within the cached
  //    buffer.

  // Vector to store stringBuffer indices.
  std::vector<int32_t> stringBufferVec(numStringBuffers);

  BufferPtr variadicBufferSizes =
      AlignedBuffer::allocate<size_t>(numStringBuffers, pool);
  auto rawVariadicBufferSizes = variadicBufferSizes->asMutable<uint64_t>();
  for (int32_t idx = 0; idx < numStringBuffers; ++idx) {
    rawVariadicBufferSizes[idx] = stringBuffers[idx]->size();
    holder.setBuffer(2 + idx, stringBuffers[idx]);
    // 1a. Insert index into the vector.
    stringBufferVec[idx] = idx;
  }
  holder.setBuffer(numBuffers - 1, variadicBufferSizes);
  out.n_buffers = numBuffers;

  // 1b. Sorting cache for fast binary search of [4-byte buffer-idx, 4-byte
  // buffer-offset] from stringBufferVec with key [8-byte buffer-ptr].
  std::stable_sort(
      stringBufferVec.begin(),
      stringBufferVec.end(),
      [&out](const auto& lhs, const auto& rhs) {
        return reinterpret_cast<uint64_t*>(&out.buffers[2])[lhs] <
            reinterpret_cast<uint64_t*>(&out.buffers[2])[rhs];
      });

  // Write the views into a new buffer. The vector's values buffer cannot be
  // exported as is because the conversion replaces its pointers, and 'rows'
  // may select a subset of the vector.
  BufferPtr utf8Views = AlignedBuffer::allocate<StringView>(out.length, pool);
  auto* rawUtf8Views = utf8Views->asMutable<StringView>();
  holder.setBuffer(1, utf8Views);
  int32_t bufferIdxCache = 0;
  uint64_t bufferAddrCache = 0;

  vector_size_t outputIndex = 0;
  rows.apply([&](vector_size_t i) {
    auto* outputView = &rawUtf8Views[outputIndex++];
    if (isNull(nulls, i)) {
      std::memset(outputView, 0, sizeof(StringView));
      return;
    }
    std::memcpy(outputView, &vec.rawValues()[i], sizeof(StringView));
    auto* view = reinterpret_cast<uint32_t*>(outputView);
    if (view[0] > 12) {
      const uint64_t currAddr = *reinterpret_cast<uint64_t*>(&view[2]);
      // 2. Search for correct index with the buffer-pointer as key. Cache the
      // found buffer's address and index in bufferAddrCache and bufferIdxCache
      // respectively
      if (i == 0 ||
          (currAddr - bufferAddrCache) >
              rawVariadicBufferSizes[bufferIdxCache]) {
        auto it = std::prev(
            std::upper_bound(
                stringBufferVec.begin(),
                stringBufferVec.end(),
                currAddr,
                [&out](const auto& lhs, const auto& rhs) {
                  return lhs <
                      (reinterpret_cast<uint64_t*>(&out.buffers[2]))[rhs];
                }));
        bufferAddrCache = (reinterpret_cast<uint64_t*>(&out.buffers[2]))[*it];
        bufferIdxCache = *it;
      }
      view[2] = bufferIdxCache;
      view[3] = currAddr - bufferAddrCache;
    }
  });
}

template <typename TOffsets = int32_t>
void exportStrings(
    const FlatVector<StringView>& vec,
    const Selection& rows,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  out.n_buffers = 3;
  size_t bufSize = 0;
  rows.apply([&](vector_size_t i) {
    if (!isNull(nulls, i)) {
      bufSize += vec.valueAtFast(i).size();
    }
  });
  holder.setBuffer(2, AlignedBuffer::allocate<char>(bufSize, pool));
  char* rawBuffer = holder.getBufferAs<char>(2);
  VELOX_CHECK_LT(bufSize, std::numeric_limits<TOffsets>::max());
  auto offsetLen = checkedPlus<size_t>(out.length, 1);
  holder.setBuffer(1, AlignedBuffer::allocate<TOffsets>(offsetLen, pool));
  auto* rawOffsets = holder.getBufferAs<TOffsets>(1);
  *rawOffsets = 0;
  rows.apply([&](vector_size_t i) {
    auto newOffset = *rawOffsets;
    if (!isNull(nulls, i)) {
      auto sv = vec.valueAtFast(i);
      memcpy(rawBuffer, sv.data(), sv.size());
      rawBuffer += sv.size();
      newOffset += sv.size();
    }
    *++rawOffsets = newOffset;
  });
  VELOX_DCHECK_EQ(bufSize, *rawOffsets);
}

void exportFlat(
    const BaseVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  out.n_children = 0;
  out.children = nullptr;
  switch (vec.typeKind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::HUGEINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::TIMESTAMP:
      exportValues(vec, rows, options, out, pool, holder, nulls);
      break;
    case TypeKind::UNKNOWN:
      // Keep out.n_children = 0 for UNKNOWN type.
      break;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY: {
      const auto& stringVector = *vec.asUnchecked<FlatVector<StringView>>();
      switch (options.varTypeLayout) {
        case ArrowOptions::VarTypeLayout::kDefault:
          exportStrings(stringVector, rows, out, pool, holder, nulls);
          break;
        case ArrowOptions::VarTypeLayout::kStringView:
          exportViews(stringVector, rows, out, pool, holder, nulls);
          break;
        case ArrowOptions::VarTypeLayout::kLarge:
          exportStrings<int64_t>(stringVector, rows, out, pool, holder, nulls);
          break;
      }
      break;
    }
    default:
      VELOX_NYI(
          "Conversion of FlatVector of {} is not supported yet.",
          vec.typeKind());
  }
}

// 'parentNulls' are the nulls of the enclosing structs, indexed like 'rows', or
// nullptr if there are none, e.g. for array elements. For a dictionary base,
// they mark the base rows that no row outside a null struct points to. The rows
// they mark are exported as null, see nullsToExport().
void exportToArrowImpl(
    const BaseVector&,
    const Selection&,
    const ArrowOptions& options,
    ArrowArray&,
    memory::MemoryPool*,
    const BufferPtr& parentNulls = nullptr);

template <TypeKind kind>
VectorPtr extendFlat(
    const BaseVector& vec,
    vector_size_t size,
    BufferPtr nulls,
    memory::MemoryPool* pool) {
  using T = typename TypeTraits<kind>::NativeType;
  BufferPtr values;
  if (vec.values() != nullptr) {
    // Copies the bytes, not the values: an undefined string points anywhere.
    values = AlignedBuffer::allocate<T>(size, pool);
    std::memcpy(
        values->asMutable<uint8_t>(),
        vec.values()->as<uint8_t>(),
        BaseVector::byteSize<T>(vec.size()));
  }
  return std::make_shared<FlatVector<T>>(
      pool,
      vec.type(),
      std::move(nulls),
      size,
      std::move(values),
      std::vector<BufferPtr>(
          vec.asUnchecked<FlatVector<T>>()->stringBuffers()));
}

// Returns 'vec', a child of a struct, extended to the end of 'rows'. A child
// can be shorter than its struct when the struct is null at the rows past the
// child's end, and each type's export reads every row in 'rows'. The encoding
// stays the same, since the schema export follows it. 'structNulls' are the
// nulls of the struct to export. The rows past the child's end, the rows they
// mark and the rows not in 'rows' are null: their values may be undefined, e.g.
// a dictionary's indices, which debug builds check when one is made.
VectorPtr extendChild(
    const BaseVector& vec,
    const Selection& rows,
    const BufferPtr& structNulls,
    memory::MemoryPool* pool) {
  const auto size = rows.end();
  if (vec.encoding() == VectorEncoding::Simple::CONSTANT) {
    // A constant has no rows of its own, so a slice of it can be any length.
    return vec.slice(0, size);
  }
  auto nulls = allocateNulls(size, pool, bits::kNull);
  auto* rawNulls = nulls->asMutable<uint64_t>();
  const auto* rawStructNulls =
      structNulls != nullptr ? structNulls->as<uint64_t>() : nullptr;
  rows.apply([&](vector_size_t row) {
    if (row < vec.size() && !isNull(rawStructNulls, row) &&
        !isNull(vec.rawNulls(), row)) {
      bits::clearNull(rawNulls, row);
    }
  });
  auto extendIndices = [&](const BufferPtr& indices) {
    auto extended = allocateIndices(size, pool);
    std::memcpy(
        extended->asMutable<vector_size_t>(),
        indices->as<vector_size_t>(),
        vec.size() * sizeof(vector_size_t));
    return extended;
  };
  switch (vec.encoding()) {
    case VectorEncoding::Simple::FLAT:
      return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH_WITH_UNKNOWN(
          extendFlat, vec.typeKind(), vec, size, std::move(nulls), pool);
    case VectorEncoding::Simple::ROW:
      return std::make_shared<RowVector>(
          pool,
          vec.type(),
          std::move(nulls),
          size,
          vec.asUnchecked<RowVector>()->children());
    case VectorEncoding::Simple::ARRAY: {
      const auto& arrays = *vec.asUnchecked<ArrayVector>();
      return std::make_shared<ArrayVector>(
          pool,
          vec.type(),
          std::move(nulls),
          size,
          extendIndices(arrays.offsets()),
          extendIndices(arrays.sizes()),
          arrays.elements());
    }
    case VectorEncoding::Simple::MAP: {
      const auto& maps = *vec.asUnchecked<MapVector>();
      return std::make_shared<MapVector>(
          pool,
          vec.type(),
          std::move(nulls),
          size,
          extendIndices(maps.offsets()),
          extendIndices(maps.sizes()),
          maps.mapKeys(),
          maps.mapValues());
    }
    case VectorEncoding::Simple::DICTIONARY:
      // An unloaded lazy base can't be wrapped twice.
      return BaseVector::wrapInDictionary(
          std::move(nulls),
          extendIndices(vec.wrapInfo()),
          size,
          BaseVector::loadedVectorShared(vec.valueVector()));
    default:
      VELOX_NYI("{} cannot be exported to Arrow yet.", vec.encoding());
  }
}

// 'nulls' are the nulls to export for 'vec', merged with those of the
// enclosing structs. Child values are undefined where a struct is null, so
// they are the children's parent nulls.
void exportRows(
    const RowVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const BufferPtr& nulls) {
  out.n_buffers = 1;
  holder.resizeChildren(vec.childrenSize());
  out.n_children = vec.childrenSize();
  out.children = holder.getChildrenArrays();
  const auto end = rows.end();
  for (column_index_t i = 0; i < vec.childrenSize(); ++i) {
    try {
      // A child shorter than the struct is extended, so that each type's
      // export reads only rows within the vector.
      const auto* child = vec.childAt(i)->loadedVector();
      VectorPtr extended;
      if (child->size() < end) {
        extended = extendChild(*child, rows, nulls, pool);
        child = extended.get();
      }
      auto* childArray = holder.allocateChild(i);
      exportToArrowImpl(*child, rows, options, *childArray, pool, nulls);
      // The other encodings' buffers are held by the array already.
      if (extended != nullptr &&
          extended->encoding() == VectorEncoding::Simple::CONSTANT) {
        static_cast<VeloxToArrowBridgeHolder*>(childArray->private_data)
            ->setVector(std::move(extended));
      }
    } catch (const VeloxException&) {
      for (column_index_t j = 0; j < i; ++j) {
        // When exception is thrown, i th child is guaranteed unset.
        out.children[j]->release(out.children[j]);
      }
      throw;
    }
  }
}

// Returns true if the offsets of the first 'numRows' rows of 'vec' can be
// exported as they are, along with all its 'numElements' elements: the rows are
// back to back from 0 to 'numElements', and null rows are empty. The offsets
// and sizes of null rows, and elements that no non-null row covers, are
// undefined. 'nulls' are the nulls to export, see nullsToExport().
template <typename Vector>
bool isCompact(
    const Vector& vec,
    vector_size_t numRows,
    vector_size_t numElements,
    const uint64_t* nulls) {
  int64_t end = 0;
  for (vector_size_t i = 0; i < numRows; ++i) {
    const auto size = vec.sizeAt(i);
    if (vec.offsetAt(i) != end || (size != 0 && isNull(nulls, i))) {
      return false;
    }
    end += size;
  }
  return end == numElements;
}

template <typename Vector>
void exportOffsets(
    const Vector& vec,
    const Selection& rows,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    Selection& childRows,
    const uint64_t* nulls) {
  VELOX_CHECK_GE(vec.size(), rows.count());

  auto offsets = AlignedBuffer::allocate<vector_size_t>(
      checkedPlus<size_t>(out.length, 1), pool);
  auto rawOffsets = offsets->asMutable<vector_size_t>();

  // 'childRows' still selects every element, so its count is their number.
  if (!rows.changed() &&
      isCompact(vec, rows.count(), childRows.count(), nulls)) {
    vector_size_t rowCount = rows.count();
    memcpy(rawOffsets, vec.rawOffsets(), sizeof(vector_size_t) * rowCount);
    rawOffsets[rowCount] = rowCount == 0
        ? 0
        : vec.offsetAt(rowCount - 1) + vec.sizeAt(rowCount - 1);
  } else {
    childRows.clearAll();
    // j: Index of element we are writing.
    // k: Total size so far.
    vector_size_t j = 0, k = 0;
    rows.apply([&](vector_size_t i) {
      rawOffsets[j++] = k;
      if (!isNull(nulls, i)) {
        childRows.addRange(vec.offsetAt(i), vec.sizeAt(i));
        k += vec.sizeAt(i);
      }
    });
    VELOX_DCHECK_EQ(j, out.length);
    rawOffsets[j] = k;
  }
  holder.setBuffer(1, offsets);
  out.n_buffers = 2;
}

void exportArrays(
    const ArrayVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  Selection childRows(vec.elements()->size());
  exportOffsets(vec, rows, out, pool, holder, childRows, nulls);
  holder.resizeChildren(1);
  exportToArrowImpl(
      *vec.elements()->loadedVector(),
      childRows,
      options,
      *holder.allocateChild(0),
      pool);
  out.n_children = 1;
  out.children = holder.getChildrenArrays();
}

void exportMaps(
    const MapVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  RowVector child(
      pool,
      ROW({"key", "value"}, {vec.mapKeys()->type(), vec.mapValues()->type()}),
      nullptr,
      vec.mapKeys()->size(),
      {vec.mapKeys(), vec.mapValues()});
  Selection childRows(child.size());
  exportOffsets(vec, rows, out, pool, holder, childRows, nulls);
  holder.resizeChildren(1);
  exportToArrowImpl(child, childRows, options, *holder.allocateChild(0), pool);
  out.n_children = 1;
  out.children = holder.getChildrenArrays();
}

template <TypeKind kind>
void flattenAndExport(
    const BaseVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  using NativeType = typename velox::TypeTraits<kind>::NativeType;
  auto flatVector =
      BaseVector::create<FlatVector<NativeType>>(vec.type(), vec.size(), pool);

  // Rows that 'nulls' marks are exported as null without decoding them: under
  // a null struct, a dictionary may have any index.
  SelectivityVector rowsToDecode(vec.size());
  if (nulls != nullptr) {
    rowsToDecode.clearAll();
    rows.apply([&](vector_size_t row) {
      if (bits::isBitNull(nulls, row)) {
        flatVector->setNull(row, true);
      } else {
        rowsToDecode.setValid(row, true);
      }
    });
    rowsToDecode.updateBounds();
  }
  DecodedVector decoded(vec, rowsToDecode);

  if (decoded.mayHaveNulls()) {
    rowsToDecode.applyToSelected([&](vector_size_t row) {
      if (decoded.isNullAt(row)) {
        flatVector->setNull(row, true);
      } else {
        flatVector->set(row, decoded.valueAt<NativeType>(row));
      }
    });
  } else {
    rowsToDecode.applyToSelected([&](vector_size_t row) {
      flatVector->set(row, decoded.valueAt<NativeType>(row));
    });
  }
  exportValidityBitmap(
      *flatVector, rows, options, out, pool, holder, flatVector->nulls());
  exportFlat(
      *flatVector, rows, options, out, pool, holder, flatVector->rawNulls());
}

void exportDictionary(
    const BaseVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const BufferPtr& parentNulls) {
  out.n_buffers = 2;
  out.n_children = 0;
  if (rows.changed()) {
    auto indices = AlignedBuffer::allocate<vector_size_t>(out.length, pool);
    gatherFromBuffer(*INTEGER(), *vec.wrapInfo(), rows, options, *indices);
    holder.setBuffer(1, indices);
  } else {
    holder.setBuffer(1, vec.wrapInfo());
  }
  auto& values = *vec.valueVector()->loadedVector();

  // Keep the indices stable, but do not convert unreachable custom values or
  // inspect indices under null parents. A null dictionary row points nowhere.
  BufferPtr baseParentNulls;
  if (parentNulls != nullptr || containsCustomHugeint(*values.type())) {
    baseParentNulls = allocateNulls(values.size(), pool, bits::kNull);
    auto* rawBaseParentNulls = baseParentNulls->asMutable<uint64_t>();
    const auto* rawParentNulls =
        parentNulls ? parentNulls->as<uint64_t>() : nullptr;
    const auto* indices = vec.wrapInfo()->as<vector_size_t>();
    const auto* nulls = vec.rawNulls();
    rows.apply([&](vector_size_t i) {
      if (!isNull(rawParentNulls, i) && !isNull(nulls, i)) {
        VELOX_USER_CHECK_GE(indices[i], 0);
        VELOX_USER_CHECK_LT(indices[i], values.size());
        bits::clearNull(rawBaseParentNulls, indices[i]);
      }
    });
  }
  out.dictionary = holder.allocateDictionary();
  exportToArrowImpl(
      values,
      Selection(values.size()),
      options,
      *out.dictionary,
      pool,
      baseParentNulls);
}

void exportFlattenedVector(
    const BaseVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  VELOX_CHECK(
      vec.valueVector() == nullptr || vec.wrappedVector()->isFlatEncoding(),
      "An unsupported nested encoding was found.");
  VELOX_CHECK(vec.isScalar(), "Flattening is only supported for scalar types.");
  VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
      flattenAndExport,
      vec.typeKind(),
      vec,
      rows,
      options,
      out,
      pool,
      holder,
      nulls);
}

void exportConstantValue(
    const BaseVector& vec,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool) {
  VectorPtr valuesVector;
  Selection selection(1);

  // If it's a complex type, then ConstantVector is wrapped around an inner
  // complex vector. Take that vector and the correct index.
  if (vec.type()->size() > 0) {
    valuesVector = vec.valueVector();
    selection.clearAll();
    selection.addRange(vec.as<ConstantVector<ComplexType>>()->index(), 1);
  } else {
    // If this is a scalar type, then ConstantVector does not have a vector
    // inside. Wrap the single value in a flat vector with a single element to
    // export it to an ArrowArray.
    if (vec.typeKind() == TypeKind::UNKNOWN) {
      valuesVector = BaseVector::create(vec.type(), 1, pool);
    } else {
      size_t bufferSize = (vec.type()->isVarchar() || vec.type()->isVarbinary())
          ? sizeof(StringView)
          : vec.type()->cppSizeInBytes();

      // A string longer than 12 bytes points into the constant's string buffer,
      // so the flat vector must hold it too.
      std::vector<BufferPtr> stringBuffers;
      if (vec.type()->isVarchar() || vec.type()->isVarbinary()) {
        if (auto stringBuffer = vec.asUnchecked<ConstantVector<StringView>>()
                                    ->getStringBuffer()) {
          stringBuffers.push_back(std::move(stringBuffer));
        }
      }

      // The value lives inside the constant vector, which the exported array
      // does not hold, so the array gets its own copy.
      auto values = AlignedBuffer::allocate<char>(bufferSize, pool);
      std::memcpy(values->asMutable<char>(), vec.valuesAsVoid(), bufferSize);
      valuesVector = VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
          createFlatVector,
          vec.typeKind(),
          pool,
          vec.type(),
          vec.nulls(),
          1,
          std::move(values),
          vec.mayHaveNulls() ? 1 : 0,
          std::move(stringBuffers));
    }
  }
  exportToArrowImpl(*valuesVector, selection, options, out, pool);
}

// Velox constant vectors are exported as Arrow REE containing a single run
// equals to the vector size.
void exportConstant(
    const BaseVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    VeloxToArrowBridgeHolder& holder,
    const uint64_t* nulls) {
  // As per Arrow spec, REE has zero buffers and two children, `run_ends` and
  // `values`.
  out.n_buffers = 0;
  out.buffers = nullptr;

  out.n_children = 2;
  holder.resizeChildren(2);
  out.children = holder.getChildrenArrays();
  bool hasValue = rows.count() > 0 && !vec.isNullAt(0);
  if (hasValue && nulls) {
    hasValue = rows.hasNonNull(nulls);
  }
  const auto runCount = rows.count() == 0 ? 0 : 1;
  auto* values = holder.allocateChild(1);
  if (hasValue) {
    exportConstantValue(vec, options, *values, pool);
  } else if (vec.type()->size() > 0 && vec.valueVector() != nullptr) {
    const auto& inner = vec.valueVector();
    Selection innerRows(inner->size());
    innerRows.clearAll();
    if (runCount != 0) {
      innerRows.addRange(vec.as<ConstantVector<ComplexType>>()->index(), 1);
    }
    exportToArrowImpl(
        *inner,
        innerRows,
        options,
        *values,
        pool,
        allocateNulls(inner->size(), pool, bits::kNull));
  } else {
    auto nullValue = BaseVector::create(vec.type(), runCount, pool);
    if (runCount != 0) {
      nullValue->setNull(0, true);
    }
    exportToArrowImpl(*nullValue, Selection(runCount), options, *values, pool);
  }

  // Create the run ends child.
  auto* runEnds = holder.allocateChild(0);
  auto runEndsHolder = std::make_unique<VeloxToArrowBridgeHolder>();

  runEnds->buffers = runEndsHolder->getArrowBuffers();
  runEnds->length = runCount;
  runEnds->offset = 0;
  runEnds->null_count = 0;
  runEnds->n_buffers = 2;
  runEnds->n_children = 0;
  runEnds->children = nullptr;
  runEnds->dictionary = nullptr;

  // Allocate single runs buffer with the run set as size.
  auto runsBuffer = AlignedBuffer::allocate<int32_t>(runCount, pool);
  if (runCount != 0) {
    runsBuffer->asMutable<int32_t>()[0] = rows.count();
  }
  runEndsHolder->setBuffer(1, runsBuffer);

  runEnds->private_data = runEndsHolder.release();
  runEnds->release = releaseArrowArray;
}

void exportToArrowImpl(
    const BaseVector& vec,
    const Selection& rows,
    const ArrowOptions& options,
    ArrowArray& out,
    memory::MemoryPool* pool,
    const BufferPtr& parentNulls) {
  auto holder = std::make_unique<VeloxToArrowBridgeHolder>();
  out.buffers = holder->getArrowBuffers();
  out.length = rows.count();
  out.offset = 0;
  out.dictionary = nullptr;
  const auto nulls = nullsToExport(vec, rows, parentNulls, pool);
  exportValidityBitmap(vec, rows, options, out, pool, *holder, nulls);
  const auto* rawNulls = nulls ? nulls->as<uint64_t>() : nullptr;

  switch (vec.encoding()) {
    case VectorEncoding::Simple::FLAT:
      exportFlat(vec, rows, options, out, pool, *holder, rawNulls);
      break;
    case VectorEncoding::Simple::ROW:
      exportRows(
          *vec.asUnchecked<RowVector>(),
          rows,
          options,
          out,
          pool,
          *holder,
          nulls);
      break;
    case VectorEncoding::Simple::ARRAY:
      exportArrays(
          *vec.asUnchecked<ArrayVector>(),
          rows,
          options,
          out,
          pool,
          *holder,
          rawNulls);
      break;
    case VectorEncoding::Simple::MAP:
      exportMaps(
          *vec.asUnchecked<MapVector>(),
          rows,
          options,
          out,
          pool,
          *holder,
          rawNulls);
      break;
    case VectorEncoding::Simple::DICTIONARY:
      options.flattenDictionary
          ? exportFlattenedVector(
                vec, rows, options, out, pool, *holder, rawNulls)
          : exportDictionary(
                vec, rows, options, out, pool, *holder, parentNulls);
      break;
    case VectorEncoding::Simple::CONSTANT:
      options.flattenConstant
          ? exportFlattenedVector(
                vec, rows, options, out, pool, *holder, rawNulls)
          : exportConstant(vec, rows, options, out, pool, *holder, rawNulls);
      break;
    default:
      VELOX_NYI("{} cannot be exported to Arrow yet.", vec.encoding());
  }
  out.private_data = holder.release();
  out.release = releaseArrowArray;
}

// Parses the velox decimal format from the given arrow format.
// The input format string should be in the form "d:precision,scale<,bitWidth>".
// bitWidth is optional and may be 32, 64, or 128 if provided.

int32_t parseDecimalBitWidthOrDefault(const std::string_view format) {
  auto firstCommaIdx = format.find(',', 2);
  auto secondCommaIdx = format.find(',', firstCommaIdx + 1);
  if (secondCommaIdx == std::string_view::npos) {
    // Default per Arrow C data interface conventions.
    return 128;
  }
  // Parse the bitWidth.
  std::string::size_type sz{};
  int32_t bitWidth = std::stoi(&format[secondCommaIdx + 1], &sz);
  return bitWidth;
}

// The byte width in a fixed-size binary format string, "w:<width>".
int32_t parseFixedSizeBinaryWidth(const std::string_view format) {
  const auto* end = format.data() + format.size();
  int32_t width = 0;
  std::from_chars_result result{};
  if (format.size() > 2 && format[1] == ':') {
    result = std::from_chars(format.data() + 2, end, width);
  }
  VELOX_USER_CHECK(
      result.ec == std::errc{} && result.ptr == end && width > 0,
      "Unable to convert '{}' ArrowSchema fixed-size binary format to Velox varbinary",
      format);
  return width;
}

TypePtr parseDecimalFormat(const std::string_view format) {
  try {
    std::string_view::size_type sz;

    auto firstCommaIdx = format.find(',', 2);
    auto secondCommaIdx = format.find(',', firstCommaIdx + 1);

    if (firstCommaIdx == std::string_view::npos ||
        format.size() == firstCommaIdx + 1 ||
        (secondCommaIdx != std::string_view::npos &&
         format.size() == secondCommaIdx + 1)) {
      VELOX_USER_FAIL(
          "Unable to convert '{}' ArrowSchema decimal format to Velox decimal",
          format);
    }

    // Parse "d:".
    int precision = std::stoi(&format[2], &sz);
    int scale = std::stoi(&format[firstCommaIdx + 1], &sz);
    if (secondCommaIdx != std::string_view::npos) {
      // BitWidth is provided. We only support 32, 64, or 128.
      int bitWidth = std::stoi(&format[secondCommaIdx + 1], &sz);
      // Return type depends on bitWidth.
      if (bitWidth == 32) {
        VELOX_USER_CHECK_LE(
            precision,
            std::numeric_limits<int32_t>::digits10,
            "Precision of 32-bit decimals must not exceed 9: {}",
            format);
        return std::make_shared<ShortDecimalType>(precision, scale);
      } else if (bitWidth == 64) {
        return std::make_shared<ShortDecimalType>(precision, scale);
      } else if (bitWidth == 128) {
        return std::make_shared<LongDecimalType>(precision, scale);
      }
      VELOX_USER_FAIL(
          "Conversion failed for '{}'. Only 32-bit, 64-bit, and 128-bit decimal types are supported.",
          format);
    }
    // Otherwise return type depends on precision.
    return DECIMAL(precision, scale);
  } catch (std::invalid_argument&) {
    VELOX_USER_FAIL(
        "Unable to convert '{}' ArrowSchema decimal format to Velox decimal",
        format);
  }
}

TypePtr importFromArrowImpl(
    const char* format,
    const ArrowSchema& arrowSchema) {
  VELOX_CHECK_NOT_NULL(format);

  switch (format[0]) {
    case 'b':
      return BOOLEAN();
    case 'c':
      return TINYINT();
    case 's':
      return SMALLINT();
    case 'i':
      return INTEGER();
    case 'l':
      return BIGINT();
    case 'f':
      return REAL();
    case 'g':
      return DOUBLE();
    case 'n':
      return UNKNOWN();

    // Map both utf-8 and large utf-8 string to varchar.
    case 'u':
    case 'U':
      return VARCHAR();

    // Same for binary.
    case 'z':
    case 'Z':
      return VARBINARY();

    // Fixed-size binary also maps to varbinary; the width is not kept.
    case 'w':
      parseFixedSizeBinaryWidth(format);
      return VARBINARY();

    case 'v':
      if (format[1] == 'u') {
        return VARCHAR();
      }
      if (format[1] == 'z') {
        return VARBINARY();
      }
      break;

    case 't': // temporal types.
      if (format[1] == 's') {
        return importTimestampTypeFromArrow(arrowSchema);
      }
      if (format[1] == 'd' && format[2] == 'D') {
        return DATE();
      }
      if (format[1] == 't') {
        return TIME();
      }
      if (format[1] == 'i' && format[2] == 'M') {
        return INTERVAL_YEAR_MONTH();
      }
      break;

    case 'd':
      // decimal types.
      return parseDecimalFormat(format);

    // Complex types.
    case '+': {
      switch (format[1]) {
        // Array/list.
        case 'l':
          VELOX_CHECK_EQ(arrowSchema.n_children, 1);
          VELOX_CHECK_NOT_NULL(arrowSchema.children[0]);
          return ARRAY(importFromArrow(*arrowSchema.children[0]));

        // Map.
        case 'm': {
          VELOX_CHECK_EQ(arrowSchema.n_children, 1);
          VELOX_CHECK_NOT_NULL(arrowSchema.children[0]);
          auto& child = *arrowSchema.children[0];
          VELOX_CHECK_EQ(strcmp(child.format, "+s"), 0);
          VELOX_CHECK_EQ(child.n_children, 2);
          VELOX_CHECK_NOT_NULL(child.children[0]);
          VELOX_CHECK_NOT_NULL(child.children[1]);
          return MAP(
              importFromArrow(*child.children[0]),
              importFromArrow(*child.children[1]));
        }

        // Struct/rows.
        case 's': {
          // Loop collecting the child types and names.
          std::vector<TypePtr> childTypes;
          std::vector<std::string> childNames;
          childTypes.reserve(arrowSchema.n_children);
          childNames.reserve(arrowSchema.n_children);

          for (size_t i = 0; i < arrowSchema.n_children; ++i) {
            VELOX_CHECK_NOT_NULL(arrowSchema.children[i]);
            childTypes.emplace_back(importFromArrow(*arrowSchema.children[i]));
            childNames.emplace_back(
                arrowSchema.children[i]->name != nullptr
                    ? arrowSchema.children[i]->name
                    : "");
          }
          return ROW(std::move(childNames), std::move(childTypes));
        }

        // Run-end-encoding (REE).
        case 'r':
          VELOX_CHECK_EQ(arrowSchema.n_children, 2);
          VELOX_CHECK_NOT_NULL(arrowSchema.children[1]);
          // The Velox type is the type of the `values` child.
          return importFromArrow(*arrowSchema.children[1]);

        default:
          break;
      }
    } break;

    default:
      break;
  }
  {
    auto serdes = arrowHugeintSerdes().rlock();
    auto it = serdes->find(format);
    if (it != serdes->end()) {
      return it->second->type();
    }
  }
  VELOX_USER_FAIL(
      "Unable to convert '{}' ArrowSchema format type to Velox.", format);
}

} // namespace

void registerArrowHugeintSerde(std::shared_ptr<const ArrowHugeintSerde> serde) {
  VELOX_CHECK_NOT_NULL(serde);
  const auto type = serde->type();
  VELOX_CHECK_NOT_NULL(type, "Custom Arrow HUGEINT type must not be null");
  VELOX_CHECK(type->isHugeint());
  VELOX_CHECK(!type->isLongDecimal());
  VELOX_CHECK(!type->equivalent(*HUGEINT()));
  VELOX_CHECK_EQ(
      serde->format(),
      "tin",
      "Only the 16-byte Arrow MonthDayNano format is supported");
  const auto format = std::string(serde->format());
  auto serdes = arrowHugeintSerdes().wlock();
  auto [it, inserted] = serdes->emplace(format, std::move(serde));
  VELOX_CHECK(inserted || type->equivalent(*it->second->type()));
}

void exportToArrow(
    const VectorPtr& vector,
    ArrowArray& arrowArray,
    memory::MemoryPool* pool,
    const ArrowOptions& options) {
  exportToArrowImpl(
      *vector, Selection(vector->size()), options, arrowArray, pool);
}

void exportToArrow(
    const VectorPtr& vec,
    ArrowSchema& arrowSchema,
    const ArrowOptions& options) {
  auto& type = vec->type();

  arrowSchema.name = nullptr;

  // No additional metadata by default. Some types may set this later if needed
  // (e.g. TIMESTAMP_UTC).
  arrowSchema.metadata = nullptr;

  // All supported types are semantically nullable.
  arrowSchema.flags = ARROW_FLAG_NULLABLE;

  // Allocate private data buffer holder and recurse down to children types.
  auto bridgeHolder = std::make_unique<VeloxToArrowSchemaBridgeHolder>();
  auto setTimestampUtcMetadata = [&]() {
    // Velox's TIMESTAMP_UTC type does not have a direct equivalent in Arrow,
    // so we encode the timezone-agnostic information in schema metadata.
    bridgeHolder->metadataBuffer = timestampUtcMetadataBlob();
    arrowSchema.metadata = bridgeHolder->metadataBuffer.data();
  };

  if (vec->encoding() == VectorEncoding::Simple::DICTIONARY) {
    arrowSchema.n_children = 0;
    arrowSchema.children = nullptr;
    if (options.flattenDictionary) {
      // Dictionary data is flattened. Set the underlying data types.
      arrowSchema.dictionary = nullptr;
      arrowSchema.format =
          exportArrowFormatStr(type, options, bridgeHolder->formatBuffer);
      if (type->equivalent(*TIMESTAMP_UTC())) {
        setTimestampUtcMetadata();
      }
    } else {
      // The top-level dictionary schema represents index type only.
      arrowSchema.metadata = nullptr;
      arrowSchema.format = "i";
      bridgeHolder->dictionary = std::make_unique<ArrowSchema>();
      arrowSchema.dictionary = bridgeHolder->dictionary.get();
      exportToArrow(vec->valueVector(), *arrowSchema.dictionary, options);
    }
  } else if (
      vec->encoding() == VectorEncoding::Simple::CONSTANT &&
      !options.flattenConstant) {
    // Arrow REE spec available in
    //  https://arrow.apache.org/docs/format/Columnar.html#run-end-encoded-layout
    arrowSchema.format = "+r";
    arrowSchema.dictionary = nullptr;

    // Set up the `values` child.
    auto valuesChild = newArrowSchema();
    const auto& valueVector = vec->valueVector();

    // Contants of complex types are stored in the `values` vector.
    if (valueVector != nullptr) {
      exportToArrow(valueVector, *valuesChild, options);
    } else {
      valuesChild->format =
          exportArrowFormatStr(type, options, bridgeHolder->formatBuffer);
    }
    valuesChild->name = "values";

    bridgeHolder->setChildAtIndex(
        0, newArrowSchema("i", "run_ends"), arrowSchema);
    bridgeHolder->setChildAtIndex(1, std::move(valuesChild), arrowSchema);
  } else {
    if (vec->encoding() == VectorEncoding::Simple::CONSTANT &&
        options.flattenConstant) {
      VELOX_CHECK(
          vec->isScalar(), "Flattening is only supported for scalar types.");
    }
    arrowSchema.format =
        exportArrowFormatStr(type, options, bridgeHolder->formatBuffer);
    arrowSchema.dictionary = nullptr;
    if (type->equivalent(*TIMESTAMP_UTC())) {
      setTimestampUtcMetadata();
    }

    if (type->kind() == TypeKind::MAP) {
      // Need to wrap the key and value types in a struct type.
      VELOX_DCHECK_EQ(type->size(), 2);
      auto child = std::make_unique<ArrowSchema>();
      auto& maps = *vec->asUnchecked<MapVector>();
      auto rows = std::make_shared<RowVector>(
          nullptr,
          ROW({"key", "value"}, {type->childAt(0), type->childAt(1)}),
          nullptr,
          0,
          std::vector<VectorPtr>{maps.mapKeys(), maps.mapValues()});
      exportToArrow(rows, *child, options);
      child->name = "entries";
      // Map data should be a non-nullable struct type.
      clearNullableFlag(child->flags);
      // Map data key type should be non-nullable.
      clearNullableFlag(child->children[0]->flags);
      bridgeHolder->setChildAtIndex(0, std::move(child), arrowSchema);

    } else if (type->kind() == TypeKind::ARRAY) {
      auto child = std::make_unique<ArrowSchema>();
      auto& arrays = *vec->asUnchecked<ArrayVector>();
      exportToArrow(arrays.elements(), *child, options);
      // Name is required, and "item" is the default name used in arrow itself.
      child->name = "item";
      bridgeHolder->setChildAtIndex(0, std::move(child), arrowSchema);

    } else if (type->kind() == TypeKind::ROW) {
      auto& rows = *vec->asUnchecked<RowVector>();
      auto numChildren = rows.childrenSize();
      bridgeHolder->childrenRaw.resize(numChildren);
      bridgeHolder->childrenOwned.resize(numChildren);

      // Hold the shared_ptr so we can set the ArrowSchema.name pointer to its
      // internal `name` string.
      bridgeHolder->rowType = std::static_pointer_cast<const RowType>(type);

      arrowSchema.children = bridgeHolder->childrenRaw.data();
      arrowSchema.n_children = numChildren;

      for (size_t i = 0; i < numChildren; ++i) {
        // Recurse down the children. We use the same trick of temporarily
        // holding the buffer in a unique_ptr so it doesn't leak if the
        // recursion throws.
        //
        // But this is more nuanced: for types with a list of children (like
        // row/structs), if one of the children throws, we need to make sure we
        // call release() on the children that have already been created before
        // we re-throw the exception back to the client, or memory will leak.
        // This is needed because Arrow doesn't define what the client needs to
        // do if the conversion fails, so we can't expect the client to call the
        // release() method.
        try {
          auto& currentSchema = bridgeHolder->childrenOwned[i];
          currentSchema = std::make_unique<ArrowSchema>();
          exportToArrow(rows.childAt(i), *currentSchema, options);
          currentSchema->name = bridgeHolder->rowType->nameOf(i).data();
          arrowSchema.children[i] = currentSchema.get();
        } catch (const VeloxException&) {
          // Release any children that have already been built before
          // re-throwing the exception back to the client.
          for (size_t j = 0; j < i; ++j) {
            arrowSchema.children[j]->release(arrowSchema.children[j]);
          }
          throw;
        }
      }

    } else {
      VELOX_DCHECK_EQ(type->size(), 0);
      arrowSchema.n_children = 0;
      arrowSchema.children = nullptr;
    }
  }

  // Set release callback.
  arrowSchema.release = releaseArrowSchema;
  arrowSchema.private_data = bridgeHolder.release();
}

TypePtr importFromArrow(const ArrowSchema& arrowSchema) {
  // For dictionaries, format encodes the index type, while the dictionary value
  // is encoded in the dictionary member, as per
  // https://arrow.apache.org/docs/format/CDataInterface.html#dictionary-encoded-arrays.
  // The dictionary values may be dictionary encoded too.
  if (arrowSchema.dictionary) {
    return importFromArrow(*arrowSchema.dictionary);
  }
  return importFromArrowImpl(arrowSchema.format, arrowSchema);
}

namespace {

enum class TimeUnit { kSecond, kMilli, kMicro, kNano };

// Returns the unit of a time ("tt") or timestamp ("ts") format. 'kind' is the
// second character of the format.
template <typename T>
T getUnit(const ArrowSchema& arrowSchema, char kind) {
  const char* format = arrowSchema.format;
  VELOX_USER_CHECK_NOT_NULL(format);
  VELOX_USER_CHECK_GE(
      strlen(format),
      3,
      "The arrow format string should contain 't{}' and unit char.",
      kind);
  VELOX_USER_CHECK_EQ(format[0], 't', "The first character should be 't'.");
  VELOX_USER_CHECK_EQ(
      format[1], kind, "The second character should be '{}'.", kind);
  switch (format[2]) {
    case 's':
      return T::kSecond;
    case 'm':
      return T::kMilli;
    case 'u':
      return T::kMicro;
    case 'n':
      return T::kNano;
    default:
      VELOX_UNREACHABLE();
  }
}

TimeUnit getTimeUnit(const ArrowSchema& arrowSchema) {
  return getUnit<TimeUnit>(arrowSchema, 't');
}

TimestampUnit getTimestampUnit(const ArrowSchema& arrowSchema) {
  return getUnit<TimestampUnit>(arrowSchema, 's');
}

VectorPtr importFromArrowImpl(
    ArrowSchema& arrowSchema,
    ArrowArray& arrowArray,
    memory::MemoryPool* pool,
    bool isViewer,
    const SelectivityVector* rows = nullptr);

vector_size_t arrowVectorSize(int64_t length) {
  VELOX_USER_CHECK_GE(length, 0, "Array length needs to be non-negative.");
  VELOX_USER_CHECK_LE(
      length,
      std::numeric_limits<vector_size_t>::max(),
      "Arrow array length exceeds the Velox vector size limit.");
  return static_cast<vector_size_t>(length);
}

// Only custom conversions need to inspect logical reachability. Native
// zero-copy imports keep their existing buffers and null metadata unchanged.
SelectivityVector selectArrowRows(
    const ArrowArray& array,
    const BufferPtr& nulls,
    const SelectivityVector* rows) {
  SelectivityVector selected(arrowVectorSize(array.length));
  if (rows) {
    selected.setValidRange(
        std::min<vector_size_t>(selected.size(), rows->size()),
        selected.size(),
        false);
    selected.updateBounds();
    selected.intersect(*rows);
  }
  if (nulls) {
    selected.deselectNulls(nulls->as<uint64_t>(), 0, selected.size());
  }
  return selected;
}

RowVectorPtr createRowVector(
    memory::MemoryPool* pool,
    const RowTypePtr& rowType,
    BufferPtr nulls,
    const ArrowSchema& arrowSchema,
    const ArrowArray& arrowArray,
    bool isViewer,
    const SelectivityVector* rows) {
  VELOX_CHECK_EQ(arrowArray.n_children, rowType->size());

  // Recursively create the children vectors.
  std::vector<VectorPtr> childrenVector;
  childrenVector.reserve(arrowArray.n_children);

  std::optional<SelectivityVector> childRows;
  for (size_t i = 0; i < arrowArray.n_children; ++i) {
    const SelectivityVector* selected = nullptr;
    if (containsCustomHugeint(*rowType->childAt(i)) &&
        (rows || nulls || arrowArray.children[i]->length > arrowArray.length)) {
      if (!childRows) {
        childRows = selectArrowRows(arrowArray, nulls, rows);
      }
      selected = &*childRows;
    }
    childrenVector.push_back(importFromArrowImpl(
        *arrowSchema.children[i],
        *arrowArray.children[i],
        pool,
        isViewer,
        selected));
  }
  return std::make_shared<RowVector>(
      pool,
      rowType,
      nulls,
      arrowArray.length,
      std::move(childrenVector),
      optionalNullCount(arrowArray.null_count));
}

BufferPtr computeSizes(
    const vector_size_t* offsets,
    int64_t length,
    memory::MemoryPool* pool) {
  auto sizesBuf = AlignedBuffer::allocate<vector_size_t>(length, pool);
  auto sizes = sizesBuf->asMutable<vector_size_t>();
  for (int64_t i = 0; i < length; ++i) {
    // `offsets` here has size length + 1 so i + 1 is valid.
    sizes[i] = offsets[i + 1] - offsets[i];
  }
  return sizesBuf;
}

SelectivityVector selectArrowElements(
    const ArrowArray& array,
    const vector_size_t* offsets,
    const BufferPtr& nulls,
    const SelectivityVector* rows) {
  SelectivityVector elements(arrowVectorSize(array.children[0]->length), false);
  selectArrowRows(array, nulls, rows).applyToSelected([&](auto i) {
    VELOX_USER_CHECK_GE(offsets[i], 0);
    VELOX_USER_CHECK_GE(offsets[i + 1], offsets[i]);
    VELOX_USER_CHECK_LE(offsets[i + 1], elements.size());
    elements.setValidRange(offsets[i], offsets[i + 1], true);
  });
  elements.updateBounds();
  return elements;
}

ArrayVectorPtr createArrayVector(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    const ArrowSchema& arrowSchema,
    const ArrowArray& arrowArray,
    bool isViewer,
    const WrapInBufferViewFunc& wrapInBufferView,
    const SelectivityVector* rows) {
  static_assert(sizeof(vector_size_t) == sizeof(int32_t));
  VELOX_CHECK_EQ(arrowArray.n_buffers, 2);
  VELOX_CHECK_EQ(arrowArray.n_children, 1);
  auto offsets = wrapInBufferView(
      arrowArray.buffers[1], (arrowArray.length + 1) * sizeof(vector_size_t));
  auto sizes =
      computeSizes(offsets->as<vector_size_t>(), arrowArray.length, pool);
  std::optional<SelectivityVector> elementRows;
  if (containsCustomHugeint(*type)) {
    elementRows = selectArrowElements(
        arrowArray, offsets->as<vector_size_t>(), nulls, rows);
  }
  auto elements = importFromArrowImpl(
      *arrowSchema.children[0],
      *arrowArray.children[0],
      pool,
      isViewer,
      elementRows ? &*elementRows : nullptr);
  return std::make_shared<ArrayVector>(
      pool,
      type,
      std::move(nulls),
      arrowArray.length,
      std::move(offsets),
      std::move(sizes),
      std::move(elements),
      optionalNullCount(arrowArray.null_count));
}

MapVectorPtr createMapVector(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    const ArrowSchema& arrowSchema,
    const ArrowArray& arrowArray,
    bool isViewer,
    const WrapInBufferViewFunc& wrapInBufferView,
    const SelectivityVector* rows) {
  VELOX_CHECK_EQ(arrowArray.n_buffers, 2);
  VELOX_CHECK_EQ(arrowArray.n_children, 1);
  auto offsets = wrapInBufferView(
      arrowArray.buffers[1], (arrowArray.length + 1) * sizeof(vector_size_t));
  auto sizes =
      computeSizes(offsets->as<vector_size_t>(), arrowArray.length, pool);
  // Arrow wraps keys and values into a struct.
  std::optional<SelectivityVector> entryRows;
  if (containsCustomHugeint(*type)) {
    entryRows = selectArrowElements(
        arrowArray, offsets->as<vector_size_t>(), nulls, rows);
  }
  auto entries = importFromArrowImpl(
      *arrowSchema.children[0],
      *arrowArray.children[0],
      pool,
      isViewer,
      entryRows ? &*entryRows : nullptr);
  VELOX_CHECK(entries->type()->isRow());
  const auto& entryVector = *entries->asUnchecked<RowVector>();
  VELOX_CHECK_EQ(entryVector.childrenSize(), 2);
  return std::make_shared<MapVector>(
      pool,
      type,
      std::move(nulls),
      arrowArray.length,
      std::move(offsets),
      std::move(sizes),
      entryVector.childAt(0),
      entryVector.childAt(1),
      optionalNullCount(arrowArray.null_count));
}

VectorPtr createDictionaryVector(
    memory::MemoryPool* pool,
    const TypePtr& indexType,
    BufferPtr nulls,
    const ArrowSchema& arrowSchema,
    const ArrowArray& arrowArray,
    bool isViewer,
    const WrapInBufferViewFunc& wrapInBufferView,
    const SelectivityVector* rows) {
  VELOX_CHECK_EQ(arrowArray.n_buffers, 2);
  VELOX_CHECK_NOT_NULL(arrowArray.dictionary);
  static_assert(sizeof(vector_size_t) == sizeof(int32_t));
  VELOX_CHECK_EQ(
      indexType->kind(),
      TypeKind::INTEGER,
      "Only int32 indices are supported for arrow conversion");
  auto indices = wrapInBufferView(
      arrowArray.buffers[1], arrowArray.length * sizeof(vector_size_t));
  auto type = importFromArrow(*arrowSchema.dictionary);
  std::optional<SelectivityVector> valueRows;
  if (containsCustomHugeint(*type)) {
    valueRows.emplace(arrowVectorSize(arrowArray.dictionary->length), false);
    const auto* rawIndices = indices->as<vector_size_t>();
    selectArrowRows(arrowArray, nulls, rows).applyToSelected([&](auto i) {
      VELOX_USER_CHECK_GE(rawIndices[i], 0);
      VELOX_USER_CHECK_LT(rawIndices[i], valueRows->size());
      valueRows->setValid(rawIndices[i], true);
    });
    valueRows->updateBounds();
  }
  auto wrapped = importFromArrowImpl(
      *arrowSchema.dictionary,
      *arrowArray.dictionary,
      pool,
      isViewer,
      valueRows ? &*valueRows : nullptr);
  return BaseVector::wrapInDictionary(
      std::move(nulls),
      std::move(indices),
      arrowArray.length,
      std::move(wrapped));
}

VectorPtr createVectorFromReeArray(
    memory::MemoryPool* pool,
    const ArrowSchema& arrowSchema,
    const ArrowArray& arrowArray,
    bool isViewer,
    const SelectivityVector* rows) {
  VELOX_CHECK_EQ(arrowArray.n_children, 2);
  VELOX_CHECK_EQ(arrowSchema.n_children, 2);

  // REE cannot have top level nulls.
  VELOX_CHECK_EQ(arrowArray.null_count, 0);

  const auto& runEndSchema = *arrowSchema.children[0];
  auto runEndType = importFromArrowImpl(runEndSchema.format, runEndSchema);
  VELOX_CHECK_EQ(
      runEndType->kind(),
      TypeKind::INTEGER,
      "Only int32 run lengths are supported for REE arrow conversion.");
  VELOX_USER_CHECK_EQ(
      arrowArray.children[0]->offset,
      0,
      "Offsets are not supported during arrow conversion yet.");

  std::optional<SelectivityVector> valueRows;
  if (containsCustomHugeint(*importFromArrow(*arrowSchema.children[1]))) {
    const auto& runs = *arrowArray.children[0];
    VELOX_USER_CHECK_EQ(runs.n_buffers, 2);
    VELOX_USER_CHECK_EQ(runs.null_count, 0);
    VELOX_USER_CHECK_EQ(runs.length, arrowArray.children[1]->length);
    const auto* ends = static_cast<const int32_t*>(runs.buffers[1]);
    VELOX_USER_CHECK(runs.length == 0 || ends != nullptr);
    valueRows.emplace(arrowVectorSize(runs.length), false);
    const auto length = arrowVectorSize(arrowArray.length);
    vector_size_t begin = 0;
    for (vector_size_t i = 0; i < runs.length; ++i) {
      VELOX_USER_CHECK_GT(ends[i], begin);
      const auto end =
          std::min(ends[i], rows ? std::min(rows->size(), length) : length);
      if (begin < end &&
          (!rows || bits::countBits(rows->allBits(), begin, end) != 0)) {
        valueRows->setValid(i, true);
      }
      begin = ends[i];
    }
    valueRows->updateBounds();
  }
  auto values = importFromArrowImpl(
      *arrowSchema.children[1],
      *arrowArray.children[1],
      pool,
      isViewer,
      valueRows ? &*valueRows : nullptr);

  // If there is more than one run, we turn it into a dictionary.
  if (values->size() > 1) {
    const auto& runsArray = *arrowArray.children[0];
    VELOX_CHECK_EQ(runsArray.n_buffers, 2);

    // REE runs cannot be null.
    VELOX_CHECK_EQ(runsArray.null_count, 0);

    const auto* runsBuffer = static_cast<const int32_t*>(runsArray.buffers[1]);
    VELOX_CHECK_NOT_NULL(runsBuffer);

    auto indices = allocateIndices(arrowArray.length, pool);
    auto rawIndices = indices->asMutable<vector_size_t>();

    size_t cursor = 0;
    for (size_t i = 0; i < runsArray.length; ++i) {
      while (cursor < std::min<int64_t>(runsBuffer[i], arrowArray.length)) {
        rawIndices[cursor++] = i;
      }
    }
    return BaseVector::wrapInDictionary(
        nullptr, indices, arrowArray.length, values);
  }
  // Otherwise (single or zero runs), turn it into a constant.
  else if (values->size() == 1) {
    return BaseVector::wrapInConstant(arrowArray.length, 0, values);
  } else {
    return BaseVector::createNullConstant(values->type(), 0, pool);
  }
}

// Set valid timestamp values according to the input and timestamp unit.
void setTimestamps(
    const int64_t* input,
    int64_t length,
    TimestampUnit unit,
    Timestamp* rawTimestamps) {
  switch (unit) {
    case TimestampUnit::kSecond: {
      for (int64_t i = 0; i < length; ++i) {
        rawTimestamps[i] = Timestamp(input[i], 0);
      }
      break;
    }
    case TimestampUnit::kMilli: {
      for (int64_t i = 0; i < length; ++i) {
        rawTimestamps[i] = Timestamp::fromMillis(input[i]);
      }
      break;
    }
    case TimestampUnit::kMicro: {
      for (int64_t i = 0; i < length; ++i) {
        rawTimestamps[i] = Timestamp::fromMicros(input[i]);
      }
      break;
    }
    case TimestampUnit::kNano: {
      for (int64_t i = 0; i < length; ++i) {
        rawTimestamps[i] = Timestamp::fromNanos(input[i]);
      }
      break;
    }
    default:
      VELOX_UNREACHABLE();
  }
}

// Set valid timestamp values according to the input and timestamp unit. Nulls
// are skipped.
void setTimestamps(
    const int64_t* input,
    BufferPtr nulls,
    int64_t length,
    TimestampUnit unit,
    Timestamp* rawTimestamps) {
  const auto* rawNulls = nulls->as<const uint64_t>();
  switch (unit) {
    case TimestampUnit::kSecond: {
      for (size_t i = 0; i < length; ++i) {
        if (!bits::isBitNull(rawNulls, i)) {
          rawTimestamps[i] = Timestamp(input[i], 0);
        }
      }
      break;
    }
    case TimestampUnit::kMilli: {
      for (size_t i = 0; i < length; ++i) {
        if (!bits::isBitNull(rawNulls, i)) {
          rawTimestamps[i] = Timestamp::fromMillis(input[i]);
        }
      }
      break;
    }
    case TimestampUnit::kMicro: {
      for (size_t i = 0; i < length; ++i) {
        if (!bits::isBitNull(rawNulls, i)) {
          rawTimestamps[i] = Timestamp::fromMicros(input[i]);
        }
      }
      break;
    }
    case TimestampUnit::kNano: {
      for (size_t i = 0; i < length; ++i) {
        if (!bits::isBitNull(rawNulls, i)) {
          rawTimestamps[i] = Timestamp::fromNanos(input[i]);
        }
      }
      break;
    }
    default:
      VELOX_UNREACHABLE();
  }
}

// Create TIME vector from Arrow time32 or time64 data.
template <typename TArrowTime>
VectorPtr createTimeVectorFromArrow(
    memory::MemoryPool* pool,
    const TypePtr& type,
    TimeUnit unit,
    BufferPtr nulls,
    const TArrowTime* input,
    vector_size_t length,
    int64_t nullCount) {
  BufferPtr times = AlignedBuffer::allocate<int64_t>(length, pool);
  auto* rawTimes = times->asMutable<int64_t>();

  // Convert from Arrow time unit to Velox TIME (int64_t milliseconds).
  if (nulls == nullptr) {
    switch (unit) {
      case TimeUnit::kSecond:
        for (auto i = 0; i < length; ++i) {
          rawTimes[i] = static_cast<int64_t>(input[i]) *
              1'000; // seconds to milliseconds.
        }
        break;
      case TimeUnit::kMilli:
        for (auto i = 0; i < length; ++i) {
          rawTimes[i] =
              static_cast<int64_t>(input[i]); // already in milliseconds.
        }
        break;
      case TimeUnit::kMicro:
        for (auto i = 0; i < length; ++i) {
          rawTimes[i] = static_cast<int64_t>(input[i]) /
              1'000; // microseconds to milliseconds.
        }
        break;
      case TimeUnit::kNano:
        for (auto i = 0; i < length; ++i) {
          rawTimes[i] = static_cast<int64_t>(input[i]) /
              1'000'000; // nanoseconds to milliseconds.
        }
        break;
      default:
        VELOX_UNREACHABLE();
    }
  } else if (length > nullCount) {
    const auto* rawNulls = nulls->as<const uint64_t>();
    switch (unit) {
      case TimeUnit::kSecond:
        for (auto i = 0; i < length; ++i) {
          if (!bits::isBitNull(rawNulls, i)) {
            rawTimes[i] = static_cast<int64_t>(input[i]) * 1'000;
          }
        }
        break;
      case TimeUnit::kMilli:
        for (auto i = 0; i < length; ++i) {
          if (!bits::isBitNull(rawNulls, i)) {
            rawTimes[i] = static_cast<int64_t>(input[i]);
          }
        }
        break;
      case TimeUnit::kMicro:
        for (auto i = 0; i < length; ++i) {
          if (!bits::isBitNull(rawNulls, i)) {
            rawTimes[i] = static_cast<int64_t>(input[i]) / 1'000;
          }
        }
        break;
      case TimeUnit::kNano:
        for (auto i = 0; i < length; ++i) {
          if (!bits::isBitNull(rawNulls, i)) {
            rawTimes[i] = static_cast<int64_t>(input[i]) / 1'000'000;
          }
        }
        break;
      default:
        VELOX_UNREACHABLE();
    }
  }

  return std::make_shared<FlatVector<int64_t>>(
      pool,
      type,
      std::move(nulls),
      length,
      times,
      std::vector<BufferPtr>(),
      SimpleVectorStats<int64_t>{},
      std::nullopt,
      optionalNullCount(nullCount));
}

VectorPtr createTimeVector(
    memory::MemoryPool* pool,
    const TypePtr& type,
    TimeUnit unit,
    BufferPtr nulls,
    const void* input,
    vector_size_t length,
    int64_t nullCount,
    bool isTime32) {
  if (isTime32) {
    return createTimeVectorFromArrow<int32_t>(
        pool,
        type,
        unit,
        nulls,
        static_cast<const int32_t*>(input),
        length,
        nullCount);
  }
  return createTimeVectorFromArrow<int64_t>(
      pool,
      type,
      unit,
      nulls,
      static_cast<const int64_t*>(input),
      length,
      nullCount);
}

VectorPtr createTimestampVector(
    memory::MemoryPool* pool,
    const TypePtr& type,
    TimestampUnit unit,
    BufferPtr nulls,
    const int64_t* input,
    vector_size_t length,
    int64_t nullCount) {
  BufferPtr timestamps = AlignedBuffer::allocate<Timestamp>(length, pool);
  auto* rawTimestamps = timestamps->asMutable<Timestamp>();
  if (nulls == nullptr) {
    setTimestamps(input, length, unit, rawTimestamps);
  } else if (length > nullCount) {
    setTimestamps(input, nulls, length, unit, rawTimestamps);
  }
  return std::make_shared<FlatVector<Timestamp>>(
      pool,
      type,
      std::move(nulls),
      length,
      timestamps,
      std::vector<BufferPtr>(),
      SimpleVectorStats<Timestamp>{},
      std::nullopt,
      optionalNullCount(nullCount));
}

VectorPtr createShortDecimalVector(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    const int64_t* input,
    vector_size_t length,
    int64_t nullCount,
    WrapInBufferViewFunc wrapInBufferView) {
  return createFlatVector<TypeKind::BIGINT>(
      pool,
      type,
      std::move(nulls),
      length,
      wrapInBufferView(input, length * type->cppSizeInBytes()),
      nullCount);
}

// Widen Arrow decimal32 values into Velox's 64-bit short-decimal storage.
// This requires a copy even for viewer imports.
VectorPtr createShortDecimalVectorFromInt32Decimals(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    const int32_t* input,
    vector_size_t length,
    int64_t nullCount) {
  auto values = AlignedBuffer::allocate<int64_t>(length, pool, 0);
  auto* rawValues = values->asMutable<int64_t>();
  if (nulls == nullptr) {
    for (vector_size_t i = 0; i < length; ++i) {
      rawValues[i] = static_cast<int64_t>(input[i]);
    }
  } else if (length > nullCount) {
    const auto* rawNulls = nulls->as<const uint64_t>();
    for (vector_size_t i = 0; i < length; ++i) {
      if (!bits::isBitNull(rawNulls, i)) {
        rawValues[i] = static_cast<int64_t>(input[i]);
      }
    }
  }

  return createFlatVector<TypeKind::BIGINT>(
      pool, type, std::move(nulls), length, values, nullCount);
}

VectorPtr createShortDecimalVectorFromLongDecimals(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    const int128_t* input,
    vector_size_t length,
    int64_t nullCount) {
  auto values = AlignedBuffer::allocate<int64_t>(length, pool);
  auto rawValues = values->asMutable<int64_t>();
  for (size_t i = 0; i < length; ++i) {
    memcpy(rawValues + i, input + i, sizeof(int64_t));
  }

  return createFlatVector<TypeKind::BIGINT>(
      pool, type, std::move(nulls), length, values, nullCount);
}

// Arrow uses two uint64_t values to represent a 128-bit decimal value. The
// memory allocated by Arrow might not be 16-byte aligned, so we need to copy
// the values to a new buffer to ensure 16-byte alignment.
VectorPtr createLongDecimalVector(
    memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    const int128_t* input,
    vector_size_t length,
    int64_t nullCount,
    WrapInBufferViewFunc wrapInBufferView) {
  if ((reinterpret_cast<uintptr_t>(input) & 0xf) == 0) {
    // If the input is already 16-byte aligned, copy is not needed.
    return createFlatVector<TypeKind::HUGEINT>(
        pool,
        type,
        std::move(nulls),
        length,
        wrapInBufferView(input, length * type->cppSizeInBytes()),
        nullCount);
  }

  auto values = AlignedBuffer::allocate<int128_t>(length, pool);
  auto rawValues = values->asMutable<int128_t>();
  memcpy(rawValues, input, length * sizeof(int128_t));

  return createFlatVector<TypeKind::HUGEINT>(
      pool, type, std::move(nulls), length, values, nullCount);
}

bool isREE(const ArrowSchema& arrowSchema) {
  return arrowSchema.format[0] == '+' && arrowSchema.format[1] == 'r';
}

VectorPtr importFromArrowImpl(
    ArrowSchema& arrowSchema,
    ArrowArray& arrowArray,
    memory::MemoryPool* pool,
    bool isViewer,
    const WrapInBufferViewFunc& wrapInBufferView,
    const SelectivityVector* rows) {
  VELOX_USER_CHECK_NOT_NULL(arrowSchema.release, "arrowSchema was released.");
  VELOX_USER_CHECK_NOT_NULL(arrowArray.release, "arrowArray was released.");
  VELOX_USER_CHECK_EQ(
      arrowArray.offset,
      0,
      "Offsets are not supported during arrow conversion yet.");
  const auto length = arrowVectorSize(arrowArray.length);

  // First parse and generate a Velox type.
  auto type = importFromArrow(arrowSchema);

  if (type->isUnknown() && !arrowSchema.dictionary) {
    VELOX_USER_CHECK_EQ(
        arrowArray.n_buffers, 0, "NullType expects zero buffers as input.");
    return BaseVector::createNullConstant(type, arrowArray.length, pool);
  }

  // Wrap the nulls buffer into a Velox BufferView (zero-copy). Null buffer size
  // needs to be at least one bit per element.
  BufferPtr nulls = nullptr;

  // If null_count is greater than zero or -1 (unknown), nulls buffer has to
  // present.
  // Otherwise, when null_count is zero, it's legit for the arrow array to have
  // non-null nulls buffer, in that case the converted Velox vector will not
  // have null buffer.
  if (arrowArray.null_count != 0) {
    VELOX_USER_CHECK_NOT_NULL(
        arrowArray.buffers[0],
        "Nulls buffer can't be null unless null_count is zero.");
    nulls = wrapInBufferView(
        arrowArray.buffers[0], bits::nbytes(arrowArray.length));
  }

  if (arrowSchema.dictionary) {
    auto indexType = importFromArrowImpl(arrowSchema.format, arrowSchema);
    return createDictionaryVector(
        pool,
        indexType,
        nulls,
        arrowSchema,
        arrowArray,
        isViewer,
        wrapInBufferView,
        rows);
  }

  if (isREE(arrowSchema)) {
    return createVectorFromReeArray(
        pool, arrowSchema, arrowArray, isViewer, rows);
  }

  // String data types (VARCHAR and VARBINARY).
  if (type->isVarchar() || type->isVarbinary()) {
    // Import StringView from Utf8View/BinaryView (Zero-copy)
    if (arrowSchema.format[0] == 'v') {
      return createStringFlatVectorFromUtf8View(
          pool, type, nulls, arrowArray, wrapInBufferView);
    }

    if (arrowSchema.format[0] == 'w') {
      return createStringFlatVectorFromFixedSizeBinary(
          pool,
          type,
          nulls,
          arrowArray,
          parseFixedSizeBinaryWidth(arrowSchema.format),
          wrapInBufferView);
    }

    // Import StringView from Utf8/Binary
    VELOX_USER_CHECK_EQ(
        arrowArray.n_buffers,
        3,
        "Expecting three buffers as input for string types.");
    if (arrowSchema.format[0] == 'U' || arrowSchema.format[0] == 'Z') {
      return createStringFlatVector(
          pool,
          type,
          nulls,
          arrowArray.length,
          static_cast<const int64_t*>(arrowArray.buffers[1]), // offsets
          static_cast<const char*>(arrowArray.buffers[2]), // values
          arrowArray.null_count,
          wrapInBufferView);
    }
    return createStringFlatVector(
        pool,
        type,
        nulls,
        arrowArray.length,
        static_cast<const int32_t*>(arrowArray.buffers[1]), // offsets
        static_cast<const char*>(arrowArray.buffers[2]), // values
        arrowArray.null_count,
        wrapInBufferView);
  } else if (type->isTimestamp()) {
    return createTimestampVector(
        pool,
        type,
        getTimestampUnit(arrowSchema),
        nulls,
        static_cast<const int64_t*>(arrowArray.buffers[1]),
        arrowArray.length,
        arrowArray.null_count);
  } else if (type->isTime()) {
    VELOX_DCHECK(type->equivalent(*TIME()));
    auto timeUnit = getTimeUnit(arrowSchema);
    bool isTime32 =
        (timeUnit == TimeUnit::kSecond || timeUnit == TimeUnit::kMilli);
    return createTimeVector(
        pool,
        type,
        timeUnit,
        nulls,
        arrowArray.buffers[1],
        arrowArray.length,
        arrowArray.null_count,
        isTime32);
  } else if (type->isShortDecimal()) {
    // Validate the format bitWidth.
    const auto bitWidth = parseDecimalBitWidthOrDefault(arrowSchema.format);
    if (bitWidth == 32) {
      return createShortDecimalVectorFromInt32Decimals(
          pool,
          type,
          nulls,
          static_cast<const int32_t*>(arrowArray.buffers[1]),
          arrowArray.length,
          arrowArray.null_count);
    }
    if (bitWidth == 64) {
      return createShortDecimalVector(
          pool,
          type,
          nulls,
          static_cast<const int64_t*>(arrowArray.buffers[1]),
          arrowArray.length,
          arrowArray.null_count,
          wrapInBufferView);
    }
    // Otherwise convert to 128.
    VELOX_USER_CHECK_EQ(
        bitWidth,
        128,
        "Unsupported decimal bitWidth {} for '{}'",
        bitWidth,
        arrowSchema.format);
    return createShortDecimalVectorFromLongDecimals(
        pool,
        type,
        nulls,
        static_cast<const int128_t*>(arrowArray.buffers[1]),
        arrowArray.length,
        arrowArray.null_count);
  } else if (type->isLongDecimal()) {
    // Validate that the format is actually 128.
    const int32_t bitWidth = parseDecimalBitWidthOrDefault(arrowSchema.format);
    VELOX_USER_CHECK_EQ(
        bitWidth,
        128,
        "Unsupported decimal bitWidth {} for '{}'",
        bitWidth,
        arrowSchema.format);
    return createLongDecimalVector(
        pool,
        type,
        nulls,
        static_cast<const int128_t*>(arrowArray.buffers[1]),
        arrowArray.length,
        arrowArray.null_count,
        wrapInBufferView);
  } else if (auto serde = getArrowHugeintSerde(type)) {
    VELOX_USER_CHECK_EQ(
        arrowArray.n_buffers,
        2,
        "Custom HUGEINT types expect two buffers as input.");
    auto output = AlignedBuffer::allocate<int128_t>(length, pool);
    auto* rawOutput = output->asMutable<int128_t>();
    const auto* rawInput = static_cast<const char*>(arrowArray.buffers[1]);
    for (vector_size_t i = 0; i < length; ++i) {
      if ((rows && (i >= rows->size() || !rows->isValid(i))) ||
          (nulls && bits::isBitNull(nulls->as<uint64_t>(), i))) {
        rawOutput[i] = 0;
        continue;
      }
      VELOX_USER_CHECK_NOT_NULL(rawInput);
      int128_t value;
      memcpy(&value, rawInput + i * sizeof(int128_t), sizeof(value));
      rawOutput[i] = serde->fromArrow(value);
    }
    return std::make_shared<FlatVector<int128_t>>(
        pool, type, nulls, length, std::move(output), std::vector<BufferPtr>{});
  } else if (type->isRow()) {
    // Row/structs.
    return createRowVector(
        pool,
        std::dynamic_pointer_cast<const RowType>(type),
        nulls,
        arrowSchema,
        arrowArray,
        isViewer,
        rows);
  } else if (type->isArray()) {
    return createArrayVector(
        pool,
        type,
        nulls,
        arrowSchema,
        arrowArray,
        isViewer,
        wrapInBufferView,
        rows);
  } else if (type->isMap()) {
    return createMapVector(
        pool,
        type,
        nulls,
        arrowSchema,
        arrowArray,
        isViewer,
        wrapInBufferView,
        rows);
  } else if (type->isPrimitiveType()) {
    // Other primitive types.

    // Wrap the values buffer into a Velox BufferView - zero-copy.
    VELOX_USER_CHECK_EQ(
        arrowArray.n_buffers,
        2,
        "Primitive types expect two buffers as input.");
    // BOOLEAN values are a bitmap, one bit per row.
    auto values = wrapInBufferView(
        arrowArray.buffers[1],
        type->isBoolean() ? bits::nbytes(arrowArray.length)
                          : arrowArray.length * type->cppSizeInBytes());

    return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
        createFlatVector,
        type->kind(),
        pool,
        type,
        nulls,
        arrowArray.length,
        values,
        arrowArray.null_count);
  } else {
    VELOX_FAIL(
        "Conversion of '{}' from Arrow not supported yet.", type->toString());
  }
}

VectorPtr importFromArrowImpl(
    ArrowSchema& arrowSchema,
    ArrowArray& arrowArray,
    memory::MemoryPool* pool,
    bool isViewer,
    const SelectivityVector* rows) {
  if (isViewer) {
    return importFromArrowImpl(
        arrowSchema,
        arrowArray,
        pool,
        isViewer,
        wrapInBufferViewAsViewer,
        rows);
  }

  // This Vector will take over the ownership of `arrowSchema` and `arrowArray`
  // by marking them as released and becoming responsible for calling the
  // release callbacks when use count reaches zero. These ArrowSchema object and
  // ArrowArray object will be co-owned by both the BufferVieweReleaser of the
  // nulls buffer and values buffer.
  std::shared_ptr<ArrowSchema> schemaReleaser(
      new ArrowSchema(arrowSchema), [](ArrowSchema* toDelete) {
        if (toDelete != nullptr) {
          if (toDelete->release != nullptr) {
            toDelete->release(toDelete);
          }
          delete toDelete;
        }
      });
  std::shared_ptr<ArrowArray> arrayReleaser(
      new ArrowArray(arrowArray), [](ArrowArray* toDelete) {
        if (toDelete != nullptr) {
          if (toDelete->release != nullptr) {
            toDelete->release(toDelete);
          }
          delete toDelete;
        }
      });
  // The releasers own the structures from here on, also if the import fails,
  // so mark the inputs released before importing from the copies.
  arrowSchema.release = nullptr;
  arrowArray.release = nullptr;

  return importFromArrowImpl(
      *schemaReleaser,
      *arrayReleaser,
      pool,
      /*isViewer=*/false,
      [&schemaReleaser, &arrayReleaser](const void* buffer, size_t length) {
        return wrapInBufferViewAsOwner(
            buffer, length, schemaReleaser, arrayReleaser);
      },
      rows);
}

} // namespace

VectorPtr importFromArrowAsViewer(
    const ArrowSchema& arrowSchema,
    const ArrowArray& arrowArray,
    memory::MemoryPool* pool) {
  return importFromArrowImpl(
      const_cast<ArrowSchema&>(arrowSchema),
      const_cast<ArrowArray&>(arrowArray),
      pool,
      true);
}

VectorPtr importFromArrowAsOwner(
    ArrowSchema& arrowSchema,
    ArrowArray& arrowArray,
    memory::MemoryPool* pool) {
  return importFromArrowImpl(arrowSchema, arrowArray, pool, false);
}

} // namespace facebook::velox
