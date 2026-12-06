/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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
#include "velox/dwio/nimble/stats/VectorizedStatistics.h"

#include <array>
#include <span>

#include <folly/Synchronized.h>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/FixedBitArray.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"

namespace facebook::nimble {

namespace {
constexpr static uint16_t kVectorizedStatsVersion = 0;

constexpr size_t kNumStatTypes{static_cast<size_t>(StatType::DEDUPLICATED) + 1};

// One slot per StatStreamType value.
constexpr size_t kNumStatStreamTypes{
    static_cast<size_t>(StatStreamType::DEDUPLICATED_LOGICAL_SIZE) + 1};
} // namespace

namespace detail {

// 'typedIndex' indexes the min/max streams of 'statType'.
struct StatNodeInfo {
  StatType statType;
  uint32_t typedIndex;
};

// Reads a stats section lazily: parses only its header, reads each stat stream
// in place through an encoding view, created on first use, and builds a node's
// statistics on first request. Thread-safe.
//
// Defined before the VectorizedFileStats constructors, which need the complete
// type to destroy 'lazyReader_' if they throw.
class LazyFileStatsReader {
 public:
  // Parses only the header of 'payload'. 'payloadHolder' keeps 'payload'
  // valid, or is null if the caller does.
  LazyFileStatsReader(
      std::string_view payload,
      std::shared_ptr<const void> payloadHolder,
      velox::TypePtr schema,
      velox::memory::MemoryPool& pool);

  // Returns the statistics of node 'nodeId', or null if the schema has no such
  // node. Builds them on first call. Throws on a corrupt section.
  const ColumnStatistics* columnStatistics(uint32_t nodeId) const;

  // Returns the logical size of node 'nodeId', or std::nullopt if the schema
  // has no such node. Builds no ColumnStatistics.
  std::optional<uint64_t> logicalSize(uint32_t nodeId) const;

 private:
  // What lookups build on first use.
  struct State {
    // Each created on first use, indexed by StatStreamType.
    std::array<std::unique_ptr<EncodingView>, kNumStatStreamTypes> streamViews;
    // Kind and typed index of each node, built on first use.
    std::vector<StatNodeInfo> nodes;
    // Each built on first request, indexed by node id.
    std::vector<std::unique_ptr<ColumnStatistics>> columnStats;
  };

  // The methods below read and fill the locked 'state'.

  // Built from 'schema_' on first call.
  const std::vector<StatNodeInfo>& nodes(State& state) const;

  // Creates on first call. Null if the section lacks the stream.
  template <typename T>
  const TypedEncodingView<T>* view(State& state, StatStreamType type) const;

  // Creates the stream's view on first use. Throws if 'index' is past the end.
  template <typename T>
  std::optional<T> valueAt(State& state, StatStreamType type, uint32_t index)
      const;

  // Reads statistic 'type' of 'nodeId', one that every node has: VALUE_COUNT,
  // NULL_COUNT, LOGICAL_SIZE or PHYSICAL_SIZE. Unlike valueAt(), throws if it
  // is absent, since only a corrupt file lacks one.
  uint64_t requiredStatAt(State& state, StatStreamType type, uint32_t nodeId)
      const;

  // Reads the entries at 'nodeId' and the min/max at 'node.typedIndex'.
  std::unique_ptr<ColumnStatistics> buildColumnStatistics(
      State& state,
      uint32_t nodeId,
      const StatNodeInfo& node) const;

  // Allocates the lookup structures of the views.
  velox::memory::MemoryPool* const pool_;
  // Gives each node its statistics kind.
  const velox::TypePtr schema_;
  // Keeps the section bytes valid. Declared before the views into them, so it
  // outlives them.
  const std::shared_ptr<const void> payloadHolder_;
  // Indexed by StatStreamType.
  std::array<std::optional<std::string_view>, kNumStatStreamTypes>
      streamPayloads_;
  // Filled by lookups, which hold its lock while they read or fill it.
  mutable folly::Synchronized<State> state_;
};

} // namespace detail

template <typename T>
void TypedVectorizedStatistic<T>::append(std::optional<T> value) {
  if (value.has_value()) {
    isValid_.emplace_back(true);
    values_.emplace_back(value.value());
  } else {
    isValid_.emplace_back(false);
  }
}

// Template specialization for string_view to properly store string data
// The base template would create dangling string_views when passed temporary
// strings, so we need to copy the string data to a persistent buffer.
template <>
inline void TypedVectorizedStatistic<std::string_view>::append(
    std::optional<std::string_view> value) {
  if (value.has_value()) {
    isValid_.emplace_back(true);
    // Copy the string data to a velox buffer so it persists
    const auto& sv = value.value();
    auto& buffer = stringBuffers_.emplace_back(
        velox::AlignedBuffer::allocate<char>(sv.size(), isValid_.pool()));
    std::memcpy(buffer->asMutable<char>(), sv.data(), sv.size());
    values_.emplace_back(std::string_view{buffer->as<char>(), sv.size()});
  } else {
    isValid_.emplace_back(false);
  }
}

template <typename T>
std::optional<T> TypedVectorizedStatistic<T>::valueAt(size_t idx) const {
  NIMBLE_CHECK(idx < isValid_.size());
  if (!isValid_[idx]) {
    return std::nullopt;
  }
  // Compact storage: values_ only contains valid entries.
  // Count how many valid entries exist before this index.
  size_t validIdx = 0;
  for (size_t i = 0; i < idx; ++i) {
    if (isValid_[i]) {
      ++validIdx;
    }
  }
  NIMBLE_CHECK(validIdx < values_.size());
  return values_[validIdx];
}

template <typename T>
std::string_view TypedVectorizedStatistic<T>::serialize(
    const EncodingSelectionPolicyCreator& encodingSelectionPolicyCreator,
    nimble::Buffer& buffer) {
  auto policy = std::unique_ptr<EncodingSelectionPolicy<T>>(
      static_cast<EncodingSelectionPolicy<T>*>(
          encodingSelectionPolicyCreator(TypeTraits<T>::dataType).release()));
  return EncodingFactory::encodeNullable<T>(
      std::move(policy), values_, isValid_, buffer);
}

template <typename T>
void TypedVectorizedStatistic<T>::deserializeFrom(
    std::string_view payload,
    velox::memory::MemoryPool& pool) {
  auto encoding = EncodingFactory().create(
      pool,
      payload,
      [&](uint32_t totalLength) {
        auto& buffer = stringBuffers_.emplace_back(
            velox::AlignedBuffer::allocate<char>(totalLength, &pool));
        return buffer->template asMutable<void>();
      },
      Encoding::Options{});
  NIMBLE_CHECK_NOT_NULL(encoding);
  const auto& rowCount = encoding->rowCount();
  velox::BufferPtr nullsBuffer =
      velox::allocateNulls(rowCount, &pool, velox::bits::kNull);
  auto nulls = nullsBuffer->asMutable<uint64_t>();

  // Create a temporary buffer to hold the materialized values
  std::vector<T> tempValues(rowCount);

  if (encoding->isNullable()) {
    uint32_t nonNullCount = encoding->materializeNullable(
        rowCount, tempValues.data(), [&]() { return nulls; });
    isValid_.resize(rowCount);
    // When all values are valid, materializeNullable doesn't populate the nulls
    // bitmap (it remains all zeros). We need to check the return value to
    // determine if all values are valid.
    if (nonNullCount == rowCount) {
      // All values are valid
      for (size_t i = 0; i < rowCount; ++i) {
        isValid_[i] = true;
      }
    } else {
      // Populate isValid_ from the nulls bitmap
      for (size_t i = 0; i < rowCount; ++i) {
        isValid_[i] = velox::bits::isBitSet(nulls, i);
      }
    }
  } else {
    encoding->materialize(rowCount, tempValues.data());
    // For non-nullable encodings, all values are valid
    isValid_.resize(rowCount, true);
  }

  // Copy valid values to values_ (compact storage)
  for (size_t i = 0; i < rowCount; ++i) {
    if (isValid_[i]) {
      values_.emplace_back(tempValues[i]);
    }
  }
}

// Template specialization for string_view to copy string data
// so it persists after encoding goes out of scope
template <>
inline void TypedVectorizedStatistic<std::string_view>::deserializeFrom(
    std::string_view payload,
    velox::memory::MemoryPool& pool) {
  auto encoding = EncodingFactory().create(
      pool,
      payload,
      [&](uint32_t totalLength) {
        auto& buffer = stringBuffers_.emplace_back(
            velox::AlignedBuffer::allocate<char>(totalLength, &pool));
        return buffer->template asMutable<void>();
      },
      Encoding::Options{});
  NIMBLE_CHECK_NOT_NULL(encoding);
  const auto rowCount = encoding->rowCount();
  velox::BufferPtr nullsBuffer =
      velox::allocateNulls(rowCount, &pool, velox::bits::kNull);
  auto nulls = nullsBuffer->asMutable<uint64_t>();

  // Create a temporary vector to hold the materialized string_views
  std::vector<std::string_view> tempValues(rowCount);

  if (encoding->isNullable()) {
    uint32_t nonNullCount = encoding->materializeNullable(
        rowCount, tempValues.data(), [&]() { return nulls; });
    isValid_.resize(rowCount);
    // When all values are valid, materializeNullable doesn't populate the nulls
    // bitmap. Check return value.
    if (nonNullCount == rowCount) {
      for (size_t i = 0; i < rowCount; ++i) {
        isValid_[i] = true;
      }
    } else {
      for (size_t i = 0; i < rowCount; ++i) {
        isValid_[i] = velox::bits::isBitSet(nulls, i);
      }
    }
  } else {
    encoding->materialize(rowCount, tempValues.data());
    isValid_.resize(rowCount, true);
  }

  // Copy valid string data to persistent buffers (compact storage)
  for (size_t i = 0; i < rowCount; ++i) {
    if (isValid_[i]) {
      // Copy string data to a persistent buffer
      const auto& sv = tempValues[i];
      auto& buffer = stringBuffers_.emplace_back(
          velox::AlignedBuffer::allocate<char>(sv.size(), &pool));
      std::memcpy(buffer->asMutable<char>(), sv.data(), sv.size());
      values_.emplace_back(std::string_view{buffer->as<char>(), sv.size()});
    }
  }
}

/* static */ std::unique_ptr<VectorizedStatistic> VectorizedStatistic::create(
    StatStreamType streamType,
    velox::memory::MemoryPool* pool) {
  std::unique_ptr<VectorizedStatistic> stat;
  switch (streamType) {
    case StatStreamType::VALUE_COUNT:
    case StatStreamType::NULL_COUNT:
    case StatStreamType::LOGICAL_SIZE:
    case StatStreamType::PHYSICAL_SIZE:
    case StatStreamType::DEDUPLICATED_VALUE_COUNT:
    case StatStreamType::DEDUPLICATED_LOGICAL_SIZE: {
      stat = std::make_unique<TypedVectorizedStatistic<uint64_t>>(pool);
      break;
    }
    case StatStreamType::INTEGRAL_MIN:
    case StatStreamType::INTEGRAL_MAX: {
      stat = std::make_unique<TypedVectorizedStatistic<int64_t>>(pool);
      break;
    }
    case StatStreamType::FLOATING_POINT_MIN:
    case StatStreamType::FLOATING_POINT_MAX: {
      stat = std::make_unique<TypedVectorizedStatistic<double>>(pool);
      break;
    }
    case StatStreamType::STRING_MIN:
    case StatStreamType::STRING_MAX: {
      stat = std::make_unique<TypedVectorizedStatistic<std::string_view>>(pool);
      break;
    }
    default:
      return nullptr;
  }
  if (stat) {
    stat->type_ = streamType;
  }
  return stat;
}

// Explicit template instantiations for TypedVectorizedStatistic
template class TypedVectorizedStatistic<uint64_t>;
template class TypedVectorizedStatistic<int64_t>;
template class TypedVectorizedStatistic<double>;
template class TypedVectorizedStatistic<std::string_view>;

std::vector<StatStreamType> VectorizedFileStats::collateStatStreamTypes(
    const std::vector<ColumnStatistics*>& columnStats) {
  // All column stats have default stats (valueCount, nullCount, etc.)
  if (!columnStats.empty()) {
    statTypes_.insert(StatType::DEFAULT);
  }
  for (auto& stat : columnStats) {
    auto statType = stat->getType();
    statTypes_.insert(statType);
  }
  return getStatStreamTypes();
}

std::vector<StatStreamType> VectorizedFileStats::getStatStreamTypes() const {
  std::vector<StatStreamType> statStreamTypes;
  for (auto& statType : statTypes_) {
    switch (statType) {
      case StatType::DEFAULT:
        statStreamTypes.push_back(StatStreamType::VALUE_COUNT);
        statStreamTypes.push_back(StatStreamType::NULL_COUNT);
        statStreamTypes.push_back(StatStreamType::LOGICAL_SIZE);
        statStreamTypes.push_back(StatStreamType::PHYSICAL_SIZE);
        break;
      case StatType::STRING:
        statStreamTypes.push_back(StatStreamType::STRING_MIN);
        statStreamTypes.push_back(StatStreamType::STRING_MAX);
        break;
      case StatType::INTEGRAL:
        statStreamTypes.push_back(StatStreamType::INTEGRAL_MIN);
        statStreamTypes.push_back(StatStreamType::INTEGRAL_MAX);
        break;
      case StatType::FLOATING_POINT:
        statStreamTypes.push_back(StatStreamType::FLOATING_POINT_MIN);
        statStreamTypes.push_back(StatStreamType::FLOATING_POINT_MAX);
        break;
      case StatType::DEDUPLICATED:
        statStreamTypes.push_back(StatStreamType::DEDUPLICATED_VALUE_COUNT);
        statStreamTypes.push_back(StatStreamType::DEDUPLICATED_LOGICAL_SIZE);
        break;
      default:
        NIMBLE_UNSUPPORTED(
            fmt::format(
                "Unsupported stat type: {}.", static_cast<uint8_t>(statType)));
    }
  }
  return statStreamTypes;
}

void VectorizedFileStats::createVectorizedStats(
    const std::vector<ColumnStatistics*>& columnStats,
    velox::memory::MemoryPool* pool) {
  auto statStreamTypes = collateStatStreamTypes(columnStats);

  for (auto statStreamType : statStreamTypes) {
    statStreams_.emplace(
        statStreamType, VectorizedStatistic::create(statStreamType, pool));
  }

  for (const auto& columnStat : columnStats) {
    addColumnStat(columnStat);
  }
}

VectorizedFileStats::VectorizedFileStats(
    const std::vector<ColumnStatistics*>& columnStats,
    velox::memory::MemoryPool* pool,
    VectorizedFileStats::Options options)
    : options_{options} {
  createVectorizedStats(columnStats, pool);
}

namespace {
// A value over the limit is dropped rather than truncated, as in DWRF: an
// absent bound is unknown to readers, while a truncated max would no longer be
// an upper bound.
std::optional<std::string_view> applyStringLengthLimit(
    std::string_view value,
    uint32_t lengthLimit) {
  if (value.size() > lengthLimit) {
    return std::nullopt;
  }
  return value;
}
} // namespace

void VectorizedFileStats::addColumnStat(ColumnStatistics* stat) {
  // All column statistics have the base DEFAULT stats
  statStreams_.at(StatStreamType::VALUE_COUNT)
      ->as<DefaultVectorizedStatistics>()
      ->append(stat->getValueCount());
  statStreams_.at(StatStreamType::NULL_COUNT)
      ->as<DefaultVectorizedStatistics>()
      ->append(stat->getNullCount());
  statStreams_.at(StatStreamType::LOGICAL_SIZE)
      ->as<DefaultVectorizedStatistics>()
      ->append(stat->getLogicalSize());
  statStreams_.at(StatStreamType::PHYSICAL_SIZE)
      ->as<DefaultVectorizedStatistics>()
      ->append(stat->getPhysicalSize());

  // Add type-specific stats
  switch (stat->getType()) {
    case StatType::DEFAULT: {
      break;
    }
    case StatType::STRING: {
      auto stringColumnStat = stat->as<StringStatistics>();
      const auto min = stringColumnStat->getMin();
      const auto max = stringColumnStat->getMax();
      statStreams_.at(StatStreamType::STRING_MIN)
          ->as<StringVectorizedStatistics>()
          ->append(
              min.has_value() ? applyStringLengthLimit(
                                    *min, options_.stringStatsLengthLimit)
                              : std::nullopt);
      statStreams_.at(StatStreamType::STRING_MAX)
          ->as<StringVectorizedStatistics>()
          ->append(
              max.has_value() ? applyStringLengthLimit(
                                    *max, options_.stringStatsLengthLimit)
                              : std::nullopt);
      break;
    }
    case StatType::INTEGRAL: {
      auto integralColumnStat = stat->as<IntegralStatistics>();
      statStreams_.at(StatStreamType::INTEGRAL_MIN)
          ->as<IntegralVectorizedStatistics>()
          ->append(integralColumnStat->getMin());
      statStreams_.at(StatStreamType::INTEGRAL_MAX)
          ->as<IntegralVectorizedStatistics>()
          ->append(integralColumnStat->getMax());
      break;
    }
    case StatType::FLOATING_POINT: {
      auto floatingPointColumnStat = stat->as<FloatingPointStatistics>();
      statStreams_.at(StatStreamType::FLOATING_POINT_MIN)
          ->as<FloatingPointVectorizedStatistics>()
          ->append(floatingPointColumnStat->getMin());
      statStreams_.at(StatStreamType::FLOATING_POINT_MAX)
          ->as<FloatingPointVectorizedStatistics>()
          ->append(floatingPointColumnStat->getMax());
      break;
    }
    case StatType::DEDUPLICATED: {
      auto deduplicatedColumnStat = stat->as<DeduplicatedColumnStatistics>();
      statStreams_.at(StatStreamType::DEDUPLICATED_VALUE_COUNT)
          ->as<DefaultVectorizedStatistics>()
          ->append(deduplicatedColumnStat->getDedupedCount());
      statStreams_.at(StatStreamType::DEDUPLICATED_LOGICAL_SIZE)
          ->as<DefaultVectorizedStatistics>()
          ->append(deduplicatedColumnStat->getDedupedLogicalSize());

      break;
    }
    default:
      NIMBLE_UNSUPPORTED(
          fmt::format(
              "Unsupported stat type: {}.",
              static_cast<uint8_t>(stat->getType())));
  }
}

// VectorizedFileStats layout
// version: 1 bytes
// stat stream type section:
//   - 1 byte count (uint8_t)
//   - 1 byte bitWidth
//   - packed bits (ceil(count * bitWidth / 8) + 7 bytes slop)
// lengths encoding flag: 1 byte (0 = unencoded)
// stat stream lengths: 8 bytes each, one per stat stream type
// stat streams: independent encodings
std::string_view VectorizedFileStats::serialize(nimble::Buffer& buffer) {
  NIMBLE_CHECK_NULL(
      lazyReader_,
      "serialize() must not use a lazily deserialized VectorizedFileStats");

  uint64_t totalLength = 0;
  // add version
  totalLength += sizeof(uint16_t);

  // Calculate bit width needed for stat stream types
  // StatStreamType values are 0-11, so 4 bits is enough
  constexpr int kStatStreamTypeBitWidth = 4;
  const auto statStreamCount = static_cast<uint8_t>(statStreams_.size());

  // stat stream type section layout:
  // 1 byte count + 1 byte bitWidth + FixedBitArray::bufferSize(count, bitWidth)
  // + 1 byte encoding flag + 8 bytes per length
  totalLength += sizeof(uint8_t) + sizeof(uint8_t) +
      FixedBitArray::bufferSize(statStreamCount, kStatStreamTypeBitWidth) +
      sizeof(uint8_t) + statStreams_.size() * sizeof(uint64_t);

  // Encodes stat streams using metadata defaults.
  const EncodingSelectionPolicyCreator encodingSelectionPolicyCreator =
      [encodingFactory =
           ManualEncodingSelectionPolicyFactory::createForMetadata()](
          DataType dataType) -> std::unique_ptr<EncodingSelectionPolicyBase> {
    return encodingFactory.createPolicy(dataType);
  };

  // Serialize each stat stream
  std::vector<std::string_view> encodedStatStreams{};
  for (auto& statStream : statStreams_) {
    auto encoded =
        statStream.second->serialize(encodingSelectionPolicyCreator, buffer);
    encodedStatStreams.push_back(encoded);
    totalLength += encoded.size();
  }
  auto writeBuf = buffer.reserve(totalLength);
  auto pos = writeBuf;
  encoding::write<uint16_t>(kVectorizedStatsVersion, pos);

  // Write stat stream types header
  encoding::write<uint8_t>(statStreamCount, pos);
  encoding::write<uint8_t>(kStatStreamTypeBitWidth, pos);

  // Write packed stat stream types using FixedBitArray
  auto fbaDataSize =
      FixedBitArray::bufferSize(statStreamCount, kStatStreamTypeBitWidth);
  std::memset(pos, 0, fbaDataSize);
  FixedBitArray fba(pos, kStatStreamTypeBitWidth);
  uint8_t idx = 0;
  for (auto& statStream : statStreams_) {
    fba.set(idx++, static_cast<uint8_t>(statStream.first));
  }
  pos += fbaDataSize;

  // Write the byte for whether the stat stream lengths are fixed bit width
  // encoded. (It's not always worth encoding the lengths).
  encoding::write<uint8_t>(0, pos);

  for (auto& encodedStat : encodedStatStreams) {
    encoding::writeUint64(encodedStat.size(), pos);
  }

  // Stat streams
  for (auto& encodedStat : encodedStatStreams) {
    std::memcpy(pos, encodedStat.data(), encodedStat.size());
    pos += encodedStat.size();
  }
  NIMBLE_CHECK_EQ(pos - writeBuf, totalLength);
  return std::string_view{writeBuf, totalLength};
}

/* static */ std::unique_ptr<VectorizedFileStats>
VectorizedFileStats::deserialize(
    const std::string_view payload,
    velox::memory::MemoryPool& pool) {
  auto pos = payload.data();
  auto totalLength = payload.size();

  auto version = encoding::read<uint16_t>(pos);
  NIMBLE_CHECK_EQ(version, kVectorizedStatsVersion);

  std::vector<StatStreamType> statStreamTypes;
  auto count = encoding::read<uint8_t>(pos);
  auto bitWidth = encoding::read<uint8_t>(pos);
  auto fbaDataSize = FixedBitArray::bufferSize(count, bitWidth);
  FixedBitArray fba(const_cast<char*>(pos), bitWidth);
  statStreamTypes.reserve(count);
  for (uint8_t i = 0; i < count; ++i) {
    statStreamTypes.push_back(static_cast<StatStreamType>(fba.get(i)));
  }
  pos += fbaDataSize;

  const auto statStreamCount = statStreamTypes.size();

  // Read the encoding flag byte (currently always 0 = unencoded)
  auto lengthsEncoded = encoding::read<uint8_t>(pos);
  NIMBLE_CHECK_EQ(lengthsEncoded, 0, "Encoded lengths not yet supported");

  std::vector<uint64_t> streamLengths;
  while (streamLengths.size() < statStreamCount) {
    streamLengths.push_back(encoding::readUint64(pos));
  }
  return std::unique_ptr<VectorizedFileStats>(new VectorizedFileStats(
      statStreamTypes,
      streamLengths,
      std::string_view{pos, totalLength - (pos - payload.data())},
      pool));
}

VectorizedFileStats::VectorizedFileStats(
    const std::vector<StatStreamType>& streamTypes,
    const std::vector<uint64_t>& streamLengths,
    std::string_view statStreams,
    velox::memory::MemoryPool& pool) {
  NIMBLE_CHECK_EQ(streamTypes.size(), streamLengths.size());
  auto pos = statStreams.data();
  for (size_t i = 0; i < streamTypes.size(); ++i) {
    if (auto vectorizedStat = deserializeVectorizedStatistic(
            streamTypes[i], std::string_view{pos, streamLengths[i]}, pool)) {
      statStreams_.emplace(streamTypes[i], std::move(vectorizedStat));
      switch (streamTypes[i]) {
        case StatStreamType::VALUE_COUNT:
        case StatStreamType::NULL_COUNT:
        case StatStreamType::LOGICAL_SIZE:
        case StatStreamType::PHYSICAL_SIZE:
          statTypes_.insert(StatType::DEFAULT);
          break;
        case StatStreamType::INTEGRAL_MIN:
        case StatStreamType::INTEGRAL_MAX:
          statTypes_.insert(StatType::INTEGRAL);
          break;
        case StatStreamType::FLOATING_POINT_MIN:
        case StatStreamType::FLOATING_POINT_MAX:
          statTypes_.insert(StatType::FLOATING_POINT);
          break;
        case StatStreamType::STRING_MIN:
        case StatStreamType::STRING_MAX:
          statTypes_.insert(StatType::STRING);
          break;
        case StatStreamType::DEDUPLICATED_VALUE_COUNT:
        case StatStreamType::DEDUPLICATED_LOGICAL_SIZE:
          statTypes_.insert(StatType::DEDUPLICATED);
          break;
      }
    }
    pos += streamLengths[i];
  }
}

std::unique_ptr<VectorizedStatistic>
VectorizedFileStats::deserializeVectorizedStatistic(
    StatStreamType streamType,
    std::string_view payload,
    velox::memory::MemoryPool& pool) {
  auto stat = VectorizedStatistic::create(streamType, &pool);
  if (UNLIKELY(!stat)) {
    LOG(INFO) << "Ignoring unrecognized stat type: "
              << static_cast<uint8_t>(streamType);
    return stat;
  }
  stat->deserializeFrom(payload, pool);
  return stat;
}

struct SchemaInfo {
  std::vector<uint32_t> flatmapNodeIds;
  std::vector<uint32_t> hybridFlatMapNodeIds;
  std::vector<uint32_t> slidingWindowMapNodeIds;
  std::vector<uint32_t> arrayWithOffsetsNodeIds;

  bool isFlatmapNode(uint32_t nodeId) const {
    return std::find(flatmapNodeIds.begin(), flatmapNodeIds.end(), nodeId) !=
        flatmapNodeIds.end();
  }

  bool isHybridFlatMapNode(uint32_t nodeId) const {
    return std::find(
               hybridFlatMapNodeIds.begin(),
               hybridFlatMapNodeIds.end(),
               nodeId) != hybridFlatMapNodeIds.end();
  }

  bool isSlidingWindowMapNode(uint32_t nodeId) const {
    return std::find(
               slidingWindowMapNodeIds.begin(),
               slidingWindowMapNodeIds.end(),
               nodeId) != slidingWindowMapNodeIds.end();
  }

  bool isArrayWithOffsetsNode(uint32_t nodeId) const {
    return std::find(
               arrayWithOffsetsNodeIds.begin(),
               arrayWithOffsetsNodeIds.end(),
               nodeId) != arrayWithOffsetsNodeIds.end();
  }
};

namespace {

void populateSchemaInfo(
    const velox::TypePtr& schema,
    const std::shared_ptr<const nimble::Type>& nimbleType,
    uint32_t& nodeId,
    SchemaInfo& schemaInfo) {
  uint32_t currentNodeId = nodeId++;

  switch (schema->kind()) {
    case velox::TypeKind::TINYINT:
    case velox::TypeKind::SMALLINT:
    case velox::TypeKind::INTEGER:
    case velox::TypeKind::BIGINT:
    case velox::TypeKind::REAL:
    case velox::TypeKind::DOUBLE:
    case velox::TypeKind::VARCHAR:
    case velox::TypeKind::VARBINARY:
    case velox::TypeKind::BOOLEAN:
    case velox::TypeKind::TIMESTAMP:
      break;

    case velox::TypeKind::ROW: {
      auto childCount = schema->size();
      for (size_t i = 0; i < childCount; ++i) {
        populateSchemaInfo(
            schema->childAt(i),
            nimbleType->asRow().childAt(i),
            nodeId,
            schemaInfo);
      }
      break;
    }

    case velox::TypeKind::ARRAY: {
      if (nimbleType->isArrayWithOffsets()) {
        schemaInfo.arrayWithOffsetsNodeIds.push_back(currentNodeId);
        populateSchemaInfo(
            schema->childAt(0),
            nimbleType->asArrayWithOffsets().elements(),
            nodeId,
            schemaInfo);
      } else if (nimbleType->isSlidingWindowArray()) {
        populateSchemaInfo(
            schema->childAt(0),
            nimbleType->asSlidingWindowArray().elements(),
            nodeId,
            schemaInfo);
      } else {
        populateSchemaInfo(
            schema->childAt(0),
            nimbleType->asArray().elements(),
            nodeId,
            schemaInfo);
      }
      break;
    }

    case velox::TypeKind::MAP: {
      if (nimbleType->isFlatMap()) {
        schemaInfo.flatmapNodeIds.push_back(currentNodeId);
      } else if (nimbleType->isHybridFlatMap()) {
        schemaInfo.hybridFlatMapNodeIds.push_back(currentNodeId);
      } else if (nimbleType->isSlidingWindowMap()) {
        schemaInfo.slidingWindowMapNodeIds.push_back(currentNodeId);
        const auto& slidingWindowMap = nimbleType->asSlidingWindowMap();
        populateSchemaInfo(
            schema->childAt(0), slidingWindowMap.keys(), nodeId, schemaInfo);
        populateSchemaInfo(
            schema->childAt(1), slidingWindowMap.values(), nodeId, schemaInfo);
      } else {
        const auto& map = nimbleType->asMap();
        populateSchemaInfo(schema->childAt(0), map.keys(), nodeId, schemaInfo);
        populateSchemaInfo(
            schema->childAt(1), map.values(), nodeId, schemaInfo);
      }
      break;
    }

    default:
      NIMBLE_UNSUPPORTED(
          fmt::format("Unsupported schema kind: {}.", schema->kind()));
  }
}

SchemaInfo getSchemaInfo(
    const velox::TypePtr& schema,
    const std::shared_ptr<const nimble::Type>& nimbleType) {
  SchemaInfo schemaInfo;
  uint32_t nodeId = 0;
  populateSchemaInfo(schema, nimbleType, nodeId, schemaInfo);
  return schemaInfo;
}

void traverseSchema(
    const velox::TypePtr& schema,
    const SchemaInfo& schemaInfo,
    const std::map<StatStreamType, std::unique_ptr<VectorizedStatistic>>&
        statStreams,
    std::unordered_map<StatType, size_t>& statTypeCounts,
    std::vector<std::unique_ptr<ColumnStatistics>>& columnStats) {
  auto statIdx = columnStats.size();
  auto valueCount = statStreams.at(StatStreamType::VALUE_COUNT)
                        ->as<DefaultVectorizedStatistics>()
                        ->valueAt(statIdx);
  auto nullCount = statStreams.at(StatStreamType::NULL_COUNT)
                       ->as<DefaultVectorizedStatistics>()
                       ->valueAt(statIdx);
  auto logicalSize = statStreams.at(StatStreamType::LOGICAL_SIZE)
                         ->as<DefaultVectorizedStatistics>()
                         ->valueAt(statIdx);
  auto physicalSize = statStreams.at(StatStreamType::PHYSICAL_SIZE)
                          ->as<DefaultVectorizedStatistics>()
                          ->valueAt(statIdx);
  NIMBLE_CHECK(valueCount.has_value());
  NIMBLE_CHECK(nullCount.has_value());
  NIMBLE_CHECK(logicalSize.has_value());
  NIMBLE_CHECK(physicalSize.has_value());
  switch (schema->kind()) {
    case velox::TypeKind::TINYINT:
    case velox::TypeKind::SMALLINT:
    case velox::TypeKind::INTEGER:
    case velox::TypeKind::BIGINT: {
      auto [intStatCountIter, _] =
          statTypeCounts.emplace(StatType::INTEGRAL, 0);
      auto intStatIdx = (intStatCountIter->second)++;
      auto integralMinStatIter = statStreams.find(StatStreamType::INTEGRAL_MIN);
      auto integralMaxStatIter = statStreams.find(StatStreamType::INTEGRAL_MAX);
      columnStats.emplace_back(
          std::make_unique<IntegralStatistics>(
              valueCount.value(),
              nullCount.value(),
              logicalSize.value(),
              physicalSize.value(),
              integralMinStatIter == statStreams.end()
                  ? std::nullopt
                  : integralMinStatIter->second
                        ->as<IntegralVectorizedStatistics>()
                        ->valueAt(intStatIdx),
              integralMinStatIter == statStreams.end()
                  ? std::nullopt
                  : integralMaxStatIter->second
                        ->as<IntegralVectorizedStatistics>()
                        ->valueAt(intStatIdx)));
      break;
    }
    case velox::TypeKind::REAL:
    case velox::TypeKind::DOUBLE: {
      auto [floatStatCountIter, _] =
          statTypeCounts.emplace(StatType::FLOATING_POINT, 0);
      auto floatStatIdx = (floatStatCountIter->second)++;
      auto floatMinStatIter =
          statStreams.find(StatStreamType::FLOATING_POINT_MIN);
      auto floatMaxStatIter =
          statStreams.find(StatStreamType::FLOATING_POINT_MAX);
      columnStats.emplace_back(
          std::make_unique<FloatingPointStatistics>(
              valueCount.value(),
              nullCount.value(),
              logicalSize.value(),
              physicalSize.value(),
              floatMinStatIter == statStreams.end()
                  ? std::nullopt
                  : floatMinStatIter->second
                        ->as<FloatingPointVectorizedStatistics>()
                        ->valueAt(floatStatIdx),
              floatMaxStatIter == statStreams.end()
                  ? std::nullopt
                  : floatMaxStatIter->second
                        ->as<FloatingPointVectorizedStatistics>()
                        ->valueAt(floatStatIdx)));
      break;
    }
    case velox::TypeKind::VARCHAR:
    case velox::TypeKind::VARBINARY: {
      auto [stringStatCountIter, _] =
          statTypeCounts.emplace(StatType::STRING, 0);
      auto stringStatIdx = (stringStatCountIter->second)++;
      auto stringMinStatIter = statStreams.find(StatStreamType::STRING_MIN);
      auto stringMaxStatIter = statStreams.find(StatStreamType::STRING_MAX);
      auto toOptionalString =
          [](std::optional<std::string_view> sv) -> std::optional<std::string> {
        if (sv.has_value()) {
          return std::string(sv.value());
        }
        return std::nullopt;
      };
      columnStats.emplace_back(
          std::make_unique<StringStatistics>(
              valueCount.value(),
              nullCount.value(),
              logicalSize.value(),
              physicalSize.value(),
              stringMinStatIter == statStreams.end()
                  ? std::nullopt
                  : toOptionalString(stringMinStatIter->second
                                         ->as<StringVectorizedStatistics>()
                                         ->valueAt(stringStatIdx)),
              stringMaxStatIter == statStreams.end()
                  ? std::nullopt
                  : toOptionalString(stringMaxStatIter->second
                                         ->as<StringVectorizedStatistics>()
                                         ->valueAt(stringStatIdx))));
      break;
    }
    case velox::TypeKind::BOOLEAN:
    case velox::TypeKind::TIMESTAMP: {
      columnStats.emplace_back(
          std::make_unique<ColumnStatistics>(
              valueCount.value(),
              nullCount.value(),
              logicalSize.value(),
              physicalSize.value()));
      break;
    }
    case velox::TypeKind::ROW: {
      columnStats.emplace_back(
          std::make_unique<ColumnStatistics>(
              valueCount.value(),
              nullCount.value(),
              logicalSize.value(),
              physicalSize.value()));
      auto childCount = schema->size();
      for (size_t i = 0; i < childCount; ++i) {
        traverseSchema(
            schema->childAt(i),
            schemaInfo,
            statStreams,
            statTypeCounts,
            columnStats);
      }
      break;
    }
    case velox::TypeKind::ARRAY: {
      columnStats.emplace_back(
          std::make_unique<ColumnStatistics>(
              valueCount.value(),
              nullCount.value(),
              logicalSize.value(),
              physicalSize.value()));
      traverseSchema(
          schema->childAt(0),
          schemaInfo,
          statStreams,
          statTypeCounts,
          columnStats);
      break;
    }
    case velox::TypeKind::MAP: {
      columnStats.emplace_back(
          std::make_unique<ColumnStatistics>(
              valueCount.value(),
              nullCount.value(),
              logicalSize.value(),
              physicalSize.value()));
      traverseSchema(
          schema->childAt(0),
          schemaInfo,
          statStreams,
          statTypeCounts,
          columnStats);
      traverseSchema(
          schema->childAt(1),
          schemaInfo,
          statStreams,
          statTypeCounts,
          columnStats);
      break;
    }
    default: {
      NIMBLE_UNSUPPORTED(
          fmt::format("Unsupported schema kind: {}.", schema->kind()));
    }
  }
}

} // namespace

std::vector<std::unique_ptr<ColumnStatistics>>
VectorizedFileStats::toColumnStatistics(
    const velox::TypePtr& schema,
    const std::shared_ptr<const nimble::Type>& nimbleType) {
  NIMBLE_CHECK_NULL(
      lazyReader_,
      "toColumnStatistics() must not use a lazily deserialized "
      "VectorizedFileStats");

  std::vector<std::unique_ptr<ColumnStatistics>> columnStats;
  std::unordered_map<StatType, size_t> statTypeCounts;
  auto schemaInfo = getSchemaInfo(schema, nimbleType);
  traverseSchema(schema, schemaInfo, statStreams_, statTypeCounts, columnStats);
  return columnStats;
}

namespace {

// Must produce the node order and kinds of traverseSchema().
void appendNodes(
    const velox::Type& type,
    std::array<uint32_t, kNumStatTypes>& numTypedNodes,
    std::vector<detail::StatNodeInfo>& nodes) {
  const auto appendTyped = [&](StatType statType) {
    nodes.push_back({statType, numTypedNodes[static_cast<size_t>(statType)]++});
  };
  switch (type.kind()) {
    case velox::TypeKind::TINYINT:
    case velox::TypeKind::SMALLINT:
    case velox::TypeKind::INTEGER:
    case velox::TypeKind::BIGINT:
      appendTyped(StatType::INTEGRAL);
      break;
    case velox::TypeKind::REAL:
    case velox::TypeKind::DOUBLE:
      appendTyped(StatType::FLOATING_POINT);
      break;
    case velox::TypeKind::VARCHAR:
    case velox::TypeKind::VARBINARY:
      appendTyped(StatType::STRING);
      break;
    case velox::TypeKind::BOOLEAN:
    case velox::TypeKind::TIMESTAMP:
      nodes.push_back({StatType::DEFAULT, 0});
      break;
    case velox::TypeKind::ROW:
    case velox::TypeKind::ARRAY:
    case velox::TypeKind::MAP:
      nodes.push_back({StatType::DEFAULT, 0});
      for (uint32_t i = 0; i < type.size(); ++i) {
        appendNodes(*type.childAt(i), numTypedNodes, nodes);
      }
      break;
    case velox::TypeKind::HUGEINT:
    case velox::TypeKind::UNKNOWN:
    case velox::TypeKind::FUNCTION:
    case velox::TypeKind::OPAQUE:
    case velox::TypeKind::INVALID:
    default:
      NIMBLE_UNSUPPORTED("Unsupported schema kind: {}.", type.kind());
  }
}

} // namespace

detail::LazyFileStatsReader::LazyFileStatsReader(
    std::string_view payload,
    std::shared_ptr<const void> payloadHolder,
    velox::TypePtr schema,
    velox::memory::MemoryPool& pool)
    : pool_{&pool},
      schema_{std::move(schema)},
      payloadHolder_{std::move(payloadHolder)} {
  // Same layout as the eager VectorizedFileStats::deserialize() reads.
  constexpr uint64_t kFixedHeaderSize{sizeof(uint16_t) + 2 * sizeof(uint8_t)};
  NIMBLE_CHECK_FILE_GE(
      payload.size(),
      kFixedHeaderSize,
      "Vectorized stats section is too small");

  const auto* pos = payload.data();
  const auto version = encoding::read<uint16_t>(pos);
  NIMBLE_CHECK_FILE_EQ(
      version, kVectorizedStatsVersion, "Unsupported vectorized stats version");
  const auto streamCount = encoding::read<uint8_t>(pos);
  const auto bitWidth = encoding::read<uint8_t>(pos);
  const auto streamTypesSize = FixedBitArray::bufferSize(streamCount, bitWidth);
  const uint64_t headerSize{
      kFixedHeaderSize + streamTypesSize + sizeof(uint8_t) +
      streamCount * sizeof(uint64_t)};
  NIMBLE_CHECK_FILE_LE(
      headerSize,
      payload.size(),
      "Vectorized stats header overflows the section");
  FixedBitArray streamTypes(const_cast<char*>(pos), bitWidth);
  pos += streamTypesSize;
  const auto lengthsEncoded = encoding::read<uint8_t>(pos);
  NIMBLE_CHECK_FILE_EQ(
      lengthsEncoded, 0, "Encoded vectorized stats lengths are not supported");

  uint64_t offset{headerSize};
  for (uint8_t i = 0; i < streamCount; ++i) {
    const auto length = encoding::readUint64(pos);
    NIMBLE_CHECK_FILE_LE(
        length,
        payload.size() - offset,
        "Vectorized stats stream overflows the section");
    const auto type = streamTypes.get(i);

    // Keeps the first stream of a type, as the eager deserialize() does.
    if (type < kNumStatStreamTypes && !streamPayloads_[type].has_value()) {
      streamPayloads_[type] = payload.substr(offset, length);
    }
    offset += length;
  }
}

const std::vector<detail::StatNodeInfo>& detail::LazyFileStatsReader::nodes(
    State& state) const {
  if (state.nodes.empty()) {
    // Builds into a local, so a throw leaves 'state.nodes' empty for a retry.
    std::vector<detail::StatNodeInfo> nodes;
    std::array<uint32_t, kNumStatTypes> numTypedNodes{};
    appendNodes(*schema_, numTypedNodes, nodes);
    state.nodes = std::move(nodes);
  }
  return state.nodes;
}

template <typename T>
const TypedEncodingView<T>* detail::LazyFileStatsReader::view(
    State& state,
    StatStreamType type) const {
  const auto index = static_cast<size_t>(type);
  auto& view = state.streamViews[index];
  if (view == nullptr && streamPayloads_[index].has_value()) {
    const auto payload = *streamPayloads_[index];
    NIMBLE_CHECK_FILE_GE(
        payload.size(),
        EncodingPrefix::kFixedPrefixSize,
        "Stat stream is too small");
    NIMBLE_CHECK_FILE_EQ(
        EncodingPrefix::dataType(payload),
        TypeTraits<T>::dataType,
        "Stat stream has an unexpected data type");

    // Caches the lookup structures, since the row-size estimate reads an entry
    // of the same stream for each projected column. A throw leaves 'view'
    // empty for a retry.
    view = detail::createTypedEncodingView<T>(
        payload, pool_, Encoding::Options{.cacheEncodingView = true});
  }
  if (view == nullptr) {
    return nullptr;
  }

  // Debug only: a dynamic_cast per lookup is too costly.
  NIMBLE_DCHECK_NOT_NULL(
      dynamic_cast<const TypedEncodingView<T>*>(view.get()),
      "Stat stream value type mismatch");
  return static_cast<const TypedEncodingView<T>*>(view.get());
}

template <typename T>
std::optional<T> detail::LazyFileStatsReader::valueAt(
    State& state,
    StatStreamType type,
    uint32_t index) const {
  const auto* view = this->view<T>(state, type);
  if (view == nullptr) {
    return std::nullopt;
  }
  NIMBLE_CHECK_FILE_LT(
      index,
      view->rowCount(),
      "Stat stream has fewer entries than the schema has nodes");
  typename TypeTraits<T>::physicalType value;
  const auto numNonNulls = view->read(
      std::span<const uint32_t>{&index, 1},
      /*setNull=*/[](uint32_t /*outputIndex*/) {},
      /*addStringBuffer=*/nullptr,
      &value);
  if (numNonNulls == 0) {
    return std::nullopt;
  }
  return detail::castFromPhysicalType<T>(value);
}

uint64_t detail::LazyFileStatsReader::requiredStatAt(
    State& state,
    StatStreamType type,
    uint32_t nodeId) const {
  const auto value = valueAt<uint64_t>(state, type, nodeId);
  NIMBLE_CHECK_FILE(
      value.has_value(),
      "Vectorized stats lack a required statistic: stream type {}, node {}",
      static_cast<uint32_t>(type),
      nodeId);
  return *value;
}

std::unique_ptr<ColumnStatistics>
detail::LazyFileStatsReader::buildColumnStatistics(
    State& state,
    uint32_t nodeId,
    const detail::StatNodeInfo& node) const {
  const auto valueCount =
      requiredStatAt(state, StatStreamType::VALUE_COUNT, nodeId);
  const auto nullCount =
      requiredStatAt(state, StatStreamType::NULL_COUNT, nodeId);
  const auto logicalSize =
      requiredStatAt(state, StatStreamType::LOGICAL_SIZE, nodeId);
  const auto physicalSize =
      requiredStatAt(state, StatStreamType::PHYSICAL_SIZE, nodeId);
  switch (node.statType) {
    case StatType::INTEGRAL:
      return std::make_unique<IntegralStatistics>(
          valueCount,
          nullCount,
          logicalSize,
          physicalSize,
          valueAt<int64_t>(
              state, StatStreamType::INTEGRAL_MIN, node.typedIndex),
          valueAt<int64_t>(
              state, StatStreamType::INTEGRAL_MAX, node.typedIndex));
    case StatType::FLOATING_POINT:
      return std::make_unique<FloatingPointStatistics>(
          valueCount,
          nullCount,
          logicalSize,
          physicalSize,
          valueAt<double>(
              state, StatStreamType::FLOATING_POINT_MIN, node.typedIndex),
          valueAt<double>(
              state, StatStreamType::FLOATING_POINT_MAX, node.typedIndex));
    case StatType::STRING: {
      const auto toOptionalString = [](std::optional<std::string_view> value)
          -> std::optional<std::string> {
        if (!value.has_value()) {
          return std::nullopt;
        }
        return std::string(*value);
      };
      return std::make_unique<StringStatistics>(
          valueCount,
          nullCount,
          logicalSize,
          physicalSize,
          toOptionalString(
              valueAt<std::string_view>(
                  state, StatStreamType::STRING_MIN, node.typedIndex)),
          toOptionalString(
              valueAt<std::string_view>(
                  state, StatStreamType::STRING_MAX, node.typedIndex)));
    }
    case StatType::DEFAULT:
      break;
    case StatType::DEDUPLICATED:
      NIMBLE_UNREACHABLE("appendNodes() emits no DEDUPLICATED nodes.");
  }
  return std::make_unique<ColumnStatistics>(
      valueCount, nullCount, logicalSize, physicalSize);
}

const ColumnStatistics* detail::LazyFileStatsReader::columnStatistics(
    uint32_t nodeId) const {
  auto state = state_.wlock();
  const auto& nodes = this->nodes(*state);
  if (nodeId >= nodes.size()) {
    return nullptr;
  }
  if (state->columnStats.empty()) {
    state->columnStats.resize(nodes.size());
  }
  auto& stats = state->columnStats.at(nodeId);
  if (stats == nullptr) {
    stats = buildColumnStatistics(*state, nodeId, nodes[nodeId]);
  }
  return stats.get();
}

std::optional<uint64_t> detail::LazyFileStatsReader::logicalSize(
    uint32_t nodeId) const {
  auto state = state_.wlock();
  if (nodeId >= nodes(*state).size()) {
    return std::nullopt;
  }
  return requiredStatAt(*state, StatStreamType::LOGICAL_SIZE, nodeId);
}

VectorizedFileStats::~VectorizedFileStats() = default;

VectorizedFileStats::VectorizedFileStats(
    std::unique_ptr<detail::LazyFileStatsReader> lazyReader)
    : lazyReader_{std::move(lazyReader)} {}

/* static */ std::unique_ptr<VectorizedFileStats>
VectorizedFileStats::deserialize(
    std::string_view payload,
    std::shared_ptr<const void> payloadHolder,
    velox::TypePtr schema,
    velox::memory::MemoryPool& pool) {
  return std::unique_ptr<VectorizedFileStats>(new VectorizedFileStats(
      std::make_unique<detail::LazyFileStatsReader>(
          payload, std::move(payloadHolder), std::move(schema), pool)));
}

const detail::LazyFileStatsReader& VectorizedFileStats::lazyReader() const {
  NIMBLE_CHECK_NOT_NULL(
      lazyReader_,
      "Per-node lookups must use a lazily deserialized VectorizedFileStats");
  return *lazyReader_;
}

const ColumnStatistics* VectorizedFileStats::columnStatistics(
    uint32_t nodeId) const {
  return lazyReader().columnStatistics(nodeId);
}

std::optional<uint64_t> VectorizedFileStats::logicalSize(
    uint32_t nodeId) const {
  return lazyReader().logicalSize(nodeId);
}

} // namespace facebook::nimble
