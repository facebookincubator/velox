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

#include "velox/dwio/nimble/selective/ChunkPruner.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/dwio/nimble/common/Exceptions.h"

namespace facebook::nimble {

using namespace facebook::velox;

namespace {

// Converts exact-width bounds to Velox's integer statistics representation.
template <typename T>
std::unique_ptr<dwio::common::IntegerColumnStatistics>
makeIntegerColumnStatistics(
    const std::optional<std::pair<ChunkStatValue, ChunkStatValue>>& bounds,
    const std::optional<uint64_t>& numValues,
    const std::optional<bool>& hasNull) {
  std::optional<int64_t> min;
  std::optional<int64_t> max;
  if (bounds.has_value()) {
    const auto* typedMin = std::get_if<T>(&bounds->first);
    const auto* typedMax = std::get_if<T>(&bounds->second);
    if (typedMin == nullptr || typedMax == nullptr) {
      return nullptr;
    }
    min = static_cast<int64_t>(*typedMin);
    max = static_cast<int64_t>(*typedMax);
  }
  return std::make_unique<dwio::common::IntegerColumnStatistics>(
      numValues, hasNull, std::nullopt, std::nullopt, min, max, std::nullopt);
}

// Adapts V2's typed bounds to the statistics objects used by Velox filters.
std::unique_ptr<dwio::common::ColumnStatistics> toColumnStatistics(
    const index::StreamIndex& streamIndex,
    uint32_t chunkIndex,
    uint32_t numChunkRows,
    TypeKind typeKind) {
  const auto nullCount = streamIndex.chunkNullCount(chunkIndex);
  if (nullCount.has_value()) {
    NIMBLE_CHECK_FILE_LE(
        *nullCount, numChunkRows, "Chunk null count exceeds its row count.");
  }
  const std::optional<uint64_t> numValues = nullCount.has_value()
      ? std::make_optional<uint64_t>(numChunkRows - *nullCount)
      : std::nullopt;
  const std::optional<bool> hasNull =
      nullCount.has_value() ? std::make_optional(*nullCount > 0) : std::nullopt;
  const auto bounds = streamIndex.chunkBounds(chunkIndex);

  switch (typeKind) {
    case TypeKind::TINYINT:
      return makeIntegerColumnStatistics<int8_t>(bounds, numValues, hasNull);
    case TypeKind::SMALLINT:
      return makeIntegerColumnStatistics<int16_t>(bounds, numValues, hasNull);
    case TypeKind::INTEGER:
      return makeIntegerColumnStatistics<int32_t>(bounds, numValues, hasNull);
    case TypeKind::BIGINT:
      return makeIntegerColumnStatistics<int64_t>(bounds, numValues, hasNull);
    case TypeKind::REAL: {
      std::optional<double> min;
      std::optional<double> max;
      if (bounds.has_value()) {
        const auto* typedMin = std::get_if<float>(&bounds->first);
        const auto* typedMax = std::get_if<float>(&bounds->second);
        if (typedMin == nullptr || typedMax == nullptr) {
          return nullptr;
        }
        NIMBLE_CHECK_FILE(
            !std::isnan(*typedMin) && !std::isnan(*typedMax),
            "Chunk bounds must not be NaN.");
        NIMBLE_CHECK_FILE_LE(
            *typedMin, *typedMax, "Chunk minimum must not exceed maximum.");
        min = *typedMin;
        max = *typedMax;
      }
      return std::make_unique<dwio::common::DoubleColumnStatistics>(
          numValues,
          hasNull,
          std::nullopt,
          std::nullopt,
          min,
          max,
          std::nullopt);
    }
    case TypeKind::DOUBLE: {
      std::optional<double> min;
      std::optional<double> max;
      if (bounds.has_value()) {
        const auto* typedMin = std::get_if<double>(&bounds->first);
        const auto* typedMax = std::get_if<double>(&bounds->second);
        if (typedMin == nullptr || typedMax == nullptr) {
          return nullptr;
        }
        NIMBLE_CHECK_FILE(
            !std::isnan(*typedMin) && !std::isnan(*typedMax),
            "Chunk bounds must not be NaN.");
        NIMBLE_CHECK_FILE_LE(
            *typedMin, *typedMax, "Chunk minimum must not exceed maximum.");
        min = *typedMin;
        max = *typedMax;
      }
      return std::make_unique<dwio::common::DoubleColumnStatistics>(
          numValues,
          hasNull,
          std::nullopt,
          std::nullopt,
          min,
          max,
          std::nullopt);
    }
    case TypeKind::BOOLEAN: {
      std::optional<uint64_t> trueCount;
      if (bounds.has_value()) {
        const auto* min = std::get_if<bool>(&bounds->first);
        const auto* max = std::get_if<bool>(&bounds->second);
        if (min == nullptr || max == nullptr) {
          return nullptr;
        }
        if (!*max) {
          trueCount = 0;
        } else if (*min && numValues.has_value()) {
          trueCount = *numValues;
        }
      }
      return std::make_unique<dwio::common::BooleanColumnStatistics>(
          numValues, hasNull, std::nullopt, std::nullopt, trueCount);
    }
    case TypeKind::VARCHAR: {
      std::optional<std::string> min;
      std::optional<std::string> max;
      if (bounds.has_value()) {
        const auto* typedMin = std::get_if<std::string>(&bounds->first);
        const auto* typedMax = std::get_if<std::string>(&bounds->second);
        if (typedMin == nullptr || typedMax == nullptr) {
          return nullptr;
        }
        NIMBLE_CHECK_FILE_LE(
            *typedMin, *typedMax, "Chunk minimum must not exceed maximum.");
        min = *typedMin;
        max = *typedMax;
      }
      return std::make_unique<dwio::common::StringColumnStatistics>(
          numValues,
          hasNull,
          std::nullopt,
          std::nullopt,
          std::move(min),
          std::move(max),
          std::nullopt);
    }
    case TypeKind::VARBINARY:
    case TypeKind::TIMESTAMP:
    case TypeKind::HUGEINT:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
    case TypeKind::UNKNOWN:
    case TypeKind::FUNCTION:
    case TypeKind::OPAQUE:
    case TypeKind::INVALID:
      return std::make_unique<dwio::common::ColumnStatistics>(
          numValues, hasNull, std::nullopt, std::nullopt);
  }
  NIMBLE_UNREACHABLE("Unhandled TypeKind in toColumnStatistics.");
}

} // namespace

void ChunkPruner::addPrunedRanges(
    const index::StreamIndex& streamIndex,
    const common::Filter* filter,
    const TypePtr& columnType,
    uint32_t numStripeRows,
    std::vector<RowRange>& ranges) {
  const auto numStreamRows = streamIndex.rowCount();
  if (numStreamRows < numStripeRows) {
    // Top-level nulls may compact child streams. Their row coordinates cannot
    // be mapped to stripe rows without decoding the root null stream.
    return;
  }
  NIMBLE_CHECK_FILE_EQ(
      numStreamRows, numStripeRows, "Chunk rows exceed the stripe row count.");
  const auto [startChunk, endChunk] = streamIndex.chunkRange();
  NIMBLE_CHECK_FILE_LE(
      endChunk - startChunk,
      numStripeRows,
      "Chunk count exceeds stripe row count.");
  uint32_t startRow{0};
  for (uint32_t chunkIndex = startChunk; chunkIndex < endChunk; ++chunkIndex) {
    const uint32_t endRow = streamIndex.chunkEndRow(chunkIndex);
    NIMBLE_CHECK_FILE_GT(
        endRow, startRow, "Chunk rows must be strictly increasing.");
    auto stats = toColumnStatistics(
        streamIndex, chunkIndex, endRow - startRow, columnType->kind());
    if (stats != nullptr &&
        !common::testFilter(
            filter, stats.get(), endRow - startRow, columnType)) {
      ranges.emplace_back(startRow, endRow);
    }
    startRow = endRow;
  }
}

void ChunkPruner::mergeRanges(std::vector<RowRange>& ranges) {
  if (ranges.empty()) {
    return;
  }
  std::sort(ranges.begin(), ranges.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.startRow != rhs.startRow ? lhs.startRow < rhs.startRow
                                        : lhs.endRow < rhs.endRow;
  });
  size_t outputIndex{0};
  for (size_t inputIndex = 1; inputIndex < ranges.size(); ++inputIndex) {
    if (ranges[inputIndex].startRow <= ranges[outputIndex].endRow) {
      ranges[outputIndex].endRow =
          std::max(ranges[outputIndex].endRow, ranges[inputIndex].endRow);
    } else {
      ranges[++outputIndex] = ranges[inputIndex];
    }
  }
  ranges.resize(outputIndex + 1);
}

} // namespace facebook::nimble
