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

#include "velox/dwio/parquet/reader/TimestampWithTimeZoneFilter.h"

#include <algorithm>
#include <limits>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

namespace facebook::velox::parquet {

namespace {

// Number of file ticks in one millisecond.
int64_t ticksPerMilli(TimestampPrecision filePrecision) {
  switch (filePrecision) {
    case TimestampPrecision::kMilliseconds:
      return 1;
    case TimestampPrecision::kMicroseconds:
      return 1'000;
    case TimestampPrecision::kNanoseconds:
      return 1'000'000;
    default:
      VELOX_UNREACHABLE();
  }
}

} // namespace

// static
TimestampPrecision TimestampWithTimeZoneFilter::filePrecision(
    const thrift::LogicalType& logicalType) {
  // By value, not const ref: see the note in ParquetReader.cpp -- a
  // const-qualified thrift field_ref uses a deprecated operator->.
  auto unit = logicalType.get_TIMESTAMP().unit();
  switch (unit->getType()) {
    case thrift::TimeUnit::Type::MILLIS:
      return TimestampPrecision::kMilliseconds;
    case thrift::TimeUnit::Type::MICROS:
      return TimestampPrecision::kMicroseconds;
    case thrift::TimeUnit::Type::NANOS:
      return TimestampPrecision::kNanoseconds;
    default:
      VELOX_USER_FAIL(
          "Unsupported Parquet TIMESTAMP unit for TIMESTAMP WITH TIME ZONE");
  }
}

// static
int64_t TimestampWithTimeZoneFilter::toMillisUtc(
    int64_t value,
    TimestampPrecision filePrecision) {
  switch (filePrecision) {
    case TimestampPrecision::kMilliseconds:
      return value;
    case TimestampPrecision::kMicroseconds:
      return value / 1'000;
    case TimestampPrecision::kNanoseconds:
      return value / 1'000'000;
    default:
      VELOX_USER_FAIL(
          "Unsupported Parquet timestamp precision for TIMESTAMP WITH TIME "
          "ZONE: {}",
          static_cast<int32_t>(filePrecision));
  }
}

// static
common::BigintRange TimestampWithTimeZoneFilter::toTickRange(
    const common::BigintRange& millisRange,
    TimestampPrecision filePrecision) {
  const auto empty = [&]() {
    return common::BigintRange(1, 0, millisRange.nullAllowed());
  };
  if (millisRange.lower() > millisRange.upper()) {
    return empty();
  }

  const __int128_t ticks = ticksPerMilli(filePrecision);
  const __int128_t millisLow = millisRange.lower();
  const __int128_t millisHigh = millisRange.upper();
  // toMillisUtc truncates toward zero, so the tick window mapping to
  // millisecond m is
  //     [m*ticks,             m*ticks + ticks - 1]  for m > 0
  //     [m*ticks - ticks + 1, m*ticks + ticks - 1]  for m == 0
  //     [m*ticks - ticks + 1, m*ticks]              for m < 0
  // Millisecond 0 straddles zero because both -999us and +999us truncate to
  // 0ms, which is why the boundary tests below are <= 0 and >= 0 rather than
  // < 0. The union over a contiguous millisecond range is itself contiguous,
  // so the low edge comes from millisLow and the high edge from millisHigh.
  const __int128_t lowEdge =
      millisLow <= 0 ? millisLow * ticks - ticks + 1 : millisLow * ticks;
  const __int128_t highEdge =
      millisHigh >= 0 ? millisHigh * ticks + ticks - 1 : millisHigh * ticks;

  constexpr __int128_t kMinTick = std::numeric_limits<int64_t>::min();
  constexpr __int128_t kMaxTick = std::numeric_limits<int64_t>::max();
  // The window can lie wholly outside int64, e.g. a nanosecond file can hold
  // at most 9'223'372'036'854ms, so a range starting past that selects no
  // tick. Clamping both edges would turn such a window into a single int64
  // extreme and select that row.
  if (highEdge < kMinTick || lowEdge > kMaxTick) {
    return empty();
  }
  // The window intersects int64 here, so an edge outside int64 can be clamped:
  // every representable tick lies on the passing side of it.
  const auto clamp = [&](__int128_t edge) -> int64_t {
    return static_cast<int64_t>(std::clamp(edge, kMinTick, kMaxTick));
  };
  return common::BigintRange(
      clamp(lowEdge), clamp(highEdge), millisRange.nullAllowed());
}

namespace {

common::BigintRange emptyRange(bool nullAllowed) {
  return common::BigintRange(1, 0, nullAllowed);
}

bool isEmpty(const common::BigintRange& range) {
  return range.lower() > range.upper();
}

// Converts one packed range by the point and bound rules documented on
// toMillisFilter(). Returns an empty range when no millisecond qualifies.
common::BigintRange toMillisRange(
    const common::BigintRange& packedRange,
    bool nullAllowed) {
  if (packedRange.isSingleValue()) {
    const auto millis = unpackMillisUtc(packedRange.lower());
    return common::BigintRange(millis, millis, nullAllowed);
  }
  // Ceiling division by 2^kMillisShift that cannot overflow near INT64_MAX.
  const auto lower = (packedRange.lower() >> kMillisShift) +
      ((packedRange.lower() & kTimezoneMask) != 0 ? 1 : 0);
  const auto upper = unpackMillisUtc(packedRange.upper());
  if (lower > upper) {
    return emptyRange(nullAllowed);
  }
  return common::BigintRange(lower, upper, nullAllowed);
}

// Several packed values can share one millisecond, and createBigintValues
// requires unique values: with duplicates it can mistake a gapped set for a
// contiguous range.
std::vector<int64_t> toMillisValues(const std::vector<int64_t>& packedValues) {
  std::vector<int64_t> millis;
  millis.reserve(packedValues.size());
  for (const auto packed : packedValues) {
    millis.push_back(unpackMillisUtc(packed));
  }
  std::sort(millis.begin(), millis.end());
  millis.erase(std::unique(millis.begin(), millis.end()), millis.end());
  return millis;
}

template <typename TValuesFilter>
std::vector<int64_t> toMillisValues(const common::Filter& packedFilter) {
  return toMillisValues(
      static_cast<const TValuesFilter&>(packedFilter).values());
}

std::unique_ptr<common::Filter> toMillisMultiRange(
    const common::BigintMultiRange& packedFilter) {
  // Both conversion rules are monotone, so the converted pieces stay sorted.
  // They can overlap or touch, though, which BigintMultiRange does not accept,
  // so such neighbors merge.
  std::vector<std::unique_ptr<common::BigintRange>> merged;
  for (const auto& packedRange : packedFilter.ranges()) {
    const auto millis = toMillisRange(*packedRange, false);
    if (isEmpty(millis)) {
      continue;
    }
    if (!merged.empty() && millis.lower() <= merged.back()->upper() + 1) {
      merged.back() = std::make_unique<common::BigintRange>(
          merged.back()->lower(),
          std::max(merged.back()->upper(), millis.upper()),
          false);
      continue;
    }
    merged.push_back(std::make_unique<common::BigintRange>(millis));
  }

  const auto nullAllowed = packedFilter.nullAllowed();
  if (merged.empty()) {
    return std::make_unique<common::BigintRange>(emptyRange(nullAllowed));
  }
  if (merged.size() == 1) {
    return std::make_unique<common::BigintRange>(
        merged.front()->lower(), merged.front()->upper(), nullAllowed);
  }
  return std::make_unique<common::BigintMultiRange>(
      std::move(merged), nullAllowed);
}

} // namespace

// static
std::unique_ptr<common::Filter> TimestampWithTimeZoneFilter::toMillisFilter(
    const common::Filter& packedFilter) {
  const auto nullAllowed = packedFilter.nullAllowed();
  switch (packedFilter.kind()) {
    case common::FilterKind::kAlwaysTrue:
    case common::FilterKind::kAlwaysFalse:
    case common::FilterKind::kIsNull:
    case common::FilterKind::kIsNotNull:
      return packedFilter.clone();
    case common::FilterKind::kBigintRange:
      return std::make_unique<common::BigintRange>(toMillisRange(
          static_cast<const common::BigintRange&>(packedFilter), nullAllowed));
    case common::FilterKind::kBigintValuesUsingHashTable:
      return common::createBigintValues(
          toMillisValues<common::BigintValuesUsingHashTable>(packedFilter),
          nullAllowed);
    case common::FilterKind::kBigintValuesUsingBitmask:
      return common::createBigintValues(
          toMillisValues<common::BigintValuesUsingBitmask>(packedFilter),
          nullAllowed);
    case common::FilterKind::kNegatedBigintValuesUsingHashTable:
      return common::createNegatedBigintValues(
          toMillisValues<common::NegatedBigintValuesUsingHashTable>(
              packedFilter),
          nullAllowed);
    case common::FilterKind::kNegatedBigintValuesUsingBitmask:
      return common::createNegatedBigintValues(
          toMillisValues<common::NegatedBigintValuesUsingBitmask>(packedFilter),
          nullAllowed);
    case common::FilterKind::kNegatedBigintRange: {
      const auto& negated =
          static_cast<const common::NegatedBigintRange&>(packedFilter);
      const auto excluded = toMillisRange(
          common::BigintRange(negated.lower(), negated.upper(), false), false);
      if (isEmpty(excluded)) {
        return common::createNegatedBigintValues({}, nullAllowed);
      }
      return std::make_unique<common::NegatedBigintRange>(
          excluded.lower(), excluded.upper(), nullAllowed);
    }
    case common::FilterKind::kBigintMultiRange:
      return toMillisMultiRange(
          static_cast<const common::BigintMultiRange&>(packedFilter));
    default:
      VELOX_UNSUPPORTED(
          "Unsupported filter on a TIMESTAMP WITH TIME ZONE Parquet column: {}",
          packedFilter.toString());
  }
}

namespace {

// Returns 'rawStatistics' with min and max mapped through 'mapMin' and
// 'mapMax', and no sum. Other kinds of statistics come back as a plain copy.
template <typename MapMin, typename MapMax>
std::unique_ptr<dwio::common::ColumnStatistics> mapIntegerBounds(
    const dwio::common::ColumnStatistics& rawStatistics,
    MapMin mapMin,
    MapMax mapMax) {
  const auto* integerStatistics =
      dynamic_cast<const dwio::common::IntegerColumnStatistics*>(
          &rawStatistics);
  if (integerStatistics == nullptr) {
    return std::make_unique<dwio::common::ColumnStatistics>(rawStatistics);
  }
  const auto minimum = integerStatistics->getMinimum();
  const auto maximum = integerStatistics->getMaximum();
  return std::make_unique<dwio::common::IntegerColumnStatistics>(
      rawStatistics,
      minimum.has_value() ? mapMin(minimum.value()) : std::nullopt,
      maximum.has_value() ? mapMax(maximum.value()) : std::nullopt,
      /*sum=*/std::nullopt);
}

// Packs 'millisUtc' with 'zoneKey', or returns nullopt when it does not fit.
std::optional<int64_t> packOrDrop(int64_t millisUtc, int64_t zoneKey) {
  if (millisUtc < kMinMillisUtc || millisUtc > kMaxMillisUtc) {
    return std::nullopt;
  }
  return pack(millisUtc, static_cast<TimeZoneKey>(zoneKey));
}

} // namespace

// static
std::unique_ptr<dwio::common::ColumnStatistics>
TimestampWithTimeZoneFilter::toMillisStatistics(
    const dwio::common::ColumnStatistics& rawStatistics,
    TimestampPrecision filePrecision) {
  const auto narrow = [&](int64_t ticks) -> std::optional<int64_t> {
    return toMillisUtc(ticks, filePrecision);
  };
  return mapIntegerBounds(rawStatistics, narrow, narrow);
}

// static
std::unique_ptr<dwio::common::ColumnStatistics>
TimestampWithTimeZoneFilter::toPackedStatistics(
    const dwio::common::ColumnStatistics& rawStatistics,
    TimestampPrecision filePrecision) {
  return mapIntegerBounds(
      rawStatistics,
      [&](int64_t ticks) {
        return packOrDrop(toMillisUtc(ticks, filePrecision), 0);
      },
      [&](int64_t ticks) {
        return packOrDrop(toMillisUtc(ticks, filePrecision), kTimezoneMask);
      });
}

} // namespace facebook::velox::parquet
