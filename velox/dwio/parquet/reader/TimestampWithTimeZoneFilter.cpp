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

#include "velox/common/base/Exceptions.h"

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

} // namespace facebook::velox::parquet
