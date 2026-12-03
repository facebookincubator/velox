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

#include "velox/common/base/Exceptions.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"
#include "velox/type/Filter.h"
#include "velox/type/Timestamp.h"

namespace facebook::velox::parquet {

/// Converts between packed TIMESTAMP WITH TIME ZONE values, UTC milliseconds
/// and the raw INT64 ticks of a TIMESTAMP(isAdjustedToUTC=true) Parquet column.
///
/// Pushed-down filters arrive over packed values but are applied over UTC
/// milliseconds, because TIMESTAMP WITH TIME ZONE compares instants and ignores
/// the zone key.
class TimestampWithTimeZoneFilter {
 public:
  /// Returns the precision of the ticks stored in a TIMESTAMP column. Throws a
  /// user error for a unit other than MILLIS, MICROS or NANOS.
  static TimestampPrecision filePrecision(
      const thrift::LogicalType& logicalType);

  /// Narrows one raw Parquet timestamp value to milliseconds since the epoch.
  ///
  /// Truncates toward zero, deliberately. Presto's Java reader for the same
  /// column (presto-parquet LongTimestampMicrosColumnReader) computes
  ///     long utcMillis = MICROSECONDS.toMillis(value);
  ///     packDateTimeWithZone(utcMillis, UTC_KEY);
  /// and TimeUnit.toMillis truncates toward zero, so -499'999us becomes -499ms
  /// there. A native worker has to return the same value as a Java worker
  /// reading the same file, so this follows Java rather than Velox's Timestamp,
  /// which keeps a non-negative nanos field and would floor to -500ms. The two
  /// differ only for pre-epoch instants with sub-millisecond precision.
  static int64_t toMillisUtc(int64_t value, TimestampPrecision filePrecision) {
    switch (filePrecision) {
      case TimestampPrecision::kMilliseconds:
        return value;
      case TimestampPrecision::kMicroseconds:
        return value / 1'000;
      case TimestampPrecision::kNanoseconds:
        return value / 1'000'000;
      default:
        VELOX_UNREACHABLE();
    }
  }

  /// Returns the range of raw file ticks that toMillisUtc() narrows into
  /// 'millisRange', an inclusive range over UTC milliseconds. A range with
  /// lower > upper, or one that no int64 tick falls into, yields an empty range
  /// (lower 1, upper 0), which matches only nulls if the input allows them.
  static common::BigintRange toTickRange(
      const common::BigintRange& millisRange,
      TimestampPrecision filePrecision);

  /// Returns a filter over UTC milliseconds that selects the same instants as
  /// 'packedFilter' selects over packed TIMESTAMP WITH TIME ZONE values. Throws
  /// for filter kinds that have no exact millisecond form.
  ///
  /// A point maps to its millisecond whatever its zone key. A range rounds its
  /// lower bound up and its upper bound down to whole milliseconds. That is
  /// exact for UTC-keyed bounds, inclusive upper bounds and exclusive lower
  /// bounds (sent as packed + 1); an inclusive lower or exclusive upper bound
  /// keyed to another zone is off by one millisecond.
  static std::unique_ptr<common::Filter> toMillisFilter(
      const common::Filter& packedFilter);

  /// Returns 'rawStatistics' with min and max narrowed to UTC milliseconds.
  /// Narrowing is monotone, so the narrowed bounds still bound every value.
  /// Integer statistics keep their counts and lose the sum. Any other kind of
  /// statistics comes back as a plain copy, which only prunes on nulls.
  static std::unique_ptr<dwio::common::ColumnStatistics> toMillisStatistics(
      const dwio::common::ColumnStatistics& rawStatistics,
      TimestampPrecision filePrecision);

  /// Returns 'rawStatistics' with min and max converted to packed TIMESTAMP
  /// WITH TIME ZONE values, the domain of the column type. The min packs with
  /// the UTC key and the max with the largest zone key, so the bounds cover
  /// every packed value of the same millisecond. A bound that does not fit a
  /// packed value is dropped. Integer statistics keep their counts and lose the
  /// sum. Any other kind of statistics comes back as a plain copy.
  static std::unique_ptr<dwio::common::ColumnStatistics> toPackedStatistics(
      const dwio::common::ColumnStatistics& rawStatistics,
      TimestampPrecision filePrecision);
};

} // namespace facebook::velox::parquet
