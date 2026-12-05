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

#include "velox/dwio/parquet/reader/IntegerColumnReader.h"
#include "velox/dwio/parquet/reader/ParquetColumnReader.h"
#include "velox/dwio/parquet/reader/TimestampWithTimeZoneFilter.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/tz/TimeZoneMap.h"

namespace facebook::velox::parquet {
namespace detail {

/// Applies a filter that is expressed over UTC milliseconds to the raw Parquet
/// values this reader actually sees, by narrowing each value before delegating.
///
/// A single range does not need this: the reader rewrites it into a real
/// BigintRange over file ticks, which lets the decoder keep its specialised
/// paths and costs no per-value work. This adapter exists for the kinds that
/// have no same-kind rewrite -- IN lists map one millisecond to a whole tick
/// window each, so a values set would have to become a union of ranges -- and
/// for negated and multi-range combinations of them.
///
/// The adapter never escapes readHelper(): it is a stack local handed to one
/// ColumnVisitor, never stored in a ScanSpec and never used to test statistics.
/// That matters because it reports its delegate's kind() while being a
/// different class, which is safe only as long as nothing downstream dispatches
/// on kind() and casts to the corresponding concrete filter. Nothing in the
/// decode path does today: ColumnVisitor applies filters through the templated
/// common::applyFilter, on the static type.
class MillisFilterAdapter final : public velox::common::Filter {
 public:
  MillisFilterAdapter(
      const velox::common::Filter* delegate,
      TimestampPrecision filePrecision)
      : Filter(
            delegate->isDeterministic(),
            delegate->nullAllowed(),
            delegate->kind()),
        delegate_{delegate},
        filePrecision_{filePrecision} {}

  // Filter::testNull() is not virtual in this class hierarchy -- it is reached
  // through the visitor's static type -- so this hides rather than overrides.
  bool testNull() const {
    return delegate_->testNull();
  }

  bool testNonNull() const final {
    return delegate_->testNonNull();
  }

  bool testInt64(int64_t value) const final {
    return delegate_->testInt64(toMillis(value));
  }

  bool testInt64Range(int64_t min, int64_t max, bool hasNull) const final {
    // Narrowing truncates toward zero, so the mapping from a raw file value to
    // milliseconds is monotone non-decreasing. Mapping the endpoints therefore
    // yields the enclosing millisecond range.
    return delegate_->testInt64Range(toMillis(min), toMillis(max), hasNull);
  }

  std::unique_ptr<velox::common::Filter> clone(
      std::optional<bool> nullAllowed = std::nullopt) const final {
    // Clone the delegate too and own it, so the copy does not outlive a
    // borrowed pointer.
    auto cloned = delegate_->clone(nullAllowed);
    return std::unique_ptr<velox::common::Filter>(
        new MillisFilterAdapter(std::move(cloned), filePrecision_));
  }

  folly::dynamic serialize() const final {
    // Deliberately unsupported rather than delegating. Serializing the delegate
    // would produce a filter that looks like a millisecond-domain filter but
    // would be applied to raw Parquet values after a round trip, which is
    // exactly the silent mismatch this class exists to prevent. The adapter is
    // transient: it is constructed inside readHelper() and never placed in a
    // ScanSpec or a serialized plan, so this is unreachable in practice.
    VELOX_UNSUPPORTED(
        "MillisFilterAdapter is a transient reader-local filter and cannot be "
        "serialized");
  }

  bool testingEquals(const velox::common::Filter& other) const final {
    const auto* casted = dynamic_cast<const MillisFilterAdapter*>(&other);
    return casted != nullptr && filePrecision_ == casted->filePrecision_ &&
        delegate_->testingEquals(*casted->delegate_);
  }

 private:
  MillisFilterAdapter(
      std::unique_ptr<velox::common::Filter> owned,
      TimestampPrecision filePrecision)
      : Filter(owned->isDeterministic(), owned->nullAllowed(), owned->kind()),
        ownedDelegate_{std::move(owned)},
        delegate_{ownedDelegate_.get()},
        filePrecision_{filePrecision} {}

  int64_t toMillis(int64_t value) const {
    return TimestampWithTimeZoneFilter::toMillisUtc(value, filePrecision_);
  }

  // Set only for clones, which own their delegate.
  std::unique_ptr<velox::common::Filter> ownedDelegate_;
  const velox::common::Filter* delegate_;
  const TimestampPrecision filePrecision_;
};

} // namespace detail

/// Reads an INT64 Parquet timestamp column annotated
/// TIMESTAMP(isAdjustedToUTC=true) into Velox's TIMESTAMP WITH TIME ZONE, whose
/// physical representation is a packed BIGINT: (millisUtc << 12) | zoneKey.
///
/// This is the shape Iceberg writes for a `timestamptz` column, and the type
/// Presto reports for it. IntegerColumnReader alone cannot serve it: it would
/// hand back the raw file integer (micros, typically), which is neither the
/// right unit nor packed with a zone key.
///
/// The stored zone is UTC because that is all the file carries. Iceberg does
/// not retain the writer's zone -- `2017-11-16 17:10:34 PST` is stored and read
/// back as `2017-11-17 01:10:34 UTC`, and the two are the same value -- so UTC
/// is the only honest label, not a default.
///
/// A pushed-down filter is a BIGINT filter over packed values whose literals
/// carry the session's zone key. The reader matches it by instant, through
/// TimestampWithTimeZoneFilter::toMillisFilter(), which documents the range
/// bound rules.
class TimestampWithTimeZoneColumnReader : public IntegerColumnReader {
 public:
  TimestampWithTimeZoneColumnReader(
      const TypePtr& requestedType,
      std::shared_ptr<const dwio::common::TypeWithId> fileType,
      ParquetParams& params,
      common::ScanSpec& scanSpec)
      : IntegerColumnReader(requestedType, fileType, params, scanSpec),
        utcZoneKey_(tz::getTimeZoneID("UTC")) {
    const auto typeWithId =
        std::static_pointer_cast<const ParquetTypeWithId>(fileType_);
    const auto logicalType = typeWithId->logicalType_;
    VELOX_CHECK(
        logicalType.has_value(),
        "TIMESTAMP WITH TIME ZONE requires a Parquet logical type");
    VELOX_CHECK(
        logicalType->getType() == thrift::LogicalType::Type::TIMESTAMP,
        "TIMESTAMP WITH TIME ZONE requires a TIMESTAMP logical type");
    // ParquetReader::convertType has already refused anything else; this keeps
    // the invariant local so the packing below cannot be read as an assumption.
    VELOX_CHECK(
        *logicalType->get_TIMESTAMP().isAdjustedToUTC(),
        "TIMESTAMP WITH TIME ZONE requires isAdjustedToUTC=true");

    filePrecision_ = TimestampWithTimeZoneFilter::filePrecision(*logicalType);
  }

  void read(
      int64_t offset,
      const RowSet& rows,
      const uint64_t* /*incomingNulls*/) override {
    // A value hook (aggregation pushdown) would receive the raw file integer
    // before getValues() narrows and packs it, so refuse rather than hand back
    // unpacked micros as if they were TIMESTAMP WITH TIME ZONE values.
    VELOX_CHECK_NULL(
        scanSpec_->valueHook(),
        "Aggregation pushdown into a TIMESTAMP WITH TIME ZONE Parquet column is "
        "not supported yet: the hook would see raw Parquet timestamps rather "
        "than packed (millisUtc << 12 | zoneKey) values");
    prepareRead<int64_t>(offset, rows, nullptr);
    // The filter arrives over packed values; readHelper() applies its
    // millisecond form, and a single range instead as file ticks.
    const auto* packedFilter = scanSpec_->filter();
    millisFilter_ = packedFilter
        ? TimestampWithTimeZoneFilter::toMillisFilter(*packedFilter)
        : nullptr;
    tickRange_.reset();
    if (millisFilter_ != nullptr &&
        millisFilter_->kind() == velox::common::FilterKind::kBigintRange) {
      tickRange_.emplace(
          TimestampWithTimeZoneFilter::toTickRange(
              *static_cast<const velox::common::BigintRange*>(
                  millisFilter_.get()),
              filePrecision_));
    }
    // Reader = this class, so readHelper below translates pushed-down filters.
    readCommon<TimestampWithTimeZoneColumnReader, true>(rows);
    readOffset_ += rows.back() + 1;
  }

  template <
      typename Reader,
      typename TFilter,
      bool isDense,
      typename ExtractValues>
  void readHelper(
      const velox::common::Filter* filter,
      const RowSet& rows,
      ExtractValues extractValues) {
    if constexpr (
        std::is_same_v<TFilter, velox::common::AlwaysTrue> ||
        std::is_same_v<TFilter, velox::common::IsNull> ||
        std::is_same_v<TFilter, velox::common::IsNotNull>) {
      // These never compare a value, so they need no translation.
      this->readWithVisitor(
          rows,
          dwio::common::ColumnVisitor<int64_t, TFilter, ExtractValues, isDense>(
              *static_cast<const TFilter*>(filter), this, rows, extractValues));
    } else if (tickRange_.has_value()) {
      this->readWithVisitor(
          rows,
          dwio::common::ColumnVisitor<
              int64_t,
              velox::common::BigintRange,
              ExtractValues,
              isDense>(*tickRange_, this, rows, extractValues));
    } else {
      // Everything else -- IN lists, negated ranges and value sets, multi-range
      // combinations -- goes through the adapter, which narrows each raw value
      // to milliseconds before delegating. Slower than a tick range, but it
      // needs no per-kind translation into file ticks.
      const detail::MillisFilterAdapter adapter{
          millisFilter_.get(), filePrecision_};
      this->readWithVisitor(
          rows,
          dwio::common::ColumnVisitor<
              int64_t,
              detail::MillisFilterAdapter,
              ExtractValues,
              isDense>(adapter, this, rows, extractValues));
    }
  }

  void getValues(const RowSet& rows, VectorPtr* result) override {
    // Same helper IntegerColumnReader uses: it sizes the output to the
    // requested type's width and carries the null flags across.
    getIntValues(rows, requestedType_, result);
    if (allNull_) {
      return;
    }
    auto* rawValues =
        (*result)->asUnchecked<FlatVector<int64_t>>()->mutableRawValues();
    for (auto i = 0; i < numValues_; ++i) {
      if ((*result)->isNullAt(i)) {
        continue;
      }
      rawValues[i] = pack(
          TimestampWithTimeZoneFilter::toMillisUtc(
              rawValues[i], filePrecision_),
          utcZoneKey_);
    }
  }

 private:
  const int16_t utcZoneKey_;

  // Unit of the INT64 timestamps in the file.
  TimestampPrecision filePrecision_;

  // The ScanSpec filter converted to UTC milliseconds by the current read(),
  // or null without a filter.
  std::unique_ptr<velox::common::Filter> millisFilter_;

  // 'millisFilter_' as a range over file ticks when it is a single range, so
  // the decoder tests raw values without narrowing each one.
  std::optional<velox::common::BigintRange> tickRange_;
};

} // namespace facebook::velox::parquet
