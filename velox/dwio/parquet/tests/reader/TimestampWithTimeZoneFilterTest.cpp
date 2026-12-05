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

#include <gtest/gtest.h>
#include <limits>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/tz/TimeZoneMap.h"

using namespace facebook::velox;
using namespace facebook::velox::common;
using namespace facebook::velox::parquet;

namespace {

std::unique_ptr<BigintRange> point(int64_t packed) {
  return std::make_unique<BigintRange>(packed, packed, false);
}

} // namespace

TEST(TimestampWithTimeZoneFilterTest, pointIgnoresZoneKey) {
  const auto la = tz::getTimeZoneID("America/Los_Angeles");
  const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(
      BigintRange(pack(5, la), pack(5, la), false));
  EXPECT_TRUE(millis->testingEquals(BigintRange(5, 5, false)))
      << millis->toString();
}

TEST(TimestampWithTimeZoneFilterTest, valuesIgnoreZoneKey) {
  const auto la = tz::getTimeZoneID("America/Los_Angeles");
  const auto packed =
      createBigintValues({pack(5, la), pack(5, 0), pack(9, la)}, false);
  const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(*packed);
  EXPECT_TRUE(millis->testInt64(5));
  EXPECT_TRUE(millis->testInt64(9));
  EXPECT_FALSE(millis->testInt64(6));
}

TEST(TimestampWithTimeZoneFilterTest, negatedValuesIgnoreZoneKey) {
  const auto la = tz::getTimeZoneID("America/Los_Angeles");
  const auto packed =
      createNegatedBigintValues({pack(5, la), pack(5, 0), pack(9, la)}, false);
  const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(*packed);
  EXPECT_FALSE(millis->testInt64(5));
  EXPECT_FALSE(millis->testInt64(9));
  EXPECT_TRUE(millis->testInt64(6));
}

TEST(TimestampWithTimeZoneFilterTest, rangeBoundRules) {
  // Exclusive bounds arrive as +1 / -1 on the packed integer.
  {
    const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(
        BigintRange(pack(5, 0) + 1, pack(9, 0) - 1, false));
    EXPECT_TRUE(millis->testingEquals(BigintRange(6, 8, false)))
        << millis->toString();
  }
  // An inclusive upper bound keeps its millisecond whatever the zone key.
  {
    const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(
        BigintRange(pack(5, 0), pack(9, kTimezoneMask), false));
    EXPECT_TRUE(millis->testingEquals(BigintRange(5, 9, false)))
        << millis->toString();
  }
  // The documented inexact case: an inclusive lower bound from a non-UTC
  // literal rounds up, so it drops its own millisecond. Presto normalizes such
  // bounds upstream.
  {
    const auto la = tz::getTimeZoneID("America/Los_Angeles");
    const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(
        BigintRange(pack(5, la), std::numeric_limits<int64_t>::max(), false));
    EXPECT_TRUE(millis->testingEquals(BigintRange(6, kMaxMillisUtc, false)))
        << millis->toString();
  }
}

TEST(TimestampWithTimeZoneFilterTest, unboundedRange) {
  const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(BigintRange(
      std::numeric_limits<int64_t>::min(),
      std::numeric_limits<int64_t>::max(),
      false));
  EXPECT_TRUE(
      millis->testingEquals(BigintRange(kMinMillisUtc, kMaxMillisUtc, false)))
      << millis->toString();
}

TEST(TimestampWithTimeZoneFilterTest, multiRangeMergesTouchingImages) {
  // Two points on the same instant collapse; [7, 9] stays separate.
  {
    std::vector<std::unique_ptr<BigintRange>> ranges;
    ranges.push_back(point(pack(5, 300)));
    ranges.push_back(point(pack(5, 301)));
    ranges.push_back(
        std::make_unique<BigintRange>(pack(7, 0), pack(9, 0), false));
    const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(
        BigintMultiRange(std::move(ranges), false));

    std::vector<std::unique_ptr<BigintRange>> expectedRanges;
    expectedRanges.push_back(std::make_unique<BigintRange>(5, 5, false));
    expectedRanges.push_back(std::make_unique<BigintRange>(7, 9, false));
    EXPECT_TRUE(millis->testingEquals(
        BigintMultiRange(std::move(expectedRanges), false)))
        << millis->toString();
  }
  // The range's lower bound rounds up to 6, which touches the point at 5.
  {
    std::vector<std::unique_ptr<BigintRange>> ranges;
    ranges.push_back(point(pack(5, 300)));
    ranges.push_back(
        std::make_unique<BigintRange>(pack(5, 301), pack(9, 0), false));
    const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(
        BigintMultiRange(std::move(ranges), false));
    EXPECT_TRUE(millis->testingEquals(BigintRange(5, 9, false)))
        << millis->toString();
  }
}

TEST(TimestampWithTimeZoneFilterTest, multiRangeWithoutMillisecondIsEmpty) {
  // Each piece lies strictly inside one millisecond, so the ceiling of its
  // lower bound exceeds the floor of its upper bound.
  std::vector<std::unique_ptr<BigintRange>> ranges;
  ranges.push_back(
      std::make_unique<BigintRange>(pack(5, 0) + 1, pack(5, 0) + 2, false));
  ranges.push_back(
      std::make_unique<BigintRange>(pack(7, 0) + 1, pack(7, 0) + 2, false));
  const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(
      BigintMultiRange(std::move(ranges), true));
  ASSERT_EQ(millis->kind(), FilterKind::kBigintRange) << millis->toString();
  const auto& range = static_cast<const BigintRange&>(*millis);
  EXPECT_GT(range.lower(), range.upper());
  EXPECT_TRUE(range.testNull());
}

TEST(TimestampWithTimeZoneFilterTest, negatedRangeMembership) {
  const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(
      NegatedBigintRange(pack(5, 0), pack(9, 0), false));
  EXPECT_FALSE(millis->testInt64(5));
  EXPECT_FALSE(millis->testInt64(9));
  EXPECT_TRUE(millis->testInt64(4));
  EXPECT_TRUE(millis->testInt64(10));
}

TEST(TimestampWithTimeZoneFilterTest, preservesNullAllowed) {
  const auto la = tz::getTimeZoneID("America/Los_Angeles");
  const std::vector<int64_t> values{pack(5, la), pack(9, la)};
  std::vector<std::unique_ptr<Filter>> filters;
  filters.push_back(std::make_unique<AlwaysTrue>());
  filters.push_back(std::make_unique<IsNull>());
  filters.push_back(
      std::make_unique<BigintRange>(pack(5, la), pack(5, la), true));
  filters.push_back(
      std::make_unique<BigintRange>(pack(5, 0), pack(9, 0), true));
  // Selects no millisecond at all.
  filters.push_back(
      std::make_unique<BigintRange>(pack(5, 0) + 1, pack(5, 0) + 2, true));
  filters.push_back(
      std::make_unique<BigintValuesUsingHashTable>(
          values.front(), values.back(), values, true));
  filters.push_back(
      std::make_unique<BigintValuesUsingBitmask>(
          values.front(), values.back(), values, true));
  filters.push_back(
      std::make_unique<NegatedBigintValuesUsingHashTable>(
          values.front(), values.back(), values, true));
  filters.push_back(
      std::make_unique<NegatedBigintValuesUsingBitmask>(
          values.front(), values.back(), values, true));
  filters.push_back(
      std::make_unique<NegatedBigintRange>(pack(5, 0), pack(9, 0), true));
  // Excludes no millisecond at all.
  filters.push_back(
      std::make_unique<NegatedBigintRange>(
          pack(5, 0) + 1, pack(5, 0) + 2, true));
  {
    std::vector<std::unique_ptr<BigintRange>> ranges;
    ranges.push_back(point(pack(5, la)));
    ranges.push_back(
        std::make_unique<BigintRange>(pack(7, 0), pack(9, 0), false));
    filters.push_back(
        std::make_unique<BigintMultiRange>(std::move(ranges), true));
  }

  for (const auto& filter : filters) {
    const auto millis = TimestampWithTimeZoneFilter::toMillisFilter(*filter);
    EXPECT_TRUE(millis->testNull())
        << filter->toString() << " -> " << millis->toString();
  }
}

TEST(TimestampWithTimeZoneFilterTest, unsupportedKindThrows) {
  VELOX_ASSERT_THROW(
      TimestampWithTimeZoneFilter::toMillisFilter(
          BigintValuesUsingBloomFilter(16, false)),
      "Unsupported filter on a TIMESTAMP WITH TIME ZONE Parquet column");
}

TEST(TimestampWithTimeZoneFilterTest, emptyTickRangeKeepsNullAllowed) {
  const auto ticks = TimestampWithTimeZoneFilter::toTickRange(
      BigintRange(1, 0, true), TimestampPrecision::kMicroseconds);
  EXPECT_GT(ticks.lower(), ticks.upper());
  EXPECT_TRUE(ticks.testNull());
}

TEST(TimestampWithTimeZoneFilterTest, tickRangeTruncatesTowardZero) {
  // Both -999us and +999us truncate to 0ms.
  {
    const auto ticks = TimestampWithTimeZoneFilter::toTickRange(
        BigintRange(0, 0, false), TimestampPrecision::kMicroseconds);
    EXPECT_TRUE(ticks.testingEquals(BigintRange(-999, 999, false)))
        << ticks.toString();
  }
  // -1ms is reached from -1'999us up to -1'000us.
  {
    const auto ticks = TimestampWithTimeZoneFilter::toTickRange(
        BigintRange(-1, -1, false), TimestampPrecision::kMicroseconds);
    EXPECT_TRUE(ticks.testingEquals(BigintRange(-1'999, -1'000, false)))
        << ticks.toString();
  }
}

TEST(TimestampWithTimeZoneFilterTest, millisStatisticsTruncateTowardZero) {
  const dwio::common::IntegerColumnStatistics rawStatistics(
      /*valueCount=*/10,
      /*hasNull=*/true,
      /*rawSize=*/std::nullopt,
      /*size=*/std::nullopt,
      /*min=*/-499'999,
      /*max=*/1'623'758'400'123'456,
      /*sum=*/42);
  const auto millis = TimestampWithTimeZoneFilter::toMillisStatistics(
      rawStatistics, TimestampPrecision::kMicroseconds);
  const auto* integerStatistics =
      dynamic_cast<const dwio::common::IntegerColumnStatistics*>(millis.get());
  ASSERT_NE(integerStatistics, nullptr);
  EXPECT_EQ(integerStatistics->getMinimum(), -499);
  EXPECT_EQ(integerStatistics->getMaximum(), 1'623'758'400'123);
  EXPECT_EQ(integerStatistics->getNumberOfValues(), 10);
  EXPECT_EQ(integerStatistics->hasNull(), true);
  EXPECT_EQ(integerStatistics->getSum(), std::nullopt);
}

TEST(TimestampWithTimeZoneFilterTest, millisStatisticsKeepAbsentBounds) {
  const dwio::common::IntegerColumnStatistics rawStatistics(
      /*valueCount=*/0,
      /*hasNull=*/true,
      /*rawSize=*/std::nullopt,
      /*size=*/std::nullopt,
      /*min=*/std::nullopt,
      /*max=*/std::nullopt,
      /*sum=*/std::nullopt);
  const auto millis = TimestampWithTimeZoneFilter::toMillisStatistics(
      rawStatistics, TimestampPrecision::kMicroseconds);
  const auto* integerStatistics =
      dynamic_cast<const dwio::common::IntegerColumnStatistics*>(millis.get());
  ASSERT_NE(integerStatistics, nullptr);
  EXPECT_EQ(integerStatistics->getMinimum(), std::nullopt);
  EXPECT_EQ(integerStatistics->getMaximum(), std::nullopt);
  EXPECT_EQ(integerStatistics->getNumberOfValues(), 0);
}

TEST(TimestampWithTimeZoneFilterTest, packedStatisticsBoundEveryZoneKey) {
  const dwio::common::IntegerColumnStatistics rawStatistics(
      /*valueCount=*/10,
      /*hasNull=*/true,
      /*rawSize=*/std::nullopt,
      /*size=*/std::nullopt,
      /*min=*/-499'999,
      /*max=*/1'623'758'400'123'456,
      /*sum=*/42);
  const auto packed = TimestampWithTimeZoneFilter::toPackedStatistics(
      rawStatistics, TimestampPrecision::kMicroseconds);
  const auto* integerStatistics =
      dynamic_cast<const dwio::common::IntegerColumnStatistics*>(packed.get());
  ASSERT_NE(integerStatistics, nullptr);
  EXPECT_EQ(integerStatistics->getMinimum(), pack(-499, 0));
  EXPECT_EQ(
      integerStatistics->getMaximum(), pack(1'623'758'400'123, kTimezoneMask));
  EXPECT_EQ(integerStatistics->getNumberOfValues(), 10);
  EXPECT_EQ(integerStatistics->hasNull(), true);
  EXPECT_EQ(integerStatistics->getSum(), std::nullopt);
}

TEST(TimestampWithTimeZoneFilterTest, packedStatisticsKeepAbsentBounds) {
  const dwio::common::IntegerColumnStatistics rawStatistics(
      /*valueCount=*/0,
      /*hasNull=*/true,
      /*rawSize=*/std::nullopt,
      /*size=*/std::nullopt,
      /*min=*/std::nullopt,
      /*max=*/std::nullopt,
      /*sum=*/std::nullopt);
  const auto packed = TimestampWithTimeZoneFilter::toPackedStatistics(
      rawStatistics, TimestampPrecision::kMicroseconds);
  const auto* integerStatistics =
      dynamic_cast<const dwio::common::IntegerColumnStatistics*>(packed.get());
  ASSERT_NE(integerStatistics, nullptr);
  EXPECT_EQ(integerStatistics->getMinimum(), std::nullopt);
  EXPECT_EQ(integerStatistics->getMaximum(), std::nullopt);
  EXPECT_EQ(integerStatistics->getNumberOfValues(), 0);
}

// A bound outside the packable millisecond range is dropped, because packing it
// would throw.
TEST(TimestampWithTimeZoneFilterTest, packedStatisticsDropUnpackableBounds) {
  const dwio::common::IntegerColumnStatistics rawStatistics(
      /*valueCount=*/10,
      /*hasNull=*/false,
      /*rawSize=*/std::nullopt,
      /*size=*/std::nullopt,
      /*min=*/std::numeric_limits<int64_t>::min(),
      /*max=*/std::numeric_limits<int64_t>::max(),
      /*sum=*/std::nullopt);
  const auto packed = TimestampWithTimeZoneFilter::toPackedStatistics(
      rawStatistics, TimestampPrecision::kMicroseconds);
  const auto* integerStatistics =
      dynamic_cast<const dwio::common::IntegerColumnStatistics*>(packed.get());
  ASSERT_NE(integerStatistics, nullptr);
  EXPECT_EQ(integerStatistics->getMinimum(), std::nullopt);
  EXPECT_EQ(integerStatistics->getMaximum(), std::nullopt);
  EXPECT_EQ(integerStatistics->getNumberOfValues(), 10);
}

TEST(TimestampWithTimeZoneFilterTest, packedStatisticsOfOtherKindsKeepCounts) {
  const dwio::common::ColumnStatistics rawStatistics(
      /*valueCount=*/7,
      /*hasNull=*/true,
      /*rawSize=*/std::nullopt,
      /*size=*/std::nullopt);
  const auto packed = TimestampWithTimeZoneFilter::toPackedStatistics(
      rawStatistics, TimestampPrecision::kMicroseconds);
  EXPECT_EQ(packed->getNumberOfValues(), 7);
  EXPECT_EQ(packed->hasNull(), true);
}
