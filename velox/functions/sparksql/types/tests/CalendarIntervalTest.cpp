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

#include <gtest/gtest.h>
#include <array>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/types/CalendarInterval.h"
#include "velox/functions/sparksql/types/CalendarIntervalRegistration.h"

namespace facebook::velox {
namespace {

class CalendarIntervalTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    registerCalendarIntervalType();
  }
};

TEST_F(CalendarIntervalTest, packUnpack) {
  for (const auto& interval : {
           CalendarInterval(0, 0, 0),
           CalendarInterval(14, 30, 3'600'000'000),
           CalendarInterval(-14, -30, -3'600'000'000),
           CalendarInterval(-1, 5, -1'000'000),
           CalendarInterval(
               std::numeric_limits<int32_t>::max(),
               std::numeric_limits<int32_t>::max(),
               std::numeric_limits<int64_t>::max()),
           CalendarInterval(
               std::numeric_limits<int32_t>::min(),
               std::numeric_limits<int32_t>::min(),
               std::numeric_limits<int64_t>::min()),
       }) {
    SCOPED_TRACE(interval.toString());
    EXPECT_EQ(CalendarInterval::unpack(interval.pack()), interval);
  }
  EXPECT_EQ(CalendarInterval(0, 0, 0).pack(), 0);
  EXPECT_EQ(
      CalendarInterval(-1, -2, -3).pack(),
      HugeInt::build(0xffff'ffff'ffff'fffd, 0xffff'fffe'ffff'ffff));
}

TEST_F(CalendarIntervalTest, toString) {
  // Includes Spark 3.5 CalendarIntervalSuite.toStringTest cases.
  const std::vector<std::pair<CalendarInterval, std::string>> cases = {
      {{0, 0, 0}, "0 seconds"},
      {{34, 0, 0}, "2 years 10 months"},
      {{-34, 0, 0}, "-2 years -10 months"},
      {{0, 31, 0}, "31 days"},
      {{0, -31, 0}, "-31 days"},
      {{0, 0, 11'580'000'123}, "3 hours 13 minutes 0.000123 seconds"},
      {{0, 0, -11'580'000'123}, "-3 hours -13 minutes -0.000123 seconds"},
      {{34, 31, 11'580'000'123},
       "2 years 10 months 31 days 3 hours 13 minutes 0.000123 seconds"},
      {{14, 5, 3'723'000'000},
       "1 years 2 months 5 days 1 hours 2 minutes 3 seconds"},
      {{0, 0, 1'500'000}, "1.5 seconds"},
      {{0, 0, -1'500'000}, "-1.5 seconds"},
      {{0, 0, 1}, "0.000001 seconds"},
      {{0, 0, -1}, "-0.000001 seconds"},
      {{0, 0, 1'000'010}, "1.00001 seconds"},
      {{0, 0, 86'400'000'000}, "24 hours"},
      {{14, -5, -3'723'000'001},
       "1 years 2 months -5 days -1 hours -2 minutes -3.000001 seconds"},
      {{std::numeric_limits<int32_t>::max(),
        std::numeric_limits<int32_t>::max(),
        std::numeric_limits<int64_t>::max()},
       "178956970 years 7 months 2147483647 days "
       "2562047788 hours 54.775807 seconds"},
      {{std::numeric_limits<int32_t>::min(),
        std::numeric_limits<int32_t>::min(),
        std::numeric_limits<int64_t>::min()},
       "-178956970 years -8 months -2147483648 days "
       "-2562047788 hours -54.775808 seconds"},
  };
  for (const auto& [interval, expected] : cases) {
    SCOPED_TRACE(expected);
    EXPECT_EQ(interval.toString(), expected);
    std::array<char, CalendarInterval::kMaxStringSize> buffer;
    const auto size = interval.toString(buffer.data());
    EXPECT_EQ(std::string_view(buffer.data(), size), expected);
  }
}

TEST_F(CalendarIntervalTest, equality) {
  const CalendarInterval interval(1, 2, 3);
  const CalendarInterval sameInterval(1, 2, 3);
  EXPECT_EQ(interval, sameInterval);
  EXPECT_NE(interval, CalendarInterval(2, 2, 3));
  EXPECT_NE(interval, CalendarInterval(1, 3, 3));
  EXPECT_NE(interval, CalendarInterval(1, 2, 4));
}

TEST_F(CalendarIntervalTest, typeIdentity) {
  const auto type = CALENDAR_INTERVAL();
  EXPECT_EQ(type->name(), std::string("INTERVAL"));
  EXPECT_EQ(type->toString(), "INTERVAL");
  EXPECT_EQ(type->kind(), TypeKind::HUGEINT);
  EXPECT_EQ(type, CALENDAR_INTERVAL());
  EXPECT_TRUE(type->equivalent(*CALENDAR_INTERVAL()));
  EXPECT_FALSE(type->equivalent(*HUGEINT()));
  EXPECT_TRUE(type->kindEquals(HUGEINT()));
  EXPECT_TRUE(isCalendarIntervalType(type));
  EXPECT_FALSE(isCalendarIntervalType(HUGEINT()));
  EXPECT_FALSE(isCalendarIntervalType(DECIMAL(38, 6)));
  EXPECT_FALSE(isCalendarIntervalType(INTERVAL_DAY_TIME()));
  EXPECT_FALSE(isCalendarIntervalType(nullptr));
  EXPECT_FALSE(type->isLongDecimal());
  EXPECT_FALSE(type->isIntervalDayTime());
  EXPECT_TRUE(type->isComparable());
  EXPECT_FALSE(type->isOrderable());
}

TEST_F(CalendarIntervalTest, typeSerde) {
  Type::registerSerDe();
  const auto type = CALENDAR_INTERVAL();
  const auto serialized = type->serialize();
  EXPECT_EQ(serialized["name"], "Type");
  const auto deserialized = ISerializable::deserialize<Type>(serialized);
  EXPECT_TRUE(type->equivalent(*deserialized));
}

TEST_F(CalendarIntervalTest, customTypeLookup) {
  EXPECT_EQ(getType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_TRUE(customTypeExists("INTERVAL"));
  VELOX_ASSERT_THROW(
      getType("INTERVAL", {TypeParameter(BIGINT())}),
      "INTERVAL type does not accept parameters");
}

} // namespace
} // namespace facebook::velox
