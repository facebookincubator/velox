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

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"
#include "velox/type/Timestamp.h"
#include "velox/type/tz/TimeZoneMap.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

std::string timestampToString(Timestamp ts) {
  TimestampToStringOptions options;
  options.mode = TimestampToStringOptions::Mode::kFull;
  std::string result;
  result.resize(getMaxStringLength(options));
  const auto view = Timestamp::tsToStringView(ts, options, result.data());
  result.resize(view.size());
  return result;
}

// Negative timestamps with a fractional part must truncate toward zero, not
// floor, for unix_timestamp/to_unix_timestamp.
std::vector<std::pair<Timestamp, int64_t>> fractionalUnixTimestampCases() {
  return {
      // 1969-12-31 23:59:59.500000.
      {Timestamp(-1, 500'000'000), 0},
      // 1969-12-31 23:59:58.500000.
      {Timestamp(-2, 500'000'000), -1},
      // 1969-12-31 23:59:59.999999.
      {Timestamp(-1, 999'999'000), 0},
      // 1970-01-01 00:00:00.500000: positive fractional is unaffected.
      {Timestamp(0, 500'000'000), 0},
  };
}

class DateTimeFunctionsTest : public SparkFunctionBaseTest {
 public:
  static constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
  static constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
  static constexpr int16_t kMinSmallint = std::numeric_limits<int16_t>::min();
  static constexpr int16_t kMaxSmallint = std::numeric_limits<int16_t>::max();
  static constexpr int8_t kMinTinyint = std::numeric_limits<int8_t>::min();
  static constexpr int8_t kMaxTinyint = std::numeric_limits<int8_t>::max();
  static constexpr int64_t kMinBigint = std::numeric_limits<int64_t>::min();
  static constexpr int64_t kMaxBigint = std::numeric_limits<int64_t>::max();

 protected:
  void setQueryTimeZone(const std::string& timeZone) {
    queryCtx_->testingOverrideConfigUnsafe({
        {core::QueryConfig::kSessionTimezone, timeZone},
        {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
    });
  }

  void enableLegacyFormatter() {
    queryCtx_->testingOverrideConfigUnsafe({
        {SparkQueryConfig::qualify(SparkQueryConfig::kLegacyDateFormatter),
         "true"},
    });
  }

  void enableAnsiMode() {
    queryCtx_->testingOverrideConfigUnsafe({
        {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"},
    });
  }

  template <typename TOutput, typename TValue>
  std::optional<TOutput> evaluateDateFuncOnce(
      const std::string& expr,
      const std::optional<int32_t>& date,
      const std::optional<TValue>& value) {
    return evaluateOnce<TOutput>(
        expr,
        makeRowVector(
            {makeNullableFlatVector(
                 std::vector<std::optional<int32_t>>{date}, DATE()),
             makeNullableFlatVector(
                 std::vector<std::optional<TValue>>{value})}));
  }

  template <typename T>
  auto secondsToTimestamp(T seconds) {
    return evaluateOnce<Timestamp, T>("timestamp_seconds(c0)", seconds);
  }
};

TEST_F(DateTimeFunctionsTest, toUtcTimestamp) {
  const auto toUtcTimestamp = [&](const StringView& ts, const std::string& tz) {
    auto timestamp = std::make_optional<Timestamp>(parseTimestamp(ts));
    auto result = evaluateOnce<Timestamp>(
        "to_utc_timestamp(c0, c1)",
        timestamp,
        std::make_optional<std::string>(tz));
    return timestampToString(result.value());
  };
  EXPECT_EQ(
      "2015-07-24T07:00:00.000000000",
      toUtcTimestamp("2015-07-24 00:00:00", "America/Los_Angeles"));
  EXPECT_EQ(
      "2015-01-24T08:00:00.000000000",
      toUtcTimestamp("2015-01-24 00:00:00", "America/Los_Angeles"));
  EXPECT_EQ(
      "2015-01-24T00:00:00.000000000",
      toUtcTimestamp("2015-01-24 00:00:00", "UTC"));
  EXPECT_EQ(
      "2015-01-24T00:00:00.000000000",
      toUtcTimestamp("2015-01-24 05:30:00", "Asia/Kolkata"));
  EXPECT_EQ(
      "2015-01-23T16:00:00.000000000",
      toUtcTimestamp("2015-01-24 00:00:00", "+08:00"));
  EXPECT_EQ(
      "2024-03-10T08:01:58.000000000",
      toUtcTimestamp("2024-03-10 02:01:58", "America/Chicago"));
  VELOX_ASSERT_THROW(
      toUtcTimestamp("2015-01-24 00:00:00", "Asia/Ooty"),
      "Unknown time zone: 'Asia/Ooty'");
}

TEST_F(DateTimeFunctionsTest, fromUtcTimestamp) {
  const auto fromUtcTimestamp = [&](const StringView& ts,
                                    const std::string& tz) {
    auto timestamp = std::make_optional<Timestamp>(parseTimestamp(ts));
    auto result = evaluateOnce<Timestamp>(
        "from_utc_timestamp(c0, c1)",
        timestamp,
        std::make_optional<std::string>(tz));
    return timestampToString(result.value());
  };
  EXPECT_EQ(
      "2015-07-24T00:00:00.000000000",
      fromUtcTimestamp("2015-07-24 07:00:00", "America/Los_Angeles"));
  EXPECT_EQ(
      "2015-01-24T00:00:00.000000000",
      fromUtcTimestamp("2015-01-24 08:00:00", "America/Los_Angeles"));
  EXPECT_EQ(
      "2015-01-24T00:00:00.000000000",
      fromUtcTimestamp("2015-01-24 00:00:00", "UTC"));
  EXPECT_EQ(
      "2015-01-24T05:30:00.000000000",
      fromUtcTimestamp("2015-01-24 00:00:00", "Asia/Kolkata"));
  EXPECT_EQ(
      "2015-01-24T08:00:00.000000000",
      fromUtcTimestamp("2015-01-24 00:00:00", "+08:00"));
  VELOX_ASSERT_THROW(
      fromUtcTimestamp("2015-01-24 00:00:00", "Asia/Ooty"),
      "Unknown time zone: 'Asia/Ooty'");
}

TEST_F(DateTimeFunctionsTest, toFromUtcTimestamp) {
  const auto toFromUtcTimestamp = [&](const StringView& ts,
                                      const std::string& tz) {
    auto timestamp = std::make_optional<Timestamp>(parseTimestamp(ts));
    auto result = evaluateOnce<Timestamp>(
        "to_utc_timestamp(from_utc_timestamp(c0, c1), c1)",
        timestamp,
        std::make_optional<std::string>(tz));
    return timestampToString(result.value());
  };
  EXPECT_EQ(
      "2015-07-24T07:00:00.000000000",
      toFromUtcTimestamp("2015-07-24 07:00:00", "America/Los_Angeles"));
  EXPECT_EQ(
      "2015-01-24T08:00:00.000000000",
      toFromUtcTimestamp("2015-01-24 08:00:00", "America/Los_Angeles"));
  EXPECT_EQ(
      "2015-01-24T00:00:00.000000000",
      toFromUtcTimestamp("2015-01-24 00:00:00", "UTC"));
  EXPECT_EQ(
      "2015-01-24T00:00:00.000000000",
      toFromUtcTimestamp("2015-01-24 00:00:00", "Asia/Kolkata"));
  VELOX_ASSERT_THROW(
      toFromUtcTimestamp("2015-01-24 00:00:00", "Asia/Ooty"),
      "Unknown time zone: 'Asia/Ooty'");
}

TEST_F(DateTimeFunctionsTest, year) {
  const auto year = [&](std::optional<Timestamp> date) {
    return evaluateOnce<int32_t>("year(c0)", date);
  };
  EXPECT_EQ(std::nullopt, year(std::nullopt));
  EXPECT_EQ(1970, year(Timestamp(0, 0)));
  EXPECT_EQ(1969, year(Timestamp(-1, 9000)));
  EXPECT_EQ(2096, year(Timestamp(4000000000, 0)));
  EXPECT_EQ(2096, year(Timestamp(4000000000, 123000000)));
  EXPECT_EQ(2001, year(Timestamp(998474645, 321000000)));
  EXPECT_EQ(2001, year(Timestamp(998423705, 321000000)));

  setQueryTimeZone("Pacific/Apia");

  EXPECT_EQ(std::nullopt, year(std::nullopt));
  EXPECT_EQ(1969, year(Timestamp(0, 0)));
  EXPECT_EQ(1969, year(Timestamp(-1, Timestamp::kMaxNanos)));
  EXPECT_EQ(2096, year(Timestamp(4000000000, 0)));
  EXPECT_EQ(2096, year(Timestamp(4000000000, 123000000)));
  EXPECT_EQ(2001, year(Timestamp(998474645, 321000000)));
  EXPECT_EQ(2001, year(Timestamp(998423705, 321000000)));
}

TEST_F(DateTimeFunctionsTest, yearDate) {
  const auto year = [&](std::optional<int32_t> date) {
    return evaluateOnce<int32_t>("year(c0)", DATE(), date);
  };
  EXPECT_EQ(std::nullopt, year(std::nullopt));
  EXPECT_EQ(1970, year(parseDate("1970-05-05")));
  EXPECT_EQ(1969, year(parseDate("1969-12-31")));
  EXPECT_EQ(2020, year(parseDate("2020-01-01")));
  EXPECT_EQ(1920, year(parseDate("1920-01-01")));
}

TEST_F(DateTimeFunctionsTest, weekOfYear) {
  const auto weekOfYear = [&](const char* dateString) {
    auto date = std::make_optional(parseDate(dateString));
    return evaluateOnce<int32_t>("week_of_year(c0)", DATE(), date).value();
  };

  EXPECT_EQ(1, weekOfYear("1919-12-31"));
  EXPECT_EQ(1, weekOfYear("1920-01-01"));
  EXPECT_EQ(1, weekOfYear("1920-01-04"));
  EXPECT_EQ(2, weekOfYear("1920-01-05"));
  EXPECT_EQ(53, weekOfYear("1960-01-01"));
  EXPECT_EQ(53, weekOfYear("1960-01-03"));
  EXPECT_EQ(1, weekOfYear("1960-01-04"));
  EXPECT_EQ(1, weekOfYear("1969-12-31"));
  EXPECT_EQ(1, weekOfYear("1970-01-01"));
  EXPECT_EQ(1, weekOfYear("0001-01-01"));
  EXPECT_EQ(52, weekOfYear("9999-12-31"));
  EXPECT_EQ(8, weekOfYear("2008-02-20"));
  EXPECT_EQ(15, weekOfYear("2015-04-08"));
  EXPECT_EQ(15, weekOfYear("2013-04-08"));

  // Test various cases where the last week of the previous year extends into
  // the next year.

  // Leap year that ends on Thursday.
  EXPECT_EQ(53, weekOfYear("2021-01-01"));
  // Leap year that ends on Friday.
  EXPECT_EQ(53, weekOfYear("2005-01-01"));
  // Leap year that ends on Saturday.
  EXPECT_EQ(52, weekOfYear("2017-01-01"));
  // Common year that ends on Thursday.
  EXPECT_EQ(53, weekOfYear("2016-01-01"));
  // Common year that ends on Friday.
  EXPECT_EQ(52, weekOfYear("2022-01-01"));
  // Common year that ends on Saturday.
  EXPECT_EQ(52, weekOfYear("2023-01-01"));
}

TEST_F(DateTimeFunctionsTest, unixDate) {
  const auto unixDate = [&](const std::string& date) {
    return evaluateOnce<int32_t>(
        "unix_date(c0)", DATE(), std::make_optional<int32_t>(parseDate(date)));
  };

  EXPECT_EQ(unixDate("1970-01-01"), 0);
  EXPECT_EQ(unixDate("1970-01-02"), 1);
  EXPECT_EQ(unixDate("1969-12-31"), -1);
  EXPECT_EQ(unixDate("1970-02-01"), 31);
  EXPECT_EQ(unixDate("1971-01-31"), 395);
  EXPECT_EQ(unixDate("1971-01-01"), 365);
  EXPECT_EQ(unixDate("1972-02-29"), 365 + 365 + 30 + 29);
  EXPECT_EQ(unixDate("1971-03-01"), 365 + 30 + 28 + 1);
  EXPECT_EQ(unixDate("5881580-07-11"), kMax);
  EXPECT_EQ(unixDate("-5877641-06-23"), kMin);
}

TEST_F(DateTimeFunctionsTest, unixTimestamp) {
  const auto unixTimestamp = [&](std::optional<StringView> dateStr) {
    return evaluateOnce<int64_t>("unix_timestamp(c0)", dateStr);
  };

  EXPECT_EQ(0, unixTimestamp("1970-01-01 00:00:00"));
  EXPECT_EQ(1, unixTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(61, unixTimestamp("1970-01-01 00:01:01"));

  setQueryTimeZone("America/Los_Angeles");

  EXPECT_EQ(28800, unixTimestamp("1970-01-01 00:00:00"));
  EXPECT_EQ(1670859931, unixTimestamp("2022-12-12 07:45:31"));

  // Empty or malformed input returns null.
  EXPECT_EQ(std::nullopt, unixTimestamp(std::nullopt));
  EXPECT_EQ(std::nullopt, unixTimestamp("1970-01-01"));
  EXPECT_EQ(std::nullopt, unixTimestamp("00:00:00"));
  EXPECT_EQ(std::nullopt, unixTimestamp(""));
  EXPECT_EQ(std::nullopt, unixTimestamp("malformed input"));
  enableLegacyFormatter();
  EXPECT_EQ(std::nullopt, unixTimestamp(""));
  EXPECT_EQ(std::nullopt, unixTimestamp("malformed input"));
}

TEST_F(DateTimeFunctionsTest, unixTimestampCurrent) {
  // Need a mock row vector so we can pump exactly one record out.
  auto mockRowVector =
      makeRowVector({BaseVector::createNullConstant(UNKNOWN(), 1, pool())});

  // Safe bet that unix epoch (in seconds) should be between 500M and 5B.
  auto epoch = evaluateOnce<int64_t>("unix_timestamp()", mockRowVector);
  EXPECT_GE(epoch, 500'000'000);
  EXPECT_LT(epoch, 5'000'000'000);

  // Spark doesn't seem to adjust based on timezones.
  auto gmtEpoch = evaluateOnce<int64_t>("unix_timestamp()", mockRowVector);
  setQueryTimeZone("America/Los_Angeles");
  auto laEpoch = evaluateOnce<int64_t>("unix_timestamp()", mockRowVector);
  EXPECT_EQ(gmtEpoch, laEpoch);
}

TEST_F(DateTimeFunctionsTest, unixTimestampCustomFormat) {
  const auto unixTimestamp = [&](std::optional<StringView> dateStr,
                                 std::optional<StringView> formatStr) {
    return evaluateOnce<int64_t>("unix_timestamp(c0, c1)", dateStr, formatStr);
  };

  EXPECT_EQ(0, unixTimestamp("1970-01-01", "yyyy-MM-dd"));
  EXPECT_EQ(-31536000, unixTimestamp("1969", "YYYY"));
  EXPECT_EQ(86400, unixTimestamp("1970-01-02", "yyyy-MM-dd"));
  EXPECT_EQ(86410, unixTimestamp("1970-01-02 00:00:10", "yyyy-MM-dd HH:mm:ss"));

  // Literal.
  EXPECT_EQ(
      1670831131,
      unixTimestamp("2022-12-12 asd 07:45:31", "yyyy-MM-dd 'asd' HH:mm:ss"));

  // Invalid format pattern throws (unclosed quoted literal).
  VELOX_ASSERT_USER_THROW(
      unixTimestamp("2022-12-12 asd 07:45:31", "yyyy-MM-dd 'asd HH:mm:ss"),
      "No closing single quote for literal");

  setQueryTimeZone("America/Chicago");
  // Verify the gap time 2024-03-10 02:01:58 is correctly handled.
  EXPECT_EQ(
      1710057718, unixTimestamp("2024-03-10 02:01:58", "yyyy-MM-dd HH:mm:ss"));
}

TEST_F(DateTimeFunctionsTest, unixTimestampTimestampInput) {
  const auto unixTimestamp = [&](std::optional<Timestamp> timestamp) {
    return evaluateOnce<int64_t>("unix_timestamp(c0)", timestamp);
  };
  const auto toUnixTimestamp = [&](std::optional<Timestamp> timestamp) {
    return evaluateOnce<int64_t>("to_unix_timestamp(c0)", timestamp);
  };
  EXPECT_EQ(0, unixTimestamp(Timestamp(0, 0)));
  EXPECT_EQ(1, unixTimestamp(Timestamp(1, 990)));
  EXPECT_EQ(61, unixTimestamp(Timestamp(61, 0)));
  EXPECT_EQ(-1, unixTimestamp(Timestamp(-1, 0)));
  EXPECT_EQ(1739933174, unixTimestamp(Timestamp(1739933174, 0)));
  EXPECT_EQ(-1739933174, unixTimestamp(Timestamp(-1739933174, 0)));
  EXPECT_EQ(kMax, unixTimestamp(Timestamp(kMax, 0)));
  EXPECT_EQ(kMin, unixTimestamp(Timestamp(kMin, 0)));

  for (const auto& [timestamp, expected] : fractionalUnixTimestampCases()) {
    SCOPED_TRACE(timestamp.toString());
    EXPECT_EQ(expected, unixTimestamp(timestamp));
    EXPECT_EQ(expected, toUnixTimestamp(timestamp));
  }
}

TEST_F(DateTimeFunctionsTest, unixTimestampTimestampUtcInput) {
  const auto unixTimestamp = [&](std::optional<Timestamp> timestamp) {
    return evaluateOnce<int64_t>(
        "unix_timestamp(c0)", TIMESTAMP_UTC(), timestamp);
  };
  const auto toUnixTimestamp = [&](std::optional<Timestamp> timestamp) {
    return evaluateOnce<int64_t>(
        "to_unix_timestamp(c0)", TIMESTAMP_UTC(), timestamp);
  };
  EXPECT_EQ(0, unixTimestamp(Timestamp(0, 0)));
  EXPECT_EQ(1, unixTimestamp(Timestamp(1, 990)));
  EXPECT_EQ(61, unixTimestamp(Timestamp(61, 0)));
  EXPECT_EQ(-1, unixTimestamp(Timestamp(-1, 0)));

  // TIMESTAMP UTC must not be affected by session timezone.
  setQueryTimeZone("Pacific/Apia");
  EXPECT_EQ(1739933174, unixTimestamp(Timestamp(1739933174, 0)));
  EXPECT_EQ(-1739933174, unixTimestamp(Timestamp(-1739933174, 0)));
  EXPECT_EQ(kMax, unixTimestamp(Timestamp(kMax, 0)));
  EXPECT_EQ(kMin, unixTimestamp(Timestamp(kMin, 0)));

  for (const auto& [timestamp, expected] : fractionalUnixTimestampCases()) {
    SCOPED_TRACE(timestamp.toString());
    EXPECT_EQ(expected, unixTimestamp(timestamp));
    EXPECT_EQ(expected, toUnixTimestamp(timestamp));
  }
}

TEST_F(DateTimeFunctionsTest, unixTimestampDateInput) {
  const auto unixTimestamp = [&](std::optional<int32_t> date) {
    return evaluateOnce<int64_t>("unix_timestamp(c0)", {DATE()}, date);
  };
  EXPECT_EQ(0, unixTimestamp(parseDate("1970-01-01")));
  EXPECT_EQ(1727740800, unixTimestamp(parseDate("2024-10-01")));
  EXPECT_EQ(-126065894400, unixTimestamp(parseDate("-2025-02-18")));
  setQueryTimeZone("America/Los_Angeles");
  EXPECT_EQ(1727766000, unixTimestamp(parseDate("2024-10-01")));
  EXPECT_EQ(-126065866022, unixTimestamp(parseDate("-2025-02-18")));
  EXPECT_EQ(2398320000, unixTimestamp(parseDate("2045-12-31")));
  VELOX_ASSERT_USER_THROW(
      unixTimestamp(kMax),
      "Could not convert date 5881580-07-11 to unix timestamp.");
  VELOX_ASSERT_USER_THROW(
      unixTimestamp(kMin),
      "Could not convert date -5877641-06-23 to unix timestamp.");
}

// unix_timestamp and to_unix_timestamp are aliases.
TEST_F(DateTimeFunctionsTest, toUnixTimestamp) {
  std::optional<StringView> dateStr = "1970-01-01 08:32:11"_sv;
  std::optional<StringView> formatStr = "YYYY-MM-dd HH:mm:ss"_sv;

  EXPECT_EQ(
      evaluateOnce<int64_t>("unix_timestamp(c0)", dateStr),
      evaluateOnce<int64_t>("to_unix_timestamp(c0)", dateStr));
  EXPECT_EQ(
      evaluateOnce<int64_t>("unix_timestamp(c0, c1)", dateStr, formatStr),
      evaluateOnce<int64_t>("to_unix_timestamp(c0, c1)", dateStr, formatStr));

  // to_unix_timestamp does not provide an overoaded without any parameters.
  EXPECT_THROW(evaluateOnce<int64_t>("to_unix_timestamp()"), VeloxUserError);
}

TEST_F(DateTimeFunctionsTest, unixTimestampAnsiErrors) {
  enableAnsiMode();

  const auto unixTimestamp = [&](std::optional<StringView> dateStr) {
    return evaluateOnce<int64_t>("unix_timestamp(c0)", dateStr);
  };

  const auto toUnixTimestamp = [&](std::optional<StringView> dateStr) {
    return evaluateOnce<int64_t>("to_unix_timestamp(c0)", dateStr);
  };

  const auto unixTimestampFmt = [&](std::optional<StringView> dateStr,
                                    std::optional<StringView> formatStr) {
    return evaluateOnce<int64_t>("unix_timestamp(c0, c1)", dateStr, formatStr);
  };

  const auto toUnixTimestampFmt = [&](std::optional<StringView> dateStr,
                                      std::optional<StringView> formatStr) {
    return evaluateOnce<int64_t>(
        "to_unix_timestamp(c0, c1)", dateStr, formatStr);
  };

  // Valid inputs, both function names.
  EXPECT_EQ(0, unixTimestamp("1970-01-01 00:00:00"));
  EXPECT_EQ(0, toUnixTimestamp("1970-01-01 00:00:00"));
  EXPECT_EQ(0, unixTimestampFmt("1970-01-01", "yyyy-MM-dd"));
  EXPECT_EQ(0, toUnixTimestampFmt("1970-01-01", "yyyy-MM-dd"));

  // Parse failure throws under ANSI, both function names.
  VELOX_ASSERT_USER_THROW(
      unixTimestamp("malformed input"), "Invalid date format");
  VELOX_ASSERT_USER_THROW(
      toUnixTimestamp("malformed input"), "Invalid date format");
  VELOX_ASSERT_USER_THROW(
      unixTimestampFmt("malformed input", "yyyy-MM-dd"), "Invalid date format");
  VELOX_ASSERT_USER_THROW(
      toUnixTimestampFmt("malformed input", "yyyy-MM-dd"),
      "Invalid date format");

  // Invalid format pattern throws, both function names.
  VELOX_ASSERT_USER_THROW(
      unixTimestampFmt("2022-12-12 asd 07:45:31", "yyyy-MM-dd 'asd HH:mm:ss"),
      "No closing single quote for literal");
  VELOX_ASSERT_USER_THROW(
      toUnixTimestampFmt("2022-12-12 asd 07:45:31", "yyyy-MM-dd 'asd HH:mm:ss"),
      "No closing single quote for literal");

  // Legacy formatter: same pattern returns NULL instead.
  enableLegacyFormatter();
  EXPECT_EQ(
      std::nullopt,
      unixTimestampFmt("2022-12-12 asd 07:45:31", "yyyy-MM-dd 'asd HH:mm:ss"));
}

TEST_F(DateTimeFunctionsTest, tryUnixTimestampAnsi) {
  enableAnsiMode();

  // TRY swallows the ANSI error, both function names.
  EXPECT_EQ(
      evaluateOnce<int64_t>(
          "try(unix_timestamp(c0))",
          std::optional<StringView>("malformed input")),
      std::nullopt);
  EXPECT_EQ(
      evaluateOnce<int64_t>(
          "try(to_unix_timestamp(c0))",
          std::optional<StringView>("malformed input")),
      std::nullopt);
  EXPECT_EQ(
      evaluateOnce<int64_t>(
          "try(unix_timestamp(c0))",
          std::optional<StringView>("1970-01-01 00:00:00")),
      0);
  EXPECT_EQ(
      evaluateOnce<int64_t>(
          "try(to_unix_timestamp(c0))",
          std::optional<StringView>("1970-01-01 00:00:00")),
      0);
}

TEST_F(DateTimeFunctionsTest, makeDate) {
  const auto makeDate = [&](std::optional<int32_t> year,
                            std::optional<int32_t> month,
                            std::optional<int32_t> day) {
    return evaluateOnce<int32_t>("make_date(c0, c1, c2)", year, month, day);
  };
  EXPECT_EQ(makeDate(1920, 1, 25), parseDate("1920-01-25"));
  EXPECT_EQ(makeDate(-10, 1, 30), parseDate("-0010-01-30"));

  EXPECT_EQ(makeDate(kMax, 12, 15), std::nullopt);

  // Day-count overflow always throws, not gated by ANSI.
  constexpr const int32_t kJodaMaxYear{292278994};
  VELOX_ASSERT_USER_THROW(
      makeDate(kJodaMaxYear - 10, 12, 15),
      fmt::format("Date out of range: {}-12-15", kJodaMaxYear - 10));

  // Year within +-999999999 but outside the supported date range:
  // unconditional day-count overflow.
  VELOX_ASSERT_USER_THROW(
      makeDate(300'000'000, 1, 1), "Date out of range: 300000000-1-1");
  VELOX_ASSERT_USER_THROW(
      makeDate(-300'000'000, 1, 1), "Date out of range: -300000000-1-1");
  // Leap year by the Gregorian rule, so Feb 29 is otherwise calendar-valid:
  // still unconditional day-count overflow.
  VELOX_ASSERT_USER_THROW(
      makeDate(300'000'000, 2, 29), "Date out of range: 300000000-2-29");
  // Year beyond +-999999999: ANSI-gated like invalid month/day.
  EXPECT_EQ(makeDate(1'000'000'000, 1, 1), std::nullopt);
  // Not a leap year, so Feb 29 is calendar-invalid: ANSI-gated even for a
  // year this large.
  EXPECT_EQ(makeDate(300'000'001, 2, 29), std::nullopt);

  // INTEGER day-count boundary.
  EXPECT_EQ(makeDate(5'881'580, 7, 11), kMax);
  VELOX_ASSERT_USER_THROW(
      makeDate(5'881'580, 7, 12), "Date out of range: 5881580-7-12");
  EXPECT_EQ(makeDate(-5'877'641, 6, 23), kMin);
  VELOX_ASSERT_USER_THROW(
      makeDate(-5'877'641, 6, 22), "Date out of range: -5877641-6-22");

  EXPECT_EQ(makeDate(2021, 13, 1), std::nullopt);
  EXPECT_EQ(makeDate(2022, 3, 35), std::nullopt);

  EXPECT_EQ(makeDate(2023, 4, 31), std::nullopt);
  EXPECT_EQ(makeDate(2023, 3, 31), parseDate("2023-03-31"));

  EXPECT_EQ(makeDate(2023, 2, 29), std::nullopt);
  EXPECT_EQ(makeDate(2023, 3, 29), parseDate("2023-03-29"));

  // Under ANSI mode, invalid inputs throw instead of returning NULL.
  enableAnsiMode();
  EXPECT_EQ(makeDate(2023, 3, 31), parseDate("2023-03-31"));
  VELOX_ASSERT_USER_THROW(
      makeDate(kMax, 12, 15), "Date out of range: 2147483647-12-15");
  VELOX_ASSERT_USER_THROW(
      makeDate(kJodaMaxYear - 10, 12, 15),
      fmt::format("Date out of range: {}-12-15", kJodaMaxYear - 10));
  VELOX_ASSERT_USER_THROW(
      makeDate(2021, 13, 1), "Date out of range: 2021-13-1");
  VELOX_ASSERT_USER_THROW(
      makeDate(2022, 3, 35), "Date out of range: 2022-3-35");
  VELOX_ASSERT_USER_THROW(
      makeDate(2023, 4, 31), "Date out of range: 2023-4-31");
  VELOX_ASSERT_USER_THROW(
      makeDate(2023, 2, 29), "Date out of range: 2023-2-29");
  VELOX_ASSERT_USER_THROW(
      makeDate(300'000'001, 2, 29), "Date out of range: 300000001-2-29");
}

TEST_F(DateTimeFunctionsTest, tryMakeDateAnsi) {
  enableAnsiMode();

  // The generic TRY special form swallows the ANSI error and returns NULL,
  // regardless of the ANSI setting.
  EXPECT_EQ(
      evaluateOnce<int32_t>(
          "try(make_date(c0, c1, c2))",
          std::optional<int32_t>(2021),
          std::optional<int32_t>(13),
          std::optional<int32_t>(1)),
      std::nullopt);
  EXPECT_EQ(
      evaluateOnce<int32_t>(
          "try(make_date(c0, c1, c2))",
          std::optional<int32_t>(2023),
          std::optional<int32_t>(3),
          std::optional<int32_t>(31)),
      parseDate("2023-03-31"));
}

TEST_F(DateTimeFunctionsTest, lastDay) {
  const auto lastDayFunc = [&](const std::optional<int32_t> date) {
    return evaluateOnce<int32_t>("last_day(c0)", DATE(), date);
  };

  const auto lastDay = [&](const std::string& dateStr) {
    return lastDayFunc(parseDate(dateStr));
  };

  const auto parseDateStr = [&](const std::string& dateStr) {
    return parseDate(dateStr);
  };

  EXPECT_EQ(lastDay("2015-02-28"), parseDateStr("2015-02-28"));
  EXPECT_EQ(lastDay("2015-03-27"), parseDateStr("2015-03-31"));
  EXPECT_EQ(lastDay("2015-04-26"), parseDateStr("2015-04-30"));
  EXPECT_EQ(lastDay("2015-05-25"), parseDateStr("2015-05-31"));
  EXPECT_EQ(lastDay("2015-06-24"), parseDateStr("2015-06-30"));
  EXPECT_EQ(lastDay("2015-07-23"), parseDateStr("2015-07-31"));
  EXPECT_EQ(lastDay("2015-08-01"), parseDateStr("2015-08-31"));
  EXPECT_EQ(lastDay("2015-09-02"), parseDateStr("2015-09-30"));
  EXPECT_EQ(lastDay("2015-10-03"), parseDateStr("2015-10-31"));
  EXPECT_EQ(lastDay("2015-11-04"), parseDateStr("2015-11-30"));
  EXPECT_EQ(lastDay("2015-12-05"), parseDateStr("2015-12-31"));
  EXPECT_EQ(lastDay("2016-01-06"), parseDateStr("2016-01-31"));
  EXPECT_EQ(lastDay("2016-02-07"), parseDateStr("2016-02-29"));
  VELOX_ASSERT_THROW(
      lastDay("5881580-07-11"), "Integer overflow in last_day(5881580-07-11)")
  EXPECT_EQ(lastDayFunc(std::nullopt), std::nullopt);
}

TEST_F(DateTimeFunctionsTest, dateFromUnixDate) {
  const auto dateFromUnixDate = [&](std::optional<int32_t> value) {
    return evaluateOnce<int32_t>("date_from_unix_date(c0)", value);
  };

  // Basic tests
  EXPECT_EQ(parseDate("1970-01-01"), dateFromUnixDate(0));
  EXPECT_EQ(parseDate("1970-01-02"), dateFromUnixDate(1));
  EXPECT_EQ(parseDate("1969-12-31"), dateFromUnixDate(-1));
  EXPECT_EQ(parseDate("1970-02-01"), dateFromUnixDate(31));
  EXPECT_EQ(parseDate("1971-01-31"), dateFromUnixDate(395));
  EXPECT_EQ(parseDate("1971-01-01"), dateFromUnixDate(365));

  // Leap year tests
  EXPECT_EQ(parseDate("1972-02-29"), dateFromUnixDate(365 + 365 + 30 + 29));
  EXPECT_EQ(parseDate("1971-03-01"), dateFromUnixDate(365 + 30 + 28 + 1));

  // Min and max value tests
  EXPECT_EQ(parseDate("5881580-07-11"), dateFromUnixDate(kMax));
  EXPECT_EQ(parseDate("-5877641-06-23"), dateFromUnixDate(kMin));
}

TEST_F(DateTimeFunctionsTest, dateAdd) {
  const auto dateAdd = [&](const std::string& dateStr,
                           std::optional<int32_t> value) {
    return evaluateDateFuncOnce<int32_t, int32_t>(
        "date_add(c0, c1)", parseDate(dateStr), value);
  };

  // Check simple tests.
  EXPECT_EQ(parseDate("2019-03-01"), dateAdd("2019-03-01", 0));
  EXPECT_EQ(parseDate("2019-03-01"), dateAdd("2019-02-28", 1));

  // Account for the last day of a year-month
  EXPECT_EQ(parseDate("2020-02-29"), dateAdd("2019-01-30", 395));
  EXPECT_EQ(parseDate("2020-02-29"), dateAdd("2019-01-30", 395));

  // Check for negative intervals
  EXPECT_EQ(parseDate("2019-02-28"), dateAdd("2020-02-29", -366));
  EXPECT_EQ(parseDate("2019-02-28"), dateAdd("2020-02-29", -366));

  // Check for minimum and maximum tests.
  EXPECT_EQ(parseDate("5881580-07-11"), dateAdd("1970-01-01", kMax));
  EXPECT_EQ(parseDate("1969-12-31"), dateAdd("-5877641-06-23", kMax));
  EXPECT_EQ(parseDate("-5877641-06-23"), dateAdd("1970-01-01", kMin));
  EXPECT_EQ(parseDate("1969-12-31"), dateAdd("5881580-07-11", kMin));
  EXPECT_EQ(parseDate("5881580-07-10"), dateAdd("1969-12-31", kMax));

  EXPECT_EQ(parseDate("-5877587-07-11"), dateAdd("2024-01-22", kMax - 1));
  EXPECT_EQ(parseDate("-5877587-07-12"), dateAdd("2024-01-22", kMax));
}

TEST_F(DateTimeFunctionsTest, dateAddSmallint) {
  const auto dateAdd = [&](const std::string& dateStr,
                           std::optional<int16_t> value) {
    return evaluateDateFuncOnce<int32_t, int16_t>(
        "date_add(c0, c1)", parseDate(dateStr), value);
  };

  // Check simple tests.
  EXPECT_EQ(parseDate("2019-03-01"), dateAdd("2019-03-01", 0));
  EXPECT_EQ(parseDate("2019-03-01"), dateAdd("2019-02-28", 1));

  // Account for the last day of a year-month
  EXPECT_EQ(parseDate("2020-02-29"), dateAdd("2019-01-30", 395));
  EXPECT_EQ(parseDate("2020-02-29"), dateAdd("2019-01-30", 395));

  // Check for negative intervals
  EXPECT_EQ(parseDate("2019-02-28"), dateAdd("2020-02-29", -366));
  EXPECT_EQ(parseDate("2019-02-28"), dateAdd("2020-02-29", -366));

  // Check for minimum and maximum tests.
  EXPECT_EQ(parseDate("2059-09-17"), dateAdd("1969-12-31", kMaxSmallint));
  EXPECT_EQ(parseDate("1880-04-13"), dateAdd("1969-12-31", kMinSmallint));

  EXPECT_EQ(parseDate("2113-10-09"), dateAdd("2024-01-22", kMaxSmallint));
}

TEST_F(DateTimeFunctionsTest, dateAddTinyint) {
  const auto dateAdd = [&](const std::string& dateStr,
                           std::optional<int8_t> value) {
    return evaluateDateFuncOnce<int32_t, int8_t>(
        "date_add(c0, c1)", parseDate(dateStr), value);
  };
  // Check simple tests.
  EXPECT_EQ(parseDate("2019-03-01"), dateAdd("2019-03-01", 0));
  EXPECT_EQ(parseDate("2019-03-01"), dateAdd("2019-02-28", 1));

  EXPECT_EQ(parseDate("1970-05-07"), dateAdd("1969-12-31", kMaxTinyint));

  EXPECT_EQ(parseDate("1969-08-25"), dateAdd("1969-12-31", kMinTinyint));

  EXPECT_EQ(parseDate("2024-05-28"), dateAdd("2024-01-22", kMaxTinyint));
}

TEST_F(DateTimeFunctionsTest, dateSub) {
  const auto dateSub = [&](const std::string& dateStr,
                           std::optional<int32_t> value) {
    return evaluateDateFuncOnce<int32_t, int32_t>(
        "date_sub(c0, c1)", parseDate(dateStr), value);
  };

  // Check simple tests.
  EXPECT_EQ(parseDate("2019-03-01"), dateSub("2019-03-01", 0));
  EXPECT_EQ(parseDate("2019-02-28"), dateSub("2019-03-01", 1));

  // Account for the last day of a year-month.
  EXPECT_EQ(parseDate("2019-01-30"), dateSub("2020-02-29", 395));

  // Check for negative intervals.
  EXPECT_EQ(parseDate("2020-02-29"), dateSub("2019-02-28", -366));

  // Check for minimum and maximum tests.
  EXPECT_EQ(parseDate("-5877641-06-23"), dateSub("1969-12-31", kMax));
  EXPECT_EQ(parseDate("1970-01-01"), dateSub("5881580-07-11", kMax));
  EXPECT_EQ(parseDate("1970-01-01"), dateSub("-5877641-06-23", kMin));
  EXPECT_EQ(parseDate("5881580-07-11"), dateSub("1969-12-31", kMin));

  EXPECT_EQ(parseDate("-5877588-12-28"), dateSub("2023-07-10", kMin + 1));
  EXPECT_EQ(parseDate("-5877588-12-29"), dateSub("2023-07-10", kMin));
}

TEST_F(DateTimeFunctionsTest, dateSubSmallint) {
  const auto dateSub = [&](const std::string& dateStr,
                           std::optional<int16_t> value) {
    return evaluateDateFuncOnce<int32_t, int16_t>(
        "date_sub(c0, c1)", parseDate(dateStr), value);
  };

  // Check simple tests.
  EXPECT_EQ(parseDate("2019-03-01"), dateSub("2019-03-01", 0));
  EXPECT_EQ(parseDate("2019-02-28"), dateSub("2019-03-01", 1));

  // Account for the last day of a year-month.
  EXPECT_EQ(parseDate("2019-01-30"), dateSub("2020-02-29", 395));

  // Check for negative intervals.
  EXPECT_EQ(parseDate("2020-02-29"), dateSub("2019-02-28", -366));

  EXPECT_EQ(parseDate("1880-04-15"), dateSub("1970-01-01", kMaxSmallint));
  EXPECT_EQ(parseDate("2059-09-19"), dateSub("1970-01-01", kMinSmallint));

  EXPECT_EQ(parseDate("2113-03-28"), dateSub("2023-07-10", kMinSmallint));
}

TEST_F(DateTimeFunctionsTest, dateSubTinyint) {
  const auto dateSub = [&](const std::string& dateStr,
                           std::optional<int8_t> value) {
    return evaluateDateFuncOnce<int32_t, int8_t>(
        "date_sub(c0, c1)", parseDate(dateStr), value);
  };

  // Check simple tests.
  EXPECT_EQ(parseDate("2019-03-01"), dateSub("2019-03-01", 0));
  EXPECT_EQ(parseDate("2019-02-28"), dateSub("2019-03-01", 1));

  EXPECT_EQ(parseDate("1969-08-27"), dateSub("1970-01-01", kMaxTinyint));
  EXPECT_EQ(parseDate("1970-05-09"), dateSub("1970-01-01", kMinTinyint));

  EXPECT_EQ(parseDate("2023-11-15"), dateSub("2023-07-10", kMinTinyint));
}

TEST_F(DateTimeFunctionsTest, dayOfYear) {
  const auto day = [&](std::optional<int32_t> date) {
    return evaluateOnce<int32_t>("dayofyear(c0)", DATE(), date);
  };
  EXPECT_EQ(std::nullopt, day(std::nullopt));
  EXPECT_EQ(100, day(parseDate("2016-04-09")));
  EXPECT_EQ(235, day(parseDate("2023-08-23")));
  EXPECT_EQ(1, day(parseDate("1970-01-01")));
}

TEST_F(DateTimeFunctionsTest, dayOfMonth) {
  const auto day = [&](std::optional<int32_t> date) {
    return evaluateOnce<int32_t>("dayofmonth(c0)", DATE(), date);
  };
  EXPECT_EQ(std::nullopt, day(std::nullopt));
  EXPECT_EQ(30, day(parseDate("2009-07-30")));
  EXPECT_EQ(23, day(parseDate("2023-08-23")));
}

TEST_F(DateTimeFunctionsTest, dayOfWeekDate) {
  const auto dayOfWeek = [&](std::optional<int32_t> date) {
    return evaluateOnce<int32_t>("dayofweek(c0)", DATE(), date);
  };

  EXPECT_EQ(std::nullopt, dayOfWeek(std::nullopt));
  EXPECT_EQ(5, dayOfWeek(0));
  EXPECT_EQ(4, dayOfWeek(-1));
  EXPECT_EQ(7, dayOfWeek(-40));
  EXPECT_EQ(5, dayOfWeek(parseDate("2009-07-30")));
  EXPECT_EQ(1, dayOfWeek(parseDate("2023-08-20")));
  EXPECT_EQ(2, dayOfWeek(parseDate("2023-08-21")));
  EXPECT_EQ(3, dayOfWeek(parseDate("2023-08-22")));
  EXPECT_EQ(4, dayOfWeek(parseDate("2023-08-23")));
  EXPECT_EQ(5, dayOfWeek(parseDate("2023-08-24")));
  EXPECT_EQ(6, dayOfWeek(parseDate("2023-08-25")));
  EXPECT_EQ(7, dayOfWeek(parseDate("2023-08-26")));
  EXPECT_EQ(1, dayOfWeek(parseDate("2023-08-27")));
  EXPECT_EQ(6, dayOfWeek(parseDate("2011-05-06")));
  EXPECT_EQ(4, dayOfWeek(parseDate("2015-04-08")));
  EXPECT_EQ(7, dayOfWeek(parseDate("2017-05-27")));
  EXPECT_EQ(6, dayOfWeek(parseDate("1582-10-15")));
}

TEST_F(DateTimeFunctionsTest, weekdayDate) {
  const auto weekday = [&](std::optional<int32_t> value) {
    return evaluateOnce<int32_t>("weekday(c0)", DATE(), value);
  };

  EXPECT_EQ(3, weekday(0));
  EXPECT_EQ(2, weekday(-1));
  EXPECT_EQ(5, weekday(-40));
  EXPECT_EQ(3, weekday(parseDate("2009-07-30")));
  EXPECT_EQ(6, weekday(parseDate("2023-08-20")));
  EXPECT_EQ(0, weekday(parseDate("2023-08-21")));
  EXPECT_EQ(1, weekday(parseDate("2023-08-22")));
  EXPECT_EQ(2, weekday(parseDate("2023-08-23")));
  EXPECT_EQ(3, weekday(parseDate("2023-08-24")));
  EXPECT_EQ(4, weekday(parseDate("2023-08-25")));
  EXPECT_EQ(5, weekday(parseDate("2023-08-26")));
  EXPECT_EQ(6, weekday(parseDate("2023-08-27")));
  EXPECT_EQ(5, weekday(parseDate("2017-05-27")));
  EXPECT_EQ(2, weekday(parseDate("2015-04-08")));
  EXPECT_EQ(4, weekday(parseDate("2013-11-08")));
  EXPECT_EQ(4, weekday(parseDate("2011-05-06")));
  EXPECT_EQ(4, weekday(parseDate("1582-10-15")));
}

TEST_F(DateTimeFunctionsTest, dayNameDate) {
  const auto dayName = [&](std::optional<int32_t> date) {
    return evaluateOnce<std::string>("dayname(c0)", DATE(), date);
  };

  EXPECT_EQ(std::nullopt, dayName(std::nullopt));
  EXPECT_EQ("Thu", dayName(0)); // 1970-01-01
  EXPECT_EQ("Wed", dayName(-1)); // 1969-12-31
  EXPECT_EQ("Tue", dayName(-2)); // 1969-12-30
  EXPECT_EQ("Sun", dayName(parseDate("2023-08-20")));
  EXPECT_EQ("Mon", dayName(parseDate("2023-08-21")));
  EXPECT_EQ("Tue", dayName(parseDate("2023-08-22")));
  EXPECT_EQ("Wed", dayName(parseDate("2023-08-23")));
  EXPECT_EQ("Thu", dayName(parseDate("2023-08-24")));
  EXPECT_EQ("Fri", dayName(parseDate("2023-08-25")));
  EXPECT_EQ("Sat", dayName(parseDate("2023-08-26")));
  EXPECT_EQ(
      "Fri", dayName(parseDate("1582-10-15"))); // Gregorian calendar start.
}

TEST_F(DateTimeFunctionsTest, monthNameDate) {
  const auto monthName = [&](std::optional<int32_t> date) {
    return evaluateOnce<std::string>("monthname(c0)", DATE(), date);
  };

  // Test epoch date (1970-01-01).
  EXPECT_EQ("Jan", monthName(0));

  // Test various months across different years.
  EXPECT_EQ("Jan", monthName(parseDate("2017-01-27")));
  EXPECT_EQ("Feb", monthName(parseDate("2008-02-20")));
  EXPECT_EQ("May", monthName(parseDate("2011-05-06")));
  EXPECT_EQ("Aug", monthName(parseDate("2023-08-20")));
  EXPECT_EQ("Aug", monthName(parseDate("2023-08-21")));
  EXPECT_EQ(
      "Oct", monthName(parseDate("1582-10-15"))); // Gregorian calendar start.
}

TEST_F(DateTimeFunctionsTest, dateDiffDate) {
  const auto dateDiff = [&](std::optional<int32_t> endDate,
                            std::optional<int32_t> startDate) {
    return evaluateOnce<int32_t>(
        "datediff(c0, c1)", {DATE(), DATE()}, endDate, startDate);
  };

  // Simple tests.
  EXPECT_EQ(-1, dateDiff(parseDate("2019-02-28"), parseDate("2019-03-01")));
  EXPECT_EQ(-358, dateDiff(parseDate("2019-02-28"), parseDate("2020-02-21")));
  EXPECT_EQ(0, dateDiff(parseDate("1994-04-20"), parseDate("1994-04-20")));

  // Account for the last day of a year-month.
  EXPECT_EQ(395, dateDiff(parseDate("2020-02-29"), parseDate("2019-01-30")));

  // Check Large date.
  EXPECT_EQ(
      -737790, dateDiff(parseDate("2020-02-29"), parseDate("4040-02-29")));

  // Overflowed result, consistent with spark.
  EXPECT_EQ(
      2147474628,
      dateDiff(parseDate("-5877641-06-23"), parseDate("1994-09-12")));
}

TEST_F(DateTimeFunctionsTest, addMonths) {
  const auto addMonths = [&](const std::string& dateString,
                             std::optional<int32_t> value) {
    return evaluateOnce<int32_t>(
        "add_months(c0, c1)",
        {DATE(), INTEGER()},
        std::make_optional(parseDate(dateString)),
        value);
  };

  EXPECT_EQ(addMonths("2015-01-30", 1), parseDate("2015-02-28"));
  EXPECT_EQ(addMonths("2015-01-30", 11), parseDate("2015-12-30"));
  EXPECT_EQ(addMonths("2015-01-01", 10), parseDate("2015-11-01"));
  EXPECT_EQ(addMonths("2015-01-31", 24), parseDate("2017-01-31"));
  EXPECT_EQ(addMonths("2015-01-31", 8), parseDate("2015-09-30"));
  EXPECT_EQ(addMonths("2015-01-30", 0), parseDate("2015-01-30"));
  // The last day of Feb. 2016 is 29th.
  EXPECT_EQ(addMonths("2016-03-30", -1), parseDate("2016-02-29"));
  // The last day of Feb. 2015 is 28th.
  EXPECT_EQ(addMonths("2015-03-31", -1), parseDate("2015-02-28"));
  EXPECT_EQ(addMonths("2015-01-30", -2), parseDate("2014-11-30"));
  EXPECT_EQ(addMonths("2015-04-20", -24), parseDate("2013-04-20"));

  VELOX_ASSERT_THROW(
      addMonths("2023-07-10", kMin),
      fmt::format("Integer overflow in add_months(2023-07-10, {})", kMin));
  VELOX_ASSERT_THROW(
      addMonths("2023-07-10", kMax),
      fmt::format("Integer overflow in add_months(2023-07-10, {})", kMax));
}

TEST_F(DateTimeFunctionsTest, monthDate) {
  const auto month = [&](const std::string& dateString) {
    return evaluateOnce<int32_t>(
        "month(c0)", DATE(), std::make_optional(parseDate(dateString)));
  };

  EXPECT_EQ(4, month("2015-04-08"));
  EXPECT_EQ(11, month("2013-11-08"));
  EXPECT_EQ(1, month("1987-01-08"));
  EXPECT_EQ(8, month("1954-08-08"));
}

TEST_F(DateTimeFunctionsTest, quarterDate) {
  const auto quarter = [&](const std::string& dateString) {
    return evaluateOnce<int32_t>(
        "quarter(c0)", DATE(), std::make_optional(parseDate(dateString)));
  };

  EXPECT_EQ(2, quarter("2015-04-08"));
  EXPECT_EQ(4, quarter("2013-11-08"));
  EXPECT_EQ(1, quarter("1987-01-08"));
  EXPECT_EQ(3, quarter("1954-08-08"));
}

TEST_F(DateTimeFunctionsTest, nextDay) {
  const auto nextDay = [&](const std::string& date,
                           const std::string& dayOfWeek) {
    auto startDates =
        makeNullableFlatVector<int32_t>({parseDate(date)}, DATE());
    auto dayOfWeeks = makeNullableFlatVector<std::string>({dayOfWeek});

    auto result = evaluateOnce<int32_t>(
        fmt::format("next_day(c0, '{}')", dayOfWeek),
        makeRowVector({startDates}));

    auto anotherResult = evaluateOnce<int32_t>(
        "next_day(c0, c1)", makeRowVector({startDates, dayOfWeeks}));

    EXPECT_EQ(result, anotherResult);
    std::optional<std::string> res;
    if (result.has_value()) {
      res = DATE()->toString(result.value());
    }
    return res;
  };

  EXPECT_EQ(nextDay("2015-07-23", "Mon"), "2015-07-27");
  EXPECT_EQ(nextDay("2015-07-23", "mo"), "2015-07-27");
  EXPECT_EQ(nextDay("2015-07-23", "monday"), "2015-07-27");
  EXPECT_EQ(nextDay("2015-07-23", "Tue"), "2015-07-28");
  EXPECT_EQ(nextDay("2015-07-23", "tu"), "2015-07-28");
  EXPECT_EQ(nextDay("2015-07-23", "tuesday"), "2015-07-28");
  EXPECT_EQ(nextDay("2015-07-23", "we"), "2015-07-29");
  EXPECT_EQ(nextDay("2015-07-23", "wed"), "2015-07-29");
  EXPECT_EQ(nextDay("2015-07-23", "wednesday"), "2015-07-29");
  EXPECT_EQ(nextDay("2015-07-23", "Thu"), "2015-07-30");
  EXPECT_EQ(nextDay("2015-07-23", "TH"), "2015-07-30");
  EXPECT_EQ(nextDay("2015-07-23", "thursday"), "2015-07-30");
  EXPECT_EQ(nextDay("2015-07-23", "Fri"), "2015-07-24");
  EXPECT_EQ(nextDay("2015-07-23", "fr"), "2015-07-24");
  EXPECT_EQ(nextDay("2015-07-23", "friday"), "2015-07-24");
  EXPECT_EQ(nextDay("2015-07-31", "wed"), "2015-08-05");
  EXPECT_EQ(nextDay("2015-07-23", "saturday"), "2015-07-25");
  EXPECT_EQ(nextDay("2015-07-23", "sunday"), "2015-07-26");
  EXPECT_EQ(nextDay("2015-12-31", "Fri"), "2016-01-01");

  EXPECT_EQ(nextDay("2015-07-23", "xx"), std::nullopt);
  EXPECT_EQ(nextDay("2015-07-23", "\"quote"), std::nullopt);
  EXPECT_EQ(nextDay("2015-07-23", ""), std::nullopt);
}

TEST_F(DateTimeFunctionsTest, nextDayAnsi) {
  enableAnsiMode();
  const auto startDates =
      makeNullableFlatVector<int32_t>({parseDate("2015-07-23")}, DATE());
  const auto nextDay = [&](const std::string& dayOfWeek) {
    return evaluateOnce<int32_t>(
        fmt::format("next_day(c0, '{}')", dayOfWeek),
        makeRowVector({startDates}));
  };
  const auto nextDayNonConstant = [&](const std::string& dayOfWeek) {
    return evaluateOnce<int32_t>(
        "next_day(c0, c1)",
        makeRowVector(
            {startDates, makeNullableFlatVector<std::string>({dayOfWeek})}));
  };

  // A valid day of week is not affected.
  EXPECT_EQ(nextDay("Mon"), parseDate("2015-07-27"));
  EXPECT_EQ(nextDayNonConstant("Mon"), parseDate("2015-07-27"));

  // An invalid day of week throws, with a constant or non-constant argument.
  VELOX_ASSERT_USER_THROW(nextDay("xx"), "Illegal input for day of week: xx");
  VELOX_ASSERT_USER_THROW(
      nextDayNonConstant("xx"), "Illegal input for day of week: xx");
  VELOX_ASSERT_USER_THROW(nextDay(""), "Illegal input for day of week: ");

  // A NULL start date returns NULL without an error.
  EXPECT_EQ(
      evaluateOnce<int32_t>(
          "next_day(c0, 'xx')",
          makeRowVector(
              {makeNullableFlatVector<int32_t>({std::nullopt}, DATE())})),
      std::nullopt);
}

TEST_F(DateTimeFunctionsTest, getTimestamp) {
  const auto getTimestamp = [&](const std::optional<StringView>& dateString,
                                const std::string& format) {
    return evaluateOnce<Timestamp>(
        fmt::format("get_timestamp(c0, '{}')", format), dateString);
  };

  const auto getTimestampString =
      [&](const std::optional<StringView>& dateString,
          const std::string& format) {
        return getTimestamp(dateString, format)->toString();
      };

  EXPECT_EQ(getTimestamp("1970-01-01", "yyyy-MM-dd"), Timestamp(0, 0));
  EXPECT_EQ(
      getTimestamp("1970-01-01 00:00:00.010", "yyyy-MM-dd HH:mm:ss.SSS"),
      Timestamp::fromMillis(10));
  // Representing milliseconds with one digit.
  EXPECT_EQ(
      getTimestamp("1970-01-01 00:00:00.2", "yyyy-MM-dd HH:mm:ss.SSS"),
      Timestamp::fromMillis(200));
  auto milliSeconds = (6 * 60 * 60 + 10 * 60 + 59) * 1000 + 19;
  EXPECT_EQ(
      getTimestamp("1970-01-01 06:10:59.019", "yyyy-MM-dd HH:mm:ss.SSS"),
      Timestamp::fromMillis(milliSeconds));

  EXPECT_EQ(
      getTimestampString("1970-01-01", "yyyy-MM-dd"),
      "1970-01-01T00:00:00.000000000");
  EXPECT_EQ(
      getTimestampString("1970/01/01", "yyyy/MM/dd"),
      "1970-01-01T00:00:00.000000000");
  EXPECT_EQ(
      getTimestampString("08/27/2017", "MM/dd/yyy"),
      "2017-08-27T00:00:00.000000000");
  EXPECT_EQ(
      getTimestampString("1970/01/01 12:08:59", "yyyy/MM/dd HH:mm:ss"),
      "1970-01-01T12:08:59.000000000");
  EXPECT_EQ(
      getTimestampString("2023/12/08 08:20:19", "yyyy/MM/dd HH:mm:ss"),
      "2023-12-08T08:20:19.000000000");

  // Verify the gap time is correctly handled.
  setQueryTimeZone("America/Chicago");
  EXPECT_EQ(
      getTimestampString("2024-03-10 02:01:58", "yyyy-MM-dd HH:mm:ss"),
      "2024-03-10T08:01:58.000000000");

  // 8 hours ahead UTC.
  setQueryTimeZone("Asia/Shanghai");
  EXPECT_EQ(
      getTimestampString("1970-01-01", "yyyy-MM-dd"),
      "1969-12-31T16:00:00.000000000");
  EXPECT_EQ(
      getTimestampString("1970/01/01", "yyyy/MM/dd"),
      "1969-12-31T16:00:00.000000000");
  EXPECT_EQ(
      getTimestampString("2023/12/08 08:20:19", "yyyy/MM/dd HH:mm:ss"),
      "2023-12-08T00:20:19.000000000");

  // 8 hours behind UTC.
  setQueryTimeZone("America/Los_Angeles");
  EXPECT_EQ(
      getTimestampString("1970/01/01", "yyyy/MM/dd"),
      "1970-01-01T08:00:00.000000000");
  EXPECT_EQ(
      getTimestampString("2023/12/08 08:20:19", "yyyy/MM/dd HH:mm:ss"),
      "2023-12-08T16:20:19.000000000");

  // Parsing error.
  EXPECT_EQ(
      getTimestamp("1970-01-01 06:10:59.019", "HH:mm:ss.SSS"), std::nullopt);
  EXPECT_EQ(
      getTimestamp("1970-01-01 06:10:59.019", "yyyy/MM/dd HH:mm:ss.SSS"),
      std::nullopt);

  // Invalid date format.
  VELOX_ASSERT_THROW(
      getTimestamp("2020/01/24", "AA/MM/dd"), "Specifier A is not supported");
  VELOX_ASSERT_THROW(
      getTimestamp("2023-07-13 21:34", "yyyy-MM-dd HH:II"),
      "Specifier I is not supported");

  enableLegacyFormatter();
  // Returns null for invalid datetime format when legacy date formatter is
  // used.

  // Empty format.
  EXPECT_EQ(getTimestamp("0", ""), std::nullopt);
  // Unsupported specifier.
  EXPECT_EQ(getTimestamp("0", "l"), std::nullopt);

  // Representing milliseconds with one digit.
  EXPECT_EQ(
      getTimestamp("1970-01-01 00:00:00.2", "yyyy-MM-dd HH:mm:ss.SSS"),
      Timestamp::fromMillis(2));
}

TEST_F(DateTimeFunctionsTest, hour) {
  const auto hour = [&](const StringView timestampStr) {
    const auto timeStamp = std::make_optional(parseTimestamp(timestampStr));
    return evaluateOnce<int32_t>("hour(c0)", timeStamp);
  };

  EXPECT_EQ(0, hour("2024-01-08 00:23:00.001"));
  EXPECT_EQ(0, hour("2024-01-08 00:59:59.999"));
  EXPECT_EQ(1, hour("2024-01-08 01:23:00.001"));
  EXPECT_EQ(13, hour("2024-01-20 13:23:00.001"));
  EXPECT_EQ(13, hour("1969-01-01 13:23:00.001"));

  // Set time zone to Pacific/Apia (13 hours ahead of UTC).
  setQueryTimeZone("Pacific/Apia");

  EXPECT_EQ(13, hour("2024-01-08 00:23:00.001"));
  EXPECT_EQ(13, hour("2024-01-08 00:59:59.999"));
  EXPECT_EQ(14, hour("2024-01-08 01:23:00.001"));
  EXPECT_EQ(2, hour("2024-01-20 13:23:00.001"));
  EXPECT_EQ(2, hour("1969-01-01 13:23:00.001"));
}

TEST_F(DateTimeFunctionsTest, hourTimestampUtc) {
  const auto hourUtc = [&](StringView timestampStr) {
    auto ts = std::make_optional(parseTimestamp(timestampStr));
    return evaluateOnce<int32_t>("hour(c0)", TIMESTAMP_UTC(), ts);
  };

  EXPECT_EQ(0, hourUtc("2024-01-08 00:23:00.001"));
  EXPECT_EQ(1, hourUtc("2024-01-08 01:23:00.001"));
  EXPECT_EQ(13, hourUtc("2024-01-20 13:23:00.001"));

  // TIMESTAMP UTC must not be affected by session timezone.
  setQueryTimeZone("Pacific/Apia");

  EXPECT_EQ(0, hourUtc("2024-01-08 00:23:00.001"));
  EXPECT_EQ(1, hourUtc("2024-01-08 01:23:00.001"));
  EXPECT_EQ(13, hourUtc("2024-01-20 13:23:00.001"));
}

TEST_F(DateTimeFunctionsTest, minute) {
  const auto minute = [&](const StringView& timestampStr) {
    const auto timeStamp = std::make_optional(parseTimestamp(timestampStr));
    return evaluateOnce<int32_t>("minute(c0)", timeStamp);
  };

  EXPECT_EQ(23, minute("2024-01-08 00:23:00.001"));
  EXPECT_EQ(59, minute("2024-01-08 00:59:59.999"));
  EXPECT_EQ(10, minute("2015-04-08 13:10:15"));
  EXPECT_EQ(43, minute("1969-01-01 13:43:00.001"));

  // Set time zone to Pacific/Apia (13 hours ahead of UTC).
  setQueryTimeZone("Pacific/Apia");

  EXPECT_EQ(23, minute("2024-01-08 00:23:00.001"));
  EXPECT_EQ(59, minute("2024-01-08 00:59:59.999"));
  EXPECT_EQ(10, minute("2015-04-08 13:10:15"));
  EXPECT_EQ(43, minute("1969-01-01 13:43:00.001"));

  // Set time zone to Asia/Kolkata (5.5 hours ahead of UTC).
  setQueryTimeZone("Asia/Kolkata");

  EXPECT_EQ(53, minute("2024-01-08 00:23:00.001"));
  EXPECT_EQ(29, minute("2024-01-08 00:59:59.999"));
  EXPECT_EQ(40, minute("2015-04-08 13:10:15"));
  EXPECT_EQ(13, minute("1969-01-01 13:43:00.001"));
}

TEST_F(DateTimeFunctionsTest, minuteTimestampUtc) {
  const auto minuteUtc = [&](StringView timestampStr) {
    auto ts = std::make_optional(parseTimestamp(timestampStr));
    return evaluateOnce<int32_t>("minute(c0)", TIMESTAMP_UTC(), ts);
  };

  EXPECT_EQ(23, minuteUtc("2024-01-08 00:23:00.001"));
  EXPECT_EQ(59, minuteUtc("2024-01-08 00:59:59.999"));
  EXPECT_EQ(10, minuteUtc("2015-04-08 13:10:15"));

  // TIMESTAMP UTC must not be affected by session timezone.
  // Asia/Kolkata (UTC+5:30) has a 30-minute offset that would shift minutes
  // for a regular TIMESTAMP.
  setQueryTimeZone("Asia/Kolkata");

  EXPECT_EQ(23, minuteUtc("2024-01-08 00:23:00.001"));
  EXPECT_EQ(59, minuteUtc("2024-01-08 00:59:59.999"));
  EXPECT_EQ(10, minuteUtc("2015-04-08 13:10:15"));
}

TEST_F(DateTimeFunctionsTest, second) {
  const auto second = [&](const StringView& timestampStr) {
    const auto timeStamp = std::make_optional(parseTimestamp(timestampStr));
    return evaluateOnce<int32_t>("second(c0)", timeStamp);
  };

  EXPECT_EQ(0, second("2024-01-08 00:23:00.001"));
  EXPECT_EQ(59, second("2024-01-08 00:59:59.999"));
  EXPECT_EQ(15, second("2015-04-08 13:10:15"));
  EXPECT_EQ(0, second("1969-01-01 13:43:00.001"));
}

TEST_F(DateTimeFunctionsTest, secondTimestampUtc) {
  const auto secondUtc = [&](StringView timestampStr) {
    auto ts = std::make_optional(parseTimestamp(timestampStr));
    return evaluateOnce<int32_t>("second(c0)", TIMESTAMP_UTC(), ts);
  };

  EXPECT_EQ(0, secondUtc("2024-01-08 00:23:00.001"));
  EXPECT_EQ(59, secondUtc("2024-01-08 00:59:59.999"));
  EXPECT_EQ(15, secondUtc("2015-04-08 13:10:15"));

  // TIMESTAMP UTC must not be affected by session timezone.
  setQueryTimeZone("Pacific/Apia");

  EXPECT_EQ(0, secondUtc("2024-01-08 00:23:00.001"));
  EXPECT_EQ(59, secondUtc("2024-01-08 00:59:59.999"));
  EXPECT_EQ(15, secondUtc("2015-04-08 13:10:15"));
}

TEST_F(DateTimeFunctionsTest, fromUnixtime) {
  const auto getUnixTime = [&](const StringView& str) {
    Timestamp t = parseTimestamp(str);
    return t.getSeconds();
  };

  const auto fromUnixTime = [&](const std::optional<int64_t>& unixTime,
                                const std::optional<std::string>& timeFormat) {
    return evaluateOnce<std::string>(
        "from_unixtime(c0, c1)", unixTime, timeFormat);
  };

  EXPECT_EQ(fromUnixTime(0, "yyyy-MM-dd HH:mm:ss"), "1970-01-01 00:00:00");
  EXPECT_EQ(fromUnixTime(100, "yyyy-MM-dd"), "1970-01-01");
  EXPECT_EQ(fromUnixTime(120, "yyyy-MM-dd HH:mm"), "1970-01-01 00:02");
  EXPECT_EQ(fromUnixTime(100, "yyyy-MM-dd HH:mm:ss"), "1970-01-01 00:01:40");
  EXPECT_EQ(fromUnixTime(-59, "yyyy-MM-dd HH:mm:ss"), "1969-12-31 23:59:01");
  EXPECT_EQ(fromUnixTime(3600, "yyyy"), "1970");
  EXPECT_EQ(
      fromUnixTime(getUnixTime("2020-06-30 11:29:59"), "yyyy-MM-dd HH:mm:ss"),
      "2020-06-30 11:29:59");
  EXPECT_EQ(
      fromUnixTime(getUnixTime("2020-06-30 11:29:59"), "yyyy-MM-dd"),
      "2020-06-30");
  EXPECT_EQ(fromUnixTime(getUnixTime("2020-06-30 11:29:59"), "MM-dd"), "06-30");
  EXPECT_EQ(
      fromUnixTime(getUnixTime("2020-06-30 11:29:59"), "HH:mm:ss"), "11:29:59");
  EXPECT_EQ(
      fromUnixTime(getUnixTime("2020-06-30 23:59:59"), "yyyy-MM-dd HH:mm:ss"),
      "2020-06-30 23:59:59");

// In debug mode, Timestamp constructor will throw exception if range check
// fails.
#ifndef NDEBUG
  VELOX_ASSERT_THROW(
      fromUnixTime(std::numeric_limits<int64_t>::max(), "yyyy-MM-dd HH:mm:ss"),
      "Timestamp seconds out of range");
#endif

  // 8 hours ahead UTC.
  setQueryTimeZone("Asia/Shanghai");

  EXPECT_EQ(fromUnixTime(0, "yyyy-MM-dd HH:mm:ss"), "1970-01-01 08:00:00");
  EXPECT_EQ(fromUnixTime(120, "yyyy-MM-dd HH:mm"), "1970-01-01 08:02");
  EXPECT_EQ(fromUnixTime(-59, "yyyy-MM-dd HH:mm:ss"), "1970-01-01 07:59:01");
  EXPECT_EQ(
      fromUnixTime(getUnixTime("2014-07-21 16:00:00"), "yyyy-MM-dd"),
      "2014-07-22");
  EXPECT_EQ(
      fromUnixTime(getUnixTime("2020-06-30 23:59:59"), "yyyy-MM-dd HH:mm:ss"),
      "2020-07-01 07:59:59");

  // Invalid format.
  VELOX_ASSERT_THROW(
      fromUnixTime(0, "yyyy-AA"), "Specifier A is not supported.");
  VELOX_ASSERT_THROW(
      fromUnixTime(0, "FF/MM/dd"), "Specifier F is not supported");
  VELOX_ASSERT_THROW(
      fromUnixTime(0, "yyyy-MM-dd HH:II"), "Specifier I is not supported");

  // Returns null for invalid datetime format when legacy date formatter is
  // used.
  enableLegacyFormatter();
  // Empty format.
  EXPECT_EQ(fromUnixTime(0, ""), std::nullopt);
  // Unsupported specifier.
  EXPECT_EQ(fromUnixTime(0, "l"), std::nullopt);
}

TEST_F(DateTimeFunctionsTest, makeYMInterval) {
  const auto fromYearAndMonth = [&](const std::optional<int32_t>& year,
                                    const std::optional<int32_t>& month) {
    auto result =
        evaluateOnce<int32_t>("make_ym_interval(c0, c1)", year, month);
    VELOX_CHECK(result.has_value());
    return INTERVAL_YEAR_MONTH()->valueToString(result.value());
  };
  const auto fromYear = [&](const std::optional<int32_t>& year) {
    auto result = evaluateOnce<int32_t>("make_ym_interval(c0)", year);
    VELOX_CHECK(result.has_value());
    return INTERVAL_YEAR_MONTH()->valueToString(result.value());
  };

  EXPECT_EQ(fromYearAndMonth(1, 2), "1-2");
  EXPECT_EQ(fromYearAndMonth(0, 1), "0-1");
  EXPECT_EQ(fromYearAndMonth(1, 100), "9-4");
  EXPECT_EQ(fromYear(0), "0-0");
  EXPECT_EQ(fromYear(178956970), "178956970-0");
  EXPECT_EQ(fromYear(-178956970), "-178956970-0");
  {
    // Test signature for no year and month.
    auto result = evaluateOnce<int32_t>(
        "make_ym_interval()",
        makeRowVector(ROW({}), 1),
        std::nullopt,
        {INTERVAL_YEAR_MONTH()});
    VELOX_CHECK(result.has_value());
    EXPECT_EQ(INTERVAL_YEAR_MONTH()->valueToString(result.value()), "0-0");
  }

  VELOX_ASSERT_THROW(
      fromYearAndMonth(178956970, 8),
      "Integer overflow in make_ym_interval(178956970, 8)");
  VELOX_ASSERT_THROW(
      fromYearAndMonth(-178956970, -9),
      "Integer overflow in make_ym_interval(-178956970, -9)");
  VELOX_ASSERT_THROW(
      fromYearAndMonth(178956971, 0),
      "Integer overflow in make_ym_interval(178956971, 0)");
  VELOX_ASSERT_THROW(
      fromYear(178956971), "Integer overflow in make_ym_interval(178956971)");
  VELOX_ASSERT_THROW(
      fromYear(-178956971), "Integer overflow in make_ym_interval(-178956971)");
}

TEST_F(DateTimeFunctionsTest, yearOfWeek) {
  const auto yearOfWeek = [&](std::optional<int32_t> date) {
    return evaluateOnce<int32_t>("year_of_week(c0)", DATE(), date);
  };
  EXPECT_EQ(1970, yearOfWeek(0));
  EXPECT_EQ(1970, yearOfWeek(-1));
  EXPECT_EQ(1969, yearOfWeek(-4));
  EXPECT_EQ(1970, yearOfWeek(-3));
  EXPECT_EQ(1970, yearOfWeek(365));
  EXPECT_EQ(1970, yearOfWeek(367));
  EXPECT_EQ(1971, yearOfWeek(368));
  EXPECT_EQ(2005, yearOfWeek(parseDate("2006-01-01")));
  EXPECT_EQ(2006, yearOfWeek(parseDate("2006-01-02")));
}

TEST_F(DateTimeFunctionsTest, unixSeconds) {
  const auto unixSeconds = [&](const StringView time) {
    return evaluateOnce<int64_t>(
        "unix_seconds(c0)", std::make_optional(parseTimestamp(time)));
  };
  EXPECT_EQ(unixSeconds("1970-01-01 00:00:01"), 1);
  EXPECT_EQ(unixSeconds("1970-01-01 00:00:00.000127"), 0);
  EXPECT_EQ(unixSeconds("1969-12-31 23:59:59.999872"), -1);
  EXPECT_EQ(unixSeconds("1970-01-01 00:35:47.483647"), 2147);
  EXPECT_EQ(unixSeconds("1971-01-01 00:00:01.483647"), 31536001);
}

TEST_F(DateTimeFunctionsTest, microsToTimestamp) {
  const auto microsToTimestamp = [&](std::optional<int64_t> micros) {
    return evaluateOnce<Timestamp>("timestamp_micros(c0)", micros);
  };
  EXPECT_EQ(microsToTimestamp(1000000), parseTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(
      microsToTimestamp(1230219000123123),
      parseTimestamp("2008-12-25 15:30:00.123123"));

  EXPECT_EQ(
      microsToTimestamp(kMaxTinyint),
      parseTimestamp("1970-01-01 00:00:00.000127"));
  EXPECT_EQ(
      microsToTimestamp(kMinTinyint),
      parseTimestamp("1969-12-31 23:59:59.999872"));
  EXPECT_EQ(
      microsToTimestamp(kMaxSmallint),
      parseTimestamp("1970-01-01 00:00:00.032767"));
  EXPECT_EQ(
      microsToTimestamp(kMinSmallint),
      parseTimestamp("1969-12-31 23:59:59.967232"));
  EXPECT_EQ(
      microsToTimestamp(kMax), parseTimestamp("1970-01-01 00:35:47.483647"));
  EXPECT_EQ(
      microsToTimestamp(kMin), parseTimestamp("1969-12-31 23:24:12.516352"));
  EXPECT_EQ(
      microsToTimestamp(kMaxBigint),
      parseTimestamp("294247-01-10 04:00:54.775807"));
  EXPECT_EQ(
      microsToTimestamp(kMinBigint),
      parseTimestamp("-290308-12-21 19:59:05.224192"));
}

TEST_F(DateTimeFunctionsTest, millisToTimestamp) {
  const auto millisToTimestamp = [&](int64_t millis) {
    return evaluateOnce<Timestamp, int64_t>("timestamp_millis(c0)", millis);
  };
  EXPECT_EQ(millisToTimestamp(1000), parseTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(
      millisToTimestamp(1230219000123),
      parseTimestamp("2008-12-25 15:30:00.123"));

  EXPECT_EQ(
      millisToTimestamp(kMaxTinyint),
      parseTimestamp("1970-01-01 00:00:00.127"));
  EXPECT_EQ(
      millisToTimestamp(kMinTinyint),
      parseTimestamp("1969-12-31 23:59:59.872"));
  EXPECT_EQ(
      millisToTimestamp(kMaxSmallint),
      parseTimestamp("1970-01-01 00:00:32.767"));
  EXPECT_EQ(
      millisToTimestamp(kMinSmallint),
      parseTimestamp("1969-12-31 23:59:27.232"));
  EXPECT_EQ(millisToTimestamp(kMax), parseTimestamp("1970-01-25 20:31:23.647"));
  EXPECT_EQ(millisToTimestamp(kMin), parseTimestamp("1969-12-07 03:28:36.352"));
  EXPECT_EQ(
      millisToTimestamp(kMaxBigint),
      parseTimestamp("292278994-08-17 07:12:55.807"));
  EXPECT_EQ(
      millisToTimestamp(kMinBigint),
      parseTimestamp("-292275055-05-16 16:47:04.192"));
}

TEST_F(DateTimeFunctionsTest, secondsToTimestamp) {
  // Tests using integer seconds as input.
  EXPECT_EQ(
      secondsToTimestamp<int8_t>(1), parseTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(
      secondsToTimestamp<int8_t>(-1), parseTimestamp("1969-12-31 23:59:59"));
  EXPECT_EQ(
      secondsToTimestamp<int16_t>(1), parseTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(
      secondsToTimestamp<int16_t>(-1), parseTimestamp("1969-12-31 23:59:59"));
  EXPECT_EQ(
      secondsToTimestamp<int32_t>(1), parseTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(
      secondsToTimestamp<int32_t>(-1), parseTimestamp("1969-12-31 23:59:59"));
  EXPECT_EQ(
      secondsToTimestamp<int64_t>(1), parseTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(
      secondsToTimestamp<int64_t>(-1), parseTimestamp("1969-12-31 23:59:59"));
  EXPECT_EQ(
      secondsToTimestamp<int64_t>(1230219000),
      parseTimestamp("2008-12-25 15:30:00"));
  EXPECT_EQ(
      secondsToTimestamp<int64_t>(253402300799),
      parseTimestamp("9999-12-31 23:59:59"));
  EXPECT_EQ(
      secondsToTimestamp<int64_t>(-62167219200),
      parseTimestamp("0000-01-01 0:0:0"));
  EXPECT_EQ(
      secondsToTimestamp<int8_t>(kMaxTinyint),
      parseTimestamp("1970-01-01 00:02:07"));
  EXPECT_EQ(
      secondsToTimestamp<int8_t>(kMinTinyint),
      parseTimestamp("1969-12-31 23:57:52"));
  EXPECT_EQ(
      secondsToTimestamp<int16_t>(kMaxSmallint),
      parseTimestamp("1970-01-01 09:06:07"));
  EXPECT_EQ(
      secondsToTimestamp<int16_t>(kMinSmallint),
      parseTimestamp("1969-12-31 14:53:52"));
  EXPECT_EQ(
      secondsToTimestamp<int32_t>(kMax), parseTimestamp("2038-01-19 03:14:07"));
  EXPECT_EQ(
      secondsToTimestamp<int32_t>(kMin), parseTimestamp("1901-12-13 20:45:52"));

  // Tests using floating-point seconds as input.
  EXPECT_EQ(
      secondsToTimestamp<float>(1.0), parseTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(
      secondsToTimestamp<float>(-1.0), parseTimestamp("1969-12-31 23:59:59"));
  EXPECT_EQ(
      secondsToTimestamp<float>(1.1234567),
      parseTimestamp("1970-01-01 00:00:01.123456"));
  EXPECT_EQ(
      secondsToTimestamp<float>(std::numeric_limits<float>::max()),
      parseTimestamp("+294247-01-10 04:00:54.775807"));
  EXPECT_EQ(
      secondsToTimestamp<float>(std::numeric_limits<float>::lowest()),
      parseTimestamp("-290308-12-21 19:59:05.224192"));
  EXPECT_EQ(
      secondsToTimestamp<float>(std::numeric_limits<float>::quiet_NaN()),
      std::nullopt);
  EXPECT_EQ(
      secondsToTimestamp<float>(std::numeric_limits<float>::infinity()),
      std::nullopt);

  // Tests using double seconds as input.
  EXPECT_EQ(
      secondsToTimestamp<double>(1.0), parseTimestamp("1970-01-01 00:00:01"));
  EXPECT_EQ(
      secondsToTimestamp<double>(-1.0), parseTimestamp("1969-12-31 23:59:59"));
  EXPECT_EQ(
      secondsToTimestamp<double>(1230219000.123),
      parseTimestamp("2008-12-25 15:30:00.123"));
  EXPECT_EQ(
      secondsToTimestamp<double>(0.127),
      parseTimestamp("1970-01-01 00:00:00.127"));
  EXPECT_EQ(
      secondsToTimestamp<double>(-0.128),
      parseTimestamp("1969-12-31 23:59:59.872"));
  EXPECT_EQ(
      secondsToTimestamp<double>(32.767),
      parseTimestamp("1970-01-01 00:00:32.767"));
  EXPECT_EQ(
      secondsToTimestamp<double>(-32.768),
      parseTimestamp("1969-12-31 23:59:27.232"));
  EXPECT_EQ(
      secondsToTimestamp<double>(20.523),
      parseTimestamp("1970-01-01 00:00:20.523"));
  EXPECT_EQ(
      secondsToTimestamp(-20.524), parseTimestamp("1969-12-31 23:59:39.476"));
  EXPECT_EQ(
      secondsToTimestamp<double>(2147483647.123),
      parseTimestamp("2038-01-19 03:14:07.123"));
  EXPECT_EQ(
      secondsToTimestamp<double>(-2147483648.567),
      parseTimestamp("1901-12-13 20:45:51.433"));
  EXPECT_EQ(
      secondsToTimestamp<double>(1.1234567),
      parseTimestamp("1970-01-01 00:00:01.123456"));
  EXPECT_EQ(
      secondsToTimestamp<double>(std::numeric_limits<double>::lowest()),
      parseTimestamp("-290308-12-21 19:59:05.224192"));
  EXPECT_EQ(
      secondsToTimestamp<double>(std::numeric_limits<double>::max()),
      parseTimestamp("+294247-01-10 04:00:54.775807"));
  EXPECT_EQ(
      secondsToTimestamp<double>(std::numeric_limits<double>::quiet_NaN()),
      std::nullopt);
  EXPECT_EQ(
      secondsToTimestamp<double>(std::numeric_limits<double>::infinity()),
      std::nullopt);
}

TEST_F(DateTimeFunctionsTest, timestampToMicros) {
  const auto timestampToMicros = [&](const StringView time) {
    return evaluateOnce<int64_t, Timestamp>(
        "unix_micros(c0)", parseTimestamp(time));
  };
  EXPECT_EQ(timestampToMicros("1970-01-01 00:00:01"), 1000000);
  EXPECT_EQ(timestampToMicros("2008-12-25 15:30:00.123123"), 1230219000123123);

  EXPECT_EQ(timestampToMicros("1970-01-01 00:00:00.000127"), kMaxTinyint);
  EXPECT_EQ(timestampToMicros("1969-12-31 23:59:59.999872"), kMinTinyint);
  EXPECT_EQ(timestampToMicros("1970-01-01 00:00:00.032767"), kMaxSmallint);
  EXPECT_EQ(timestampToMicros("1969-12-31 23:59:59.967232"), kMinSmallint);
  EXPECT_EQ(timestampToMicros("1970-01-01 00:35:47.483647"), kMax);
  EXPECT_EQ(timestampToMicros("1969-12-31 23:24:12.516352"), kMin);
  EXPECT_EQ(timestampToMicros("294247-01-10 04:00:54.775807"), kMaxBigint);
  EXPECT_EQ(
      timestampToMicros("-290308-12-21 19:59:06.224192"), kMinBigint + 1000000);
}

TEST_F(DateTimeFunctionsTest, timestampToMillis) {
  const auto timestampToMillis = [&](const std::string& time) {
    return evaluateOnce<int64_t, Timestamp>(
        "unix_millis(c0)", parseTimestamp(time));
  };
  EXPECT_EQ(timestampToMillis("1970-01-01 00:00:01"), 1000);
  EXPECT_EQ(timestampToMillis("2008-12-25 15:30:00.123"), 1230219000123);

  EXPECT_EQ(timestampToMillis("1970-01-01 00:00:00.127"), kMaxTinyint);
  EXPECT_EQ(timestampToMillis("1969-12-31 23:59:59.872"), kMinTinyint);
  EXPECT_EQ(timestampToMillis("1970-01-01 00:00:32.767"), kMaxSmallint);
  EXPECT_EQ(timestampToMillis("1969-12-31 23:59:27.232"), kMinSmallint);
  EXPECT_EQ(timestampToMillis("1970-01-25 20:31:23.647"), kMax);
  EXPECT_EQ(timestampToMillis("1969-12-07 03:28:36.352"), kMin);
  EXPECT_EQ(timestampToMillis("292278994-08-17 07:12:55.807"), kMaxBigint);
  EXPECT_EQ(timestampToMillis("-292275055-05-16 16:47:04.192"), kMinBigint);
}

TEST_F(DateTimeFunctionsTest, dateTrunc) {
  const auto dateTrunc = [&](const std::string& format,
                             std::optional<Timestamp> timestamp) {
    return evaluateOnce<Timestamp>(
        fmt::format("date_trunc('{}', c0)", format), timestamp);
  };

  EXPECT_EQ(std::nullopt, dateTrunc("second", std::nullopt));
  EXPECT_EQ(std::nullopt, dateTrunc("", Timestamp(0, 0)));
  EXPECT_EQ(std::nullopt, dateTrunc("y", Timestamp(0, 0)));
  EXPECT_EQ(Timestamp(0, 0), dateTrunc("second", Timestamp(0, 0)));
  EXPECT_EQ(Timestamp(0, 0), dateTrunc("second", Timestamp(0, 123)));
  EXPECT_EQ(Timestamp(-1, 0), dateTrunc("second", Timestamp(-1, 0)));
  EXPECT_EQ(Timestamp(-1, 0), dateTrunc("second", Timestamp(-1, 123)));
  EXPECT_EQ(Timestamp(0, 0), dateTrunc("day", Timestamp(0, 123)));
  EXPECT_EQ(
      Timestamp(998474645, 321'001'000),
      dateTrunc("microsecond", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998474645, 321'000'000),
      dateTrunc("millisecond", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998474645, 0),
      dateTrunc("second", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998474640, 0),
      dateTrunc("minute", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998474400, 0),
      dateTrunc("hour", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998438400, 0),
      dateTrunc("day", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998438400, 0),
      dateTrunc("dd", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998265600, 0),
      dateTrunc("week", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(996624000, 0),
      dateTrunc("month", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(996624000, 0),
      dateTrunc("mon", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(996624000, 0),
      dateTrunc("mm", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(993945600, 0),
      dateTrunc("quarter", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(978307200, 0),
      dateTrunc("year", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(978307200, 0),
      dateTrunc("yyyy", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(978307200, 0),
      dateTrunc("yy", Timestamp(998'474'645, 321'001'234)));

  setQueryTimeZone("America/Los_Angeles");

  EXPECT_EQ(Timestamp(0, 0), dateTrunc("second", Timestamp(0, 0)));
  EXPECT_EQ(Timestamp(0, 0), dateTrunc("second", Timestamp(0, 123)));

  EXPECT_EQ(Timestamp(-57600, 0), dateTrunc("day", Timestamp(0, 0)));
  EXPECT_EQ(
      Timestamp(998474645, 0),
      dateTrunc("second", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998474640, 0),
      dateTrunc("minute", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998474400, 0),
      dateTrunc("hour", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998463600, 0),
      dateTrunc("day", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(998290800, 0),
      dateTrunc("week", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(996649200, 0),
      dateTrunc("month", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(993970800, 0),
      dateTrunc("quarter", Timestamp(998'474'645, 321'001'234)));
  EXPECT_EQ(
      Timestamp(978336000, 0),
      dateTrunc("year", Timestamp(998'474'645, 321'001'234)));

  // Spark timestamps are int64 microseconds since the epoch, from
  // -290308-12-21 19:59:05.224192 to 294247-01-10 04:00:54.775807 UTC. Results
  // outside that range throw.
  const Timestamp minTimestamp = Timestamp::minMicros();
  const Timestamp maxTimestamp = Timestamp::maxMicros();
  for (const auto* timeZone : {"UTC", "America/Los_Angeles", "Asia/Shanghai"}) {
    SCOPED_TRACE(timeZone);
    setQueryTimeZone(timeZone);
    for (const auto* unit :
         {"year",
          "quarter",
          "month",
          "week",
          "day",
          "hour",
          "minute",
          "second",
          "millisecond"}) {
      SCOPED_TRACE(unit);
      VELOX_ASSERT_USER_THROW(dateTrunc(unit, minTimestamp), "long overflow");
    }
    EXPECT_EQ(minTimestamp, dateTrunc("microsecond", minTimestamp));
    EXPECT_EQ(maxTimestamp, dateTrunc("microsecond", maxTimestamp));
  }

  {
    SCOPED_TRACE("Smallest timestamps whose truncation is in range");
    const Timestamp millisecond(-9'223'372'036'855, 225'000'000);
    EXPECT_EQ(millisecond, dateTrunc("millisecond", millisecond));
    const Timestamp second(-9'223'372'036'854, 0);
    EXPECT_EQ(second, dateTrunc("second", second));
  }

  {
    SCOPED_TRACE("Maximum timestamp");
    setQueryTimeZone("UTC");
    EXPECT_EQ(
        Timestamp(9'223'372'036'854, 775'000'000),
        dateTrunc("millisecond", maxTimestamp));
    EXPECT_EQ(
        Timestamp(9'223'372'036'854, 0), dateTrunc("second", maxTimestamp));
    EXPECT_EQ(
        Timestamp(9'223'372'036'800, 0), dateTrunc("minute", maxTimestamp));
    EXPECT_EQ(Timestamp(9'223'372'036'800, 0), dateTrunc("hour", maxTimestamp));
    EXPECT_EQ(Timestamp(9'223'372'022'400, 0), dateTrunc("day", maxTimestamp));
    EXPECT_EQ(Timestamp(9'223'371'504'000, 0), dateTrunc("week", maxTimestamp));
    EXPECT_EQ(
        Timestamp(9'223'371'244'800, 0), dateTrunc("month", maxTimestamp));
    EXPECT_EQ(
        Timestamp(9'223'371'244'800, 0), dateTrunc("quarter", maxTimestamp));
    EXPECT_EQ(Timestamp(9'223'371'244'800, 0), dateTrunc("year", maxTimestamp));
  }

  {
    SCOPED_TRACE("Timestamps outside the range");
    VELOX_ASSERT_USER_THROW(
        dateTrunc(
            "microsecond",
            Timestamp(
                maxTimestamp.getSeconds(), maxTimestamp.getNanos() + 1'000)),
        "long overflow");
    VELOX_ASSERT_USER_THROW(
        dateTrunc(
            "microsecond",
            Timestamp(
                minTimestamp.getSeconds(), minTimestamp.getNanos() - 1'000)),
        "long overflow");
  }
}

TEST_F(DateTimeFunctionsTest, trunc) {
  const auto trunc = [&](std::optional<int32_t> date,
                         const std::string& format) {
    return evaluateOnce<int32_t>(
        fmt::format("trunc(c0, '{}')", format), DATE(), date);
  };

  // Date(0) is 1970-01-01.
  EXPECT_EQ(std::nullopt, trunc(0, ""));
  EXPECT_EQ(std::nullopt, trunc(0, "day"));
  EXPECT_EQ(std::nullopt, trunc(0, "hour"));
  EXPECT_EQ(std::nullopt, trunc(0, "minute"));
  EXPECT_EQ(std::nullopt, trunc(0, "second"));
  EXPECT_EQ(std::nullopt, trunc(0, "millisecond"));
  EXPECT_EQ(std::nullopt, trunc(0, "microsecond"));

  // Date(19576) is 2023-08-07, which is Monday, should return Monday.
  EXPECT_EQ(19576, trunc(19576, "week"));
  // Date(19579) is 2023-08-10, Thursday, should return Monday.
  EXPECT_EQ(19576, trunc(19579, "week"));
  // Date(18297) is 2020-02-05.
  EXPECT_EQ(18293, trunc(18297, "month"));
  EXPECT_EQ(18262, trunc(18297, "quarter"));
  EXPECT_EQ(18262, trunc(18297, "year"));
}

TEST_F(DateTimeFunctionsTest, timestampdiff) {
  const auto timestampDiff = [&](const std::string& unit,
                                 std::optional<Timestamp> timestamp1,
                                 std::optional<Timestamp> timestamp2) {
    return evaluateOnce<int64_t>(
        fmt::format("timestampdiff('{}', c0, c1)", unit),
        timestamp1,
        timestamp2);
  };
  EXPECT_EQ(
      9,
      timestampDiff(
          "year",
          parseTimestamp("2020-02-28 10:00:00.500"),
          parseTimestamp("2030-02-27 10:00:00.500")));
  // Check null behaviors.
  EXPECT_EQ(
      std::nullopt, timestampDiff("second", Timestamp(1, 0), std::nullopt));
  EXPECT_EQ(
      std::nullopt, timestampDiff("month", std::nullopt, Timestamp(0, 0)));

  // Check invalid units.
  VELOX_ASSERT_THROW(
      timestampDiff("invalid_unit", Timestamp(1, 0), Timestamp(0, 0)),
      "Unsupported datetime unit: invalid_unit");

  // Simple tests.
  EXPECT_EQ(
      60 * 1000000 + 500999,
      timestampDiff(
          "microsecond",
          parseTimestamp("2019-02-28 10:00:00.000000"),
          parseTimestamp("2019-02-28 10:01:00.500999")));

  EXPECT_EQ(
      60 * 1000 + 500,
      timestampDiff(
          "millisecond",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2019-02-28 10:01:01.000")));
  EXPECT_EQ(
      60 * 60 * 24,
      timestampDiff(
          "second",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2019-03-01 10:00:00.500")));
  EXPECT_EQ(
      60 * 24,
      timestampDiff(
          "minute",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2019-03-01 10:00:00.500")));
  EXPECT_EQ(
      24,
      timestampDiff(
          "hour",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2019-03-01 10:00:00.500")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "day",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2019-03-01 10:00:00.500")));
  EXPECT_EQ(
      0,
      timestampDiff(
          "week",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2019-03-01 10:00:00.500")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "week",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2019-03-10 10:00:00.500")));
  EXPECT_EQ(
      12 + 1,
      timestampDiff(
          "month",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2020-03-28 10:00:00.500")));
  EXPECT_EQ(
      4,
      timestampDiff(
          "quarter",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2020-02-28 10:00:00.500")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "year",
          parseTimestamp("2019-02-28 10:00:00.500"),
          parseTimestamp("2020-02-28 10:00:00.500")));

  // Test for daylight saving. Daylight saving in US starts at 2021-03-14
  // 02:00:00 PST.
  // When adjust_timestamp_to_timezone is off, Daylight saving occurs in UTC.
  EXPECT_EQ(
      1000 * 60 * 60 * 24,
      timestampDiff(
          "millisecond",
          parseTimestamp("2021-03-14 01:00:00.000"),
          parseTimestamp("2021-03-15 01:00:00.000")));
  EXPECT_EQ(
      60 * 60 * 24,
      timestampDiff(
          "second",
          parseTimestamp("2021-03-14 01:00:00.000"),
          parseTimestamp("2021-03-15 01:00:00.000")));
  EXPECT_EQ(
      60 * 24,
      timestampDiff(
          "minute",
          parseTimestamp("2021-03-14 01:00:00.000"),
          parseTimestamp("2021-03-15 01:00:00.000")));
  EXPECT_EQ(
      24,
      timestampDiff(
          "hour",
          parseTimestamp("2021-03-14 01:00:00.000"),
          parseTimestamp("2021-03-15 01:00:00.000")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "day",
          parseTimestamp("2021-03-14 01:00:00.000"),
          parseTimestamp("2021-03-15 01:00:00.000")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "month",
          parseTimestamp("2021-03-14 01:00:00.000"),
          parseTimestamp("2021-04-14 01:00:00.000")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "quarter",
          parseTimestamp("2021-03-14 01:00:00.000"),
          parseTimestamp("2021-06-14 01:00:00.000")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "year",
          parseTimestamp("2021-03-14 01:00:00.000"),
          parseTimestamp("2022-03-14 01:00:00.000")));

  /// When adjust_timestamp_to_timezone is on, respect Daylight saving in the
  /// session time zone.
  setQueryTimeZone("America/Los_Angeles");

  EXPECT_EQ(
      1000 * 60 * 60 * 24,
      timestampDiff(
          "millisecond",
          parseTimestamp("2021-03-14 09:00:00.000"),
          parseTimestamp("2021-03-15 09:00:00.000")));
  EXPECT_EQ(
      60 * 60 * 24,
      timestampDiff(
          "second",
          parseTimestamp("2021-03-14 09:00:00.000"),
          parseTimestamp("2021-03-15 09:00:00.000")));
  EXPECT_EQ(
      60 * 24,
      timestampDiff(
          "minute",
          parseTimestamp("2021-03-14 09:00:00.000"),
          parseTimestamp("2021-03-15 09:00:00.000")));
  EXPECT_EQ(
      24,
      timestampDiff(
          "hour",
          parseTimestamp("2021-03-14 09:00:00.000"),
          parseTimestamp("2021-03-15 09:00:00.000")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "day",
          parseTimestamp("2021-03-14 09:00:00.000"),
          parseTimestamp("2021-03-15 09:00:00.000")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "month",
          parseTimestamp("2021-03-14 09:00:00.000"),
          parseTimestamp("2021-04-14 09:00:00.000")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "quarter",
          parseTimestamp("2021-03-14 09:00:00.000"),
          parseTimestamp("2021-06-14 09:00:00.000")));
  EXPECT_EQ(
      1,
      timestampDiff(
          "year",
          parseTimestamp("2021-03-14 09:00:00.000"),
          parseTimestamp("2022-03-14 09:00:00.000")));

  // Test for not respecting the last day of a year-month.
  EXPECT_EQ(
      12,
      timestampDiff(
          "month",
          parseTimestamp("2019-01-30 10:00:00.500"),
          parseTimestamp("2020-02-29 10:00:00.500")));
  EXPECT_EQ(
      0,
      timestampDiff(
          "quarter",
          parseTimestamp("2019-11-30 10:00:00.500"),
          parseTimestamp("2020-02-29 10:00:00.500")));
  EXPECT_EQ(
      9,
      timestampDiff(
          "year",
          parseTimestamp("2020-02-29 10:00:00.500"),
          parseTimestamp("2030-02-28 10:00:00.500")));

  // Test for negative difference.
  EXPECT_EQ(
      -60 * 1000000 - 500999,
      timestampDiff(
          "microsecond",
          parseTimestamp("2019-02-28 10:01:00.500999"),
          parseTimestamp("2019-02-28 10:00:00.000000")));
  EXPECT_EQ(
      -60 * 60 * 24 * 1000 - 500,
      timestampDiff(
          "millisecond",
          parseTimestamp("2020-03-01 00:00:00.500"),
          parseTimestamp("2020-02-29 00:00:00.000")));
  EXPECT_EQ(
      -60 * 60 * 24,
      timestampDiff(
          "second",
          parseTimestamp("2020-03-01 00:00:00.500"),
          parseTimestamp("2020-02-29 00:00:00.500")));
  EXPECT_EQ(
      -60 * 24,
      timestampDiff(
          "minute",
          parseTimestamp("2020-03-01 00:00:00.500"),
          parseTimestamp("2020-02-29 00:00:00.500")));
  EXPECT_EQ(
      -24,
      timestampDiff(
          "hour",
          parseTimestamp("2020-03-01 00:00:00.500"),
          parseTimestamp("2020-02-29 00:00:00.500")));
  EXPECT_EQ(
      -366,
      timestampDiff(
          "day",
          parseTimestamp("2020-02-29 10:00:00.500"),
          parseTimestamp("2019-02-28 10:00:00.500")));
  EXPECT_EQ(
      -12,
      timestampDiff(
          "month",
          parseTimestamp("2020-02-29 10:00:00.500"),
          parseTimestamp("2019-02-28 10:00:00.500")));
  EXPECT_EQ(
      -4,
      timestampDiff(
          "quarter",
          parseTimestamp("2020-02-29 10:00:00.500"),
          parseTimestamp("2019-02-28 10:00:00.500")));
  EXPECT_EQ(
      -2,
      timestampDiff(
          "year",
          parseTimestamp("2020-02-29 10:00:00.500"),
          parseTimestamp("2018-02-28 10:00:00.500")));

  // One more whole second than fits, less a sub-second part that brings the
  // difference to exactly INT64_MAX microseconds.
  EXPECT_EQ(
      INT64_MAX,
      timestampDiff(
          "microsecond",
          Timestamp(-1, 999'999'000),
          Timestamp(9'223'372'036'854, 775'806'000)));
  // One microsecond more does not fit in 64 bits: an error, not a wrapped
  // value.
  VELOX_ASSERT_USER_THROW(
      timestampDiff(
          "microsecond",
          Timestamp(-1, 999'999'000),
          Timestamp(9'223'372'036'854, 775'807'000)),
      "Timestamp difference overflows in microseconds");
}

TEST_F(DateTimeFunctionsTest, timestampadd) {
  const auto timestampadd = [&](const std::string& unit,
                                std::optional<int32_t> value,
                                std::optional<Timestamp> timestamp) {
    return evaluateOnce<Timestamp>(
        fmt::format("timestampadd('{}', c0, c1)", unit), value, timestamp);
  };

  const auto timestampaddBigint = [&](const std::string& unit,
                                      std::optional<int64_t> value,
                                      std::optional<Timestamp> timestamp) {
    return evaluateOnce<Timestamp>(
        fmt::format("timestampadd('{}', c0, c1)", unit), value, timestamp);
  };

  // Check null behaviors.
  EXPECT_EQ(std::nullopt, timestampadd("second", 1, std::nullopt));
  EXPECT_EQ(std::nullopt, timestampadd("month", std::nullopt, Timestamp(0, 0)));
  EXPECT_EQ(
      std::nullopt, timestampaddBigint("month", std::nullopt, Timestamp(0, 0)));

  // Check invalid units.
  VELOX_ASSERT_THROW(
      timestampadd("invalid_unit", 1, Timestamp(0, 0)),
      "Unsupported datetime unit: invalid_unit");
  VELOX_ASSERT_THROW(
      timestampaddBigint("invalid_unit", 1, Timestamp(0, 0)),
      "Unsupported datetime unit: invalid_unit");

  EXPECT_EQ(
      Timestamp(1551348061, 999) /*2019-02-28 10:01:01.000000*/,
      timestampadd(
          "microsecond",
          60 * 1000000 + 500,
          Timestamp(1551348000, 999'500'999) /*2019-02-28 10:00:00.999500*/));
  EXPECT_EQ(
      Timestamp(1551348061, 999) /*2019-02-28 10:01:01.000000*/,
      timestampaddBigint(
          "microsecond",
          60 * 1000000 + 500,
          Timestamp(1551348000, 999'500'999) /*2019-02-28 10:00:00.999500*/));
  EXPECT_EQ(
      Timestamp(1551348061, 999'999) /*2019-02-28 10:01:01.000*/,
      timestampadd(
          "millisecond",
          60 * 1000 + 500,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1551434400, 500'999'999) /*2019-03-01 10:00:00.500*/,
      timestampadd(
          "second",
          60 * 60 * 24,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1551434400, 500'999'999) /*2019-03-01 10:00:00.500*/,
      timestampadd(
          "minute",
          60 * 24,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1551434400, 500'999'999) /*2019-03-01 10:00:00.500*/,
      timestampadd(
          "hour",
          24,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1551434400, 500'999'999) /*2019-03-01 10:00:00.500*/,
      timestampadd(
          "day",
          1,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1551434400, 500'999'999) /*2019-03-01 10:00:00.500*/,
      timestampadd(
          "dayofyear",
          1,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));
  EXPECT_EQ(
      parseTimestamp("2019-03-07 10:00:00.500"),
      timestampadd("week", 1, parseTimestamp("2019-02-28 10:00:00.500")));
  EXPECT_EQ(
      Timestamp(1585389600, 500'999'999) /*2020-03-28 10:00:00.500*/,
      timestampadd(
          "month",
          12 + 1,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1582884000, 500'999'999) /*2020-02-28 10:00:00.500*/,
      timestampadd(
          "quarter",
          4,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1582884000, 500'999'999) /*2020-02-28 10:00:00.500*/,
      timestampadd(
          "year",
          1,
          Timestamp(1551348000, 500'999'999) /*2019-02-28 10:00:00.500*/));

  // Test for coercing to the last day of a year-month.
  EXPECT_EQ(
      Timestamp(1582970400, 500'999'999) /*2020-02-29 10:00:00.500*/,
      timestampadd(
          "day",
          365 + 30,
          Timestamp(1548842400, 500'999'999) /*2019-01-30 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1582970400, 500'999'999) /*2020-02-29 10:00:00.500*/,
      timestampadd(
          "month",
          12 + 1,
          Timestamp(1548842400, 500'999'999) /*2019-01-30 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1582970400, 500'999'999) /*2020-02-29 10:00:00.500*/,
      timestampadd(
          "quarter",
          1,
          Timestamp(1575108000, 500'999'999) /*2019-11-30 10:00:00.500*/));
  EXPECT_EQ(
      Timestamp(1898503200, 500'999'999) /*2030-02-28 10:00:00.500*/,
      timestampadd(
          "year",
          10,
          Timestamp(1582970400, 500'999'999) /*2020-02-29 10:00:00.500*/));

  // Timestamps before the epoch keep the calendar day of their local time,
  // so the month arithmetic starts from November 30, not December 1.
  EXPECT_EQ(
      parseTimestamp("1969-12-30 12:00:00"),
      timestampadd("month", 1, parseTimestamp("1969-11-30 12:00:00")));
  EXPECT_EQ(
      parseTimestamp("1969-02-28 12:00:00"),
      timestampadd("month", 1, parseTimestamp("1969-01-30 12:00:00")));
  EXPECT_EQ(
      parseTimestamp("1969-05-28 12:00:00"),
      timestampadd("quarter", 1, parseTimestamp("1969-02-28 12:00:00")));
  EXPECT_EQ(
      parseTimestamp("1968-02-28 12:00:00"),
      timestampadd("year", -1, parseTimestamp("1969-02-28 12:00:00")));

  // A result outside the Timestamp range is an error, not a wrapped value.
  VELOX_ASSERT_USER_THROW(
      timestampadd("second", 1, Timestamp::max()),
      "Timestamp is out of range after arithmetic");

  // A result far outside the supported range throws, also in a time zone with
  // DST rules.
  setQueryTimeZone("America/Los_Angeles");
  VELOX_ASSERT_USER_THROW(
      timestampadd(
          "year",
          std::numeric_limits<int32_t>::max(),
          parseTimestamp("1800-01-01 00:00:00")),
      "Timestamp is out of range after arithmetic");
  VELOX_ASSERT_USER_THROW(
      timestampadd(
          "year",
          std::numeric_limits<int32_t>::min(),
          parseTimestamp("1800-01-01 00:00:00")),
      "Year is out of range after arithmetic");
}

TEST_F(DateTimeFunctionsTest, timestampAddTimestampUtc) {
  const auto timestampAddUtc = [&](const std::string& unit,
                                   std::optional<int32_t> value,
                                   std::optional<Timestamp> ts) {
    return evaluateOnce<Timestamp>(
        fmt::format("timestampadd('{}', c0, c1)", unit),
        {INTEGER(), TIMESTAMP_UTC()},
        value,
        ts);
  };

  // 2019-02-28 10:00:00.500 UTC
  auto base = std::make_optional(Timestamp(1551348000, 500'999'999));

  EXPECT_EQ(
      Timestamp(1551348010, 500'999'999), timestampAddUtc("second", 10, base));
  EXPECT_EQ(
      Timestamp(1551348060, 500'999'999), timestampAddUtc("minute", 1, base));
  EXPECT_EQ(
      Timestamp(1551351600, 500'999'999), timestampAddUtc("hour", 1, base));
  EXPECT_EQ(
      Timestamp(1551434400, 500'999'999), timestampAddUtc("day", 1, base));

  // TIMESTAMP UTC must not be affected by session timezone.
  setQueryTimeZone("America/Los_Angeles");

  EXPECT_EQ(
      Timestamp(1551348010, 500'999'999), timestampAddUtc("second", 10, base));
  EXPECT_EQ(
      Timestamp(1551348060, 500'999'999), timestampAddUtc("minute", 1, base));
  EXPECT_EQ(
      Timestamp(1551351600, 500'999'999), timestampAddUtc("hour", 1, base));
  EXPECT_EQ(
      Timestamp(1551434400, 500'999'999), timestampAddUtc("day", 1, base));
}

TEST_F(DateTimeFunctionsTest, monthsBetween) {
  const auto monthsBetween = [&](std::optional<Timestamp> timestamp1,
                                 std::optional<Timestamp> timestamp2,
                                 std::optional<bool> roundOff) {
    return evaluateOnce<double>(
        "months_between(c0, c1, c2)", timestamp1, timestamp2, roundOff);
  };

  EXPECT_EQ(
      3.94959677,
      monthsBetween(
          parseTimestamp("1997-02-28 10:30:00"),
          parseTimestamp("1996-10-30"),
          true));
  EXPECT_EQ(
      3.9495967741935485,
      monthsBetween(
          parseTimestamp("1997-02-28 10:30:00"),
          parseTimestamp("1996-10-30"),
          false));
  EXPECT_EQ(
      3.9495949074074073,
      monthsBetween(
          parseTimestamp("1997-02-28 10:30:00"),
          parseTimestamp("1996-10-30 00:00:05"),
          false));
  EXPECT_EQ(
      -3.9495949074074073,
      monthsBetween(
          parseTimestamp("1996-10-30 00:00:05"),
          parseTimestamp("1997-02-28 10:30:00"),
          false));
  // `timestamp1` and `timestamp2` both are the last day of month.
  EXPECT_EQ(
      11,
      monthsBetween(
          parseTimestamp("1997-02-28 10:30:00"),
          parseTimestamp("1996-03-31 11:00:00"),
          true));
  // `timestamp1` and `timestamp2` are on the same day of month.
  EXPECT_EQ(
      11,
      monthsBetween(
          parseTimestamp("1997-02-28 10:30:00"),
          parseTimestamp("1996-03-28 11:00:00"),
          true));
  EXPECT_EQ(
      11,
      monthsBetween(
          parseTimestamp("1997-02-21 10:30:00"),
          parseTimestamp("1996-03-21 11:00:00"),
          true));

  // The time of day is the time since the start of the day in the session time
  // zone, which differs from the local time on days with daylight saving time
  // transitions. 1972-04-30 19:00:00 UTC is 12:00:00 in Los Angeles, 11 hours
  // after the start of the day.
  setQueryTimeZone("America/Los_Angeles");
  EXPECT_EQ(
      1.950268817204301,
      monthsBetween(
          parseTimestamp("1972-04-30 19:00:00"),
          parseTimestamp("1972-03-01 08:00:00"),
          false));
  EXPECT_EQ(
      1.95026882,
      monthsBetween(
          parseTimestamp("1972-04-30 19:00:00"),
          parseTimestamp("1972-03-01 08:00:00"),
          true));
  EXPECT_EQ(
      1.049731182795699,
      monthsBetween(
          parseTimestamp("1972-06-01 07:00:00"),
          parseTimestamp("1972-04-30 19:00:00"),
          false));
  // 1972-10-29 20:00:00 UTC is 12:00:00 in Los Angeles, 13 hours after the
  // start of the day.
  EXPECT_EQ(
      1.9206989247311828,
      monthsBetween(
          parseTimestamp("1972-10-29 20:00:00"),
          parseTimestamp("1972-09-01 07:00:00"),
          false));
  // 2018-11-04 in Sao Paulo starts at 01:00:00, so 2018-11-04 14:00:00 UTC,
  // which is 12:00:00 there, is 11 hours after the start of the day.
  setQueryTimeZone("America/Sao_Paulo");
  EXPECT_EQ(
      1.1115591397849462,
      monthsBetween(
          parseTimestamp("2018-11-04 14:00:00"),
          parseTimestamp("2018-10-01 03:00:00"),
          false));
}
TEST_F(DateTimeFunctionsTest, dateFormat) {
  const auto dateFormat = [&](std::optional<Timestamp> timestamp,
                              std::optional<std::string> format) {
    return evaluateOnce<std::string>("date_format(c0, c1)", timestamp, format);
  };

  // Check invalid format.
  EXPECT_THROW(dateFormat(parseTimestamp("1970-01-01"), "u"), VeloxUserError);
  EXPECT_THROW(
      dateFormat(parseTimestamp("1970-01-01"), "'abcd"), VeloxUserError);

  // Check Simple tests.
  EXPECT_EQ("AD", dateFormat(parseTimestamp("1970-01-01"), "G"));
  EXPECT_EQ("19", dateFormat(parseTimestamp("1900-01-01"), "C"));
  EXPECT_EQ("2020", dateFormat(parseTimestamp("2020-01-01"), "Y"));
  EXPECT_EQ("1", dateFormat(parseTimestamp("2022-01-01"), "D"));
  EXPECT_EQ("1", dateFormat(parseTimestamp("2022-01-01"), "d"));
  EXPECT_EQ("AM", dateFormat(parseTimestamp("2022-01-01 00:00:00"), "a"));
  EXPECT_EQ(
      "2022-01-01 00:00:00",
      dateFormat(parseTimestamp("2022-01-01"), "yyyy-MM-dd HH:mm:ss"));

  enableLegacyFormatter();
  EXPECT_EQ("4", dateFormat(parseTimestamp("1970-01-01"), "u"));
}
} // namespace
} // namespace facebook::velox::functions::sparksql::test
