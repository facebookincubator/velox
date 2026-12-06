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

#include <folly/ScopeGuard.h>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/SparkErrorCodes.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"
#include "velox/type/tz/TimeZoneMap.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

class MakeTimestampTest : public SparkFunctionBaseTest {
 protected:
  void setQueryTimeZone(const std::string& timeZone) {
    queryCtx_->testingOverrideConfigUnsafe({
        {core::QueryConfig::kSessionTimezone, timeZone},
        {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
    });
  }

  // Evaluates the 6-argument (year, month, day, hour, minute, micros) form
  // of 'functionName'.
  std::optional<Timestamp> evalMakeTimestamp(
      const std::string& functionName,
      std::optional<int32_t> year,
      std::optional<int32_t> month,
      std::optional<int32_t> day,
      std::optional<int32_t> hour,
      std::optional<int32_t> minute,
      std::optional<int64_t> micros,
      const TypePtr& microsType) {
    return evaluateOnce<Timestamp>(
        fmt::format("{}(c0, c1, c2, c3, c4, c5)", functionName),
        {INTEGER(), INTEGER(), INTEGER(), INTEGER(), INTEGER(), microsType},
        year,
        month,
        day,
        hour,
        minute,
        micros);
  }

  // Evaluates the 7-argument (..., timezone) form of 'functionName'.
  std::optional<Timestamp> evalMakeTimestampWithTimezone(
      const std::string& functionName,
      std::optional<int32_t> year,
      std::optional<int32_t> month,
      std::optional<int32_t> day,
      std::optional<int32_t> hour,
      std::optional<int32_t> minute,
      std::optional<int64_t> micros,
      std::optional<std::string> timezone,
      const TypePtr& microsType) {
    return evaluateOnce<Timestamp>(
        fmt::format("{}(c0, c1, c2, c3, c4, c5, c6)", functionName),
        {INTEGER(),
         INTEGER(),
         INTEGER(),
         INTEGER(),
         INTEGER(),
         microsType,
         VARCHAR()},
        year,
        month,
        day,
        hour,
        minute,
        micros,
        std::move(timezone));
  }

  // Evaluates 'functionCall' against 'data' and asserts the result matches
  // 'expected'.
  void assertMakeTimestamp(
      const std::string& functionCall,
      const RowVectorPtr& data,
      const VectorPtr& expected) {
    auto result = evaluate(functionCall, data);
    facebook::velox::test::assertEqualVectors(expected, result);
  }
};

TEST_F(MakeTimestampTest, basic) {
  const auto microsType = DECIMAL(16, 6);
  const auto testMakeTimestamp = [&](const RowVectorPtr& data,
                                     const VectorPtr& expected,
                                     bool hasTimeZone) {
    assertMakeTimestamp(
        hasTimeZone ? "make_timestamp(c0, c1, c2, c3, c4, c5, c6)"
                    : "make_timestamp(c0, c1, c2, c3, c4, c5)",
        data,
        expected);
  };
  const auto testConstantTimezone = [&](const RowVectorPtr& data,
                                        const std::string& timezone,
                                        const VectorPtr& expected) {
    assertMakeTimestamp(
        fmt::format("make_timestamp(c0, c1, c2, c3, c4, c5, '{}')", timezone),
        data,
        expected);
  };

  // Valid cases w/o time zone argument.
  {
    const auto year = makeFlatVector<int32_t>({2021, 2021, 2021, 2021, 2021});
    const auto month = makeFlatVector<int32_t>({7, 7, 7, 7, 7});
    const auto day = makeFlatVector<int32_t>({11, 11, 11, 11, 11});
    const auto hour = makeFlatVector<int32_t>({6, 6, 6, 6, 6});
    const auto minute = makeFlatVector<int32_t>({30, 30, 30, 30, 30});
    const auto micros = makeNullableFlatVector<int64_t>(
        {45678000, 1e6, 6e7, 59999999, std::nullopt}, microsType);
    auto data = makeRowVector({year, month, day, hour, minute, micros});

    setQueryTimeZone("GMT");
    auto expectedGMT = makeNullableFlatVector<Timestamp>(
        {parseTimestamp("2021-07-11 06:30:45.678"),
         parseTimestamp("2021-07-11 06:30:01"),
         parseTimestamp("2021-07-11 06:31:00"),
         parseTimestamp("2021-07-11 06:30:59.999999"),
         std::nullopt});
    testMakeTimestamp(data, expectedGMT, false);
    testConstantTimezone(data, "GMT", expectedGMT);

    setQueryTimeZone("Asia/Shanghai");
    auto expectedSessionTimezone = makeNullableFlatVector<Timestamp>(
        {parseTimestamp("2021-07-10 22:30:45.678"),
         parseTimestamp("2021-07-10 22:30:01"),
         parseTimestamp("2021-07-10 22:31:00"),
         parseTimestamp("2021-07-10 22:30:59.999999"),
         std::nullopt});
    testMakeTimestamp(data, expectedSessionTimezone, false);
    // Session time zone will be ignored if time zone is specified in argument.
    testConstantTimezone(data, "GMT", expectedGMT);
  }

  // Valid cases w/ time zone argument.
  {
    setQueryTimeZone("Asia/Shanghai");
    const auto year = makeFlatVector<int32_t>({2021, 2021, 1, 2024});
    const auto month = makeFlatVector<int32_t>({07, 07, 1, 3});
    const auto day = makeFlatVector<int32_t>({11, 11, 1, 10});
    const auto hour = makeFlatVector<int32_t>({6, 6, 1, 2});
    const auto minute = makeFlatVector<int32_t>({30, 30, 1, 1});
    const auto micros =
        makeFlatVector<int64_t>({45678000, 45678000, 0, 45678000}, microsType);
    const auto timeZone = makeNullableFlatVector<StringView>(
        {"GMT", "CET", std::nullopt, "America/Chicago"});
    auto data =
        makeRowVector({year, month, day, hour, minute, micros, timeZone});
    // Session time zone will be ignored if time zone is specified in argument.
    auto expected = makeNullableFlatVector<Timestamp>(
        {parseTimestamp("2021-07-11 06:30:45.678"),
         parseTimestamp("2021-07-11 04:30:45.678"),
         std::nullopt,
         parseTimestamp("2024-03-10 08:01:45.678")});
    testMakeTimestamp(data, expected, true);
  }
}

TEST_F(MakeTimestampTest, errors) {
  const auto microsType = DECIMAL(16, 6);
  const auto testInvalidInputs = [&](const RowVectorPtr& data) {
    std::vector<std::optional<Timestamp>> nullResults(
        data->size(), std::nullopt);
    auto expected = makeNullableFlatVector<Timestamp>(nullResults);
    assertMakeTimestamp(
        "make_timestamp(c0, c1, c2, c3, c4, c5)", data, expected);
  };
  std::optional<int32_t> one = 1;
  const auto testInvalidSeconds = [&](std::optional<int64_t> microsec) {
    auto result = evalMakeTimestamp(
        "make_timestamp", one, one, one, one, one, microsec, microsType);
    EXPECT_EQ(result, std::nullopt);
  };
  const auto testInvalidArguments = [&](std::optional<int64_t> microsec,
                                        const TypePtr& microsType) {
    return evalMakeTimestamp(
        "make_timestamp", one, one, one, one, one, microsec, microsType);
  };

  // Throw if no session time zone.
  VELOX_ASSERT_USER_THROW(
      testInvalidArguments(60007000, DECIMAL(16, 6)),
      "make_timestamp requires session time zone to be set.");

  setQueryTimeZone("Asia/Shanghai");
  // Invalid input returns null (ANSI is off by default).
  const auto year = makeFlatVector<int32_t>(
      {facebook::velox::util::kMinYear - 1,
       facebook::velox::util::kMaxYear + 1,
       1,
       1,
       1,
       1,
       1,
       1,
       1,
       1});
  const auto month = makeFlatVector<int32_t>({1, 1, 0, 13, 1, 1, 1, 1, 1, 1});
  const auto day = makeFlatVector<int32_t>({1, 1, 1, 1, 0, 32, 1, 1, 1, 1});
  const auto hour = makeFlatVector<int32_t>({1, 1, 1, 1, 1, 1, 25, 1, 24, 1});
  const auto minute = makeFlatVector<int32_t>({1, 1, 1, 1, 1, 1, 1, 61, 1, 60});
  const auto micros =
      makeFlatVector<int64_t>({1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, microsType);
  auto data = makeRowVector({year, month, day, hour, minute, micros});
  testInvalidInputs(data);

  // Seconds should be either in the range of [0,59], or 60 with zero
  // microseconds.
  testInvalidSeconds(61e6);
  testInvalidSeconds(99999999);
  testInvalidSeconds(999999999);
  testInvalidSeconds(60007000);

  // Throw if data type for microseconds is invalid. Seconds must be a short
  // decimal (precision <= 18) with scale 6; both a too-large precision and a
  // wrong scale fail signature resolution rather than a runtime check.
  VELOX_ASSERT_THROW(
      testInvalidArguments(1e6, DECIMAL(20, 6)),
      "Scalar function signature is not supported: "
      "make_timestamp(INTEGER, INTEGER, INTEGER, INTEGER, INTEGER, "
      "DECIMAL(20, 6)).");
  VELOX_ASSERT_THROW(
      testInvalidArguments(1e6, DECIMAL(16, 8)),
      "Scalar function signature is not supported: "
      "make_timestamp(INTEGER, INTEGER, INTEGER, INTEGER, INTEGER, "
      "DECIMAL(16, 8)).");
}

TEST_F(MakeTimestampTest, ansiErrors) {
  // Under ANSI mode each invalid argument throws with a field-specific
  // message rather than returning NULL.
  const auto microsType = DECIMAL(16, 6);
  queryCtx_->testingOverrideConfigUnsafe({
      {core::QueryConfig::kSessionTimezone, "Asia/Shanghai"},
      {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
      {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"},
  });

  const auto eval = [&](int32_t year,
                        int32_t month,
                        int32_t day,
                        int32_t hour,
                        int32_t minute,
                        int64_t micros) {
    return evalMakeTimestamp(
        "make_timestamp",
        std::optional<int32_t>(year),
        std::optional<int32_t>(month),
        std::optional<int32_t>(day),
        std::optional<int32_t>(hour),
        std::optional<int32_t>(minute),
        std::optional<int64_t>(micros),
        microsType);
  };

  constexpr auto kOutOfBounds =
      spark_error_code::kDatetimeFieldOutOfBoundsWithoutSuggestion;

  // Hour out of range.
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 24, 30, 0),
      kOutOfBounds,
      "Invalid value for hour, must be in [0, 24): 24");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, -1, 30, 0),
      kOutOfBounds,
      "Invalid value for hour, must be in [0, 24): -1");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 25, 30, 0),
      kOutOfBounds,
      "Invalid value for hour, must be in [0, 24): 25");

  // Minute out of range.
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 6, 60, 0),
      kOutOfBounds,
      "Invalid value for minute, must be in [0, 60): 60");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 6, -1, 0),
      kOutOfBounds,
      "Invalid value for minute, must be in [0, 60): -1");

  // Negative microseconds.
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 6, 30, -1),
      kOutOfBounds,
      "Invalid value for second microseconds, must be non-negative: -1");

  // Seconds out of range. 60 seconds with a fraction is an invalid fraction.
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 6, 30, 61'000'000),
      kOutOfBounds,
      "Invalid value for second, must be in [0, 60] with 0 microseconds at 60: 61.000000");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 6, 30, 60'007'000),
      spark_error_code::kInvalidFractionOfSecond,
      "Invalid value for second, must be in [0, 60] with 0 microseconds at 60: 60.007000");

  // Invalid date components.
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 0, 11, 6, 30, 0), kOutOfBounds, "Date out of range");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 13, 11, 6, 30, 0), kOutOfBounds, "Date out of range");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 0, 6, 30, 0), kOutOfBounds, "Date out of range");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 32, 6, 30, 0), kOutOfBounds, "Date out of range");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(facebook::velox::util::kMinYear - 1, 7, 11, 6, 30, 0),
      kOutOfBounds,
      "Date out of range");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(facebook::velox::util::kMaxYear + 1, 7, 11, 6, 30, 0),
      kOutOfBounds,
      "Date out of range");

  // With more than one invalid argument, 60 seconds with a fraction is checked
  // first (INVALID_FRACTION_OF_SECOND), then the date, hour, minute and
  // seconds (DATETIME_FIELD_OUT_OF_BOUNDS).
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 13, 11, 24, 60, 60'500'000),
      spark_error_code::kInvalidFractionOfSecond,
      "Invalid value for second, must be in [0, 60] with 0 microseconds at 60: 60.500000");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 13, 11, 24, 60, 0), kOutOfBounds, "Date out of range");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 24, 60, 61'000'000),
      kOutOfBounds,
      "Invalid value for hour, must be in [0, 24): 24");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(2021, 7, 11, 6, 60, 61'000'000),
      kOutOfBounds,
      "Invalid value for minute, must be in [0, 60): 60");
}

TEST_F(MakeTimestampTest, invalidTimezone) {
  // Use valid datetime fields so the time zone is the only invalid argument,
  // except in the last check: the time zone is checked before the other
  // fields, so an invalid time zone raises INVALID_TIMEZONE.
  const auto microsType = DECIMAL(16, 6);
  const auto year = makeFlatVector<int32_t>({2021, 2021, 2021});
  const auto month = makeFlatVector<int32_t>({7, 7, 7});
  const auto day = makeFlatVector<int32_t>({11, 11, 11});
  const auto hour = makeFlatVector<int32_t>({6, 6, 6});
  const auto minute = makeFlatVector<int32_t>({30, 30, 30});
  const auto micros =
      makeFlatVector<int64_t>({45'678'000, 1'000'000, 60'000'000}, microsType);
  auto data = makeRowVector({year, month, day, hour, minute, micros});

  // Time zone is not set.
  VELOX_ASSERT_USER_THROW(
      evaluate("make_timestamp(c0, c1, c2, c3, c4, c5)", data),
      "make_timestamp requires session time zone to be set.");

  const auto allNull = makeNullableFlatVector<Timestamp>(
      {std::nullopt, std::nullopt, std::nullopt});
  const auto invalidTimeZones =
      makeFlatVector<StringView>({"Invalid", "", "Bad/Zone"});
  auto dataWithTimeZones =
      makeRowVector({year, month, day, hour, minute, micros, invalidTimeZones});

  // ANSI off: invalid timezone yields NULL, matching Spark's codegen
  // semantics.
  setQueryTimeZone("GMT");
  for (auto timeZone : {"Invalid", ""}) {
    SCOPED_TRACE(fmt::format("timezone: {}", timeZone));
    assertMakeTimestamp(
        fmt::format("make_timestamp(c0, c1, c2, c3, c4, c5, '{}')", timeZone),
        data,
        allNull);
  }
  assertMakeTimestamp(
      "make_timestamp(c0, c1, c2, c3, c4, c5, c6)", dataWithTimeZones, allNull);

  // ANSI on: invalid timezone throws.
  queryCtx_->testingOverrideConfigUnsafe({
      {core::QueryConfig::kSessionTimezone, "GMT"},
      {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
      {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"},
  });
  for (auto timeZone : {"Invalid", ""}) {
    SCOPED_TRACE(fmt::format("timezone: {}", timeZone));
    VELOX_ASSERT_USER_THROW_CODE(
        evaluate(
            fmt::format(
                "make_timestamp(c0, c1, c2, c3, c4, c5, '{}')", timeZone),
            data),
        spark_error_code::kInvalidTimezone,
        fmt::format("Unknown time zone: '{}'", timeZone));
  }
  VELOX_ASSERT_USER_THROW_CODE(
      evaluate("make_timestamp(c0, c1, c2, c3, c4, c5, c6)", dataWithTimeZones),
      spark_error_code::kInvalidTimezone,
      "Unknown time zone: 'Invalid'");

  // An invalid timezone is reported before invalid fields.
  VELOX_ASSERT_USER_THROW_CODE(
      evaluate(
          "make_timestamp(c0, c1, c2, c3, c4, c5, 'Invalid')",
          makeRowVector(
              {makeFlatVector<int32_t>({2021}),
               makeFlatVector<int32_t>({13}),
               makeFlatVector<int32_t>({11}),
               makeFlatVector<int32_t>({24}),
               makeFlatVector<int32_t>({30}),
               makeFlatVector<int64_t>({60'500'000}, microsType)})),
      spark_error_code::kInvalidTimezone,
      "Unknown time zone: 'Invalid'");
}

TEST_F(MakeTimestampTest, makeTimestampNtz) {
  const auto microsType = DECIMAL(16, 6);
  const auto year = makeFlatVector<int32_t>({2021, 2021, 2021, 2021});
  const auto month = makeFlatVector<int32_t>({7, 7, 7, 7});
  const auto day = makeFlatVector<int32_t>({11, 11, 11, 11});
  const auto hour = makeFlatVector<int32_t>({6, 6, 6, 6});
  const auto minute = makeFlatVector<int32_t>({30, 30, 30, 30});
  const auto micros = makeFlatVector<int64_t>(
      {45'678'000, 1'000'000, 60'000'000, 59'999'999}, microsType);
  auto data = makeRowVector({year, month, day, hour, minute, micros});
  auto expected = makeNullableFlatVector<Timestamp>(
      {parseTimestamp("2021-07-11 06:30:45.678"),
       parseTimestamp("2021-07-11 06:30:01"),
       parseTimestamp("2021-07-11 06:31:00"),
       parseTimestamp("2021-07-11 06:30:59.999999")},
      TIMESTAMP_UTC());

  assertMakeTimestamp(
      "make_timestamp_ntz(c0, c1, c2, c3, c4, c5)", data, expected);

  setQueryTimeZone("America/Los_Angeles");
  assertMakeTimestamp(
      "make_timestamp_ntz(c0, c1, c2, c3, c4, c5)", data, expected);

  setQueryTimeZone("Asia/Riyadh");
  assertMakeTimestamp(
      "make_timestamp_ntz(c0, c1, c2, c3, c4, c5)", data, expected);
}

TEST_F(MakeTimestampTest, makeTimestampNtzErrors) {
  const auto microsType = DECIMAL(16, 6);
  std::optional<int32_t> one = 1;

  EXPECT_NO_THROW(evalMakeTimestamp(
      "make_timestamp_ntz",
      one,
      one,
      one,
      one,
      one,
      std::optional<int64_t>(45'678'000),
      microsType));

  const auto testInvalidSeconds = [&](std::optional<int64_t> microsec) {
    auto result = evalMakeTimestamp(
        "make_timestamp_ntz", one, one, one, one, one, microsec, microsType);
    EXPECT_EQ(result, std::nullopt);
  };
  testInvalidSeconds(61'000'000);
  testInvalidSeconds(60'007'000);

  // Throw if data type for microseconds is invalid, same as make_timestamp.
  VELOX_ASSERT_THROW(
      evalMakeTimestamp(
          "make_timestamp_ntz",
          one,
          one,
          one,
          one,
          one,
          std::optional<int64_t>(1'000'000),
          DECIMAL(20, 6)),
      "Scalar function signature is not supported: "
      "make_timestamp_ntz(INTEGER, INTEGER, INTEGER, INTEGER, INTEGER, "
      "DECIMAL(20, 6)).");

  // Under ANSI mode, invalid arguments throw with the same error codes as
  // make_timestamp.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"}});
  const auto eval = [&](int32_t month, int32_t hour, int64_t micros) {
    return evalMakeTimestamp(
        "make_timestamp_ntz",
        std::optional<int32_t>(2021),
        std::optional<int32_t>(month),
        std::optional<int32_t>(11),
        std::optional<int32_t>(hour),
        std::optional<int32_t>(30),
        std::optional<int64_t>(micros),
        microsType);
  };
  constexpr auto kOutOfBounds =
      spark_error_code::kDatetimeFieldOutOfBoundsWithoutSuggestion;
  VELOX_ASSERT_USER_THROW_CODE(
      eval(7, 6, 61'000'000),
      kOutOfBounds,
      "Invalid value for second, must be in [0, 60] with 0 microseconds at 60: 61.000000");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(7, 24, 0),
      kOutOfBounds,
      "Invalid value for hour, must be in [0, 24): 24");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(13, 6, 0), kOutOfBounds, "Date out of range");
  VELOX_ASSERT_USER_THROW_CODE(
      eval(7, 6, 60'007'000),
      spark_error_code::kInvalidFractionOfSecond,
      "Invalid value for second, must be in [0, 60] with 0 microseconds at 60: 60.007000");
}

TEST_F(MakeTimestampTest, tryMakeTimestampNtz) {
  const auto microsType = DECIMAL(16, 6);
  std::optional<int32_t> one = 1;

  // try_make_timestamp_ntz returns NULL under ANSI mode.
  SCOPE_EXIT {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "false"}});
  };
  queryCtx_->testingOverrideConfigUnsafe({
      {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"},
  });

  VELOX_ASSERT_USER_THROW(
      evalMakeTimestamp(
          "make_timestamp_ntz",
          one,
          one,
          one,
          one,
          one,
          std::optional<int64_t>(61'000'000),
          microsType),
      "Invalid value for second");

  auto result = evalMakeTimestamp(
      "try_make_timestamp_ntz",
      one,
      one,
      one,
      one,
      one,
      std::optional<int64_t>(61'000'000),
      microsType);
  EXPECT_EQ(result, std::nullopt);

  result = evalMakeTimestamp(
      "try_make_timestamp_ntz",
      std::optional<int32_t>(2021),
      std::optional<int32_t>(7),
      std::optional<int32_t>(11),
      std::optional<int32_t>(6),
      std::optional<int32_t>(30),
      std::optional<int64_t>(45'678'000),
      microsType);
  EXPECT_EQ(result, parseTimestamp("2021-07-11 06:30:45.678"));
}

TEST_F(MakeTimestampTest, tryMakeTimestamp) {
  const auto microsType = DECIMAL(16, 6);
  std::optional<int32_t> one = 1;

  // Missing session timezone still throws for the 6-arg form -- this is a
  // Velox configuration guard, not a data-validation error, so it isn't
  // suppressed by try semantics.
  VELOX_ASSERT_USER_THROW(
      evalMakeTimestamp(
          "try_make_timestamp",
          one,
          one,
          one,
          one,
          one,
          std::optional<int64_t>(45'678'000),
          microsType),
      "make_timestamp requires session time zone to be set.");

  setQueryTimeZone("GMT");

  // Valid inputs match make_timestamp exactly, 6-arg and 7-arg.
  auto result = evalMakeTimestamp(
      "try_make_timestamp",
      std::optional<int32_t>(2021),
      std::optional<int32_t>(7),
      std::optional<int32_t>(11),
      std::optional<int32_t>(6),
      std::optional<int32_t>(30),
      std::optional<int64_t>(45'678'000),
      microsType);
  EXPECT_EQ(result, parseTimestamp("2021-07-11 06:30:45.678"));

  result = evalMakeTimestampWithTimezone(
      "try_make_timestamp",
      std::optional<int32_t>(2021),
      std::optional<int32_t>(7),
      std::optional<int32_t>(11),
      std::optional<int32_t>(6),
      std::optional<int32_t>(30),
      std::optional<int64_t>(45'678'000),
      std::optional<std::string>("CET"),
      microsType);
  // Same (year, month, day, hour, minute, micros, "CET") row as the 'CET'
  // case in the `basic` test above.
  EXPECT_EQ(result, parseTimestamp("2021-07-11 04:30:45.678"));

  // try_make_timestamp returns NULL under ANSI mode, unlike make_timestamp
  // (already covered by ansiErrors/invalidTimezone).
  SCOPE_EXIT {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "false"}});
  };
  queryCtx_->testingOverrideConfigUnsafe({
      {core::QueryConfig::kSessionTimezone, "GMT"},
      {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
      {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"},
  });

  result = evalMakeTimestamp(
      "try_make_timestamp",
      one,
      one,
      one,
      one,
      one,
      std::optional<int64_t>(61'000'000),
      microsType);
  EXPECT_EQ(result, std::nullopt);

  result = evalMakeTimestampWithTimezone(
      "try_make_timestamp",
      one,
      one,
      one,
      one,
      one,
      std::optional<int64_t>(45'678'000),
      std::optional<std::string>("Invalid"),
      microsType);
  EXPECT_EQ(result, std::nullopt);
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
