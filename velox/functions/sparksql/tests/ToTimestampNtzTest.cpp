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
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

class ToTimestampNtzTest : public SparkFunctionBaseTest {
 protected:
  void setAnsiEnabled(bool value) {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
          value ? "true" : "false"}});
  }

  void enableLegacyFormatter() {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kLegacyDateFormatter),
          "true"}});
  }

  std::optional<Timestamp> evalToTimestampNtzWithFormat(
      std::optional<std::string> input,
      std::optional<std::string> format) {
    return evaluateOnce<Timestamp>(
        "to_timestamp_ntz(c0, c1)",
        {VARCHAR(), VARCHAR()},
        std::move(input),
        std::move(format));
  }

  // Embeds `format` as a literal in the SQL text, so it is a constant
  // expression and exercises the constant-format path in initialize().
  std::optional<Timestamp> evalToTimestampNtzWithLiteralFormat(
      std::optional<std::string> input,
      const std::string& format) {
    return evaluateOnce<Timestamp>(
        fmt::format("to_timestamp_ntz(c0, '{}')", format), std::move(input));
  }
};

TEST_F(ToTimestampNtzTest, sessionTimezoneIgnored) {
  setTimezone("Asia/Shanghai");

  EXPECT_EQ(
      parseTimestamp("1970-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("1970-01-01", "yyyy-MM-dd"));
  EXPECT_EQ(
      parseTimestamp("1970-01-01 08:00:00"),
      evalToTimestampNtzWithFormat(
          "1970-01-01 08:00:00", "yyyy-MM-dd HH:mm:ss"));

  // The offset parsed via ZZ is discarded too. Spark requires the +HHMM
  // form here, so the input uses it. Velox also accepts +HH:MM; see #19982.
  EXPECT_EQ(
      parseTimestamp("2021-11-22 10:54:27"),
      evalToTimestampNtzWithFormat(
          "2021-11-22 10:54:27+0800", "yyyy-MM-dd HH:mm:ssZZ"));
}

TEST_F(ToTimestampNtzTest, basic) {
  EXPECT_EQ(
      parseTimestamp("1970-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("1970-01-01", "yyyy-MM-dd"));
  EXPECT_EQ(
      std::nullopt, evalToTimestampNtzWithFormat("1970-01-01", "yyyy-MM"));
  EXPECT_EQ(
      std::nullopt, evalToTimestampNtzWithFormat(std::nullopt, "yyyy-MM-dd"));
}

TEST_F(ToTimestampNtzTest, ansiInvalidInput) {
  setAnsiEnabled(false);
  EXPECT_EQ(
      std::nullopt, evalToTimestampNtzWithFormat("1970-01-01", "yyyy-MM"));

  setAnsiEnabled(true);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat("1970-01-01", "yyyy-MM"),
      "Invalid date format");
}

TEST_F(ToTimestampNtzTest, basicVector) {
  auto input = makeFlatVector<std::string>(
      {"1970-01-01", "2016-12-31 00:12:00", "1970-01-01"});
  auto format = makeFlatVector<std::string>(
      {"yyyy-MM-dd", "yyyy-MM-dd HH:mm:ss", "yyyy-MM"});
  auto data = makeRowVector({input, format});

  setAnsiEnabled(false);
  auto result = evaluate("to_timestamp_ntz(c0, c1)", data);
  velox::test::assertEqualVectors(
      makeNullableFlatVector<Timestamp>(
          {parseTimestamp("1970-01-01 00:00:00"),
           parseTimestamp("2016-12-31 00:12:00"),
           std::nullopt},
          TIMESTAMP_UTC()),
      result);

  setAnsiEnabled(true);
  VELOX_ASSERT_THROW(
      evaluate("to_timestamp_ntz(c0, c1)", data), "Invalid date format");
}

TEST_F(ToTimestampNtzTest, outputType) {
  auto dataWithFormat = makeRowVector(
      {makeFlatVector<std::string>({"1970-01-01"}),
       makeFlatVector<std::string>({"yyyy-MM-dd"})});
  auto resultWithFormat = evaluate("to_timestamp_ntz(c0, c1)", dataWithFormat);
  ASSERT_TRUE(resultWithFormat->type()->equivalent(*TIMESTAMP_UTC()));
}

// Unlike get_timestamp, this never honors spark.legacy_date_formatter.
TEST_F(ToTimestampNtzTest, legacyFormatterIgnored) {
  enableLegacyFormatter();

  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat("2020/01/24", "AA/MM/dd"),
      "Specifier A is not supported");
}

// Fraction-of-second digits truncate (not round) past the sixth digit.
TEST_F(ToTimestampNtzTest, fractionalSecondPrecision) {
  EXPECT_EQ(
      Timestamp(0, 100'000'000),
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.1", "yyyy-MM-dd HH:mm:ss.S"));
  EXPECT_EQ(
      Timestamp(0, 123'456'000),
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.123456", "yyyy-MM-dd HH:mm:ss.SSSSSS"));
  // 7-9 S's accept matching-width input but still truncate.
  EXPECT_EQ(
      Timestamp(0, 123'456'000),
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.1234567", "yyyy-MM-dd HH:mm:ss.SSSSSSS"));
  EXPECT_EQ(
      Timestamp(0, 123'456'000),
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.12345678", "yyyy-MM-dd HH:mm:ss.SSSSSSSS"));
  EXPECT_EQ(
      Timestamp(0, 123'456'000),
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.123456789", "yyyy-MM-dd HH:mm:ss.SSSSSSSSS"));
  // An S-count is a maximum; fewer digits are zero-padded.
  EXPECT_EQ(
      Timestamp(0, 100'000'000),
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.1", "yyyy-MM-dd HH:mm:ss.SSSSSS"));
  EXPECT_EQ(
      Timestamp(0, 123'000'000),
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.123", "yyyy-MM-dd HH:mm:ss.SSSSSS"));
}

// Vectorized: 6-9 matching S/digits truncate; a mismatched count rejects.
TEST_F(ToTimestampNtzTest, fractionalSecondVector) {
  auto input = makeFlatVector<std::string>(
      {"1970-01-01 00:00:00.123456",
       "1970-01-01 00:00:00.1234567",
       "1970-01-01 00:00:00.12345678",
       "1970-01-01 00:00:00.123456789",
       "1970-01-01 00:00:00.1234567"});
  auto format = makeFlatVector<std::string>(
      {"yyyy-MM-dd HH:mm:ss.SSSSSS",
       "yyyy-MM-dd HH:mm:ss.SSSSSSS",
       "yyyy-MM-dd HH:mm:ss.SSSSSSSS",
       "yyyy-MM-dd HH:mm:ss.SSSSSSSSS",
       "yyyy-MM-dd HH:mm:ss.SSSSSS"});
  auto data = makeRowVector({input, format});

  setAnsiEnabled(false);
  auto result = evaluate("to_timestamp_ntz(c0, c1)", data);
  velox::test::assertEqualVectors(
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 123'456'000),
           Timestamp(0, 123'456'000),
           Timestamp(0, 123'456'000),
           Timestamp(0, 123'456'000),
           std::nullopt},
          TIMESTAMP_UTC()),
      result);
}

// A pattern's S-count bounds how many fractional digits are consumed.
TEST_F(ToTimestampNtzTest, fractionalSecondDigitCountMismatch) {
  setAnsiEnabled(false);
  EXPECT_EQ(
      std::nullopt,
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.1234567", "yyyy-MM-dd HH:mm:ss.SSSSSS"));

  setAnsiEnabled(true);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.1234567", "yyyy-MM-dd HH:mm:ss.SSSSSS"),
      "Invalid date format");
}

// A two-digit year always resolves to 2000 + value, unlike get_timestamp.
TEST_F(ToTimestampNtzTest, twoDigitYear) {
  EXPECT_EQ(
      parseTimestamp("2070-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("70-01-01", "yy-MM-dd"));
  EXPECT_EQ(
      parseTimestamp("2099-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("99-01-01", "yy-MM-dd"));
  EXPECT_EQ(
      parseTimestamp("2000-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("00-01-01", "yy-MM-dd"));

  enableLegacyFormatter();
  EXPECT_EQ(
      parseTimestamp("2070-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("70-01-01", "yy-MM-dd"));
}

// An out-of-range result always throws, even with ANSI off.
TEST_F(ToTimestampNtzTest, overflowUnconditional) {
  setAnsiEnabled(false);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat("+300000-01-01", "yyyy-MM-dd"),
      "Timestamp out of range");

  setAnsiEnabled(true);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat("+300000-01-01", "yyyy-MM-dd"),
      "Timestamp out of range");
}

// Exact microsecond-range boundaries for to_timestamp_ntz.
TEST_F(ToTimestampNtzTest, boundary) {
  const auto* pattern = "yyyy-MM-dd HH:mm:ss.SSSSSS";
  EXPECT_EQ(
      Timestamp(9'223'372'036'854, 775'807'000),
      evalToTimestampNtzWithFormat("+294247-01-10 04:00:54.775807", pattern));
  EXPECT_EQ(
      Timestamp(-9'223'372'036'855, 224'192'000),
      evalToTimestampNtzWithFormat("-290308-12-21 19:59:05.224192", pattern));

  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat("+294247-01-10 04:00:54.775808", pattern),
      "Timestamp out of range");
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat("-290308-12-21 19:59:05.224191", pattern),
      "Timestamp out of range");
}

// Vectorized two-digit year, unaffected by the legacy formatter flag.
TEST_F(ToTimestampNtzTest, twoDigitYearVector) {
  auto input = makeFlatVector<std::string>({"70-01-01", "99-01-01"});
  auto format = makeFlatVector<std::string>({"yy-MM-dd", "yy-MM-dd"});
  auto data = makeRowVector({input, format});
  auto expected = makeNullableFlatVector<Timestamp>(
      {parseTimestamp("2070-01-01 00:00:00"),
       parseTimestamp("2099-01-01 00:00:00")},
      TIMESTAMP_UTC());

  velox::test::assertEqualVectors(
      expected, evaluate("to_timestamp_ntz(c0, c1)", data));

  enableLegacyFormatter();
  velox::test::assertEqualVectors(
      expected, evaluate("to_timestamp_ntz(c0, c1)", data));
}

// Unlike Joda, a missing year defaults to 1970, not 2000.
TEST_F(ToTimestampNtzTest, missingYearDefaultsTo1970) {
  for (bool ansiEnabled : {false, true}) {
    setAnsiEnabled(ansiEnabled);
    EXPECT_EQ(
        parseTimestamp("1970-12-25 00:00:00"),
        evalToTimestampNtzWithFormat("12-25", "MM-dd"));
    EXPECT_EQ(
        parseTimestamp("1970-04-09 00:00:00"),
        evalToTimestampNtzWithFormat("04-09", "MM-dd"));
    EXPECT_EQ(
        parseTimestamp("1970-04-09 00:00:00"),
        evalToTimestampNtzWithFormat("Apr 09", "MMM dd"));
    EXPECT_EQ(
        parseTimestamp("1970-01-09 00:00:00"),
        evalToTimestampNtzWithFormat("09", "dd"));
    // 1970 is not a leap year, so day-of-year 100 is April 10.
    EXPECT_EQ(
        parseTimestamp("1970-04-10 00:00:00"),
        evalToTimestampNtzWithFormat("100", "D"));
  }
}

// 1970 is not a leap year, so the resolved date rejects Feb 29.
TEST_F(ToTimestampNtzTest, missingYearRejectsFeb29) {
  setAnsiEnabled(false);
  EXPECT_EQ(std::nullopt, evalToTimestampNtzWithFormat("02-29", "MM-dd"));

  setAnsiEnabled(true);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat("02-29", "MM-dd"),
      "Value 29 for dayOfMonth must be in the range [1,28] for year 1970 "
      "and month 2.");
}

// Spark parses `y` as year-of-era when an explicit era (G) is present,
// unlike Joda, which always treats `y` as the proleptic year.
TEST_F(ToTimestampNtzTest, era) {
  EXPECT_EQ(
      parseTimestamp("-1233-02-22 02:22:22"),
      evalToTimestampNtzWithFormat(
          "BC 1234-02-22 02:22:22", "G yyyy-MM-dd HH:mm:ss"));
  EXPECT_EQ(
      parseTimestamp("1234-02-22 02:22:22"),
      evalToTimestampNtzWithFormat(
          "AD 1234-02-22 02:22:22", "G yyyy-MM-dd HH:mm:ss"));

  // The era may follow the year instead of preceding it.
  EXPECT_EQ(
      parseTimestamp("-1233-02-22 02:22:22"),
      evalToTimestampNtzWithFormat(
          "1234-02-22 02:22:22 BC", "yyyy-MM-dd HH:mm:ss G"));

  // 1 BC is year 0.
  EXPECT_EQ(
      parseTimestamp("0-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("BC 0001-01-01", "G yyyy-MM-dd"));

  // Same cases through the literal (constant) format path.
  EXPECT_EQ(
      parseTimestamp("-1233-02-22 02:22:22"),
      evalToTimestampNtzWithLiteralFormat(
          "bc 1234-02-22 02:22:22", "G yyyy-MM-dd HH:mm:ss"));
  EXPECT_EQ(
      parseTimestamp("1234-02-22 02:22:22"),
      evalToTimestampNtzWithLiteralFormat(
          "ad 1234-02-22 02:22:22", "G yyyy-MM-dd HH:mm:ss"));

  // A quoted 'G' is a literal character, not an era specifier.
  EXPECT_EQ(
      parseTimestamp("1234-02-22 00:00:00"),
      evalToTimestampNtzWithFormat("1234-02-22G", "yyyy-MM-dd'G'"));

  // Without G, year parsing is unchanged: a signed year is read directly,
  // with no era adjustment.
  EXPECT_EQ(
      parseTimestamp("-1234-02-22 00:00:00"),
      evalToTimestampNtzWithFormat("-1234-02-22", "yyyy-MM-dd"));
}

// A year of era must be positive, in either era.
TEST_F(ToTimestampNtzTest, eraYearMustBePositive) {
  const std::vector<std::pair<std::string, int32_t>> years = {
      {"0000", 0}, {"-0001", -1}};
  for (const std::string era : {"AD", "BC"}) {
    for (const auto& [yearText, year] : years) {
      const auto message =
          fmt::format("Year of era must be positive: {}", year);
      const auto beforeInput = fmt::format("{} {}-01-01", era, yearText);
      const auto afterInput = fmt::format("{}-01-01 {}", yearText, era);

      setAnsiEnabled(false);
      EXPECT_EQ(
          std::nullopt,
          evalToTimestampNtzWithFormat(beforeInput, "G yyyy-MM-dd"));
      EXPECT_EQ(
          std::nullopt,
          evalToTimestampNtzWithFormat(afterInput, "yyyy-MM-dd G"));

      setAnsiEnabled(true);
      VELOX_ASSERT_THROW(
          evalToTimestampNtzWithFormat(beforeInput, "G yyyy-MM-dd"), message);
      VELOX_ASSERT_THROW(
          evalToTimestampNtzWithFormat(afterInput, "yyyy-MM-dd G"), message);
    }
  }
}

// Y, w, e, E and C are rejected for SPARK_ISO, matching Spark's own
// rejection. x is also rejected, though Spark accepts it as a zone offset
// (see the SPARK_ISO comment in DateTimeFormatter.h). Invalid-pattern
// throws are unconditional, independent of ANSI mode.
TEST_F(ToTimestampNtzTest, rejectedPatternLetters) {
  const std::vector<std::pair<std::string, std::string>> patterns = {
      {"YYYY-MM-dd", "Specifier Y is not supported."},
      {"yyyy-MM-dd w", "Specifier w is not supported."},
      {"yyyy-MM-dd e", "Specifier e is not supported."},
      {"yyyy-MM-dd E", "Specifier E is not supported."},
      {"CC-MM-dd", "Specifier C is not supported."},
      {"yyyy-MM-ddx", "Specifier x is not supported."},
  };
  for (const auto& [pattern, message] : patterns) {
    setAnsiEnabled(false);
    VELOX_ASSERT_THROW(
        evalToTimestampNtzWithFormat("2020-01-01", pattern), message);

    setAnsiEnabled(true);
    VELOX_ASSERT_THROW(
        evalToTimestampNtzWithFormat("2020-01-01", pattern), message);
  }
}

// [, ], {, } and # are rejected for SPARK_ISO: Spark uses [...] for optional
// sections and reserves {, } and # for future use. Quoting keeps them literal.
TEST_F(ToTimestampNtzTest, rejectedSpecialChars) {
  const std::vector<std::pair<std::string, std::string>> patterns = {
      {"yyyy-MM-dd[", "Specifier [ is not supported."},
      {"yyyy-MM-dd]", "Specifier ] is not supported."},
      {"yyyy-MM-dd{", "Specifier { is not supported."},
      {"yyyy-MM-dd}", "Specifier } is not supported."},
      {"yyyy-MM-dd#", "Specifier # is not supported."},
      // An optional section: Spark supports this syntax, SPARK_ISO does not.
      {"yyyy-MM-dd[ HH:mm:ss]", "Specifier [ is not supported."},
  };
  for (const auto& [pattern, message] : patterns) {
    setAnsiEnabled(false);
    VELOX_ASSERT_THROW(
        evalToTimestampNtzWithFormat("2020-01-01", pattern), message);

    setAnsiEnabled(true);
    VELOX_ASSERT_THROW(
        evalToTimestampNtzWithFormat("2020-01-01", pattern), message);
  }

  EXPECT_EQ(
      parseTimestamp("2020-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("2020-01-01[]{}#", "yyyy-MM-dd'[]{}#'"));

  // Same rejection through the literal (constant) format path.
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithLiteralFormat("2020-01-01", "yyyy-MM-dd["),
      "Specifier [ is not supported.");

  // Same, quoted, through the literal path: ' is doubled to escape it in the
  // surrounding SQL string literal.
  EXPECT_EQ(
      parseTimestamp("2020-01-01 00:00:00"),
      evalToTimestampNtzWithLiteralFormat(
          "2020-01-01[]{}#", "yyyy-MM-dd''[]{}#''"));
}

// A trailing escaped quote pair ('') with no quote left to close the
// literal is unterminated; one more trailing quote closes it instead.
TEST_F(ToTimestampNtzTest, unterminatedQuotedLiteral) {
  for (bool ansiEnabled : {false, true}) {
    setAnsiEnabled(ansiEnabled);
    VELOX_ASSERT_THROW(
        evalToTimestampNtzWithFormat("2020-01-01", "yyyy-MM-dd'abc''"),
        "No closing single quote for literal");
  }
  EXPECT_EQ(
      parseTimestamp("2020-01-01 00:00:00"),
      evalToTimestampNtzWithFormat("2020-01-01abc'", "yyyy-MM-dd'abc'''"));

  // Same through the literal (constant) format path; each ' in the pattern
  // is doubled here to escape it in the surrounding SQL string literal.
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithLiteralFormat("2020-01-01", "yyyy-MM-dd''abc''''"),
      "No closing single quote for literal");
  EXPECT_EQ(
      parseTimestamp("2020-01-01 00:00:00"),
      evalToTimestampNtzWithLiteralFormat(
          "2020-01-01abc'", "yyyy-MM-dd''abc''''''"));
}

// Vectorized: same rejection as rejectedSpecialChars above.
TEST_F(ToTimestampNtzTest, rejectedSpecialCharVector) {
  auto input = makeFlatVector<std::string>({"2020-01-01", "2020-01-01"});
  auto format =
      makeFlatVector<std::string>({"yyyy-MM-dd", "yyyy-MM-dd[HH:mm:ss]"});
  auto data = makeRowVector({input, format});

  setAnsiEnabled(false);
  VELOX_ASSERT_THROW(
      evaluate("to_timestamp_ntz(c0, c1)", data),
      "Specifier [ is not supported.");
}

// S is capped at 9 pattern letters, matching Spark's own rejection of
// patterns with more than 9.
TEST_F(ToTimestampNtzTest, fractionalSecondTooManyDigits) {
  setAnsiEnabled(false);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.1234567890", "yyyy-MM-dd HH:mm:ss.SSSSSSSSSS"),
      "Specifier S supports at most 9 pattern letters, got: 10");

  setAnsiEnabled(true);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithFormat(
          "1970-01-01 00:00:00.1234567890123456789",
          "yyyy-MM-dd HH:mm:ss.SSSSSSSSSSSSSSSSSSS"),
      "Specifier S supports at most 9 pattern letters, got: 19");
}

// With a literal (constant) format, exercising initialize()'s
// constant-format path instead of the per-row path every other test here
// uses.
TEST_F(ToTimestampNtzTest, literalFormat) {
  EXPECT_EQ(
      parseTimestamp("1970-01-01 00:00:00"),
      evalToTimestampNtzWithLiteralFormat("1970-01-01", "yyyy-MM-dd"));

  setAnsiEnabled(false);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithLiteralFormat("2020-01-01", "YYYY-MM-dd"),
      "Specifier Y is not supported.");
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithLiteralFormat(
          "1970-01-01 00:00:00.1234567890", "yyyy-MM-dd HH:mm:ss.SSSSSSSSSS"),
      "Specifier S supports at most 9 pattern letters, got: 10");

  setAnsiEnabled(true);
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithLiteralFormat("2020-01-01", "YYYY-MM-dd"),
      "Specifier Y is not supported.");
  VELOX_ASSERT_THROW(
      evalToTimestampNtzWithLiteralFormat(
          "1970-01-01 00:00:00.1234567890", "yyyy-MM-dd HH:mm:ss.SSSSSSSSSS"),
      "Specifier S supports at most 9 pattern letters, got: 10");

  // Fractional-second precision (6-9 digits) and two-digit years also work
  // through the literal-format path, independent of the legacy formatter
  // flag.
  for (bool legacy : {false, true}) {
    if (legacy) {
      enableLegacyFormatter();
    }
    EXPECT_EQ(
        Timestamp(0, 123'456'000),
        evalToTimestampNtzWithLiteralFormat(
            "1970-01-01 00:00:00.123456", "yyyy-MM-dd HH:mm:ss.SSSSSS"));
    EXPECT_EQ(
        Timestamp(0, 123'456'000),
        evalToTimestampNtzWithLiteralFormat(
            "1970-01-01 00:00:00.123456789", "yyyy-MM-dd HH:mm:ss.SSSSSSSSS"));
    EXPECT_EQ(
        parseTimestamp("2070-01-01 00:00:00"),
        evalToTimestampNtzWithLiteralFormat("70-01-01", "yy-MM-dd"));
    EXPECT_EQ(
        parseTimestamp("2099-01-01 00:00:00"),
        evalToTimestampNtzWithLiteralFormat("99-01-01", "yy-MM-dd"));
  }
}

// Vectorized: missing year defaults to 1970 (rows 0-2); the resulting
// invalid date (Feb 29 in 1970, row 3) is null with ANSI off, throws with
// ANSI on.
TEST_F(ToTimestampNtzTest, missingYearVector) {
  auto input = makeFlatVector<std::string>({"12-25", "100", "04-09", "02-29"});
  auto format = makeFlatVector<std::string>({"MM-dd", "D", "MM-dd", "MM-dd"});
  auto data = makeRowVector({input, format});

  setAnsiEnabled(false);
  auto result = evaluate("to_timestamp_ntz(c0, c1)", data);
  velox::test::assertEqualVectors(
      makeNullableFlatVector<Timestamp>(
          {parseTimestamp("1970-12-25 00:00:00"),
           parseTimestamp("1970-04-10 00:00:00"),
           parseTimestamp("1970-04-09 00:00:00"),
           std::nullopt},
          TIMESTAMP_UTC()),
      result);

  setAnsiEnabled(true);
  VELOX_ASSERT_THROW(
      evaluate("to_timestamp_ntz(c0, c1)", data),
      "Value 29 for dayOfMonth must be in the range [1,28] for year 1970 "
      "and month 2.");
}

// Vectorized: a rejected letter throws, unconditionally (per
// rejectedPatternLetters above).
TEST_F(ToTimestampNtzTest, rejectedPatternLetterVector) {
  auto input = makeFlatVector<std::string>({"2020-01-01", "2020-01-01"});
  auto format = makeFlatVector<std::string>({"yyyy-MM-dd", "yyyy-MM-dd w"});
  auto data = makeRowVector({input, format});

  setAnsiEnabled(false);
  VELOX_ASSERT_THROW(
      evaluate("to_timestamp_ntz(c0, c1)", data),
      "Specifier w is not supported.");
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
