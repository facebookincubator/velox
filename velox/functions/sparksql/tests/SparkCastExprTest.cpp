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

#include <boost/multiprecision/cpp_dec_float.hpp>
#include <folly/ScopeGuard.h>
#include <cmath>
#include "velox/core/Expressions.h"
#include "velox/core/QueryConfig.h"
#include "velox/functions/prestosql/tests/CastBaseTest.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/registration/Register.h"
#include "velox/functions/sparksql/tests/TimestampParsingTestCases.h"
#include "velox/parse/TypeResolver.h"

using namespace facebook::velox;
using facebook::velox::functions::sparksql::SparkQueryConfig;

namespace facebook::velox::test {
namespace {

constexpr const char* kSparkAnsiCast = "spark_ansi_cast";
constexpr const char* kSparkLegacyCast = "spark_legacy_cast";

class SparkCastExprTest : public functions::test::CastBaseTest {
 protected:
  static void SetUpTestCase() {
    parse::registerTypeResolver();
    functions::sparksql::registerFunctions("");
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void setAnsiSupport(bool value) {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
          std::to_string(value)}});
  }

  VectorPtr evaluateCastModeSpecialForm(
      const std::string& castName,
      const TypePtr& toType,
      const VectorPtr& input) {
    auto inputField =
        std::make_shared<const core::FieldAccessTypedExpr>(input->type(), "c0");
    auto cast = std::make_shared<const core::CallTypedExpr>(
        toType, std::vector<core::TypedExprPtr>{inputField}, castName);
    return evaluate(cast, makeRowVector({input}));
  }

  void testBoolToTimestamp() {
    testCast(
        makeFlatVector<bool>({true, false}),
        makeFlatVector<Timestamp>({
            Timestamp(0, 1000),
            Timestamp(0, 0),
        }));
  }

  template <typename T>
  void testIntegralToTimestampCast() {
    testCast(
        makeNullableFlatVector<T>({
            0,
            1,
            std::numeric_limits<T>::max(),
            std::numeric_limits<T>::min(),
            std::nullopt,
        }),
        makeNullableFlatVector<Timestamp>(
            {Timestamp(0, 0),
             Timestamp(1, 0),
             Timestamp(std::numeric_limits<T>::max(), 0),
             Timestamp(std::numeric_limits<T>::min(), 0),
             std::nullopt}));
  }

  void testIntToTimestamp() {
    // Cast bigint as timestamp.
    testCast(
        makeNullableFlatVector<int64_t>({
            0,
            1727181032,
            -1727181032,
            9223372036855,
            -9223372036856,
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min(),
        }),
        makeNullableFlatVector<Timestamp>({
            Timestamp(0, 0),
            Timestamp(1727181032, 0),
            Timestamp(-1727181032, 0),
            Timestamp(9223372036854, 775'807'000),
            Timestamp(-9223372036855, 224'192'000),
            Timestamp(9223372036854, 775'807'000),
            Timestamp(-9223372036855, 224'192'000),
        }));

    // Cast tinyint/smallint/integer as timestamp.
    testIntegralToTimestampCast<int8_t>();
    testIntegralToTimestampCast<int16_t>();
    testIntegralToTimestampCast<int32_t>();
  }

  void testTinyIntToBinary() {
    testCast<int8_t, std::string>(
        TINYINT(),
        VARBINARY(),
        {18,
         -26,
         0,
         110,
         std::numeric_limits<int8_t>::max(),
         std::numeric_limits<int8_t>::min()},
        {std::string("\x12", 1),
         std::string("\xE6", 1),
         std::string("\0", 1),
         std::string("\x6E", 1),
         std::string("\x7F", 1),
         std::string("\x80", 1)});
  }

  void testSmallintToBinary() {
    testCast<int16_t, std::string>(
        SMALLINT(),
        VARBINARY(),
        {180,
         -199,
         0,
         12300,
         std::numeric_limits<int16_t>::max(),
         std::numeric_limits<int16_t>::min()},
        {std::string("\0\xB4", 2),
         std::string("\xFF\x39", 2),
         std::string("\0\0", 2),
         std::string("\x30\x0C", 2),
         std::string("\x7F\xFF", 2),
         std::string("\x80\00", 2)});
  }

  void testIntegerToBinary() {
    testCast<int32_t, std::string>(
        INTEGER(),
        VARBINARY(),
        {18,
         -26,
         0,
         180000,
         std::numeric_limits<int32_t>::max(),
         std::numeric_limits<int32_t>::min()},
        {std::string("\0\0\0\x12", 4),
         std::string("\xFF\xFF\xFF\xE6", 4),
         std::string("\0\0\0\0", 4),
         std::string("\0\x02\xBF\x20", 4),
         std::string("\x7F\xFF\xFF\xFF", 4),
         std::string("\x80\0\0\0", 4)});
  }

  void testBigIntToBinary() {
    testCast<int64_t, std::string>(
        BIGINT(),
        VARBINARY(),
        {123456,
         -256789,
         0,
         180000,
         std::numeric_limits<int64_t>::max(),
         std::numeric_limits<int64_t>::min()},
        {std::string("\0\0\0\0\0\x01\xE2\x40", 8),
         std::string("\xFF\xFF\xFF\xFF\xFF\xFC\x14\xEB", 8),
         std::string("\0\0\0\0\0\0\0\0", 8),
         std::string("\0\0\0\0\0\x02\xBF\x20", 8),
         std::string("\x7F\xFF\xFF\xFF\xFF\xFF\xFF\xFF", 8),
         std::string("\x80\x00\x00\x00\x00\x00\x00\x00", 8)});
  }

  void testFloatToTimestamp() {
    testCast(
        makeFlatVector<float>({
            0.0,
            1727181032.0,
            -1727181032.0,
            std::numeric_limits<float>::min(),
        }),
        makeNullableFlatVector<Timestamp>({
            Timestamp(0, 0),
            Timestamp(1727181056, 0),
            Timestamp(-1727181056, 0),
            Timestamp(0, 0),
        }));
  }

  void testDoubleToTimestamp() {
    testCast(
        makeFlatVector<double>({
            0.0,
            1727181032.0,
            -1727181032.0,
            std::numeric_limits<double>::min(),
        }),
        makeNullableFlatVector<Timestamp>({
            Timestamp(0, 0),
            Timestamp(1727181032, 0),
            Timestamp(-1727181032, 0),
            Timestamp(0, 0),
        }));
  }

  template <typename T>
  void testDecimalToIntegralCasts() {
    auto shortFlat = makeNullableFlatVector<int64_t>(
        {-300,
         -260,
         -230,
         -200,
         -100,
         0,
         5500,
         5749,
         5755,
         6900,
         7200,
         std::nullopt},
        DECIMAL(6, 2));
    testCast(
        shortFlat,
        makeNullableFlatVector<T>(
            {-3,
             -2 /*-2.6 truncated to -2*/,
             -2 /*-2.3 truncated to -2*/,
             -2,
             -1,
             0,
             55,
             57 /*57.49 truncated to 57*/,
             57 /*57.55 truncated to 57*/,
             69,
             72,
             std::nullopt}));
    auto longFlat = makeNullableFlatVector<int128_t>(
        {-30'000'000'000,
         -25'500'000'000,
         -24'500'000'000,
         -20'000'000'000,
         -10'000'000'000,
         0,
         550'000'000'000,
         554'900'000'000,
         559'900'000'000,
         690'000'000'000,
         720'000'000'000,
         std::nullopt},
        DECIMAL(20, 10));
    testCast(
        longFlat,
        makeNullableFlatVector<T>(
            {-3,
             -2 /*-2.55 truncated to -2*/,
             -2 /*-2.45 truncated to -2*/,
             -2,
             -1,
             0,
             55,
             55 /* 55.49 truncated to 55*/,
             55 /* 55.99 truncated to 55*/,
             69,
             72,
             std::nullopt}));
  }

  void testDecimalToIntegral() {
    testDecimalToIntegralCasts<int64_t>();
    testDecimalToIntegralCasts<int32_t>();
    testDecimalToIntegralCasts<int16_t>();
    testDecimalToIntegralCasts<int8_t>();
  }

  void testDecimalToString() {
    testCast(
        makeFlatVector<int64_t>(
            {100, 1230, 12345, 0, -100, -1230, -12345}, DECIMAL(10, 2)),
        makeFlatVector<std::string>(
            {"1.00", "12.30", "123.45", "0.00", "-1.00", "-12.30", "-123.45"}));

    testCast(
        makeFlatVector<int64_t>(
            {100000, 123000, 123450, 0, -100000, -123000, -123450},
            DECIMAL(10, 3)),
        makeFlatVector<std::string>(
            {"100.000",
             "123.000",
             "123.450",
             "0.000",
             "-100.000",
             "-123.000",
             "-123.450"}));

    testCast(
        makeFlatVector<int128_t>(
            {HugeInt::build(0, 10000000000),
             HugeInt::build(0, 12300000000),
             HugeInt::build(0, 12345000000),
             HugeInt::build(0, 0),
             HugeInt::build(0, 55),
             HugeInt::build(0, 1),
             -HugeInt::build(0, 3),
             -HugeInt::build(0, 10000000000),
             -HugeInt::build(0, 12300000000),
             -HugeInt::build(0, 12345000000)},
            DECIMAL(20, 10)),
        makeFlatVector<std::string>(
            {"1.0000000000",
             "1.2300000000",
             "1.2345000000",
             "0E-10",
             "5.5E-9",
             "1E-10",
             "-3E-10",
             "-1.0000000000",
             "-1.2300000000",
             "-1.2345000000"}));

    testCast(
        makeFlatVector<int64_t>({100, 200, 300}, DECIMAL(10, 0)),
        makeFlatVector<std::string>({"100", "200", "300"}));

    testCast(
        makeFlatVector<int64_t>(
            {0, 12, 55, 120, 1200, -3, -12, -120}, DECIMAL(10, 8)),
        makeFlatVector<std::string>(
            {"0E-8",
             "1.2E-7",
             "5.5E-7",
             "0.00000120",
             "0.00001200",
             "-3E-8",
             "-1.2E-7",
             "-0.00000120"}));

    testCast(
        makeNullableFlatVector<int64_t>(
            {100, std::nullopt, 1230, std::nullopt}, DECIMAL(10, 2)),
        makeNullableFlatVector<std::string>(
            {"1.00", std::nullopt, "12.30", std::nullopt}));

    // Keep one non-scientific long-decimal baseline for larger magnitudes.
    testCast(
        makeNullableFlatVector<int128_t>(
            {DecimalUtil::kLongDecimalMin,
             0,
             DecimalUtil::kLongDecimalMax,
             HugeInt::build(0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFFFFFFFFFFull),
             HugeInt::build(0xffff, 0xffffffffffffffff),
             std::nullopt},
            DECIMAL(38, 5)),
        makeNullableFlatVector<std::string>(
            {"-999999999999999999999999999999999.99999",
             "0.00000",
             "999999999999999999999999999999999.99999",
             "-0.00001",
             "12089258196146291747.06175",
             std::nullopt}));
  }

  template <typename T>
  void testTimestampToIntegralCast() {
    testCast(
        makeFlatVector<Timestamp>({
            Timestamp(0, 0),
            Timestamp(1, 0),
            Timestamp(std::numeric_limits<T>::max(), 0),
            Timestamp(std::numeric_limits<T>::min(), 0),
        }),
        makeFlatVector<T>({
            0,
            1,
            std::numeric_limits<T>::max(),
            std::numeric_limits<T>::min(),
        }));
  }

  // Overflow cases for casting timestamp to tinyint/smallint/integer. Under
  // ANSI OFF (or try_cast), values that do not fit the target type return NULL.
  template <typename T>
  void testTimestampToIntegralCastOverflow(
      std::vector<std::optional<T>> expected) {
    testCast(
        makeFlatVector<Timestamp>({
            Timestamp(1740470426, 0),
            Timestamp(2147483647, 0),
            Timestamp(9223372036854, 775'807'000),
            Timestamp(-9223372036855, 224'192'000),
        }),
        makeNullableFlatVector<T>(expected));
  }

  void testTimestampToInt() {
    // Cast timestamp as bigint.
    testCast(
        makeFlatVector<Timestamp>({
            Timestamp(0, 0),
            Timestamp(1, 0),
            Timestamp(10, 0),
            Timestamp(-1, 0),
            Timestamp(-10, 0),
            Timestamp(-1, 500000),
            Timestamp(-2, 999999),
            Timestamp(-10, 999999),
            Timestamp(1, 999999),
            Timestamp(-1, 1),
            Timestamp(1234567, 500000),
            Timestamp(-9876543, 1234),
            Timestamp(1727181032, 0),
            Timestamp(-1727181032, 0),
            Timestamp(9223372036854, 775'807'000),
            Timestamp(-9223372036855, 224'192'000),
        }),
        makeNullableFlatVector<int64_t>({
            0,
            1,
            10,
            -1,
            -10,
            -1,
            -2,
            -10,
            1,
            -1,
            1234567,
            -9876543,
            1727181032,
            -1727181032,
            9223372036854,
            -9223372036855,
        }));

    // Cast timestamp as tinyint/smallint/integer.
    testTimestampToIntegralCast<int8_t>();
    testTimestampToIntegralCast<int16_t>();
    testTimestampToIntegralCast<int32_t>();
  }

  void testTimestampToString() {
    testCast<Timestamp, std::string>(
        "string",
        {
            Timestamp(-946684800, 0),
            Timestamp(-7266, 0),
            Timestamp(0, 0),
            Timestamp(946684800, 0),
            Timestamp(9466848000, 0),
            Timestamp(94668480000, 0),
            Timestamp(946729316, 0),
            Timestamp(946729316, 123),
            Timestamp(946729316, 100000000),
            Timestamp(946729316, 129900000),
            Timestamp(946729316, 123456789),
            Timestamp(7266, 0),
            Timestamp(-50049331200, 0),
            Timestamp(253405036800, 0),
            Timestamp(-62480037600, 0),
            std::nullopt,
        },
        {
            "1940-01-02 00:00:00",
            "1969-12-31 21:58:54",
            "1970-01-01 00:00:00",
            "2000-01-01 00:00:00",
            "2269-12-29 00:00:00",
            "4969-12-04 00:00:00",
            "2000-01-01 12:21:56",
            "2000-01-01 12:21:56",
            "2000-01-01 12:21:56.1",
            "2000-01-01 12:21:56.1299",
            "2000-01-01 12:21:56.123456",
            "1970-01-01 02:01:06",
            "0384-01-01 08:00:00",
            "+10000-02-01 16:00:00",
            "-0010-02-01 10:00:00",
            std::nullopt,
        });

    std::vector<std::optional<Timestamp>> input = {
        Timestamp(-946684800, 0),
        Timestamp(-7266, 0),
        Timestamp(0, 0),
        Timestamp(61, 10),
        Timestamp(3600, 0),
        Timestamp(946684800, 0),

        Timestamp(946729316, 0),
        Timestamp(946729316, 123),
        Timestamp(946729316, 100000000),
        Timestamp(946729316, 129900000),
        Timestamp(946729316, 123456789),
        Timestamp(7266, 0),
        std::nullopt,
    };

    setTimezone("America/Los_Angeles");
    testCast<Timestamp, std::string>(
        "string",
        input,
        {
            "1940-01-01 16:00:00",
            "1969-12-31 13:58:54",
            "1969-12-31 16:00:00",
            "1969-12-31 16:01:01",
            "1969-12-31 17:00:00",
            "1999-12-31 16:00:00",
            "2000-01-01 04:21:56",
            "2000-01-01 04:21:56",
            "2000-01-01 04:21:56.1",
            "2000-01-01 04:21:56.1299",
            "2000-01-01 04:21:56.123456",
            "1969-12-31 18:01:06",
            std::nullopt,
        });
    setTimezone("Asia/Shanghai");
    testCast<Timestamp, std::string>(
        "string",
        input,
        {
            "1940-01-02 08:00:00",
            "1970-01-01 05:58:54",
            "1970-01-01 08:00:00",
            "1970-01-01 08:01:01",
            "1970-01-01 09:00:00",
            "2000-01-01 08:00:00",
            "2000-01-01 20:21:56",
            "2000-01-01 20:21:56",
            "2000-01-01 20:21:56.1",
            "2000-01-01 20:21:56.1299",
            "2000-01-01 20:21:56.123456",
            "1970-01-01 10:01:06",
            std::nullopt,
        });
  }

  void testTimestampUtcToString() {
    // Basic formatting: output reflects the stored UTC time directly.
    testCast(
        makeNullableFlatVector<Timestamp>(
            {Timestamp(0, 0),
             Timestamp(946'684'800, 0),
             Timestamp(946'729'316, 0),
             Timestamp(1'426'680'197, 0),
             Timestamp(1'426'680'197, 123'000'000),
             Timestamp(1'426'680'197, 123'456'000)},
            TIMESTAMP_UTC()),
        makeNullableFlatVector<std::string>(
            {"1970-01-01 00:00:00",
             "2000-01-01 00:00:00",
             "2000-01-01 12:21:56",
             "2015-03-18 12:03:17",
             "2015-03-18 12:03:17.123",
             "2015-03-18 12:03:17.123456"},
            VARCHAR()));

    // Session timezone does not affect TIMESTAMP_UTC output.
    setTimezone("Asia/Shanghai");
    testCast(
        makeNullableFlatVector<Timestamp>(
            {Timestamp(0, 0), Timestamp(946'729'316, 0)}, TIMESTAMP_UTC()),
        makeNullableFlatVector<std::string>(
            {"1970-01-01 00:00:00", "2000-01-01 12:21:56"}, VARCHAR()));
  }

  void testDateToTimestampUtc() {
    // Day 0 = 1970-01-01.
    testCast(
        makeFlatVector<int32_t>({0}, DATE()),
        makeFlatVector<Timestamp>({Timestamp(0, 0)}, TIMESTAMP_UTC()));
    // Day 18262 = 2020-01-01.
    testCast(
        makeFlatVector<int32_t>({18262}, DATE()),
        makeFlatVector<Timestamp>({Timestamp(1577836800, 0)}, TIMESTAMP_UTC()));

    // Timezone must not affect the result.
    setTimezone("America/Los_Angeles");
    testCast(
        makeFlatVector<int32_t>({18262}, DATE()),
        makeFlatVector<Timestamp>({Timestamp(1577836800, 0)}, TIMESTAMP_UTC()));
  }

  void testTimestampUtcToDate() {
    // 2020-01-01 → day 18262.
    testCast(
        makeFlatVector<Timestamp>({Timestamp(1577836800, 0)}, TIMESTAMP_UTC()),
        makeFlatVector<int32_t>({18262}, DATE()));
    // Epoch → 1970-01-01 (day 0).
    testCast(
        makeFlatVector<Timestamp>({Timestamp(0, 0)}, TIMESTAMP_UTC()),
        makeFlatVector<int32_t>({0}, DATE()));

    // Kolkata (UTC+5:30) would shift -19800s to day 0; UTC gives day -1.
    setTimezone("Asia/Kolkata");
    testCast(
        makeFlatVector<Timestamp>({Timestamp(-19800, 0)}, TIMESTAMP_UTC()),
        makeFlatVector<int32_t>({-1}, DATE()));
    testCast(
        makeFlatVector<Timestamp>({Timestamp(1577836800, 0)}, TIMESTAMP_UTC()),
        makeFlatVector<int32_t>({18262}, DATE()));
  }

  // See CastExpr.cpp's overflow check for the derivation of this bound.
  static constexpr int64_t kMaxTimestampUtcDays = 106'751'991;

  void testDateToTimestampUtcOverflow() {
    testCast(
        makeFlatVector<int32_t>({kMaxTimestampUtcDays}, DATE()),
        makeFlatVector<Timestamp>(
            {Timestamp(kMaxTimestampUtcDays * 86'400, 0)}, TIMESTAMP_UTC()));
    testCast(
        makeFlatVector<int32_t>({-kMaxTimestampUtcDays}, DATE()),
        makeFlatVector<Timestamp>(
            {Timestamp(-kMaxTimestampUtcDays * 86'400, 0)}, TIMESTAMP_UTC()));

    testThrow<int32_t>(
        DATE(),
        TIMESTAMP_UTC(),
        {kMaxTimestampUtcDays + 1},
        "is out of range for TIMESTAMP_UTC");
    testThrow<int32_t>(
        DATE(),
        TIMESTAMP_UTC(),
        {-kMaxTimestampUtcDays - 1},
        "is out of range for TIMESTAMP_UTC");

    testCast(
        makeFlatVector<int32_t>({kMaxTimestampUtcDays + 1}, DATE()),
        makeNullableFlatVector<Timestamp>({std::nullopt}, TIMESTAMP_UTC()),
        /*isTryCast=*/true);
    testCast(
        makeFlatVector<int32_t>({-kMaxTimestampUtcDays - 1}, DATE()),
        makeNullableFlatVector<Timestamp>({std::nullopt}, TIMESTAMP_UTC()),
        /*isTryCast=*/true);
  }

  void testTimestampUtcToDateOverflow() {
    testCast(
        makeFlatVector<Timestamp>(
            {Timestamp(kMaxTimestampUtcDays * 86'400, 0)}, TIMESTAMP_UTC()),
        makeFlatVector<int32_t>({kMaxTimestampUtcDays}, DATE()));
    testCast(
        makeFlatVector<Timestamp>(
            {Timestamp(-kMaxTimestampUtcDays * 86'400, 0)}, TIMESTAMP_UTC()),
        makeFlatVector<int32_t>({-kMaxTimestampUtcDays}, DATE()));

    testThrow<Timestamp>(
        TIMESTAMP_UTC(),
        DATE(),
        {Timestamp((kMaxTimestampUtcDays + 1) * 86'400, 0)},
        "is out of range for TIMESTAMP_UTC");
    testThrow<Timestamp>(
        TIMESTAMP_UTC(),
        DATE(),
        {Timestamp((-kMaxTimestampUtcDays - 1) * 86'400, 0)},
        "is out of range for TIMESTAMP_UTC");

    testCast(
        makeFlatVector<Timestamp>(
            {Timestamp((kMaxTimestampUtcDays + 1) * 86'400, 0)},
            TIMESTAMP_UTC()),
        makeNullableFlatVector<int32_t>({std::nullopt}, DATE()),
        /*isTryCast=*/true);
    testCast(
        makeFlatVector<Timestamp>(
            {Timestamp((-kMaxTimestampUtcDays - 1) * 86'400, 0)},
            TIMESTAMP_UTC()),
        makeNullableFlatVector<int32_t>({std::nullopt}, DATE()),
        /*isTryCast=*/true);
  }

  void testInvalidDate() {
    testInvalidCast<int8_t>(
        "date", {12}, "Cast from TINYINT to DATE is not supported", TINYINT());
    testInvalidCast<int16_t>(
        "date",
        {1234},
        "Cast from SMALLINT to DATE is not supported",
        SMALLINT());
    testInvalidCast<int32_t>(
        "date",
        {1234},
        "Cast from INTEGER to DATE is not supported",
        INTEGER());
    testInvalidCast<int64_t>(
        "date", {1234}, "Cast from BIGINT to DATE is not supported", BIGINT());

    testInvalidCast<float>(
        "date", {12.99}, "Cast from REAL to DATE is not supported", REAL());
    testInvalidCast<double>(
        "date", {12.99}, "Cast from DOUBLE to DATE is not supported", DOUBLE());
  }

  void testStringToBoolean() {
    // Valid strings for true (case-insensitive): t, true, y, yes, 1.
    testCast<std::string, bool>(
        "boolean",
        {"t", "T", "true", "TRUE", "TrUe", "y", "Y", "yes", "YES", "YeS", "1"},
        {true, true, true, true, true, true, true, true, true, true, true});

    // Valid strings for false (case-insensitive): f, false, n, no, 0.
    testCast<std::string, bool>(
        "boolean",
        {"f", "F", "false", "FALSE", "FaLsE", "n", "N", "no", "NO", "nO", "0"},
        {false,
         false,
         false,
         false,
         false,
         false,
         false,
         false,
         false,
         false,
         false});

    // Whitespace should be trimmed.
    testCast<std::string, bool>(
        "boolean",
        {" true", "false ", " 1 ", "  yes  ", "  no  "},
        {true, false, true, true, false});

    // NULL values should remain NULL.
    testCast<std::string, bool>(
        "boolean",
        {"true", std::nullopt, "false", std::nullopt},
        {true, std::nullopt, false, std::nullopt});
  }

  void testStringToTimestamp() {
    std::vector<std::optional<std::string>> input{
        "1970-01-01",
        "1970-01-01 00:00:00-02:00",
        "1970-01-01 00:00:00 +02:00",
        "2000-01-01",
        "1970-01-01 00:00:00",
        "2000-01-01 12:21:56",
        std::nullopt,
        "2015-03-18T12:03:17",
        "2015-03-18T12:03:17Z",
        "2015-03-18 12:03:17",
        "2015-03-18T12:03:17",
        "2015-03-18 12:03:17.123",
        "2015-03-18T12:03:17.123",
        "2015-03-18T12:03:17.456",
        "2015-03-18 12:03:17.456",
    };
    std::vector<std::optional<Timestamp>> expected{
        Timestamp(0, 0),
        Timestamp(7200, 0),
        Timestamp(-7200, 0),
        Timestamp(946684800, 0),
        Timestamp(0, 0),
        Timestamp(946729316, 0),
        std::nullopt,
        Timestamp(1426680197, 0),
        Timestamp(1426680197, 0),
        Timestamp(1426680197, 0),
        Timestamp(1426680197, 0),
        Timestamp(1426680197, 123000000),
        Timestamp(1426680197, 123000000),
        Timestamp(1426680197, 456000000),
        Timestamp(1426680197, 456000000),
    };
    testCast<std::string, Timestamp>("timestamp", input, expected);

    setTimezone("Asia/Shanghai");
    testCast<std::string, Timestamp>(
        "timestamp",
        {"1970-01-01 00:00:00",
         "1970-01-01 08:00:00",
         "1970-01-01 08:00:59",
         "1970"},
        {Timestamp(-8 * 3600, 0),
         Timestamp(0, 0),
         Timestamp(59, 0),
         Timestamp(-8 * 3600, 0)});
  }

  void testStringToTimestampUtc() {
    // Basic cases: stored as-is, not subject to session timezone adjustment.
    testCast(
        makeNullableFlatVector<std::string>(
            {"1970-01-01",
             "1970-01-01 00:00:00",
             "2000-01-01",
             "2000-01-01 12:21:56",
             "2015-03-18T12:03:17",
             "2015-03-18 12:03:17.123"},
            VARCHAR()),
        makeNullableFlatVector<Timestamp>(
            {Timestamp(0, 0),
             Timestamp(0, 0),
             Timestamp(946'684'800, 0),
             Timestamp(946'729'316, 0),
             Timestamp(1'426'680'197, 0),
             Timestamp(1'426'680'197, 123'000'000)},
            TIMESTAMP_UTC()));

    // Timezone suffix is accepted but ignored.
    testCast(
        makeNullableFlatVector<std::string>(
            {"1970-01-01 00:00:00-02:00",
             "1970-01-01 00:00:00 +02:00",
             "2015-03-18T12:03:17Z",
             "2015-03-18 12:03:17 America/Los_Angeles"},
            VARCHAR()),
        makeNullableFlatVector<Timestamp>(
            {Timestamp(0, 0),
             Timestamp(0, 0),
             Timestamp(1'426'680'197, 0),
             Timestamp(1'426'680'197, 0)},
            TIMESTAMP_UTC()));

    // Session timezone does not affect TIMESTAMP_UTC.
    setTimezone("Asia/Shanghai");
    testCast(
        makeNullableFlatVector<std::string>(
            {"1970-01-01 00:00:00", "1970-01-01 08:00:00"}, VARCHAR()),
        makeNullableFlatVector<Timestamp>(
            {Timestamp(0, 0), Timestamp(28'800, 0)}, TIMESTAMP_UTC()));

    // Leading and trailing whitespace is stripped before parsing.
    testCast(
        makeNullableFlatVector<std::string>(
            {"\n\f\r\t\n\x1f 2000-01-01 12:21:56\v\x1c\x1d\x1e"}, VARCHAR()),
        makeNullableFlatVector<Timestamp>(
            {Timestamp(946'729'316, 0)}, TIMESTAMP_UTC()));

    // Outer whitespace trimming: trailing/leading spaces, tabs, and newlines
    // around a date-only string are trimmed by CastExpr before the parser
    // sees the input. These must remain valid through the full cast path.
    testCast(
        makeFlatVector<std::string>(
            {"2015-03-18 ", "\t2015-03-18\n", "2015-03-18\t", "2015-03-18\n"},
            VARCHAR()),
        makeFlatVector<Timestamp>(
            {Timestamp(1'426'636'800, 0),
             Timestamp(1'426'636'800, 0),
             Timestamp(1'426'636'800, 0),
             Timestamp(1'426'636'800, 0)},
            TIMESTAMP_UTC()));
  }

  void testStringToDate() {
    testCast<std::string, int32_t>(
        "date",
        {"1970-01-01",
         "2020-01-01",
         "2135-11-09",
         "1969-12-27",
         "1812-04-15",
         "1920-01-02",
         "12345-12-18",
         "1970-1-2",
         "1970-01-2",
         "1970-1-02",
         "+1970-01-02",
         " 1970-01-01",
         std::nullopt},
        {0,
         18262,
         60577,
         -5,
         -57604,
         -18262,
         3789742,
         1,
         1,
         1,
         1,
         0,
         std::nullopt},
        VARCHAR(),
        DATE());
    testCast<std::string, int32_t>(
        "date",
        {"12345",
         "2015",
         "2015-03",
         "2015-03-18T",
         "2015-03-18T123123",
         "2015-03-18 123142",
         "2015-03-18 (BC)"},
        {3789391, 16436, 16495, 16512, 16512, 16512, 16512},
        VARCHAR(),
        DATE());
  }

  void testFromString() {
    // String with leading and trailing whitespaces.
    testCast<std::string, int8_t>(
        "tinyint", {"\n\f\r\t\n\u001F 123\u000B\u001C\u001D\u001E"}, {123});
    testCast<std::string, int32_t>(
        "integer", {"\n\f\r\t\n\u001F 123\u000B\u001C\u001D\u001E"}, {123});
    testCast<std::string, int64_t>(
        "bigint", {"\n\f\r\t\n\u001F 123\u000B\u001C\u001D\u001E"}, {123});
    testCast<std::string, int32_t>(
        "date",
        {"\n\f\r\t\n\u001F 2015-03-18T\u000B\u001C\u001D\u001E"},
        {16512},
        VARCHAR(),
        DATE());
    testCast<std::string, float>(
        "real", {"\n\f\r\t\n\u001F 123.0\u000B\u001C\u001D\u001E"}, {123.0});
    testCast<std::string, double>(
        "double", {"\n\f\r\t\n\u001F 123.0\u000B\u001C\u001D\u001E"}, {123.0});
    testCast<std::string, Timestamp>(
        "timestamp",
        {"\n\f\r\t\n\u001F 2000-01-01 12:21:56\u000B\u001C\u001D\u001E"},
        {Timestamp(946729316, 0)});
    testCast(
        makeFlatVector<StringView>(
            {" 9999999999.99",
             "9999999999.99 ",
             "\n\f\r\t\n\u001F 9999999999.99\u000B\u001C\u001D\u001E",
             " -3E+2",
             "-3E+2 ",
             "\u000B\u001C\u001D-3E+2\u001E\n\f\r\t\n\u001F "}),
        makeFlatVector<int64_t>(
            {999'999'999'999,
             999'999'999'999,
             999'999'999'999,
             -30000,
             -30000,
             -30000},
            DECIMAL(12, 2)));
  }

  void testPrimitiveValidCornerCases() {
    // To integer.
    {
      // Valid strings.
      testCast<std::string, int8_t>("tinyint", {"+1"}, {1});
      testCast<std::string, int8_t>("tinyint", {"-1"}, {-1});

      testCast<double, int8_t>("tinyint", {127.1}, {127});

      testCast<double, int64_t>("bigint", {12345.12}, {12345});
      testCast<double, int64_t>("bigint", {12345.67}, {12345});
    }

    // To floating-point.
    {
      testCast<std::string, float>("real", {"1."}, {1.0});
      testCast<std::string, float>("real", {"1"}, {1});
      testCast<std::string, float>("real", {"infinity"}, {kInf});
      testCast<std::string, float>("real", {"-infinity"}, {-kInf});
      testCast<std::string, float>("real", {"nan"}, {kNan});
      testCast<std::string, float>("real", {"InfiNiTy"}, {kInf});
      testCast<std::string, float>("real", {"-InfiNiTy"}, {-kInf});
      testCast<std::string, float>("real", {"nAn"}, {kNan});
    }

    // To boolean.
    {
      testCast<int8_t, bool>("boolean", {1}, {true});
      testCast<int8_t, bool>("boolean", {0}, {false});
      testCast<int8_t, bool>("boolean", {12}, {true});
      testCast<int8_t, bool>("boolean", {-1}, {true});

      testCast<std::string, bool>("boolean", {"1"}, {true});
      testCast<std::string, bool>("boolean", {"t"}, {true});
      testCast<std::string, bool>("boolean", {"y"}, {true});
      testCast<std::string, bool>("boolean", {"yes"}, {true});
      testCast<std::string, bool>("boolean", {"true"}, {true});

      testCast<std::string, bool>("boolean", {"0"}, {false});
      testCast<std::string, bool>("boolean", {"f"}, {false});
      testCast<std::string, bool>("boolean", {"n"}, {false});
      testCast<std::string, bool>("boolean", {"no"}, {false});
      testCast<std::string, bool>("boolean", {"false"}, {false});

      testCast<std::string, bool>(
          "boolean",
          {"t",
           "T",
           "true",
           "TRUE",
           "TrUe",
           "y",
           "Y",
           "yes",
           "YES",
           "YeS",
           "1"},
          {true, true, true, true, true, true, true, true, true, true, true});

      testCast<std::string, bool>(
          "boolean",
          {"f",
           "F",
           "false",
           "FALSE",
           "FaLsE",
           "n",
           "N",
           "no",
           "NO",
           "nO",
           "0"},
          {false,
           false,
           false,
           false,
           false,
           false,
           false,
           false,
           false,
           false,
           false});

      testCast<std::string, bool>(
          "boolean",
          {" true", "false ", " 1 ", "  yes  ", "  no  "},
          {true, false, true, true, false});

      testCast<std::string, bool>(
          "boolean",
          {"true", std::nullopt, "false", std::nullopt},
          {true, std::nullopt, false, std::nullopt});
    }

    // To string.
    {
      testCast<float, std::string>("varchar", {kInf}, {"Infinity"});
      testCast<float, std::string>("varchar", {kNan}, {"NaN"});
    }
  }

  void testTruncate() {
    testCast<Timestamp, int32_t>("integer", {Timestamp(17, 500'000'000)}, {17});

    testCast<Timestamp, int32_t>("integer", {Timestamp(17, 1'000)}, {17});

    testCast<Timestamp, int32_t>("integer", {Timestamp(17, 999'999'000)}, {17});

    testCast<Timestamp, int32_t>("integer", {Timestamp(17, 600'000'000)}, {17});

    testCast<Timestamp, int32_t>("integer", {Timestamp(17, 400'000'000)}, {17});

    testCast<Timestamp, int32_t>("integer", {Timestamp(17, 555'000'000)}, {17});

    testCast<Timestamp, int32_t>("integer", {Timestamp(12 * 3600, 0)}, {43200});
    testCast<Timestamp, int32_t>(
        "integer", {Timestamp(12 * 3600, 120'000'000)}, {43200});

    testCast<Timestamp, int32_t>(
        "integer", {Timestamp(12 * 3600, 345'600'000)}, {43200});

    testCast<Timestamp, int32_t>(
        "integer", {Timestamp(1 * 3600 + 2 * 60 + 3, 555'550'000)}, {3723});

    testCast<Timestamp, int64_t>(
        "bigint", {Timestamp(1 * 3600 + 2 * 60 + 3, 555'550'000)}, {3723L});

    testCast<Timestamp, int32_t>(
        "integer", {Timestamp(23 * 3600 + 59 * 60 + 59, 999'900'000)}, {86399});

    testCast<Timestamp, int64_t>(
        "bigint", {Timestamp(23 * 3600 + 59 * 60 + 59, 999'900'000)}, {86399L});
  }

  void testTryCasts() {
    testTryCast<std::string, int8_t>(
        "tinyint",
        {"-",
         "-0",
         " @w 123",
         "123 ",
         "  122",
         "",
         "-12-3",
         "1234",
         "-129",
         "1.1.1",
         "1..",
         "1.abc",
         "..",
         "-..",
         "125.5",
         "127",
         "-128",
         "1.2"},
        {std::nullopt,
         0,
         std::nullopt,
         123,
         122,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         127,
         -128,
         std::nullopt});

    testTryCast<double, int32_t>(
        "integer",
        {1e12, 2.5, 3.6, 100.44, -100.101},
        {std::nullopt, 2, 3, 100, -100});
    testTryCast<int64_t, int8_t>("tinyint", {456}, {std::nullopt});
    testTryCast<int64_t, int16_t>("smallint", {1234567}, {std::nullopt});
    testTryCast<int64_t, int32_t>("integer", {2147483649}, {std::nullopt});

    testTryCast<std::string, int16_t>("smallint", {"52769"}, {std::nullopt});
    testTryCast<std::string, int32_t>(
        "integer", {"17515055537"}, {std::nullopt});
    testTryCast<std::string, int32_t>(
        "integer", {"-17515055537"}, {std::nullopt});
    testTryCast<std::string, int64_t>(
        "bigint", {"9663372036854775809"}, {std::nullopt});
    testTryCast<int64_t, int8_t>(
        "tinyint", {456}, {std::nullopt}, DECIMAL(6, 0));
  }

  void testOverflow() {
    testCast<int16_t, int8_t>("tinyint", {456}, {-56});
    testCast<int32_t, int8_t>("tinyint", {266}, {10});
    testCast<int64_t, int8_t>("tinyint", {1234}, {-46});
    testCast<int64_t, int16_t>("smallint", {1234567}, {-10617});
    testCast<double, int8_t>("tinyint", {127.8}, {127});
    testCast<double, int8_t>("tinyint", {129.9}, {-127});
    testCast<double, int16_t>("smallint", {1234567.89}, {-10617});
    testCast<double, int64_t>(
        "bigint", {std::numeric_limits<double>::max()}, {9223372036854775807});
    testCast<double, int64_t>(
        "bigint", {std::numeric_limits<double>::quiet_NaN()}, {0});
    auto shortFlat = makeNullableFlatVector<int64_t>(
        {-3000,
         -2600,
         -2300,
         -2000,
         -1000,
         0,
         55000,
         57490,
         5755,
         6900,
         7200,
         std::nullopt},
        DECIMAL(5, 1));
    testCast(
        shortFlat,
        makeNullableFlatVector<int8_t>(
            {-44, -4, 26, 56, -100, 0, 124, 117, 63, -78, -48, std::nullopt}),
        false);
    testCast(
        makeNullableFlatVector<int64_t>({214748364890}, DECIMAL(12, 2)),
        makeNullableFlatVector<int8_t>({0}),
        false);
    testCast(
        makeNullableFlatVector<int64_t>({214748364890}, DECIMAL(12, 2)),
        makeNullableFlatVector<int32_t>({-2147483648}),
        false);
    testCast(
        makeNullableFlatVector<int64_t>({214748364890}, DECIMAL(12, 2)),
        makeNullableFlatVector<int64_t>({2147483648}),
        false);
  }

  void testRecursiveTryCast() {
    // Test array elements.
    testCast(
        makeArrayVector<StringView>({
            {"1", "2", "3"},
            {"4", "a", "6"},
            {"b", "c", "d"},
        }),
        makeNullableArrayVector<int64_t>({
            {1, 2, 3},
            {4, std::nullopt, 6},
            {std::nullopt, std::nullopt, std::nullopt},
        }),
        true);

    // Test map values (Spark doesn't allow casting if the map keys can become
    // null).
    testCast(
        makeMapVectorFromJson<int64_t, std::string>({
            R"( {1:"1", 2:"2", 3:"3"} )",
            R"( {1:"4", 2:"a", 3:"6"} )",
            R"( {1:"b", 2:"c", 3:"d"} )",
        }),
        makeMapVectorFromJson<int64_t, int64_t>({
            "{1:1, 2:2, 3:3}",
            "{1:4, 2:null, 3:6}",
            "{1:null, 2:null, 3:null}",
        }),
        true);

    // Test row fields.
    testCast(
        makeRowVector(
            {makeFlatVector<StringView>({"1", "4", "b"}),
             makeFlatVector<StringView>({"2", "a", "c"}),
             makeFlatVector<StringView>({"3", "6", "d"})}),
        makeRowVector(
            {makeNullableFlatVector<int64_t>({1, 4, std::nullopt}),
             makeNullableFlatVector<int64_t>({2, std::nullopt, std::nullopt}),
             makeNullableFlatVector<int64_t>({3, 6, std::nullopt})}),
        true);

    // Test nested arrays.
    testCast(
        makeNestedArrayVectorFromJson<std::string>({
            R"( [["1", "2", "3"], ["4", "a", "6"]] )",
            R"( [["b", "c", "d"], ["x", "7", "z"]] )",
        }),
        makeNestedArrayVectorFromJson<int64_t>({
            "[[1, 2, 3], [4, null, 6]]",
            "[[null, null, null], [null, 7, null]]",
        }),
        true);
  }

  // Regular (valid) varchar-to-decimal cast cases. These produce identical
  // results regardless of ANSI mode, so they are shared between the ANSI ON
  // and ANSI OFF tests.
  void testVarcharToDecimal() {
    testCast(
        makeFlatVector<StringView>(
            {"9999999999.99",
             "15",
             "1.5",
             "-1.5",
             "1.556",
             "1.554",
             ("1.556" + std::string(32, '1')).data(),
             ("1.556" + std::string(32, '9')).data(),
             "0000.123",
             ".12300000000",
             "+09",
             "9.",
             ".9",
             "3E2",
             "-3E+2",
             "3E+2",
             "3E+00002",
             "3E-2",
             "3e+2",
             "3e-2",
             "3.5E-2",
             "3.4E-2",
             "3.5E+2",
             "3.4E+2",
             "31.423e+2",
             "31.423e-2",
             "31.523e-2",
             "-3E-00000"}),
        makeFlatVector<int64_t>(
            {999'999'999'999,
             1500,
             150,
             -150,
             156,
             155,
             156,
             156,
             12,
             12,
             900,
             900,
             90,
             30000,
             -30000,
             30000,
             30000,
             3,
             30000,
             3,
             4,
             3,
             35000,
             34000,
             314230,
             31,
             32,
             -300},
            DECIMAL(12, 2)));

    // Truncates the fractional digits with exponent.
    testCast(
        makeFlatVector<StringView>(
            {"112345612.23e-6",
             "112345662.23e-6",
             "1.23e-6",
             "1.23e-3",
             "1.26e-3",
             "1.23456781e3",
             "1.23456789e3",
             "1.23456789123451789123456789e9",
             "1.23456789123456789123456789e9"}),
        makeFlatVector<int128_t>(
            {1123456,
             1123457,
             0,
             12,
             13,
             12345678,
             12345679,
             12345678912345,
             12345678912346},
            DECIMAL(20, 4)));

    const auto minDecimalStr = '-' + std::string(36, '9') + '.' + "99";
    const auto maxDecimalStr = std::string(36, '9') + '.' + "99";
    testCast(
        makeFlatVector<StringView>(
            {StringView(minDecimalStr),
             StringView(maxDecimalStr),
             "123456789012345678901234.567"}),
        makeFlatVector<int128_t>(
            {
                DecimalUtil::kLongDecimalMin,
                DecimalUtil::kLongDecimalMax,
                HugeInt::build(
                    669260,
                    10962463713375599297U), // 12345678901234567890123457
            },
            DECIMAL(38, 2)));

    const std::string fractionLarge = "1.9" + std::string(67, '9');
    const std::string fractionLargeExp = "1.9" + std::string(67, '9') + "e2";
    const std::string fractionLargeNegExp =
        "1000.9" + std::string(67, '9') + "e-2";
    testCast(
        makeFlatVector<StringView>(
            {StringView(('-' + std::string(38, '9')).data()),
             StringView(std::string(38, '9').data()),
             StringView(fractionLarge),
             StringView(fractionLargeExp),
             StringView(fractionLargeNegExp)}),
        makeFlatVector<int128_t>(
            {DecimalUtil::kLongDecimalMin,
             DecimalUtil::kLongDecimalMax,
             2,
             200,
             10},
            DECIMAL(38, 0)));

    const std::string fractionRoundDown = "0." + std::string(38, '9') + "2";
    const std::string fractionRoundDownExp =
        "99." + std::string(36, '9') + "2e-2";
    testCast(
        makeFlatVector<StringView>(
            {StringView(fractionRoundDown), StringView(fractionRoundDownExp)}),
        makeConstant<int128_t>(
            DecimalUtil::kLongDecimalMax, 2, DECIMAL(38, 38)));

    // Spark trims leading/trailing whitespace before casting, so these are
    // valid. Interior whitespace (e.g. "1. 23") remains invalid.
    testCast<std::string, int128_t>(
        "decimal(38, 0)", {"1.23 "}, {1}, VARCHAR(), DECIMAL(38, 0));
    testCast<std::string, int128_t>(
        "decimal(38, 0)", {" 1.23"}, {1}, VARCHAR(), DECIMAL(38, 0));
    testCast<std::string, int64_t>(
        "decimal(12, 2)", {"-3E+2 "}, {-30000}, VARCHAR(), DECIMAL(12, 2));
    testCast<std::string, int64_t>(
        "decimal(12, 2)", {" -3E+2"}, {-30000}, VARCHAR(), DECIMAL(12, 2));
  }

  template <typename T>
  void testIntegralToDecimal() {
    // Integral to short decimal.
    auto input = makeFlatVector<T>({-3, -2, -1, 0, 55, 69, 72});
    testCast(
        input,
        makeFlatVector<int64_t>(
            {-300, -200, -100, 0, 5'500, 6'900, 7'200}, DECIMAL(6, 2)));

    // Integral to long decimal.
    testCast(
        input,
        makeFlatVector<int128_t>(
            {-30'000'000'000,
             -20'000'000'000,
             -10'000'000'000,
             0,
             550'000'000'000,
             690'000'000'000,
             720'000'000'000},
            DECIMAL(20, 10)));
  }

  // Valid bool-to-decimal cases. Results are identical regardless of ANSI
  // mode, so they are shared between the ANSI ON and ANSI OFF tests.
  void testBoolToDecimal() {
    auto input =
        makeFlatVector<bool>({true, false, false, true, true, true, false});
    // Bool to short decimal.
    testCast(
        input,
        makeFlatVector<int64_t>({100, 0, 0, 100, 100, 100, 0}, DECIMAL(6, 2)));

    // Bool to long decimal.
    testCast(
        input,
        makeFlatVector<int128_t>(
            {10'000'000'000,
             0,
             0,
             10'000'000'000,
             10'000'000'000,
             10'000'000'000,
             0},
            DECIMAL(20, 10)));

    // False becomes zero, which fits any precision and scale.
    testCast<bool, int64_t>(BOOLEAN(), DECIMAL(1, 1), {false}, {0});
    testCast<bool, int128_t>(BOOLEAN(), DECIMAL(38, 38), {false}, {0});
  }

  void testDecimalToDecimal() {
    // Short to short, scale up.
    auto shortFlat =
        makeFlatVector<int64_t>({-3, -2, -1, 0, 55, 69, 72}, DECIMAL(2, 2));
    testCast(
        shortFlat,
        makeFlatVector<int64_t>(
            {-300, -200, -100, 0, 5'500, 6'900, 7'200}, DECIMAL(4, 4)));

    // Short to short, scale down.
    testCast(
        shortFlat,
        makeFlatVector<int64_t>({0, 0, 0, 0, 6, 7, 7}, DECIMAL(4, 1)));

    // Long to short, scale up.
    auto longFlat =
        makeFlatVector<int128_t>({-201, -109, 0, 105, 208}, DECIMAL(20, 2));
    testCast(
        longFlat,
        makeFlatVector<int64_t>(
            {-201'000, -109'000, 0, 105'000, 208'000}, DECIMAL(10, 5)));

    // Long to short, scale down.
    testCast(
        longFlat,
        makeFlatVector<int64_t>({-20, -11, 0, 11, 21}, DECIMAL(10, 1)));

    // Long to long, scale up.
    testCast(
        longFlat,
        makeFlatVector<int128_t>(
            {-20'100'000'000,
             -10'900'000'000,
             0,
             10'500'000'000,
             20'800'000'000},
            DECIMAL(20, 10)));

    // Long to long, scale down.
    testCast(
        longFlat,
        makeFlatVector<int128_t>({-20, -11, 0, 11, 21}, DECIMAL(20, 1)));

    // Short to long, scale up.
    testCast(
        shortFlat,
        makeFlatVector<int128_t>(
            {-3'000'000'000,
             -2'000'000'000,
             -1'000'000'000,
             0,
             55'000'000'000,
             69'000'000'000,
             72'000'000'000},
            DECIMAL(20, 11)));

    // Reinterpret when scale is unchanged.
    testCast(
        shortFlat,
        makeFlatVector<int64_t>({-3, -2, -1, 0, 55, 69, 72}, DECIMAL(18, 2)));
    testCast(
        longFlat,
        makeFlatVector<int128_t>({-201, -109, 0, 105, 208}, DECIMAL(38, 2)));

    // Short to long, scale down.
    testCast(
        makeFlatVector<int64_t>({-20'500, -190, 12'345, 19'999}, DECIMAL(6, 4)),
        makeFlatVector<int128_t>({-21, 0, 12, 20}, DECIMAL(20, 1)));

    // NULL input values are preserved.
    testCast(
        makeNullableFlatVector<int128_t>(
            {-20'000, 10'000, std::nullopt}, DECIMAL(20, 3)),
        makeNullableFlatVector<int64_t>(
            {-200'000, 100'000, std::nullopt}, DECIMAL(6, 4)));

    // Long to short with large values using try_cast.
    testCast(
        makeNullableFlatVector<int128_t>(
            {HugeInt::build(-2, 200),
             HugeInt::build(-1, 300),
             HugeInt::build(0, 400),
             HugeInt::build(1, 1),
             HugeInt::build(10, 100),
             std::nullopt},
            DECIMAL(23, 8)),
        makeNullableFlatVector<int64_t>(
            {-368'934'881'474,
             -184'467'440'737,
             0,
             184'467'440'737,
             std::nullopt,
             std::nullopt},
            DECIMAL(12, 0)),
        true);
  }

  std::string zeros(uint32_t numZeros) {
    return std::string(numZeros, '0');
  }

  // Valid double-to-decimal cases. Results are identical regardless of ANSI
  // mode, so they are shared between the ANSI ON and ANSI OFF tests.
  void testDoubleToDecimal() {
    const auto input = makeFlatVector<double>(
        {-3333.03,
         -2222.02,
         -1.0,
         0.00,
         100,
         99999.99,
         10.03,
         10.05,
         9.95,
         -2.123456789});
    // Double to short decimal.
    testCast(
        input,
        makeFlatVector<int64_t>(
            {-33'330'300,
             -22'220'200,
             -10'000,
             0,
             1'000'000,
             999'999'900,
             100'300,
             100'500,
             99'500,
             -21'235},
            DECIMAL(10, 4)));

    // Double to long decimal.
    testCast(
        input,
        makeFlatVector<int128_t>(
            {
                HugeInt::parse("-333303" + zeros(16)),
                HugeInt::parse("-222202" + zeros(16)),
                -1'000'000'000'000'000'000,
                0,
                HugeInt::parse("100" + zeros(18)),
                HugeInt::parse("9999999" + zeros(16)),
                HugeInt::parse("1003" + zeros(16)),
                HugeInt::parse("1005" + zeros(16)),
                HugeInt::parse("995" + zeros(16)),
                HugeInt::parse("-2123456789" + zeros(9)),
            },
            DECIMAL(38, 18)));
    testCast(
        input,
        makeFlatVector<int128_t>(
            {-33'330, -22'220, -10, 0, 1'000, 1'000'000, 100, 101, 100, -21},
            DECIMAL(20, 1)));
    testCast(
        makeNullableFlatVector<double>(
            {0.13456789,
             0.00000015,
             0.000000000000001,
             0.999999999999999,
             0.123456789123123,
             std::nullopt}),
        makeNullableFlatVector<int128_t>(
            {134'567'890'000'000'000,
             150'000'000'000,
             1'000,
             999'999'999'999'999'000,
             123'456'789'123'123'000,
             std::nullopt},
            DECIMAL(38, 18)));

    // The smallest positive double rounds to zero.
    testCast(
        makeConstant<double>(std::numeric_limits<double>::min(), 1),
        makeConstant<int128_t>(0, 1, DECIMAL(38, 2)));
  }

  // Valid real-to-decimal cases. Results are identical regardless of ANSI
  // mode, so they are shared between the ANSI ON and ANSI OFF tests.
  void testRealToDecimal() {
    const auto input = makeFlatVector<float>(
        {-3333.03,
         -2222.02,
         -1.0,
         0.00,
         100,
         99999.9,
         10.03,
         10.05,
         9.95,
         -2.12345});
    // Real to short decimal.
    testCast(
        input,
        makeFlatVector<int64_t>(
            {-33'330'300,
             -22'220'200,
             -10'000,
             0,
             1'000'000,
             999'999'000,
             100'300,
             100'500,
             99'500,
             -212'35},
            DECIMAL(10, 4)));

    // Real to long decimal.
    testCast(
        input,
        makeFlatVector<int128_t>(
            {HugeInt::parse("-333303" + zeros(16)),
             HugeInt::parse("-222202" + zeros(16)),
             -1'000'000'000'000'000'000,
             0,
             HugeInt::parse("100" + zeros(18)),
             HugeInt::parse("999999" + zeros(17)),
             HugeInt::parse("1003" + zeros(16)),
             HugeInt::parse("1005" + zeros(16)),
             HugeInt::parse("995" + zeros(16)),
             -2'123'450'000'000'000'000},
            DECIMAL(38, 18)));
    testCast(
        input,
        makeFlatVector<int128_t>(
            {-33'330, -22'220, -10, 0, 1'000, 999'999, 100, 101, 100, -21},
            DECIMAL(20, 1)));
    testCast(
        makeNullableFlatVector<float>(
            {0.134567, 0.000015, 0.000001, 0.999999, 0.123456, std::nullopt}),
        makeNullableFlatVector<int128_t>(
            {134'567'000'000'000'000,
             15'000'000'000'000,
             1'000'000'000'000,
             999'999'000'000'000'000,
             123'456'000'000'000'000,
             std::nullopt},
            DECIMAL(38, 18)));

    // The smallest positive float rounds to zero.
    testCast(
        makeConstant<float>(std::numeric_limits<float>::min(), 1),
        makeConstant<int128_t>(0, 1, DECIMAL(38, 2)));
  }

  // Valid string-to-real/double conversions produce identical results whether
  // ANSI mode is on or off, so both fixtures share these assertions.
  void testStringToRealDoubleValidFormats() {
    // kNan/kInf (float) are inherited from CastBaseTest; the double equivalents
    // have no base-class constant, so they are defined locally.
    const auto doubleNan = std::numeric_limits<double>::quiet_NaN();
    const auto doubleInfinity = std::numeric_limits<double>::infinity();

    // Basic valid values.
    testCast<std::string, float>("real", {"1.5"}, {1.5f});
    testCast<std::string, double>("double", {"1.5"}, {1.5});

    // Special literals (case variants).
    testCast<std::string, float>("real", {"nan"}, {kNan});
    testCast<std::string, float>("real", {"NaN"}, {kNan});
    testCast<std::string, float>("real", {"inf"}, {kInf});
    testCast<std::string, float>("real", {"Inf"}, {kInf});
    testCast<std::string, float>("real", {"-inf"}, {-kInf});
    testCast<std::string, float>("real", {"-Inf"}, {-kInf});
    testCast<std::string, float>("real", {"infinity"}, {kInf});
    testCast<std::string, float>("real", {"Infinity"}, {kInf});
    testCast<std::string, float>("real", {"-infinity"}, {-kInf});
    testCast<std::string, float>("real", {"-Infinity"}, {-kInf});
    testCast<std::string, double>("double", {"nan"}, {doubleNan});
    testCast<std::string, double>("double", {"NaN"}, {doubleNan});
    testCast<std::string, double>("double", {"inf"}, {doubleInfinity});
    testCast<std::string, double>("double", {"Inf"}, {doubleInfinity});
    testCast<std::string, double>("double", {"-inf"}, {-doubleInfinity});
    testCast<std::string, double>("double", {"-Inf"}, {-doubleInfinity});
    testCast<std::string, double>("double", {"infinity"}, {doubleInfinity});
    testCast<std::string, double>("double", {"Infinity"}, {doubleInfinity});
    testCast<std::string, double>("double", {"-infinity"}, {-doubleInfinity});
    testCast<std::string, double>("double", {"-Infinity"}, {-doubleInfinity});

    // Scientific notation.
    testCast<std::string, float>("real", {"1.5e2"}, {150.0f});
    testCast<std::string, float>("real", {"-3.14E-2"}, {-0.0314f});
    testCast<std::string, double>("double", {"1.5e10"}, {1.5e10});
    testCast<std::string, double>("double", {"-3.14E-5"}, {-3.14e-5});

    // Signed values.
    testCast<std::string, float>("real", {"+1.5"}, {1.5f});
    testCast<std::string, float>("real", {"-1.5"}, {-1.5f});
    testCast<std::string, double>("double", {"+1.5"}, {1.5});

    // Signed zeros: value equality does not distinguish +0 from -0, so assert
    // the sign bit explicitly.
    auto realSignBit = [this](const std::string& value) {
      auto input = makeRowVector({makeFlatVector<std::string>({value})});
      return std::signbit(
          evaluateOnce<float>("cast(c0 as real)", input).value());
    };
    auto doubleSignBit = [this](const std::string& value) {
      auto input = makeRowVector({makeFlatVector<std::string>({value})});
      return std::signbit(
          evaluateOnce<double>("cast(c0 as double)", input).value());
    };
    EXPECT_FALSE(realSignBit("+0"));
    EXPECT_TRUE(realSignBit("-0"));
    EXPECT_FALSE(doubleSignBit("+0"));
    EXPECT_TRUE(doubleSignBit("-0"));

    // Overflow yields Infinity rather than an error, matching Spark.
    testCast<std::string, float>("real", {"1e39"}, {kInf});
    testCast<std::string, float>("real", {"-1e39"}, {-kInf});
    testCast<std::string, double>("double", {"1e309"}, {doubleInfinity});
    testCast<std::string, double>("double", {"-1e309"}, {-doubleInfinity});
  }

  // Malformed string-to-real/double inputs. ANSI mode throws on these; legacy
  // mode returns NULL. Both fixtures share this input set.
  static std::vector<std::string> invalidStringToRealDoubleInputs() {
    return {"abc", "1.2a", "1.2.3", "xyz123"};
  }

  template <typename T>
  void testDecimalToFloatCasts() {
    // short to short, scale up.
    auto shortFlat = makeNullableFlatVector<int64_t>(
        {DecimalUtil::kShortDecimalMin,
         DecimalUtil::kShortDecimalMin,
         -3,
         0,
         55,
         DecimalUtil::kShortDecimalMax,
         DecimalUtil::kShortDecimalMax,
         std::nullopt},
        DECIMAL(18, 18));
    testCast(
        shortFlat,
        makeNullableFlatVector<T>(
            {-1,
             // the same DecimalUtil::kShortDecimalMin conversion, checking
             // floating point diff works on decimals
             -0.999999999999999999,
             -0.000000000000000003,
             0,
             0.000000000000000055,
             // the same DecimalUtil::kShortDecimalMax conversion, checking
             // floating point diff works on decimals
             0.999999999999999999,
             1,
             std::nullopt}));

    auto longFlat = makeNullableFlatVector<int128_t>(
        {DecimalUtil::kLongDecimalMin,
         0,
         DecimalUtil::kLongDecimalMax,
         HugeInt::build(0xffff, 0xffffffffffffffff),
         std::nullopt},
        DECIMAL(38, 5));
    testCast(
        longFlat,
        makeNullableFlatVector<T>(
            {-1e33, 0, 1e33, 1.2089258196146293E19, std::nullopt}));

    testCast(
        makeNullableFlatVector<int128_t>(
            {HugeInt::build(0, 299250000)}, DECIMAL(20, 4)),
        makeNullableFlatVector<T>({29925.0}));

    for (int scale = 0; scale <= 18; ++scale) {
      int64_t unscaledValue = 123456789123456789l;
      const int precision = 18;
      auto expect = boost::multiprecision::cpp_dec_float_50(
          DecimalUtil::toString(unscaledValue, DECIMAL(precision, scale)));
      testCast(
          makeNullableFlatVector<int64_t>(
              {unscaledValue}, DECIMAL(precision, scale)),
          makeNullableFlatVector<T>({expect.convert_to<T>()}));
    }

    for (int scale = 0; scale <= 38; ++scale) {
      int128_t unscaledValue =
          HugeInt::parse("12345678912345678912345678912345678912");
      const int precision = 38;
      auto expect = boost::multiprecision::cpp_dec_float_50(
          DecimalUtil::toString(unscaledValue, DECIMAL(precision, scale)));
      testCast(
          makeNullableFlatVector<int128_t>(
              {unscaledValue}, DECIMAL(precision, scale)),
          makeNullableFlatVector<T>({expect.convert_to<T>()}));
    }

    // Small unscaled values with scales 23-38 exercise the boundary of the
    // exact fast path: the unscaled value fits in a double, but the scale
    // exceeds the exactly-representable powers of ten, so the cast must fall
    // back to the general conversion instead of indexing past the power-of-ten
    // table.
    for (int scale = 23; scale <= 38; ++scale) {
      int128_t unscaledValue = 1;
      const int precision = 38;
      auto expect = boost::multiprecision::cpp_dec_float_50(
          DecimalUtil::toString(unscaledValue, DECIMAL(precision, scale)));
      testCast(
          makeNullableFlatVector<int128_t>(
              {unscaledValue}, DECIMAL(precision, scale)),
          makeNullableFlatVector<T>({expect.convert_to<T>()}));
    }
  }
};

class SparkCastExprTestAnsiOn : public SparkCastExprTest {
 protected:
  void SetUp() override {
    SparkCastExprTest::SetUp();
    setAnsiSupport(true);
  }
};

class SparkCastExprTestAnsiOff : public SparkCastExprTest {
 protected:
  void SetUp() override {
    SparkCastExprTest::SetUp();
    setAnsiSupport(false);
  }
};

TEST_F(SparkCastExprTest, ansiCastModeIgnoresSessionAnsiOff) {
  setAnsiSupport(false);

  VELOX_ASSERT_THROW(
      evaluateCastModeSpecialForm(
          kSparkAnsiCast,
          INTEGER(),
          makeFlatVector<std::string>({"2147483648"})),
      "Cannot cast");
}

TEST_F(SparkCastExprTest, legacyCastModeIgnoresSessionAnsiOn) {
  setAnsiSupport(true);

  auto result = evaluateCastModeSpecialForm(
      kSparkLegacyCast,
      INTEGER(),
      makeFlatVector<std::string>({"2147483648", "123"}));
  auto expected =
      makeNullableFlatVector<int32_t>({std::nullopt, 123}, INTEGER());
  assertEqualVectors(expected, result);
}

// ============================================================================
// ANSI ON Tests
// ============================================================================

TEST_F(SparkCastExprTestAnsiOn, boolToTimestamp) {
  testBoolToTimestamp();
}

TEST_F(SparkCastExprTestAnsiOn, intToTimestamp) {
  testIntToTimestamp();
}

TEST_F(SparkCastExprTestAnsiOn, tinyIntToBinary) {
  testTinyIntToBinary();
}

TEST_F(SparkCastExprTestAnsiOn, smallintToBinary) {
  testSmallintToBinary();
}

TEST_F(SparkCastExprTestAnsiOn, integerToBinary) {
  testIntegerToBinary();
}

TEST_F(SparkCastExprTestAnsiOn, bigIntToBinary) {
  testBigIntToBinary();
}

TEST_F(SparkCastExprTestAnsiOn, decimalToString) {
  testDecimalToString();
}

TEST_F(SparkCastExprTestAnsiOn, decimalToIntegral) {
  testDecimalToIntegral();
}

TEST_F(SparkCastExprTestAnsiOn, decimalToFloat) {
  SCOPE_EXIT {
    queryCtx_->testingOverrideConfigUnsafe({});
  };
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"},
       {SparkQueryConfig::qualify(
            SparkQueryConfig::kDecimalToFloatHighPrecisionCastEnabled),
        "true"}});

  testDecimalToFloatCasts<float>();
  testDecimalToFloatCasts<double>();
}

TEST_F(SparkCastExprTestAnsiOn, floatToTimestamp) {
  testFloatToTimestamp();

  auto overflowInput = makeRowVector({makeFlatVector<float>({
      std::numeric_limits<float>::max(),
  })});
  VELOX_ASSERT_THROW(
      evaluate("cast(c0 as timestamp)", overflowInput), "Cannot cast");

  auto nonFiniteInput = makeRowVector({makeFlatVector<float>({
      kInf,
      kNan,
      -kInf,
  })});
  VELOX_ASSERT_THROW(
      evaluate("cast(c0 as timestamp)", nonFiniteInput), "Cannot cast");

  assertEqualVectors(
      makeNullableFlatVector<Timestamp>({
          std::nullopt,
          std::nullopt,
          std::nullopt,
      }),
      evaluate("try_cast(c0 as timestamp)", nonFiniteInput));

  assertEqualVectors(
      makeNullableFlatVector<Timestamp>({
          std::nullopt,
      }),
      evaluate("try_cast(c0 as timestamp)", overflowInput));
}

TEST_F(SparkCastExprTestAnsiOn, doubleToTimestamp) {
  testDoubleToTimestamp();

  auto overflowInput = makeRowVector({makeFlatVector<double>({
      9223372036855.999,
      -9223372036856.999,
      1.79769e+308,
      std::numeric_limits<double>::max(),
      -std::numeric_limits<double>::max(),
  })});
  VELOX_ASSERT_THROW(
      evaluate("cast(c0 as timestamp)", overflowInput), "Cannot cast");

  auto nonFiniteInput = makeRowVector({makeFlatVector<double>({
      kInf,
      kNan,
      -kInf,
  })});
  VELOX_ASSERT_THROW(
      evaluate("cast(c0 as timestamp)", nonFiniteInput), "Cannot cast");

  assertEqualVectors(
      makeNullableFlatVector<Timestamp>({
          std::nullopt,
          std::nullopt,
          std::nullopt,
      }),
      evaluate("try_cast(c0 as timestamp)", nonFiniteInput));

  assertEqualVectors(
      makeNullableFlatVector<Timestamp>({
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          std::nullopt,
      }),
      evaluate("try_cast(c0 as timestamp)", overflowInput));
}

TEST_F(SparkCastExprTestAnsiOn, timestampToInt) {
  testTimestampToInt();
}

TEST_F(SparkCastExprTestAnsiOn, timestampToIntOverflow) {
  // Under ANSI ON, values that overflow the target type throw instead of
  // returning NULL.
  auto testOverflowThrows = [this](const std::string& type, Timestamp value) {
    auto input = makeRowVector({makeFlatVector<Timestamp>({value})});
    VELOX_ASSERT_THROW(
        (evaluate(fmt::format("cast(c0 as {})", type), input)),
        "due to an overflow");
  };

  testOverflowThrows("tinyint", Timestamp(1740470426, 0));
  testOverflowThrows("smallint", Timestamp(1740470426, 0));
  testOverflowThrows("integer", Timestamp(9223372036854, 775'807'000));
  testOverflowThrows("integer", Timestamp(-9223372036855, 224'192'000));
}

TEST_F(SparkCastExprTestAnsiOn, timestampToString) {
  testTimestampToString();
}

TEST_F(SparkCastExprTestAnsiOn, timestampUtcToString) {
  testTimestampUtcToString();
}

TEST_F(SparkCastExprTestAnsiOn, testInvalidDate) {
  auto expected = [](const std::string& v) {
    return fmt::format(
        "Cannot cast VARCHAR '{}' to DATE. Unable to parse date value: \"{}\". "
        "Valid date string patterns include ([y]y*, [y]y*-[m]m*, "
        "[y]y*-[m]m*-[d]d*, [y]y*-[m]m*-[d]d* *, "
        "[y]y*-[m]m*-[d]d*T*), and any pattern prefixed with [+-]",
        v,
        v);
  };
  testInvalidCast<std::string>(
      "date", {"2012-Oct-23"}, expected("2012-Oct-23"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"2015-03-18X"}, expected("2015-03-18X"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"2015/03/18"}, expected("2015/03/18"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"2015.03.18"}, expected("2015.03.18"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"20150318"}, expected("20150318"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"2015-031-8"}, expected("2015-031-8"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"-1-1-1"}, expected("-1-1-1"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"-11-1-1"}, expected("-11-1-1"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"-111-1-1"}, expected("-111-1-1"), VARCHAR());
  testInvalidCast<std::string>(
      "date", {"- 1111-1-1"}, expected("- 1111-1-1"), VARCHAR());
  testInvalidDate();
}

TEST_F(SparkCastExprTestAnsiOn, stringToBoolean) {
  testStringToBoolean();
  auto testInvalidString = [this](const std::string& value) {
    auto input = makeRowVector({makeFlatVector<std::string>({value})});
    VELOX_ASSERT_THROW(evaluate("cast(c0 as boolean)", input), "Cannot cast");
  };

  testInvalidString("invalid");
  testInvalidString("tru");
  testInvalidString("2");
  testInvalidString("-1");
  testInvalidString("on");
  testInvalidString("off");
  testInvalidString("");
  testInvalidString(" ");
  testInvalidString("nan");
}

TEST_F(SparkCastExprTest, stringToTimestampAdditionalValidForms) {
  for (auto ansiEnabled : {false, true}) {
    setAnsiSupport(ansiEnabled);

    auto input = makeRowVector({makeFlatVector<std::string>({
        "2000-01-01 12:21:56",
        "2000-01-01T12:21:56",
        " 2000-01-01 12:21:56 ",
    })});

    auto result =
        evaluate<SimpleVector<Timestamp>>("cast(c0 as timestamp)", input);

    ASSERT_FALSE(result->isNullAt(0));
    ASSERT_FALSE(result->isNullAt(1));
    ASSERT_FALSE(result->isNullAt(2));
    EXPECT_EQ(result->valueAt(0), result->valueAt(1));
    EXPECT_EQ(result->valueAt(0), result->valueAt(2));
  }
}

TEST_F(SparkCastExprTest, stringToTimestampParsingCompatibility) {
  const auto valid = makeRowVector({makeFlatVector<std::string>({
      "1970-01-01T01",
      "1970-01-01 10:20",
      "1970-01-01T00:00:00 UTC",
      "1970-01-01T00:00:00Z",
      "1970-01-01T00:00:00 GMT",
      "1970-01-01T00:00:00 UT",
      "1970-01-01T00:00:00 UTC+01:00",
      "1970-01-01T00:00:00 GMT+01:00",
      "1970-01-01T00:00:00 UT+01:00",
      "1970-01-01T00:00:00 Etc/GMT+1",
      "1970-01-01T00:00:00 Etc/UTC",
      "1970-01-01T00:00:00 America/Los_Angeles",
      "1970-01-01T00:00:00 US/Pacific",
  })});
  const auto expected = makeFlatVector<Timestamp>({
      Timestamp(3'600, 0),
      Timestamp(37'200, 0),
      Timestamp(0, 0),
      Timestamp(0, 0),
      Timestamp(0, 0),
      Timestamp(0, 0),
      Timestamp(-3'600, 0),
      Timestamp(-3'600, 0),
      Timestamp(-3'600, 0),
      Timestamp(3'600, 0),
      Timestamp(0, 0),
      Timestamp(28'800, 0),
      Timestamp(28'800, 0),
  });
  const std::vector<std::pair<std::string, std::string>> invalid = {
      {"1970-01-01T01Z", "Unable to parse timestamp value:"},
      {"1970-01-01T01+01:00", "Unable to parse timestamp value:"},
      {"1970-01-01T10:20Z", "Unable to parse timestamp value:"},
      {"1970-01-01T10:20 UTC", "Unable to parse timestamp value:"},
      {"T01Z", "Unable to parse timestamp value:"},
      {"10:20Z", "Unable to parse timestamp value:"},
      {"10:20:300", "Unable to parse timestamp value:"},
      {"2016-12-31T23:59:60Z", "Unable to parse timestamp value:"},
      {"1970-01-01T00:00:000Z", "Unable to parse timestamp value:"},
      {"1970-01-01T00:00:00 utc", "Unknown timezone value: \"utc\""},
      {"1970-01-01T00:00:00 Utc", "Unknown timezone value: \"Utc\""},
      {"1970-01-01T00:00:00z", "Unknown timezone value: \"z\""},
      {"1970-01-01T00:00:00 gmt", "Unknown timezone value: \"gmt\""},
      {"1970-01-01T00:00:00 ut", "Unknown timezone value: \"ut\""},
      {"1970-01-01T00:00:00 utc+01:00",
       "Unknown timezone value: \"utc+01:00\""},
      {"1970-01-01T00:00:00 gmt+01:00",
       "Unknown timezone value: \"gmt+01:00\""},
      {"1970-01-01T00:00:00 GmT+01:00",
       "Unknown timezone value: \"GmT+01:00\""},
      {"1970-01-01T00:00:00 ut+01:00", "Unknown timezone value: \"ut+01:00\""},
      {"1970-01-01T00:00:00 etc/gmt+1",
       "Unknown timezone value: \"etc/gmt+1\""},
      {"1970-01-01T00:00:00 Etc/gmt+1",
       "Unknown timezone value: \"Etc/gmt+1\""},
      {"1970-01-01T00:00:00 etc/utc", "Unknown timezone value: \"etc/utc\""},
      {"1970-01-01T00:00:00 Etc/Utc", "Unknown timezone value: \"Etc/Utc\""},
      {"1970-01-01T00:00:00 america/los_angeles",
       "Unknown timezone value: \"america/los_angeles\""},
      {"1970-01-01T00:00:00 us/pacific",
       "Unknown timezone value: \"us/pacific\""},
  };
  for (const auto ansiEnabled : {false, true}) {
    SCOPED_TRACE(ansiEnabled);
    queryCtx_->testingOverrideConfigUnsafe({
        {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
         std::to_string(ansiEnabled)},
        {core::QueryConfig::kSessionTimezone, "UTC"},
        {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
    });
    for (const auto isTryCast : {false, true}) {
      assertEqualVectors(
          expected, evaluateCast(VARCHAR(), TIMESTAMP(), valid, isTryCast));
    }
    for (const auto& [value, expectedError] : invalid) {
      SCOPED_TRACE(value);
      const auto input = makeRowVector({makeFlatVector<std::string>({value})});
      EXPECT_TRUE(
          evaluateCast(VARCHAR(), TIMESTAMP(), input, true)->isNullAt(0));
      if (ansiEnabled) {
        VELOX_ASSERT_THROW(
            evaluateCast(VARCHAR(), TIMESTAMP(), input), expectedError);
      } else {
        EXPECT_TRUE(evaluateCast(VARCHAR(), TIMESTAMP(), input)->isNullAt(0));
      }
    }
  }
}

TEST_F(SparkCastExprTest, stringToTimestampTimeZoneResolution) {
  using namespace functions::sparksql::test;
  for (const auto ansiEnabled : {false, true}) {
    SCOPED_TRACE(ansiEnabled);
    for (const auto& testCase : kTimestampTimeZoneTestCases) {
      SCOPED_TRACE(testCase.input);
      SCOPED_TRACE(testCase.timeZone);
      for (const auto explicitTimeZone : {false, true}) {
        SCOPED_TRACE(explicitTimeZone);
        queryCtx_->testingOverrideConfigUnsafe({
            {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
             std::to_string(ansiEnabled)},
            {core::QueryConfig::kSessionTimezone,
             explicitTimeZone ? "America/New_York" : testCase.timeZone},
            {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
        });
        const auto value =
            testCase.input + (explicitTimeZone ? " " + testCase.timeZone : "");
        const auto input =
            makeRowVector({makeFlatVector<std::string>({value})});
        for (const auto isTryCast : {false, true}) {
          SCOPED_TRACE(isTryCast);
          assertEqualVectors(
              makeFlatVector<Timestamp>({testCase.expectedTimestamp}),
              evaluateCast(VARCHAR(), TIMESTAMP(), input, isTryCast));
          // CAST to TIMESTAMP_UTC ignores valid timezone suffixes and retains
          // the local fields, including times inside gaps and overlaps.
          assertEqualVectors(
              makeFlatVector<Timestamp>(
                  {testCase.expectedTimestampUtc}, TIMESTAMP_UTC()),
              evaluateCast(VARCHAR(), TIMESTAMP_UTC(), input, isTryCast));
        }
      }
    }
  }
}

TEST_F(SparkCastExprTest, stringToTimestampTimeOnly) {
  using namespace functions::sparksql::test;
  for (const auto ansiEnabled : {false, true}) {
    queryCtx_->testingOverrideConfigUnsafe({
        {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
         std::to_string(ansiEnabled)},
        {core::QueryConfig::kSessionTimezone, "America/Los_Angeles"},
        {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
    });
    for (const auto& testCase : kTimeOnlyTimestampTestCases) {
      SCOPED_TRACE(testCase.input);
      const auto input =
          makeRowVector({makeFlatVector<std::string>({testCase.input})});
      for (const auto isTryCast : {false, true}) {
        assertTimeOnlyTimestamp(testCase, [&] {
          return evaluateCast(VARCHAR(), TIMESTAMP(), input, isTryCast);
        });
      }
      EXPECT_TRUE(
          evaluateCast(VARCHAR(), TIMESTAMP_UTC(), input, true)->isNullAt(0));
      if (ansiEnabled) {
        VELOX_ASSERT_THROW(
            evaluateCast(VARCHAR(), TIMESTAMP_UTC(), input),
            "Unable to parse timestamp value");
      } else {
        EXPECT_TRUE(
            evaluateCast(VARCHAR(), TIMESTAMP_UTC(), input)->isNullAt(0));
      }
    }
  }
}

TEST_F(SparkCastExprTest, stringToTimestampTimeOnlyWhitespace) {
  using namespace functions::sparksql::test;
  for (const auto ansiEnabled : {false, true}) {
    SCOPED_TRACE(ansiEnabled);
    queryCtx_->testingOverrideConfigUnsafe({
        {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
         std::to_string(ansiEnabled)},
        {core::QueryConfig::kSessionTimezone, "America/Los_Angeles"},
        {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
    });
    for (const auto& value : kInvalidTimeOnlyTimestampInputs) {
      SCOPED_TRACE(value);
      const auto input = makeRowVector({makeFlatVector<std::string>({value})});
      EXPECT_TRUE(
          evaluateCast(VARCHAR(), TIMESTAMP(), input, true)->isNullAt(0));
      if (ansiEnabled) {
        VELOX_ASSERT_THROW(
            evaluateCast(VARCHAR(), TIMESTAMP(), input),
            "Unable to parse timestamp value");
      } else {
        EXPECT_TRUE(evaluateCast(VARCHAR(), TIMESTAMP(), input)->isNullAt(0));
      }
    }
  }
}

TEST_F(SparkCastExprTest, tryCastStringToTimestampInvalid) {
  for (auto ansiEnabled : {false, true}) {
    setAnsiSupport(ansiEnabled);

    auto input = makeRowVector({makeFlatVector<std::string>({
        "INVALID",
        "2012-Oct-01",
        // A trailing 'T' with no time component is invalid.
        "2015-03-18T",
        // 'T' followed by whitespace then end of string is invalid.
        "2015-03-18T ",
        "2015-03-18T\t",
        "2015-03-18T\n",
        // 'T' followed by whitespace then a valid time is still invalid:
        // Spark requires time digits immediately after the separator.
        "2015-03-18T 12:00:00",
        // 'T' followed by a non-digit, non-time character is invalid.
        "2015-03-18TZ",
        "2015-03-18T+08:00",
        // A space separator followed by a non-digit is invalid, matching
        // Spark's grammar. Outer whitespace is trimmed by CastExpr, so
        // these inputs reach the parser with the space separator intact.
        "2015-03-18 Z",
        "2015-03-18 +08:00",
        "2015-03-18 UTC",
        "2015-03-18  12:00:00",
        "2015-03-18 x",
    })});

    auto result =
        evaluate<SimpleVector<Timestamp>>("try_cast(c0 as timestamp)", input);

    for (int i = 0; i < result->size(); ++i) {
      ASSERT_TRUE(result->isNullAt(i))
          << "Expected null at index " << i << " for input \""
          << input->childAt(0)->as<SimpleVector<StringView>>()->valueAt(i)
          << "\"";
    }
  }
}

TEST_F(SparkCastExprTestAnsiOn, stringToTimestampValid) {
  testStringToTimestamp();
}

TEST_F(SparkCastExprTestAnsiOn, stringToTimestampInvalidThrows) {
  auto testInvalidTimestamp = [this](const std::string& value) {
    auto input = makeRowVector({makeFlatVector<std::string>({value})});
    VELOX_ASSERT_THROW(
        (evaluate<SimpleVector<Timestamp>>("cast(c0 as timestamp)", input)),
        "Unable to parse timestamp value");
  };

  testInvalidTimestamp("INVALID");
  testInvalidTimestamp("2012-Oct-01");
  // A trailing 'T' with no time component is invalid.
  testInvalidTimestamp("2015-03-18T");
  testInvalidTimestamp("2015-03-18T ");
  testInvalidTimestamp("2015-03-18T\t");
  testInvalidTimestamp("2015-03-18T\n");
  // 'T' followed by whitespace then a valid time is still invalid.
  testInvalidTimestamp("2015-03-18T 12:00:00");
  // 'T' followed by a non-digit, non-time character is invalid.
  testInvalidTimestamp("2015-03-18TZ");
  testInvalidTimestamp("2015-03-18T+08:00");
  // A space separator followed by a non-digit is invalid, matching Spark's
  // grammar. Outer whitespace is trimmed by CastExpr, so these inputs reach
  // the parser with the space separator intact.
  testInvalidTimestamp("2015-03-18 Z");
  testInvalidTimestamp("2015-03-18 +08:00");
  testInvalidTimestamp("2015-03-18 UTC");
  testInvalidTimestamp("2015-03-18  12:00:00");
  testInvalidTimestamp("2015-03-18 x");
}

TEST_F(SparkCastExprTestAnsiOn, stringToTimestampUtc) {
  testStringToTimestampUtc();
}

TEST_F(SparkCastExprTestAnsiOn, stringToDate) {
  testStringToDate();
  auto testInvalidDate = [this](const std::string& value) {
    auto input = makeRowVector({makeFlatVector<std::string>({value})});
    VELOX_ASSERT_THROW(
        (evaluateCast(VARCHAR(), DATE(), input, false)),
        "Unable to parse date value");
  };

  testInvalidDate("2012-Oct-23");
  testInvalidDate("2015/03/18");
  testInvalidDate("2015-13-01");
  testInvalidDate("2015-02-30");
}

TEST_F(SparkCastExprTestAnsiOn, stringToTime) {
  auto validInput = makeRowVector({makeFlatVector<std::string>(
      {"12:03:17.123456", " 12:30:45 ", "12:30"})});
  auto validResult = evaluateCast(VARCHAR(), TIME_MICRO_UTC(), validInput);
  ASSERT_TRUE(validResult->type()->equivalent(*TIME_MICRO_UTC()));
  assertEqualVectors(
      makeFlatVector<int64_t>(
          {43'397'123'456LL, 45'045'000'000LL, 45'000'000'000LL},
          TIME_MICRO_UTC()),
      validResult);

  auto testInvalidString = [this](const std::string& value) {
    auto input = makeRowVector({makeFlatVector<std::string>({value})});
    VELOX_ASSERT_THROW(
        evaluateCast(VARCHAR(), TIME_MICRO_UTC(), input), "Cannot cast");
  };

  testInvalidString("24:00:00");
  testInvalidString("12:60:00");
  testInvalidString("12:30:60");
  testInvalidString("12:30:45.1234567");
  testInvalidString("abc");
  testInvalidString("");
}

TEST_F(SparkCastExprTestAnsiOn, stringToRealDoubleInvalidThrows) {
  const std::vector<TypePtr> types{REAL(), DOUBLE()};

  // Invalid format strings throw in ANSI mode. The message follows the standard
  // Velox Spark cast convention: "Cannot cast VARCHAR '<v>' to <T>. ...".
  for (const auto& type : types) {
    for (const auto& value : invalidStringToRealDoubleInputs()) {
      SCOPED_TRACE(fmt::format("cast('{}' as {})", value, type->toString()));
      testThrow<std::string>(
          VARCHAR(),
          type,
          {value},
          fmt::format(
              "Cannot cast VARCHAR '{}' to {}", value, type->toString()));
    }
  }

  // Empty and whitespace-only strings are trimmed to empty before throwing.
  for (const auto& type : types) {
    for (const auto& value : {"", "   ", "\t\n"}) {
      SCOPED_TRACE(fmt::format("cast('{}' as {})", value, type->toString()));
      testThrow<std::string>(
          VARCHAR(),
          type,
          {value},
          fmt::format(
              "Cannot cast VARCHAR '{}' to {}. Empty string",
              value,
              type->toString()));
    }
  }
}

TEST_F(SparkCastExprTestAnsiOn, stringToRealDoubleValidFormats) {
  testStringToRealDoubleValidFormats();
}

TEST_F(SparkCastExprTestAnsiOn, stringToRealDoubleMixedRows) {
  // A vector mixing null, valid, invalid, and special values: CAST throws on
  // the first invalid value, while TRY_CAST nulls invalid rows and preserves
  // the rest, both with ANSI on.
  const std::vector<std::optional<std::string>> values{
      std::nullopt, "1.5", "abc", "nan"};
  auto input = makeRowVector({makeNullableFlatVector<std::string>(values)});

  {
    SCOPED_TRACE("real");
    testThrow<std::string>(
        VARCHAR(), REAL(), values, "Cannot cast VARCHAR 'abc' to REAL");
    auto expected =
        makeNullableFlatVector<float>({std::nullopt, 1.5f, std::nullopt, kNan});
    assertEqualVectors(expected, evaluate("try_cast(c0 as real)", input));
  }
  {
    SCOPED_TRACE("double");
    testThrow<std::string>(
        VARCHAR(), DOUBLE(), values, "Cannot cast VARCHAR 'abc' to DOUBLE");
    auto expected = makeNullableFlatVector<double>(
        {std::nullopt,
         1.5,
         std::nullopt,
         std::numeric_limits<double>::quiet_NaN()});
    assertEqualVectors(expected, evaluate("try_cast(c0 as double)", input));
  }
}

TEST_F(SparkCastExprTestAnsiOn, fromString) {
  testFromString();
}

TEST_F(SparkCastExprTestAnsiOn, primitiveInvalidCornerCase) {
  // To integer - ANSI ON (throws on error).
  {
    auto testInvalidThrows =
        [this](const std::string& type, const std::string& value) {
          auto input = makeRowVector({makeFlatVector<std::string>({value})});
          VELOX_ASSERT_THROW(
              (evaluate(fmt::format("cast(c0 as {})", type), input)), "");
        };

    // Invalid strings should throw.
    testInvalidThrows("tinyint", "1234567");
    testInvalidThrows("tinyint", "1a");
    testInvalidThrows("tinyint", "");
    testInvalidThrows("integer", "1'234'567");
    testInvalidThrows("integer", "1,234,567");
    testInvalidThrows("bigint", "infinity");
    testInvalidThrows("bigint", "nan");
    testInvalidThrows("bigint", "abc");
    testInvalidThrows("bigint", "+");
    testInvalidThrows("bigint", "-");

    // Overflow should throw.
    testInvalidThrows("tinyint", "128");
    testInvalidThrows("tinyint", "-129");
    testInvalidThrows("smallint", "32768");
    testInvalidThrows("smallint", "-32769");
    testInvalidThrows("integer", "2147483648");
    testInvalidThrows("integer", "-2147483649");
  }
}

TEST_F(SparkCastExprTestAnsiOn, primitiveValidCornerCases) {
  testPrimitiveValidCornerCases();

  auto testInvalidString = [this](const std::string& value) {
    auto input = makeRowVector({makeFlatVector<std::string>({value})});
    VELOX_ASSERT_THROW(evaluate("cast(c0 as boolean)", input), "Cannot cast");
  };

  testInvalidString("invalid");
  testInvalidString("tru");
  testInvalidString("2");
  testInvalidString("-1");
  testInvalidString("on");
  testInvalidString("off");
  testInvalidString("");
  testInvalidString(" ");
  testInvalidString("nan");
  auto testInvalidThrows =
      [this](const std::string& type, const std::string& value) {
        auto input = makeRowVector({makeFlatVector<std::string>({value})});
        VELOX_ASSERT_THROW(
            (evaluate(fmt::format("cast(c0 as {})", type), input)), "");
      };

  // Invalid strings should throw.
  testInvalidThrows("tinyint", "1234567");
  testInvalidThrows("tinyint", "1a");
  testInvalidThrows("tinyint", "");
  testInvalidThrows("integer", "1'234'567");
  testInvalidThrows("integer", "1,234,567");
  testInvalidThrows("bigint", "infinity");
  testInvalidThrows("bigint", "nan");
  testInvalidThrows("bigint", "abc");
  testInvalidThrows("bigint", "+");
  testInvalidThrows("bigint", "-");

  // Overflow should throw.
  testInvalidThrows("tinyint", "128");
  testInvalidThrows("tinyint", "-129");
  testInvalidThrows("smallint", "32768");
  testInvalidThrows("smallint", "-32769");
  testInvalidThrows("integer", "2147483648");
  testInvalidThrows("integer", "-2147483649");

  testCast<std::string, int64_t>(
      "bigint", {"123", "-456", "+789", "  999  "}, {123, -456, 789, 999});
  testCast<std::string, int32_t>(
      "integer", {"123", "-456", "+789", "  999  "}, {123, -456, 789, 999});
  testCast<std::string, int16_t>(
      "smallint", {"123", "-456", "+789", "  999  "}, {123, -456, 789, 999});
  testCast<std::string, int8_t>(
      "tinyint", {"12", "-45", "+78", "  99  "}, {12, -45, 78, 99});

  auto testDecimalThrows = [this](
                               const std::string& type,
                               const std::string& value) {
    auto input = makeRowVector({makeFlatVector<std::string>({value})});
    VELOX_ASSERT_THROW(
        (evaluate(fmt::format("cast(c0 as {})", type), input)), "Cannot cast");
  };

  testDecimalThrows("bigint", "123.45");
  testDecimalThrows("integer", "456.78");
  testDecimalThrows("smallint", "78.9");
  testDecimalThrows("tinyint", "12.3");
  testDecimalThrows("tinyint", "1.2");
  testDecimalThrows("tinyint", "-1.8");
}

TEST_F(SparkCastExprTestAnsiOn, truncate) {
  testTruncate();
}

TEST_F(SparkCastExprTestAnsiOn, tryCasts) {
  testTryCasts();
}

TEST_F(SparkCastExprTestAnsiOn, overflow) {
  // Overflow protection not enabled yet, see velox#16579
}

TEST_F(SparkCastExprTestAnsiOn, recursiveTryCast) {
  testRecursiveTryCast();
}

// ============================================================================
// ANSI OFF Tests
// ============================================================================

TEST_F(SparkCastExprTestAnsiOff, boolToTimestamp) {
  testBoolToTimestamp();
}

TEST_F(SparkCastExprTestAnsiOff, intToTimestamp) {
  testIntToTimestamp();
}

TEST_F(SparkCastExprTestAnsiOff, tinyIntToBinary) {
  testTinyIntToBinary();
}

TEST_F(SparkCastExprTestAnsiOff, smallintToBinary) {
  testSmallintToBinary();
}

TEST_F(SparkCastExprTestAnsiOff, integerToBinary) {
  testIntegerToBinary();
}

TEST_F(SparkCastExprTestAnsiOff, bigIntToBinary) {
  testBigIntToBinary();
}

TEST_F(SparkCastExprTestAnsiOff, decimalToIntegral) {
  testDecimalToIntegral();
}

TEST_F(SparkCastExprTestAnsiOff, decimalToFloat) {
  SCOPE_EXIT {
    queryCtx_->testingOverrideConfigUnsafe({});
  };
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "false"},
       {SparkQueryConfig::qualify(
            SparkQueryConfig::kDecimalToFloatHighPrecisionCastEnabled),
        "true"}});

  testDecimalToFloatCasts<float>();
  testDecimalToFloatCasts<double>();
}

TEST_F(SparkCastExprTestAnsiOff, decimalToString) {
  testDecimalToString();
}

TEST_F(SparkCastExprTestAnsiOff, floatToTimestamp) {
  testFloatToTimestamp();

  testCast(
      makeFlatVector<float>({
          std::numeric_limits<float>::max(),
          kInf,
          kNan,
          -kInf,
      }),
      makeNullableFlatVector<Timestamp>({
          Timestamp(9223372036854, 775'807'000),
          std::nullopt,
          std::nullopt,
          std::nullopt,
      }),
      false);
}

TEST_F(SparkCastExprTestAnsiOff, doubleToTimestamp) {
  testDoubleToTimestamp();

  testCast(
      makeFlatVector<double>({
          9223372036855.999,
          -9223372036856.999,
          1.79769e+308,
          std::numeric_limits<double>::max(),
          -std::numeric_limits<double>::max(),
          kInf,
          kNan,
          -kInf,
      }),
      makeNullableFlatVector<Timestamp>({
          Timestamp(9223372036854, 775'807'000),
          Timestamp(-9223372036855, 224'192'000),
          Timestamp(9223372036854, 775'807'000),
          Timestamp(9223372036854, 775'807'000),
          Timestamp(-9223372036855, 224'192'000),
          std::nullopt,
          std::nullopt,
          std::nullopt,
      }),
      false);
}

TEST_F(SparkCastExprTestAnsiOff, timestampToInt) {
  testTimestampToInt();
  testCast<Timestamp, int64_t>(
      "bigint", {Timestamp(9223372036856, 0)}, {std::nullopt});
  // Values that overflow the target type return NULL when ANSI is off.
  testTimestampToIntegralCastOverflow<int8_t>({
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
  });
  testTimestampToIntegralCastOverflow<int16_t>({
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
  });
  testTimestampToIntegralCastOverflow<int32_t>({
      1740470426,
      2147483647,
      std::nullopt,
      std::nullopt,
  });
}

TEST_F(SparkCastExprTestAnsiOff, timestampToString) {
  testTimestampToString();
}

TEST_F(SparkCastExprTestAnsiOff, timestampUtcToString) {
  testTimestampUtcToString();
}

TEST_F(SparkCastExprTestAnsiOff, testInvalidDate) {
  testInvalidDate();
  // Parsing ill-formated dates.
  testCast<std::string, int32_t>(
      "date", {"2012-Oct-23"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"2015-03-18X"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"2015/03/18"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"2015.03.18"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"20150318"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"2015-031-8"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"-1-1-1"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"-11-1-1"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"-111-1-1"}, {std::nullopt}, VARCHAR(), DATE());
  testCast<std::string, int32_t>(
      "date", {"- 1111-1-1"}, {std::nullopt}, VARCHAR(), DATE());
}

TEST_F(SparkCastExprTestAnsiOff, stringToBoolean) {
  testStringToBoolean();

  testCast<std::string, bool>(
      "boolean",
      {"invalid", "tru", "2", "-1", "on", "off", "nan", "", " "},
      {std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt});

  testCast<std::string, bool>(
      "boolean",
      {"true", "invalid", "false", std::nullopt, "1", "2", "0"},
      {true, std::nullopt, false, std::nullopt, true, std::nullopt, false});
}

TEST_F(SparkCastExprTestAnsiOff, stringToTimestamp) {
  testStringToTimestamp();
  testCast<std::string, Timestamp>(
      "timestamp", {"INVALID", "2012-Oct-01"}, {std::nullopt, std::nullopt});
  // In non-ANSI mode, an invalid separator string yields null rather than
  // throwing. Covers the same set as the ANSI-ON tests.
  testCast<std::string, Timestamp>(
      "timestamp",
      {"2015-03-18T",
       "2015-03-18T ",
       "2015-03-18T\t",
       "2015-03-18T\n",
       "2015-03-18T 12:00:00",
       "2015-03-18TZ",
       "2015-03-18T+08:00",
       "2015-03-18 Z",
       "2015-03-18 +08:00",
       "2015-03-18 UTC",
       "2015-03-18  12:00:00",
       "2015-03-18 x"},
      {std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt});
}

TEST_F(SparkCastExprTestAnsiOff, stringToTimestampUtc) {
  testStringToTimestampUtc();
  // Invalid string produces null in non-ANSI mode.
  testCast(
      makeNullableFlatVector<std::string>({"INVALID"}, VARCHAR()),
      makeNullableFlatVector<Timestamp>({std::nullopt}, TIMESTAMP_UTC()));
}

TEST_F(SparkCastExprTestAnsiOff, stringToDate) {
  testStringToDate();
  testCast<std::string, int32_t>(
      "date",
      {"2012-Oct-23", /*Invalid format*/
       "2015/03/18", /*Wrong separator*/
       "2015-13-01", /*Invalid month*/
       "2015-02-30"}, /*Invalid day*/
      {std::nullopt, std::nullopt, std::nullopt, std::nullopt},
      VARCHAR(),
      DATE());
}

TEST_F(SparkCastExprTestAnsiOff, stringToTime) {
  testCast<std::string, int64_t>(
      VARCHAR(),
      TIME_MICRO_UTC(),
      {"00:00:00",
       "01:30:00",
       "12:03:17.123",
       "12:03:17.123456",
       " 12:30:45 ",
       "24:00:00",
       "12:60:00",
       "12:30:60",
       "12:30",
       "12:30:45.1234567",
       "abc",
       ""},
      {0LL,
       5'400'000'000LL,
       43'397'123'000LL,
       43'397'123'456LL,
       45'045'000'000LL,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       45'000'000'000LL,
       std::nullopt,
       std::nullopt,
       std::nullopt});
}

TEST_F(SparkCastExprTestAnsiOff, fromString) {
  testFromString();
}

TEST_F(SparkCastExprTestAnsiOff, primitiveInvalidCornerCase) {
  // To floating-point - invalid strings return null
  testCast<std::string, float>("real", {"1.2a"}, {std::nullopt});
  testCast<std::string, float>("real", {"1.2.3"}, {std::nullopt});

  // To boolean - invalid strings return null
  testCast<std::string, bool>("boolean", {"1.7E308"}, {std::nullopt});
  testCast<std::string, bool>("boolean", {"nan"}, {std::nullopt});
  testCast<std::string, bool>("boolean", {"12"}, {std::nullopt});
  testCast<std::string, bool>("boolean", {"-1"}, {std::nullopt});
  testCast<std::string, bool>("boolean", {"tr"}, {std::nullopt});
  testCast<std::string, bool>("boolean", {"tru"}, {std::nullopt});
  testCast<std::string, bool>("boolean", {"on"}, {std::nullopt});
  testCast<std::string, bool>("boolean", {"off"}, {std::nullopt});

  // To integer
  {
    // Invalid strings.
    testCast<std::string, int8_t>("tinyint", {"1234567"}, {std::nullopt});
    testCast<std::string, int8_t>("tinyint", {"1a"}, {std::nullopt});
    testCast<std::string, int8_t>("tinyint", {""}, {std::nullopt});
    testCast<std::string, int32_t>("integer", {"1'234'567"}, {std::nullopt});
    testCast<std::string, int32_t>("integer", {"1,234,567"}, {std::nullopt});
    testCast<std::string, int64_t>("bigint", {"infinity"}, {std::nullopt});
    testCast<std::string, int64_t>("bigint", {"nan"}, {std::nullopt});
    testCast<std::string, int64_t>(
        "bigint",
        {"abc", "+", "-", "  "},
        {std::nullopt, std::nullopt, std::nullopt, std::nullopt});

    // Overflow cases.
    testCast<std::string, int8_t>(
        "tinyint",
        {"128", "-129", "1000"},
        {std::nullopt, std::nullopt, std::nullopt});
    testCast<std::string, int16_t>(
        "smallint", {"32768", "-32769"}, {std::nullopt, std::nullopt});
  }
}

TEST_F(SparkCastExprTestAnsiOff, primitiveValidCornerCases) {
  testPrimitiveValidCornerCases();

  testCast<std::string, int64_t>(
      "bigint", {"123", "-456", "+789", "  999  "}, {123, -456, 789, 999});
  testCast<std::string, int32_t>(
      "integer", {"123", "-456", "+789", "  999  "}, {123, -456, 789, 999});
  testCast<std::string, int16_t>(
      "smallint", {"123", "-456", "+789", "  999  "}, {123, -456, 789, 999});
  testCast<std::string, int8_t>(
      "tinyint", {"12", "-45", "+78", "  99  "}, {12, -45, 78, 99});

  testCast<float, int64_t>("bigint", {kNan}, {0});
  testCast<float, int32_t>("integer", {kNan}, {0});
  testCast<float, int16_t>("smallint", {kNan}, {0});
  testCast<float, int8_t>("tinyint", {kNan}, {0});

  testCast<std::string, int8_t>("tinyint", {"1.2"}, {1});
  testCast<std::string, int8_t>("tinyint", {"1.23444"}, {1});
  testCast<std::string, int8_t>("tinyint", {".2355"}, {0});
  testCast<std::string, int8_t>("tinyint", {"-1.8"}, {-1});
  testCast<std::string, int8_t>("tinyint", {"1."}, {1});
  testCast<std::string, int8_t>("tinyint", {"-1."}, {-1});
  testCast<std::string, int8_t>("tinyint", {"0."}, {0});
  testCast<std::string, int8_t>("tinyint", {"."}, {0});
  testCast<std::string, int8_t>("tinyint", {"-."}, {0});

  testCast<int32_t, int8_t>("tinyint", {1234567}, {-121});
  testCast<int32_t, int8_t>("tinyint", {-1234567}, {121});

  testCast<double, int8_t>("tinyint", {12345.67}, {57});
  testCast<double, int8_t>("tinyint", {-12345.67}, {-57});
  testCast<float, int64_t>("bigint", {kInf}, {9223372036854775807});

  testCast<double, float>("real", {1.7E308}, {kInf});

  testCast<double, bool>("boolean", {1.0}, {true});
  testCast<double, bool>("boolean", {1.1}, {true});
  testCast<double, bool>("boolean", {0.1}, {true});
  testCast<double, bool>("boolean", {-0.1}, {true});
  testCast<double, bool>("boolean", {-1.0}, {true});
  testCast<float, bool>("boolean", {kNan}, {false});
  testCast<float, bool>("boolean", {kInf}, {true});
  testCast<double, bool>("boolean", {0.0000000000001}, {true});

  testCast<std::string, bool>(
      "boolean",
      {"invalid", "tru", "2", "-1", "on", "off", "nan", "", " "},
      {std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt});

  testCast<std::string, bool>(
      "boolean",
      {"true", "invalid", "false", std::nullopt, "1", "2", "0"},
      {true, std::nullopt, false, std::nullopt, true, std::nullopt, false});

  {
    // Invalid strings.
    testCast<std::string, int8_t>("tinyint", {"1234567"}, {std::nullopt});
    testCast<std::string, int8_t>("tinyint", {"1a"}, {std::nullopt});
    testCast<std::string, int8_t>("tinyint", {""}, {std::nullopt});
    testCast<std::string, int32_t>("integer", {"1'234'567"}, {std::nullopt});
    testCast<std::string, int32_t>("integer", {"1,234,567"}, {std::nullopt});
    testCast<std::string, int64_t>("bigint", {"infinity"}, {std::nullopt});
    testCast<std::string, int64_t>("bigint", {"nan"}, {std::nullopt});
    testCast<std::string, int64_t>(
        "bigint",
        {"abc", "+", "-", "  "},
        {std::nullopt, std::nullopt, std::nullopt, std::nullopt});

    // Overflow cases.
    testCast<std::string, int8_t>(
        "tinyint",
        {"128", "-129", "1000"},
        {std::nullopt, std::nullopt, std::nullopt});
    testCast<std::string, int16_t>(
        "smallint", {"32768", "-32769"}, {std::nullopt, std::nullopt});
  }
}

TEST_F(SparkCastExprTestAnsiOff, truncate) {
  testCast<int32_t, int8_t>(
      "tinyint", {1111111, 2, 3, 1000, -100101}, {71, 2, 3, -24, -5});
  testTruncate();
}

TEST_F(SparkCastExprTestAnsiOff, tryCasts) {
  testTryCasts();
}
TEST_F(SparkCastExprTestAnsiOff, overflow) {
  testOverflow();

  // String overflow cases return null in non-ANSI mode
  testCast<std::string, int8_t>("tinyint", {"166"}, {std::nullopt});
  testCast<std::string, int16_t>("smallint", {"52769"}, {std::nullopt});
  testCast<std::string, int32_t>("integer", {"17515055537"}, {std::nullopt});
  testCast<std::string, int32_t>("integer", {"-17515055537"}, {std::nullopt});
  testCast<std::string, int64_t>(
      "bigint", {"9663372036854775809"}, {std::nullopt});
}

TEST_F(SparkCastExprTestAnsiOff, recursiveTryCast) {
  testRecursiveTryCast();
}

TEST_F(SparkCastExprTestAnsiOff, dateToTimestampUtc) {
  testDateToTimestampUtc();
}

TEST_F(SparkCastExprTestAnsiOn, dateToTimestampUtc) {
  testDateToTimestampUtc();
}

TEST_F(SparkCastExprTestAnsiOff, timestampUtcToDate) {
  testTimestampUtcToDate();
}

TEST_F(SparkCastExprTestAnsiOn, timestampUtcToDate) {
  testTimestampUtcToDate();
}

TEST_F(SparkCastExprTestAnsiOff, dateToTimestampUtcOverflow) {
  testDateToTimestampUtcOverflow();
}

TEST_F(SparkCastExprTestAnsiOn, dateToTimestampUtcOverflow) {
  testDateToTimestampUtcOverflow();
}

TEST_F(SparkCastExprTestAnsiOff, timestampUtcToDateOverflow) {
  testTimestampUtcToDateOverflow();
}

TEST_F(SparkCastExprTestAnsiOn, timestampUtcToDateOverflow) {
  testTimestampUtcToDateOverflow();
}

// Verify that casting DATE to TIMESTAMP in a timezone where midnight falls in
// a gap (nonexistent local time) does not throw. Spark adjusts to the
// post-transition time instead.
TEST_F(SparkCastExprTestAnsiOff, dateToTimestampTimezoneGap) {
  // 1941-12-25 in Hong Kong: clocks jumped from HKWT (UTC+8) to JST (UTC+9),
  // making midnight nonexistent. Spark adjusts to 00:30:00 JST, which is
  // 1941-12-24 15:30:00 UTC.
  setTimezone("Asia/Hong_Kong");
  auto input = makeFlatVector<int32_t>({-10234}, DATE());
  auto expected =
      makeFlatVector<Timestamp>({Timestamp(-884248200, 0)}, TIMESTAMP());
  testCast(input, expected);
}

TEST_F(SparkCastExprTestAnsiOn, dateToTimestampTimezoneGap) {
  setTimezone("Asia/Hong_Kong");
  auto input = makeFlatVector<int32_t>({-10234}, DATE());
  auto expected =
      makeFlatVector<Timestamp>({Timestamp(-884248200, 0)}, TIMESTAMP());
  testCast(input, expected);
}

// Cast TIMESTAMP → TIMESTAMP_UTC: applies the session timezone offset so the
// local timestamp is preserved as a UTC epoch in TIMESTAMP_UTC.
TEST_F(SparkCastExprTestAnsiOff, timestampToTimestampUtc) {
  // No session timezone: identity cast.
  testCast(
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'000'000'000, 123), std::nullopt},
          TIMESTAMP()),
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'000'000'000, 123), std::nullopt},
          TIMESTAMP_UTC()));

  // America/Los_Angeles (PST = UTC-8): 2020-01-01 00:00:00 UTC
  // → local 2019-12-31 16:00:00 → stored as epoch 1577808000.
  setTimezone("America/Los_Angeles");
  testCast(
      makeFlatVector<Timestamp>({Timestamp(1'577'836'800, 0)}, TIMESTAMP()),
      makeFlatVector<Timestamp>(
          {Timestamp(1'577'808'000, 0)}, TIMESTAMP_UTC()));

  // Asia/Kolkata (IST = UTC+5:30): epoch 0 → local 05:30:00
  // → stored as epoch 19800.
  setTimezone("Asia/Kolkata");
  testCast(
      makeFlatVector<Timestamp>({Timestamp(0, 0)}, TIMESTAMP()),
      makeFlatVector<Timestamp>({Timestamp(19'800, 0)}, TIMESTAMP_UTC()));
}

TEST_F(SparkCastExprTestAnsiOn, timestampToTimestampUtc) {
  setTimezone("America/Los_Angeles");
  testCast(
      makeFlatVector<Timestamp>({Timestamp(1'577'836'800, 0)}, TIMESTAMP()),
      makeFlatVector<Timestamp>(
          {Timestamp(1'577'808'000, 0)}, TIMESTAMP_UTC()));
}

// Cast TIMESTAMP_UTC → TIMESTAMP: converts from the stored local timestamp
// epoch back to a UTC epoch using the session timezone.
TEST_F(SparkCastExprTestAnsiOff, timestampUtcToTimestamp) {
  // No session timezone: identity cast.
  testCast(
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'000'000'000, 123), std::nullopt},
          TIMESTAMP_UTC()),
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'000'000'000, 123), std::nullopt},
          TIMESTAMP()));

  // America/Los_Angeles (PST = UTC-8): stored epoch 1577808000
  // → local 2019-12-31 16:00:00 → UTC 2020-01-01 00:00:00 = epoch 1577836800.
  setTimezone("America/Los_Angeles");
  testCast(
      makeFlatVector<Timestamp>({Timestamp(1'577'808'000, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>({Timestamp(1'577'836'800, 0)}, TIMESTAMP()));

  // Asia/Kolkata (IST = UTC+5:30): stored epoch 19800
  // → local 05:30:00 → UTC 00:00:00 = epoch 0.
  setTimezone("Asia/Kolkata");
  testCast(
      makeFlatVector<Timestamp>({Timestamp(19'800, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>({Timestamp(0, 0)}, TIMESTAMP()));
}

TEST_F(SparkCastExprTestAnsiOn, timestampUtcToTimestamp) {
  setTimezone("America/Los_Angeles");
  testCast(
      makeFlatVector<Timestamp>({Timestamp(1'577'808'000, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>({Timestamp(1'577'836'800, 0)}, TIMESTAMP()));
}

// Verify that casting TIMESTAMP_UTC to TIMESTAMP in a timezone where the
// stored local time falls in a DST gap does not throw.
TEST_F(SparkCastExprTestAnsiOff, timestampUtcToTimestampDSTGap) {
  // 1941-12-25 in Hong Kong: clocks jumped from HKWT (UTC+8) to JST (UTC+9),
  // making midnight nonexistent. Spark adjusts to 00:30:00 JST, which is
  // 1941-12-24 15:30:00 UTC.
  setTimezone("Asia/Hong_Kong");
  testCast(
      makeFlatVector<Timestamp>({Timestamp(-884'217'600, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>({Timestamp(-884'248'200, 0)}, TIMESTAMP()));
}

TEST_F(SparkCastExprTestAnsiOn, timestampUtcToTimestampDSTGap) {
  setTimezone("Asia/Hong_Kong");
  testCast(
      makeFlatVector<Timestamp>({Timestamp(-884'217'600, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>({Timestamp(-884'248'200, 0)}, TIMESTAMP()));
}

TEST_F(SparkCastExprTestAnsiOn, varcharToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testVarcharToDecimal();

  // Under ANSI ON, invalid or overflowing inputs throw.

  // Overflows when parsing whole digits.
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {std::string(280, '9')},
      fmt::format(
          "Cannot cast VARCHAR '{}' to DECIMAL(38, 0). Value too large.",
          std::string(280, '9')));

  // Overflows when parsing fractional digits.
  const std::string fractionOverflow = std::string(36, '9') + '.' + "23456";
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 10),
      {fractionOverflow},
      fmt::format(
          "Cannot cast VARCHAR '{}' to DECIMAL(38, 10). Value too large.",
          fractionOverflow));

  const std::string fractionRoundUp = "0." + std::string(38, '9') + "6";
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 38),
      {fractionRoundUp},
      fmt::format(
          "Cannot cast VARCHAR '{}' to DECIMAL(38, 38). Value too large.",
          fractionRoundUp));

  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {"0.0444a"},
      "Cannot cast VARCHAR '0.0444a' to DECIMAL(38, 0). Value is not a number.");

  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {""},
      "Cannot cast VARCHAR '' to DECIMAL(38, 0). Value is not a number. Input is empty.");

  // Exponent > LongDecimalType::kMaxPrecision.
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {"1.23e67"},
      "Cannot cast VARCHAR '1.23e67' to DECIMAL(38, 0). Value too large.");

  // Forcing the scale to be zero overflows.
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {"20908.23e35"},
      "Cannot cast VARCHAR '20908.23e35' to DECIMAL(38, 0). Value too large.");

  // Rescale overflows.
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 38),
      {"111111111111111111.23"},
      "Cannot cast VARCHAR '111111111111111111.23' to DECIMAL(38, 38). Value too large.");

  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {"23e-5d"},
      "Cannot cast VARCHAR '23e-5d' to DECIMAL(38, 0). Value is not a number. Non-digit character is not allowed in the exponent part.");

  // Whitespaces.
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {"1. 23"},
      "Cannot cast VARCHAR '1. 23' to DECIMAL(38, 0). Value is not a number.");
  // Interior whitespace stays invalid; leading/trailing cases are valid and
  // covered in testVarcharToDecimal().
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {"-3E+ 2"},
      "Cannot cast VARCHAR '-3E+ 2' to DECIMAL(12, 2). Value is not a number. Non-digit character is not allowed in the exponent part.");

  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {"-3E+2.1"},
      "Cannot cast VARCHAR '-3E+2.1' to DECIMAL(12, 2). Value is not a number. Non-digit character is not allowed in the exponent part.");

  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {"-3E+"},
      "Cannot cast VARCHAR '-3E+' to DECIMAL(12, 2). Value is not a number. The exponent part only contains sign.");

  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {"-3E-"},
      "Cannot cast VARCHAR '-3E-' to DECIMAL(12, 2). Value is not a number. The exponent part only contains sign.");

  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {"9e"},
      "Cannot cast VARCHAR '9e' to DECIMAL(12, 2). Value is not a number. The exponent part is empty.");

  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {"09{xi+yD"},
      "Cannot cast VARCHAR '09{xi+yD' to DECIMAL(12, 2). Value is not a number. Chars are invalid.");
}

TEST_F(SparkCastExprTestAnsiOn, integralToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testIntegralToDecimal<int8_t>();
  testIntegralToDecimal<int16_t>();
  testIntegralToDecimal<int32_t>();
  testIntegralToDecimal<int64_t>();

  // Under ANSI ON, inputs that overflow the target precision/scale throw.
  // The value does not fit in the allowed integer digits (precision - scale)
  // of the target.
  auto testOverflowThrow = [&]<typename T>() {
    testThrow<T>(
        CppToType<T>::create(),
        DECIMAL(3, 1),
        {std::numeric_limits<T>::min()},
        fmt::format(
            "Cannot cast {} '{}' to DECIMAL(3, 1)",
            CppToType<T>::name,
            std::to_string(std::numeric_limits<T>::min())));
    testThrow<T>(
        CppToType<T>::create(),
        DECIMAL(17, 16),
        {-100},
        fmt::format(
            "Cannot cast {} '-100' to DECIMAL(17, 16)", CppToType<T>::name));
    testThrow<T>(
        CppToType<T>::create(),
        DECIMAL(17, 16),
        {100},
        fmt::format(
            "Cannot cast {} '100' to DECIMAL(17, 16)", CppToType<T>::name));
  };
  testOverflowThrow.operator()<int8_t>();
  testOverflowThrow.operator()<int16_t>();
  testOverflowThrow.operator()<int32_t>();
  testOverflowThrow.operator()<int64_t>();
}

TEST_F(SparkCastExprTestAnsiOn, decimalToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testDecimalToDecimal();

  // Under ANSI ON, values that overflow the target precision/scale throw.
  auto testOverflowThrow = [&]() {
    const auto longFlat = makeNullableFlatVector<int128_t>(
        {-20'000, -1'000'000, 10'000, std::nullopt}, DECIMAL(20, 3));
    const auto expectedShort = makeNullableFlatVector<int64_t>(
        {-200'000, std::nullopt, 100'000, std::nullopt}, DECIMAL(6, 4));
    VELOX_ASSERT_THROW(
        testCast(longFlat, expectedShort),
        "Cannot cast DECIMAL '-1000.000' to DECIMAL(6, 4)");

    VELOX_ASSERT_THROW(
        testCast(
            makeNullableFlatVector<int128_t>(
                {DecimalUtil::kLongDecimalMax}, DECIMAL(38, 0)),
            makeNullableFlatVector<int128_t>({0}, DECIMAL(38, 1))),
        "Cannot cast DECIMAL '99999999999999999999999999999999999999' to DECIMAL(38, 1)");
    VELOX_ASSERT_THROW(
        testCast(
            makeNullableFlatVector<int128_t>(
                {DecimalUtil::kLongDecimalMin}, DECIMAL(38, 0)),
            makeNullableFlatVector<int128_t>({0}, DECIMAL(38, 1))),
        "Cannot cast DECIMAL '-99999999999999999999999999999999999999' to DECIMAL(38, 1)");
  };
  testOverflowThrow();
}

TEST_F(SparkCastExprTestAnsiOn, boolToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testBoolToDecimal();

  // Under ANSI ON, true overflows a target with no integer digits
  // (precision == scale), because 1 cannot be represented there.
  testThrow<bool>(
      BOOLEAN(),
      DECIMAL(1, 1),
      {true},
      "Cannot cast BOOLEAN 'true' to DECIMAL(1, 1)");
  testThrow<bool>(
      BOOLEAN(),
      DECIMAL(38, 38),
      {true},
      "Cannot cast BOOLEAN 'true' to DECIMAL(38, 38)");
}

TEST_F(SparkCastExprTestAnsiOn, doubleToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testDoubleToDecimal();

  // Under ANSI ON, inputs that overflow the target precision/scale throw.
  // The error message embeds the input value, whose float-to-string form is
  // toolchain-dependent, so assert only the stable suffix.
  testThrow<double>(
      DOUBLE(),
      DECIMAL(10, 2),
      {9999999999999999999999.99},
      "to DECIMAL(10, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(10, 2),
      {static_cast<double>(
          static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1)},
      "to DECIMAL(10, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(10, 2),
      {static_cast<double>(
          static_cast<int128_t>(std::numeric_limits<int64_t>::min()) - 1)},
      "to DECIMAL(10, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(20, 2),
      {static_cast<double>(DecimalUtil::kLongDecimalMax)},
      "to DECIMAL(20, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(20, 2),
      {static_cast<double>(DecimalUtil::kLongDecimalMin)},
      "to DECIMAL(20, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(38, 2),
      {std::numeric_limits<double>::max()},
      "to DECIMAL(38, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(38, 2),
      {std::numeric_limits<double>::lowest()},
      "to DECIMAL(38, 2). Result overflows.");

  // Under ANSI ON, non-finite inputs throw.
  testThrow<double>(
      DOUBLE(),
      DECIMAL(38, 2),
      {INFINITY},
      "to DECIMAL(38, 2). The input value should be finite.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(38, 2),
      {NAN},
      "to DECIMAL(38, 2). The input value should be finite.");
}

TEST_F(SparkCastExprTestAnsiOn, realToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testRealToDecimal();

  // Under ANSI ON, inputs that overflow the target precision/scale throw.
  // The error message embeds the input value, whose float-to-string form is
  // toolchain-dependent, so assert only the stable suffix.
  testThrow<float>(
      REAL(), DECIMAL(10, 2), {9999999999999999999999.99}, "Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(10, 2),
      {static_cast<float>(
          static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1)},
      "to DECIMAL(10, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(10, 2),
      {static_cast<float>(
          static_cast<int128_t>(std::numeric_limits<int64_t>::min()) - 1)},
      "to DECIMAL(10, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(20, 2),
      {static_cast<float>(DecimalUtil::kLongDecimalMax)},
      "to DECIMAL(20, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(20, 2),
      {static_cast<float>(DecimalUtil::kLongDecimalMin)},
      "to DECIMAL(20, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(38, 2),
      {std::numeric_limits<float>::max()},
      "to DECIMAL(38, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(38, 2),
      {std::numeric_limits<float>::lowest()},
      "to DECIMAL(38, 2). Result overflows.");

  // Under ANSI ON, non-finite inputs throw.
  testThrow<float>(
      REAL(),
      DECIMAL(38, 2),
      {INFINITY},
      "to DECIMAL(38, 2). The input value should be finite.");
  testThrow<float>(
      REAL(),
      DECIMAL(38, 2),
      {NAN},
      "to DECIMAL(38, 2). The input value should be finite.");
}

TEST_F(SparkCastExprTestAnsiOff, decimalToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testDecimalToDecimal();

  // Under ANSI OFF, values that overflow the target precision/scale return
  // NULL instead of throwing.
  auto testOverflowNull = [&]() {
    const auto longFlat = makeNullableFlatVector<int128_t>(
        {-20'000, -1'000'000, 10'000, std::nullopt}, DECIMAL(20, 3));
    const auto expectedShort = makeNullableFlatVector<int64_t>(
        {-200'000, std::nullopt, 100'000, std::nullopt}, DECIMAL(6, 4));
    testCast(longFlat, expectedShort);

    testCast(
        makeNullableFlatVector<int128_t>(
            {DecimalUtil::kLongDecimalMax}, DECIMAL(38, 0)),
        makeNullableFlatVector<int128_t>({std::nullopt}, DECIMAL(38, 1)));
    testCast(
        makeNullableFlatVector<int128_t>(
            {DecimalUtil::kLongDecimalMin}, DECIMAL(38, 0)),
        makeNullableFlatVector<int128_t>({std::nullopt}, DECIMAL(38, 1)));
  };
  testOverflowNull();
}

TEST_F(SparkCastExprTestAnsiOff, varcharToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testVarcharToDecimal();

  // Under ANSI OFF, the same invalid or overflowing inputs return NULL instead
  // of throwing.

  // Overflows when parsing whole digits.
  testCast<std::string, int128_t>(
      "decimal(38, 0)",
      {std::string(280, '9')},
      {std::nullopt},
      VARCHAR(),
      DECIMAL(38, 0));

  // Overflows when parsing fractional digits.
  const std::string fractionOverflow = std::string(36, '9') + '.' + "23456";
  testCast<std::string, int128_t>(
      "decimal(38, 10)",
      {fractionOverflow},
      {std::nullopt},
      VARCHAR(),
      DECIMAL(38, 10));

  const std::string fractionRoundUp = "0." + std::string(38, '9') + "6";
  testCast<std::string, int128_t>(
      "decimal(38, 38)",
      {fractionRoundUp},
      {std::nullopt},
      VARCHAR(),
      DECIMAL(38, 38));

  testCast<std::string, int128_t>(
      "decimal(38, 0)", {"0.0444a"}, {std::nullopt}, VARCHAR(), DECIMAL(38, 0));

  testCast<std::string, int128_t>(
      "decimal(38, 0)", {""}, {std::nullopt}, VARCHAR(), DECIMAL(38, 0));

  // Exponent > LongDecimalType::kMaxPrecision.
  testCast<std::string, int128_t>(
      "decimal(38, 0)", {"1.23e67"}, {std::nullopt}, VARCHAR(), DECIMAL(38, 0));

  // Forcing the scale to be zero overflows.
  testCast<std::string, int128_t>(
      "decimal(38, 0)",
      {"20908.23e35"},
      {std::nullopt},
      VARCHAR(),
      DECIMAL(38, 0));

  // Rescale overflows.
  testCast<std::string, int128_t>(
      "decimal(38, 38)",
      {"111111111111111111.23"},
      {std::nullopt},
      VARCHAR(),
      DECIMAL(38, 38));

  testCast<std::string, int128_t>(
      "decimal(38, 0)", {"23e-5d"}, {std::nullopt}, VARCHAR(), DECIMAL(38, 0));

  // Interior whitespace stays invalid; leading/trailing cases are valid and
  // covered in testVarcharToDecimal().
  testCast<std::string, int128_t>(
      "decimal(38, 0)", {"1. 23"}, {std::nullopt}, VARCHAR(), DECIMAL(38, 0));
  testCast<std::string, int64_t>(
      "decimal(12, 2)", {"-3E+ 2"}, {std::nullopt}, VARCHAR(), DECIMAL(12, 2));

  testCast<std::string, int64_t>(
      "decimal(12, 2)", {"-3E+2.1"}, {std::nullopt}, VARCHAR(), DECIMAL(12, 2));

  testCast<std::string, int64_t>(
      "decimal(12, 2)", {"-3E+"}, {std::nullopt}, VARCHAR(), DECIMAL(12, 2));

  testCast<std::string, int64_t>(
      "decimal(12, 2)", {"-3E-"}, {std::nullopt}, VARCHAR(), DECIMAL(12, 2));

  testCast<std::string, int64_t>(
      "decimal(12, 2)", {"9e"}, {std::nullopt}, VARCHAR(), DECIMAL(12, 2));

  testCast<std::string, int64_t>(
      "decimal(12, 2)",
      {"09{xi+yD"},
      {std::nullopt},
      VARCHAR(),
      DECIMAL(12, 2));
}

TEST_F(SparkCastExprTestAnsiOff, integralToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testIntegralToDecimal<int8_t>();
  testIntegralToDecimal<int16_t>();
  testIntegralToDecimal<int32_t>();
  testIntegralToDecimal<int64_t>();

  // Under ANSI OFF, the same overflowing inputs return NULL instead of
  // throwing.
  auto testOverflowNull = [&]<typename T>() {
    testCast<T, int64_t>(
        CppToType<T>::create(),
        DECIMAL(3, 1),
        {std::numeric_limits<T>::min()},
        {std::nullopt});
    testCast<T, int64_t>(
        CppToType<T>::create(), DECIMAL(17, 16), {-100}, {std::nullopt});
    testCast<T, int64_t>(
        CppToType<T>::create(), DECIMAL(17, 16), {100}, {std::nullopt});
  };
  testOverflowNull.operator()<int8_t>();
  testOverflowNull.operator()<int16_t>();
  testOverflowNull.operator()<int32_t>();
  testOverflowNull.operator()<int64_t>();
}

TEST_F(SparkCastExprTestAnsiOff, boolToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testBoolToDecimal();

  // Under ANSI OFF, the same overflowing inputs return NULL instead of
  // throwing.
  testCast<bool, int64_t>(BOOLEAN(), DECIMAL(1, 1), {true}, {std::nullopt});
  testCast<bool, int128_t>(BOOLEAN(), DECIMAL(38, 38), {true}, {std::nullopt});
}

TEST_F(SparkCastExprTestAnsiOff, doubleToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testDoubleToDecimal();

  // Under ANSI OFF, overflowing inputs return NULL instead of throwing.
  auto testOverflowNull = [&](const TypePtr& toType, double value) {
    testCast<double, int128_t>(DOUBLE(), toType, {value}, {std::nullopt});
  };
  testOverflowNull(
      DECIMAL(20, 2), static_cast<double>(DecimalUtil::kLongDecimalMax));
  testOverflowNull(
      DECIMAL(20, 2), static_cast<double>(DecimalUtil::kLongDecimalMin));
  testOverflowNull(DECIMAL(38, 2), std::numeric_limits<double>::max());
  testOverflowNull(DECIMAL(38, 2), std::numeric_limits<double>::lowest());
  testCast<double, int64_t>(
      DOUBLE(), DECIMAL(10, 2), {9999999999999999999999.99}, {std::nullopt});

  // Under ANSI OFF, non-finite inputs return NULL.
  testCast<double, int128_t>(
      DOUBLE(), DECIMAL(38, 2), {INFINITY}, {std::nullopt});
  testCast<double, int128_t>(DOUBLE(), DECIMAL(38, 2), {NAN}, {std::nullopt});
}

TEST_F(SparkCastExprTestAnsiOff, realToDecimal) {
  // Regular cases produce the same results regardless of ANSI mode.
  testRealToDecimal();

  // Under ANSI OFF, overflowing inputs return NULL instead of throwing.
  auto testOverflowNull = [&](const TypePtr& toType, float value) {
    testCast<float, int128_t>(REAL(), toType, {value}, {std::nullopt});
  };
  testOverflowNull(
      DECIMAL(20, 2), static_cast<float>(DecimalUtil::kLongDecimalMax));
  testOverflowNull(
      DECIMAL(20, 2), static_cast<float>(DecimalUtil::kLongDecimalMin));
  testOverflowNull(DECIMAL(38, 2), std::numeric_limits<float>::max());
  testOverflowNull(DECIMAL(38, 2), std::numeric_limits<float>::lowest());
  testCast<float, int64_t>(
      REAL(), DECIMAL(10, 2), {9999999999999999999999.99}, {std::nullopt});

  // Under ANSI OFF, non-finite inputs return NULL.
  testCast<float, int128_t>(REAL(), DECIMAL(38, 2), {INFINITY}, {std::nullopt});
  testCast<float, int128_t>(REAL(), DECIMAL(38, 2), {NAN}, {std::nullopt});
}

TEST_F(SparkCastExprTestAnsiOn, castNumericToIntegralOverflow) {
  // Casts that overflow the target integral type throw under ANSI mode.
  testThrow<int32_t>(
      INTEGER(), TINYINT(), {256}, "Cannot cast INTEGER '256' to TINYINT");
  testThrow<int64_t>(
      BIGINT(),
      SMALLINT(),
      {100000},
      "Cannot cast BIGINT '100000' to SMALLINT");
  testThrow<double>(DOUBLE(), INTEGER(), {3.0e10}, "Cannot cast DOUBLE");
  testThrow<double>(DOUBLE(), BIGINT(), {1.0e20}, "Cannot cast DOUBLE");
  testThrow<int32_t>(
      INTEGER(), TINYINT(), {-200}, "Cannot cast INTEGER '-200' to TINYINT");
  testThrow<int64_t>(
      BIGINT(),
      SMALLINT(),
      {-50000},
      "Cannot cast BIGINT '-50000' to SMALLINT");

  // In-range values still cast successfully under ANSI mode.
  testCast<int32_t, int8_t>("tinyint", {127}, {127});
  testCast<int32_t, int8_t>("tinyint", {-128}, {-128});
}

TEST_F(SparkCastExprTestAnsiOn, castFloatToIntegralNaN) {
  // NaN cannot be cast to an integral value under ANSI mode.
  testThrow<float>(
      REAL(),
      INTEGER(),
      {std::numeric_limits<float>::quiet_NaN()},
      "Cannot cast NaN to an integral value");
  testThrow<double>(
      DOUBLE(),
      BIGINT(),
      {std::numeric_limits<double>::quiet_NaN()},
      "Cannot cast NaN to an integral value");
}

TEST_F(SparkCastExprTestAnsiOn, castFloatToIntegralInfinity) {
  // Infinity overflows the target integral type under ANSI mode.
  testThrow<double>(
      DOUBLE(),
      INTEGER(),
      {std::numeric_limits<double>::infinity()},
      "Cannot cast DOUBLE");
  testThrow<double>(
      DOUBLE(),
      INTEGER(),
      {-std::numeric_limits<double>::infinity()},
      "Cannot cast DOUBLE");
}

TEST_F(SparkCastExprTestAnsiOn, tryCastNumericToIntegralOverflow) {
  // try_cast returns null on overflow regardless of the ANSI mode setting.
  testTryCast<int32_t, int8_t>("tinyint", {256}, {std::nullopt});
  testTryCast<float, int32_t>("integer", {3.0e10f}, {std::nullopt});
}

TEST_F(SparkCastExprTestAnsiOn, castDecimalToIntegralOverflow) {
  // Casts that overflow the target integral type throw under ANSI mode.
  testThrow<int64_t>(
      DECIMAL(9, 0),
      SMALLINT(),
      {999'999'999},
      "Cannot cast DECIMAL(9, 0) '999999999' to SMALLINT. Out of bounds.");
  testThrow<int64_t>(
      DECIMAL(3, 0),
      TINYINT(),
      {-129},
      "Cannot cast DECIMAL(3, 0) '-129' to TINYINT. Out of bounds.");
  testThrow<int64_t>(
      DECIMAL(10, 0),
      INTEGER(),
      {2'147'483'648},
      "Cannot cast DECIMAL(10, 0) '2147483648' to INTEGER. Out of bounds.");
  testThrow<int128_t>(
      DECIMAL(19, 0),
      BIGINT(),
      {static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1},
      "Cannot cast DECIMAL(19, 0) '9223372036854775808' to BIGINT. Out of bounds.");
  testThrow<int128_t>(
      DECIMAL(20, 0),
      BIGINT(),
      {static_cast<int128_t>(std::numeric_limits<int64_t>::min()) - 1},
      "Cannot cast DECIMAL(20, 0) '-9223372036854775809' to BIGINT. Out of bounds.");

  // Scaled values are truncated toward zero before the range check.
  testThrow<int64_t>(
      DECIMAL(7, 2),
      SMALLINT(),
      {3'276'800},
      "Cannot cast DECIMAL(7, 2) '32768.00' to SMALLINT. Out of bounds.");
  testThrow<int128_t>(
      DECIMAL(20, 2),
      TINYINT(),
      {12'800},
      "Cannot cast DECIMAL(20, 2) '128.00' to TINYINT. Out of bounds.");
  testCast(
      makeFlatVector<int64_t>({3'276'799, -3'276'899}, DECIMAL(7, 2)),
      makeFlatVector<int16_t>({32'767, -32'768}));
  testCast(
      makeFlatVector<int128_t>({12'799, -12'899}, DECIMAL(20, 2)),
      makeFlatVector<int8_t>({127, -128}));

  // Precision > 18: Velox truncates the exact value, so 127.999999999999999999
  // casts to 127. Spark converts it to DOUBLE first, which rounds to 128.0 and
  // throws. See the note in conversion.rst.
  const int128_t kScale18 = 1'000'000'000'000'000'000;
  testCast(
      makeFlatVector<int128_t>(
          {128 * kScale18 - 1, -129 * kScale18 + 1}, DECIMAL(21, 18)),
      makeFlatVector<int8_t>({127, -128}));
}

TEST_F(SparkCastExprTestAnsiOn, tryCastDecimalToIntegralOverflow) {
  // try_cast returns null on overflow and truncates in-range values.
  testTryCast<int64_t, int16_t>(
      "smallint",
      {999'999'999, 3'276'800, 3'276'799},
      {std::nullopt, std::nullopt, 32'767},
      DECIMAL(9, 2));
  testTryCast<int128_t, int64_t>(
      "bigint",
      {static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1},
      {std::nullopt},
      DECIMAL(19, 0));
}

TEST_F(SparkCastExprTest, ansiCastModeDecimalToIntegralOverflow) {
  setAnsiSupport(false);

  VELOX_ASSERT_THROW(
      evaluateCastModeSpecialForm(
          kSparkAnsiCast,
          SMALLINT(),
          makeFlatVector<int64_t>({999'999'999}, DECIMAL(9, 0))),
      "Cannot cast DECIMAL(9, 0) '999999999' to SMALLINT. Out of bounds.");
}

TEST_F(SparkCastExprTest, doubleToRealOutOfRange) {
  // try_cast narrows double to float like Spark's Java (float) cast: it rounds
  // to the nearest float, so out-of-range values become +/-Infinity instead
  // of NULL. Values less than half an ulp above FLT_MAX round to FLT_MAX.
  const auto doubleInfinity = std::numeric_limits<double>::infinity();
  const auto doubleNan = std::numeric_limits<double>::quiet_NaN();
  const auto floatMax = std::numeric_limits<float>::max();
  // FLT_MAX plus half an ulp; ties round to even, which is Infinity.
  const double halfUlpAboveFloatMax = 3.4028235677973366E38;
  const std::vector<std::optional<double>> input = {
      1.7E308,
      -1.7E308,
      3.5E38,
      3.4028235E38,
      -3.4028235E38,
      3.4028235677973362E38,
      halfUlpAboveFloatMax,
      -halfUlpAboveFloatMax,
      doubleInfinity,
      -doubleInfinity,
      doubleNan,
      1.5};
  const std::vector<std::optional<float>> expected = {
      kInf,
      -kInf,
      kInf,
      floatMax,
      -floatMax,
      floatMax,
      kInf,
      -kInf,
      kInf,
      -kInf,
      kNan,
      1.5f};

  testTryCast<double, float>("real", input, expected);
}

TEST_F(SparkCastExprTestAnsiOff, castDecimalToIntegralOverflow) {
  // Casts that overflow the target integral type wrap when ANSI mode is
  // disabled.
  testCast<int64_t, int16_t>(
      "smallint", {999'999'999}, {-13'825}, DECIMAL(9, 0));
  testCast<int64_t, int16_t>("smallint", {3'276'800}, {-32'768}, DECIMAL(7, 2));
}

TEST_F(SparkCastExprTestAnsiOff, castNumericToIntegralOverflow) {
  // Casts that overflow the target integral type wrap or saturate when ANSI
  // mode is disabled.
  testCast<int32_t, int8_t>("tinyint", {256}, {static_cast<int8_t>(256)});
  testCast<int64_t, int16_t>(
      "smallint", {100000}, {static_cast<int16_t>(100000)});
  testCast<double, int32_t>(
      "integer", {3.0e10}, {std::numeric_limits<int32_t>::max()});

  testCast(
      makeFlatVector<double>({0x1p63, std::nextafter(0x1p63, 0.0), -0x1p63}),
      makeFlatVector<int64_t>(
          {std::numeric_limits<int64_t>::max(),
           std::numeric_limits<int64_t>::max() - 1'023,
           std::numeric_limits<int64_t>::min()}),
      /*isTryCast=*/false);
  testCast(
      makeFlatVector<float>({0x1p63f}),
      makeFlatVector<int64_t>({std::numeric_limits<int64_t>::max()}),
      /*isTryCast=*/false);
  testCast(
      makeFlatVector<float>({0x1p31f}),
      makeFlatVector<int32_t>({std::numeric_limits<int32_t>::max()}),
      /*isTryCast=*/false);
  // Spark saturates to INT32_MAX before narrowing to TINYINT or SMALLINT,
  // so both casts retain the low bits and produce -1.
  testCast(
      makeFlatVector<float>({0x1p31f}),
      makeFlatVector<int8_t>({-1}),
      /*isTryCast=*/false);
  testCast(
      makeFlatVector<float>({0x1p31f}),
      makeFlatVector<int16_t>({-1}),
      /*isTryCast=*/false);
}

TEST_F(SparkCastExprTestAnsiOff, tryCastFloatToIntegralSaturation) {
  // Spark try_cast for float/double to integral saturates when the value
  // equals the target type's limit after floating-point rounding, and returns
  // null when the value clearly exceeds the target type's range.

  // Values at the double-rounded limit saturate to min/max.
  testTryCast<float, int64_t>(
      "bigint", {9.223372E18f}, {std::numeric_limits<int64_t>::max()});
  testTryCast<float, int64_t>(
      "bigint", {-9.223372E18f}, {std::numeric_limits<int64_t>::min()});
  testTryCast<double, int64_t>(
      "bigint", {9.223372036854776E18}, {std::numeric_limits<int64_t>::max()});
  testTryCast<double, int64_t>(
      "bigint", {-9.223372036854776E18}, {std::numeric_limits<int64_t>::min()});
  testTryCast<double, int32_t>(
      "integer", {2147483647.9}, {std::numeric_limits<int32_t>::max()});
  testTryCast<double, int32_t>(
      "integer", {-2147483648.9}, {std::numeric_limits<int32_t>::min()});

  // Values beyond the range return null.
  testTryCast<double, int32_t>("integer", {3.0e10}, {std::nullopt});
  testTryCast<float, int64_t>("bigint", {1.0e20f}, {std::nullopt});
  testTryCast<float, int8_t>("tinyint", {3.0e9f}, {std::nullopt});
  testTryCast<float, int16_t>("smallint", {1.0e6f}, {std::nullopt});
  testTryCast<double, int8_t>("tinyint", {-200.0}, {std::nullopt});
  testTryCast<float, int64_t>(
      "bigint", {std::numeric_limits<float>::quiet_NaN()}, {std::nullopt});

  // In-range values truncate toward zero.
  testTryCast<float, int8_t>("tinyint", {100.5f}, {100});
  testTryCast<double, int64_t>("bigint", {42.7}, {42});
}

TEST_F(SparkCastExprTestAnsiOff, stringToRealDoubleValidFormats) {
  // Valid inputs parse identically whether ANSI mode is on or off.
  testStringToRealDoubleValidFormats();
}

TEST_F(SparkCastExprTestAnsiOff, stringToRealDoubleInvalidReturnsNull) {
  // Invalid format strings return NULL in legacy (ANSI off) mode. Empty and
  // whitespace-only strings (trimmed to empty) return NULL as well.
  for (const auto& value : invalidStringToRealDoubleInputs()) {
    SCOPED_TRACE(value);
    testCast<std::string, float>("real", {value}, {std::nullopt});
    testCast<std::string, double>("double", {value}, {std::nullopt});
  }
  for (const auto& value : {"", "   ", "\t\n"}) {
    SCOPED_TRACE(value);
    testCast<std::string, float>("real", {value}, {std::nullopt});
    testCast<std::string, double>("double", {value}, {std::nullopt});
  }
}
} // namespace
} // namespace facebook::velox::test
