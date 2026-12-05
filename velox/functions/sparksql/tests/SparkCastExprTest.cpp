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
#include <cmath>
#include "velox/core/Expressions.h"
#include "velox/core/QueryConfig.h"
#include "velox/functions/prestosql/tests/CastBaseTest.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/registration/Register.h"
#include "velox/parse/TypeResolver.h"

using namespace facebook::velox;
using facebook::velox::functions::sparksql::SparkQueryConfig;

namespace facebook::velox::test {
namespace {

constexpr std::string_view kSparkAnsiCast{"spark_ansi_cast"};
constexpr std::string_view kSparkLegacyCast{"spark_legacy_cast"};

// Checks casts in every Spark cast mode. Spark has three cast behaviors:
// legacy, ANSI and 'try_cast'. 'cast' follows the session ANSI value, while
// 'spark_ansi_cast', 'spark_legacy_cast' and 'try_cast' ignore it. Pairs that
// do not support ANSI casts fall back to legacy casts in ANSI mode.
class SparkCastExprTest : public functions::test::CastBaseTest {
 protected:
  static void SetUpTestCase() {
    parse::registerTypeResolver();
    functions::sparksql::registerFunctions("");
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Sets the session ANSI value and keeps the other session values, such as
  // the time zone.
  void setAnsiSupport(bool value) {
    auto values = queryCtx_->queryConfig().rawConfigsCopy();
    values[SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled)] =
        std::to_string(value);
    queryCtx_->testingOverrideConfigUnsafe(std::move(values));
  }

  // Evaluates the cast special form 'castName', such as 'spark_ansi_cast', on
  // a flat 'input'.
  VectorPtr evaluateCastModeSpecialForm(
      std::string_view castName,
      const TypePtr& toType,
      const VectorPtr& input) {
    auto inputField =
        std::make_shared<const core::FieldAccessTypedExpr>(input->type(), "c0");
    auto cast = std::make_shared<const core::CallTypedExpr>(
        toType,
        std::vector<core::TypedExprPtr>{inputField},
        std::string(castName));
    return evaluate(cast, makeRowVector({input}));
  }

  // Casts 'input' in every Spark cast mode. Legacy casts, which are 'cast'
  // with ANSI off and 'spark_legacy_cast', must return 'legacy'. ANSI casts,
  // which are 'cast' with ANSI on and 'spark_ansi_cast', must return 'ansi'.
  // 'try_cast' must return 'tryCast'. 'try_cast', 'spark_ansi_cast' and
  // 'spark_legacy_cast' run under both session ANSI values, since they must
  // ignore it.
  void testAllModes(
      const VectorPtr& input,
      const VectorPtr& legacy,
      const VectorPtr& ansi,
      const VectorPtr& tryCast) {
    for (const bool ansiEnabled : {false, true}) {
      SCOPED_TRACE(fmt::format("ANSI {}", ansiEnabled ? "on" : "off"));
      setAnsiSupport(ansiEnabled);
      testCast(input, ansiEnabled ? ansi : legacy, /*isTryCast=*/false);
      testCast(input, tryCast, /*isTryCast=*/true);
      assertEqualVectors(
          ansi,
          evaluateCastModeSpecialForm(kSparkAnsiCast, ansi->type(), input));
      assertEqualVectors(
          legacy,
          evaluateCastModeSpecialForm(kSparkLegacyCast, legacy->type(), input));
    }
  }

  // Same as above, except that ANSI casts must fail with 'ansiError'.
  void testAllModes(
      const VectorPtr& input,
      const VectorPtr& legacy,
      const std::string& ansiError,
      const VectorPtr& tryCast) {
    const auto& toType = legacy->type();
    for (const bool ansiEnabled : {false, true}) {
      SCOPED_TRACE(fmt::format("ANSI {}", ansiEnabled ? "on" : "off"));
      setAnsiSupport(ansiEnabled);
      if (ansiEnabled) {
        VELOX_ASSERT_USER_THROW(
            evaluateCast(input->type(), toType, makeRowVector({input})),
            ansiError);
      } else {
        testCast(input, legacy, /*isTryCast=*/false);
      }
      testCast(input, tryCast, /*isTryCast=*/true);
      VELOX_ASSERT_USER_THROW(
          evaluateCastModeSpecialForm(kSparkAnsiCast, toType, input),
          ansiError);
      assertEqualVectors(
          legacy, evaluateCastModeSpecialForm(kSparkLegacyCast, toType, input));
    }
  }

  // Same as above, except that legacy casts must fail with 'error' as well.
  void testAllModes(
      const VectorPtr& input,
      const std::string& error,
      const VectorPtr& tryCast) {
    const auto& toType = tryCast->type();
    const auto data = makeRowVector({input});
    for (const bool ansiEnabled : {false, true}) {
      SCOPED_TRACE(fmt::format("ANSI {}", ansiEnabled ? "on" : "off"));
      setAnsiSupport(ansiEnabled);
      VELOX_ASSERT_USER_THROW(evaluateCast(input->type(), toType, data), error);
      testCast(input, tryCast, /*isTryCast=*/true);
      VELOX_ASSERT_USER_THROW(
          evaluateCastModeSpecialForm(kSparkAnsiCast, toType, input), error);
      VELOX_ASSERT_USER_THROW(
          evaluateCastModeSpecialForm(kSparkLegacyCast, toType, input), error);
    }
  }

  // Casts 'input' in every Spark cast mode, all of which must return
  // 'expected'.
  void testAllModes(const VectorPtr& input, const VectorPtr& expected) {
    testAllModes(input, expected, expected, expected);
  }

  // Returns a string of 'numZeros' zeros, used to build long decimal values.
  static std::string zeros(uint32_t numZeros) {
    return std::string(numZeros, '0');
  }

  // Max days since the epoch whose microseconds fit in int64, the
  // TIMESTAMP_UTC range. Matches the bound in SparkCastHooks.cpp.
  static constexpr int64_t kMaxTimestampUtcDays = 106'751'991;

  // Casts short and long decimals to the floating-point type 'T', which gives
  // the same result in all modes.
  template <typename T>
  void testDecimalToFloatCasts() {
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
    testAllModes(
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
    testAllModes(
        longFlat,
        makeNullableFlatVector<T>(
            {-1e33, 0, 1e33, 1.2089258196146293E19, std::nullopt}));

    testAllModes(
        makeNullableFlatVector<int128_t>(
            {HugeInt::build(0, 299'250'000)}, DECIMAL(20, 4)),
        makeNullableFlatVector<T>({29'925.0}));

    for (int scale = 0; scale <= 18; ++scale) {
      int64_t unscaledValue = 123'456'789'123'456'789l;
      const int precision = 18;
      auto expect = boost::multiprecision::cpp_dec_float_50(
          DecimalUtil::toString(unscaledValue, DECIMAL(precision, scale)));
      testAllModes(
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
      testAllModes(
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
      testAllModes(
          makeNullableFlatVector<int128_t>(
              {unscaledValue}, DECIMAL(precision, scale)),
          makeNullableFlatVector<T>({expect.convert_to<T>()}));
    }
  }

  // Casts out-of-range and non-finite values of the floating-point type 'T' to
  // decimals.
  template <typename T>
  void testFloatToDecimalFailures() {
    // Legacy casts and 'try_cast' return NULL for values that overflow the
    // target precision and scale, and ANSI casts throw. The error message
    // embeds the input value, whose float-to-string form is
    // toolchain-dependent, so assert only the stable suffix.
    auto testOverflow = [&](T value, const TypePtr& decimalType) {
      const auto nulls = BaseVector::createNullConstant(decimalType, 1, pool());
      testAllModes(
          makeFlatVector<T>({value}),
          nulls,
          fmt::format("to {}. Result overflows.", decimalType->toString()),
          nulls);
    };
    testOverflow(9'999'999'999'999'999'999'999.99, DECIMAL(10, 2));
    testOverflow(
        static_cast<T>(
            static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1),
        DECIMAL(10, 2));
    testOverflow(
        static_cast<T>(
            static_cast<int128_t>(std::numeric_limits<int64_t>::min()) - 1),
        DECIMAL(10, 2));
    testOverflow(static_cast<T>(DecimalUtil::kLongDecimalMax), DECIMAL(20, 2));
    testOverflow(static_cast<T>(DecimalUtil::kLongDecimalMin), DECIMAL(20, 2));
    testOverflow(std::numeric_limits<T>::max(), DECIMAL(38, 2));
    testOverflow(std::numeric_limits<T>::lowest(), DECIMAL(38, 2));

    // ANSI casts throw for non-finite values, while Spark returns NULL. See
    // the note in conversion.rst.
    for (const T value :
         {std::numeric_limits<T>::infinity(),
          std::numeric_limits<T>::quiet_NaN()}) {
      const auto nulls =
          BaseVector::createNullConstant(DECIMAL(38, 2), 1, pool());
      testAllModes(
          makeFlatVector<T>({value}),
          nulls,
          "to DECIMAL(38, 2). The input value should be finite.",
          nulls);
    }
  }
};

TEST_F(SparkCastExprTest, boolToDecimal) {
  const auto input =
      makeFlatVector<bool>({true, false, false, true, true, true, false});
  testAllModes(
      input,
      makeFlatVector<int64_t>({100, 0, 0, 100, 100, 100, 0}, DECIMAL(6, 2)));
  testAllModes(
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
  testAllModes(
      makeFlatVector<bool>({false}),
      makeFlatVector<int64_t>({0}, DECIMAL(1, 1)));
  testAllModes(
      makeFlatVector<bool>({false}),
      makeFlatVector<int128_t>({0}, DECIMAL(38, 38)));

  // True overflows a target with no integer digits (precision == scale),
  // because 1 cannot be represented there.
  {
    const auto nulls =
        makeNullableFlatVector<int64_t>({std::nullopt}, DECIMAL(1, 1));
    testAllModes(
        makeFlatVector<bool>({true}),
        nulls,
        "Cannot cast BOOLEAN 'true' to DECIMAL(1, 1)",
        nulls);
  }
  {
    const auto nulls =
        makeNullableFlatVector<int128_t>({std::nullopt}, DECIMAL(38, 38));
    testAllModes(
        makeFlatVector<bool>({true}),
        nulls,
        "Cannot cast BOOLEAN 'true' to DECIMAL(38, 38)",
        nulls);
  }
}

TEST_F(SparkCastExprTest, boolToTimestamp) {
  // Spark allows this cast only in legacy mode. It rejects ANSI casts and
  // 'try_cast' during analysis.
  testAllModes(
      makeFlatVector<bool>({true, false}),
      makeFlatVector<Timestamp>({
          Timestamp(0, 1'000),
          Timestamp(0, 0),
      }));
}

TEST_F(SparkCastExprTest, tinyIntToBool) {
  testAllModes(
      makeFlatVector<int8_t>({1, 0, 12, -1}),
      makeFlatVector<bool>({true, false, true, true}));
}

TEST_F(SparkCastExprTest, integralToIntegral) {
  testAllModes(
      makeFlatVector<int32_t>({127, -128, 0}),
      makeFlatVector<int8_t>({127, -128, 0}));

  // Legacy casts keep the low bits on overflow, ANSI casts throw, and
  // 'try_cast' returns NULL.
  testAllModes(
      makeFlatVector<int32_t>({1'111'111, 2, 3, 1'000, -100'101}),
      makeFlatVector<int8_t>({71, 2, 3, -24, -5}),
      "Cannot cast INTEGER '1111111' to TINYINT",
      makeNullableFlatVector<int8_t>(
          {std::nullopt, 2, 3, std::nullopt, std::nullopt}));
  testAllModes(
      makeFlatVector<int32_t>({256, 266, 1'234'567, -1'234'567}),
      makeFlatVector<int8_t>({0, 10, -121, 121}),
      "Cannot cast INTEGER '256' to TINYINT",
      makeAllNullFlatVector<int8_t>(4));
  testAllModes(
      makeFlatVector<int32_t>({-200}),
      makeFlatVector<int8_t>({56}),
      "Cannot cast INTEGER '-200' to TINYINT",
      makeAllNullFlatVector<int8_t>(1));
  testAllModes(
      makeFlatVector<int16_t>({456}),
      makeFlatVector<int8_t>({-56}),
      "Cannot cast SMALLINT '456' to TINYINT",
      makeAllNullFlatVector<int8_t>(1));
  testAllModes(
      makeFlatVector<int64_t>({456, 1'234}),
      makeFlatVector<int8_t>({-56, -46}),
      "Cannot cast BIGINT '456' to TINYINT",
      makeAllNullFlatVector<int8_t>(2));
  testAllModes(
      makeFlatVector<int64_t>({100'000, 1'234'567}),
      makeFlatVector<int16_t>({-31'072, -10'617}),
      "Cannot cast BIGINT '100000' to SMALLINT",
      makeAllNullFlatVector<int16_t>(2));
  testAllModes(
      makeFlatVector<int64_t>({-50'000}),
      makeFlatVector<int16_t>({15'536}),
      "Cannot cast BIGINT '-50000' to SMALLINT",
      makeAllNullFlatVector<int16_t>(1));
  testAllModes(
      makeFlatVector<int64_t>({2'147'483'649}),
      makeFlatVector<int32_t>({-2'147'483'647}),
      "Cannot cast BIGINT '2147483649' to INTEGER",
      makeAllNullFlatVector<int32_t>(1));
}

TEST_F(SparkCastExprTest, integralToDecimal) {
  auto testIntegralToDecimal = [&]<typename T>() {
    const std::string typeName = CppToType<T>::name;
    SCOPED_TRACE(typeName);
    const auto input = makeFlatVector<T>({-3, -2, -1, 0, 55, 69, 72});
    testAllModes(
        input,
        makeFlatVector<int64_t>(
            {-300, -200, -100, 0, 5'500, 6'900, 7'200}, DECIMAL(6, 2)));
    testAllModes(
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

    // Values that do not fit in the integer digits (precision - scale) of the
    // target overflow.
    auto testOverflow = [&](T value, const TypePtr& decimalType) {
      const auto nulls =
          makeNullableFlatVector<int64_t>({std::nullopt}, decimalType);
      testAllModes(
          makeFlatVector<T>({value}),
          nulls,
          fmt::format(
              "Cannot cast {} '{}' to {}",
              typeName,
              std::to_string(value),
              decimalType->toString()),
          nulls);
    };
    testOverflow(std::numeric_limits<T>::min(), DECIMAL(3, 1));
    testOverflow(-100, DECIMAL(17, 16));
    testOverflow(100, DECIMAL(17, 16));
  };
  testIntegralToDecimal.operator()<int8_t>();
  testIntegralToDecimal.operator()<int16_t>();
  testIntegralToDecimal.operator()<int32_t>();
  testIntegralToDecimal.operator()<int64_t>();
}

TEST_F(SparkCastExprTest, integralToBinary) {
  // Spark allows this cast only in legacy mode. It rejects ANSI casts and
  // 'try_cast' during analysis.
  testAllModes(
      makeFlatVector<int8_t>(
          {18,
           -26,
           0,
           110,
           std::numeric_limits<int8_t>::max(),
           std::numeric_limits<int8_t>::min()}),
      makeFlatVector<std::string>(
          {std::string("\x12", 1),
           std::string("\xE6", 1),
           std::string("\0", 1),
           std::string("\x6E", 1),
           std::string("\x7F", 1),
           std::string("\x80", 1)},
          VARBINARY()));
  testAllModes(
      makeFlatVector<int16_t>(
          {180,
           -199,
           0,
           12'300,
           std::numeric_limits<int16_t>::max(),
           std::numeric_limits<int16_t>::min()}),
      makeFlatVector<std::string>(
          {std::string("\0\xB4", 2),
           std::string("\xFF\x39", 2),
           std::string("\0\0", 2),
           std::string("\x30\x0C", 2),
           std::string("\x7F\xFF", 2),
           std::string("\x80\00", 2)},
          VARBINARY()));
  testAllModes(
      makeFlatVector<int32_t>(
          {18,
           -26,
           0,
           180'000,
           std::numeric_limits<int32_t>::max(),
           std::numeric_limits<int32_t>::min()}),
      makeFlatVector<std::string>(
          {std::string("\0\0\0\x12", 4),
           std::string("\xFF\xFF\xFF\xE6", 4),
           std::string("\0\0\0\0", 4),
           std::string("\0\x02\xBF\x20", 4),
           std::string("\x7F\xFF\xFF\xFF", 4),
           std::string("\x80\0\0\0", 4)},
          VARBINARY()));
  testAllModes(
      makeFlatVector<int64_t>(
          {123'456,
           -256'789,
           0,
           180'000,
           std::numeric_limits<int64_t>::max(),
           std::numeric_limits<int64_t>::min()}),
      makeFlatVector<std::string>(
          {std::string("\0\0\0\0\0\x01\xE2\x40", 8),
           std::string("\xFF\xFF\xFF\xFF\xFF\xFC\x14\xEB", 8),
           std::string("\0\0\0\0\0\0\0\0", 8),
           std::string("\0\0\0\0\0\x02\xBF\x20", 8),
           std::string("\x7F\xFF\xFF\xFF\xFF\xFF\xFF\xFF", 8),
           std::string("\x80\x00\x00\x00\x00\x00\x00\x00", 8)},
          VARBINARY()));
}

TEST_F(SparkCastExprTest, integralToTimestamp) {
  testAllModes(
      makeFlatVector<int64_t>({
          0,
          1'727'181'032,
          -1'727'181'032,
          9'223'372'036'855,
          -9'223'372'036'856,
          std::numeric_limits<int64_t>::max(),
          std::numeric_limits<int64_t>::min(),
      }),
      makeFlatVector<Timestamp>({
          Timestamp(0, 0),
          Timestamp(1'727'181'032, 0),
          Timestamp(-1'727'181'032, 0),
          Timestamp(9'223'372'036'854, 775'807'000),
          Timestamp(-9'223'372'036'855, 224'192'000),
          Timestamp(9'223'372'036'854, 775'807'000),
          Timestamp(-9'223'372'036'855, 224'192'000),
      }));

  auto testIntegralToTimestamp = [&]<typename T>() {
    testAllModes(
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
  };
  testIntegralToTimestamp.operator()<int8_t>();
  testIntegralToTimestamp.operator()<int16_t>();
  testIntegralToTimestamp.operator()<int32_t>();
}

TEST_F(SparkCastExprTest, realDoubleToBool) {
  testAllModes(
      makeFlatVector<double>({1.0, 1.1, 0.1, -0.1, -1.0, 0.0000000000001}),
      makeFlatVector<bool>({true, true, true, true, true, true}));

  // TODO: Spark casts NaN to true in all modes.
  testAllModes(
      makeFlatVector<float>({kNan, kInf}),
      makeFlatVector<bool>({false, true}),
      makeFlatVector<bool>({false, true}),
      makeFlatVector<bool>({true, true}));
}

TEST_F(SparkCastExprTest, realDoubleToIntegral) {
  // Casts truncate toward zero.
  testAllModes(makeFlatVector<float>({100.5f}), makeFlatVector<int8_t>({100}));
  testAllModes(
      makeFlatVector<double>({127.1, 127.8}),
      makeFlatVector<int8_t>({127, 127}));
  testAllModes(
      makeFlatVector<double>({2.5, 3.6, 100.44, -100.101}),
      makeFlatVector<int32_t>({2, 3, 100, -100}));
  testAllModes(
      makeFlatVector<double>({12'345.12, 12'345.67, 42.7}),
      makeFlatVector<int64_t>({12'345, 12'345, 42}));

  // Values that truncate to a limit of the target type cast to that limit.
  // The BIGINT limits round to +/-2^63 as floating-point values, so +/-2^63
  // casts to them as well.
  testAllModes(
      makeFlatVector<double>({2'147'483'647.9, -2'147'483'648.9}),
      makeFlatVector<int32_t>(
          {std::numeric_limits<int32_t>::max(),
           std::numeric_limits<int32_t>::min()}));
  testAllModes(
      makeFlatVector<double>({0x1p63, std::nextafter(0x1p63, 0.0), -0x1p63}),
      makeFlatVector<int64_t>(
          {std::numeric_limits<int64_t>::max(),
           std::numeric_limits<int64_t>::max() - 1'023,
           std::numeric_limits<int64_t>::min()}));
  testAllModes(
      makeFlatVector<float>({0x1p63f, -0x1p63f}),
      makeFlatVector<int64_t>(
          {std::numeric_limits<int64_t>::max(),
           std::numeric_limits<int64_t>::min()}));

  // Legacy casts saturate to the INTEGER or BIGINT range on overflow, ANSI
  // casts throw, and 'try_cast' returns NULL.
  testAllModes(
      makeFlatVector<float>({3.0e10f, 0x1p31f}),
      makeFlatVector<int32_t>(
          {std::numeric_limits<int32_t>::max(),
           std::numeric_limits<int32_t>::max()}),
      "Cannot cast REAL",
      makeAllNullFlatVector<int32_t>(2));
  // Values that fit cast normally next to values that overflow.
  testAllModes(
      makeFlatVector<double>({3.0e10, 1e12, 2.5, 3.6, 100.44, -100.101}),
      makeFlatVector<int32_t>(
          {std::numeric_limits<int32_t>::max(),
           std::numeric_limits<int32_t>::max(),
           2,
           3,
           100,
           -100}),
      "Cannot cast DOUBLE",
      makeNullableFlatVector<int32_t>(
          {std::nullopt, std::nullopt, 2, 3, 100, -100}));
  testAllModes(
      makeFlatVector<double>({std::numeric_limits<double>::infinity()}),
      makeFlatVector<int32_t>({std::numeric_limits<int32_t>::max()}),
      "Cannot cast DOUBLE",
      makeAllNullFlatVector<int32_t>(1));
  testAllModes(
      makeFlatVector<double>({-std::numeric_limits<double>::infinity()}),
      makeFlatVector<int32_t>({std::numeric_limits<int32_t>::min()}),
      "Cannot cast DOUBLE",
      makeAllNullFlatVector<int32_t>(1));
  testAllModes(
      makeFlatVector<float>({1.0e20f, kInf}),
      makeFlatVector<int64_t>(
          {std::numeric_limits<int64_t>::max(),
           std::numeric_limits<int64_t>::max()}),
      "Cannot cast REAL",
      makeAllNullFlatVector<int64_t>(2));
  testAllModes(
      makeFlatVector<double>({1.0e20, std::numeric_limits<double>::max()}),
      makeFlatVector<int64_t>(
          {std::numeric_limits<int64_t>::max(),
           std::numeric_limits<int64_t>::max()}),
      "Cannot cast DOUBLE",
      makeAllNullFlatVector<int64_t>(2));

  // Legacy casts to TINYINT and SMALLINT truncate to INTEGER first, saturating
  // to the INTEGER range, and then keep the low bits.
  testAllModes(
      makeFlatVector<float>({0x1p31f, 3.0e9f}),
      makeFlatVector<int8_t>({-1, -1}),
      "Cannot cast REAL",
      makeAllNullFlatVector<int8_t>(2));
  testAllModes(
      makeFlatVector<double>({129.9, 12'345.67, -12'345.67, -200.0}),
      makeFlatVector<int8_t>({-127, 57, -57, 56}),
      "Cannot cast DOUBLE",
      makeAllNullFlatVector<int8_t>(4));
  testAllModes(
      makeFlatVector<float>({0x1p31f, 1.0e6f}),
      makeFlatVector<int16_t>({-1, 16'960}),
      "Cannot cast REAL",
      makeAllNullFlatVector<int16_t>(2));
  testAllModes(
      makeFlatVector<double>({1'234'567.89}),
      makeFlatVector<int16_t>({-10'617}),
      "Cannot cast DOUBLE",
      makeAllNullFlatVector<int16_t>(1));

  // Legacy casts return 0 for NaN, ANSI casts throw, and 'try_cast' returns
  // NULL.
  auto testNaN = [&](const VectorPtr& nan, const VectorPtr& zero) {
    testAllModes(
        nan,
        zero,
        "Cannot cast NaN to an integral value",
        BaseVector::createNullConstant(zero->type(), 1, pool()));
  };
  const auto floatNan = makeFlatVector<float>({kNan});
  testNaN(floatNan, makeFlatVector<int8_t>({0}));
  testNaN(floatNan, makeFlatVector<int16_t>({0}));
  testNaN(floatNan, makeFlatVector<int32_t>({0}));
  testNaN(floatNan, makeFlatVector<int64_t>({0}));
  testNaN(
      makeFlatVector<double>({std::numeric_limits<double>::quiet_NaN()}),
      makeFlatVector<int64_t>({0}));
}

TEST_F(SparkCastExprTest, doubleToReal) {
  // Casts round to the nearest float, so out-of-range values become
  // +/-Infinity instead of NULL. Values less than half an ulp above FLT_MAX
  // round to FLT_MAX.
  const auto doubleInfinity = std::numeric_limits<double>::infinity();
  const auto doubleNan = std::numeric_limits<double>::quiet_NaN();
  const auto floatMax = std::numeric_limits<float>::max();
  // FLT_MAX plus half an ulp; ties round to even, which is Infinity.
  const double halfUlpAboveFloatMax = 3.4028235677973366E38;
  testAllModes(
      makeFlatVector<double>(
          {1.7E308,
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
           1.5}),
      makeFlatVector<float>(
          {kInf,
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
           1.5f}));
}

TEST_F(SparkCastExprTest, realToDecimal) {
  const auto input = makeFlatVector<float>(
      {-3'333.03,
       -2'222.02,
       -1.0,
       0.00,
       100,
       99'999.9,
       10.03,
       10.05,
       9.95,
       -2.12345});
  testAllModes(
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
           -21'235},
          DECIMAL(10, 4)));
  testAllModes(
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
  testAllModes(
      input,
      makeFlatVector<int128_t>(
          {-33'330, -22'220, -10, 0, 1'000, 999'999, 100, 101, 100, -21},
          DECIMAL(20, 1)));
  testAllModes(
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
  testAllModes(
      makeConstant<float>(std::numeric_limits<float>::min(), 1),
      makeConstant<int128_t>(0, 1, DECIMAL(38, 2)));

  testFloatToDecimalFailures<float>();
}

TEST_F(SparkCastExprTest, doubleToDecimal) {
  const auto input = makeFlatVector<double>(
      {-3'333.03,
       -2'222.02,
       -1.0,
       0.00,
       100,
       99'999.99,
       10.03,
       10.05,
       9.95,
       -2.123456789});
  testAllModes(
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
  testAllModes(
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
  testAllModes(
      input,
      makeFlatVector<int128_t>(
          {-33'330, -22'220, -10, 0, 1'000, 1'000'000, 100, 101, 100, -21},
          DECIMAL(20, 1)));
  testAllModes(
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
  testAllModes(
      makeConstant<double>(std::numeric_limits<double>::min(), 1),
      makeConstant<int128_t>(0, 1, DECIMAL(38, 2)));

  testFloatToDecimalFailures<double>();
}

TEST_F(SparkCastExprTest, realToString) {
  testAllModes(
      makeFlatVector<float>({kInf, kNan}),
      makeFlatVector<std::string>({"Infinity", "NaN"}));
}

TEST_F(SparkCastExprTest, floatToTimestamp) {
  testAllModes(
      makeFlatVector<float>({
          0.0,
          1'727'181'032.0,
          -1'727'181'032.0,
          std::numeric_limits<float>::min(),
      }),
      makeFlatVector<Timestamp>({
          Timestamp(0, 0),
          Timestamp(1'727'181'056, 0),
          Timestamp(-1'727'181'056, 0),
          Timestamp(0, 0),
      }));

  // Legacy casts saturate on overflow and return NULL for non-finite values.
  // ANSI casts throw, and 'try_cast' returns NULL.
  testAllModes(
      makeFlatVector<float>({std::numeric_limits<float>::max()}),
      makeFlatVector<Timestamp>({Timestamp(9'223'372'036'854, 775'807'000)}),
      "Cannot cast REAL",
      makeAllNullFlatVector<Timestamp>(1));
  testAllModes(
      makeFlatVector<float>({kInf, kNan, -kInf}),
      makeAllNullFlatVector<Timestamp>(3),
      "Cannot cast REAL",
      makeAllNullFlatVector<Timestamp>(3));
}

TEST_F(SparkCastExprTest, doubleToTimestamp) {
  testAllModes(
      makeFlatVector<double>({
          0.0,
          1'727'181'032.0,
          -1'727'181'032.0,
          std::numeric_limits<double>::min(),
      }),
      makeFlatVector<Timestamp>({
          Timestamp(0, 0),
          Timestamp(1'727'181'032, 0),
          Timestamp(-1'727'181'032, 0),
          Timestamp(0, 0),
      }));

  // Legacy casts saturate on overflow and return NULL for non-finite values.
  // ANSI casts throw, and 'try_cast' returns NULL.
  testAllModes(
      makeFlatVector<double>({
          9'223'372'036'855.999,
          -9'223'372'036'856.999,
          1.79769e+308,
          std::numeric_limits<double>::max(),
          -std::numeric_limits<double>::max(),
      }),
      makeFlatVector<Timestamp>({
          Timestamp(9'223'372'036'854, 775'807'000),
          Timestamp(-9'223'372'036'855, 224'192'000),
          Timestamp(9'223'372'036'854, 775'807'000),
          Timestamp(9'223'372'036'854, 775'807'000),
          Timestamp(-9'223'372'036'855, 224'192'000),
      }),
      "Cannot cast DOUBLE",
      makeAllNullFlatVector<Timestamp>(5));
  testAllModes(
      makeFlatVector<double>({kInf, kNan, -kInf}),
      makeAllNullFlatVector<Timestamp>(3),
      "Cannot cast DOUBLE",
      makeAllNullFlatVector<Timestamp>(3));
}

TEST_F(SparkCastExprTest, numericToDate) {
  // Checks that every mode fails with 'error', including 'try_cast'. Spark
  // rejects these casts in all modes.
  auto testUnsupported = [&](const VectorPtr& input, const std::string& error) {
    const auto data = makeRowVector({input});
    for (const bool ansiEnabled : {false, true}) {
      SCOPED_TRACE(fmt::format("ANSI {}", ansiEnabled ? "on" : "off"));
      setAnsiSupport(ansiEnabled);
      for (const bool isTryCast : {false, true}) {
        VELOX_ASSERT_USER_THROW(
            evaluateCast(input->type(), DATE(), data, isTryCast), error);
      }
      for (const auto castName : {kSparkAnsiCast, kSparkLegacyCast}) {
        VELOX_ASSERT_USER_THROW(
            evaluateCastModeSpecialForm(castName, DATE(), input), error);
      }
    }
  };
  testUnsupported(
      makeFlatVector<int8_t>({12}),
      "Cast from TINYINT to DATE is not supported");
  testUnsupported(
      makeFlatVector<int16_t>({1'234}),
      "Cast from SMALLINT to DATE is not supported");
  testUnsupported(
      makeFlatVector<int32_t>({1'234}),
      "Cast from INTEGER to DATE is not supported");
  testUnsupported(
      makeFlatVector<int64_t>({1'234}),
      "Cast from BIGINT to DATE is not supported");
  testUnsupported(
      makeFlatVector<float>({12.99}),
      "Cast from REAL to DATE is not supported");
  testUnsupported(
      makeFlatVector<double>({12.99}),
      "Cast from DOUBLE to DATE is not supported");
}

TEST_F(SparkCastExprTest, decimalToIntegral) {
  // Casts truncate toward zero.
  auto testTruncate = [&]<typename T>() {
    testAllModes(
        makeNullableFlatVector<int64_t>(
            {-300,
             -260,
             -230,
             -200,
             -100,
             0,
             5'500,
             5'749,
             5'755,
             6'900,
             7'200,
             std::nullopt},
            DECIMAL(6, 2)),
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
    testAllModes(
        makeNullableFlatVector<int128_t>(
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
            DECIMAL(20, 10)),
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
  };
  testTruncate.operator()<int64_t>();
  testTruncate.operator()<int32_t>();
  testTruncate.operator()<int16_t>();
  testTruncate.operator()<int8_t>();
  testAllModes(
      makeNullableFlatVector<int64_t>({-1'000, 0, std::nullopt}, DECIMAL(5, 1)),
      makeNullableFlatVector<int8_t>({-100, 0, std::nullopt}));
  testAllModes(
      makeFlatVector<int64_t>({214'748'364'890}, DECIMAL(12, 2)),
      makeFlatVector<int64_t>({2'147'483'648}));

  // Values are truncated toward zero before the range check, so values less
  // than one unit beyond a limit cast to that limit.
  testAllModes(
      makeFlatVector<int64_t>({3'276'799, -3'276'899}, DECIMAL(7, 2)),
      makeFlatVector<int16_t>({32'767, -32'768}));
  testAllModes(
      makeFlatVector<int128_t>({12'799, -12'899}, DECIMAL(20, 2)),
      makeFlatVector<int8_t>({127, -128}));

  // Casts truncate the exact value when the precision exceeds 18, so
  // 127.999999999999999999 casts to 127. Spark ANSI casts and 'try_cast'
  // convert it to DOUBLE first, which rounds to 128.0 and overflows. See the
  // note in conversion.rst.
  testAllModes(
      makeFlatVector<int128_t>(
          {128 * DecimalUtil::kPowersOfTen[18] - 1,
           -129 * DecimalUtil::kPowersOfTen[18] + 1},
          DECIMAL(21, 18)),
      makeFlatVector<int8_t>({127, -128}));

  // Legacy casts keep the low bits on overflow, ANSI casts throw, and
  // 'try_cast' returns NULL.
  testAllModes(
      makeFlatVector<int64_t>({456}, DECIMAL(6, 0)),
      makeFlatVector<int8_t>({-56}),
      "Cannot cast DECIMAL(6, 0) '456' to TINYINT. Out of bounds.",
      makeAllNullFlatVector<int8_t>(1));
  testAllModes(
      makeFlatVector<int64_t>({-129}, DECIMAL(3, 0)),
      makeFlatVector<int8_t>({127}),
      "Cannot cast DECIMAL(3, 0) '-129' to TINYINT. Out of bounds.",
      makeAllNullFlatVector<int8_t>(1));
  testAllModes(
      makeFlatVector<int128_t>({12'800}, DECIMAL(20, 2)),
      makeFlatVector<int8_t>({-128}),
      "Cannot cast DECIMAL(20, 2) '128.00' to TINYINT. Out of bounds.",
      makeAllNullFlatVector<int8_t>(1));
  testAllModes(
      makeFlatVector<int64_t>(
          {-3'000, -2'600, -2'300, -2'000, 55'000, 57'490, 5'755, 6'900, 7'200},
          DECIMAL(5, 1)),
      makeFlatVector<int8_t>({-44, -4, 26, 56, 124, 117, 63, -78, -48}),
      "Cannot cast DECIMAL(5, 1) '-300.0' to TINYINT. Out of bounds.",
      makeAllNullFlatVector<int8_t>(9));
  testAllModes(
      makeFlatVector<int64_t>({214'748'364'890}, DECIMAL(12, 2)),
      makeFlatVector<int8_t>({0}),
      "Cannot cast DECIMAL(12, 2) '2147483648.90' to TINYINT. Out of bounds.",
      makeAllNullFlatVector<int8_t>(1));
  testAllModes(
      makeFlatVector<int64_t>({999'999'999}, DECIMAL(9, 0)),
      makeFlatVector<int16_t>({-13'825}),
      "Cannot cast DECIMAL(9, 0) '999999999' to SMALLINT. Out of bounds.",
      makeAllNullFlatVector<int16_t>(1));
  testAllModes(
      makeFlatVector<int64_t>({3'276'800}, DECIMAL(7, 2)),
      makeFlatVector<int16_t>({-32'768}),
      "Cannot cast DECIMAL(7, 2) '32768.00' to SMALLINT. Out of bounds.",
      makeAllNullFlatVector<int16_t>(1));
  testAllModes(
      makeFlatVector<int64_t>(
          {999'999'999, 3'276'800, 3'276'799}, DECIMAL(9, 2)),
      makeFlatVector<int16_t>({-27'009, -32'768, 32'767}),
      "Cannot cast DECIMAL(9, 2) '9999999.99' to SMALLINT. Out of bounds.",
      makeNullableFlatVector<int16_t>({std::nullopt, std::nullopt, 32'767}));
  testAllModes(
      makeFlatVector<int64_t>({2'147'483'648}, DECIMAL(10, 0)),
      makeFlatVector<int32_t>({std::numeric_limits<int32_t>::min()}),
      "Cannot cast DECIMAL(10, 0) '2147483648' to INTEGER. Out of bounds.",
      makeAllNullFlatVector<int32_t>(1));
  testAllModes(
      makeFlatVector<int64_t>({214'748'364'890}, DECIMAL(12, 2)),
      makeFlatVector<int32_t>({std::numeric_limits<int32_t>::min()}),
      "Cannot cast DECIMAL(12, 2) '2147483648.90' to INTEGER. Out of bounds.",
      makeAllNullFlatVector<int32_t>(1));
  testAllModes(
      makeFlatVector<int128_t>(
          {static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1},
          DECIMAL(19, 0)),
      makeFlatVector<int64_t>({std::numeric_limits<int64_t>::min()}),
      "Cannot cast DECIMAL(19, 0) '9223372036854775808' to BIGINT. Out of bounds.",
      makeAllNullFlatVector<int64_t>(1));
  testAllModes(
      makeFlatVector<int128_t>(
          {static_cast<int128_t>(std::numeric_limits<int64_t>::min()) - 1},
          DECIMAL(20, 0)),
      makeFlatVector<int64_t>({std::numeric_limits<int64_t>::max()}),
      "Cannot cast DECIMAL(20, 0) '-9223372036854775809' to BIGINT. Out of bounds.",
      makeAllNullFlatVector<int64_t>(1));
}

TEST_F(SparkCastExprTest, decimalToFloat) {
  // 'testAllModes' keeps this value when it changes the ANSI value.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(
            SparkQueryConfig::kDecimalToFloatHighPrecisionCastEnabled),
        "true"}});
  testDecimalToFloatCasts<float>();
  testDecimalToFloatCasts<double>();
}

TEST_F(SparkCastExprTest, decimalToDecimal) {
  // Short to short, scale up.
  const auto shortFlat =
      makeFlatVector<int64_t>({-3, -2, -1, 0, 55, 69, 72}, DECIMAL(2, 2));
  testAllModes(
      shortFlat,
      makeFlatVector<int64_t>(
          {-300, -200, -100, 0, 5'500, 6'900, 7'200}, DECIMAL(4, 4)));

  // Short to short, scale down.
  testAllModes(
      shortFlat, makeFlatVector<int64_t>({0, 0, 0, 0, 6, 7, 7}, DECIMAL(4, 1)));

  // Long to short, scale up.
  const auto longFlat =
      makeFlatVector<int128_t>({-201, -109, 0, 105, 208}, DECIMAL(20, 2));
  testAllModes(
      longFlat,
      makeFlatVector<int64_t>(
          {-201'000, -109'000, 0, 105'000, 208'000}, DECIMAL(10, 5)));

  // Long to short, scale down.
  testAllModes(
      longFlat, makeFlatVector<int64_t>({-20, -11, 0, 11, 21}, DECIMAL(10, 1)));

  // Long to long, scale up.
  testAllModes(
      longFlat,
      makeFlatVector<int128_t>(
          {-20'100'000'000, -10'900'000'000, 0, 10'500'000'000, 20'800'000'000},
          DECIMAL(20, 10)));

  // Long to long, scale down.
  testAllModes(
      longFlat,
      makeFlatVector<int128_t>({-20, -11, 0, 11, 21}, DECIMAL(20, 1)));

  // Short to long, scale up.
  testAllModes(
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
  testAllModes(
      shortFlat,
      makeFlatVector<int64_t>({-3, -2, -1, 0, 55, 69, 72}, DECIMAL(18, 2)));
  testAllModes(
      longFlat,
      makeFlatVector<int128_t>({-201, -109, 0, 105, 208}, DECIMAL(38, 2)));

  // Short to long, scale down.
  testAllModes(
      makeFlatVector<int64_t>({-20'500, -190, 12'345, 19'999}, DECIMAL(6, 4)),
      makeFlatVector<int128_t>({-21, 0, 12, 20}, DECIMAL(20, 1)));

  // NULL input values are preserved.
  testAllModes(
      makeNullableFlatVector<int128_t>(
          {-20'000, 10'000, std::nullopt}, DECIMAL(20, 3)),
      makeNullableFlatVector<int64_t>(
          {-200'000, 100'000, std::nullopt}, DECIMAL(6, 4)));

  // Long to short with large values.
  testAllModes(
      makeNullableFlatVector<int128_t>(
          {HugeInt::build(-2, 200),
           HugeInt::build(-1, 300),
           HugeInt::build(0, 400),
           HugeInt::build(1, 1),
           std::nullopt},
          DECIMAL(23, 8)),
      makeNullableFlatVector<int64_t>(
          {-368'934'881'474,
           -184'467'440'737,
           0,
           184'467'440'737,
           std::nullopt},
          DECIMAL(12, 0)));

  // Legacy casts and 'try_cast' return NULL for values that overflow the
  // target precision and scale, and ANSI casts throw.
  {
    const auto nulls =
        makeNullableFlatVector<int64_t>({std::nullopt}, DECIMAL(6, 4));
    testAllModes(
        makeFlatVector<int128_t>({-1'000'000}, DECIMAL(20, 3)),
        nulls,
        "Cannot cast DECIMAL '-1000.000' to DECIMAL(6, 4)",
        nulls);
  }
  {
    const auto nulls =
        makeNullableFlatVector<int64_t>({std::nullopt}, DECIMAL(12, 0));
    testAllModes(
        makeFlatVector<int128_t>({HugeInt::build(10, 100)}, DECIMAL(23, 8)),
        nulls,
        "Cannot cast DECIMAL '1844674407370.95516260' to DECIMAL(12, 0)",
        nulls);
  }
  {
    const auto nulls =
        makeNullableFlatVector<int128_t>({std::nullopt}, DECIMAL(38, 1));
    testAllModes(
        makeFlatVector<int128_t>(
            {DecimalUtil::kLongDecimalMax}, DECIMAL(38, 0)),
        nulls,
        "Cannot cast DECIMAL '99999999999999999999999999999999999999' to DECIMAL(38, 1)",
        nulls);
    testAllModes(
        makeFlatVector<int128_t>(
            {DecimalUtil::kLongDecimalMin}, DECIMAL(38, 0)),
        nulls,
        "Cannot cast DECIMAL '-99999999999999999999999999999999999999' to DECIMAL(38, 1)",
        nulls);
  }
}

TEST_F(SparkCastExprTest, decimalToString) {
  testAllModes(
      makeFlatVector<int64_t>(
          {100, 1'230, 12'345, 0, -100, -1'230, -12'345}, DECIMAL(10, 2)),
      makeFlatVector<std::string>(
          {"1.00", "12.30", "123.45", "0.00", "-1.00", "-12.30", "-123.45"}));
  testAllModes(
      makeFlatVector<int64_t>(
          {100'000, 123'000, 123'450, 0, -100'000, -123'000, -123'450},
          DECIMAL(10, 3)),
      makeFlatVector<std::string>(
          {"100.000",
           "123.000",
           "123.450",
           "0.000",
           "-100.000",
           "-123.000",
           "-123.450"}));
  testAllModes(
      makeFlatVector<int128_t>(
          {HugeInt::build(0, 10'000'000'000),
           HugeInt::build(0, 12'300'000'000),
           HugeInt::build(0, 12'345'000'000),
           -HugeInt::build(0, 10'000'000'000),
           -HugeInt::build(0, 12'300'000'000),
           -HugeInt::build(0, 12'345'000'000)},
          DECIMAL(20, 10)),
      makeFlatVector<std::string>(
          {"1.0000000000",
           "1.2300000000",
           "1.2345000000",
           "-1.0000000000",
           "-1.2300000000",
           "-1.2345000000"}));
  testAllModes(
      makeFlatVector<int64_t>({100, 200, 300}, DECIMAL(10, 0)),
      makeFlatVector<std::string>({"100", "200", "300"}));
  testAllModes(
      makeFlatVector<int64_t>({120, 1'200, -120}, DECIMAL(10, 8)),
      makeFlatVector<std::string>({"0.00000120", "0.00001200", "-0.00000120"}));
  testAllModes(
      makeNullableFlatVector<int64_t>(
          {100, std::nullopt, 1'230, std::nullopt}, DECIMAL(10, 2)),
      makeNullableFlatVector<std::string>(
          {"1.00", std::nullopt, "12.30", std::nullopt}));

  // Keep one non-scientific long-decimal baseline for larger magnitudes.
  testAllModes(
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

  // Casts use scientific notation when the adjusted exponent is less than -6,
  // like Java's BigDecimal.toString().
  // TODO: Spark ANSI casts and 'try_cast' never use scientific notation.
  testAllModes(
      makeFlatVector<int128_t>(
          {HugeInt::build(0, 0),
           HugeInt::build(0, 55),
           HugeInt::build(0, 1),
           -HugeInt::build(0, 3)},
          DECIMAL(20, 10)),
      makeFlatVector<std::string>({"0E-10", "5.5E-9", "1E-10", "-3E-10"}));
  testAllModes(
      makeFlatVector<int64_t>({0, 12, 55, -3, -12}, DECIMAL(10, 8)),
      makeFlatVector<std::string>(
          {"0E-8", "1.2E-7", "5.5E-7", "-3E-8", "-1.2E-7"}));
}

TEST_F(SparkCastExprTest, stringToBool) {
  // Valid strings for true (case-insensitive): t, true, y, yes, 1.
  testAllModes(
      makeFlatVector<std::string>(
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
           "1"}),
      makeFlatVector<bool>(
          {true, true, true, true, true, true, true, true, true, true, true}));

  // Valid strings for false (case-insensitive): f, false, n, no, 0.
  testAllModes(
      makeFlatVector<std::string>(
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
           "0"}),
      makeFlatVector<bool>(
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
           false}));

  // Whitespace should be trimmed.
  testAllModes(
      makeFlatVector<std::string>(
          {" true", "false ", " 1 ", "  yes  ", "  no  "}),
      makeFlatVector<bool>({true, false, true, true, false}));

  // NULL values should remain NULL.
  testAllModes(
      makeNullableFlatVector<std::string>(
          {"true", std::nullopt, "false", std::nullopt}),
      makeNullableFlatVector<bool>({true, std::nullopt, false, std::nullopt}));

  // Legacy casts and 'try_cast' return NULL for invalid strings, and ANSI casts
  // throw.
  {
    const auto expected = makeNullableFlatVector<bool>(
        {true, std::nullopt, false, std::nullopt, true, std::nullopt, false});
    testAllModes(
        makeNullableFlatVector<std::string>(
            {"true", "invalid", "false", std::nullopt, "1", "2", "0"}),
        expected,
        "Cannot cast VARCHAR 'invalid' to BOOLEAN",
        expected);
  }
  for (const auto* value :
       {"invalid",
        "tr",
        "tru",
        "2",
        "12",
        "-1",
        "on",
        "off",
        "nan",
        "1.7E308",
        "",
        " "}) {
    SCOPED_TRACE(value);
    testAllModes(
        makeFlatVector<std::string>({value}),
        makeAllNullFlatVector<bool>(1),
        fmt::format("Cannot cast VARCHAR '{}' to BOOLEAN", value),
        makeAllNullFlatVector<bool>(1));
  }
}

TEST_F(SparkCastExprTest, stringToIntegral) {
  {
    const auto input =
        makeFlatVector<std::string>({"123", "-456", "+789", "  999  "});
    testAllModes(input, makeFlatVector<int64_t>({123, -456, 789, 999}));
    testAllModes(input, makeFlatVector<int32_t>({123, -456, 789, 999}));
    testAllModes(input, makeFlatVector<int16_t>({123, -456, 789, 999}));
  }
  testAllModes(
      makeFlatVector<std::string>(
          {"12",
           "-45",
           "+78",
           "  99  ",
           "+1",
           "-1",
           "-0",
           "123 ",
           "  122",
           "127",
           "-128"}),
      makeFlatVector<int8_t>({12, -45, 78, 99, 1, -1, 0, 123, 122, 127, -128}));

  // String with leading and trailing whitespaces.
  {
    const auto input = makeFlatVector<std::string>(
        {"\n\f\r\t\n\u001F 123\u000B\u001C\u001D\u001E"});
    testAllModes(input, makeFlatVector<int8_t>({123}));
    testAllModes(input, makeFlatVector<int32_t>({123}));
    testAllModes(input, makeFlatVector<int64_t>({123}));
  }

  // Casts 'value' to the type of 'legacy'. Legacy casts must return 'legacy',
  // ANSI casts must throw, and 'try_cast' must return NULL.
  auto testAnsiThrows = [&](const std::string& value, const VectorPtr& legacy) {
    SCOPED_TRACE(value);
    const auto& type = legacy->type();
    testAllModes(
        makeFlatVector<std::string>({value}),
        legacy,
        fmt::format("Cannot cast VARCHAR '{}' to {}", value, type->toString()),
        BaseVector::createNullConstant(type, 1, pool()));
  };

  // Legacy casts drop the fractional part.
  testAnsiThrows("1.2", makeFlatVector<int8_t>({1}));
  testAnsiThrows("1.23444", makeFlatVector<int8_t>({1}));
  testAnsiThrows(".2355", makeFlatVector<int8_t>({0}));
  testAnsiThrows("-1.8", makeFlatVector<int8_t>({-1}));
  testAnsiThrows("1.", makeFlatVector<int8_t>({1}));
  testAnsiThrows("-1.", makeFlatVector<int8_t>({-1}));
  testAnsiThrows("0.", makeFlatVector<int8_t>({0}));
  testAnsiThrows(".", makeFlatVector<int8_t>({0}));
  testAnsiThrows("-.", makeFlatVector<int8_t>({0}));
  testAnsiThrows("12.3", makeFlatVector<int8_t>({12}));
  testAnsiThrows("125.5", makeFlatVector<int8_t>({125}));
  testAnsiThrows("78.9", makeFlatVector<int16_t>({78}));
  testAnsiThrows("456.78", makeFlatVector<int32_t>({456}));
  testAnsiThrows("123.45", makeFlatVector<int64_t>({123}));

  // Legacy casts return NULL for invalid strings.
  for (const auto* value :
       {"1a",
        "",
        "-",
        " @w 123",
        "-12-3",
        "1.1.1",
        "1..",
        "1.abc",
        "..",
        "-.."}) {
    testAnsiThrows(value, makeAllNullFlatVector<int8_t>(1));
  }
  for (const auto* value : {"1'234'567", "1,234,567"}) {
    testAnsiThrows(value, makeAllNullFlatVector<int32_t>(1));
  }
  for (const auto* value : {"infinity", "nan", "abc", "+", "-", "  "}) {
    testAnsiThrows(value, makeAllNullFlatVector<int64_t>(1));
  }

  // Legacy casts return NULL for values out of range.
  for (const auto* value : {"128", "-129", "166", "1000", "1234", "1234567"}) {
    testAnsiThrows(value, makeAllNullFlatVector<int8_t>(1));
  }
  for (const auto* value : {"32768", "-32769", "52769"}) {
    testAnsiThrows(value, makeAllNullFlatVector<int16_t>(1));
  }
  for (const auto* value : {"-2147483649", "17515055537", "-17515055537"}) {
    testAnsiThrows(value, makeAllNullFlatVector<int32_t>(1));
  }
  {
    const auto expected = makeNullableFlatVector<int32_t>({std::nullopt, 123});
    testAllModes(
        makeFlatVector<std::string>({"2147483648", "123"}),
        expected,
        "Cannot cast VARCHAR '2147483648' to INTEGER",
        expected);
  }
  testAnsiThrows("9663372036854775809", makeAllNullFlatVector<int64_t>(1));
}

TEST_F(SparkCastExprTest, stringToRealDouble) {
  // kNan/kInf (float) are inherited from CastBaseTest; the double equivalents
  // have no base-class constant, so they are defined locally.
  const auto doubleNan = std::numeric_limits<double>::quiet_NaN();
  const auto doubleInfinity = std::numeric_limits<double>::infinity();

  // Basic and signed values.
  testAllModes(
      makeFlatVector<std::string>({"1.5", "+1.5", "-1.5", "1.", "1"}),
      makeFlatVector<float>({1.5f, 1.5f, -1.5f, 1.0f, 1.0f}));
  testAllModes(
      makeFlatVector<std::string>({"1.5", "+1.5"}),
      makeFlatVector<double>({1.5, 1.5}));

  // Special literals (case variants).
  testAllModes(
      makeFlatVector<std::string>(
          {"nan",
           "NaN",
           "nAn",
           "inf",
           "Inf",
           "-inf",
           "-Inf",
           "infinity",
           "Infinity",
           "InfiNiTy",
           "-infinity",
           "-Infinity",
           "-InfiNiTy"}),
      makeFlatVector<float>(
          {kNan,
           kNan,
           kNan,
           kInf,
           kInf,
           -kInf,
           -kInf,
           kInf,
           kInf,
           kInf,
           -kInf,
           -kInf,
           -kInf}));
  testAllModes(
      makeFlatVector<std::string>(
          {"nan",
           "NaN",
           "inf",
           "Inf",
           "-inf",
           "-Inf",
           "infinity",
           "Infinity",
           "-infinity",
           "-Infinity"}),
      makeFlatVector<double>(
          {doubleNan,
           doubleNan,
           doubleInfinity,
           doubleInfinity,
           -doubleInfinity,
           -doubleInfinity,
           doubleInfinity,
           doubleInfinity,
           -doubleInfinity,
           -doubleInfinity}));

  // Scientific notation.
  testAllModes(
      makeFlatVector<std::string>({"1.5e2", "-3.14E-2"}),
      makeFlatVector<float>({150.0f, -0.0314f}));
  testAllModes(
      makeFlatVector<std::string>({"1.5e10", "-3.14E-5"}),
      makeFlatVector<double>({1.5e10, -3.14e-5}));

  // Overflow yields Infinity rather than an error.
  testAllModes(
      makeFlatVector<std::string>({"1e39", "-1e39"}),
      makeFlatVector<float>({kInf, -kInf}));
  testAllModes(
      makeFlatVector<std::string>({"1e309", "-1e309"}),
      makeFlatVector<double>({doubleInfinity, -doubleInfinity}));

  // String with leading and trailing whitespaces.
  {
    const auto input = makeFlatVector<std::string>(
        {"\n\f\r\t\n\u001F 123.0\u000B\u001C\u001D\u001E"});
    testAllModes(input, makeFlatVector<float>({123.0f}));
    testAllModes(input, makeFlatVector<double>({123.0}));
  }

  // Signed zeros: value equality does not distinguish +0 from -0, so assert
  // the sign bit explicitly.
  auto testSignedZeros = [&]<typename T>() {
    const auto input = makeFlatVector<std::string>({"+0", "-0"});
    const auto data = makeRowVector({input});
    const auto type = CppToType<T>::create();
    for (const bool ansiEnabled : {false, true}) {
      SCOPED_TRACE(fmt::format("ANSI {}", ansiEnabled ? "on" : "off"));
      setAnsiSupport(ansiEnabled);
      for (const auto& result :
           {evaluateCast(VARCHAR(), type, data),
            evaluateCast(VARCHAR(), type, data, /*isTryCast=*/true),
            evaluateCastModeSpecialForm(kSparkAnsiCast, type, input),
            evaluateCastModeSpecialForm(kSparkLegacyCast, type, input)}) {
        const auto* values = result->template asFlatVector<T>();
        EXPECT_FALSE(std::signbit(values->valueAt(0)));
        EXPECT_TRUE(std::signbit(values->valueAt(1)));
      }
    }
  };
  testSignedZeros.operator()<float>();
  testSignedZeros.operator()<double>();

  // Legacy casts and 'try_cast' return NULL for invalid strings, and ANSI casts
  // throw.
  for (const auto& type : std::vector<TypePtr>{REAL(), DOUBLE()}) {
    const auto nulls = BaseVector::createNullConstant(type, 1, pool());
    for (const auto* value : {"abc", "1.2a", "1.2.3", "xyz123"}) {
      SCOPED_TRACE(fmt::format("cast('{}' as {})", value, type->toString()));
      testAllModes(
          makeFlatVector<std::string>({value}),
          nulls,
          fmt::format(
              "Cannot cast VARCHAR '{}' to {}", value, type->toString()),
          nulls);
    }

    // Empty and whitespace-only strings are trimmed to empty before throwing.
    for (const auto* value : {"", "   ", "\t\n"}) {
      SCOPED_TRACE(fmt::format("cast('{}' as {})", value, type->toString()));
      testAllModes(
          makeFlatVector<std::string>({value}),
          nulls,
          fmt::format(
              "Cannot cast VARCHAR '{}' to {}. Empty string",
              value,
              type->toString()),
          nulls);
    }
  }

  // A vector mixing null, valid, invalid, and special values: ANSI casts throw
  // on the first invalid value, while legacy casts and 'try_cast' null invalid
  // rows and preserve the rest.
  {
    const auto input = makeNullableFlatVector<std::string>(
        {std::nullopt, "1.5", "abc", "nan"});
    const auto expectedReal =
        makeNullableFlatVector<float>({std::nullopt, 1.5f, std::nullopt, kNan});
    testAllModes(
        input, expectedReal, "Cannot cast VARCHAR 'abc' to REAL", expectedReal);
    const auto expectedDouble = makeNullableFlatVector<double>(
        {std::nullopt, 1.5, std::nullopt, doubleNan});
    testAllModes(
        input,
        expectedDouble,
        "Cannot cast VARCHAR 'abc' to DOUBLE",
        expectedDouble);
  }
}

TEST_F(SparkCastExprTest, stringToDecimal) {
  testAllModes(
      makeFlatVector<std::string>(
          {"9999999999.99",
           "15",
           "1.5",
           "-1.5",
           "1.556",
           "1.554",
           "1.556" + std::string(32, '1'),
           "1.556" + std::string(32, '9'),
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
           1'500,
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
           30'000,
           -30'000,
           30'000,
           30'000,
           3,
           30'000,
           3,
           4,
           3,
           35'000,
           34'000,
           314'230,
           31,
           32,
           -300},
          DECIMAL(12, 2)));

  // Truncates the fractional digits with exponent.
  testAllModes(
      makeFlatVector<std::string>(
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
          {1'123'456,
           1'123'457,
           0,
           12,
           13,
           12'345'678,
           12'345'679,
           12'345'678'912'345,
           12'345'678'912'346},
          DECIMAL(20, 4)));

  testAllModes(
      makeFlatVector<std::string>(
          {'-' + std::string(36, '9') + ".99",
           std::string(36, '9') + ".99",
           "123456789012345678901234.567"}),
      makeFlatVector<int128_t>(
          {
              DecimalUtil::kLongDecimalMin,
              DecimalUtil::kLongDecimalMax,
              HugeInt::build(
                  669'260,
                  10'962'463'713'375'599'297U), // 12345678901234567890123457
          },
          DECIMAL(38, 2)));

  testAllModes(
      makeFlatVector<std::string>(
          {'-' + std::string(38, '9'),
           std::string(38, '9'),
           "1.9" + std::string(67, '9'),
           "1.9" + std::string(67, '9') + "e2",
           "1000.9" + std::string(67, '9') + "e-2"}),
      makeFlatVector<int128_t>(
          {DecimalUtil::kLongDecimalMin,
           DecimalUtil::kLongDecimalMax,
           2,
           200,
           10},
          DECIMAL(38, 0)));

  testAllModes(
      makeFlatVector<std::string>(
          {"0." + std::string(38, '9') + "2",
           "99." + std::string(36, '9') + "2e-2"}),
      makeConstant<int128_t>(DecimalUtil::kLongDecimalMax, 2, DECIMAL(38, 38)));

  // Spark trims leading/trailing whitespace before casting, so these are
  // valid. Interior whitespace (e.g. "1. 23") remains invalid.
  testAllModes(
      makeFlatVector<std::string>({"1.23 ", " 1.23"}),
      makeFlatVector<int128_t>({1, 1}, DECIMAL(38, 0)));
  testAllModes(
      makeFlatVector<std::string>(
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
           -30'000,
           -30'000,
           -30'000},
          DECIMAL(12, 2)));

  // Legacy casts and 'try_cast' return NULL for invalid strings and for values
  // that overflow the target precision and scale, and ANSI casts throw.
  auto testInvalid = [&](const std::string& value,
                         const TypePtr& type,
                         const std::string& reason) {
    SCOPED_TRACE(value);
    const auto nulls = BaseVector::createNullConstant(type, 1, pool());
    testAllModes(
        makeFlatVector<std::string>({value}),
        nulls,
        fmt::format(
            "Cannot cast VARCHAR '{}' to {}. {}",
            value,
            type->toString(),
            reason),
        nulls);
  };

  // Overflows when parsing whole digits.
  testInvalid(std::string(280, '9'), DECIMAL(38, 0), "Value too large.");

  // Overflows when parsing fractional digits.
  testInvalid(
      std::string(36, '9') + ".23456", DECIMAL(38, 10), "Value too large.");
  testInvalid(
      "0." + std::string(38, '9') + "6", DECIMAL(38, 38), "Value too large.");

  testInvalid("0.0444a", DECIMAL(38, 0), "Value is not a number.");
  testInvalid("", DECIMAL(38, 0), "Value is not a number. Input is empty.");

  // Exponent > LongDecimalType::kMaxPrecision.
  testInvalid("1.23e67", DECIMAL(38, 0), "Value too large.");

  // Forcing the scale to be zero overflows.
  testInvalid("20908.23e35", DECIMAL(38, 0), "Value too large.");

  // Rescale overflows.
  testInvalid("111111111111111111.23", DECIMAL(38, 38), "Value too large.");

  testInvalid(
      "23e-5d",
      DECIMAL(38, 0),
      "Value is not a number. Non-digit character is not allowed in the exponent part.");

  // Interior whitespace stays invalid; leading/trailing cases are valid and
  // covered above.
  testInvalid("1. 23", DECIMAL(38, 0), "Value is not a number.");
  testInvalid(
      "-3E+ 2",
      DECIMAL(12, 2),
      "Value is not a number. Non-digit character is not allowed in the exponent part.");

  testInvalid(
      "-3E+2.1",
      DECIMAL(12, 2),
      "Value is not a number. Non-digit character is not allowed in the exponent part.");
  testInvalid(
      "-3E+",
      DECIMAL(12, 2),
      "Value is not a number. The exponent part only contains sign.");
  testInvalid(
      "-3E-",
      DECIMAL(12, 2),
      "Value is not a number. The exponent part only contains sign.");
  testInvalid(
      "9e",
      DECIMAL(12, 2),
      "Value is not a number. The exponent part is empty.");
  testInvalid(
      "09{xi+yD", DECIMAL(12, 2), "Value is not a number. Chars are invalid.");
}

TEST_F(SparkCastExprTest, stringToTimestamp) {
  testAllModes(
      makeNullableFlatVector<std::string>({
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
      }),
      makeNullableFlatVector<Timestamp>({
          Timestamp(0, 0),
          Timestamp(7'200, 0),
          Timestamp(-7'200, 0),
          Timestamp(946'684'800, 0),
          Timestamp(0, 0),
          Timestamp(946'729'316, 0),
          std::nullopt,
          Timestamp(1'426'680'197, 0),
          Timestamp(1'426'680'197, 0),
          Timestamp(1'426'680'197, 0),
          Timestamp(1'426'680'197, 0),
          Timestamp(1'426'680'197, 123'000'000),
          Timestamp(1'426'680'197, 123'000'000),
          Timestamp(1'426'680'197, 456'000'000),
          Timestamp(1'426'680'197, 456'000'000),
      }));
  testAllModes(
      makeFlatVector<std::string>({
          "2000-01-01T12:21:56",
          " 2000-01-01 12:21:56 ",
          "\n\f\r\t\n\u001F 2000-01-01 12:21:56\u000B\u001C\u001D\u001E",
      }),
      makeFlatVector<Timestamp>({
          Timestamp(946'729'316, 0),
          Timestamp(946'729'316, 0),
          Timestamp(946'729'316, 0),
      }));

  // Legacy casts and 'try_cast' return NULL for invalid strings, and ANSI casts
  // throw.
  for (const auto* value : {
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
       }) {
    SCOPED_TRACE(value);
    testAllModes(
        makeFlatVector<std::string>({value}),
        makeAllNullFlatVector<Timestamp>(1),
        "Unable to parse timestamp value",
        makeAllNullFlatVector<Timestamp>(1));
  }

  setTimezone("Asia/Shanghai");
  testAllModes(
      makeFlatVector<std::string>(
          {"1970-01-01 00:00:00",
           "1970-01-01 08:00:00",
           "1970-01-01 08:00:59",
           "1970"}),
      makeFlatVector<Timestamp>(
          {Timestamp(-8 * 3'600, 0),
           Timestamp(0, 0),
           Timestamp(59, 0),
           Timestamp(-8 * 3'600, 0)}));
}

TEST_F(SparkCastExprTest, stringToTimestampUtc) {
  // Basic cases: stored as-is, not subject to session timezone adjustment.
  testAllModes(
      makeFlatVector<std::string>(
          {"1970-01-01",
           "1970-01-01 00:00:00",
           "2000-01-01",
           "2000-01-01 12:21:56",
           "2015-03-18T12:03:17",
           "2015-03-18 12:03:17.123"}),
      makeFlatVector<Timestamp>(
          {Timestamp(0, 0),
           Timestamp(0, 0),
           Timestamp(946'684'800, 0),
           Timestamp(946'729'316, 0),
           Timestamp(1'426'680'197, 0),
           Timestamp(1'426'680'197, 123'000'000)},
          TIMESTAMP_UTC()));

  // Timezone suffix is accepted but ignored.
  testAllModes(
      makeFlatVector<std::string>(
          {"1970-01-01 00:00:00-02:00",
           "1970-01-01 00:00:00 +02:00",
           "2015-03-18T12:03:17Z",
           "2015-03-18 12:03:17 America/Los_Angeles"}),
      makeFlatVector<Timestamp>(
          {Timestamp(0, 0),
           Timestamp(0, 0),
           Timestamp(1'426'680'197, 0),
           Timestamp(1'426'680'197, 0)},
          TIMESTAMP_UTC()));

  // Session timezone does not affect TIMESTAMP_UTC.
  setTimezone("Asia/Shanghai");
  testAllModes(
      makeFlatVector<std::string>(
          {"1970-01-01 00:00:00", "1970-01-01 08:00:00"}),
      makeFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(28'800, 0)}, TIMESTAMP_UTC()));

  // Leading and trailing whitespace is stripped before parsing.
  testAllModes(
      makeFlatVector<std::string>(
          {"\n\f\r\t\n\x1f 2000-01-01 12:21:56\v\x1c\x1d\x1e"}),
      makeFlatVector<Timestamp>({Timestamp(946'729'316, 0)}, TIMESTAMP_UTC()));

  // Outer whitespace trimming: trailing/leading spaces, tabs, and newlines
  // around a date-only string are trimmed by CastExpr before the parser
  // sees the input. These must remain valid through the full cast path.
  testAllModes(
      makeFlatVector<std::string>(
          {"2015-03-18 ", "\t2015-03-18\n", "2015-03-18\t", "2015-03-18\n"}),
      makeFlatVector<Timestamp>(
          {Timestamp(1'426'636'800, 0),
           Timestamp(1'426'636'800, 0),
           Timestamp(1'426'636'800, 0),
           Timestamp(1'426'636'800, 0)},
          TIMESTAMP_UTC()));

  // Legacy casts and 'try_cast' return NULL for invalid strings, and ANSI casts
  // throw.
  {
    const auto nulls =
        makeNullableFlatVector<Timestamp>({std::nullopt}, TIMESTAMP_UTC());
    testAllModes(
        makeFlatVector<std::string>({"INVALID"}),
        nulls,
        "Unable to parse timestamp value",
        nulls);
  }
}

TEST_F(SparkCastExprTest, stringToDate) {
  testAllModes(
      makeNullableFlatVector<std::string>(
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
           std::nullopt}),
      makeNullableFlatVector<int32_t>(
          {0,
           18'262,
           60'577,
           -5,
           -57'604,
           -18'262,
           3'789'742,
           1,
           1,
           1,
           1,
           0,
           std::nullopt},
          DATE()));
  testAllModes(
      makeFlatVector<std::string>(
          {"12345",
           "2015",
           "2015-03",
           "2015-03-18T",
           "2015-03-18T123123",
           "2015-03-18 123142",
           "2015-03-18 (BC)",
           "\n\f\r\t\n\u001F 2015-03-18T\u000B\u001C\u001D\u001E"}),
      makeFlatVector<int32_t>(
          {3'789'391, 16'436, 16'495, 16'512, 16'512, 16'512, 16'512, 16'512},
          DATE()));

  // Legacy casts and 'try_cast' return NULL for invalid strings, and ANSI casts
  // throw.
  const auto nulls = makeNullableFlatVector<int32_t>({std::nullopt}, DATE());
  for (const auto* value : {
           "2012-Oct-23", // Invalid format.
           "2015-03-18X",
           "2015/03/18", // Wrong separator.
           "2015.03.18",
           "20150318",
           "2015-031-8",
           "2015-13-01", // Invalid month.
           "2015-02-30", // Invalid day.
           "-1-1-1",
           "-11-1-1",
           "-111-1-1",
           "- 1111-1-1",
       }) {
    SCOPED_TRACE(value);
    testAllModes(
        makeFlatVector<std::string>({value}),
        nulls,
        fmt::format(
            "Cannot cast VARCHAR '{}' to DATE. Unable to parse date value: "
            "\"{}\". Valid date string patterns include ([y]y*, [y]y*-[m]m*, "
            "[y]y*-[m]m*-[d]d*, [y]y*-[m]m*-[d]d* *, "
            "[y]y*-[m]m*-[d]d*T*), and any pattern prefixed with [+-]",
            value,
            value),
        nulls);
  }
}

TEST_F(SparkCastExprTest, stringToTime) {
  testAllModes(
      makeFlatVector<std::string>(
          {"00:00:00",
           "01:30:00",
           "12:03:17.123",
           "12:03:17.123456",
           " 12:30:45 ",
           "12:30"}),
      makeFlatVector<int64_t>(
          {0,
           5'400'000'000,
           43'397'123'000,
           43'397'123'456,
           45'045'000'000,
           45'000'000'000},
          TIME_MICRO_UTC()));

  // Legacy casts and 'try_cast' return NULL for invalid strings, and ANSI casts
  // throw.
  const auto nulls =
      makeNullableFlatVector<int64_t>({std::nullopt}, TIME_MICRO_UTC());
  for (const auto* value : {"24:00:00", "12:60:00", "12:30:60", "abc", ""}) {
    SCOPED_TRACE(value);
    testAllModes(
        makeFlatVector<std::string>({value}),
        nulls,
        fmt::format(
            "Cannot cast VARCHAR '{}' to {}",
            value,
            TIME_MICRO_UTC()->toString()),
        nulls);
  }

  // TODO: Spark truncates the value to microseconds.
  testAllModes(
      makeFlatVector<std::string>({"12:30:45.1234567"}),
      nulls,
      fmt::format(
          "Cannot cast VARCHAR '12:30:45.1234567' to {}",
          TIME_MICRO_UTC()->toString()),
      nulls);
}

TEST_F(SparkCastExprTest, timestampToIntegral) {
  testAllModes(
      makeFlatVector<Timestamp>({
          Timestamp(0, 0),
          Timestamp(1, 0),
          Timestamp(10, 0),
          Timestamp(-1, 0),
          Timestamp(-10, 0),
          Timestamp(-1, 500'000),
          Timestamp(-2, 999'999),
          Timestamp(-10, 999'999),
          Timestamp(1, 999'999),
          Timestamp(-1, 1),
          Timestamp(1'234'567, 500'000),
          Timestamp(-9'876'543, 1'234),
          Timestamp(1'727'181'032, 0),
          Timestamp(-1'727'181'032, 0),
          Timestamp(9'223'372'036'854, 775'807'000),
          Timestamp(-9'223'372'036'855, 224'192'000),
      }),
      makeFlatVector<int64_t>({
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
          1'234'567,
          -9'876'543,
          1'727'181'032,
          -1'727'181'032,
          9'223'372'036'854,
          -9'223'372'036'855,
      }));

  auto testLimits = [&]<typename T>() {
    testAllModes(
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
  };
  testLimits.operator()<int8_t>();
  testLimits.operator()<int16_t>();
  testLimits.operator()<int32_t>();

  // Truncates the fractional seconds.
  testAllModes(
      makeFlatVector<Timestamp>({
          Timestamp(17, 500'000'000),
          Timestamp(17, 1'000),
          Timestamp(17, 999'999'000),
          Timestamp(17, 600'000'000),
          Timestamp(17, 400'000'000),
          Timestamp(17, 555'000'000),
          Timestamp(12 * 3'600, 0),
          Timestamp(12 * 3'600, 120'000'000),
          Timestamp(12 * 3'600, 345'600'000),
          Timestamp(1 * 3'600 + 2 * 60 + 3, 555'550'000),
          Timestamp(23 * 3'600 + 59 * 60 + 59, 999'900'000),
      }),
      makeFlatVector<int32_t>({
          17,
          17,
          17,
          17,
          17,
          17,
          43'200,
          43'200,
          43'200,
          3'723,
          86'399,
      }));
  testAllModes(
      makeFlatVector<Timestamp>({
          Timestamp(1 * 3'600 + 2 * 60 + 3, 555'550'000),
          Timestamp(23 * 3'600 + 59 * 60 + 59, 999'900'000),
      }),
      makeFlatVector<int64_t>({3'723, 86'399}));

  testAllModes(
      makeFlatVector<Timestamp>({
          Timestamp(1'740'470'426, 0),
          Timestamp(2'147'483'647, 0),
      }),
      makeFlatVector<int32_t>({1'740'470'426, 2'147'483'647}));

  // Legacy casts and 'try_cast' return NULL on overflow, and ANSI casts throw.
  // Values that fit cast normally next to values that overflow.
  auto testOverflow = [&](const VectorPtr& input, const VectorPtr& expected) {
    const auto& type = expected->type();
    SCOPED_TRACE(type->toString());
    testAllModes(
        input,
        expected,
        fmt::format(
            "cannot be cast to \"{}\" due to an overflow", type->toString()),
        expected);
  };
  const auto overflowInput = makeFlatVector<Timestamp>({
      Timestamp(1'740'470'426, 0),
      Timestamp(2'147'483'647, 0),
      Timestamp(9'223'372'036'854, 775'807'000),
      Timestamp(-9'223'372'036'855, 224'192'000),
  });
  testOverflow(
      overflowInput, BaseVector::createNullConstant(TINYINT(), 4, pool()));
  testOverflow(
      overflowInput, BaseVector::createNullConstant(SMALLINT(), 4, pool()));
  testOverflow(
      overflowInput,
      makeNullableFlatVector<int32_t>(
          {1'740'470'426, 2'147'483'647, std::nullopt, std::nullopt}));

  // ANSI casts throw at the first overflow, so negative overflows need their
  // own input.
  const auto negativeOverflow =
      makeFlatVector<Timestamp>({Timestamp(-9'223'372'036'855, 224'192'000)});
  for (const auto& type :
       std::vector<TypePtr>{TINYINT(), SMALLINT(), INTEGER()}) {
    testOverflow(
        negativeOverflow, BaseVector::createNullConstant(type, 1, pool()));
  }

  // Legacy casts and 'try_cast' return NULL for timestamps that do not fit in
  // microseconds, and ANSI casts throw.
  {
    const auto nulls = makeNullableFlatVector<int64_t>({std::nullopt});
    testAllModes(
        makeFlatVector<Timestamp>({Timestamp(9'223'372'036'856, 0)}),
        nulls,
        "Could not convert Timestamp(9223372036856, 0) to microseconds",
        nulls);
  }
}

TEST_F(SparkCastExprTest, timestampToString) {
  testAllModes(
      makeNullableFlatVector<Timestamp>({
          Timestamp(-946'684'800, 0),
          Timestamp(-7'266, 0),
          Timestamp(0, 0),
          Timestamp(946'684'800, 0),
          Timestamp(9'466'848'000, 0),
          Timestamp(94'668'480'000, 0),
          Timestamp(946'729'316, 0),
          Timestamp(946'729'316, 123),
          Timestamp(946'729'316, 100'000'000),
          Timestamp(946'729'316, 129'900'000),
          Timestamp(946'729'316, 123'456'789),
          Timestamp(7'266, 0),
          Timestamp(-50'049'331'200, 0),
          Timestamp(253'405'036'800, 0),
          Timestamp(-62'480'037'600, 0),
          std::nullopt,
      }),
      makeNullableFlatVector<std::string>({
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
      }));

  const auto input = makeNullableFlatVector<Timestamp>({
      Timestamp(-946'684'800, 0),
      Timestamp(-7'266, 0),
      Timestamp(0, 0),
      Timestamp(61, 10),
      Timestamp(3'600, 0),
      Timestamp(946'684'800, 0),
      Timestamp(946'729'316, 0),
      Timestamp(946'729'316, 123),
      Timestamp(946'729'316, 100'000'000),
      Timestamp(946'729'316, 129'900'000),
      Timestamp(946'729'316, 123'456'789),
      Timestamp(7'266, 0),
      std::nullopt,
  });

  setTimezone("America/Los_Angeles");
  testAllModes(
      input,
      makeNullableFlatVector<std::string>({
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
      }));

  setTimezone("Asia/Shanghai");
  testAllModes(
      input,
      makeNullableFlatVector<std::string>({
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
      }));
}

// Casting TIMESTAMP to TIMESTAMP_UTC applies the session timezone offset, so
// that the local timestamp is preserved as a UTC epoch in TIMESTAMP_UTC.
TEST_F(SparkCastExprTest, timestampToTimestampUtc) {
  // No session timezone: identity cast.
  testAllModes(
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'000'000'000, 123), std::nullopt},
          TIMESTAMP()),
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'000'000'000, 123), std::nullopt},
          TIMESTAMP_UTC()));

  // America/Los_Angeles (PST = UTC-8): 2020-01-01 00:00:00 UTC
  // → local 2019-12-31 16:00:00 → stored as epoch 1577808000.
  setTimezone("America/Los_Angeles");
  testAllModes(
      makeFlatVector<Timestamp>({Timestamp(1'577'836'800, 0)}, TIMESTAMP()),
      makeFlatVector<Timestamp>(
          {Timestamp(1'577'808'000, 0)}, TIMESTAMP_UTC()));

  // Asia/Kolkata (IST = UTC+5:30): epoch 0 → local 05:30:00
  // → stored as epoch 19800.
  setTimezone("Asia/Kolkata");
  testAllModes(
      makeFlatVector<Timestamp>({Timestamp(0, 0)}, TIMESTAMP()),
      makeFlatVector<Timestamp>({Timestamp(19'800, 0)}, TIMESTAMP_UTC()));
}

TEST_F(SparkCastExprTest, timestampUtcToString) {
  // Basic formatting: output reflects the stored UTC time directly.
  testAllModes(
      makeFlatVector<Timestamp>(
          {Timestamp(0, 0),
           Timestamp(946'684'800, 0),
           Timestamp(946'729'316, 0),
           Timestamp(1'426'680'197, 0),
           Timestamp(1'426'680'197, 123'000'000),
           Timestamp(1'426'680'197, 123'456'000)},
          TIMESTAMP_UTC()),
      makeFlatVector<std::string>(
          {"1970-01-01 00:00:00",
           "2000-01-01 00:00:00",
           "2000-01-01 12:21:56",
           "2015-03-18 12:03:17",
           "2015-03-18 12:03:17.123",
           "2015-03-18 12:03:17.123456"}));

  // Session timezone does not affect TIMESTAMP_UTC output.
  setTimezone("Asia/Shanghai");
  testAllModes(
      makeFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(946'729'316, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<std::string>(
          {"1970-01-01 00:00:00", "2000-01-01 12:21:56"}));
}

TEST_F(SparkCastExprTest, timestampUtcToDate) {
  // 2020-01-01 → day 18262, and epoch → 1970-01-01 (day 0).
  testAllModes(
      makeFlatVector<Timestamp>(
          {Timestamp(1'577'836'800, 0), Timestamp(0, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<int32_t>({18'262, 0}, DATE()));

  testAllModes(
      makeFlatVector<Timestamp>(
          {Timestamp(kMaxTimestampUtcDays * 86'400, 0),
           Timestamp(-kMaxTimestampUtcDays * 86'400, 0)},
          TIMESTAMP_UTC()),
      makeFlatVector<int32_t>(
          {kMaxTimestampUtcDays, -kMaxTimestampUtcDays}, DATE()));

  // Legacy and ANSI casts throw on overflow, and 'try_cast' returns NULL.
  {
    const auto nulls = makeNullableFlatVector<int32_t>({std::nullopt}, DATE());
    for (const auto days :
         {kMaxTimestampUtcDays + 1, -kMaxTimestampUtcDays - 1}) {
      SCOPED_TRACE(days);
      testAllModes(
          makeFlatVector<Timestamp>(
              {Timestamp(days * 86'400, 0)}, TIMESTAMP_UTC()),
          "Date value is out of range for TIMESTAMP_UTC",
          nulls);
    }
  }

  // Kolkata (UTC+5:30) would shift -19800s to day 0; UTC gives day -1.
  setTimezone("Asia/Kolkata");
  testAllModes(
      makeFlatVector<Timestamp>(
          {Timestamp(-19'800, 0), Timestamp(1'577'836'800, 0)},
          TIMESTAMP_UTC()),
      makeFlatVector<int32_t>({-1, 18'262}, DATE()));
}

// Casting TIMESTAMP_UTC to TIMESTAMP converts the stored local timestamp
// epoch back to a UTC epoch using the session timezone.
TEST_F(SparkCastExprTest, timestampUtcToTimestamp) {
  // No session timezone: identity cast.
  testAllModes(
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'000'000'000, 123), std::nullopt},
          TIMESTAMP_UTC()),
      makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'000'000'000, 123), std::nullopt},
          TIMESTAMP()));

  // America/Los_Angeles (PST = UTC-8): stored epoch 1577808000
  // → local 2019-12-31 16:00:00 → UTC 2020-01-01 00:00:00 = epoch 1577836800.
  setTimezone("America/Los_Angeles");
  testAllModes(
      makeFlatVector<Timestamp>({Timestamp(1'577'808'000, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>({Timestamp(1'577'836'800, 0)}, TIMESTAMP()));

  // Asia/Kolkata (IST = UTC+5:30): stored epoch 19800
  // → local 05:30:00 → UTC 00:00:00 = epoch 0.
  setTimezone("Asia/Kolkata");
  testAllModes(
      makeFlatVector<Timestamp>({Timestamp(19'800, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>({Timestamp(0, 0)}, TIMESTAMP()));

  // Casting in a timezone where the stored local time falls in a DST gap does
  // not throw. On 1941-12-25 in Hong Kong, clocks jumped from HKWT (UTC+8) to
  // JST (UTC+9), making midnight nonexistent. Spark adjusts to 00:30:00 JST,
  // which is 1941-12-24 15:30:00 UTC.
  setTimezone("Asia/Hong_Kong");
  testAllModes(
      makeFlatVector<Timestamp>({Timestamp(-884'217'600, 0)}, TIMESTAMP_UTC()),
      makeFlatVector<Timestamp>({Timestamp(-884'248'200, 0)}, TIMESTAMP()));
}

TEST_F(SparkCastExprTest, dateToTimestamp) {
  // Casting a date in a timezone where midnight falls in a gap (nonexistent
  // local time) does not throw. Spark adjusts to the post-transition time
  // instead. On 1941-12-25 in Hong Kong, clocks jumped from HKWT (UTC+8) to JST
  // (UTC+9), making midnight nonexistent. Spark adjusts to 00:30:00 JST, which
  // is 1941-12-24 15:30:00 UTC.
  setTimezone("Asia/Hong_Kong");
  testAllModes(
      makeFlatVector<int32_t>({-10'234}, DATE()),
      makeFlatVector<Timestamp>({Timestamp(-884'248'200, 0)}, TIMESTAMP()));
}

TEST_F(SparkCastExprTest, dateToTimestampUtc) {
  // Day 0 = 1970-01-01, and day 18262 = 2020-01-01.
  testAllModes(
      makeFlatVector<int32_t>({0, 18'262}, DATE()),
      makeFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(1'577'836'800, 0)}, TIMESTAMP_UTC()));

  testAllModes(
      makeFlatVector<int32_t>(
          {kMaxTimestampUtcDays, -kMaxTimestampUtcDays}, DATE()),
      makeFlatVector<Timestamp>(
          {Timestamp(kMaxTimestampUtcDays * 86'400, 0),
           Timestamp(-kMaxTimestampUtcDays * 86'400, 0)},
          TIMESTAMP_UTC()));

  // Legacy and ANSI casts throw on overflow, and 'try_cast' returns NULL.
  {
    const auto nulls =
        makeNullableFlatVector<Timestamp>({std::nullopt}, TIMESTAMP_UTC());
    for (const auto days :
         {kMaxTimestampUtcDays + 1, -kMaxTimestampUtcDays - 1}) {
      SCOPED_TRACE(days);
      testAllModes(
          makeFlatVector<int32_t>({static_cast<int32_t>(days)}, DATE()),
          "Date value is out of range for TIMESTAMP_UTC",
          nulls);
    }
  }

  // Timezone must not affect the result.
  setTimezone("America/Los_Angeles");
  testAllModes(
      makeFlatVector<int32_t>({18'262}, DATE()),
      makeFlatVector<Timestamp>(
          {Timestamp(1'577'836'800, 0)}, TIMESTAMP_UTC()));
}

TEST_F(SparkCastExprTest, arrayToArray) {
  testAllModes(
      makeArrayVector<StringView>({{"1", "2", "3"}}),
      makeArrayVector<int64_t>({{1, 2, 3}}));

  // TODO: Spark ANSI casts throw for invalid elements.
  testAllModes(
      makeArrayVector<StringView>({{"4", "a", "6"}, {"b", "c", "d"}}),
      makeNullableArrayVector<int64_t>({
          {4, std::nullopt, 6},
          {std::nullopt, std::nullopt, std::nullopt},
      }));
  testAllModes(
      makeNestedArrayVectorFromJson<std::string>({
          R"( [["1", "2", "3"], ["4", "a", "6"]] )",
          R"( [["b", "c", "d"], ["x", "7", "z"]] )",
      }),
      makeNestedArrayVectorFromJson<int64_t>({
          "[[1, 2, 3], [4, null, 6]]",
          "[[null, null, null], [null, 7, null]]",
      }));
}

// Casts only map values, since Spark doesn't allow casting if the map keys can
// become null.
TEST_F(SparkCastExprTest, mapToMap) {
  testAllModes(
      makeMapVectorFromJson<int64_t, std::string>({
          R"( {1:"1", 2:"2", 3:"3"} )",
      }),
      makeMapVectorFromJson<int64_t, int64_t>({
          "{1:1, 2:2, 3:3}",
      }));

  // TODO: Spark ANSI casts throw for invalid values.
  testAllModes(
      makeMapVectorFromJson<int64_t, std::string>({
          R"( {1:"4", 2:"a", 3:"6"} )",
          R"( {1:"b", 2:"c", 3:"d"} )",
      }),
      makeMapVectorFromJson<int64_t, int64_t>({
          "{1:4, 2:null, 3:6}",
          "{1:null, 2:null, 3:null}",
      }));
}

TEST_F(SparkCastExprTest, rowToRow) {
  testAllModes(
      makeRowVector({
          makeFlatVector<StringView>({"1"}),
          makeFlatVector<StringView>({"2"}),
          makeFlatVector<StringView>({"3"}),
      }),
      makeRowVector({
          makeFlatVector<int64_t>({1}),
          makeFlatVector<int64_t>({2}),
          makeFlatVector<int64_t>({3}),
      }));

  // TODO: Spark ANSI casts throw for invalid fields.
  testAllModes(
      makeRowVector({
          makeFlatVector<StringView>({"4", "b"}),
          makeFlatVector<StringView>({"a", "c"}),
          makeFlatVector<StringView>({"6", "d"}),
      }),
      makeRowVector({
          makeNullableFlatVector<int64_t>({4, std::nullopt}),
          makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt}),
          makeNullableFlatVector<int64_t>({6, std::nullopt}),
      }));
}

} // namespace
} // namespace facebook::velox::test
