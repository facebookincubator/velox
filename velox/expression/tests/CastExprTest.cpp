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

#include "velox/expression/CastExpr.h"
#include <limits>
#include "velox/buffer/Buffer.h"
#include "velox/common/base/VeloxException.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/Memory.h"
#include "velox/common/testutil/OptionalEmpty.h"
#include "velox/expression/VectorFunction.h"
#include "velox/functions/Macros.h"
#include "velox/functions/Registerer.h"
#include "velox/functions/prestosql/tests/CastBaseTest.h"
#include "velox/functions/prestosql/tests/utils/FunctionBaseTest.h"
#include "velox/functions/sparksql/types/CalendarInterval.h"
#include "velox/type/Type.h"
#include "velox/type/tests/utils/CustomTypesForTesting.h"
#include "velox/type/tz/TimeZoneMap.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/TypeAliases.h"

using namespace facebook::velox;
namespace facebook::velox::test {
namespace {
template <typename TExecParams>
struct ErrorOnOddFunctionElseUnknown {
  VELOX_DEFINE_FUNCTION_TYPES(TExecParams);

  FOLLY_ALWAYS_INLINE void call(
      out_type<UnknownValue> /*out*/,
      const int32_t input) {
    // Function will always throw an error on odd input.
    if (input % 2 != 0) {
      VELOX_USER_FAIL("ErrorOnOddElseUnknown Function: {}", input);
    }
  }
};

class CastExprTest : public functions::test::CastBaseTest {
 protected:
  CastExprTest() {
    registerFunction<ErrorOnOddFunctionElseUnknown, UnknownValue, int32_t>(
        {"error_on_odd_else_unknown"});
  }

  std::shared_ptr<core::ConstantTypedExpr> makeConstantNullExpr(TypeKind kind) {
    return std::make_shared<core::ConstantTypedExpr>(
        createType(kind, {}), variant(kind));
  }

  // Checks CAST and TRY_CAST from VARCHAR to 'typeName' (real or double) with
  // cast_string_to_floating_point_lenient_inf_nan set: every C-style spelling
  // of infinity and NaN is accepted, an overflowing number still gives
  // infinity, and the inputs that fast_float would also parse but Presto
  // rejects stay rejected.
  template <typename T>
  void testLenientInfNanCast(
      const std::string& typeName,
      const std::string& typeNameInErrors) {
    const T kInfinity = std::numeric_limits<T>::infinity();
    const T kNotANumber = std::numeric_limits<T>::quiet_NaN();

    std::vector<std::optional<std::string>> inputs;
    std::vector<std::optional<T>> expected;
    for (const auto& text :
         {"inf",
          "Inf",
          "INF",
          "+inf",
          "infinity",
          "INFINITY",
          "InfiNiTy",
          "+infinity",
          "Infinity",
          "+Infinity",
          " inf ",
          "\tINFINITY\n",
          "1e400"}) {
      inputs.push_back(text);
      expected.push_back(kInfinity);
    }
    for (const auto& text :
         {"-inf",
          "-INF",
          "-infinity",
          "-InfiNiTy",
          "-Infinity",
          "  -inf  ",
          "-1e400"}) {
      inputs.push_back(text);
      expected.push_back(-kInfinity);
    }
    for (const auto& text :
         {"nan", "NAN", "nAn", "NaN", "+nan", "-nan", "-NaN", " nan "}) {
      inputs.push_back(text);
      expected.push_back(kNotANumber);
    }
    testCast<std::string, T>(typeName, inputs, expected);
    testTryCast<std::string, T>(typeName, inputs, expected);
    // The same through constant and dictionary encodings.
    testCast(
        makeNullableFlatVector<std::string>(inputs),
        makeNullableFlatVector<T>(expected));

    // Partial words, trailing characters, a space between the sign and the
    // word, and the nan(n-char-sequence) form are still rejected.
    const std::vector<std::string> invalid = {
        "in",
        "infinit",
        "infinityy",
        "inf.",
        "- inf",
        "na",
        "nan.",
        "nan(1)",
        "nan()",
        "nan(ind)",
        "1.2a",
        "",
        "   "};
    std::vector<std::optional<std::string>> invalidInputs;
    for (const auto& text : invalid) {
      testInvalidCast<std::string>(
          typeName,
          {text},
          fmt::format(
              "Cannot cast VARCHAR '{}' to {}", text, typeNameInErrors));
      invalidInputs.push_back(text);
    }
    testTryCast<std::string, T>(
        typeName,
        invalidInputs,
        std::vector<std::optional<T>>(invalidInputs.size(), std::nullopt));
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
  }

  template <TypeKind KIND>
  void testDecimalToIntegralCastsOutOfBounds() {
    using NativeType = typename TypeTraits<KIND>::NativeType;
    VELOX_CHECK(!(std::is_same<int64_t, NativeType>::value));
    const auto tooSmall =
        static_cast<int64_t>(std::numeric_limits<int32_t>::min()) - 1;
    const auto tooBig =
        static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;

    VELOX_ASSERT_THROW(
        testCast(
            makeFlatVector<int64_t>({0, tooSmall}, DECIMAL(10, 0)),
            makeFlatVector<NativeType>(0, 0)),
        fmt::format(
            "Cannot cast DECIMAL(10, 0) '-2147483649' to {}. Out of bounds.",
            TypeTraits<KIND>::name));

    VELOX_ASSERT_THROW(
        testCast(
            makeFlatVector<int128_t>({0, tooSmall}, DECIMAL(19, 0)),
            makeFlatVector<NativeType>(0, 0)),
        fmt::format(
            "Cannot cast DECIMAL(19, 0) '-2147483649' to {}. Out of bounds.",
            TypeTraits<KIND>::name));

    VELOX_ASSERT_THROW(
        testCast(
            makeFlatVector<int64_t>({0, tooBig}, DECIMAL(10, 0)),
            makeFlatVector<NativeType>(0, 0)),
        fmt::format(
            "Cannot cast DECIMAL(10, 0) '2147483648' to {}. Out of bounds.",
            TypeTraits<KIND>::name));

    VELOX_ASSERT_THROW(
        testCast(
            makeFlatVector<int128_t>({0, tooBig}, DECIMAL(19, 0)),
            makeFlatVector<NativeType>(0, 0)),
        fmt::format(
            "Cannot cast DECIMAL(19, 0) '2147483648' to {}. Out of bounds.",
            TypeTraits<KIND>::name));
  }

  template <TypeKind KIND>
  void testDecimalToIntegralCastsOutOfBoundsSetNullOnFailure() {
    using NativeType = typename TypeTraits<KIND>::NativeType;
    VELOX_CHECK(!(std::is_same<int64_t, NativeType>::value));
    const auto tooSmall =
        static_cast<int64_t>(std::numeric_limits<int32_t>::min()) - 1;
    const auto tooBig =
        static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;

    testCast(
        makeNullableFlatVector<int64_t>(
            {0, tooSmall, 0, tooBig, 0, std::nullopt, 0}, DECIMAL(10, 0)),
        makeNullableFlatVector<NativeType>(
            {0, std::nullopt, 0, std::nullopt, 0, std::nullopt, 0}),
        true);

    testCast(
        makeNullableFlatVector<int128_t>(
            {0, tooSmall, 0, tooBig, 0, std::nullopt, 0}, DECIMAL(19, 0)),
        makeNullableFlatVector<NativeType>(
            {0, std::nullopt, 0, std::nullopt, 0, std::nullopt, 0}),
        true);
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
             -3 /*-2.6 rounds to -3*/,
             -2 /*-2.3 rounds to -2*/,
             -2,
             -1,
             0,
             55,
             57 /*57.49 rounds to 57*/,
             58 /*57.55 rounds to 58*/,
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
             -3 /*-2.55 rounds to -3*/,
             -2 /*-2.45 rounds to -2*/,
             -2,
             -1,
             0,
             55,
             55 /* 55.49 rounds to 55*/,
             56 /* 55.99 rounds to 56*/,
             69,
             72,
             std::nullopt}));
  }

  template <typename T>
  void testIntToDecimalCasts() {
    // integer to short decimal
    auto input = makeFlatVector<T>({-3, -2, -1, 0, 55, 69, 72});
    testCast(
        input,
        makeFlatVector<int64_t>(
            {-300, -200, -100, 0, 5'500, 6'900, 7'200}, DECIMAL(6, 2)));

    // integer to long decimal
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

    // Expected failures: allowed # of integers (precision - scale) in the
    // target
    VELOX_ASSERT_THROW(
        testCast(
            makeFlatVector<T>(std::vector<T>{std::numeric_limits<T>::min()}),
            makeFlatVector(std::vector<int64_t>{0}, DECIMAL(3, 1))),
        fmt::format(
            "Cannot cast {} '{}' to DECIMAL(3, 1)",
            CppToType<T>::name,
            std::to_string(std::numeric_limits<T>::min())));
    VELOX_ASSERT_THROW(
        testCast(
            makeFlatVector<T>(std::vector<T>{-100}),
            makeFlatVector(std::vector<int64_t>{0}, DECIMAL(17, 16))),
        fmt::format(
            "Cannot cast {} '-100' to DECIMAL(17, 16)", CppToType<T>::name));
    VELOX_ASSERT_THROW(
        testCast(
            makeFlatVector<T>(std::vector<T>{100}),
            makeFlatVector(std::vector<int64_t>{0}, DECIMAL(17, 16))),
        fmt::format(
            "Cannot cast {} '100' to DECIMAL(17, 16)", CppToType<T>::name));
  }

  std::string zeros(uint32_t numZeros) {
    return std::string(numZeros, '0');
  }
};

TEST_F(CastExprTest, basics) {
  testCast<int32_t, double>(
      "double", {1, 2, 3, 100, -100}, {1.0, 2.0, 3.0, 100.0, -100.0});
  testCast<int32_t, std::string>(
      "string", {1, 2, 3, 100, -100}, {"1", "2", "3", "100", "-100"});
  testCast<std::string, int8_t>(
      "tinyint", {"1", "2", "3", "100", "-100"}, {1, 2, 3, 100, -100});
  testCast<double, int>(
      "int",
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0},
      {2, 3, 4, 100, -100, 1, -2});
  testCast<double, double>(
      "double",
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0},
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0});
  testCast<double, std::string>(
      "string",
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0},
      {"1.888", "2.5", "3.6", "100.44", "-100.101", "1.0", "-2.0"});
  testCast<double, double>(
      "double",
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0},
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0});
  testCast<double, float>(
      "float",
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0},
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0});
  testCast<bool, std::string>("string", {true, false}, {"true", "false"});
  testCast<float, bool>(
      "boolean",
      {0.0,
       1.0,
       1.1,
       -1.1,
       0.5,
       -0.5,
       std::numeric_limits<float>::quiet_NaN(),
       std::numeric_limits<float>::infinity(),
       0.0000000000001},
      {false, true, true, true, true, true, true, true, true});
  testCast<std::string, float>(
      "float",
      {"1.888", "1.", "1", "1.7E308", "Infinity", "-Infinity", "NaN"},
      {1.888,
       1.0,
       1.0,
       std::numeric_limits<float>::infinity(),
       std::numeric_limits<float>::infinity(),
       -std::numeric_limits<float>::infinity(),
       std::numeric_limits<float>::quiet_NaN()});

  gflags::FlagSaver flagSaver;
  FLAGS_experimental_enable_legacy_cast = true;
  testCast<double, std::string>(
      "string",
      {1.888, 2.5, 3.6, 100.44, -100.101, 1.0, -2.0},
      {"1.888", "2.5", "3.6", "100.44", "-100.101", "1", "-2"});
}

TEST_F(CastExprTest, fromUnknownType) {
  testCast<UnknownValue, int8_t>(
      "tinyint", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, int16_t>(
      "smallint", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, int32_t>(
      "int", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, int64_t>(
      "bigint", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, float>(
      "float", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, double>(
      "double", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, std::string>(
      "string", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, bool>(
      "boolean", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, Timestamp>(
      "timestamp", {std::nullopt, std::nullopt}, {std::nullopt, std::nullopt});
  testCast<UnknownValue, int32_t>(
      "date",
      {std::nullopt, std::nullopt},
      {std::nullopt, std::nullopt},
      UNKNOWN(),
      DATE());
}

TEST_F(CastExprTest, realAndDoubleToString) {
  setLegacyCast(false);
  testCast<double, std::string>(
      "string",
      {
          12345678901234567000.0,
          123456789.01234567,
          10'000'000.0,
          12345.0,
          0.001,
          0.00012,
          0.0,
          -0.0,
          -0.00012,
          -0.001,
          -12345.0,
          -10'000'000.0,
          -123456789.01234567,
          -12345678901234567000.0,
          std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::quiet_NaN(),
          -std::numeric_limits<double>::quiet_NaN(),
      },
      {
          "1.2345678901234567E19",
          "1.2345678901234567E8",
          "1.0E7",
          "12345.0",
          "0.001",
          "1.2E-4",
          "0.0",
          "-0.0",
          "-1.2E-4",
          "-0.001",
          "-12345.0",
          "-1.0E7",
          "-1.2345678901234567E8",
          "-1.2345678901234567E19",
          "Infinity",
          "-Infinity",
          "NaN",
          "NaN",
      });
  testCast<float, std::string>(
      "string",
      {
          12345678000000000000.0,
          123456780.0,
          10'000'000.0,
          12345.0,
          0.001,
          0.00012,
          0.0,
          -0.0,
          -0.00012,
          -0.001,
          -12345.0,
          -10'000'000.0,
          -123456780.0,
          -12345678000000000000.0,
          std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::quiet_NaN(),
          -std::numeric_limits<float>::quiet_NaN(),
      },
      {
          "1.2345678E19",
          "1.2345678E8",
          "1.0E7",
          "12345.0",
          "0.001",
          "1.2E-4",
          "0.0",
          "-0.0",
          "-1.2E-4",
          "-0.001",
          "-12345.0",
          "-1.0E7",
          "-1.2345678E8",
          "-1.2345678E19",
          "Infinity",
          "-Infinity",
          "NaN",
          "NaN",
      });

  setLegacyCast(true);
  testCast<double, std::string>(
      "string",
      {
          12345678901234567000.0,
          123456789.01234567,
          10'000'000.0,
          12345.0,
          0.001,
          0.00012,
          0.0,
          -0.0,
          -0.00012,
          -0.001,
          -12345.0,
          -10'000'000.0,
          -123456789.01234567,
          -12345678901234567000.0,
          std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::quiet_NaN(),
          -std::numeric_limits<double>::quiet_NaN(),
      },
      {
          "1.2345678901234567e+19",
          "123456789.01234567",
          "10000000.0",
          "12345.0",
          "0.001",
          "0.00012",
          "0.0",
          "-0.0",
          "-0.00012",
          "-0.001",
          "-12345.0",
          "-10000000.0",
          "-123456789.01234567",
          "-1.2345678901234567e+19",
          "Infinity",
          "-Infinity",
          "NaN",
          "NaN",
      });
  testCast<float, std::string>(
      "string",
      {
          12345678000000000000.0,
          123456780.0,
          10'000'000.0,
          12345.0,
          0.001,
          0.00012,
          0.0,
          -0.0,
          -0.00012,
          -0.001,
          -12345.0,
          -10'000'000.0,
          -123456780.0,
          -12345678000000000000.0,
          std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::quiet_NaN(),
          -std::numeric_limits<float>::quiet_NaN(),
      },
      {
          "1.2345678295994466e+19",
          "123456784.0",
          "10000000.0",
          "12345.0",
          "0.0010000000474974513",
          "0.00011999999696854502",
          "0.0",
          "-0.0",
          "-0.00011999999696854502",
          "-0.0010000000474974513",
          "-12345.0",
          "-10000000.0",
          "-123456784.0",
          "-1.2345678295994466e+19",
          "Infinity",
          "-Infinity",
          "NaN",
          "NaN",
      });
}

TEST_F(CastExprTest, realAndDoubleToStringShortestDigits) {
  setLegacyCast(false);
  // Uses the fewest digits that round-trip. If one digit is enough, uses the
  // closest decimal with one or two digits, like Java's Double.toString.
  constexpr auto kMinDouble = std::numeric_limits<double>::denorm_min();
  testCast<double, std::string>(
      "string",
      {0.00001, 6.789311300963163E-4, -1.0E23, kMinDouble, 2 * kMinDouble},
      {"1.0E-5", "6.789311300963163E-4", "-1.0E23", "4.9E-324", "9.9E-324"});
  constexpr auto kMinReal = std::numeric_limits<float>::denorm_min();
  testCast<float, std::string>(
      "string",
      {1032205760.0f, -0.00001f, 3.0E-7f, kMinReal, 7 * kMinReal},
      {"1.03220576E9", "-1.0E-5", "3.0E-7", "1.4E-45", "9.8E-45"});
}

TEST_F(CastExprTest, stringToTimestamp) {
  std::vector<std::optional<std::string>> input{
      "1970-01-01",
      "1970-01-01 00:00 America/Sao_Paulo",
      "2000-01-01",
      "1970-01-01 00:00:00",
      "2000-01-01 12:21:56",
      "1970-01-01 00:00:00-02:00",
      "1970-01-01 00:00:00 +02",
      "1970-01-01 00:00:00 -0101",
      // Fully specified offset.
      "1970-01-02 00:00:00 +01:01:01.001",
      "1970-01-01 00:00:00 -01:01:01.001",
      // Offset with two digit milliseconds.
      "1970-01-02 00:00:00 +01:01:01.01",
      "1970-01-01 00:00:00 -01:01:01.01",
      // Offset with one digit milliseconds.
      "1970-01-02 00:00:00 +01:01:01.1",
      "1970-01-01 00:00:00 -01:01:01.1",
      // Offset without milliseconds.
      "1970-01-02 00:00:00 +01:01:01",
      "1970-01-01 00:00:00 -01:01:01",
      // Offset without seconds.
      "1970-01-02 00:00:00 +23:01",
      "1970-01-01 00:00:00 -23:01",
      // Offset without minutes.
      "1970-01-02 00:00:00 +23",
      "1970-01-01 00:00:00 -23",
      // Upper and lower limits of offsets.
      "2000-01-01 12:13:14.123+23:59:59.999",
      "2000-01-01 12:13:14.123-23:59:59.999",
      // Comma instead of period for decimal in offset.
      "1970-01-01 00:00:00 -01:01:01,001",
      // Trailing spaces after offset.
      "1970-01-02 00:00:00 +01:01:01.001   ",
      // Overflow of nanoseconds in offset.
      "1970-01-01 00:00:00.999 -01:01:01.002",
      // Underflow of nanoseconds in offset.
      "1970-01-02 00:00:00.001 +01:01:01.002",
      // No optional separators
      "1970-01-01 00:00:00 -010101001",
      // Maximum timestamp.
      "73326-09-11 20:14:45.247",
      // Minimum timestamp.
      "-69387-12-31 23:59:59.999",
      std::nullopt,
  };

  std::vector<std::optional<Timestamp>> expected{
      Timestamp(0, 0),
      Timestamp(10800, 0),
      Timestamp(946684800, 0),
      Timestamp(0, 0),
      Timestamp(946729316, 0),
      Timestamp(7200, 0),
      Timestamp(-7200, 0),
      Timestamp(3660, 0),
      Timestamp(82738, 999000000),
      Timestamp(3661, 1000000),
      Timestamp(82738, 990000000),
      Timestamp(3661, 10000000),
      Timestamp(82738, 900000000),
      Timestamp(3661, 100000000),
      Timestamp(82739, 0),
      Timestamp(3661, 0),
      Timestamp(3540, 0),
      Timestamp(82860, 0),
      Timestamp(3600, 0),
      Timestamp(82800, 0),
      Timestamp(946642394, 124000000),
      Timestamp(946815194, 122000000),
      Timestamp(3661, 1000000),
      Timestamp(82738, 999000000),
      Timestamp(3662, 1000000),
      Timestamp(82738, 999000000),
      Timestamp(3661, 1000000),
      Timestamp(2251799813685, 247000000),
      Timestamp(-2251777881601, 999000000),
      std::nullopt,
  };
  testCast<std::string, Timestamp>("timestamp", input, expected);

  // Try with a different session timezone.
  setTimezone("America/Los_Angeles");
  input = {
      "1970-01-01 00:00",
      "1970-01-01 00:00 +00:00",
      "1970-01-01 00:00 +01:00",
      "1970-01-01 00:00 America/Sao_Paulo",
      "2000-01-01 12:21:56Z",
      "2000-01-01 12:21:56+01:01:01",
      "2045-12-31 18:00:00",
      // Maximum timestamp.
      "73326-09-11 13:14:45.247",
      // Minimum timestamp.
      "-69387-12-31 16:07:01.999",
      // Test going back and forth across DST boundaries.
      "2024-03-10 09:59:59 -00:00:02",
      "2024-03-10 10:00:01 +00:00:02",
      "2024-11-03 08:59:59 -00:00:02",
      "2024-11-03 09:00:01 +00:00:02",
      // Test going back and forth across DST boundaries in the distant future.
      "2100-03-14 09:59:59 -00:00:02",
      "2100-03-14 10:00:01 +00:00:02",
      "2100-11-07 09:59:59 -00:00:02",
      "2100-11-07 10:00:01 +00:00:02",
      // Test going back and forth across DST boundaries in the distant future
      // in a time zone with DST.
      "32767-03-12 01:59:00",
      "32767-03-12 03:00:00",
      "32767-03-12 03:01:00",
      "32767-11-05 01:59:00",
      "32767-11-05 02:00:00",
      "32767-11-05 02:01:00",
      // Test going back and forth across DST boundaries in years around when
      // the forever rules take effect (starting in 2007).
      "2009-03-08 01:59:00",
      "2009-03-08 03:00:00",
      "2009-03-08 03:01:00",
      "2009-11-01 01:59:00",
      "2009-11-01 02:00:00",
      "2009-11-01 02:01:00",
      "2008-03-09 01:59:00",
      "2008-03-09 03:00:00",
      "2008-03-09 03:01:00",
      "2008-11-02 01:59:00",
      "2008-11-02 02:00:00",
      "2008-11-02 02:01:00",
      "2007-03-11 01:59:00",
      "2007-03-11 03:00:00",
      "2007-03-11 03:01:00",
      "2007-11-04 01:59:00",
      "2007-11-04 02:00:00",
      "2007-11-04 02:01:00"};
  expected = {
      Timestamp(28800, 0),
      Timestamp(0, 0),
      Timestamp(-3600, 0),
      Timestamp(10800, 0),
      Timestamp(946729316, 0),
      Timestamp(946725655, 0),
      Timestamp(2398384800, 0),
      Timestamp(2251799813685, 247000000),
      Timestamp(-2251777881601, 999000000),
      Timestamp(1710064801, 0),
      Timestamp(1710064799, 0),
      Timestamp(1730624401, 0),
      Timestamp(1730624399, 0),
      Timestamp(4108701601, 0),
      Timestamp(4108701599, 0),
      Timestamp(4129264801, 0),
      Timestamp(4129264799, 0),
      Timestamp(971865511140, 0),
      Timestamp(971865511200, 0),
      Timestamp(971865511260, 0),
      Timestamp(971886070740, 0),
      Timestamp(971886074400, 0),
      Timestamp(971886074460, 0),
      Timestamp(1236506340, 0),
      Timestamp(1236506400, 0),
      Timestamp(1236506460, 0),
      Timestamp(1257065940, 0),
      Timestamp(1257069600, 0),
      Timestamp(1257069660, 0),
      Timestamp(1205056740, 0),
      Timestamp(1205056800, 0),
      Timestamp(1205056860, 0),
      Timestamp(1225616340, 0),
      Timestamp(1225620000, 0),
      Timestamp(1225620060, 0),
      Timestamp(1173607140, 0),
      Timestamp(1173607200, 0),
      Timestamp(1173607260, 0),
      Timestamp(1194166740, 0),
      Timestamp(1194170400, 0),
      Timestamp(1194170460, 0)};
  testCast<std::string, Timestamp>("timestamp", input, expected);

  // Test invalid inputs.
  VELOX_ASSERT_THROW(
      (evaluateOnce<Timestamp, std::string>(
          "cast(c0 as timestamp)", "1970-01-01T00:00")),
      "Cannot cast VARCHAR '1970-01-01T00:00' to TIMESTAMP. Unknown timezone value: \"T00:00\"");
  VELOX_ASSERT_THROW(
      (evaluateOnce<Timestamp, std::string>(
          "cast(c0 as timestamp)", "292278994-04-23 11:46:00.000")),
      "Timepoint is outside of supported year range");
  //   Only one white space is allowed before the offset
  //   string.
  VELOX_ASSERT_THROW(
      (evaluateOnce<Timestamp, std::string>(
          "cast(c0 as timestamp)", "2000-01-01 00:00:00  +01:01:01")),
      "Cannot cast VARCHAR '2000-01-01 00:00:00  +01:01:01' to TIMESTAMP. Unknown timezone value: \"\"");
  // Hour must be in the ragne [0, 23].
  VELOX_ASSERT_THROW(
      (evaluateOnce<Timestamp, std::string>(
          "cast(c0 as timestamp)", "2000-01-01 00:00:00 +24")),
      "Cannot cast VARCHAR '2000-01-01 00:00:00 +24' to TIMESTAMP. Unknown timezone value: \"+24\"");
  // Minute must be in the range [0, 59].
  VELOX_ASSERT_THROW(
      (evaluateOnce<Timestamp, std::string>(
          "cast(c0 as timestamp)", "2000-01-01 00:00:00 +01:60")),
      "Cannot cast VARCHAR '2000-01-01 00:00:00 +01:60' to TIMESTAMP. Unknown timezone value: \"+01:60\"");
  // Second must be in the range [0, 59].
  VELOX_ASSERT_THROW(
      (evaluateOnce<Timestamp, std::string>(
          "cast(c0 as timestamp)", "2000-01-01 00:00:00 +01:01:60")),
      "Cannot cast VARCHAR '2000-01-01 00:00:00 +01:01:60' to TIMESTAMP. Unknown timezone value: \"+01:01:60\"");
  // Millisecond must be in the range [0, 999].
  VELOX_ASSERT_THROW(
      (evaluateOnce<Timestamp, std::string>(
          "cast(c0 as timestamp)", "2000-01-01 00:00:00 +01:01:01.1000")),
      "Cannot cast VARCHAR '2000-01-01 00:00:00 +01:01:01.1000' to TIMESTAMP. Unknown timezone value: \"+01:01:01.1000\"");

  setLegacyCast(true);
  input = {
      "1970-01-01",
      "1970-01-01T00:00 America/Sao_Paulo",
      "2000-01-01",
      "1970-01-01T00:00:00",
      "2000-01-01 12:21:56",
      "1970-01-01T00:00:00-02:00",
      std::nullopt,
  };
  expected = {
      Timestamp(0, 0),
      Timestamp(10800, 0),
      Timestamp(946684800, 0),
      Timestamp(0, 0),
      Timestamp(946729316, 0),
      Timestamp(7200, 0),
      std::nullopt,
  };
  testCast<std::string, Timestamp>("timestamp", input, expected);
}

TEST_F(CastExprTest, timestampToString) {
  setLegacyCast(false);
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
          Timestamp(946729316, 129900000),
          Timestamp(7266, 0),
          Timestamp(-50049331200, 0),
          Timestamp(253405036800, 0),
          Timestamp(-62480037600, 0),
          std::nullopt,
      },
      {
          "1940-01-02 00:00:00.000",
          "1969-12-31 21:58:54.000",
          "1970-01-01 00:00:00.000",
          "2000-01-01 00:00:00.000",
          "2269-12-29 00:00:00.000",
          "4969-12-04 00:00:00.000",
          "2000-01-01 12:21:56.000",
          "2000-01-01 12:21:56.000",
          "2000-01-01 12:21:56.129",
          "1970-01-01 02:01:06.000",
          "0384-01-01 08:00:00.000",
          "10000-02-01 16:00:00.000",
          "-0010-02-01 10:00:00.000",
          std::nullopt,
      });

  setLegacyCast(true);
  testCast<Timestamp, std::string>(
      "string",
      {
          Timestamp(0, 0),
          Timestamp(946729316, 123),
          Timestamp(-50049331200, 0),
          Timestamp(253405036800, 0),
          Timestamp(-62480037600, 0),
          std::nullopt,
      },
      {
          "1970-01-01T00:00:00.000",
          "2000-01-01T12:21:56.000",
          "384-01-01T08:00:00.000",
          "10000-02-01T16:00:00.000",
          "-10-02-01T10:00:00.000",
          std::nullopt,
      });

  setLegacyCast(false);
  setTimezone("America/Los_Angeles");
  testCast<Timestamp, std::string>(
      "string",
      {
          Timestamp(0, 0),
          Timestamp(946729316, 123),
          Timestamp(-50049331622, 0),
          Timestamp(253405036800, 0),
          Timestamp(-62480038022, 0),
          std::nullopt,
      },
      {
          "1969-12-31 16:00:00.000",
          "2000-01-01 04:21:56.000",
          "0384-01-01 00:00:00.000",
          "10000-02-01 08:00:00.000",
          "-0010-02-01 02:00:00.000",
          std::nullopt,
      });
}

TEST_F(CastExprTest, dateToTimestamp) {
  testCast<int32_t, Timestamp>(
      "timestamp",
      {
          0,
          10957,
          14557,
          std::nullopt,
      },
      {
          Timestamp(0, 0),
          Timestamp(946684800, 0),
          Timestamp(1257724800, 0),
          std::nullopt,
      },
      DATE(),
      TIMESTAMP());
}

TEST_F(CastExprTest, timestampToDate) {
  std::vector<std::optional<Timestamp>> inputTimestamps = {
      Timestamp(0, 0),
      Timestamp(946684800, 0),
      Timestamp(1257724800, 0),
      Timestamp(2534050368, 0),
      std::nullopt,
  };

  testCast<Timestamp, int32_t>(
      "date",
      inputTimestamps,
      {
          0,
          10957,
          14557,
          29329,
          std::nullopt,
      },
      TIMESTAMP(),
      DATE());

  setTimezone("America/Los_Angeles");
  testCast<Timestamp, int32_t>(
      "date",
      inputTimestamps,
      {
          -1,
          10956,
          14556,
          29328,
          std::nullopt,
      },
      TIMESTAMP(),
      DATE());
}

TEST_F(CastExprTest, timestampInvalid) {
  testInvalidCast<int8_t>(
      "timestamp", {12}, "Conversion to Timestamp is not supported");
  testInvalidCast<int16_t>(
      "timestamp", {1234}, "Conversion to Timestamp is not supported");
  testInvalidCast<int32_t>(
      "timestamp", {1234}, "Conversion to Timestamp is not supported");
  testInvalidCast<int64_t>(
      "timestamp", {1234}, "Conversion to Timestamp is not supported");

  testInvalidCast<float>(
      "timestamp", {12.99}, "Conversion to Timestamp is not supported");
  testInvalidCast<double>(
      "timestamp", {12.99}, "Conversion to Timestamp is not supported");

  testInvalidCast<std::string>(
      "timestamp",
      {"2012-Oct-01"},
      "Unable to parse timestamp value: \"2012-Oct-01\"");
}

TEST_F(CastExprTest, timestampAdjustToTimezone) {
  // Empty timezone is assumed to be GMT.
  testCast<std::string, Timestamp>(
      "timestamp", {"1970-01-01"}, {Timestamp(0, 0)});

  setTimezone("America/Los_Angeles");

  // Expect unix epochs to be converted to LA timezone (8h offset).
  testCast<std::string, Timestamp>(
      "timestamp",
      {
          "1970-01-01",
          "2000-01-01",
          "1969-12-31 16:00:00",
          "2000-01-01 12:21:56",
          "1970-01-01 00:00:00+14:00",
          std::nullopt,
          "2000-05-01", // daylight savings - 7h offset.
      },
      {
          Timestamp(28800, 0),
          Timestamp(946713600, 0),
          Timestamp(0, 0),
          Timestamp(946758116, 0),
          Timestamp(-50400, 0),
          std::nullopt,
          Timestamp(957164400, 0),
      });
}

TEST_F(CastExprTest, date) {
  testCast<std::string, int32_t>(
      "date",
      {"1970-01-01",
       " 2020-01-01",
       "2135-11-09  ",
       "   1969-12-27 ",
       "1812-04-15",
       "1920-01-02",
       "12345-12-18",
       "1970-1-2",
       "1970-01-2",
       "1970-1-02",
       "+1970-01-02",
       "-1-1-1",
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
       -719893,
       0,
       std::nullopt},
      VARCHAR(),
      DATE());
}

TEST_F(CastExprTest, invalidDate) {
  testInvalidCast<int8_t>(
      "date", {12}, "Cast from TINYINT to DATE is not supported", TINYINT());
  testInvalidCast<int16_t>(
      "date",
      {1234},
      "Cast from SMALLINT to DATE is not supported",
      SMALLINT());
  testInvalidCast<int32_t>(
      "date", {1234}, "Cast from INTEGER to DATE is not supported", INTEGER());
  testInvalidCast<int64_t>(
      "date", {1234}, "Cast from BIGINT to DATE is not supported", BIGINT());

  testInvalidCast<float>(
      "date", {12.99}, "Cast from REAL to DATE is not supported", REAL());
  testInvalidCast<double>(
      "date", {12.99}, "Cast from DOUBLE to DATE is not supported", DOUBLE());

  // Parsing ill-formated dates.
  testInvalidCast<std::string>(
      "date",
      {"2012-Oct-23"},
      "Unable to parse date value: \"2012-Oct-23\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015-03-18X"},
      "Unable to parse date value: \"2015-03-18X\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015/03/18"},
      "Unable to parse date value: \"2015/03/18\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015.03.18"},
      "Unable to parse date value: \"2015.03.18\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"20150318"},
      "Unable to parse date value: \"20150318\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015-031-8"},
      "Unable to parse date value: \"2015-031-8\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date", {"12345"}, "Unable to parse date value: \"12345\"", VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015-03"},
      "Unable to parse date value: \"2015-03\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015-03-18 123412"},
      "Unable to parse date value: \"2015-03-18 123412\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015-03-18T"},
      "Unable to parse date value: \"2015-03-18T\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015-03-18T123412"},
      "Unable to parse date value: \"2015-03-18T123412\"",
      VARCHAR());
  testInvalidCast<std::string>(
      "date",
      {"2015-03-18 (BC)"},
      "Unable to parse date value: \"2015-03-18 (BC)\"",
      VARCHAR());
}

TEST_F(CastExprTest, primitiveInvalidCornerCases) {
  // To integer.
  {
    // Overflow.
    testInvalidCast<int32_t>(
        "tinyint", {1234567}, "Overflow during arithmetic conversion");
    testInvalidCast<int32_t>(
        "tinyint",
        {-1234567},
        "Negative overflow during arithmetic conversion");
    testInvalidCast<double>(
        "tinyint",
        {12345.67},
        "Loss of precision during arithmetic conversion");
    testInvalidCast<double>(
        "tinyint",
        {-12345.67},
        "Loss of precision during arithmetic conversion");
    testInvalidCast<double>(
        "tinyint", {127.8}, "Loss of precision during arithmetic conversion");
    testInvalidCast<float>(
        "integer", {kInf}, "Loss of precision during arithmetic conversion");
    testInvalidCast<float>(
        "bigint", {kInf}, "Loss of precision during arithmetic conversion");
    // Presto throws on cast(nan() as bigint), but we let it return 0 to be
    // consistent with other cases.
    testInvalidCast<float>(
        "bigint", {kNan}, "Cannot cast NaN to an integral value");
    testInvalidCast<float>(
        "integer", {kNan}, "Cannot cast NaN to an integral value");
    testInvalidCast<float>(
        "smallint", {kNan}, "Cannot cast NaN to an integral value");
    testInvalidCast<float>(
        "tinyint", {kNan}, "Cannot cast NaN to an integral value");

    // Invalid strings.
    testInvalidCast<std::string>(
        "tinyint", {"1234567"}, "Overflow during conversion");
    testInvalidCast<std::string>(
        "tinyint",
        {"1.2"},
        "Non-whitespace character found after end of conversion");
    testInvalidCast<std::string>(
        "tinyint",
        {"1.23444"},
        "Non-whitespace character found after end of conversion");
    testInvalidCast<std::string>(
        "tinyint", {".2355"}, "Invalid leading character");
    testInvalidCast<std::string>(
        "tinyint",
        {"1a"},
        "Non-whitespace character found after end of conversion");
    testInvalidCast<std::string>("tinyint", {""}, "Empty string");
    testInvalidCast<std::string>(
        "integer",
        {"1'234'567"},
        "Non-whitespace character found after end of conversion");
    testInvalidCast<std::string>(
        "integer",
        {"1,234,567"},
        "Non-whitespace character found after end of conversion");
    testInvalidCast<std::string>(
        "bigint", {"infinity"}, "Invalid leading character");
    testInvalidCast<std::string>(
        "bigint", {"nan"}, "Invalid leading character");
    testInvalidCast<std::string>(
        "bigint",
        {"٣"},
        "Unicode characters are not supported for conversion to integer types",
        VARCHAR());
  }

  // To floating-point.
  {
    // TODO: Presto returns Infinity in this case.
    testInvalidCast<double>(
        "real", {1.7E308}, "Overflow during arithmetic conversion");

    // Invalid strings.
    testInvalidCast<std::string>(
        "real", {"1.2a"}, "Cannot cast VARCHAR '1.2a' to REAL");
    testInvalidCast<std::string>(
        "real", {"1.2.3"}, "Cannot cast VARCHAR '1.2.3' to REAL");
    testInvalidCast<std::string>(
        "real", {"nAn"}, "Cannot cast VARCHAR 'nAn' to REAL");
    testInvalidCast<std::string>(
        "real", {" nAn "}, "Cannot cast VARCHAR ' nAn ' to REAL");
    testInvalidCast<std::string>(
        "double", {"nAn"}, "Cannot cast VARCHAR 'nAn' to DOUBLE");
    testInvalidCast<std::string>(
        "real", {"iNfinitY"}, "Cannot cast VARCHAR 'iNfinitY' to REAL");
    testInvalidCast<std::string>(
        "double", {"iNfinitY"}, "Cannot cast VARCHAR 'iNfinitY' to DOUBLE");
    testInvalidCast<std::string>(
        "double", {" iNfinitY "}, "Cannot cast VARCHAR ' iNfinitY ' to DOUBLE");
    testInvalidCast<std::string>(
        "double", {""}, "Cannot cast VARCHAR '' to DOUBLE");
    testInvalidCast<std::string>(
        "double", {"   "}, "Cannot cast VARCHAR '   ' to DOUBLE");
    testInvalidCast<std::string>(
        "real", {"NaN  ."}, "Cannot cast VARCHAR 'NaN  .' to REAL");
    testInvalidCast<std::string>(
        "real", {"- NaN"}, "Cannot cast VARCHAR '- NaN' to REAL");
  }

  // To boolean.
  {
    testInvalidCast<std::string>(
        "boolean", {"1.7E308"}, "Cannot cast VARCHAR '1.7E308' to BOOLEAN");
    testInvalidCast<std::string>(
        "boolean", {"nan"}, "Cannot cast VARCHAR 'nan' to BOOLEAN");
    testInvalidCast<std::string>(
        "boolean", {"infinity"}, "Cannot cast VARCHAR 'infinity' to BOOLEAN");
    testInvalidCast<std::string>(
        "boolean", {"12"}, "Cannot cast VARCHAR '12' to BOOLEAN");
    testInvalidCast<std::string>(
        "boolean", {"-1"}, "Cannot cast VARCHAR '-1' to BOOLEAN");
    testInvalidCast<std::string>(
        "boolean", {"tr"}, "Cannot cast VARCHAR 'tr' to BOOLEAN");
    testInvalidCast<std::string>(
        "boolean", {"tru"}, "Cannot cast VARCHAR 'tru' to BOOLEAN");
  }
}

TEST_F(CastExprTest, primitiveValidCornerCases) {
  // To integer.
  {
    testCast<double, int8_t>("tinyint", {127.1}, {127});
    testCast<double, int64_t>("bigint", {12345.12}, {12345});
    testCast<double, int64_t>("bigint", {12345.67}, {12346});
    testCast<std::string, int8_t>("tinyint", {"+1"}, {1});
  }

  // To floating-point.
  {
    testCast<std::string, float>("real", {"1.7E308"}, {kInf});
    testCast<std::string, float>("real", {"1."}, {1.0});
    testCast<std::string, float>("real", {"1"}, {1});
    testCast<std::string, float>("real", {"  1  "}, {1});
    testCast<std::string, float>("real", {"-Infinity"}, {-kInf});
    testCast<std::string, float>("real", {"+Infinity"}, {kInf});
    testCast<std::string, float>("real", {" Infinity "}, {kInf});
    testCast<std::string, float>("real", {"  NaN  "}, {kNan});
    testCast<std::string, float>("real", {"  -NaN  "}, {kNan});
    testCast<std::string, float>("real", {"  +NaN  "}, {kNan});
  }

  // To boolean.
  {
    testCast<int8_t, bool>("boolean", {1}, {true});
    testCast<int8_t, bool>("boolean", {0}, {false});
    testCast<int8_t, bool>("boolean", {12}, {true});
    testCast<int8_t, bool>("boolean", {-1}, {true});
    testCast<double, bool>("boolean", {1.0}, {true});
    testCast<double, bool>("boolean", {1.1}, {true});
    testCast<double, bool>("boolean", {0.1}, {true});
    testCast<double, bool>("boolean", {-0.1}, {true});
    testCast<double, bool>("boolean", {-1.0}, {true});
    testCast<float, bool>("boolean", {kNan}, {true});
    testCast<float, bool>("boolean", {kInf}, {true});
    testCast<double, bool>("boolean", {0.0000000000001}, {true});

    testCast<std::string, bool>("boolean", {"1"}, {true});
    testCast<std::string, bool>("boolean", {"0"}, {false});
    testCast<std::string, bool>("boolean", {"t"}, {true});
    testCast<std::string, bool>("boolean", {"true"}, {true});
    testCast<std::string, bool>("boolean", {"false"}, {false});
    testCast<std::string, bool>("boolean", {"f"}, {false});

    testInvalidCast<std::string>(
        "boolean", {"NO"}, "Cannot cast NO to BOOLEAN");

    testInvalidCast<std::string>(
        "boolean", {"off"}, "Cannot cast off to BOOLEAN");
  }

  // To string.
  {
    testCast<float, std::string>("varchar", {kInf}, {"Infinity"});
    testCast<float, std::string>("varchar", {kNan}, {"NaN"});
  }
}

TEST_F(CastExprTest, stringToFloatingPointLenientInfNan) {
  // By default only the Presto spellings "Infinity" and "NaN" are accepted, in
  // exactly that letter case (see primitiveInvalidCornerCases). The
  // cast_string_to_floating_point_lenient_inf_nan query config also accepts
  // the C-style spellings "inf", "infinity" and "nan" in any letter case.
  setCastStringToFloatingPointLenientInfNan(true);
  testLenientInfNanCast<float>("real", "REAL");
  testLenientInfNanCast<double>("double", "DOUBLE");

  // Casts to other types do not change.
  testInvalidCast<std::string>("bigint", {"inf"}, "Invalid leading character");
  testInvalidCast<std::string>("integer", {"nan"}, "Invalid leading character");
  testInvalidCast<std::string>(
      "boolean", {"nan"}, "Cannot cast VARCHAR 'nan' to BOOLEAN");

  // Switching the config off restores the Presto spellings only.
  setCastStringToFloatingPointLenientInfNan(false);
  testInvalidCast<std::string>(
      "real", {"inf"}, "Cannot cast VARCHAR 'inf' to REAL");
  testInvalidCast<std::string>(
      "double", {"nan"}, "Cannot cast VARCHAR 'nan' to DOUBLE");
  testInvalidCast<std::string>(
      "double", {"INFINITY"}, "Cannot cast VARCHAR 'INFINITY' to DOUBLE");
  testTryCast<std::string, double>(
      "double",
      {"inf", "nan", "-Infinity", "NaN"},
      {std::nullopt,
       std::nullopt,
       -std::numeric_limits<double>::infinity(),
       std::numeric_limits<double>::quiet_NaN()});
}

TEST_F(CastExprTest, truncateVsRound) {
  // Testing round cast from double to int.
  testCast<double, int>(
      "int", {1.888, 2.5, 3.6, 100.44, -100.101}, {2, 3, 4, 100, -100});
  testCast<int8_t, int32_t>("int", {111, 2, 3, 10, -10}, {111, 2, 3, 10, -10});
  testCast<int32_t, int8_t>("tinyint", {2, 3}, {2, 3});
  testInvalidCast<int32_t>(
      "tinyint",
      {1111111, 1000, -100101},
      "Cannot cast INTEGER '1111111' to TINYINT. Overflow during arithmetic conversion:");
}

TEST_F(CastExprTest, nullInputs) {
  // Testing null inputs
  testCast<double, double>(
      "double",
      {std::nullopt, std::nullopt, 3.6, 100.44, std::nullopt},
      {std::nullopt, std::nullopt, 3.6, 100.44, std::nullopt});
  testCast<double, float>(
      "float",
      {std::nullopt, 2.5, 3.6, 100.44, std::nullopt},
      {std::nullopt, 2.5, 3.6, 100.44, std::nullopt});
  testCast<double, std::string>(
      "string",
      {1.888, std::nullopt, std::nullopt, std::nullopt, -100.101},
      {"1.888", std::nullopt, std::nullopt, std::nullopt, "-100.101"});
}

TEST_F(CastExprTest, errorHandling) {
  // Making sure error cases lead to null outputs
  testTryCast<std::string, int8_t>(
      "tinyint",
      {"1abc", "2", "3", "100", std::nullopt},
      {std::nullopt, 2, 3, 100, std::nullopt});
  testCast<double, int>(
      "int", {1.888, 2.5, 3.6, 100.44, -100.101}, {2, 3, 4, 100, -100});

  testInvalidCast<std::string>(
      "tinyint",
      {"1abc", "2", "3", "100", "-100"},
      "Non-whitespace character found after end of conversion");

  testInvalidCast<std::string>(
      "tinyint",
      {"1", "2", "3", "100", "-100.5"},
      "Non-whitespace character found after end of conversion");
}

constexpr vector_size_t kVectorSize = 1'000;

TEST_F(CastExprTest, mapCast) {
  auto sizeAt = [](vector_size_t row) { return row % 5; };
  auto keyAt = [](vector_size_t row) { return row % 11; };
  auto valueAt = [](vector_size_t row) { return row % 13; };

  auto inputMap = makeMapVector<int64_t, int64_t>(
      kVectorSize, sizeAt, keyAt, valueAt, nullEvery(3));

  // Cast map<bigint, bigint> -> map<integer, double>.
  {
    auto expectedMap = makeMapVector<int32_t, double>(
        kVectorSize, sizeAt, keyAt, valueAt, nullEvery(3));

    testCast(inputMap, expectedMap);
  }

  // Cast map<bigint, bigint> -> map<bigint, varchar>.
  {
    auto valueAtString = [valueAt](vector_size_t row) {
      return StringView::makeInline(folly::to<std::string>(valueAt(row)));
    };

    auto expectedMap = makeMapVector<int64_t, StringView>(
        kVectorSize, sizeAt, keyAt, valueAtString, nullEvery(3));

    testCast(inputMap, expectedMap);
  }

  // Cast map<bigint, bigint> -> map<varchar, bigint>.
  {
    auto keyAtString = [&](vector_size_t row) {
      return StringView::makeInline(folly::to<std::string>(keyAt(row)));
    };

    auto expectedMap = makeMapVector<StringView, int64_t>(
        kVectorSize, sizeAt, keyAtString, valueAt, nullEvery(3));

    testCast(inputMap, expectedMap);
  }

  // null values
  {
    auto inputWithNullValues = makeMapVector<int64_t, int64_t>(
        kVectorSize, sizeAt, keyAt, valueAt, nullEvery(3), nullEvery(7));

    auto expectedMap = makeMapVector<int32_t, double>(
        kVectorSize, sizeAt, keyAt, valueAt, nullEvery(3), nullEvery(7));

    testCast(inputWithNullValues, expectedMap);
  }

  // Nulls in result keys are not allowed.
  {
    VELOX_ASSERT_THROW(
        testCast(
            inputMap,
            makeMapVector<Timestamp, int64_t>(
                kVectorSize,
                sizeAt,
                [](auto /*row*/) { return Timestamp(); },
                valueAt,
                nullEvery(3),
                nullEvery(7)),
            false),
        "Cannot cast BIGINT '0' to TIMESTAMP. Conversion to Timestamp is not supported");

    testCast(
        inputMap,
        makeMapVector<Timestamp, int64_t>(
            kVectorSize,
            sizeAt,
            [](auto /*row*/) { return Timestamp(); },
            valueAt,
            [](auto row) { return row % 3 == 0 || row % 5 != 0; }),
        true);
  }

  // Make sure that the output of map cast has valid(copyable) data even for
  // non selected rows.
  {
    auto mapVector = vectorMaker_.mapVector<int32_t, int32_t>(
        kVectorSize,
        sizeAt,
        keyAt,
        /*valueAt*/ nullptr,
        /*isNullAt*/ nullptr,
        /*valueIsNullAt*/ nullEvery(1));

    SelectivityVector rows(5);
    rows.setValid(2, false);
    mapVector->setOffsetAndSize(2, 100, 1);
    mapVector->setOffsetAndSize(51, 2, 1);
    std::vector<VectorPtr> results(1);

    auto rowVector = makeRowVector({mapVector});
    auto castExpr =
        makeTypedExpr("c0::map(bigint, bigint)", asRowType(rowVector->type()));
    exec::ExprSet exprSet({castExpr}, &execCtx_);

    exec::EvalCtx evalCtx(&execCtx_, &exprSet, rowVector.get());
    exprSet.eval(rows, evalCtx, results);
    auto mapResults = results[0]->as<MapVector>();
    auto keysSize = mapResults->mapKeys()->size();
    auto valuesSize = mapResults->mapValues()->size();

    for (int i = 0; i < mapResults->size(); i++) {
      auto start = mapResults->offsetAt(i);
      auto size = mapResults->sizeAt(i);
      if (size == 0) {
        continue;
      }
      VELOX_CHECK(start + size - 1 < keysSize);
      VELOX_CHECK(start + size - 1 < valuesSize);
    }
  }

  // Error handling.
  {
    auto data = makeRowVector(
        {makeMapVector<StringView, StringView>({{{"1", "2"}}, {{"", "1"}}})});
    auto copy = createCopy(data);
    auto result1 = evaluate("try_cast(c0 as map(int, int))", data);
    auto result2 = evaluate("try(cast(c0 as map(int, int)))", data);
    ASSERT_FALSE(result1->isNullAt(0));
    ASSERT_TRUE(result1->isNullAt(1));

    ASSERT_FALSE(result2->isNullAt(0));
    ASSERT_TRUE(result2->isNullAt(1));
    ASSERT_THROW(evaluate("cast(c0 as map(int, int)", data), VeloxException);

    // Make sure the input vector does not change.
    assertEqualVectors(data, copy);
  }

  {
    auto result = evaluate(
        "try_cast(map(array_constructor('1'), array_constructor(''))  as map(int, int))",
        makeRowVector({makeFlatVector<int32_t>({1, 2})}));

    ASSERT_TRUE(result->isNullAt(0));
    ASSERT_TRUE(result->isNullAt(1));
  }
}

TEST_F(CastExprTest, flatMapCast) {
  auto testFlatMapCast = [&](const VectorPtr& input,
                             const std::string& expression,
                             const std::optional<SelectivityVector>& rows =
                                 std::nullopt) {
    SCOPED_TRACE(expression);
    auto expected =
        evaluate(expression, makeRowVector({withMapBase(input)}), rows);
    auto result = evaluate(expression, makeRowVector({input}), rows);
    EXPECT_EQ(
        result->wrappedVector()->encoding(), VectorEncoding::Simple::FLAT_MAP);
    result->validate();
    assertEqualVectors(
        expected,
        withMapBase(result),
        rows.value_or(SelectivityVector(input->size())));
    return result;
  };

  auto intKeys = makeNullableFlatMapVector<int32_t, int64_t>({
      {{{1, 10}, {2, 20}}},
      std::nullopt,
      {{{1, std::nullopt}, {3, 30}}},
      common::testutil::optionalEmpty,
      {{{2, 21}}},
  });

  {
    auto result = testFlatMapCast(intKeys, "cast(c0 as map(bigint, bigint))");
    const auto* flatMap = result->wrappedVector()->as<FlatMapVector>();
    ASSERT_EQ(flatMap->numDistinctKeys(), 3);
    ASSERT_EQ(flatMap->mapValuesAt(0), intKeys->mapValuesAt(0));
    ASSERT_FALSE(flatMap->testingSharesKeyIndex(*intKeys));
  }

  {
    auto result = testFlatMapCast(intKeys, "cast(c0 as map(integer, double))");
    const auto* flatMap = result->wrappedVector()->as<FlatMapVector>();
    ASSERT_EQ(flatMap->distinctKeys(), intKeys->distinctKeys());
    ASSERT_TRUE(flatMap->testingSharesKeyIndex(*intKeys));
  }

  testFlatMapCast(intKeys, "cast(c0 as map(varchar, varchar))");

  auto arrayValues = withFlatMapBase(makeMapVector(
      {0, 2, 2, 4, 4},
      makeFlatVector<int32_t>({1, 2, 1, 3, 2}),
      makeNullableArrayVector<int32_t>({
          {{1, 2}},
          {{3, std::nullopt}},
          std::nullopt,
          {{4, 5, 6}},
          {std::vector<std::optional<int32_t>>{}},
      }),
      {1}));

  testFlatMapCast(arrayValues, "cast(c0 as map(bigint, bigint[]))");

  {
    SelectivityVector rows(5);
    rows.setValid(1, false);
    rows.setValid(3, false);
    rows.updateBounds();
    testFlatMapCast(arrayValues, "cast(c0 as map(bigint, bigint[]))", rows);
  }

  {
    SelectivityVector rows(5);
    rows.setValid(0, false);
    rows.setValid(4, false);
    rows.updateBounds();
    testFlatMapCast(intKeys, "cast(c0 as map(bigint, double))", rows);
  }

  testFlatMapCast(
      wrapInDictionary(makeIndicesInReverse(5), arrayValues),
      "cast(c0 as map(bigint, bigint[]))");
  testFlatMapCast(
      BaseVector::wrapInDictionary(
          makeNulls(5, nullEvery(2)), makeIndicesInReverse(5), 5, intKeys),
      "cast(c0 as map(bigint, double))");
  testFlatMapCast(
      BaseVector::wrapInConstant(10, 2, intKeys),
      "cast(c0 as map(bigint, double))");

  testFlatMapCast(
      makeFlatMapVector<int32_t, int64_t>({{}, {}, {}}),
      "cast(c0 as map(bigint, double))");

  auto doubleKeys = makeFlatMapVector<double, int64_t>({
      {{1.2, 1}},
      {{1.4, 2}, {2.0, 3}},
      {},
      {{2.0, 4}},
  });

  {
    auto result =
        testFlatMapCast(doubleKeys, "cast(c0 as map(bigint, bigint))");
    ASSERT_EQ(
        result->wrappedVector()->as<FlatMapVector>()->numDistinctKeys(), 2);
  }

  {
    auto sameRowDuplicates = makeFlatMapVector<double, int64_t>({
        {{1.2, 1}, {1.4, 2}},
        {{1.4, 3}},
        {{2.0, 4}},
    });
    queryCtx_->testingOverrideConfigUnsafe(
        {{core::QueryConfig::kThrowExceptionOnDuplicateMapKeys, "false"}});
    auto result = evaluate(
        "cast(c0 as map(bigint, bigint))", makeRowVector({sameRowDuplicates}));
    const auto* flatMap = result->wrappedVector()->as<FlatMapVector>();
    ASSERT_NE(flatMap, nullptr);
    ASSERT_EQ(flatMap->numDistinctKeys(), 2);
    result->validate();
    assertEqualVectors(
        makeMapVector<int64_t, int64_t>({
            {{1, 2}},
            {{1, 3}},
            {{2, 4}},
        }),
        withMapBase(result));

    queryCtx_->testingOverrideConfigUnsafe(
        {{core::QueryConfig::kThrowExceptionOnDuplicateMapKeys, "true"}});
    VELOX_ASSERT_THROW(
        evaluate(
            "cast(c0 as map(bigint, bigint))",
            makeRowVector({sameRowDuplicates})),
        "Duplicate map key was found: 1");
    queryCtx_->testingOverrideConfigUnsafe(
        {{core::QueryConfig::kThrowExceptionOnDuplicateMapKeys, "false"}});
  }

  for (const bool nullFirst : {true, false}) {
    SCOPED_TRACE(fmt::format("nullFirst: {}", nullFirst));
    auto inMap = AlignedBuffer::allocate<bool>(3, pool(), false);
    bits::setBit(inMap->asMutable<uint64_t>(), 0);
    bits::setBit(inMap->asMutable<uint64_t>(), 2);
    VectorPtr values = makeFlatVector<int64_t>({10, 20, 30});
    auto nullValuesCollision = std::make_shared<FlatMapVector>(
        pool(),
        MAP(DOUBLE(), BIGINT()),
        nullptr,
        3,
        makeFlatVector<double>({1.2, 1.4}),
        nullFirst ? std::vector<VectorPtr>{nullptr, values}
                  : std::vector<VectorPtr>{values, nullptr},
        nullFirst ? std::vector<BufferPtr>{nullptr, inMap}
                  : std::vector<BufferPtr>{inMap, nullptr});
    auto expected = makeMapVector<int64_t, int64_t>({
        {{1, 10}},
        {},
        {{1, 30}},
    });
    for (const auto* throwOnDuplicateKeys : {"false", "true"}) {
      SCOPED_TRACE(throwOnDuplicateKeys);
      queryCtx_->testingOverrideConfigUnsafe(
          {{core::QueryConfig::kThrowExceptionOnDuplicateMapKeys,
            throwOnDuplicateKeys}});
      auto result = evaluate(
          "cast(c0 as map(bigint, bigint))",
          makeRowVector({nullValuesCollision}));
      const auto* flatMap = result->wrappedVector()->as<FlatMapVector>();
      ASSERT_NE(flatMap, nullptr);
      ASSERT_EQ(flatMap->numDistinctKeys(), 1);
      result->validate();
      assertEqualVectors(expected, withMapBase(result));
    }
    queryCtx_->testingOverrideConfigUnsafe(
        {{core::QueryConfig::kThrowExceptionOnDuplicateMapKeys, "false"}});
  }

  {
    auto unselectedKeys = makeFlatMapVector<std::string, int64_t>({
        {{"1", 1}},
        {{"2", 2}, {"x", 3}},
        {{"1", 4}},
    });
    SelectivityVector rows(3);
    rows.setValid(1, false);
    rows.updateBounds();
    auto result = testFlatMapCast(
        unselectedKeys, "cast(c0 as map(bigint, bigint))", rows);
    ASSERT_EQ(
        result->wrappedVector()->as<FlatMapVector>()->numDistinctKeys(), 1);
  }

  VELOX_ASSERT_THROW(
      evaluate("cast(c0 as map(timestamp, bigint))", makeRowVector({intKeys})),
      "Conversion to Timestamp is not supported");
  testFlatMapCast(intKeys, "try_cast(c0 as map(timestamp, bigint))");
  testFlatMapCast(intKeys, "try(cast(c0 as map(timestamp, bigint)))");

  auto stringValues = makeFlatMapVector<int32_t, std::string>({
      {{1, "1"}, {2, "x"}},
      {{1, "2"}},
      {{2, "3"}},
  });
  VELOX_ASSERT_THROW(
      evaluate(
          "cast(c0 as map(bigint, integer))", makeRowVector({stringValues})),
      "Cannot cast VARCHAR 'x' to INT");
  testFlatMapCast(stringValues, "try_cast(c0 as map(bigint, integer))");
}

TEST_F(CastExprTest, arrayCast) {
  auto sizeAt = [](vector_size_t /* row */) { return 7; };
  auto valueAt = [](vector_size_t /* row */, vector_size_t idx) {
    return 1 + idx;
  };
  auto arrayVector =
      makeArrayVector<double>(kVectorSize, sizeAt, valueAt, nullEvery(3));

  // Cast array<double> -> array<bigint>.
  {
    auto expected =
        makeArrayVector<int64_t>(kVectorSize, sizeAt, valueAt, nullEvery(3));
    testCast(arrayVector, expected);
  }

  // Cast array<double> -> array<varchar>.
  {
    auto valueAtString = [valueAt](vector_size_t row, vector_size_t idx) {
      // Add .0 at the end since folly outputs 1.0 -> 1
      return StringView::makeInline(
          folly::to<std::string>(valueAt(row, idx)) + ".0");
    };
    auto expected = makeArrayVector<StringView>(
        kVectorSize, sizeAt, valueAtString, nullEvery(3));
    testCast(arrayVector, expected);
  }

  // Make sure that the output of array cast has valid(copyable) data even for
  // non selected rows.
  {
    // Array with all inner elements null.
    auto sizeAtLocal = [](vector_size_t /* row */) { return 5; };
    auto nullElementsArrayVector = vectorMaker_.arrayVector<int32_t>(
        kVectorSize, sizeAtLocal, nullptr, nullptr, nullEvery(1));

    SelectivityVector rows(5);
    rows.setValid(2, false);
    nullElementsArrayVector->setOffsetAndSize(2, 100, 5);
    nullElementsArrayVector->setOffsetAndSize(20, 10, 5);
    std::vector<VectorPtr> results(1);

    auto rowVector = makeRowVector({nullElementsArrayVector});
    auto castExpr =
        makeTypedExpr("cast (c0 as bigint[])", asRowType(rowVector->type()));
    exec::ExprSet exprSet({castExpr}, &execCtx_);

    exec::EvalCtx evalCtx(&execCtx_, &exprSet, rowVector.get());
    exprSet.eval(rows, evalCtx, results);
    auto arrayResults = results[0]->as<ArrayVector>();
    auto elementsSize = arrayResults->elements()->size();
    for (int i = 0; i < arrayResults->size(); i++) {
      auto start = arrayResults->offsetAt(i);
      auto size = arrayResults->sizeAt(i);
      if (size == 0) {
        continue;
      }
      VELOX_CHECK(start + size - 1 < elementsSize);
    }
  }

  // Error handling.
  {
    auto data =
        makeRowVector({makeArrayVector<StringView>({{"1", "2"}, {"", "1"}})});
    auto copy = createCopy(data);
    auto result1 = evaluate("try_cast(c0 as bigint[])", data);
    auto result2 = evaluate("try(cast(c0 as bigint[]))", data);

    auto expected = makeNullableArrayVector<int64_t>({{{1, 2}}, std::nullopt});

    assertEqualVectors(result1, expected);
    assertEqualVectors(result2, expected);

    ASSERT_THROW(evaluate("cast(c0 as bigint[])", data), VeloxException);

    // Make sure the input vector does not change.
    assertEqualVectors(data, copy);
  }

  {
    auto data = makeNullableNestedArrayVector<StringView>({
        {{{{"1"_sv, "2"_sv}}, {{""_sv}}}}, // row0
        {{{{std::nullopt, "4"_sv}}}}, // row1
    });
    auto expected = makeNullableNestedArrayVector<int64_t>({
        std::nullopt, // row0
        {{{{std::nullopt, 4}}}}, // row1

    });
    testCast(data, expected, true);
  }
}

TEST_F(CastExprTest, rowCast) {
  auto valueAt = [](vector_size_t row) { return double(1 + row); };
  auto valueAtInt = [](vector_size_t row) { return int64_t(1 + row); };
  auto doubleVectorNullEvery3 =
      makeFlatVector<double>(kVectorSize, valueAt, nullEvery(3));
  auto intVectorNullEvery11 =
      makeFlatVector<int64_t>(kVectorSize, valueAtInt, nullEvery(11));
  auto doubleVectorNullEvery11 =
      makeFlatVector<double>(kVectorSize, valueAt, nullEvery(11));
  auto intVectorNullEvery3 =
      makeFlatVector<int64_t>(kVectorSize, valueAtInt, nullEvery(3));
  auto rowVector = makeRowVector(
      {intVectorNullEvery11, doubleVectorNullEvery3}, nullEvery(5));

  setCastMatchStructByName(false);
  // Position-based cast: ROW(c0: bigint, c1: double) -> ROW(c0: double, c1:
  // bigint)
  {
    auto expectedRowVector = makeRowVector(
        {doubleVectorNullEvery11, intVectorNullEvery3}, nullEvery(5));
    testCast(rowVector, expectedRowVector);
  }
  // Position-based cast: ROW(c0: bigint, c1: double) -> ROW(a: double, b:
  // bigint)
  {
    auto expectedRowVector = makeRowVector(
        {"a", "b"},
        {doubleVectorNullEvery11, intVectorNullEvery3},
        nullEvery(5));
    testCast(rowVector, expectedRowVector);
  }
  // Position-based cast: ROW(c0: bigint, c1: double) -> ROW(c0: double)
  {
    auto expectedRowVector =
        makeRowVector({doubleVectorNullEvery11}, nullEvery(5));
    testCast(rowVector, expectedRowVector);
  }

  // Name-based cast: ROW(c0: bigint, c1: double) -> ROW(c0: double) dropping
  // b
  setCastMatchStructByName(true);
  {
    auto intVectorNullAll = makeFlatVector<int64_t>(
        kVectorSize, valueAtInt, [](vector_size_t /* row */) { return true; });
    auto expectedRowVector = makeRowVector(
        {"c0", "b"}, {doubleVectorNullEvery11, intVectorNullAll}, nullEvery(5));
    testCast(rowVector, expectedRowVector);
  }

  // Error handling.
  {
    auto data = makeRowVector(
        {makeFlatVector<StringView>({"1", ""}),
         makeFlatVector<StringView>({"2", "3"})});

    auto expected = makeRowVector(
        {makeFlatVector<int32_t>({1, 2}), makeFlatVector<int32_t>({2, 3})});
    expected->setNull(1, true);

    testCast(data, expected, true);
  }

  {
    auto data = makeRowVector(
        {makeArrayVector<StringView>({{"1", ""}, {"3", "4"}}),
         makeFlatVector<StringView>({"2", ""})});

    // expected1 is [null, struct{[3,4], ""}]
    auto expected1 = makeRowVector(
        {makeArrayVector<int32_t>({{1 /*will be null*/}, {3, 4}}),
         makeFlatVector<StringView>({"2" /*will be null*/, ""})});
    expected1->setNull(0, true);

    // expected2 is [struct{["1",""], 2}, null]
    auto expected2 = makeRowVector(
        {makeArrayVector<StringView>({{"1", ""}, {"3", "4"}}),
         makeFlatVector<int32_t>({2, 0 /*null*/})});
    expected2->setNull(1, true);

    // expected3 is [null, null]
    auto expected3 = makeRowVector(
        {makeArrayVector<int32_t>({{1}}), makeFlatVector<int32_t>(1)});
    expected3->resize(2);
    expected3->setNull(0, true);
    expected3->setNull(1, true);

    testCast(data, expected1, true);
    testCast(data, expected2, true);
    testCast(data, expected3, true);
  }

  // Null handling for nested structs.
  {
    auto data =
        makeRowVector({makeRowVector({makeFlatVector<StringView>({"1", ""})})});
    auto expected =
        makeRowVector({makeRowVector({makeFlatVector<int32_t>({1, 0})})});
    expected->setNull(1, true);
    testCast(data, expected, true);
  }
}

TEST_F(CastExprTest, nulls) {
  auto input =
      makeFlatVector<int32_t>(kVectorSize, [](auto row) { return row; });
  auto allNulls = makeFlatVector<int32_t>(
      kVectorSize, [](auto row) { return row; }, nullEvery(1));

  auto result = evaluate<FlatVector<int16_t>>(
      "cast(if(c0 % 2 = 0, c1, c0) as smallint)",
      makeRowVector({input, allNulls}));

  auto expectedResult = makeFlatVector<int16_t>(
      kVectorSize, [](auto row) { return row; }, nullEvery(2));
  assertEqualVectors(expectedResult, result);
}

TEST_F(CastExprTest, testNullOnFailure) {
  auto input =
      makeNullableFlatVector<std::string>({"1", "2", "", "3.4", std::nullopt});
  auto expected = makeNullableFlatVector<int32_t>(
      {1, 2, std::nullopt, std::nullopt, std::nullopt});

  // isTryCast is true, so we should return null instead of throwing.
  testCast(input, expected, true);

  // isTryCast is false, so we should throw.
  EXPECT_THROW(testCast(input, expected, false), VeloxUserError);
}

TEST_F(CastExprTest, toString) {
  auto input = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "a");
  exec::ExprSet exprSet(
      {makeCastExpr(input, BIGINT(), false),
       makeCastExpr(input, ARRAY(VARCHAR()), false)},
      &execCtx_);
  ASSERT_EQ("cast((a) as BIGINT)", exprSet.exprs()[0]->toString());
  ASSERT_EQ("cast((a) as ARRAY<VARCHAR>)", exprSet.exprs()[1]->toString());
}

TEST_F(CastExprTest, decimalToIntegral) {
  testDecimalToIntegralCasts<int64_t>();
  testDecimalToIntegralCasts<int32_t>();
  testDecimalToIntegralCasts<int16_t>();
  testDecimalToIntegralCasts<int8_t>();
}

TEST_F(CastExprTest, decimalToIntegralOutOfBounds) {
  testDecimalToIntegralCastsOutOfBounds<TypeKind::INTEGER>();
  testDecimalToIntegralCastsOutOfBounds<TypeKind::SMALLINT>();
  testDecimalToIntegralCastsOutOfBounds<TypeKind::TINYINT>();
}

TEST_F(CastExprTest, decimalToIntegralOutOfBoundsSetNullOnFailure) {
  testDecimalToIntegralCastsOutOfBoundsSetNullOnFailure<TypeKind::INTEGER>();
  testDecimalToIntegralCastsOutOfBoundsSetNullOnFailure<TypeKind::SMALLINT>();
  testDecimalToIntegralCastsOutOfBoundsSetNullOnFailure<TypeKind::TINYINT>();
}

TEST_F(CastExprTest, decimalToFloat) {
  testDecimalToFloatCasts<float>();
  testDecimalToFloatCasts<double>();
}

// Test for precision loss fix: DECIMAL(18,4) to REAL. Float has ~7 significant
// digits; casting unscaled int128/int64 to float first loses precision for
// values with 8+ digits. The fix divides in double then casts to float.
TEST_F(CastExprTest, decimalToFloatNoPrecisionLoss) {
  const int64_t unscaledSum = 113751964; // 11375.1964 with scale 4
  auto decimalVector = makeFlatVector<int64_t>({unscaledSum}, DECIMAL(18, 4));
  auto result = evaluateCast(
      DECIMAL(18, 4), REAL(), makeRowVector({decimalVector}), false);
  auto floatResult = result->as<FlatVector<float>>()->valueAt(0);
  EXPECT_NEAR(floatResult, 11375.196f, 0.0005f)
      << "cast(DECIMAL(18,4) 11375.1964 as REAL) should be ~11375.196, not 11375.197";
}

TEST_F(CastExprTest, decimalToBool) {
  auto shortFlat = makeNullableFlatVector<int64_t>(
      {DecimalUtil::kShortDecimalMin, 0, std::nullopt}, DECIMAL(18, 18));
  testCast(shortFlat, makeNullableFlatVector<bool>({1, 0, std::nullopt}));

  auto longFlat = makeNullableFlatVector<int128_t>(
      {DecimalUtil::kLongDecimalMin, 0, std::nullopt}, DECIMAL(38, 5));
  testCast(longFlat, makeNullableFlatVector<bool>({1, 0, std::nullopt}));
}

TEST_F(CastExprTest, decimalToVarchar) {
  auto flatForInline = makeNullableFlatVector<int64_t>(
      {123456789, -333333333, 0, 5, -9, std::nullopt}, DECIMAL(9, 2));
  testCast(
      flatForInline,
      makeNullableFlatVector<StringView>(
          {"1234567.89",
           "-3333333.33",
           "0.00",
           "0.05",
           "-0.09",
           std::nullopt}));

  auto shortFlatForZero = makeNullableFlatVector<int64_t>({0}, DECIMAL(6, 0));
  testCast(shortFlatForZero, makeNullableFlatVector<StringView>({"0"}));

  auto shortFlat = makeNullableFlatVector<int64_t>(
      {DecimalUtil::kShortDecimalMin,
       -3,
       0,
       55,
       DecimalUtil::kShortDecimalMax,
       std::nullopt},
      DECIMAL(18, 18));
  testCast(
      shortFlat,
      makeNullableFlatVector<StringView>(
          {"-0.999999999999999999",
           "-0.000000000000000003",
           "0.000000000000000000",
           "0.000000000000000055",
           "0.999999999999999999",
           std::nullopt}));

  auto longFlat = makeNullableFlatVector<int128_t>(
      {DecimalUtil::kLongDecimalMin,
       0,
       DecimalUtil::kLongDecimalMax,
       HugeInt::build(0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFFFFFFFFFFull),
       HugeInt::build(0xffff, 0xffffffffffffffff),
       std::nullopt},
      DECIMAL(38, 5));
  testCast(
      longFlat,
      makeNullableFlatVector<StringView>(
          {"-999999999999999999999999999999999.99999",
           "0.00000",
           "999999999999999999999999999999999.99999",
           "-0.00001",
           "12089258196146291747.06175",
           std::nullopt}));

  auto longFlatForZero = makeNullableFlatVector<int128_t>({0}, DECIMAL(25, 0));
  testCast(longFlatForZero, makeNullableFlatVector<StringView>({"0"}));
}

TEST_F(CastExprTest, decimalToDecimal) {
  // short to short, scale up.
  auto shortFlat =
      makeFlatVector<int64_t>({-3, -2, -1, 0, 55, 69, 72}, DECIMAL(2, 2));
  testCast(
      shortFlat,
      makeFlatVector<int64_t>(
          {-300, -200, -100, 0, 5'500, 6'900, 7'200}, DECIMAL(4, 4)));

  // short to short, scale down.
  testCast(
      shortFlat, makeFlatVector<int64_t>({0, 0, 0, 0, 6, 7, 7}, DECIMAL(4, 1)));

  // long to short, scale up.
  auto longFlat =
      makeFlatVector<int128_t>({-201, -109, 0, 105, 208}, DECIMAL(20, 2));
  testCast(
      longFlat,
      makeFlatVector<int64_t>(
          {-201'000, -109'000, 0, 105'000, 208'000}, DECIMAL(10, 5)));

  // long to short, scale down.
  testCast(
      longFlat, makeFlatVector<int64_t>({-20, -11, 0, 11, 21}, DECIMAL(10, 1)));

  // long to long, scale up.
  testCast(
      longFlat,
      makeFlatVector<int128_t>(
          {-20'100'000'000, -10'900'000'000, 0, 10'500'000'000, 20'800'000'000},
          DECIMAL(20, 10)));

  // long to long, scale down.
  testCast(
      longFlat,
      makeFlatVector<int128_t>({-20, -11, 0, 11, 21}, DECIMAL(20, 1)));

  // short to long, scale up.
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

  // short to long, scale down.
  testCast(
      makeFlatVector<int64_t>({-20'500, -190, 12'345, 19'999}, DECIMAL(6, 4)),
      makeFlatVector<int128_t>({-21, 0, 12, 20}, DECIMAL(20, 1)));

  // NULLs and overflow.
  longFlat = makeNullableFlatVector<int128_t>(
      {-20'000, -1'000'000, 10'000, std::nullopt}, DECIMAL(20, 3));
  auto expectedShort = makeNullableFlatVector<int64_t>(
      {-200'000, std::nullopt, 100'000, std::nullopt}, DECIMAL(6, 4));

  // Throws exception if CAST fails.
  VELOX_ASSERT_THROW(
      testCast(longFlat, expectedShort),
      "Cannot cast DECIMAL '-1000.000' to DECIMAL(6, 4)");

  // isTryCast is true.
  testCast(longFlat, expectedShort, true);

  // long to short, big numbers.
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
          {-368934881474,
           -184467440737,
           0,
           184467440737,
           std::nullopt,
           std::nullopt},
          DECIMAL(12, 0)),
      true);

  // Overflow case.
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
}

TEST_F(CastExprTest, integerToBinary) {
  testInvalidCast<int8_t>(
      "varbinary", {12}, "Cannot cast TINYINT to VARBINARY.");
  testInvalidCast<int16_t>(
      "varbinary", {12}, "Cannot cast SMALLINT to VARBINARY.");
  testInvalidCast<int32_t>(
      "varbinary", {12}, "Cannot cast INTEGER to VARBINARY.");
  testInvalidCast<int64_t>(
      "varbinary", {12}, "Cannot cast BIGINT to VARBINARY.");
}

TEST_F(CastExprTest, integerToDecimal) {
  testIntToDecimalCasts<int8_t>();
  testIntToDecimalCasts<int16_t>();
  testIntToDecimalCasts<int32_t>();
  testIntToDecimalCasts<int64_t>();
}

TEST_F(CastExprTest, boolToDecimal) {
  // Bool to short decimal.
  auto input =
      makeFlatVector<bool>({true, false, false, true, true, true, false});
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
}

TEST_F(CastExprTest, varcharToDecimal) {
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
                  669260, 10962463713375599297U), // 12345678901234567890123457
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
      makeConstant<int128_t>(DecimalUtil::kLongDecimalMax, 2, DECIMAL(38, 38)));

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
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {"-3E+ 2"},
      "Cannot cast VARCHAR '-3E+ 2' to DECIMAL(12, 2). Value is not a number. Non-digit character is not allowed in the exponent part.");
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {"1.23 "},
      "Cannot cast VARCHAR '1.23 ' to DECIMAL(38, 0). Value is not a number.");
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {"-3E+2 "},
      "Cannot cast VARCHAR '-3E+2 ' to DECIMAL(12, 2). Value is not a number. Non-digit character is not allowed in the exponent part.");
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(38, 0),
      {" 1.23"},
      "Cannot cast VARCHAR ' 1.23' to DECIMAL(38, 0). Value is not a number. Extracted digits are empty.");
  testThrow<std::string>(
      VARCHAR(),
      DECIMAL(12, 2),
      {" -3E+2"},
      "Cannot cast VARCHAR ' -3E+2' to DECIMAL(12, 2). Value is not a number. Extracted digits are empty.");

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

TEST_F(CastExprTest, castInTry) {
  // Test try(cast(array(varchar) as array(bigint))) whose input vector is
  // wrapped in dictinary encoding. The row of ["2a"] should trigger an error
  // during casting and the try expression should turn this error into a null
  // at this row.
  auto input = makeRowVector({makeNullableArrayVector<StringView>(
      {{{"1"_sv}}, {{"2a"_sv}}, std::nullopt, std::nullopt})});
  auto expected = makeNullableArrayVector<int64_t>(
      {{{1}}, std::nullopt, std::nullopt, std::nullopt});

  evaluateAndVerifyCastInTryDictEncoding(
      ARRAY(VARCHAR()), ARRAY(BIGINT()), input, expected);

  // Test try(cast(map(varchar, bigint) as map(bigint, bigint))) where "3a"
  // should trigger an error at the first row.
  auto map = makeRowVector({makeMapVector<StringView, int64_t>(
      {{{"1", 2}, {"3a", 4}}, {{"5", 6}, {"7", 8}}})});
  auto mapExpected = makeNullableMapVector<int64_t, int64_t>(
      {std::nullopt, {{{5, 6}, {7, 8}}}});
  evaluateAndVerifyCastInTryDictEncoding(
      MAP(VARCHAR(), BIGINT()), MAP(BIGINT(), BIGINT()), map, mapExpected);

  // Test try(cast(array(varchar) as array(bigint))) where "2a" should trigger
  // an error at the first row.
  auto array =
      makeArrayVector<StringView>({{"1"_sv, "2a"_sv}, {"3"_sv, "4"_sv}});
  auto arrayExpected =
      vectorMaker_.arrayVectorNullable<int64_t>({std::nullopt, {{3, 4}}});
  evaluateAndVerifyCastInTryDictEncoding(
      ARRAY(VARCHAR()), ARRAY(BIGINT()), makeRowVector({array}), arrayExpected);

  arrayExpected = vectorMaker_.arrayVectorNullable<int64_t>(
      {std::nullopt, std::nullopt, std::nullopt});
  evaluateAndVerifyCastInTryDictEncoding(
      ARRAY(VARCHAR()),
      ARRAY(BIGINT()),
      makeRowVector({BaseVector::wrapInConstant(3, 0, array)}),
      arrayExpected);

  auto nested = makeRowVector({makeNullableNestedArrayVector<StringView>(
      {{{{{"1"_sv, "2"_sv}}, {{"3"_sv}}, {{"4a"_sv, "5"_sv}}}},
       {{{{"6"_sv, "7"_sv}}}}})});
  auto nestedExpected =
      makeNullableNestedArrayVector<int64_t>({std::nullopt, {{{{6, 7}}}}});
  evaluateAndVerifyCastInTryDictEncoding(
      ARRAY(ARRAY(VARCHAR())), ARRAY(ARRAY(BIGINT())), nested, nestedExpected);
}

TEST_F(CastExprTest, doubleToDecimal) {
  // Double to short decimal.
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

  testThrow<double>(
      DOUBLE(),
      DECIMAL(10, 2),
      {9999999999999999999999.99},
      "Cannot cast DOUBLE '1e+22' to DECIMAL(10, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(10, 2),
      {static_cast<double>(
          static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1)},
      "Cannot cast DOUBLE '9.223372036854776e+18' to DECIMAL(10, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(10, 2),
      {static_cast<double>(
          static_cast<int128_t>(std::numeric_limits<int64_t>::min()) - 1)},
      "Cannot cast DOUBLE '-9.223372036854776e+18' to DECIMAL(10, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(20, 2),
      {static_cast<double>(DecimalUtil::kLongDecimalMax)},
      "Cannot cast DOUBLE '1e+38' to DECIMAL(20, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(20, 2),
      {static_cast<double>(DecimalUtil::kLongDecimalMin)},
      "Cannot cast DOUBLE '-1e+38' to DECIMAL(20, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(38, 2),
      {std::numeric_limits<double>::max()},
      "Cannot cast DOUBLE '1.7976931348623157e+308' to DECIMAL(38, 2). Result overflows.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(38, 2),
      {std::numeric_limits<double>::lowest()},
      "Cannot cast DOUBLE '-1.7976931348623157e+308' to DECIMAL(38, 2). Result overflows.");
  testCast(
      makeConstant<double>(std::numeric_limits<double>::min(), 1),
      makeConstant<int128_t>(0, 1, DECIMAL(38, 2)));

  testThrow<double>(
      DOUBLE(),
      DECIMAL(38, 2),
      {INFINITY},
      "Cannot cast DOUBLE 'Infinity' to DECIMAL(38, 2). The input value should be finite.");
  testThrow<double>(
      DOUBLE(),
      DECIMAL(38, 2),
      {NAN},
      "Cannot cast DOUBLE 'NaN' to DECIMAL(38, 2). The input value should be finite.");
}

TEST_F(CastExprTest, realToDecimal) {
  // Real to short decimal.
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

  testThrow<float>(
      REAL(), DECIMAL(10, 2), {9999999999999999999999.99}, "Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(10, 2),
      {static_cast<float>(
          static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1)},
      "Cannot cast REAL '9.223372036854776e+18' to DECIMAL(10, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(10, 2),
      {static_cast<float>(
          static_cast<int128_t>(std::numeric_limits<int64_t>::min()) - 1)},
      "Cannot cast REAL '-9.223372036854776e+18' to DECIMAL(10, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(20, 2),
      {static_cast<float>(DecimalUtil::kLongDecimalMax)},
      "Cannot cast REAL '9.999999680285692e+37' to DECIMAL(20, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(20, 2),
      {static_cast<float>(DecimalUtil::kLongDecimalMin)},
      "Cannot cast REAL '-9.999999680285692e+37' to DECIMAL(20, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(38, 2),
      {std::numeric_limits<float>::max()},
      "Cannot cast REAL '3.4028234663852886e+38' to DECIMAL(38, 2). Result overflows.");
  testThrow<float>(
      REAL(),
      DECIMAL(38, 2),
      {std::numeric_limits<float>::lowest()},
      "Cannot cast REAL '-3.4028234663852886e+38' to DECIMAL(38, 2). Result overflows.");
  testCast(
      makeConstant<float>(std::numeric_limits<float>::min(), 1),
      makeConstant<int128_t>(0, 1, DECIMAL(38, 2)));

  testThrow<float>(
      REAL(),
      DECIMAL(38, 2),
      {INFINITY},
      "Cannot cast REAL 'Infinity' to DECIMAL(38, 2). The input value should be finite.");
  testThrow<float>(
      REAL(),
      DECIMAL(38, 2),
      {NAN},
      "Cannot cast REAL 'NaN' to DECIMAL(38, 2). The input value should be finite.");
}

TEST_F(CastExprTest, primitiveNullConstant) {
  // Evaluate cast(NULL::double as bigint).
  auto cast =
      makeCastExpr(makeConstantNullExpr(TypeKind::DOUBLE), BIGINT(), false);

  auto result = evaluate(
      cast, makeRowVector({makeFlatVector<int64_t>(std::vector<int64_t>{1})}));
  auto expectedResult = makeNullableFlatVector<int64_t>({std::nullopt});
  assertEqualVectors(expectedResult, result);

  // Evaluate cast(try_cast(NULL::varchar as double) as bigint).
  auto innerCast =
      makeCastExpr(makeConstantNullExpr(TypeKind::VARCHAR), DOUBLE(), true);
  auto outerCast = makeCastExpr(innerCast, BIGINT(), false);

  result = evaluate(outerCast, makeRowVector(ROW({}, {}), 1));
  assertEqualVectors(expectedResult, result);
}

TEST_F(CastExprTest, primitiveWithDictionaryIntroducedNulls) {
  exec::registerVectorFunction(
      "add_dict",
      TestingDictionaryFunction::signatures(),
      std::make_unique<TestingDictionaryFunction>(2));

  {
    auto data = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto result = evaluate(
        "cast(add_dict(add_dict(c0)) as smallint)", makeRowVector({data}));
    auto expected = makeNullableFlatVector<int16_t>(
        {std::nullopt,
         std::nullopt,
         3,
         4,
         5,
         6,
         7,
         std::nullopt,
         std::nullopt});
    assertEqualVectors(expected, result);
  }

  {
    auto data = makeNullableFlatVector<int64_t>(
        {1,
         2,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         std::nullopt,
         8,
         9});
    auto result = evaluate(
        "cast(add_dict(add_dict(c0)) as varchar)", makeRowVector({data}));
    auto expected = makeNullConstant(TypeKind::VARCHAR, 9);
    assertEqualVectors(expected, result);
  }
}

TEST_F(CastExprTest, castAsCall) {
  // Invoking cast through a CallExpr instead of a CastExpr
  const std::vector<std::optional<int32_t>> inputValues = {1, 2, 3, 100, -100};
  const std::vector<std::optional<double>> outputValues = {
      1.0, 2.0, 3.0, 100.0, -100.0};

  auto input = makeRowVector({makeNullableFlatVector(inputValues)});
  core::TypedExprPtr inputField =
      std::make_shared<const core::FieldAccessTypedExpr>(INTEGER(), "c0");
  core::TypedExprPtr callExpr =
      std::make_shared<const core::CallTypedExpr>(DOUBLE(), "cast", inputField);

  auto result = evaluate(callExpr, input);
  auto expected = makeNullableFlatVector(outputValues);
  assertEqualVectors(expected, result);
}

namespace {
/// Wraps input in a constant encoding that repeats the first element and
/// then in dictionary that reverses the order of rows.
class TestingDictionaryOverConstFunction : public exec::VectorFunction {
 public:
  TestingDictionaryOverConstFunction() {}

  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& /*outputType*/,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    const auto size = rows.size();
    auto constant = BaseVector::wrapInConstant(size, 0, args[0]);

    auto indices = functions::test::makeIndicesInReverse(size, context.pool());
    auto nulls = allocateNulls(size, context.pool());
    result =
        BaseVector::wrapInDictionary(nulls, indices, size, std::move(constant));
  }

  static std::vector<std::shared_ptr<exec::FunctionSignature>> signatures() {
    // T -> T
    return {exec::FunctionSignatureBuilder()
                .typeVariable("T")
                .returnType("T")
                .argumentType("T")
                .build()};
  }
};
} // namespace

TEST_F(CastExprTest, dictionaryOverConst) {
  // Verify that cast properly handles an input where the vector has a
  // dictionary layer wrapped over a constant layer.
  exec::registerVectorFunction(
      "dictionary_over_const",
      TestingDictionaryOverConstFunction::signatures(),
      std::make_unique<TestingDictionaryOverConstFunction>());

  auto data = makeFlatVector<int64_t>({1, 2, 3, 4, 5});
  auto result = evaluate(
      "cast(dictionary_over_const(c0) as smallint)", makeRowVector({data}));
  auto expected = makeNullableFlatVector<int16_t>({1, 1, 1, 1, 1});
  assertEqualVectors(expected, result);
}

namespace {
// Wrap input in a dictionary that point to subset of rows of the inner
// vector.
class TestingDictionaryToFewerRowsFunction : public exec::VectorFunction {
 public:
  TestingDictionaryToFewerRowsFunction() {}

  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& /*outputType*/,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    const auto size = rows.size();
    auto indices =
        makeIndices(size, [](auto /*row*/) { return 0; }, context.pool());

    result = BaseVector::wrapInDictionary(nullptr, indices, size, args[0]);
  }

  static std::vector<std::shared_ptr<exec::FunctionSignature>> signatures() {
    // T -> T
    return {exec::FunctionSignatureBuilder()
                .typeVariable("T")
                .returnType("T")
                .argumentType("T")
                .build()};
  }
};

} // namespace

TEST_F(CastExprTest, dictionaryEncodedNestedInput) {
  // Cast ARRAY<ROW<BIGINT>> to ARRAY<ROW<VARCHAR>> where the outermost ARRAY
  // layer and innermost BIGINT layer are dictionary-encoded. This test case
  // ensures that when casting the ROW<BIGINT> vector, the result ROW vector
  // would not be longer than the result VARCHAR vector. In the test below,
  // the ARRAY vector has 2 rows, each containing 3 elements. The ARRAY vector
  // is wrapped in a dictionary layer that only references its first row,
  // hence only the first 3 out of 6 rows are evaluated for the ROW and BIGINT
  // vector. The BIGINT vector is also dictionary-encoded, so CastExpr
  // produces a result VARCHAR vector of length 3. If the casting of the ROW
  // vector produces a result ROW<VARCHAR> vector of the length of all rows,
  // i.e., 6, the subsequent call to Expr::addNull() would throw due to the
  // attempt of accessing the element VARCHAR vector at indices corresonding
  // to the non-existent ROW at indices 3--5.
  exec::registerVectorFunction(
      "add_dict",
      TestingDictionaryToFewerRowsFunction::signatures(),
      std::make_unique<TestingDictionaryToFewerRowsFunction>(),
      exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build());

  auto elements = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6});
  auto elementsInDict = BaseVector::wrapInDictionary(
      nullptr, makeIndices(6, [](auto row) { return row; }), 6, elements);
  auto row = makeRowVector({elementsInDict}, [](auto row) { return row == 2; });
  auto array = makeArrayVector({0, 3}, row);

  auto result = evaluate(
      "cast(add_dict(c0) as STRUCT(i varchar)[])", makeRowVector({array}));

  auto expectedElements = makeNullableFlatVector<StringView>(
      {"1"_sv, "2"_sv, "n"_sv, "1"_sv, "2"_sv, "n"_sv});
  auto expectedRow =
      makeRowVector({expectedElements}, [](auto row) { return row % 3 == 2; });
  auto expectedArray = makeArrayVector({0, 3}, expectedRow);
  assertEqualVectors(expectedArray, result);
}

TEST_F(CastExprTest, smallerNonNullRowsSizeThanRows) {
  // Evaluating Cast in Coalesce as the second argument triggers the copy of
  // Cast localResult to the result vector. The localResult vector is of the
  // size nonNullRows which can be smaller than rows. This test ensures that
  // Cast doesn't attempt to access values out-of-bound and hit errors.
  exec::registerVectorFunction(
      "add_dict_with_2_trailing_nulls",
      TestingDictionaryFunction::signatures(),
      std::make_unique<TestingDictionaryFunction>(2));

  auto data = makeRowVector(
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeNullableFlatVector<double>({std::nullopt, 6, 7, std::nullopt})});
  auto result = evaluate(
      "coalesce(c1, cast(add_dict_with_2_trailing_nulls(c0) as double))", data);
  auto expected = makeNullableFlatVector<double>({4, 6, 7, std::nullopt});
  assertEqualVectors(expected, result);
}

TEST_F(CastExprTest, tryCastDoesNotHideInputsAndExistingErrors) {
  auto test = [&](const std::string& castExprThatThrow,
                  const std::string& type,
                  const auto& data) {
    ASSERT_THROW(
        auto result = evaluate(
            fmt::format("try_cast({} as {})", castExprThatThrow, type), data),
        VeloxException);

    ASSERT_NO_THROW(evaluate(
        fmt::format("try (cast ({} as {}))", castExprThatThrow, type), data));
    ASSERT_NO_THROW(evaluate(fmt::format("try_{}", castExprThatThrow), data));
    ASSERT_NO_THROW(evaluate(fmt::format("try ({})", castExprThatThrow), data));
  };

  {
    auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})});
    test("cast('' as int)", "int", data);
  }

  {
    auto data =
        makeRowVector({makeArrayVector<StringView>({{"1", "", "3", "4"}})});
    test("cast(c0 as integer[])", "integer[]", data);
    test("cast(map(c0, c0) as map(int, int))", "map(int, int)", data);
    test(
        "cast(row_constructor(c0, c0, c0) as struct(a int[], b bigint[], c float[]))",
        "struct(a int[], b bigint[], c float[])",
        data);
  }

  {
    auto data = makeRowVector(
        {makeFlatVector<bool>({true, false, true, false}),
         makeFlatVector<StringView>({{"1", "2", "3", "4"}})});

    ASSERT_THROW(
        evaluate("switch(c0, cast('' as int), cast(c1 as integer))", data),
        VeloxException);

    ASSERT_THROW(
        evaluate("switch(c0, cast('' as int), try_cast(c1 as integer))", data),
        VeloxException);
    {
      auto result = evaluate(
          "try(switch(c0, cast('' as int), cast(c1 as integer)))", data);
      ASSERT_TRUE(result->isNullAt(0));
      ASSERT_TRUE(result->isNullAt(2));
    }

    {
      auto result = evaluate(
          "try(switch(c0, try_cast('' as int), cast(c1 as integer)))", data);
      ASSERT_TRUE(result->isNullAt(0));
      ASSERT_TRUE(result->isNullAt(2));
    }
  }
}

TEST_F(CastExprTest, lazyInput) {
  auto lazy =
      vectorMaker_.lazyFlatVector<int64_t>(5, [](auto row) { return row; });
  auto indices = makeIndices({0, 1, 2, 3, 4});
  auto dictionary = BaseVector::wrapInDictionary(nullptr, indices, 5, lazy);
  dictionary->loadedVector();
  auto data = makeRowVector(
      {dictionary,
       makeNullableFlatVector<int64_t>(
           {std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt})});

  evaluate("cast(switch(gt(c0, c1), c1, c0) as double)", data);
}

TEST_F(CastExprTest, identicalTypes) {
  auto data = makeRowVector({
      makeFlatIdentityVector<int64_t>(10),
  });
  auto result = evaluate("cast(c0 as bigint)", data);
  ASSERT_EQ(result.get(), data->childAt(0).get());
}

TEST_F(CastExprTest, skipCastEvaluation) {
  // Inputs to error_on_odd_else_unknown are even, odd.
  // Input to cast is an UNKNOWN vector which is not supported.
  // Verify that input rows marked as errors are skipped.
  {
    auto data = makeRowVector({
        makeFlatVector<int>(10, [&](auto row) { return row; }),
    });

    VELOX_ASSERT_THROW(
        evaluate("try(cast(error_on_odd_else_unknown(c0) as INTEGER))", data),
        "not a scalar type! kind: UNKNOWN");
  }

  // All inputs to error_on_odd_else_unknown are odd.
  // All inputs to cast are errors, we skip evaluation.
  {
    auto data = makeRowVector({
        makeFlatVector<int>(10, [&](auto row) { return row * 2 + 1; }),
    });

    auto result =
        evaluate("try(cast(error_on_odd_else_unknown(c0) as INTEGER))", data);
    ASSERT_EQ(BaseVector::countNulls(result->nulls(), result->size()), 10);
  }

  // Ensure trailing rows that are marked as error are handled correctly as they
  // can result in intermediate result vectors of smaller size.
  {
    auto data = makeRowVector({
        makeFlatVector<int64_t>({1, 2, 3, 0}),
    });
    auto result = evaluate("try(cast((c0 / c0) as VARCHAR))", data);
    auto expected =
        makeNullableFlatVector<StringView>({"1", "1", "1", std::nullopt});
    assertEqualVectors(result, expected);
  }
}

TEST_F(CastExprTest, intervalDayTimeToVarchar) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>(
          {kMillisInDay,
           kMillisInHour,
           kMillisInMinute,
           kMillisInSecond,
           5 * kMillisInDay + 14 * kMillisInHour + 20 * kMillisInMinute +
               52 * kMillisInSecond + 88,
           -(kMillisInDay + kMillisInHour + kMillisInMinute + kMillisInSecond +
             88),
           std::numeric_limits<int64_t>::min()},
          INTERVAL_DAY_TIME()),
  });

  auto result = evaluate("cast(c0 as varchar)", data);
  auto expected = makeFlatVector<std::string>({
      "1 00:00:00.000",
      "0 01:00:00.000",
      "0 00:01:00.000",
      "0 00:00:01.000",
      "5 14:20:52.088",
      "-1 01:01:01.088",
      "-106751991167 07:12:55.808",
  });

  assertEqualVectors(expected, result);

  // Reverse cast is not supported.
  VELOX_ASSERT_THROW(
      evaluate("cast('5 14:20:52.088' as interval day to second)", data),
      "Cast from VARCHAR to INTERVAL DAY TO SECOND is not supported");
}

TEST_F(CastExprTest, calendarIntervalToVarchar) {
  // 1 hour, 2 minutes, 3 seconds in microseconds.
  const int64_t micros = 1L * 3600000000L + 2L * 60000000L + 3L * 1000000L;
  auto data = makeRowVector({
      makeNullableFlatVector<int128_t>(
          {CalendarInterval(0, 0, 0).pack(),
           CalendarInterval(14, 0, 0).pack(),
           CalendarInterval(0, 5, 0).pack(),
           CalendarInterval(0, 0, micros).pack(),
           CalendarInterval(14, 5, micros).pack(),
           CalendarInterval(-14, 0, 0).pack(),
           CalendarInterval(0, 0, 1500000L).pack(),
           std::nullopt},
          CALENDAR_INTERVAL()),
  });

  auto result = evaluate("cast(c0 as varchar)", data);
  auto expected = makeNullableFlatVector<std::string>({
      "0 seconds",
      "1 years 2 months",
      "5 days",
      "1 hours 2 minutes 3 seconds",
      "1 years 2 months 5 days 1 hours 2 minutes 3 seconds",
      "-1 years -2 months",
      "1.5 seconds",
      std::nullopt,
  });

  assertEqualVectors(expected, result);

  // CalendarInterval cast to an unsupported target type hits the
  // SAFE_VELOX_UNSUPPORTED fallback.
  VELOX_ASSERT_THROW(
      evaluate("cast(c0 as bigint)", data),
      "Cast from INTERVAL to BIGINT is not supported");
}

class BigintTypeWithCustomComparisonCastOperator final
    : public exec::CastOperator {
  BigintTypeWithCustomComparisonCastOperator() = default;

 public:
  static std::shared_ptr<const CastOperator> get() {
    VELOX_CONSTEXPR_SINGLETON BigintTypeWithCustomComparisonCastOperator
        kInstance;
    return {std::shared_ptr<const CastOperator>{}, &kInstance};
  }

  void castTo(
      const BaseVector& input,
      exec::EvalCtx& context,
      const SelectivityVector& rows,
      const TypePtr& resultType,
      VectorPtr& result) const override {
    VELOX_FAIL("Cast to BigintTypeWithCustomComparison should not be called");
  }

  void castFrom(
      const BaseVector& input,
      exec::EvalCtx& context,
      const SelectivityVector& rows,
      const TypePtr& resultType,
      VectorPtr& result) const override {
    VELOX_FAIL("Cast from BigintTypeWithCustomComparison should not be called");
  }
};

class BigintTypeWithCustomComparisonTypeFactory : public CustomTypeFactory {
 public:
  TypePtr getType(const std::vector<TypeParameter>& parameters) const override {
    VELOX_CHECK(parameters.empty());
    return BIGINT_TYPE_WITH_CUSTOM_COMPARISON();
  }

  // Type casting from and to TimestampWithTimezone is not supported yet.
  exec::CastOperatorPtr getCastOperator() const override {
    return BigintTypeWithCustomComparisonCastOperator::get();
  }

  AbstractInputGeneratorPtr getInputGenerator(
      const InputGeneratorConfig& config) const override {
    return nullptr;
  }
};

TEST_F(CastExprTest, skipUnnecessaryChildrenOfComplexTypes) {
  // bigint type with custom comparison is registered with a custom cast
  // operator that always throws, we use this to ensure the children of complex
  // types are not cast if they are already the right type.
  //
  // We use bigint type with custom comparison so that we can leverage an
  // existing custom type that was written for testing purposes.
  SCOPE_EXIT {
    unregisterCustomType(BIGINT_TYPE_WITH_CUSTOM_COMPARISON()->name());
  };

  VELOX_CHECK(
      registerCustomType(
          BIGINT_TYPE_WITH_CUSTOM_COMPARISON()->name(),
          std::make_unique<const BigintTypeWithCustomComparisonTypeFactory>()),
      "Failed to register custom type 'bigint type with custom comparison'");

  const auto valuesThatThrowOnCast = makeFlatVector<int64_t>(
      10,
      [](vector_size_t row) { return row; },
      nullptr,
      BIGINT_TYPE_WITH_CUSTOM_COMPARISON());
  // We make an exact copy of the Vector, this is necessary so that if it's
  // possible the Type pointers are different we get Vectors with different Type
  // pointers (in practice this isn't possible for primitive types, this is just
  // for completeness).
  const auto castedValuesThatThrowOnCast = makeFlatVector<int64_t>(
      10,
      [](vector_size_t row) { return row; },
      nullptr,
      BIGINT_TYPE_WITH_CUSTOM_COMPARISON());
  const auto arrayOfValuesThatThrowOnCast =
      makeArrayVector({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, valuesThatThrowOnCast);
  // Again make an exact copy of the Vector, in this case, because the type is
  // complex, the Vectors actually do have different Type pointers.
  const auto castedArrayOfValuesThatThrowOnCast =
      makeArrayVector({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, valuesThatThrowOnCast);
  const auto valuesToCast =
      makeFlatVector<int32_t>(10, [](vector_size_t row) { return row; });
  // Make an exact copy of the Vector with a different type (bigint instead of
  // int).
  const auto castedValuesToCast =
      makeFlatVector<int64_t>(10, [](vector_size_t row) { return row; });

  setCastMatchStructByName(true);
  // Casting a row skips fields that don't need to change.
  {
    const auto rowVector = makeRowVector(
        {valuesThatThrowOnCast, arrayOfValuesThatThrowOnCast, valuesToCast});
    const auto expectedRowVector = makeRowVector(
        {castedValuesThatThrowOnCast,
         castedArrayOfValuesThatThrowOnCast,
         castedValuesToCast});
    testCast(rowVector, expectedRowVector);
  }
  // Casting a map skips primitve keys that don't need to change.
  {
    const auto mapVector =
        makeMapVector({0, 2, 4, 6, 8}, valuesThatThrowOnCast, valuesToCast);
    const auto expectedMapVector = makeMapVector(
        {0, 2, 4, 6, 8}, castedValuesThatThrowOnCast, castedValuesToCast);
    testCast(mapVector, expectedMapVector);
  }
  // Casting a map skips complex keys that don't need to change.
  {
    const auto mapVector = makeMapVector(
        {0, 2, 4, 6, 8}, arrayOfValuesThatThrowOnCast, valuesToCast);
    const auto expectedMapVector = makeMapVector(
        {0, 2, 4, 6, 8},
        castedArrayOfValuesThatThrowOnCast,
        castedValuesToCast);
    testCast(mapVector, expectedMapVector);
  }
  // Casting a map skips primitve values that don't need to change.
  {
    const auto mapVector =
        makeMapVector({0, 2, 4, 6, 8}, valuesToCast, valuesThatThrowOnCast);
    const auto expectedMapVector = makeMapVector(
        {0, 2, 4, 6, 8}, castedValuesToCast, castedValuesThatThrowOnCast);
    testCast(mapVector, expectedMapVector);
  }
  // Casting a map skips complex values that don't need to change.
  {
    const auto mapVector = makeMapVector(
        {0, 2, 4, 6, 8}, valuesToCast, arrayOfValuesThatThrowOnCast);
    const auto expectedMapVector = makeMapVector(
        {0, 2, 4, 6, 8},
        castedValuesToCast,
        castedArrayOfValuesThatThrowOnCast);
    testCast(mapVector, expectedMapVector);
  }
}

TEST_F(CastExprTest, timeToVarcharCast) {
  {
    // Test casting TIME to VARCHAR

    // Test various TIME values (milliseconds since midnight)
    // 0 = 00:00:00.000
    // 3661000 = 01:01:01.000
    // 43200000 = 12:00:00.000 (noon)
    // 86399999 = 23:59:59.999
    auto timeVector =
        makeFlatVector<int64_t>({0, 3661000, 43200000, 86399999}, TIME());

    auto result = evaluate<FlatVector<StringView>>(
        "cast(c0 as varchar)", makeRowVector({timeVector}));

    auto expected = makeFlatVector<StringView>(
        {"00:00:00.000", "01:01:01.000", "12:00:00.000", "23:59:59.999"});

    assertEqualVectors(expected, result);
  }

  {
    // Test casting TIME to VARCHAR with nulls
    auto timeVector = makeNullableFlatVector<int64_t>(
        {0, std::nullopt, 43200000, std::nullopt}, TIME());

    auto result = evaluate<FlatVector<StringView>>(
        "cast(c0 as varchar)", makeRowVector({timeVector}));

    auto expected = makeNullableFlatVector<StringView>(
        {"00:00:00.000", std::nullopt, "12:00:00.000", std::nullopt});

    assertEqualVectors(expected, result);
  }

  {
    // Test try_cast for TIME to VARCHAR
    auto timeVector = makeFlatVector<int64_t>({0, 43200000}, TIME());

    auto result = evaluate<FlatVector<StringView>>(
        "try_cast(c0 as varchar)", makeRowVector({timeVector}));

    auto expected =
        makeFlatVector<StringView>({"00:00:00.000", "12:00:00.000"});

    assertEqualVectors(expected, result);
  }

  {
    // Test across different time zones with America/Los_Angeles timezone

    // Test various TIME values (milliseconds since midnight)
    // Los Angeles is UTC-8 (standard time) or UTC-7 (daylight saving time)
    auto timeVector = makeFlatVector<int64_t>(
        {
            0, // 00:00:00.000 UTC -> should adjust for timezone
            3661000, // 01:01:01.000 UTC -> should adjust for timezone
            43200000, // 12:00:00.000 UTC -> should adjust for timezone
            86399999, // 23:59:59.999 UTC -> should adjust for timezone
            25200000, // 07:00:00.000 UTC -> should adjust for timezone
            72000000 // 20:00:00.000 UTC -> should adjust for timezone
        },
        TIME());

    // With timezone displacement, the times should be adjusted
    // Note: The exact expected values depend on the timezone implementation
    // This test verifies that timezone-aware casting is working

    {
      // In Daylight savings time at session start time below.
      setSessionStartTimeAndTimeZone(
          1756710000000, "America/Los_Angeles"); // 2025-09-01T00:00:00.000

      auto result = evaluate<FlatVector<StringView>>(
          "cast(c0 as varchar)", makeRowVector({timeVector}));

      auto expected = makeFlatVector<StringView>({
          "17:00:00.000", // 00:00:00.000 - 7 hours = 17:00:00.000 (previous
                          // day)
          "18:01:01.000", // 01:01:01.000 - 7 hours = 18:01:01.000 (previous
                          // day)
          "05:00:00.000", // 12:00:00.000 - 7 hours = 05:00:00.000
          "16:59:59.999", // 23:59:59.999 - 7 hours = 16:59:59.999
          "00:00:00.000", // 07:00:00.000 - 7 hours = 00:00:00.000 (mid night)
          "13:00:00.000" // 20:00:00.000 - 7 hours = 12:00:00.000
      });

      assertEqualVectors(expected, result);
    }

    {
      // Not In Daylight savings time at session start time below.
      setSessionStartTimeAndTimeZone(
          1762761600000, "America/Los_Angeles"); // 025-11-10T00:00:00.000

      auto result = evaluate<FlatVector<StringView>>(
          "cast(c0 as varchar)", makeRowVector({timeVector}));

      auto expected = makeFlatVector<StringView>({
          "16:00:00.000", // 00:00:00.000 - 8 hours = 16:00:00.000 (previous
                          // day)
          "17:01:01.000", // 01:01:01.000 - 8 hours = 17:01:01.000 (previous
                          // day)
          "04:00:00.000", // 12:00:00.000 - 8 hours = 04:00:00.000
          "15:59:59.999", // 23:59:59.999 - 8 hours = 15:59:59.999
          "23:00:00.000", // 07:00:00.000 - 8 hours = 23:00:00.000 (previous
                          // day)
          "12:00:00.000" // 20:00:00.000 - 8 hours = 12:00:00.000
      });

      assertEqualVectors(expected, result);
    }

    {
      // Try this again with a different timezone
      setTimezone("Australia/Perth");

      auto result = evaluate<FlatVector<StringView>>(
          "cast(c0 as varchar)", makeRowVector({timeVector}));

      // Perth is always UTC+8 (no daylight saving time)
      auto expected = makeFlatVector<StringView>({
          "08:00:00.000", // 00:00:00.000 + 8 hours
          "09:01:01.000", // 01:01:01.000 + 8 hours
          "20:00:00.000", // 12:00:00.000 + 8 hours
          "07:59:59.999", // 23:59:59.999 + 8 hours (wraps around)
          "15:00:00.000", // 07:00:00.000 + 8 hours
          "04:00:00.000" // 20:00:00.000 + 8 hours (wraps around)
      });

      assertEqualVectors(expected, result);
    }
  }

  {
    // Test during daylight saving time , March 10, 2024 09:00:00 AM UTC
    // Spring forward. The clock jumps forward 1 hour, from 2:00 AM to 3:00 AM.
    setSessionStartTimeAndTimeZone(1710061200000, "America/Los_Angeles");

    auto timeVector = makeFlatVector<int64_t>(
        {
            0, // 00:00:00.000 UTC -> should adjust for timezone
            3661000, // 01:01:01.000 UTC -> should adjust for timezone
            43200000, // 12:00:00.000 UTC -> should adjust for timezone
            86399999, // 23:59:59.999 UTC -> should adjust for timezone
            25200000, // 07:00:00.000 UTC -> should adjust for timezone
            72000000 // 20:00:00.000 UTC -> should adjust for timezone
        },
        TIME());

    auto result = evaluate<FlatVector<StringView>>(
        "cast(c0 as varchar)", makeRowVector({timeVector}));

    auto expected = makeFlatVector<StringView>({
        "16:00:00.000", // 00:00:00.000 - 8 hours = 16:00:00.000 (previous
                        // day)
        "17:01:01.000", // 01:01:01.000 - 8 hours = 17:01:01.000 (previous
                        // day)
        "05:00:00.000", // 12:00:00.000 - 7 hours = 05:00:00.000
        "16:59:59.999", // 23:59:59.999 - 7 hours = 16:59:59.999
        "23:00:00.000", // 07:00:00.000 - 8 hours = 23:00:00.000 (previous
                        // day)
        "13:00:00.000" // 20:00:00.000 - 7 hours = 13:00:00.000
    });

    assertEqualVectors(expected, result);

    // Fall Back. The clock jumps back 1 hour, from 2:00 AM to 1:00 AM.
    setSessionStartTimeAndTimeZone(1730620800000, "America/Los_Angeles");

    result = evaluate<FlatVector<StringView>>(
        "cast(c0 as varchar)", makeRowVector({timeVector}));

    expected = makeFlatVector<StringView>({
        "17:00:00.000", // 00:00:00.000 - 7 hours = 17:00:00.000 (previous
                        // day)
        "18:01:01.000", // 01:01:01.000 - 7 hours = 18:01:01.000 (previous
                        // day)
        "04:00:00.000", // 12:00:00.000 - 8 hours = 04:00:00.000
        "15:59:59.999", // 23:59:59.999 - 8 hours = 15:59:59.999
        "00:00:00.000", // 07:00:00.000 - 7 hours = 00:00:00.000 (previous
                        // day)
        "12:00:00.000" // 20:00:00.000 - 8 hours = 12:00:00.000
    });

    assertEqualVectors(expected, result);
  }
}

TEST_F(CastExprTest, timeToBigintCast) {
  testCast<int64_t, int64_t>(
      TIME(),
      BIGINT(),
      {0, 3'661'000, 43'200'000, 86'399'999, std::nullopt},
      {0, 3'661'000, 43'200'000, 86'399'999, std::nullopt});
}

TEST_F(CastExprTest, varcharToTimeCast) {
  // Set session time zone to UTC before running the tests
  setTimezone("UTC");

  {
    // Test casting VARCHAR to TIME with valid time strings
    auto varcharVector = makeFlatVector<StringView>(
        {"00:00:00.000",
         "01:01:01.000",
         "12:00:00.000",
         "23:59:59.999",
         "09:30:15.123",
         "18:45:30.500"});

    // Use makeCastExpr directly to avoid DuckDB parser issues
    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto result = evaluate(castExpr, makeRowVector({varcharVector}));

    // TIME is milliseconds since midnight
    auto expected = makeFlatVector<int64_t>(
        {
            0, // 00:00:00.000
            3661000, // 01:01:01.000 = 3600*1000 + 60*1000 + 1*1000
            43200000, // 12:00:00.000 = 12*3600*1000
            86399999, // 23:59:59.999 = 23*3600*1000 + 59*60*1000 + 59*1000 +
                      // 999
            34215123, // 09:30:15.123 = 9*3600*1000 + 30*60*1000 + 15*1000 + 123
            67530500 // 18:45:30.500 = 18*3600*1000 + 45*60*1000 + 30*1000 + 500
        },
        TIME());

    assertEqualVectors(expected, result);
  }

  {
    // Test casting VARCHAR to TIME with nulls
    auto varcharVector = makeNullableFlatVector<StringView>(
        {"00:00:00.000", std::nullopt, "12:00:00.000", std::nullopt});

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto result = evaluate(castExpr, makeRowVector({varcharVector}));

    auto expected = makeNullableFlatVector<int64_t>(
        {0, std::nullopt, 43200000, std::nullopt}, TIME());

    assertEqualVectors(expected, result);
  }

  {
    // Test time formats without seconds and milliseconds
    auto varcharVector = makeFlatVector<StringView>(
        {"00:00:00", "12:30:45", "23:59:59", "12:30"});

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto result = evaluate(castExpr, makeRowVector({varcharVector}));

    auto expected = makeFlatVector<int64_t>(
        {
            0, // 00:00:00
            45045000, // 12:30:45 = 12*3600*1000 + 30*60*1000 + 45*1000
            86399000, // 23:59:59 = 23*3600*1000 + 59*60*1000 + 59*1000
            45000000, // 12:30 = 12*3600*1000 + 30*60*1000
        },
        TIME());

    assertEqualVectors(expected, result);
  }

  {
    // Test try_cast with invalid formats
    auto varcharVector = makeFlatVector<StringView>({
        "00:00:00.000", // valid
        "25:00:00.000", // invalid hour
        "12:60:00.000", // invalid minute
        "12:30:60.000", // invalid second
        "invalid" // completely invalid
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto tryCastExpr = makeCastExpr(inputField, TIME(), true);
    auto result = evaluate(tryCastExpr, makeRowVector({varcharVector}));

    auto expected = makeNullableFlatVector<int64_t>(
        {
            0, // valid
            std::nullopt, // invalid hour
            std::nullopt, // invalid minute
            std::nullopt, // invalid second
            std::nullopt // completely invalid
        },
        TIME());

    assertEqualVectors(expected, result);
  }

  {
    // Test edge cases with leading/trailing spaces (should NOT be handled -
    // should fail like Presto)
    auto varcharVector = makeFlatVector<StringView>({
        " 12:30:45.123 ", // spaces should cause failure
        "12:30:45.123", // no spaces - should succeed
        " 09:15:30.456", // leading space - should fail
        "14:22:33.789 ", // trailing space - should fail
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto tryCastExpr = makeCastExpr(inputField, TIME(), true);
    auto result = evaluate(tryCastExpr, makeRowVector({varcharVector}));

    auto expected = makeNullableFlatVector<int64_t>(
        {
            std::nullopt, // spaces cause failure
            45045123, // 12:30:45.123 without spaces succeeds
            std::nullopt, // leading space causes failure
            std::nullopt, // trailing space causes failure
        },
        TIME());

    assertEqualVectors(expected, result);
  }

  {
    // Test that Unicode digits are rejected (not converted)
    auto varcharVector = makeFlatVector<StringView>({
        "1٢:30:45.123", // Arabic digit in hour should throw error
        "12:٣٠:45.123", // Arabic digits in minute should throw error
        "12:30:٤٥.123", // Arabic digits in second should throw error
        "12:30:45.١٢٣", // Arabic digits in millisecond should throw error
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);

    // Should throw error for Unicode digits
    VELOX_ASSERT_THROW(
        evaluate(castExpr, makeRowVector({varcharVector})),
        "Invalid time format: expected ':' after hour");

    // Test with try_cast - should return null for Unicode digits
    auto tryCastExpr = makeCastExpr(inputField, TIME(), true);
    auto result = evaluate(tryCastExpr, makeRowVector({varcharVector}));

    auto expected = makeNullableFlatVector<int64_t>(
        {std::nullopt, std::nullopt, std::nullopt, std::nullopt}, TIME());

    assertEqualVectors(expected, result);
  }

  {
    // Test that microsecond precision should throw an error (not truncate)
    auto varcharVector = makeFlatVector<StringView>({
        "12:30:45.123456", // microseconds should throw error
        "12:30:45.123999", // microseconds should throw error
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);

    // Should throw error for microseconds
    VELOX_ASSERT_THROW(
        evaluate(castExpr, makeRowVector({varcharVector})),
        "fractional precision exceeds 3 digits");

    // Test with try_cast - should return null for microseconds
    auto tryCastExpr = makeCastExpr(inputField, TIME(), true);
    auto result = evaluate(tryCastExpr, makeRowVector({varcharVector}));

    auto expected =
        makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt}, TIME());

    assertEqualVectors(expected, result);

    // Test that exact milliseconds still work
    auto validVector = makeFlatVector<StringView>({"12:30:45.123"});
    auto validResult = evaluate(
        makeCastExpr(
            std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0"),
            TIME(),
            false),
        makeRowVector({validVector}));

    auto validExpected = makeFlatVector<int64_t>({45045123}, TIME());
    assertEqualVectors(validExpected, validResult);
  }

  {
    // Test timezone-aware VARCHAR to TIME casting with America/Los_Angeles
    // timezone When casting VARCHAR to TIME, the string is interpreted as local
    // time and converted to UTC (the reverse of TIME to VARCHAR)
    setSessionStartTimeAndTimeZone(
        1756710000000, "America/Los_Angeles"); // 2025-09-01T00:00:00.000 (DST)

    auto varcharVector = makeFlatVector<StringView>({
        "00:00:00.000", // Midnight local time
        "07:00:00.000", // 7 AM local time
        "12:00:00.000", // Noon local time
        "23:59:59.999" // Just before midnight local time
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto result = evaluate(castExpr, makeRowVector({varcharVector}));

    // During DST, LA is UTC-7, so local times are converted to UTC by adding 7
    // hours
    auto expected = makeFlatVector<int64_t>(
        {
            25200000, // 00:00:00.000 + 7 hours = 07:00:00.000 UTC
            50400000, // 07:00:00.000 + 7 hours = 14:00:00.000 UTC
            68400000, // 12:00:00.000 + 7 hours = 19:00:00.000 UTC
            25199999, // 23:59:59.999 + 7 hours = 06:59:59.999 UTC (next day)
        },
        TIME());

    assertEqualVectors(expected, result);
  }

  {
    // Test with different timezone settings - during standard time (not DST)
    setSessionStartTimeAndTimeZone(
        1762761600000,
        "America/Los_Angeles"); // 2025-11-10T00:00:00.000 (Standard Time)

    auto varcharVector = makeFlatVector<StringView>({
        "00:00:00.000", // Midnight local time
        "08:00:00.000", // 8 AM local time
        "12:00:00.000", // Noon local time
        "23:59:59.999" // Just before midnight local time
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto result = evaluate(castExpr, makeRowVector({varcharVector}));

    // During standard time, LA is UTC-8, so local times are converted to UTC by
    // adding 8 hours
    auto expected = makeFlatVector<int64_t>(
        {
            28800000, // 00:00:00.000 + 8 hours = 08:00:00.000 UTC
            57600000, // 08:00:00.000 + 8 hours = 16:00:00.000 UTC
            72000000, // 12:00:00.000 + 8 hours = 20:00:00.000 UTC
            28799999, // 23:59:59.999 + 8 hours = 07:59:59.999 UTC (next day)
        },
        TIME());

    assertEqualVectors(expected, result);
  }

  {
    // Test with Australia/Perth timezone
    setTimezone("Australia/Perth");

    auto varcharVector = makeFlatVector<StringView>({
        "00:00:00.000", // Midnight local time
        "06:00:00.000", // 6 AM local time
        "12:00:00.000", // Noon local time
        "18:00:00.000" // 6 PM local time
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto result = evaluate(castExpr, makeRowVector({varcharVector}));

    // Perth is UTC+8, so local times are converted to UTC by subtracting 8
    // hours
    auto expected = makeFlatVector<int64_t>(
        {
            57600000, // 00:00:00.000 - 8 hours = 16:00:00.000 UTC (previous
                      // day)
            79200000, // 06:00:00.000 - 8 hours = 22:00:00.000 UTC (previous
                      // day)
            14400000, // 12:00:00.000 - 8 hours = 04:00:00.000 UTC
            36000000 // 18:00:00.000 - 8 hours = 10:00:00.000 UTC
        },
        TIME());

    assertEqualVectors(expected, result);
  }
}

TEST_F(CastExprTest, varcharToTimeDSTGapHandling) {
  // Test DST gap handling for VARCHAR to TIME conversion during spring-forward
  // transition in America/Los_Angeles on March 10, 2024
  setSessionStartTimeAndTimeZone(
      1710064800000, "America/Los_Angeles"); // March 10, 2024 01:00:00 UTC

  {
    // Test normal times outside DST gaps work correctly
    auto varcharVector = makeFlatVector<StringView>({
        "01:30:00.000", // Before DST gap
        "03:30:00.000", // After DST gap
        "05:00:00.000", // Well after DST gap
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto timeResult = evaluate(castExpr, makeRowVector({varcharVector}));

    ASSERT_TRUE(timeResult != nullptr);
    ASSERT_EQ(timeResult->size(), 3);

    for (int i = 0; i < 3; i++) {
      EXPECT_FALSE(timeResult->isNullAt(i))
          << "Valid time at index " << i << " should not be null";
    }
  }

  {
    // Test round-trip conversion for valid times
    auto varcharVector = makeFlatVector<StringView>({
        "01:30:00.000", // Before DST gap
        "03:30:00.000", // After DST gap
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto timeResult = evaluate(castExpr, makeRowVector({varcharVector}));

    auto timeToVarcharExpr = makeCastExpr(
        std::make_shared<core::FieldAccessTypedExpr>(TIME(), "c0"),
        VARCHAR(),
        false);
    auto varcharResult =
        evaluate(timeToVarcharExpr, makeRowVector({timeResult}));

    auto result =
        std::dynamic_pointer_cast<FlatVector<StringView>>(varcharResult);
    ASSERT_TRUE(result != nullptr);

    // Times outside the DST gap should round-trip correctly
    EXPECT_EQ(result->valueAt(0), "01:30:00.000");
    EXPECT_EQ(result->valueAt(1), "03:30:00.000");
  }

  {
    // Test DST gap times with try_cast - gap times should return null
    auto varcharVector = makeFlatVector<StringView>({
        "01:30:00.000", // Before gap - should work
        "02:01:00.000", // In the gap - should return null
        "02:30:00.000", // In the gap - should return null
        "03:30:00.000", // After gap - should work
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto tryCastExpr = makeCastExpr(inputField, TIME(), true);
    auto result = evaluate(tryCastExpr, makeRowVector({varcharVector}));

    ASSERT_TRUE(result != nullptr);
    ASSERT_EQ(result->size(), 4);

    // Times before and after the gap should work
    EXPECT_FALSE(result->isNullAt(0)) << "Time before DST gap should work";
    EXPECT_FALSE(result->isNullAt(3)) << "Time after DST gap should work";

    // Gap times should return null
    EXPECT_TRUE(result->isNullAt(1)) << "Gap time 02:01:00 should return null";
    EXPECT_TRUE(result->isNullAt(2)) << "Gap time 02:30:00 should return null";
  }

  {
    // Test DST fall-back transition (November - when times are ambiguous)
    setSessionStartTimeAndTimeZone(
        1730620800000, "America/Los_Angeles"); // November 3, 2024 DST end

    auto ambiguousTimeVector = makeFlatVector<StringView>({
        "00:30:00.000", // Before fall-back - should work
        "01:30:00.000", // Ambiguous time - occurs twice during fall-back
        "02:30:00.000", // After fall-back - should work
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto tryCastExpr = makeCastExpr(inputField, TIME(), true);
    auto result = evaluate(tryCastExpr, makeRowVector({ambiguousTimeVector}));

    ASSERT_TRUE(result != nullptr);
    ASSERT_EQ(result->size(), 3);

    // All times should work during fall-back (no gaps, just ambiguity)
    EXPECT_FALSE(result->isNullAt(0)) << "Time before fall-back should work";
    EXPECT_FALSE(result->isNullAt(2)) << "Time after fall-back should work";
  }

  {
    // Test that ambiguous times during DST fall-back pick the earlier
    // occurrence (like Presto does). During fall-back, clocks go from 2:00 AM
    // to 1:00 AM, so times like 1:30 AM occur twice - we should pick the first
    // occurrence.
    setSessionStartTimeAndTimeZone(
        1730620800000, "America/Los_Angeles"); // November 3, 2024 DST end

    auto ambiguousTimeVector = makeFlatVector<StringView>({
        "01:00:00.000", // Occurs twice: once before fall-back, once after
        "01:15:00.000", // Occurs twice during the ambiguous hour
        "01:30:00.000", // Occurs twice during the ambiguous hour
        "01:45:00.000", // Occurs twice during the ambiguous hour
        "01:59:59.999", // Last ambiguous time before 2:00 AM
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto result = evaluate(castExpr, makeRowVector({ambiguousTimeVector}));

    // Convert back to VARCHAR to see which time was chosen
    auto timeToVarcharExpr = makeCastExpr(
        std::make_shared<core::FieldAccessTypedExpr>(TIME(), "c0"),
        VARCHAR(),
        false);
    auto varcharResult = evaluate(timeToVarcharExpr, makeRowVector({result}));

    auto resultVector =
        std::dynamic_pointer_cast<FlatVector<StringView>>(varcharResult);
    ASSERT_TRUE(resultVector != nullptr);

    // During fall-back in LA, we expect the earlier occurrence to be chosen.
    // The earlier occurrence is when LA is still in PDT (UTC-7).
    // Times should round-trip correctly since we picked a valid occurrence.
    EXPECT_EQ(resultVector->valueAt(0), "01:00:00.000");
    EXPECT_EQ(resultVector->valueAt(1), "01:15:00.000");
    EXPECT_EQ(resultVector->valueAt(2), "01:30:00.000");
    EXPECT_EQ(resultVector->valueAt(3), "01:45:00.000");
    EXPECT_EQ(resultVector->valueAt(4), "01:59:59.999");

    // Verify that we get consistent behavior: casting the same ambiguous time
    // multiple times should always give the same result (earlier occurrence)
    auto singleAmbiguousTime = makeFlatVector<StringView>({"01:30:00.000"});
    auto result1 = evaluate(castExpr, makeRowVector({singleAmbiguousTime}));
    auto result2 = evaluate(castExpr, makeRowVector({singleAmbiguousTime}));

    // Both results should be identical (picking the same occurrence)
    assertEqualVectors(result1, result2);

    // Convert both results back to varchar to verify consistency
    auto varchar1 = evaluate(timeToVarcharExpr, makeRowVector({result1}));
    auto varchar2 = evaluate(timeToVarcharExpr, makeRowVector({result2}));
    assertEqualVectors(varchar1, varchar2);
  }

  {
    // Test ambiguous time behavior across different DST transitions
    // to ensure consistent "pick earlier occurrence" behavior

    // Test with a different year's fall-back transition
    setSessionStartTimeAndTimeZone(
        1699761600000, "America/Los_Angeles"); // November 5, 2023 DST end

    auto ambiguousTime2023 = makeFlatVector<StringView>({"01:30:00.000"});
    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);
    auto result2023 = evaluate(castExpr, makeRowVector({ambiguousTime2023}));

    // Convert back to verify round-trip
    auto timeToVarcharExpr = makeCastExpr(
        std::make_shared<core::FieldAccessTypedExpr>(TIME(), "c0"),
        VARCHAR(),
        false);
    auto varchar2023 = evaluate(timeToVarcharExpr, makeRowVector({result2023}));

    auto resultVector2023 =
        std::dynamic_pointer_cast<FlatVector<StringView>>(varchar2023);
    ASSERT_TRUE(resultVector2023 != nullptr);

    // Should round-trip correctly, confirming we picked a valid occurrence
    EXPECT_EQ(resultVector2023->valueAt(0), "01:30:00.000");

    // Test with 2025 fall-back transition
    setSessionStartTimeAndTimeZone(
        1762160400000, "America/Los_Angeles"); // November 2, 2025 DST end

    auto ambiguousTime2025 = makeFlatVector<StringView>({"01:30:00.000"});
    auto result2025 = evaluate(castExpr, makeRowVector({ambiguousTime2025}));
    auto varchar2025 = evaluate(timeToVarcharExpr, makeRowVector({result2025}));

    auto resultVector2025 =
        std::dynamic_pointer_cast<FlatVector<StringView>>(varchar2025);
    ASSERT_TRUE(resultVector2025 != nullptr);

    // Should round-trip correctly across different years
    EXPECT_EQ(resultVector2025->valueAt(0), "01:30:00.000");
  }

  {
    // Test that gap times don't round-trip to original values
    setSessionStartTimeAndTimeZone(
        1710064800000, "America/Los_Angeles"); // Back to March 10, 2024

    auto gapTimeVector = makeFlatVector<StringView>({
        "02:01:00.000", // Gap time example
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto tryCastExpr = makeCastExpr(inputField, TIME(), true);
    auto timeResult = evaluate(tryCastExpr, makeRowVector({gapTimeVector}));

    // Gap time should return null, confirming it doesn't round-trip
    EXPECT_TRUE(timeResult->isNullAt(0))
        << "Gap time 02:01:00 should return null during DST spring-forward";
  }

  {
    // Test that regular cast (not try_cast) throws exceptions for gap times
    setSessionStartTimeAndTimeZone(
        1710064800000, "America/Los_Angeles"); // March 10, 2024 DST transition

    auto gapTimeVector = makeFlatVector<StringView>({
        "02:01:00.000", // Gap time - should throw exception
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr =
        makeCastExpr(inputField, TIME(), false); // regular cast, not try_cast

    // Regular cast should throw exception for gap times
    VELOX_ASSERT_THROW(
        evaluate(castExpr, makeRowVector({gapTimeVector})),
        "Cannot cast VARCHAR '02:01:00.000' to TIME. Time does not exist due to DST gap");
  }

  {
    // Test multiple gap times all throw exceptions
    setSessionStartTimeAndTimeZone(
        1710064800000, "America/Los_Angeles"); // March 10, 2024 DST transition

    // Test different gap times individually since one exception will stop
    // evaluation
    std::vector<std::string> gapTimes = {
        "02:00:00.000", // Start of gap
        "02:15:00.000", // Middle of gap
        "02:30:00.000", // Middle of gap
        "02:45:00.000", // Near end of gap
        "02:59:59.999", // End of gap
    };

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);

    for (const auto& gapTime : gapTimes) {
      auto gapTimeVector = makeFlatVector<StringView>({StringView(gapTime)});

      // Each gap time should throw an exception
      VELOX_ASSERT_THROW(
          evaluate(castExpr, makeRowVector({gapTimeVector})),
          "Cannot cast VARCHAR '" + gapTime +
              "' to TIME. Time does not exist due to DST gap");
    }
  }

  {
    // Test that times right before and after gap work with regular cast
    setSessionStartTimeAndTimeZone(
        1710064800000, "America/Los_Angeles"); // March 10, 2024 DST transition

    auto validTimeVector = makeFlatVector<StringView>({
        "01:59:59.999", // Just before gap - should work
        "03:00:00.000", // Just after gap - should work
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);

    // These should not throw exceptions
    ASSERT_NO_THROW(evaluate(castExpr, makeRowVector({validTimeVector})));
  }

  {
    // Test exception throwing during fall-back transition (November)
    // Fall-back doesn't have gaps, so all times should work
    setSessionStartTimeAndTimeZone(
        1730620800000, "America/Los_Angeles"); // November 3, 2024 DST end

    auto ambiguousTimeVector = makeFlatVector<StringView>({
        "01:30:00.000", // Ambiguous time - occurs twice during fall-back
    });

    auto inputField =
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
    auto castExpr = makeCastExpr(inputField, TIME(), false);

    // Fall-back times should not throw exceptions (just ambiguous, not gaps)
    ASSERT_NO_THROW(evaluate(castExpr, makeRowVector({ambiguousTimeVector})));
  }
}

TEST_F(CastExprTest, timeToTimestampCast) {
  {
    // Test casting TIME to TIMESTAMP
    // TIME values represent milliseconds since midnight
    // When cast to TIMESTAMP, they should become milliseconds since epoch

    // Test various TIME values (milliseconds since midnight)
    // 0 = 00:00:00.000
    // 3661000 = 01:01:01.000
    // 43200000 = 12:00:00.000 (noon)
    // 86399999 = 23:59:59.999
    auto timeVector =
        makeFlatVector<int64_t>({0, 3661000, 43200000, 86399999}, TIME());

    auto result = evaluate<FlatVector<Timestamp>>(
        "cast(c0 as timestamp)", makeRowVector({timeVector}));

    auto expected = makeFlatVector<Timestamp>({
        Timestamp::fromMillis(0),
        Timestamp::fromMillis(3661000),
        Timestamp::fromMillis(43200000),
        Timestamp::fromMillis(86399999),
    });

    assertEqualVectors(expected, result);
  }

  {
    // Test casting TIME to TIMESTAMP with nulls
    auto timeVector = makeNullableFlatVector<int64_t>(
        {0, std::nullopt, 43200000, std::nullopt}, TIME());

    auto result = evaluate<FlatVector<Timestamp>>(
        "cast(c0 as timestamp)", makeRowVector({timeVector}));

    auto expected = makeNullableFlatVector<Timestamp>({
        Timestamp::fromMillis(0),
        std::nullopt,
        Timestamp::fromMillis(43200000),
        std::nullopt,
    });

    assertEqualVectors(expected, result);
  }

  {
    // Test try_cast for TIME to TIMESTAMP
    auto timeVector = makeFlatVector<int64_t>({0, 43200000}, TIME());

    auto result = evaluate<FlatVector<Timestamp>>(
        "try_cast(c0 as timestamp)", makeRowVector({timeVector}));

    auto expected = makeFlatVector<Timestamp>({
        Timestamp::fromMillis(0),
        Timestamp::fromMillis(43200000),
    });

    assertEqualVectors(expected, result);
  }

  {
    // Test constant TIME vector cast to TIMESTAMP (non-null)
    auto constantTimeVector = BaseVector::wrapInConstant(
        1000, 0, makeFlatVector<int64_t>({43200000}, TIME()));

    auto result =
        evaluate("cast(c0 as timestamp)", makeRowVector({constantTimeVector}));

    // Should return a constant vector with the same value
    auto expected = BaseVector::wrapInConstant(
        1000, 0, makeFlatVector<Timestamp>({Timestamp::fromMillis(43200000)}));

    assertEqualVectors(expected, result);
    // Verify the result is actually constant-encoded - optimization
    ASSERT_TRUE(result->isConstantEncoding());
  }

  {
    // Test constant TIME vector cast to TIMESTAMP (null)
    auto nullTimeVector = BaseVector::createNullConstant(TIME(), 500, pool());

    auto result =
        evaluate("cast(c0 as timestamp)", makeRowVector({nullTimeVector}));

    // Should return a null constant vector
    auto expected = BaseVector::createNullConstant(TIMESTAMP(), 500, pool());

    assertEqualVectors(expected, result);
  }

  {
    // Test TIME to TIMESTAMP cast with various edge cases
    auto timeVector = makeFlatVector<int64_t>(
        {
            1, // 1 millisecond after midnight
            1000, // 1 second after midnight
            60000, // 1 minute after midnight
            3600000, // 1 hour after midnight
            86399000, // 1 second before midnight
            86399990, // 10 milliseconds before midnight
        },
        TIME());

    auto result = evaluate<FlatVector<Timestamp>>(
        "cast(c0 as timestamp)", makeRowVector({timeVector}));

    auto expected = makeFlatVector<Timestamp>({
        Timestamp::fromMillis(1),
        Timestamp::fromMillis(1000),
        Timestamp::fromMillis(60000),
        Timestamp::fromMillis(3600000),
        Timestamp::fromMillis(86399000),
        Timestamp::fromMillis(86399990),
    });

    assertEqualVectors(expected, result);
  }
}

TEST_F(CastExprTest, timestampToTimeCast) {
  // Test casting TIMESTAMP to TIME
  // TIME values represent milliseconds since midnight (time-of-day)
  // TIMESTAMP to TIME extracts the time-of-day component
  // This matches Presto's behavior (see TestTimestampBase.java:185-188)

  std::vector<std::optional<Timestamp>> inputTimestamps = {
      Timestamp::fromMillis(0), // 00:00:00.000
      Timestamp::fromMillis(3661000), // 01:01:01.000
      Timestamp::fromMillis(43200000), // 12:00:00.000
      Timestamp::fromMillis(86399999), // 23:59:59.999
      Timestamp::fromMillis(86400000), // Next day 00:00:00.000
      Timestamp::fromMillis(86400000 + 3661000), // Next day 01:01:01.000
      Timestamp::fromMillis(2 * 86400000 + 43200000), // Two days later
                                                      // 12:00:00.000
      std::nullopt};

  std::vector<std::optional<int64_t>> expectedTime = {
      0, // 00:00:00.000
      3661000, // 01:01:01.000
      43200000, // 12:00:00.000
      86399999, // 23:59:59.999
      0, // 00:00:00.000 (wraps to midnight)
      3661000, // 01:01:01.000
      43200000, // 12:00:00.000
      std::nullopt};

  testCast(TIMESTAMP(), TIME(), inputTimestamps, expectedTime);

  // Test with negative timestamps (before epoch)
  // Negative timestamps should correctly wrap around to positive time-of-day
  std::vector<std::optional<Timestamp>> negativeTimestamps = {
      Timestamp::fromMillis(-1), // 1ms before epoch -> 23:59:59.999
      Timestamp::fromMillis(-3600000), // 1 hour before epoch -> 23:00:00.000
      Timestamp::fromMillis(-86400000), // Exactly 1 day before epoch ->
                                        // 00:00:00.000
      Timestamp::fromMillis(-86400000 - 3661000), // 1 day + 1:01:01 before
                                                  // epoch -> 22:58:59.000
  };

  std::vector<std::optional<int64_t>> expectedNegativeTime = {
      86399999, // 23:59:59.999
      82800000, // 23:00:00.000 (86400000 - 3600000)
      0, // 00:00:00.000
      82739000, // 22:58:59.000
  };

  testCast(TIMESTAMP(), TIME(), negativeTimestamps, expectedNegativeTime);

  // Test specific timestamps that span multiple days
  std::vector<std::optional<Timestamp>> realTimestamps = {
      parseTimestamp("2023-05-15 14:30:45.123"),
      parseTimestamp("1990-01-01 08:15:30.500"),
      parseTimestamp("2050-12-31 23:59:59.999"),
  };

  std::vector<std::optional<int64_t>> expectedRealTime = {
      14 * 3600000 + 30 * 60000 + 45 * 1000 + 123, // 14:30:45.123
      8 * 3600000 + 15 * 60000 + 30 * 1000 + 500, // 08:15:30.500
      23 * 3600000 + 59 * 60000 + 59 * 1000 + 999, // 23:59:59.999
  };

  testCast(TIMESTAMP(), TIME(), realTimestamps, expectedRealTime);
}

TEST_F(CastExprTest, numericUpcast) {
  auto testNumericUpcast =
      [&](std::function<bool(vector_size_t /*row*/)> isNullAt = nullptr) {
        auto vectorSize = 1'000;
        // Cast from TINYINT to SMALLINT.
        const auto tinyintVector = makeFlatVector<int8_t>(
            vectorSize,
            [](auto i) { return i % std::numeric_limits<int8_t>::max(); },
            isNullAt);
        testCast(
            tinyintVector,
            makeFlatVector<int16_t>(
                vectorSize,
                [](auto i) { return i % std::numeric_limits<int8_t>::max(); },
                isNullAt));

        // Cast from TINYINT to INTEGER.
        testCast(
            tinyintVector,
            makeFlatVector<int32_t>(
                vectorSize,
                [](auto i) { return i % std::numeric_limits<int8_t>::max(); },
                isNullAt));

        // Cast from TINYINT to BIGINT.
        testCast(
            tinyintVector,
            makeFlatVector<int64_t>(
                vectorSize,
                [](auto i) { return i % std::numeric_limits<int8_t>::max(); },
                isNullAt));

        // Cast from TINYINT to REAL.
        testCast(
            tinyintVector,
            makeFlatVector<float>(
                vectorSize,
                [](auto i) {
                  return static_cast<float>(
                      i % std::numeric_limits<int8_t>::max());
                },
                isNullAt));

        // Cast from TINYINT to DOUBLE.
        testCast(
            tinyintVector,
            makeFlatVector<double>(
                vectorSize,
                [](auto i) {
                  return static_cast<double>(
                      i % std::numeric_limits<int8_t>::max());
                },
                isNullAt));

        // Cast from SMALLINT to INTEGER.
        const auto smallintVector = makeFlatVector<int16_t>(
            vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt);
        testCast(
            smallintVector,
            makeFlatVector<int32_t>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt));

        // Cast from SMALLINT to BIGINT.
        testCast(
            smallintVector,
            makeFlatVector<int64_t>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt));

        // Cast from SMALLINT to REAL.
        testCast(
            smallintVector,
            makeFlatVector<float>(
                vectorSize,
                [](auto i) { return static_cast<float>(1 + 2 * i); },
                isNullAt));

        // Cast from SMALLINT to DOUBLE.
        testCast(
            smallintVector,
            makeFlatVector<double>(
                vectorSize,
                [](auto i) { return static_cast<double>(1 + 2 * i); },
                isNullAt));

        // Cast from INTEGER to BIGINT.
        const auto integerVector = makeFlatVector<int32_t>(
            vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt);
        testCast(
            integerVector,
            makeFlatVector<int64_t>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt));

        // Cast from INTEGER to REAL.
        testCast(
            integerVector,
            makeFlatVector<float>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt));

        // Cast from INTEGER to DOUBLE.
        testCast(
            integerVector,
            makeFlatVector<double>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt));

        // Cast from BIGINT to REAL.
        testCast(
            makeFlatVector<int64_t>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt),
            makeFlatVector<float>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt));

        // Cast from BIGINT to DOUBLE.
        testCast(
            makeFlatVector<int64_t>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt),
            makeFlatVector<double>(
                vectorSize, [](auto i) { return 1 + 2 * i; }, isNullAt));

        // Cast from REAL to DOUBLE.
        testCast(
            makeFlatVector<float>(
                vectorSize, [](auto i) { return 1.5f + 2 * i; }, isNullAt),
            makeFlatVector<double>(
                vectorSize, [](auto i) { return 1.5 + 2 * i; }, isNullAt));
      };

  testNumericUpcast();
  testNumericUpcast([](vector_size_t row) { return row % 7 == 0; });
}

} // namespace
} // namespace facebook::velox::test
