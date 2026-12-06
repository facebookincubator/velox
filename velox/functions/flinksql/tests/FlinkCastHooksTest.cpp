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
#include <limits>

#include "velox/expression/CastExpr.h"
#include "velox/expression/RegisterSpecialForm.h"
#include "velox/expression/SpecialFormRegistry.h"
#include "velox/functions/flinksql/FlinkCastCallToSpecialForm.h"
#include "velox/functions/prestosql/tests/CastBaseTest.h"
#include "velox/parse/TypeResolver.h"

namespace facebook::velox::functions::flinksql::test {
namespace {

class FlinkCastHooksTest : public functions::test::CastBaseTest {
 protected:
  static void SetUpTestCase() {
    parse::registerTypeResolver();
    exec::registerFunctionCallToSpecialForms();
    exec::registerFunctionCallToSpecialForm(
        expression::kCast, std::make_unique<FlinkCastCallToSpecialForm>());
    exec::registerFunctionCallToSpecialForm(
        expression::kTryCast,
        std::make_unique<FlinkTryCastCallToSpecialForm>());
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Verifies both CAST and TRY_CAST: none of these conversions fails in Flink,
  // so TRY_CAST returns the same values as CAST.
  template <typename TFrom, typename TTo>
  void testCast(
      const TypePtr& fromType,
      const TypePtr& toType,
      const std::vector<TFrom>& input,
      const std::vector<TTo>& expected) {
    for (const bool isTryCast : {false, true}) {
      evaluateAndVerify(
          fromType,
          toType,
          makeRowVector({makeFlatVector<TFrom>(input, fromType)}),
          makeFlatVector<TTo>(expected, toType),
          isTryCast);
    }
  }
};

constexpr int32_t kIntMax = std::numeric_limits<int32_t>::max();
constexpr int32_t kIntMin = std::numeric_limits<int32_t>::min();
constexpr int64_t kBigintMax = std::numeric_limits<int64_t>::max();
constexpr int64_t kBigintMin = std::numeric_limits<int64_t>::min();

// Expected values were measured on Apache Flink 2.3.0 in batch mode.
TEST_F(FlinkCastHooksTest, decimalToInteger) {
  // The fraction is cut toward zero: 2.5, -2.5, 0.9, -0.5, 300.5.
  const auto decimalType = DECIMAL(10, 1);
  const std::vector<int64_t> decimals{25, -25, 9, -5, 3'005};
  testCast<int64_t, int32_t>(
      decimalType, INTEGER(), decimals, {2, -2, 0, 0, 300});
  testCast<int64_t, int64_t>(
      decimalType, BIGINT(), decimals, {2, -2, 0, 0, 300});

  // An overflow wraps instead of failing: 300.5 is 44 as TINYINT.
  testCast<int64_t, int8_t>(
      decimalType, TINYINT(), decimals, {2, -2, 0, 0, 44});

  // A long decimal wraps as well: 12345678901.5 is -539222987 as INTEGER.
  testCast<int128_t, int32_t>(
      DECIMAL(20, 1),
      INTEGER(),
      {123'456'789'015, -3'005},
      {-539'222'987, -300});
}

TEST_F(FlinkCastHooksTest, doubleToInteger) {
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> values{
      2.5, -2.5, 0.9, -0.5, nan, 1e30, -1e30, 300.5};

  // The fraction is cut toward zero, NaN is 0 and out-of-range values saturate.
  testCast<double, int32_t>(
      DOUBLE(), INTEGER(), values, {2, -2, 0, 0, 0, kIntMax, kIntMin, 300});
  testCast<double, int64_t>(
      DOUBLE(),
      BIGINT(),
      values,
      {2, -2, 0, 0, 0, kBigintMax, kBigintMin, 300});

  // TINYINT and SMALLINT wrap through INTEGER.
  testCast<double, int8_t>(
      DOUBLE(), TINYINT(), values, {2, -2, 0, 0, 0, -1, 0, 44});
  testCast<double, int16_t>(
      DOUBLE(), SMALLINT(), {40'000.5, 1e30, -1e30}, {-25'536, -1, 0});
}

TEST_F(FlinkCastHooksTest, realToInteger) {
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  const auto infinity = std::numeric_limits<float>::infinity();
  const std::vector<float> values{
      2.5f, -2.5f, 0.9f, nan, 3.4e38f, infinity, 300.5f};

  testCast<float, int32_t>(
      REAL(), INTEGER(), values, {2, -2, 0, 0, kIntMax, kIntMax, 300});
  testCast<float, int64_t>(
      REAL(), BIGINT(), values, {2, -2, 0, 0, kBigintMax, kBigintMax, 300});
  testCast<float, int8_t>(REAL(), TINYINT(), values, {2, -2, 0, 0, -1, -1, 44});

  // A float that is exactly 2^31 does not saturate when cast to BIGINT.
  testCast<float, int64_t>(
      REAL(), BIGINT(), {2'147'483'648.0f}, {2'147'483'648});
}

TEST_F(FlinkCastHooksTest, stringToInteger) {
  // The string is read as a decimal number and its fraction is cut toward
  // zero. Flink trims only the space character.
  testCast<StringView, int32_t>(
      VARCHAR(),
      INTEGER(),
      {"0.5"_sv,
       "-0.5"_sv,
       "2.5"_sv,
       "-2.5"_sv,
       ".5"_sv,
       "5."_sv,
       "."_sv,
       "-."_sv,
       "+5"_sv,
       "007"_sv,
       " 12 "_sv,
       "12 "_sv,
       " 12"_sv},
      {0, 0, 2, -2, 0, 5, 0, 0, 5, 7, 12, 12, 12});

  // The integer part must fit: -128 does, 300.5 does not.
  testCast<StringView, int8_t>(
      VARCHAR(), TINYINT(), {"-128"_sv, "127.9"_sv}, {-128, 127});
  testCast<StringView, int64_t>(
      VARCHAR(),
      BIGINT(),
      {"12345678901.5"_sv, "5.0000000000000000000"_sv},
      {12'345'678'901, 5});

  // An invalid string or an out-of-range value is an error, which TRY_CAST
  // turns into null.
  const auto invalid = makeFlatVector<StringView>(
      {"1e3"_sv,
       "0x10"_sv,
       "1_000"_sv,
       "1,5"_sv,
       "abc"_sv,
       "NaN"_sv,
       "Infinity"_sv,
       "1.2.3"_sv,
       "5.e"_sv,
       "+-5"_sv,
       "- 5"_sv,
       "+"_sv,
       "-"_sv,
       ""_sv,
       "\t12"_sv,
       "12\n"_sv,
       "\xC2\xA0"
       "12"_sv,
       "2147483648"_sv,
       "-2147483649"_sv});
  evaluateAndVerify(
      VARCHAR(),
      INTEGER(),
      makeRowVector({invalid}),
      makeNullConstant(TypeKind::INTEGER, invalid->size()),
      true);
  evaluateAndVerify(
      VARCHAR(),
      TINYINT(),
      makeRowVector(
          {makeFlatVector<StringView>({"300"_sv, "-129"_sv, "300.5"_sv})}),
      makeNullConstant(TypeKind::TINYINT, 3),
      true);
  VELOX_ASSERT_THROW(
      evaluateCast(
          VARCHAR(),
          INTEGER(),
          makeRowVector({makeFlatVector<StringView>({"1e3"_sv})}),
          false),
      "");
}

} // namespace
} // namespace facebook::velox::functions::flinksql::test
