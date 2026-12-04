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
#include "velox/connectors/paimon/PaimonFieldAggregator.h"

#include <folly/String.h>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numeric>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::connector::paimon {
namespace {

class PaimonFieldAggregatorTest : public testing::Test,
                                  public test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // One call on an aggregator, with the input row it reads.
  struct Step {
    enum class Kind { kAdd, kAddReversed, kRetract, kSet };

    Kind kind;
    vector_size_t row;
  };

  static Step add(vector_size_t row) {
    return {Step::Kind::kAdd, row};
  }

  static Step addReversed(vector_size_t row) {
    return {Step::Kind::kAddReversed, row};
  }

  static Step retract(vector_size_t row) {
    return {Step::Kind::kRetract, row};
  }

  static Step set(vector_size_t row) {
    return {Step::Kind::kSet, row};
  }

  // Returns the aggregation of 'function', with the defaults of the options
  // of other functions.
  static PaimonTableHandle::MergeOptions::FieldAggregation makeAggregation(
      const std::string& function) {
    PaimonTableHandle::MergeOptions::FieldAggregation aggregation;
    aggregation.function = function;
    return aggregation;
  }

  // Applies 'steps' to the rows of 'input' after a reset, and returns the
  // accumulator as a vector of one row.
  VectorPtr aggregate(
      const PaimonTableHandle::MergeOptions::FieldAggregation& aggregation,
      const VectorPtr& input,
      const std::vector<Step>& steps) {
    const auto aggregator =
        PaimonFieldAggregator::create(aggregation, "c", input->type());
    aggregator->reset();
    for (const auto& step : steps) {
      switch (step.kind) {
        case Step::Kind::kAdd:
          aggregator->add(*input, step.row);
          break;
        case Step::Kind::kAddReversed:
          aggregator->addReversed(*input, step.row);
          break;
        case Step::Kind::kRetract:
          aggregator->retract(*input, step.row);
          break;
        case Step::Kind::kSet:
          aggregator->set(*input, step.row);
          break;
      }
    }
    auto result = BaseVector::create(input->type(), 1, pool());
    aggregator->write(0, *result);
    return result;
  }

  // Applies 'steps' as above with 'function', which keeps the defaults of the
  // other options.
  VectorPtr aggregate(
      const std::string& function,
      const VectorPtr& input,
      const std::vector<Step>& steps,
      bool ignoreRetract = false) {
    auto aggregation = makeAggregation(function);
    aggregation.ignoreRetract = ignoreRetract;
    return aggregate(aggregation, input, steps);
  }

  // Checks that 'map', a map vector of one row that aggregate() returns, has
  // the keys 'keys' and the values 'values' in their order, which map
  // equality ignores.
  static void assertMapEntries(
      const VectorPtr& keys,
      const VectorPtr& values,
      const VectorPtr& map) {
    ASSERT_FALSE(map->isNullAt(0));
    const auto* mapVector = map->asChecked<MapVector>();
    test::assertEqualVectors(keys, mapVector->mapKeys());
    test::assertEqualVectors(values, mapVector->mapValues());
  }

  // Checks that applying 'steps' to the rows of 'input' with 'function'
  // returns 'expected'.
  template <typename T>
  void assertAggregate(
      const std::string& function,
      const VectorPtr& input,
      const std::vector<Step>& steps,
      std::optional<T> expected) {
    test::assertEqualVectors(
        makeNullableFlatVector<T>({expected}, input->type()),
        aggregate(function, input, steps));
  }
};

// Functions that pick an input value, from Paimon Java's FieldPrimaryKeyAgg,
// FieldLastValueAgg, FieldLastNonNullValueAgg, FieldFirstValueAgg,
// FieldFirstNonNullValueAgg, FieldMinAgg and FieldMaxAgg.
TEST_F(PaimonFieldAggregatorTest, pickFunctions) {
  const auto input =
      makeNullableFlatVector<int64_t>({10, std::nullopt, 30, 20});
  struct TestParam {
    std::string testName;
    std::string function;
    std::vector<Step> steps;
    std::optional<int64_t> expected;

    std::string debugString() const {
      return fmt::format("{}, function {}", testName, function);
    }
  };
  const std::vector<TestParam> testSettings{
      {"takes the last value", "primary-key", {add(0), add(2), add(1)}, {}},
      {"retract takes the value", "primary-key", {add(0), retract(2)}, 30},
      {"takes the last value", "last_value", {add(0), add(1)}, {}},
      {"retract clears", "last_value", {add(0), add(2), retract(3)}, {}},
      {"skips nulls", "last_non_null_value", {add(0), add(1)}, 10},
      {"retracting a null keeps the value",
       "last_non_null_value",
       {add(0), retract(1)},
       10},
      {"retracting a value clears",
       "last_non_null_value",
       {add(0), retract(2)},
       {}},
      {"takes the first value", "first_value", {add(1), add(0)}, {}},
      {"takes the first non-null value",
       "first_non_null_value",
       {add(1), add(0), add(2)},
       10},
      {"legacy name", "first_not_null_value", {add(1), add(2), add(0)}, 30},
      {"takes the smallest value", "min", {add(2), add(1), add(0), add(3)}, 10},
      {"takes the largest value", "max", {add(1), add(0), add(2), add(3)}, 30},
      // A DELETE row replaces the accumulator but not the state of the
      // function.
      {"set keeps the state", "first_value", {add(0), set(2), add(3)}, 30},
      {"set before any value",
       "first_non_null_value",
       {set(2), add(0), add(3)},
       10},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    assertAggregate<int64_t>(
        testData.function, input, testData.steps, testData.expected);
  }
}

// Paimon Java's FieldAggregator.aggReversed merges a value older than the
// accumulator, from a sequence group of a partial-update table, as agg does
// with the two swapped: functions of the last value keep the accumulator, and
// functions of the first value take the older value.
TEST_F(PaimonFieldAggregatorTest, addReversed) {
  const auto input =
      makeNullableFlatVector<int64_t>({10, std::nullopt, 30, 20});
  struct TestParam {
    std::string testName;
    std::string function;
    std::vector<Step> steps;
    std::optional<int64_t> expected;

    std::string debugString() const {
      return fmt::format("{}, function {}", testName, function);
    }
  };
  const std::vector<TestParam> testSettings{
      {"keeps the value", "primary-key", {add(0), addReversed(2)}, 10},
      {"keeps the value", "last_value", {add(0), addReversed(2)}, 10},
      {"keeps a null", "last_value", {add(1), addReversed(2)}, {}},
      {"keeps a value", "last_non_null_value", {add(0), addReversed(2)}, 10},
      {"replaces a null", "last_non_null_value", {add(1), addReversed(2)}, 30},
      {"takes the older value", "first_value", {add(0), addReversed(2)}, 30},
      {"takes an older null", "first_value", {add(0), addReversed(1)}, {}},
      // The function takes its value on the first call, which keeps the
      // accumulator a DELETE row set.
      {"keeps the value of a DELETE row",
       "first_value",
       {set(0), addReversed(2), add(3)},
       10},
      {"takes the older value",
       "first_non_null_value",
       {add(0), addReversed(2)},
       30},
      {"takes an older null",
       "first_non_null_value",
       {add(0), addReversed(1)},
       {}},
      {"keeps the value of a DELETE row",
       "first_non_null_value",
       {set(0), addReversed(2), add(3)},
       10},
      // Merging an older value into a null accumulator does not take the
      // first value, so the next value replaces it.
      {"older value into a null",
       "first_non_null_value",
       {addReversed(2), add(3)},
       20},
      {"takes a smaller older value", "min", {add(2), addReversed(0)}, 10},
      {"keeps a smaller value", "min", {add(0), addReversed(3)}, 10},
      {"skips an older null", "min", {add(0), addReversed(1)}, 10},
      {"replaces a null", "min", {addReversed(3)}, 20},
      {"takes a larger older value", "max", {add(0), addReversed(2)}, 30},
      {"keeps a larger value", "max", {add(2), addReversed(3)}, 30},
      {"adds", "sum", {add(0), addReversed(2)}, 40},
      {"skips an older null", "sum", {add(0), addReversed(1)}, 10},
      {"multiplies", "product", {add(0), addReversed(3)}, 200},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    assertAggregate<int64_t>(
        testData.function, input, testData.steps, testData.expected);
  }
  const auto booleans = makeFlatVector<bool>({true, false});
  assertAggregate<bool>("bool_and", booleans, {add(0), addReversed(1)}, false);
  assertAggregate<bool>("bool_or", booleans, {add(1), addReversed(0)}, true);
  // FieldIgnoreRetractAgg merges as the function it wraps.
  test::assertEqualVectors(
      makeFlatVector<int64_t>({30}),
      aggregate(
          "first_value",
          input,
          {add(0), addReversed(2)},
          /*ignoreRetract=*/true));
}

// Paimon Java's FieldSumAgg wraps integers around on overflow, as Java
// arithmetic does, and negates the first retracted value.
TEST_F(PaimonFieldAggregatorTest, sumIntegers) {
  {
    const auto input = makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 5});
    assertAggregate<int64_t>("sum", input, {add(0), add(1), add(2)}, 3);
    assertAggregate<int64_t>("sum", input, {add(0), add(1), retract(1)}, 1);
    assertAggregate<int64_t>("sum", input, {retract(3)}, -5);
    assertAggregate<int64_t>("sum", input, {add(0), retract(2)}, 1);
    assertAggregate<int64_t>("sum", input, {retract(2)}, std::nullopt);
    assertAggregate<int64_t>("sum", input, {add(2)}, std::nullopt);
  }
  {
    const auto input = makeFlatVector<int64_t>(
        {std::numeric_limits<int64_t>::max(),
         1,
         std::numeric_limits<int64_t>::min()});
    assertAggregate<int64_t>(
        "sum", input, {add(0), add(1)}, std::numeric_limits<int64_t>::min());
    assertAggregate<int64_t>(
        "sum", input, {retract(2)}, std::numeric_limits<int64_t>::min());
    assertAggregate<int64_t>(
        "sum",
        input,
        {add(2), retract(1)},
        std::numeric_limits<int64_t>::max());
  }
  {
    const auto input =
        makeFlatVector<int32_t>({std::numeric_limits<int32_t>::max(), 1});
    assertAggregate<int32_t>(
        "sum", input, {add(0), add(1)}, std::numeric_limits<int32_t>::min());
  }
  {
    const auto input = makeFlatVector<int16_t>({32'767, 1});
    assertAggregate<int16_t>("sum", input, {add(0), add(1)}, -32'768);
  }
  {
    const auto input = makeFlatVector<int8_t>({127, 1, -128});
    assertAggregate<int8_t>("sum", input, {add(0), add(1)}, -128);
    assertAggregate<int8_t>("sum", input, {retract(2)}, -128);
  }
  {
    const auto input = makeFlatVector<double>({1.5, 2.25});
    assertAggregate<double>("sum", input, {add(0), add(1)}, 3.75);
    assertAggregate<double>("sum", input, {retract(0)}, -1.5);
  }
  {
    const auto input = makeFlatVector<float>({1.5, 2.25});
    assertAggregate<float>("sum", input, {add(0), retract(1)}, -0.75);
  }
}

// Paimon Java sums decimals of precision up to 18 as longs and checks only for
// long overflow, which returns null. Wider decimals return null when the sum
// exceeds the precision.
TEST_F(PaimonFieldAggregatorTest, sumDecimals) {
  {
    const auto input = makeFlatVector<int64_t>({99'999, 1}, DECIMAL(5, 2));
    assertAggregate<int64_t>("sum", input, {add(0), add(1)}, 100'000);
    assertAggregate<int64_t>("sum", input, {retract(0)}, -99'999);
  }
  {
    // Adding or retracting a null keeps the sum.
    const auto input =
        makeNullableFlatVector<int64_t>({5, std::nullopt}, DECIMAL(5, 2));
    assertAggregate<int64_t>("sum", input, {add(0), add(1)}, 5);
    assertAggregate<int64_t>("sum", input, {add(0), retract(1)}, 5);
  }
  {
    // Java's Decimal.fromBigDecimal returns null for the negation of a decimal
    // that exceeds its precision, which only malformed data has.
    const auto input = makeFlatVector<int64_t>({100'000}, DECIMAL(5, 2));
    assertAggregate<int64_t>("sum", input, {retract(0)}, std::nullopt);
  }
  {
    constexpr int64_t kLarge{900'000'000'000'000'000};
    const auto input = makeFlatVector<int64_t>({kLarge, -1}, DECIMAL(18, 0));
    std::vector<Step> steps(10, add(0));
    assertAggregate<int64_t>("sum", input, steps, 10 * kLarge);
    // The 11th value overflows a long, and the next value starts over.
    steps.push_back(add(0));
    assertAggregate<int64_t>("sum", input, steps, std::nullopt);
    steps.push_back(add(1));
    assertAggregate<int64_t>("sum", input, steps, -1);
  }
  {
    const int128_t largest = DecimalUtil::kPowersOfTen[20] - 1;
    const auto input =
        makeFlatVector<int128_t>({largest, 1, -largest}, DECIMAL(20, 0));
    assertAggregate<int128_t>("sum", input, {add(0), add(1)}, std::nullopt);
    assertAggregate<int128_t>("sum", input, {add(2), retract(1)}, std::nullopt);
    assertAggregate<int128_t>("sum", input, {add(0), retract(1)}, largest - 1);
    assertAggregate<int128_t>("sum", input, {retract(2)}, largest);
  }
  {
    // The difference of the extremes of precision 38 overflows an int128.
    const int128_t largest = DecimalUtil::kPowersOfTen[38] - 1;
    const auto input =
        makeFlatVector<int128_t>({-largest, largest}, DECIMAL(38, 0));
    assertAggregate<int128_t>("sum", input, {add(0), retract(1)}, std::nullopt);
  }
}

// Paimon Java's FieldProductAgg multiplies and retracts by dividing, with Java
// arithmetic for integers. Decimals round half up to the scale, and return
// null when the result exceeds the precision.
TEST_F(PaimonFieldAggregatorTest, product) {
  {
    const auto input = makeNullableFlatVector<int64_t>({3, 4, std::nullopt, 0});
    assertAggregate<int64_t>("product", input, {add(0), add(1)}, 12);
    assertAggregate<int64_t>("product", input, {add(0), add(1), retract(1)}, 3);
    assertAggregate<int64_t>("product", input, {add(0), add(2)}, 3);
    assertAggregate<int64_t>("product", input, {add(0), retract(2)}, 3);
    // Retracting from a null product keeps it null.
    assertAggregate<int64_t>("product", input, {retract(0)}, std::nullopt);
    VELOX_ASSERT_USER_THROW(
        aggregate("product", input, {add(0), retract(3)}),
        "Paimon aggregate function product cannot retract a zero: c");
  }
  {
    const auto input = makeFlatVector<int32_t>(
        {65'536, std::numeric_limits<int32_t>::min(), -1});
    assertAggregate<int32_t>("product", input, {add(0), add(0)}, 0);
    assertAggregate<int32_t>(
        "product",
        input,
        {add(1), retract(2)},
        std::numeric_limits<int32_t>::min());
  }
  {
    const auto input = makeFlatVector<int8_t>({16, -128, -1});
    assertAggregate<int8_t>("product", input, {add(0), add(0)}, 0);
    assertAggregate<int8_t>("product", input, {add(1), retract(2)}, -128);
  }
  {
    // 300 * 300 = 90'000 wraps around to 24'464.
    const auto input = makeFlatVector<int16_t>({300, -32'768, -1});
    assertAggregate<int16_t>("product", input, {add(0), add(0)}, 24'464);
    assertAggregate<int16_t>("product", input, {add(1), retract(2)}, -32'768);
  }
  {
    const auto input = makeFlatVector<double>({1.5, 0.0});
    assertAggregate<double>("product", input, {add(0), add(0)}, 2.25);
    assertAggregate<double>(
        "product",
        input,
        {add(0), retract(1)},
        std::numeric_limits<double>::infinity());
  }
  {
    const auto input = makeFlatVector<float>({1.5f, 0.0f});
    assertAggregate<float>("product", input, {add(0), add(0)}, 2.25f);
    assertAggregate<float>(
        "product",
        input,
        {add(0), retract(1)},
        std::numeric_limits<float>::infinity());
  }
  {
    // 1.50 * 2.25 = 3.375 rounds to 3.38, 0.01 / 0.08 = 0.125 to 0.13.
    const auto input =
        makeFlatVector<int64_t>({150, 225, 1, 8, 300, 0}, DECIMAL(10, 2));
    assertAggregate<int64_t>("product", input, {add(0), add(1)}, 338);
    assertAggregate<int64_t>("product", input, {add(2), retract(3)}, 13);
    assertAggregate<int64_t>("product", input, {add(4), retract(0)}, 200);
    VELOX_ASSERT_USER_THROW(
        aggregate("product", input, {add(2), retract(4)}),
        "Paimon aggregate function product cannot retract a decimal whose "
        "quotient does not terminate: c");
    VELOX_ASSERT_USER_THROW(
        aggregate("product", input, {add(2), retract(5)}),
        "Paimon aggregate function product cannot retract a zero: c");
    // Adding or retracting a null, or retracting from a null product, keeps
    // the product.
    const auto withNull =
        makeNullableFlatVector<int64_t>({150, std::nullopt}, DECIMAL(10, 2));
    assertAggregate<int64_t>("product", withNull, {add(0), add(1)}, 150);
    assertAggregate<int64_t>("product", withNull, {add(0), retract(1)}, 150);
    assertAggregate<int64_t>("product", withNull, {retract(0)}, std::nullopt);
    // -1.50 * 2.25 = -3.375 rounds half away from zero to -3.38.
    assertAggregate<int64_t>(
        "product",
        makeFlatVector<int64_t>({-150, 225}, DECIMAL(10, 2)),
        {add(0), add(1)},
        -338);
  }
  {
    const auto input = makeFlatVector<int64_t>({99, 9}, DECIMAL(3, 0));
    assertAggregate<int64_t>("product", input, {add(1), add(0)}, 891);
    assertAggregate<int64_t>("product", input, {add(0), add(0)}, std::nullopt);
  }
  {
    const int128_t large = DecimalUtil::kPowersOfTen[30];
    const auto input =
        makeFlatVector<int128_t>({large, large, 25}, DECIMAL(38, 10));
    assertAggregate<int128_t>("product", input, {add(0), add(1)}, std::nullopt);
    // 10^20 * 0.0000000025 = 250'000'000'000.
    assertAggregate<int128_t>(
        "product", input, {add(0), add(2)}, DecimalUtil::kPowersOfTen[20] * 25);
  }
}

TEST_F(PaimonFieldAggregatorTest, booleans) {
  const auto input =
      makeNullableFlatVector<bool>({true, std::nullopt, false, true});
  assertAggregate<bool>("bool_and", input, {add(0), add(1), add(2)}, false);
  assertAggregate<bool>("bool_and", input, {add(1), add(0), add(3)}, true);
  assertAggregate<bool>("bool_or", input, {add(2), add(1), add(0)}, true);
  assertAggregate<bool>("bool_or", input, {add(1), add(2)}, false);
  assertAggregate<bool>("bool_or", input, {add(1)}, std::nullopt);
  assertAggregate<bool>("bool_and", input, {add(2), add(0)}, false);
  assertAggregate<bool>("bool_or", input, {add(0), add(2)}, true);
  assertAggregate<bool>("bool_or", input, {add(2), add(2)}, false);
}

// Paimon Java compares values as Java's compare methods do: -0.0 is less than
// 0.0, NaN is larger than any other value, and strings compare by their bytes.
TEST_F(PaimonFieldAggregatorTest, minMaxOrder) {
  constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr auto kInfinity = std::numeric_limits<double>::infinity();
  const auto doubles = makeFlatVector<double>({0.0, -0.0, kNaN, kInfinity});
  {
    const auto result = aggregate("min", doubles, {add(0), add(1)});
    EXPECT_TRUE(std::signbit(result->as<SimpleVector<double>>()->valueAt(0)));
  }
  {
    const auto result = aggregate("max", doubles, {add(1), add(0)});
    EXPECT_FALSE(std::signbit(result->as<SimpleVector<double>>()->valueAt(0)));
  }
  {
    const auto result = aggregate("max", doubles, {add(3), add(2)});
    EXPECT_TRUE(std::isnan(result->as<SimpleVector<double>>()->valueAt(0)));
  }
  assertAggregate<double>("min", doubles, {add(2), add(3)}, kInfinity);
  {
    const auto floats = makeFlatVector<float>(
        {0.0f, -0.0f, std::numeric_limits<float>::quiet_NaN()});
    const auto min = aggregate("min", floats, {add(0), add(1)});
    EXPECT_TRUE(std::signbit(min->as<SimpleVector<float>>()->valueAt(0)));
    const auto max = aggregate("max", floats, {add(2), add(0)});
    EXPECT_TRUE(std::isnan(max->as<SimpleVector<float>>()->valueAt(0)));
  }
  assertAggregate<int8_t>(
      "max", makeFlatVector<int8_t>({-1, 5}), {add(0), add(1)}, 5);
  assertAggregate<int16_t>(
      "min", makeFlatVector<int16_t>({300, -2}), {add(0), add(1)}, -2);
  assertAggregate<int32_t>(
      "max", makeFlatVector<int32_t>({7, -70'000}), {add(0), add(1)}, 7);

  const auto strings = makeFlatVector<std::string>({"b", "\xc3\xa9", "a", ""});
  assertAggregate<StringView>(
      "min", strings, {add(0), add(1), add(2)}, StringView("a"));
  assertAggregate<StringView>(
      "max", strings, {add(0), add(1), add(2)}, StringView("\xc3\xa9"));
  assertAggregate<StringView>("min", strings, {add(0), add(3)}, StringView(""));
  assertAggregate<StringView>(
      "max",
      makeFlatVector<std::string>({"\xff", "\x01"}, VARBINARY()),
      {add(0), add(1)},
      StringView("\xff"));

  const auto decimals = makeFlatVector<int128_t>(
      {-DecimalUtil::kPowersOfTen[30], 5}, DECIMAL(38, 2));
  assertAggregate<int128_t>(
      "min", decimals, {add(1), add(0)}, -DecimalUtil::kPowersOfTen[30]);

  const auto timestamps =
      makeFlatVector<Timestamp>({Timestamp(10, 5), Timestamp(10, 7)});
  assertAggregate<Timestamp>(
      "max", timestamps, {add(0), add(1)}, Timestamp(10, 7));
}

// 'fields.<column>.ignore-retract' makes a function keep its accumulator on a
// DELETE or UPDATE_BEFORE row, as Paimon Java's FieldIgnoreRetractAgg does.
TEST_F(PaimonFieldAggregatorTest, ignoreRetract) {
  const auto input = makeFlatVector<int64_t>({1, 5});
  test::assertEqualVectors(
      makeFlatVector<int64_t>({1}),
      aggregate("sum", input, {add(0), retract(1)}, /*ignoreRetract=*/true));
  test::assertEqualVectors(
      makeFlatVector<int64_t>({1}),
      aggregate(
          "first_value", input, {add(0), retract(1)}, /*ignoreRetract=*/true));
  for (const auto* function :
       {"first_value", "first_non_null_value", "min", "max"}) {
    SCOPED_TRACE(function);
    VELOX_ASSERT_USER_THROW(
        aggregate(function, input, {add(0), retract(1)}),
        fmt::format(
            "Paimon aggregate function {} cannot retract a row unless "
            "'fields.c.ignore-retract' is true",
            function));
  }
  const auto booleans = makeFlatVector<bool>({true, false});
  for (const auto* function : {"bool_and", "bool_or"}) {
    SCOPED_TRACE(function);
    VELOX_ASSERT_USER_THROW(
        aggregate(function, booleans, {retract(1)}),
        fmt::format(
            "Paimon aggregate function {} cannot retract a row unless "
            "'fields.c.ignore-retract' is true",
            function));
  }
}

// Paimon Java's FieldListaggAgg joins strings with the delimiter, skipping
// empty strings. With distinct, it appends only the tokens of the input, split
// at the delimiter or at spaces for an empty delimiter, that it has not met.
// Expected values are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, listagg) {
  struct TestParam {
    std::string testName;
    std::string delimiter;
    bool distinct;
    std::vector<std::optional<std::string>> values;
    std::optional<std::string> expected;

    std::string debugString() const {
      return fmt::format(
          "{}, delimiter '{}', distinct {}", testName, delimiter, distinct);
    }
  };
  const std::vector<TestParam> testSettings{
      {"skips nulls and empty strings",
       ",",
       false,
       {"a", std::nullopt, "", "b,c", "a"},
       "a,b,c,a"},
      {"nulls", ",", false, {std::nullopt, std::nullopt}, std::nullopt},
      {"appends new tokens",
       ",",
       true,
       {"a,b,a", "b,c,,c", ",", "d"},
       "a,b,a,c,d"},
      {"another delimiter", ";", true, {"x;y", "y;z;x", "w"}, "x;y;z;w"},
      {"splits at spaces for an empty delimiter",
       "",
       true,
       {"a b", "b c  d", "e"},
       "a bcde"},
      {"delimiter of two characters",
       "--",
       true,
       {"a--b", "--b--c----c-d--"},
       "a--b--c--c-d"},
      {"no new token", "--", true, {"a--b", "b--a"}, "a--b"},
      {"takes the input after an empty string",
       "--",
       true,
       {"", "a--a"},
       "a--a"},
      // Java finds delimiters from left to right without overlap, so that
      // "aaab" has the tokens "" and "ab" at "aa".
      {"overlapping delimiters", "aa", true, {"b", "aaab"}, "baaab"},
      {"strings shorter than the delimiter",
       "---",
       true,
       {"a", "b", "a"},
       "a---b"},
      {"only delimiters", ",", true, {"a", ",,"}, "a"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto aggregation = makeAggregation("listagg");
    aggregation.listAggDelimiter = testData.delimiter;
    aggregation.distinct = testData.distinct;
    std::vector<Step> steps;
    steps.reserve(testData.values.size());
    for (size_t row = 0; row < testData.values.size(); ++row) {
      steps.push_back(add(static_cast<vector_size_t>(row)));
    }
    test::assertEqualVectors(
        makeNullableFlatVector<std::string>({testData.expected}),
        aggregate(
            aggregation,
            makeNullableFlatVector<std::string>(testData.values),
            steps));
  }
  const auto input = makeFlatVector<std::string>({"acc", "in"});
  // FieldAggregator.aggReversed merges the accumulator into the input.
  test::assertEqualVectors(
      makeFlatVector<std::string>({"in,acc"}),
      aggregate("listagg", input, {add(0), addReversed(1)}));
  test::assertEqualVectors(
      makeFlatVector<std::string>({"in"}),
      aggregate("listagg", input, {add(0), set(1)}));
  VELOX_ASSERT_USER_THROW(
      aggregate("listagg", input, {add(0), retract(1)}),
      "Paimon aggregate function listagg cannot retract a row unless "
      "'fields.c.ignore-retract' is true");
}

// Paimon Java's FieldCollectAgg concatenates arrays, skipping null arrays.
// Retracting removes, for each retracted element, the first element that
// Java's equals finds equal. Expected values are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, collect) {
  {
    const auto input =
        makeArrayVectorFromJson<int32_t>({"[1, 2]", "null", "[2, null]"});
    test::assertEqualVectors(
        makeArrayVectorFromJson<int32_t>({"[1, 2, 2, null]"}),
        aggregate("collect", input, {add(0), add(1), add(2)}));
    test::assertEqualVectors(
        makeArrayVectorFromJson<int32_t>({"null"}),
        aggregate("collect", input, {add(1)}));
  }
  {
    const auto input = makeArrayVectorFromJson<int32_t>(
        {"[1, 2, 1, null, 3, null]", "[1, null, 4, 3]", "[]", "null"});
    test::assertEqualVectors(
        makeArrayVectorFromJson<int32_t>({"[2, 1, null]"}),
        aggregate("collect", input, {set(0), retract(1)}));
    // An empty or null array retracts nothing.
    test::assertEqualVectors(
        makeArrayVectorFromJson<int32_t>({"[1, 2, 1, null, 3, null]"}),
        aggregate("collect", input, {set(0), retract(2), retract(3)}));
    // Retracting from a null accumulator keeps it null.
    test::assertEqualVectors(
        makeArrayVectorFromJson<int32_t>({"null"}),
        aggregate("collect", input, {retract(0)}));
  }
  {
    // Java's Double.equals finds NaN equal to itself, unlike -0.0 and 0.0.
    constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
    const auto input =
        makeArrayVector<double>({{kNaN, 0.0, -0.0, 1.0}, {kNaN, -0.0}});
    const auto result = aggregate("collect", input, {set(0), retract(1)});
    test::assertEqualVectors(makeArrayVector<double>({{0.0, 1.0}}), result);
    EXPECT_FALSE(
        std::signbit(result->as<ArrayVector>()
                         ->elements()
                         ->asFlatVector<double>()
                         ->valueAt(0)));
  }
  {
    // Java compares binaries by identity, so that a retracted binary removes
    // nothing, and a retracted null a null.
    const auto type = ARRAY(VARBINARY());
    test::assertEqualVectors(
        makeNullableArrayVector<std::string>({{"a", "b"}}, type),
        aggregate(
            "collect",
            makeNullableArrayVector<std::string>(
                {{"a", std::nullopt, "b"}, {"a", std::nullopt}}, type),
            {set(0), retract(1)}));
  }
  {
    // Java's equals of the arrays, maps and rows it reads from files throws.
    const auto input = makeArrayOfRowVector(
        ROW("a", INTEGER()), {{Variant::row({1})}, {Variant::row({1})}});
    VELOX_ASSERT_USER_THROW(
        aggregate("collect", input, {set(0), retract(1)}),
        "Paimon aggregate function collect cannot retract arrays, maps or rows "
        "of column c unless 'fields.c.distinct' is true, as Paimon Java "
        "cannot");
  }
}

// With 'fields.<column>.distinct', Paimon Java's FieldCollectAgg collects the
// elements into a Java HashSet, whose order Velox reproduces: the bins of the
// hashes of the elements in order, and in a bin, the order of insertion, or of
// a red-black tree once a table of at least 64 bins has more than 8 elements
// in the bin. Expected values are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, collectDistinct) {
  auto aggregation = makeAggregation("collect");
  aggregation.distinct = true;
  // Merges the array of row 1 into the array of row 0.
  const auto merge = [&](const VectorPtr& input) {
    return aggregate(aggregation, input, {set(0), add(1)});
  };
  test::assertEqualVectors(
      makeArrayVectorFromJson<int32_t>({"[16, null, 17, 1, 3, 100, 5]"}),
      merge(
          makeArrayVectorFromJson<int32_t>(
              {"[5, 3, 5, 100, 17]", "[3, 16, 1, null, null]"})));
  // Merging into a null accumulator, or merging a null, drops duplicates too.
  test::assertEqualVectors(
      makeArrayVector<int32_t>({{1, 17, 30}}),
      aggregate(
          aggregation, makeArrayVector<int32_t>({{30, 1, 30, 17}}), {add(0)}));
  test::assertEqualVectors(
      makeArrayVector<int32_t>({{1, 3}}),
      merge(makeArrayVectorFromJson<int32_t>({"[3, 1, 3]", "null"})));
  {
    // Multiples of 1'024 share bin 0, which turns into a tree once the table
    // has 64 bins.
    std::vector<int32_t> values;
    for (int32_t i = 11; i >= 0; --i) {
      values.push_back(i * 1'024);
    }
    test::assertEqualVectors(
        makeArrayVector<int32_t>(
            {{8'192,
              11'264,
              10'240,
              9'216,
              7'168,
              6'144,
              5'120,
              4'096,
              3'072,
              2'048,
              1'024,
              0,
              512,
              1}}),
        merge(makeArrayVector<int32_t>({values, {512, 4'096, 1}})));
  }
  {
    // Multiples of 64 share bin 0, a tree once the table has 64 bins, which
    // splits into bins 0 and 64 when the table grows to 128 bins.
    std::vector<int32_t> values;
    values.reserve(60);
    for (int32_t i = 0; i < 12; ++i) {
      values.push_back(i * 64);
    }
    for (int32_t value = 1'012; value < 1'060; ++value) {
      values.push_back(value);
    }
    std::vector<int32_t> expected{
        128,
        0,
        256,
        384,
        512,
        640,
        1'024,
        1'025,
        1'026,
        1'027,
        1'028,
        1'029,
        1'030,
        1'031,
        7,
    };
    for (int32_t value = 1'032; value < 1'060; ++value) {
      expected.push_back(value);
    }
    expected.insert(expected.end(), {192, 64, 320, 448, 576, 704});
    for (int32_t value = 1'012; value < 1'024; ++value) {
      expected.push_back(value);
    }
    test::assertEqualVectors(
        makeArrayVector<int32_t>({expected}),
        merge(makeArrayVector<int32_t>({values, {7}})));
  }
  test::assertEqualVectors(
      makeArrayVector<int64_t>(
          {{-1,
            std::numeric_limits<int64_t>::min(),
            4'294'967'296,
            65'536,
            5}}),
      merge(
          makeArrayVector<int64_t>(
              {{5, -1, 4'294'967'296, std::numeric_limits<int64_t>::min()},
               {-1, 65'536}})));
  {
    // The longs (k << 32) | (7 ^ k) all hash to 7, so that the tree of bin 7
    // orders them by compareTo.
    const auto makeLong = [](int64_t k) { return (k << 32) | (7 ^ k); };
    std::vector<int64_t> values;
    values.reserve(12);
    for (int64_t i = 0; i < 12; ++i) {
      values.push_back(makeLong(i * 5 % 12));
    }
    std::vector<int64_t> expected;
    expected.reserve(12);
    for (const int64_t k : {5, 0, 10, 3, 8, 1, 6, 7, 11, 4, 9, 2}) {
      expected.push_back(makeLong(k));
    }
    test::assertEqualVectors(
        makeArrayVector<int64_t>({expected}),
        aggregate(aggregation, makeArrayVector<int64_t>({values}), {add(0)}));
  }
  // Java hashes a byte or a short as its value, and a float as its bits.
  test::assertEqualVectors(
      makeNullableArrayVector<int8_t>({{-1, std::nullopt, 3, 20, 7}}),
      merge(
          makeNullableArrayVector<int8_t>(
              {{3, -1, 3, 20}, {-1, 7, std::nullopt}})));
  test::assertEqualVectors(
      makeArrayVector<int16_t>({{16, -2, 1'000, 300}}),
      merge(makeArrayVector<int16_t>({{300, -2, 300}, {16, 1'000}})));
  {
    constexpr auto kNaN = std::numeric_limits<float>::quiet_NaN();
    const auto result = merge(
        makeArrayVector<float>(
            {{1.5f, -0.0f, kNaN, 0.0f}, {kNaN, 1.5f, 2.5f}}));
    test::assertEqualVectors(
        makeArrayVector<float>({{1.5f, -0.0f, kNaN, 0.0f, 2.5f}}), result);
    const auto* elements =
        result->as<ArrayVector>()->elements()->asFlatVector<float>();
    EXPECT_TRUE(std::signbit(elements->valueAt(1)));
    EXPECT_FALSE(std::signbit(elements->valueAt(3)));
  }
  test::assertEqualVectors(
      makeNullableArrayVector<std::string>(
          {{"", "a", "c", "b", "hello world"}}),
      merge(
          makeNullableArrayVector<std::string>(
              {{"b", "a", "b", "hello world"}, {"c", "a", ""}})));
  test::assertEqualVectors(
      makeNullableArrayVector<bool>({{std::nullopt, false, true}}),
      merge(
          makeNullableArrayVector<bool>(
              {{true, false, true}, {false, std::nullopt}})));
  {
    // Java's Double.equals finds NaN equal to itself, unlike -0.0 and 0.0.
    constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
    const auto result = merge(
        makeArrayVector<double>({{0.0, -0.0, kNaN, 1.5}, {kNaN, 0.0, 2.5}}));
    test::assertEqualVectors(
        makeArrayVector<double>({{0.0, -0.0, 2.5, kNaN, 1.5}}), result);
    const auto* elements =
        result->as<ArrayVector>()->elements()->asFlatVector<double>();
    EXPECT_FALSE(std::signbit(elements->valueAt(0)));
    EXPECT_TRUE(std::signbit(elements->valueAt(1)));
  }
  {
    const auto type = ARRAY(DECIMAL(10, 2));
    test::assertEqualVectors(
        makeNullableArrayVector<int64_t>(
            {{std::nullopt, 1, -325, 1'234'567'890, 150, -1}}, type),
        merge(
            makeNullableArrayVector<int64_t>(
                {{150, -325, 1'234'567'890}, {1, 150, -1, std::nullopt}},
                type)));
  }
  test::assertEqualVectors(
      makeArrayVector<int128_t>(
          {{0, -1'234'567'890'123'456'789, -7, 150}}, DECIMAL(20, 2)),
      merge(
          makeArrayVector<int128_t>(
              {{150, -1'234'567'890'123'456'789, 0}, {150, -7}},
              DECIMAL(20, 2))));
  {
    // Java hashes the magnitude of a decimal as big-endian ints.
    const int128_t large = DecimalUtil::kPowersOfTen[30];
    const int128_t twoTo64 = static_cast<int128_t>(1) << 64;
    const int128_t twoTo96 = static_cast<int128_t>(1) << 96;
    test::assertEqualVectors(
        makeArrayVector<int128_t>(
            {{large, 1 - large, 0, twoTo96 + 5, -1, twoTo64}}, DECIMAL(38, 0)),
        merge(
            makeArrayVector<int128_t>(
                {{large, 1 - large, twoTo64}, {twoTo96 + 5, large, -1, 0}},
                DECIMAL(38, 0))));
  }
  test::assertEqualVectors(
      makeArrayVector<Timestamp>(
          {{Timestamp(0, 0),
            Timestamp(-2, 500'000'000),
            Timestamp(1, 5),
            Timestamp(1'700'000'000, 123'456'000)}}),
      merge(
          makeArrayVector<Timestamp>(
              {{Timestamp(1, 5),
                Timestamp(-2, 500'000'000),
                Timestamp(1'700'000'000, 123'456'000)},
               {Timestamp(1, 5), Timestamp(0, 0)}})));
  {
    // Java compares binaries by identity, so that only nulls are equal, in an
    // order it leaves to chance and Velox keeps as inserted.
    const auto type = ARRAY(VARBINARY());
    test::assertEqualVectors(
        makeNullableArrayVector<std::string>(
            {{"a", std::nullopt, "a", "b"}}, type),
        merge(
            makeNullableArrayVector<std::string>(
                {{"a", std::nullopt, "a"}, {std::nullopt, "b"}}, type)));
  }
}

// For arrays, maps and rows, distinct keeps the first of the elements that
// Paimon Java's generated RecordEqualiser finds equal: it compares floating
// point fields with ==, and finds no array or map with a null element or value
// equal to another. Expected values are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, collectDistinctConstructed) {
  auto aggregation = makeAggregation("collect");
  aggregation.distinct = true;
  // Merges the array of row 1 into the array of row 0.
  const auto merge = [&](const VectorPtr& input) {
    return aggregate(aggregation, input, {set(0), add(1)});
  };
  const auto rowType = ROW({{"k", INTEGER()}, {"v", VARCHAR()}});
  const auto nullRow = Variant::null(TypeKind::ROW);
  const auto nullInteger = Variant::null(TypeKind::INTEGER);
  const auto nullVarchar = Variant::null(TypeKind::VARCHAR);
  test::assertEqualVectors(
      makeArrayOfRowVector(
          rowType,
          {{Variant::row({1, "a"}),
            Variant::row({2, nullVarchar}),
            Variant::row({3, "c"}),
            Variant::row({nullInteger, "c"})}}),
      merge(makeArrayOfRowVector(
          rowType,
          {{Variant::row({1, "a"}), Variant::row({2, nullVarchar})},
           {Variant::row({1, "a"}),
            Variant::row({2, nullVarchar}),
            Variant::row({3, "c"}),
            Variant::row({1, "a"}),
            Variant::row({nullInteger, "c"})}})));
  {
    // NaN is not equal to itself, and -0.0 equals 0.0.
    constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
    const auto doubleRowType = ROW("d", DOUBLE());
    const auto result = merge(makeArrayOfRowVector(
        doubleRowType,
        {{Variant::row({kNaN}), Variant::row({-0.0})},
         {Variant::row({kNaN}), Variant::row({0.0}), Variant::row({1.0})}}));
    test::assertEqualVectors(
        makeArrayOfRowVector(
            doubleRowType,
            {{Variant::row({kNaN}),
              Variant::row({-0.0}),
              Variant::row({kNaN}),
              Variant::row({1.0})}}),
        result);
    EXPECT_TRUE(
        std::signbit(result->as<ArrayVector>()
                         ->elements()
                         ->as<RowVector>()
                         ->childAt(0)
                         ->asFlatVector<double>()
                         ->valueAt(1)));
  }
  // A null row equals only a null row, and a null field only a null field.
  test::assertEqualVectors(
      makeArrayOfRowVector(rowType, {{Variant::row({1, "a"}), nullRow}}),
      merge(makeArrayOfRowVector(
          rowType,
          {{Variant::row({1, "a"})},
           {nullRow, nullRow, Variant::row({1, "a"})}})));
  test::assertEqualVectors(
      makeArrayOfRowVector(
          rowType, {{Variant::row({2, nullVarchar}), Variant::row({2, "b"})}}),
      merge(makeArrayOfRowVector(
          rowType,
          {{Variant::row({2, nullVarchar})}, {Variant::row({2, "b"})}})));
  {
    // Merging a null keeps the accumulator, which Java does not make
    // distinct.
    const auto rows = makeRowVector(
        {makeFlatVector<int32_t>({1, 1}),
         makeFlatVector<std::string>({"a", "a"})});
    const auto input = makeArrayVector({0, 2}, rows, /*nulls=*/{1});
    test::assertEqualVectors(input->slice(0, 1), merge(input));
  }
  // Java fails to compare a null row of the accumulator with a row.
  VELOX_ASSERT_USER_THROW(
      merge(makeArrayOfRowVector(
          rowType,
          {{Variant::row({1, "a"}), nullRow},
           {Variant::row({1, "a"}), Variant::row({2, "b"})}})),
      "Paimon aggregate function collect cannot compare a null row of column "
      "c with a row, as Paimon Java cannot");
  test::assertEqualVectors(
      makeNestedArrayVectorFromJson<int32_t>(
          {"[[1, 2], null, [1, null], [1, null], [], [2, 1]]"}),
      merge(
          makeNestedArrayVectorFromJson<int32_t>(
              {"[[1, 2], null]",
               "[[1, 2], [1, null], [1, null], null, [], [], [2, 1]]"})));
  {
    // Maps are equal if they have the same keys, and values that are not
    // null and equal.
    using Map = std::vector<std::pair<int32_t, std::optional<int32_t>>>;
    const std::vector<std::vector<Map>> expected{
        {{{1, 1}, {2, 2}},
         {{1, 1}},
         {{1, 5}, {2, 2}},
         {{1, std::nullopt}},
         {{1, std::nullopt}},
         {}},
    };
    const std::vector<std::vector<Map>> input{
        {{{1, 1}, {2, 2}}},
        {{{2, 2}, {1, 1}},
         {{1, 1}},
         {{1, 5}, {2, 2}},
         {{1, std::nullopt}},
         {{1, std::nullopt}},
         {},
         {}},
    };
    test::assertEqualVectors(
        makeArrayOfMapVector<int32_t, int32_t>(expected),
        merge(makeArrayOfMapVector<int32_t, int32_t>(input)));
  }
  {
    // Java finds the entry of a null key in the other map, and no entry for a
    // key that the other map lacks. Row 0 has map 0, and row 1 maps 1 to 4.
    const auto maps = makeMapVector(
        {0, 2, 4, 5, 6},
        makeNullableFlatVector<int32_t>(
            {std::nullopt, 2, 2, std::nullopt, 3, std::nullopt, 4}),
        makeFlatVector<int32_t>({1, 2, 2, 1, 1, 1, 1}));
    test::assertEqualVectors(
        makeArrayVector({0}, wrapInDictionary(makeIndices({0, 2, 3, 4}), maps)),
        merge(makeArrayVector({0, 1}, maps)));
  }
  {
    // Java compares binary keys by identity, so that no two maps of such keys
    // are equal unless they are empty.
    const auto maps = makeMapVector(
        {0, 1},
        makeFlatVector<std::string>({"a", "a"}, VARBINARY()),
        makeFlatVector<int32_t>({1, 1}));
    test::assertEqualVectors(
        makeArrayVector({0}, maps), merge(makeArrayVector({0, 1}, maps)));
  }
  {
    // Java puts the entries of maps in HashMaps to compare them, which cannot
    // hash the rows it reads from files.
    const auto maps = makeMapVector(
        {0, 1},
        makeRowVector({"a"}, {makeFlatVector<int32_t>({1, 1})}),
        makeFlatVector<int32_t>({1, 1}));
    VELOX_ASSERT_USER_THROW(
        merge(makeArrayVector({0, 1}, maps)),
        "Paimon aggregate functions cannot compare maps with keys of type "
        "ROW<a:INTEGER>, as Paimon Java cannot");
  }
  {
    // The equaliser compares booleans, integers, decimals, timestamps and
    // binaries by value, and floats with ==, which finds -0.0 equal to 0.0.
    // Row 0 has row 0, and row 1 rows 1 and 2.
    const auto rows = makeRowVector(
        {"b", "t", "s", "r", "l", "d", "ts", "bin"},
        {makeFlatVector<bool>({true, true, false}),
         makeFlatVector<int8_t>({1, 1, 1}),
         makeFlatVector<int16_t>({2, 2, 2}),
         makeFlatVector<float>({-0.0f, 0.0f, 0.0f}),
         makeFlatVector<int64_t>({3, 3, 3}),
         makeFlatVector<int128_t>({4, 4, 4}, DECIMAL(20, 2)),
         makeFlatVector<Timestamp>(
             {Timestamp(5, 0), Timestamp(5, 0), Timestamp(5, 0)}),
         makeFlatVector<std::string>({"x", "x", "x"}, VARBINARY())});
    test::assertEqualVectors(
        makeArrayVector({0}, wrapInDictionary(makeIndices({0, 2}), rows)),
        merge(makeArrayVector({0, 1}, rows)));
  }
  {
    // FieldCollectAgg.aggReversed merges in the order of agg, but the
    // FieldIgnoreRetractAgg wrapper of 'ignore-retract' swaps the inputs.
    const auto input = makeArrayOfRowVector(
        rowType,
        {{Variant::row({1, "a"})},
         {Variant::row({2, "b"}), Variant::row({1, "a"})}});
    test::assertEqualVectors(
        makeArrayOfRowVector(
            rowType, {{Variant::row({1, "a"}), Variant::row({2, "b"})}}),
        aggregate(aggregation, input, {set(0), addReversed(1)}));
    auto ignoreRetract = aggregation;
    ignoreRetract.ignoreRetract = true;
    test::assertEqualVectors(
        makeArrayOfRowVector(
            rowType, {{Variant::row({2, "b"}), Variant::row({1, "a"})}}),
        aggregate(ignoreRetract, input, {set(0), addReversed(1)}));
  }
  // Retracting removes the first equal row for each retracted row.
  test::assertEqualVectors(
      makeArrayOfRowVector(rowType, {{Variant::row({1, "a"})}}),
      aggregate(
          aggregation,
          makeArrayOfRowVector(
              rowType,
              {{Variant::row({1, "a"}),
                Variant::row({2, nullVarchar}),
                Variant::row({1, "a"})},
               {Variant::row({1, "a"}), Variant::row({2, nullVarchar})}}),
          {set(0), retract(1)}));
}

// Paimon Java's FieldMergeMapAgg puts the entries of the accumulator, then of
// the input, in a Java HashMap, where a later value replaces the value of its
// key, and returns them in the order of the HashMap. Retracting removes the
// keys of the retracted map. Expected values are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, mergeMap) {
  {
    const auto input = makeMapVector<std::string, int32_t>(
        {{{"b", 1}, {"a", 2}, {"c", 3}},
         {{"a", 20}, {"d", 40}, {"b", std::nullopt}},
         {{"b", 1}, {"a", 2}, {"c", 3}, {"e", 5}},
         {{"a", 0}, {"x", 0}},
         {}});
    assertMapEntries(
        makeFlatVector<std::string>({"a", "d", "c", "b"}),
        makeNullableFlatVector<int32_t>({20, 40, 3, std::nullopt}),
        aggregate("merge_map", input, {set(0), add(1)}));
    // FieldAggregator.aggReversed merges the accumulator into the input.
    assertMapEntries(
        makeFlatVector<std::string>({"a", "d", "c", "b"}),
        makeFlatVector<int32_t>({2, 40, 3, 1}),
        aggregate("merge_map", input, {set(0), addReversed(1)}));
    assertMapEntries(
        makeFlatVector<std::string>({"e", "c", "b"}),
        makeFlatVector<int32_t>({5, 3, 1}),
        aggregate("merge_map", input, {set(2), retract(3)}));
    // An empty map retracts nothing and keeps the order of the accumulator.
    assertMapEntries(
        makeFlatVector<std::string>({"b", "a", "c"}),
        makeFlatVector<int32_t>({1, 2, 3}),
        aggregate("merge_map", input, {set(0), retract(4)}));
  }
  {
    // Multiples of 1'024 share bin 0, which turns into a tree once the table
    // has 64 bins.
    std::vector<int32_t> keys;
    std::vector<int32_t> values;
    for (int32_t i = 0; i < 12; ++i) {
      keys.push_back((11 - i) * 1'024);
      values.push_back(i);
    }
    keys.insert(keys.end(), {5'120, 3});
    values.insert(values.end(), {100, 300});
    const auto input = makeMapVector(
        {0, 12},
        makeFlatVector<int32_t>(keys),
        makeFlatVector<int32_t>(values));
    assertMapEntries(
        makeFlatVector<int32_t>(
            {8'192,
             11'264,
             10'240,
             9'216,
             7'168,
             6'144,
             5'120,
             4'096,
             3'072,
             2'048,
             1'024,
             0,
             3}),
        makeFlatVector<int32_t>({3, 0, 1, 2, 4, 5, 100, 7, 8, 9, 10, 11, 300}),
        aggregate("merge_map", input, {set(0), add(1)}));
  }
  {
    // Java's HashMap keeps a null key in bin 0.
    const auto input = makeMapVector(
        {0, 2, 4},
        makeNullableFlatVector<std::string>(
            {std::nullopt, "a", "b", std::nullopt, std::nullopt}),
        makeFlatVector<int32_t>({1, 2, 3, 4, 0}));
    assertMapEntries(
        makeNullableFlatVector<std::string>({std::nullopt, "a", "b"}),
        makeFlatVector<int32_t>({4, 2, 3}),
        aggregate("merge_map", input, {set(0), add(1)}));
    assertMapEntries(
        makeFlatVector<std::string>({"a"}),
        makeFlatVector<int32_t>({2}),
        aggregate("merge_map", input, {set(0), retract(2)}));
  }
  {
    // Java's Double.equals finds NaN equal to itself, unlike -0.0 and 0.0.
    constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
    const auto input = makeMapVector(
        {0, 2},
        makeFlatVector<double>({0.0, kNaN, -0.0, kNaN, 1.5}),
        makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
    const auto result = aggregate("merge_map", input, {set(0), add(1)});
    assertMapEntries(
        makeFlatVector<double>({0.0, -0.0, kNaN, 1.5}),
        makeFlatVector<int32_t>({1, 3, 4, 5}),
        result);
    const auto* keys =
        result->as<MapVector>()->mapKeys()->asFlatVector<double>();
    EXPECT_FALSE(std::signbit(keys->valueAt(0)));
    EXPECT_TRUE(std::signbit(keys->valueAt(1)));
  }
  {
    // Java compares binaries by identity, so that only null keys are equal, in
    // an order it leaves to chance and Velox keeps as inserted.
    const auto input = makeMapVector(
        {0, 2},
        makeNullableFlatVector<std::string>(
            {"a", std::nullopt, "a", std::nullopt}, VARBINARY()),
        makeFlatVector<int32_t>({1, 2, 3, 4}));
    assertMapEntries(
        makeNullableFlatVector<std::string>(
            {"a", std::nullopt, "a"}, VARBINARY()),
        makeFlatVector<int32_t>({1, 4, 3}),
        aggregate("merge_map", input, {set(0), add(1)}));
    // A retracted binary key removes no key, unlike a retracted null key.
    assertMapEntries(
        makeFlatVector<std::string>({"a"}, VARBINARY()),
        makeFlatVector<int32_t>({1}),
        aggregate("merge_map", input, {set(0), retract(1)}));
  }
  {
    // The rows and maps that Java reads from files cannot hash.
    const auto input = makeMapVector(
        {0, 1},
        makeRowVector({"a"}, {makeFlatVector<int32_t>({1, 2})}),
        makeFlatVector<int32_t>({1, 2}));
    VELOX_ASSERT_USER_THROW(
        aggregate("merge_map", input, {set(0), add(1)}),
        "Paimon aggregate function merge_map cannot hash map keys of type "
        "ROW<a:INTEGER>, as Paimon Java cannot");
    const auto mapKeyed = makeMapVector(
        {0, 1},
        makeMapVector<int32_t, int32_t>({{{1, 1}}, {{1, 1}}}),
        makeFlatVector<int32_t>({1, 2}));
    VELOX_ASSERT_USER_THROW(
        aggregate("merge_map", mapKeyed, {set(0), add(1)}),
        "Paimon aggregate function merge_map cannot hash map keys of type "
        "MAP<INTEGER,INTEGER>, as Paimon Java cannot");
  }
  {
    // Java compares array keys by identity, as it does binary keys.
    const auto keys = makeArrayVectorFromJson<int32_t>({"[1]", "[1]"});
    assertMapEntries(
        keys,
        makeFlatVector<int32_t>({1, 2}),
        aggregate(
            "merge_map",
            makeMapVector({0, 1}, keys, makeFlatVector<int32_t>({1, 2})),
            {set(0), add(1)}));
  }
  {
    // Merging or retracting a null keeps the accumulator, and so does
    // retracting from a null accumulator.
    using Entries = std::vector<std::pair<int32_t, std::optional<int32_t>>>;
    const auto input = makeNullableMapVector<int32_t, int32_t>(
        {Entries{{1, 1}}, std::nullopt});
    test::assertEqualVectors(
        input->slice(0, 1), aggregate("merge_map", input, {set(0), add(1)}));
    test::assertEqualVectors(
        input->slice(0, 1),
        aggregate("merge_map", input, {set(0), retract(1)}));
    test::assertEqualVectors(
        input->slice(1, 1), aggregate("merge_map", input, {retract(0)}));
    test::assertEqualVectors(
        input->slice(1, 1), aggregate("merge_map", input, {add(1)}));
  }
}

// Paimon Java's FieldMergeMapWithKeyTimeAgg merges maps of rows in a Java
// HashMap: a null row removes its key, a row with a null timestamp field is
// skipped, and a row replaces the row of its key if the key has none, a null
// one or one with a null timestamp, or if its timestamp is larger as a Java
// string. Expected values are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, mergeMapWithKeyTime) {
  {
    // Entries of the accumulator, then of the input.
    const auto values = makeRowVector(
        {"v", "ts"},
        {makeFlatVector<std::string>(
             {"a", "b", "c", "d", "e", "a2", "b2", "c2", "", "f", "g", "e2"}),
         makeNullableFlatVector<std::string>(
             {"2024-01-02",
              "2024-01-02",
              std::nullopt,
              "2024-01-01",
              "x",
              "2024-01-01",
              "2024-01-03",
              "2024-01-01",
              std::nullopt,
              std::nullopt,
              "2024-01-05",
              "x"})},
        [](vector_size_t row) { return row == 8; });
    const auto input = makeMapVector(
        {0, 5},
        makeFlatVector<int32_t>({1, 2, 3, 4, 5, 1, 2, 3, 4, 6, 7, 5}),
        values);
    assertMapEntries(
        makeFlatVector<int32_t>({1, 2, 3, 5, 7}),
        makeRowVector(
            {makeFlatVector<std::string>({"a", "b2", "c2", "e", "g"}),
             makeFlatVector<std::string>(
                 {"2024-01-02",
                  "2024-01-03",
                  "2024-01-01",
                  "x",
                  "2024-01-05"})}),
        aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
    VELOX_ASSERT_USER_THROW(
        aggregate("merge_map_with_keytime", input, {set(0), retract(1)}),
        "Paimon aggregate function merge_map_with_keytime cannot retract a "
        "row unless 'fields.c.ignore-retract' is true");
  }
  {
    // Java compares strings by UTF-16 code units, which order U+FF01 after
    // U+1F600, unlike UTF-8 bytes.
    const std::string fullwidthExclamation{"\xef\xbc\x81"};
    const std::string grinningFace{"\xf0\x9f\x98\x80"};
    const auto input = makeMapVector(
        {0, 1, 2, 3},
        makeFlatVector<int32_t>({1, 1, 1, 1}),
        makeRowVector(
            {"v", "ts"},
            {makeFlatVector<std::string>({"a", "b", "c", "d"}),
             makeFlatVector<std::string>(
                 {fullwidthExclamation,
                  grinningFace,
                  grinningFace,
                  fullwidthExclamation})}));
    assertMapEntries(
        makeFlatVector<int32_t>({1}),
        makeRowVector(
            {makeFlatVector<std::string>({"a"}),
             makeFlatVector<std::string>({fullwidthExclamation})}),
        aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
    assertMapEntries(
        makeFlatVector<int32_t>({1}),
        makeRowVector(
            {makeFlatVector<std::string>({"d"}),
             makeFlatVector<std::string>({fullwidthExclamation})}),
        aggregate("merge_map_with_keytime", input, {set(2), add(3)}));
  }
  {
    // Java replaces with one U+FFFD the longest prefix of a character that is
    // cut short, a byte that starts no character and an encoded surrogate,
    // then compares by UTF-16 code units. An equal or smaller timestamp keeps
    // the row.
    struct TestParam {
      std::string testName;
      std::string timestamp;
      std::string newTimestamp;
      bool replaces;

      std::string debugString() const {
        return testName;
      }
    };
    const std::string replacement{"\xef\xbf\xbd"};
    const std::vector<TestParam> testSettings{
        {"2-byte character", "z", "\xc3\xa9", true},
        {"4-byte character", "\xf0\x9f\x98\x80", "\xf1\x80\x80\x80", true},
        {"longer string", "a", "ab", true},
        {"shorter string", "ab", "a", false},
        {"stray continuation byte", replacement, "\x80", false},
        {"byte above F4", replacement, "\xf5", false},
        {"truncated character", "a" + replacement, "a\xe2\x82", false},
        {"truncated 4-byte character", replacement, "\xf0\x9f\x98", false},
        {"character cut short", replacement + "(", "\xe2\x82(", false},
        {"surrogate", replacement, "\xed\xa0\x80", false},
        {"overlong encoding", replacement + replacement, "\xc0\xaf", false},
        {"overlong 3-byte encoding",
         replacement + replacement + replacement,
         "\xe0\x80\xaf",
         false},
        {"code point above U+10FFFF",
         replacement + replacement + replacement + replacement,
         "\xf4\x90\x80\x80",
         false},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      const auto input = makeMapVector(
          {0, 1},
          makeFlatVector<int32_t>({1, 1}),
          makeRowVector(
              {"v", "ts"},
              {makeFlatVector<std::string>({"old", "new"}),
               makeFlatVector<std::string>(
                   {testData.timestamp, testData.newTimestamp})}));
      assertMapEntries(
          makeFlatVector<int32_t>({1}),
          makeRowVector(
              {makeFlatVector<std::string>({testData.replaces ? "new" : "old"}),
               makeFlatVector<std::string>(
                   {testData.replaces ? testData.newTimestamp
                                      : testData.timestamp})}),
          aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
    }
  }
  {
    // Java compares binary keys by identity, so that only the null key
    // matches: its row takes a larger timestamp, and a null row removes it.
    const auto input = makeMapVector(
        {0, 2},
        makeNullableFlatVector<std::string>(
            {std::nullopt, "x", std::nullopt, "x", std::nullopt, "x"},
            VARBINARY()),
        makeRowVector(
            {"v", "ts"},
            {makeFlatVector<std::string>({"a", "b", "c", "d", "", ""}),
             makeFlatVector<std::string>({"1", "1", "2", "0", "", ""})},
            [](vector_size_t row) { return row >= 4; }));
    assertMapEntries(
        makeFlatVector<std::string>({"x", "x"}, VARBINARY()),
        makeRowVector(
            {makeFlatVector<std::string>({"b", "d"}),
             makeFlatVector<std::string>({"1", "0"})}),
        aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
  }
  {
    // A null input keeps the accumulator.
    const auto input = makeMapVector(
        {0, 1},
        makeFlatVector<int32_t>({1}),
        makeRowVector(
            {"v", "ts"},
            {makeFlatVector<std::string>({"a"}),
             makeFlatVector<std::string>({"1"})}),
        /*nulls=*/{1});
    test::assertEqualVectors(
        input->slice(0, 1),
        aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
  }
  {
    // A row replaces a null row of its key.
    const auto input = makeMapVector(
        {0, 1},
        makeFlatVector<int32_t>({1, 1}),
        makeRowVector(
            {"v", "ts"},
            {makeFlatVector<std::string>({"", "b"}),
             makeFlatVector<std::string>({"", "1"})},
            [](vector_size_t row) { return row == 0; }));
    assertMapEntries(
        makeFlatVector<int32_t>({1}),
        makeRowVector(
            {makeFlatVector<std::string>({"b"}),
             makeFlatVector<std::string>({"1"})}),
        aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
  }
  {
    // Removing keys from a tree bin turns it back into a list.
    std::vector<int32_t> keys;
    std::vector<std::string> names;
    for (int32_t i = 0; i < 12; ++i) {
      keys.push_back((11 - i) * 1'024);
      names.push_back(fmt::format("v{}", i));
    }
    keys.insert(keys.end(), {5'120, 0, 11'264, 7'168, 3, 2'048});
    names.insert(names.end(), {"", "", "", "", "w", ""});
    const std::vector<std::string> timestamps(keys.size(), "t");
    const auto input = makeMapVector(
        {0, 12},
        makeFlatVector<int32_t>(keys),
        makeRowVector(
            {"v", "ts"},
            {makeFlatVector<std::string>(names),
             makeFlatVector<std::string>(timestamps)},
            [](vector_size_t row) { return row >= 12 && row != 16; }));
    assertMapEntries(
        makeFlatVector<int32_t>(
            {4'096, 8'192, 10'240, 9'216, 6'144, 3'072, 1'024, 3}),
        makeRowVector(
            {makeFlatVector<std::string>(
                 {"v7", "v3", "v1", "v2", "v5", "v8", "v10", "w"}),
             makeFlatVector<std::string>(std::vector<std::string>(8, "t"))}),
        aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
  }
  {
    // 'fields.<column>.ts-field' names the timestamp field, which is
    // otherwise the last one.
    const auto input = makeMapVector(
        {0, 1},
        makeFlatVector<int32_t>({1, 1}),
        makeRowVector(
            {"ts", "v"},
            {makeFlatVector<std::string>({"2024-01-02", "2024-01-01"}),
             makeFlatVector<std::string>({"a", "b"})}));
    auto aggregation = makeAggregation("merge_map_with_keytime");
    aggregation.tsField = "ts";
    assertMapEntries(
        makeFlatVector<int32_t>({1}),
        makeRowVector(
            {makeFlatVector<std::string>({"2024-01-02"}),
             makeFlatVector<std::string>({"a"})}),
        aggregate(aggregation, input, {set(0), add(1)}));
    assertMapEntries(
        makeFlatVector<int32_t>({1}),
        makeRowVector(
            {makeFlatVector<std::string>({"2024-01-01"}),
             makeFlatVector<std::string>({"b"})}),
        aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
  }
  {
    // Java reads the timestamp fields as strings only to compare them.
    const auto input = makeMapVector(
        {0, 1, 2},
        makeFlatVector<int32_t>({1, 2, 1}),
        makeRowVector(
            {"v", "ts"},
            {makeFlatVector<std::string>({"a", "b", "c"}),
             makeFlatVector<int64_t>({1, 2, 3})}));
    assertMapEntries(
        makeFlatVector<int32_t>({1, 2}),
        makeRowVector(
            {makeFlatVector<std::string>({"a", "b"}),
             makeFlatVector<int64_t>({1, 2})}),
        aggregate("merge_map_with_keytime", input, {set(0), add(1)}));
    VELOX_ASSERT_USER_THROW(
        aggregate("merge_map_with_keytime", input, {set(0), add(2)}),
        "Paimon aggregate function merge_map_with_keytime cannot compare the "
        "timestamp fields of column c unless they are strings, as Paimon Java "
        "cannot");
  }
}

// Paimon Java's FieldNestedUpdateAgg merges arrays of rows, a nested table. It
// takes no more rows once the accumulator, null rows included, has
// 'count-limit' rows, and with a nested key keeps the last row of each key, in
// the order of a Java HashMap of the BinaryRows of the keys. Expected values
// are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, nestedUpdate) {
  auto keyed = makeAggregation("nested_update");
  keyed.nestedKey = {"k"};
  {
    // Rows of the accumulator, then of the input.
    const auto rows = makeRowVector(
        {"k", "v", "d"},
        {makeFlatVector<int32_t>({1, 2, 0, 30, 2, 4, 1, 17}),
         makeFlatVector<std::string>({"a", "b", "", "c", "b2", "d", "a2", "e"}),
         makeNullableFlatVector<double>(
             {1.0, 2.0, 0.0, 3.0, 2.5, 4.0, std::nullopt, 5.0})},
        [](vector_size_t row) { return row == 2; });
    test::assertEqualVectors(
        makeArrayVector(
            {0},
            makeRowVector(
                {makeFlatVector<int32_t>({30, 2, 17, 1, 4}),
                 makeFlatVector<std::string>({"c", "b2", "e", "a2", "d"}),
                 makeNullableFlatVector<double>(
                     {3.0, 2.5, 5.0, std::nullopt, 4.0})})),
        aggregate(keyed, makeArrayVector({0, 4}, rows), {set(0), add(1)}));
  }
  {
    // The accumulator has 3 rows, a null one included, so that a limit of 4
    // takes one more row, and a limit of 3 none.
    const auto rows = makeRowVector(
        {"k", "v", "d"},
        {makeFlatVector<int32_t>({1, 0, 2, 0, 3, 4}),
         makeFlatVector<std::string>({"a", "", "b", "", "c", "d"}),
         makeFlatVector<double>({1.0, 0.0, 2.0, 0.0, 3.0, 4.0})},
        [](vector_size_t row) { return row == 1 || row == 3; });
    const auto input = makeArrayVector({0, 3}, rows);
    auto limited = keyed;
    limited.countLimit = 4;
    test::assertEqualVectors(
        makeArrayVector(
            {0},
            makeRowVector(
                {makeFlatVector<int32_t>({3, 2, 1}),
                 makeFlatVector<std::string>({"c", "b", "a"}),
                 makeFlatVector<double>({3.0, 2.0, 1.0})})),
        aggregate(limited, input, {set(0), add(1)}));
    limited.countLimit = 3;
    test::assertEqualVectors(
        makeArrayVector({0}, rows->slice(0, 3)),
        aggregate(limited, input, {set(0), add(1)}));
  }
  {
    // Retracting removes the rows of the keys of the retracted rows.
    const auto rows = makeRowVector(
        {"k", "v", "d"},
        {makeFlatVector<int32_t>({1, 2, 3, 2, 2, 0}),
         makeFlatVector<std::string>({"a", "b", "c", "b2", "zzz", ""}),
         makeFlatVector<double>({1.0, 2.0, 3.0, 2.5, 0.0, 0.0})},
        [](vector_size_t row) { return row == 5; });
    test::assertEqualVectors(
        makeArrayVector(
            {0},
            makeRowVector(
                {makeFlatVector<int32_t>({3, 1}),
                 makeFlatVector<std::string>({"c", "a"}),
                 makeFlatVector<double>({3.0, 1.0})})),
        aggregate(keyed, makeArrayVector({0, 4}, rows), {set(0), retract(1)}));
  }
  {
    // A BinaryRow holds strings of up to 7 bytes in their fields, and longer
    // ones after the fields.
    auto composite = makeAggregation("nested_update");
    composite.nestedKey = {"v", "k"};
    const auto rows = makeRowVector(
        {"k", "v", "d"},
        {makeFlatVector<int32_t>({1, 1, 2, 1, 3, 1}),
         makeNullableFlatVector<std::string>(
             {"a", "a long string", "a", "a long string", std::nullopt, "b"}),
         makeFlatVector<double>({1.0, 2.0, 3.0, 9.0, 4.0, 5.0})});
    test::assertEqualVectors(
        makeArrayVector(
            {0},
            makeRowVector(
                {makeFlatVector<int32_t>({2, 1, 1, 3, 1}),
                 makeNullableFlatVector<std::string>(
                     {"a", "b", "a long string", std::nullopt, "a"}),
                 makeFlatVector<double>({3.0, 5.0, 9.0, 4.0, 1.0})})),
        aggregate(composite, makeArrayVector({0, 3}, rows), {set(0), add(1)}));
  }
  {
    // Without a nested key, retracting removes the rows that the generated
    // RecordEqualiser finds equal, which compares floating point fields with
    // ==, and the null rows.
    constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
    const auto rows = makeRowVector(
        {"k", "v", "d"},
        {makeFlatVector<int32_t>({1, 1, 1, 1, 0, 2, 1, 1, 1, 2}),
         makeNullableFlatVector<std::string>(
             {"a",
              "a",
              "a",
              "a",
              "",
              std::nullopt,
              "a",
              "a",
              "a",
              std::nullopt}),
         makeFlatVector<double>(
             {1.0, 1.0, kNaN, -0.0, 0.0, 2.0, 1.0, kNaN, 0.0, 2.0})},
        [](vector_size_t row) { return row == 4; });
    test::assertEqualVectors(
        makeArrayVector(
            {0},
            makeRowVector(
                {makeFlatVector<int32_t>({1}),
                 makeFlatVector<std::string>({"a"}),
                 makeFlatVector<double>({kNaN})})),
        aggregate(
            "nested_update",
            makeArrayVector({0, 6}, rows),
            {set(0), retract(1)}));
  }
  {
    // Without a nested key, merging concatenates the rows that are not null.
    const auto rows = makeRowVector(
        {"k", "v", "d"},
        {makeFlatVector<int32_t>({1, 0, 1}),
         makeFlatVector<std::string>({"a", "", "a"}),
         makeFlatVector<double>({1.0, 0.0, 1.0})},
        [](vector_size_t row) { return row == 1; });
    test::assertEqualVectors(
        makeArrayVector({0}, wrapInDictionary(makeIndices({0, 2}), rows)),
        aggregate(
            "nested_update", makeArrayVector({0, 2}, rows), {set(0), add(1)}));
  }
  {
    const auto rows = makeRowVector(
        {"k", "v", "d"},
        {makeFlatVector<int32_t>({1, 1}),
         makeFlatVector<std::string>({"a", "b"}),
         makeFlatVector<double>({1.0, 2.0})});
    const auto input = makeArrayVector({0, 1}, rows);
    // FieldAggregator.aggReversed merges the accumulator into the input.
    test::assertEqualVectors(
        makeArrayVector({0}, rows->slice(0, 1)),
        aggregate(keyed, input, {set(0), addReversed(1)}));
    test::assertEqualVectors(
        makeArrayVector({0}, rows->slice(1, 1)),
        aggregate(keyed, input, {set(0), add(1)}));
  }
  {
    // Merging or retracting a null array, or retracting from a null
    // accumulator, keeps the accumulator.
    const auto input = makeArrayVector(
        {0, 1},
        makeRowVector(
            {"k", "v", "d"},
            {makeFlatVector<int32_t>({1}),
             makeFlatVector<std::string>({"a"}),
             makeFlatVector<double>({1.0})}),
        /*nulls=*/{1});
    test::assertEqualVectors(
        input->slice(0, 1), aggregate(keyed, input, {set(0), add(1)}));
    test::assertEqualVectors(
        input->slice(0, 1), aggregate(keyed, input, {set(0), retract(1)}));
    test::assertEqualVectors(
        input->slice(1, 1), aggregate(keyed, input, {retract(0)}));
    test::assertEqualVectors(
        input->slice(1, 1), aggregate(keyed, input, {add(1)}));
  }
  {
    // Java writes a wide decimal by the bytes of BigInteger.toByteArray, one
    // byte for small values.
    const auto rows = makeRowVector(
        {"k", "v"},
        {makeFlatVector<int128_t>({5, 5}, DECIMAL(20, 2)),
         makeFlatVector<int32_t>({1, 2})});
    test::assertEqualVectors(
        makeArrayVector({0}, rows->slice(1, 1)),
        aggregate(keyed, makeArrayVector({0, 1}, rows), {set(0), add(1)}));
  }
}

// Velox writes the BinaryRows of nested keys as Paimon Java's generated
// projections do, and orders the Java HashMaps of nested functions by their
// hashes. Expected values are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, nestedKeys) {
  {
    // Every type that a key field can have. NaN, 0.0 and -0.0 are different
    // keys, as their bits differ.
    constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
    const std::string shortBinary{"\x01\x02\x03"};
    const std::string longBinary{"\x01\x02\x03\x04\x05\x06\x07\x08\x09"};
    const int128_t wideDecimal =
        -static_cast<int128_t>(12'345'678'901'234'567'890ULL);
    // Rows 0 to 4 of the accumulator, then rows 5 to 8 of the input.
    const auto rows = makeRowVector(
        {"b", "t", "s", "l", "f", "d", "bin", "dec", "sdec", "str", "v"},
        {makeNullableFlatVector<bool>(
             {true,
              false,
              std::nullopt,
              true,
              true,
              true,
              std::nullopt,
              false,
              true}),
         makeNullableFlatVector<int8_t>(
             {1, -1, std::nullopt, 1, 1, 1, std::nullopt, -1, 1}),
         makeNullableFlatVector<int16_t>(
             {2, -2, std::nullopt, 2, 2, 2, std::nullopt, -2, 2}),
         makeNullableFlatVector<int64_t>(
             {3, -3, std::nullopt, 3, 3, 3, std::nullopt, -3, 3}),
         makeNullableFlatVector<float>(
             {1.5f,
              -1.5f,
              std::nullopt,
              1.5f,
              1.5f,
              1.5f,
              std::nullopt,
              -1.5f,
              1.5f}),
         makeNullableFlatVector<double>(
             {2.5,
              -2.5,
              std::nullopt,
              kNaN,
              0.0,
              -0.0,
              std::nullopt,
              -2.5,
              kNaN}),
         makeNullableFlatVector<std::string>(
             {shortBinary,
              longBinary,
              std::nullopt,
              shortBinary,
              shortBinary,
              shortBinary,
              std::nullopt,
              longBinary,
              shortBinary},
             VARBINARY()),
         makeNullableFlatVector<int128_t>(
             {150,
              wideDecimal,
              std::nullopt,
              150,
              150,
              150,
              std::nullopt,
              wideDecimal,
              150},
             DECIMAL(20, 2)),
         makeNullableFlatVector<int64_t>(
             {150, -150, std::nullopt, 150, 150, 150, std::nullopt, -150, 150},
             DECIMAL(10, 2)),
         makeNullableFlatVector<std::string>(
             {"s",
              "a longer string",
              std::nullopt,
              "s",
              "s",
              "s",
              std::nullopt,
              "a longer string",
              "s"}),
         makeFlatVector<int32_t>({0, 1, 2, 3, 4, 5, 6, 7, 8})});
    auto aggregation = makeAggregation("nested_update");
    aggregation.nestedKey = {
        "b", "t", "s", "l", "f", "d", "bin", "dec", "sdec", "str"};
    test::assertEqualVectors(
        makeArrayVector(
            {0}, wrapInDictionary(makeIndices({6, 5, 7, 4, 0, 8}), rows)),
        aggregate(
            aggregation, makeArrayVector({0, 5}, rows), {set(0), add(1)}));
  }
  // The BinaryRows of these keys fall into one bin of 64, which turns into a
  // tree. Rows of the accumulator, then of the input, then of a retraction.
  const std::vector<int32_t> colliding{
      30, 182, 223, 270, 276, 322, 332, 380, 384, 399, 504, 542};
  std::vector<int32_t> keys;
  std::vector<int32_t> values;
  for (int32_t i = 0; i < 12; ++i) {
    keys.push_back(colliding[11 - i]);
    values.push_back(i);
  }
  keys.insert(keys.end(), {270, 5, 30, 542, 322, 332, 380});
  values.insert(values.end(), {100, 5, 0, 0, 0, 0, 0});
  const auto input = makeArrayVector(
      {0, 12, 14},
      makeRowVector(
          {"k", "v"},
          {makeFlatVector<int32_t>(keys), makeFlatVector<int32_t>(values)}));
  // Returns an array of the rows (k, v) of 'keys' and 'values'.
  const auto makeRows = [&](const std::vector<int32_t>& rowKeys,
                            const std::vector<int32_t>& rowValues) {
    return makeArrayVector(
        {0},
        makeRowVector(
            {makeFlatVector<int32_t>(rowKeys),
             makeFlatVector<int32_t>(rowValues)}));
  };
  auto nestedUpdate = makeAggregation("nested_update");
  nestedUpdate.nestedKey = {"k"};
  test::assertEqualVectors(
      makeRows(
          {504, 542, 399, 384, 30, 380, 332, 322, 276, 270, 223, 182, 5},
          {1, 0, 2, 3, 11, 4, 5, 6, 7, 100, 9, 10, 5}),
      aggregate(nestedUpdate, input, {set(0), add(1)}));
  test::assertEqualVectors(
      makeRows({504, 399, 384, 276, 270, 223, 182}, {1, 2, 3, 7, 8, 9, 10}),
      aggregate(nestedUpdate, input, {set(0), retract(2)}));
  auto nestedPartialUpdate = makeAggregation("nested_partial_update");
  nestedPartialUpdate.nestedKey = {"k"};
  test::assertEqualVectors(
      makeRows(
          {223, 270, 30, 276, 322, 332, 380, 384, 399, 504, 182, 542, 5},
          {9, 100, 11, 7, 6, 5, 4, 3, 2, 1, 10, 0, 5}),
      aggregate(nestedPartialUpdate, input, {set(0), add(1)}));
}

// Paimon Java's FieldNestedPartialUpdateAgg merges arrays of rows by nested
// key: each field of the row of a key takes the last non-null value. It builds
// a Java HashMap with computeIfAbsent, which unlike put inserts at the head of
// a bin, and grows the table before its next call rather than after an
// insert. Expected values are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, nestedPartialUpdate) {
  auto aggregation = makeAggregation("nested_partial_update");
  aggregation.nestedKey = {"k"};
  {
    // Rows of the accumulator, then of the input.
    const auto rows = makeRowVector(
        {"k", "a", "b"},
        {makeFlatVector<int32_t>({1, 2, 0, 3, 2, 1, 4, 3}),
         makeNullableFlatVector<std::string>(
             {"a",
              std::nullopt,
              "",
              "c",
              "b",
              std::nullopt,
              "d",
              std::nullopt}),
         makeNullableFlatVector<int32_t>(
             {1, 2, 0, std::nullopt, std::nullopt, 10, 4, 30})},
        [](vector_size_t row) { return row == 2; });
    const auto input = makeArrayVector({0, 4}, rows);
    test::assertEqualVectors(
        makeArrayVector(
            {0},
            makeRowVector(
                {makeFlatVector<int32_t>({3, 2, 1, 4}),
                 makeFlatVector<std::string>({"c", "b", "a", "d"}),
                 makeFlatVector<int32_t>({30, 2, 10, 4})})),
        aggregate(aggregation, input, {set(0), add(1)}));
    VELOX_ASSERT_USER_THROW(
        aggregate(aggregation, input, {set(0), retract(1)}),
        "Paimon aggregate function nested_partial_update cannot retract a row "
        "unless 'fields.c.ignore-retract' is true");
  }
  {
    // The 13th key grows a table of 16 bins after put, but before the next
    // call of computeIfAbsent, even for a key the table has.
    std::vector<int32_t> keys(13);
    std::iota(keys.begin(), keys.end(), 0);
    keys.push_back(0);
    std::vector<std::optional<int32_t>> values(keys.begin(), keys.end());
    values.back() = std::nullopt;
    const auto input = makeArrayVector(
        {0, 13, 13},
        makeRowVector(
            {"k", "v"},
            {makeFlatVector<int32_t>(keys),
             makeNullableFlatVector<int32_t>(values)}));
    // Returns an array of the rows (k, k) of 'rowKeys'.
    const auto makeRows = [&](const std::vector<int32_t>& rowKeys) {
      return makeArrayVector(
          {0},
          makeRowVector(
              {makeFlatVector<int32_t>(rowKeys),
               makeFlatVector<int32_t>(rowKeys)}));
    };
    test::assertEqualVectors(
        makeRows({3, 7, 2, 5, 1, 12, 9, 6, 10, 8, 4, 0, 11}),
        aggregate(aggregation, input, {set(0), add(1)}));
    test::assertEqualVectors(
        makeRows({3, 1, 12, 9, 8, 4, 11, 7, 2, 5, 6, 10, 0}),
        aggregate(aggregation, input, {set(0), add(2)}));
    auto nestedUpdate = makeAggregation("nested_update");
    nestedUpdate.nestedKey = {"k"};
    test::assertEqualVectors(
        makeRows({3, 1, 9, 12, 4, 8, 11, 7, 2, 5, 6, 10, 0}),
        aggregate(nestedUpdate, input, {set(0), add(1)}));
  }
  {
    // FieldAggregator.aggReversed merges the accumulator into the input, so
    // that the fields of the accumulator that are not null win.
    const auto input = makeArrayVector(
        {0, 1},
        makeRowVector(
            {"k", "a", "b"},
            {makeFlatVector<int32_t>({1, 1}),
             makeFlatVector<std::string>({"x", "y"}),
             makeNullableFlatVector<int32_t>({std::nullopt, 2})}));
    test::assertEqualVectors(
        makeArrayVector(
            {0},
            makeRowVector(
                {makeFlatVector<int32_t>({1}),
                 makeFlatVector<std::string>({"x"}),
                 makeFlatVector<int32_t>({2})})),
        aggregate(aggregation, input, {set(0), addReversed(1)}));
  }
  {
    // Merging into a null accumulator keeps the null rows of the input, and
    // merging a null keeps the accumulator.
    const auto input = makeArrayVector(
        {0, 2},
        makeRowVector(
            {"k", "a", "b"},
            {makeFlatVector<int32_t>({1, 0}),
             makeFlatVector<std::string>({"x", ""}),
             makeFlatVector<int32_t>({1, 0})},
            [](vector_size_t row) { return row == 1; }),
        /*nulls=*/{1});
    test::assertEqualVectors(
        input->slice(0, 1), aggregate(aggregation, input, {add(0)}));
    test::assertEqualVectors(
        input->slice(0, 1), aggregate(aggregation, input, {set(0), add(1)}));
    test::assertEqualVectors(
        input->slice(1, 1), aggregate(aggregation, input, {add(1)}));
  }
}

// rbm32 and rbm64 OR the bitmaps of a key with PaimonRoaringBitmap, which
// PaimonRoaringBitmapTest tests. Expected bytes are Paimon Java 1.4.1's.
TEST_F(PaimonFieldAggregatorTest, roaringBitmaps) {
  struct TestParam {
    std::string function;
    std::string accumulator;
    std::string input;
    std::string expected;
    // Expected bytes of addReversed.
    std::string expectedReversed;

    std::string debugString() const {
      return function;
    }
  };
  const std::vector<TestParam> testSettings{
      // {0, 1, 2} ORed with {10}: an array stays an array.
      {"rbm32",
       "3a300000010000000000020010000000000001000200",
       "3a3000000100000000000000100000000a00",
       "3a3000000100000000000300100000000000010002000a00",
       "3a3000000100000000000300100000000000010002000a00"},
      // A new key goes into the tree and the store of the accumulator.
      {"rbm64",
       "01010000000000000004000000000000000000000000000000000001000000fe"
       "01000000010201000000010001000000000000000000000000000000",
       "01010000000000000004000000000001000000000000000000000001000000fe"
       "01000000010201000000000001000000000000000000000000000000",
       "0102000000000000000002000200000000010004000000000000000000000000"
       "000000000004000000000001000000010000000000000001000000fe02000000"
       "0102010000000100010201000000000002000000000000000000000001000000",
       "0102000000000000000002000200000000010004000000000000000000010000"
       "000000000004000000000001000000000000000000000001000000fe02000000"
       "0102010000000000010201000000010002000000000000000000000001000000"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto input = makeFlatVector<std::string>(
        {folly::unhexlify(testData.accumulator),
         folly::unhexlify(testData.input)},
        VARBINARY());
    test::assertEqualVectors(
        makeFlatVector<std::string>(
            {folly::unhexlify(testData.expected)}, VARBINARY()),
        aggregate(testData.function, input, {add(0), add(1)}));
    // FieldAggregator.aggReversed ORs the accumulator into the input.
    test::assertEqualVectors(
        makeFlatVector<std::string>(
            {folly::unhexlify(testData.expectedReversed)}, VARBINARY()),
        aggregate(testData.function, input, {add(0), addReversed(1)}));
  }
}

// A null bitmap keeps the other as it is, and rbm32 and rbm64 cannot retract.
TEST_F(PaimonFieldAggregatorTest, roaringBitmapNullsAndRetract) {
  // A bitmap of {1} that Java would write with an offset header: a merge
  // would rewrite it.
  const auto bitmap = folly::unhexlify("3a3000000100000000000000100000000100");
  for (const std::string function : {"rbm32", "rbm64"}) {
    SCOPED_TRACE(function);
    const auto input = makeNullableFlatVector<std::string>(
        {std::nullopt, bitmap}, VARBINARY());
    test::assertEqualVectors(
        makeFlatVector<std::string>({bitmap}, VARBINARY()),
        aggregate(function, input, {add(0), add(1)}));
    test::assertEqualVectors(
        makeFlatVector<std::string>({bitmap}, VARBINARY()),
        aggregate(function, input, {add(1), add(0)}));
    test::assertEqualVectors(
        makeNullableFlatVector<std::string>({std::nullopt}, VARBINARY()),
        aggregate(function, input, {add(0)}));
    VELOX_ASSERT_USER_THROW(
        aggregate(function, input, {add(1), retract(1)}),
        fmt::format(
            "Paimon aggregate function {} cannot retract a row unless "
            "'fields.c.ignore-retract' is true",
            function));
  }
}

// A bitmap that is not a bitmap fails with the error of the bitmap, and one
// that ends early fails in the stream that reads it.
TEST_F(PaimonFieldAggregatorTest, roaringBitmapErrors) {
  struct TestParam {
    std::string function;
    // A valid bitmap of the function.
    std::string valid;
    // A bitmap that Java fails to deserialize.
    std::string invalid;
    std::string expectedError;

    std::string debugString() const {
      return function;
    }
  };
  const std::vector<TestParam> testSettings{
      {"rbm32",
       "3a3000000100000000000000100000000100",
       "00000000",
       "Unknown cookie: 0"},
      {"rbm64",
       "01010000000000000004000000000000000000000000000000000001000000fe01"
       "000000010201000000010001000000000000000000000000000000",
       "01010000000000000009000000",
       "Unknown node type: 9"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto input = makeFlatVector<std::string>(
        {folly::unhexlify(testData.valid),
         folly::unhexlify(testData.invalid),
         ""},
        VARBINARY());
    VELOX_ASSERT_USER_THROW(
        aggregate(testData.function, input, {add(0), add(1)}),
        testData.expectedError);
    VELOX_ASSERT_RUNTIME_THROW(
        aggregate(testData.function, input, {add(0), add(2)}),
        "Reading past end of BufferInputStream");
  }
}

// FieldHllSketchAgg and FieldThetaSketchAgg union sketches with
// HllSketchUtil.union and ThetaSketch.union, which PaimonHllSketchTest and
// PaimonThetaSketchTest cover. A null sketch keeps the other as it is, and
// neither function can retract.
TEST_F(PaimonFieldAggregatorTest, sketches) {
  struct TestParam {
    std::string function;
    std::string sketch;
    std::string otherSketch;
    std::string expectedUnion;
    std::string invalidSketch;
    std::string expectedError;

    std::string debugString() const {
      return function;
    }
  };
  const std::vector<TestParam> testSettings{
      // Sketches of 1 and of 2, and a sketch of the seed 123.
      {"theta_sketch",
       "01030300003acc9315f97dcbbd86a105",
       "01030300003acc93c397fc1281709d1e",
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "02030300001ab605020000000000803feaf5478c5a546d1c64347bf08ad17b73",
       "Incompatible Seed Hashes. 93cc, 5b6"},
      // Sketches of 1 and of 2, and a sketch of 123 whose lgK is 22.
      {"hll_sketch",
       "0201070c030801002bf2fb06",
       "0201070c03080100862ff90d",
       "0201070c03080200862ff90d2bf2fb06",
       "0201071603080100c3b03804",
       "Log K must be between 4 and 21, inclusive: 22"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto sketch = folly::unhexlify(testData.sketch);
    const auto input = makeNullableFlatVector<std::string>(
        {sketch,
         folly::unhexlify(testData.otherSketch),
         std::nullopt,
         folly::unhexlify(testData.invalidSketch)},
        VARBINARY());
    const auto expectedUnion = makeFlatVector<std::string>(
        {folly::unhexlify(testData.expectedUnion)}, VARBINARY());
    test::assertEqualVectors(
        expectedUnion, aggregate(testData.function, input, {add(0), add(1)}));
    test::assertEqualVectors(
        expectedUnion,
        aggregate(testData.function, input, {set(1), addReversed(0)}));
    const auto expectedSketch =
        makeFlatVector<std::string>({sketch}, VARBINARY());
    test::assertEqualVectors(
        expectedSketch,
        aggregate(testData.function, input, {add(2), add(0), add(2)}));
    test::assertEqualVectors(
        expectedSketch,
        aggregate(testData.function, input, {add(2), addReversed(0)}));
    test::assertEqualVectors(
        makeNullableFlatVector<std::string>({std::nullopt}, VARBINARY()),
        aggregate(testData.function, input, {add(2)}));
    test::assertEqualVectors(
        expectedSketch,
        aggregate(
            testData.function,
            input,
            {add(0), retract(1)},
            /*ignoreRetract=*/true));
    VELOX_ASSERT_USER_THROW(
        aggregate(testData.function, input, {add(0), retract(1)}),
        fmt::format(
            "Paimon aggregate function {} cannot retract a row unless "
            "'fields.c.ignore-retract' is true",
            testData.function));
    VELOX_ASSERT_USER_THROW(
        aggregate(testData.function, input, {add(0), add(3)}),
        testData.expectedError);
  }
}

TEST_F(PaimonFieldAggregatorTest, unsupported) {
  VELOX_ASSERT_USER_THROW(
      PaimonFieldAggregator::create(makeAggregation("Sum"), "c", BIGINT()),
      "Unknown Paimon aggregate function: Sum");
  struct TestParam {
    std::string function;
    TypePtr type;

    std::string debugString() const {
      return fmt::format("function {}, type {}", function, type->toString());
    }
  };
  const std::vector<TestParam> testSettings{
      {"sum", VARCHAR()},
      {"sum", DATE()},
      {"sum", BOOLEAN()},
      {"sum", VARBINARY()},
      {"sum", HUGEINT()},
      {"sum", MAP(BIGINT(), BIGINT())},
      {"sum", UNKNOWN()},
      {"sum", OPAQUE<int>()},
      {"sum", FUNCTION({BIGINT()}, BIGINT())},
      {"product", TIMESTAMP()},
      {"product", ARRAY(BIGINT())},
      {"product", ROW("a", BIGINT())},
      {"bool_and", BIGINT()},
      {"bool_or", VARCHAR()},
      {"min", BOOLEAN()},
      {"max", ARRAY(BIGINT())},
      {"min", ROW("a", BIGINT())},
      {"min", MAP(BIGINT(), BIGINT())},
      {"max", UNKNOWN()},
      {"min", OPAQUE<int>()},
      {"max", FUNCTION({BIGINT()}, BIGINT())},
      {"listagg", VARBINARY()},
      {"collect", BIGINT()},
      {"merge_map", ARRAY(BIGINT())},
      {"merge_map_with_keytime", ARRAY(BIGINT())},
      {"merge_map_with_keytime", MAP(BIGINT(), BIGINT())},
      {"merge_map_with_keytime", MAP(BIGINT(), ROW("a", VARCHAR()))},
      {"nested_update", MAP(BIGINT(), ROW("a", VARCHAR()))},
      {"nested_update", ARRAY(BIGINT())},
      {"rbm32", BIGINT()},
      {"rbm64", VARCHAR()},
      {"hll_sketch", VARCHAR()},
      {"theta_sketch", BIGINT()},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    VELOX_ASSERT_USER_THROW(
        PaimonFieldAggregator::create(
            makeAggregation(testData.function), "c", testData.type),
        fmt::format(
            "Paimon aggregate function {} does not support the type of "
            "column c: {}",
            testData.function,
            testData.type->toString()));
  }
  {
    auto aggregation = makeAggregation("nested_partial_update");
    const auto type = ARRAY(ROW("k", INTEGER()));
    VELOX_ASSERT_USER_THROW(
        PaimonFieldAggregator::create(aggregation, "c", type),
        "Paimon aggregate function nested_partial_update needs the option "
        "'fields.c.nested-key'");
    aggregation.nestedKey = {"x"};
    VELOX_ASSERT_USER_THROW(
        PaimonFieldAggregator::create(aggregation, "c", type),
        "Paimon aggregate function nested_partial_update names an unknown "
        "nested key field of column c: x");
  }
  {
    // Java writes a timestamp in a BinaryRow by its precision, which Velox
    // types do not have, and nested values in layouts that Velox does not
    // write.
    auto aggregation = makeAggregation("nested_update");
    aggregation.nestedKey = {"k"};
    const std::vector<TypePtr> keyTypes{
        TIMESTAMP(),
        ARRAY(INTEGER()),
        MAP(INTEGER(), INTEGER()),
        ROW("x", INTEGER()),
    };
    for (const auto& keyType : keyTypes) {
      SCOPED_TRACE(keyType->toString());
      VELOX_ASSERT_THROW(
          PaimonFieldAggregator::create(
              aggregation, "c", ARRAY(ROW("k", keyType))),
          fmt::format(
              "Paimon merge-on-read does not support nested key fields of "
              "type {} for aggregate function nested_update: k",
              keyType->toString()));
    }
  }
  {
    auto aggregation = makeAggregation("merge_map_with_keytime");
    aggregation.tsField = "x";
    VELOX_ASSERT_USER_THROW(
        PaimonFieldAggregator::create(
            aggregation, "c", MAP(BIGINT(), ROW({"a", "b"}, VARCHAR()))),
        "Paimon aggregate function merge_map_with_keytime names an unknown "
        "timestamp field of column c: x");
  }
}

} // namespace
} // namespace facebook::velox::connector::paimon
