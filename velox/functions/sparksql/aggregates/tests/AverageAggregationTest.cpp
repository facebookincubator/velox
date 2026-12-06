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
#include <functional>

#include <folly/init/Init.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/HashAggregationStatNames.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/aggregates/Register.h"
#include "velox/type/DecimalUtil.h"

using namespace facebook::velox::exec::test;
using namespace facebook::velox::functions::aggregate::test;
using facebook::velox::functions::sparksql::SparkQueryConfig;

namespace facebook::velox::functions::aggregate::sparksql::test {

namespace {

class AverageAggregationTest : public AggregationTestBase {
 protected:
  void SetUp() override {
    AggregationTestBase::SetUp();
    registerAggregateFunctions("spark_", true);
  }

  void testGlobalAverage(
      const std::vector<RowVectorPtr>& input,
      const std::vector<RowVectorPtr>& expected,
      const std::vector<TypePtr>& argTypes) {
    AggregationTester(*this)
        .inputs(input)
        .aggregates({"spark_avg(c0)"})
        .assertResults(expected);
  }

  // Runs the global average with ANSI mode on, including the plans that end
  // with the '_merge' companion.
  void testGlobalAverageAnsi(
      const RowVectorPtr& input,
      const RowVectorPtr& expected) {
    AggregationTester(*this)
        .inputs(input)
        .aggregates({"spark_avg(c0)"})
        .config(kAnsiEnabled, "true")
        .withCompanion(CompanionPlans::kMergeOnly)
        .assertResults(expected);
  }

  // Checks that the global average fails on overflow with ANSI mode on, in
  // every plan shape: single, partial + final, intermediate, abandoned
  // partial, local exchange and streaming.
  void testGlobalAverageOverflowAnsi(const RowVectorPtr& input) {
    AggregationTester(*this)
        .inputs(input)
        .aggregates({"spark_avg(c0)"})
        .config(kAnsiEnabled, "true")
        .assertError("Decimal overflow in average");
  }

  static inline const std::string kAnsiEnabled{
      SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled)};

  core::PlanNodePtr createMergeExtractDecimal(
      const RowVectorPtr& intermediateInput,
      const TypePtr& intermediateType,
      const TypePtr& resultType) {
    core::AggregationNode::Aggregate avgAggregate;
    avgAggregate.call = std::make_shared<core::CallTypedExpr>(
        resultType,
        "spark_avg_merge_extract_DECIMAL",
        std::vector<core::TypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(
                intermediateType, "c0")});
    avgAggregate.rawInputTypes = {intermediateType};

    return PlanBuilder()
        .values(intermediateInput)
        .addNode(
            [&](const core::PlanNodeId& id, const core::PlanNodePtr& source) {
              return std::make_shared<core::AggregationNode>(
                  id,
                  core::AggregationNode::Step::kSingle,
                  std::vector<core::FieldAccessTypedExprPtr>{},
                  std::vector<core::FieldAccessTypedExprPtr>{},
                  std::vector<std::string>{"c0"},
                  std::vector{avgAggregate},
                  /*ignoreNullKeys=*/false,
                  /*noGroupsSpanBatches=*/false,
                  source);
            })
        .planNode();
  }
};

TEST_F(AverageAggregationTest, avgAllNulls) {
  const vector_size_t size = 1'000;
  // Have two row vectors a least as it triggers different code paths.
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({
          makeAllNullFlatVector<int64_t>(size),
      }),
      makeRowVector({
          makeAllNullFlatVector<int64_t>(size),
      }),
  };
  AggregationTester(*this)
      .inputs(vectors)
      .aggregates({"spark_avg(c0)"})
      .assertResults("SELECT NULL");

  auto plan = PlanBuilder()
                  .values(vectors)
                  .partialAggregation({}, {"spark_avg(c0)"})
                  .planNode();
  assertQuery(plan, "SELECT row(0, 0)");

  // Average with grouping key.
  // Have at least two row vectors as it triggers different code paths.
  vectors = {
      makeRowVector({
          makeNullableFlatVector<int64_t>({0, 1, 2, 0, 1, 2, 0, 1, 2, 0}),
          makeNullableFlatVector<int64_t>(
              {std::nullopt,
               std::nullopt,
               2,
               std::nullopt,
               10,
               9,
               std::nullopt,
               25,
               12,
               std::nullopt}),
      }),
      makeRowVector({
          makeNullableFlatVector<int64_t>({0, 1, 2, 0, 1, 2, 0, 1, 2, 0}),
          makeNullableFlatVector<int64_t>(
              {std::nullopt,
               10,
               20,
               std::nullopt,
               std::nullopt,
               25,
               std::nullopt,
               16,
               21,
               std::nullopt}),
      }),
  };
  createDuckDbTable(vectors);
  AggregationTester(*this)
      .inputs(vectors)
      .groupBy({"c0"})
      .aggregates({"spark_avg(c1)"})
      .withCompanion()
      .assertResults("SELECT c0, avg(c1) FROM tmp GROUP BY c0");

  plan = PlanBuilder()
             .values(vectors)
             .partialAggregation({"c0"}, {"spark_avg(c1)"})
             .planNode();
  auto expected = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>({0, 1, 2}),
          makeRowVector(
              {"sum", "count"},
              {
                  makeFlatVector<double>({0, 61, 89}),
                  makeFlatVector<int64_t>({0, 4, 6}),
              }),
      });
  assertQuery(plan, expected);
}

TEST_F(AverageAggregationTest, avgTinyint) {
  // Spark avg accepts every numeric type and sums TINYINT as DOUBLE like the
  // other integers.
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({
          makeFlatVector<int64_t>({0, 1, 2, 0, 1, 2, 0, 1}),
          makeNullableFlatVector<int8_t>(
              {127, -128, std::nullopt, 127, -128, std::nullopt, 1, 5}),
      }),
      makeRowVector({
          makeFlatVector<int64_t>({0, 1, 2, 0, 1, 2, 0, 1}),
          makeNullableFlatVector<int8_t>(
              {127, -128, std::nullopt, 127, 0, std::nullopt, -1, 3}),
      }),
  };
  createDuckDbTable(vectors);

  AggregationTester(*this)
      .inputs(vectors)
      .aggregates({"spark_avg(c1)"})
      .withCompanion()
      .assertResults("SELECT avg(c1) FROM tmp");

  AggregationTester(*this)
      .inputs(vectors)
      .groupBy({"c0"})
      .aggregates({"spark_avg(c1)"})
      .withCompanion()
      .assertResults("SELECT c0, avg(c1) FROM tmp GROUP BY c0");

  auto plan = PlanBuilder()
                  .values(vectors)
                  .window({"spark_avg(c1) over (partition by c0)"})
                  .planNode();
  assertQuery(plan, "SELECT c0, c1, avg(c1) OVER (PARTITION BY c0) FROM tmp");
}

TEST_F(AverageAggregationTest, avgDecimal) {
  const int64_t kRescale = DecimalUtil::kPowersOfTen[4];
  // Short decimal aggregation.
  auto shortDecimal = makeNullableFlatVector<int64_t>(
      {1'000, 2'000, 3'000, 4'000, 5'000, std::nullopt}, DECIMAL(12, 1));
  auto shortDecimalInput = makeRowVector({shortDecimal});
  auto shortDecimalExpected = makeRowVector(
      {makeConstant<int64_t>(3'000 * kRescale, 1, DECIMAL(16, 5))});
  AggregationTester(*this)
      .inputs(shortDecimalInput)
      .aggregates({"spark_avg(c0)"})
      .withCompanion(CompanionPlans::kMergeOnly)
      .assertResults(shortDecimalExpected);
  // ANSI mode does not change the result of a sum that does not overflow.
  testGlobalAverageAnsi(shortDecimalInput, shortDecimalExpected);

  // Long decimal aggregation.
  auto longDecimalInput = makeRowVector({makeNullableFlatVector<int128_t>(
      {HugeInt::build(10, 100),
       HugeInt::build(10, 200),
       HugeInt::build(10, 300),
       HugeInt::build(10, 400),
       HugeInt::build(10, 500),
       std::nullopt},
      DECIMAL(23, 4))});
  auto longDecimalExpected = makeRowVector({makeConstant<int128_t>(
      HugeInt::build(10, 300) * kRescale, 1, DECIMAL(27, 8))});
  AggregationTester(*this)
      .inputs(longDecimalInput)
      .aggregates({"spark_avg(c0)"})
      .withCompanion(CompanionPlans::kMergeOnly)
      .assertResults(longDecimalExpected);
  testGlobalAverageAnsi(longDecimalInput, longDecimalExpected);

  // The total sum overflows the max int128_t limit.
  std::vector<int128_t> rawVector;
  auto nullExpected = makeRowVector({makeNullableFlatVector(
      std::vector<std::optional<int128_t>>{std::nullopt}, DECIMAL(38, 4))});
  for (int i = 0; i < 10; ++i) {
    rawVector.push_back(DecimalUtil::kLongDecimalMax);
  }
  auto overflowInput =
      makeRowVector({makeFlatVector<int128_t>(rawVector, DECIMAL(38, 0))});
  testGlobalAverage({overflowInput}, {nullExpected}, {DECIMAL(38, 4)});
  testGlobalAverageOverflowAnsi(overflowInput);

  // The total sum underflows the min int128_t limit.
  rawVector.clear();
  for (int i = 0; i < 10; ++i) {
    rawVector.push_back(DecimalUtil::kLongDecimalMin);
  }
  auto underflowInput =
      makeRowVector({makeFlatVector<int128_t>(rawVector, DECIMAL(38, 0))});
  testGlobalAverage({underflowInput}, {nullExpected}, {DECIMAL(38, 4)});
  testGlobalAverageOverflowAnsi(underflowInput);

  // Test constant vector.
  testGlobalAverage(
      {makeRowVector({makeConstant<int64_t>(100, 10, DECIMAL(12, 2))})},
      {makeRowVector(
          {makeConstant<int64_t>(100 * kRescale, 1, DECIMAL(16, 6))})},
      {DECIMAL(10, 2)});
  auto newSize = shortDecimal->size() * 2;
  auto indices = makeIndices(newSize, [&](int row) { return row / 2; });
  auto dictVector = wrapInDictionary(indices, newSize, shortDecimal);
  testGlobalAverage(
      {makeRowVector({dictVector})}, {shortDecimalExpected}, {DECIMAL(12, 1)});

  // Decimal average aggregation with multiple groups.
  auto inputRows = {
      makeRowVector(
          {makeNullableFlatVector<int32_t>({1, 1}),
           makeFlatVector<int64_t>({37220, 53450}, DECIMAL(15, 2))}),
      makeRowVector(
          {makeNullableFlatVector<int32_t>({2, 2}),
           makeFlatVector<int64_t>({10410, 9250}, DECIMAL(15, 2))}),
      makeRowVector(
          {makeNullableFlatVector<int32_t>({3, 3}),
           makeFlatVector<int64_t>({-12783, 0}, DECIMAL(15, 2))}),
      makeRowVector(
          {makeNullableFlatVector<int32_t>({1, 2}),
           makeFlatVector<int64_t>({23178, 41093}, DECIMAL(15, 2))}),
      makeRowVector(
          {makeNullableFlatVector<int32_t>({2, 3}),
           makeFlatVector<int64_t>({-10023, 5290}, DECIMAL(15, 2))}),
  };
  auto expectedResult = {
      makeRowVector(
          {makeNullableFlatVector<int32_t>({1}),
           makeFlatVector(std::vector<int128_t>{379493333}, DECIMAL(19, 6))}),
      makeRowVector(
          {makeNullableFlatVector<int32_t>({2}),
           makeFlatVector(std::vector<int128_t>{126825000}, DECIMAL(19, 6))}),
      makeRowVector(
          {makeNullableFlatVector<int32_t>({3}),
           makeFlatVector(std::vector<int128_t>{-24976667}, DECIMAL(19, 6))})};
  AggregationTester(*this)
      .inputs(inputRows)
      .groupBy({"c0"})
      .aggregates({"spark_avg(c1)"})
      .assertResults(expectedResult);

  // dividePrecision greater than resultScale in computeFinalResult.
  auto valueA = HugeInt::parse("11999999998800000000");
  auto valueB = HugeInt::parse("12000000000000000000");
  auto longDecimalInputRows = {makeRowVector(
      {makeNullableFlatVector<int32_t>({1, 1, 1, 1, 1, 1, 1}),
       makeFlatVector<int128_t>(
           {valueA, valueA, valueA, valueB, valueB, valueB, valueB},
           DECIMAL(38, 18))})};

  auto longDecimalExpectedResult = {makeRowVector(
      {makeNullableFlatVector<int32_t>({1}),
       makeFlatVector(
           std::vector<int128_t>{HugeInt::parse("119999999994857142857143")},
           DECIMAL(38, 22))})};

  AggregationTester(*this)
      .inputs(longDecimalInputRows)
      .groupBy({"c0"})
      .aggregates({"spark_avg(c1)"})
      .assertResults(longDecimalExpectedResult);
}

TEST_F(AverageAggregationTest, avgDecimalWithMultipleRowVectors) {
  const int64_t kRescale = DecimalUtil::kPowersOfTen[4];
  auto inputRows = {
      makeRowVector({makeFlatVector<int128_t>({100, 200}, DECIMAL(28, 2))}),
      makeRowVector({makeFlatVector<int128_t>({300, 400}, DECIMAL(28, 2))}),
      makeRowVector({makeFlatVector<int128_t>({500, 600}, DECIMAL(28, 2))}),
  };
  auto expectedResult = {makeRowVector(
      {makeFlatVector(std::vector<int128_t>{350 * kRescale}, DECIMAL(32, 6))})};
  testGlobalAverage(inputRows, expectedResult, {DECIMAL(28, 2)});
}

TEST_F(AverageAggregationTest, avgDecimalEmptyInput) {
  auto inputRows = {
      makeRowVector({makeFlatVector<int128_t>({}, DECIMAL(28, 2))}),
  };
  auto expectedResult = {makeRowVector({makeNullableFlatVector(
      std::vector<std::optional<int128_t>>{std::nullopt}, DECIMAL(32, 6))})};
  testGlobalAverage(inputRows, expectedResult, {DECIMAL(28, 2)});
}

TEST_F(AverageAggregationTest, avgDecimalZeroCount) {
  auto intermediateInput = makeRowVector({makeRowVector(
      {makeFlatVector<int128_t>(std::vector<int128_t>{0, 0, 0}, DECIMAL(22, 1)),
       makeFlatVector<int64_t>(std::vector<int64_t>{0, 0, 0})})});

  auto plan = createMergeExtractDecimal(
      intermediateInput, ROW({DECIMAL(22, 1), BIGINT()}), DECIMAL(16, 5));

  auto expected = makeRowVector({makeNullableFlatVector<int64_t>(
      std::vector<std::optional<int64_t>>{std::nullopt}, DECIMAL(16, 5))});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(AverageAggregationTest, avgDecimalCompanionPartial) {
  std::vector<int64_t> shortDecimalRawVector;
  int128_t sum = 0;
  for (int i = 0; i < 100; ++i) {
    shortDecimalRawVector.emplace_back(i * 1000);
    sum += i * 1000;
  }

  auto input = makeRowVector(
      {makeFlatVector<int64_t>(shortDecimalRawVector, DECIMAL(12, 1))});
  auto plan = PlanBuilder()
                  .values(input)
                  .singleAggregation({}, {"spark_avg_partial(c0)"})
                  .planNode();
  const std::vector<int128_t> sumVector = {sum};
  const std::vector<int64_t> count = {100};
  const auto expected = makeRowVector({makeRowVector(
      {makeFlatVector<int128_t>(sumVector, DECIMAL(22, 1)),
       makeFlatVector<int64_t>(count)})});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(AverageAggregationTest, avgDecimalCompanionMerge) {
  auto intermediateInput = makeRowVector({makeRowVector(
      {makeFlatVector<int128_t>(
           std::vector<int128_t>{1000, 2000, 3000}, DECIMAL(22, 1)),
       makeFlatVector<int64_t>(std::vector<int64_t>{10, 10, 10})})});

  auto plan = PlanBuilder()
                  .values(intermediateInput)
                  .singleAggregation({}, {"spark_avg_merge(c0)"})
                  .planNode();
  auto expected = makeRowVector({makeRowVector(
      {makeFlatVector<int128_t>(std::vector<int128_t>{6000}, DECIMAL(22, 1)),
       makeFlatVector<int64_t>(std::vector<int64_t>{30})})});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(AverageAggregationTest, avgDecimalCompanionMergeExtract) {
  auto intermediateInput = makeRowVector({makeRowVector(
      {makeFlatVector<int128_t>(
           std::vector<int128_t>{1000, 2000, 3000}, DECIMAL(22, 1)),
       makeFlatVector<int64_t>(std::vector<int64_t>{10, 10, 10})})});

  // Intermediate sum type is DECIMAL(22, 1), so the input type is
  // DECIMAL(22-10,1)=DECIMAL(12,1), and the result type is
  // DECIMAL(12+4,1+4)=DECIMAL(16,5)
  auto plan = createMergeExtractDecimal(
      intermediateInput, ROW({DECIMAL(22, 1), BIGINT()}), DECIMAL(16, 5));

  auto expected = makeRowVector(
      {makeFlatVector<int64_t>(std::vector<int64_t>{2000000}, DECIMAL(16, 5))});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(AverageAggregationTest, abandonPartialAggregation) {
  constexpr vector_size_t kBatchSize = 100;
  std::vector<RowVectorPtr> data;
  for (auto batch = 0; batch < 3; ++batch) {
    data.push_back(makeRowVector(
        {"k", "i", "d", "b", "v", "m"},
        {makeFlatVector<int64_t>(
             kBatchSize, [&](auto row) { return batch * kBatchSize + row; }),
         makeFlatVector<int32_t>(
             kBatchSize,
             std::identity{},
             [](auto row) { return row % 5 == 0; }),
         makeFlatVector<double>(
             kBatchSize,
             std::identity{},
             [](auto row) { return row % 7 == 0; }),
         makeFlatIdentityVector<int64_t>(kBatchSize),
         makeFlatIdentityVector<double>(kBatchSize),
         makeFlatVector<bool>(
             kBatchSize, [](auto row) { return row % 3 != 0; })}));
  }
  createDuckDbTable(data);

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"spark_avg(i)", "spark_avg(d)"})
      .withCompanion()
      .assertResults("SELECT avg(i), avg(d) FROM tmp");

  core::PlanNodeId partialNodeId;
  auto plan = PlanBuilder()
                  .values(data)
                  .partialAggregation(
                      {"k"}, {"spark_avg(i)", "spark_avg(d)"}, {"m", "m"})
                  .capturePlanNodeId(partialNodeId)
                  .finalAggregation()
                  .planNode();
  auto task =
      AssertQueryBuilder(plan, duckDbQueryRunner_)
          .maxDrivers(1)
          .config(core::QueryConfig::kAbandonPartialAggregationMinRows, 1)
          .config(core::QueryConfig::kAbandonPartialAggregationMinPct, 0)
          .assertResults(
              "SELECT k, avg(i) FILTER (WHERE m), "
              "avg(d) FILTER (WHERE m) FROM tmp GROUP BY k");

  const auto stats =
      exec::PlanNodeStats::extract(task->taskStats(), partialNodeId);
  EXPECT_LT(
      0,
      stats.customSum(
          exec::HashAggregationStatNames::kAbandonedPartialAggregationRows));
  EXPECT_GT(
      stats.customSum(
          exec::HashAggregationStatNames::kToIntermediateFastPathCalls),
      0);

  // Exercise the all-selected, non-null fast paths for different and matching
  // input and accumulator types, respectively.
  core::PlanNodeId fastPartialNodeId;
  plan = PlanBuilder()
             .values(data)
             .partialAggregation({"k"}, {"spark_avg(b)", "spark_avg(v)"})
             .capturePlanNodeId(fastPartialNodeId)
             .finalAggregation()
             .planNode();
  task = AssertQueryBuilder(plan, duckDbQueryRunner_)
             .maxDrivers(1)
             .config(core::QueryConfig::kAbandonPartialAggregationMinRows, 1)
             .config(core::QueryConfig::kAbandonPartialAggregationMinPct, 0)
             .assertResults("SELECT k, avg(b), avg(v) FROM tmp GROUP BY k");

  EXPECT_GE(
      exec::PlanNodeStats::extract(task->taskStats(), fastPartialNodeId)
          .customSum(
              exec::HashAggregationStatNames::kToIntermediateFastPathCalls),
      2);
}

// With ANSI mode on, a partial step does not fail on overflow. It emits a
// NULL sum, as Spark does, so the final step decides.
TEST_F(AverageAggregationTest, avgDecimalOverflowPartialAnsi) {
  std::vector<int128_t> rawVector;
  for (int i = 0; i < 10; ++i) {
    rawVector.push_back(DecimalUtil::kLongDecimalMax);
  }
  auto input =
      makeRowVector({makeFlatVector<int128_t>(rawVector, DECIMAL(38, 0))});
  auto plan = PlanBuilder()
                  .values({input})
                  .partialAggregation({}, {"spark_avg(c0)"})
                  .planNode();
  auto expected = makeRowVector({makeRowVector(
      {makeNullableFlatVector<int128_t>({std::nullopt}, DECIMAL(38, 0)),
       makeFlatVector<int64_t>(std::vector<int64_t>{10})})});
  AssertQueryBuilder(plan).config(kAnsiEnabled, "true").assertResults(expected);
}

// The '_merge_extract' step decides on overflow like the final step: with ANSI
// mode on, a NULL sum from an overflowed partial step is an error, and with it
// off the result is NULL.
TEST_F(AverageAggregationTest, avgDecimalCompanionMergeExtractAnsi) {
  auto intermediateInput = makeRowVector({makeRowVector(
      {makeNullableFlatVector<int128_t>({std::nullopt}, DECIMAL(38, 0)),
       makeFlatVector<int64_t>(std::vector<int64_t>{10})})});
  auto plan = createMergeExtractDecimal(
      intermediateInput, ROW({DECIMAL(38, 0), BIGINT()}), DECIMAL(38, 4));

  AssertQueryBuilder(plan).assertResults(makeRowVector(
      {makeNullableFlatVector<int128_t>({std::nullopt}, DECIMAL(38, 4))}));
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).config(kAnsiEnabled, "true").copyResults(pool()),
      "Decimal overflow in average");
}

// With ANSI mode on, an overflow in one group fails the query. With it off,
// only that group is NULL.
TEST_F(AverageAggregationTest, avgDecimalOverflowOneGroupAnsi) {
  std::vector<int128_t> values;
  std::vector<int32_t> keys;
  for (int i = 0; i < 10; ++i) {
    values.push_back(DecimalUtil::kLongDecimalMax);
    keys.push_back(1);
    values.push_back(HugeInt::build(10, 100));
    keys.push_back(2);
  }
  auto input = makeRowVector(
      {makeFlatVector<int128_t>(values, DECIMAL(38, 0)),
       makeFlatVector<int32_t>(keys)});

  auto expected = makeRowVector(
      {makeFlatVector<int32_t>({1, 2}),
       makeNullableFlatVector<int128_t>(
           {std::nullopt,
            HugeInt::build(10, 100) * DecimalUtil::kPowersOfTen[4]},
           DECIMAL(38, 4))});
  AggregationTester(*this)
      .inputs(input)
      .groupBy({"c1"})
      .aggregates({"spark_avg(c0)"})
      .assertResults(expected);

  AggregationTester(*this)
      .inputs(input)
      .groupBy({"c1"})
      .aggregates({"spark_avg(c0)"})
      .config(kAnsiEnabled, "true")
      .assertError("Decimal overflow in average");
}

} // namespace
} // namespace facebook::velox::functions::aggregate::sparksql::test
