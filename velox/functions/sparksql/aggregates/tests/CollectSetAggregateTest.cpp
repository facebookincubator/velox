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

#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/functions/lib/NormalizeFloatingPoint.h"
#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"
#include "velox/functions/sparksql/aggregates/Register.h"
#include "velox/functions/sparksql/registration/Register.h"

using namespace facebook::velox::functions::aggregate::test;

namespace facebook::velox::functions::aggregate::sparksql::test {

namespace {

class CollectSetAggregateTest : public AggregationTestBase {
 protected:
  void SetUp() override {
    AggregationTestBase::SetUp();
    registerAggregateFunctions("");
    functions::sparksql::registerFunctions("spark_");
  }
};

TEST_F(CollectSetAggregateTest, global) {
  auto data = makeRowVector({
      makeFlatVector<int32_t>({1, 2, 3, 4, 5, 3, 4, 2, 6, 7}),
  });

  auto expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[1, 2, 3, 4, 5, 6, 7]"}),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);

  // Null inputs.
  data = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {1, 2, std::nullopt, 4, 5, std::nullopt, 4, 2, 6, 7}),
  });

  expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[1, 2, 4, 5, 6, 7]"}),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);

  // All inputs are null.
  data = makeRowVector({
      makeAllNullFlatVector<int32_t>(1'000),
  });

  expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[]"}),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);

  // NaN inputs are equal to each other.
  data = makeRowVector({
      makeFlatVector<double>(
          {1,
           std::numeric_limits<double>::quiet_NaN(),
           std::nan("1"),
           std::nan("2")}),
  });

  expected = makeRowVector({
      makeArrayVector<double>({
          {1, std::numeric_limits<double>::quiet_NaN()},
      }),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);
}

// -0.0 and 0.0 are equal, and so are all NaNs. The result has 0.0 and the
// canonical NaN, also for values nested in arrays and structs (SPARK-57298).
TEST_F(CollectSetAggregateTest, floatingPoint) {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kNegativeNaN = -kNaN;
  const float kFloatNaN = std::numeric_limits<float>::quiet_NaN();

  auto doubles = makeRowVector({
      makeFlatVector<double>(
          {-0.0, 1.0, kNaN, 0.0, std::nan("1"), kNegativeNaN, -0.0}),
  });
  AggregationTester(*this)
      .inputs(doubles)
      .aggregates({"collect_set(c0)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(
          makeRowVector({makeArrayVector<double>({{0.0, 1.0, kNaN}})}));

  auto floats = makeRowVector({
      makeFlatVector<float>({-0.0f, kFloatNaN, 0.0f, std::nanf("1")}),
  });
  AggregationTester(*this)
      .inputs(floats)
      .aggregates({"collect_set(c0)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(
          makeRowVector({makeArrayVector<float>({{0.0f, kFloatNaN}})}));

  // [-0.0], [0.0], [NaN], [NaN]
  auto arrays = makeRowVector({
      makeArrayVector<double>({{-0.0}, {0.0}, {kNaN}, {std::nan("1")}}),
  });
  AggregationTester(*this)
      .inputs(arrays)
      .aggregates({"collect_set(c0)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(makeRowVector({
          makeArrayVector({0}, makeArrayVector<double>({{0.0}, {kNaN}})),
      }));

  // {-0.0, 1}, {0.0, 1}, {-0.0, 2}
  auto structs = makeRowVector({
      makeRowVector({
          makeFlatVector<double>({-0.0, 0.0, -0.0}),
          makeFlatVector<int32_t>({1, 1, 2}),
      }),
  });
  AggregationTester(*this)
      .inputs(structs)
      .aggregates({"collect_set(c0)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(makeRowVector({
          makeArrayVector(
              {0},
              makeRowVector({
                  makeFlatVector<double>({0.0, 0.0}),
                  makeFlatVector<int32_t>({1, 2}),
              })),
      }));

  // The results above compare -0.0 and 0.0 as equal. Check the bits: the
  // result is unchanged by normalizeFloatingPoint() only if every value is
  // already in canonical form.
  for (const auto& data : {doubles, floats, arrays, structs}) {
    auto single = exec::test::PlanBuilder()
                      .values({data})
                      .singleAggregation({}, {"collect_set(c0)"})
                      .planNode();
    auto partialFinal = exec::test::PlanBuilder()
                            .values({data, data})
                            .partialAggregation({}, {"collect_set(c0)"})
                            .finalAggregation()
                            .planNode();
    for (const auto& plan : {single, partialFinal}) {
      auto result = exec::test::AssertQueryBuilder(plan).copyResults(pool());
      EXPECT_EQ(normalizeFloatingPoint(result, pool()), result)
          << result->toString(0, 1, "\n", true);
    }
  }
}

TEST_F(CollectSetAggregateTest, noInputRow) {
  // Empty input.
  auto data = makeRowVector({makeFlatVector<int32_t>({})});
  auto expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[]"}),
  });
  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .assertResults(expected);

  // No input row passes aggregate filter.
  const auto size = 1'000;
  const auto integers =
      makeFlatVector<int32_t>(size, [](auto row) { return row % 10; });
  data = makeRowVector({
      integers,
      makeFlatVector<bool>(size, [](auto /*row*/) { return false; }),
  });

  auto op = exec::test::PlanBuilder()
                .values({data})
                .singleAggregation({}, {"collect_set(c0, true)"}, {"c1"})
                .planNode();
  assertQuery(op, expected);

  // Some groups have no input row passes aggregate filter.
  data = makeRowVector({
      integers,
      integers,
      makeFlatVector<bool>(size, [](auto row) { return row % 2 == 0; }),
  });
  expected = makeRowVector({
      makeFlatVector<int32_t>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}),
      makeArrayVectorFromJson<int32_t>(
          {"[0]", "[]", "[2]", "[]", "[4]", "[]", "[6]", "[]", "[8]", "[]"}),
  });
  op = exec::test::PlanBuilder()
           .values({data})
           .singleAggregation({"c0"}, {"collect_set(c1, true)"}, {"c2"})
           .planNode();
  assertQuery(op, expected);
}

TEST_F(CollectSetAggregateTest, groupBy) {
  auto data = makeRowVector({
      makeFlatVector<int16_t>({1, 1, 2, 2, 2, 1, 2, 1, 2, 1}),
      makeFlatVector<int32_t>({1, 2, 3, 4, 5, 3, 4, 2, 6, 7}),
  });

  auto expected = makeRowVector({
      makeFlatVector<int16_t>({1, 2}),
      makeArrayVectorFromJson<int32_t>({"[1, 2, 3, 7]", "[3, 4, 5, 6]"}),
  });

  AggregationTester(*this)
      .inputs({data, data, data})
      .groupBy({"c0"})
      .aggregates({"collect_set(c1, true)"})
      .project({"c0", "spark_array_sort(a0)"})
      .assertResults(expected);

  // Null inputs.
  data = makeRowVector({
      makeFlatVector<int16_t>({1, 1, 2, 2, 2, 1, 2, 1, 2, 1}),
      makeNullableFlatVector<int32_t>(
          {1,
           std::nullopt,
           3,
           std::nullopt,
           5,
           std::nullopt,
           3,
           std::nullopt,
           6,
           1}),
  });

  expected = makeRowVector({
      makeFlatVector<int16_t>({1, 2}),
      makeArrayVectorFromJson<int32_t>({
          "[1]",
          "[3, 5, 6]",
      }),
  });

  AggregationTester(*this)
      .inputs({data, data, data})
      .groupBy({"c0"})
      .aggregates({"collect_set(c1, true)"})
      .project({"c0", "spark_array_sort(a0)"})
      .assertResults(expected);

  // All inputs are null for a group.
  data = makeRowVector({
      makeFlatVector<int16_t>({1, 1, 2, 2, 2, 1, 2, 1, 2, 1}),
      makeNullableFlatVector<int32_t>(
          {1,
           std::nullopt,
           std::nullopt,
           std::nullopt,
           std::nullopt,
           std::nullopt,
           std::nullopt,
           std::nullopt,
           std::nullopt,
           1}),
  });

  expected = makeRowVector({
      makeFlatVector<int16_t>({1, 2}),
      makeArrayVectorFromJson<int32_t>({
          "[1]",
          "[]",
      }),
  });

  AggregationTester(*this)
      .inputs({data, data, data})
      .groupBy({"c0"})
      .aggregates({"collect_set(c1, true)"})
      .project({"c0", "spark_array_sort(a0)"})
      .assertResults(expected);

  data = makeRowVector({
      makeFlatVector<int16_t>({1, 2}),
      makeMapVectorFromJson<int64_t, int64_t>({
          "{10: 10, 11: 11}",
          "{12: 12}",
      }),
  });

  AggregationTester(*this)
      .inputs(data)
      .groupBy({"c0"})
      .aggregates({"collect_set(c1, true)"})
      .assertError("Unsupported type MAP");
}

TEST_F(CollectSetAggregateTest, arrayWithNestedNulls) {
  auto data = makeRowVector({
      makeArrayVectorFromJson<int32_t>(
          {"[1, 2, 3]",
           "[4 ,5]",
           "[1, 2, 3]",
           "[3, 4, 2, 6, 7]",
           "[1, 2, 3]",
           "[4 ,5, null]"}),
  });

  auto expected = makeRowVector({makeNestedArrayVectorFromJson<int32_t>(
      {"[[1, 2, 3], [3, 4, 2, 6, 7], [4 ,5], [4 ,5, null]]"})});

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);
}

TEST_F(CollectSetAggregateTest, rowWithNestedNull) {
  auto data = makeRowVector({makeRowVector({
      makeFlatVector<int32_t>({1, 2, 2, 1}),
      makeNullableFlatVector<int32_t>({1, std::nullopt, 2, 1}),
  })});
  auto expected = makeRowVector({
      makeArrayOfRowVector(
          ROW({INTEGER(), INTEGER()}),
          {
              {
                  variant::row({1, 1}),
                  variant::row({2, 2}),
                  variant::row({2, variant::null(TypeKind::INTEGER)}),
              },
          }),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);
}

TEST_F(CollectSetAggregateTest, unknownType) {
  auto data = makeRowVector({
      makeNullConstant(TypeKind::UNKNOWN, 3),
  });

  const auto emptyArray =
      makeArrayVector({0}, BaseVector::create(UNKNOWN(), 0, pool()));
  auto expected = makeRowVector({emptyArray});
  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .assertResults(expected);

  // The grouping key is of UNKNOWN type.
  expected = makeRowVector({
      makeNullConstant(TypeKind::UNKNOWN, 1),
      emptyArray,
  });
  AggregationTester(*this)
      .inputs(data)
      .groupBy({"c0"})
      .aggregates({"collect_set(c0, true)"})
      .assertResults(expected);
}

// Verify the 1-arg collect_set(c0) defaults to ignoring nulls (Spark default).
TEST_F(CollectSetAggregateTest, defaultIgnoreNulls) {
  auto data = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {1, 2, std::nullopt, 4, 5, std::nullopt, 4, 2}),
  });

  auto expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[1, 2, 4, 5]"}),
  });

  // 1-arg signature: no explicit ignoreNulls boolean.
  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);

  // All null inputs — returns empty array (nulls ignored).
  data = makeRowVector({
      makeAllNullFlatVector<int32_t>(5),
  });

  expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[]"}),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0)"})
      .assertResults(expected);
}

// Verify that collect_set(c0, true) correctly ignores null inputs.
TEST_F(CollectSetAggregateTest, explicitIgnoreNullsTrue) {
  auto data = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {1, 2, std::nullopt, 4, 5, std::nullopt, 4, 2}),
  });

  auto expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[1, 2, 4, 5]"}),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);

  // All null inputs with ignoreNulls=true — returns empty array.
  data = makeRowVector({
      makeAllNullFlatVector<int32_t>(5),
  });

  expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[]"}),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, true)"})
      .assertResults(expected);
}

TEST_F(CollectSetAggregateTest, respectNullsGlobal) {
  // Mixed values and nulls.
  auto data = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {1, 2, std::nullopt, 4, 5, std::nullopt, 4, 2, 6, 7}),
  });

  auto expected = makeRowVector({
      makeNullableArrayVector<int32_t>(
          std::vector<std::vector<std::optional<int32_t>>>{
              {1, 2, 4, 5, 6, 7, std::nullopt}}),
  });

  // Pass ignoreNulls=false as a constant boolean argument.
  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, false)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);

  // All inputs are null — should return array with a single null element.
  data = makeRowVector({
      makeAllNullFlatVector<int32_t>(5),
  });

  expected = makeRowVector({
      makeNullableArrayVector<int32_t>(
          std::vector<std::vector<std::optional<int32_t>>>{{std::nullopt}}),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, false)"})
      .assertResults(expected);

  // No null inputs — should behave same as collect_set.
  data = makeRowVector({
      makeFlatVector<int32_t>({1, 2, 3, 2, 1}),
  });

  expected = makeRowVector({
      makeArrayVectorFromJson<int32_t>({"[1, 2, 3]"}),
  });

  AggregationTester(*this)
      .inputs(data)
      .aggregates({"collect_set(c0, false)"})
      .project({"spark_array_sort(a0)"})
      .assertResults(expected);
}

TEST_F(CollectSetAggregateTest, respectNullsGroupBy) {
  auto data = makeRowVector({
      makeFlatVector<int16_t>({1, 1, 2, 2, 2, 1, 2, 1, 2, 1}),
      makeNullableFlatVector<int32_t>(
          {1,
           std::nullopt,
           3,
           std::nullopt,
           5,
           std::nullopt,
           3,
           std::nullopt,
           6,
           1}),
  });

  // With RESPECT NULLS (ignoreNulls=false), null is included in the result set.
  auto expected = makeRowVector({
      makeFlatVector<int16_t>({1, 2}),
      makeNullableArrayVector<int32_t>(
          std::vector<std::vector<std::optional<int32_t>>>{
              {1, std::nullopt}, {3, 5, 6, std::nullopt}}),
  });

  AggregationTester(*this)
      .inputs(data)
      .groupBy({"c0"})
      .aggregates({"collect_set(c1, false)"})
      .project({"c0", "spark_array_sort(a0)"})
      .assertResults(expected);

  // All inputs null for a group.
  data = makeRowVector({
      makeFlatVector<int16_t>({1, 1, 2, 2}),
      makeNullableFlatVector<int32_t>({1, 2, std::nullopt, std::nullopt}),
  });

  expected = makeRowVector({
      makeFlatVector<int16_t>({1, 2}),
      makeNullableArrayVector<int32_t>(
          std::vector<std::vector<std::optional<int32_t>>>{
              {1, 2}, {std::nullopt}}),
  });

  AggregationTester(*this)
      .inputs(data)
      .groupBy({"c0"})
      .aggregates({"collect_set(c1, false)"})
      .project({"c0", "spark_array_sort(a0)"})
      .assertResults(expected);
}

TEST_F(CollectSetAggregateTest, mergeExtract) {
  auto data = makeRowVector({
      makeFlatVector<int16_t>({1, 1, 2, 2, 2}),
      makeFlatVector<int32_t>({1, 1, 3, 2, 3}),
  });

  auto expected = makeRowVector({
      makeFlatVector<int16_t>({1, 2}),
      makeArrayVectorFromJson<int32_t>({"[1]", "[2, 3]"}),
  });

  auto plan = exec::test::PlanBuilder()
                  .values({data})
                  .singleAggregation({"c0"}, {"collect_set_partial(c1)"})
                  .singleAggregation({"c0"}, {"collect_set_merge_extract(a0)"})
                  .project({"c0", "spark_array_sort(a0)"})
                  .planNode();

  exec::test::AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CollectSetAggregateTest, mergeExtractFloatingPoint) {
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<RowVectorPtr> data{
      makeRowVector({
          makeFlatVector<int16_t>({1, 1, 1, 1}),
          makeFlatVector<double>({nan, nan, -0.0, 1.0}),
      }),
      makeRowVector({
          makeFlatVector<int16_t>({1, 1, 1}),
          makeFlatVector<double>({std::nan("1"), 0.0, 1.0}),
      }),
  };

  auto expected = makeRowVector({
      makeFlatVector<int16_t>({1}),
      makeArrayVector<double>({{0.0, 1.0, nan}}),
  });

  auto plan = exec::test::PlanBuilder()
                  .values(data)
                  .singleAggregation({"c0"}, {"collect_set(c1)"})
                  .project({"c0", "spark_array_sort(a0)"})
                  .planNode();
  exec::test::AssertQueryBuilder(plan).assertResults(expected);

  plan = exec::test::PlanBuilder()
             .values(data)
             .singleAggregation({"c0"}, {"collect_set_partial(c1)"})
             .singleAggregation({"c0"}, {"collect_set_merge_extract(a0)"})
             .project({"c0", "spark_array_sort(a0)"})
             .planNode();
  exec::test::AssertQueryBuilder(plan).assertResults(expected);
}

} // namespace
} // namespace facebook::velox::functions::aggregate::sparksql::test
