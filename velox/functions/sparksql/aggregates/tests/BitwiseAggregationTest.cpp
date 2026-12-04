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
#include <fmt/format.h>
#include <fmt/ranges.h>

#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"
#include "velox/functions/sparksql/aggregates/Register.h"

namespace facebook::velox::functions::aggregate::sparksql::test {

namespace {

class BitwiseAggregationTest : public aggregate::test::AggregationTestBase {
 protected:
  void SetUp() override {
    AggregationTestBase::SetUp();
    registerAggregateFunctions("");
  }

  RowTypePtr rowType_{
      ROW({"c0", "c1", "c2", "c3", "c4"},
          {BIGINT(), TINYINT(), SMALLINT(), INTEGER(), BIGINT()})};
};

TEST_F(BitwiseAggregationTest, basic) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  for (const std::string name : {"bit_and", "bit_or", "bit_xor"}) {
    SCOPED_TRACE(name);
    const std::vector<std::string> aggregates{
        name + "(c1)",
        name + "(c2)",
        name + "(c3)",
        name + "(c4)",
    };
    const auto aggregateList = fmt::format("{}", fmt::join(aggregates, ", "));

    // Global aggregation.
    AggregationTester(*this)
        .inputs(vectors)
        .aggregates(aggregates)
        .assertResults(fmt::format("SELECT {} FROM tmp", aggregateList));

    // Group by aggregation.
    AggregationTester(*this)
        .inputs(vectors)
        .preAggregation([&](auto& builder) {
          builder.project({"c0 % 10", "c1", "c2", "c3", "c4"});
        })
        .groupBy({"p0"})
        .aggregates(aggregates)
        .assertResults(
            fmt::format(
                "SELECT c0 % 10, {} FROM tmp GROUP BY 1", aggregateList));
  }
}

// Null inputs are skipped, and a group with only null inputs returns null.
TEST_F(BitwiseAggregationTest, nullInputs) {
  auto data = makeRowVector({
      makeFlatVector<int32_t>({1, 1, 2, 2, 2}),
      makeNullableFlatVector<int8_t>(
          {std::nullopt, std::nullopt, 3, std::nullopt, 5}),
  });
  auto expected = makeRowVector({
      makeFlatVector<int32_t>({1, 2}),
      makeNullableFlatVector<int8_t>({std::nullopt, 1}),
      makeNullableFlatVector<int8_t>({std::nullopt, 7}),
      makeNullableFlatVector<int8_t>({std::nullopt, 6}),
  });
  AggregationTester(*this)
      .inputs(data)
      .groupBy({"c0"})
      .aggregates({"bit_and(c1)", "bit_or(c1)", "bit_xor(c1)"})
      .assertResults(expected);
}

} // namespace
} // namespace facebook::velox::functions::aggregate::sparksql::test
