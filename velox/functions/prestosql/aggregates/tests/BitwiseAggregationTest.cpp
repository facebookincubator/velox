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
#include "velox/exec/Aggregate.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/functions/lib/aggregates/tests/utils/AggregationTestBase.h"

using namespace facebook::velox::exec::test;
using namespace facebook::velox::functions::aggregate::test;

namespace facebook::velox::aggregate::test {

namespace {

class BitwiseAggregationTest : public AggregationTestBase {
 protected:
  void SetUp() override {
    AggregationTestBase::SetUp();
  }

  RowTypePtr rowType_{ROW({"c0", "c1"}, BIGINT())};
};

TEST_F(BitwiseAggregationTest, bitwiseOr) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  // Global aggregation.
  AggregationTester(*this)
      .inputs(vectors)
      .aggregates({"bitwise_or_agg(c1)"})
      .assertResults("SELECT bit_or(c1) FROM tmp");

  // Group by partial aggregation.
  AggregationTester(*this)
      .inputs(vectors)
      .preAggregation(
          [&](auto& builder) { builder.project({"c0 % 10", "c1"}); })
      .groupBy({"p0"})
      .aggregates({"bitwise_or_agg(c1)"})
      .assertResults("SELECT c0 % 10, bit_or(c1) FROM tmp GROUP BY 1");
}

TEST_F(BitwiseAggregationTest, bitwiseAnd) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  // Global aggregation.
  AggregationTester(*this)
      .inputs(vectors)
      .aggregates({"bitwise_and_agg(c1)"})
      .assertResults("SELECT bit_and(c1) FROM tmp");

  // Group by aggregation.
  AggregationTester(*this)
      .inputs(vectors)
      .preAggregation(
          [&](auto& builder) { builder.project({"c0 % 10", "c1"}); })
      .groupBy({"p0"})
      .aggregates({"bitwise_and_agg(c1)"})
      .assertResults("SELECT c0 % 10, bit_and(c1) FROM tmp GROUP BY 1");
}

TEST_F(BitwiseAggregationTest, bitwiseXor) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  // Global aggregation.
  AggregationTester(*this)
      .inputs(vectors)
      .aggregates({"bitwise_xor_agg(c1)"})
      .assertResults("SELECT bit_xor(c1) FROM tmp");

  // Group by aggregation.
  AggregationTester(*this)
      .inputs(vectors)
      .preAggregation(
          [&](auto& builder) { builder.project({"c0 % 10", "c1"}); })
      .groupBy({"p0"})
      .aggregates({"bitwise_xor_agg(c1)"})
      .assertResults("SELECT c0 % 10, bit_xor(c1) FROM tmp GROUP BY 1");
}

TEST_F(BitwiseAggregationTest, signatures) {
  for (const auto* name :
       {"bitwise_and_agg", "bitwise_or_agg", "bitwise_xor_agg"}) {
    SCOPED_TRACE(name);
    auto signatures = exec::getAggregateFunctionSignatures(name);
    ASSERT_TRUE(signatures.has_value());
    EXPECT_EQ(
        exec::toString(signatures.value()), "(bigint) -> bigint -> bigint");
  }
}

} // namespace
} // namespace facebook::velox::aggregate::test
