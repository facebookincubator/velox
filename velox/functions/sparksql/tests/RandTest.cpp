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
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

class RandTest : public SparkFunctionBaseTest {
 public:
  RandTest() {
    // Allow for parsing literal integers as INTEGER, not BIGINT.
    options_.parseIntegerAsBigint = false;
  }

 protected:
  std::optional<double> rand(int32_t seed, int32_t partitionIndex = 0) {
    setSparkPartitionId(partitionIndex);
    return evaluateOnce<double>(
        fmt::format("rand({})", seed), makeRowVector(ROW({}), 1));
  }

  std::optional<double> randWithNullSeed(int32_t partitionIndex = 0) {
    setSparkPartitionId(partitionIndex);
    return evaluateOnce<double>(
        "rand(cast(null as integer))", makeRowVector(ROW({}), 1));
  }

  std::optional<double> randWithNoSeed() {
    setSparkPartitionId(0);
    return evaluateOnce<double>("rand()", makeRowVector(ROW({}), 1));
  }

  VectorPtr randWithBatchInput(int32_t seed, int32_t partitionIndex = 0) {
    setSparkPartitionId(partitionIndex);
    auto exprSet = compileExpression(fmt::format("rand({})", seed), ROW({}));
    return evaluate(*exprSet, makeRowVector(ROW({}), 20));
  }

  void checkResult(const std::optional<double>& result) {
    EXPECT_NE(result, std::nullopt);
    EXPECT_GE(result.value(), 0.0);
    EXPECT_LT(result.value(), 1.0);
  }

  // Check whether two vectors that have same size & type, but not all same
  // values.
  void assertNotEqualVectors(const VectorPtr& left, const VectorPtr& right) {
    ASSERT_EQ(left->size(), right->size());
    ASSERT_TRUE(left->type()->equivalent(*right->type()));
    for (auto i = 0; i < left->size(); i++) {
      if (!left->equalValueAt(right.get(), i, i)) {
        return;
      }
    }
    FAIL() << "Expect two different vectors are produced.";
  }
};

TEST_F(RandTest, withSeed) {
  checkResult(rand(0));
  // With same default partitionIndex used, same seed always produces same
  // result.
  EXPECT_EQ(rand(0), rand(0));

  checkResult(rand(1));
  EXPECT_EQ(rand(1), rand(1));

  checkResult(rand(20000));
  EXPECT_EQ(rand(20000), rand(20000));

  // Test with same seed, but different partitionIndex.
  EXPECT_NE(rand(0, 0), rand(0, 1));
  EXPECT_NE(rand(1000, 0), rand(1000, 1));

  checkResult(randWithNullSeed());
  // Null as seed is identical to 0 as seed.
  EXPECT_EQ(randWithNullSeed(), rand(0));
  // Same null as seed but different partition index.
  EXPECT_NE(randWithNullSeed(0), randWithNullSeed(1));

  // Test with batch input.
  auto batchResult1 = randWithBatchInput(100);
  ASSERT_FALSE(batchResult1->isConstantEncoding());
  auto batchResult2 = randWithBatchInput(100);
  // Same seed & partition index produce same results.
  velox::test::assertEqualVectors(batchResult1, batchResult2);
  batchResult1 = randWithBatchInput(100, 0 /*partitionIndex*/);
  batchResult2 = randWithBatchInput(100, 1 /*partitionIndex*/);
  // Same seed but different partition index cannot produce absolutely same
  // result.
  assertNotEqualVectors(batchResult1, batchResult2);
}

// In a task with a unique id, each driver seeds from its own partition id.
TEST_F(RandTest, drivers) {
  std::vector<double> expected;
  for (int32_t partitionId = 4; partitionId < 8; ++partitionId) {
    expected.push_back(rand(42, partitionId).value());
  }
  const auto plan = exec::test::PlanBuilder(pool())
                        .values(
                            {makeRowVector({makeFlatVector<int32_t>({0})})},
                            /*parallelizable=*/true)
                        .project({"rand(42::INTEGER)"})
                        .planNode();
  exec::test::AssertQueryBuilder(plan)
      .maxDrivers(4)
      .taskUniqueId(1)
      .assertResults(makeRowVector({makeFlatVector<double>(expected)}));
}

TEST_F(RandTest, withoutSeed) {
  auto result1 = randWithNoSeed();
  auto result2 = randWithNoSeed();
  auto result3 = randWithNoSeed();
  checkResult(result1);
  checkResult(result2);
  checkResult(result3);
  // It is impossible to get three same results by three separate callings.
  EXPECT_FALSE(
      (result1.value() == result2.value()) &&
      (result1.value() == result3.value()));
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
