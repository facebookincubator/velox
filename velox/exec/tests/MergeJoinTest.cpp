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

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/exec/tests/utils/TaskMonitor.h"
#include "velox/vector/FlatMapVector.h"

#include "folly/synchronization/EventCount.h"

using namespace facebook::velox;
using namespace facebook::velox::common::testutil;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;

class MergeJoinTest : public HiveConnectorTestBase {
 protected:
  using OperatorTestBase::assertQuery;

  // Returns a builder that runs 'planNode' with the specified output batch
  // size.
  AssertQueryBuilder queryBuilder(
      const core::PlanNodePtr& planNode,
      uint32_t preferredOutputBatchSize) {
    AssertQueryBuilder builder(planNode, duckDbQueryRunner_);
    builder.config(
        core::QueryConfig::kPreferredOutputBatchRows, preferredOutputBatchSize);
    return builder;
  }

  std::vector<RowVectorPtr> generateInput(const std::vector<VectorPtr>& keys) {
    std::vector<RowVectorPtr> data;
    data.reserve(keys.size());
    vector_size_t startRow = 0;

    for (const auto& key : keys) {
      auto payload = makeFlatVector<int32_t>(
          key->size(), [startRow](auto row) { return (startRow + row) * 10; });
      auto constPayload = BaseVector::createConstant(
          DOUBLE(), (double)startRow, key->size(), pool());
      auto dictPayload = BaseVector::wrapInDictionary(
          {},
          makeIndicesInReverse(key->size()),
          key->size(),
          makeFlatVector<std::string>(key->size(), [startRow](auto row) {
            return fmt::format("{}", (startRow + row) * 10);
          }));
      data.push_back(makeRowVector({key, payload, constPayload, dictPayload}));
      startRow += key->size();
    }
    return data;
  }

  // Lazy vector loader class to ensure they get loaded in the correct order,
  // and only once.
  class MySimpleVectorLoader : public VectorLoader {
   public:
    explicit MySimpleVectorLoader(
        size_t batchId,
        const std::shared_ptr<size_t>& count,
        std::function<VectorPtr(RowSet)> loader)
        : batchId_(batchId), count_(count), loader_(loader) {}

    void loadInternal(
        RowSet rows,
        ValueHook* hook,
        vector_size_t resultSize,
        VectorPtr* result) override {
      if (batchId_ > *count_) {
        *count_ = batchId_;
      }
      VELOX_CHECK_GE(batchId_, *count_, "Lazy vectors loaded out of order.");
      VELOX_CHECK(!loaded_, "Trying to load a lazy vector twice.");
      *result = loader_(rows);
      loaded_ = true;
    }

   private:
    const size_t batchId_;
    const std::shared_ptr<size_t> count_;
    bool loaded_{false};
    std::function<VectorPtr(RowSet)> loader_;
  };

  // Generates lazy vectors to ensure the merge join operator is loading them as
  // expected.
  std::vector<RowVectorPtr> generateLazyInput(
      const std::vector<RowVectorPtr>& input) {
    std::vector<RowVectorPtr> data;
    data.reserve(input.size());

    size_t batchId = 0;
    auto counter = std::make_shared<size_t>(0);

    for (const auto& row : input) {
      std::vector<VectorPtr> children;
      for (const auto& child : row->children()) {
        children.push_back(
            std::make_shared<LazyVector>(
                pool(),
                child->type(),
                child->size(),
                std::make_unique<MySimpleVectorLoader>(
                    batchId, counter, [=, this](RowSet) { return child; })));
      }

      data.push_back(makeRowVector(children));
      ++batchId;
    }

    return data;
  }

  template <typename T>
  void testJoin(
      std::function<T(vector_size_t /*row*/)> leftKeyAt,
      std::function<T(vector_size_t /*row*/)> rightKeyAt,
      std::function<bool(vector_size_t /*row*/)> leftNullAt = nullptr,
      std::function<bool(vector_size_t /*row*/)> rightNullAt = nullptr) {
    // Single batch on the left and right sides of the join.
    {
      auto leftKeys = makeFlatVector<T>(1'234, leftKeyAt, leftNullAt);
      auto rightKeys = makeFlatVector<T>(1'234, rightKeyAt, rightNullAt);

      testJoin({leftKeys}, {rightKeys});
    }

    // Multiple batches on one side. Single batch on the other side.
    {
      std::vector<VectorPtr> leftKeys = {
          makeFlatVector<T>(1024, leftKeyAt, leftNullAt),
          makeFlatVector<T>(
              1024,
              [&](auto row) { return leftKeyAt(1024 + row); },
              [&](auto row) {
                return leftNullAt ? leftNullAt(1024 + row) : false;
              }),
      };
      std::vector<VectorPtr> rightKeys = {
          makeFlatVector<T>(2048, rightKeyAt, rightNullAt)};

      testJoin(leftKeys, rightKeys);

      // Swap left and right side keys.
      testJoin(rightKeys, leftKeys);
    }

    // Multiple batches on each side.
    {
      std::vector<VectorPtr> leftKeys = {
          makeFlatVector<T>(512, leftKeyAt, leftNullAt),
          makeFlatVector<T>(
              1024,
              [&](auto row) { return leftKeyAt(512 + row); },
              [&](auto row) {
                return leftNullAt ? leftNullAt(512 + row) : false;
              }),
          makeFlatVector<T>(
              16,
              [&](auto row) { return leftKeyAt(512 + 1024 + row); },
              [&](auto row) {
                return leftNullAt ? leftNullAt(512 + 1024 + row) : false;
              }),
      };
      std::vector<VectorPtr> rightKeys = {
          makeFlatVector<T>(123, rightKeyAt),
          makeFlatVector<T>(
              1024,
              [&](auto row) { return rightKeyAt(123 + row); },
              [&](auto row) {
                return rightNullAt ? rightNullAt(123 + row) : false;
              }),
          makeFlatVector<T>(
              1234,
              [&](auto row) { return rightKeyAt(123 + 1024 + row); },
              [&](auto row) {
                return rightNullAt ? rightNullAt(123 + 1024 + row) : false;
              }),
      };

      testJoin(leftKeys, rightKeys);

      // Swap left and right side keys.
      testJoin(rightKeys, leftKeys);
    }
  }

  void testJoins(
      const std::vector<RowVectorPtr>& leftInput,
      const std::vector<RowVectorPtr>& rightInput,
      const std::function<std::vector<RowVectorPtr>(
          const std::vector<RowVectorPtr>&)>& inputTransform) {
    // Test INNER join.
    PlanBuilder builder;
    core::PlanNodePtr mergeJoinNode;
    auto plan = builder.values(inputTransform(leftInput))
                    .mergeJoin(
                        {"c0"},
                        {"u_c0"},
                        builder.newPlan()
                            .values(inputTransform(rightInput))
                            .project(
                                {"c1 AS u_c1",
                                 "c0 AS u_c0",
                                 "c2 AS u_c2",
                                 "c3 AS u_c3"})
                            .planNode(),
                        "",
                        {"c0", "c1", "u_c1", "c2", "u_c2", "c3", "u_c3"},
                        core::JoinType::kInner)
                    .capturePlanNode(mergeJoinNode)
                    .planNode();
    ASSERT_TRUE(mergeJoinNode->supportsBarrier());

    // Use very small output batch size.
    queryBuilder(plan, 16).assertResults(
        "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM t, u WHERE t.c0 = u.c0");

    // Use regular output batch size.
    queryBuilder(plan, 1024)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM t, u WHERE t.c0 = u.c0");

    // Use very large output batch size.
    queryBuilder(plan, 10'000)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM t, u WHERE t.c0 = u.c0");

    // Test LEFT join.
    builder = PlanBuilder();
    auto leftPlan = builder.values(inputTransform(leftInput))
                        .mergeJoin(
                            {"c0"},
                            {"u_c0"},
                            builder.newPlan()
                                .values(inputTransform(rightInput))
                                .project(
                                    {"c1 as u_c1",
                                     "c0 as u_c0",
                                     "c2 AS u_c2",
                                     "c3 AS u_c3"})
                                .planNode(),
                            "",
                            {"c0", "c1", "u_c1", "c2", "u_c2", "c3", "u_c3"},
                            core::JoinType::kLeft)
                        .planNode();

    // Use very small output batch size.
    queryBuilder(leftPlan, 16)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM t LEFT JOIN u ON t.c0 = u.c0");

    // Use regular output batch size.
    queryBuilder(leftPlan, 1024)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM t LEFT JOIN u ON t.c0 = u.c0");

    // Use very large output batch size.
    queryBuilder(leftPlan, 10'000)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM t LEFT JOIN u ON t.c0 = u.c0");

    // Test RIGHT join.
    builder = PlanBuilder();
    auto rightPlan = builder.values(inputTransform(rightInput))
                         .mergeJoin(
                             {"c0"},
                             {"u_c0"},
                             builder.newPlan()
                                 .values(inputTransform(leftInput))
                                 .project(
                                     {"c1 as u_c1",
                                      "c0 as u_c0",
                                      "c2 AS u_c2",
                                      "c3 AS u_c3"})
                                 .planNode(),
                             "",
                             {"u_c0", "u_c1", "c1", "u_c2", "c2", "u_c3", "c3"},
                             core::JoinType::kRight)
                         .planNode();

    // Use very small output batch size.
    queryBuilder(rightPlan, 16)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM u RIGHT JOIN t ON t.c0 = u.c0");

    // Use regular output batch size.
    queryBuilder(rightPlan, 1024)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM u RIGHT JOIN t ON t.c0 = u.c0");

    // Use very large output batch size.
    queryBuilder(rightPlan, 10'000)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM u RIGHT JOIN t ON t.c0 = u.c0");

    // Test right join and left join with same result.
    auto expectedResult = AssertQueryBuilder(leftPlan).copyResults(pool_.get());
    AssertQueryBuilder(rightPlan).assertResults(expectedResult);

    // Test FULL join.
    builder = PlanBuilder();
    auto fullPlan = builder.values(inputTransform(rightInput))
                        .mergeJoin(
                            {"c0"},
                            {"u_c0"},
                            builder.newPlan()
                                .values(inputTransform(leftInput))
                                .project(
                                    {"c1 as u_c1",
                                     "c0 as u_c0",
                                     "c2 AS u_c2",
                                     "c3 AS u_c3"})
                                .planNode(),
                            "",
                            {"u_c0", "u_c1", "c1", "u_c2", "c2", "u_c3", "c3"},
                            core::JoinType::kFull)
                        .planNode();

    // Use very small output batch size.
    queryBuilder(fullPlan, 16)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM u FULL OUTER JOIN t ON t.c0 = u.c0");

    // Use regular output batch size.
    queryBuilder(fullPlan, 1024)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM u FULL OUTER JOIN t ON t.c0 = u.c0");

    // Use very large output batch size.
    queryBuilder(fullPlan, 10'000)
        .assertResults(
            "SELECT t.c0, t.c1, u.c1, t.c2, u.c2, t.c3, u.c3 FROM u FULL OUTER JOIN t ON t.c0 = u.c0");
  }

  void testJoin(
      const std::vector<VectorPtr>& leftKeys,
      const std::vector<VectorPtr>& rightKeys) {
    const auto leftInput = generateInput(leftKeys);
    const auto rightInput = generateInput(rightKeys);
    createDuckDbTable("t", leftInput);
    createDuckDbTable("u", rightInput);

    testJoins(leftInput, rightInput, std::identity{});
    testJoins(
        leftInput,
        rightInput,
        std::bind(
            &MergeJoinTest::generateLazyInput, this, std::placeholders::_1));
  }

  void testJoinTwoKeysWithNulls(
      RowVectorPtr& leftVectors,
      RowVectorPtr& rightVectors) {
    auto leftFile = writeToFile(leftVectors);
    createDuckDbTable("t", {leftVectors});
    auto rightFile = writeToFile(rightVectors);
    createDuckDbTable("u", {rightVectors});

    auto joinTypes = {
        core::JoinType::kInner,
        core::JoinType::kLeft,
        core::JoinType::kRight,
        core::JoinType::kFull,
    };

    for (auto joinType : joinTypes) {
      PlanBuilder builder;
      core::PlanNodeId leftScanId;
      core::PlanNodeId rightScanId;
      auto op = builder
                    .tableScan(
                        ROW({"c0", "c1", "c2", "c3"},
                            {VARCHAR(), VARCHAR(), VARCHAR(), VARCHAR()}))
                    .capturePlanNodeId(leftScanId)
                    .mergeJoin(
                        {"c0", "c1"},
                        {"rc0", "rc1"},
                        builder.newPlan()
                            .tableScan(
                                ROW({"rc0", "rc1", "rc2"},
                                    {VARCHAR(), VARCHAR(), VARCHAR()}))
                            .capturePlanNodeId(rightScanId)
                            .planNode(),
                        "",
                        {"c0", "c1", "c2", "c3", "rc0", "rc1", "rc2"},
                        joinType)
                    .planNode();
      AssertQueryBuilder(op, duckDbQueryRunner_)
          .split(rightScanId, makeHiveConnectorSplit(rightFile->getPath()))
          .split(leftScanId, makeHiveConnectorSplit(leftFile->getPath()))
          .assertResults(
              fmt::format(
                  "SELECT * FROM t {} JOIN u "
                  "ON t.c0 = u.rc0 AND t.c1 = u.rc1",
                  core::JoinTypeName::toName(joinType)));
    }

    {
      // anti join
      PlanBuilder builder;
      core::PlanNodeId leftScanId;
      core::PlanNodeId rightScanId;
      auto op = builder
                    .tableScan(
                        ROW({"c0", "c1", "c2", "c3"},
                            {VARCHAR(), VARCHAR(), VARCHAR(), VARCHAR()}))
                    .capturePlanNodeId(leftScanId)
                    .mergeJoin(
                        {"c0", "c1"},
                        {"rc0", "rc1"},
                        builder.newPlan()
                            .tableScan(
                                ROW({"rc0", "rc1", "rc2"},
                                    {VARCHAR(), VARCHAR(), VARCHAR()}))
                            .capturePlanNodeId(rightScanId)
                            .planNode(),
                        "",
                        {"c0", "c1", "c2", "c3"},
                        core::JoinType::kAnti)
                    .planNode();
      AssertQueryBuilder(op, duckDbQueryRunner_)
          .split(rightScanId, makeHiveConnectorSplit(rightFile->getPath()))
          .split(leftScanId, makeHiveConnectorSplit(leftFile->getPath()))
          .assertResults(
              "SELECT * FROM t WHERE NOT exists (select * from u "
              "where t.c0 = u.rc0 AND t.c1 = u.rc1)");
    }
  }
};

TEST_F(MergeJoinTest, filterMissOnConstantColumn) {
  auto left = makeRowVector(
      {"t0", "t1"},
      {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({10})});
  auto expected = makeRowVector(
      {"t0", "t1", "u1"},
      {makeFlatVector<int64_t>({1}),
       makeFlatVector<int64_t>({10}),
       makeNullableFlatVector<int64_t>({std::nullopt})});

  auto run = [&](const VectorPtr& rightPayload) {
    auto right = makeRowVector(
        {"u0", "u1"}, {makeFlatVector<int64_t>({1}), rightPayload});
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    auto plan =
        PlanBuilder(planNodeIdGenerator)
            .values({left})
            .mergeJoin(
                {"t0"},
                {"u0"},
                PlanBuilder(planNodeIdGenerator).values({right}).planNode(),
                "t1 < u1",
                {"t0", "t1", "u1"},
                core::JoinType::kLeft)
            .planNode();
    AssertQueryBuilder(plan).assertResults(expected);
  };

  // A rejected key match must produce NULL regardless of the input encoding.
  run(makeFlatVector<int64_t>({5}));
  run(makeConstant<int64_t>(5, 1));
}

TEST_F(MergeJoinTest, filterMissOnConstantPayload) {
  const auto test = [&](auto value) {
    using T = decltype(value);
    for (auto joinType :
         {core::JoinType::kLeft,
          core::JoinType::kRight,
          core::JoinType::kFull}) {
      SCOPED_TRACE(fmt::format("join type {}", static_cast<int>(joinType)));
      auto leftPayload = makeConstant<T>(value, 3);
      auto rightPayload = makeConstant<T>(value, 3);
      auto left = makeRowVector(
          {"t0", "t1", "t2"},
          {makeFlatVector<int64_t>({1, 2, 3}),
           makeFlatVector<int64_t>({1, 10, 1}),
           leftPayload});
      auto right = makeRowVector(
          {"u0", "u1", "u2"},
          {makeFlatVector<int64_t>({1, 2, 3}),
           makeConstant<int64_t>(5, 3),
           rightPayload});
      PlanBuilder builder;
      auto plan = builder.values({left})
                      .mergeJoin(
                          {"t0"},
                          {"u0"},
                          builder.newPlan().values({right}).planNode(),
                          "t1 < u1",
                          {"t0", "t2", "u0", "u2"},
                          joinType)
                      .planNode();
      std::vector<std::optional<int64_t>> leftKeys{1, 2, 3};
      std::vector<std::optional<int64_t>> rightKeys{1, 2, 3};
      std::vector<std::optional<T>> leftValues{value, value, value};
      std::vector<std::optional<T>> rightValues{value, value, value};
      if (joinType == core::JoinType::kRight) {
        leftKeys[1] = std::nullopt;
        leftValues[1] = std::nullopt;
      } else {
        rightKeys[1] = std::nullopt;
        rightValues[1] = std::nullopt;
      }
      if (joinType == core::JoinType::kFull) {
        leftKeys.push_back(std::nullopt);
        leftValues.push_back(std::nullopt);
        rightKeys.push_back(2);
        rightValues.push_back(value);
      }
      auto expected = makeRowVector(
          {"t0", "t2", "u0", "u2"},
          {makeNullableFlatVector<int64_t>(leftKeys),
           makeNullableFlatVector<T>(leftValues),
           makeNullableFlatVector<int64_t>(rightKeys),
           makeNullableFlatVector<T>(rightValues)});
      AssertQueryBuilder(plan).assertResults(expected);
      // Output nulls must not mutate the reused input constants.
      EXPECT_FALSE(leftPayload->mayHaveNulls());
      EXPECT_FALSE(rightPayload->mayHaveNulls());
      AssertQueryBuilder(plan).assertResults(expected);
    }
  };
  test(int64_t{42});
  const std::string text(256, 'x');
  test(StringView(text));
}

TEST_F(MergeJoinTest, oneToOneAllMatch) {
  testJoin<int32_t>([](auto row) { return row; }, [](auto row) { return row; });
}

TEST_F(MergeJoinTest, someDontMatch) {
  testJoin<int32_t>(
      [](auto row) { return row % 5 == 0 ? row - 1 : row; },
      [](auto row) { return row % 7 == 0 ? row - 1 : row; });
}

TEST_F(MergeJoinTest, fewMatch) {
  testJoin<int32_t>(
      [](auto row) { return row * 5; }, [](auto row) { return row * 7; });
}

TEST_F(MergeJoinTest, duplicateMatch) {
  testJoin<int32_t>(
      [](auto row) { return row / 2; }, [](auto row) { return row / 3; });
}

TEST_F(MergeJoinTest, someNulls) {
  testJoin<int32_t>(
      [](auto row) { return row; },
      [](auto row) { return row; },
      [](auto row) { return row > 7; },
      [](auto row) { return false; });
}

TEST_F(MergeJoinTest, someNullsOtherSideFinishesEarly) {
  testJoin<int32_t>(
      [](auto row) { return row; },
      [](auto row) { return std::min(row, 7); },
      [](auto row) { return row > 7; },
      [](auto row) { return false; });
}

TEST_F(MergeJoinTest, someNullsOnBothSides) {
  testJoin<int32_t>(
      [](auto row) { return row; },
      [](auto row) { return row; },
      [](auto row) { return row > 7; },
      [](auto row) { return row > 8; });
}

TEST_F(MergeJoinTest, allRowsMatch) {
  std::vector<VectorPtr> leftKeys = {
      makeFlatVector<int32_t>(2, [](auto /* row */) { return 5; }),
      makeFlatVector<int32_t>(3, [](auto /* row */) { return 5; }),
      makeFlatVector<int32_t>(4, [](auto /* row */) { return 5; }),
  };
  std::vector<VectorPtr> rightKeys = {
      makeFlatVector<int32_t>(7, [](auto /* row */) { return 5; })};

  testJoin(leftKeys, rightKeys);
  testJoin(rightKeys, leftKeys);
}

TEST_F(MergeJoinTest, keySkew) {
  testJoin<int32_t>(
      [](auto row) { return row; },
      [](auto row) { return row < 10 ? row : row + 10240; });
}

TEST_F(MergeJoinTest, aggregationOverJoin) {
  auto left =
      makeNamedRowVector("t_c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  auto right = makeNamedRowVector("u_c0", makeFlatVector<int32_t>({2, 4, 6}));

  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t_c0", "u_c0"},
                      core::JoinType::kInner)
                  .singleAggregation({}, {"count(1)"})
                  .planNode();

  AssertQueryBuilder(plan).assertSingleResult(int64_t{2});
}

TEST_F(MergeJoinTest, nonFirstJoinKeys) {
  auto left = makeRowVector(
      {"t_data", "t_key"},
      {
          makeFlatVector<int32_t>({50, 40, 30, 20, 10}),
          makeFlatVector<int32_t>({1, 2, 3, 4, 5}),
      });
  auto right = makeRowVector(
      {"u_data", "u_key"},
      {
          makeFlatVector<int32_t>({23, 22, 21}),
          makeFlatVector<int32_t>({2, 4, 6}),
      });

  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_key"},
                      {"u_key"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t_key", "t_data", "u_data"},
                      core::JoinType::kInner)
                  .planNode();

  assertQuery(plan, "VALUES (2, 40, 23), (4, 20, 22)");
}

TEST_F(MergeJoinTest, innerJoinFilter) {
  vector_size_t size = 1'000;
  // Join keys on the left side: 0, 10, 20,..
  // Payload on the left side: 0, 1, 2, 3,..
  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {
          makeFlatVector<int32_t>(size, [](auto row) { return row * 10; }),
          makeFlatVector<int64_t>(
              size, [](auto row) { return row; }, nullEvery(13)),
      });

  // Join keys on the right side: 0, 5, 10, 15, 20,..
  // Payload on the right side: 0, 1, 2, 3, 4, 5, 6, 0, 1, 2,..
  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {
          makeFlatVector<int32_t>(size, [](auto row) { return row * 5; }),
          makeFlatVector<int64_t>(
              size, [](auto row) { return row % 7; }, nullEvery(17)),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  auto plan = [&](const std::string& filter) {
    PlanBuilder builder;
    return builder.values({left})
        .mergeJoin(
            {"t_c0"},
            {"u_c0"},
            builder.newPlan().values({right}).planNode(),
            filter,
            {"t_c0", "u_c0", "u_c1"},
            core::JoinType::kInner)
        .planNode();
  };

  assertQuery(
      plan("(t_c1 + u_c1) % 2 = 0"),
      "SELECT t_c0, u_c0, u_c1 FROM t, u WHERE t_c0 = u_c0 AND (t_c1 + u_c1) % 2 = 0");

  assertQuery(
      plan("(t_c1 + u_c1) % 2 = 1"),
      "SELECT t_c0, u_c0, u_c1 FROM t, u WHERE t_c0 = u_c0 AND (t_c1 + u_c1) % 2 = 1");

  // No rows pass filter.
  assertQuery(
      plan("(t_c1 + u_c1) % 2 < 0"),
      "SELECT t_c0, u_c0, u_c1 FROM t, u WHERE t_c0 = u_c0 AND (t_c1 + u_c1) % 2 < 0");

  // All rows pass filter.
  assertQuery(
      plan("(t_c1 + u_c1) % 2 >= 0"),
      "SELECT t_c0, u_c0, u_c1 FROM t, u WHERE t_c0 = u_c0 AND (t_c1 + u_c1) % 2 >= 0");

  // Filter expressions over join keys.
  assertQuery(
      plan("(t_c0 + u_c1) % 2 = 0"),
      "SELECT t_c0, u_c0, u_c1 FROM t, u WHERE t_c0 = u_c0 AND (t_c0 + u_c1) % 2 = 0");

  assertQuery(
      plan("(t_c1 + u_c0) % 2 = 0"),
      "SELECT t_c0, u_c0, u_c1 FROM t, u WHERE t_c0 = u_c0 AND (t_c1 + u_c0) % 2 = 0");

  // Very small output batch size.
  queryBuilder(plan("(t_c1 + u_c1) % 2 = 0"), 16)
      .assertResults(
          "SELECT t_c0, u_c0, u_c1 FROM t, u WHERE t_c0 = u_c0 AND (t_c1 + u_c1) % 2 = 0");
}

TEST_F(MergeJoinTest, leftAndRightJoinFilter) {
  // Each row on the left side has at most one match on the right side.
  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {
          makeFlatVector<int32_t>({0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50}),
          makeFlatVector<int32_t>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
      });

  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {
          makeFlatVector<int32_t>({0, 10, 20, 30, 40, 50}),
          makeFlatVector<int32_t>({0, 1, 2, 3, 4, 5}),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;
  auto leftPlan = [&](const std::string& filter) {
    return builder.newPlan()
        .values({left})
        .mergeJoin(
            {"t_c0"},
            {"u_c0"},
            builder.newPlan().values({right}).planNode(),
            filter,
            {"t_c0", "t_c1", "u_c1"},
            core::JoinType::kLeft)
        .planNode();
  };

  auto rightPlan = [&](const std::string& filter) {
    return builder.newPlan()
        .values({right})
        .mergeJoin(
            {"u_c0"},
            {"t_c0"},
            builder.newPlan().values({left}).planNode(),
            filter,
            {"t_c0", "t_c1", "u_c1"},
            core::JoinType::kRight)
        .planNode();
  };

  // Test with different output batch sizes.
  for (auto batchSize : {1, 3, 16}) {
    queryBuilder(leftPlan("(t_c1 + u_c1) % 2 = 0"), batchSize)
        .assertResults(
            "SELECT t_c0, t_c1, u_c1 FROM t LEFT JOIN u ON t_c0 = u_c0 AND (t_c1 + u_c1) % 2 = 0");

    queryBuilder(rightPlan("(t_c1 + u_c1) % 2 = 0"), batchSize)
        .assertResults(
            "SELECT t_c0, t_c1, u_c1 FROM u RIGHT JOIN t ON t_c0 = u_c0 AND (t_c1 + u_c1) % 2 = 0");
  }

  // A left-side row with multiple matches on the right side.
  left = makeRowVector(
      {"t_c0", "t_c1"},
      {
          makeFlatVector<int32_t>({5, 10}),
          makeFlatVector<int32_t>({0, 0}),
      });

  right = makeRowVector(
      {"u_c0", "u_c1"},
      {
          makeFlatVector<int32_t>({10, 10, 10, 10, 10, 10}),
          makeFlatVector<int32_t>({0, 1, 2, 3, 4, 5}),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Test with different filters and output batch sizes.
  for (auto batchSize : {1, 3, 16}) {
    for (auto filter :
         {"t_c1 + u_c1 > 3",
          "t_c1 + u_c1 < 3",
          "t_c1 + u_c1 > 100",
          "t_c1 + u_c1 < 100"}) {
      queryBuilder(leftPlan(filter), batchSize)
          .assertResults(
              fmt::format(
                  "SELECT t_c0, t_c1, u_c1 FROM t LEFT JOIN u ON t_c0 = u_c0 AND {}",
                  filter));
      queryBuilder(rightPlan(filter), batchSize)
          .assertResults(
              fmt::format(
                  "SELECT t_c0, t_c1, u_c1 FROM u RIGHT JOIN t ON t_c0 = u_c0 AND {}",
                  filter));
    }
  }
}

TEST_F(MergeJoinTest, outerJoinRejectedRowsAtOutputBoundary) {
  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {makeFlatVector<int32_t>({10, 10}), makeFlatVector<int32_t>({0, 1})});
  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {makeFlatVector<int32_t>({10, 10, 10, 10, 10, 10}),
       makeFlatVector<int32_t>({0, 1, 2, 3, 4, 5})});
  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  for (auto rightJoin : {false, true}) {
    PlanBuilder builder;
    auto plan =
        builder.values({rightJoin ? right : left})
            .mergeJoin(
                {rightJoin ? "u_c0" : "t_c0"},
                {rightJoin ? "t_c0" : "u_c0"},
                builder.newPlan().values({rightJoin ? left : right}).planNode(),
                "u_c1 > t_c1 + 10",
                {"t_c0", "t_c1", "u_c1"},
                rightJoin ? core::JoinType::kRight : core::JoinType::kLeft)
            .planNode();
    for (auto batchSize : {3, 4}) {
      queryBuilder(plan, batchSize)
          .assertResults(
              "SELECT t_c0, t_c1, u_c1 FROM t LEFT JOIN u "
              "ON t_c0 = u_c0 AND u_c1 > t_c1 + 10");
    }
  }
}

TEST_F(MergeJoinTest, fullOuterJoinRejectedRowsAtOutputBoundary) {
  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {makeFlatVector<int32_t>({10}), makeFlatVector<int32_t>({0})});
  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {makeFlatVector<int32_t>({10, 10, 10, 10, 10, 10}),
       makeFlatVector<int32_t>({0, 1, 2, 3, 4, 5})});
  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "u_c1 > t_c1 + 10",
                      {"t_c0", "t_c1", "u_c0", "u_c1"},
                      core::JoinType::kFull)
                  .planNode();
  for (auto batchSize : {3, 4, 6}) {
    SCOPED_TRACE(fmt::format("batchSize: {}", batchSize));
    queryBuilder(plan, batchSize)
        .assertResults(
            "SELECT t_c0, t_c1, u_c0, u_c1 FROM t FULL OUTER JOIN u "
            "ON t_c0 = u_c0 AND u_c1 > t_c1 + 10");
  }
}

TEST_F(MergeJoinTest, rightJoinWithDuplicateMatch) {
  // Each row on the left side has at most one match on the right side.
  auto left = makeRowVector(
      {"a", "b"},
      {
          makeNullableFlatVector<int32_t>({1, 2, 2, 2, 3, 5, 6, std::nullopt}),
          makeNullableFlatVector<double>(
              {2.0, 100.0, 1.0, 1.0, 3.0, 1.0, 6.0, std::nullopt}),
      });

  auto right = makeRowVector(
      {"c", "d"},
      {
          makeNullableFlatVector<int32_t>(
              {0, 2, 2, 2, 2, 3, 4, 5, 7, std::nullopt}),
          makeNullableFlatVector<double>(
              {0.0, 3.0, -1.0, -1.0, 3.0, 2.0, 1.0, 3.0, 7.0, std::nullopt}),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;

  auto rightPlan = builder.values({left})
                       .mergeJoin(
                           {"a"},
                           {"c"},
                           builder.newPlan().values({right}).planNode(),
                           "b < d",
                           {"a", "b", "c", "d"},
                           core::JoinType::kRight)
                       .planNode();
  AssertQueryBuilder(rightPlan, duckDbQueryRunner_)
      .assertResults("SELECT * from t RIGHT JOIN u ON a = c AND b < d");
}

TEST_F(MergeJoinTest, rightJoinFilterWithNull) {
  auto left = makeRowVector(
      {"a", "b"},
      {
          makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt}),
          makeNullableFlatVector<double>({std::nullopt, std::nullopt}),
      });

  auto right = makeRowVector(
      {"c", "d"},
      {
          makeNullableFlatVector<int32_t>(
              {std::nullopt, std::nullopt, std::nullopt}),
          makeNullableFlatVector<double>(
              {std::nullopt, std::nullopt, std::nullopt}),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;

  auto rightPlan = builder.values({left})
                       .mergeJoin(
                           {"a"},
                           {"c"},
                           builder.newPlan().values({right}).planNode(),
                           "b < d",
                           {"a", "b", "c", "d"},
                           core::JoinType::kRight)
                       .planNode();
  AssertQueryBuilder(rightPlan, duckDbQueryRunner_)
      .assertResults("SELECT * from t RIGHT JOIN u ON a = c AND b < d");
}

TEST_F(MergeJoinTest, fisrtRowsNull) {
  auto left = makeRowVector(
      {"a", "b"},
      {
          makeNullableFlatVector<int32_t>({std::nullopt, 3}),
          makeNullableFlatVector<double>({std::nullopt, 3}),
      });

  auto right = makeRowVector(
      {"c", "d"},
      {
          makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt, 3}),
          makeNullableFlatVector<double>({std::nullopt, std::nullopt, 4}),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;

  auto plan = [&](core::JoinType type) {
    return builder.newPlan()
        .values({left})
        .mergeJoin(
            {"a"},
            {"c"},
            builder.newPlan().values({right}).planNode(),
            "b < d",
            {"a", "b", "c", "d"},
            type)
        .planNode();
  };

  // Right Join
  AssertQueryBuilder(plan(core::JoinType::kRight), duckDbQueryRunner_)
      .assertResults("SELECT * from t RIGHT JOIN u ON a = c AND b < d");

  // Left Join
  AssertQueryBuilder(plan(core::JoinType::kLeft), duckDbQueryRunner_)
      .assertResults("SELECT * from t Left JOIN u ON a = c AND b < d");

  // Inner Join
  AssertQueryBuilder(plan(core::JoinType::kInner), duckDbQueryRunner_)
      .assertResults("SELECT * from t, u where a = c AND b < d");
}

// Verify that both left-side and right-side pipelines feeding the merge join
// always run single-threaded.
TEST_F(MergeJoinTest, numDrivers) {
  auto left = makeNamedRowVector("t_c0", makeFlatVector<int32_t>({1, 2, 3}));
  auto right = makeNamedRowVector("u_c0", makeFlatVector<int32_t>({0, 2, 5}));

  PlanBuilder builder;
  auto plan = builder.values({left}, true)
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}, true).planNode(),
                      "",
                      {"t_c0", "u_c0"},
                      core::JoinType::kInner)
                  .planNode();

  auto task = AssertQueryBuilder(plan).maxDrivers(5).assertResults(
      {Variant(2), Variant(2)});

  // We have two pipelines in the task and each must have 1 driver.
  EXPECT_EQ(2, task->numTotalDrivers());
  EXPECT_EQ(2, task->numFinishedDrivers());
}

TEST_F(MergeJoinTest, lazyVectors) {
  // A dataset of multiple row groups with multiple columns. We create
  // different dictionary wrappings for different columns and load the
  // rows in scope at different times. We make 11000 repeats of 300
  // followed by ascending rows. These will hit one 300 from the
  // right side and cover more than one batch, so that we test lazy
  // loading where we buffer multiple batches of input.
  auto leftVectors = makeRowVector({
      makeFlatVector<int32_t>(
          30'000, [](auto row) { return row < 11000 ? 300 : row; }),
      makeFlatVector<int64_t>(30'000, [](auto row) { return row % 23; }),
      makeFlatVector<int32_t>(30'000, [](auto row) { return row % 31; }),
      makeFlatVector<StringView>(
          30'000,
          [](auto row) {
            return StringView::makeInline(fmt::format("{}   string", row % 43));
          }),
  });

  auto rightVectors = makeRowVector(
      {"rc0", "rc1"},
      {
          makeFlatVector<int32_t>(10'000, [](auto row) { return row * 3; }),
          makeFlatVector<int64_t>(10'000, [](auto row) { return row % 31; }),
      });

  auto leftFile = writeToFile(leftVectors);
  createDuckDbTable("t", {leftVectors});

  auto rightFile = writeToFile(rightVectors);
  createDuckDbTable("u", {rightVectors});

  auto joinTypes = {
      core::JoinType::kInner,
      core::JoinType::kLeft,
      core::JoinType::kRight,
  };

  for (auto joinType : joinTypes) {
    PlanBuilder builder;
    core::PlanNodeId leftScanId;
    core::PlanNodeId rightScanId;
    auto op = builder
                  .tableScan(
                      ROW({"c0", "c1", "c2", "c3"},
                          {INTEGER(), BIGINT(), INTEGER(), VARCHAR()}))
                  .capturePlanNodeId(leftScanId)
                  .mergeJoin(
                      {"c0"},
                      {"rc0"},
                      builder.newPlan()
                          .tableScan(ROW({"rc0", "rc1"}, {INTEGER(), BIGINT()}))
                          .capturePlanNodeId(rightScanId)
                          .planNode(),
                      "c1 + rc1 < 30",
                      {"c0", "rc0", "c1", "rc1", "c2", "c3"},
                      joinType)
                  .planNode();

    AssertQueryBuilder(op, duckDbQueryRunner_)
        .split(rightScanId, makeHiveConnectorSplit(rightFile->getPath()))
        .split(leftScanId, makeHiveConnectorSplit(leftFile->getPath()))
        .assertResults(
            fmt::format(
                "SELECT c0, rc0, c1, rc1, c2, c3 FROM t {} JOIN u "
                "ON t.c0 = u.rc0 AND c1 + rc1 < 30",
                core::JoinTypeName::toName(joinType)));
  }
}

// Ensures the output of merge joins are dictionaries.
TEST_F(MergeJoinTest, dictionaryOutput) {
  auto left =
      makeNamedRowVector("t_c0", makeFlatVector<int32_t>({1, 2, 3, 4, 5}));
  auto right = makeNamedRowVector("u_c0", makeFlatVector<int32_t>({2, 4, 6}));

  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t_c0", "u_c0"},
                      core::JoinType::kInner)
                  .planFragment();

  // Run task with special callback so we can capture results without them being
  // copied/flattened.
  RowVectorPtr output;
  auto task = Task::create(
      "0",
      std::move(plan),
      0,
      core::QueryCtx::create(driverExecutor_.get()),
      Task::ExecutionMode::kParallel,
      [&](const RowVectorPtr& vector, bool drained, ContinueFuture* future) {
        VELOX_CHECK(!drained);
        if (vector) {
          output = vector;
        }
        return BlockingReason::kNotBlocked;
      });

  task->start(2);
  TaskMonitor::waitForCompletion(*task);

  for (const auto& child : output->children()) {
    EXPECT_TRUE(isDictionary(child->encoding()));
  }

  // Output can't outlive the task.
  output.reset();
}

TEST_F(MergeJoinTest, semiJoin) {
  auto left = makeNamedRowVector(
      "t0", makeNullableFlatVector<int64_t>({1, 2, 2, 6, std::nullopt}));

  auto right = makeNamedRowVector(
      "u0",
      makeNullableFlatVector<int64_t>(
          {1, 2, 2, 7, std::nullopt, std::nullopt}));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  auto testSemiJoin = [&](const std::string& filter,
                          const std::string& sql,
                          const std::vector<std::string>& outputLayout,
                          core::JoinType joinType) {
    PlanBuilder builder;
    auto plan = builder.values({left})
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values({right}).planNode(),
                        filter,
                        outputLayout,
                        joinType)
                    .planNode();
    AssertQueryBuilder(plan, duckDbQueryRunner_).assertResults(sql);
  };

  testSemiJoin(
      "t0 >1",
      "SELECT t0 FROM t where t0 IN (SELECT u0 from u) and t0 > 1",
      {"t0"},
      core::JoinType::kLeftSemiFilter);
  testSemiJoin(
      "u0 > 1",
      "SELECT u0 FROM u where u0 IN (SELECT t0 from t) and u0 > 1",
      {"u0"},
      core::JoinType::kRightSemiFilter);
}

TEST_F(MergeJoinTest, semiJoinWithMultipleMatchVectors) {
  std::vector<RowVectorPtr> leftVectors;
  for (int i = 0; i < 10; ++i) {
    leftVectors.push_back(makeNamedRowVector(
        "t0", makeFlatVector<int64_t>({i / 2, i / 2, i / 2})));
  }
  std::vector<RowVectorPtr> rightVectors;
  for (int i = 0; i < 10; ++i) {
    rightVectors.push_back(makeNamedRowVector(
        "u0", makeFlatVector<int64_t>({i / 2, i / 2, i / 2})));
  }

  createDuckDbTable("t", leftVectors);
  createDuckDbTable("u", rightVectors);

  auto testSemiJoin = [&](const std::string& filter,
                          const std::string& sql,
                          const std::vector<std::string>& outputLayout,
                          core::JoinType joinType) {
    PlanBuilder builder;
    auto plan = builder.values(leftVectors)
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values(rightVectors).planNode(),
                        filter,
                        outputLayout,
                        joinType)
                    .planNode();
    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .config(core::QueryConfig::kMaxOutputBatchRows, 1)
        .assertResults(sql);
  };

  testSemiJoin(
      "u0 > 1",
      "SELECT u0 FROM u where u0 IN (SELECT t0 from t) and u0 > 1",
      {"u0"},
      core::JoinType::kRightSemiFilter);
  testSemiJoin(
      "t0 >1",
      "SELECT t0 FROM t where t0 IN (SELECT u0 from u) and t0 > 1",
      {"t0"},
      core::JoinType::kLeftSemiFilter);
}

TEST_F(MergeJoinTest, semiJoinWithMultiMatchedRowsWithFilter) {
  auto left = makeRowVector(
      {"t0", "t1"},
      {makeNullableFlatVector<int64_t>({2, 2, 2, 2, 2}),
       makeNullableFlatVector<int64_t>({3, 2, 3, 2, 2})});

  auto right = makeRowVector(
      {"u0", "u1"},
      {makeNullableFlatVector<int64_t>({2, 2, 2, 2, 2, 2}),
       makeNullableFlatVector<int64_t>({2, 2, 2, 2, 2, 4})});

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  auto testSemiJoin = [&](const std::string& filter,
                          const std::string& sql,
                          const std::vector<std::string>& outputLayout,
                          core::JoinType joinType) {
    PlanBuilder builder;
    auto plan = builder.values(split(left, 2))
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values(split(right, 2)).planNode(),
                        filter,
                        outputLayout,
                        joinType)
                    .planNode();
    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .config(core::QueryConfig::kPreferredOutputBatchRows, 2)
        .config(core::QueryConfig::kMaxOutputBatchRows, 2)
        .assertResults(sql);
  };

  // Left Semi join With filter
  testSemiJoin(
      "t1 > u1",
      "SELECT t0, t1 FROM t where t0 IN (SELECT u0 from u where t1 > u1)",
      {"t0", "t1"},
      core::JoinType::kLeftSemiFilter);

  // Right Semi join With filter
  testSemiJoin(
      "u1 > t1",
      "SELECT u0, u1 FROM u where u0 IN (SELECT t0 from t where u1 > t1)",
      {"u0", "u1"},
      core::JoinType::kRightSemiFilter);
}

TEST_F(MergeJoinTest, semiJoinWithOneMatchedRowWithFilter) {
  auto left = makeRowVector(
      {"t0", "t1"},
      {makeNullableFlatVector<int64_t>({2, 2}),
       makeNullableFlatVector<int64_t>({3, 5})});

  auto right = makeRowVector(
      {"u0", "u1"},
      {makeNullableFlatVector<int64_t>({2, 2}),
       makeNullableFlatVector<int64_t>({1, 4})});

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  auto testSemiJoin = [&](const std::string& filter,
                          const std::string& sql,
                          const std::vector<std::string>& outputLayout,
                          core::JoinType joinType) {
    PlanBuilder builder;
    auto plan = builder.values(split(left, 2))
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values(split(right, 2)).planNode(),
                        filter,
                        outputLayout,
                        joinType)
                    .planNode();
    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .config(core::QueryConfig::kPreferredOutputBatchRows, 2)
        .config(core::QueryConfig::kMaxOutputBatchRows, 2)
        .assertResults(sql);
  };

  // Left Semi join With filter
  testSemiJoin(
      "t1 > u1",
      "SELECT t0, t1 FROM t where t0 IN (SELECT u0 from u where t1 > u1)",
      {"t0", "t1"},
      core::JoinType::kLeftSemiFilter);

  // Right Semi join With filter
  testSemiJoin(
      "u1 > t1",
      "SELECT u0, u1 FROM u where u0 IN (SELECT t0 from t where u1 > t1)",
      {"u0", "u1"},
      core::JoinType::kRightSemiFilter);
}

TEST_F(MergeJoinTest, rightJoin) {
  auto left = makeNamedRowVector(
      "t0",
      makeNullableFlatVector<int64_t>(
          {1, 2, std::nullopt, 5, 6, std::nullopt}));

  auto right = makeNamedRowVector(
      "u0",
      makeNullableFlatVector<int64_t>(
          {1, 5, 6, 8, std::nullopt, std::nullopt}));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Right join.
  PlanBuilder builder;
  auto rightPlan = builder.values({left})
                       .mergeJoin(
                           {"t0"},
                           {"u0"},
                           builder.newPlan().values({right}).planNode(),
                           "t0 > 2",
                           {"t0", "u0"},
                           core::JoinType::kRight)
                       .planNode();
  AssertQueryBuilder(rightPlan, duckDbQueryRunner_)
      .assertResults(
          "SELECT * FROM t RIGHT JOIN u ON t.t0 = u.u0 AND t.t0 > 2");

  auto leftPlan = builder.newPlan()
                      .values({right})
                      .mergeJoin(
                          {"u0"},
                          {"t0"},
                          builder.newPlan().values({left}).planNode(),
                          "t0 > 2",
                          {"t0", "u0"},
                          core::JoinType::kLeft)
                      .planNode();
  auto expectedResult = AssertQueryBuilder(leftPlan).copyResults(pool_.get());
  AssertQueryBuilder(rightPlan).assertResults(expectedResult);
}

TEST_F(MergeJoinTest, nullKeys) {
  auto left = makeNamedRowVector(
      "t0", makeNullableFlatVector<int64_t>({1, 2, 5, std::nullopt}));

  auto right = makeNamedRowVector(
      "u0",
      makeNullableFlatVector<int64_t>({1, 5, std::nullopt, std::nullopt}));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Inner join.
  PlanBuilder builder;
  auto plan = builder.newPlan()
                  .values({left})
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t0", "u0"},
                      core::JoinType::kInner)
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults("SELECT * FROM t, u WHERE t.t0 = u.u0");

  // Left join.
  plan = builder.values({left})
             .mergeJoin(
                 {"t0"},
                 {"u0"},
                 builder.newPlan().values({right}).planNode(),
                 "",
                 {"t0", "u0"},
                 core::JoinType::kLeft)
             .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults("SELECT * FROM t LEFT JOIN u ON t.t0 = u.u0");
}

TEST_F(MergeJoinTest, antiJoinWithFilter) {
  auto left = makeNamedRowVector(
      "t0",
      makeNullableFlatVector<int64_t>(
          {1, 2, 4, 5, 8, 9, std::nullopt, 10, std::nullopt}));

  auto right = makeNamedRowVector(
      "u0",
      makeNullableFlatVector<int64_t>(
          {1, 5, 6, 7, std::nullopt, std::nullopt, 8, 9, 10}));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Anti join.
  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values({right}).planNode(),
                      "t0 > 2",
                      {"t0"},
                      core::JoinType::kAnti)
                  .planNode();

  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT t0 FROM t WHERE NOT exists (select 1 from u where t0 = u0 AND t.t0 > 2 ) ");
}

TEST_F(MergeJoinTest, antiJoinFailed) {
  auto size = 1'00;
  auto left = makeNamedRowVector(
      "t0", makeFlatVector<int64_t>(size, [](auto row) { return row; }));

  auto right = makeNamedRowVector(
      "u0", makeFlatVector<int64_t>(size, [](auto row) { return row; }));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Anti join.
  PlanBuilder builder;
  auto plan = builder.values(split(left, 10))
                  .orderBy({"t0"}, false)
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t0"},
                      core::JoinType::kAnti)
                  .planNode();

  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .config(core::QueryConfig::kMaxOutputBatchRows, 10)
      .assertResults(
          "SELECT t0 FROM t WHERE NOT exists (select 1 from u where t0 = u0) ");
}

TEST_F(MergeJoinTest, antiJoinWithTwoJoinKeys) {
  auto left = makeRowVector(
      {"a", "b"},
      {makeNullableFlatVector<int32_t>(
           {1, 1, 2, 2, 3, std::nullopt, std::nullopt, 6}),
       makeNullableFlatVector<double>(
           {2.0, 2.0, 1.0, 1.0, 3.0, std::nullopt, 5.0, std::nullopt})});

  auto right = makeRowVector(
      {"c", "d"},
      {makeNullableFlatVector<int32_t>(
           {2, 2, 3, 4, std::nullopt, std::nullopt, 6}),
       makeNullableFlatVector<double>(
           {3.0, 3.0, 2.0, 1.0, std::nullopt, 5.0, std::nullopt})});

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Anti join.
  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"a"},
                      {"c"},
                      builder.newPlan().values({right}).planNode(),
                      "b < d",
                      {"a", "b"},
                      core::JoinType::kAnti)
                  .planNode();

  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT * FROM t WHERE NOT exists (select * from u where t.a = u.c and t.b < u.d)");
}

TEST_F(MergeJoinTest, matchRatioStats) {
  // Test match ratio statistics for different join scenarios.

  // Inner join with full match (all rows match).
  {
    auto left = makeNamedRowVector(
        "t0", makeNullableFlatVector<int64_t>({1, 2, 3, 4, 5}));
    auto right = makeNamedRowVector(
        "u0", makeNullableFlatVector<int64_t>({1, 2, 3, 4, 5}));

    createDuckDbTable("t", {left});
    createDuckDbTable("u", {right});

    PlanBuilder builder;
    core::PlanNodeId mergeJoinNodeId;
    auto plan = builder.values({left})
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values({right}).planNode(),
                        "",
                        {"t0", "u0"},
                        core::JoinType::kInner)
                    .capturePlanNodeId(mergeJoinNodeId)
                    .planNode();

    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .assertResults("SELECT t0, u0 FROM t, u WHERE t0 = u0");

    const auto mergeJoinStats =
        PlanNodeStats::extract(task->taskStats(), mergeJoinNodeId);
    ASSERT_EQ(mergeJoinStats.outputRows, 5);
    ASSERT_EQ(mergeJoinStats.customSum("matchedLeftRows"), 5);
    ASSERT_EQ(mergeJoinStats.customSum("matchedRightRows"), 5);
  }

  // Inner join with partial match.
  {
    auto left = makeNamedRowVector(
        "t0", makeNullableFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8}));
    auto right = makeNamedRowVector(
        "u0", makeNullableFlatVector<int64_t>({2, 4, 6, 10, 12}));

    createDuckDbTable("t", {left});
    createDuckDbTable("u", {right});

    PlanBuilder builder;
    core::PlanNodeId mergeJoinNodeId;
    auto plan = builder.values({left})
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values({right}).planNode(),
                        "",
                        {"t0", "u0"},
                        core::JoinType::kInner)
                    .capturePlanNodeId(mergeJoinNodeId)
                    .planNode();

    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .assertResults("SELECT t0, u0 FROM t, u WHERE t0 = u0");

    const auto mergeJoinStats =
        PlanNodeStats::extract(task->taskStats(), mergeJoinNodeId);
    ASSERT_EQ(mergeJoinStats.outputRows, 3);
    // Only 3 left rows match (2, 4, 6).
    ASSERT_EQ(mergeJoinStats.customSum("matchedLeftRows"), 3);
    // Only 3 right rows match (2, 4, 6).
    ASSERT_EQ(mergeJoinStats.customSum("matchedRightRows"), 3);
  }

  // Left join - all left rows appear in output.
  {
    auto left = makeNamedRowVector(
        "t0", makeNullableFlatVector<int64_t>({1, 2, 3, 4, 5}));
    auto right =
        makeNamedRowVector("u0", makeNullableFlatVector<int64_t>({2, 4}));

    createDuckDbTable("t", {left});
    createDuckDbTable("u", {right});

    PlanBuilder builder;
    core::PlanNodeId mergeJoinNodeId;
    auto plan = builder.values({left})
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values({right}).planNode(),
                        "",
                        {"t0", "u0"},
                        core::JoinType::kLeft)
                    .capturePlanNodeId(mergeJoinNodeId)
                    .planNode();

    auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .assertResults("SELECT t0, u0 FROM t LEFT JOIN u ON t0 = u0");

    const auto mergeJoinStats =
        PlanNodeStats::extract(task->taskStats(), mergeJoinNodeId);
    ASSERT_EQ(mergeJoinStats.outputRows, 5);
    // Only 2 left rows match (2, 4).
    ASSERT_EQ(mergeJoinStats.customSum("matchedLeftRows"), 2);
    ASSERT_EQ(mergeJoinStats.customSum("matchedRightRows"), 2);
  }

  // Join with duplicate keys (cartesian product).
  {
    auto left = makeNamedRowVector(
        "t0", makeNullableFlatVector<int64_t>({1, 1, 1, 2, 2}));
    auto right = makeNamedRowVector(
        "u0", makeNullableFlatVector<int64_t>({1, 1, 2, 2, 2}));

    createDuckDbTable("t", {left});
    createDuckDbTable("u", {right});

    PlanBuilder builder;
    core::PlanNodeId mergeJoinNodeId;
    auto plan = builder.values({left})
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values({right}).planNode(),
                        "",
                        {"t0", "u0"},
                        core::JoinType::kInner)
                    .capturePlanNodeId(mergeJoinNodeId)
                    .planNode();

    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .assertResults("SELECT t0, u0 FROM t, u WHERE t0 = u0");

    const auto mergeJoinStats =
        PlanNodeStats::extract(task->taskStats(), mergeJoinNodeId);
    ASSERT_EQ(mergeJoinStats.outputRows, 12);
    // 3 left rows with key=1 and 2 left rows with key=2.
    ASSERT_EQ(mergeJoinStats.customSum("matchedLeftRows"), 5);
    // 2 right rows with key=1 and 3 right rows with key=2.
    ASSERT_EQ(mergeJoinStats.customSum("matchedRightRows"), 5);
  }
}

TEST_F(MergeJoinTest, planNodeStats) {
  // A MergeJoin node is implemented by two operators sharing its plan node id:
  // the MergeJoin operator (left input) and a CallbackSink feeding the right.
  auto left = makeNamedRowVector(
      "t0", makeNullableFlatVector<int64_t>({1, 2, 3, 4, 5}));
  auto right = makeNamedRowVector(
      "u0", makeNullableFlatVector<int64_t>({1, 2, 3, 4, 5}));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;
  core::PlanNodeId mergeJoinNodeId;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t0", "u0"},
                      core::JoinType::kInner)
                  .capturePlanNodeId(mergeJoinNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .assertResults("SELECT t0, u0 FROM t, u WHERE t0 = u0");

  const auto stats = PlanNodeStats::extract(task->taskStats(), mergeJoinNodeId);

  // Two operators implement this one plan node.
  ASSERT_EQ(stats.operatorStats.size(), 2);
  // Node input = left (5) + right (5).
  EXPECT_EQ(stats.inputRows, 10);
  EXPECT_EQ(stats.outputRows, 5);
}

// The streaming path emits a left equal-key group in installments: it drops the
// batches it has consumed and picks the group up again when the next ones
// arrive. What that can get wrong is a row duplicated or dropped where an
// installment ends, so each case below puts a group boundary somewhere
// different relative to the input batches and the output vector. Every case
// runs with streaming off and on, so the two paths have to agree with the
// reference and with each other.
TEST_F(MergeJoinTest, streamLeftSideInstallmentBoundaries) {
  struct {
    const char* name;
    std::vector<int32_t> leftKeys;
    std::vector<int32_t> rightKeys;
    int32_t leftBatchSize;
    int32_t rightBatchSize;
    int32_t outputBatchRows;
  } testCases[] = {
      // Wider than a batch, so the group is released and resumed twice.
      {"group spans three left batches", {0, 0, 0, 0, 0, 0}, {0}, 2, 1, 4},
      // The group ends exactly where a batch does, so the next batch opens a
      // new group instead of continuing this one.
      {"group ends on a batch boundary", {0, 0, 0, 0, 1, 1}, {0, 1}, 2, 1, 4},
      // The group ends mid batch, so one batch holds the tail of one group and
      // the head of the next.
      {"group ends mid batch", {0, 0, 0, 1, 1, 1}, {0, 1}, 2, 1, 4},
      // Release and resume repeatedly within one query.
      {"consecutive spanning groups",
       {0, 0, 0, 1, 1, 1, 2, 2, 2},
       {0, 1, 2},
       2,
       2,
       4},
      // Several right rows per key, so each left row replays the whole right
      // group and the output can fill part way through one left row.
      {"right group wider than one row", {0, 0, 0, 0}, {0, 0, 0}, 2, 2, 5},
      // An output boundary on every row, coinciding with installment
      // boundaries as often as possible.
      {"output batch of one row", {0, 0, 0, 0}, {0, 0}, 2, 1, 1},
      // A left key with nothing on the right, taking the no-match path through
      // the same group machinery. Only the left join emits these.
      {"left key with no right match", {0, 0, 0, 1, 1, 1}, {0}, 2, 1, 4},
  };

  // Values are globally unique so a duplicated or dropped row is visible, not
  // masked by an identical row elsewhere in the group.
  const auto makeBatches = [&](const std::vector<int32_t>& keys,
                               int32_t batchSize,
                               const std::string& keyName,
                               const std::string& valueName) {
    const auto numRows = static_cast<int32_t>(keys.size());
    std::vector<RowVectorPtr> batches;
    for (int32_t row = 0; row < numRows; row += batchSize) {
      const int32_t size = std::min<int32_t>(batchSize, numRows - row);
      const std::vector<int32_t> batchKeys(
          keys.begin() + row, keys.begin() + row + size);
      batches.push_back(makeRowVector(
          {keyName, valueName},
          {makeFlatVector<int32_t>(batchKeys),
           makeFlatVector<int32_t>(
               size, [&](vector_size_t i) { return row + i; })}));
    }
    return batches;
  };

  for (const auto& testCase : testCases) {
    auto leftInput =
        makeBatches(testCase.leftKeys, testCase.leftBatchSize, "t0", "t1");
    auto rightInput =
        makeBatches(testCase.rightKeys, testCase.rightBatchSize, "u0", "u1");

    createDuckDbTable("t", leftInput);
    createDuckDbTable("u", rightInput);

    for (auto joinType : {core::JoinType::kInner, core::JoinType::kLeft}) {
      for (const auto* streamLeft : {"false", "true"}) {
        SCOPED_TRACE(
            fmt::format(
                "{} joinType={} streamLeft={}",
                testCase.name,
                core::JoinTypeName::toName(joinType),
                streamLeft));
        PlanBuilder builder;
        auto plan = builder.values(leftInput)
                        .mergeJoin(
                            {"t0"},
                            {"u0"},
                            builder.newPlan().values(rightInput).planNode(),
                            "",
                            {"t0", "t1", "u1"},
                            joinType)
                        .planNode();

        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .config(core::QueryConfig::kMergeJoinStreamLeftSide, streamLeft)
            .config(
                core::QueryConfig::kPreferredOutputBatchRows,
                testCase.outputBatchRows)
            .assertResults(
                fmt::format(
                    "SELECT t0, t1, u1 FROM t {} JOIN u ON t.t0 = u.u0",
                    core::JoinTypeName::toName(joinType)));
      }
    }
  }
}

// The config only applies to inner joins and unfiltered left joins. Everywhere
// else it has to be inert rather than merely harmless: these shapes revisit the
// left group, so releasing a batch would drop rows still needed.
TEST_F(MergeJoinTest, streamLeftSideInertWhereUnsupported) {
  // One key spanning four left batches, so streaming would have plenty to
  // release if it wrongly engaged.
  std::vector<RowVectorPtr> leftInput;
  leftInput.reserve(4);
  for (int32_t batch = 0; batch < 4; ++batch) {
    leftInput.push_back(makeRowVector(
        {"t0", "t1"},
        {makeFlatVector<int32_t>(4, [](auto) { return 1; }),
         makeFlatVector<int32_t>(
             4, [batch](auto row) { return batch * 4 + row; })}));
  }
  auto right = makeRowVector(
      {"u0", "u1"},
      {makeFlatVector<int32_t>({1}), makeFlatVector<int32_t>({100})});

  createDuckDbTable("t", leftInput);
  createDuckDbTable("u", {right});

  struct {
    const char* name;
    core::JoinType joinType;
    std::string filter;
    std::string duckDbSql;
  } testCases[] = {
      {"filtered left join",
       core::JoinType::kLeft,
       "t1 >= 0",
       "SELECT t0, t1, u1 FROM t LEFT JOIN u ON t0 = u0 AND t1 >= 0"},
      {"right join",
       core::JoinType::kRight,
       "",
       "SELECT t0, t1, u1 FROM t RIGHT JOIN u ON t.t0 = u.u0"},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    core::PlanNodeId mergeJoinNodeId;
    PlanBuilder builder;
    auto plan = builder.values(leftInput)
                    .mergeJoin(
                        {"t0"},
                        {"u0"},
                        builder.newPlan().values({right}).planNode(),
                        testCase.filter,
                        {"t0", "t1", "u1"},
                        testCase.joinType)
                    .capturePlanNodeId(mergeJoinNodeId)
                    .planNode();

    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .config(core::QueryConfig::kMergeJoinStreamLeftSide, "true")
                    .config(core::QueryConfig::kPreferredOutputBatchRows, 3)
                    .assertResults(testCase.duckDbSql);

    const auto mergeJoinStats =
        PlanNodeStats::extract(task->taskStats(), mergeJoinNodeId);
    ASSERT_EQ(mergeJoinStats.customSum("streamedLeftBatches"), 0);
  }
}

TEST_F(MergeJoinTest, streamLeftSideWithFilter) {
  std::vector<RowVectorPtr> leftInput;
  constexpr int32_t kBatches = 16;
  constexpr int32_t kRows = 8;
  leftInput.reserve(kBatches);
  for (int32_t batch = 0; batch < kBatches; ++batch) {
    leftInput.push_back(makeRowVector(
        {"t0", "t1", "t2"},
        {makeFlatVector<int32_t>(kRows, [](auto) { return 1; }),
         makeFlatVector<int32_t>(
             kRows, [batch](auto row) { return batch * kRows + row; }),
         makeFlatVector<int32_t>(
             kRows,
             [batch](auto row) { return (batch * kRows + row) % 5; },
             [batch](auto row) { return (batch * kRows + row) % 7 == 0; })}));
  }
  leftInput.push_back(makeRowVector(
      {"t0", "t1", "t2"},
      {makeFlatVector<int32_t>({2, 3, 4}),
       makeFlatVector<int32_t>({128, 129, 130}),
       makeNullableFlatVector<int32_t>({2, std::nullopt, 4})}));
  std::vector<RowVectorPtr> rightInput{
      makeRowVector(
          {"u0", "u1", "u2"},
          {makeFlatVector<int32_t>({1, 1, 1, 1}),
           makeFlatVector<int32_t>({0, 1, 2, 3}),
           makeNullableFlatVector<int32_t>({-1, 0, 3, std::nullopt})}),
      makeRowVector(
          {"u0", "u1", "u2"},
          {makeFlatVector<int32_t>({1, 2, 2, 5}),
           makeFlatVector<int32_t>({4, 5, 6, 7}),
           makeNullableFlatVector<int32_t>({2, 0, 5, std::nullopt})})};
  createDuckDbTable("t", leftInput);
  createDuckDbTable("u", rightInput);

  for (const auto* filter :
       {"coalesce(t2, CAST(0 AS INTEGER)) >= 0",
        "coalesce(t2, CAST(0 AS INTEGER)) < 0",
        "t2 < u2",
        "t1 < u1",
        "CAST(NULL AS BOOLEAN)"}) {
    for (const auto* streamLeft : {"false", "true"}) {
      for (const auto* outputBatchRows : {"3", "17"}) {
        SCOPED_TRACE(
            fmt::format(
                "filter={} streamLeft={} outputBatchRows={}",
                filter,
                streamLeft,
                outputBatchRows));
        core::PlanNodeId joinId;
        PlanBuilder builder;
        auto plan = builder.values(leftInput)
                        .mergeJoin(
                            {"t0"},
                            {"u0"},
                            builder.newPlan().values(rightInput).planNode(),
                            filter,
                            {"t1", "u1"})
                        .capturePlanNodeId(joinId)
                        .planNode();
        auto task =
            AssertQueryBuilder(plan, duckDbQueryRunner_)
                .config(core::QueryConfig::kMergeJoinStreamLeftSide, streamLeft)
                .config(
                    core::QueryConfig::kPreferredOutputBatchRows,
                    outputBatchRows)
                .assertResults(
                    fmt::format(
                        "SELECT t1, u1 FROM t JOIN u ON t0 = u0 AND ({})",
                        filter));
        const auto streamedBatches =
            PlanNodeStats::extract(task->taskStats(), joinId)
                .customSum("streamedLeftBatches");
        if (streamLeft == std::string_view("true")) {
          ASSERT_GT(streamedBatches, 0);
        } else {
          ASSERT_EQ(streamedBatches, 0);
        }
      }
    }
  }
}

TEST_F(MergeJoinTest, streamLeftSideMultiBatchKeyGroup) {
  // Key 1 fills three whole batches and spills into a fourth, so the group is
  // complete only after five batches. Keys either side of it catch an
  // off-by-one at the group boundaries.
  std::vector<RowVectorPtr> leftInput;
  leftInput.push_back(makeRowVector(
      {"t0", "t1"},
      {makeFlatVector<int32_t>({0, 0, 1, 1, 1, 1, 1, 1, 1, 1}),
       makeFlatVector<int32_t>(10, [](auto row) { return row; })}));
  for (int batch = 0; batch < 3; ++batch) {
    leftInput.push_back(makeRowVector(
        {"t0", "t1"},
        {makeFlatVector<int32_t>(10, [](auto) { return 1; }),
         makeFlatVector<int32_t>(
             10, [batch](auto row) { return 100 + batch * 10 + row; })}));
  }
  leftInput.push_back(makeRowVector(
      {"t0", "t1"},
      {makeFlatVector<int32_t>({1, 1, 2, 2, 2, 3, 4, 5, 6, 7}),
       makeFlatVector<int32_t>(10, [](auto row) { return 200 + row; })}));

  // Several right rows per key so each left row expands, plus key 8 with no
  // left match and keys 3/5/7 with no right match to cover null-filling.
  std::vector<RowVectorPtr> rightInput;
  rightInput.push_back(makeRowVector(
      {"u0", "u1"},
      {makeFlatVector<int32_t>({0, 1, 1, 1, 2}),
       makeFlatVector<int32_t>({10, 11, 12, 13, 14})}));
  rightInput.push_back(makeRowVector(
      {"u0", "u1"},
      {makeFlatVector<int32_t>({2, 4, 6, 8, 8}),
       makeFlatVector<int32_t>({15, 16, 17, 18, 19})}));

  createDuckDbTable("t", leftInput);
  createDuckDbTable("u", rightInput);

  for (auto joinType : {core::JoinType::kInner, core::JoinType::kLeft}) {
    for (const auto* streamLeft : {"false", "true"}) {
      SCOPED_TRACE(
          fmt::format(
              "joinType={} streamLeft={}",
              core::JoinTypeName::toName(joinType),
              streamLeft));
      core::PlanNodeId mergeJoinNodeId;
      PlanBuilder builder;
      auto plan = builder.values(leftInput)
                      .mergeJoin(
                          {"t0"},
                          {"u0"},
                          builder.newPlan().values(rightInput).planNode(),
                          "",
                          {"t0", "t1", "u1"},
                          joinType)
                      .capturePlanNodeId(mergeJoinNodeId)
                      .planNode();

      auto task =
          AssertQueryBuilder(plan, duckDbQueryRunner_)
              .config(core::QueryConfig::kMergeJoinStreamLeftSide, streamLeft)
              // Small output batches force the cursor path, so a group is
              // emitted across several getOutput() calls as well as several
              // input batches.
              .config(core::QueryConfig::kPreferredOutputBatchRows, 7)
              .assertResults(
                  fmt::format(
                      "SELECT t0, t1, u1 FROM t {} JOIN u ON t.t0 = u.u0",
                      core::JoinTypeName::toName(joinType)));

      // Output is identical with the config on and off, so this stat is the
      // only sign that streaming engaged at all. Key 1 spans five batches, so
      // a streamed run has to drop some; without it the config could quietly
      // become inert and every result assertion above would still pass.
      const auto mergeJoinStats =
          PlanNodeStats::extract(task->taskStats(), mergeJoinNodeId);
      const auto streamedBatches =
          mergeJoinStats.customSum("streamedLeftBatches");
      if (streamLeft == std::string_view("true")) {
        ASSERT_GT(streamedBatches, 0);
      } else {
        ASSERT_EQ(streamedBatches, 0);
      }
    }
  }
}

TEST_F(MergeJoinTest, antiJoinWithUniqueJoinKeys) {
  auto left = makeRowVector(
      {"a", "b"},
      {makeNullableFlatVector<int32_t>(
           {1, 1, 2, 2, 3, std::nullopt, std::nullopt, 6}),
       makeNullableFlatVector<double>(
           {2.0, 2.0, 1.0, 1.0, 3.0, std::nullopt, 5.0, std::nullopt})});

  auto right = makeRowVector(
      {"c", "d"},
      {makeNullableFlatVector<int32_t>({2, 3, 4, std::nullopt, 6}),
       makeNullableFlatVector<double>({3.0, 2.0, 1.0, 5.0, std::nullopt})});

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Anti join.
  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"a"},
                      {"c"},
                      builder.newPlan().values({right}).planNode(),
                      "b < d",
                      {"a", "b"},
                      core::JoinType::kAnti)
                  .planNode();

  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT * FROM t WHERE NOT exists (select * from u where t.a = u.c and t.b < u.d)");
}

TEST_F(MergeJoinTest, antiJoinNoFilter) {
  auto left = makeNamedRowVector(
      "t0",
      makeNullableFlatVector<int64_t>(
          {1, 2, 4, 5, 8, 9, std::nullopt, 10, std::nullopt}));

  auto right = makeNamedRowVector(
      "u0",
      makeNullableFlatVector<int64_t>(
          {1, 5, 6, 7, std::nullopt, std::nullopt, 8, 9, 10}));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Anti join.
  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t0"},
                      core::JoinType::kAnti)
                  .planNode();

  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT t0 FROM t WHERE NOT exists (select 1 from u where t0 = u0)");
}

TEST_F(MergeJoinTest, fullOuterJoin) {
  auto left = makeNamedRowVector(
      "t0",
      makeNullableFlatVector<int64_t>(
          {1, 2, std::nullopt, 5, 6, std::nullopt}));

  auto right = makeNamedRowVector(
      "u0",
      makeNullableFlatVector<int64_t>(
          {1, 5, 6, 8, std::nullopt, std::nullopt}));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Full outer join.
  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values({right}).planNode(),
                      "t0 > 2",
                      {"t0", "u0"},
                      core::JoinType::kFull)
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT * FROM t FULL OUTER JOIN u ON t.t0 = u.u0 AND t.t0 > 2");
}

TEST_F(MergeJoinTest, fullOuterJoinNoFilter) {
  auto left = makeRowVector(
      {"t0", "t1", "t2", "t3"},
      {makeNullableFlatVector<int64_t>(
           {7854252584298216695,
            5874550437257860379,
            6694700278390749883,
            6952978413716179087,
            2785313305792069690,
            5306984336093303849,
            2249699434807719017,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            8814597374860168988}),
       makeNullableFlatVector<int64_t>(
           {1, 2, 3, 4, 5, 6, 7, std::nullopt, 8, 9, 10}),
       makeNullableFlatVector<bool>(
           {false,
            true,
            false,
            false,
            false,
            true,
            true,
            false,
            true,
            false,
            false}),
       makeNullableFlatVector<int64_t>(
           {58, 112, 125, 52, 69, 39, 73, 29, 101, std::nullopt, 51})});

  auto right = makeRowVector(
      {"u0", "u1", "u2", "u3"},
      {makeNullableFlatVector<int64_t>({std::nullopt}),
       makeNullableFlatVector<int64_t>({11}),
       makeNullableFlatVector<bool>({false}),
       makeNullableFlatVector<int64_t>({77})});

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Full outer join.
  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t0", "t1", "t2", "t3"},
                      {"u0", "u1", "u2", "u3"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t0", "t1"},
                      core::JoinType::kFull)
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT t0, t1 FROM t FULL OUTER JOIN u ON t3 = u3 and t2 = u2 and t1 = u1 and t.t0 = u.u0");
}

TEST_F(MergeJoinTest, fullOuterJoinWithNullCompare) {
  auto right = makeRowVector(
      {"u0", "u1"},
      {makeNullableFlatVector<bool>({false, true}),
       makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt})});

  auto left = makeRowVector(
      {"t0", "t1"},
      {makeNullableFlatVector<bool>({false, false, std::nullopt}),
       makeNullableFlatVector<int64_t>(
           {std::nullopt, 1195665568, std::nullopt})});

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Full outer join.
  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t0", "t1"},
                      {"u0", "u1"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t0", "t1", "u0", "u1"},
                      core::JoinType::kFull)
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT t0, t1, u0, u1 FROM t FULL OUTER JOIN u ON t.t0 = u.u0 and t1 = u1");
}

TEST_F(MergeJoinTest, complexTypedFilter) {
  constexpr vector_size_t size{1000};

  auto right = makeNamedRowVector(
      "u_c0", makeFlatVector<int32_t>(size, [](auto row) { return row * 2; }));

  auto testComplexTypedFilter =
      [&](const std::vector<RowVectorPtr>& left,
          const std::string& filter,
          const std::string& queryFilter,
          const std::vector<std::string>& outputLayout) {
        createDuckDbTable("t", left);
        createDuckDbTable("u", {right});
        PlanBuilder builder;
        auto plan = builder.values(left)
                        .mergeJoin(
                            {"t_c0"},
                            {"u_c0"},
                            builder.newPlan().values({right}).planNode(),
                            filter,
                            outputLayout,
                            core::JoinType::kLeft)
                        .planNode();

        std::string outputs;
        for (auto i = 0; i < outputLayout.size(); ++i) {
          outputs += std::move(outputLayout[i]);
          if (i + 1 < outputLayout.size()) {
            outputs += ", ";
          }
        }

        for (size_t outputBatchSize : {1000, 1024, 13}) {
          queryBuilder(plan, outputBatchSize)
              .assertResults(
                  fmt::format(
                      "SELECT {} FROM t LEFT JOIN u ON t_c0 = u_c0 AND {}",
                      outputs,
                      queryFilter));
        }
      };

  std::vector<std::vector<std::string>> outputLayouts{
      {"t_c0", "u_c0"}, {"t_c0", "u_c0", "t_c1"}};

  {
    const std::vector<std::vector<int32_t>> pattern{
        {1},
        {1, 2},
        {1, 2, 4},
        {1, 2, 4, 8},
        {1, 2, 4, 8, 16},
    };
    std::vector<std::vector<int32_t>> arrayVector;
    arrayVector.reserve(size);
    for (auto i = 0; i < size / pattern.size(); ++i) {
      arrayVector.insert(arrayVector.end(), pattern.begin(), pattern.end());
    }
    auto left = {
        makeRowVector(
            {"t_c0", "t_c1"},
            {makeFlatVector<int32_t>(size, [](auto row) { return row; }),
             makeArrayVector<int32_t>(arrayVector)}),
        makeRowVector(
            {"t_c0", "t_c1"},
            {makeFlatVector<int32_t>(
                 size, [size](auto row) { return size + row * 2; }),
             makeArrayVector<int32_t>(arrayVector)})};

    for (const auto& outputLayout : outputLayouts) {
      testComplexTypedFilter(
          left, "array_max(t_c1) >= 8", "list_max(t_c1) >= 8", outputLayout);
    }
  }

  {
    auto sizeAt = [](vector_size_t row) { return row % 5; };
    auto keyAt = [](vector_size_t row) { return row % 11; };
    auto valueAt = [](vector_size_t row) { return row % 13; };
    auto keys = makeArrayVector<int64_t>(size, sizeAt, keyAt);
    auto values = makeArrayVector<int32_t>(size, sizeAt, valueAt);

    auto mapVector =
        makeMapVector<int64_t, int32_t>(size, sizeAt, keyAt, valueAt);

    auto left = {
        makeRowVector(
            {"t_c0", "t_c1"},
            {makeFlatVector<int32_t>(size, [](auto row) { return row; }),
             mapVector}),
        makeRowVector(
            {"t_c0", "t_c1"},
            {makeFlatVector<int32_t>(
                 size, [size](auto row) { return size + row * 2; }),
             mapVector})};

    for (const auto& outputLayout : outputLayouts) {
      testComplexTypedFilter(
          left, "cardinality(t_c1) > 4", "cardinality(t_c1) > 4", outputLayout);
    }
  }
}

DEBUG_ONLY_TEST_F(MergeJoinTest, failureOnRightSide) {
  // Test that the Task terminates cleanly when the right side of the join
  // throws an exception.

  auto leftKeys = makeFlatVector<int32_t>(1'234, [](auto row) { return row; });
  auto rightKeys = makeFlatVector<int32_t>(1'234, [](auto row) { return row; });
  std::vector<RowVectorPtr> left;
  auto payload = makeFlatVector<int32_t>(
      leftKeys->size(), [](auto row) { return row * 10; });
  left.push_back(makeRowVector({leftKeys, payload}));

  std::vector<RowVectorPtr> right;
  payload = makeFlatVector<int32_t>(
      rightKeys->size(), [](auto row) { return row * 20; });
  right.push_back(makeRowVector({rightKeys, payload}));

  createDuckDbTable("t", left);
  createDuckDbTable("u", right);

  // Test INNER join.
  PlanBuilder builder;
  auto plan = builder.values(left)
                  .mergeJoin(
                      {"c0"},
                      {"u_c0"},
                      builder.newPlan()
                          .values(right)
                          .project({"c1 AS u_c1", "c0 AS u_c0"})
                          .planNode(),
                      "",
                      {"c0", "c1", "u_c1"},
                      core::JoinType::kInner)
                  .planNode();

  std::atomic_bool nextCalled = false;
  folly::EventCount nextCalledWait;
  std::atomic_bool enqueueCalled = false;

  // The left side will call next to fetch data from the right side.  We want
  // this to be called at least once to ensure consumerPromise_ is created in
  // the MergeSource.
  SCOPED_TESTVALUE_SET(
      "facebook::velox::exec::MergeJoinSource::next",
      std::function<void(const MergeJoinSource*)>([&](const MergeJoinSource*) {
        nextCalled = true;
        nextCalledWait.notifyAll();
      }));

  SCOPED_TESTVALUE_SET(
      "facebook::velox::exec::MergeJoinSource::enqueue",
      std::function<void(const MergeJoinSource*)>([&](const MergeJoinSource*) {
        // Only call this the first time, otherwise if we throw an exception
        // during Driver.close the process will crash.
        if (!enqueueCalled.load()) {
          // The first time the right side calls enqueue, wait for the left side
          // to call next.  Since enqueue never finished executing there won't
          // be any data available and enqueue will create a consumerPromise_.
          enqueueCalled = true;
          nextCalledWait.await([&]() { return nextCalled.load(); });
          // Throw an exception so that the task terminates and consumerPromise_
          // is not fulfilled.
          VELOX_FAIL("Expected");
        }
      }));

  // Use very small output batch size.
  VELOX_ASSERT_THROW(
      queryBuilder(plan, 16).assertResults(
          "SELECT t.c0, t.c1, u.c1 FROM t, u WHERE t.c0 = u.c0"),
      "Expected");

  TaskMonitor::waitForAllTasksDeleted();
}

TEST_F(MergeJoinTest, barrier) {
  auto right = makeRowVector(
      {"u0", "u1"},
      {makeFlatVector<int32_t>(1'024, [](auto row) { return row / 3; }),
       makeFlatVector<int32_t>(1'024, [](auto row) { return row; })});

  auto left = makeRowVector(
      {"t0", "t1"},
      {makeFlatVector<int32_t>(1'024, [](auto row) { return row / 6; }),
       makeFlatVector<int32_t>(1'024, [](auto row) { return row; })});

  auto leftFile = writeToFile(left);
  auto rightFile = writeToFile(right);

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});
  struct {
    bool hasBarrier;
    bool serialExecution;

    std::string toString() const {
      return fmt::format(
          "hasBarrier: {}, serialExecution: {}", hasBarrier, serialExecution);
    }
  } testSettings[] = {
      {false, false},
      {false, true},
      {true, false},
      {true, true},
  };

  {
    // Inner join.
    PlanBuilder builder;
    core::PlanNodeId leftNodeId;
    core::PlanNodeId rightNodeId;
    auto plan =
        builder.startTableScan()
            .outputType(std::static_pointer_cast<const RowType>(left->type()))
            .endTableScan()
            .capturePlanNodeId(leftNodeId)
            .mergeJoin(
                {"t0"},
                {"u0"},
                builder.newPlan()
                    .startTableScan()
                    .outputType(
                        std::static_pointer_cast<const RowType>(right->type()))
                    .endTableScan()
                    .capturePlanNodeId(rightNodeId)
                    .planNode(),
                "",
                {"t0", "t1", "u0", "u1"},
                core::JoinType::kInner)
            .planNode();
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.toString());
      const auto task =
          AssertQueryBuilder(plan, duckDbQueryRunner_)
              .barrierExecution(testData.hasBarrier)
              .serialExecution(testData.serialExecution)
              .maxDrivers(testData.serialExecution ? 1 : 3)
              .split(leftNodeId, makeHiveConnectorSplit(leftFile->getPath()))
              .split(rightNodeId, makeHiveConnectorSplit(rightFile->getPath()))
              .config(core::QueryConfig::kMaxOutputBatchRows, 32)
              .assertResults(
                  "SELECT t0, t1, u0, u1 FROM t INNER JOIN u ON t.t0 = u.u0");
      ASSERT_EQ(task->taskStats().numBarriers, testData.hasBarrier ? 1 : 0);
      ASSERT_EQ(
          task->taskStats().numFinishedSplits,
          (testData.hasBarrier || !testData.serialExecution) ? 2 : 1);
    }
  }

  {
    // Full join.
    PlanBuilder builder;
    core::PlanNodeId leftNodeId;
    core::PlanNodeId rightNodeId;
    auto plan =
        builder.startTableScan()
            .outputType(std::static_pointer_cast<const RowType>(left->type()))
            .endTableScan()
            .capturePlanNodeId(leftNodeId)
            .mergeJoin(
                {"t0"},
                {"u0"},
                builder.newPlan()
                    .startTableScan()
                    .outputType(
                        std::static_pointer_cast<const RowType>(right->type()))
                    .endTableScan()
                    .capturePlanNodeId(rightNodeId)
                    .planNode(),
                "",
                {"t0", "t1", "u0", "u1"},
                core::JoinType::kFull)
            .planNode();
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.toString());
      const auto task =
          AssertQueryBuilder(plan, duckDbQueryRunner_)
              .barrierExecution(testData.hasBarrier)
              .serialExecution(testData.serialExecution)
              .maxDrivers(testData.serialExecution ? 1 : 3)
              .split(leftNodeId, makeHiveConnectorSplit(leftFile->getPath()))
              .split(rightNodeId, makeHiveConnectorSplit(rightFile->getPath()))
              .config(core::QueryConfig::kMaxOutputBatchRows, 32)
              .assertResults(
                  "SELECT t0, t1, u0, u1 FROM t FULL OUTER JOIN u ON t.t0 = u.u0");
      ASSERT_EQ(task->taskStats().numBarriers, testData.hasBarrier ? 1 : 0);
      ASSERT_EQ(task->taskStats().numFinishedSplits, 2);
    }
  }

  {
    // Right join.
    PlanBuilder builder;
    core::PlanNodeId leftNodeId;
    core::PlanNodeId rightNodeId;
    auto plan =
        builder.startTableScan()
            .outputType(std::static_pointer_cast<const RowType>(left->type()))
            .endTableScan()
            .capturePlanNodeId(leftNodeId)
            .mergeJoin(
                {"t0"},
                {"u0"},
                builder.newPlan()
                    .startTableScan()
                    .outputType(
                        std::static_pointer_cast<const RowType>(right->type()))
                    .endTableScan()
                    .capturePlanNodeId(rightNodeId)
                    .planNode(),
                "",
                {"t0", "t1", "u0", "u1"},
                core::JoinType::kRight)
            .planNode();
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.toString());
      const auto task =
          AssertQueryBuilder(plan, duckDbQueryRunner_)
              .barrierExecution(testData.hasBarrier)
              .serialExecution(testData.serialExecution)
              .maxDrivers(testData.serialExecution ? 1 : 3)
              .split(leftNodeId, makeHiveConnectorSplit(leftFile->getPath()))
              .split(rightNodeId, makeHiveConnectorSplit(rightFile->getPath()))
              .config(core::QueryConfig::kMaxOutputBatchRows, 32)
              .assertResults(
                  "SELECT t0, t1, u0, u1 FROM t RIGHT JOIN u ON t.t0 = u.u0");
      ASSERT_EQ(task->taskStats().numBarriers, testData.hasBarrier ? 1 : 0);
      ASSERT_EQ(task->taskStats().numFinishedSplits, 2);
    }
  }

  {
    // Left join.
    PlanBuilder builder;
    core::PlanNodeId leftNodeId;
    core::PlanNodeId rightNodeId;
    auto plan =
        builder.startTableScan()
            .outputType(std::static_pointer_cast<const RowType>(left->type()))
            .endTableScan()
            .capturePlanNodeId(leftNodeId)
            .mergeJoin(
                {"t0"},
                {"u0"},
                builder.newPlan()
                    .startTableScan()
                    .outputType(
                        std::static_pointer_cast<const RowType>(right->type()))
                    .endTableScan()
                    .capturePlanNodeId(rightNodeId)
                    .planNode(),
                "",
                {"t0", "t1", "u0", "u1"},
                core::JoinType::kLeft)
            .planNode();
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.toString());
      const auto task =
          AssertQueryBuilder(plan, duckDbQueryRunner_)
              .barrierExecution(testData.hasBarrier)
              .serialExecution(testData.serialExecution)
              .maxDrivers(testData.serialExecution ? 1 : 3)
              .split(leftNodeId, makeHiveConnectorSplit(leftFile->getPath()))
              .split(rightNodeId, makeHiveConnectorSplit(rightFile->getPath()))
              .config(core::QueryConfig::kMaxOutputBatchRows, 32)
              .assertResults(
                  "SELECT t0, t1, u0, u1 FROM t LEFT JOIN u ON t.t0 = u.u0");
      ASSERT_EQ(task->taskStats().numBarriers, testData.hasBarrier ? 1 : 0);
      ASSERT_EQ(
          task->taskStats().numFinishedSplits,
          (testData.hasBarrier || !testData.serialExecution) ? 2 : 1);
    }
  }

  {
    // Anti join.
    PlanBuilder builder;
    core::PlanNodeId leftNodeId;
    core::PlanNodeId rightNodeId;
    auto plan =
        builder.startTableScan()
            .outputType(std::static_pointer_cast<const RowType>(left->type()))
            .endTableScan()
            .capturePlanNodeId(leftNodeId)
            .mergeJoin(
                {"t0"},
                {"u0"},
                builder.newPlan()
                    .startTableScan()
                    .outputType(
                        std::static_pointer_cast<const RowType>(right->type()))
                    .endTableScan()
                    .capturePlanNodeId(rightNodeId)
                    .planNode(),
                "",
                {"t0", "t1"},
                core::JoinType::kAnti)
            .planNode();
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.toString());
      const auto task =
          AssertQueryBuilder(plan, duckDbQueryRunner_)
              .barrierExecution(testData.hasBarrier)
              .serialExecution(testData.serialExecution)
              .maxDrivers(testData.serialExecution ? 1 : 3)
              .split(leftNodeId, makeHiveConnectorSplit(leftFile->getPath()))
              .split(rightNodeId, makeHiveConnectorSplit(rightFile->getPath()))
              .config(core::QueryConfig::kMaxOutputBatchRows, 32)
              .assertResults(
                  "SELECT t0, t1 FROM t WHERE NOT exists (select u0, u1 from u where t0 = u0)");
      ASSERT_EQ(task->taskStats().numBarriers, testData.hasBarrier ? 1 : 0);
      ASSERT_EQ(
          task->taskStats().numFinishedSplits,
          (testData.hasBarrier || !testData.serialExecution) ? 2 : 1);
    }
  }
  TaskMonitor::waitForAllTasksDeleted();
}

TEST_F(MergeJoinTest, antiJoinWithFilterWithMultiMatchedRows) {
  auto left = makeNamedRowVector("t0", makeNullableFlatVector<int64_t>({1, 2}));

  auto right =
      makeNamedRowVector("u0", makeNullableFlatVector<int64_t>({1, 2, 2, 2}));

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Anti join.
  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values({right}).planNode(),
                      "t0 > 2",
                      {"t0"},
                      core::JoinType::kAnti)
                  .planNode();

  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT t0 FROM t WHERE NOT exists (select 1 from u where t0 = u0 AND t.t0 > 2 ) ");
}

TEST_F(MergeJoinTest, antiJoinWithTwoJoinKeysInDifferentBatch) {
  auto left = makeRowVector(
      {"a", "b"},
      {makeNullableFlatVector<int32_t>({1, 1, 1, 1}),
       makeNullableFlatVector<double>({3.0, 3.0, 3.0, 3.0})});

  auto right = makeRowVector(
      {"c", "d"},
      {makeNullableFlatVector<int32_t>({1, 1, 1}),
       makeNullableFlatVector<double>({2.0, 2.0, 4.0})});

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  // Anti join.
  PlanBuilder builder;
  auto plan = builder.values({split(left, 2)})
                  .mergeJoin(
                      {"a"},
                      {"c"},
                      builder.newPlan().values({split(right, 2)}).planNode(),
                      "b < d",
                      {"a", "b"},
                      core::JoinType::kAnti)
                  .planNode();

  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT * FROM t WHERE NOT exists (select * from u where t.a = u.c and t.b < u.d)");
}

TEST_F(MergeJoinTest, testJoinWithTwoKeysAndSecondColumnHasNulls) {
  auto left = makeRowVector(
      {"c0", "c1", "c2", "c3"},
      {
          makeNullableFlatVector<StringView>(
              {"202408", "202409", "202409", "202410"}),
          makeNullableFlatVector<StringView>({"1", std::nullopt, "2", "3"}),
          makeNullableFlatVector<StringView>({"1", "2", "2", "3"}),
          makeNullableFlatVector<StringView>({"1", "2", "2", "3"}),
      });
  auto right = makeRowVector(
      {"rc0", "rc1", "rc2"},
      {makeNullableFlatVector<StringView>(
           {"202408", "202409", "202409", "202410"}),
       makeNullableFlatVector<StringView>({"1", std::nullopt, "2", "3"}),
       makeNullableFlatVector<StringView>({"1", std::nullopt, "2", "3"})});

  testJoinTwoKeysWithNulls(left, right);
}

// Test that the dynamic output batch sizing follows the expected growth pattern
// Verifies that when dynamic batch sizing is enabled
// (mergeJoinOutputBatchStartSize > 0), MergeJoin adjusts output batch size
// based on average row size and preferred bytes.
TEST_F(MergeJoinTest, dynamicOutputBatchSizing) {
  // Create simple two-column BIGINT data for both left and right sides.
  // Each row is approximately 16 bytes (2 x 8 bytes for BIGINT).
  // We create enough rows to see multiple output batches.
  const vector_size_t numRows = 1000;

  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {
          makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
          makeFlatVector<int64_t>(numRows, [](auto row) { return row * 10; }),
      });

  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {
          makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
          makeFlatVector<int64_t>(numRows, [](auto row) { return row * 100; }),
      });

  PlanBuilder builder;
  core::PlanNodeId mergeJoinNodeId;

  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t_c0", "t_c1", "u_c1"},
                      core::JoinType::kInner)
                  .capturePlanNodeId(mergeJoinNodeId)
                  .planNode();

  // Set a very high preferred row count (10000) but a relatively small byte
  // limit. The dynamic sizing should compute batch size based on
  // preferredBytes / avgRowSize, rather than immediately producing 10000 rows.
  const uint32_t highPreferredRows = 10000;
  // Set preferred bytes to allow roughly 64 rows per batch (each output row is
  // ~24 bytes: 3 x 8 bytes for 3 BIGINT columns).
  const uint64_t preferredBytes = 24 * 64;

  auto queryCtx = core::QueryCtx::create(executor_.get());
  queryCtx->testingOverrideConfigUnsafe({
      {core::QueryConfig::kPreferredOutputBatchRows,
       std::to_string(highPreferredRows)},
      {core::QueryConfig::kPreferredOutputBatchBytes,
       std::to_string(preferredBytes)},
      // Enable dynamic batch sizing by setting a non-zero start size.
      {core::QueryConfig::kMergeJoinOutputBatchStartSize, "1"},
  });

  CursorParameters params;
  params.planNode = plan;
  params.queryCtx = queryCtx;

  auto cursor = TaskCursor::create(params);
  cursor->start();

  std::vector<vector_size_t> outputBatchSizes;
  while (cursor->moveNext()) {
    auto result = cursor->current();
    if (result && result->size() > 0) {
      outputBatchSizes.push_back(result->size());
    }
  }

  // Verify that we got multiple output batches.
  ASSERT_GT(outputBatchSizes.size(), 1);

  // Verify the first batch starts small (should be 1 row due to initial
  // outputBatchSize_ = 1).
  EXPECT_EQ(outputBatchSizes[0], 1);

  // After the first batch, the batch size should immediately jump to the
  // computed size based on preferredBytes / avgRowSize (roughly 64 rows).
  // All subsequent batches (except the last which may have fewer remaining
  // rows) should be approximately this computed size.
  for (size_t i = 1; i < outputBatchSizes.size() - 1; ++i) {
    EXPECT_GT(outputBatchSizes[i], 8)
        << "Batch " << i
        << " should be computed based on preferredBytes / avgRowSize";
  }

  // Verify we never exceed the preferred row count.
  for (size_t i = 0; i < outputBatchSizes.size(); ++i) {
    EXPECT_LE(outputBatchSizes[i], highPreferredRows);
  }
}

// Test that filterInput_ properly handles the case where outputBatchSize_
// increases after initial creation.
//
// This test uses variable-length string data where:
// - First batch of rows have LARGE strings (causing small batch size when
//   filterInput_ is created)
// - Later batches have SMALL strings (causing batch size to increase)
//
// CRITICAL: The filter expression references columns that are NOT in the
// output projection. This creates non-shared child vectors in filterInput_
// that are allocated with the initial outputBatchSize_. When outputBatchSize_
// increases, copyRow() would write beyond the buffer capacity if not handled
// correctly.
TEST_F(MergeJoinTest, dynamicOutputBatchSizingWithFilter) {
  const vector_size_t numRows = 1000;

  // Left side has 4 columns: t_c0 (join key), t_c1 (in output), t_c2 (in
  // output), t_c3 (ONLY in filter, NOT in output).
  auto left = makeRowVector(
      {"t_c0", "t_c1", "t_c2", "t_c3"},
      {
          makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
          makeFlatVector<int64_t>(numRows, [](auto row) { return row * 10; }),
          makeFlatVector<std::string>(
              numRows,
              [](auto row) {
                if (row < 100) {
                  return std::string(1000, 'A' + (row % 26));
                } else {
                  return std::to_string(row);
                }
              }),
          makeFlatVector<int64_t>(numRows, [](auto row) { return row % 10; }),
      });

  auto right = makeRowVector(
      {"u_c0", "u_c1", "u_c2", "u_c3"},
      {
          makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
          makeFlatVector<int64_t>(numRows, [](auto row) { return row * 100; }),
          makeFlatVector<std::string>(
              numRows,
              [](auto row) {
                if (row < 100) {
                  return std::string(1000, 'X' + (row % 3));
                } else {
                  return std::to_string(row * 2);
                }
              }),
          makeFlatVector<int64_t>(numRows, [](auto row) { return row % 5; }),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;
  core::PlanNodeId mergeJoinNodeId;

  // The filter references t_c3 and u_c3 which are NOT in the output projection.
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "(t_c3 + u_c3) % 3 = 0",
                      {"t_c0", "t_c1", "t_c2", "u_c1", "u_c2"},
                      core::JoinType::kInner)
                  .capturePlanNodeId(mergeJoinNodeId)
                  .planNode();

  const uint32_t highPreferredRows = 10000;
  const uint64_t preferredBytes = 10000;

  auto queryCtx = core::QueryCtx::create(executor_.get());
  queryCtx->testingOverrideConfigUnsafe({
      {core::QueryConfig::kPreferredOutputBatchRows,
       std::to_string(highPreferredRows)},
      {core::QueryConfig::kPreferredOutputBatchBytes,
       std::to_string(preferredBytes)},
      {core::QueryConfig::kMergeJoinOutputBatchStartSize, "1"},
  });

  // If filterInput_ buffer overflow occurs, ASAN will catch it.
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .queryCtx(queryCtx)
      .assertResults(
          "SELECT t_c0, t_c1, t_c2, u_c1, u_c2 FROM t, u "
          "WHERE t_c0 = u_c0 AND (t.t_c3 + u.u_c3) % 3 = 0");
}

// Verifies that when mergeJoinOutputBatchStartSize is 0 (default), dynamic
// batch sizing is disabled and the batch size is fixed at
// preferredOutputBatchRows.
TEST_F(MergeJoinTest, dynamicOutputBatchSizingDisabledByDefault) {
  const vector_size_t numRows = 1000;

  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {
          makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
          makeFlatVector<int64_t>(numRows, [](auto row) { return row * 10; }),
      });

  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {
          makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
          makeFlatVector<int64_t>(numRows, [](auto row) { return row * 100; }),
      });

  PlanBuilder builder;
  core::PlanNodeId mergeJoinNodeId;

  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t_c0", "t_c1", "u_c1"},
                      core::JoinType::kInner)
                  .capturePlanNodeId(mergeJoinNodeId)
                  .planNode();

  // Use the default config (mergeJoinOutputBatchStartSize = 0), which disables
  // dynamic batch sizing. The batch size should be fixed at
  // preferredOutputBatchRows.
  const uint32_t preferredRows = 100;

  auto queryCtx = core::QueryCtx::create(executor_.get());
  queryCtx->testingOverrideConfigUnsafe({
      {core::QueryConfig::kPreferredOutputBatchRows,
       std::to_string(preferredRows)},
  });

  CursorParameters params;
  params.planNode = plan;
  params.queryCtx = queryCtx;

  auto cursor = TaskCursor::create(params);
  cursor->start();

  std::vector<vector_size_t> outputBatchSizes;
  while (cursor->moveNext()) {
    auto result = cursor->current();
    if (result && result->size() > 0) {
      outputBatchSizes.push_back(result->size());
    }
  }

  // Verify that we got multiple output batches.
  ASSERT_GT(outputBatchSizes.size(), 1);

  // Since dynamic batch sizing is disabled, all batches (except possibly the
  // last one) should be exactly preferredRows in size.
  for (size_t i = 0; i < outputBatchSizes.size() - 1; ++i) {
    EXPECT_EQ(outputBatchSizes[i], preferredRows)
        << "Batch " << i << " should be exactly " << preferredRows
        << " rows when dynamic batch sizing is disabled";
  }

  // The last batch should be <= preferredRows (may have fewer remaining rows).
  EXPECT_LE(outputBatchSizes.back(), preferredRows);
}

TEST_F(MergeJoinTest, fullOuterJoinWithoutDuplicateMatch) {
  auto left = makeRowVector(
      {"a", "b"},
      {
          makeNullableFlatVector<int32_t>({1, 2, 3, 5, 6, std::nullopt}),
          makeNullableFlatVector<double>(
              {2.0, 1.0, 3.0, 1.0, 6.0, std::nullopt}),
      });

  auto right = makeRowVector(
      {"c", "d"},
      {
          makeNullableFlatVector<int32_t>({0, 2, 3, 4, 5, 7, std::nullopt}),
          makeNullableFlatVector<double>(
              {0.0, 3.0, 2.0, 1.0, 3.0, 7.0, std::nullopt}),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;

  auto rightPlan = builder.values({left})
                       .mergeJoin(
                           {"a"},
                           {"c"},
                           builder.newPlan().values({right}).planNode(),
                           "b < d",
                           {"a", "b", "c", "d"},
                           core::JoinType::kFull)
                       .planNode();
  AssertQueryBuilder(rightPlan, duckDbQueryRunner_)
      .assertResults("SELECT * from t FULL OUTER JOIN u ON a = c AND b < d");
}

TEST_F(MergeJoinTest, fullOuterJoinWithDuplicateMatch) {
  auto left = makeRowVector(
      {"a", "b"},
      {
          makeNullableFlatVector<int32_t>({1, 2, 2, 2, 3, 5, 6, std::nullopt}),
          makeNullableFlatVector<double>(
              {2.0, 100.0, 1.0, 1.0, 3.0, 1.0, 6.0, std::nullopt}),
      });

  auto right = makeRowVector(
      {"c", "d"},
      {
          makeNullableFlatVector<int32_t>(
              {0, 2, 2, 2, 2, 3, 4, 5, 7, std::nullopt}),
          makeNullableFlatVector<double>(
              {0.0, 3.0, -1.0, -1.0, 3.0, 2.0, 1.0, 3.0, 7.0, std::nullopt}),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {right});

  PlanBuilder builder;

  auto rightPlan = builder.values({left})
                       .mergeJoin(
                           {"a"},
                           {"c"},
                           builder.newPlan().values({right}).planNode(),
                           "b < d",
                           {"a", "b", "c", "d"},
                           core::JoinType::kFull)
                       .planNode();
  AssertQueryBuilder(rightPlan, duckDbQueryRunner_)
      .assertResults("SELECT * from t FULL OUTER JOIN u ON a = c AND b < d");
}

TEST_F(MergeJoinTest, fullOuterJoinRightRowIdCollisionAcrossBatches) {
  auto left = makeRowVector(
      {"a", "b"},
      {
          makeFlatVector<int32_t>({1, 2}),
          makeFlatVector<int32_t>({5, 5}),
      });

  auto rightBatch1 = makeRowVector(
      {"c", "d"},
      {
          makeFlatVector<int32_t>({1, 1, 1, 1}),
          makeFlatVector<int32_t>({10, 10, 10, 10}),
      });

  auto rightBatch2 = makeRowVector(
      {"c", "d"},
      {
          makeFlatVector<int32_t>({2, 2, 2, 2}),
          makeFlatVector<int32_t>({0, 0, 0, 0}),
      });

  createDuckDbTable("t", {left});
  createDuckDbTable("u", {rightBatch1, rightBatch2});

  PlanBuilder builder;
  auto plan =
      builder.values({left})
          .mergeJoin(
              {"a"},
              {"c"},
              builder.newPlan().values({rightBatch1, rightBatch2}).planNode(),
              "b < d",
              {"a", "b", "c", "d"},
              core::JoinType::kFull)
          .planNode();

  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .config(core::QueryConfig::kPreferredOutputBatchRows, 32)
      .assertResults("SELECT * from t FULL OUTER JOIN u ON a = c AND b < d");
}

TEST_F(MergeJoinTest, flatMapVectorInnerJoin) {
  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {
          makeFlatVector<int64_t>({1, 2, 3}),
          makeFlatMapVector<int64_t, int64_t>({
              {{1, 10}, {2, 20}},
              {{1, 30}, {3, 40}},
              {{2, 50}},
          }),
      });

  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {
          makeFlatVector<int64_t>({1, 2, 4}),
          makeFlatMapVector<int64_t, int64_t>({
              {{1, 100}, {2, 200}},
              {{3, 300}},
              {{1, 400}, {2, 500}, {3, 600}},
          }),
      });

  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t_c0", "t_c1", "u_c1"},
                      core::JoinType::kInner)
                  .planNode();

  auto expected = makeRowVector({
      makeFlatVector<int64_t>({1, 2}),
      makeFlatMapVector<int64_t, int64_t>({
          {{1, 10}, {2, 20}},
          {{1, 30}, {3, 40}},
      }),
      makeFlatMapVector<int64_t, int64_t>({
          {{1, 100}, {2, 200}},
          {{3, 300}},
      }),
  });

  TaskPtr task;
  auto results = AssertQueryBuilder(plan).results(task);

  ASSERT_EQ(results.size(), 1);
  facebook::velox::test::assertEqualVectors(expected, results[0]);
  ASSERT_EQ(
      results[0]->childAt(1)->wrappedVector()->encoding(),
      VectorEncoding::Simple::FLAT_MAP);
  ASSERT_EQ(
      results[0]->childAt(2)->wrappedVector()->encoding(),
      VectorEncoding::Simple::FLAT_MAP);
}

TEST_F(MergeJoinTest, flatMapVectorLeftJoin) {
  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {
          makeFlatVector<int64_t>({1, 2, 3}),
          makeFlatMapVector<int64_t, int64_t>({
              {{1, 10}, {2, 20}},
              {{1, 30}, {3, 40}},
              {{2, 50}},
          }),
      });

  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {
          makeFlatVector<int64_t>({1, 2}),
          makeFlatMapVector<int64_t, int64_t>({
              {{1, 100}, {2, 200}},
              {{3, 300}},
          }),
      });

  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "",
                      {"t_c0", "t_c1", "u_c1"},
                      core::JoinType::kLeft)
                  .planNode();

  auto expected = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatMapVector<int64_t, int64_t>({
          {{1, 10}, {2, 20}},
          {{1, 30}, {3, 40}},
          {{2, 50}},
      }),
      makeNullableFlatMapVector<int64_t, int64_t>({
          {{{1, 100}, {2, 200}}},
          {{{3, 300}}},
          std::nullopt,
      }),
  });

  TaskPtr task;
  auto results = AssertQueryBuilder(plan).results(task);

  ASSERT_EQ(results.size(), 1);
  facebook::velox::test::assertEqualVectors(expected, results[0]);
  ASSERT_EQ(
      results[0]->childAt(1)->wrappedVector()->encoding(),
      VectorEncoding::Simple::FLAT_MAP);
  ASSERT_EQ(
      results[0]->childAt(2)->wrappedVector()->encoding(),
      VectorEncoding::Simple::FLAT_MAP);
}

// The filter reads a flat map column that is not projected, so its filter
// input column starts as a regular map and becomes a flat map when the copied
// rows are flushed.
TEST_F(MergeJoinTest, flatMapVectorFilterOnlyColumn) {
  auto left = makeRowVector(
      {"t_c0", "t_c1"},
      {
          makeFlatVector<int64_t>({1, 2, 3}),
          makeFlatMapVector<int64_t, int64_t>({
              {{1, 10}, {2, 20}},
              {{1, 30}},
              {{2, 50}},
          }),
      });
  auto right = makeRowVector(
      {"u_c0", "u_c1"},
      {
          makeFlatVector<int64_t>({1, 2, 3}),
          makeFlatMapVector<int64_t, int64_t>({
              {{1, 200}},
              {{3, 300}},
              {{1, 100}, {2, 500}},
          }),
      });

  PlanBuilder builder;
  auto plan = builder.values({left})
                  .mergeJoin(
                      {"t_c0"},
                      {"u_c0"},
                      builder.newPlan().values({right}).planNode(),
                      "element_at(u_c1, 1) > 150",
                      {"t_c0", "t_c1"},
                      core::JoinType::kInner)
                  .planNode();

  auto expected = makeRowVector({
      makeFlatVector<int64_t>({1}),
      makeFlatMapVector<int64_t, int64_t>({{{1, 10}, {2, 20}}}),
  });
  facebook::velox::test::assertEqualVectors(
      expected, AssertQueryBuilder(plan).copyResults(pool()));

  // One row per output batch, so the filter input column is reused across
  // batches whose rows hold different keys.
  facebook::velox::test::assertEqualVectors(
      expected,
      AssertQueryBuilder(plan)
          .config(core::QueryConfig::kPreferredOutputBatchRows, "1")
          .config(core::QueryConfig::kMaxOutputBatchRows, "1")
          .copyResults(pool()));
}

// Right side key groups span several batches, so the right side output is
// copied row by row into flat output columns; other output batches start
// without a left or right side batch. All must keep flat maps flat.
TEST_F(MergeJoinTest, flatMapVectorAcrossBatches) {
  using Entries = std::vector<std::pair<int32_t, std::optional<int64_t>>>;
  auto makeBatches = [&](std::string_view prefix,
                         const std::vector<std::vector<int64_t>>& keyBatches) {
    std::vector<RowVectorPtr> maps;
    std::vector<RowVectorPtr> flatMaps;
    int32_t batch{0};
    for (const auto& keyBatch : keyBatches) {
      std::vector<std::optional<Entries>> entries;
      for (vector_size_t row = 0; row < keyBatch.size(); ++row) {
        if (row % 5 == 2) {
          entries.emplace_back(std::nullopt);
          continue;
        }
        Entries rowEntries;
        for (int32_t key = batch; key < batch + 3; ++key) {
          if ((row + key) % 2 == 0) {
            rowEntries.emplace_back(
                key,
                row % 3 == 0
                    ? std::nullopt
                    : std::optional<int64_t>(keyBatch[row] * 10 + key));
          }
        }
        entries.emplace_back(std::move(rowEntries));
      }
      auto keys = makeFlatVector<int64_t>(keyBatch);
      auto map = makeNullableMapVector<int32_t, int64_t>(entries);
      const std::vector<std::string> names = {
          fmt::format("{}0", prefix), fmt::format("{}1", prefix)};
      maps.push_back(makeRowVector(names, {keys, map}));
      flatMaps.push_back(makeRowVector(
          names, {keys, facebook::velox::test::withFlatMapBase(map)}));
      ++batch;
    }
    return std::make_pair(maps, flatMaps);
  };
  const auto [leftMaps, leftFlatMaps] =
      makeBatches("t", {{0, 1, 1, 2}, {3, 5, 5, 6}, {7, 9}});
  const auto [rightMaps, rightFlatMaps] =
      makeBatches("u", {{1, 1, 1}, {1, 2, 2}, {4, 5, 5}, {5, 8, 9}, {9}});

  auto makePlan = [&](const std::vector<RowVectorPtr>& left,
                      const std::vector<RowVectorPtr>& right,
                      core::JoinType joinType) {
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    return PlanBuilder(planNodeIdGenerator)
        .values(left)
        .mergeJoin(
            {"t0"},
            {"u0"},
            PlanBuilder(planNodeIdGenerator).values(right).planNode(),
            "",
            {"t0", "t1", "u0", "u1"},
            joinType)
        .planNode();
  };

  for (auto joinType :
       {core::JoinType::kInner,
        core::JoinType::kLeft,
        core::JoinType::kRight,
        core::JoinType::kFull}) {
    SCOPED_TRACE(core::JoinTypeName::toName(joinType));
    CursorParameters params;
    params.queryConfigs = {
        {core::QueryConfig::kPreferredOutputBatchRows, "4"},
        {core::QueryConfig::kMaxOutputBatchRows, "4"},
    };
    assertFlatMapResults(
        params,
        makePlan(leftMaps, rightMaps, joinType),
        makePlan(leftFlatMaps, rightFlatMaps, joinType),
        {1, 3});
  }
}

DEBUG_ONLY_TEST_F(MergeJoinTest, flatMapVectorReleasesRightBatches) {
  constexpr int32_t kNumRightBatches{8};
  auto left = makeRowVector(
      {"t0"}, {makeFlatVector<int64_t>(kNumRightBatches, [](auto row) {
        return row;
      })});
  std::vector<RowVectorPtr> right;
  for (int32_t batch = 0; batch < kNumRightBatches; ++batch) {
    right.push_back(makeRowVector(
        {"u0", "u1"},
        {
            makeFlatVector<int64_t>({batch}),
            makeFlatMapVector<int64_t, int64_t>({{{batch, batch * 10}}}),
        }));
  }

  for (auto joinType :
       {core::JoinType::kInner, core::JoinType::kLeft, core::JoinType::kFull}) {
    SCOPED_TRACE(core::JoinTypeName::toName(joinType));
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    auto plan =
        PlanBuilder(planNodeIdGenerator)
            .values({left})
            .mergeJoin(
                {"t0"},
                {"u0"},
                PlanBuilder(planNodeIdGenerator).values(right).planNode(),
                "",
                {"t0", "u1"},
                joinType)
            .planNode();

    int32_t maxPinned{0};
    SCOPED_TESTVALUE_SET(
        "facebook::velox::exec::Driver::runInternal::getOutput",
        std::function<void(Operator*)>([&](Operator* op) {
          if (op->operatorType() != "MergeJoin") {
            return;
          }
          int32_t numPinned{0};
          for (const auto& batch : right) {
            if (batch->childAt(1).use_count() > 1) {
              ++numPinned;
            }
          }
          maxPinned = std::max(maxPinned, numPinned);
        }));

    auto results =
        AssertQueryBuilder(plan)
            .config(core::QueryConfig::kPreferredOutputBatchRows, "100")
            .config(core::QueryConfig::kMaxOutputBatchRows, "100")
            .copyResults(pool());
    ASSERT_EQ(results->size(), kNumRightBatches);
    ASSERT_LE(maxPinned, 1);
  }
}

// Right side key groups span batches, so right rows are copied into flat output
// columns. Each row holds a few of many keys, right rows repeat for several
// left rows, and a right batch may hold maps instead of flat maps. A flat map
// used only by the filter is copied as well.
TEST_F(MergeJoinTest, flatMapVectorCopiedSparseKeys) {
  using Entries = std::vector<std::pair<int32_t, std::optional<int64_t>>>;
  constexpr int32_t kNumKeys{200};
  auto makeBatches = [&](std::string_view prefix,
                         const std::vector<std::vector<int64_t>>& keyBatches) {
    std::vector<RowVectorPtr> maps;
    std::vector<RowVectorPtr> flatMaps;
    int32_t batch{0};
    for (const auto& keyBatch : keyBatches) {
      std::vector<std::optional<Entries>> entries;
      for (vector_size_t row = 0; row < keyBatch.size(); ++row) {
        if (row % 5 == 2) {
          entries.emplace_back(std::nullopt);
          continue;
        }
        Entries rowEntries;
        const int32_t firstKey = (row * 37 + batch * 11) % kNumKeys;
        for (int32_t i = 0; i < 3; ++i) {
          rowEntries.emplace_back(
              (firstKey + i * 67) % kNumKeys,
              (row + i) % 4 == 0
                  ? std::nullopt
                  : std::optional<int64_t>(keyBatch[row] * 10 + i));
        }
        entries.emplace_back(std::move(rowEntries));
      }
      auto keys = makeFlatVector<int64_t>(keyBatch);
      auto map = makeNullableMapVector<int32_t, int64_t>(entries);
      const std::vector<std::string> names = {
          fmt::format("{}0", prefix), fmt::format("{}1", prefix)};
      maps.push_back(makeRowVector(names, {keys, map}));
      flatMaps.push_back(makeRowVector(
          names, {keys, facebook::velox::test::withFlatMapBase(map)}));
      ++batch;
    }
    return std::make_pair(maps, flatMaps);
  };
  const auto [leftMaps, leftFlatMaps] =
      makeBatches("t", {{1, 1, 2, 5, 5, 5, 7}, {8, 9, 9}});
  const auto [rightMaps, rightFlatMaps] = makeBatches(
      "u", {{1, 1, 1}, {1, 2, 3}, {5, 5}, {5, 6, 7, 8}, {8, 9}, {9, 9}});
  std::vector<RowVectorPtr> rightMixed;
  for (auto i = 0; i < rightMaps.size(); ++i) {
    rightMixed.push_back(i % 2 == 0 ? rightMaps[i] : rightFlatMaps[i]);
  }

  auto makePlan = [&](const std::vector<RowVectorPtr>& left,
                      const std::vector<RowVectorPtr>& right,
                      const std::string& filter,
                      const std::vector<std::string>& outputs,
                      core::JoinType joinType) {
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    return PlanBuilder(planNodeIdGenerator)
        .values(left)
        .mergeJoin(
            {"t0"},
            {"u0"},
            PlanBuilder(planNodeIdGenerator).values(right).planNode(),
            filter,
            outputs,
            joinType)
        .planNode();
  };

  CursorParameters params;
  params.queryConfigs = {
      {core::QueryConfig::kPreferredOutputBatchRows, "3"},
      {core::QueryConfig::kMaxOutputBatchRows, "3"},
  };
  const std::vector<std::string> allColumns{"t0", "t1", "u0", "u1"};
  for (auto joinType :
       {core::JoinType::kInner,
        core::JoinType::kLeft,
        core::JoinType::kRight,
        core::JoinType::kFull}) {
    SCOPED_TRACE(core::JoinTypeName::toName(joinType));
    {
      SCOPED_TRACE("flat maps");
      assertFlatMapResults(
          params,
          makePlan(leftMaps, rightMaps, "", allColumns, joinType),
          makePlan(leftFlatMaps, rightFlatMaps, "", allColumns, joinType),
          {1, 3});
    }
    {
      SCOPED_TRACE("maps and flat maps");
      assertFlatMapResults(
          params,
          makePlan(leftMaps, rightMaps, "", allColumns, joinType),
          makePlan(leftFlatMaps, rightMixed, "", allColumns, joinType),
          {1});
    }
    {
      SCOPED_TRACE("filter only");
      const std::string filter{
          "element_at(u1, 67::INTEGER) IS NULL OR "
          "element_at(t1, 37::INTEGER) IS NOT NULL"};
      const std::vector<std::string> outputs{"t0", "u0"};
      assertFlatMapResults(
          params,
          makePlan(leftMaps, rightMaps, filter, outputs, joinType),
          makePlan(leftFlatMaps, rightFlatMaps, filter, outputs, joinType),
          {});
    }
  }
}

TEST_F(MergeJoinTest, flatMapVectorCopiedKeysAbsentFromCopiedRows) {
  auto left = makeRowVector({"t0"}, {makeFlatVector<int64_t>({1, 1})});
  std::vector<RowVectorPtr> right{
      makeRowVector(
          {"u0", "u1"},
          {
              makeFlatVector<int64_t>({1, 1}),
              makeFlatMapVector<int32_t, int64_t>({{{1, 10}}, {{2, 20}}}),
          }),
      makeRowVector(
          {"u0", "u1"},
          {
              makeFlatVector<int64_t>({1, 2, 2}),
              makeFlatMapVector<int32_t, int64_t>({
                  {{3, 30}},
                  {{1'000, 1}, {3, 31}},
                  {{1'000, 2}},
              }),
          }),
  };

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  auto plan = PlanBuilder(planNodeIdGenerator)
                  .values({left})
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      PlanBuilder(planNodeIdGenerator).values(right).planNode(),
                      "",
                      {"t0", "u1"},
                      core::JoinType::kInner)
                  .planNode();
  auto expected = makeRowVector({
      makeFlatVector<int64_t>({1, 1, 1, 1, 1, 1}),
      makeFlatMapVector<int32_t, int64_t>({
          {{1, 10}},
          {{2, 20}},
          {{3, 30}},
          {{1, 10}},
          {{2, 20}},
          {{3, 30}},
      }),
  });

  CursorParameters params;
  params.planNode = plan;
  auto cursor = TaskCursor::create(params);
  std::vector<RowVectorPtr> results;
  readCursorAsync(
      *cursor,
      [](TaskCursor* taskCursor) {
        taskCursor->setNoMoreSplits();
        return ContinueFuture::makeEmpty();
      },
      5'000'000,
      [&](const RowVectorPtr& vector) { results.push_back(vector); });
  ASSERT_EQ(results.size(), 1);
  facebook::velox::test::assertEqualVectors(expected, results[0]);
}
