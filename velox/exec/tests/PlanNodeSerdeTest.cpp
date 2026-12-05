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
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/core/FixedPointPlanNodes.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/PartitionFunction.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/parse/TypeResolver.h"
#include "velox/type/TypeSerde.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <gtest/gtest.h>

namespace facebook::velox::exec::test {

class PlanNodeSerdeTest : public testing::Test,
                          public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  PlanNodeSerdeTest() {
    functions::prestosql::registerAllScalarFunctions();
    aggregate::prestosql::registerAllAggregateFunctions();
    parse::registerTypeResolver();

    Type::registerSerDe();
    common::Filter::registerSerDe();
    connector::hive::HiveConnector::registerSerDe();
    core::PlanNode::registerSerDe();
    core::ITypedExpr::registerSerDe();
    registerPartitionFunctionSerDe();

    data_ = {makeRowVector({
        makeFlatVector<int64_t>({1, 2, 3}),
        makeFlatVector<int32_t>({10, 20, 30}),
        makeConstant(true, 3),
        makeArrayVector<int32_t>({
            {1, 2},
            {3, 4, 5},
            {},
        }),
        makeFlatVector<bool>({false, true, true}),
    })};
  }

  void testSerde(const core::PlanNodePtr& plan) {
    {
      const auto serialized = plan->serialize();
      const auto copy =
          velox::ISerializable::deserialize<core::PlanNode>(serialized, pool());
      ASSERT_EQ(plan->toString(true, true), copy->toString(true, true));
    }
    {
      // Test serde with type cache enabled.
      auto& cache = serializedTypeCache();
      cache.enable({.minRowTypeSize = 1});
      SCOPE_EXIT {
        cache.disable();
        cache.clear();
        deserializedTypeCache().clear();
      };

      const auto serialized = plan->serialize();

      const auto serializedCache = cache.serialize();
      deserializedTypeCache().deserialize(serializedCache);

      const auto copy =
          velox::ISerializable::deserialize<core::PlanNode>(serialized, pool());
      ASSERT_EQ(plan->toString(true, true), copy->toString(true, true));
    }
  }

  void topNRankSerdeTest(std::string_view function) {
    auto plan = PlanBuilder()
                    .values(data_)
                    .topNRankPartial(function, {}, {"c0", "c2"}, 10)
                    .planNode();
    testSerde(plan);

    plan = PlanBuilder()
               .values(data_)
               .topNRank(function, {}, {"c0", "c2"}, 10, true)
               .planNode();
    testSerde(plan);

    plan = PlanBuilder()
               .values(data_)
               .topNRankPartial(function, {"c0"}, {"c1", "c2"}, 10)
               .planNode();
    testSerde(plan);

    plan = PlanBuilder()
               .values(data_)
               .topNRank(function, {"c0"}, {"c1", "c2"}, 10, false)
               .planNode();
    testSerde(plan);

    // A plan serialized without 'partial' is partial when it has no rank
    // column.
    for (const bool generateRowNumber : {true, false}) {
      SCOPED_TRACE(fmt::format("generateRowNumber: {}", generateRowNumber));
      plan = PlanBuilder()
                 .values(data_)
                 .topNRank(function, {"c0"}, {"c1"}, 10, generateRowNumber)
                 .planNode();
      auto serialized = plan->serialize();
      serialized.erase("partial");
      const auto copy =
          std::dynamic_pointer_cast<const core::TopNRowNumberNode>(
              velox::ISerializable::deserialize<core::PlanNode>(
                  serialized, pool()));
      ASSERT_NE(copy, nullptr);
      ASSERT_EQ(copy->isPartial(), !generateRowNumber);
    }
  }

  std::vector<RowVectorPtr> data_;
};

TEST_F(PlanNodeSerdeTest, nestedAggregations) {
  // Deep enough that deserializing each source more than once would not finish.
  auto builder = PlanBuilder().values(data_);
  for (int i = 0; i < 40; ++i) {
    builder.singleAggregation({"c0"}, {});
  }
  testSerde(builder.planNode());
}

TEST_F(PlanNodeSerdeTest, aggregation) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .partialAggregation({"c0"}, {"count(1)", "sum(c1)"})
                  .finalAggregation()
                  .planNode();

  testSerde(plan);

  plan = PlanBuilder(pool_.get())
             .values(data_)
             .partialAggregation({"c0"}, {"count(ARRAY[1, 2])"})
             .finalAggregation()
             .planNode();

  testSerde(plan);

  // Aggregation over sorted inputs.
  plan = PlanBuilder()
             .values(data_)
             .singleAggregation(
                 {"c0"}, {"array_agg(c1 ORDER BY c2 DESC)", "sum(c1)"})
             .planNode();

  testSerde(plan);

  // Aggregation over distinct inputs.
  plan = PlanBuilder()
             .values(data_)
             .singleAggregation({"c0"}, {"sum(distinct c1)", "avg(c1)"})
             .planNode();

  testSerde(plan);

  // Aggregation over GroupId with global grouping sets.
  plan = PlanBuilder()
             .values(data_)
             .groupId({"c0"}, {{"c0"}, {}}, {"c1"})
             .singleAggregation({"c0", "group_id"}, {"sum(c1) as sum_c1"}, {})
             .project({"sum_c1"})
             .planNode();

  testSerde(plan);

  // Aggregation over GroupId with multiple global grouping sets.
  plan = PlanBuilder()
             .values(data_)
             .groupId({"c0"}, {{"c0"}, {}, {}}, {"c1"})
             .singleAggregation({"c0", "group_id"}, {"sum(c1) as sum_c1"}, {})
             .project({"sum_c1"})
             .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, assignUniqueId) {
  auto plan = PlanBuilder().values(data_).assignUniqueId().planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, markDistinct) {
  {
    SCOPED_TRACE("single-marker");
    auto plan = PlanBuilder()
                    .values(data_)
                    .markDistinct("marker", {"c0", "c1", "c2"})
                    .planNode();
    testSerde(plan);
  }
  {
    SCOPED_TRACE("multi-mask");
    auto plan = PlanBuilder()
                    .values(data_)
                    .markDistinct({"m0", "m1", "m2"}, {"c0"}, {"c2", "c4"})
                    .planNode();
    testSerde(plan);
  }
}

TEST_F(PlanNodeSerdeTest, enforceDistinct) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .enforceDistinct({"c0", "c1", "c2"}, "Test error message")
                  .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, observe) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .observe({"count(c0)", "approx_percentile(c1, 0.5)"}, {"c2"})
                  .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, nestedLoopJoin) {
  auto left = makeRowVector(
      {"t0", "t1", "t2"},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeFlatVector<int64_t>({10, 20, 30}),
          makeFlatVector<bool>({true, true, false}),
      });

  auto right = makeRowVector(
      {"u0", "u1", "u2"},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeFlatVector<int64_t>({10, 20, 30}),
          makeFlatVector<bool>({true, true, false}),
      });

  PlanBuilder builder;
  {
    auto plan = builder.newPlan()
                    .values(left)
                    .nestedLoopJoin(
                        builder.newPlan().values(right).planNode(),
                        {"t0", "u1", "t2", "t1"})
                    .planNode();
    testSerde(plan);
  }
  {
    auto plan = builder.newPlan()
                    .values(left)
                    .nestedLoopJoin(
                        builder.newPlan().values(right).planNode(),
                        "t0 < u0",
                        {"t0", "u1", "t2", "t1"})
                    .planNode();
    testSerde(plan);
  }
}

TEST_F(PlanNodeSerdeTest, enforceSingleRow) {
  auto plan = PlanBuilder().values(data_).enforceSingleRow().planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, exchange) {
  for (auto serdeKind :
       std::vector<std::string>{"Presto", "CompactRow", "UnsafeRow"}) {
    SCOPED_TRACE(fmt::format("serdeKind: {}", serdeKind));
    auto plan = PlanBuilder()
                    .exchange(
                        ROW({"a", "b", "c"}, {BIGINT(), DOUBLE(), VARCHAR()}),
                        serdeKind)
                    .planNode();
    testSerde(plan);

    // Round-trips a non-default transport annotation on the node.
    plan = PlanBuilder()
               .exchange(
                   ROW({"a", "b", "c"}, {BIGINT(), DOUBLE(), VARCHAR()}),
                   serdeKind,
                   std::string{core::TransportKind::kUcx})
               .planNode();
    testSerde(plan);
  }
}

TEST_F(PlanNodeSerdeTest, exchangeTransportKindDefaultsWhenMissing) {
  // Plans serialized before ExchangeNode carried a transport have no
  // 'transportKind' field; deserialization must default it to in-memory.
  auto plan = PlanBuilder()
                  .exchange(
                      ROW({"a", "b", "c"}, {BIGINT(), DOUBLE(), VARCHAR()}),
                      "Presto",
                      std::string{core::TransportKind::kUcx})
                  .planNode();

  auto serialized = plan->serialize();
  ASSERT_EQ(serialized.count("transportKind"), 1);
  serialized.erase("transportKind");

  const auto copy =
      velox::ISerializable::deserialize<core::PlanNode>(serialized, pool());
  const auto exchangeNode =
      std::dynamic_pointer_cast<const core::ExchangeNode>(copy);
  ASSERT_NE(exchangeNode, nullptr);
  ASSERT_EQ(
      exchangeNode->transportKind(),
      std::string{core::TransportKind::kInMemory});
}

TEST_F(PlanNodeSerdeTest, mergeExchangeTransportKindDefaultsWhenMissing) {
  auto plan = PlanBuilder()
                  .mergeExchange(
                      ROW({"a", "b", "c"}, {BIGINT(), DOUBLE(), VARCHAR()}),
                      {"a DESC", "b NULLS FIRST"},
                      "Presto",
                      std::string{core::TransportKind::kUcx})
                  .planNode();

  auto serialized = plan->serialize();
  ASSERT_EQ(serialized.count("transportKind"), 1);
  serialized.erase("transportKind");

  const auto copy =
      velox::ISerializable::deserialize<core::PlanNode>(serialized, pool());
  const auto mergeExchangeNode =
      std::dynamic_pointer_cast<const core::MergeExchangeNode>(copy);
  ASSERT_NE(mergeExchangeNode, nullptr);
  ASSERT_EQ(
      mergeExchangeNode->transportKind(),
      std::string{core::TransportKind::kInMemory});
}

TEST_F(PlanNodeSerdeTest, exchangeTransportKindDefaultsInLegacyConstructor) {
  // The pre-existing constructor, kept for source compatibility with callers
  // built before ExchangeNode carried a transport, must keep defaulting to
  // in-memory.
  const core::ExchangeNode node(
      "exchangeNodeId",
      ROW({"a", "b", "c"}, {BIGINT(), DOUBLE(), VARCHAR()}),
      "Presto");
  ASSERT_EQ(node.transportKind(), std::string{core::TransportKind::kInMemory});
}

TEST_F(
    PlanNodeSerdeTest,
    mergeExchangeTransportKindDefaultsInLegacyConstructor) {
  const std::vector<core::FieldAccessTypedExprPtr> sortingKeys = {
      std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "a")};
  const std::vector<core::SortOrder> sortingOrders = {
      core::SortOrder(true, true)};

  const core::MergeExchangeNode node(
      "mergeExchangeNodeId",
      ROW({"a", "b", "c"}, {BIGINT(), DOUBLE(), VARCHAR()}),
      sortingKeys,
      sortingOrders,
      "Presto");
  ASSERT_EQ(node.transportKind(), std::string{core::TransportKind::kInMemory});
}

TEST_F(PlanNodeSerdeTest, filter) {
  auto plan = PlanBuilder().values(data_).filter("c0 > 100").planNode();
  testSerde(plan);

  plan = PlanBuilder(pool_.get())
             .values(data_)
             .filter("c3 = ARRAY[1,2,3]")
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, groupId) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .groupId({"c0", "c1"}, {{"c0"}, {"c0", "c1"}}, {"c2"})
                  .planNode();
  testSerde(plan);

  plan = PlanBuilder()
             .values(data_)
             .groupId({"c0", "c0 as c1"}, {{"c0"}, {"c0", "c1"}}, {"c2"})
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, expand) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .expand(
                      {{"c0", "c1", "c2", "0 as gid"},
                       {"c0", "c1", "null as c2", "1  as gid"},
                       {"c0", "null as c1", "null as c2", "2  as gid"}})
                  .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, localPartition) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .localPartition(std::vector<std::string>{})
                  .planNode();
  testSerde(plan);

  plan = PlanBuilder().values(data_).localPartition({"c0", "c1"}).planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, scaleWriterlocalPartition) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .scaleWriterlocalPartition(std::vector<std::string>{"c0"})
                  .planNode();
  testSerde(plan);

  plan = PlanBuilder()
             .values(data_)
             .scaleWriterlocalPartitionRoundRobin()
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, limit) {
  auto plan = PlanBuilder().values(data_).limit(0, 10, true).planNode();
  testSerde(plan);

  plan = PlanBuilder().values(data_).limit(0, 10, false).planNode();
  testSerde(plan);

  plan = PlanBuilder().values(data_).limit(12, 10, false).planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, mergeExchange) {
  for (auto serdeKind :
       std::vector<std::string>{"Presto", "CompactRow", "UnsafeRow"}) {
    auto plan = PlanBuilder()
                    .mergeExchange(
                        ROW({"a", "b", "c"}, {BIGINT(), DOUBLE(), VARCHAR()}),
                        {"a DESC", "b NULLS FIRST"},
                        serdeKind)
                    .planNode();
    testSerde(plan);

    // Round-trips a non-default transport annotation on the node.
    plan = PlanBuilder()
               .mergeExchange(
                   ROW({"a", "b", "c"}, {BIGINT(), DOUBLE(), VARCHAR()}),
                   {"a DESC", "b NULLS FIRST"},
                   serdeKind,
                   std::string{core::TransportKind::kUcx})
               .planNode();
    testSerde(plan);
  }
}

TEST_F(PlanNodeSerdeTest, localMerge) {
  PlanBuilder builder;
  auto plan = builder.newPlan()
                  .localMerge(
                      {"c0"},
                      {
                          builder.newPlan().values(data_).planNode(),
                          builder.newPlan().values(data_).planNode(),
                      })
                  .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, mergeJoin) {
  auto probe = makeRowVector(
      {"t0", "t1", "t2", "t3"},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeFlatVector<int64_t>({10, 20, 30}),
          makeFlatVector<bool>({true, true, false}),
          makeArrayVector<int32_t>({
              {1, 2},
              {3, 4, 5},
              {},
          }),
      });

  auto build = makeRowVector(
      {"u0", "u1", "u2"},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeFlatVector<int64_t>({10, 20, 30}),
          makeFlatVector<bool>({true, true, false}),
      });

  PlanBuilder builder(pool_.get());
  auto plan = builder.newPlan()
                  .values(probe)
                  .mergeJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values(build).planNode(),
                      "t1 > u1",
                      {"t0", "t1", "u2", "t2"},
                      core::JoinType::kInner)
                  .planNode();

  testSerde(plan);

  plan = builder.newPlan()
             .values(probe)
             .mergeJoin(
                 {"t0"},
                 {"u0"},
                 builder.newPlan().values(build).planNode(),
                 "t3 = ARRAY[1,2,3]",
                 {"t0", "t1", "u2", "t2"},
                 core::JoinType::kInner)
             .planNode();

  testSerde(plan);

  plan = builder.newPlan()
             .values(probe)
             .mergeJoin(
                 {"t0"},
                 {"u0"},
                 builder.newPlan().values(build).planNode(),
                 "", // no filter
                 {"t0", "t1", "u2", "t2"},
                 core::JoinType::kLeft)
             .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, orderBy) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .orderBy({"c0", "c1 DESC NULLS FIRST"}, true)
                  .planNode();

  testSerde(plan);

  plan = PlanBuilder()
             .values(data_)
             .orderBy({"c0", "c1 DESC NULLS FIRST"}, false)
             .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, partitionedOutput) {
  for (auto serdeKind :
       std::vector<std::string>{"Presto", "CompactRow", "UnsafeRow"}) {
    SCOPED_TRACE(fmt::format("serdeKind: {}", serdeKind));

    auto plan = PlanBuilder()
                    .values(data_)
                    .partitionedOutputBroadcast(/*outputLayout=*/{}, serdeKind)
                    .planNode();
    testSerde(plan);

    plan = PlanBuilder()
               .values(data_)
               .partitionedOutput({"c0"}, 50, /*outputLayout=*/{}, serdeKind)
               .planNode();
    testSerde(plan);

    plan = PlanBuilder()
               .values(data_)
               .partitionedOutput({"c0"}, 50, {"c1", {"c2"}, "c0"}, serdeKind)
               .planNode();
    testSerde(plan);

    // Round-trips a non-default transport annotation on the node.
    plan = PlanBuilder()
               .values(data_)
               .partitionedOutputBroadcast(
                   /*outputLayout=*/{},
                   serdeKind,
                   std::string{core::TransportKind::kUcx})
               .planNode();
    testSerde(plan);
  }
}

TEST_F(PlanNodeSerdeTest, project) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .project({"c0 * 10", "c0 + c1", "c1 > 0"})
                  .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, projectSharedSubexpressions) {
  // Each level is plus(x, x) of the level below, so the expression has 30
  // nodes but 2^30 paths to c0.
  core::TypedExprPtr sum =
      std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0");
  for (auto i = 0; i < 30; ++i) {
    sum = std::make_shared<core::CallTypedExpr>(BIGINT(), "plus", sum, sum);
  }

  auto plan = PlanBuilder()
                  .values(data_)
                  .addNode([&](const auto& id, const auto& source) {
                    return std::make_shared<core::ProjectNode>(
                        id,
                        std::vector<std::string>{"sum"},
                        std::vector<core::TypedExprPtr>{sum},
                        source);
                  })
                  .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, parallelProjet) {
  auto plan = PlanBuilder()
                  .values(data_)
                  .parallelProject({{"c0 + 1", "c0 * 2"}, {"c1 + 1", "c1 * 2"}})
                  .planNode();

  testSerde(plan);

  plan = PlanBuilder()
             .values(data_)
             .parallelProject(
                 {{"c0 + 1", "c0 * 2"}, {"c1 + 1", "c1 * 2"}}, {"c2", "c3"})
             .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, vectorSearchJoin) {
  auto probe = makeRowVector(
      {"t0", "t1"},
      {
          makeFlatVector<int64_t>({1, 2}),
          makeArrayVector<float>({{1, 0}, {0, 1}}),
      });
  auto build = makeRowVector(
      {"u0", "u1", "u2"},
      {
          makeFlatVector<int64_t>({1, 2}),
          makeFlatVector<std::string>({"a", "b"}, VARBINARY()),
          makeFlatVector<int64_t>({10, 20}),
      });

  PlanBuilder builder;
  auto plan = builder.newPlan()
                  .values(probe)
                  .vectorSearchJoin(
                      {"t0"},
                      {"u0"},
                      builder.newPlan().values(build).planNode(),
                      "t1",
                      "u1",
                      /*k=*/2,
                      {"cluster_id", "t0", "u2"},
                      "cluster_id")
                  .planNode();
  testSerde(plan);

  plan = builder.newPlan()
             .values(probe)
             .vectorSearchJoin(
                 /*leftKeys=*/{},
                 /*rightKeys=*/{},
                 builder.newPlan().values(build).planNode(),
                 "t1",
                 "u1",
                 /*k=*/10,
                 {"t0", "id", "score"},
                 "id",
                 "score",
                 core::JoinType::kLeft,
                 {{"ivf.nprobe", "4"}})
             .planNode();
  testSerde(plan);

  // The index on the left.
  plan = builder.newPlan()
             .values(build)
             .vectorSearchJoin(
                 {"u0"},
                 {"t0"},
                 builder.newPlan().values(probe).planNode(),
                 "t1",
                 "u1",
                 /*k=*/2,
                 {"cluster_id", "t0", "u2"},
                 "cluster_id")
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, hashJoin) {
  auto probe = makeRowVector(
      {"t0", "t1", "t2", "t3"},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeFlatVector<int64_t>({10, 20, 30}),
          makeFlatVector<bool>({true, true, false}),
          makeArrayVector<int32_t>({
              {1, 2},
              {3, 4, 5},
              {},
          }),
      });

  auto build = makeRowVector(
      {"u0", "u1", "u2"},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeFlatVector<int64_t>({10, 20, 30}),
          makeFlatVector<bool>({true, true, false}),
      });

  PlanBuilder builder(pool_.get());
  auto plan = builder.newPlan()
                  .values(probe)
                  .hashJoin(
                      "t0 = u0 AND t1 > u1",
                      builder.newPlan().values(build).planNode(),
                      {"t0", "t1", "u2", "t2"},
                      core::JoinType::kInner)
                  .planNode();

  testSerde(plan);

  plan = builder.newPlan()
             .values(probe)
             .hashJoin(
                 "t0 = u0 AND t3 = ARRAY[1,2,3]",
                 builder.newPlan().values(build).planNode(),
                 {"t0", "t1", "u2", "t2"},
                 core::JoinType::kInner)
             .planNode();

  testSerde(plan);

  plan = builder.newPlan()
             .values(probe)
             .hashJoin(
                 "t0 = u0",
                 builder.newPlan().values(build).planNode(),
                 {"t0", "t1", "u2", "t2"},
                 core::JoinType::kLeft)
             .planNode();

  testSerde(plan);

  // nullAsValue join (used for EXCEPT/INTERSECT).
  plan = builder.newPlan()
             .values(probe)
             .hashJoin(
                 "t0 = u0",
                 builder.newPlan().values(build).planNode(),
                 {"t0", "t1"},
                 core::JoinType::kAnti,
                 /*nullAware=*/false,
                 /*nullAsValue=*/true)
             .planNode();

  testSerde(plan);

  // Right anti join projects build-side columns only.
  plan = builder.newPlan()
             .values(probe)
             .hashJoin(
                 "t0 = u0",
                 builder.newPlan().values(build).planNode(),
                 {"u1", "u2"},
                 core::JoinType::kRightAnti)
             .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, topN) {
  auto plan = PlanBuilder().values(data_).topN({"c0"}, 10, true).planNode();
  testSerde(plan);

  plan = PlanBuilder().values(data_).topN({"c0 DESC"}, 10, false).planNode();
  testSerde(plan);

  plan = PlanBuilder()
             .values(data_)
             .topN({"c0", "c1 DESC NULLS FIRST"}, 10, true)
             .planNode();
  testSerde(plan);

  plan = PlanBuilder()
             .values({data_})
             .topN({"c0"}, 3'000'000'000, false)
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, unnest) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
      makeArrayVector<int32_t>({
          {1, 2},
          {3, 4, 5},
          {},
      }),
      makeMapVector<int64_t, int32_t>(
          {{{1, 10}, {2, 20}}, {{3, 30}, {4, 40}, {5, 50}}, {}}),
  });

  auto plan = PlanBuilder()
                  .values(data)
                  .unnest({"c0"}, {"c1", "c2"}, std::nullopt)
                  .planNode();
  testSerde(plan);

  plan =
      PlanBuilder().values(data).unnest({"c0"}, {"c1"}, "ordinal").planNode();
  testSerde(plan);

  plan = PlanBuilder()
             .values(data)
             .unnest({"c0"}, {"c1"}, "ordinal", "emptyUnnestValue")
             .planNode();
  testSerde(plan);

  // A std::nullopt unnest name (pruned column) must round-trip through serde:
  // prune the array element and the map value, keep the map key.
  plan = PlanBuilder()
             .values(data)
             .unnest(
                 {"c0"},
                 {"c1", "c2"},
                 std::vector<std::optional<std::string>>{
                     std::nullopt, "c2_k", std::nullopt},
                 "ordinal")
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, values) {
  auto plan = PlanBuilder().values(data_).planNode();
  testSerde(plan);

  plan = PlanBuilder()
             .values({data_}, true /*parallelizable*/, 5 /*repeatTimes*/)
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, window) {
  auto plan =
      PlanBuilder()
          .values(data_)
          .window(
              {"sum(c0) over (partition by c1 order by c2 rows between 10 preceding and 5 following)"})
          .planNode();

  testSerde(plan);

  plan = PlanBuilder()
             .values(data_)
             .window({"sum(c0) over (partition by c1 order by c2)"})
             .planNode();

  testSerde(plan);

  // Test StreamingWindow serde.
  plan =
      PlanBuilder()
          .values(data_)
          .streamingWindow(
              {"sum(c0) over (partition by c1 order by c2 rows between 10 preceding and 5 following)"})
          .planNode();

  testSerde(plan);

  plan = PlanBuilder()
             .values(data_)
             .streamingWindow({"sum(c0) over (partition by c1 order by c2)"})
             .planNode();

  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, rowNumber) {
  // Test with emitting the row number.
  auto plan = PlanBuilder().values(data_).rowNumber({}).planNode();
  testSerde(plan);

  plan = PlanBuilder().values(data_).rowNumber({"c2", "c0"}).planNode();
  testSerde(plan);

  plan = PlanBuilder().values(data_).rowNumber({"c1", "c2"}, 10).planNode();
  testSerde(plan);

  // Test without emitting the row number.
  plan =
      PlanBuilder().values(data_).rowNumber({}, std::nullopt, false).planNode();
  testSerde(plan);

  plan = PlanBuilder()
             .values(data_)
             .rowNumber({"c2", "c0"}, std::nullopt, false)
             .planNode();
  testSerde(plan);

  plan =
      PlanBuilder().values(data_).rowNumber({"c1", "c2"}, 10, false).planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, scan) {
  {
    auto plan = PlanBuilder(pool_.get())
                    .tableScan(
                        ROW({"a", "b", "c", "d"},
                            {BIGINT(), BIGINT(), BOOLEAN(), DOUBLE()}),
                        {"a < 5", "b = 7", "c = true", "d > 0.01"},
                        "a + b < 100")
                    .planNode();
    testSerde(plan);
  }

  {
    auto plan =
        PlanBuilder()
            .startTableScan()
            .outputType(ROW({"x"}, {BIGINT()}))
            .assignments(
                {{"x", HiveConnectorTestBase::regularColumn("a", BIGINT())}})
            .dataColumns(ROW({"a", "b"}, {BIGINT(), BIGINT()}))
            .filterColumnHandles({
                HiveConnectorTestBase::partitionKey("ds", VARCHAR()),
                HiveConnectorTestBase::regularColumn("a", BIGINT()),
            })
            .remainingFilter("length(ds) + a % 2 > 0")
            .endTableScan()
            .planNode();
    testSerde(plan);
  }

  {
    auto plan = PlanBuilder()
                    .startTableScan()
                    .outputType(ROW({"x"}, {BIGINT()}))
                    .sampleRate(0.5)
                    .endTableScan()
                    .planNode();
    testSerde(plan);
  }
}

TEST_F(PlanNodeSerdeTest, topNRowNumber) {
  topNRankSerdeTest("row_number");
}

TEST_F(PlanNodeSerdeTest, topNRank) {
  topNRankSerdeTest("rank");
}

TEST_F(PlanNodeSerdeTest, topNDenseRank) {
  topNRankSerdeTest("dense_rank");
}

TEST_F(PlanNodeSerdeTest, write) {
  auto rowTypePtr = ROW({"c0", "c1", "c2"}, {BIGINT(), BOOLEAN(), VARBINARY()});
  auto planBuilder =
      PlanBuilder(pool_.get()).tableScan(rowTypePtr, {"c1 = true"}, "c0 < 100");
  auto plan = planBuilder.tableWrite("targetDirectory").planNode();
  testSerde(plan);

  plan = PlanBuilder(pool_.get())
             .values(data_)
             .tableWrite("targetDirectory")
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, writeWithNotNullColumns) {
  auto plan = PlanBuilder(pool_.get())
                  .values(data_)
                  .startTableWriter()
                  .outputDirectoryPath("targetDirectory")
                  .notNullColumns({"c0", "c2"})
                  .endTableWriter()
                  .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, tableWriteMerge) {
  auto rowTypePtr = ROW({"c0", "c1", "c2"}, {BIGINT(), BOOLEAN(), VARBINARY()});
  auto planBuilder =
      PlanBuilder(pool_.get()).tableScan(rowTypePtr, {"c1 = true"}, "c0 < 100");
  auto plan = planBuilder.tableWrite("targetDirectory")
                  .localPartition(std::vector<std::string>{})
                  .tableWriteMerge()
                  .planNode();
  testSerde(plan);

  plan = PlanBuilder(pool_.get())
             .values(data_)
             .tableWrite(
                 "targetDirectory", dwio::common::FileFormat::DWRF, {"min(c0)"})
             .localPartition(std::vector<std::string>{})
             .tableWriteMerge()
             .planNode();
  testSerde(plan);

  plan = PlanBuilder(pool_.get())
             .values(data_)
             .tableWrite(
                 "targetDirectory", dwio::common::FileFormat::DWRF, {"min(c0)"})
             .localPartition(std::vector<std::string>{})
             .tableWriteMerge()
             .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, tableWriteWithStats) {
  auto rowTypePtr = ROW({"c0", "c1", "c2"}, {BIGINT(), BOOLEAN(), VARCHAR()});
  auto planBuilder =
      PlanBuilder(pool_.get()).tableScan(rowTypePtr, {"c1 = true"}, "c0 < 100");
  auto plan = planBuilder
                  .tableWrite(
                      "targetDirectory",
                      dwio::common::FileFormat::DWRF,
                      {"min(c0)",
                       "max(c0)",
                       "count(c2)",
                       "approx_distinct(c2)",
                       "sum_data_size_for_stats(c2)",
                       "max_data_size_for_stats(c2)"})
                  .localPartition(std::vector<std::string>{})
                  .tableWriteMerge()
                  .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, columnStatsSpec) {
  // Helper function to create typed expressions
  const auto createFieldAccess = [&](const std::string& name,
                                     const TypePtr& type) {
    return std::make_shared<core::FieldAccessTypedExpr>(type, name);
  };

  const auto createCallExpr = [&](const std::string& name,
                                  const TypePtr& returnType,
                                  const std::vector<core::TypedExprPtr>& args) {
    return std::make_shared<core::CallTypedExpr>(returnType, args, name);
  };

  // Test 1: Empty ColumnStatsSpec
  {
    VELOX_ASSERT_THROW(
        std::make_unique<core::ColumnStatsSpec>(
            std::vector<core::FieldAccessTypedExprPtr>{},
            core::AggregationNode::Step::kSingle,
            std::vector<std::string>{},
            std::vector<core::AggregationNode::Aggregate>{}),
        "");
  }

  // Test 2: ColumnStatsSpec with only aggregates (no grouping keys)
  {
    std::vector<core::FieldAccessTypedExprPtr> groupingKeys;
    std::vector<std::string> aggregateNames = {"min", "max", "count"};
    std::vector<core::AggregationNode::Aggregate> aggregates;

    // Create min(c0) aggregate
    auto minInput = createFieldAccess("c0", BIGINT());
    auto minCall = createCallExpr("min", BIGINT(), {minInput});
    aggregates.push_back({minCall, {BIGINT()}, nullptr, {}, {}, false});

    // Create max(c0) aggregate
    auto maxInput = createFieldAccess("c0", BIGINT());
    auto maxCall = createCallExpr("max", BIGINT(), {maxInput});
    aggregates.push_back({maxCall, {BIGINT()}, nullptr, {}, {}, false});

    // Create count(c1) aggregate
    auto countInput = createFieldAccess("c1", INTEGER());
    auto countCall = createCallExpr("count", BIGINT(), {countInput});
    aggregates.push_back({countCall, {INTEGER()}, nullptr, {}, {}, false});

    core::ColumnStatsSpec spec(
        std::move(groupingKeys),
        core::AggregationNode::Step::kPartial,
        std::move(aggregateNames),
        std::move(aggregates));

    auto serialized = spec.serialize();
    auto deserialized = core::ColumnStatsSpec::create(serialized, pool());

    EXPECT_TRUE(deserialized.groupingKeys.empty());
    EXPECT_EQ(deserialized.aggregateNames.size(), 3);
    EXPECT_EQ(deserialized.aggregates.size(), 3);
    EXPECT_EQ(
        deserialized.aggregationStep, core::AggregationNode::Step::kPartial);
    EXPECT_EQ(deserialized.aggregateNames.size(), 3);

    EXPECT_EQ(deserialized.aggregateNames[0], "min");
    EXPECT_EQ(deserialized.aggregateNames[1], "max");
    EXPECT_EQ(deserialized.aggregateNames[2], "count");
    EXPECT_EQ(deserialized.aggregates[0].call->name(), "min");
    EXPECT_EQ(deserialized.aggregates[1].call->name(), "max");
    EXPECT_EQ(deserialized.aggregates[2].call->name(), "count");
  }

  // Test 3: ColumnStatsSpec with grouping keys and aggregates
  {
    std::vector<core::FieldAccessTypedExprPtr> groupingKeys;
    groupingKeys.push_back(createFieldAccess("partition_key", VARCHAR()));
    groupingKeys.push_back(createFieldAccess("bucket_id", INTEGER()));

    std::vector<std::string> aggregateNames = {"min", "sum"};
    std::vector<core::AggregationNode::Aggregate> aggregates;

    // Create min(c0) aggregate
    auto minInput = createFieldAccess("c0", BIGINT());
    auto minCall = createCallExpr("min", BIGINT(), {minInput});
    aggregates.push_back({minCall, {BIGINT()}, nullptr, {}, {}, false});

    // Create sum(c1) aggregate
    auto sumInput = createFieldAccess("c1", DOUBLE());
    auto sumCall = createCallExpr("sum", DOUBLE(), {sumInput});
    aggregates.push_back({sumCall, {DOUBLE()}, nullptr, {}, {}, false});

    core::ColumnStatsSpec spec(
        std::move(groupingKeys),
        core::AggregationNode::Step::kIntermediate,
        std::move(aggregateNames),
        std::move(aggregates));

    auto serialized = spec.serialize();
    auto deserialized = core::ColumnStatsSpec::create(serialized, pool());

    EXPECT_EQ(deserialized.groupingKeys.size(), 2);
    EXPECT_EQ(deserialized.aggregateNames.size(), 2);
    EXPECT_EQ(deserialized.aggregates.size(), 2);
    EXPECT_EQ(
        deserialized.aggregationStep,
        core::AggregationNode::Step::kIntermediate);
    EXPECT_EQ(deserialized.aggregateNames.size(), 2);

    EXPECT_EQ(deserialized.groupingKeys[0]->name(), "partition_key");
    EXPECT_EQ(deserialized.groupingKeys[0]->type(), VARCHAR());
    EXPECT_EQ(deserialized.groupingKeys[1]->name(), "bucket_id");
    EXPECT_EQ(deserialized.groupingKeys[1]->type(), INTEGER());

    EXPECT_EQ(deserialized.aggregateNames[0], "min");
    EXPECT_EQ(deserialized.aggregateNames[1], "sum");
    EXPECT_EQ(deserialized.aggregates[0].call->name(), "min");
    EXPECT_EQ(deserialized.aggregates[1].call->name(), "sum");
  }

  // Test 4: ColumnStatsSpec with different aggregation steps
  for (auto step :
       {core::AggregationNode::Step::kSingle,
        core::AggregationNode::Step::kPartial,
        core::AggregationNode::Step::kIntermediate,
        core::AggregationNode::Step::kFinal}) {
    std::vector<core::FieldAccessTypedExprPtr> groupingKeys;
    std::vector<std::string> aggregateNames = {"count"};
    std::vector<core::AggregationNode::Aggregate> aggregates;

    auto countInput = createFieldAccess("test_col", BIGINT());
    auto countCall = createCallExpr("count", BIGINT(), {countInput});
    aggregates.push_back({countCall, {BIGINT()}, nullptr, {}, {}, false});

    core::ColumnStatsSpec spec(
        std::move(groupingKeys),
        step,
        std::move(aggregateNames),
        std::move(aggregates));

    auto serialized = spec.serialize();
    auto deserialized = core::ColumnStatsSpec::create(serialized, pool());

    EXPECT_EQ(deserialized.aggregationStep, step);
    EXPECT_EQ(deserialized.aggregateNames.size(), 1);
    EXPECT_EQ(deserialized.aggregateNames[0], "count");
  }

  // Test 5: ColumnStatsSpec with complex aggregates (distinct, with mask, with
  // sorting)
  {
    std::vector<core::FieldAccessTypedExprPtr> groupingKeys;
    std::vector<std::string> aggregateNames = {
        "count_distinct", "array_agg_sorted"};
    std::vector<core::AggregationNode::Aggregate> aggregates;

    // Create count(distinct c0) aggregate
    auto distinctInput = createFieldAccess("c0", VARCHAR());
    auto countDistinctCall = createCallExpr("count", BIGINT(), {distinctInput});
    auto maskField = createFieldAccess("mask_col", BOOLEAN());
    aggregates.push_back(
        {countDistinctCall, {VARCHAR()}, maskField, {}, {}, true});

    // Create array_agg(c1 ORDER BY c2) aggregate
    auto arrayInput = createFieldAccess("c1", INTEGER());
    auto arrayAggCall =
        createCallExpr("array_agg", ARRAY(INTEGER()), {arrayInput});
    auto sortingKey = createFieldAccess("c2", BIGINT());
    std::vector<core::FieldAccessTypedExprPtr> sortingKeys = {sortingKey};
    std::vector<core::SortOrder> sortingOrders = {core::SortOrder(true, true)};
    aggregates.push_back(
        {arrayAggCall,
         {INTEGER()},
         nullptr,
         sortingKeys,
         sortingOrders,
         false});

    core::ColumnStatsSpec spec(
        std::move(groupingKeys),
        core::AggregationNode::Step::kSingle,
        std::move(aggregateNames),
        std::move(aggregates));

    auto serialized = spec.serialize();
    auto deserialized = core::ColumnStatsSpec::create(serialized, pool());

    EXPECT_EQ(deserialized.aggregates.size(), 2);

    // Check distinct aggregate
    EXPECT_TRUE(deserialized.aggregates[0].distinct);
    EXPECT_NE(deserialized.aggregates[0].mask, nullptr);
    EXPECT_EQ(deserialized.aggregates[0].mask->name(), "mask_col");

    // Check sorted aggregate
    EXPECT_FALSE(deserialized.aggregates[1].distinct);
    EXPECT_EQ(deserialized.aggregates[1].mask, nullptr);
    EXPECT_EQ(deserialized.aggregates[1].sortingKeys.size(), 1);
    EXPECT_EQ(deserialized.aggregates[1].sortingKeys[0]->name(), "c2");
    EXPECT_EQ(deserialized.aggregates[1].sortingOrders.size(), 1);
    EXPECT_TRUE(deserialized.aggregates[1].sortingOrders[0].isAscending());
    EXPECT_TRUE(deserialized.aggregates[1].sortingOrders[0].isNullsFirst());
  }

  // Error cases.
  {
    std::vector<core::FieldAccessTypedExprPtr> groupingKeys;
    groupingKeys.push_back(createFieldAccess("partition_key", VARCHAR()));
    groupingKeys.push_back(createFieldAccess("bucket_id", INTEGER()));

    std::vector<std::string> aggregateNames = {"min", "sum"};
    std::vector<core::AggregationNode::Aggregate> aggregates;

    // Create min(c0) aggregate
    auto minInput = createFieldAccess("c0", BIGINT());
    auto minCall = createCallExpr("min", BIGINT(), {minInput});
    aggregates.push_back({minCall, {BIGINT()}, nullptr, {}, {}, false});
    VELOX_ASSERT_THROW(
        core::ColumnStatsSpec(
            std::move(groupingKeys),
            core::AggregationNode::Step::kSingle,
            std::move(aggregateNames),
            std::move(aggregates)),
        "");
  }
}

TEST_F(PlanNodeSerdeTest, countingJoin) {
  for (auto joinType :
       {core::JoinType::kCountingAnti,
        core::JoinType::kCountingLeftSemiFilter}) {
    SCOPED_TRACE(core::JoinTypeName::toName(joinType));
    PlanBuilder builder;
    auto plan = builder.newPlan()
                    .values(data_)
                    .hashJoin(
                        "c0 = u_c0",
                        builder.newPlan()
                            .values(data_)
                            .project({"c0 as u_c0"})
                            .planNode(),
                        {"c0", "c1"},
                        joinType)
                    .planNode();
    testSerde(plan);
  }
}

// Fixed-point plan nodes.  Each named computation is one recognizable shape;
// the same catalog drives PlanNodeToStringTest, and execution is covered by
// FixedPointTest.  The simplest shape (Sequence) leads.

TEST_F(PlanNodeSerdeTest, fixedPointSequence) {
  // Shape (1): a fixed-count loop producing x = 1..10.  One append-mode vector
  // state, a single body plan, and no convergence plan (bounded by
  // maxIterations).
  PlanBuilder builder;
  auto schema = ROW("x", BIGINT());
  auto seed =
      builder.newPlan()
          .values({makeNamedRowVector("x", makeFlatVector<int64_t>({1}))})
          .planNode();
  auto plan =
      builder.newPlan()
          .fixedPoint(
              core::VectorState("n", schema, /*append=*/true).initial(seed),
              builder.newPlan()
                  .stateSource("n", schema)
                  .project({"x + 1 AS x"}),
              core::ConvergenceConfig::withMaxIterations(9))
          .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, fixedPointFibonacci) {
  // Shape (2): iterate Fibonacci until the latest value exceeds a bound.  A
  // replace-mode vector state read in full each iteration, with a convergence
  // plan -- the convergence-driven counterpart to the fixed-count sequence.
  PlanBuilder builder;
  auto schema = ROW({"a", "b"}, BIGINT());
  auto seed =
      builder.newPlan()
          .values({makeRowVector(
              {"a", "b"},
              {makeFlatVector<int64_t>({0}), makeFlatVector<int64_t>({1})})})
          .planNode();
  auto convergence = builder.newPlan()
                         .stateSource("fib", schema, /*delta=*/false)
                         .project({"b > 100 AS converged"})
                         .planNode();
  auto plan = builder.newPlan()
                  .fixedPoint(
                      core::VectorState("fib", schema).initial(seed),
                      builder.newPlan()
                          .stateSource("fib", schema, /*delta=*/false)
                          .project({"b AS a", "a + b AS b"}),
                      core::ConvergenceConfig::converging(convergence, 100))
                  .planNode();
  testSerde(plan);
}

// stopWhenDeltaEmpty lives on the config rather than in a plan, so nothing
// else round-trips it; dropping it would silently turn a converging loop into
// one bounded only by maxIterations.
TEST_F(PlanNodeSerdeTest, fixedPointWhenDeltaEmpty) {
  PlanBuilder builder;
  auto schema = ROW({"key", "val"}, BIGINT());
  auto seed =
      builder.newPlan()
          .values({makeRowVector(
              {"key", "val"},
              {makeFlatVector<int64_t>({0}), makeFlatVector<int64_t>({0})})})
          .planNode();
  auto body = builder.newPlan()
                  .stateSource("vals", schema)
                  .project({"key", "val + 1 AS val"})
                  .planNode();
  auto plan = builder.newPlan()
                  .fixedPoint(
                      {core::VectorState("vals", schema).initial(seed)},
                      {body},
                      core::ConvergenceConfig::whenDeltaEmpty(100),
                      "vals")
                  .planNode();
  testSerde(plan);
}

// Shape (5): a convergence criterion decided on worker 0 -- the only serde case
// whose convergenceConfig carries a verdict plan.
// Every other fixed point test round-trips a single convergence plan.
TEST_F(PlanNodeSerdeTest, fixedPointConvergenceSequence) {
  PlanBuilder builder;
  auto schema = ROW({"key", "val"}, BIGINT());
  auto seed =
      builder.newPlan()
          .values({makeRowVector(
              {"key", "val"},
              {makeFlatVector<int64_t>({0}), makeFlatVector<int64_t>({0})})})
          .planNode();
  auto body = builder.newPlan()
                  .stateSource("values", schema)
                  .project({"key", "val + 1 AS val"})
                  .planNode();
  // Each worker reduces its shard, and worker 0 sums every worker's partial.
  auto gather = builder.newPlan()
                    .stateSource("values", schema)
                    .singleAggregation({}, {"sum(val)"})
                    .partitionedOutput({}, 1)
                    .planNode();
  auto sumPartials = builder.newPlan()
                         .exchange(ROW("a0", BIGINT()), "Presto")
                         .singleAggregation({}, {"sum(a0) AS total"})
                         .project({"total >= 16"})
                         .planNode();
  testSerde(builder.newPlan()
                .fixedPoint(
                    {core::VectorState("values", schema).initial(seed)},
                    {body},
                    core::ConvergenceConfig::globalVerdict(
                        {gather}, sumPartials, 100),
                    "values")
                .planNode());

  // Every worker sums every worker's values into the same replicated state;
  // worker 0 decides over its own copy and alone emits the output.
  auto broadcast = builder.newPlan()
                       .stateSource("values", schema)
                       .partitionedOutputBroadcast()
                       .planNode();
  auto sumAll = builder.newPlan()
                    .exchange(schema, "Presto")
                    .singleAggregation({}, {"sum(val)"})
                    .project({"CAST(0 AS BIGINT) AS key", "a0 AS val"})
                    .planNode();
  auto ownVerdict = builder.newPlan()
                        .stateSource("values", schema)
                        .project({"val >= 16"})
                        .planNode();
  testSerde(builder.newPlan()
                .fixedPoint(
                    {core::VectorState("values", schema).initial(seed)},
                    {broadcast, sumAll},
                    core::ConvergenceConfig::workerZeroVerdict(ownVerdict, 100),
                    "values",
                    /*outputOnWorkerZero=*/true)
                .planNode());

  // A hash shuffle to a reader on two workers keeps its width.
  auto shuffle = builder.newPlan()
                     .stateSource("values", schema)
                     .partitionedOutput({"key"}, 2)
                     .planNode();
  auto readShuffle = builder.newPlan().exchange(schema, "Presto").planNode();
  testSerde(builder.newPlan()
                .fixedPoint(
                    {core::VectorState("values", schema).initial(seed)},
                    {shuffle, readShuffle},
                    core::ConvergenceConfig::withMaxIterations(3),
                    "values")
                .planNode());
}

// deserializeStages() rebuilds the stages without the checks deserialize()
// makes, for a caller that changes them before building a plan.
TEST_F(PlanNodeSerdeTest, multiStagePlanStages) {
  PlanBuilder builder;
  core::PlanNodeId exchangeId;
  const core::MultiStagePlan plan({
      {.id = 1,
       .plan = builder.newPlan()
                   .values({makeRowVector({makeFlatVector<int64_t>({1})})})
                   .partitionedOutput({"c0"}, 2)
                   .planNode()},
      {.id = 2,
       .type = core::StageType::kFixed,
       .numRemotePartitions = 2,
       .plan = builder.newPlan()
                   .exchange(ROW("c0", BIGINT()), "Presto")
                   .capturePlanNodeId(exchangeId)
                   .planNode(),
       .inputs = {{exchangeId, 1}}},
  });
  auto serialized = plan.serialize();

  const auto stages =
      core::MultiStagePlan::deserializeStages(serialized, pool());
  ASSERT_EQ(stages.size(), 2);
  EXPECT_EQ(stages[1].type, core::StageType::kFixed);
  EXPECT_EQ(stages[1].numRemotePartitions, 2);
  ASSERT_EQ(stages[1].inputs.size(), 1);
  EXPECT_EQ(stages[1].inputs[0].exchangeId, exchangeId);
  EXPECT_EQ(stages[1].inputs[0].producerStageId, 1);

  serialized["stages"][1]["numRemotePartitions"] = 3;
  EXPECT_EQ(
      core::MultiStagePlan::deserializeStages(serialized, pool())[1]
          .numRemotePartitions,
      3);
  VELOX_ASSERT_USER_THROW(
      core::MultiStagePlan::deserialize(serialized, pool()),
      "Partition count mismatch between producer 1 and consumer 2");
}

TEST_F(PlanNodeSerdeTest, fixedPointThreeDegrees) {
  // Shape (3): people within 3 degrees in the social graph, modeled as
  // hash-table reuse -- a HashTable state (the graph) built once and probed via
  // StateHashJoin each iteration, an append-mode frontier read as a delta, and
  // empty-frontier convergence.  Keeps the structural round-trip assertions
  // because toString() does not surface every serialized field.
  auto people = ROW({"id", "depth"}, BIGINT());
  auto edges = ROW({"src", "dst"}, BIGINT());
  auto joinOutput = ROW({"id", "depth", "dst"}, BIGINT());
  PlanBuilder builder;

  auto me =
      builder.newPlan()
          .values({makeRowVector(
              {"id", "depth"},
              {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({0})})})
          .planNode();
  auto graph = builder.newPlan()
                   .values({makeRowVector(
                       {"src", "dst"},
                       {makeFlatVector<int64_t>({1, 2}),
                        makeFlatVector<int64_t>({2, 3})})})
                   .planNode();

  // Body: read the frontier delta, probe the graph, append the next hop.
  auto body = builder.newPlan()
                  .stateSource("reach", people, /*delta=*/true)
                  .stateHashJoin("graph", {"id"}, joinOutput)
                  .project({"dst AS id", "depth + 1 AS depth"})
                  .planNode();
  // Converged once the last iteration appended no rows.
  auto convergence = builder.newPlan()
                         .stateSource("reach", people, /*delta=*/true)
                         .singleAggregation({}, {"count(1)"})
                         .project({"a0 = 0 AS converged"})
                         .planNode();

  auto plan =
      builder.newPlan()
          .fixedPoint(
              {core::HashTableState("graph", edges, {"src"}).initial(graph),
               core::VectorState("reach", people, /*append=*/true).initial(me)},
              {body},
              core::ConvergenceConfig::converging(convergence, 3),
              "reach")
          .planNode();

  testSerde(plan);

  // toString() does not surface every field, so assert the structurally
  // significant ones survive the round-trip directly.
  const auto copy = velox::ISerializable::deserialize<core::PlanNode>(
      plan->serialize(), pool());
  const auto* fixedPoint =
      dynamic_cast<const core::FixedPointNode*>(copy.get());
  ASSERT_NE(fixedPoint, nullptr);
  EXPECT_EQ(fixedPoint->outputStateEntry(), "reach");
  ASSERT_EQ(fixedPoint->stateDeclarations().size(), 2);
  ASSERT_TRUE(fixedPoint->convergenceConfig().plan.has_value());
  ASSERT_EQ(fixedPoint->convergenceConfig().plan->stages().size(), 1);

  const auto& hashTableState =
      dynamic_cast<const core::HashTableStateDeclaration&>(
          *fixedPoint->stateDeclarations()[0]);
  EXPECT_EQ(hashTableState.keyColumns(), std::vector<std::string>{"src"});

  const auto& vectorState = dynamic_cast<const core::VectorStateDeclaration&>(
      *fixedPoint->stateDeclarations()[1]);
  EXPECT_TRUE(vectorState.append());
  ASSERT_NE(vectorState.initialPlan(), nullptr);

  // The body's StateHashJoin probe keys and StateSource delta flag survive.
  ASSERT_EQ(fixedPoint->body().stages().size(), 1);
  const auto* project = dynamic_cast<const core::ProjectNode*>(
      fixedPoint->body().root().plan.get());
  ASSERT_NE(project, nullptr);
  const auto* join =
      dynamic_cast<const core::StateHashJoinNode*>(project->sources()[0].get());
  ASSERT_NE(join, nullptr);
  EXPECT_EQ(join->probeKeys(), std::vector<std::string>{"id"});
  const auto* bodySource =
      dynamic_cast<const core::StateSourceNode*>(join->sources()[0].get());
  ASSERT_NE(bodySource, nullptr);
  EXPECT_TRUE(bodySource->delta());
}

TEST_F(PlanNodeSerdeTest, fixedPointDistributed) {
  // Shape (4): one worker of a sharded reachability fixed point -- a two-plan
  // body that shuffles (PartitionedOutput -> Exchange).  The cross-worker
  // (N-way) topology is the coordinator's split-wiring, exercised by
  // FixedPointTest, not a serialized field of this node.
  PlanBuilder builder;
  auto schema = ROW({"key", "val"}, BIGINT());
  auto seed = builder.newPlan()
                  .values({makeRowVector(
                      {"key", "val"},
                      {makeFlatVector<int64_t>({0, 1}),
                       makeFlatVector<int64_t>({1, 1})})})
                  .planNode();
  auto producer = builder.newPlan()
                      .stateSource("frontier", schema)
                      .partitionedOutput({"key"}, 2)
                      .planNode();
  auto consumer = builder.newPlan()
                      .exchange(schema, "Presto")
                      .singleAggregation({"key"}, {"sum(val)"})
                      .project({"key", "a0 AS val"})
                      .planNode();
  auto plan = builder.newPlan()
                  .fixedPoint(
                      {core::VectorState("frontier", schema).initial(seed)},
                      {producer, consumer},
                      core::ConvergenceConfig::withMaxIterations(3),
                      "frontier")
                  .planNode();
  testSerde(plan);
}

TEST_F(PlanNodeSerdeTest, pythonCall) {
  const auto plan =
      PlanBuilder()
          .values(data_)
          .setPythonEnvironment("file:///usr/bin/python3", "3.12")
          .pythonCall(
              {
                  {"len",
                   {"cbuiltins\nlen\n.",
                    BIGINT(),
                    /*deterministic=*/false}},
                  {"str",
                   {"cbuiltins\nstr\n.",
                    VARCHAR(),
                    /*deterministic=*/true}},
              },
              {"str(c0) AS s", "try(len(str(c1))) AS n", "str(1) AS k"},
              {"s", "n", "k", "c4"})
          .planNode();
  testSerde(plan);

  // toString() leaves out the functions, which serde must keep: names,
  // code and determinism. A function's own name may differ from its key.
  const auto renamed = std::make_shared<core::PythonCallNode>(
      "renamed",
      "file:///usr/bin/python3",
      "3.12",
      folly::F14FastMap<std::string, core::PythonCallNode::Function>{
          {"f", {"len", "cbuiltins\nlen\n.", /*deterministic=*/true}},
          {"g", {"str", "cbuiltins\nstr\n.", /*deterministic=*/false}}},
      std::vector<std::string>{"n"},
      std::vector<core::CallTypedExprPtr>{std::make_shared<core::CallTypedExpr>(
          BIGINT(),
          "f",
          std::make_shared<core::CallTypedExpr>(
              VARCHAR(),
              "g",
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0")))},
      ROW("n", BIGINT()),
      PlanBuilder().values(data_).planNode());
  for (const auto& node : {plan, core::PlanNodePtr{renamed}}) {
    const auto copy = std::dynamic_pointer_cast<const core::PythonCallNode>(
        velox::ISerializable::deserialize<core::PlanNode>(
            node->serialize(), pool()));
    EXPECT_EQ(
        copy->functions(),
        std::dynamic_pointer_cast<const core::PythonCallNode>(node)
            ->functions());
  }
}

TEST_F(PlanNodeSerdeTest, rpcNode) {
  auto source = PlanBuilder()
                    .values({makeRowVector(
                        {"prompt", "model"},
                        {makeFlatVector<StringView>({"hello"}),
                         makeFlatVector<StringView>({"llama"})})})
                    .planNode();
  const auto outputType =
      ROW({"prompt", "model", "response"}, {VARCHAR(), VARCHAR(), VARCHAR()});

  // PER_ROW, single column argument.
  testSerde(
      std::make_shared<core::RPCNode>(
          "rpc-1",
          source,
          std::make_shared<core::CallTypedExpr>(
              VARCHAR(),
              "test_function",
              std::make_shared<core::FieldAccessTypedExpr>(
                  VARCHAR(), "prompt")),
          "response",
          outputType,
          rpc::RPCStreamingMode::kPerRow,
          0));

  // BATCH with a dispatch batch size, two column arguments.
  testSerde(
      std::make_shared<core::RPCNode>(
          "rpc-2",
          source,
          std::make_shared<core::CallTypedExpr>(
              VARCHAR(),
              "batch_function",
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "prompt"),
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "model")),
          "response",
          outputType,
          rpc::RPCStreamingMode::kBatch,
          50));

  // Mixed column and constant arguments.
  testSerde(
      std::make_shared<core::RPCNode>(
          "rpc-3",
          source,
          std::make_shared<core::CallTypedExpr>(
              VARCHAR(),
              "test_function",
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "prompt"),
              std::make_shared<core::ConstantTypedExpr>(
                  makeConstant("llama3", 1))),
          "response",
          outputType,
          rpc::RPCStreamingMode::kPerRow,
          0));
}

} // namespace facebook::velox::exec::test
