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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/AggregationRegistry.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfGroupby.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/PartitionedBufferedState.h"
#include "velox/experimental/cudf/exec/PrestoAggregateFunctions.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/common/tests/utils/BatchMaker.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/PrestoQueryConfig.h"
#include "velox/type/Timestamp.h"

#include <cmath>
#include <functional>

namespace facebook::velox::exec::test {

using core::QueryConfig;
using facebook::velox::test::BatchMaker;
using functions::prestosql::PrestoQueryConfig;
using namespace common::testutil;

class AggregationTest : public OperatorTestBase {
 public:
  enum class AggSteps { kSingle, kPartialFinal, kPartialIntermediateFinal };

 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    TestValue::enable();
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    savedBatchSizeMaxThreshold_ =
        cudf_velox::CudfConfig::getInstance().batchSizeMaxThreshold;
    savedGroupbyMaxPartitionRows_ =
        cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionRows;
    savedGroupbyMaxPartitionBytes_ =
        cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionBytes;
    savedStreamingGroupbyEnabled_ =
        cudf_velox::CudfConfig::getInstance().streamingGroupbyEnabled;
    cudf_velox::CudfConfig::getInstance().streamingGroupbyEnabled = false;
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoAggregateFunctions("");
  }

  void TearDown() override {
    cudf_velox::CudfConfig::getInstance().batchSizeMaxThreshold =
        savedBatchSizeMaxThreshold_;
    cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionRows =
        savedGroupbyMaxPartitionRows_;
    cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionBytes =
        savedGroupbyMaxPartitionBytes_;
    cudf_velox::CudfConfig::getInstance().streamingGroupbyEnabled =
        savedStreamingGroupbyEnabled_;
    cudf_velox::unregisterCudf();
    cudf_velox::unregisterAggregateFunctions();
    OperatorTestBase::TearDown();
  }

  std::vector<RowVectorPtr>
  makeVectors(const RowTypePtr& rowType, size_t size, int numVectors) {
    std::vector<RowVectorPtr> vectors;
    VectorFuzzer fuzzer({.vectorSize = size}, pool());
    for (int32_t i = 0; i < numVectors; ++i) {
      vectors.push_back(fuzzer.fuzzInputRow(rowType));
    }
    return vectors;
  }

  template <typename T>
  void testSingleKey(
      const std::vector<RowVectorPtr>& vectors,
      const std::string& keyName,
      bool ignoreNullKeys,
      bool distinct) {
    std::vector<std::string> aggregates;
    if (!distinct) {
      // TODO (dm): "sum(15)", "sum(0.1)",  "min(15)",  "min(0.1)", "max(15)",
      // "max(0.1)",
      aggregates = {
          "sum(c1)",
          "sum(c2)",
          "sum(c4)",
          "sum(c5)",
          "min(c1)",
          "min(c2)",
          "min(c3)",
          "min(c4)",
          "min(c5)",
          "max(c1)",
          "max(c2)",
          "max(c3)",
          "max(c4)",
          "max(c5)"};
    }

    auto op = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {keyName},
                      aggregates,
                      {},
                      core::AggregationNode::Step::kPartial,
                      ignoreNullKeys)
                  .planNode();

    std::string fromClause = "FROM tmp";
    if (ignoreNullKeys) {
      fromClause += " WHERE " + keyName + " IS NOT NULL";
    }
    if (distinct) {
      assertQuery(op, "SELECT distinct " + keyName + " " + fromClause);
    } else {
      // TODO (dm): sum(15), sum(cast(0.1 as double)), min(15), min(0.1),
      // max(15), max(0.1),
      assertQuery(
          op,
          "SELECT " + keyName +
              ", sum(c1), sum(c2), sum(c4), sum(c5) , min(c1), min(c2), min(c3), min(c4), min(c5), max(c1), max(c2), max(c3), max(c4), max(c5) " +
              fromClause + " GROUP BY " + keyName);
    }
  }

  void testMultiKey(
      const std::vector<RowVectorPtr>& vectors,
      bool ignoreNullKeys,
      bool distinct) {
    std::vector<std::string> aggregates;
    // TODO (dm): "sum(15)", "sum(0.1)",  "min(15)",  "min(0.1)", "max(15)",
    // "max(0.1)"
    if (!distinct) {
      aggregates = {
          "sum(c4)",
          "sum(c5)",
          "min(c3)",
          "min(c4)",
          "min(c5)",
          "max(c3)",
          "max(c4)",
          "max(c5)"};
    }
    auto op = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0", "c1", "c6"},
                      aggregates,
                      {},
                      core::AggregationNode::Step::kPartial,
                      ignoreNullKeys)
                  .planNode();

    std::string fromClause = "FROM tmp";
    if (ignoreNullKeys) {
      fromClause +=
          " WHERE c0 IS NOT NULL AND c1 IS NOT NULL AND c6 IS NOT NULL";
    }
    if (distinct) {
      assertQuery(op, "SELECT distinct c0, c1, c6 " + fromClause);
    } else {
      // TODO (dm): sum(15), sum(cast(0.1 as double)), min(15), min(0.1),
      // max(15), max(0.1),, sum(1)
      assertQuery(
          op,
          "SELECT c0, c1, c6, sum(c4), sum(c5), min(c3), min(c4), min(c5),  max(c3), max(c4), max(c5) " +
              fromClause + " GROUP BY c0, c1, c6");
    }
  }

  // Appends the aggregation of 'groupingKeys' and 'aggregates' in 'steps' to
  // 'builder' and returns the plan. 'masks' are the aggregates' FILTER masks.
  core::PlanNodePtr makeAggregationPlan(
      PlanBuilder builder,
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      AggSteps steps,
      const std::vector<std::string>& masks = {}) {
    switch (steps) {
      case AggSteps::kSingle:
        builder.singleAggregation(groupingKeys, aggregates, masks);
        break;
      case AggSteps::kPartialFinal:
        builder.partialAggregation(groupingKeys, aggregates, masks)
            .finalAggregation();
        break;
      case AggSteps::kPartialIntermediateFinal:
        builder.partialAggregation(groupingKeys, aggregates, masks)
            .intermediateAggregation()
            .finalAggregation();
        break;
    }
    return builder.planNode();
  }

  void testAggregation(
      const std::vector<RowVectorPtr>& data,
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::string& expectedSql,
      AggSteps steps,
      const std::unordered_map<std::string, std::string>& configs = {},
      const std::vector<std::string>& masks = {}) {
    AssertQueryBuilder(
        makeAggregationPlan(
            PlanBuilder().values(data), groupingKeys, aggregates, steps, masks),
        duckDbQueryRunner_)
        .configs(configs)
        .assertResults(expectedSql);
  }

  // Runs 'plan' on the CPU operators and returns its rows, the reference for
  // a GPU run of the same plan.
  RowVectorPtr cpuResults(
      const core::PlanNodePtr& plan,
      const std::unordered_map<std::string, std::string>& configs = {}) {
    return AssertQueryBuilder(plan)
        .configs(configs)
        .config(cudf_velox::CudfConfig::kCudfEnabled, "false")
        .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, "true")
        .copyResults(pool());
  }

  void testGlobalCountStarZeroColumns(AggSteps steps) {
    auto data = makeRowVector({
        makeFlatVector<int64_t>({1, 2, 3, 4}),
    });
    createDuckDbTable({data});

    auto builder = PlanBuilder().values({data}).filter("c0 > 0").project({});
    switch (steps) {
      case AggSteps::kSingle:
        builder.singleAggregation({}, {"count(*)"});
        break;
      case AggSteps::kPartialFinal:
        builder.partialAggregation({}, {"count(*)"}).finalAggregation();
        break;
      case AggSteps::kPartialIntermediateFinal:
        builder.partialAggregation({}, {"count(*)"})
            .intermediateAggregation()
            .finalAggregation();
        break;
    }
    assertQuery(builder.planNode(), "SELECT count(*) FROM tmp WHERE c0 > 0");
  }

  void setGroupbyMaxPartitionRows(std::optional<int32_t> maxRows) {
    cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionRows = maxRows;
  }

  // Returns the 'numKeys' smallest BIGINT keys from zero up that the buffered
  // state of the aggregation node 'planNodeId' puts in the hash buckets
  // [bucketBegin, bucketEnd).
  std::vector<int64_t> keysInBuckets(
      const core::PlanNodeId& planNodeId,
      int32_t bucketBegin,
      int32_t bucketEnd,
      size_t numKeys) {
    using cudf_velox::PartitionedBufferedState;
    const auto rowType = ROW("c0", BIGINT());
    auto candidates = makeRowVector(
        {"c0"},
        {makeFlatVector<int64_t>(20'000, [](auto row) { return row; })});
    auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
    auto table = cudf_velox::with_arrow::toCudfTable(
        candidates, pool(), stream, cudf_velox::get_output_mr());

    cudf_velox::HashRouting routing;
    routing.keyIndices = {0};
    routing.seed = PartitionedBufferedState::hashSeedFor(planNodeId);
    routing.numBuckets = PartitionedBufferedState::kDefaultNumBuckets;
    routing.bucketBounds = {
        0,
        bucketBegin,
        bucketEnd,
        PartitionedBufferedState::kDefaultNumBuckets};
    auto [routed, offsets] = cudf_velox::partitionByHashRouting(
        table->view(), routing, stream, cudf_velox::get_output_mr());
    auto routedRows = cudf_velox::with_arrow::toVeloxColumn(
        routed->view(),
        pool(),
        rowType,
        "",
        stream,
        cudf_velox::get_output_mr());
    stream.sync();

    auto* routedKeys = routedRows->childAt(0)->as<FlatVector<int64_t>>();
    std::vector<int64_t> keys;
    for (auto row = offsets[1]; row < offsets[2]; ++row) {
      keys.push_back(routedKeys->valueAt(row));
    }
    VELOX_CHECK_GE(keys.size(), numKeys);
    std::sort(keys.begin(), keys.end());
    keys.resize(numKeys);
    return keys;
  }

  RowTypePtr rowType_{
      ROW({"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
          {BIGINT(),
           SMALLINT(),
           INTEGER(),
           BIGINT(),
           DOUBLE(), // DM: This used to be REAL() but we don't support that
           DOUBLE(),
           VARCHAR()})};
  std::optional<int32_t> savedBatchSizeMaxThreshold_;
  std::optional<int32_t> savedGroupbyMaxPartitionRows_;
  std::optional<uint64_t> savedGroupbyMaxPartitionBytes_;
  bool savedStreamingGroupbyEnabled_{false};
};

class StreamingGroupbyAggregationTest : public AggregationTest {
 protected:
  void SetUp() override {
    AggregationTest::SetUp();
    auto& config = cudf_velox::CudfConfig::getInstance();
    savedOutputMemoryResource_ = config.outputMemoryResource;
    savedCapacityMultiplier_ = config.streamingGroupbyCapacityMultiplier;
    savedMaxPartitionKeys_ = config.streamingGroupbyMaxPartitionKeys;
    config.streamingGroupbyEnabled = true;
  }

  void TearDown() override {
    cudf_velox::CudfConfig::getInstance().outputMemoryResource =
        savedOutputMemoryResource_;
    cudf_velox::CudfConfig::getInstance().streamingGroupbyCapacityMultiplier =
        savedCapacityMultiplier_;
    cudf_velox::CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys =
        savedMaxPartitionKeys_;
    AggregationTest::TearDown();
  }

  std::vector<RowVectorPtr> makeHighCardinalityBatches(
      int32_t batchRows,
      int32_t numBatches) {
    std::vector<RowVectorPtr> vectors;
    vectors.reserve(numBatches);
    for (int32_t batch = 0; batch < numBatches; ++batch) {
      const auto offset = static_cast<int64_t>(batch) * batchRows;
      vectors.push_back(makeRowVector({
          makeFlatVector<int64_t>(
              batchRows, [offset](auto row) { return offset + row; }),
          makeFlatVector<int64_t>(batchRows, [](auto /*row*/) { return 1; }),
      }));
    }
    return vectors;
  }

 private:
  std::string savedOutputMemoryResource_;
  double savedCapacityMultiplier_{2.0};
  std::optional<int32_t> savedMaxPartitionKeys_;
};

bool hasStreamingGroupbyStat(
    const std::shared_ptr<exec::Task>& task,
    const core::PlanNodeId& planNodeId,
    std::string_view name) {
  const auto planStats = toPlanStats(task->taskStats());
  const auto it = planStats.find(planNodeId);
  return it != planStats.end() &&
      it->second.customStats.count(std::string{name}) > 0;
}

int64_t streamingGroupbyStatSum(
    const std::shared_ptr<exec::Task>& task,
    const core::PlanNodeId& planNodeId,
    std::string_view name) {
  const auto planStats = toPlanStats(task->taskStats());
  const auto planIt = planStats.find(planNodeId);
  if (planIt == planStats.end()) {
    return 0;
  }
  const auto statIt = planIt->second.customStats.find(std::string{name});
  return statIt == planIt->second.customStats.end() ? 0 : statIt->second.sum;
}

// Returns 'plan', whose root is a final aggregation, with that aggregation
// ignoring null keys. A final aggregation built over a partial one copies the
// flag from it, and a partial aggregation that ignores null keys passes none
// on. This is the way to send null keys to a final step that ignores them.
core::PlanNodePtr ignoreNullKeysInFinal(const core::PlanNodePtr& plan) {
  const auto* finalNode =
      dynamic_cast<const core::AggregationNode*>(plan.get());
  VELOX_CHECK_NOT_NULL(finalNode);
  VELOX_CHECK_EQ(finalNode->step(), core::AggregationNode::Step::kFinal);
  return core::AggregationNode::Builder(*finalNode)
      .ignoreNullKeys(true)
      .build();
}

TEST_F(AggregationTest, global) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  // DM: removed "sum(15)","min(15)","max(15)",
  auto op = PlanBuilder()
                .values(vectors)
                .aggregation(
                    {},
                    {"sum(c1)",
                     "sum(c2)",
                     "sum(c4)",
                     "sum(c5)",

                     "min(c1)",
                     "min(c2)",
                     "min(c3)",
                     "min(c4)",
                     "min(c5)",

                     "max(c1)",
                     "max(c2)",
                     "max(c3)",
                     "max(c4)",
                     "max(c5)"},
                    {},
                    core::AggregationNode::Step::kPartial,
                    false)
                .planNode();

  // DM: removed sum(15), min(15), max(15),
  assertQuery(
      op,
      "SELECT sum(c1), sum(c2), sum(c4), sum(c5), "
      "min(c1), min(c2), min(c3), min(c4), min(c5), "
      "max(c1), max(c2), max(c3), max(c4), max(c5) FROM tmp");
}

TEST_F(AggregationTest, minMaxTimestampGlobal) {
  std::vector<std::optional<Timestamp>> timestamps = {
      Timestamp(1609459200, 0), // 2021-01-01 00:00:00
      Timestamp(1609459200, 500000000), // 2021-01-01 00:00:00.500
      Timestamp(1609545600, 0), // 2021-01-02 00:00:00
      std::nullopt,
      Timestamp(1609459199, 900000000) // 2020-12-31 23:59:59.900
  };

  auto data = makeRowVector(
      {makeNullableFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({}, {"min(c0)", "max(c0)"})
                  .planNode();

  assertQuery(plan, "SELECT min(c0), max(c0) FROM tmp");
}

TEST_F(AggregationTest, minMaxTimestampGroupBy) {
  std::vector<std::optional<Timestamp>> timestamps = {
      Timestamp(1609459200, 0), // 2021-01-01 00:00:00
      std::nullopt,
      Timestamp(1609545600, 0), // 2021-01-02 00:00:00
      Timestamp(1609459199, 0), // 2020-12-31 23:59:59
      Timestamp(1609632000, 0) // 2021-01-03 00:00:00
  };

  auto data = makeRowVector(
      {makeFlatVector<int32_t>({1, 1, 2, 2, 2}),
       makeNullableFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({"c0"}, {"min(c1)", "max(c1)"})
                  .planNode();

  assertQuery(plan, "SELECT c0, min(c1), max(c1) FROM tmp GROUP BY c0");
}

TEST_F(AggregationTest, minMaxDateGlobal) {
  // cuDF represents DATE as TIMESTAMP_DAYS, a distinct type from TIMESTAMP, so
  // exercise min/max on it directly.
  std::vector<std::optional<int32_t>> dates = {
      DATE()->toDays("2021-01-01"),
      DATE()->toDays("2021-01-02"),
      std::nullopt,
      DATE()->toDays("2020-12-31"),
      DATE()->toDays("2021-01-03"),
  };

  auto data = makeRowVector({makeNullableFlatVector<int32_t>(dates, DATE())});
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({}, {"min(c0)", "max(c0)"})
                  .planNode();

  assertQuery(plan, "SELECT min(c0), max(c0) FROM tmp");
}

TEST_F(AggregationTest, minMaxDateGroupBy) {
  std::vector<std::optional<int32_t>> dates = {
      DATE()->toDays("2021-01-01"),
      std::nullopt,
      DATE()->toDays("2021-01-02"),
      DATE()->toDays("2020-12-31"),
      DATE()->toDays("2021-01-03"),
  };

  auto data = makeRowVector(
      {makeFlatVector<int32_t>({1, 1, 2, 2, 2}),
       makeNullableFlatVector<int32_t>(dates, DATE())});
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({"c0"}, {"min(c1)", "max(c1)"})
                  .planNode();

  assertQuery(plan, "SELECT c0, min(c1), max(c1) FROM tmp GROUP BY c0");
}

TEST_F(AggregationTest, singleBigintKey) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testSingleKey<int64_t>(vectors, "c0", false, false);
  testSingleKey<int64_t>(vectors, "c0", true, false);
}

TEST_F(AggregationTest, singleBigintKeyDistinct) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testSingleKey<int64_t>(vectors, "c0", false, true);
  testSingleKey<int64_t>(vectors, "c0", true, true);
}

TEST_F(AggregationTest, singleStringKey) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testSingleKey<StringView>(vectors, "c6", false, false);
  testSingleKey<StringView>(vectors, "c6", true, false);
}

TEST_F(AggregationTest, singleStringKeyDistinct) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testSingleKey<StringView>(vectors, "c6", false, true);
  testSingleKey<StringView>(vectors, "c6", true, true);
}

TEST_F(AggregationTest, multiKey) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testMultiKey(vectors, false, false);
  testMultiKey(vectors, true, false);
}

TEST_F(AggregationTest, multiKeyDistinct) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testMultiKey(vectors, false, true);
  testMultiKey(vectors, true, true);
}

TEST_F(AggregationTest, aggregateOfNulls) {
  auto rowVector = makeRowVector({
      BatchMaker::createVector<TypeKind::BIGINT>(
          rowType_->childAt(0), 100, *pool_),
      makeNullConstant(TypeKind::SMALLINT, 100),
  });

  auto vectors = {rowVector};
  createDuckDbTable(vectors);

  auto op = PlanBuilder()
                .values(vectors)
                .aggregation(
                    {"c0"},
                    {"sum(c1)", "min(c1)", "max(c1)"},
                    {},
                    core::AggregationNode::Step::kPartial,
                    false)
                .planNode();

  assertQuery(op, "SELECT c0, sum(c1), min(c1), max(c1) FROM tmp GROUP BY c0");

  // global aggregation
  op = PlanBuilder()
           .values(vectors)
           .aggregation(
               {},
               {"sum(c1)", "min(c1)", "max(c1)"},
               {},
               core::AggregationNode::Step::kPartial,
               false)
           .planNode();

  assertQuery(op, "SELECT sum(c1), min(c1), max(c1) FROM tmp");
}

TEST_F(AggregationTest, varcharMinMax) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  // Groupby with varchar min/max.
  auto op = PlanBuilder()
                .values(vectors)
                .aggregation(
                    {"c0"},
                    {"min(c6)", "max(c6)"},
                    {},
                    core::AggregationNode::Step::kPartial,
                    false)
                .planNode();

  assertQuery(op, "SELECT c0, min(c6), max(c6) FROM tmp GROUP BY c0");

  // Global aggregation with varchar min/max.
  op = PlanBuilder()
           .values(vectors)
           .aggregation(
               {},
               {"min(c6)", "max(c6)"},
               {},
               core::AggregationNode::Step::kPartial,
               false)
           .planNode();

  assertQuery(op, "SELECT min(c6), max(c6) FROM tmp");
}

TEST_F(AggregationTest, allKeyTypes) {
  // Covers different key types. Unlike the integer/string tests, the
  // hash table begins life in the generic mode, not array or
  // normalized key. Add types here as they become supported.
  auto rowType = ROW(
      {"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
      {DOUBLE(), REAL(), BIGINT(), INTEGER(), BOOLEAN(), VARCHAR(), DOUBLE()});

  std::vector<RowVectorPtr> batches;
  for (auto i = 0; i < 10; ++i) {
    batches.push_back(
        std::static_pointer_cast<RowVector>(
            BatchMaker::createBatch(rowType, 100, *pool_)));
  }
  createDuckDbTable(batches);
  auto op =
      PlanBuilder()
          .values(batches)
          .singleAggregation({"c0", "c1", "c2", "c3", "c4", "c5"}, {"sum(c6)"})
          .planNode();

  // DM: Instead of sum(c6), this was sum(1) but we don't yet support constants
  assertQuery(
      op,
      "SELECT c0, c1, c2, c3, c4, c5, sum(c6) FROM tmp "
      " GROUP BY c0, c1, c2, c3, c4, c5");
}

TEST_F(AggregationTest, ignoreNullKeys) {
  // Some keys are null.
  auto data = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {std::nullopt, 1, std::nullopt, 2, std::nullopt, 1, 2}),
      makeFlatVector<int32_t>({-1, 1, -2, 2, -3, 3, 4}),
  });

  auto makePlan = [&](bool ignoreNullKeys) {
    return PlanBuilder()
        .values({data})
        .aggregation(
            {"c0"},
            {"sum(c1)"},
            {},
            core::AggregationNode::Step::kPartial,
            ignoreNullKeys)
        .planNode();
  };

  auto expected = makeRowVector({
      makeFlatVector<int32_t>({1, 2}),
      makeFlatVector<int64_t>({4, 6}),
  });
  AssertQueryBuilder(makePlan(true)).assertResults(expected);

  expected = makeRowVector({
      makeNullableFlatVector<int32_t>({std::nullopt, 1, 2}),
      makeFlatVector<int64_t>({-6, 4, 6}),
  });
  AssertQueryBuilder(makePlan(false)).assertResults(expected);

  // All keys are null.
  data = makeRowVector({
      makeAllNullFlatVector<int32_t>(3),
      makeFlatVector<int32_t>({1, 2, 3}),
  });

  AssertQueryBuilder(makePlan(true)).assertEmptyResults();
}

TEST_F(AggregationTest, avgSingleGrouped) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  // DM: removed avg(c3). We're having overflow issues with int64_t.
  std::vector<std::string> aggregates = {
      "avg(c1)", "avg(c2)", "avg(c4)", "avg(c5)"};

  std::string keyName = "c0";
  auto op = PlanBuilder()
                .values(vectors)
                .singleAggregation({keyName}, aggregates)
                .planNode();

  assertQuery(
      op,
      "SELECT " + keyName + ", avg(c1), avg(c2), avg(c4), avg(c5) " +
          "FROM tmp GROUP BY " + keyName);
}

TEST_F(AggregationTest, avgPartialFinalGrouped) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  // DM: removed avg(c3). We're having overflow issues with int64_t.
  std::vector<std::string> aggregates = {
      "avg(c1)", "avg(c2)", "avg(c4)", "avg(c5)"};

  std::string keyName = "c0";
  auto op = PlanBuilder()
                .values(vectors)
                .partialAggregation({keyName}, aggregates)
                .finalAggregation()
                .planNode();

  assertQuery(
      op,
      "SELECT " + keyName + ", avg(c1), avg(c2), avg(c4), avg(c5) " +
          "FROM tmp GROUP BY " + keyName);
}

TEST_F(AggregationTest, avgPartialIntermediateFinalGrouped) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::vector<std::string> aggregates = {
      "avg(c1)", "avg(c2)", "avg(c4)", "avg(c5)"};

  std::string keyName = "c0";
  auto op = PlanBuilder()
                .values(vectors)
                .partialAggregation({keyName}, aggregates)
                .intermediateAggregation()
                .finalAggregation()
                .planNode();

  assertQuery(
      op,
      "SELECT " + keyName + ", avg(c1), avg(c2), avg(c4), avg(c5) " +
          "FROM tmp GROUP BY " + keyName);
}

TEST_F(AggregationTest, avgSingleGlobal) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::vector<std::string> aggregates = {
      "avg(c1)", "avg(c2)", "avg(c4)", "avg(c5)"};
  auto op = PlanBuilder()
                .values(vectors)
                .singleAggregation({}, aggregates)
                .planNode();

  assertQuery(op, "SELECT avg(c1), avg(c2), avg(c4), avg(c5) FROM tmp");
}

TEST_F(AggregationTest, avgPartialFinalGlobal) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::vector<std::string> aggregates = {
      "avg(c1)", "avg(c2)", "avg(c4)", "avg(c5)"};

  auto op = PlanBuilder()
                .values(vectors)
                .partialAggregation({}, aggregates)
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT avg(c1), avg(c2), avg(c4), avg(c5) FROM tmp");
}

TEST_F(AggregationTest, avgPartialIntermediateFinalGlobal) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::vector<std::string> aggregates = {
      "avg(c1)", "avg(c2)", "avg(c4)", "avg(c5)"};

  auto op = PlanBuilder()
                .values(vectors)
                .partialAggregation({}, aggregates)
                .intermediateAggregation()
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT avg(c1), avg(c2), avg(c4), avg(c5) FROM tmp");
}

TEST_F(AggregationTest, countStarGlobal) {
  auto vectors = makeVectors(rowType_, 10, 100);

  createDuckDbTable(vectors);

  auto op = PlanBuilder()
                .values(vectors)
                .filter("c0 > 10")
                .project({})
                .partialAggregation({}, {"count(*)"})
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT count(*) FROM tmp WHERE c0 > 10");
}

TEST_F(AggregationTest, countStarGlobalNonZeroRowsColumns) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .partialAggregation({}, {"count(*)"})
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT count(*) FROM tmp");
}

TEST_F(AggregationTest, countStarGlobalZeroRows) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .filter("c0 > 10")
                .partialAggregation({}, {"count(*)"})
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT count(*) FROM tmp WHERE c0 > 10");
}

TEST_F(AggregationTest, countStarGlobalPartialFinalZeroColumnsLocalPartition) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values({data})
                  .filter("c0 > 0")
                  .project({})
                  .partialAggregation({}, {"count(*)"})
                  .localPartitionRoundRobin()
                  .finalAggregation()
                  .planNode();

  AssertQueryBuilder(duckDbQueryRunner_)
      .config(core::QueryConfig::kMaxLocalExchangePartitionCount, "2")
      .plan(plan)
      .assertResults("SELECT count(*) FROM tmp WHERE c0 > 0");
}

TEST_F(AggregationTest, countConstantSingleGroupByNonZeroKey) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors,
      {"c2"},
      {"count(1)"},
      "SELECT c2, count(1) FROM tmp GROUP BY c2",
      AggSteps::kSingle);
}

TEST_F(AggregationTest, countConstantPartialFinalGroupByNonZeroKey) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors,
      {"c2"},
      {"count(1)"},
      "SELECT c2, count(1) FROM tmp GROUP BY c2",
      AggSteps::kPartialFinal);
}

// Parameterized fixture that runs each count-aggregation scenario across
// single, partial+final, and partial+intermediate+final steps.
class CountAggregationStepsTest
    : public AggregationTest,
      public testing::WithParamInterface<AggregationTest::AggSteps> {};

TEST_P(CountAggregationStepsTest, countStarGlobalZeroColumns) {
  testGlobalCountStarZeroColumns(GetParam());
}

TEST_P(CountAggregationStepsTest, countStarVsCountColumnGlobalNulls) {
  auto data = makeRowVector({
      makeNullableFlatVector<int64_t>({1, std::nullopt, 2, std::nullopt}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data},
      {},
      {"count(*)", "count(c0)"},
      "SELECT count(*), count(c0) FROM tmp",
      GetParam());
}

TEST_P(CountAggregationStepsTest, countGroupBy) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors,
      {"c0"},
      {"count(0)"},
      "SELECT c0, count(*) FROM tmp GROUP BY c0",
      GetParam());
}

TEST_P(CountAggregationStepsTest, countConstantGroupBy) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors,
      {"c0"},
      {"count(1)"},
      "SELECT c0, count(1) FROM tmp GROUP BY c0",
      GetParam());
}

TEST_P(CountAggregationStepsTest, countGlobal) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors, {}, {"count(0)"}, "SELECT count(*) FROM tmp", GetParam());
}

TEST_P(CountAggregationStepsTest, countStarGlobal) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors, {}, {"count(*)"}, "SELECT count(*) FROM tmp", GetParam());
}

TEST_P(CountAggregationStepsTest, countStarGroupBy) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors,
      {"c0"},
      {"count(*)"},
      "SELECT c0, count(*) FROM tmp GROUP BY c0",
      GetParam());
}

TEST_P(CountAggregationStepsTest, countColumnGlobal) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors, {}, {"count(c0)"}, "SELECT count(c0) FROM tmp", GetParam());
}

TEST_P(CountAggregationStepsTest, countColumnGlobalNulls) {
  auto data = makeRowVector({
      makeNullableFlatVector<int64_t>({1, std::nullopt, 2, std::nullopt}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data}, {}, {"count(c0)"}, "SELECT count(c0) FROM tmp", GetParam());
}

TEST_P(CountAggregationStepsTest, countColumnGroupBy) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);
  testAggregation(
      vectors,
      {"c0"},
      {"count(c3)"},
      "SELECT c0, count(c3) FROM tmp GROUP BY c0",
      GetParam());
}

TEST_P(CountAggregationStepsTest, countColumnGroupByNulls) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 1, 2, 2, 3, 3}),
      makeNullableFlatVector<int64_t>(
          {10, std::nullopt, 20, std::nullopt, std::nullopt, std::nullopt}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data},
      {"c0"},
      {"count(c1)"},
      "SELECT c0, count(c1) FROM tmp GROUP BY c0",
      GetParam());
}

TEST_P(CountAggregationStepsTest, countStarVsCountColumnGroupByNulls) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 1, 2, 2, 3, 3}),
      makeNullableFlatVector<int64_t>(
          {10, std::nullopt, 20, std::nullopt, std::nullopt, std::nullopt}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data},
      {"c0"},
      {"count(*)", "count(c1)"},
      "SELECT c0, count(*), count(c1) FROM tmp GROUP BY c0",
      GetParam());
}

TEST_P(CountAggregationStepsTest, countNullConstantMarkerForIntersectShape) {
  auto data = makeRowVector({
      makeFlatVector<StringView>({"left_only", "left_only", "both"}),
  });

  auto plan = PlanBuilder()
                  .values({data})
                  .project({
                      "true AS left_marker",
                      "cast(null AS boolean) AS right_marker",
                      "c0 AS key",
                  })
                  .partialAggregation(
                      {"key"}, {"count(left_marker)", "count(right_marker)"})
                  .finalAggregation()
                  .filter("a0 >= 1 AND a1 = 0")
                  .project({"key", "a0"})
                  .planNode();

  auto expected = makeRowVector({
      makeFlatVector<StringView>({"left_only", "both"}),
      makeFlatVector<int64_t>({2, 1}),
  });
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_P(CountAggregationStepsTest, countConstantGlobalNulls) {
  auto data = makeRowVector({
      makeNullableFlatVector<int64_t>({1, std::nullopt, 2, std::nullopt}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data}, {}, {"count(1)"}, "SELECT count(1) FROM tmp", GetParam());
}

TEST_P(CountAggregationStepsTest, countNullGlobal) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data}, {}, {"count(null)"}, "SELECT count(null) FROM tmp", GetParam());
}

TEST_P(CountAggregationStepsTest, countNullGroupBy) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 1, 2, 2, 3, 3}),
      makeFlatVector<int64_t>({10, 20, 30, 40, 50, 60}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data},
      {"c0"},
      {"count(null)"},
      "SELECT c0, count(null) FROM tmp GROUP BY c0",
      GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    CountAggregation,
    CountAggregationStepsTest,
    testing::Values(
        AggregationTest::AggSteps::kSingle,
        AggregationTest::AggSteps::kPartialFinal,
        AggregationTest::AggSteps::kPartialIntermediateFinal),
    [](const testing::TestParamInfo<AggregationTest::AggSteps>& info)
        -> std::string {
      switch (info.param) {
        case AggregationTest::AggSteps::kSingle:
          return "Single";
        case AggregationTest::AggSteps::kPartialFinal:
          return "PartialFinal";
        case AggregationTest::AggSteps::kPartialIntermediateFinal:
          return "PartialIntermediateFinal";
      }
      return "Unknown";
    });

/// Tests the spark scenario of having different types of aggs in the same
/// planNode Specific example being tested is
/// https://github.com/facebookincubator/velox/issues/12830#issuecomment-2783340233
TEST_F(AggregationTest, companionAggs) {
  std::vector<int64_t> keys0{1, 1, 1, 2, 1, 1, 2, 2};
  std::vector<int64_t> keys1{1, 2, 1, 2, 1, 2, 1, 2};
  std::vector<int64_t> values{1, 2, 3, 4, 5, 6, 7, 8};
  auto rowVector = makeRowVector(
      {makeFlatVector<int64_t>(keys0),
       makeFlatVector<int64_t>(keys1),
       makeFlatVector<int64_t>(values)});

  createDuckDbTable({rowVector});

  auto op =
      PlanBuilder()
          .values({rowVector})
          .singleAggregation({"c2", "c0"}, {"count_partial(c1)"})
          .localPartition({"c2", "c0"})
          .singleAggregation({"c0"}, {"count_merge(a0)", "count_partial(c2)"})
          .localPartition({"c0"})
          .singleAggregation({"c0"}, {"count_merge(a0)", "count_merge(a1)"})
          .planNode();
  assertQuery(
      op, "SELECT c0, count(c1), count(distinct c2) FROM tmp GROUP BY c0");
}

TEST_F(AggregationTest, partialAggregationMemoryLimit) {
  auto vectors = {
      makeRowVector({makeFlatVector<int32_t>(
          100, [](auto row) { return row; }, nullEvery(5))}),
      makeRowVector({makeFlatVector<int32_t>(
          110, [](auto row) { return row + 29; }, nullEvery(7))}),
      makeRowVector({makeFlatVector<int32_t>(
          90, [](auto row) { return row - 71; }, nullEvery(7))}),
  };

  createDuckDbTable(vectors);

  // Set an artificially low limit on the amount of data to accumulate in
  // the partial aggregation.

  // Distinct aggregation.
  core::PlanNodeId aggNodeId;
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config(QueryConfig::kMaxPartialAggregationMemory, 100)
                  .plan(
                      PlanBuilder()
                          .values(vectors)
                          .partialAggregation({"c0"}, {})
                          .capturePlanNodeId(aggNodeId)
                          .finalAggregation()
                          .planNode())
                  .assertResults("SELECT distinct c0 FROM tmp");

  auto rowFlushStats = PlanNodeStats::extract(task->taskStats(), aggNodeId)
                           .customStats.at("flushRowCount");
  EXPECT_GT(rowFlushStats.sum, 0);
  EXPECT_GT(rowFlushStats.max, 0);

  // Count aggregation.
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .config(QueryConfig::kMaxPartialAggregationMemory, 1)
             .plan(
                 PlanBuilder()
                     .values(vectors)
                     .partialAggregation({"c0"}, {"count(1)"})
                     .capturePlanNodeId(aggNodeId)
                     .finalAggregation()
                     .planNode())
             .assertResults("SELECT c0, count(1) FROM tmp GROUP BY 1");

  rowFlushStats = PlanNodeStats::extract(task->taskStats(), aggNodeId)
                      .customStats.at("flushRowCount");
  EXPECT_GT(rowFlushStats.sum, 0);
  EXPECT_GT(rowFlushStats.max, 0);

  // Global aggregation.
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .config(QueryConfig::kMaxPartialAggregationMemory, 1)
             .plan(
                 PlanBuilder()
                     .values(vectors)
                     .partialAggregation({}, {"sum(c0)"})
                     .capturePlanNodeId(aggNodeId)
                     .finalAggregation()
                     .planNode())
             .assertResults("SELECT sum(c0) FROM tmp");
  EXPECT_EQ(
      0,
      PlanNodeStats::extract(task->taskStats(), aggNodeId)
          .customStats.count("flushRowCount"));
}

TEST_F(AggregationTest, partialAggregationRowLimitFlushStats) {
  // Each batch holds 60 keys twice, and the batches have no key in common.
  // With a limit of 100 rows the second batch makes the partial step flush the
  // keys of the first batch, and its own keys are flushed at the end of the
  // input. The memory limit keeps its default, so that only the row limit
  // flushes.
  setGroupbyMaxPartitionRows(100);
  std::vector<RowVectorPtr> vectors;
  for (int64_t firstKey : {0, 60}) {
    vectors.push_back(makeRowVector({makeFlatVector<int64_t>(
        120, [&](auto row) { return firstKey + row % 60; })}));
  }
  createDuckDbTable(vectors);

  struct {
    std::vector<std::string> aggregates;
    std::string duckDbSql;
  } testSettings[] = {
      {{}, "SELECT distinct c0 FROM tmp"},
      {{"count(1)"}, "SELECT c0, count(1) FROM tmp GROUP BY 1"},
  };
  for (const auto& setting : testSettings) {
    SCOPED_TRACE(setting.duckDbSql);
    core::PlanNodeId partialAggId;
    auto plan = PlanBuilder()
                    .values(vectors)
                    .partialAggregation({"c0"}, setting.aggregates)
                    .capturePlanNodeId(partialAggId)
                    .finalAggregation()
                    .planNode();
    auto task = AssertQueryBuilder(duckDbQueryRunner_)
                    .maxDrivers(1)
                    .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 120)
                    .plan(plan)
                    .assertResults(setting.duckDbSql);

    const auto stats =
        PlanNodeStats::extract(task->taskStats(), partialAggId).customStats;
    const auto& flushRowCount = stats.at("flushRowCount");
    EXPECT_EQ(flushRowCount.count, 2);
    EXPECT_EQ(flushRowCount.sum, 120);
    // Each flush holds 60 keys that came from 120 input rows.
    const auto& aggregationPct = stats.at("partialAggregationPct");
    EXPECT_EQ(aggregationPct.count, 2);
    EXPECT_EQ(aggregationPct.min, 50);
    EXPECT_EQ(aggregationPct.max, 50);
  }
}

TEST_F(AggregationTest, finalAggregationStreamsOnAddInput) {
  auto vectors = {
      makeRowVector({makeFlatVector<int32_t>(
          100, [](auto row) { return row; }, nullEvery(5))}),
      makeRowVector({makeFlatVector<int32_t>(
          110, [](auto row) { return row + 29; }, nullEvery(7))}),
      makeRowVector({makeFlatVector<int32_t>(
          90, [](auto row) { return row - 71; }, nullEvery(7))}),
  };

  createDuckDbTable(vectors);

  // Force the final aggregation to see multiple addInput() calls by setting an
  // artificially low limit on the amount of data to accumulate in the partial
  // aggregation.
  core::PlanNodeId partialAggId;
  core::PlanNodeId finalAggId;
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                  .plan(
                      PlanBuilder()
                          .values(vectors)
                          .partialAggregation({"c0"}, {"sum(c0)"})
                          .capturePlanNodeId(partialAggId)
                          .finalAggregation()
                          .capturePlanNodeId(finalAggId)
                          .planNode())
                  .assertResults("SELECT c0, sum(c0) FROM tmp GROUP BY 1");

  const auto planStats = toPlanStats(task->taskStats());
  EXPECT_GT(planStats.at(partialAggId).customStats.at("flushRowCount").sum, 0);
  EXPECT_GT(planStats.at(finalAggId).outputRows, 0);
}

DEBUG_ONLY_TEST_F(
    AggregationTest,
    finalAggregationReleasesPreviousResultBeforeAggregate) {
  auto vectors = {
      makeRowVector({makeFlatVector<int64_t>({1, 2, 1, 3})}),
      makeRowVector({makeFlatVector<int64_t>({2, 3, 4, 2})}),
      makeRowVector({makeFlatVector<int64_t>({1, 4, 5, 5})}),
  };
  createDuckDbTable(vectors);

  // Observe ownership without keeping the old GPU table alive ourselves.
  std::weak_ptr<cudf_velox::CudfVector> previousResult;
  size_t concatenations = 0;
  size_t replacements = 0;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cudf_velox::CudfGroupby::GroupbyBufferedStateOps::mergeChunks::beforeConcatenate",
      std::function<void(cudf_velox::CudfVectorPtr*)>([&](auto* result) {
        ASSERT_NE(*result, nullptr);
        previousResult = *result;
        ++concatenations;
      }));
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cudf_velox::CudfGroupby::GroupbyBufferedStateOps::mergeChunks::beforeAggregate",
      std::function<void(cudf_velox::CudfVectorPtr*)>([&](auto*) {
        EXPECT_TRUE(previousResult.expired())
            << "Old aggregation result must be released before allocating "
               "the replacement aggregation's working buffers";
        ++replacements;
      }));

  AssertQueryBuilder(duckDbQueryRunner_)
      .maxDrivers(1)
      .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "4")
      .config(QueryConfig::kMaxPartialAggregationMemory, 1)
      .plan(
          PlanBuilder()
              .values(vectors)
              .partialAggregation({"c0"}, {"sum(c0)", "count(*)"})
              .finalAggregation()
              .planNode())
      .assertResults("SELECT c0, sum(c0), count(*) FROM tmp GROUP BY 1");

  // Prevent a vacuous pass if batching changes and the merge path is skipped.
  EXPECT_GE(concatenations, 2);
  EXPECT_EQ(replacements, concatenations);
}

TEST_F(AggregationTest, directFinalizationMixedAggregates) {
  auto input = makeRowVector({
      makeNullableFlatVector<int64_t>({1, 1, 2, std::nullopt}),
      makeNullableFlatVector<int64_t>({10, 30, std::nullopt, 50}),
  });
  std::vector<RowVectorPtr> vectors{input, input};
  createDuckDbTable(vectors);
  const std::vector<std::string> aggregates{
      "sum(c1)",
      "min(c1)",
      "max(c1)",
      "count(c1)",
      "count(*)",
      "avg(c1)",
      "stddev_samp(c1)"};

  for (bool single : {true, false}) {
    SCOPED_TRACE(single);
    auto builder = PlanBuilder().values(vectors);
    if (single) {
      builder.singleAggregation({"c0"}, aggregates);
    } else {
      builder.partialAggregation({"c0"}, aggregates).finalAggregation();
    }
    auto plan = builder.planNode();
    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .maxDrivers(1)
        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "4")
        .config(QueryConfig::kMaxPartialAggregationMemory, 1)
        .assertResults(
            "SELECT c0, sum(c1), min(c1), max(c1), count(c1), "
            "count(*), avg(c1), stddev_samp(c1) FROM tmp GROUP BY c0");
  }
}

TEST_F(AggregationTest, finalAggregationStreamingMixedAggs) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation(
                      {"c0"},
                      {"sum(c2)", "count(0)", "min(c3)", "max(c5)", "avg(c4)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults(
              "SELECT c0, sum(c2), count(*), min(c3), max(c5), avg(c4) FROM tmp GROUP BY c0");

  const auto planStats = toPlanStats(task->taskStats());
  EXPECT_GT(planStats.at(finalAggId).outputRows, 0);
}

TEST_F(AggregationTest, finalAggregationStreamingMultiKey) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation(
                      {"c0", "c1", "c6"},
                      {"sum(c4)", "count(0)", "avg(c5)", "max(c3)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults(
              "SELECT c0, c1, c6, sum(c4), count(*), avg(c5), max(c3) FROM tmp GROUP BY c0, c1, c6");

  const auto planStats = toPlanStats(task->taskStats());
  EXPECT_GT(planStats.at(finalAggId).outputRows, 0);
}

TEST_F(AggregationTest, finalAggregationPartitionedBufferedState) {
  setGroupbyMaxPartitionRows(4);
  auto vectors = {
      makeRowVector(
          {makeFlatVector<int64_t>({0, 1}), makeFlatVector<int64_t>({1, 1})}),
      makeRowVector(
          {makeFlatVector<int64_t>({2, 3}), makeFlatVector<int64_t>({1, 1})}),
      makeRowVector(
          {makeFlatVector<int64_t>({4, 5}), makeFlatVector<int64_t>({1, 1})}),
  };
  createDuckDbTable(vectors);

  core::PlanNodeId finalAggId;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"count(1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .maxDrivers(1)
                  .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 2)
                  .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                  .plan(plan)
                  .assertResults("SELECT c0, count(1) FROM tmp GROUP BY 1");
  // Six groups with at most four in a partition.
  EXPECT_GE(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kGroupbyStatePartitionsStat),
      2);
}

TEST_F(AggregationTest, singleAggregationPartitionedBufferedState) {
  setGroupbyMaxPartitionRows(4);
  auto vectors = {
      makeRowVector(
          {makeFlatVector<int64_t>({0, 1}), makeFlatVector<int64_t>({1, 1})}),
      makeRowVector(
          {makeFlatVector<int64_t>({2, 3}), makeFlatVector<int64_t>({1, 1})}),
      makeRowVector(
          {makeFlatVector<int64_t>({4, 5}), makeFlatVector<int64_t>({1, 1})}),
  };
  createDuckDbTable(vectors);

  core::PlanNodeId aggregationId;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .singleAggregation({"c0"}, {"count(1)"})
                  .capturePlanNodeId(aggregationId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .maxDrivers(1)
                  .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 2)
                  .plan(plan)
                  .assertResults("SELECT c0, count(1) FROM tmp GROUP BY 1");
  // Six groups with at most four in a partition.
  EXPECT_GE(
      streamingGroupbyStatSum(
          task, aggregationId, cudf_velox::kGroupbyStatePartitionsStat),
      2);
}

// The cap on the rows of a concatenated batch is not a limit on the state of
// an aggregation: the state is neither split nor flushed at it.
TEST_F(AggregationTest, batchSizeCapDoesNotLimitAggregationState) {
  cudf_velox::CudfConfig::getInstance().batchSizeMaxThreshold = 4;
  auto vectors = {
      makeRowVector({makeFlatVector<int64_t>({0, 1})}),
      makeRowVector({makeFlatVector<int64_t>({2, 3})}),
      makeRowVector({makeFlatVector<int64_t>({4, 5})}),
  };
  createDuckDbTable(vectors);

  struct {
    std::vector<std::string> aggregates;
    std::string duckDbSql;
  } testSettings[] = {
      {{}, "SELECT distinct c0 FROM tmp"},
      {{"count(1)"}, "SELECT c0, count(1) FROM tmp GROUP BY 1"},
  };
  for (const auto& setting : testSettings) {
    SCOPED_TRACE(setting.duckDbSql);
    core::PlanNodeId partialAggId;
    core::PlanNodeId finalAggId;
    auto plan = PlanBuilder()
                    .values(vectors)
                    .partialAggregation({"c0"}, setting.aggregates)
                    .capturePlanNodeId(partialAggId)
                    .finalAggregation()
                    .capturePlanNodeId(finalAggId)
                    .planNode();
    auto task = AssertQueryBuilder(duckDbQueryRunner_)
                    .maxDrivers(1)
                    .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 2)
                    .plan(plan)
                    .assertResults(setting.duckDbSql);

    // The six keys stay in one partition.
    EXPECT_EQ(
        streamingGroupbyStatSum(
            task, finalAggId, cudf_velox::kGroupbyStatePartitionsStat),
        1);
    // The partial step sends its six keys downstream once, at the end of its
    // input.
    const auto stats =
        PlanNodeStats::extract(task->taskStats(), partialAggId).customStats;
    const auto& flushRowCount = stats.at("flushRowCount");
    EXPECT_EQ(flushRowCount.count, 1);
    EXPECT_EQ(flushRowCount.sum, 6);
  }
}

TEST_F(AggregationTest, finalAggregationRecursivePartitioning) {
  setGroupbyMaxPartitionRows(3);
  std::vector<RowVectorPtr> vectors;
  for (int64_t key = 0; key < 6; ++key) {
    vectors.push_back(makeRowVector(
        {makeFlatVector<int64_t>({key}), makeFlatVector<int64_t>({1})}));
  }
  createDuckDbTable(vectors);

  core::PlanNodeId finalAggId;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"count(1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .maxDrivers(1)
                  .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 1)
                  .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                  .plan(plan)
                  .assertResults("SELECT c0, count(1) FROM tmp GROUP BY 1");
  // Six groups with at most three in a partition.
  EXPECT_GE(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kGroupbyStatePartitionsStat),
      2);
}

// Many more groups than fit in one leaf of the buffered state, so the leaves
// are split several times and later batches are routed to the split leaves.
// The states of every kind of aggregate, and fixed-width and variable-width
// keys, are read from slices of the routed batches.
TEST_F(AggregationTest, partitionedBufferedStateDeepSplits) {
  struct {
    int32_t maxRowsPerLeaf;
    int32_t numBatches;
    int32_t batchSize;
    int32_t numKeys;
  } settings[] = {{16, 20, 50, 400}, {4, 40, 4, 100}};

  struct {
    std::string key;
    // The step that receives the null keys drops them.
    bool ignoreNullKeys;
  } cases[] = {{"c0", false}, {"c3", false}, {"c0", true}};

  for (const auto& setting : settings) {
    setGroupbyMaxPartitionRows(setting.maxRowsPerLeaf);
    std::vector<RowVectorPtr> vectors;
    for (int32_t batch = 0; batch < setting.numBatches; ++batch) {
      auto keyAt = [&](auto row) {
        return (batch * 31 + row * 7) % setting.numKeys;
      };
      vectors.push_back(makeRowVector({
          // Some batches have null keys only. They come after the first
          // splits, so each is routed as a whole to one leaf.
          makeFlatVector<int64_t>(
              setting.batchSize,
              keyAt,
              [&](auto row) {
                return batch % 10 == 9 || (batch + row) % 13 == 0;
              }),
          makeFlatVector<int64_t>(
              setting.batchSize, [&](auto row) { return batch + row; }),
          makeFlatVector<double>(
              setting.batchSize, [&](auto row) { return (batch + row) * 0.5; }),
          makeFlatVector<std::string>(
              setting.batchSize,
              [&](auto row) {
                return fmt::format("a key longer than 12 bytes {}", keyAt(row));
              }),
      }));
    }
    createDuckDbTable(vectors);

    const std::vector<std::string> aggregates{
        "count(1)",
        "sum(c1)",
        "avg(c2)",
        "min(c1)",
        "max(c2)",
        "stddev_samp(c2)"};

    for (const auto& testCase : cases) {
      const std::string sql = fmt::format(
          "SELECT {0}, count(1), sum(c1), avg(c2), min(c1), max(c2), "
          "stddev_samp(c2) FROM tmp {1} GROUP BY 1",
          testCase.key,
          testCase.ignoreNullKeys ? "WHERE c0 IS NOT NULL" : "");

      for (bool single : {false, true}) {
        SCOPED_TRACE(
            fmt::format(
                "maxRowsPerLeaf {} batchSize {} key {} ignoreNullKeys {} "
                "single {}",
                setting.maxRowsPerLeaf,
                setting.batchSize,
                testCase.key,
                testCase.ignoreNullKeys,
                single));
        core::PlanNodeId aggregationId;
        auto builder = PlanBuilder().values(vectors);
        if (single) {
          builder.aggregation(
              {testCase.key},
              aggregates,
              {},
              core::AggregationNode::Step::kSingle,
              testCase.ignoreNullKeys);
        } else {
          builder.partialAggregation({testCase.key}, aggregates)
              .finalAggregation();
        }
        auto plan = builder.capturePlanNodeId(aggregationId).planNode();
        if (!single && testCase.ignoreNullKeys) {
          plan = ignoreNullKeysInFinal(plan);
        }

        auto task = AssertQueryBuilder(duckDbQueryRunner_)
                        .maxDrivers(1)
                        .config(
                            cudf_velox::CudfFromVelox::kGpuBatchSizeRows,
                            setting.batchSize)
                        .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                        .plan(plan)
                        .assertResults(sql);
        // No partition holds more groups than the limit. Not every key
        // occurs, so the bound is half of what all of them would need.
        EXPECT_GE(
            streamingGroupbyStatSum(
                task, aggregationId, cudf_velox::kGroupbyStatePartitionsStat),
            setting.numKeys / setting.maxRowsPerLeaf / 2);
      }
    }
  }
}

// The buffered state is split by its size in bytes while it is far below any
// row limit.
TEST_F(AggregationTest, partitionedBufferedStateByteLimit) {
  constexpr int32_t kBatchRows = 50;
  std::vector<RowVectorPtr> vectors;
  for (int32_t batch = 0; batch < 20; ++batch) {
    vectors.push_back(makeRowVector({
        makeFlatVector<int64_t>(
            kBatchRows, [&](auto row) { return (batch * 31 + row * 7) % 400; }),
        makeFlatVector<int64_t>(
            kBatchRows, [&](auto row) { return batch + row; }),
        makeFlatVector<double>(
            kBatchRows, [&](auto row) { return (batch + row) * 0.5; }),
    }));
  }
  createDuckDbTable(vectors);

  const std::vector<std::string> aggregates{
      "count(1)", "sum(c1)", "avg(c2)", "min(c1)", "max(c2)"};
  const std::string sql =
      "SELECT c0, count(1), sum(c1), avg(c2), min(c1), max(c2) "
      "FROM tmp GROUP BY 1";

  // Returns the number of partitions that the state of the last aggregation
  // of the plan had.
  auto runAndCountPartitions = [&](bool single) {
    core::PlanNodeId aggregationId;
    auto builder = PlanBuilder().values(vectors);
    if (single) {
      builder.singleAggregation({"c0"}, aggregates);
    } else {
      builder.partialAggregation({"c0"}, aggregates).finalAggregation();
    }
    auto task =
        AssertQueryBuilder(duckDbQueryRunner_)
            .maxDrivers(1)
            .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
            .config(QueryConfig::kMaxPartialAggregationMemory, 1)
            .plan(builder.capturePlanNodeId(aggregationId).planNode())
            .assertResults(sql);
    return streamingGroupbyStatSum(
        task, aggregationId, cudf_velox::kGroupbyStatePartitionsStat);
  };

  for (bool single : {false, true}) {
    SCOPED_TRACE(single);
    cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionBytes =
        std::nullopt;
    EXPECT_EQ(runAndCountPartitions(single), 1);

    // 400 groups of about 60 bytes each.
    cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionBytes = 4096;
    EXPECT_GE(runAndCountPartitions(single), 6);
  }
}

// A partition that gets one group of a batch must not keep the table that the
// batch was routed in allocated.
TEST_F(AggregationTest, partitionedBufferedStateReleasesSkewedBatch) {
  constexpr int32_t kBatchRows = 1'200;
  setGroupbyMaxPartitionRows(1'000);
  // The plan node id of the aggregation, which sets the seed of its hash.
  const core::PlanNodeId expectedAggregationId{"1"};
  const auto firstQuarter = keysInBuckets(expectedAggregationId, 0, 256, 600);
  const auto secondQuarter =
      keysInBuckets(expectedAggregationId, 256, 512, 600);
  const auto upperHalf = keysInBuckets(expectedAggregationId, 512, 1'024, 1);

  auto vectors = {
      // Splits the state into the buckets [0, 256) and [256, 512) with 600
      // groups each, and [512, 1024) with none.
      makeRowVector({
          makeFlatVector<int64_t>(
              kBatchRows,
              [&](auto row) {
                return row < 600 ? firstQuarter[row] : secondQuarter[row - 600];
              }),
          makeFlatVector<int64_t>(kBatchRows, [](auto /*row*/) { return 1; }),
      }),
      // 200 groups merge into the first partition, and one group starts the
      // last partition.
      makeRowVector({
          makeFlatVector<int64_t>(
              kBatchRows,
              [&](auto row) {
                return row == 0 ? upperHalf[0] : firstQuarter[row % 200];
              }),
          makeFlatVector<int64_t>(kBatchRows, [](auto /*row*/) { return 1; }),
      }),
  };
  createDuckDbTable(vectors);

  core::PlanNodeId aggregationId;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .singleAggregation({"c0"}, {"sum(c1)"})
                  .capturePlanNodeId(aggregationId)
                  .planNode();
  ASSERT_EQ(aggregationId, expectedAggregationId);

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .maxDrivers(1)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .plan(plan)
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY 1");
  EXPECT_EQ(
      streamingGroupbyStatSum(
          task, aggregationId, cudf_velox::kGroupbyStatePartitionsStat),
      3);
  // The group of the last partition is copied out of the table of the second
  // batch. The table of the split is half in use and stays shared.
  EXPECT_EQ(
      streamingGroupbyStatSum(
          task, aggregationId, cudf_velox::kGroupbyStateCopiedOutRowsStat),
      1);
}

// Many more distinct keys than fit in one leaf of the buffered state, so the
// leaves are split several times and later batches are routed to the split
// leaves.
TEST_F(AggregationTest, partitionedDistinctDeepSplits) {
  struct {
    int32_t maxRowsPerLeaf;
    int32_t numBatches;
    int32_t batchSize;
    int32_t numKeys;
  } settings[] = {{16, 20, 50, 400}, {4, 40, 4, 100}};

  for (const auto& setting : settings) {
    SCOPED_TRACE(
        fmt::format(
            "maxRowsPerLeaf {} batchSize {}",
            setting.maxRowsPerLeaf,
            setting.batchSize));
    setGroupbyMaxPartitionRows(setting.maxRowsPerLeaf);
    std::vector<RowVectorPtr> vectors;
    for (int32_t batch = 0; batch < setting.numBatches; ++batch) {
      vectors.push_back(makeRowVector({
          makeFlatVector<int64_t>(
              setting.batchSize,
              [&](auto row) {
                return (batch * 31 + row * 7) % setting.numKeys;
              },
              [&](auto row) { return (batch + row) % 23 == 0; }),
          makeFlatVector<int32_t>(
              setting.batchSize, [&](auto row) { return (batch + row) % 3; }),
      }));
    }
    createDuckDbTable(vectors);

    const std::string sql = "SELECT DISTINCT c0, c1 FROM tmp";

    for (bool single : {false, true}) {
      SCOPED_TRACE(single);
      core::PlanNodeId aggregationId;
      auto builder = PlanBuilder().values(vectors);
      if (single) {
        builder.singleAggregation({"c0", "c1"}, {});
      } else {
        builder.partialAggregation({"c0", "c1"}, {}).finalAggregation();
      }
      auto task = AssertQueryBuilder(duckDbQueryRunner_)
                      .maxDrivers(1)
                      .config(
                          cudf_velox::CudfFromVelox::kGpuBatchSizeRows,
                          setting.batchSize)
                      .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                      .plan(builder.capturePlanNodeId(aggregationId).planNode())
                      .assertResults(sql);
      // There are at least as many distinct rows as values of c0, and no
      // partition holds more of them than the limit.
      EXPECT_GE(
          streamingGroupbyStatSum(
              task, aggregationId, cudf_velox::kGroupbyStatePartitionsStat),
          (setting.numKeys - 1) / setting.maxRowsPerLeaf);
    }
  }
}

// cuDF hashes a nested key differently when its batch has nulls, so a split
// state could hold a key in two partitions. A state with nested keys works
// while it fits in one partition and fails when it has to split.
TEST_F(AggregationTest, partitionedNestedKeysNotSupported) {
  constexpr int32_t kNumKeys = 100;
  constexpr int32_t kNumRepeatedKeys = 20;

  // Makes 'numKeys' different keys, followed by a null key if 'withNull'.
  using MakeKeys = std::function<VectorPtr(int32_t numKeys, bool withNull)>;
  const std::vector<std::pair<std::string, MakeKeys>> keyKinds = {
      {"array",
       [&](auto numKeys, auto withNull) -> VectorPtr {
         std::vector<std::string> arrays;
         arrays.reserve(numKeys + 1);
         for (int32_t key = 0; key < numKeys; ++key) {
           arrays.push_back(fmt::format("[{}, {}]", key, key + 1));
         }
         if (withNull) {
           arrays.push_back("null");
         }
         return makeArrayVectorFromJson<int64_t>(arrays);
       }},
      {"row",
       [&](auto numKeys, auto withNull) -> VectorPtr {
         return makeRowVector(
             {makeFlatVector<int64_t>(
                 numKeys + withNull, [](auto row) { return row; })},
             [=](auto row) { return row == numKeys; });
       }},
  };

  for (const auto& [name, makeKeys] : keyKinds) {
    SCOPED_TRACE(name);
    // The first batch has no null. The second repeats some of its keys and
    // adds a null.
    const std::vector<RowVectorPtr> vectors = {
        makeRowVector({makeKeys(kNumKeys, false)}),
        makeRowVector({makeKeys(kNumRepeatedKeys, true)}),
    };
    const auto distinctKeys = makeKeys(kNumKeys, true);
    const auto counts = makeFlatVector<int64_t>(
        kNumKeys + 1, [&](auto row) { return row < kNumRepeatedKeys ? 2 : 1; });

    for (bool single : {true, false}) {
      for (bool distinct : {true, false}) {
        SCOPED_TRACE(fmt::format("single {} distinct {}", single, distinct));
        const auto aggregates = distinct ? std::vector<std::string>{}
                                         : std::vector<std::string>{"count(1)"};
        auto builder = PlanBuilder().values(vectors);
        if (single) {
          builder.singleAggregation({"c0"}, aggregates);
        } else {
          builder.partialAggregation({"c0"}, aggregates).finalAggregation();
        }
        const auto plan = builder.planNode();
        auto configure = [&](AssertQueryBuilder& query) -> AssertQueryBuilder& {
          return query
              .maxDrivers(1)
              // Keeps each vector a GPU batch of its own.
              .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kNumKeys)
              .config(QueryConfig::kMaxPartialAggregationMemory, 1);
        };

        {
          setGroupbyMaxPartitionRows(std::nullopt);
          AssertQueryBuilder query(plan);
          configure(query).assertResults(
              distinct ? makeRowVector({distinctKeys})
                       : makeRowVector({distinctKeys, counts}));
        }

        {
          setGroupbyMaxPartitionRows(16);
          AssertQueryBuilder query(plan);
          VELOX_ASSERT_THROW(
              configure(query).copyResults(pool()),
              "Aggregation state with ARRAY or ROW keys cannot be split into "
              "hash partitions");
        }
      }
    }
  }
}

// The keys of a distinct are split by their size in bytes while they are far
// below any row limit.
TEST_F(AggregationTest, partitionedDistinctByteLimit) {
  constexpr int32_t kBatchRows = 50;
  std::vector<RowVectorPtr> vectors;
  for (int32_t batch = 0; batch < 20; ++batch) {
    vectors.push_back(makeRowVector({
        makeFlatVector<int64_t>(
            kBatchRows, [&](auto row) { return (batch * 31 + row * 7) % 400; }),
    }));
  }
  createDuckDbTable(vectors);

  const std::string sql = "SELECT DISTINCT c0 FROM tmp";

  // Returns the number of partitions that the keys of the last distinct of
  // the plan had.
  auto runAndCountPartitions = [&](bool single) {
    core::PlanNodeId aggregationId;
    auto builder = PlanBuilder().values(vectors);
    if (single) {
      builder.singleAggregation({"c0"}, {});
    } else {
      builder.partialAggregation({"c0"}, {}).finalAggregation();
    }
    auto task =
        AssertQueryBuilder(duckDbQueryRunner_)
            .maxDrivers(1)
            .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
            .config(QueryConfig::kMaxPartialAggregationMemory, 1)
            .plan(builder.capturePlanNodeId(aggregationId).planNode())
            .assertResults(sql);
    return streamingGroupbyStatSum(
        task, aggregationId, cudf_velox::kGroupbyStatePartitionsStat);
  };

  for (bool single : {false, true}) {
    SCOPED_TRACE(single);
    cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionBytes =
        std::nullopt;
    EXPECT_EQ(runAndCountPartitions(single), 1);

    // 400 keys of 8 bytes each.
    cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionBytes = 512;
    EXPECT_GE(runAndCountPartitions(single), 4);
  }
}

// A partition that gets one key of each batch must not keep the tables that
// the batches were routed in allocated after the other partitions have merged
// their keys.
TEST_F(AggregationTest, partitionedDistinctReleasesSkewedBatches) {
  constexpr int32_t kBatchRows = 150;
  setGroupbyMaxPartitionRows(1'000);
  // The plan node id of the aggregation, which sets the seed of its hash.
  const core::PlanNodeId expectedAggregationId{"1"};
  const auto firstQuarter = keysInBuckets(expectedAggregationId, 0, 256, 300);
  const auto secondQuarter =
      keysInBuckets(expectedAggregationId, 256, 512, 750);
  const auto upperHalf = keysInBuckets(expectedAggregationId, 512, 1'024, 5);

  std::vector<RowVectorPtr> vectors;
  // 300 keys of the buckets [0, 256) and then 750 keys of [256, 512). The
  // state splits into these two partitions, and [512, 1024) with no keys,
  // when the last of these batches arrives.
  for (int32_t batch = 0; batch < 7; ++batch) {
    vectors.push_back(makeRowVector({
        makeFlatVector<int64_t>(
            kBatchRows,
            [&](auto row) {
              const auto index = batch * kBatchRows + row;
              return index < 300 ? firstQuarter[index]
                                 : secondQuarter[index - 300];
            }),
    }));
  }
  // Each batch has one new key for the last partition and 149 keys that the
  // first partition has. The first partition merges its keys when the fifth
  // of these batches arrives, which leaves the tables of the first four with
  // one row in use each.
  for (int32_t batch = 0; batch < 5; ++batch) {
    vectors.push_back(makeRowVector({
        makeFlatVector<int64_t>(
            kBatchRows,
            [&](auto row) {
              return row == 0 ? upperHalf[batch] : firstQuarter[row];
            }),
    }));
  }
  createDuckDbTable(vectors);

  core::PlanNodeId aggregationId;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .singleAggregation({"c0"}, {})
                  .capturePlanNodeId(aggregationId)
                  .planNode();
  ASSERT_EQ(aggregationId, expectedAggregationId);

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .maxDrivers(1)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .plan(plan)
          .assertResults("SELECT DISTINCT c0 FROM tmp");
  EXPECT_EQ(
      streamingGroupbyStatSum(
          task, aggregationId, cudf_velox::kGroupbyStatePartitionsStat),
      3);
  // The four keys of the last partition are copied out of the tables of
  // their batches.
  EXPECT_EQ(
      streamingGroupbyStatSum(
          task, aggregationId, cudf_velox::kGroupbyStateCopiedOutRowsStat),
      4);
}

TEST_F(AggregationTest, companionAggregatesStayOnNonStreamingPathWithRowCap) {
  setGroupbyMaxPartitionRows(1);

  std::vector<int64_t> keys0{1, 1, 1, 2, 1, 1, 2, 2};
  std::vector<int64_t> keys1{1, 2, 1, 2, 1, 2, 1, 2};
  std::vector<int64_t> values{1, 2, 3, 4, 5, 6, 7, 8};
  auto rowVector = makeRowVector(
      {makeFlatVector<int64_t>(keys0),
       makeFlatVector<int64_t>(keys1),
       makeFlatVector<int64_t>(values)});

  createDuckDbTable({rowVector});

  auto plan =
      PlanBuilder()
          .values({rowVector})
          .singleAggregation({"c2", "c0"}, {"count_partial(c1)"})
          .localPartition({"c2", "c0"})
          .singleAggregation({"c0"}, {"count_merge(a0)", "count_partial(c2)"})
          .localPartition({"c0"})
          .singleAggregation({"c0"}, {"count_merge(a0)", "count_merge(a1)"})
          .planNode();

  AssertQueryBuilder(duckDbQueryRunner_)
      .plan(plan)
      .assertResults(
          "SELECT c0, count(c1), count(distinct c2) FROM tmp GROUP BY c0");
}

TEST_F(
    StreamingGroupbyAggregationTest,
    partialFinalUsesStreamingGroupbyForSupportedAggregates) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  core::PlanNodeId partialAggId;
  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation(
                      {"c0", "c6"},
                      {"sum(c2)", "count(c1)", "min(c3)", "max(c5)", "avg(c4)"})
                  .capturePlanNodeId(partialAggId)
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults(
              "SELECT c0, c6, sum(c2), count(c1), min(c3), max(c5), "
              "avg(c4) FROM tmp GROUP BY c0, c6");

  EXPECT_FALSE(hasStreamingGroupbyStat(
      task, partialAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
}

TEST_F(
    StreamingGroupbyAggregationTest,
    defaultCapacityMultiplierCoversTwoHighCardinalityBatches) {
  constexpr int32_t kBatchRows = 8;
  auto vectors = makeHighCardinalityBatches(kBatchRows, 2);
  createDuckDbTable(vectors);

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"sum(c1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_EQ(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbyRebuildsStat),
      0);
}

TEST_F(
    StreamingGroupbyAggregationTest,
    growsBeforeInsertingAnotherHighCardinalityBatch) {
  constexpr int32_t kBatchRows = 8;
  constexpr int32_t kNumBatches = 8;
  auto vectors = makeHighCardinalityBatches(kBatchRows, kNumBatches);
  createDuckDbTable(vectors);

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"sum(c1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_GT(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbyRebuildsStat),
      0);
}

TEST_F(
    StreamingGroupbyAggregationTest,
    configuredCapacityMultiplierAvoidsRebuilds) {
  constexpr int32_t kBatchRows = 8;
  constexpr int32_t kNumBatches = 8;
  auto vectors = makeHighCardinalityBatches(kBatchRows, kNumBatches);
  createDuckDbTable(vectors);
  cudf_velox::CudfConfig::getInstance().streamingGroupbyCapacityMultiplier =
      kNumBatches;

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"sum(c1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_EQ(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbyRebuildsStat),
      0);
}

TEST_F(
    StreamingGroupbyAggregationTest,
    configuredCapacityMultiplierControlsGrowth) {
  constexpr int32_t kBatchRows = 8;
  constexpr int32_t kNumBatches = 5;
  auto vectors = makeHighCardinalityBatches(kBatchRows, kNumBatches);
  createDuckDbTable(vectors);
  cudf_velox::CudfConfig::getInstance().streamingGroupbyCapacityMultiplier =
      3.0;

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"sum(c1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_EQ(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbyRebuildsStat),
      1);
}

TEST_F(StreamingGroupbyAggregationTest, splitsTableAtKeyLimit) {
  constexpr int32_t kBatchRows = 8;
  constexpr int32_t kNumBatches = 16;
  auto vectors = makeHighCardinalityBatches(kBatchRows, kNumBatches);
  createDuckDbTable(vectors);
  // 128 keys need at least eight tables.
  cudf_velox::CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys = 16;

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"sum(c1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_GE(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbySplitsStat),
      3);
}

// A first batch with more keys than a table may hold is divided among the
// tables before any of them is made, instead of filling one table of the size
// of the batch that is then split.
TEST_F(StreamingGroupbyAggregationTest, oversizedFirstBatchIsDividedFirst) {
  constexpr int32_t kBatchRows = 128;
  auto vectors = makeHighCardinalityBatches(kBatchRows, 1);
  createDuckDbTable(vectors);

  struct {
    std::string name;
    std::optional<int32_t> maxPartitionKeys;
    std::optional<uint64_t> maxPartitionBytes;
  } settings[] = {
      {"key limit", 16, std::nullopt},
      // As in splitsTableAtByteLimit, 128 keys do not fit in one table.
      {"byte limit", std::nullopt, 2048},
  };

  for (const auto& setting : settings) {
    SCOPED_TRACE(setting.name);
    auto& config = cudf_velox::CudfConfig::getInstance();
    config.streamingGroupbyMaxPartitionKeys = setting.maxPartitionKeys;
    config.groupbyMaxPartitionBytes = setting.maxPartitionBytes;

    core::PlanNodeId finalAggId;
    auto task =
        AssertQueryBuilder(duckDbQueryRunner_)
            .maxDrivers(1)
            .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
            .config(QueryConfig::kMaxPartialAggregationMemory, 1)
            .plan(
                PlanBuilder()
                    .values(vectors)
                    .partialAggregation({"c0"}, {"sum(c1)"})
                    .finalAggregation()
                    .capturePlanNodeId(finalAggId)
                    .planNode())
            .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

    EXPECT_TRUE(hasStreamingGroupbyStat(
        task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
    EXPECT_GT(
        streamingGroupbyStatSum(
            task, finalAggId, cudf_velox::kGroupbyStatePartitionsStat),
        1);
    // No table was filled and then split, and none had to grow.
    EXPECT_FALSE(hasStreamingGroupbyStat(
        task, finalAggId, cudf_velox::kStreamingGroupbySplitsStat));
    EXPECT_FALSE(hasStreamingGroupbyStat(
        task, finalAggId, cudf_velox::kStreamingGroupbyRebuildsStat));
  }
}

// A first batch with more rows than a table may hold keys, all of one key, is
// aggregated into one table after one division that separates nothing.
TEST_F(StreamingGroupbyAggregationTest, oversizedFirstBatchOfOneKey) {
  constexpr int32_t kBatchRows = 128;
  constexpr int32_t kMaxPartitionKeys = 4;
  // Partial sums of one key. A partial step would send one row for the key,
  // so the final step reads these from the values directly.
  auto data = makeRowVector({
      makeFlatVector<int64_t>(kBatchRows, [](auto /*row*/) { return 7; }),
      makeFlatVector<int64_t>(kBatchRows, [](auto row) { return row; }),
  });
  createDuckDbTable({data});
  cudf_velox::CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys =
      kMaxPartitionKeys;

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .maxDrivers(1)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .plan(
              PlanBuilder()
                  .values({data})
                  .finalAggregation({"c0"}, {"sum(c1)"}, {{BIGINT()}})
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_FALSE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbySplitsStat));
  // The state keeps its one table, so later batches need no routing.
  EXPECT_EQ(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kGroupbyStatePartitionsStat),
      1);
}

// A table that cannot be split, and needs room for more rows than the key
// limit, keeps growing geometrically, so it is not rebuilt for every batch.
TEST_F(StreamingGroupbyAggregationTest, unsplittableTableGrowsGeometrically) {
  constexpr int32_t kMaxPartitionKeys = 4;
  // Partial sums of one key, in batches that each need a little more room
  // than the one before.
  std::vector<RowVectorPtr> vectors;
  for (auto rows : {8, 16, 17, 18, 19, 20}) {
    vectors.push_back(makeRowVector({
        makeFlatVector<int64_t>(rows, [](auto /*row*/) { return 7; }),
        makeFlatVector<int64_t>(rows, [](auto row) { return row; }),
    }));
  }
  createDuckDbTable(vectors);
  cudf_velox::CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys =
      kMaxPartitionKeys;

  core::PlanNodeId finalAggId;
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .maxDrivers(1)
                  .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 8)
                  .plan(
                      PlanBuilder()
                          .values(vectors)
                          .finalAggregation({"c0"}, {"sum(c1)"}, {{BIGINT()}})
                          .capturePlanNodeId(finalAggId)
                          .planNode())
                  .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  // Growing by exactly what each batch needs would rebuild for all five
  // batches after the first.
  EXPECT_LE(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbyRebuildsStat),
      2);
}

TEST_F(StreamingGroupbyAggregationTest, noSplitBelowKeyLimit) {
  constexpr int32_t kBatchRows = 8;
  constexpr int32_t kNumBatches = 16;
  auto vectors = makeHighCardinalityBatches(kBatchRows, kNumBatches);
  createDuckDbTable(vectors);
  cudf_velox::CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys = 128;

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"sum(c1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_FALSE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbySplitsStat));
}

TEST_F(StreamingGroupbyAggregationTest, splitsTableAtByteLimit) {
  constexpr int32_t kBatchRows = 8;
  constexpr int32_t kNumBatches = 16;
  auto vectors = makeHighCardinalityBatches(kBatchRows, kNumBatches);
  createDuckDbTable(vectors);
  // A table of one BIGINT key and one sum takes about 24 bytes per key of
  // capacity and 8 per key, so 128 keys do not fit in one table.
  cudf_velox::CudfConfig::getInstance().groupbyMaxPartitionBytes = 2048;

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .maxDrivers(1)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"sum(c1)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_GT(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbySplitsStat),
      0);
  EXPECT_GT(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kGroupbyStatePartitionsStat),
      1);
}

// Keys come back in later batches, after the table that holds them has been
// split, with every aggregate that the streaming path supports.
TEST_F(StreamingGroupbyAggregationTest, splitTablesMergeRepeatedKeys) {
  constexpr int32_t kBatchRows = 32;
  std::vector<RowVectorPtr> vectors;
  for (int32_t batch = 0; batch < 20; ++batch) {
    vectors.push_back(makeRowVector({
        makeFlatVector<int64_t>(
            kBatchRows, [&](auto row) { return (batch * 13 + row * 7) % 200; }),
        makeFlatVector<int64_t>(
            kBatchRows, [&](auto row) { return batch + row; }, nullEvery(11)),
        makeFlatVector<double>(
            kBatchRows, [&](auto row) { return (batch + row) * 0.5; }),
    }));
  }
  createDuckDbTable(vectors);
  cudf_velox::CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys = 16;

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation(
                      {"c0"},
                      {"sum(c1)", "count(c1)", "min(c1)", "max(c2)", "avg(c2)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults(
              "SELECT c0, sum(c1), count(c1), min(c1), max(c2), avg(c2) "
              "FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_GE(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbySplitsStat),
      3);
}

// With null keys ignored, a table can hold no groups at all.
TEST_F(StreamingGroupbyAggregationTest, ignoreNullKeysWithSplitTables) {
  constexpr int32_t kBatchRows = 8;
  std::vector<RowVectorPtr> vectors;
  for (int32_t batch = 0; batch < 12; ++batch) {
    vectors.push_back(makeRowVector({
        makeFlatVector<int32_t>(
            kBatchRows,
            [&](auto row) { return (batch * 5 + row) % 40; },
            // The first batches have null keys only.
            [&](auto row) { return batch < 2 || row % 3 == 0; }),
        makeFlatVector<int32_t>(
            kBatchRows, [&](auto row) { return batch - row; }),
    }));
  }
  createDuckDbTable(vectors);
  cudf_velox::CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys = 4;

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)"},
                      {},
                      core::AggregationNode::Step::kPartial,
                      true)
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults(
              "SELECT c0, sum(c1) FROM tmp WHERE c0 IS NOT NULL GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
  EXPECT_GE(
      streamingGroupbyStatSum(
          task, finalAggId, cudf_velox::kStreamingGroupbySplitsStat),
      3);
}

// The partial step keeps null keys and the final step ignores them, so the
// tables of the final step receive rows with null keys.
TEST_F(StreamingGroupbyAggregationTest, finalStepIgnoresNullKeys) {
  constexpr int32_t kBatchRows = 8;
  constexpr int32_t kNumBatches = 16;
  cudf_velox::CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys = 4;

  struct {
    std::string name;
    // Whether the first key of 'row' in 'batch' is null.
    std::function<bool(int32_t batch, int32_t row)> isNullKey;
    // The second key of the rows whose first key is null.
    std::function<int32_t(int32_t batch, int32_t row)> secondKeyOfNull;
    bool splits;
  } cases[] = {
      // The only table never holds a group.
      {"every key is null",
       [](auto, auto) { return true; },
       [](auto, auto) { return 0; },
       false},
      // The first table starts without groups, and batches of null keys only
      // arrive again after the tables have split.
      {"batches of null keys before and after the splits",
       [](auto batch, auto row) {
         return batch < 2 || batch % 4 == 3 || row % 3 == 0;
       },
       [](auto, auto) { return 0; },
       true},
      // The second key differs from one ignored row to the next, so these
      // rows hash to all parts of the bucket range. Some reach a part that
      // holds no group, and the table made for them stays without groups
      // while tables after it hold groups that must still be returned.
      {"ignored rows in every part of the bucket range",
       [](auto, auto row) { return row % 2 == 0; },
       [](auto batch, auto row) { return 1 + batch * kBatchRows + row; },
       true},
  };

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    std::vector<RowVectorPtr> vectors;
    for (int32_t batch = 0; batch < kNumBatches; ++batch) {
      vectors.push_back(makeRowVector({
          makeFlatVector<int32_t>(
              kBatchRows,
              [&](auto row) { return (batch * 5 + row) % 40; },
              [&](auto row) { return testCase.isNullKey(batch, row); }),
          makeFlatVector<int32_t>(
              kBatchRows,
              [&](auto row) {
                return testCase.isNullKey(batch, row)
                    ? testCase.secondKeyOfNull(batch, row)
                    : 0;
              }),
          makeFlatVector<int32_t>(
              kBatchRows, [&](auto row) { return batch - row; }),
      }));
    }
    createDuckDbTable(vectors);

    core::PlanNodeId finalAggId;
    auto plan = ignoreNullKeysInFinal(
        PlanBuilder()
            .values(vectors)
            .partialAggregation({"c0", "c1"}, {"sum(c2)", "count(c2)"})
            .finalAggregation()
            .capturePlanNodeId(finalAggId)
            .planNode());
    auto task =
        AssertQueryBuilder(duckDbQueryRunner_)
            .maxDrivers(1)
            .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, kBatchRows)
            .config(QueryConfig::kMaxPartialAggregationMemory, 1)
            .plan(plan)
            .assertResults(
                "SELECT c0, c1, sum(c2), count(c2) FROM tmp "
                "WHERE c0 IS NOT NULL GROUP BY c0, c1");

    EXPECT_TRUE(hasStreamingGroupbyStat(
        task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
    // A table without groups records no split.
    EXPECT_EQ(
        streamingGroupbyStatSum(
            task, finalAggId, cudf_velox::kStreamingGroupbySplitsStat) > 0,
        testCase.splits);
  }
}

TEST_F(
    StreamingGroupbyAggregationTest,
    unsupportedVariableWidthMinUsesExistingGroupby) {
  auto vectors = makeVectors(rowType_, 10, 20);
  createDuckDbTable(vectors);

  core::PlanNodeId finalAggId;
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                  .plan(
                      PlanBuilder()
                          .values(vectors)
                          .partialAggregation({"c0"}, {"min(c6)"})
                          .finalAggregation()
                          .capturePlanNodeId(finalAggId)
                          .planNode())
                  .assertResults("SELECT c0, min(c6) FROM tmp GROUP BY c0");

  EXPECT_FALSE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
}

TEST_F(
    StreamingGroupbyAggregationTest,
    mixedSupportedAndUnsupportedAggregatesUseExistingGroupby) {
  auto vectors = makeVectors(rowType_, 10, 20);
  createDuckDbTable(vectors);

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values(vectors)
                  .partialAggregation({"c0"}, {"sum(c2)", "min(c6)"})
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults("SELECT c0, sum(c2), min(c6) FROM tmp GROUP BY c0");

  EXPECT_FALSE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
}

TEST_F(
    StreamingGroupbyAggregationTest,
    separateOutputMemoryResourceUsesExistingGroupby) {
  auto vectors = makeVectors(rowType_, 10, 20);
  createDuckDbTable(vectors);
  auto& config = cudf_velox::CudfConfig::getInstance();
  config.outputMemoryResource =
      config.memoryResource == "cuda" ? "async" : "cuda";

  core::PlanNodeId finalAggId;
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                  .plan(
                      PlanBuilder()
                          .values(vectors)
                          .partialAggregation({"c0"}, {"sum(c2)"})
                          .finalAggregation()
                          .capturePlanNodeId(finalAggId)
                          .planNode())
                  .assertResults("SELECT c0, sum(c2) FROM tmp GROUP BY c0");

  EXPECT_FALSE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
}

TEST_F(StreamingGroupbyAggregationTest, ignoreNullKeys) {
  auto data = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {std::nullopt, 1, std::nullopt, 2, std::nullopt, 1, 2}),
      makeFlatVector<int32_t>({-1, 1, -2, 2, -3, 3, 4}),
  });
  createDuckDbTable({data});

  core::PlanNodeId finalAggId;
  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 2)
          .config(QueryConfig::kMaxPartialAggregationMemory, 1)
          .plan(
              PlanBuilder()
                  .values({data})
                  .aggregation(
                      {"c0"},
                      {"sum(c1)"},
                      {},
                      core::AggregationNode::Step::kPartial,
                      true)
                  .finalAggregation()
                  .capturePlanNodeId(finalAggId)
                  .planNode())
          .assertResults(
              "SELECT c0, sum(c1) FROM tmp WHERE c0 IS NOT NULL GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
}

TEST_F(StreamingGroupbyAggregationTest, partialFinalAveragePreservesNaN) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 1, 1, 2, 2, 3, 3, 3}),
      makeNullableFlatVector<double>(
          {std::nan(""),
           1.0,
           3.0,
           5.0,
           std::nullopt,
           std::nullopt,
           std::nan(""),
           std::nullopt,
           7.0}),
  });
  createDuckDbTable({data});

  core::PlanNodeId finalAggId;
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 2)
                  .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                  .plan(
                      PlanBuilder()
                          .values({data})
                          .partialAggregation({"c0"}, {"avg(c1)"})
                          .finalAggregation()
                          .capturePlanNodeId(finalAggId)
                          .planNode())
                  .assertResults("SELECT c0, avg(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
}

TEST_F(
    StreamingGroupbyAggregationTest,
    partialFinalAverageOfAllNullGroupIsNull) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 1, 2, 2}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt, 4.0, 8.0}),
  });
  createDuckDbTable({data});

  core::PlanNodeId finalAggId;
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, 2)
                  .config(QueryConfig::kMaxPartialAggregationMemory, 1)
                  .plan(
                      PlanBuilder()
                          .values({data})
                          .partialAggregation({"c0"}, {"avg(c1)"})
                          .finalAggregation()
                          .capturePlanNodeId(finalAggId)
                          .planNode())
                  .assertResults("SELECT c0, avg(c1) FROM tmp GROUP BY c0");

  EXPECT_TRUE(hasStreamingGroupbyStat(
      task, finalAggId, cudf_velox::kStreamingGroupbyUsedStat));
}

class EmptyInputAggregationTest : public AggregationTest {
 protected:
  void SetUp() override {
    AggregationTest::SetUp();

    // Common test data setup
    data_ = makeRowVector({
        makeFlatVector<int32_t>({1, 2, 3, 4, 5}),
        makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
        makeFlatVector<std::string>({"a", "b", "c", "d", "e"}),
    });

    createDuckDbTable({data_});
    filter_ = "c0 > 10"; // This filter eliminates all rows
  }

  void TearDown() override {
    // Need to clear data before plan destruction to keep memory pools happy
    data_.reset();
    plan_.reset();
    filter_.clear();
    AggregationTest::TearDown();
  }

  RowVectorPtr data_;
  core::PlanNodePtr plan_;
  std::string filter_;
};

TEST_F(EmptyInputAggregationTest, groupedSingleAggregation) {
  // Test case where CUDF aggregation operator receives no input rows for
  // grouped aggregation
  plan_ = PlanBuilder()
              .values({data_})
              .filter(filter_)
              .singleAggregation(
                  {"c2"}, {"sum(c0)", "count(c1)", "max(c1)", "avg(c1)"})
              .planNode();

  // should return empty result for grouped aggregation
  assertQuery(
      plan_,
      "SELECT c2, sum(c0), count(c1), max(c1), avg(c1) FROM tmp WHERE c0 > 10 GROUP BY c2");
}

TEST_F(EmptyInputAggregationTest, globalSingleAggregation) {
  // Test case where CUDF aggregation operator receives no input rows for global
  // aggregation
  plan_ =
      PlanBuilder()
          .values({data_})
          .filter(filter_)
          .singleAggregation({}, {"sum(c0)", "count(c1)", "max(c1)", "avg(c1)"})
          .planNode();

  // global aggregation should return one row with null/zero values
  assertQuery(
      plan_,
      "SELECT sum(c0), count(c1), max(c1), avg(c1) FROM tmp WHERE c0 > 10");
}

TEST_F(EmptyInputAggregationTest, distinctSingleAggregation) {
  // Test case where CUDF aggregation operator receives no input rows for
  // distinct aggregation
  plan_ = PlanBuilder()
              .values({data_})
              .filter(filter_)
              .singleAggregation({"c2"}, {})
              .planNode();

  // should return empty result for distinct aggregation
  assertQuery(plan_, "SELECT DISTINCT c2 FROM tmp WHERE c0 > 10");
}

TEST_F(EmptyInputAggregationTest, distinctPartialFinalAggregation) {
  // Test case where CUDF aggregation operator receives no input rows for
  // distinct partial-final aggregation
  plan_ = PlanBuilder()
              .values({data_})
              .filter(filter_)
              .partialAggregation({"c2"}, {})
              .finalAggregation()
              .planNode();

  // should return empty result for distinct aggregation
  assertQuery(plan_, "SELECT DISTINCT c2 FROM tmp WHERE c0 > 10");
}

TEST_F(EmptyInputAggregationTest, groupedPartialFinalAggregation) {
  // Test case where CUDF aggregation operator receives no input rows for
  // partial-final aggregation
  plan_ = PlanBuilder()
              .values({data_})
              .filter(filter_)
              .partialAggregation(
                  {"c2"}, {"sum(c0)", "count(c1)", "max(c1)", "avg(c1)"})
              .finalAggregation()
              .planNode();

  // should return empty result for partial-final aggregation
  assertQuery(
      plan_,
      "SELECT c2, sum(c0), count(c1), max(c1), avg(c1) FROM tmp WHERE c0 > 10 GROUP BY c2");
}

TEST_F(EmptyInputAggregationTest, globalPartialFinalAggregation) {
  // Test case where CUDF aggregation operator receives no input rows for global
  // partial-final aggregation
  plan_ = PlanBuilder()
              .values({data_})
              .filter(filter_)
              .partialAggregation(
                  {}, {"sum(c0)", "count(c1)", "max(c1)", "avg(c1)"})
              .finalAggregation()
              .planNode();

  // global partial-final aggregation should return 1 row with null/zero values
  assertQuery(
      plan_,
      "SELECT sum(c0), count(c1), max(c1), avg(c1) FROM tmp WHERE c0 > 10");
}

TEST_F(AggregationTest, singleAggregationStreamingSumMinMax) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::string keyName = "c0";
  std::vector<std::string> aggregates = {
      "sum(c1)",
      "sum(c2)",
      "sum(c4)",
      "sum(c5)",
      "min(c1)",
      "min(c2)",
      "min(c3)",
      "min(c4)",
      "min(c5)",
      "max(c1)",
      "max(c2)",
      "max(c3)",
      "max(c4)",
      "max(c5)"};

  auto op = PlanBuilder()
                .values(vectors)
                .singleAggregation({keyName}, aggregates)
                .planNode();

  assertQuery(
      op,
      "SELECT " + keyName +
          ", sum(c1), sum(c2), sum(c4), sum(c5)"
          ", min(c1), min(c2), min(c3), min(c4), min(c5)"
          ", max(c1), max(c2), max(c3), max(c4), max(c5)"
          " FROM tmp GROUP BY " +
          keyName);
}

TEST_F(AggregationTest, singleAggregationStreamingAvg) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::string keyName = "c0";
  std::vector<std::string> aggregates = {
      "avg(c1)", "avg(c2)", "avg(c4)", "avg(c5)"};

  auto op = PlanBuilder()
                .values(vectors)
                .singleAggregation({keyName}, aggregates)
                .planNode();

  assertQuery(
      op,
      "SELECT " + keyName + ", avg(c1), avg(c2), avg(c4), avg(c5) " +
          "FROM tmp GROUP BY " + keyName);
}

TEST_F(AggregationTest, singleAggregationStreamingCount) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::string keyName = "c0";
  auto op = PlanBuilder()
                .values(vectors)
                .singleAggregation({keyName}, {"count(0)"})
                .planNode();

  assertQuery(
      op, "SELECT " + keyName + ", count(*) FROM tmp GROUP BY " + keyName);
}

TEST_F(AggregationTest, singleAggregationStreamingMultiKey) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::vector<std::string> aggregates = {
      "sum(c4)",
      "sum(c5)",
      "min(c3)",
      "min(c4)",
      "min(c5)",
      "max(c3)",
      "max(c4)",
      "max(c5)"};

  auto op = PlanBuilder()
                .values(vectors)
                .singleAggregation({"c0", "c1", "c6"}, aggregates)
                .planNode();

  assertQuery(
      op,
      "SELECT c0, c1, c6, sum(c4), sum(c5), min(c3), min(c4), min(c5),"
      " max(c3), max(c4), max(c5) FROM tmp GROUP BY c0, c1, c6");
}

TEST_F(AggregationTest, singleAggregationStreamingMixedAggs) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  std::string keyName = "c0";
  std::vector<std::string> aggregates = {
      "sum(c2)", "count(0)", "min(c3)", "max(c5)", "avg(c4)"};

  auto op = PlanBuilder()
                .values(vectors)
                .singleAggregation({keyName}, aggregates)
                .planNode();

  assertQuery(
      op,
      "SELECT " + keyName +
          ", sum(c2), count(*), min(c3), max(c5), avg(c4)"
          " FROM tmp GROUP BY " +
          keyName);
}

TEST_F(AggregationTest, singleAggregationStreamingWithNulls) {
  auto data = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {std::nullopt, 1, std::nullopt, 2, std::nullopt, 1, 2}),
      makeFlatVector<int32_t>({-1, 1, -2, 2, -3, 3, 4}),
  });

  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .singleAggregation({"c0"}, {"sum(c1)", "min(c1)", "max(c1)"})
                .planNode();

  assertQuery(op, "SELECT c0, sum(c1), min(c1), max(c1) FROM tmp GROUP BY c0");
}

TEST_F(AggregationTest, singleAggregationStreamingIgnoreNullKeys) {
  auto data = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {std::nullopt, 1, std::nullopt, 2, std::nullopt, 1, 2}),
      makeFlatVector<int32_t>({-1, 1, -2, 2, -3, 3, 4}),
  });

  auto op = PlanBuilder()
                .values({data})
                .aggregation(
                    {"c0"},
                    {"sum(c1)"},
                    {},
                    core::AggregationNode::Step::kSingle,
                    true)
                .planNode();

  auto expected = makeRowVector({
      makeFlatVector<int32_t>({1, 2}),
      makeFlatVector<int64_t>({4, 6}),
  });
  AssertQueryBuilder(op).assertResults(expected);
}

TEST_F(AggregationTest, singleAggregationStreamingIgnoreNullKeysAcrossBatches) {
  auto batch1 = makeRowVector({
      makeNullableFlatVector<int32_t>({1, 2, 1}),
      makeFlatVector<int32_t>({10, 20, 30}),
  });
  auto batch2 = makeRowVector({
      makeNullableFlatVector<int32_t>(
          {std::nullopt, std::nullopt, std::nullopt}),
      makeFlatVector<int32_t>({7, 8, 9}),
  });
  std::vector<RowVectorPtr> vectors{batch1, batch2};

  createDuckDbTable(vectors);

  auto op = PlanBuilder()
                .values(vectors)
                .aggregation(
                    {"c0"},
                    {"sum(c1)", "count(0)"},
                    {},
                    core::AggregationNode::Step::kSingle,
                    true)
                .planNode();

  assertQuery(
      op,
      "SELECT c0, sum(c1), count(*) FROM tmp WHERE c0 IS NOT NULL GROUP BY c0");
}

// A single step returns the estimate itself rather than a partial sketch.
TEST_F(AggregationTest, globalApproxDistinct) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4, 5, 1, 2, 3, 4, 5}),
      makeFlatVector<int32_t>({10, 20, 30, 40, 50, 10, 20, 30, 40, 50}),
  });
  const std::vector<std::string> aggregates{
      "approx_distinct(c0)",
      "approx_distinct(c1)",
  };

  for (const bool twoSteps : {false, true}) {
    SCOPED_TRACE(twoSteps);
    auto builder = PlanBuilder().values({data});
    if (twoSteps) {
      builder.partialAggregation({}, aggregates).finalAggregation();
    } else {
      builder.singleAggregation({}, aggregates);
    }
    auto result = AssertQueryBuilder(builder.planNode()).copyResults(pool());

    ASSERT_EQ(result->size(), 1);
    for (auto column = 0; column < 2; ++column) {
      auto estimate =
          result->childAt(column)->as<FlatVector<int64_t>>()->valueAt(0);
      EXPECT_GE(estimate, 4);
      EXPECT_LE(estimate, 6);
    }
  }
}

TEST_F(AggregationTest, globalApproxDistinctWithNulls) {
  auto data = makeRowVector({
      makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 3, 4, 5, 1, 2, 3}),
  });

  auto plan = PlanBuilder()
                  .values({data})
                  .partialAggregation({}, {"approx_distinct(c0)"})
                  .finalAggregation()
                  .planNode();

  auto result = AssertQueryBuilder(plan).copyResults(pool());

  ASSERT_EQ(result->size(), 1);
  auto estimate = result->childAt(0)->as<FlatVector<int64_t>>()->valueAt(0);

  EXPECT_GE(estimate, 4);
  EXPECT_LE(estimate, 6);
}

TEST_F(AggregationTest, globalApproxDistinctHighCardinality) {
  std::vector<int64_t> values;
  for (int64_t i = 0; i < 10000; ++i) {
    values.push_back(i);
  }

  auto data = makeRowVector({
      makeFlatVector<int64_t>(values),
  });

  auto plan = PlanBuilder()
                  .values({data})
                  .partialAggregation({}, {"approx_distinct(c0)"})
                  .finalAggregation()
                  .planNode();

  auto result = AssertQueryBuilder(plan).copyResults(pool());

  ASSERT_EQ(result->size(), 1);
  auto estimate = result->childAt(0)->as<FlatVector<int64_t>>()->valueAt(0);

  double error_rate =
      std::abs(static_cast<double>(estimate) - 10000.0) / 10000.0;
  EXPECT_LT(error_rate, 0.05);
}

TEST_F(AggregationTest, globalApproxDistinctEmpty) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>(std::vector<int64_t>{}),
  });

  auto plan = PlanBuilder()
                  .values({data})
                  .partialAggregation({}, {"approx_distinct(c0)"})
                  .finalAggregation()
                  .planNode();

  auto result = AssertQueryBuilder(plan).copyResults(pool());

  ASSERT_EQ(result->size(), 1);
  auto estimate = result->childAt(0)->as<FlatVector<int64_t>>()->valueAt(0);

  EXPECT_EQ(estimate, 0);
}

TEST_F(AggregationTest, globalApproxDistinctPartialIntermediateFinal) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4, 5, 1, 2, 3, 4, 5}),
      makeFlatVector<int32_t>({10, 20, 30, 40, 50, 10, 20, 30, 40, 50}),
  });

  auto plan = PlanBuilder()
                  .values({data})
                  .partialAggregation(
                      {}, {"approx_distinct(c0)", "approx_distinct(c1)"})
                  .intermediateAggregation()
                  .finalAggregation()
                  .planNode();

  auto result = AssertQueryBuilder(plan).copyResults(pool());

  ASSERT_EQ(result->size(), 1);
  auto c0_estimate = result->childAt(0)->as<FlatVector<int64_t>>()->valueAt(0);
  auto c1_estimate = result->childAt(1)->as<FlatVector<int64_t>>()->valueAt(0);

  EXPECT_GE(c0_estimate, 4);
  EXPECT_LE(c0_estimate, 6);

  EXPECT_GE(c1_estimate, 4);
  EXPECT_LE(c1_estimate, 6);
}

TEST_F(AggregationTest, globalApproxDistinctWithNaN) {
  auto data = makeRowVector({
      makeFlatVector<double>({1.0, 2.0, std::nan(""), 4.0, std::nan(""), 1.0}),
  });

  auto planCudf = PlanBuilder()
                      .values({data})
                      .partialAggregation({}, {"approx_distinct(c0)"})
                      .finalAggregation()
                      .planNode();

  auto cudfResult = AssertQueryBuilder(planCudf).copyResults(pool());
  ASSERT_EQ(cudfResult->size(), 1);
  auto cudfEstimate =
      cudfResult->childAt(0)->as<FlatVector<int64_t>>()->valueAt(0);

  cudf_velox::unregisterCudf();
  auto planVelox = PlanBuilder()
                       .values({data})
                       .partialAggregation({}, {"approx_distinct(c0)"})
                       .finalAggregation()
                       .planNode();

  auto veloxResult = AssertQueryBuilder(planVelox).copyResults(pool());
  ASSERT_EQ(veloxResult->size(), 1);
  auto veloxEstimate =
      veloxResult->childAt(0)->as<FlatVector<int64_t>>()->valueAt(0);
  cudf_velox::registerCudf();

  EXPECT_EQ(cudfEstimate, veloxEstimate)
      << "CUDF and Velox should produce the same result for NaN values. "
      << "Expected distinct count: 3 (1.0, 2.0, 4.0) plus NaN as distinct. "
      << "CUDF result: " << cudfEstimate << ", Velox result: " << veloxEstimate;

  EXPECT_GE(cudfEstimate, 3);
  EXPECT_LE(cudfEstimate, 5);
}

// Test stddev_samp with kSingle step and grouped aggregation
TEST_F(AggregationTest, stddevSampSingleGrouped) {
  // Hand-crafted data with known expected results
  // Group 0: [1, 2, 3] -> stddev_samp = 1.0
  // Group 1: [4, 6] -> stddev_samp = sqrt(2) ≈ 1.414
  // Group 2: [10, 20, 30, 40] -> stddev_samp = sqrt(500/3) ≈ 12.909
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 0, 1, 1, 2, 2, 2, 2}), // c0 - key
      makeFlatVector<int64_t>({1, 2, 3, 4, 6, 10, 20, 30, 40}), // c1 - bigint
      makeFlatVector<double>(
          {1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 30.0, 40.0}), // c2 - double
  });
  createDuckDbTable({data});

  // Test with bigint input
  auto op = PlanBuilder()
                .values({data})
                .singleAggregation({"c0"}, {"stddev_samp(c1)"})
                .planNode();

  assertQuery(op, "SELECT c0, stddev_samp(c1) FROM tmp GROUP BY c0");

  // Test with double input
  auto op2 = PlanBuilder()
                 .values({data})
                 .singleAggregation({"c0"}, {"stddev_samp(c2)"})
                 .planNode();

  assertQuery(op2, "SELECT c0, stddev_samp(c2) FROM tmp GROUP BY c0");
}

// Test stddev_samp with kPartial + kFinal (two-stage distributed)
TEST_F(AggregationTest, stddevSampPartialFinalGrouped) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 0, 1, 1, 2, 2, 2, 2}),
      makeFlatVector<int64_t>({1, 2, 3, 4, 6, 10, 20, 30, 40}),
      makeFlatVector<double>({1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 30.0, 40.0}),
  });
  createDuckDbTable({data});

  // Test with bigint input
  auto op = PlanBuilder()
                .values({data})
                .partialAggregation({"c0"}, {"stddev_samp(c1)"})
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT c0, stddev_samp(c1) FROM tmp GROUP BY c0");

  // Test with double input
  auto op2 = PlanBuilder()
                 .values({data})
                 .partialAggregation({"c0"}, {"stddev_samp(c2)"})
                 .finalAggregation()
                 .planNode();

  assertQuery(op2, "SELECT c0, stddev_samp(c2) FROM tmp GROUP BY c0");
}

// Test stddev_samp with kPartial + kIntermediate + kFinal (three-stage)
TEST_F(AggregationTest, stddevSampPartialIntermediateFinalGrouped) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 0, 1, 1, 2, 2, 2, 2}),
      makeFlatVector<int64_t>({1, 2, 3, 4, 6, 10, 20, 30, 40}),
      makeFlatVector<double>({1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 30.0, 40.0}),
  });
  createDuckDbTable({data});

  // Test with bigint input
  auto op = PlanBuilder()
                .values({data})
                .partialAggregation({"c0"}, {"stddev_samp(c1)"})
                .intermediateAggregation()
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT c0, stddev_samp(c1) FROM tmp GROUP BY c0");

  // Test with double input
  auto op2 = PlanBuilder()
                 .values({data})
                 .partialAggregation({"c0"}, {"stddev_samp(c2)"})
                 .intermediateAggregation()
                 .finalAggregation()
                 .planNode();

  assertQuery(op2, "SELECT c0, stddev_samp(c2) FROM tmp GROUP BY c0");
}

// Test stddev_samp with NULL values in input
TEST_F(AggregationTest, stddevSampWithNulls) {
  // Group 0: [1, NULL, 3] -> should compute stddev of [1, 3] = sqrt(2) ≈ 1.414
  // Group 1: [4, 6, NULL] -> should compute stddev of [4, 6] = sqrt(2) ≈ 1.414
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 0, 1, 1, 1}),
      makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4, 6, std::nullopt}),
      makeNullableFlatVector<double>(
          {1.0, std::nullopt, 3.0, 4.0, 6.0, std::nullopt}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .singleAggregation({"c0"}, {"stddev_samp(c1)"})
                .planNode();

  assertQuery(op, "SELECT c0, stddev_samp(c1) FROM tmp GROUP BY c0");

  auto op2 = PlanBuilder()
                 .values({data})
                 .singleAggregation({"c0"}, {"stddev_samp(c2)"})
                 .planNode();

  assertQuery(op2, "SELECT c0, stddev_samp(c2) FROM tmp GROUP BY c0");
}

// Test stddev_samp with single value per group (should return NULL)
TEST_F(AggregationTest, stddevSampSingleValueGroup) {
  // Each group has only one value -> stddev_samp should return NULL
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 1, 2}),
      makeFlatVector<int64_t>({10, 20, 30}),
      makeFlatVector<double>({10.0, 20.0, 30.0}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .singleAggregation({"c0"}, {"stddev_samp(c1)"})
                .planNode();

  assertQuery(op, "SELECT c0, stddev_samp(c1) FROM tmp GROUP BY c0");

  auto op2 = PlanBuilder()
                 .values({data})
                 .singleAggregation({"c0"}, {"stddev_samp(c2)"})
                 .planNode();

  assertQuery(op2, "SELECT c0, stddev_samp(c2) FROM tmp GROUP BY c0");
}

// Test stddev_samp with all NULL input (should return NULL)
TEST_F(AggregationTest, stddevSampAllNulls) {
  // Group 0: all NULLs -> stddev_samp should return NULL
  // Group 1: has values -> should compute normally
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 1, 1}),
      makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt, 1, 2}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt, 1.0, 2.0}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .singleAggregation({"c0"}, {"stddev_samp(c1)"})
                .planNode();

  assertQuery(op, "SELECT c0, stddev_samp(c1) FROM tmp GROUP BY c0");

  auto op2 = PlanBuilder()
                 .values({data})
                 .singleAggregation({"c0"}, {"stddev_samp(c2)"})
                 .planNode();

  assertQuery(op2, "SELECT c0, stddev_samp(c2) FROM tmp GROUP BY c0");
}

// array_agg keeps nulls as elements and, inside each list, the order the rows
// arrived in, which cuDF preserves within a group. 'position' numbers the rows
// so DuckDB can reproduce that order. With one Values vector per GPU batch,
// the single step collects both batches at once, and the partial step emits
// each batch's lists for the intermediate and final steps to merge.
TEST_F(AggregationTest, arrayAggGrouped) {
  auto first = makeRowVector(
      {"k", "v", "s", "position"},
      {
          makeFlatVector<int64_t>({1, 1, 2, 2}),
          makeNullableFlatVector<int64_t>({10, std::nullopt, std::nullopt, 40}),
          makeNullableFlatVector<std::string>({"a", "b", std::nullopt, "d"}),
          makeFlatVector<int64_t>({0, 1, 2, 3}),
      });
  auto second = makeRowVector(
      {"k", "v", "s", "position"},
      {
          makeFlatVector<int64_t>({2, 3, 1}),
          makeNullableFlatVector<int64_t>({std::nullopt, 60, 70}),
          makeNullableFlatVector<std::string>({"e", std::nullopt, "g"}),
          makeFlatVector<int64_t>({4, 5, 6}),
      });
  createDuckDbTable({first, second});

  for (const auto steps : {
           AggSteps::kSingle,
           AggSteps::kPartialFinal,
           AggSteps::kPartialIntermediateFinal,
       }) {
    SCOPED_TRACE(static_cast<int>(steps));
    testAggregation(
        {first, second},
        {"k"},
        {"array_agg(v)", "array_agg(s)", "count(v)"},
        "SELECT k, array_agg(v ORDER BY position), "
        "array_agg(s ORDER BY position), count(v) FROM tmp GROUP BY k",
        steps,
        {{cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1"}});
  }
}

// array_agg over an ARRAY column nests the lists and keeps a NULL input array
// as a NULL element. With one Values vector per GPU batch, the single step
// collects both batches at once and the merge steps join nested lists.
TEST_F(AggregationTest, arrayAggOfArrays) {
  auto first = makeRowVector(
      {"k", "a"},
      {
          makeFlatVector<int64_t>({1, 1, 2}),
          makeArrayVectorFromJson<int64_t>({"[1, 2]", "null", "[]"}),
      });
  auto second = makeRowVector(
      {"k", "a"},
      {
          makeFlatVector<int64_t>({1}),
          makeArrayVectorFromJson<int64_t>({"[null, 3]"}),
      });
  auto expected = makeRowVector(
      {"k", "a0"},
      {
          makeFlatVector<int64_t>({1, 2}),
          makeNestedArrayVectorFromJson<int64_t>(
              {"[[1, 2], null, [null, 3]]", "[[]]"}),
      });

  for (const auto steps : {
           AggSteps::kSingle,
           AggSteps::kPartialFinal,
           AggSteps::kPartialIntermediateFinal,
       }) {
    SCOPED_TRACE(static_cast<int>(steps));
    AssertQueryBuilder(makeAggregationPlan(
                           PlanBuilder().values({first, second}),
                           {"k"},
                           {"array_agg(a)"},
                           steps))
        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
        .assertResults(expected);
  }
}

// With presto.array_agg.ignore_nulls set, nulls stay out of the lists and a
// group with no other value yields NULL at every step. With one Values vector
// per GPU batch, the merge steps see a NULL partial list before a value, after
// one, and alone.
TEST_F(AggregationTest, arrayAggIgnoreNulls) {
  auto first = makeRowVector(
      {"k", "v", "position"},
      {
          makeFlatVector<int64_t>({1, 1, 2, 4}),
          makeNullableFlatVector<int64_t>(
              {10, std::nullopt, std::nullopt, std::nullopt}),
          makeFlatVector<int64_t>({0, 1, 2, 3}),
      });
  auto second = makeRowVector(
      {"k", "v", "position"},
      {
          makeFlatVector<int64_t>({2, 3, 1, 4}),
          makeNullableFlatVector<int64_t>({std::nullopt, 50, std::nullopt, 40}),
          makeFlatVector<int64_t>({4, 5, 6, 7}),
      });
  createDuckDbTable({first, second});

  const std::unordered_map<std::string, std::string> configs{
      {PrestoQueryConfig::qualify(PrestoQueryConfig::kArrayAggIgnoreNulls),
       "true"},
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1"},
  };
  for (const auto steps : {
           AggSteps::kSingle,
           AggSteps::kPartialFinal,
           AggSteps::kPartialIntermediateFinal,
       }) {
    SCOPED_TRACE(static_cast<int>(steps));
    testAggregation(
        {first, second},
        {"k"},
        {"array_agg(v)"},
        "SELECT k, array_agg(v ORDER BY position) "
        "FILTER (WHERE v IS NOT NULL) FROM tmp GROUP BY k",
        steps,
        configs);
  }
}

// A CPU partial step emits NULL for a group it collected nothing for, and once
// it abandons partial aggregation it keeps one element under every row, NULL
// rows included. The final step takes such partials with their null mask,
// keeps the elements under NULL rows out of the merged lists, and yields NULL
// for a group that had only NULL partials.
TEST_F(AggregationTest, arrayAggFinalOverNullPartials) {
  // Rows 1 to 3 are NULL but each spans one element, 99, 98 or 97.
  auto elements =
      makeNullableFlatVector<int64_t>({1, 2, 99, 98, 97, std::nullopt, 5});
  auto partials = makeRowVector(
      {"k", "a"},
      {
          makeFlatVector<int64_t>({1, 1, 2, 2, 3}),
          std::make_shared<ArrayVector>(
              pool(),
              ARRAY(BIGINT()),
              makeNulls({false, true, true, true, false}),
              5,
              makeIndices({0, 2, 3, 4, 5}),
              makeIndices({2, 1, 1, 1, 2}),
              elements),
      });
  auto plan = PlanBuilder()
                  .values({partials})
                  .finalAggregation({"k"}, {"array_agg(a)"}, {{BIGINT()}})
                  .planNode();

  auto expected = makeRowVector(
      {"k", "a0"},
      {
          makeFlatVector<int64_t>({1, 2, 3}),
          makeArrayVectorFromJson<int64_t>({"[1, 2]", "null", "[null, 5]"}),
      });
  AssertQueryBuilder(plan).assertResults(expected);
}

// array_agg takes every element type the GPU operators convert. The types
// whose cuDF form differs from the Velox one run through every step, with one
// Values vector per GPU batch so the merge steps join lists across batches,
// and the result is compared with the CPU operator's.
TEST_F(AggregationTest, arrayAggElementTypes) {
  const auto hugeValue = static_cast<int128_t>(1) << 70;
  auto first = makeRowVector(
      {"k", "bin", "dec", "ldec", "ts", "day", "flag", "rec"},
      {
          makeFlatVector<int64_t>({1, 1, 2}),
          makeNullableFlatVector<std::string>(
              {std::string("\0\x01", 2), std::nullopt, "abc"}, VARBINARY()),
          makeNullableFlatVector<int64_t>(
              {12345, std::nullopt, -6789}, DECIMAL(10, 2)),
          makeNullableFlatVector<int128_t>(
              {hugeValue + 5, std::nullopt, -hugeValue}, DECIMAL(30, 5)),
          makeNullableFlatVector<Timestamp>(
              {Timestamp(1609459200, 500000000),
               std::nullopt,
               Timestamp(1609459199, 900000000)},
              TIMESTAMP()),
          makeNullableFlatVector<int32_t>(
              {DATE()->toDays("2021-01-01"),
               std::nullopt,
               DATE()->toDays("1969-12-31")},
              DATE()),
          makeNullableFlatVector<bool>({true, std::nullopt, false}),
          makeRowVector(
              {"a", "b"},
              {
                  makeNullableFlatVector<int64_t>({1, std::nullopt, 3}),
                  makeNullableFlatVector<std::string>({"x", "y", std::nullopt}),
              },
              [](auto row) { return row == 1; }),
      });
  auto second = makeRowVector(
      {"k", "bin", "dec", "ldec", "ts", "day", "flag", "rec"},
      {
          makeFlatVector<int64_t>({2, 3, 1}),
          makeNullableFlatVector<std::string>(
              {"", "zz", std::nullopt}, VARBINARY()),
          makeNullableFlatVector<int64_t>(
              {0, 99, std::nullopt}, DECIMAL(10, 2)),
          makeNullableFlatVector<int128_t>(
              {1, hugeValue * 1000, std::nullopt}, DECIMAL(30, 5)),
          makeNullableFlatVector<Timestamp>(
              {Timestamp(0, 0), Timestamp(86400, 1), std::nullopt},
              TIMESTAMP()),
          makeNullableFlatVector<int32_t>(
              {DATE()->toDays("2000-02-29"),
               DATE()->toDays("2021-01-03"),
               std::nullopt},
              DATE()),
          makeNullableFlatVector<bool>({false, true, std::nullopt}),
          makeRowVector(
              {"a", "b"},
              {
                  makeNullableFlatVector<int64_t>({std::nullopt, 5, 7}),
                  makeNullableFlatVector<std::string>({"y", "w", "v"}),
              },
              [](auto row) { return row == 2; }),
      });

  const std::vector<std::string> aggregates{
      "array_agg(bin)",
      "array_agg(dec)",
      "array_agg(ldec)",
      "array_agg(ts)",
      "array_agg(day)",
      "array_agg(flag)",
      "array_agg(rec)",
  };
  for (const auto steps : {
           AggSteps::kSingle,
           AggSteps::kPartialFinal,
           AggSteps::kPartialIntermediateFinal,
       }) {
    SCOPED_TRACE(static_cast<int>(steps));
    auto plan = makeAggregationPlan(
        PlanBuilder().values({first, second}), {"k"}, aggregates, steps);
    AssertQueryBuilder(plan)
        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
        .assertResults(cpuResults(plan));
  }
}

// The companion forms share the aggregator: array_agg_partial collects raw
// values, array_agg_merge joins partial lists and array_agg_merge_extract
// does so for a final result. Each yields NULL for a group without elements,
// as the CPU companion does.
TEST_F(AggregationTest, arrayAggCompanionFunctions) {
  const std::unordered_map<std::string, std::string> ignoreNulls{
      {PrestoQueryConfig::qualify(PrestoQueryConfig::kArrayAggIgnoreNulls),
       "true"}};
  auto keys = makeFlatVector<int64_t>({1, 2, 3});

  auto values = makeRowVector(
      {"k", "v"},
      {
          makeFlatVector<int64_t>({1, 1, 2, 3}),
          makeNullableFlatVector<int64_t>({10, std::nullopt, std::nullopt, 30}),
      });
  auto partialPlan = PlanBuilder()
                         .values({values})
                         .singleAggregation({"k"}, {"array_agg_partial(v)"})
                         .planNode();
  auto partials = makeRowVector(
      {"k", "a0"},
      {keys,
       makeArrayVectorFromJson<int64_t>({"[10, null]", "[null]", "[30]"})});
  ASSERT_TRUE(assertEqualResults({partials}, {cpuResults(partialPlan)}));
  AssertQueryBuilder(partialPlan).assertResults(partials);

  auto partialsWithoutNulls = makeRowVector(
      {"k", "a0"},
      {keys, makeArrayVectorFromJson<int64_t>({"[10]", "null", "[30]"})});
  ASSERT_TRUE(assertEqualResults(
      {partialsWithoutNulls}, {cpuResults(partialPlan, ignoreNulls)}));
  AssertQueryBuilder(partialPlan)
      .configs(ignoreNulls)
      .assertResults(partialsWithoutNulls);

  // Groups 2 and 3 hold NULL and empty lists alone.
  auto lists = makeRowVector(
      {"k", "a"},
      {
          makeFlatVector<int64_t>({1, 1, 2, 2, 3}),
          makeArrayVectorFromJson<int64_t>(
              {"[1, 2]", "null", "[]", "null", "[]"}),
      });
  auto merged = makeRowVector(
      {"k", "a0"},
      {keys, makeArrayVectorFromJson<int64_t>({"[1, 2]", "null", "null"})});
  for (const auto* merge :
       {"array_agg_merge(a)", "array_agg_merge_extract(a)"}) {
    SCOPED_TRACE(merge);
    auto plan = PlanBuilder()
                    .values({lists})
                    .singleAggregation({"k"}, {merge})
                    .planNode();
    ASSERT_TRUE(assertEqualResults({merged}, {cpuResults(plan)}));
    AssertQueryBuilder(plan).assertResults(merged);
  }
}

// A node with array_agg skips incremental aggregation, which would copy every
// element collected so far with each batch: its partial step emits each
// batch's lists as they come, where a count(v) partial compacts the batches
// into one output and reports that flush.
TEST_F(AggregationTest, arrayAggPartialSkipsIncrementalAggregation) {
  auto first = makeRowVector(
      {"k", "v", "position"},
      {
          makeFlatVector<int64_t>({1, 2}),
          makeFlatVector<int64_t>({10, 20}),
          makeFlatVector<int64_t>({0, 1}),
      });
  auto second = makeRowVector(
      {"k", "v", "position"},
      {
          makeFlatVector<int64_t>({2, 1}),
          makeFlatVector<int64_t>({30, 40}),
          makeFlatVector<int64_t>({2, 3}),
      });
  createDuckDbTable({first, second});

  struct PartialStats {
    uint64_t outputVectors{0};
    bool flushed{false};
  };
  // Reads the partial CudfGroupby operator's own stats: the CudfFromVelox
  // before it reports under the same plan node id.
  auto partialStats = [&](const std::string& aggregate,
                          const std::string& sql) {
    core::PlanNodeId partialId;
    auto task = AssertQueryBuilder(duckDbQueryRunner_)
                    .maxDrivers(1)
                    .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
                    .plan(
                        PlanBuilder()
                            .values({first, second})
                            .partialAggregation({"k"}, {aggregate})
                            .capturePlanNodeId(partialId)
                            .finalAggregation()
                            .planNode())
                    .assertResults(sql);
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& operatorStats : pipeline.operatorStats) {
        if (operatorStats.planNodeId == partialId &&
            operatorStats.operatorType.starts_with("CudfGroupby")) {
          return PartialStats{
              operatorStats.outputVectors,
              operatorStats.runtimeStats.count("flushRowCount") > 0};
        }
      }
    }
    ADD_FAILURE() << "No CudfGroupby operator ran " << aggregate;
    return PartialStats{};
  };

  const auto arrayAgg = partialStats(
      "array_agg(v)",
      "SELECT k, array_agg(v ORDER BY position) FROM tmp GROUP BY k");
  EXPECT_EQ(arrayAgg.outputVectors, 2);
  EXPECT_FALSE(arrayAgg.flushed);

  const auto count =
      partialStats("count(v)", "SELECT k, count(v) FROM tmp GROUP BY k");
  EXPECT_EQ(count.outputVectors, 1);
  EXPECT_TRUE(count.flushed);
}

// Every other aggregate of a single-step node with array_agg runs its
// single-step form on the non-incremental path, which the incremental path
// never used. The mix runs through the three step shapes, with one Values
// vector per GPU batch, and is compared with the CPU operator's result.
TEST_F(AggregationTest, arrayAggWithOtherAggregates) {
  auto first = makeRowVector(
      {"k", "i", "r", "d", "dec"},
      {
          makeFlatVector<int64_t>({1, 1, 2}),
          makeNullableFlatVector<int64_t>({10, std::nullopt, 30}),
          makeNullableFlatVector<float>({1.5, std::nullopt, 2.0}),
          makeNullableFlatVector<double>({1.0, 2.0, 4.0}),
          makeNullableFlatVector<int64_t>(
              {100, std::nullopt, 350}, DECIMAL(10, 2)),
      });
  auto second = makeRowVector(
      {"k", "i", "r", "d", "dec"},
      {
          makeFlatVector<int64_t>({2, 3, 1}),
          makeNullableFlatVector<int64_t>({40, 50, 20}),
          makeNullableFlatVector<float>({4.0, 0.5, 2.5}),
          makeNullableFlatVector<double>({std::nullopt, 5.0, 3.0}),
          makeNullableFlatVector<int64_t>({250, 199, 300}, DECIMAL(10, 2)),
      });
  const std::vector<std::string> aggregates{
      "array_agg(i)",
      "avg(r)",
      "avg(d)",
      "avg(i)",
      "avg(dec)",
      "sum(i)",
      "sum(dec)",
      "min(d)",
      "max(r)",
      "count(r)",
      "count(1)",
      "stddev_samp(d)",
  };
  for (const auto steps : {
           AggSteps::kSingle,
           AggSteps::kPartialFinal,
           AggSteps::kPartialIntermediateFinal,
       }) {
    SCOPED_TRACE(static_cast<int>(steps));
    auto plan = makeAggregationPlan(
        PlanBuilder().values({first, second}), {"k"}, aggregates, steps);
    AssertQueryBuilder(plan)
        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
        .assertResults(cpuResults(plan));
  }
}

// A masked array_agg keeps the rows whose mask is true, nulls included unless
// presto.array_agg.ignore_nulls is set, in arrival order. A null mask counts
// as false, and a group with every row masked out (k = 2) yields NULL at every
// step. The unmasked array_agg beside it checks that each aggregate reads its
// own lists. With one Values vector per GPU batch, the steps see several
// batches. ARRAY, ROW, VARCHAR and non-null values check both null policies on
// other column types.
TEST_F(AggregationTest, arrayAggMask) {
  auto first = makeRowVector(
      {"k", "v", "m", "position"},
      {
          makeFlatVector<int64_t>({1, 1, 2, 1, 3}),
          makeNullableFlatVector<int64_t>({10, std::nullopt, 20, 30, 40}),
          makeNullableFlatVector<bool>({true, true, false, std::nullopt, true}),
          makeFlatVector<int64_t>({0, 1, 2, 3, 4}),
      });
  auto second = makeRowVector(
      {"k", "v", "m", "position"},
      {
          makeFlatVector<int64_t>({2, 1, 3, 1}),
          makeNullableFlatVector<int64_t>({50, std::nullopt, std::nullopt, 60}),
          makeNullableFlatVector<bool>({std::nullopt, false, true, true}),
          makeFlatVector<int64_t>({5, 6, 7, 8}),
      });
  createDuckDbTable({first, second});

  for (const bool ignoreNulls : {false, true}) {
    SCOPED_TRACE(fmt::format("ignoreNulls: {}", ignoreNulls));
    const std::string notNull = ignoreNulls ? " AND v IS NOT NULL" : "";
    const auto sql = fmt::format(
        "SELECT k, array_agg(v ORDER BY position) FILTER (WHERE m{0}), "
        "array_agg(v ORDER BY position) FILTER (WHERE true{0}) "
        "FROM tmp GROUP BY k",
        notNull);
    const std::unordered_map<std::string, std::string> configs{
        {PrestoQueryConfig::qualify(PrestoQueryConfig::kArrayAggIgnoreNulls),
         ignoreNulls ? "true" : "false"},
        {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1"},
    };
    for (const auto steps : {
             AggSteps::kSingle,
             AggSteps::kPartialFinal,
             AggSteps::kPartialIntermediateFinal,
         }) {
      SCOPED_TRACE(static_cast<int>(steps));
      testAggregation(
          {first, second},
          {"k"},
          {"array_agg(v)", "array_agg(v)"},
          sql,
          steps,
          configs,
          {"m", ""});
    }
  }

  // The masked rows of nested, string and non-null columns are left out under
  // both null policies.
  auto nested = makeRowVector(
      {"k", "a", "r", "s", "p", "m"},
      {
          makeFlatVector<int64_t>({1, 1, 2, 1, 2}),
          makeArrayVectorFromJson<int64_t>(
              {"[1, null]", "null", "[2]", "[3]", "[]"}),
          makeRowVector(
              {"x"},
              {makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4, 5})},
              [](auto row) { return row == 1; }),
          makeNullableFlatVector<std::string>(
              {"a", std::nullopt, "bcd", "", "e"}),
          makeFlatVector<int64_t>({0, 1, 2, 3, 4}),
          makeNullableFlatVector<bool>({true, true, false, std::nullopt, true}),
      });
  for (const bool ignoreNulls : {false, true}) {
    SCOPED_TRACE(fmt::format("ignoreNulls: {}", ignoreNulls));
    const std::unordered_map<std::string, std::string> configs{
        {PrestoQueryConfig::qualify(PrestoQueryConfig::kArrayAggIgnoreNulls),
         ignoreNulls ? "true" : "false"}};
    for (const auto steps : {
             AggSteps::kSingle,
             AggSteps::kPartialFinal,
             AggSteps::kPartialIntermediateFinal,
         }) {
      SCOPED_TRACE(static_cast<int>(steps));
      auto plan = makeAggregationPlan(
          PlanBuilder().values({nested}),
          {"k"},
          {"array_agg(a)", "array_agg(r)", "array_agg(s)", "array_agg(p)"},
          steps,
          {"m", "m", "m", "m"});
      AssertQueryBuilder(plan).configs(configs).assertResults(
          cpuResults(plan, configs));
    }
  }

  // A partial step alone yields NULL for the group every row of which is
  // masked out (k = 2), as the CPU partial step that a CPU final step may
  // read does.
  for (const bool ignoreNulls : {false, true}) {
    SCOPED_TRACE(fmt::format("ignoreNulls: {}", ignoreNulls));
    auto plan = PlanBuilder()
                    .values({first})
                    .partialAggregation({"k"}, {"array_agg(v)"}, {"m"})
                    .planNode();
    const std::unordered_map<std::string, std::string> configs{
        {PrestoQueryConfig::qualify(PrestoQueryConfig::kArrayAggIgnoreNulls),
         ignoreNulls ? "true" : "false"}};
    AssertQueryBuilder(plan).configs(configs).assertResults(
        cpuResults(plan, configs));
  }
}

// A node whose input turns out empty yields no rows at every step.
TEST_F(AggregationTest, arrayAggWithoutInputRows) {
  auto data = makeRowVector(
      {"k", "v"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({10, 20})});
  for (const auto steps : {
           AggSteps::kSingle,
           AggSteps::kPartialFinal,
           AggSteps::kPartialIntermediateFinal,
       }) {
    SCOPED_TRACE(static_cast<int>(steps));
    AssertQueryBuilder(makeAggregationPlan(
                           PlanBuilder().values({data}).filter("k > 2"),
                           {"k"},
                           {"array_agg(v)"},
                           steps))
        .assertEmptyResults();
  }
}

// Masked count(col) + unmasked sum, single-stage (the reproducer shape).
TEST_F(AggregationTest, maskedCountAndSumGrouped) {
  auto data = makeRowVector(
      {"k", "v", "m"},
      {makeFlatVector<int64_t>({1, 1, 2, 2, 3}),
       makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
       makeFlatVector<bool>({true, false, true, true, false})});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({"k"}, {"count(v)", "sum(v)"}, {"m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT k, count(v) FILTER (WHERE m), sum(v) FROM tmp GROUP BY k");
}

// Multi-stage masked count (partial + final).
TEST_F(AggregationTest, maskedCountMultiStage) {
  auto data = makeRowVector(
      {"k", "v", "m"},
      {makeFlatVector<int64_t>({1, 1, 2, 2, 3}),
       makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
       makeFlatVector<bool>({true, false, true, true, false})});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .partialAggregation({"k"}, {"count(v)", "sum(v)"}, {"m"})
                  .finalAggregation()
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT k, count(v) FILTER (WHERE m), sum(v) FROM tmp GROUP BY k");
}

// Masked count(*) counts mask-true rows; includes a null mask entry.
TEST_F(AggregationTest, maskedCountStar) {
  auto data = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({1, 1, 1, 2, 2}),
       makeNullableFlatVector<bool>(
           {true, false, std::nullopt, false, false})});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({"k"}, {"count(1)"}, {"m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults("SELECT k, count(*) FILTER (WHERE m) FROM tmp GROUP BY k");
}

// Global masked count(*) (no GROUP BY) -> reduce count-all branch with a mask,
// including a null mask entry (treated as false).
TEST_F(AggregationTest, maskedCountStarGlobal) {
  auto data = makeNamedRowVector(
      "m",
      makeNullableFlatVector<bool>({true, false, std::nullopt, true, false}));
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({}, {"count(1)"}, {"m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults("SELECT count(*) FILTER (WHERE m) FROM tmp");
}

// Global masked count(*), multi-stage (partial + final), no GROUP BY.
TEST_F(AggregationTest, maskedCountStarGlobalMultiStage) {
  auto data = makeNamedRowVector(
      "m",
      makeNullableFlatVector<bool>({true, false, std::nullopt, true, false}));
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .partialAggregation({}, {"count(1)"}, {"m"})
                  .finalAggregation()
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults("SELECT count(*) FILTER (WHERE m) FROM tmp");
}

// Fully-masked-out group -> sum NULL, count 0.
TEST_F(AggregationTest, maskedAllExcludedGroup) {
  auto data = makeRowVector(
      {"k", "v", "m"},
      {makeFlatVector<int64_t>({1, 1, 2, 2}),
       makeFlatVector<int64_t>({10, 20, 30, 40}),
       makeFlatVector<bool>({false, false, true, true})});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({"k"}, {"sum(v)", "count(v)"}, {"m", "m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT k, sum(v) FILTER (WHERE m), count(v) FILTER (WHERE m) "
          "FROM tmp GROUP BY k");
}

// NULL mask values behave as false (excluded), on count(v) + sum(v).
TEST_F(AggregationTest, maskedNullMaskExcludes) {
  auto data = makeRowVector(
      {"k", "v", "m"},
      {makeFlatVector<int64_t>({1, 1, 1}),
       makeFlatVector<int64_t>({10, 20, 30}),
       makeNullableFlatVector<bool>({true, std::nullopt, false})});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({"k"}, {"sum(v)", "count(v)"}, {"m", "m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT k, sum(v) FILTER (WHERE m), count(v) FILTER (WHERE m) "
          "FROM tmp GROUP BY k");
}

// Global (reduce) masked sum/count incl. all-excluded -> sum NULL, count 0.
TEST_F(AggregationTest, maskedGlobalReduce) {
  auto data = makeRowVector(
      {"v", "m"},
      {makeFlatVector<int64_t>({10, 20, 30}),
       makeFlatVector<bool>({false, false, false})});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({}, {"sum(v)", "count(v)"}, {"m", "m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT sum(v) FILTER (WHERE m), count(v) FILTER (WHERE m) FROM tmp");
}

// Masked min/max incl. varchar and a fully-masked group.
TEST_F(AggregationTest, maskedMinMaxVarchar) {
  auto data = makeRowVector(
      {"k", "s", "m"},
      {makeFlatVector<int64_t>({1, 1, 2, 2}),
       makeFlatVector<std::string>({"b", "a", "c", "d"}),
       makeFlatVector<bool>({true, false, false, false})});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({"k"}, {"min(s)", "max(s)"}, {"m", "m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT k, min(s) FILTER (WHERE m), max(s) FILTER (WHERE m) "
          "FROM tmp GROUP BY k");
}

// Masked groupby across multiple input batches, so the cross-batch reuse of
// maskedValues_/maskedCount_ actually runs: groups and mask true/false/null
// rows straddle batch boundaries.
TEST_F(AggregationTest, maskedGroupbyMultiBatch) {
  auto batch1 = makeRowVector(
      {"k", "v", "m"},
      {makeFlatVector<int64_t>({1, 2, 1}),
       makeFlatVector<int64_t>({10, 20, 30}),
       makeNullableFlatVector<bool>({true, false, std::nullopt})});
  auto batch2 = makeRowVector(
      {"k", "v", "m"},
      {makeFlatVector<int64_t>({2, 1, 2}),
       makeFlatVector<int64_t>({40, 50, 60}),
       makeFlatVector<bool>({true, true, false})});
  createDuckDbTable({batch1, batch2});
  auto plan = PlanBuilder()
                  .values({batch1, batch2})
                  .singleAggregation({"k"}, {"sum(v)", "count(v)"}, {"m", "m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT k, sum(v) FILTER (WHERE m), count(v) FILTER (WHERE m) "
          "FROM tmp GROUP BY k");
}

// Global masked min/max (no GROUP BY) with an all-false mask: every row is
// excluded, so both aggregates return NULL (the all-excluded reduce path).
TEST_F(AggregationTest, maskedMinMaxGlobalAllExcluded) {
  auto data = makeRowVector(
      {"v", "m"},
      {makeFlatVector<int64_t>({10, 20, 30, 40}),
       makeFlatVector<bool>({false, false, false, false})});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .singleAggregation({}, {"min(v)", "max(v)"}, {"m", "m"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .assertResults(
          "SELECT min(v) FILTER (WHERE m), max(v) FILTER (WHERE m) FROM tmp");
}

// Masked avg and stddev skip the masked rows, and a null mask entry counts as
// false. A group left with no row yields NULL, as an all-null group does, and
// stddev needs two rows for a value.
TEST_F(AggregationTest, maskedAvgAndStddevGrouped) {
  auto data = makeRowVector(
      {"k", "v", "m"},
      {
          makeFlatVector<int64_t>({1, 1, 1, 2, 2, 3, 3}),
          makeFlatVector<double>({10, 20, 30, 40, 50, 60, 70}),
          makeNullableFlatVector<bool>(
              {true, true, false, true, std::nullopt, false, false}),
      });
  createDuckDbTable({data});

  for (const auto steps : {
           AggSteps::kSingle,
           AggSteps::kPartialFinal,
           AggSteps::kPartialIntermediateFinal,
       }) {
    SCOPED_TRACE(static_cast<int>(steps));
    testAggregation(
        {data},
        {"k"},
        {"avg(v)", "stddev_samp(v)", "avg(v)"},
        "SELECT k, avg(v) FILTER (WHERE m), stddev_samp(v) FILTER (WHERE m), "
        "avg(v) FROM tmp GROUP BY k",
        steps,
        /*configs=*/{},
        {"m", "m", ""});
  }
}

// Masked avg runs on the reduce path, with and without a surviving row.
TEST_F(AggregationTest, maskedAvgGlobal) {
  auto data = makeRowVector(
      {"v", "m", "noRow"},
      {
          makeFlatVector<double>({10, 20, 30}),
          makeNullableFlatVector<bool>({true, false, std::nullopt}),
          makeFlatVector<bool>({false, false, false}),
      });
  createDuckDbTable({data});

  // The reduce path has no intermediate step for avg.
  for (const auto steps : {AggSteps::kSingle, AggSteps::kPartialFinal}) {
    SCOPED_TRACE(static_cast<int>(steps));
    testAggregation(
        {data},
        {},
        {"avg(v)", "avg(v)", "avg(v)"},
        "SELECT avg(v) FILTER (WHERE m), avg(v) FILTER (WHERE noRow), avg(v) "
        "FROM tmp",
        steps,
        /*configs=*/{},
        {"m", "noRow", ""});
  }
}

// A partial avg emits a NULL state for a group whose rows are all masked out,
// as the CPU partial does, so a CPU final adds nothing for it instead of
// dividing zero by zero. Group 2 and the 'noRow' mask keep no row.
TEST_F(AggregationTest, maskedAvgPartialNullsEmptyGroup) {
  auto data = makeRowVector(
      {"k", "v", "m", "noRow"},
      {
          makeFlatVector<int64_t>({1, 1, 2}),
          makeFlatVector<double>({10, 20, 30}),
          makeFlatVector<bool>({true, false, false}),
          makeFlatVector<bool>({false, false, false}),
      });

  createDuckDbTable({data});

  // The intermediate step rebuilds the state from a flushed partial.
  for (const bool withIntermediate : {false, true}) {
    SCOPED_TRACE(withIntermediate);
    auto builder = PlanBuilder().values({data}).partialAggregation(
        {"k"}, {"avg(v)"}, {"m"});
    if (withIntermediate) {
      builder.intermediateAggregation();
    }
    auto grouped = AssertQueryBuilder(builder.planNode()).copyResults(pool());
    ASSERT_EQ(grouped->size(), 2);
    auto keys = grouped->childAt(0)->as<FlatVector<int64_t>>();
    for (auto row = 0; row < grouped->size(); ++row) {
      EXPECT_EQ(grouped->childAt(1)->isNullAt(row), keys->valueAt(row) == 2);
    }

    // A CPU final over that state matches the CPU result.
    cudf_velox::unregisterCudf();
    AssertQueryBuilder(
        PlanBuilder()
            .values({grouped})
            .finalAggregation({"k"}, {"avg(a0)"}, {{DOUBLE()}})
            .planNode(),
        duckDbQueryRunner_)
        .assertResults("SELECT k, avg(v) FILTER (WHERE m) FROM tmp GROUP BY k");
    cudf_velox::registerCudf();
  }

  auto global =
      AssertQueryBuilder(
          PlanBuilder()
              .values({data})
              .partialAggregation({}, {"avg(v)", "avg(v)"}, {"m", "noRow"})
              .planNode())
          .copyResults(pool());
  ASSERT_EQ(global->size(), 1);
  EXPECT_FALSE(global->childAt(0)->isNullAt(0));
  EXPECT_TRUE(global->childAt(1)->isNullAt(0));

  cudf_velox::unregisterCudf();
  AssertQueryBuilder(
      PlanBuilder()
          .values({global})
          .finalAggregation(
              {}, {"avg(a0)", "avg(a1)"}, {{DOUBLE()}, {DOUBLE()}})
          .planNode(),
      duckDbQueryRunner_)
      .assertResults(
          "SELECT avg(v) FILTER (WHERE m), avg(v) FILTER (WHERE noRow) "
          "FROM tmp");
  cudf_velox::registerCudf();
}

// Masked approx_distinct sketches only the mask-true rows, two distinct values
// here where the input holds six; a mask that keeps no row leaves the count at
// zero.
TEST_F(AggregationTest, maskedApproxDistinctGlobal) {
  auto data = makeRowVector(
      {"v", "m", "noRow"},
      {
          makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 1, 2}),
          makeFlatVector<bool>(
              {true, true, false, false, false, false, true, true}),
          makeFlatVector<bool>(std::vector<bool>(8, false)),
      });
  const std::vector<std::string> aggregates{
      "approx_distinct(v)",
      "approx_distinct(v)",
  };
  const std::vector<std::string> masks{"m", "noRow"};

  for (const bool twoSteps : {false, true}) {
    SCOPED_TRACE(twoSteps);
    auto builder = PlanBuilder().values({data});
    if (twoSteps) {
      builder.partialAggregation({}, aggregates, masks).finalAggregation();
    } else {
      builder.singleAggregation({}, aggregates, masks);
    }
    auto result = AssertQueryBuilder(builder.planNode()).copyResults(pool());

    ASSERT_EQ(result->size(), 1);
    auto estimate = result->childAt(0)->as<FlatVector<int64_t>>()->valueAt(0);
    EXPECT_GE(estimate, 1);
    EXPECT_LE(estimate, 3);
    EXPECT_EQ(result->childAt(1)->as<FlatVector<int64_t>>()->valueAt(0), 0);
  }
}

// Test avg with all NULL input (should return NULL, not NaN)
TEST_F(AggregationTest, avgAllNulls) {
  // Group 0: all NULLs -> avg should return NULL
  // Group 1: has values -> should compute normally
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 1, 1}),
      makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt, 4, 6}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt, 4.0, 6.0}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .singleAggregation({"c0"}, {"avg(c1)"})
                .planNode();

  assertQuery(op, "SELECT c0, avg(c1) FROM tmp GROUP BY c0");

  auto op2 = PlanBuilder()
                 .values({data})
                 .singleAggregation({"c0"}, {"avg(c2)"})
                 .planNode();

  assertQuery(op2, "SELECT c0, avg(c2) FROM tmp GROUP BY c0");
}

// Test avg with all NULL input using partial + final (distributed) aggregation
TEST_F(AggregationTest, avgAllNullsPartialFinal) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 1, 1}),
      makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt, 4, 6}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt, 4.0, 6.0}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .partialAggregation({"c0"}, {"avg(c1)"})
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT c0, avg(c1) FROM tmp GROUP BY c0");

  auto op2 = PlanBuilder()
                 .values({data})
                 .partialAggregation({"c0"}, {"avg(c2)"})
                 .finalAggregation()
                 .planNode();

  assertQuery(op2, "SELECT c0, avg(c2) FROM tmp GROUP BY c0");
}

// Test avg with all NULL input using partial + intermediate + final
// aggregation
TEST_F(AggregationTest, avgAllNullsPartialIntermediateFinal) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 1, 1}),
      makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt, 4, 6}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt, 4.0, 6.0}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .partialAggregation({"c0"}, {"avg(c1)"})
                .intermediateAggregation()
                .finalAggregation()
                .planNode();

  assertQuery(op, "SELECT c0, avg(c1) FROM tmp GROUP BY c0");

  auto op2 = PlanBuilder()
                 .values({data})
                 .partialAggregation({"c0"}, {"avg(c2)"})
                 .intermediateAggregation()
                 .finalAggregation()
                 .planNode();

  assertQuery(op2, "SELECT c0, avg(c2) FROM tmp GROUP BY c0");
}

// Test global avg with all NULL input (should return NULL, not NaN)
TEST_F(AggregationTest, avgAllNullsGlobal) {
  auto data = makeRowVector({
      makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data},
      {},
      {"avg(c0)", "avg(c1)"},
      "SELECT avg(c0), avg(c1) FROM tmp",
      AggSteps::kSingle);
}

// Test global avg with all NULL input using partial + final aggregation
TEST_F(AggregationTest, avgAllNullsGlobalPartialFinal) {
  auto data = makeRowVector({
      makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data},
      {},
      {"avg(c0)", "avg(c1)"},
      "SELECT avg(c0), avg(c1) FROM tmp",
      AggSteps::kPartialFinal);
}

// Test global avg with all NULL input using partial + intermediate + final
// aggregation
TEST_F(AggregationTest, avgAllNullsGlobalPartialIntermediateFinal) {
  auto data = makeRowVector({
      makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt}),
  });
  createDuckDbTable({data});
  testAggregation(
      {data},
      {},
      {"avg(c0)", "avg(c1)"},
      "SELECT avg(c0), avg(c1) FROM tmp",
      AggSteps::kPartialIntermediateFinal);
}

// GPU is required to match CPU results. When every input row is NULL, the CPU
// intermediate step returns a NULL state.
TEST_F(AggregationTest, avgAllNullsGlobalIntermediateState) {
  auto data = makeRowVector({
      makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt}),
      makeNullableFlatVector<double>({std::nullopt, std::nullopt}),
  });

  auto plan = PlanBuilder()
                  .values({data})
                  .partialAggregation({}, {"avg(c0)", "avg(c1)"})
                  .intermediateAggregation()
                  .planNode();

  auto nullState = makeRowVector(
      {
          makeNullableFlatVector<double>({std::nullopt}),
          makeNullableFlatVector<int64_t>({std::nullopt}),
      },
      [](vector_size_t /*row*/) { return true; });
  auto expected = makeRowVector({"a0", "a1"}, {nullState, nullState});

  facebook::velox::test::assertEqualVectors(
      expected, AssertQueryBuilder(plan).copyResults(pool()));
}

// Test avg with NaN inputs preserves NaN (does not convert to NULL)
TEST_F(AggregationTest, avgNaNInputs) {
  // Group 0: NaN only -> avg should be NaN
  // Group 1: normal values -> avg should compute normally
  // Group 2: all NULLs (count == 0) -> avg should be NULL
  // Group 3: NaN + NULL + normal -> avg should be NaN
  auto data = makeRowVector({
      makeFlatVector<int64_t>({0, 0, 1, 1, 2, 2, 3, 3, 3}),
      makeNullableFlatVector<double>(
          {std::nan(""),
           1.0,
           3.0,
           5.0,
           std::nullopt,
           std::nullopt,
           std::nan(""),
           std::nullopt,
           7.0}),
  });
  createDuckDbTable({data});

  auto op = PlanBuilder()
                .values({data})
                .singleAggregation({"c0"}, {"avg(c1)"})
                .planNode();

  assertQuery(op, "SELECT c0, avg(c1) FROM tmp GROUP BY c0");
}

// Test that zero-column rows flow correctly through CudfFromVelox.
// project({}) produces zero-column output; localPartitionRoundRobin is a CPU
// operator that forces CudfFromVelox insertion before the GPU aggregation.
// Without the zero-column fix in CudfFromVelox, this crashes with:
//   "Operator::getOutput() must return nullptr or a non-empty vector"
// because toCudfTable loses the row count for zero-column tables.
TEST_F(AggregationTest, zeroColumnThroughCudfFromVelox) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values({data})
                  .filter("c0 > 0")
                  .project({})
                  .localPartitionRoundRobin()
                  .singleAggregation({}, {"count(*)"})
                  .planNode();

  AssertQueryBuilder(duckDbQueryRunner_)
      .config(core::QueryConfig::kMaxLocalExchangePartitionCount, "2")
      .plan(plan)
      .assertResults("SELECT count(*) FROM tmp WHERE c0 > 0");
}

} // namespace facebook::velox::exec::test
