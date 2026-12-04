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
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/common/tests/utils/BatchMaker.h"
#include "velox/dwio/dwrf/RegisterDwrfReader.h"
#include "velox/dwio/dwrf/RegisterDwrfWriter.h"
#include "velox/dwio/dwrf/writer/Writer.h"
#include "velox/exec/OperatorType.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/Time.h"
#include "velox/vector/FlatMapVector.h"
#include "velox/vector/SequenceVector.h"
#include "velox/vector/arrow/Bridge.h"

#include <folly/ScopeGuard.h>
#include <gmock/gmock.h>

namespace facebook::velox::exec::test {

using core::QueryConfig;
using facebook::velox::test::BatchMaker;
using namespace common::testutil;

class ToCudfSelectionTest : public OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    TestValue::enable();
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = true;
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoFunctions(
        cudf_velox::CudfConfig::getInstance().functionNamePrefix);
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    OperatorTestBase::TearDown();
  }

  std::vector<RowVectorPtr>
  makeVectors(const RowTypePtr& rowType, size_t size, int numVectors) {
    std::vector<RowVectorPtr> vectors;
    VectorFuzzer fuzzer(
        {.vectorSize = size,
         .timestampPrecision =
             VectorFuzzer::Options::TimestampPrecision::kMicroSeconds},
        pool());
    for (int32_t i = 0; i < numVectors; ++i) {
      vectors.push_back(fuzzer.fuzzInputRow(rowType));
    }
    return vectors;
  }

  bool wasCudfAggregationUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType.starts_with("CudfAggregation") ||
            operatorStats.operatorType.starts_with("CudfGroupby") ||
            operatorStats.operatorType.starts_with("CudfReduce") ||
            operatorStats.operatorType.starts_with("CudfDistinct")) {
          return true;
        }
      }
    }
    return false;
  }

  bool wasDefaultHashAggregationUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType == OperatorType::kAggregation) {
          return true;
        }
      }
    }
    return false;
  }

  bool wasCudfFilterProjectUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType == "CudfFilterProject") {
          return true;
        }
      }
    }
    return false;
  }

  bool wasCudfHashJoinBuildUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType == "CudfHashJoinBuild") {
          return true;
        }
      }
    }
    return false;
  }

  bool wasDefaultFilterProjectUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType == OperatorType::kFilterProject) {
          return true;
        }
      }
    }
    return false;
  }

  RowTypePtr rowType_{
      ROW({"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
          {BIGINT(),
           SMALLINT(),
           INTEGER(),
           BIGINT(),
           DOUBLE(),
           DOUBLE(),
           VARCHAR()})};
};

TEST_F(ToCudfSelectionTest, supportedPrestoDateAddDateUsesCudf) {
  auto input = makeRowVector(
      {"amount", "event_date"},
      {makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<int32_t>(
           {DATE()->toDays("2020-01-31"),
            DATE()->toDays("2020-02-29"),
            DATE()->toDays("2020-03-01"),
            DATE()->toDays("2020-12-31")},
           DATE())});

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"date_add('month', amount, event_date) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, prestoDateAddVariableUnitFallsBack) {
  auto input = makeRowVector(
      {"unit", "amount", "event_date"},
      {makeFlatVector<std::string>({"day", "week", "month", "year"}),
       makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<int32_t>(
           {DATE()->toDays("2020-01-31"),
            DATE()->toDays("2020-02-29"),
            DATE()->toDays("2020-03-01"),
            DATE()->toDays("2020-12-31")},
           DATE())});

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"date_add(unit, amount, event_date) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, logicalTypesFallBackBeforeConversion) {
  auto testFallback = [&](const VectorPtr& values, const VectorPtr& expected) {
    SCOPED_TRACE(values->type()->toString());
    auto input = makeRowVector(
        {"id", "value"}, {makeFlatVector<int32_t>({1, -1}), values});
    auto plan = PlanBuilder().values(input).filter("id > 0").planNode();

    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .config("cudf.enabled", true)
                      .copyResults(pool(), task);
    facebook::velox::test::assertEqualVectors(
        makeRowVector(
            {"id", "value"}, {makeFlatVector<int32_t>({1}), expected}),
        result);
    EXPECT_FALSE(wasCudfFilterProjectUsed(task));
    EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
  };

  testFallback(
      makeFlatVector<int32_t>({12, 24}, INTERVAL_YEAR_MONTH()),
      makeFlatVector<int32_t>({12}, INTERVAL_YEAR_MONTH()));
  testFallback(
      makeFlatVector<int64_t>({1, 2}, TIME()),
      makeFlatVector<int64_t>({1}, TIME()));
  testFallback(
      makeFlatVector<int64_t>({1, 2}, TIME_MICRO_UTC()),
      makeFlatVector<int64_t>({1}, TIME_MICRO_UTC()));
}

TEST_F(ToCudfSelectionTest, timeToVarcharCastFallsBack) {
  auto input = makeRowVector(
      {makeNullableFlatVector<int64_t>({0, 3'661'000, std::nullopt}, TIME())});
  auto plan =
      PlanBuilder().values(input).project({"cast(c0 as varchar)"}).planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                    .copyResults(pool(), task);
  auto expected = makeRowVector({makeNullableFlatVector<std::string>(
      {"00:00:00.000", "01:01:01.000", std::nullopt})});
  facebook::velox::test::assertEqualVectors(expected, result);
  EXPECT_FALSE(wasCudfFilterProjectUsed(task));
  EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
  EXPECT_EQ(task->taskStats().operatorStats().count("CudfFromVelox"), 0);
}

TEST_F(ToCudfSelectionTest, outputTypesReasonWithoutFallback) {
  auto input = makeRowVector({"k"}, {makeFlatVector<int64_t>({1, 2})});
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"map(array[k], array[k]) AS m"})
                  .planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan)
          .config("cudf.enabled", true)
          .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, false)
          .copyResults(pool()),
      "Replacement with cuDF operator failed: output types are not convertible to cuDF");
}

TEST_F(ToCudfSelectionTest, inputTypesReasonWithoutFallback) {
  auto input = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({1, 2}),
       makeMapVector<int64_t, int64_t>({{{10, 100}}, {{20, 200}}})});
  auto plan = PlanBuilder().values({input}).project({"k"}).planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan)
          .config("cudf.enabled", true)
          .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, false)
          .copyResults(pool()),
      "Replacement with cuDF operator failed: input types are not convertible to cuDF");
}

TEST_F(ToCudfSelectionTest, fallbackDoesNotInsertGpuConversion) {
  auto input = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({2, 1}),
       makeMapVector<int64_t, int64_t>({{{20, 200}}, {{10, 100}}})});
  auto plan = PlanBuilder()
                  .values(input)
                  .project({"k"})
                  .rowNumber({})
                  .orderBy({"k ASC"}, false)
                  .planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                    .maxDrivers(1)
                    .copyResults(pool(), task);
  auto expected = makeRowVector(
      {"k", "row_number"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({2, 1})});
  facebook::velox::test::assertEqualVectors(expected, result);

  const auto stats = task->taskStats().operatorStats();
  EXPECT_EQ(stats.count("RowNumber"), 1);
  EXPECT_EQ(stats.count("OrderBy"), 1);
  EXPECT_EQ(stats.count("CudfFromVelox"), 0);
  EXPECT_EQ(stats.count("CudfOrderBy"), 0);
}

TEST_F(ToCudfSelectionTest, unsupportedTypeBeforeLocalBoundary) {
  auto input = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({2, 1}),
       makeMapVector<int64_t, int64_t>({{{20, 200}}, {{10, 100}}})});
  auto other = makeNamedRowVector("k", makeFlatVector<int64_t>({3}));
  auto expected = makeNamedRowVector("k", makeFlatVector<int64_t>({1, 2, 3}));

  for (bool merge : {false, true}) {
    SCOPED_TRACE(merge ? "LocalMerge" : "LocalPartition");
    PlanBuilder builder;
    std::vector<core::PlanNodePtr> sources{
        builder.newPlan()
            .values(input)
            .project({"k"})
            .orderBy({"k"}, true)
            .planNode(),
        builder.newPlan().values(other).orderBy({"k"}, true).planNode()};

    auto rootBuilder = builder.newPlan();
    if (merge) {
      rootBuilder.localMerge({"k"}, sources);
    } else {
      rootBuilder.localPartition({}, sources);
    }
    auto plan = rootBuilder.orderBy({"k"}, false).planNode();

    AssertQueryBuilder(plan)
        .config("cudf.enabled", true)
        .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
        .maxDrivers(2)
        .assertResults(expected);
  }
}

// CudfFromVelox converts the batches produced by the CPU operator before it,
// so it must carry that operator's output type, not the type of the GPU
// operator it feeds.
DEBUG_ONLY_TEST_F(ToCudfSelectionTest, fromVeloxUsesInputType) {
  auto input = makeRowVector(
      {"unit", "amount", "event_date"},
      {makeFlatVector<std::string>({"day", "week", "month", "year"}),
       makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<int32_t>(
           {DATE()->toDays("2020-01-31"),
            DATE()->toDays("2020-02-29"),
            DATE()->toDays("2020-03-01"),
            DATE()->toDays("2020-12-31")},
           DATE())});

  // The project falls back to the CPU, and the aggregation runs on the GPU.
  auto plan =
      PlanBuilder()
          .values(input)
          .project({"date_add(unit, amount, event_date) AS result", "amount"})
          .singleAggregation({}, {"count(1) AS cnt", "sum(amount) AS total"})
          .planNode();

  std::vector<TypePtr> fromVeloxTypes;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cudf_velox::CudfFromVelox::doGetOutput",
      std::function<void(RowVectorPtr*)>([&](RowVectorPtr* output) {
        fromVeloxTypes.push_back((*output)->type());
      }));

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(fromVeloxTypes.empty());
  const auto expectedType = ROW({"result", "amount"}, {DATE(), BIGINT()});
  for (const auto& type : fromVeloxTypes) {
    EXPECT_EQ(type->toString(), expectedType->toString());
  }
}

// A join build is fed by the join's second source, so the CudfFromVelox
// before HashBuild must carry the build-side type, not the join output or the
// probe type.
DEBUG_ONLY_TEST_F(ToCudfSelectionTest, fromVeloxUsesBuildSideTypeForJoin) {
  auto probe = makeRowVector(
      {"p_key", "p_name"},
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeFlatVector<std::string>({"a", "b", "c", "d"})});
  auto build = makeRowVector(
      {"unit", "amount", "event_date", "b_key"},
      {makeFlatVector<std::string>({"day", "week", "month", "year"}),
       makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<int32_t>(
           {DATE()->toDays("2020-01-31"),
            DATE()->toDays("2020-02-29"),
            DATE()->toDays("2020-03-01"),
            DATE()->toDays("2020-12-31")},
           DATE()),
       makeFlatVector<int64_t>({1, 2, 3, 4})});

  PlanBuilder builder;
  auto plan =
      builder.newPlan()
          .values(probe)
          .hashJoin(
              "p_key = b_key",
              builder.newPlan()
                  .values(build)
                  // Falls back to the CPU, so CudfFromVelox feeds HashBuild.
                  .project({"date_add(unit, amount, event_date) AS d", "b_key"})
                  .planNode(),
              {"p_name", "d"})
          .planNode();

  // The build and probe pipelines run on different threads.
  std::mutex mutex;
  std::vector<std::string> fromVeloxTypes;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cudf_velox::CudfFromVelox::doGetOutput",
      std::function<void(RowVectorPtr*)>([&](RowVectorPtr* output) {
        std::lock_guard<std::mutex> lock(mutex);
        fromVeloxTypes.push_back((*output)->type()->toString());
      }));

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
  ASSERT_TRUE(wasCudfHashJoinBuildUsed(task));

  const auto buildType = ROW({"d", "b_key"}, {DATE(), BIGINT()})->toString();
  const auto probeType =
      ROW({"p_key", "p_name"}, {BIGINT(), VARCHAR()})->toString();
  EXPECT_THAT(fromVeloxTypes, testing::Contains(buildType));
  EXPECT_THAT(fromVeloxTypes, testing::Contains(probeType));
  EXPECT_THAT(
      fromVeloxTypes, testing::Each(testing::AnyOf(buildType, probeType)));
}

// A zero-column CPU batch reaches the empty-table branch of CudfFromVelox,
// which must also carry the input type, not the aggregation's output type.
DEBUG_ONLY_TEST_F(ToCudfSelectionTest, fromVeloxUsesInputTypeForZeroColumns) {
  auto input = std::make_shared<RowVector>(
      pool(), ROW({}, {}), nullptr, 4, std::vector<VectorPtr>{});

  auto plan = PlanBuilder()
                  .values(input)
                  .singleAggregation({}, {"count(1) AS cnt"})
                  .planNode();

  std::vector<std::string> fromVeloxTypes;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cudf_velox::CudfFromVelox::doGetOutput",
      std::function<void(RowVectorPtr*)>([&](RowVectorPtr* output) {
        fromVeloxTypes.push_back((*output)->type()->toString());
      }));

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_THAT(fromVeloxTypes, testing::Not(testing::IsEmpty()));
  EXPECT_THAT(fromVeloxTypes, testing::Each(ROW({}, {})->toString()));
}

TEST_F(ToCudfSelectionTest, prestoDateAddTimestampFallsBack) {
  auto input = makeRowVector(
      {"amount", "event_ts"},
      {makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<Timestamp>(
           {Timestamp(1675209600, 0),
            Timestamp(1677628800, 0),
            Timestamp(1680307200, 0),
            Timestamp(1703980800, 0)},
           TIMESTAMP())});

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"date_add('day', amount, event_ts) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, prestoDateTruncTimestampAdjustTimezoneFallsBack) {
  auto input = makeNamedRowVector(
      "event_ts",
      makeFlatVector<Timestamp>(
          {Timestamp(1767314700, 0), Timestamp(1767318300, 0)}, TIMESTAMP()));

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"date_trunc('hour', event_ts) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .config(QueryConfig::kAdjustTimestampToTimezone, "true")
      .countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, prestoDateTruncSubHourAdjustTimezoneUsesCudf) {
  auto input = makeNamedRowVector(
      "event_ts",
      makeFlatVector<Timestamp>(
          {Timestamp(1767314700, 0), Timestamp(1767318300, 0)}, TIMESTAMP()));

  auto plan = PlanBuilder()
                  .values(input)
                  .project(
                      {"date_trunc('second', event_ts) AS second",
                       "date_trunc('minute', event_ts) AS minute"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .config(QueryConfig::kAdjustTimestampToTimezone, "true")
      .countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(
    ToCudfSelectionTest,
    nestedPrestoDateTruncTimestampAdjustTimezoneFallsBack) {
  auto input = makeNamedRowVector(
      "event_ts",
      makeFlatVector<Timestamp>(
          {Timestamp(1767314700, 0), Timestamp(1767318300, 0)}, TIMESTAMP()));

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"date_trunc('hour', event_ts) = "
                            "TIMESTAMP '2026-01-02 00:00:00' AS result"})
                  .planNode();

  std::shared_ptr<Task> cudfTask;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(cudfTask);
  ASSERT_TRUE(wasCudfFilterProjectUsed(cudfTask));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(cudfTask));

  std::shared_ptr<Task> fallbackTask;
  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .config(QueryConfig::kAdjustTimestampToTimezone, "true")
      .countResults(fallbackTask);

  ASSERT_FALSE(wasCudfFilterProjectUsed(fallbackTask));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(fallbackTask));
}

TEST_F(ToCudfSelectionTest, prestoDateTruncDateAdjustTimezoneUsesCudf) {
  auto input = makeNamedRowVector(
      "event_date",
      makeFlatVector<int32_t>(
          {DATE()->toDays("2026-01-02"), DATE()->toDays("2026-01-03")},
          DATE()));

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"date_trunc('day', event_date) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .config(QueryConfig::kAdjustTimestampToTimezone, "true")
      .countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

// A TIMESTAMP cast to VARCHAR runs on the GPU in UTC and falls back to the CPU
// when the session prints it in its own time zone or in the legacy form.
TEST_F(ToCudfSelectionTest, castTimestampToVarcharFallsBackToCpu) {
  auto input = makeNamedRowVector(
      "event_ts",
      makeFlatVector<Timestamp>({Timestamp(1'767'314'700, 0)}, TIMESTAMP()));

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"cast(event_ts as varchar) AS result"})
                  .planNode();

  auto cudfTask =
      AssertQueryBuilder(plan)
          .config("cudf.enabled", true)
          .assertResults(makeRowVector(
              {makeFlatVector<std::string>({"2026-01-02 00:45:00.000"})}));
  ASSERT_TRUE(wasCudfFilterProjectUsed(cudfTask));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(cudfTask));

  auto fallbackTask =
      AssertQueryBuilder(plan)
          .config("cudf.enabled", true)
          .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
          .config(QueryConfig::kAdjustTimestampToTimezone, "true")
          .assertResults(makeRowVector(
              {makeFlatVector<std::string>({"2026-01-02 06:15:00.000"})}));
  ASSERT_FALSE(wasCudfFilterProjectUsed(fallbackTask));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(fallbackTask));

  auto legacyTask =
      AssertQueryBuilder(plan)
          .config("cudf.enabled", true)
          .config(QueryConfig::kLegacyCast, "true")
          .assertResults(makeRowVector(
              {makeFlatVector<std::string>({"2026-01-02T00:45:00.000"})}));
  ASSERT_FALSE(wasCudfFilterProjectUsed(legacyTask));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(legacyTask));
}

TEST_F(ToCudfSelectionTest, replaceConstantSearchUsesCudf) {
  auto input = makeNamedRowVector(
      "s", makeFlatVector<std::string>({"2021-01-31", "a-b-c", "abc"}));

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"replace(s, '-', '') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, replaceEmptySearchFallsBack) {
  // The empty-search semantics differ from cudf::strings::replace, so the empty
  // constant search is declined and evaluated on CPU.
  auto input = makeNamedRowVector(
      "s", makeFlatVector<std::string>({"2021-01-31", "a-b-c", "abc"}));

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"replace(s, '', 'x') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, replaceColumnSearchFallsBack) {
  // A column-valued search does not match the constant-argument signature and
  // falls back to CPU.
  auto input = makeRowVector(
      {"s", "search"},
      {makeFlatVector<std::string>({"a-b-c", "abc", "x-y"}),
       makeFlatVector<std::string>({"-", "b", "y"})});

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"replace(s, search, '') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, replaceNullSearchUsesCudf) {
  // A null constant search is offloaded (not declined), so ReplaceFunction's
  // all-null branch runs on the GPU rather than the call being folded to a null
  // constant upstream. Guards that the hand-written null path is actually live.
  auto input = makeNamedRowVector(
      "s", makeFlatVector<std::string>({"2021-01-31", "a-b-c", "abc"}));

  auto plan = PlanBuilder()
                  .values(input)
                  .project({"replace(s, CAST(NULL AS VARCHAR), 'x') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, strposColumnStringConstantSubstringUsesCudf) {
  auto input = makeRowVector(
      {"s"},
      {makeFlatVector<std::string>(
          {"aws managed database", "no match here", "database services"})});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"strpos(s, 'database') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, strposColumnStringColumnSubstringUsesCudf) {
  auto input = makeRowVector(
      {"s", "sub"},
      {makeFlatVector<std::string>({"alpha beta", "gamma", "delta epsilon"}),
       makeFlatVector<std::string>({"beta", "x", "epsilon"})});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"strpos(s, sub) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, strposWithInstanceFallsBack) {
  // Only the 2-argument strpos is registered for the GPU, so the 3-argument
  // strpos(string, substring, instance) runs on the CPU.
  auto input = makeRowVector(
      {"s"}, {makeFlatVector<std::string>({"banana", "abc", "xyz"})});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"strpos(s, 'a', 2) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

// Test supported aggregation should use CUDF
TEST_F(ToCudfSelectionTest, supportedAggregationUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "count(c2)", "min(c3)", "max(c4)", "avg(c5)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults(
              "SELECT c0, sum(c1), count(c2), min(c3), max(c4), avg(c5) FROM tmp GROUP BY c0");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test unsupported aggregation should fall back to CPU
TEST_F(ToCudfSelectionTest, unsupportedAggregationFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"stddev(c1)", "variance(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults(
              "SELECT c0, stddev(c1), variance(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// A plain array_agg runs on the GPU, which keeps each group's rows in arrival
// order; one with ORDER BY falls back to the CPU, which sorts each group.
TEST_F(ToCudfSelectionTest, arrayAggOrderByFallsBack) {
  auto data = makeRowVector(
      {"k", "v", "position"},
      {
          makeFlatVector<int64_t>({1, 2, 1, 2}),
          makeFlatVector<int64_t>({30, 20, 10, 40}),
          makeFlatVector<int64_t>({0, 1, 2, 3}),
      });
  createDuckDbTable({data});

  auto run = [&](const std::string& aggregate, const std::string& sql) {
    auto plan = PlanBuilder()
                    .values(data)
                    .singleAggregation({"k"}, {aggregate})
                    .planNode();
    return AssertQueryBuilder(duckDbQueryRunner_)
        .config("cudf.enabled", true)
        .plan(plan)
        .assertResults(sql);
  };

  auto gpuTask =
      run("array_agg(v)",
          "SELECT k, array_agg(v ORDER BY position) FROM tmp GROUP BY k");
  ASSERT_TRUE(wasCudfAggregationUsed(gpuTask));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(gpuTask));

  auto cpuTask =
      run("array_agg(v ORDER BY v DESC)",
          "SELECT k, array_agg(v ORDER BY v DESC) FROM tmp GROUP BY k");
  ASSERT_FALSE(wasCudfAggregationUsed(cpuTask));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(cpuTask));
}

// array_agg over an element type cuDF cannot hold, a MAP or a type with a
// custom comparison, runs on the CPU.
TEST_F(ToCudfSelectionTest, arrayAggUnsupportedElementTypeFallsBack) {
  auto keys = makeFlatVector<int64_t>({1, 2});
  const std::vector<std::pair<std::string, VectorPtr>> columns{
      {"m", makeMapVectorFromJson<int64_t, int64_t>({"{1: 10}", "{2: 20}"})},
      {"tz",
       makeFlatVector<int64_t>(
           {pack(0, 0), pack(1, 0)}, TIMESTAMP_WITH_TIME_ZONE())},
  };
  for (const auto& [name, column] : columns) {
    SCOPED_TRACE(name);
    auto plan = PlanBuilder()
                    .values({makeRowVector({"k", name}, {keys, column})})
                    .singleAggregation({"k"}, {"array_agg(" + name + ")"})
                    .planNode();
    // Each key has one row, so its array holds that row's value.
    auto expected =
        makeRowVector({"k", "a0"}, {keys, makeArrayVector({0, 1}, column)});
    auto task = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .assertResults(expected);
    ASSERT_FALSE(wasCudfAggregationUsed(task));
    ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
  }
}

// Test mixed supported/unsupported should fall back
TEST_F(ToCudfSelectionTest, mixedSupportFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "variance(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults(
                      "SELECT c0, sum(c1), variance(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Test supported global aggregation should use CUDF
TEST_F(ToCudfSelectionTest, supportedGlobalAggregationUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {},
                      {"sum(c1)", "count(c2)", "max(c3)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT sum(c1), count(c2), max(c3) FROM tmp");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test unsupported global aggregation should fall back
TEST_F(ToCudfSelectionTest, unsupportedGlobalAggregationFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {},
                      {"stddev(c1)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT stddev(c1) FROM tmp");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Test supported grouping key expressions should use CUDF
TEST_F(ToCudfSelectionTest, supportedGroupingKeyExpressionsUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project(
                      {"c0",
                       "c1",
                       "c2",
                       "c3",
                       "c4",
                       "c5",
                       "c6",
                       "c0 + c1 as key1",
                       "length(c6) as key2"})
                  .aggregation(
                      {"key1", "key2"},
                      {"sum(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults(
              "SELECT c0 + c1, length(c6), sum(c2) FROM tmp GROUP BY c0 + c1, length(c6)");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test unsupported aggregation functions should fall back
TEST_F(ToCudfSelectionTest, unsupportedAggregationFunctionsFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "variance(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults(
                      "SELECT c0, sum(c1), variance(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// An aggregation reads the columns that the Project below it computes. The
// Project falls back because cuDF implements neither to_big_endian_64 nor
// from_big_endian_64; the aggregation still runs on cuDF.
TEST_F(ToCudfSelectionTest, aggregationOverUnsupportedProjectionUsesCudf) {
  auto input = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 1, 2}), // c0
      makeFlatVector<int16_t>({10, 20, 30, 40}), // c1
      makeFlatVector<int32_t>({100, 200, 300, 400}), // c2
  });
  auto projected = [&]() {
    return PlanBuilder().values(input).project(
        {"c0",
         "c2",
         "to_big_endian_64(c0) AS complex_key",
         "from_big_endian_64(to_big_endian_64(c0)) AS round_trip_c0"});
  };
  auto expectMixedPlacement = [&](const std::shared_ptr<Task>& task) {
    EXPECT_TRUE(wasCudfAggregationUsed(task));
    EXPECT_FALSE(wasDefaultHashAggregationUsed(task));
    EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
  };

  {
    SCOPED_TRACE("Grouping key");
    auto plan = projected()
                    .singleAggregation({"complex_key"}, {"sum(c2)"})
                    .project({"a0"})
                    .planNode();
    expectMixedPlacement(AssertQueryBuilder(plan)
                             .config("cudf.enabled", true)
                             .assertResults(makeRowVector(
                                 {makeFlatVector<int64_t>({400, 600})})));
  }
  {
    SCOPED_TRACE("Input of a grouped aggregate");
    auto plan = projected()
                    .singleAggregation({"c0"}, {"sum(round_trip_c0)"})
                    .planNode();
    expectMixedPlacement(AssertQueryBuilder(plan)
                             .config("cudf.enabled", true)
                             .assertResults(makeRowVector(
                                 {makeFlatVector<int64_t>({1, 2}),
                                  makeFlatVector<int64_t>({2, 4})})));
  }
  {
    SCOPED_TRACE("Input of a global aggregate");
    auto plan =
        projected().singleAggregation({}, {"sum(round_trip_c0)"}).planNode();
    expectMixedPlacement(
        AssertQueryBuilder(plan)
            .config("cudf.enabled", true)
            .assertResults(makeRowVector({makeFlatVector<int64_t>({6})})));
  }
  {
    SCOPED_TRACE("Key of an aggregation without aggregates");
    auto plan = projected().singleAggregation({"complex_key"}, {}).planNode();
    std::shared_ptr<Task> task;
    EXPECT_EQ(
        AssertQueryBuilder(plan)
            .config("cudf.enabled", true)
            .countResults(task),
        2);
    expectMixedPlacement(task);
  }
}

// Test supported aggregation input expressions should use CUDF
TEST_F(ToCudfSelectionTest, supportedAggregationInputExpressionsUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "max(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults("SELECT c0, sum(c1), max(c2) FROM tmp GROUP BY c0");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test unsupported aggregation input expressions should fall back
TEST_F(ToCudfSelectionTest, unsupportedAggregationInputExpressionsFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "variance(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults(
                      "SELECT c0, sum(c1), variance(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Non-count constant aggregates are not supported by cuDF aggregation.
TEST_F(ToCudfSelectionTest, nonCountConstantAggregationFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan =
      PlanBuilder()
          .values(vectors)
          .aggregation(
              {}, {"sum(1)"}, {}, core::AggregationNode::Step::kSingle, false)
          .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT sum(1) FROM tmp");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Test zero-column count(*) should stay on GPU.
TEST_F(ToCudfSelectionTest, zeroColumnCountStarUsesCudf) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto plan =
      PlanBuilder()
          .values(data)
          .filter("c0 > 0")
          .project({})
          .aggregation(
              {}, {"count(*)"}, {}, core::AggregationNode::Step::kSingle, false)
          .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT count(*) FROM tmp WHERE c0 > 0");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test zero-column count(constant) should use cudf GPU.
TEST_F(ToCudfSelectionTest, zeroColumnCountConstantUsesGpu) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto plan =
      PlanBuilder()
          .values(data)
          .filter("c0 > 0")
          .project({})
          .aggregation(
              {}, {"count(1)"}, {}, core::AggregationNode::Step::kSingle, false)
          .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT count(1) FROM tmp WHERE c0 > 0");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Constant projections over a zero-column input run on the GPU, which fills
// them to the row count of each batch.
TEST_F(ToCudfSelectionTest, zeroColumnConstantProjectionsUseCudf) {
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})});
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values(data)
                  .filter("c0 > 1")
                  .project({})
                  .project({"'x' AS s", "7 AS n"})
                  .singleAggregation({"s", "n"}, {"count(1)"})
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults("SELECT 'x', 7, count(1) FROM tmp WHERE c0 > 1");

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

// A filter over a zero-column input has no column to evaluate against and
// stays on the CPU, whether a projection follows it or not. The filter is one
// the GPU could otherwise evaluate, so the test fails if the rule is dropped.
TEST_F(ToCudfSelectionTest, zeroColumnFilterFallsBack) {
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})});
  createDuckDbTable({data});

  auto fusedPlan = PlanBuilder()
                       .values(data)
                       .project({})
                       .filter("1 < 2")
                       .project({"'x' AS s"})
                       .singleAggregation({"s"}, {"count(1)"})
                       .planNode();
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(fusedPlan)
                  .assertResults("SELECT 'x', count(1) FROM tmp");
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));

  auto filterOnlyPlan = PlanBuilder()
                            .values(data)
                            .project({})
                            .filter("1 < 2")
                            .singleAggregation({}, {"count(1)"})
                            .planNode();
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .config("cudf.enabled", true)
             .plan(filterOnlyPlan)
             .assertResults("SELECT count(1) FROM tmp");
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

// So does a projection over a zero-column input that is not a plain constant
// in the plan, even one that folds to a constant.
TEST_F(ToCudfSelectionTest, zeroColumnNonConstantProjectionFallsBack) {
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})});
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values(data)
                  .project({})
                  .project({"1 + 2 AS n"})
                  .singleAggregation({"n"}, {"count(1)"})
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT 3, count(1) FROM tmp");

  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

// Count-only aggregation plans (single and partial/final) should use
// CudfAggregation.
TEST_F(ToCudfSelectionTest, countAggregatesOnlyUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto assertCountUsesCudf = [this](
                                 const core::PlanNodePtr& plan,
                                 const std::string& duckSql,
                                 const char* caseLabel) {
    SCOPED_TRACE(caseLabel);
    auto task = AssertQueryBuilder(duckDbQueryRunner_)
                    .config("cudf.enabled", true)
                    .plan(plan)
                    .assertResults(duckSql);
    ASSERT_TRUE(wasCudfAggregationUsed(task));
    ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
  };

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .aggregation(
              {}, {"count(*)"}, {}, core::AggregationNode::Step::kSingle, false)
          .planNode(),
      "SELECT count(*) FROM tmp",
      "global count(*) kSingle");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .aggregation(
              {},
              {"count(c0)"},
              {},
              core::AggregationNode::Step::kSingle,
              false)
          .planNode(),
      "SELECT count(c0) FROM tmp",
      "global count(c0) kSingle");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .aggregation(
              {"c0"},
              {"count(c2)"},
              {},
              core::AggregationNode::Step::kSingle,
              false)
          .planNode(),
      "SELECT c0, count(c2) FROM tmp GROUP BY c0",
      "group by c0, count(c2) kSingle");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .partialAggregation({}, {"count(*)"})
          .finalAggregation()
          .planNode(),
      "SELECT count(*) FROM tmp",
      "global count(*) partial+final");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .partialAggregation({"c0"}, {"count(c2)"})
          .finalAggregation()
          .planNode(),
      "SELECT c0, count(c2) FROM tmp GROUP BY c0",
      "group by c0, count(c2) partial+final");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .partialAggregation({"c0"}, {"count(*)"})
          .finalAggregation()
          .planNode(),
      "SELECT c0, count(*) FROM tmp GROUP BY c0",
      "group by c0, count(*) partial+final");
}

// Test count(NULL) runs on cudf GPU (returns 0).
TEST_F(ToCudfSelectionTest, countNullAggregationUsesGpu) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {},
                      {"count(null)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT count(NULL) FROM tmp");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// A query that turns cuDF off runs entirely on CPU operators even though cuDF
// is registered in this process. kCudfAllowCpuFallback governs what happens
// when a GPU conversion fails, not whether the query asked for one, so turning
// it off must not bring GPU execution back.
TEST_F(ToCudfSelectionTest, queryDisabledKeepsCpuOperators) {
  auto input = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  auto plan =
      PlanBuilder().values({input}).project({"c0 + 1 AS result"}).planNode();

  for (const bool allowCpuFallback : {true, false}) {
    SCOPED_TRACE(fmt::format("allow_cpu_fallback: {}", allowCpuFallback));
    std::shared_ptr<Task> task;
    AssertQueryBuilder(plan)
        .config(cudf_velox::CudfConfig::kCudfEnabled, false)
        .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, allowCpuFallback)
        .countResults(task);

    EXPECT_FALSE(wasCudfFilterProjectUsed(task));
    EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
    EXPECT_EQ(task->taskStats().operatorStats().count("CudfFromVelox"), 0);
  }
}

// Test CUDF disabled should always use regular aggregation
TEST_F(ToCudfSelectionTest, cudfDisabledUsesRegularAggregation) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "count(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", false)
          .plan(plan)
          .assertResults("SELECT c0, sum(c1), count(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

TEST_F(ToCudfSelectionTest, timestampValuesNotRepresentableFallsBack) {
  auto input = makeRowVector(
      {"k", "ts"},
      {makeFlatVector<int64_t>({1, 1, 2}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 1),
            Timestamp(1'700'000'000, 2),
            Timestamp(1'700'000'001, 3)})});

  auto plan = PlanBuilder()
                  .values({input})
                  .singleAggregation({"k"}, {"max(ts)"})
                  .planNode();

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = AssertQueryBuilder(plan).copyResults(pool(), gpuTask);
  EXPECT_FALSE(wasCudfAggregationUsed(gpuTask));
  EXPECT_TRUE(wasDefaultHashAggregationUsed(gpuTask));

  cudf_velox::unregisterCudf();
  SCOPE_EXIT {
    cudf_velox::registerCudf();
  };
  auto cpuResult = AssertQueryBuilder(plan).copyResults(pool());
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(ToCudfSelectionTest, timestampConstantNotRepresentableFallsBack) {
  auto input = makeRowVector({"k"}, {makeFlatVector<int64_t>({1, 1, 2})});

  auto keyField = std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "k");
  auto nsConst = std::make_shared<core::ConstantTypedExpr>(
      TIMESTAMP(), variant(Timestamp(1'700'000'000, 123)));
  auto valuesNode = std::make_shared<core::ValuesNode>(
      "values", std::vector<RowVectorPtr>{input});
  auto projectNode = std::make_shared<core::ProjectNode>(
      "project",
      std::vector<std::string>{"k", "ts"},
      std::vector<core::TypedExprPtr>{keyField, nsConst},
      valuesNode);
  auto plan = PlanBuilder(std::make_shared<core::PlanNodeIdGenerator>())
                  .addNode([&](const core::PlanNodeId&, core::PlanNodePtr) {
                    return projectNode;
                  })
                  .singleAggregation({"k"}, {"max(ts)"})
                  .planNode();

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = AssertQueryBuilder(plan).copyResults(pool(), gpuTask);
  EXPECT_FALSE(wasCudfFilterProjectUsed(gpuTask));
  EXPECT_FALSE(wasCudfAggregationUsed(gpuTask));
  EXPECT_TRUE(wasDefaultHashAggregationUsed(gpuTask));

  cudf_velox::unregisterCudf();
  SCOPE_EXIT {
    cudf_velox::registerCudf();
  };
  auto cpuResult = AssertQueryBuilder(plan).copyResults(pool());
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(ToCudfSelectionTest, timestampReaderPrecisionFallsBack) {
  dwrf::registerDwrfReaderFactory();
  dwrf::registerDwrfWriterFactory();

  constexpr const char* kCpuHiveId = "test-cpu-hive-ts-p9";
  auto cpuConnector =
      connector::hive::HiveConnectorFactory().newConnector(
          kCpuHiveId,
          std::make_shared<config::ConfigBase>(
              std::unordered_map<std::string, std::string>{}),
          nullptr);
  connector::ConnectorRegistry::global().insert(kCpuHiveId, cpuConnector);
  SCOPE_EXIT {
    connector::ConnectorRegistry::global().erase(kCpuHiveId);
  };

  auto rowType = ROW({"k", "ts"}, {BIGINT(), TIMESTAMP()});
  auto data = makeRowVector(
      {"k", "ts"},
      {makeFlatVector<int64_t>({1, 1, 2}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 123'456'789),
            Timestamp(1'700'000'000, 987'654'321),
            Timestamp(1'700'000'001, 1)})});
  auto tempDir = TempDirectoryPath::create();
  const auto filePath = fmt::format("{}/data.dwrf", tempDir->getPath());
  {
    auto sink = std::make_unique<dwio::common::LocalFileSink>(
        filePath, dwio::common::FileSink::Options{.pool = pool()});
    dwio::common::WriterOptions options;
    options.schema = rowType;
    options.memoryPool = rootPool_.get();
    auto writer = std::make_unique<dwrf::Writer>(std::move(sink), options);
    writer->write(data);
    writer->close();
  }

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCpuHiveId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
                  .endTableScan()
                  .singleAggregation({"k"}, {"max(ts)"})
                  .planNode();

  auto makeSplit = [&]() {
    return connector::hive::HiveConnectorSplitBuilder(filePath)
        .connectorId(kCpuHiveId)
        .fileFormat(dwio::common::FileFormat::DWRF)
        .build();
  };

  std::shared_ptr<Task> gpuTask;
  auto gpuResult =
      AssertQueryBuilder(plan)
          .connectorSessionProperty(
              kCpuHiveId,
              connector::hive::HiveConfig::kReadTimestampUnitSession,
              "9")
          .split(makeSplit())
          .copyResults(pool(), gpuTask);
  EXPECT_FALSE(wasCudfAggregationUsed(gpuTask));
  EXPECT_TRUE(wasDefaultHashAggregationUsed(gpuTask));

  cudf_velox::unregisterCudf();
  SCOPE_EXIT {
    cudf_velox::registerCudf();
  };
  auto cpuResult =
      AssertQueryBuilder(plan)
          .connectorSessionProperty(
              kCpuHiveId,
              connector::hive::HiveConfig::kReadTimestampUnitSession,
              "9")
          .split(makeSplit())
          .copyResults(pool());
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(ToCudfSelectionTest, timestampArrowStreamFallsBack) {
  auto rowType = ROW({"k", "ts"}, {BIGINT(), TIMESTAMP()});
  auto data = makeRowVector(
      {"k", "ts"},
      {makeFlatVector<int64_t>({1, 1, 2}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 123),
            Timestamp(1'700'000'000, 456),
            Timestamp(1'700'000'001, 789)})});

  auto makeArrowStream = [&]() {
    struct StreamState {
      memory::MemoryPool* pool;
      RowVectorPtr batch;
      bool emitted{false};
    };
    auto* state = new StreamState{pool(), data, false};
    auto stream = std::make_shared<ArrowArrayStream>();
    stream->private_data = state;
    stream->get_schema = [](ArrowArrayStream* s, ArrowSchema* out) -> int {
      auto* st = static_cast<StreamState*>(s->private_data);
      ArrowOptions opts{.timestampUnit = TimestampUnit::kNano};
      exportToArrow(
          BaseVector::create(st->batch->type(), 0, st->pool), *out, opts);
      return 0;
    };
    stream->get_next = [](ArrowArrayStream* s, ArrowArray* out) -> int {
      auto* st = static_cast<StreamState*>(s->private_data);
      if (!st->emitted) {
        st->emitted = true;
        ArrowOptions opts{.timestampUnit = TimestampUnit::kNano};
        exportToArrow(st->batch, *out, st->pool, opts);
      } else {
        out->release = nullptr;
      }
      return 0;
    };
    stream->get_last_error = [](ArrowArrayStream*) -> const char* {
      return nullptr;
    };
    stream->release = [](ArrowArrayStream* s) {
      delete static_cast<StreamState*>(s->private_data);
      s->private_data = nullptr;
      s->release = nullptr;
    };
    return stream;
  };

  auto buildPlan = [&]() {
    auto arrowNode = std::make_shared<core::ArrowStreamNode>(
        "arrow", rowType, makeArrowStream());
    return PlanBuilder(std::make_shared<core::PlanNodeIdGenerator>())
        .addNode([&](const core::PlanNodeId&, core::PlanNodePtr) {
          return arrowNode;
        })
        .singleAggregation({"k"}, {"max(ts)"})
        .planNode();
  };

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = AssertQueryBuilder(buildPlan()).copyResults(pool(), gpuTask);
  EXPECT_FALSE(wasCudfAggregationUsed(gpuTask));
  EXPECT_TRUE(wasDefaultHashAggregationUsed(gpuTask));

  cudf_velox::unregisterCudf();
  SCOPE_EXIT {
    cudf_velox::registerCudf();
  };
  auto cpuResult = AssertQueryBuilder(buildPlan()).copyResults(pool());
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(ToCudfSelectionTest, timestampFallbackDisabledFails) {
  auto input = makeRowVector(
      {"k", "ts"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 1), Timestamp(1'700'000'001, 2)})});
  auto plan = PlanBuilder()
                  .values({input})
                  .singleAggregation({"k"}, {"max(ts)"})
                  .planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan)
          .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, false)
          .copyResults(pool()),
      "Replacement with cuDF operator failed");
}

TEST_F(ToCudfSelectionTest, timestampFlatMapValuesFallsBack) {
  auto keys = makeFlatVector<StringView>({"a"});
  auto subMicroVals = makeFlatVector<Timestamp>(
      {Timestamp(1'700'000'000, 1), Timestamp(1'700'000'001, 2)});
  auto flatMap = std::make_shared<FlatMapVector>(
      pool(),
      MAP(VARCHAR(), TIMESTAMP()),
      nullptr,
      2,
      keys,
      std::vector<VectorPtr>{subMicroVals},
      std::vector<BufferPtr>{nullptr});
  auto input = makeRowVector(
      {"k", "m"}, {makeFlatVector<int64_t>({1, 2}), flatMap});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"k"})
                  .singleAggregation({"k"}, {"count(1)"})
                  .planNode();

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = AssertQueryBuilder(plan).copyResults(pool(), gpuTask);
  EXPECT_FALSE(wasCudfAggregationUsed(gpuTask));
  EXPECT_TRUE(wasDefaultHashAggregationUsed(gpuTask));

  cudf_velox::unregisterCudf();
  SCOPE_EXIT {
    cudf_velox::registerCudf();
  };
  auto cpuResult = AssertQueryBuilder(plan).copyResults(pool());
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(ToCudfSelectionTest, timestampSequenceValuesFallsBack) {
  auto seqValues = makeFlatVector<Timestamp>({Timestamp(1'700'000'000, 0)});
  auto seqLengths = AlignedBuffer::allocate<vector_size_t>(1, pool());
  seqLengths->asMutable<vector_size_t>()[0] = 2;
  auto seqTs = std::make_shared<SequenceVector<Timestamp>>(
      pool(), 2, seqValues, seqLengths);
  auto input = makeRowVector(
      {"k", "ts"}, {makeFlatVector<int64_t>({1, 2}), seqTs});

  // Project only the integer column; plan inspection walks Values and must
  // safely fall back to CPU rather than throwing in DecodedVector.
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"k + 1 AS k1"})
                  .planNode();

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = AssertQueryBuilder(plan).copyResults(pool(), gpuTask);
  EXPECT_FALSE(wasCudfFilterProjectUsed(gpuTask));
  EXPECT_TRUE(wasDefaultFilterProjectUsed(gpuTask));

  cudf_velox::unregisterCudf();
  SCOPE_EXIT {
    cudf_velox::registerCudf();
  };
  auto cpuResult = AssertQueryBuilder(plan).copyResults(pool());
  assertEqualResults({cpuResult}, {gpuResult});
}

} // namespace facebook::velox::exec::test
