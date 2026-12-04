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
#include <atomic>
#include <chrono>
#include <regex>
#include <utility>

#include <folly/ScopeGuard.h>
#include <gmock/gmock.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/common/testutil/TempFilePath.h"
#include "velox/exec/Cursor.h"
#include "velox/exec/DefaultOutputBufferManager.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/Spill.h"
#include "velox/exec/TableScanStatNames.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/TaskMonitor.h"
#include "velox/type/Type.h"

namespace facebook::velox::exec::test {
using namespace facebook::velox::common::testutil;

namespace {

// A split store with its own list of splits.
class ListSplitsStore : public SplitsStore {
 public:
  explicit ListSplitsStore(std::vector<Split> splits)
      : SplitsStore(/*remoteSplit=*/false), splits_(std::move(splits)) {}

  void requestBarrier(
      uint32_t /*numDrivers*/,
      std::vector<ContinuePromise>& /*promises*/) override {
    VELOX_UNSUPPORTED();
  }

  bool nextSplit(
      uint32_t /*driverId*/,
      int maxPreloadSplits,
      const ConnectorSplitPreloadFunc& preload,
      Split& split,
      ContinueFuture& /*future*/) override {
    if (next_ == splits_.size()) {
      split = Split();
      return true;
    }
    split = std::move(splits_[next_++]);
    if (next_ <= numPreloaded_) {
      untrackPreloadedSplit(split.connectorSplit);
    }
    // Preloads the next 'maxPreloadSplits' splits as the default store does.
    numPreloaded_ = std::max(numPreloaded_, next_);
    while (numPreloaded_ < splits_.size() &&
           numPreloaded_ < next_ + maxPreloadSplits) {
      preloadSplit(preload, splits_[numPreloaded_++].connectorSplit);
    }
    return true;
  }

  bool allSplitsConsumed() const override {
    return next_ == splits_.size();
  }

 private:
  std::vector<Split> splits_;
  size_t next_{0};
  // The splits before this have been preloaded or given out.
  size_t numPreloaded_{0};
};

} // namespace

class GroupedExecutionTest : public virtual HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
  }

  static void SetUpTestCase() {
    HiveConnectorTestBase::SetUpTestCase();
  }

  std::vector<RowVectorPtr> makeVectors(
      int32_t count,
      int32_t rowsPerVector,
      const RowTypePtr& rowType = nullptr) {
    auto inputType = rowType ? rowType : rowType_;
    return HiveConnectorTestBase::makeVectors(inputType, count, rowsPerVector);
  }

  exec::Split makeHiveSplitWithGroup(std::string path, int32_t group) {
    return exec::Split(makeHiveConnectorSplit(std::move(path)), group);
  }

  exec::Split makeHiveSplit(std::string path) {
    return exec::Split(makeHiveConnectorSplit(std::move(path)));
  }

  static core::PlanNodePtr tableScanNode(const RowTypePtr& outputType) {
    return PlanBuilder().tableScan(outputType).planNode();
  }

  static std::unordered_set<int32_t> getCompletedSplitGroups(
      const std::shared_ptr<exec::Task>& task) {
    return task->taskStats().completedSplitGroups;
  }

  static void waitForFinishedDrivers(
      const std::shared_ptr<exec::Task>& task,
      uint32_t n) {
    // Limit wait to 10 seconds.
    size_t iteration{0};
    while (task->numFinishedDrivers() < n and iteration < 100) {
      /* sleep override */
      usleep(100'000); // 0.1 second.
      ++iteration;
    }
    ASSERT_EQ(n, task->numFinishedDrivers());
  }

  // Holds the plan metadata and configuration shared by mixed grouped tests.
  struct MixedGroupedPlan {
    core::PlanFragment fragment;
    core::PlanNodeId probeScanId;
    core::PlanNodeId buildScanId;
    core::PlanNodePtr joinNode;
    std::unordered_map<std::string, std::string> configs;
  };

  // Creates a mixed grouped hash join plan and its shared spill configuration.
  MixedGroupedPlan makeMixedGroupedPlan(
      const RowTypePtr& probeType,
      const RowTypePtr& buildType,
      core::JoinType joinType,
      bool nullAware,
      const std::vector<std::string>& outputColumns,
      uint32_t numGroups) {
    MixedGroupedPlan mixedPlan;
    PlanBuilder planBuilder;
    mixedPlan.fragment = planBuilder.tableScan(probeType)
                             .capturePlanNodeId(mixedPlan.probeScanId)
                             .hashJoin(
                                 {"t0"},
                                 {"u0"},
                                 planBuilder.newPlan()
                                     .tableScan(buildType)
                                     .capturePlanNodeId(mixedPlan.buildScanId)
                                     .planNode(),
                                 "",
                                 outputColumns,
                                 joinType,
                                 nullAware)
                             .capturePlanNode(mixedPlan.joinNode)
                             .planFragment();
    mixedPlan.fragment.executionStrategy = core::ExecutionStrategy::kGrouped;
    mixedPlan.fragment.groupedExecutionLeafNodeIds = {mixedPlan.probeScanId};
    mixedPlan.fragment.numSplitGroups = numGroups;
    mixedPlan.configs = {
        {core::QueryConfig::kSpillEnabled, "true"},
        {core::QueryConfig::kJoinSpillEnabled, "true"},
        {core::QueryConfig::kMixedGroupedModeHashJoinSpillEnabled, "true"},
    };
    return mixedPlan;
  }

  // Creates a consumer that counts emitted rows.
  static Consumer rowCountingConsumer(std::atomic<uint64_t>& numRows) {
    return [&numRows](RowVectorPtr output, bool, ContinueFuture*) {
      if (output != nullptr) {
        numRows += output->size();
      }
      return BlockingReason::kNotBlocked;
    };
  }

  // Creates a task with the plan's shared spill configuration.
  std::pair<std::shared_ptr<Task>, std::shared_ptr<TempDirectoryPath>>
  createMixedGroupedTask(
      std::string taskId,
      const MixedGroupedPlan& mixedPlan,
      Consumer consumer) {
    auto queryCtx = core::QueryCtx::create(executor_.get());
    auto configs = mixedPlan.configs;
    queryCtx->testingOverrideConfigUnsafe(std::move(configs));
    auto spillDirectory = TempDirectoryPath::create();
    auto task = Task::create(
        std::move(taskId),
        mixedPlan.fragment,
        0,
        std::move(queryCtx),
        Task::ExecutionMode::kParallel,
        std::move(consumer),
        /*memoryArbitrationPriority=*/0,
        common::SpillDiskOptions{
            .spillDirPath = spillDirectory->getPath(),
            .spillDirCreated = true,
            .spillDirCreateCb = nullptr});
    return {std::move(task), std::move(spillDirectory)};
  }

  // Returns a query builder with grouped probe input and a shared build.
  AssertQueryBuilder mixedGroupedJoin(
      const std::vector<RowVectorPtr>& probeVectors,
      const std::vector<RowVectorPtr>& buildVectors,
      core::JoinType joinType,
      bool nullAware,
      const std::vector<std::string>& outputColumns,
      uint32_t numGroups) {
    auto probeFile = TempFilePath::create();
    writeToFile(probeFile->getPath(), probeVectors);
    auto buildFile = TempFilePath::create();
    writeToFile(buildFile->getPath(), buildVectors);
    joinFiles_.insert(joinFiles_.end(), {probeFile, buildFile});

    auto mixedPlan = makeMixedGroupedPlan(
        probeVectors.front()->rowType(),
        buildVectors.front()->rowType(),
        joinType,
        nullAware,
        outputColumns,
        numGroups);

    std::vector<RowVectorPtr> totalProbeVectors;
    std::vector<Split> probeSplits;
    for (uint32_t i = 0; i < numGroups; ++i) {
      totalProbeVectors.insert(
          totalProbeVectors.end(), probeVectors.begin(), probeVectors.end());
      probeSplits.push_back(makeHiveSplitWithGroup(probeFile->getPath(), i));
    }
    createDuckDbTable("t", totalProbeVectors);
    createDuckDbTable("u", buildVectors);

    AssertQueryBuilder builder(mixedPlan.fragment.planNode, duckDbQueryRunner_);
    builder.spillDirectory(joinSpillDirectory_->getPath())
        .configs(mixedPlan.configs)
        .splits(mixedPlan.probeScanId, std::move(probeSplits))
        .split(mixedPlan.buildScanId, makeHiveSplit(buildFile->getPath()))
        .executionStrategy(mixedPlan.fragment.executionStrategy)
        .groupedExecutionLeafNodeIds(
            mixedPlan.fragment.groupedExecutionLeafNodeIds)
        .numSplitGroups(mixedPlan.fragment.numSplitGroups)
        .numConcurrentSplitGroups(1);
    return builder;
  }

  // Keep input files alive while the returned query builders execute.
  std::vector<std::shared_ptr<TempFilePath>> joinFiles_;

  // Keep the spill directory alive while the returned query builders execute.
  std::shared_ptr<TempDirectoryPath> joinSpillDirectory_{
      TempDirectoryPath::create()};

  RowTypePtr rowType_{
      ROW({"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
          {BIGINT(),
           INTEGER(),
           SMALLINT(),
           REAL(),
           DOUBLE(),
           VARCHAR(),
           TINYINT()})};
};

// Here we test the grouped execution sanity checks.
TEST_F(GroupedExecutionTest, groupedExecutionErrors) {
  PlanBuilder builder;
  core::PlanNodeId tableScanNodeId;
  core::PlanNodeId projectNodeId;
  core::PlanNodeId localPartitionNodeId;
  core::PlanNodeId tableScanNodeId2;
  auto planFragment =
      builder.newPlan()
          .localPartitionRoundRobin(
              {builder.newPlan()
                   .tableScan(rowType_)
                   .capturePlanNodeId(tableScanNodeId)
                   .project({"c0", "c1", "c2", "c3", "c4", "c5"})
                   .capturePlanNodeId(projectNodeId)
                   .planNode(),
               builder.newPlan()
                   .tableScan(rowType_)
                   .capturePlanNodeId(tableScanNodeId2)
                   .project({"c0", "c1", "c2", "c3", "c4", "c5"})
                   .planNode()})
          .capturePlanNodeId(localPartitionNodeId)
          .partitionedOutput({}, 1, {"c0", "c1", "c2", "c3", "c4", "c5"})
          .planFragment();

  std::shared_ptr<core::QueryCtx> queryCtx;
  std::shared_ptr<exec::Task> task;
  planFragment.numSplitGroups = 10;

  // Check ungrouped execution with supplied leaf node ids.
  planFragment.executionStrategy = core::ExecutionStrategy::kUngrouped;
  planFragment.groupedExecutionLeafNodeIds.clear();
  planFragment.groupedExecutionLeafNodeIds.emplace(tableScanNodeId);
  queryCtx = core::QueryCtx::create(executor_.get());
  task = exec::Task::create(
      "0",
      planFragment,
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);
  VELOX_ASSERT_THROW(
      task->start(3, 1),
      "groupedExecutionLeafNodeIds must be empty in ungrouped execution mode");

  // Check grouped execution without supplied leaf node ids.
  planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
  planFragment.groupedExecutionLeafNodeIds.clear();
  queryCtx = core::QueryCtx::create(executor_.get());
  task = exec::Task::create(
      "0",
      planFragment,
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);
  VELOX_ASSERT_THROW(
      task->start(3, 1),
      "groupedExecutionLeafNodeIds must not be empty in "
      "grouped execution mode");

  // Check grouped execution with supplied non-leaf node id.
  planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
  planFragment.groupedExecutionLeafNodeIds.clear();
  planFragment.groupedExecutionLeafNodeIds.emplace(projectNodeId);
  queryCtx = core::QueryCtx::create(executor_.get());
  task = exec::Task::create(
      "0",
      planFragment,
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);
  VELOX_ASSERT_THROW(
      task->start(3, 1),
      fmt::format(
          "Grouped execution leaf node {} is not a leaf node in any pipeline",
          projectNodeId));

  // Check grouped execution with supplied leaf and non-leaf node ids.
  planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
  planFragment.groupedExecutionLeafNodeIds.clear();
  planFragment.groupedExecutionLeafNodeIds.emplace(tableScanNodeId);
  planFragment.groupedExecutionLeafNodeIds.emplace(projectNodeId);
  queryCtx = core::QueryCtx::create(executor_.get());
  task = exec::Task::create(
      "0",
      planFragment,
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);
  VELOX_ASSERT_THROW(
      task->start(3, 1),
      fmt::format(
          "Grouped execution leaf node {} is not a leaf node in any pipeline",
          projectNodeId));

  // Check grouped execution with supplied leaf node id for a non-source
  // pipeline.
  planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
  planFragment.groupedExecutionLeafNodeIds.clear();
  planFragment.groupedExecutionLeafNodeIds.emplace(localPartitionNodeId);
  queryCtx = core::QueryCtx::create(executor_.get());
  task = exec::Task::create(
      "0",
      planFragment,
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);
  VELOX_ASSERT_THROW(
      task->start(3, 1),
      fmt::format(
          "Grouped execution leaf node {} not found or it is not a leaf node",
          localPartitionNodeId));
}

// Here we test various aspects of grouped/bucketed execution involving
// output buffer and 3 pipelines.
TEST_F(GroupedExecutionTest, groupedExecutionWithOutputBuffer) {
  // Create source file - we will read from it in 6 splits.
  auto vectors = makeVectors(10, 1'000);
  auto filePath = writeToFile(vectors);

  // A chain of three pipelines separated by local exchange with the leaf one
  // having scan running grouped execution - this will make all three pipelines
  // running grouped execution.
  core::PlanNodeId tableScanNodeId;

  auto planFragment =
      PlanBuilder()
          .tableScan(rowType_)
          .capturePlanNodeId(tableScanNodeId)
          .project({"c3 as x", "c2 as y", "c1 as z", "c0 as w", "c4", "c5"})
          .localPartitionRoundRobinRow()
          .project({"w as c0", "z as c1", "y as c2", "x as c3", "c4", "c5"})
          .localPartitionRoundRobinRow()
          .partitionedOutput({}, 1, {"c0", "c1", "c2", "c3", "c4", "c5"})
          .planFragment();
  planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
  planFragment.groupedExecutionLeafNodeIds.emplace(tableScanNodeId);
  planFragment.numSplitGroups = 10;
  auto queryCtx = core::QueryCtx::create(executor_.get());
  auto task = exec::Task::create(
      "0",
      std::move(planFragment),
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);
  // 3 drivers max and 1 concurrent split group.
  task->start(3, 1);

  // All pipelines run grouped execution, so no drivers should be running.
  EXPECT_EQ(0, task->numRunningDrivers());

  // Add one split for group (8).
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 8));

  // Only one split group should be in the processing mode, so 9 drivers (3 per
  // pipeline).
  EXPECT_EQ(9, task->numRunningDrivers());
  EXPECT_EQ(std::unordered_set<int32_t>{}, getCompletedSplitGroups(task));

  // Add the rest of splits
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 1));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 5));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 8));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 5));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 8));

  // One split group should be in the processing mode, so 9 drivers.
  EXPECT_EQ(9, task->numRunningDrivers());
  EXPECT_EQ(std::unordered_set<int32_t>{}, getCompletedSplitGroups(task));

  // Finalize one split group (8) and wait until 3 drivers are finished.
  task->noMoreSplitsForGroup("0", 8);
  waitForFinishedDrivers(task, 9);
  // As one split group is finished, another one should kick in, so 3 drivers.
  EXPECT_EQ(9, task->numRunningDrivers());
  EXPECT_EQ(std::unordered_set<int32_t>({8}), getCompletedSplitGroups(task));

  // Finalize the second split group (1) and wait until 18 drivers are finished.
  task->noMoreSplitsForGroup("0", 1);
  waitForFinishedDrivers(task, 18);

  // As one split group is finished, another one should kick in, so 3 drivers.
  EXPECT_EQ(9, task->numRunningDrivers());
  EXPECT_EQ(std::unordered_set<int32_t>({1, 8}), getCompletedSplitGroups(task));

  // Finalize the third split group (5) and wait until 27 drivers are finished.
  task->noMoreSplitsForGroup("0", 5);
  waitForFinishedDrivers(task, 27);

  // No split groups should be processed at the moment, so 0 drivers.
  EXPECT_EQ(0, task->numRunningDrivers());
  EXPECT_EQ(
      std::unordered_set<int32_t>({1, 5, 8}), getCompletedSplitGroups(task));

  // Flag that we would have no more split groups.
  task->noMoreSplits("0");

  // 'Delete results' from output buffer triggers 'set all output consumed',
  // which should finish the task.
  auto outputBufferManager = exec::DefaultOutputBufferManager::getInstanceRef();
  outputBufferManager->deleteResults(task->taskId(), 0);

  // Task must be finished at this stage.
  EXPECT_EQ(exec::TaskState::kFinished, task->state());
  EXPECT_EQ(
      std::unordered_set<int32_t>({1, 5, 8}), getCompletedSplitGroups(task));

  // Check that stats are properly assembled.
  auto taskStats = task->taskStats();

  // Expect 9 drivers in total: 3 drivers x 3 groups.
  for (const auto& pipeStats : taskStats.pipelineStats) {
    for (const auto& opStats : pipeStats.operatorStats) {
      EXPECT_EQ(
          9,
          opStats.runtimeStats
              .find(std::string(OperatorStats::kRunningFinishWallNanos))
              ->second.count);
    }
  }

  // Check TableScan for total number of splits.
  EXPECT_EQ(6, taskStats.pipelineStats[2].operatorStats[0].numSplits);
  // Check FilterProject for total number of vectors/batches.
  EXPECT_EQ(18, taskStats.pipelineStats[1].operatorStats[1].inputVectors);
}

TEST_F(GroupedExecutionTest, hashJoinWithMixedGroupedExecution) {
  // Create source file for probe and build sides
  auto vectors = makeVectors(4, 20);
  auto filePath = writeToFile(vectors);

  struct TestData {
    enum class Mode { kGroupedMixed = 0, kGroupedUnmixed = 1, kUngrouped = 2 };
    Mode mode;
    core::JoinType joinType;
    bool supported;

    std::string modeToString(Mode mode) const {
      switch (mode) {
        case Mode::kGroupedMixed:
          return "GroupedMixed";
        case Mode::kGroupedUnmixed:
          return "GroupedUnmixed";
        case Mode::kUngrouped:
          return "Ungrouped";
      }
      return "Unknown";
    }

    std::string debugString() const {
      return fmt::format(
          "mode {}, joinType {}, supported {}",
          modeToString(mode),
          core::JoinTypeName::toName(joinType),
          supported);
    }
  };

  std::vector<TestData> testSettings = {
      {TestData::Mode::kGroupedMixed, core::JoinType::kRight, false},
      {TestData::Mode::kGroupedMixed, core::JoinType::kFull, false},
      {TestData::Mode::kGroupedMixed, core::JoinType::kRightSemiFilter, false},
      {TestData::Mode::kGroupedMixed, core::JoinType::kRightSemiProject, false},
      {TestData::Mode::kGroupedMixed, core::JoinType::kInner, true},
      {TestData::Mode::kGroupedMixed, core::JoinType::kLeft, true},
      {TestData::Mode::kGroupedMixed, core::JoinType::kLeftSemiFilter, true},
      {TestData::Mode::kGroupedMixed, core::JoinType::kLeftSemiProject, true},
      {TestData::Mode::kGroupedMixed, core::JoinType::kAnti, true},

      {TestData::Mode::kGroupedUnmixed, core::JoinType::kRight, true},
      {TestData::Mode::kGroupedUnmixed, core::JoinType::kFull, true},
      {TestData::Mode::kGroupedUnmixed, core::JoinType::kRightSemiFilter, true},
      {TestData::Mode::kGroupedUnmixed,
       core::JoinType::kRightSemiProject,
       true},
      {TestData::Mode::kGroupedUnmixed, core::JoinType::kInner, true},
      {TestData::Mode::kGroupedUnmixed, core::JoinType::kLeft, true},
      {TestData::Mode::kGroupedUnmixed, core::JoinType::kLeftSemiFilter, true},
      {TestData::Mode::kGroupedUnmixed, core::JoinType::kLeftSemiProject, true},
      {TestData::Mode::kGroupedUnmixed, core::JoinType::kAnti, true},

      {TestData::Mode::kUngrouped, core::JoinType::kRight, true},
      {TestData::Mode::kUngrouped, core::JoinType::kFull, true},
      {TestData::Mode::kUngrouped, core::JoinType::kRightSemiFilter, true},
      {TestData::Mode::kUngrouped, core::JoinType::kRightSemiProject, true},
      {TestData::Mode::kUngrouped, core::JoinType::kInner, true},
      {TestData::Mode::kUngrouped, core::JoinType::kLeft, true},
      {TestData::Mode::kUngrouped, core::JoinType::kLeftSemiFilter, true},
      {TestData::Mode::kUngrouped, core::JoinType::kLeftSemiProject, true},
      {TestData::Mode::kUngrouped, core::JoinType::kAnti, true},
  };

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    PlanBuilder builder(pool_.get());
    core::PlanNodeId probeScanNodeId;
    core::PlanNodeId buildScanNodeId;

    std::vector<std::string> outputProjection;
    if (testData.joinType == core::JoinType::kRightSemiProject) {
      outputProjection = {"u1", "match"};
    } else if (testData.joinType == core::JoinType::kRightSemiFilter) {
      outputProjection = {"u1"};
    } else if (testData.joinType == core::JoinType::kLeftSemiProject) {
      outputProjection = {"t1", "match"};
    } else if (
        testData.joinType == core::JoinType::kLeftSemiFilter ||
        testData.joinType == core::JoinType::kAnti) {
      outputProjection = {"t1"};
    } else {
      outputProjection = {"t1", "u1"};
    }

    auto planBuilder = builder.newPlan();
    planBuilder.tableScan(rowType_)
        .capturePlanNodeId(probeScanNodeId)
        .project({"c0 as t0", "c1 as t1"});

    // Create a plan with hash join where probe side is grouped but build side
    // is ungrouped
    auto planFragment = planBuilder
                            .hashJoin(
                                "t0 = u0",
                                builder.newPlan()
                                    .tableScan(rowType_)
                                    .capturePlanNodeId(buildScanNodeId)
                                    .project({"c0 as u0", "c1 as u1"})
                                    .planNode(),
                                outputProjection,
                                testData.joinType)
                            .partitionedOutput({}, 1, outputProjection)
                            .planFragment();

    // Set up grouped execution but only for probe side
    if (testData.mode == TestData::Mode::kGroupedMixed) {
      planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
      planFragment.groupedExecutionLeafNodeIds.emplace(probeScanNodeId);
      planFragment.numSplitGroups = 2;
    } else if (testData.mode == TestData::Mode::kGroupedUnmixed) {
      planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
      planFragment.groupedExecutionLeafNodeIds.emplace(probeScanNodeId);
      planFragment.groupedExecutionLeafNodeIds.emplace(buildScanNodeId);
      planFragment.numSplitGroups = 2;
    }

    auto queryCtx = core::QueryCtx::create(executor_.get());
    {
      auto task = exec::Task::create(
          "0",
          std::move(planFragment),
          0,
          std::move(queryCtx),
          Task::ExecutionMode::kParallel);

      if (!testData.supported) {
        VELOX_ASSERT_THROW(
            task->start(3, 1),
            fmt::format(
                "Hash join currently does not support mixed grouped execution for join type {}",
                core::JoinTypeName::toName(testData.joinType)));
        continue;
      }

      task->start(3, 1);
      if (testData.mode == TestData::Mode::kGroupedMixed) {
        task->addSplit(buildScanNodeId, makeHiveSplit(filePath->getPath()));
        task->addSplit(
            probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 0));
        task->addSplit(
            probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 1));

        // Signal no more splits for both sources
        task->noMoreSplits(buildScanNodeId);
        task->noMoreSplitsForGroup(probeScanNodeId, 0);
        task->noMoreSplitsForGroup(probeScanNodeId, 1);
        task->noMoreSplits(probeScanNodeId);
      } else if (testData.mode == TestData::Mode::kGroupedUnmixed) {
        task->addSplit(
            buildScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 0));
        task->addSplit(
            buildScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 1));
        task->addSplit(
            probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 0));
        task->addSplit(
            probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 1));

        // Signal no more splits for both sources
        task->noMoreSplitsForGroup(buildScanNodeId, 0);
        task->noMoreSplitsForGroup(buildScanNodeId, 1);
        task->noMoreSplits(buildScanNodeId);
        task->noMoreSplitsForGroup(probeScanNodeId, 0);
        task->noMoreSplitsForGroup(probeScanNodeId, 1);
        task->noMoreSplits(probeScanNodeId);
      } else {
        task->addSplit(buildScanNodeId, makeHiveSplit(filePath->getPath()));
        task->addSplit(probeScanNodeId, makeHiveSplit(filePath->getPath()));
        task->noMoreSplits(buildScanNodeId);
        task->noMoreSplits(probeScanNodeId);
      }

      auto outputBufferManager =
          exec::DefaultOutputBufferManager::getInstanceRef();
      outputBufferManager->deleteResults(task->taskId(), 0);

      TaskMonitor::waitForCompletion(*task);
      // Task must be finished at this stage.
      ASSERT_EQ(task->state(), exec::TaskState::kFinished);
    }
    TaskMonitor::waitForAllTasksDeleted();
  }
}

TEST_F(GroupedExecutionTest, hashJoinWithMixedGroupedExecutionWithSpill) {
  auto probeVectors = makeVectors(12, 20, ROW({"t0", "t1"}, BIGINT()));
  auto buildVectors = makeVectors(4, 20, ROW({"u0", "u1"}, BIGINT()));

  for (const bool triggerSpill : {false, true}) {
    TestScopedSpillInjection spillInjection(triggerSpill ? 100 : 0);
    mixedGroupedJoin(
        probeVectors,
        buildVectors,
        core::JoinType::kInner,
        /*nullAware=*/false,
        {"t1", "u1"},
        /*numGroups=*/3)
        .assertResults("SELECT t.t1, u.u1 FROM t, u WHERE t.t0 = u.u0");
  }
}

TEST_F(GroupedExecutionTest, mixedGroupedNullAwareAntiJoin) {
  auto probe = makeNamedRowVector({{"t0", makeFlatVector<int64_t>({1})}});
  auto build = makeNamedRowVector(
      {{"u0", makeNullableFlatVector<int64_t>({std::nullopt})}});

  mixedGroupedJoin(
      {probe},
      {build},
      core::JoinType::kAnti,
      /*nullAware=*/true,
      {"t0"},
      /*numGroups=*/2)
      .assertResults("SELECT t0 FROM t WHERE t0 NOT IN (SELECT u0 FROM u)");
}

TEST_F(GroupedExecutionTest, mixedGroupedEmptyBuild) {
  auto probe = makeNamedRowVector({{"t0", makeFlatVector<int64_t>({1})}});
  auto build = makeNamedRowVector({{"u0", makeFlatVector<int64_t>({})}});

  mixedGroupedJoin(
      {probe},
      {build},
      core::JoinType::kInner,
      /*nullAware=*/false,
      {"t0"},
      /*numGroups=*/2)
      .config(core::QueryConfig::kHashProbeFinishEarlyOnEmptyBuild, true)
      .assertResults("SELECT t0 FROM t, u WHERE t0 = u0");
}

TEST_F(GroupedExecutionTest, mixedGroupedNoProbeGroups) {
  auto build = makeNamedRowVector({{"u0", makeFlatVector<int64_t>({1})}});
  auto buildFile = writeToFile(build);
  auto mixedPlan = makeMixedGroupedPlan(
      ROW("t0", BIGINT()),
      build->rowType(),
      core::JoinType::kInner,
      /*nullAware=*/false,
      {"t0"},
      /*numGroups=*/1);
  std::atomic<uint64_t> numRows{0};
  auto consumer = rowCountingConsumer(numRows);
  auto [task, spillDirectory] =
      createMixedGroupedTask("no-probe-groups", mixedPlan, consumer);
  SCOPE_EXIT {
    task->requestCancel().wait();
  };

  constexpr uint32_t kNumDrivers = 1;
  // Complete split delivery before startup, with no probe groups to schedule.
  task->addSplit(mixedPlan.buildScanId, makeHiveSplit(buildFile->getPath()));
  task->noMoreSplits(mixedPlan.buildScanId);
  task->noMoreSplits(mixedPlan.probeScanId);
  ASSERT_EQ(task->state(), TaskState::kRunning);
  task->start(kNumDrivers, 1);
  EXPECT_TRUE(TaskMonitor::waitForCompletion(*task, 2'000'000))
      << task->toString();
  EXPECT_EQ(numRows.load(), 0);
  EXPECT_EQ(task->numFinishedDrivers(), kNumDrivers);
  EXPECT_THAT(getCompletedSplitGroups(task), testing::IsEmpty());
}

TEST_F(GroupedExecutionTest, mixedGroupedDelayedNoMoreSplits) {
  auto probe = makeNamedRowVector({{"t0", makeFlatVector<int64_t>({1})}});
  auto build = makeNamedRowVector({{"u0", makeFlatVector<int64_t>({1})}});
  auto probeFile = writeToFile(probe);
  auto buildFile = writeToFile(build);
  constexpr uint32_t kNumGroups = 2;
  constexpr uint32_t kNumDrivers = 2;
  auto mixedPlan = makeMixedGroupedPlan(
      probe->rowType(),
      build->rowType(),
      core::JoinType::kInner,
      /*nullAware=*/false,
      {"t0"},
      kNumGroups);

  for (const bool triggerSpill : {false, true}) {
    SCOPED_TRACE(triggerSpill);
    std::atomic<uint64_t> numRows{0};
    auto consumer = rowCountingConsumer(numRows);
    TestScopedSpillInjection spillInjection(triggerSpill ? 100 : 0);
    auto [task, spillDirectory] =
        createMixedGroupedTask("delayed-no-more-splits", mixedPlan, consumer);
    SCOPE_EXIT {
      task->requestCancel().wait();
    };

    task->start(kNumDrivers, 1);
    task->addSplit(mixedPlan.buildScanId, makeHiveSplit(buildFile->getPath()));
    task->noMoreSplits(mixedPlan.buildScanId);
    for (uint32_t groupId = 0; groupId < kNumGroups; ++groupId) {
      task->addSplit(
          mixedPlan.probeScanId,
          makeHiveSplitWithGroup(probeFile->getPath(), groupId));
      task->noMoreSplitsForGroup(mixedPlan.probeScanId, groupId);
      waitForFinishedDrivers(task, (groupId + 1) * kNumDrivers);
      ASSERT_EQ(task->state(), TaskState::kRunning);
    }
    ASSERT_EQ(getCompletedSplitGroups(task).size(), kNumGroups);
    EXPECT_EQ(numRows.load(), kNumGroups);

    // Deliver the final source notification after all groups have finished.
    task->noMoreSplits(mixedPlan.probeScanId);
    EXPECT_TRUE(TaskMonitor::waitForCompletion(*task, 2'000'000))
        << task->toString();
    const auto planStats = exec::toPlanStats(task->taskStats());
    EXPECT_EQ(
        planStats.at(mixedPlan.joinNode->id()).spilledBytes > 0, triggerSpill);
  }
}

DEBUG_ONLY_TEST_F(
    GroupedExecutionTest,
    groupedExecutionWithHashJoinSpillCheck) {
  // Create source file to read as split input.
  auto vectors = makeVectors(24, 20);
  auto filePath = writeToFile(vectors);

  const int numDriversPerGroup{3};

  struct {
    bool enableSpill;
    bool mixedExecutionMode;
    int groupConcurrency;
    int expectedNumDrivers;
    bool expectedSpill;

    std::string debugString() const {
      return fmt::format(
          "enableSpill {}, mixedExecutionMode {}, groupConcurrency {}, expectedNumDrivers {}, expectedSpill {}",
          enableSpill,
          mixedExecutionMode,
          groupConcurrency,
          expectedNumDrivers,
          groupConcurrency,
          expectedSpill);
    }
  } testSettings[] = {
      {false, false, 1, 12, false},
      {false, true, 1, 9, false},
      {true, false, 1, 12, true},
      {true, true, 1, 9, true},
      {false, false, 2, 12, false},
      {false, true, 2, 9, false},
      {true, false, 2, 12, true},
      {true, true, 2, 9, false}};

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());

    PlanBuilder builder(pool_.get());
    core::PlanNodeId probeScanNodeId;
    core::PlanNodeId buildScanNodeId;

    auto planBuilder = builder.newPlan();
    planBuilder.tableScan(rowType_)
        .capturePlanNodeId(probeScanNodeId)
        .project({"c0 as x"});
    // Hash join.
    core::PlanNodePtr joinNode;
    auto planFragment = planBuilder
                            .hashJoin(
                                "x = y",
                                builder.newPlan()
                                    .tableScan(rowType_, {"c0 > 0"})
                                    .capturePlanNodeId(buildScanNodeId)
                                    .project({"c0 as y"})
                                    .planNode(),
                                {"x", "y"})
                            .capturePlanNode(joinNode)
                            .partitionedOutput({}, 1, {"x", "y"})
                            .planFragment();

    planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
    planFragment.groupedExecutionLeafNodeIds.emplace(probeScanNodeId);
    if (!testData.mixedExecutionMode) {
      planFragment.groupedExecutionLeafNodeIds.emplace(buildScanNodeId);
    }
    planFragment.numSplitGroups = 2;

    auto queryCtx = core::QueryCtx::create(executor_.get());
    if (testData.enableSpill) {
      std::unordered_map<std::string, std::string> configs;
      configs.emplace(core::QueryConfig::kSpillEnabled, "true");
      configs.emplace(core::QueryConfig::kJoinSpillEnabled, "true");
      configs.emplace(
          core::QueryConfig::kMixedGroupedModeHashJoinSpillEnabled, "true");
      queryCtx->testingOverrideConfigUnsafe(std::move(configs));
    }

    SCOPED_TESTVALUE_SET(
        "facebook::velox::exec::Driver::runInternal::noMoreInput",
        std::function<void(Operator*)>([&](Operator* op) {
          if (op->operatorType() == "HashProbe") {
            ASSERT_NE(op->splitGroupId(), kUngroupedGroupId);
            const int pipelineId = op->operatorCtx()->driverCtx()->pipelineId;
            const auto peerOps =
                op->operatorCtx()->task()->findPeerOperators(pipelineId, op);
            ASSERT_LE(peerOps.size(), numDriversPerGroup);
          }
          if (op->operatorType() != "HashBuild") {
            return;
          }
          if (testData.mixedExecutionMode) {
            ASSERT_EQ(op->splitGroupId(), kUngroupedGroupId);
          } else {
            ASSERT_NE(op->splitGroupId(), kUngroupedGroupId);
          }
          const int pipelineId = op->operatorCtx()->driverCtx()->pipelineId;
          const auto peerOps =
              op->operatorCtx()->task()->findPeerOperators(pipelineId, op);
          ASSERT_LE(peerOps.size(), numDriversPerGroup);

          ASSERT_EQ(op->canReclaim(), testData.expectedSpill);
          if (testData.enableSpill) {
            memory::testingRunArbitration(op->pool());
          }
        }));

    const auto spillDirectory = TempDirectoryPath::create();
    std::optional<common::SpillDiskOptions> spillOpts;
    if (testData.enableSpill) {
      spillOpts = common::SpillDiskOptions{
          .spillDirPath = spillDirectory->getPath(),
          .spillDirCreated = true,
          .spillDirCreateCb = nullptr};
    }

    auto task = exec::Task::create(
        "0",
        std::move(planFragment),
        0,
        std::move(queryCtx),
        Task::ExecutionMode::kParallel,
        /*consumer=*/Consumer{},
        /*memoryArbitrationPriority=*/0,
        spillOpts,
        /*onError=*/nullptr);

    // 'numDriversPerGroup' drivers max to execute one group at a time.
    task->start(numDriversPerGroup, testData.groupConcurrency);
    ASSERT_EQ(
        task->hasMixedExecutionGroupJoin(
            dynamic_cast<const core::HashJoinNode*>(joinNode.get())),
        testData.mixedExecutionMode);

    // Add split(s) to the build scan.
    if (testData.mixedExecutionMode) {
      task->addSplit(buildScanNodeId, makeHiveSplit(filePath->getPath()));
    } else {
      task->addSplit(
          buildScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 0));
      task->addSplit(
          buildScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 1));
    }
    // Add one split for probe split group (0).
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 0));
    // Add one split for probe split group (1).
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 1));

    // Finalize the build split(s).
    if (testData.mixedExecutionMode) {
      task->noMoreSplits(buildScanNodeId);
    } else {
      task->noMoreSplitsForGroup(buildScanNodeId, 0);
      task->noMoreSplitsForGroup(buildScanNodeId, 1);
      task->noMoreSplits(buildScanNodeId);
    }
    // Finalize probe split groups.
    task->noMoreSplitsForGroup(probeScanNodeId, 0);
    task->noMoreSplitsForGroup(probeScanNodeId, 1);
    task->noMoreSplits(probeScanNodeId);

    auto outputBufferManager =
        exec::DefaultOutputBufferManager::getInstanceRef();
    bool outputConsumed{false};
    if (testData.mixedExecutionMode && testData.enableSpill &&
        testData.groupConcurrency == 1) {
      // Task termination releases the shared build drivers. Keep the task
      // alive until partitioned output is drained.
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds{10};
      while (task->taskStats().completedSplitGroups.size() < 2 &&
             std::chrono::steady_clock::now() < deadline) {
        usleep(100'000);
      }
      ASSERT_EQ(task->taskStats().completedSplitGroups.size(), 2);
      ASSERT_EQ(task->state(), exec::TaskState::kRunning);
      outputBufferManager->deleteResults(task->taskId(), 0);
      outputConsumed = true;
    }

    waitForFinishedDrivers(task, testData.expectedNumDrivers);

    // 'Delete results' from output buffer triggers 'set all output consumed',
    // which should finish the task.
    if (!outputConsumed) {
      outputBufferManager->deleteResults(task->taskId(), 0);
    }

    // Task must be finished at this stage.
    ASSERT_EQ(task->state(), exec::TaskState::kFinished);

    const auto planStats =
        exec::PlanNodeStats::extract(task->taskStats(), joinNode->id());
    if (testData.expectedSpill) {
      ASSERT_GT(planStats.spilledBytes, 0);
    } else {
      ASSERT_EQ(planStats.spilledBytes, 0);
    }
  }
}

DEBUG_ONLY_TEST_F(
    GroupedExecutionTest,
    mixedGroupedExecutionHashJoinSpillDelayedTermination) {
  // Create source file to read as split input.
  auto vectors = makeVectors(24, 20);
  auto filePath = writeToFile(vectors);

  const uint32_t numDriversPerGroup{3};
  const uint32_t numGroups{2};

  PlanBuilder builder(pool_.get());
  core::PlanNodeId probeScanNodeId;
  core::PlanNodeId buildScanNodeId;

  auto planBuilder = builder.newPlan();
  planBuilder.tableScan(rowType_)
      .capturePlanNodeId(probeScanNodeId)
      .project({"c0 as x"});

  // Hash join.
  core::PlanNodePtr joinNode;
  auto planFragment = planBuilder
                          .hashJoin(
                              "x = y",
                              builder.newPlan()
                                  .tableScan(rowType_, {"c0 > 0"})
                                  .capturePlanNodeId(buildScanNodeId)
                                  .project({"c0 as y"})
                                  .planNode(),
                              {"x", "y"})
                          .capturePlanNode(joinNode)
                          .partitionedOutput({}, 1, {"x", "y"})
                          .planFragment();

  planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
  planFragment.groupedExecutionLeafNodeIds.emplace(probeScanNodeId);
  planFragment.numSplitGroups = numGroups;

  auto queryCtx = core::QueryCtx::create(executor_.get());

  std::unordered_map<std::string, std::string> configs;
  configs.emplace(core::QueryConfig::kSpillEnabled, "true");
  configs.emplace(core::QueryConfig::kJoinSpillEnabled, "true");
  configs.emplace(
      core::QueryConfig::kMixedGroupedModeHashJoinSpillEnabled, "true");
  queryCtx->testingOverrideConfigUnsafe(std::move(configs));

  SCOPED_TESTVALUE_SET(
      "facebook::velox::exec::Driver::runInternal::noMoreInput",
      std::function<void(Operator*)>([&](Operator* op) {
        if (op->operatorType() == "HashProbe") {
          ASSERT_NE(op->splitGroupId(), kUngroupedGroupId);
          const int pipelineId = op->operatorCtx()->driverCtx()->pipelineId;
          const auto peerOps =
              op->operatorCtx()->task()->findPeerOperators(pipelineId, op);
          ASSERT_LE(peerOps.size(), numDriversPerGroup);
        }
        if (op->operatorType() != "HashBuild") {
          return;
        }

        ASSERT_EQ(op->splitGroupId(), kUngroupedGroupId);
        const int pipelineId = op->operatorCtx()->driverCtx()->pipelineId;
        const auto peerOps =
            op->operatorCtx()->task()->findPeerOperators(pipelineId, op);
        ASSERT_LE(peerOps.size(), numDriversPerGroup);

        ASSERT_EQ(op->canReclaim(), true);

        memory::testingRunArbitration(op->pool());
      }));

  const auto spillDirectory = TempDirectoryPath::create();
  common::SpillDiskOptions spillOpts{
      .spillDirPath = spillDirectory->getPath(),
      .spillDirCreated = true,
      .spillDirCreateCb = nullptr};

  auto task = exec::Task::create(
      "0",
      std::move(planFragment),
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel,
      Consumer{},
      /*memoryArbitrationPriority=*/0,
      spillOpts);

  // 'numDriversPerGroup' drivers max to execute one group at a time.
  task->start(numDriversPerGroup, 1);
  ASSERT_EQ(
      task->hasMixedExecutionGroupJoin(
          dynamic_cast<const core::HashJoinNode*>(joinNode.get())),
      true);

  // Add split to both build and probe scans.
  task->addSplit(buildScanNodeId, makeHiveSplit(filePath->getPath()));
  for (auto i = 0; i < numGroups; ++i) {
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), i));
  }

  // Finalize all groups except for the last probe group.
  task->noMoreSplits(buildScanNodeId);
  for (auto i = 0; i < numGroups - 1; ++i) {
    task->noMoreSplitsForGroup(probeScanNodeId, i);
  }

  // Total drivers should be numDriversPerGroup * (numGroups + 1), but since
  // probe does not receive termination signal, it cannot signal the build
  // side to finish. we expect only build's numDriversPerGroup finished.
  waitForFinishedDrivers(task, numDriversPerGroup);

  // 'Delete results' from output buffer triggers 'set all output consumed',
  // which should finish the task.
  auto outputBufferManager = exec::DefaultOutputBufferManager::getInstanceRef();
  outputBufferManager->deleteResults(task->taskId(), 0);

  // Task is at running state because the build side is lingering.
  ASSERT_EQ(task->state(), exec::TaskState::kRunning);

  const auto planStats =
      exec::PlanNodeStats::extract(task->taskStats(), joinNode->id());
  ASSERT_GT(planStats.spilledBytes, 0);

  // Finalize the last probe split.
  task->noMoreSplitsForGroup(probeScanNodeId, numGroups - 1);
  task->noMoreSplits(probeScanNodeId);

  waitForFinishedDrivers(task, numDriversPerGroup * (numGroups + 1));
}

// Here we test various aspects of grouped/bucketed execution involving
// output buffer and 3 pipelines.
TEST_F(GroupedExecutionTest, groupedExecutionWithHashAndNestedLoopJoin) {
  // Create source file - we will read from it in 6 splits.
  auto vectors = makeVectors(4, 20);
  auto filePath = writeToFile(vectors);

  // Run the test twice - for Hash and Cross Join.
  for (size_t i = 0; i < 2; ++i) {
    PlanBuilder builder(pool_.get());
    core::PlanNodeId probeScanNodeId;
    core::PlanNodeId buildScanNodeId;

    auto planBuilder = builder.newPlan();
    planBuilder.tableScan(rowType_)
        .capturePlanNodeId(probeScanNodeId)
        .project({"c3 as x", "c2 as y", "c1 as z", "c0 as w", "c4", "c5"});
    // Hash or Nested Loop join.
    core::PlanNodeId joinNodeId;
    if (i == 0) {
      planBuilder
          .hashJoin(
              "w = r",
              builder.newPlan()
                  .tableScan(rowType_, {"c0 > 0"})
                  .capturePlanNodeId(buildScanNodeId)
                  .project({"c0 as r"})
                  .planNode(),
              {"x", "y", "z", "w", "c4", "c5"})
          .capturePlanNodeId(joinNodeId)
          .localPartitionRoundRobinRow()
          .project({"w as c0", "z as c1", "y as c2", "x as c3", "c4", "c5"})
          .planNode();
    } else {
      planBuilder
          .nestedLoopJoin(
              builder.newPlan()
                  .tableScan(rowType_, {"c0 > 0"})
                  .capturePlanNodeId(buildScanNodeId)
                  .project({"c0 as r"})
                  .planNode(),
              {"x", "y", "z", "r", "c4", "c5"})
          .localPartitionRoundRobinRow()
          .project({"r as c0", "z as c1", "y as c2", "x as c3", "c4", "c5"})
          .planNode();
    }
    auto planFragment =
        planBuilder.localPartitionRoundRobinRow()
            .partitionedOutput({}, 1, {"c0", "c1", "c2", "c3", "c4", "c5"})
            .planFragment();

    planFragment.executionStrategy = core::ExecutionStrategy::kGrouped;
    planFragment.groupedExecutionLeafNodeIds.emplace(probeScanNodeId);
    planFragment.numSplitGroups = 10;
    auto queryCtx = core::QueryCtx::create(executor_.get());
    auto task = exec::Task::create(
        "0",
        std::move(planFragment),
        0,
        std::move(queryCtx),
        Task::ExecutionMode::kParallel);
    // 3 drivers max and 1 concurrent split group.
    task->start(3, 1);

    // Build pipeline runs ungrouped execution, so it should have drivers
    // running.
    EXPECT_EQ(3, task->numRunningDrivers());

    // Add single split to the build scan.
    task->addSplit(buildScanNodeId, makeHiveSplit(filePath->getPath()));

    // Add one split for group (8).
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 8));

    // Only one split group should be in the processing mode, so 9 drivers (3
    // per pipeline) grouped + 3 ungrouped.
    EXPECT_EQ(3 + 9, task->numRunningDrivers());
    EXPECT_EQ(std::unordered_set<int32_t>{}, getCompletedSplitGroups(task));

    // Add the rest of splits
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 1));
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 5));
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 8));
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 5));
    task->addSplit(
        probeScanNodeId, makeHiveSplitWithGroup(filePath->getPath(), 8));

    // One split group should be in the processing mode, so 9 drivers (3 per
    // pipeline) grouped + 3 ungrouped.
    EXPECT_EQ(3 + 9, task->numRunningDrivers());
    EXPECT_EQ(std::unordered_set<int32_t>{}, getCompletedSplitGroups(task));

    // Finalize the build splits.
    task->noMoreSplits(buildScanNodeId);
    // Wait till the build is finished and check drivers and splits again.
    waitForFinishedDrivers(task, 3);
    // One split group should be in the processing mode, so 9 drivers.
    EXPECT_EQ(9, task->numRunningDrivers());
    EXPECT_EQ(std::unordered_set<int32_t>{}, getCompletedSplitGroups(task));

    // Finalize one split group (8) and wait until 3 drivers are finished.
    task->noMoreSplitsForGroup(probeScanNodeId, 8);
    waitForFinishedDrivers(task, 3 + 9);
    // As one split group is finished, another one should kick in, so 9
    // drivers.
    EXPECT_EQ(9, task->numRunningDrivers());
    EXPECT_EQ(std::unordered_set<int32_t>({8}), getCompletedSplitGroups(task));

    // Finalize the second split group (1) and wait until 18 drivers are
    // finished.
    task->noMoreSplitsForGroup(probeScanNodeId, 1);
    waitForFinishedDrivers(task, 3 + 18);

    // As one split group is finished, another one should kick in, so 9
    // drivers.
    EXPECT_EQ(9, task->numRunningDrivers());
    EXPECT_EQ(
        std::unordered_set<int32_t>({1, 8}), getCompletedSplitGroups(task));

    // Finalize the third split group (5) and wait until 27 drivers are
    // finished.
    task->noMoreSplitsForGroup(probeScanNodeId, 5);
    waitForFinishedDrivers(task, 3 + 27);

    // No split groups should be processed at the moment, so 0 drivers.
    EXPECT_EQ(0, task->numRunningDrivers());
    EXPECT_EQ(
        std::unordered_set<int32_t>({1, 5, 8}), getCompletedSplitGroups(task));

    // Flag that we would have no more split groups.
    task->noMoreSplits(probeScanNodeId);

    // 'Delete results' from output buffer triggers 'set all output consumed',
    // which should finish the task.
    auto outputBufferManager =
        exec::DefaultOutputBufferManager::getInstanceRef();
    outputBufferManager->deleteResults(task->taskId(), 0);

    // Task must be finished at this stage.
    EXPECT_EQ(exec::TaskState::kFinished, task->state());
    EXPECT_EQ(
        std::unordered_set<int32_t>({1, 5, 8}), getCompletedSplitGroups(task));
    if (i == 0) {
      // Check each split group has a separate hash join node pool.
      const std::unordered_set<int32_t> expectedSplitGroupIds({1, 5, 8});
      int numSplitGroupJoinNodes{0};
      task->pool()->visitChildren([&](memory::MemoryPool* childPool) -> bool {
        if (childPool->name().starts_with(
                fmt::format("node.{}[", joinNodeId))) {
          ++numSplitGroupJoinNodes;
          std::vector<std::string> parts;
          folly::split(".", childPool->name(), parts);
          const std::string name = parts[1];
          parts.clear();
          folly::split("[", name, parts);
          const std::string splitGroupIdStr =
              parts[1].substr(0, parts[1].size() - 1);
          EXPECT_TRUE(
              expectedSplitGroupIds.count(atoi(splitGroupIdStr.c_str())))
              << splitGroupIdStr;
        }
        return true;
      });
      ASSERT_EQ(numSplitGroupJoinNodes, expectedSplitGroupIds.size());
    }
  }
}

// Here we test various aspects of grouped/bucketed execution.
TEST_F(GroupedExecutionTest, groupedExecution) {
  // Create source file - we will read from it in 6 splits.
  const size_t numSplits{6};
  auto vectors = makeVectors(10, 1'000);
  auto filePath = writeToFile(vectors);

  CursorParameters params;
  params.planNode = tableScanNode(ROW({}, {}));
  params.maxDrivers = 2;
  // We will have 10 split groups 'in total', but our task will only handle
  // three of them: 1, 5 and 8.
  // Split 0 is from split group 1.
  // Splits 1 and 2 are from split group 5.
  // Splits 3, 4 and 5 are from split group 8.
  params.executionStrategy = core::ExecutionStrategy::kGrouped;
  params.groupedExecutionLeafNodeIds.emplace(params.planNode->id());
  params.numSplitGroups = 3;
  params.numConcurrentSplitGroups = 2;

  // Create the cursor with the task underneath. It is not started yet.
  auto cursor = TaskCursor::create(params);
  auto task = cursor->task();

  // Add one splits before start to ensure we can handle such cases.
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 8));

  // Start task now.
  cursor->start();

  // Only one split group should be in the processing mode, so 2 drivers.
  EXPECT_EQ(2, task->numRunningDrivers());
  EXPECT_EQ(std::unordered_set<int32_t>{}, getCompletedSplitGroups(task));

  // Add the rest of splits
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 1));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 5));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 8));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 5));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 8));

  // Only two split groups should be in the processing mode, so 4 drivers.
  EXPECT_EQ(4, task->numRunningDrivers());
  EXPECT_EQ(std::unordered_set<int32_t>{}, getCompletedSplitGroups(task));

  // Finalize one split group (8) and wait until 2 drivers are finished.
  task->noMoreSplitsForGroup("0", 8);
  waitForFinishedDrivers(task, 2);

  // As one split group is finished, another one should kick in, so 4 drivers.
  EXPECT_EQ(4, task->numRunningDrivers());
  EXPECT_EQ(std::unordered_set<int32_t>({8}), getCompletedSplitGroups(task));

  // Finalize the second split group (5) and wait until 4 drivers are
  // finished.
  task->noMoreSplitsForGroup("0", 5);
  waitForFinishedDrivers(task, 4);

  // As the second split group is finished, only one is left, so 2 drivers.
  EXPECT_EQ(2, task->numRunningDrivers());
  EXPECT_EQ(std::unordered_set<int32_t>({5, 8}), getCompletedSplitGroups(task));

  // Finalize the third split group (1) and wait until 6 drivers are finished.
  task->noMoreSplitsForGroup("0", 1);
  waitForFinishedDrivers(task, 6);

  // No split groups should be processed at the moment, so 0 drivers.
  EXPECT_EQ(0, task->numRunningDrivers());
  EXPECT_EQ(
      std::unordered_set<int32_t>({1, 5, 8}), getCompletedSplitGroups(task));

  // Make sure split groups with no splits are reported as complete.
  task->noMoreSplitsForGroup("0", 3);
  EXPECT_EQ(
      std::unordered_set<int32_t>({1, 3, 5, 8}), getCompletedSplitGroups(task));

  // Flag that we would have no more split groups.
  task->noMoreSplits("0");

  // Make sure we've got the right number of rows.
  int32_t numRead = 0;
  while (cursor->moveNext()) {
    auto vector = cursor->current();
    EXPECT_EQ(vector->childrenSize(), 0);
    numRead += vector->size();
  }

  // Task must be finished at this stage.
  EXPECT_EQ(exec::TaskState::kFinished, task->state());
  EXPECT_EQ(
      std::unordered_set<int32_t>({1, 3, 5, 8}), getCompletedSplitGroups(task));
  EXPECT_EQ(numRead, numSplits * 10'000);
}

TEST_F(GroupedExecutionTest, allGroupSplitsReceivedBeforeTaskStart) {
  // Create source file - we will read from it in 6 splits.
  const size_t numSplits{6};
  auto vectors = makeVectors(10, 1'000);
  auto filePath = writeToFile(vectors);

  CursorParameters params;
  params.planNode = tableScanNode(ROW({}, {}));
  params.maxDrivers = 1;
  params.executionStrategy = core::ExecutionStrategy::kGrouped;
  params.groupedExecutionLeafNodeIds.emplace(params.planNode->id());
  params.numSplitGroups = 3;
  params.numConcurrentSplitGroups = 1;

  // Create the cursor with the task underneath. It is not started yet.
  auto cursor = TaskCursor::create(params);
  auto task = cursor->task();

  // Add all split groups before start to ensure we can handle such cases.
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 0));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 1));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 2));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 0));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 1));
  task->addSplit("0", makeHiveSplitWithGroup(filePath->getPath(), 2));
  task->noMoreSplits("0");

  // Start task now.
  cursor->start();
  waitForFinishedDrivers(task, 3);
  ASSERT_EQ(
      getCompletedSplitGroups(task), std::unordered_set<int32_t>({0, 1, 2}));

  // Make sure we've got the right number of rows.
  int32_t numReadRows{0};
  while (cursor->moveNext()) {
    auto vector = cursor->current();
    EXPECT_EQ(vector->childrenSize(), 0);
    numReadRows += vector->size();
  }

  // Task must be finished at this stage.
  ASSERT_EQ(task->state(), exec::TaskState::kFinished);
  ASSERT_EQ(numSplits * 10'000, numReadRows);
}

// A split group whose splits come from a custom store runs as if its splits had
// been added, and ends when its store has no more.
TEST_F(GroupedExecutionTest, customSplitsStorePerGroup) {
  auto filePath = writeToFile(makeVectors(10, 1'000));

  CursorParameters params;
  params.planNode = tableScanNode(ROW({}, {}));
  params.maxDrivers = 2;
  params.executionStrategy = core::ExecutionStrategy::kGrouped;
  params.groupedExecutionLeafNodeIds.emplace(params.planNode->id());
  params.numSplitGroups = 2;
  params.numConcurrentSplitGroups = 1;
  auto cursor = TaskCursor::create(params);
  auto task = cursor->task();
  const auto scanId = params.planNode->id();

  const auto stores = [&](int32_t numSplits) {
    std::vector<Split> splits;
    splits.reserve(numSplits);
    for (int32_t i = 0; i < numSplits; ++i) {
      splits.push_back(makeHiveSplit(filePath->getPath()));
    }
    std::vector<std::pair<core::PlanNodeId, std::unique_ptr<SplitsStore>>>
        result;
    result.emplace_back(
        scanId, std::make_unique<ListSplitsStore>(std::move(splits)));
    return result;
  };

  task->setSplitsStores(0, stores(1));
  VELOX_ASSERT_THROW(
      task->addSplit(scanId, makeHiveSplitWithGroup(filePath->getPath(), 0)),
      "Cannot add a split to a split group with a custom split store: 0");
  cursor->start();
  task->setSplitsStores(4, stores(2));
  VELOX_ASSERT_THROW(
      task->setSplitsStores(4, stores(1)),
      fmt::format(
          "Split group 4 of node {} already has a split store", scanId));
  task->noMoreSplits(scanId);
  waitForFinishedDrivers(task, 4);

  int64_t numRows{0};
  while (cursor->moveNext()) {
    numRows += cursor->current()->size();
  }
  EXPECT_EQ(task->state(), exec::TaskState::kFinished);
  EXPECT_EQ(getCompletedSplitGroups(task), std::unordered_set<int32_t>({0, 4}));
  EXPECT_EQ(numRows, 3 * 10'000);
}

// A custom store preloads the splits it gives out next through
// SplitsStore::preloadSplit().
TEST_F(GroupedExecutionTest, customSplitsStorePreloads) {
  auto filePath = writeToFile(makeVectors(10, 1'000));

  CursorParameters params;
  params.planNode = tableScanNode(ROW({}, {}));
  params.maxDrivers = 1;
  params.executionStrategy = core::ExecutionStrategy::kGrouped;
  params.groupedExecutionLeafNodeIds.emplace(params.planNode->id());
  params.numSplitGroups = 1;
  params.numConcurrentSplitGroups = 1;
  params.queryConfigs[core::QueryConfig::kMaxSplitPreloadPerDriver] = "2";
  auto cursor = TaskCursor::create(params);
  auto task = cursor->task();
  const auto scanId = params.planNode->id();

  constexpr int32_t kNumSplits = 6;
  std::vector<Split> splits;
  splits.reserve(kNumSplits);
  for (int32_t i = 0; i < kNumSplits; ++i) {
    splits.push_back(makeHiveSplit(filePath->getPath()));
  }
  std::vector<std::pair<core::PlanNodeId, std::unique_ptr<SplitsStore>>> stores;
  stores.emplace_back(
      scanId, std::make_unique<ListSplitsStore>(std::move(splits)));
  task->setSplitsStores(0, std::move(stores));
  cursor->start();
  task->noMoreSplits(scanId);

  int64_t numRows{0};
  while (cursor->moveNext()) {
    numRows += cursor->current()->size();
  }
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*task));
  EXPECT_EQ(numRows, kNumSplits * 10'000);
  const auto stats = PlanNodeStats::extract(task->taskStats(), scanId);
  EXPECT_EQ(
      stats.customSum(TableScanStatNames::kPreloadedSplits), kNumSplits - 1);
}
} // namespace facebook::velox::exec::test
