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
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/LocalFixedPoint.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/TaskMonitor.h"

#include <folly/String.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

using namespace facebook::velox;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::common::testutil;

using facebook::velox::exec::test::PlanBuilder;

class PrintPlanWithStatsTest : public HiveConnectorTestBase {};

using testing::ElementsAre;
using testing::MatchesRegex;
using testing::StartsWith;

std::vector<std::string> toStatLines(const exec::Task& task) {
  std::vector<std::string> lines;
  folly::split('\n', folly::rtrimWhitespace(task.printPlanWithStats()), lines);
  return lines;
}

struct ExpectedLine {
  testing::Matcher<const std::string&> matcher;
  bool optional = false;
};

// Expects the lines of 'task's printPlanWithStats(), with custom stats, to
// match 'expectedLines', in order. Lines whose expectation is 'optional' may be
// absent from the output: an output line that fails an optional expectation is
// matched against the next one. Every output line must match an expectation,
// and every expectation that matches no line must be optional.
void compareOutputs(
    const exec::Task& task,
    const std::vector<ExpectedLine>& expectedLines) {
  std::string line;
  std::istringstream iss(task.printPlanWithStats(/*includeCustomStats=*/true));
  size_t lineCount = 0;
  size_t expectedLineIndex = 0;
  while (std::getline(iss, line)) {
    ++lineCount;
    std::vector<std::string> potentialLines;
    while (true) {
      ASSERT_LT(expectedLineIndex, expectedLines.size())
          << "Output has more lines than expected."
          << "\n  Line number: " << lineCount << "\n  Line: " << line
          << "\n  Expected Line one of: " << folly::join(", ", potentialLines);
      const auto& expectedLine = expectedLines[expectedLineIndex++];
      if (expectedLine.matcher.Matches(line)) {
        break;
      }
      potentialLines.push_back(
          testing::DescribeMatcher<const std::string&>(expectedLine.matcher));
      ASSERT_TRUE(expectedLine.optional)
          << "Output did not match."
          << "\n  Line number: " << lineCount << "\n  Line: " << line
          << "\n  Expected Line one of: " << folly::join(", ", potentialLines);
    }
  }
  for (auto i = expectedLineIndex; i < expectedLines.size(); ++i) {
    ASSERT_TRUE(expectedLines[i].optional)
        << "Output is missing a line that "
        << testing::DescribeMatcher<const std::string&>(
               expectedLines[i].matcher);
  }
}

// The stats lines that "innerJoinWithTableScan" and
// "partialAggregateWithTableScan" expect follow the documentation of
// printPlanWithStats. A failure likely means that the documentation needs an
// update as well.

TEST_F(PrintPlanWithStatsTest, innerJoinWithTableScan) {
  const int32_t numSplits = 20;
  const int32_t numRowsProbe = 1024;
  const int32_t numRowsBuild = 100;

  std::vector<RowVectorPtr> leftVectors;
  leftVectors.reserve(numSplits);
  for (int i = 0; i < numSplits; i++) {
    leftVectors.push_back(makeRowVector({
        makeFlatVector<int32_t>(
            numRowsProbe, [&](auto row) { return row - i * 10; }),
        makeFlatVector<int64_t>(numRowsProbe, [](auto row) { return row; }),
    }));
  }
  const auto leftFiles = writeToFiles(leftVectors);

  auto rightVectors = {makeRowVector({
      // 100 key values in [35, 233] range.
      makeFlatVector<int32_t>(
          numRowsBuild, [](auto row) { return 35 + row * 2; }),
      makeFlatVector<int64_t>(numRowsBuild, [](auto row) { return row; }),
  })};
  createDuckDbTable("t", {leftVectors});
  createDuckDbTable("u", {rightVectors});

  PlanBuilder builder;
  auto buildSide = builder.newPlan()
                       .values(rightVectors)
                       .project({"c0 AS u_c0", "c1 AS u_c1"})
                       .planNode();

  core::PlanNodeId leftScanId;
  auto op = builder.newPlan()
                .tableScan(leftVectors[0]->rowType())
                .capturePlanNodeId(leftScanId)
                .hashJoin(
                    "c0 = u_c0",
                    buildSide,
                    {"c0", "c1", "u_c1"},
                    core::JoinType::kInner)
                .project({"c0", "c1 + 1", "c1 + u_c1"})
                .planNode();

  auto task =
      AssertQueryBuilder(op, duckDbQueryRunner_)
          .splits(leftScanId, makeHiveConnectorSplits(leftFiles))
          .assertResults(
              "SELECT t.c0, t.c1 + 1, t.c1 + u.c1 FROM t, u WHERE t.c0 = u.c0");

  ASSERT_TRUE(TaskMonitor::waitForCompletion(*task));
  EXPECT_THAT(
      toStatLines(*task),
      ElementsAre(
          StartsWith("-- Project"),
          MatchesRegex(
              "   Output: 2000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
          StartsWith("  -- HashJoin"),
          MatchesRegex(
              "     Output: 2000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
          MatchesRegex(
              "     HashBuild: Input: 100 rows \\(.+\\), Output: 0 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+ Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
          MatchesRegex(
              "     HashProbe: Input: 2000 rows \\(.+\\), Output: 2000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
          StartsWith("    -- TableScan"),
          MatchesRegex(
              "       Input: 2000 rows \\(.+\\), Raw Input: 20480 rows \\(.+\\), Output: 2000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, Splits: 20, DynamicFilter producer plan nodes: 3, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
          StartsWith("    -- Project"),
          MatchesRegex(
              "       Output: 100 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: 0B, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
          StartsWith("      -- Values"),
          MatchesRegex(
              "         Input: 0 rows \\(.+\\), Output: 100 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: 0B, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")));

  // with custom stats
  compareOutputs(
      *task,
      {{StartsWith("-- Project")},
       {MatchesRegex(
           "   Output: 2000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
       {MatchesRegex(
           "      dataSourceLazyCpuNanos[ ]* sum: .+, count: .+, min: .+, max: .+")},
       {MatchesRegex(
           "      dataSourceLazyInputBytes[ ]* sum: .+, count: .+, min: .+, max: .+")},
       {MatchesRegex(
           "      dataSourceLazyWallNanos[ ]* sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "      driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "      runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "      runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "      runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "      runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {StartsWith("  -- HashJoin")},
       {MatchesRegex(
           "     Output: 2000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
       {MatchesRegex(
           "     HashBuild: Input: 100 rows \\(.+\\), Output: 0 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
       {MatchesRegex(
           "        distinctKey0\\s+sum: 101, count: 1, min: 101, max: 101, avg: 101")},
       {MatchesRegex(
           "        driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        hashtable.buildWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        hashtable.capacity\\s+sum: 200, count: 1, min: 200, max: 200, avg: 200")},
       {MatchesRegex(
           "        hashtable.hashMode\\s+sum: [0-9]+, count: 1, min: [0-9]+, max: [0-9]+, avg: [0-9]+")},
       {MatchesRegex(
           "        hashtable.numDistinct\\s+sum: 100, count: 1, min: 100, max: 100, avg: 100")},
       {MatchesRegex(
           "        hashtable.numRehashes\\s+sum: 1, count: 1, min: 1, max: 1, avg: 1")},
       {MatchesRegex(
           "        hashtable.vectorHasherMergeCpuNanos\\s+sum: .*, count: 1, min: .*, max: .*, avg: .*")},
       {MatchesRegex(
           "        queuedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        rangeKey0\\s+sum: 200, count: 1, min: 200, max: 200, avg: 200")},
       {MatchesRegex(
           "        runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "     HashProbe: Input: 2000 rows \\(.+\\), Output: 2000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
       // These lines may or may not appear depending on whether the operator
       // gets blocked during a run.
       {MatchesRegex(
            "        blockedWaitForJoinBuildTimes\\s+sum: 1, count: 1, min: 1, max: 1, avg: 1"),
        true},
       {MatchesRegex(
            "        blockedWaitForJoinBuildWallNanos\\s+sum: .+, count: 1, min: .+, max: .+"),
        true},
       {MatchesRegex(
            "        driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+"),
        true},
       {MatchesRegex(
            "        dynamicFiltersProduced\\s+sum: 1, count: 1, min: 1, max: 1, avg: 1"),
        true},
       {MatchesRegex(
            "        queuedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+"),
        true},
       // This line may or may not appear depending on how the threads
       // running the Drivers are executed, this only appears if the
       // HashProbe has to wait for the HashBuild construction.
       {MatchesRegex(
           "        runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "        runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {StartsWith("    -- TableScan")},
       {MatchesRegex(
           "       Input: 2000 rows \\(.+\\), Raw Input: 20480 rows \\(.+\\), Output: 2000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, Splits: 20, DynamicFilter producer plan nodes: 3, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
       // These lines may or may not appear depending on whether the operator
       // gets blocked waiting for a split during a run.
       {MatchesRegex(
            "          blockedWaitForSplitTimes\\s+sum: .+, count: .+, min: 1, max: 1, avg: 1"),
        true},
       {MatchesRegex(
            "          blockedWaitForSplitWallNanos\\s+sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
            "          cacheWaitWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
            "          coalescedSsdLoadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
            "          coalescedStorageLoadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
           "          connectorSplitSize[ ]* sum: .+, count: .+, min: .+, max: .+")},
       {MatchesRegex(
           "          dataSourceReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+")},
       {MatchesRegex(
           "          driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "          dynamicFiltersAccepted[ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
       {MatchesRegex(
            "          fileFormat\\.dwrf[ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+"),
        true},
       {MatchesRegex(
           "          footerBufferOverread[ ]* sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
            "          ioWaitWallNanos      [ ]* sum: .+, count: .+ min: .+, max: .+"),
        true},
       {MatchesRegex(
            "          numPrefetch         [ ]* sum: .+, count: 1, min: .+, max: .+"),
        true},
       {MatchesRegex(
            "          numRamRead          [ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+"),
        true},
       {MatchesRegex(
           "          numStripes[ ]* sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
            "          overreadBytes[ ]* sum: .+, count: 1, min: .+, max: .+"),
        true},
       {MatchesRegex(
            "          prefetchBytes       [ ]* sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
           "          preloadSplitPrepareTimeNanos[ ]* sum: .+, count: .+, min: .+, max: .+, avg: .+")},
       {MatchesRegex(
            "          preloadedSplits[ ]+sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
           "          processedSplits[ ]+sum: 20, count: 1, min: 20, max: 20, avg: 20")},
       {MatchesRegex(
           "          processedStrides[ ]+sum: 20, count: 1, min: 20, max: 20, avg: 20")},
       {MatchesRegex(
           "          processedUnits      [ ]* sum: .+, count: .+, min: .+, max: .+")},
       {MatchesRegex(
            "          ramReadBytes        [ ]* sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
            "          readyPreloadedSplits[ ]+sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
           "          runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "          runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "          runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "          runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
            "          ssdCacheReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
           "          storageReadBytes    [ ]* sum: .+, count: .+, min: .+, max: .+")},
       {MatchesRegex(
            "          storageReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex(
           "          totalRemainingFilterCpuNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
       {MatchesRegex(
           "          totalRemainingFilterWallNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
       {MatchesRegex(
            "          totalScanTime       [ ]* sum: .+, count: .+, min: .+, max: .+"),
        true},
       {MatchesRegex("          unitLoadNanos[ ]* sum: .+, count: .+, min: .+, max: .+, avg: .+")},
       {MatchesRegex(
           "          waitForPreloadSplitNanos[ ]* sum: .+, count: .+, min: .+, max: .+, avg: .+")},
       {StartsWith("    -- Project")},
       {MatchesRegex(
           "       Output: 100 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: 0B, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
       {MatchesRegex(
           "          driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "          runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "          runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "          runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "          runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {StartsWith("      -- Values")},
       {MatchesRegex(
           "         Input: 0 rows \\(.+\\), Output: 100 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: 0B, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
       {MatchesRegex(
           "            driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "            runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "            runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "            runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
       {MatchesRegex(
           "            runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")}});
}

TEST_F(PrintPlanWithStatsTest, partialAggregateWithTableScan) {
  RowTypePtr rowType{
      ROW({"c0", "c1", "c2", "c3", "c4", "c5"},
          {BIGINT(), INTEGER(), SMALLINT(), REAL(), DOUBLE(), VARCHAR()})};
  auto vectors = makeVectors(rowType, 10, 1'000);
  createDuckDbTable(vectors);

  const std::vector<int32_t> numPrefetchSplits = {0, 2};
  for (const auto& numPrefetchSplit : numPrefetchSplits) {
    SCOPED_TRACE(fmt::format("numPrefetchSplit {}", numPrefetchSplit));
    asyncDataCache_->clear();
    auto filePath = writeToFile(vectors);

    auto op =
        PlanBuilder()
            .tableScan(rowType)
            .partialAggregation(
                {"c5"}, {"max(c0)", "sum(c1)", "sum(c2)", "sum(c3)", "sum(c4)"})
            .planNode();

    auto task =
        AssertQueryBuilder(op, duckDbQueryRunner_)
            .config(
                core::QueryConfig::kMaxSplitPreloadPerDriver, numPrefetchSplit)
            .split(makeHiveConnectorSplit(filePath))
            .assertResults(
                "SELECT c5, max(c0), sum(c1), sum(c2), sum(c3), sum(c4) FROM tmp group by c5");
    ASSERT_TRUE(TaskMonitor::waitForCompletion(*task));
    EXPECT_THAT(
        toStatLines(*task),
        ElementsAre(
            StartsWith("-- Aggregation"),
            MatchesRegex(
                "   Output: .+, Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
            StartsWith("  -- TableScan"),
            MatchesRegex(
                "     Input: 10000 rows \\(.+\\), Output: 10000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, Splits: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")));

    std::vector<ExpectedLine> metrics = {
        {StartsWith("-- Aggregation")},
        {MatchesRegex(
            "   Output: .+, Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
        {MatchesRegex(
            "      dataSourceLazyCpuNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "      dataSourceLazyInputBytes\\s+sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "      dataSourceLazyWallNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "      distinctKey0\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "      driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "      hashtable.capacity\\s+sum: (1273|1252), count: 1, min: (1273|1252), max: (1273|1252), avg: (1273|1252)")},
        {MatchesRegex(
            "      hashtable.hashMode\\s+sum: [0-9]+, count: 1, min: [0-9]+, max: [0-9]+, avg: [0-9]+")},
        {MatchesRegex(
            "      hashtable.numDistinct\\s+sum: (849|835), count: 1, min: (849|835), max: (849|835), avg: (849|835)")},
        {MatchesRegex(
            "      hashtable.numRehashes\\s+sum: 1, count: 1, min: 1, max: 1, avg: 1")},
        {MatchesRegex(
            "      loadedToValueHook\\s+sum: 50000, count: 5, min: 10000, max: 10000, avg: 10000")},
        {MatchesRegex(
            "      runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "      runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "      runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "      runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")}};

    std::vector<ExpectedLine> scanDisablePrefetchMetrics = {
        {StartsWith("  -- TableScan")},
        {MatchesRegex(
            "     Input: 10000 rows \\(.+\\), Output: 10000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, Splits: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
        {MatchesRegex(
             "        blockedWaitForSplitTimes\\s+sum: 1, count: 1, min: 1, max: 1, avg: 1"),
         true},
        {MatchesRegex(
             "        blockedWaitForSplitWallNanos\\s+sum: .+, count: 1, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        cacheWaitWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        coalescedSsdLoadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        coalescedStorageLoadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        connectorSplitSize[ ]* sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "        dataSourceAddSplitWallNanos[ ]* sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "        dataSourceReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "        driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
             "        fileFormat\\.dwrf[ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+"),
         true},
        {MatchesRegex(
             "        footerBufferOverread[ ]* sum: .+, count: 1, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        ioWaitWallNanos      [ ]* sum: .+, count: .+ min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        numPrefetch      [ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        numRamRead       [ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+"),
         true},
        {MatchesRegex(
            "        numStripes[ ]* sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
             "        overreadBytes[ ]* sum: .+, count: 1, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        prefetchBytes    [ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        processedSplits  [ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
        {MatchesRegex(
            "        processedStrides [ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
        {MatchesRegex(
            "        processedUnits   [ ]* sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
             "        queuedWallNanos\\s+sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        preloadedSplits[ ]+sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        ramReadBytes     [ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        readyPreloadedSplits[ ]+sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "        runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "        runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "        runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
             "        ssdCacheReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        storageReadBytes [ ]* sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
             "        storageReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        totalRemainingFilterCpuNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "        totalRemainingFilterWallNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
             "        totalScanTime    [ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        unitLoadNanos[ ]* sum: .+, count: .+, min: .+, max: .+, avg: .+")}};

    std::vector<ExpectedLine> scanPrefetchMetrics = {
        {StartsWith("  -- TableScan")},
        {MatchesRegex(
            "     Input: 10000 rows \\(.+\\), Output: 10000 rows \\(.+\\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, Splits: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
        {MatchesRegex(
             "        blockedWaitForSplitTimes\\s+sum: 1, count: 1, min: 1, max: 1, avg: 1"),
         true},
        {MatchesRegex(
             "        blockedWaitForSplitWallNanos\\s+sum: .+, count: 1, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        cacheWaitWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        coalescedSsdLoadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        coalescedStorageLoadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        connectorSplitSize[ ]* sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "        dataSourceReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "        driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
             "        fileFormat\\.dwrf[ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+"),
         true},
        {MatchesRegex(
            "        footerBufferOverread[ ]* sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
             "        ioWaitWallNanos      [ ]* sum: .+, count: .+ min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        numPrefetch      [ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        numRamRead       [ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+"),
         true},
        {MatchesRegex(
            "        numStripes[ ]* sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
             "        overreadBytes[ ]* sum: .+, count: 1, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        prefetchBytes    [ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        preloadSplitPrepareTimeNanos [ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+")},
        {MatchesRegex(
            "        preloadedSplits [ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
        {MatchesRegex(
            "        processedSplits  [ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
        {MatchesRegex(
            "        processedStrides [ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
        {MatchesRegex(
            "        processedUnits   [ ]* sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
             "        queuedWallNanos\\s+sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        preloadedSplits[ ]+sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        ramReadBytes     [ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
             "        readyPreloadedSplits[ ]+sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "        runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "        runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "        runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
        {MatchesRegex(
            "        storageReadBytes [ ]* sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
             "        storageReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        totalRemainingFilterCpuNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
            "        totalRemainingFilterWallNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
        {MatchesRegex(
             "        totalScanTime    [ ]* sum: .+, count: .+, min: .+, max: .+"),
         true},
        {MatchesRegex(
            "        unitLoadNanos[ ]* sum: .+, count: .+, min: .+, max: .+, avg: .+")},
        {MatchesRegex(
            "        waitForPreloadSplitNanos [ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+")}};

    auto scanMetrics = numPrefetchSplit == 0 ? scanDisablePrefetchMetrics
                                             : scanPrefetchMetrics;
    metrics.reserve(metrics.size() + scanMetrics.size());
    metrics.insert(metrics.end(), scanMetrics.begin(), scanMetrics.end());

    compareOutputs(*task, metrics);
  }
}

TEST_F(PrintPlanWithStatsTest, tableWriterWithTableScan) {
  RowTypePtr rowType{
      ROW({"c0", "c1", "c2", "c3", "c4", "c5"},
          {BIGINT(), INTEGER(), SMALLINT(), REAL(), DOUBLE(), VARCHAR()})};
  auto vectors = makeVectors(rowType, 10, 10);

  const auto filePath = writeToFile(vectors);
  const auto writeDir = TempDirectoryPath::create();

  auto writePlan = PlanBuilder()
                       .tableScan(rowType)
                       .tableWrite(writeDir->getPath())
                       .planNode();

  std::shared_ptr<exec::Task> task;
  AssertQueryBuilder(writePlan)
      .split(makeHiveConnectorSplit(filePath))
      .copyResults(pool(), task);
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*task));
  EXPECT_THAT(
      toStatLines(*task),
      ElementsAre(
          StartsWith("-- TableWrite"),
          MatchesRegex(
              "   Output: .+, Physical written output: .+, Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
          StartsWith("  -- TableScan"),
          MatchesRegex(
              R"(     Input: 100 rows \(.+\), Output: 100 rows \(.+\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, Splits: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+))")));

  compareOutputs(
      *task,
      {
          {StartsWith("-- TableWrite")},
          {MatchesRegex(
              "   Output: .+, Physical written output: .+, Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")},
          {MatchesRegex(
              "      dataSourceLazyCpuNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
              "      dataSourceLazyInputBytes\\s+sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
              "      dataSourceLazyWallNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
              "      driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "      dwrfWriterCount\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "      numWrittenFiles\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "      runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "      runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "      runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "      runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "      runningWallNanos\\s+sum: .+, count: 1, min: .+, max: .+, avg: .+")},
          {MatchesRegex(
              "      stripeSize\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "      writeIOWallNanos\\s+sum: .+, count: 1, min: .+, max: .+, avg: .+")},
          {StartsWith("  -- TableScan")},
          {MatchesRegex(
              R"(     Input: 100 rows \(.+\), Output: 100 rows \(.+\), Cpu time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, Threads: 1, Splits: 1, CPU breakdown: B/I/O/F (.+/.+/.+/.+))")},
          // These lines may or may not appear depending on whether the operator
          // gets blocked waiting for a split during a run.
          {MatchesRegex(
               "        blockedWaitForSplitTimes\\s+sum: 1, count: 1, min: 1, max: 1, avg: 1"),
           true},
          {MatchesRegex(
               "        blockedWaitForSplitWallNanos\\s+sum: .+, count: 1, min: .+, max: .+"),
           true},
          {MatchesRegex(
               "        cacheWaitWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
               "        coalescedSsdLoadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
               "        coalescedStorageLoadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
              "        connectorSplitSize[ ]* sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
              "        dataSourceReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
              "        driverCpuTimeNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
               "        fileFormat\\.dwrf[ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+"),
           true},
          {MatchesRegex(
              "        footerBufferOverread[ ]* sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
               "        ioWaitWallNanos      [ ]* sum: .+, count: .+ min: .+, max: .+"),
           true},
          {MatchesRegex(
               "        numPrefetch      [ ]* sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
               "        numRamRead       [ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+"),
           true},
          {MatchesRegex(
              "        numStripes[ ]* sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
               "        overreadBytes[ ]* sum: .+, count: 1, min: .+, max: .+"),
           true},
          {MatchesRegex(
               "        prefetchBytes    [ ]* sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
              "        preloadSplitPrepareTimeNanos [ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+")},
          {MatchesRegex(
              "        preloadedSplits [ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
          {MatchesRegex(
              "        processedSplits  [ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
          {MatchesRegex(
              "        processedStrides [ ]* sum: 1, count: 1, min: 1, max: 1, avg: 1")},
          {MatchesRegex(
              "        processedUnits   [ ]* sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
               "        preloadedSplits[ ]+sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
               "        ramReadBytes     [ ]* sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
               "        readyPreloadedSplits[ ]+sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
              "        runningAddInputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "        runningFinishWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "        runningGetOutputWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "        runningIsBlockedWallNanos\\s+sum: .+, count: 1, min: .+, max: .+")},
          {MatchesRegex(
              "        storageReadBytes [ ]* sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
               "        storageReadWallNanos[ ]* sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
              "        totalRemainingFilterCpuNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
              "        totalRemainingFilterWallNanos\\s+sum: .+, count: .+, min: .+, max: .+")},
          {MatchesRegex(
               "        totalScanTime    [ ]* sum: .+, count: .+, min: .+, max: .+"),
           true},
          {MatchesRegex(
              "        unitLoadNanos[ ]* sum: .+, count: .+, min: .+, max: .+, avg: .+")},
          {MatchesRegex(
              "        waitForPreloadSplitNanos [ ]* sum: .+, count: 1, min: .+, max: .+, avg: .+")},
      });
}

// A fixed point's initial, body and convergence plans print under it, with
// their operators' stats summed over the loop's iterations.
TEST_F(PrintPlanWithStatsTest, fixedPoint) {
  const auto schema = ROW({"key", "val"}, BIGINT());
  PlanBuilder builder;
  const auto plan =
      builder.newPlan()
          .fixedPoint(
              std::make_shared<core::VectorStateDeclaration>(
                  "values",
                  schema,
                  builder.newPlan()
                      .values(
                          makeRowVectorFromJson<int64_t>({"[0, 0]"}, schema))
                      .planNode()),
              builder.newPlan()
                  .stateSource("values", schema)
                  .project({"key AS next_key", "val + 1 AS next_val"}),
              core::ConvergenceConfig::converging(
                  builder.newPlan()
                      .stateSource("values", schema)
                      .project({"val >= 3 AS converged"})
                      .planNode(),
                  /*maxIterations=*/10),
              /*outputStateEntry=*/"values")
          .planNode();

  std::shared_ptr<exec::Task> task;
  AssertQueryBuilder(plan)
      .fixedPointOptions(&LocalFixedPoint::options())
      .countResults(task);

  // The initial plan runs once; the body and the convergence check once per
  // iteration, three times.
  EXPECT_THAT(
      toStatLines(*task),
      ElementsAre(
          StartsWith("-- FixedPoint"),
          MatchesRegex("   Input: 0 rows .*, Output: 1 rows .*"),
          "  Initial plan of \"values\":",
          StartsWith("  -- Values"),
          StartsWith("     Output: 1 rows "),
          "  Body:",
          StartsWith("  -- Project"),
          StartsWith("     Output: 3 rows "),
          StartsWith("    -- StateSource"),
          StartsWith("       Output: 3 rows "),
          "  Convergence:",
          StartsWith("  -- Project"),
          StartsWith("     Output: 3 rows "),
          StartsWith("    -- StateSource"),
          StartsWith("       Output: 3 rows ")));
}

// Prints the stats of a task before it starts, while it runs and after it
// aborts.
TEST_F(PrintPlanWithStatsTest, taskStates) {
  const auto data = makeRowVector({
      makeFlatIdentityVector<int64_t>(50),
      makeFlatIdentityVector<int64_t>(50),
  });

  const auto plan = PlanBuilder()
                        .tableScan(data->rowType())
                        .singleAggregation({"c0"}, {"sum(c1)"}, {})
                        .planFragment();

  auto task = exec::Task::create(
      "task",
      std::move(plan),
      0,
      core::QueryCtx::create(driverExecutor_.get()),
      exec::Task::ExecutionMode::kParallel);

  auto checkStats = [](exec::Task* task) {
    EXPECT_THAT(
        toStatLines(*task),
        ElementsAre(
            StartsWith("-- Aggregation"),
            MatchesRegex(
                "   Output: .+, Cpu time: .+, Wall time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, CPU breakdown: B/I/O/F (.+/.+/.+/.+)"),
            StartsWith("  -- TableScan"),
            MatchesRegex(
                "     Input: .+, Output: .+, Cpu time: .+, Wall time: .+, Blocked wall time: .+, Peak memory: .+, Memory allocations: .+, CPU breakdown: B/I/O/F (.+/.+/.+/.+)")));
  };
  checkStats(task.get());

  task->start(4, 1);
  checkStats(task.get());

  task->requestAbort();
  ASSERT_TRUE(TaskMonitor::waitForAbort(*task));
  checkStats(task.get());
}
