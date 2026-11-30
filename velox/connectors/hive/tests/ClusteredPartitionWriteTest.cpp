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

#include <map>
#include <vector>

#include <folly/init/Init.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/Fs.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/connectors/hive/FileDataSink.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/core/QueryConfig.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/Spill.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

namespace facebook::velox::connector::hive {
namespace {

using namespace facebook::velox::exec::test;
using facebook::velox::common::testutil::TempDirectoryPath;

class ClusteredPartitionWriteTest : public HiveConnectorTestBase {
 protected:
  static constexpr int32_t kNumBatches{8};
  static constexpr int32_t kBatchSize{1'000};
  static constexpr int64_t kNumRows{kNumBatches * kBatchSize};

  // Interleaves the keys within and across batches: rows 0, 1, 2 and 3 have
  // keys a, b, c and a.
  static std::string keyOf(int64_t id) {
    static const std::vector<std::string> kKeys{"a", "b", "c"};
    return kKeys[(id * 7 + id / 5) % kKeys.size()];
  }

  // Returns batches of (c0, p0) where c0 is the arrival order of the row.
  std::vector<RowVectorPtr> makeInput() {
    std::vector<RowVectorPtr> batches;
    for (int32_t batch = 0; batch < kNumBatches; ++batch) {
      const int64_t firstId = batch * kBatchSize;
      batches.push_back(makeRowVector(
          {"c0", "p0"},
          {makeFlatVector<int64_t>(
               kBatchSize, [&](auto row) { return firstId + row; }),
           makeFlatVector<std::string>(
               kBatchSize, [&](auto row) { return keyOf(firstId + row); })}));
    }
    return batches;
  }

  // Returns, for each partition directory, the row ids in arrival order of
  // the rows with that key.
  static std::map<std::string, std::vector<int64_t>> expectedPartitions() {
    std::map<std::string, std::vector<int64_t>> expected;
    for (int64_t id = 0; id < kNumRows; ++id) {
      expected["p0=" + keyOf(id)].push_back(id);
    }
    return expected;
  }

  // Returns, for each partition directory under 'path', the row ids of each
  // of its files.
  std::map<std::string, std::vector<std::vector<int64_t>>> readPartitions(
      const std::string& path) {
    std::map<std::string, std::vector<std::vector<int64_t>>> partitions;
    for (const auto& entry : fs::recursive_directory_iterator(path)) {
      if (!entry.is_regular_file()) {
        continue;
      }
      const auto result =
          AssertQueryBuilder(
              PlanBuilder().tableScan(ROW("c0", BIGINT())).planNode())
              .split(makeHiveConnectorSplit(entry.path().string()))
              .copyResults(pool());
      const auto* ids = result->childAt(0)->asFlatVector<int64_t>();
      partitions[entry.path().parent_path().filename().string()].emplace_back(
          ids->rawValues(), ids->rawValues() + ids->size());
    }
    return partitions;
  }

  struct WriteOptions {
    // Adds a partial OrderBy on (p0, row_id) that clusters the rows by key and
    // keeps the arrival order within each key.
    bool sortByPartition{false};
    // Lets the OrderBy spill.
    bool spill{false};
  };

  // Writes the input partitioned by p0 with clustered partition write on, in
  // one driver.
  std::shared_ptr<exec::Task> write(
      const std::string& outputPath,
      const WriteOptions& options,
      core::PlanNodeId& orderById,
      core::PlanNodeId& tableWriteId) {
    auto builder = PlanBuilder().values(makeInput());
    if (options.sortByPartition) {
      builder.assignUniqueId("row_id")
          .orderBy({"p0", "row_id"}, true)
          .capturePlanNodeId(orderById)
          .project({"c0", "p0"});
    }
    const auto plan = builder.tableWrite(outputPath, {"p0"})
                          .capturePlanNodeId(tableWriteId)
                          .planNode();

    const auto spillDirectory = TempDirectoryPath::create();
    AssertQueryBuilder queryBuilder(plan);
    queryBuilder.maxDrivers(1).connectorSessionProperty(
        kHiveConnectorId, HiveConfig::kClusteredPartitionWriteSession, "true");
    if (options.spill) {
      queryBuilder.spillDirectory(spillDirectory->getPath())
          .config(core::QueryConfig::kSpillEnabled, true)
          .config(core::QueryConfig::kOrderBySpillEnabled, true);
    }
    std::shared_ptr<exec::Task> task;
    queryBuilder.copyResults(pool(), task);
    return task;
  }
};

TEST_F(ClusteredPartitionWriteTest, sortedInputWithAndWithoutSpill) {
  std::map<std::string, std::vector<std::vector<int64_t>>> expected;
  for (const auto& [partition, ids] : expectedPartitions()) {
    expected[partition] = {ids};
  }

  for (const bool spill : {false, true}) {
    SCOPED_TRACE(fmt::format("spill: {}", spill));
    const auto outputDirectory = TempDirectoryPath::create();
    core::PlanNodeId orderById;
    core::PlanNodeId tableWriteId;
    std::shared_ptr<exec::Task> task;
    {
      std::unique_ptr<exec::TestScopedSpillInjection> spillInjection;
      if (spill) {
        spillInjection = std::make_unique<exec::TestScopedSpillInjection>(100);
      }
      task = write(
          outputDirectory->getPath(),
          {.sortByPartition = true, .spill = spill},
          orderById,
          tableWriteId);
    }

    const auto orderByStats =
        exec::PlanNodeStats::extract(task->taskStats(), orderById);
    if (spill) {
      ASSERT_GT(orderByStats.spilledBytes, 0);
    } else {
      ASSERT_EQ(orderByStats.spilledBytes, 0);
    }
    const auto tableWriteStats =
        exec::PlanNodeStats::extract(task->taskStats(), tableWriteId);
    EXPECT_EQ(
        tableWriteStats.customStats
            .at(FileDataSink::kClusteredPartitionWriterCloses)
            .sum,
        expected.size() - 1);

    EXPECT_EQ(readPartitions(outputDirectory->getPath()), expected);
  }
}

TEST_F(ClusteredPartitionWriteTest, interleavedInputFails) {
  const auto outputDirectory = TempDirectoryPath::create();
  core::PlanNodeId orderById;
  core::PlanNodeId tableWriteId;
  VELOX_ASSERT_USER_THROW(
      write(outputDirectory->getPath(), {}, orderById, tableWriteId),
      "Input is not clustered by partition keys: partition returned after its writer was closed: p0=a");
}

} // namespace
} // namespace facebook::velox::connector::hive

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  folly::Init init{&argc, &argv, false};
  return RUN_ALL_TESTS();
}
