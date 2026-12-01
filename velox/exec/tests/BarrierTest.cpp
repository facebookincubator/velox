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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <filesystem>

#include <folly/json.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/core/TableWriteTraits.h"
#include "velox/exec/DefaultOutputBufferManager.h"
#include "velox/exec/Exchange.h"
#include "velox/exec/MaterializedOutputBufferManager.h"
#include "velox/exec/OutputTransportRegistry.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/LocalExchangeSource.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/TaskMonitor.h"

namespace facebook::velox::exec::test {
namespace {

// Counts the rows and drain signals a task's output pipeline delivers.
class OutputCollector {
 public:
  Consumer consumer() {
    return [this](
               const RowVectorPtr& data,
               bool drained,
               ContinueFuture* /*future*/) {
      std::lock_guard<std::mutex> l(mutex_);
      if (drained) {
        ++numDrains_;
      } else if (data != nullptr) {
        numRows_ += data->size();
      }
      return BlockingReason::kNotBlocked;
    };
  }

  int64_t numRows() const {
    std::lock_guard<std::mutex> l(mutex_);
    return numRows_;
  }

  int32_t numDrains() const {
    std::lock_guard<std::mutex> l(mutex_);
    return numDrains_;
  }

 private:
  mutable std::mutex mutex_;
  int64_t numRows_{0};
  int32_t numDrains_{0};
};

// Counts the bytes an exchange sink receives per partition.
class CountingExchangeSink : public ExchangeSink {
 public:
  explicit CountingExchangeSink(int32_t numPartitions)
      : partitionBytes_(numPartitions) {}

  void append(int32_t partition, std::string_view data) override {
    partitionBytes_.at(partition) += data.size();
  }

  CommittedExchangeOutput finish() override {
    finished_ = true;
    return {};
  }

  void abort() override {}

  folly::F14FastMap<std::string, int64_t> stats() const override {
    return {};
  }

  int64_t partitionBytes(int32_t partition) const {
    return partitionBytes_.at(partition);
  }

  bool finished() const {
    return finished_;
  }

 private:
  std::vector<std::atomic_int64_t> partitionBytes_;
  std::atomic_bool finished_{false};
};

// Gives out its splits in order, holding back all but the first until
// open(), and records the drivers it is told have finished their running
// split.
class RecordingSplitsStore : public SplitsStore {
 public:
  explicit RecordingSplitsStore(std::vector<Split> splits)
      : SplitsStore(/*remoteSplit=*/false), splits_(std::move(splits)) {}

  void requestBarrier(
      uint32_t /*numDrivers*/,
      std::vector<ContinuePromise>& /*promises*/) override {
    VELOX_UNSUPPORTED();
  }

  bool nextSplit(
      uint32_t /*driverId*/,
      int /*maxPreloadSplits*/,
      const ConnectorSplitPreloadFunc& /*preload*/,
      Split& split,
      ContinueFuture& future) override {
    if (next_ > 0 && !open_) {
      future = makeFuture();
      return false;
    }
    split = next_ < splits_.size() ? std::move(splits_[next_++]) : Split();
    return true;
  }

  void finishRunningSplit(uint32_t driverId) override {
    finishedDrivers_.push_back(driverId);
  }

  bool allSplitsConsumed() const override {
    return next_ == splits_.size();
  }

  // Called under the task lock (Task::withSplitsStore()).
  void open() {
    open_ = true;
  }

  const std::vector<uint32_t>& finishedDrivers() const {
    return finishedDrivers_;
  }

 private:
  std::vector<Split> splits_;
  size_t next_{0};
  bool open_{false};
  std::vector<uint32_t> finishedDrivers_;
};

class BarrierTest : public HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    ExchangeSource::factories().clear();
    ExchangeSource::registerFactory(createLocalExchangeSource);
  }

  RowVectorPtr makeSequence(const std::string& name, int32_t numRows) {
    return makeRowVector(
        {name},
        {makeFlatVector<int64_t>(numRows, [](auto row) { return row; })});
  }

  exec::Split makeSplit(const std::string& path) {
    return exec::Split(makeHiveConnectorSplit(path));
  }

  std::shared_ptr<Task> makeParallelTask(
      const std::string& taskId,
      const core::PlanNodePtr& plan,
      Consumer consumer) {
    return Task::create(
        taskId,
        core::PlanFragment{plan},
        0,
        core::QueryCtx::create(executor_.get()),
        Task::ExecutionMode::kParallel,
        std::move(consumer));
  }

  std::shared_ptr<Task> makeSerialTask(
      const std::string& taskId,
      const core::PlanNodePtr& plan) {
    return Task::create(
        taskId,
        core::PlanFragment{plan},
        0,
        core::QueryCtx::create(),
        Task::ExecutionMode::kSerial);
  }

  // Runs a serial task until it blocks or finishes. Returns the batches.
  std::vector<RowVectorPtr> runSerial(Task& task) {
    std::vector<RowVectorPtr> results;
    for (;;) {
      ContinueFuture future = ContinueFuture::makeEmpty();
      auto result = task.next(&future);
      if (result == nullptr) {
        return results;
      }
      results.push_back(result);
    }
  }

  static int64_t countRows(const std::vector<RowVectorPtr>& batches) {
    int64_t numRows{0};
    for (const auto& batch : batches) {
      numRows += batch->size();
    }
    return numRows;
  }

  static void waitFor(ContinueFuture& future) {
    ASSERT_TRUE(std::move(future).wait(std::chrono::seconds{10}));
  }
};

TEST_F(BarrierTest, atHeadWithHold) {
  const auto file = writeToFile(makeSequence("c0", 100));
  core::PlanNodeId scanId;
  const auto plan = PlanBuilder()
                        .tableScan(ROW("c0", BIGINT()))
                        .capturePlanNodeId(scanId)
                        .project({"c0 + 1 AS c1"})
                        .planNode();
  const auto task = makeSerialTask("atHeadWithHold", plan);
  task->addSplit(scanId, makeSplit(file->getPath()));
  task->addSplit(scanId, makeSplit(file->getPath()));

  auto barrierFuture =
      task->requestBarrier(BarrierOptions{.atHead = true, .hold = true});
  // The barrier comes before the queued splits, so it completes with no rows.
  EXPECT_EQ(countRows(runSerial(*task)), 0);
  waitFor(barrierFuture);
  EXPECT_FALSE(task->underBarrier());
  EXPECT_TRUE(task->barrierHeld());
  VELOX_ASSERT_THROW(
      task->requestBarrier(),
      "Can't start a barrier before resuming the held one");

  // A split added while the barrier is held queues behind the others.
  task->addSplit(scanId, makeSplit(file->getPath()));
  task->resumeAfterBarrier();
  EXPECT_FALSE(task->barrierHeld());
  task->noMoreSplits(scanId);
  EXPECT_EQ(countRows(runSerial(*task)), 300);
  EXPECT_TRUE(task->isFinished());
}

TEST_F(BarrierTest, tailBarrierRefusesSplits) {
  const auto file = writeToFile(makeSequence("c0", 10));
  core::PlanNodeId scanId;
  const auto plan = PlanBuilder()
                        .tableScan(ROW("c0", BIGINT()))
                        .capturePlanNodeId(scanId)
                        .planNode();
  const auto task = makeSerialTask("tailBarrierRefusesSplits", plan);
  task->addSplit(scanId, makeSplit(file->getPath()));
  auto barrierFuture = task->requestBarrier(BarrierOptions{});
  VELOX_ASSERT_THROW(
      task->addSplit(scanId, makeSplit(file->getPath())),
      "Can't add new split under barrier processing");
  EXPECT_EQ(countRows(runSerial(*task)), 10);
  waitFor(barrierFuture);
  task->requestAbort().wait();
}

TEST_F(BarrierTest, withSplitsStore) {
  const auto file = writeToFile(makeSequence("c0", 10));
  core::PlanNodeId scanId;
  const auto plan = PlanBuilder()
                        .tableScan(ROW("c0", BIGINT()))
                        .capturePlanNodeId(scanId)
                        .planNode();
  const auto task = makeSerialTask("withSplitsStore", plan);
  for (auto i = 0; i < 3; ++i) {
    task->addSplit(scanId, makeSplit(file->getPath()));
  }
  size_t numQueued{0};
  task->withSplitsStore(
      scanId,
      [&](SplitsStore& store, std::vector<ContinuePromise>& /*promises*/) {
        numQueued = store.queuedSplits().size();
      });
  EXPECT_EQ(numQueued, 3);
  task->requestAbort().wait();
}

// A driver that takes a barrier ahead of the queued splits has finished the
// split it took before, and its custom store is told so.
TEST_F(BarrierTest, atHeadFinishesRunningSplit) {
  const auto file = writeToFile(makeSequence("c0", 10));
  core::PlanNodeId scanId;
  const auto plan = PlanBuilder()
                        .tableScan(ROW("c0", BIGINT()))
                        .capturePlanNodeId(scanId)
                        .planNode();
  OutputCollector collector;
  const auto task = makeParallelTask(
      "atHeadFinishesRunningSplit", plan, collector.consumer());
  std::vector<Split> splits;
  splits.push_back(makeSplit(file->getPath()));
  splits.push_back(makeSplit(file->getPath()));
  task->setSplitsStore(
      scanId, std::make_unique<RecordingSplitsStore>(std::move(splits)));
  const auto finishedDrivers = [&]() {
    std::vector<uint32_t> drivers;
    task->withSplitsStore(
        scanId, [&](SplitsStore& store, std::vector<ContinuePromise>&) {
          drivers = static_cast<RecordingSplitsStore&>(store).finishedDrivers();
        });
    return drivers;
  };
  task->start(1);
  for (auto i = 0; i < 1'000 && collector.numRows() < 10; ++i) {
    // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
    std::this_thread::sleep_for(std::chrono::milliseconds{10});
  }
  ASSERT_EQ(collector.numRows(), 10);
  EXPECT_TRUE(finishedDrivers().empty());

  auto barrierFuture =
      task->requestBarrier(BarrierOptions{.atHead = true, .hold = true});
  waitFor(barrierFuture);
  EXPECT_EQ(finishedDrivers(), std::vector<uint32_t>({0}));

  task->withSplitsStore(
      scanId, [](SplitsStore& store, std::vector<ContinuePromise>&) {
        static_cast<RecordingSplitsStore&>(store).open();
      });
  task->resumeAfterBarrier();
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*task));
  EXPECT_EQ(collector.numRows(), 20);
}

TEST_F(BarrierTest, parallelHoldThenResume) {
  const auto file = writeToFile(makeSequence("c0", 100));
  core::PlanNodeId scanId;
  const auto plan = PlanBuilder()
                        .tableScan(ROW("c0", BIGINT()))
                        .capturePlanNodeId(scanId)
                        .project({"c0 * 2 AS c1"})
                        .planNode();
  OutputCollector collector;
  const auto task =
      makeParallelTask("parallelHoldThenResume", plan, collector.consumer());
  task->start(2);

  // With no splits queued, every driver takes the barrier at once.
  auto barrierFuture =
      task->requestBarrier(BarrierOptions{.atHead = true, .hold = true});
  waitFor(barrierFuture);
  EXPECT_TRUE(task->barrierHeld());

  task->addSplit(scanId, makeSplit(file->getPath()));
  // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
  std::this_thread::sleep_for(std::chrono::milliseconds{200});
  EXPECT_EQ(collector.numRows(), 0);

  task->resumeAfterBarrier();
  task->noMoreSplits(scanId);
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*task));
  EXPECT_EQ(collector.numRows(), 100);
}

// A barrier on a hash join drains the probe pipeline only. The build pipeline
// has finished, so its drivers are gone, and the hash table serves every
// barrier.
TEST_F(BarrierTest, parallelHashJoin) {
  const auto probeFile = writeToFile(makeSequence("c0", 100));
  const auto buildFile = writeToFile(makeSequence("u0", 10));
  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId probeScanId;
  core::PlanNodeId buildScanId;
  const auto plan = PlanBuilder(planNodeIdGenerator)
                        .tableScan(ROW("c0", BIGINT()))
                        .capturePlanNodeId(probeScanId)
                        .hashJoin(
                            {"c0"},
                            {"u0"},
                            PlanBuilder(planNodeIdGenerator)
                                .tableScan(ROW("u0", BIGINT()))
                                .capturePlanNodeId(buildScanId)
                                .planNode(),
                            "",
                            {"c0", "u0"})
                        .planNode();
  OutputCollector collector;
  const auto task =
      makeParallelTask("parallelHashJoin", plan, collector.consumer());
  task->start(2);
  task->addSplit(buildScanId, makeSplit(buildFile->getPath()));
  task->noMoreSplits(buildScanId);

  for (auto i = 1; i <= 3; ++i) {
    task->addSplit(probeScanId, makeSplit(probeFile->getPath()));
    auto barrierFuture = task->requestBarrier();
    waitFor(barrierFuture);
    EXPECT_EQ(collector.numRows(), 10 * i);
    // Each driver of the probe pipeline signals one drain.
    EXPECT_EQ(collector.numDrains(), 2 * i);
  }
  task->noMoreSplits(probeScanId);
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*task));
  EXPECT_EQ(collector.numRows(), 30);
}

TEST_F(BarrierTest, hashJoinSupport) {
  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  const auto build = PlanBuilder(planNodeIdGenerator)
                         .tableScan(ROW("u0", BIGINT()))
                         .planNode();
  const auto join = [&](core::JoinType joinType) {
    return PlanBuilder(planNodeIdGenerator)
        .tableScan(ROW("c0", BIGINT()))
        .hashJoin(
            {"c0"},
            {"u0"},
            build,
            "",
            {core::isRightSemiFilterJoin(joinType) ? "u0" : "c0"},
            joinType)
        .planNode();
  };
  EXPECT_TRUE(join(core::JoinType::kInner)->supportsBarrier());
  EXPECT_TRUE(join(core::JoinType::kLeft)->supportsBarrier());
  EXPECT_TRUE(join(core::JoinType::kLeftSemiFilter)->supportsBarrier());
  EXPECT_TRUE(join(core::JoinType::kAnti)->supportsBarrier());
  EXPECT_FALSE(join(core::JoinType::kRight)->supportsBarrier());
  EXPECT_FALSE(join(core::JoinType::kFull)->supportsBarrier());
  EXPECT_FALSE(join(core::JoinType::kRightSemiFilter)->supportsBarrier());
}

// An exchange takes the barrier after all data of the remote tasks added
// before it, and reads remote tasks added later only after the barrier.
TEST_F(BarrierTest, exchange) {
  const auto rowType = ROW("c0", BIGINT());
  const auto makeProducer = [&](const std::string& taskId, int32_t numRows) {
    auto plan = PlanBuilder()
                    .values({makeSequence("c0", numRows)})
                    .partitionedOutput({}, 1)
                    .planNode();
    auto task = Task::create(
        taskId,
        core::PlanFragment{plan},
        0,
        core::QueryCtx::create(executor_.get()),
        Task::ExecutionMode::kParallel);
    task->start(1);
    return task;
  };
  const auto producer1 = makeProducer("local://barrier-producer-1", 30);
  const auto producer2 = makeProducer("local://barrier-producer-2", 50);

  core::PlanNodeId exchangeId;
  const auto plan = PlanBuilder()
                        .exchange(rowType, "Presto")
                        .capturePlanNodeId(exchangeId)
                        .project({"c0 + 1 AS c1"})
                        .planNode();
  OutputCollector collector;
  const auto consumer =
      makeParallelTask("local://barrier-consumer", plan, collector.consumer());
  consumer->start(2);

  consumer->addSplit(
      exchangeId,
      exec::Split(std::make_shared<RemoteConnectorSplit>(producer1->taskId())));
  auto barrierFuture = consumer->requestBarrier(BarrierOptions{.hold = true});
  waitFor(barrierFuture);
  EXPECT_EQ(collector.numRows(), 30);
  EXPECT_EQ(collector.numDrains(), 2);

  // A remote task added under the barrier is read only after it.
  consumer->addSplit(
      exchangeId,
      exec::Split(std::make_shared<RemoteConnectorSplit>(producer2->taskId())));
  consumer->noMoreSplits(exchangeId);
  // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
  std::this_thread::sleep_for(std::chrono::milliseconds{200});
  EXPECT_EQ(collector.numRows(), 30);
  EXPECT_FALSE(consumer->isFinished());

  consumer->resumeAfterBarrier();
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*consumer));
  EXPECT_EQ(collector.numRows(), 80);
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*producer1));
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*producer2));
}

// A barrier moves the rows a PartitionedOutput has serialized but not yet sent
// to the output buffer.
TEST_F(BarrierTest, partitionedOutputFlush) {
  const auto file = writeToFile(makeSequence("c0", 10));
  core::PlanNodeId scanId;
  const auto plan = PlanBuilder()
                        .tableScan(ROW("c0", BIGINT()))
                        .capturePlanNodeId(scanId)
                        .partitionedOutput({}, 1)
                        .planNode();
  const auto task = Task::create(
      "partitionedOutputFlush",
      core::PlanFragment{plan},
      0,
      core::QueryCtx::create(executor_.get()),
      Task::ExecutionMode::kParallel);
  task->start(1);
  task->addSplit(scanId, makeSplit(file->getPath()));
  auto barrierFuture = task->requestBarrier();
  waitFor(barrierFuture);

  const auto bufferStats =
      DefaultOutputBufferManager::getInstanceRef()->stats(task->taskId());
  ASSERT_TRUE(bufferStats.has_value());
  EXPECT_EQ(bufferStats->buffersStats.at(0).rowsBuffered, 10);
  task->requestAbort().wait();
}

// A barrier with hold lets the caller close the unit of work of a
// MaterializedPartitionedOutput and open the next one, with another partition
// count, before the rows after the barrier flow.
TEST_F(BarrierTest, materializedOutputUnitsOfWork) {
  constexpr std::string_view kTransport{"barrier-materialized"};
  const auto file = writeToFile(makeSequence("c0", 100));
  auto firstSink = std::make_shared<CountingExchangeSink>(2);
  auto secondSink = std::make_shared<CountingExchangeSink>(3);
  int32_t numSinks{0};
  auto manager = std::make_shared<MaterializedOutputBufferManager>(
      [&](const std::string&,
          const std::string&,
          memory::MemoryPool*) -> std::shared_ptr<ExchangeSink> {
        return numSinks++ == 0 ? firstSink : secondSink;
      },
      64L << 20);
  auto registry = OutputTransportRegistry::create(nullptr);
  registry->insert(std::string(kTransport), manager->transportEntry());
  auto queryCtx = core::QueryCtx::create(executor_.get());
  queryCtx->setRegistry(OutputTransportRegistry::kRegistryKey, registry);

  core::PlanNodeId scanId;
  const auto plan =
      PlanBuilder()
          .tableScan(ROW("c0", BIGINT()))
          .capturePlanNodeId(scanId)
          .partitionedOutput(
              {"c0"}, 2, false, {}, "CompactRow", std::string(kTransport))
          .planNode();
  const auto task = Task::create(
      "materializedOutputUnitsOfWork",
      core::PlanFragment{plan},
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel,
      Consumer{});
  task->start(2);
  task->addSplit(scanId, makeSplit(file->getPath()));
  auto barrierFuture = task->requestBarrier(BarrierOptions{.hold = true});
  waitFor(barrierFuture);

  auto buffer = manager->buffer(task->taskId());
  const auto closed = buffer->closeUnitOfWork();
  EXPECT_EQ(closed.numRows, 100);
  EXPECT_TRUE(firstSink->finished());
  EXPECT_EQ(
      firstSink->partitionBytes(0) + firstSink->partitionBytes(1),
      closed.numBytes);

  manager->openUnitOfWork(task->taskId(), "", 3);
  EXPECT_EQ(numSinks, 2);
  task->resumeAfterBarrier();
  task->addSplit(scanId, makeSplit(file->getPath()));
  task->noMoreSplits(scanId);
  ASSERT_TRUE(TaskMonitor::waitForCompletion(*task));

  EXPECT_TRUE(secondSink->finished());
  const auto lastClosed = manager->lastClosedUnitOfWork(task->taskId());
  ASSERT_TRUE(lastClosed.has_value());
  EXPECT_EQ(lastClosed->numRows, 100);
  // The rows after the barrier are partitioned three ways.
  for (auto partition = 0; partition < 3; ++partition) {
    EXPECT_GT(secondSink->partitionBytes(partition), 0);
  }
  EXPECT_EQ(
      firstSink->partitionBytes(0) + firstSink->partitionBytes(1),
      closed.numBytes);
}

// Each barrier closes the files a TableWriter has open and outputs their
// fragments; the rows after it go to new files.
TEST_F(BarrierTest, tableWriterClosesFiles) {
  const auto file = writeToFile(makeSequence("c0", 100));
  const auto outputDirectory = common::testutil::TempDirectoryPath::create();
  core::PlanNodeId scanId;
  const auto plan = PlanBuilder()
                        .tableScan(ROW("c0", BIGINT()))
                        .capturePlanNodeId(scanId)
                        .tableWrite(outputDirectory->getPath())
                        .planNode();
  const auto task = makeSerialTask("tableWriterClosesFiles", plan);

  // Returns the row count and the fragments of the output pages, and whether
  // the last one is the final page.
  struct WriterOutput {
    int64_t numRows{0};
    std::vector<std::string> fragments;
    bool lastPage{false};
  };
  const auto readOutput = [](const std::vector<RowVectorPtr>& pages) {
    WriterOutput output;
    for (const auto& page : pages) {
      const auto* rows = page->childAt(0)->as<SimpleVector<int64_t>>();
      const auto* fragments = page->childAt(1)->as<SimpleVector<StringView>>();
      const auto* context = page->childAt(2)->as<SimpleVector<StringView>>();
      for (auto i = 0; i < page->size(); ++i) {
        if (!rows->isNullAt(i)) {
          output.numRows += rows->valueAt(i);
        }
        if (!fragments->isNullAt(i)) {
          output.fragments.emplace_back(fragments->valueAt(i));
        }
      }
      output.lastPage =
          folly::parseJson(
              std::string(context->valueAt(
                  0)))[core::TableWriteTraits::klastPageContextKey]
              .asBool();
    }
    return output;
  };

  std::vector<std::string> allFragments;
  for (auto i = 0; i < 2; ++i) {
    task->addSplit(scanId, makeSplit(file->getPath()));
    auto barrierFuture = task->requestBarrier();
    const auto output = readOutput(runSerial(*task));
    waitFor(barrierFuture);
    EXPECT_EQ(output.numRows, 100);
    EXPECT_EQ(output.fragments.size(), 1);
    EXPECT_FALSE(output.lastPage);
    allFragments.insert(
        allFragments.end(), output.fragments.begin(), output.fragments.end());
  }
  EXPECT_NE(allFragments[0], allFragments[1]);

  task->noMoreSplits(scanId);
  const auto finalOutput = readOutput(runSerial(*task));
  EXPECT_TRUE(task->isFinished());
  EXPECT_EQ(finalOutput.numRows, 0);
  EXPECT_TRUE(finalOutput.lastPage);

  const auto written = PlanBuilder().tableScan(ROW("c0", BIGINT())).planNode();
  std::vector<exec::Split> splits;
  for (const auto& entry :
       std::filesystem::directory_iterator(outputDirectory->getPath())) {
    splits.push_back(makeSplit(entry.path().string()));
  }
  EXPECT_EQ(splits.size(), 2);
  EXPECT_EQ(
      AssertQueryBuilder(written)
          .splits(std::move(splits))
          .copyResults(pool())
          ->size(),
      200);
}

} // namespace
} // namespace facebook::velox::exec::test
