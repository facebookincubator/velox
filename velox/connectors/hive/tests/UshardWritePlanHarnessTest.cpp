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

// Measures partitioned write plans on retained DWRF files. Driven by env vars
// and skipped when USHARD_INPUT_DIR is unset. Local prototype harness.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <folly/Conv.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/init/Init.h>
#include <folly/json.h>
#include <gtest/gtest.h>

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Fs.h"
#include "velox/common/compression/Compression.h"
#include "velox/common/file/File.h"
#include "velox/common/file/FileIoContext.h"
#include "velox/common/memory/Memory.h"
#include "velox/connectors/hive/FileDataSink.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/core/QueryConfig.h"
#include "velox/core/QueryCtx.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/dwrf/reader/DwrfReader.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

namespace facebook::velox::connector::hive {
namespace {

using namespace facebook::velox::exec::test;

constexpr int64_t kGiB{1LL << 30};
const std::vector<std::string> kPartitionColumns{"ds", "node", "ushard"};
const std::vector<std::string> kOutputColumns{
    "doc_id",
    "column_name",
    "value",
    "checksum",
    "timestamp",
    "source_subset",
    "ds",
    "node",
    "ushard"};

std::string envOr(const char* name, const std::string& fallback) {
  const char* value = std::getenv(name);
  return value == nullptr || *value == '\0' ? fallback : std::string(value);
}

int64_t envOr(const char* name, int64_t fallback) {
  const char* value = std::getenv(name);
  return value == nullptr || *value == '\0' ? fallback : std::stoll(value);
}

std::vector<std::string> split(const std::string& text) {
  std::vector<std::string> parts;
  folly::split(',', text, parts, true);
  return parts;
}

struct RunConfig {
  std::string inputDir;
  int64_t numFiles{0};
  std::vector<std::string> arms;
  std::string outputRoot;
  std::string runName;
  int64_t capBytes{0};
  int64_t referenceCapBytes{0};
  int64_t scanDrivers{0};
  std::string calibrationDir;
  int64_t readThreads{0};
  int64_t minFreeBytes{0};
  int64_t armTimeoutMs{0};

  static RunConfig fromEnv() {
    RunConfig config;
    config.inputDir = envOr("USHARD_INPUT_DIR", std::string());
    config.numFiles = envOr("USHARD_NUM_FILES", int64_t{0});
    config.arms = split(envOr("USHARD_ARMS", std::string("A0,A0ref,A1,A1U,B")));
    config.outputRoot = envOr(
        "USHARD_OUTPUT_ROOT",
        std::string("/data/users/dofu/ushard_sort_data/out"));
    config.capBytes = envOr("USHARD_CAP_BYTES", 8 * kGiB);
    config.referenceCapBytes = envOr("USHARD_REFERENCE_CAP_BYTES", 64 * kGiB);
    config.scanDrivers = envOr("USHARD_SCAN_DRIVERS", int64_t{1});
    config.runName = envOr(
        "USHARD_RUN_NAME",
        fmt::format("files{}_drivers{}", config.numFiles, config.scanDrivers));
    config.calibrationDir = envOr(
        "USHARD_CALIBRATION_DIR",
        std::string("/data/users/dofu/ushard_sort_data/arm1_ushard0"));
    config.readThreads = envOr("USHARD_READ_THREADS", int64_t{16});
    config.minFreeBytes = envOr("USHARD_MIN_FREE_BYTES", 60'000'000'000LL);
    config.armTimeoutMs = envOr("USHARD_ARM_TIMEOUT_MS", int64_t{1'200'000});
    return config;
  }
};

// One write plan under test. A non-empty 'sortKeys' adds the partial OrderBy
// and turns on clustered partition write.
struct ArmSpec {
  std::string name;
  std::vector<std::string> sortKeys;
  bool assignRowId{false};
  std::optional<uint64_t> writerFlushThresholdBytes;
  bool referenceCap{false};
};

const std::vector<ArmSpec>& armSpecs() {
  static const std::vector<ArmSpec> kArms{
      {"A0", {}, false, std::nullopt, false},
      {"A0ref", {}, false, std::nullopt, true},
      {"A1", {"ds", "node", "ushard", "row_id"}, true, std::nullopt, false},
      {"A1U", {"ds", "node", "ushard"}, false, std::nullopt, false},
      {"B", {}, false, 16ULL << 20, false},
  };
  return kArms;
}

const ArmSpec& armSpec(const std::string& name) {
  for (const auto& spec : armSpecs()) {
    if (spec.name == name) {
      return spec;
    }
  }
  VELOX_FAIL("Unknown arm: {}", name);
}

std::vector<std::string> listFiles(const std::string& dir) {
  std::vector<std::string> files;
  for (const auto& entry : fs::recursive_directory_iterator(dir)) {
    if (entry.is_regular_file()) {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

struct Footer {
  RowTypePtr type;
  std::string compression;
  uint32_t numStripes{0};
  uint64_t numRows{0};
  uint64_t numBytes{0};
  std::string writerName;
  std::vector<uint64_t> rowsPerStripe;
};

Footer readFooter(const std::string& path, memory::MemoryPool& pool) {
  dwio::common::ReaderOptions options(&pool);
  auto reader = dwrf::DwrfReader::create(
      std::make_unique<dwio::common::BufferedInput>(
          std::make_shared<LocalReadFile>(path), FileIoContext{.pool = &pool}),
      options);
  return Footer{
      reader->rowType(),
      common::compressionKindToString(reader->getCompression()),
      reader->getNumberOfStripes(),
      reader->numberOfRows().value_or(0),
      reader->getFileLength(),
      reader->getWriterName(),
      reader->getRowsPerStripe()};
}

folly::dynamic footerJson(const std::string& path, const Footer& footer) {
  folly::dynamic stripes = folly::dynamic::array;
  for (const auto rows : footer.rowsPerStripe) {
    stripes.push_back(rows);
  }
  return folly::dynamic::object("path", path)("type", footer.type->toString())(
      "compression", footer.compression)("stripes", footer.numStripes)(
      "rows", footer.numRows)("bytes", footer.numBytes)(
      "writerName", footer.writerName)("rowsPerStripe", stripes);
}

// Row hash digests of one file. 'sum' and 'xorValue' do not depend on row
// order. 'rolling' does.
struct Digest {
  uint64_t numRows{0};
  uint64_t sum{0};
  uint64_t xorValue{0};
  uint64_t rolling{0};

  void add(const RowVectorPtr& batch) {
    std::vector<VectorPtr> columns;
    for (const auto& child : batch->children()) {
      columns.push_back(BaseVector::loadedVectorShared(child));
    }
    for (vector_size_t row = 0; row < batch->size(); ++row) {
      uint64_t hash = columns[0]->hashValueAt(row);
      for (size_t column = 1; column < columns.size(); ++column) {
        hash = bits::hashMix(hash, columns[column]->hashValueAt(row));
      }
      sum += hash;
      xorValue ^= hash;
      rolling = bits::hashMix(rolling, hash);
    }
    numRows += batch->size();
  }
};

std::string hex(uint64_t value) {
  return fmt::format("{:016x}", value);
}

Digest digestFile(const std::string& path, const RowTypePtr& type) {
  core::PlanNodeId scanId;
  const auto plan =
      PlanBuilder().tableScan(type).capturePlanNodeId(scanId).planNode();
  auto task = exec::Task::create(
      fmt::format("read_{}", std::hash<std::string>{}(path)),
      core::PlanFragment{plan},
      0,
      core::QueryCtx::create(),
      exec::Task::ExecutionMode::kSerial);
  task->addSplit(
      scanId, exec::Split(HiveConnectorTestBase::makeHiveConnectorSplit(path)));
  task->noMoreSplits(scanId);
  Digest digest;
  while (auto batch = task->next()) {
    digest.add(batch);
  }
  return digest;
}

class UshardWritePlanHarnessTest : public HiveConnectorTestBase {
 protected:
  static void setupLargeMemory() {
    setupMemory(160 * kGiB, 144 * kGiB, 0, 512 << 20, 0, 0, 0);
  }

  static void SetUpTestCase() {
    HiveConnectorTestBase::SetUpTestCase();
    setupLargeMemory();
  }

  void TearDown() override {
    // SetUp skips the base setup when there is no input.
    if (config_.inputDir.empty()) {
      return;
    }
    HiveConnectorTestBase::TearDown();
    setupLargeMemory();
  }

  void SetUp() override {
    config_ = RunConfig::fromEnv();
    if (config_.inputDir.empty()) {
      GTEST_SKIP() << "USHARD_INPUT_DIR is unset";
    }
    HiveConnectorTestBase::SetUp();
    inputFiles_ = listFiles(config_.inputDir);
    if (config_.numFiles > 0 &&
        config_.numFiles < static_cast<int64_t>(inputFiles_.size())) {
      inputFiles_.resize(config_.numFiles);
    }
    executor_ =
        std::make_unique<folly::CPUThreadPoolExecutor>(config_.scanDrivers + 4);
  }

  // Footers of the files read in parallel.
  std::vector<Footer> readFooters(const std::vector<std::string>& files) {
    std::vector<Footer> footers(files.size());
    parallelFor(files.size(), [&](size_t index) {
      footers[index] = readFooter(files[index], *pool());
    });
    return footers;
  }

  void parallelFor(size_t count, const std::function<void(size_t)>& body) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> threads;
    std::mutex errorMutex;
    std::exception_ptr error;
    threads.reserve(folly::to<size_t>(config_.readThreads));
    for (int64_t i = 0; i < config_.readThreads; ++i) {
      threads.emplace_back([&]() {
        for (size_t index = next++; index < count; index = next++) {
          try {
            body(index);
          } catch (...) {
            std::lock_guard<std::mutex> lock(errorMutex);
            error = std::current_exception();
          }
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    if (error) {
      std::rethrow_exception(error);
    }
  }

  void writeJson(const std::string& path, const folly::dynamic& json) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream out(path);
    out << folly::toPrettyJson(json) << "\n";
    LOG(INFO) << "Wrote " << path;
  }

  std::string writerCompression() {
    const auto files = listFiles(config_.calibrationDir);
    if (files.empty()) {
      return "zstd";
    }
    return readFooter(files.front(), *pool()).compression;
  }

  core::PlanNodePtr makePlan(
      const ArmSpec& arm,
      const RowTypePtr& inputType,
      const std::string& outputDir,
      std::map<std::string, core::PlanNodeId>& nodeIds) {
    auto generator = std::make_shared<core::PlanNodeIdGenerator>();
    PlanBuilder builder(generator);
    builder.tableScan(inputType)
        .capturePlanNodeId(nodeIds["TableScan"])
        .project(
            {"doc_id",
             "column_name",
             "value",
             "checksum",
             "timestamp",
             "'join-0' AS source_subset",
             "'2026-11-17' AS ds",
             "'A:2568688353380989:J' AS node",
             "CAST(crc32(reverse(to_big_endian_64(doc_id))) / CAST(16777216 AS BIGINT) AS VARCHAR) AS ushard"})
        .capturePlanNodeId(nodeIds["Project"]);
    if (config_.scanDrivers > 1) {
      builder.localGather().capturePlanNodeId(nodeIds["LocalGather"]);
    }
    if (!arm.sortKeys.empty()) {
      if (arm.assignRowId) {
        builder.assignUniqueId("row_id").capturePlanNodeId(
            nodeIds["AssignUniqueId"]);
      }
      builder.orderBy(arm.sortKeys, true).capturePlanNodeId(nodeIds["OrderBy"]);
      if (arm.assignRowId) {
        builder.project(kOutputColumns)
            .capturePlanNodeId(nodeIds["ProjectDropRowId"]);
      }
    }
    return builder.startTableWriter()
        .outputDirectoryPath(outputDir)
        .partitionBy(kPartitionColumns)
        .fileFormat(dwio::common::FileFormat::DWRF)
        .compressionKind(common::stringToCompressionKind(compression_))
        .endTableWriter()
        .capturePlanNodeId(nodeIds["TableWrite"])
        .planNode();
  }

  folly::dynamic planStatsJson(
      const exec::TaskStats& taskStats,
      const std::map<std::string, core::PlanNodeId>& nodeIds,
      uint64_t& cpuNanos) {
    const auto planStats = exec::toPlanStats(taskStats);
    folly::dynamic operators = folly::dynamic::object;
    cpuNanos = 0;
    for (const auto& [label, id] : nodeIds) {
      const auto it = planStats.find(id);
      if (it == planStats.end()) {
        continue;
      }
      const auto& stats = it->second;
      cpuNanos += stats.cpuWallTiming.cpuNanos;
      folly::dynamic custom = folly::dynamic::object;
      for (const auto& [name, metric] : stats.customStats) {
        custom[name] = folly::dynamic::object("sum", metric.sum)(
            "count", metric.count)("min", metric.min)("max", metric.max);
      }
      operators[label] = folly::dynamic::object("planNodeId", id)(
          "cpuNanos", stats.cpuWallTiming.cpuNanos)(
          "wallNanos", stats.cpuWallTiming.wallNanos)(
          "inputRows", stats.inputRows)("outputRows", stats.outputRows)(
          "peakMemoryBytes", stats.peakMemoryBytes)(
          "spilledInputBytes", stats.spilledInputBytes)(
          "spilledBytes", stats.spilledBytes)("spilledRows", stats.spilledRows)(
          "spilledPartitions", stats.spilledPartitions)(
          "spilledFiles", stats.spilledFiles)("numDrivers", stats.numDrivers)(
          "customStats", custom);
    }
    return operators;
  }

  // Reads back every output file: footer facts and row digests.
  folly::dynamic readBack(const std::string& outputDir) {
    const auto files = listFiles(outputDir);
    std::vector<folly::dynamic> results(files.size());
    parallelFor(files.size(), [&](size_t index) {
      const auto& path = files[index];
      const auto footer = readFooter(path, *pool());
      const auto digest = digestFile(path, footer.type);
      VELOX_CHECK_EQ(
          digest.numRows,
          footer.numRows,
          "Digest row count must match the footer row count: {}",
          path);
      const auto relative = fs::relative(path, outputDir);
      results[index] =
          folly::dynamic::object("partition", relative.parent_path().string())(
              "file", relative.filename().string())("bytes", footer.numBytes)(
              "rows", footer.numRows)("stripes", footer.numStripes)(
              "compression", footer.compression)("sum", hex(digest.sum))(
              "xor", hex(digest.xorValue))("rolling", hex(digest.rolling));
    });
    folly::dynamic array = folly::dynamic::array;
    for (auto& result : results) {
      array.push_back(std::move(result));
    }
    return array;
  }

  folly::dynamic runArm(const ArmSpec& arm, const RowTypePtr& inputType) {
    const auto armDir =
        fs::path(config_.outputRoot) / config_.runName / arm.name;
    fs::remove_all(armDir);
    const auto dataDir = armDir / "data";
    const auto spillDir = armDir / "spill";
    fs::create_directories(dataDir);
    fs::create_directories(spillDir);

    std::map<std::string, core::PlanNodeId> nodeIds;
    const auto plan = makePlan(arm, inputType, dataDir.string(), nodeIds);
    const int64_t capBytes =
        arm.referenceCap ? config_.referenceCapBytes : config_.capBytes;
    const auto queryId =
        fmt::format("{}_{}_{}", config_.runName, arm.name, ++querySequence_);
    auto queryCtx =
        core::QueryCtx::Builder()
            .executor(executor_.get())
            .pool(memory::memoryManager()->addRootPool(queryId, capBytes))
            .queryId(queryId)
            .build();

    std::vector<exec::Split> splits;
    splits.reserve(inputFiles_.size());
    for (const auto& path : inputFiles_) {
      splits.emplace_back(makeHiveConnectorSplit(path));
    }

    AssertQueryBuilder queryBuilder(plan);
    queryBuilder.queryCtx(queryCtx)
        .maxDrivers(folly::to<int32_t>(config_.scanDrivers))
        .splits(nodeIds.at("TableScan"), std::move(splits))
        .spillDirectory(spillDir.string())
        .config(core::QueryConfig::kSpillEnabled, true)
        .config(core::QueryConfig::kOrderBySpillEnabled, true)
        .config(core::QueryConfig::kWriterSpillEnabled, true)
        .config(core::QueryConfig::kSpillCompressionKind, std::string("zstd"))
        .config(core::QueryConfig::kMaxSpillBytes, int64_t{20LL << 40})
        .config(core::QueryConfig::kTaskWriterCount, 1)
        .config(core::QueryConfig::kTaskPartitionedWriterCount, 1)
        .connectorSessionProperty(
            kHiveConnectorId,
            HiveConfig::kMaxPartitionsPerWritersSession,
            "1024")
        .connectorSessionProperty(
            kHiveConnectorId,
            HiveConfig::kClusteredPartitionWriteSession,
            arm.sortKeys.empty() ? "false" : "true");
    if (arm.writerFlushThresholdBytes.has_value()) {
      queryBuilder.config(
          core::QueryConfig::kWriterFlushThresholdBytes,
          static_cast<int64_t>(arm.writerFlushThresholdBytes.value()));
    }

    folly::dynamic result = folly::dynamic::object("arm", arm.name)(
        "run", config_.runName)("numInputFiles", inputFiles_.size())(
        "scanDrivers", config_.scanDrivers)("capBytes", capBytes)(
        "compression", compression_)("plan", plan->toString(true, true));
    const int64_t timeoutMs = envOr(
        fmt::format("USHARD_TIMEOUT_MS_{}", arm.name).c_str(),
        config_.armTimeoutMs);
    std::shared_ptr<exec::Task> task;
    // Aborts the query when it runs past the arm timeout, after recording the
    // operator stats it reached.
    std::mutex watchdogMutex;
    std::condition_variable watchdogDone;
    bool finished{false};
    bool timedOut{false};
    folly::dynamic statsAtTimeout = nullptr;
    std::thread watchdog([&]() {
      std::unique_lock<std::mutex> lock(watchdogMutex);
      if (watchdogDone.wait_for(
              lock, std::chrono::milliseconds(timeoutMs), [&]() {
                return finished;
              })) {
        return;
      }
      timedOut = true;
      for (const auto& running : exec::Task::getRunningTasks()) {
        if (running->queryCtx().get() == queryCtx.get()) {
          uint64_t cpuNanos{0};
          statsAtTimeout =
              planStatsJson(running->taskStats(), nodeIds, cpuNanos);
          statsAtTimeout["cpuNanos"] = cpuNanos;
          running->requestAbort();
        }
      }
    });
    const auto start = std::chrono::steady_clock::now();
    try {
      queryBuilder.copyResults(pool(), task);
      result["status"] = "ok";
    } catch (const std::exception& e) {
      result["status"] = "failed";
      const auto* veloxError = dynamic_cast<const VeloxException*>(&e);
      result["error"] =
          veloxError != nullptr ? veloxError->message() : e.what();
      LOG(ERROR) << arm.name << " failed: " << e.what();
    }
    result["wallMs"] = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - start)
                           .count();
    {
      std::lock_guard<std::mutex> lock(watchdogMutex);
      finished = true;
    }
    watchdogDone.notify_all();
    watchdog.join();
    if (timedOut) {
      result["status"] = "timeout";
      result["timeoutMs"] = timeoutMs;
      result["operatorsAtTimeout"] = statsAtTimeout;
    }
    result["queryPoolPeakBytes"] = queryCtx->pool()->peakBytes();
    if (task != nullptr) {
      uint64_t cpuNanos{0};
      result["operators"] = planStatsJson(task->taskStats(), nodeIds, cpuNanos);
      result["cpuNanos"] = cpuNanos;
      task.reset();
    }
    queryCtx.reset();
    fs::remove_all(spillDir);

    if (result["status"] == "ok") {
      const auto files = readBack(dataDir.string());
      std::map<std::string, int64_t> filesPerPartition;
      int64_t totalBytes{0};
      int64_t totalRows{0};
      for (const auto& file : files) {
        ++filesPerPartition[file["partition"].asString()];
        totalBytes += file["bytes"].asInt();
        totalRows += file["rows"].asInt();
      }
      folly::dynamic perPartition = folly::dynamic::object;
      for (const auto& [partition, count] : filesPerPartition) {
        perPartition[partition] = count;
      }
      result["numPartitions"] = filesPerPartition.size();
      result["numFiles"] = files.size();
      result["filesPerPartition"] = perPartition;
      result["totalBytes"] = totalBytes;
      result["totalRows"] = totalRows;
      result["files"] = files;
      if (static_cast<int64_t>(fs::space(armDir).available) <
          config_.minFreeBytes) {
        LOG(WARNING) << "Low disk space, deleting " << dataDir;
        fs::remove_all(dataDir);
        result["outputDeleted"] = true;
      }
    }
    writeJson((armDir.parent_path() / (arm.name + ".json")).string(), result);
    return result;
  }

  RunConfig config_;
  std::vector<std::string> inputFiles_;
  std::unique_ptr<folly::CPUThreadPoolExecutor> executor_;
  std::string compression_;
  int64_t querySequence_{0};
};

TEST_F(UshardWritePlanHarnessTest, calibrate) {
  folly::dynamic calibration = folly::dynamic::object;
  folly::dynamic arm1Files = folly::dynamic::array;
  for (const auto& path : listFiles(config_.calibrationDir)) {
    arm1Files.push_back(footerJson(path, readFooter(path, *pool())));
  }
  calibration["arm1Files"] = arm1Files;

  const auto footers = readFooters(inputFiles_);
  int64_t totalRows{0};
  int64_t totalBytes{0};
  int64_t totalStripes{0};
  std::map<std::string, int64_t> types;
  std::map<std::string, int64_t> compressions;
  for (const auto& footer : footers) {
    totalRows += folly::to<int64_t>(footer.numRows);
    totalBytes += folly::to<int64_t>(footer.numBytes);
    totalStripes += footer.numStripes;
    ++types[footer.type->toString()];
    ++compressions[footer.compression];
  }
  folly::dynamic typeCounts = folly::dynamic::object;
  for (const auto& [type, count] : types) {
    typeCounts[type] = count;
  }
  folly::dynamic compressionCounts = folly::dynamic::object;
  for (const auto& [kind, count] : compressions) {
    compressionCounts[kind] = count;
  }
  calibration["input"] = folly::dynamic::object("dir", config_.inputDir)(
      "numFiles", footers.size())("totalRows", totalRows)(
      "totalBytes", totalBytes)("totalStripes", totalStripes)(
      "types", typeCounts)("compressions", compressionCounts)(
      "firstFile", footerJson(inputFiles_.front(), footers.front()));
  writeJson(
      (fs::path(config_.outputRoot) / config_.runName / "calibration.json")
          .string(),
      calibration);
}

TEST_F(UshardWritePlanHarnessTest, runArms) {
  compression_ = writerCompression();
  const auto footers = readFooters(inputFiles_);
  int64_t inputRows{0};
  for (const auto& footer : footers) {
    inputRows += folly::to<int64_t>(footer.numRows);
  }
  const auto inputType = footers.front().type;
  writeJson(
      (fs::path(config_.outputRoot) / config_.runName / "input.json").string(),
      folly::dynamic::object("numFiles", inputFiles_.size())(
          "inputRows", inputRows)("type", inputType->toString())(
          "compression", compression_));

  std::map<std::string, std::string> statuses;
  for (const auto& name : config_.arms) {
    const bool baselineRan = statuses.count("A0") > 0;
    if (name == "A0ref" && baselineRan && statuses.at("A0") == "ok") {
      LOG(INFO) << "Skipping A0ref: A0 finished under the cap";
      continue;
    }
    if (auto* cache = cache::AsyncDataCache::getInstance()) {
      cache->clear();
    }
    LOG(INFO) << "Running arm " << name;
    const auto result = runArm(armSpec(name), inputType);
    statuses[name] = result["status"].asString();
    LOG(INFO) << "Arm " << name << ": " << statuses[name] << " in "
              << result["wallMs"].asInt() << " ms";
  }
}

} // namespace
} // namespace facebook::velox::connector::hive

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  folly::Init init{&argc, &argv, false};
  return RUN_ALL_TESTS();
}
