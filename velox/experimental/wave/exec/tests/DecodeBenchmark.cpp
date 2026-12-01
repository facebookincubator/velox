/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

// Measures how fast the GPU (Wave) and the CPU (Velox) decode the files of a
// data set, each with a range of parallelism.
//
// A data set is a directory of files of one format, found by extension:
// .nimble, and later .parquet or .dwrf. --source_dir names one data set, or a
// directory whose subdirectories are data sets. Each run scans all files
// with a table scan of all columns, or the first --max_columns. The CPU runs
// load every column on the driver threads.
//
// --generate writes synthetic data sets shaped like recommendation training
// data (see TrainingDataGenerator.h) to subdirectories of --source_dir, one
// per --generate_modes entry. --gen_config gives the properties of the data,
// e.g. data/training/ig.json for files like Instagram training files:
//   trivial_openzl: Trivial encoding everywhere, OpenZL compression.
//   best_openzl:    the writer's choice of encodings, OpenZL compression.
//   best:           the writer's choice of encodings, no compression.
//
// Example:
//   decode_benchmark --generate --source_dir=/tmp/decode_bench
//   decode_benchmark --source_dir=/tmp/decode_bench --cpu_threads=1,8,32
//       --gpu_drivers=1,2 --gpu_streams=1,4

#include <cuda_runtime.h> // @manual
#include <fmt/format.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/init/Init.h>
#include <gflags/gflags.h>
#include <sys/resource.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <mutex>

#include "velox/common/file/File.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/memory/Memory.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/common/ReaderFactory.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"
#include "velox/experimental/wave/exec/tests/TrainingDataGenerator.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"

// NOLINTNEXTLINE(facebook-hte-PreventUseOfDeclareGflag)
DECLARE_int32(max_streams_per_driver);

DEFINE_string(
    source_dir,
    "",
    "Data set directory, or a directory of data set directories");
DEFINE_string(
    cpu_threads,
    "1,2,4,8,16,32",
    "Comma separated CPU driver counts. Empty for no CPU runs");
DEFINE_string(
    gpu_drivers,
    "1,2,4",
    "Comma separated GPU driver counts. Empty for no GPU runs");
DEFINE_string(
    gpu_streams,
    "1,2,4",
    "Comma separated GPU streams per driver, combined with each driver count");
DEFINE_int32(repeats, 3, "Timed runs of each configuration");
DEFINE_bool(
    check_gpu,
    true,
    "Before the timed GPU runs, decode on the GPU into host vectors and "
    "compare checksums of all columns with the CPU");
DEFINE_int32(
    io_threads,
    16,
    "Threads of the IO executor of the connector, 0 for reading on the "
    "driver threads");
DEFINE_int32(max_columns, 0, "Scan the first n columns. 0 for all");

DEFINE_bool(generate, false, "Write synthetic data sets to --source_dir");
DEFINE_string(
    generate_modes,
    "trivial_openzl,best_openzl,best",
    "Data sets to generate: <trivial|best>[_<openzl|zstd>]");
DEFINE_int32(gen_threads, 16, "Threads that write files");
DEFINE_string(
    gen_config,
    "",
    "JSON file with the properties of the generated data "
    "(TrainingDataConfig), e.g. exec/tests/data/training/ig.json. Empty for "
    "defaultTrainingDataConfig()");
DEFINE_int32(
    gen_files,
    0,
    "Files per data set, overrides the config if not 0. Each file is a split");
DEFINE_int32(
    gen_stripes_per_file,
    0,
    "Stripes per file, overrides the config if not 0");
DEFINE_uint64(
    gen_seed,
    0,
    "Seed of the synthetic data, overrides the config if not 0");

namespace facebook::velox::wave::test {
namespace {

const std::string kConnectorId = "decode-bench-hive";

// True when the Wave driver adapter may turn the scan into a GPU scan.
std::atomic<bool> useGpu{false};

std::vector<int32_t> parseInts(const std::string& text) {
  std::vector<int32_t> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) {
      values.push_back(std::stoi(item));
    }
  }
  return values;
}

// Registers the Wave driver adapter so that it applies only while 'useGpu'
// is set. The CPU runs use the same process and plans.
void registerGatedWave() {
  registerWave();
  for (auto& adapter : exec::DriverFactory::adapters) {
    if (adapter.label == "Wave") {
      adapter.adapt = [inner = adapter.adapt](
                          const exec::DriverFactory& factory,
                          exec::Driver& driver) {
        return useGpu && inner(factory, driver);
      };
    }
  }
  WaveHiveDataSource::registerConnector();
  NimbleSplitReader::registerFactory();
}

void generate(memory::MemoryPool& rootPool) {
  VELOX_USER_CHECK(!FLAGS_source_dir.empty(), "--source_dir is required");
  std::stringstream modes(FLAGS_generate_modes);
  std::string mode;
  while (std::getline(modes, mode, ',')) {
    auto config = FLAGS_gen_config.empty()
        ? defaultTrainingDataConfig(/*denseAsFlatMap=*/false)
        : readTrainingDataConfig(FLAGS_gen_config);
    if (FLAGS_gen_files != 0) {
      config.numFiles = FLAGS_gen_files;
    }
    if (FLAGS_gen_stripes_per_file != 0) {
      config.stripesPerFile = FLAGS_gen_stripes_per_file;
    }
    if (FLAGS_gen_seed != 0) {
      config.seed = FLAGS_gen_seed;
    }
    if (mode.starts_with("trivial")) {
      config.encoding = LeafEncoding::kTrivial;
    } else {
      VELOX_USER_CHECK(mode.starts_with("best"), "Bad mode: {}", mode);
    }
    if (mode.ends_with("_openzl")) {
      config.compression = facebook::nimble::CompressionType::OpenZL;
    } else if (mode.ends_with("_zstd")) {
      config.compression = facebook::nimble::CompressionType::Zstd;
    }
    const auto directory = fmt::format("{}/{}", FLAGS_source_dir, mode);
    std::filesystem::remove_all(directory);
    const auto start = std::chrono::steady_clock::now();
    const auto bytes =
        writeTrainingData(config, directory, FLAGS_gen_threads, rootPool);
    std::cout << fmt::format(
                     "Generated {}: {} files, {} rows, {:.1f} MB in {:.1f} s",
                     directory,
                     config.numFiles,
                     int64_t(config.numFiles) * config.stripesPerFile *
                         config.rowsPerStripe,
                     static_cast<double>(bytes) / 1e6,
                     std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start)
                         .count())
              << std::endl;
  }
}

// Files of one format in a directory.
struct DataSet {
  std::string name;
  dwio::common::FileFormat format{dwio::common::FileFormat::NIMBLE};
  std::vector<std::string> files;
  int64_t fileBytes{0};
  RowTypePtr type;
};

std::optional<dwio::common::FileFormat> formatOf(
    const std::filesystem::path& path) {
  const auto extension = path.extension().string();
  if (extension == ".nimble") {
    return dwio::common::FileFormat::NIMBLE;
  }
  if (extension == ".parquet") {
    return dwio::common::FileFormat::PARQUET;
  }
  if (extension == ".dwrf" || extension == ".orc") {
    return dwio::common::FileFormat::DWRF;
  }
  return std::nullopt;
}

RowTypePtr readSchema(
    const std::string& path,
    dwio::common::FileFormat format,
    memory::MemoryPool& pool) {
  auto factory = dwio::common::getReaderFactory(format);
  VELOX_USER_CHECK_NOT_NULL(
      factory,
      "No reader for format: {}",
      dwio::common::FileFormatName::toName(format));
  dwio::common::ReaderOptions options(&pool);
  options.setFileFormat(format);
  auto file = std::make_shared<LocalReadFile>(path);
  auto reader = factory->createReader(
      std::make_unique<dwio::common::BufferedInput>(
          file, FileIoContext{.pool = &pool}),
      options);
  return reader->rowType();
}

// Returns the data set in 'directory', or nullopt if it has no data files.
std::optional<DataSet> openDataSet(
    const std::filesystem::path& directory,
    memory::MemoryPool& pool) {
  DataSet dataSet;
  dataSet.name = directory.filename().string();
  std::optional<dwio::common::FileFormat> format;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const auto fileFormat = formatOf(entry.path());
    if (!fileFormat.has_value()) {
      continue;
    }
    VELOX_USER_CHECK(
        !format.has_value() || *format == *fileFormat,
        "Data set mixes formats: {}",
        directory.string());
    format = fileFormat;
    dataSet.files.push_back(entry.path().string());
    dataSet.fileBytes += static_cast<int64_t>(entry.file_size());
  }
  if (dataSet.files.empty()) {
    return std::nullopt;
  }
  std::sort(dataSet.files.begin(), dataSet.files.end());
  dataSet.format = *format;
  dataSet.type = readSchema(dataSet.files[0], dataSet.format, pool);
  return dataSet;
}

std::vector<DataSet> openDataSets(
    const std::string& path,
    memory::MemoryPool& pool) {
  std::vector<DataSet> dataSets;
  if (auto dataSet = openDataSet(path, pool)) {
    dataSets.push_back(std::move(*dataSet));
    return dataSets;
  }
  std::vector<std::filesystem::path> directories;
  for (const auto& entry : std::filesystem::directory_iterator(path)) {
    if (entry.is_directory()) {
      directories.push_back(entry.path());
    }
  }
  std::sort(directories.begin(), directories.end());
  for (const auto& directory : directories) {
    if (auto dataSet = openDataSet(directory, pool)) {
      dataSets.push_back(std::move(*dataSet));
    }
  }
  return dataSets;
}

// Result of one scan of a data set.
struct ScanResult {
  double seconds{0};
  // User plus system CPU seconds of the process during the scan.
  double cpuSeconds{0};
  int64_t rows{0};
  // Flat size of the decoded vectors, if measured.
  int64_t bytes{0};
  // Per column, the sum of the hashes of the values, if measured. The sum
  // does not depend on the order of the rows.
  std::vector<uint64_t> checksums;
};

double processCpuSeconds() {
  struct rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  auto seconds = [](const timeval& t) {
    return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_usec) / 1e6;
  };
  return seconds(usage.ru_utime) + seconds(usage.ru_stime);
}

enum class ScanMode {
  // Timed. The CPU loads every column on the drivers. The GPU decodes every
  // column and counts the rows on the device, so that no column data moves
  // to the host.
  kTimed,
  // Untimed. Loads every column into host vectors and measures their flat
  // size and checksums.
  kCheck,
};

class DecodeBenchmark {
 public:
  explicit DecodeBenchmark(int32_t maxThreads)
      : rootPool_(memory::memoryManager()->addRootPool("DecodeBenchmark")),
        pool_(rootPool_->addLeafChild("DecodeBenchmark")),
        executor_(
            std::make_shared<folly::CPUThreadPoolExecutor>(
                std::max(maxThreads, 1))) {}

  memory::MemoryPool& rootPool() {
    return *rootPool_;
  }

  memory::MemoryPool& pool() {
    return *pool_;
  }

  // Scans all files of 'dataSet' with 'numDrivers' drivers on the GPU or the
  // CPU.
  ScanResult scan(
      const DataSet& dataSet,
      const RowTypePtr& outputType,
      bool gpu,
      int32_t numDrivers,
      ScanMode mode) {
    useGpu = gpu;
    const bool countOnDevice = gpu && mode == ScanMode::kTimed;
    core::PlanNodeId scanId;
    auto builder = exec::test::PlanBuilder(pool_.get());
    builder.startTableScan()
        .connectorId(kConnectorId)
        .outputType(outputType)
        .dataColumns(dataSet.type)
        .endTableScan()
        .capturePlanNodeId(scanId);
    if (countOnDevice) {
      builder.singleAggregation({}, {"sum(1)"});
    }
    auto plan = builder.planNode();
    std::atomic<int64_t> rows{0};
    std::atomic<int64_t> bytes{0};
    std::mutex checksumMutex;
    std::vector<uint64_t> checksums(outputType->size(), 0);
    auto queryCtx = core::QueryCtx::create(
        executor_.get(),
        core::QueryConfig({}),
        {},
        nullptr,
        nullptr,
        nullptr,
        fmt::format("decode_benchmark_{}", ++queryCounter_));
    // Runs on the driver threads. Loads lazy columns so that the CPU decodes
    // on the drivers.
    exec::Consumer consumer = [&](RowVectorPtr data, bool, ContinueFuture*) {
      if (data == nullptr) {
        return exec::BlockingReason::kNotBlocked;
      }
      if (countOnDevice) {
        const auto* counts = data->childAt(0)->as<SimpleVector<int64_t>>();
        for (auto i = 0; i < data->size(); ++i) {
          rows += counts->isNullAt(i) ? 0 : counts->valueAt(i);
        }
        return exec::BlockingReason::kNotBlocked;
      }
      for (auto& child : data->children()) {
        child = BaseVector::loadedVectorShared(child);
      }
      rows += data->size();
      if (mode == ScanMode::kCheck) {
        bytes += static_cast<int64_t>(data->estimateFlatSize());
        std::vector<uint64_t> sums(data->childrenSize(), 0);
        for (auto column = 0; column < data->childrenSize(); ++column) {
          const auto& child = data->childAt(column);
          for (auto row = 0; row < data->size(); ++row) {
            sums[column] += child->hashValueAt(row);
          }
        }
        std::lock_guard<std::mutex> l(checksumMutex);
        for (auto column = 0; column < sums.size(); ++column) {
          checksums[column] += sums[column];
        }
      }
      return exec::BlockingReason::kNotBlocked;
    };
    auto task = exec::Task::create(
        fmt::format("decode_benchmark_task_{}", queryCounter_),
        core::PlanFragment{plan},
        0,
        std::move(queryCtx),
        exec::Task::ExecutionMode::kParallel,
        std::move(consumer));
    const auto start = std::chrono::steady_clock::now();
    const auto startCpu = processCpuSeconds();
    task->start(numDrivers);
    for (const auto& path : dataSet.files) {
      task->addSplit(
          scanId,
          exec::Split(
              connector::hive::HiveConnectorSplitBuilder(path)
                  .connectorId(kConnectorId)
                  .fileFormat(dataSet.format)
                  .build()));
    }
    task->noMoreSplits(scanId);
    task->taskCompletionFuture().wait();
    ScanResult result;
    result.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    result.cpuSeconds = processCpuSeconds() - startCpu;
    if (task->state() != exec::TaskState::kFinished) {
      std::rethrow_exception(task->error());
    }
    bool ranOnGpu = false;
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        ranOnGpu |= op.operatorType == "Wave";
      }
    }
    VELOX_CHECK_EQ(ranOnGpu, gpu, "The scan did not run where requested");
    result.rows = rows;
    result.bytes = bytes;
    if (mode == ScanMode::kCheck) {
      result.checksums = std::move(checksums);
    }
    return result;
  }

 private:
  std::shared_ptr<memory::MemoryPool> rootPool_;
  std::shared_ptr<memory::MemoryPool> pool_;
  std::shared_ptr<folly::CPUThreadPoolExecutor> executor_;
  int32_t queryCounter_{0};
};

RowTypePtr outputType(const RowTypePtr& type) {
  if (FLAGS_max_columns <= 0 || FLAGS_max_columns >= type->size()) {
    return type;
  }
  std::vector<std::string> names(
      type->names().begin(), type->names().begin() + FLAGS_max_columns);
  std::vector<TypePtr> types(
      type->children().begin(), type->children().begin() + FLAGS_max_columns);
  return ROW(std::move(names), std::move(types));
}

// Decodes 'dataSet' on the GPU into host vectors, outside of the timed runs,
// and compares the checksum of each column with the CPU 'reference'.
void checkGpu(
    DecodeBenchmark& benchmark,
    const DataSet& dataSet,
    const RowTypePtr& type,
    int32_t drivers,
    const ScanResult& reference) {
  const auto check =
      benchmark.scan(dataSet, type, true, drivers, ScanMode::kCheck);
  VELOX_CHECK_EQ(check.rows, reference.rows, "GPU row count differs");
  int32_t numMismatches = 0;
  for (auto i = 0; i < type->size(); ++i) {
    if (check.checksums[i] != reference.checksums[i]) {
      if (++numMismatches <= 10) {
        std::cout << fmt::format(
                         "Checksum differs for column {} {}",
                         type->nameOf(i),
                         type->childAt(i)->toString())
                  << std::endl;
      }
    }
  }
  VELOX_CHECK_EQ(
      numMismatches,
      0,
      "GPU results differ from CPU in {} columns",
      numMismatches);
  std::cout << fmt::format("GPU check: {} columns match the CPU", type->size())
            << std::endl;
}

void printResult(
    const DataSet& dataSet,
    const std::string& config,
    const std::vector<ScanResult>& runs,
    int64_t decodedBytes) {
  std::vector<double> seconds;
  std::vector<double> cpuSeconds;
  for (const auto& run : runs) {
    seconds.push_back(run.seconds);
    cpuSeconds.push_back(run.cpuSeconds);
  }
  std::sort(seconds.begin(), seconds.end());
  std::sort(cpuSeconds.begin(), cpuSeconds.end());
  const double best = seconds.front();
  const double median = seconds[seconds.size() / 2];
  const double medianCpu = cpuSeconds[cpuSeconds.size() / 2];
  std::cout
      << fmt::format(
             "{:<16} {:<18} {:>8.3f} {:>8.3f} {:>10.0f} {:>9.2f} {:>9.2f} "
             "{:>8.2f} {:>6.1f}",
             dataSet.name,
             config,
             best,
             median,
             static_cast<double>(runs.front().rows) / best,
             static_cast<double>(decodedBytes) / best / 1e9,
             static_cast<double>(dataSet.fileBytes) / best / 1e9,
             medianCpu,
             medianCpu / median)
      << std::endl;
}

void runDataSet(DecodeBenchmark& benchmark, const DataSet& dataSet) {
  const auto type = outputType(dataSet.type);
  std::cout << fmt::format(
                   "\nData set {}: {} {} files, {:.1f} MB, {} of {} columns",
                   dataSet.name,
                   dwio::common::FileFormatName::toName(dataSet.format),
                   dataSet.files.size(),
                   static_cast<double>(dataSet.fileBytes) / 1e6,
                   type->size(),
                   dataSet.type->size())
            << std::endl;
  const auto cpuThreads = parseInts(FLAGS_cpu_threads);
  const auto gpuDrivers = parseInts(FLAGS_gpu_drivers);
  const auto gpuStreams = parseInts(FLAGS_gpu_streams);
  // Measures the decoded size and warms the file system cache.
  const auto referenceThreads = !cpuThreads.empty() ? cpuThreads.back()
      : !gpuDrivers.empty()                         ? gpuDrivers.back()
                                                    : 1;
  const auto reference =
      benchmark.scan(dataSet, type, false, referenceThreads, ScanMode::kCheck);
  std::cout << fmt::format(
                   "{} rows, {:.1f} MB decoded",
                   reference.rows,
                   static_cast<double>(reference.bytes) / 1e6)
            << std::endl;
  std::cout << fmt::format(
                   "{:<16} {:<18} {:>8} {:>8} {:>10} {:>9} {:>9} {:>8} {:>6}",
                   "data set",
                   "config",
                   "best s",
                   "median s",
                   "rows/s",
                   "dec GB/s",
                   "file GB/s",
                   "cpu s",
                   "cores")
            << std::endl;
  auto runConfig = [&](const std::string& config, bool gpu, int32_t drivers) {
    // A first run compiles the GPU kernels.
    benchmark.scan(dataSet, type, gpu, drivers, ScanMode::kTimed);
    std::vector<ScanResult> runs;
    for (auto i = 0; i < FLAGS_repeats; ++i) {
      runs.push_back(
          benchmark.scan(dataSet, type, gpu, drivers, ScanMode::kTimed));
      VELOX_CHECK_EQ(
          runs.back().rows, reference.rows, "Row count differs: {}", config);
    }
    printResult(dataSet, config, runs, reference.bytes);
  };
  for (const auto threads : cpuThreads) {
    runConfig(fmt::format("cpu {}", threads), false, threads);
  }
  if (!gpuDrivers.empty() && FLAGS_check_gpu) {
    checkGpu(benchmark, dataSet, type, gpuDrivers.back(), reference);
  }
  for (const auto drivers : gpuDrivers) {
    for (const auto streams : gpuStreams) {
      FLAGS_max_streams_per_driver = streams;
      runConfig(fmt::format("gpu {}x{}", drivers, streams), true, drivers);
    }
  }
}

void benchmarkMain() {
  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  filesystems::registerLocalFileSystem();
  registerCpuReaders();
  aggregate::prestosql::registerAllAggregateFunctions();
  connector::hive::HiveConnectorFactory factory;
  // Reads ahead the next stripe of a split while the current one decodes.
  static auto* ioExecutor =
      new folly::CPUThreadPoolExecutor(std::max(FLAGS_io_threads, 1));
  auto hiveConnector = factory.newConnector(
      kConnectorId,
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>()),
      FLAGS_io_threads > 0 ? ioExecutor : nullptr);
  connector::ConnectorRegistry::global().insert(
      hiveConnector->connectorId(), hiveConnector);

  const auto cpuThreads = parseInts(FLAGS_cpu_threads);
  const auto gpuDrivers = parseInts(FLAGS_gpu_drivers);
  int32_t maxThreads = 1;
  for (const auto threads : cpuThreads) {
    maxThreads = std::max(maxThreads, threads);
  }
  for (const auto drivers : gpuDrivers) {
    maxThreads = std::max(maxThreads, drivers);
  }
  DecodeBenchmark benchmark(maxThreads);
  if (FLAGS_generate) {
    generate(benchmark.rootPool());
  }
  if (cpuThreads.empty() && gpuDrivers.empty()) {
    return;
  }
  if (!gpuDrivers.empty()) {
    std::cout << getDevice()->toString() << std::endl;
    CompiledKernel::initialize();
    registerGatedWave();
  }
  VELOX_USER_CHECK(!FLAGS_source_dir.empty(), "--source_dir is required");
  const auto dataSets = openDataSets(FLAGS_source_dir, benchmark.pool());
  VELOX_USER_CHECK(
      !dataSets.empty(), "No data files under {}", FLAGS_source_dir);
  for (const auto& dataSet : dataSets) {
    runDataSet(benchmark, dataSet);
  }
}

} // namespace
} // namespace facebook::velox::wave::test

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv, false};
  facebook::velox::wave::test::benchmarkMain();
  return 0;
}
