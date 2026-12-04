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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnectorSplit.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveTableHandle.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/common/base/Fs.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/file/tests/FaultyFile.h"
#include "velox/common/file/tests/FaultyFileSystem.h"
#include "velox/common/io/IoStatisticsRuntimeStats.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/HiveDataSource.h"
#include "velox/dwio/common/FileSink.h"
#include "velox/dwio/common/tests/utils/DataFiles.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/writer/Writer.h"
#include "velox/exec/Exchange.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/TableScan.h"
#include "velox/exec/TableScanStatNames.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/LocalExchangeSource.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/expression/ExprToSubfieldFilter.h"
#include "velox/type/TimestampConversion.h"
#include "velox/type/Type.h"
#include "velox/type/tests/SubfieldFiltersBuilder.h"

#include <cudf/io/parquet.hpp>
#include <cudf/unary.hpp>

#include <cuda_runtime_api.h>

#include <fmt/ranges.h>
#include <folly/ScopeGuard.h>
#include <folly/synchronization/Baton.h>
#include <folly/synchronization/Latch.h>

#include <functional>

using namespace facebook::velox;
using namespace facebook::velox::common::testutil;
using namespace facebook::velox::connector;
using namespace facebook::velox::core;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::common::test;
using namespace facebook::velox::tests::utils;
using namespace facebook::velox::cudf_velox;
using namespace facebook::velox::cudf_velox::exec;
using namespace facebook::velox::cudf_velox::exec::test;

namespace {
struct StatsFilterMetrics {
  cudf::size_type inputRowGroups{0};
  std::optional<cudf::size_type> rowGroupsAfterStats;
  cudf::size_type outputRows{0};
};

StatsFilterMetrics readParquetWithStatsFilter(
    const std::string& filePath,
    const RowTypePtr& rowType,
    const common::SubfieldFilters& filters,
    bool useJitFilter,
    std::optional<cudf::type_id> timestampType = std::nullopt) {
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  auto const& expr = createAstFromSubfieldFilters(
      filters, tree, scalars, rowType, {.timestampType = timestampType});

  auto options =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(filePath))
          .use_jit_filter(useJitFilter)
          .build();
  options.set_filter(expr);

  auto result = cudf::io::read_parquet(options);
  return {
      result.metadata.num_input_row_groups,
      result.metadata.num_row_groups_after_stats_filter,
      result.tbl->num_rows()};
}
} // namespace

class TableScanTest : public virtual CudfHiveConnectorTestBase {
 protected:
  void SetUp() override {
    CudfHiveConnectorTestBase::SetUp();
    cudf_velox::registerPrestoFunctions(
        cudf_velox::CudfConfig::getInstance().functionNamePrefix);
    ExchangeSource::factories().clear();
    ExchangeSource::registerFactory(createLocalExchangeSource);
  }

  static void SetUpTestCase() {
    CudfHiveConnectorTestBase::SetUpTestCase();
    parquet::registerParquetReaderFactory();
  }

  static void TearDownTestCase() {
    parquet::unregisterParquetReaderFactory();
    CudfHiveConnectorTestBase::TearDownTestCase();
  }

  // Writes 'data' to 'filePath' and returns a cuDF Hive scan of it with
  // 'remainingFilter'.
  core::PlanNodePtr makeRemainingFilterPlan(
      const RowVectorPtr& data,
      const std::string& remainingFilter,
      const std::shared_ptr<TempFilePath>& filePath) {
    writeToFile(filePath->getPath(), data);
    const auto rowType = asRowType(data->type());
    return PlanBuilder(pool_.get())
        .startTableScan()
        .connectorId(kCudfHiveConnectorId)
        .outputType(rowType)
        .dataColumns(rowType)
        .assignments(
            facebook::velox::exec::test::HiveConnectorTestBase::
                allRegularColumns(rowType))
        .remainingFilter(remainingFilter)
        .endTableScan()
        .planNode();
  }

  std::vector<RowVectorPtr> makeVectors(
      int32_t count,
      int32_t rowsPerVector,
      const RowTypePtr& rowType = nullptr) {
    auto inputs = rowType ? rowType : rowType_;
    return CudfHiveConnectorTestBase::makeVectors(inputs, count, rowsPerVector);
  }

  std::shared_ptr<TempFilePath> writeUnsupportedMapInput() {
    auto input = makeRowVector(
        {"k", "m"},
        {makeFlatVector<int64_t>({1, 2}),
         makeMapVector<int64_t, int64_t>({{{10, 100}}, {{20, 200}}})});
    auto filePath = TempFilePath::create();
    auto fs = filesystems::getFileSystem(filePath->getPath(), {});
    auto writeFile = fs->openFileForWrite(
        filePath->getPath(),
        {.shouldCreateParentDirectories = true,
         .shouldThrowOnFileAlreadyExists = false});
    auto sink = std::make_unique<dwio::common::WriteFileSink>(
        std::move(writeFile), filePath->getPath());
    auto writerPool =
        rootPool_->addAggregateChild("TableScanTest.UnsupportedMapWriter");
    dwio::common::WriterOptions options;
    options.memoryPool = writerPool.get();
    parquet::Writer writer(
        std::move(sink), options, writerPool, asRowType(input->type()));
    writer.write(input);
    writer.close();
    return filePath;
  }

  Split makeCudfHiveSplit(std::string path, int64_t splitWeight = 0) {
    return Split(makeCudfHiveConnectorSplit(std::move(path), splitWeight));
  }

  // Returns a split of 'filePath' that carries 'partitionKeys'.
  static std::shared_ptr<facebook::velox::connector::ConnectorSplit>
  makePartitionedSplit(
      const std::string& filePath,
      const std::unordered_map<std::string, std::optional<std::string>>&
          partitionKeys) {
    auto builder = hive::HiveConnectorSplitBuilder(filePath)
                       .connectorId(kCudfHiveConnectorId)
                       .fileFormat(dwio::common::FileFormat::PARQUET);
    for (const auto& [name, value] : partitionKeys) {
      builder.partitionKey(name, value);
    }
    return builder.build();
  }

  std::shared_ptr<Task> assertQuery(
      const PlanNodePtr& plan,
      const std::shared_ptr<facebook::velox::connector::ConnectorSplit>&
          parquetSplit,
      const std::string& duckDbSql) {
    return OperatorTestBase::assertQuery(plan, {parquetSplit}, duckDbSql);
  }

  std::shared_ptr<Task> assertQuery(
      const PlanNodePtr& plan,
      const Split&& split,
      const std::string& duckDbSql) {
    return OperatorTestBase::assertQuery(plan, {split}, duckDbSql);
  }

  std::shared_ptr<Task> assertQuery(
      const PlanNodePtr& plan,
      const std::vector<std::shared_ptr<TempFilePath>>& filePaths,
      const std::string& duckDbSql) {
    return CudfHiveConnectorTestBase::assertQuery(plan, filePaths, duckDbSql);
  }

  // Run query with spill enabled.
  std::shared_ptr<Task> assertQuery(
      const PlanNodePtr& plan,
      const std::vector<std::shared_ptr<TempFilePath>>& filePaths,
      const std::string& spillDirectory,
      const std::string& duckDbSql) {
    return AssertQueryBuilder(plan, duckDbQueryRunner_)
        .spillDirectory(spillDirectory)
        .config(core::QueryConfig::kSpillEnabled, false)
        .config(core::QueryConfig::kAggregationSpillEnabled, false)
        .splits(makeCudfHiveConnectorSplits(filePaths))
        .assertResults(duckDbSql);
  }

  core::PlanNodePtr tableScanNode() {
    return tableScanNode(rowType_);
  }

  core::PlanNodePtr tableScanNode(const RowTypePtr& outputType) {
    auto tableHandle = makeTableHandle();
    return PlanBuilder(pool_.get())
        .startTableScan()
        .outputType(outputType)
        .tableHandle(tableHandle)
        .endTableScan()
        .planNode();
  }

  static PlanNodeStats getTableScanStats(const std::shared_ptr<Task>& task) {
    return PlanNodeStats::extract(task->taskStats(), "0");
  }

  // Returns "true", "false" or "absent", for a trace naming an optional input.
  static std::string optionalToString(std::optional<bool> value) {
    return value.has_value() ? (*value ? "true" : "false") : "absent";
  }

  // Returns whether the connector read the scan 'planNodeId' with the cuDF data
  // source, the only one that reports kDwioStorageReadBytes. It reports it only
  // for bytes read from storage, so each scan reads a file no earlier scan
  // read, which is not yet cached.
  static bool wasCudfDataSourceUsed(
      const std::shared_ptr<Task>& task,
      const core::PlanNodeId& planNodeId) {
    return PlanNodeStats::extract(task->taskStats(), planNodeId)
        .hasCustomStat(
            cudf_velox::connector::hive::CudfHiveDataSource::
                kDwioStorageReadBytes);
  }

  // Returns whether the scan ran on the GPU, and expects the table scan adapter
  // and the connector to agree on it. The adapter adds a CudfToVelox operator
  // after a GPU scan whose consumer runs on the CPU; see
  // wasCudfDataSourceUsed() for the connector's side.
  static bool wasCudfScanUsed(
      const std::shared_ptr<Task>& task,
      const core::PlanNodeId& planNodeId) {
    const bool adapterUsedCudf =
        PlanNodeStats::extract(task->taskStats(), planNodeId)
            .operatorStats.count("CudfToVelox") > 0;
    EXPECT_EQ(adapterUsedCudf, wasCudfDataSourceUsed(task, planNodeId));
    return adapterUsedCudf;
  }

  static std::unordered_map<std::string, RuntimeMetric>
  getTableScanRuntimeStats(const std::shared_ptr<Task>& task) {
    return task->taskStats().pipelineStats[0].operatorStats[0].runtimeStats;
  }

  // Runtime stats omit zero-valued counters, so a missing stat reads as zero.
  static int64_t getTableScanRuntimeStat(
      const std::shared_ptr<Task>& task,
      std::string_view name) {
    const auto runtimeStats = getTableScanRuntimeStats(task);
    const auto it = runtimeStats.find(std::string(name));
    return it == runtimeStats.end() ? 0 : it->second.sum;
  }

  // Verifies I/O is bounded by one footer and one data read of the unique file.
  static void assertStorageReadStats(
      const std::unordered_map<std::string, RuntimeMetric>& runtimeStats,
      int64_t fileSize) {
    for (const auto key : {
             io::kStorageReadBytes,
             cudf_velox::connector::hive::CudfHiveDataSource::
                 kDwioStorageReadBytes,
         }) {
      const auto& metric = runtimeStats.at(std::string(key));
      EXPECT_GT(metric.sum, 0);
      EXPECT_LE(metric.sum, 2 * fileSize);
    }
  }

  static int64_t getSkippedStridesStat(const std::shared_ptr<Task>& task) {
    VELOX_NYI(
        "RuntimeStats not yet implemented for the cudf CudfHiveConnector");
    // return getTableScanRuntimeStats(task)["skippedStrides"].sum;
  }

  static int64_t getSkippedSplitsStat(const std::shared_ptr<Task>& task) {
    VELOX_NYI(
        "RuntimeStats not yet implemented for the cudf CudfHiveConnector");
    // return getTableScanRuntimeStats(task)["skippedSplits"].sum;
  }

  static void waitForFinishedDrivers(
      const std::shared_ptr<Task>& task,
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

  void writeCompactDecimalParquet(
      const std::shared_ptr<TempFilePath>& filePath,
      const RowVectorPtr& vector,
      std::optional<TimestampPrecision> timestampPrecision = std::nullopt) {
    auto fs = filesystems::getFileSystem(filePath->getPath(), {});
    auto writeFile = fs->openFileForWrite(
        filePath->getPath(),
        {.shouldCreateParentDirectories = true,
         .shouldThrowOnFileAlreadyExists = false});
    auto sink = std::make_unique<dwio::common::WriteFileSink>(
        std::move(writeFile), filePath->getPath());
    auto writerPool =
        rootPool_->addAggregateChild("TableScanTest.ParquetWriter");
    dwio::common::WriterOptions options;
    options.memoryPool = writerPool.get();
    auto parquetOptions = std::make_shared<parquet::ParquetWriterOptions>();
    parquetOptions->enableStoreDecimalAsInteger = true;
    parquetOptions->parquetWriteTimestampUnit = timestampPrecision;
    options.formatSpecificOptions = std::move(parquetOptions);
    parquet::Writer writer(
        std::move(sink), options, writerPool, vector->rowType());
    writer.write(vector);
    writer.close();
  }

  void assertDecimalScanRoundTrip(
      const RowVectorPtr& vector,
      const RowTypePtr& rowType) {
    auto filePath = TempFilePath::create();
    writeCompactDecimalParquet(filePath, vector);
    createDuckDbTable({vector});

    auto assignments =
        facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
            rowType);
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .connectorId(kCudfHiveConnectorId)
                    .outputType(rowType)
                    .dataColumns(rowType)
                    .assignments(assignments)
                    .endTableScan()
                    .planNode();

    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .splits(makeCudfHiveConnectorSplits({filePath}))
        .assertResults("SELECT * FROM tmp");
  }

  RowTypePtr rowType_{
      ROW({"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
          {INTEGER(),
           VARCHAR(),
           TINYINT(),
           DOUBLE(),
           BIGINT(),
           VARCHAR(),
           REAL()})};
};

class TableScanTestParameterized : public TableScanTest,
                                   public testing::WithParamInterface<bool> {};

TEST_P(TableScanTestParameterized, ignoreMissingFiles) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  using hive::HiveConfig;
  auto directory = TempDirectoryPath::create();
  const auto missingPath = directory->getPath() + "/missing.parquet";
  auto missingSplit = [&]() {
    return hive::HiveConnectorSplitBuilder(missingPath)
        .connectorId(kCudfHiveConnectorId)
        .fileFormat(dwio::common::FileFormat::PARQUET)
        .length(123)
        .build();
  };
  auto vectors = makeVectors(1, 100);
  auto file = TempFilePath::create();
  writeToFile(file->getPath(), vectors);
  createDuckDbTable(vectors);
  auto plan = tableScanNode();

  const auto useBufferedInput = GetParam() ? "true" : "false";
  EXPECT_THROW(
      AssertQueryBuilder(plan)
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              CudfHiveConfig::kUseBufferedInputSession,
              useBufferedInput)
          .split(missingSplit())
          .assertEmptyResults(),
      std::exception);

  for (const auto preload : {0, 4}) {
    std::vector<std::shared_ptr<ConnectorSplit>> splits{missingSplit()};
    auto existingSplits = makeCudfHiveConnectorSplits({file});
    splits.insert(splits.end(), existingSplits.begin(), existingSplits.end());
    splits.push_back(missingSplit());
    auto moreExistingSplits = makeCudfHiveConnectorSplits({file});
    splits.insert(
        splits.end(), moreExistingSplits.begin(), moreExistingSplits.end());
    auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .maxDrivers(1)
            .config(
                QueryConfig::kMaxSplitPreloadPerDriver, std::to_string(preload))
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kUseBufferedInputSession,
                useBufferedInput)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                HiveConfig::kIgnoreMissingFilesSession,
                "true")
            .splits(splits)
            .assertResults("SELECT * FROM tmp UNION ALL SELECT * FROM tmp");
    const auto stats = getTableScanRuntimeStats(task);
    EXPECT_EQ(stats.count("skippedSplits"), 0);
    EXPECT_EQ(stats.count("skippedSplitBytes"), 0);
    EXPECT_EQ(stats.at("processedSplits").sum, 2);
  }
}

TEST_F(TableScanTest, ignoreMissingFilesPreservesReadErrors) {
  // Preserve the actual open failure instead of retrying through KvikIO.
  filesystems::registerFileSystem(
      [](std::string_view path) { return path.starts_with("denied:"); },
      [](std::shared_ptr<const config::ConfigBase>,
         std::string_view) -> std::shared_ptr<filesystems::FileSystem> {
        VELOX_FAIL("Injected permission denied at open");
      });
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(tableScanNode())
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              cudf_velox::connector::hive::CudfHiveConfig::
                  kUseBufferedInputSession,
              "true")
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              hive::HiveConfig::kIgnoreMissingFilesSession,
              "true")
          .split(makeCudfHiveConnectorSplit("denied:/missing.parquet"))
          .assertEmptyResults(),
      "Injected permission denied at open");
}

TEST_F(TableScanTest, ignoreMissingFilesPreservesCorruption) {
  // An existing empty file is invalid Parquet, not a missing split.
  auto file = TempFilePath::create();
  EXPECT_THROW(
      AssertQueryBuilder(tableScanNode())
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              hive::HiveConfig::kIgnoreMissingFilesSession,
              "true")
          .splits(makeCudfHiveConnectorSplits({file}))
          .assertEmptyResults(),
      std::exception);
}

TEST_P(TableScanTestParameterized, allColumns) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  createDuckDbTable(vectors);
  auto plan = tableScanNode();

  const std::string duckDbSql = "SELECT * FROM tmp";

  // Helper to test scan all columns for the given splits
  auto testScanAllColumns =
      [&](const std::vector<std::shared_ptr<
              facebook::velox::connector::ConnectorSplit>>& splits) {
        auto task = AssertQueryBuilder(duckDbQueryRunner_)
                        .plan(plan)
                        .splits(splits)
                        .assertResults(duckDbSql);

        // A quick sanity check for memory usage reporting. Check that peak
        // total memory usage for the project node is > 0.
        const auto scanStats =
            PlanNodeStats::extract(task->taskStats(), plan->id());
        // TODO (dm): enable this test once we start to track gpu memory
        // ASSERT_TRUE(scanStats.peakMemoryBytes > 0);

        //  Verifies there is no dynamic filter stats.
        ASSERT_TRUE(scanStats.dynamicFilterStats.empty());

        // TODO: We are not writing any customStats yet so disable this check
        // ASSERT_LT(0, scanStats.customSum("ioWaitWallNanos"));
      };

  const bool useBufferedInput = GetParam();
  auto config = std::unordered_map<std::string, std::string>{
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kUseBufferedInput,
       useBufferedInput ? "true" : "false"}};
  resetCudfHiveConnector(
      std::make_shared<config::ConfigBase>(std::move(config)));

  // Test scan all columns with CudfHiveConnectorSplits
  {
    auto splits = makeCudfHiveConnectorSplits({filePath});
    testScanAllColumns(splits);
  }

  // Test scan all columns with HiveConnectorSplits
  {
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    splits.push_back(
        facebook::velox::connector::hive::HiveConnectorSplitBuilder(
            filePath->getPath())
            .connectorId(kCudfHiveConnectorId)
            .fileFormat(dwio::common::FileFormat::PARQUET)
            .build());
    testScanAllColumns(splits);
  }
}

// Reads several splits of a multi-row-group file with chunk and pass read
// limits small enough that each split is read as multiple row group passes,
// each yielding multiple table chunks.
TEST_P(TableScanTestParameterized, allColumnsWithRowGroupPasses) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  createDuckDbTable(vectors);
  const std::string duckDbSql =
      "SELECT * FROM tmp UNION ALL "
      "SELECT * FROM tmp UNION ALL "
      "SELECT * FROM tmp UNION ALL "
      "SELECT * FROM tmp UNION ALL "
      "SELECT * FROM tmp";

  auto splits = makeCudfHiveConnectorSplits(
      {filePath, filePath, filePath, filePath, filePath});

  const bool useBufferedInput = GetParam();
  auto config = std::unordered_map<std::string, std::string>{
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kMaxChunkReadLimit,
       "8192"},
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kMaxPassReadLimit,
       "32768"},
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kUseBufferedInput,
       useBufferedInput ? "true" : "false"}};
  resetCudfHiveConnector(
      std::make_shared<config::ConfigBase>(std::move(config)));

  auto plan = tableScanNode();
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .splits(splits)
                  .assertResults(duckDbSql);

  const auto planStats = PlanNodeStats::extract(task->taskStats(), plan->id());

  // Reading in chunks must not change the number of rows returned.
  const auto& scanStats = planStats.operatorStatsFor("TableScan");
  EXPECT_EQ(scanStats.outputRows, 5 * 10 * 1'000);

  // Splitting the read into chunks must produce more than one output vector
  // per split.
  EXPECT_GT(scanStats.outputVectors, splits.size());

  //  Verifies there is no dynamic filter stats.
  ASSERT_TRUE(planStats.dynamicFilterStats.empty());
}

// The data source choice has to follow the query, not just this process:
// CudfHiveDataSource produces CudfVectors, and a query that turned cuDF off
// has CPU operators downstream that cannot consume them. The engine copies the
// query's 'cudf.enabled' into the catalog's session properties, which is the
// only per-query input a connector gets.
TEST_F(TableScanTest, dataSourceFollowsQueryCudfEnabled) {
  const auto hiveConnector =
      facebook::velox::connector::ConnectorRegistry::tryGet(
          kCudfHiveConnectorId);
  ASSERT_NE(hiveConnector, nullptr);

  const auto tableHandle = makeTableHandle("parquet_table", rowType_);
  const auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType_);

  // Nothing set: the worker-level default, which this fixture leaves enabled.
  const config::ConfigBase defaultProperties{{}};
  const auto defaultQueryCtx = makeConnectorQueryCtx(&defaultProperties);
  const auto gpuDataSource = hiveConnector->createDataSource(
      rowType_, tableHandle, assignments, defaultQueryCtx.get());
  EXPECT_NE(
      dynamic_cast<cudf_velox::connector::hive::CudfHiveDataSource*>(
          gpuDataSource.get()),
      nullptr);

  // The query opted out, so the CPU data source reads the same table.
  const config::ConfigBase disabledProperties{
      {{std::string(CudfConfig::kCudfEnabled), "false"}}};
  const auto disabledQueryCtx = makeConnectorQueryCtx(&disabledProperties);
  const auto cpuDataSource = hiveConnector->createDataSource(
      rowType_, tableHandle, assignments, disabledQueryCtx.get());
  EXPECT_EQ(
      dynamic_cast<cudf_velox::connector::hive::CudfHiveDataSource*>(
          cpuDataSource.get()),
      nullptr);
  EXPECT_NE(
      dynamic_cast<facebook::velox::connector::hive::HiveDataSource*>(
          cpuDataSource.get()),
      nullptr);
}

// Splits prepared in the background by the preloader must produce the same
// results as splits prepared on the driver thread.
TEST_F(TableScanTest, preloadSplits) {
  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  auto plan = tableScanNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "10")
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .assertResults("SELECT * FROM tmp");

  const auto planStats = PlanNodeStats::extract(task->taskStats(), plan->id());
  ASSERT_TRUE(planStats.hasCustomStat(TableScanStatNames::kPreloadedSplits));
  EXPECT_EQ(
      planStats.customSum(std::string(TableScanStatNames::kPreloadedSplits)),
      filePaths.size());
}

// A busy IO thread pool never runs the queued preload tasks, so every split is
// prepared inline by the driver that comes to read it.
TEST_F(TableScanTest, preloadingSplitClose) {
  auto filePaths = makeFilePaths(20);
  auto vectors = makeVectors(20, 100);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  auto* ioExecutor = ioExecutor_.get();
  folly::Latch latch(ioExecutor->numThreads());
  std::vector<folly::Baton<>> batons(ioExecutor->numThreads());
  // Simulate a busy IO thread pool by blocking all its threads.
  for (auto& baton : batons) {
    ioExecutor->add([&]() {
      baton.wait();
      latch.count_down();
    });
  }

  ASSERT_EQ(Task::numRunningTasks(), 0);
  auto plan = tableScanNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "4")
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .assertResults("SELECT * FROM tmp");

  const auto planStats = PlanNodeStats::extract(task->taskStats(), plan->id());
  EXPECT_GT(
      planStats.customSum(std::string(TableScanStatNames::kPreloadedSplits)),
      1);

  task.reset();
  // Once all task references are cleared, all the tasks should be destroyed.
  ASSERT_EQ(Task::numRunningTasks(), 0);
  // Unblock the IO thread pool.
  for (auto& baton : batons) {
    baton.post();
  }
  latch.wait();
}

// A query that stops early leaves the splits the preloader has already prepared
// unread, so their readers are destroyed with a payload fetch outstanding.
TEST_F(TableScanTest, abandonPreloadedSplits) {
  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  // Consume all but one IO threads so the preloader can post column chunk fetch
  // tasks queuing behind the blockers and stay pending. Driver reads complete
  // inline via work-stealing.
  auto* ioExecutor = ioExecutor_.get();
  const auto numBlocked = ioExecutor->numThreads() - 1;
  ASSERT_GE(numBlocked, 1);
  folly::Latch latch(numBlocked);
  std::vector<folly::Baton<>> batons(numBlocked);
  for (auto& baton : batons) {
    ioExecutor->add([&]() {
      baton.wait();
      latch.count_down();
    });
  }

  // The limit is reached partway into the second split, so the splits the
  // preloader prepared behind it are never read. Which rows are returned is
  // unspecified, so only the row count can be asserted.
  constexpr int32_t kLimit = 1'500;
  core::PlanNodeId scanNodeId;
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .outputType(rowType_)
                  .tableHandle(makeTableHandle())
                  .endTableScan()
                  .capturePlanNodeId(scanNodeId)
                  .limit(0, kLimit, false)
                  .planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "8")
                    // Enable column chunk fetch during preload
                    .connectorSessionProperty(
                        kCudfHiveConnectorId,
                        cudf_velox::connector::hive::CudfHiveConfig::
                            kPreloadColumnChunksSession,
                        "true")
                    .splits(makeCudfHiveConnectorSplits(filePaths))
                    .copyResults(pool_.get(), task);
  EXPECT_EQ(result->size(), kLimit);

  // The first split is read before the preloader runs, so only the splits
  // after it are preloaded. The stat counts the preloaded splits that were
  // read, so it confirms preloading was on but cannot measure how many were
  // abandoned.
  const auto planStats = PlanNodeStats::extract(task->taskStats(), scanNodeId);
  ASSERT_TRUE(planStats.hasCustomStat(TableScanStatNames::kPreloadedSplits));
  EXPECT_GE(
      planStats.customSum(std::string(TableScanStatNames::kPreloadedSplits)),
      1);

  // Tear down while abandoned splits' payload fetches are still queued.
  task.reset();
  ASSERT_EQ(Task::numRunningTasks(), 0);

  // Unblock the IO thread pool.
  for (auto& baton : batons) {
    baton.post();
  }
  latch.wait();
}

// A filter that no row group can satisfy prunes every row group of the split,
// leaving no row group passes to read.
TEST_F(TableScanTest, filterPrunesAllRowGroups) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  // One row group per vector, all holding values well below the filter bound.
  std::vector<RowVectorPtr> vectors = {
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3})),
      makeNamedRowVector("c0", makeFlatVector<int64_t>({4, 5, 6})),
      makeNamedRowVector("c0", makeFlatVector<int64_t>({7, 8, 9})),
  };
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  constexpr int64_t kUnmatchedValue = 1'000;
  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::BigintRange>(
                  kUnmatchedValue, kUnmatchedValue, false))
          .build();

  auto tableHandle = makeTableHandle(
      "parquet_table", rowType, std::move(subfieldFilters), nullptr);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .plan(plan)
          .splits(makeCudfHiveConnectorSplits({filePath}))
          .assertResults(
              fmt::format("SELECT c0 FROM tmp WHERE c0 = {}", kUnmatchedValue));

  const auto planStats = PlanNodeStats::extract(task->taskStats(), plan->id());
  EXPECT_EQ(planStats.outputRows, 0);
}

// Table schemas use lowercase names while the file keeps mixed-case names. The
// filter-only column must still be read so the pushed-down filter can find it.
TEST_F(TableScanTest, mixedCaseFileColumnNames) {
  auto vector = makeRowVector(
      {"Filter_Col", "Value_Col"},
      {makeFlatVector<std::string>({"a", "b", "c", "d"}),
       makeFlatVector<int64_t>({1, 2, 3, 4})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), {vector});
  createDuckDbTable({vector});

  auto rowType = ROW({"filter_col", "value_col"}, {VARCHAR(), BIGINT()});
  auto outputType = ROW({"value_col"}, {BIGINT()});
  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "filter_col",
              std::make_unique<common::BytesRange>(
                  "b",
                  /*lowerUnbounded*/ false,
                  /*lowerExclusive*/ false,
                  "",
                  /*upperUnbounded*/ true,
                  /*upperExclusive*/ false,
                  /*nullAllowed*/ false))
          .build();
  auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(outputType)
          .tableHandle(makeTableHandle(
              "parquet_table", rowType, std::move(subfieldFilters), nullptr))
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(outputType))
          .endTableScan()
          .planNode();

  AssertQueryBuilder(duckDbQueryRunner_)
      .plan(plan)
      .connectorSessionProperty(
          kCudfHiveConnectorId,
          facebook::velox::connector::hive::HiveConfig::
              kFileColumnNamesReadAsLowerCaseSession,
          "true")
      .splits(makeCudfHiveConnectorSplits({filePath}))
      .assertResults("SELECT Value_Col FROM tmp WHERE Filter_Col >= 'b'");
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TableScanTestParameterized,
    testing::Bool(),
    [](const testing::TestParamInfo<bool>& info) {
      return info.param ? "BufferedInput" : "FileDataSource";
    });

TEST_F(TableScanTest, directBufferInputRawInputBytes) {
  constexpr int kSize = 10;
  auto vector = makeRowVector({
      makeFlatIdentityVector<int64_t>(kSize),
      makeFlatIdentityVector<int64_t>(kSize),
      makeFlatIdentityVector<int64_t>(kSize),
  });
  auto filePath = TempFilePath::create();
  createDuckDbTable({vector});
  writeToFile(filePath->getPath(), {vector});

  auto tableHandle = makeTableHandle();
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .tableHandle(tableHandle)
                  .outputType(ROW({"c0", "c2"}, {BIGINT(), BIGINT()}))
                  .endTableScan()
                  .planNode();

  std::unordered_map<std::string, std::string> config;
  std::unordered_map<std::string, std::shared_ptr<config::ConfigBase>>
      connectorConfigs = {};
  auto queryCtx = core::QueryCtx::create(
      executor_.get(),
      core::QueryConfig(std::move(config)),
      connectorConfigs,
      nullptr);

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .splits(makeCudfHiveConnectorSplits({filePath}))
                  .queryCtx(queryCtx)
                  .assertResults("SELECT c0, c2 FROM tmp");

  // A quick sanity check for memory usage reporting. Check that peak total
  // memory usage for the project node is > 0.
  const auto scanStats = PlanNodeStats::extract(task->taskStats(), plan->id());
  auto rawInputBytes = scanStats.rawInputBytes;
  // Reduced from 500 to 400 as cudf CudfHive writer seems to be writing smaller
  // files.
  ASSERT_GE(rawInputBytes, 400);

  const auto runtimeStats = getTableScanRuntimeStats(task);
  assertStorageReadStats(runtimeStats, filePath->fileSize());
  ASSERT_GT(runtimeStats.at("totalScanTime").sum, 0);
  ASSERT_GT(runtimeStats.at("ioWaitWallNanos").sum, 0);
}

// The split's size differs from the file's so that the assertion tells which
// one the scan reports. Local opens take the size from the file itself.
TEST_F(TableScanTest, rawInputBytesFromSplitFileSize) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  auto vectors = makeVectors(2, 100);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);
  const int64_t fileSize = filePath->fileSize();
  const int64_t splitFileSize = fileSize + 4'096;

  struct FileSizeSource {
    std::string name;
    std::function<void(hive::HiveConnectorSplitBuilder&)> setFileSize;
    int64_t expectedRawInputBytes;
  };
  const std::vector<FileSizeSource> fileSizeSources = {
      {"none", [](auto&) {}, fileSize},
      {"$file_size",
       [&](auto& builder) {
         builder.infoColumn("$file_size", std::to_string(splitFileSize));
       },
       splitFileSize},
      {"properties",
       [&](auto& builder) {
         builder.fileProperties(FileProperties{.fileSize = splitFileSize});
       },
       splitFileSize},
  };

  for (const auto* useBufferedInput : {"true", "false"}) {
    for (const auto& source : fileSizeSources) {
      SCOPED_TRACE(
          fmt::format(
              "use_buffered_input={} file size from {}",
              useBufferedInput,
              source.name));
      // A scan consumes its split, so every case builds a fresh one.
      hive::HiveConnectorSplitBuilder builder(filePath->getPath());
      builder.connectorId(kCudfHiveConnectorId)
          .fileFormat(dwio::common::FileFormat::PARQUET);
      source.setFileSize(builder);
      auto task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
                      .connectorSessionProperty(
                          kCudfHiveConnectorId,
                          CudfHiveConfig::kUseBufferedInputSession,
                          useBufferedInput)
                      .split(builder.build())
                      .assertResults("SELECT * FROM tmp");
      EXPECT_EQ(
          getTableScanStats(task).rawInputBytes, source.expectedRawInputBytes);
    }
  }
}

TEST_P(TableScanTestParameterized, scanOnNonDefaultGpu) {
  int deviceCount = 0;
  ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&deviceCount));
  if (deviceCount < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }

  int originalDevice = -1;
  ASSERT_EQ(cudaSuccess, cudaGetDevice(&originalDevice));
  const int selectedDevice = originalDevice == 0 ? 1 : 0;
  ensureCudaContextForThread();
  unregisterCudf();
  SCOPE_EXIT {
    unregisterCudf();
    EXPECT_EQ(cudaSuccess, cudaSetDevice(originalDevice));
    registerCudf();
  };
  ASSERT_EQ(cudaSuccess, cudaSetDevice(selectedDevice));
  registerCudf();
  // Verify re-registration rebinds a thread still using the previous device.
  ASSERT_EQ(cudaSuccess, cudaSetDevice(originalDevice));
  ensureCudaContextForThread();
  int boundDevice = -1;
  ASSERT_EQ(cudaSuccess, cudaGetDevice(&boundDevice));
  ASSERT_EQ(selectedDevice, boundDevice);
  auto config = std::unordered_map<std::string, std::string>{
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kUseBufferedInput,
       GetParam() ? "true" : "false"}};
  resetCudfHiveConnector(
      std::make_shared<config::ConfigBase>(std::move(config)));

  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  auto plan = tableScanNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "10")
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .assertResults("SELECT * FROM tmp");

  const auto planStats = PlanNodeStats::extract(task->taskStats(), plan->id());
  ASSERT_TRUE(planStats.hasCustomStat(TableScanStatNames::kPreloadedSplits));
  EXPECT_EQ(
      planStats.customSum(std::string(TableScanStatNames::kPreloadedSplits)),
      filePaths.size());
}

TEST_F(TableScanTest, columnAliases) {
  auto vectors = makeVectors(1, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  std::string tableName = "t";
  std::unordered_map<std::string, std::string> aliases = {{"a", "c0"}};
  auto outputType = ROW({"a"}, {INTEGER()});
  auto tableHandle = makeTableHandle();
  auto op = PlanBuilder(pool_.get())
                .startTableScan()
                .tableHandle(tableHandle)
                .tableName(tableName)
                .outputType(outputType)
                .columnAliases(aliases)
                .endTableScan()
                .planNode();
  assertQuery(op, {filePath}, "SELECT c0 FROM tmp");
}

// Partition keys are not in the data file: the scan materializes each from
// the split's partition value, typed per its column handle, wherever the
// output puts it.
TEST_F(TableScanTest, partitionedTable) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), DOUBLE()});
  auto vectors = makeVectors(10, 1'000, rowType);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  const auto scan =
      [&](const RowTypePtr& outputType,
          const facebook::velox::connector::ColumnHandleMap& assignments) {
        return PlanBuilder(pool_.get())
            .startTableScan()
            .connectorId(kCudfHiveConnectorId)
            .outputType(outputType)
            .assignments(assignments)
            .endTableScan()
            .planNode();
      };

  // Scans a split in the partition 'partitionValue' of a key of
  // 'partitionType', expecting 'expectedValueSql' for the key. A split is
  // consumed by the task it is added to, so each scan gets its own.
  const auto assertPartitionedScan =
      [&](const TypePtr& partitionType,
          const std::optional<std::string>& partitionValue,
          const std::string& expectedValueSql) {
        SCOPED_TRACE(
            fmt::format(
                "{} key {}",
                partitionType->toString(),
                partitionValue.value_or("null")));
        const auto makeSplit = [&]() {
          return makePartitionedSplit(
              filePath->getPath(), {{"pkey", partitionValue}});
        };
        const facebook::velox::connector::ColumnHandleMap assignments = {
            {"pkey",
             HiveConnectorTestBase::partitionKey("pkey", partitionType)},
            {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
            {"c1", HiveConnectorTestBase::regularColumn("c1", DOUBLE())}};

        // The key at every output position.
        assertQuery(
            scan(
                ROW({"pkey", "c0", "c1"}, {partitionType, BIGINT(), DOUBLE()}),
                assignments),
            makeSplit(),
            fmt::format("SELECT {}, c0, c1 FROM tmp", expectedValueSql));
        assertQuery(
            scan(
                ROW({"c0", "pkey", "c1"}, {BIGINT(), partitionType, DOUBLE()}),
                assignments),
            makeSplit(),
            fmt::format("SELECT c0, {}, c1 FROM tmp", expectedValueSql));
        assertQuery(
            scan(
                ROW({"c0", "c1", "pkey"}, {BIGINT(), DOUBLE(), partitionType}),
                assignments),
            makeSplit(),
            fmt::format("SELECT c0, c1, {} FROM tmp", expectedValueSql));
        // The key alone: nothing is read from the file but its row count.
        assertQuery(
            scan(ROW({"pkey"}, {partitionType}), assignments),
            makeSplit(),
            fmt::format("SELECT {} FROM tmp", expectedValueSql));
      };

  // A value is parsed per the key's type.
  assertPartitionedScan(VARCHAR(), "2020-11-01", "'2020-11-01'");
  assertPartitionedScan(BIGINT(), "123456789123456789", "'123456789123456789'");
  assertPartitionedScan(INTEGER(), "123456789", "'123456789'");
  assertPartitionedScan(SMALLINT(), "1", "'1'");
  assertPartitionedScan(TINYINT(), "1", "'1'");
  assertPartitionedScan(BOOLEAN(), "0", "'0'");
  assertPartitionedScan(REAL(), "3.5", "'3.5'");
  assertPartitionedScan(DOUBLE(), "3.5", "'3.5'");
  assertPartitionedScan(
      DECIMAL(10, 2), "1234.56", "CAST(1234.56 AS DECIMAL(10, 2))");
  assertPartitionedScan(DATE(), "2023-10-27", "'2023-10-27'");
  // A NULL value, whatever the type.
  for (const auto& type :
       std::vector<TypePtr>{VARCHAR(), BIGINT(), DATE(), TIMESTAMP()}) {
    assertPartitionedScan(type, std::nullopt, "null");
  }

  {
    // A split read in several batches carries the key in each of them.
    SCOPED_TRACE("several batches");
    auto plan = scan(
        ROW({"pkey", "c0", "c1"}, {VARCHAR(), BIGINT(), DOUBLE()}),
        {{"pkey", HiveConnectorTestBase::partitionKey("pkey", VARCHAR())},
         {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
         {"c1", HiveConnectorTestBase::regularColumn("c1", DOUBLE())}});
    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .connectorSessionProperty(
                        kCudfHiveConnectorId,
                        cudf_velox::connector::hive::CudfHiveConfig::
                            kMaxChunkReadLimitSession,
                        "8192")
                    .connectorSessionProperty(
                        kCudfHiveConnectorId,
                        cudf_velox::connector::hive::CudfHiveConfig::
                            kMaxPassReadLimitSession,
                        "32768")
                    .splits({makePartitionedSplit(
                        filePath->getPath(), {{"pkey", "a"}})})
                    .assertResults("SELECT 'a', c0, c1 FROM tmp");
    const auto planStats =
        PlanNodeStats::extract(task->taskStats(), plan->id());
    EXPECT_GT(planStats.operatorStatsFor("TableScan").outputVectors, 1);
  }

  {
    // A DATE value is a count of days since the epoch when its handle says so.
    SCOPED_TRACE("days since epoch");
    const facebook::velox::connector::ColumnHandleMap assignments = {
        {"pkey",
         std::make_shared<hive::HiveColumnHandle>(
             "pkey",
             hive::HiveColumnHandle::ColumnType::kPartitionKey,
             DATE(),
             DATE(),
             std::vector<common::Subfield>{},
             hive::HiveColumnHandle::ColumnParseParameters{
                 hive::HiveColumnHandle::ColumnParseParameters::
                     kDaysSinceEpoch})},
        {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())}};
    assertQuery(
        scan(ROW({"pkey", "c0"}, {DATE(), BIGINT()}), assignments),
        makePartitionedSplit(filePath->getPath(), {{"pkey", "19657"}}),
        "SELECT '2023-10-27', c0 FROM tmp");
  }

  {
    // A TIMESTAMP value is local time or UTC, as the session says.
    SCOPED_TRACE("local time");
    const std::string partitionValue = "2023-10-27 00:12:35";
    auto plan = scan(
        ROW({"pkey", "c0"}, {TIMESTAMP(), BIGINT()}),
        {{"pkey", HiveConnectorTestBase::partitionKey("pkey", TIMESTAMP())},
         {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())}});
    const auto utcTimestamp =
        util::fromTimestampString(
            StringView(partitionValue), util::TimestampParseMode::kPrestoCast)
            .thenOrThrow(std::identity{}, [&](const Status& status) {
              VELOX_USER_FAIL("{}", status.message());
            });
    auto localTimestamp = utcTimestamp;
    localTimestamp.toGMT(Timestamp::defaultTimezone());
    for (const auto& [asLocalTime, expected] :
         {std::pair{false, utcTimestamp}, std::pair{true, localTimestamp}}) {
      AssertQueryBuilder(plan, duckDbQueryRunner_)
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              hive::HiveConfig::kReadTimestampPartitionValueAsLocalTimeSession,
              asLocalTime ? "true" : "false")
          .splits({makePartitionedSplit(
              filePath->getPath(), {{"pkey", partitionValue}})})
          .assertResults(
              fmt::format("SELECT '{}', c0 FROM tmp", expected.toString()));
    }
  }

  {
    // An output name need not be the key's name, a key may be projected under
    // several names, and a key the split carries but no handle requests is
    // ignored.
    SCOPED_TRACE("alias");
    const auto makeSplit = [&]() {
      return makePartitionedSplit(filePath->getPath(), {{"ds", "2021-12-02"}});
    };
    assertQuery(
        scan(
            ROW({"a", "ds_alias"}, {BIGINT(), VARCHAR()}),
            {{"a", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
             {"ds_alias",
              HiveConnectorTestBase::partitionKey("ds", VARCHAR())}}),
        makeSplit(),
        "SELECT c0, '2021-12-02' FROM tmp");
    assertQuery(
        scan(
            ROW({"ds_alias", "a", "ds"}, {VARCHAR(), BIGINT(), VARCHAR()}),
            {{"a", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
             {"ds_alias", HiveConnectorTestBase::partitionKey("ds", VARCHAR())},
             {"ds", HiveConnectorTestBase::partitionKey("ds", VARCHAR())}}),
        makeSplit(),
        "SELECT '2021-12-02', c0, '2021-12-02' FROM tmp");
    assertQuery(
        scan(
            ROW({"a"}, {BIGINT()}),
            {{"a", HiveConnectorTestBase::regularColumn("c0", BIGINT())}}),
        makeSplit(),
        "SELECT c0 FROM tmp");
  }
}

// A TIMESTAMP partition key uses CudfConfig::timestampUnit, matching file
// timestamps across all units so an expression can combine the two on the GPU.
TEST_F(TableScanTest, partitionTimestampMixedWithFileTimestamp) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  auto input = makeRowVector(
      {"flag", "file_ts"},
      {makeFlatVector<bool>({true, false}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0), Timestamp(1'700'000'001, 0)})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), input);
  const auto outputType =
      ROW({"flag", "file_ts", "partition_ts"},
          {BOOLEAN(), TIMESTAMP(), TIMESTAMP()});

  const auto check = [&](const std::string& projection,
                         const std::optional<std::string>& partitionValue) {
    SCOPED_TRACE(projection);
    auto plan =
        PlanBuilder(pool_.get())
            .startTableScan()
            .connectorId(kCudfHiveConnectorId)
            .outputType(outputType)
            .assignments(
                {{"flag",
                  HiveConnectorTestBase::regularColumn("flag", BOOLEAN())},
                 {"file_ts",
                  HiveConnectorTestBase::regularColumn("file_ts", TIMESTAMP())},
                 {"partition_ts",
                  HiveConnectorTestBase::partitionKey(
                      "partition_ts", TIMESTAMP())}})
            .endTableScan()
            .project({projection})
            .planNode();
    auto run = [&](std::shared_ptr<Task>& task) {
      return AssertQueryBuilder(plan)
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              hive::HiveConfig::kReadTimestampPartitionValueAsLocalTimeSession,
              "false")
          .splits({makePartitionedSplit(
              filePath->getPath(), {{"partition_ts", partitionValue}})})
          .copyResults(pool_.get(), task);
    };
    std::shared_ptr<Task> gpuTask;
    auto gpuResult = run(gpuTask);
    EXPECT_TRUE(toPlanStats(gpuTask->taskStats())
                    .at(plan->id())
                    .operatorStats.contains("CudfToVelox"));
    unregisterCudf();
    SCOPE_EXIT {
      registerCudf();
    };
    std::shared_ptr<Task> cpuTask;
    auto cpuResult = run(cpuTask);
    assertEqualResults({cpuResult}, {gpuResult});
  };

  for (const auto& [unit, label] :
       {std::pair{cudf::type_id::TIMESTAMP_MILLISECONDS, "ms"},
        std::pair{cudf::type_id::TIMESTAMP_MICROSECONDS, "us"},
        std::pair{cudf::type_id::TIMESTAMP_NANOSECONDS, "ns"}}) {
    SCOPED_TRACE(label);
    config.timestampUnit = unit;
    check("file_ts", std::nullopt);
    check("coalesce(partition_ts, file_ts)", std::nullopt);
    check(
        "CASE WHEN flag THEN partition_ts ELSE file_ts END",
        "2020-01-01 00:00:00");
  }
}

// A pushed-down filter on a partition key is decided once per split from the
// split's partition value: a split it rejects is skipped without being read.
TEST_F(TableScanTest, partitionKeyFilter) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), DOUBLE()});
  auto vectors = makeVectors(5, 1'000, rowType);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  using PartitionKeys =
      std::unordered_map<std::string, std::optional<std::string>>;
  // The same file in the partitions 'a', 'b' and NULL. A split is consumed by
  // the task it is added to, so each scan gets fresh ones.
  std::vector<PartitionKeys> partitions = {
      PartitionKeys{{"ds", "a"}},
      PartitionKeys{{"ds", "b"}},
      PartitionKeys{{"ds", std::nullopt}}};
  const auto makeSplits = [&]() {
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    for (const auto& partition : partitions) {
      splits.push_back(makePartitionedSplit(filePath->getPath(), partition));
    }
    return splits;
  };
  facebook::velox::connector::ColumnHandleMap assignments = {
      {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
      {"ds", HiveConnectorTestBase::partitionKey("ds", VARCHAR())}};

  // Scans the partitions with 'filter' on the key, checking the rows and how
  // many splits were skipped. The table schema lists the file columns only.
  const auto assertFilteredScan = [&](std::unique_ptr<common::Filter> filter,
                                      const RowTypePtr& outputType,
                                      const std::string& expectedSql,
                                      int64_t expectedSkippedSplits) {
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .outputType(outputType)
                    .tableHandle(makeTableHandle(
                        "parquet_table",
                        rowType,
                        common::test::SubfieldFiltersBuilder()
                            .add("ds", std::move(filter))
                            .build()))
                    .assignments(assignments)
                    .endTableScan()
                    .planNode();
    auto task = OperatorTestBase::assertQuery(plan, makeSplits(), expectedSql);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "skippedSplits"), expectedSkippedSplits);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "processedSplits"),
        static_cast<int64_t>(partitions.size()) - expectedSkippedSplits);
  };

  {
    SCOPED_TRACE("ds = 'a'");
    assertFilteredScan(
        std::make_unique<common::BytesValues>(
            std::vector<std::string>{"a"}, false),
        ROW({"c0", "ds"}, {BIGINT(), VARCHAR()}),
        "SELECT c0, 'a' FROM tmp",
        2);
  }
  {
    SCOPED_TRACE("ds IS NULL");
    assertFilteredScan(
        std::make_unique<common::IsNull>(),
        ROW({"c0", "ds"}, {BIGINT(), VARCHAR()}),
        "SELECT c0, null FROM tmp",
        2);
  }
  {
    // The key need not be projected.
    SCOPED_TRACE("ds IS NOT NULL");
    assertFilteredScan(
        std::make_unique<common::IsNotNull>(),
        ROW({"c0"}, {BIGINT()}),
        "SELECT c0 FROM tmp UNION ALL SELECT c0 FROM tmp",
        1);
  }
  {
    SCOPED_TRACE("ds = 'b' OR ds IS NULL");
    assertFilteredScan(
        std::make_unique<common::BytesValues>(
            std::vector<std::string>{"b"}, true),
        ROW({"c0"}, {BIGINT()}),
        "SELECT c0 FROM tmp UNION ALL SELECT c0 FROM tmp",
        1);
  }
  {
    // A key the split does not carry is NULL.
    SCOPED_TRACE("missing key");
    partitions = {PartitionKeys{}};
    assertFilteredScan(
        std::make_unique<common::IsNull>(),
        ROW({"c0"}, {BIGINT()}),
        "SELECT c0 FROM tmp",
        0);
    assertFilteredScan(
        std::make_unique<common::BytesValues>(
            std::vector<std::string>{"a"}, false),
        ROW({"c0"}, {BIGINT()}),
        "SELECT c0 FROM tmp WHERE false",
        1);
  }
  {
    // A typed key with a range filter: ds > DATE '2020-09-01' over day counts.
    SCOPED_TRACE("date range");
    partitions = {
        PartitionKeys{{"ds", "19657"}}, PartitionKeys{{"ds", "18000"}}};
    assignments["ds"] = std::make_shared<hive::HiveColumnHandle>(
        "ds",
        hive::HiveColumnHandle::ColumnType::kPartitionKey,
        DATE(),
        DATE(),
        std::vector<common::Subfield>{},
        hive::HiveColumnHandle::ColumnParseParameters{
            hive::HiveColumnHandle::ColumnParseParameters::kDaysSinceEpoch});
    assertFilteredScan(
        std::make_unique<common::BigintRange>(
            18506, std::numeric_limits<int64_t>::max(), false),
        ROW({"c0", "ds"}, {BIGINT(), DATE()}),
        "SELECT c0, '2023-10-27' FROM tmp",
        1);
  }
  {
    // A key only the filter references comes with the table handle's filter
    // column handles.
    SCOPED_TRACE("filter column handle");
    partitions = {PartitionKeys{{"ds", "a"}}, PartitionKeys{{"ds", "b"}}};
    auto tableHandle = std::make_shared<hive::HiveTableHandle>(
        kCudfHiveConnectorId,
        "parquet_table",
        common::test::SubfieldFiltersBuilder()
            .add(
                "ds",
                std::make_unique<common::BytesValues>(
                    std::vector<std::string>{"a"}, false))
            .build(),
        nullptr,
        rowType,
        std::vector<std::string>{},
        std::unordered_map<std::string, std::string>{},
        std::vector<hive::HiveColumnHandlePtr>{
            HiveConnectorTestBase::partitionKey("ds", VARCHAR())});
    auto plan =
        PlanBuilder(pool_.get())
            .startTableScan()
            .outputType(ROW({"c0"}, {BIGINT()}))
            .tableHandle(tableHandle)
            .assignments(
                {{"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())}})
            .endTableScan()
            .planNode();
    auto task =
        OperatorTestBase::assertQuery(plan, makeSplits(), "SELECT c0 FROM tmp");
    EXPECT_EQ(getTableScanRuntimeStat(task, "skippedSplits"), 1);
  }
  {
    // The decision on a split prepared ahead of time carries over to the
    // driver that adopts it.
    SCOPED_TRACE("preloaded splits");
    partitions.clear();
    for (int i = 0; i < 3; ++i) {
      partitions.insert(
          partitions.end(),
          {PartitionKeys{{"ds", "a"}},
           PartitionKeys{{"ds", "b"}},
           PartitionKeys{{"ds", std::nullopt}}});
    }
    assignments["ds"] = HiveConnectorTestBase::partitionKey("ds", VARCHAR());
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .outputType(ROW({"c0", "ds"}, {BIGINT(), VARCHAR()}))
                    .tableHandle(makeTableHandle(
                        "parquet_table",
                        rowType,
                        common::test::SubfieldFiltersBuilder()
                            .add(
                                "ds",
                                std::make_unique<common::BytesValues>(
                                    std::vector<std::string>{"a"}, false))
                            .build()))
                    .assignments(assignments)
                    .endTableScan()
                    .singleAggregation({"ds"}, {"count(1)"})
                    .planNode();
    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "4")
                    .splits(makeSplits())
                    .assertResults("SELECT 'a', 3 * count(*) FROM tmp");
    EXPECT_EQ(getTableScanRuntimeStat(task, "skippedSplits"), 6);
    EXPECT_EQ(getTableScanRuntimeStat(task, "processedSplits"), 3);
  }
}

// The remaining filter sees a partition key as a constant column of the split,
// whether or not the key is projected and whether or not a file column is
// read along with it.
TEST_F(TableScanTest, partitionKeyRemainingFilter) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), DOUBLE()});
  auto vectors = makeVectors(5, 1'000, rowType);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  // The same file in the partitions 'a' and 'bb'. A split is consumed by the
  // task it is added to, so each scan gets fresh ones.
  const auto makeSplits = [&]() {
    return std::vector<
        std::shared_ptr<facebook::velox::connector::ConnectorSplit>>{
        makePartitionedSplit(filePath->getPath(), {{"ds", "a"}}),
        makePartitionedSplit(filePath->getPath(), {{"ds", "bb"}})};
  };
  const facebook::velox::connector::ColumnHandleMap assignments = {
      {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
      {"c1", HiveConnectorTestBase::regularColumn("c1", DOUBLE())},
      {"ds", HiveConnectorTestBase::partitionKey("ds", VARCHAR())}};
  // The filter is parsed against the table schema, which lists the key here.
  const auto dataColumns =
      ROW({"c0", "c1", "ds"}, {BIGINT(), DOUBLE(), VARCHAR()});

  const auto assertFilteredScan = [&](const RowTypePtr& outputType,
                                      const std::string& remainingFilter,
                                      const std::string& expectedSql,
                                      int64_t expectedSkippedSplits) {
    SCOPED_TRACE(remainingFilter);
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .connectorId(kCudfHiveConnectorId)
                    .outputType(outputType)
                    .dataColumns(dataColumns)
                    .assignments(assignments)
                    .remainingFilter(remainingFilter)
                    .endTableScan()
                    .planNode();
    auto task = OperatorTestBase::assertQuery(plan, makeSplits(), expectedSql);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "skippedSplits"), expectedSkippedSplits);
  };

  // A filter over the key and a file column runs after the read, with the key
  // projected or not.
  assertFilteredScan(
      ROW({"c0", "ds"}, {BIGINT(), VARCHAR()}),
      "ds = 'a' OR c0 > 500",
      "SELECT c0, 'a' FROM tmp UNION ALL "
      "SELECT c0, 'bb' FROM tmp WHERE c0 > 500",
      0);
  assertFilteredScan(
      ROW({"c1"}, {DOUBLE()}),
      "ds = 'a' OR c0 > 500",
      "SELECT c1 FROM tmp UNION ALL SELECT c1 FROM tmp WHERE c0 > 500",
      0);
  // A comparison of the key alone is decided per split.
  assertFilteredScan(
      ROW({"c0"}, {BIGINT()}), "ds = 'bb'", "SELECT c0 FROM tmp", 1);
  // Any other filter on the key alone runs over the materialized key, even
  // when no file column is read.
  assertFilteredScan(
      ROW({"c0"}, {BIGINT()}), "length(ds) = 2", "SELECT c0 FROM tmp", 0);
  assertFilteredScan(
      ROW({"ds"}, {VARCHAR()}), "length(ds) = 2", "SELECT 'bb' FROM tmp", 0);
}

// A split round-trips through its serialized form with its partition keys,
// NULL ones included.
TEST_F(TableScanTest, partitionedSplitSerde) {
  auto split = CudfHiveConnectorSplitBuilder("/path/to/file.parquet")
                   .infoColumn("$file_size", "123")
                   .partitionKey("ds", "2021-12-02")
                   .partitionKey("region", std::nullopt)
                   .build();
  auto copy = cudf_velox::connector::hive::CudfHiveConnectorSplit::create(
      split->serialize());
  EXPECT_EQ(copy->filePath, split->filePath);
  EXPECT_EQ(copy->infoColumns, split->infoColumns);
  EXPECT_EQ(copy->partitionKeys, split->partitionKeys);
}

TEST_F(TableScanTest, filterPushdown) {
  auto rowType =
      ROW({"c0", "c1", "c2", "c3"}, {TINYINT(), BIGINT(), DOUBLE(), BOOLEAN()});
  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000, rowType);
  for (int32_t i = 0; i < vectors.size(); i++) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  // c1 >= 0 or null and c3 is true
  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c1",
              std::make_unique<common::BigintRange>(
                  int64_t(0), std::numeric_limits<int64_t>::max(), true))
          .add("c3", std::make_unique<common::BoolValue>(true, false))
          .build();

  auto tableHandle = makeTableHandle(
      "parquet_table", rowType, std::move(subfieldFilters), nullptr);

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto task = assertQuery(
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({"c1", "c3", "c0"}, {BIGINT(), BOOLEAN(), TINYINT()}))
          .tableHandle(tableHandle)
          .assignments(assignments)
          .endTableScan()
          .planNode(),
      filePaths,
      "SELECT c1, c3, c0 FROM tmp WHERE (c1 >= 0 OR c1 IS NULL) AND c3");

  auto tableScanStats = getTableScanStats(task);
  // EXPECT_EQ(tableScanStats.rawInputRows, 10'000);
  // EXPECT_LT(tableScanStats.inputRows, tableScanStats.rawInputRows);
  EXPECT_EQ(tableScanStats.inputRows, tableScanStats.outputRows);

  // Repeat the same but do not project out the filtered columns.
  assignments.clear();
  assignments["c0"] =
      facebook::velox::exec::test::HiveConnectorTestBase::regularColumn(
          "c0", TINYINT());
  assertQuery(
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({"c0"}, {TINYINT()}))
          .tableHandle(tableHandle)
          .assignments(assignments)
          .endTableScan()
          .planNode(),
      filePaths,
      "SELECT c0 FROM tmp WHERE (c1 >= 0 OR c1 IS NULL) AND c3");

  // Count with no projections, however the filter columns c1 and c3 are still
  // read.
  assignments.clear();
  assertQuery(
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({}, {}))
          .tableHandle(tableHandle)
          .assignments(assignments)
          .endTableScan()
          .singleAggregation({}, {"count(1)"})
          .planNode(),
      filePaths,
      "SELECT count(*) FROM tmp WHERE (c1 >= 0 OR c1 IS NULL) AND c3");

  // Do the same for count, no filter, no projections. Only the footer is read.
  assignments.clear();
  tableHandle = makeTableHandle("parquet_table", rowType);
  assertQuery(
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({}, {}))
          .tableHandle(tableHandle)
          .assignments(assignments)
          .endTableScan()
          .singleAggregation({}, {"count(1)"})
          .planNode(),
      filePaths,
      "SELECT count(*) FROM tmp");
}

// Presto pushes an equality on a column into the scan and re-creates the
// column above it as a constant projection. When the scan reads no other
// column, that projection sits over a zero-column input and still runs on the
// GPU, filled to the row count of each batch.
TEST_F(TableScanTest, constantProjectionOverZeroColumnScan) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), VARCHAR()});
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
       makeFlatVector<std::string>({"a", "b", "a", "c", "a"})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c1",
              std::make_unique<common::BytesValues>(
                  std::vector<std::string>{"a"}, false))
          .build();
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .outputType(ROW({}, {}))
                  .tableHandle(makeTableHandle(
                      "parquet_table", rowType, std::move(subfieldFilters)))
                  .endTableScan()
                  .project({"'a' AS c1"})
                  .singleAggregation({"c1"}, {"count(1)"})
                  .planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .split(makeCudfHiveSplit(filePath->getPath()))
                    .copyResults(pool_.get(), task);
  assertEqualResults(
      {makeRowVector(
          {makeFlatVector<std::string>({"a"}), makeFlatVector<int64_t>({3})})},
      {result});

  bool cudfFilterProjectUsed = false;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      cudfFilterProjectUsed |= op.operatorType == "CudfFilterProject";
    }
  }
  EXPECT_TRUE(cudfFilterProjectUsed);
}

TEST_F(TableScanTest, decimalFilterPushdown) {
  auto rowType = ROW({"c0", "c1"}, {DECIMAL(12, 2), DECIMAL(20, 2)});

  auto vector = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>(
              {123, 500, -250, 300, 400, 200}, DECIMAL(12, 2)),
          makeFlatVector<int128_t>(
              {int128_t{200},
               int128_t{200},
               int128_t{700},
               int128_t{700},
               int128_t{900},
               int128_t{-100}},
              DECIMAL(20, 2)),
      });

  std::vector<RowVectorPtr> vectors = {vector};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  // c0 between 1.00 and 4.00 and c1 in (2.00, 7.00)
  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::BigintRange>(
                  int64_t{100}, int64_t{400}, /*nullAllowed*/ false))
          .add(
              "c1",
              common::createHugeintValues(
                  {int128_t{200}, int128_t{700}}, /*nullAllowed*/ false))
          .build();

  auto tableHandle = makeTableHandle(
      "parquet_table", rowType, std::move(subfieldFilters), nullptr);

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT c0, c1 FROM tmp "
      "WHERE c0 BETWEEN CAST('1.00' AS DECIMAL(12, 2)) "
      "AND CAST('4.00' AS DECIMAL(12, 2)) "
      "AND c1 IN (CAST('2.00' AS DECIMAL(20, 2)), "
      "CAST('7.00' AS DECIMAL(20, 2)))");
}

TEST_F(TableScanTest, decimalStatsFilterIoPruning) {
  auto rowType = ROW({"c0", "c1"}, {DECIMAL(12, 2), DECIMAL(20, 2)});
  auto vec0 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({100, 200}, DECIMAL(12, 2)),
       makeFlatVector<int128_t>(
           {int128_t{1000}, int128_t{2000}}, DECIMAL(20, 2))});
  auto vec1 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({300, 400}, DECIMAL(12, 2)),
       makeFlatVector<int128_t>(
           {int128_t{3000}, int128_t{4000}}, DECIMAL(20, 2))});
  auto vec2 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({500, 600}, DECIMAL(12, 2)),
       makeFlatVector<int128_t>(
           {int128_t{5000}, int128_t{6000}}, DECIMAL(20, 2))});

  std::vector<RowVectorPtr> vectors = {vec0, vec1, vec2};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  common::SubfieldFilters filters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::BigintRange>(
                  int64_t{300}, int64_t{400}, /*nullAllowed*/ false))
          .add(
              "c1",
              std::make_unique<common::HugeintRange>(
                  int128_t{3000}, int128_t{4000}, /*nullAllowed*/ false))
          .build();

  auto metrics = readParquetWithStatsFilter(
      filePath->getPath(), rowType, filters, /*useJitFilter*/ true);
  EXPECT_EQ(metrics.inputRowGroups, 3);
  ASSERT_TRUE(metrics.rowGroupsAfterStats.has_value());
  EXPECT_EQ(metrics.rowGroupsAfterStats.value(), 1);
  EXPECT_EQ(metrics.outputRows, 2);
}

TEST_F(TableScanTest, doubleStatsFilterIoPruning) {
  auto rowType = ROW({"c0", "c1"}, {DOUBLE(), DOUBLE()});
  auto vec0 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<double>({1.0, 2.0}),
       makeFlatVector<double>({10.0, 20.0})});
  auto vec1 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<double>({3.0, 4.0}),
       makeFlatVector<double>({30.0, 40.0})});
  auto vec2 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<double>({5.0, 6.0}),
       makeFlatVector<double>({50.0, 60.0})});

  std::vector<RowVectorPtr> vectors = {vec0, vec1, vec2};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  common::SubfieldFilters filters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::DoubleRange>(
                  3.0,
                  /*lowerUnbounded*/ false,
                  /*lowerExclusive*/ false,
                  4.0,
                  /*upperUnbounded*/ false,
                  /*upperExclusive*/ false,
                  /*nullAllowed*/ false))
          .add(
              "c1",
              std::make_unique<common::DoubleRange>(
                  30.0,
                  /*lowerUnbounded*/ false,
                  /*lowerExclusive*/ false,
                  40.0,
                  /*upperUnbounded*/ false,
                  /*upperExclusive*/ false,
                  /*nullAllowed*/ false))
          .build();

  auto metrics = readParquetWithStatsFilter(
      filePath->getPath(), rowType, filters, /*useJitFilter*/ true);
  EXPECT_EQ(metrics.inputRowGroups, 3);
  ASSERT_TRUE(metrics.rowGroupsAfterStats.has_value());
  EXPECT_EQ(metrics.rowGroupsAfterStats.value(), 1);
  EXPECT_EQ(metrics.outputRows, 2);
}

TEST_F(TableScanTest, timestampStatsFilterIoPruning) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  // 1ns equality is impossible in the FILE unit, not just the output unit.
  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  const auto rowType = ROW({"ts"}, {TIMESTAMP()});
  auto file = TempFilePath::create();
  std::vector<RowVectorPtr> groups;
  for (int64_t seconds : {1, 3, 5}) {
    groups.push_back(makeRowVector(
        {"ts"},
        {makeFlatVector<Timestamp>(
            {Timestamp(seconds, 0), Timestamp(seconds + 1, 0)})}));
  }
  writeToFile(file->getPath(), groups);
  for (const bool impossible : {false, true}) {
    auto filters = common::test::SubfieldFiltersBuilder()
                       .add(
                           "ts",
                           impossible ? common::Filter::equal(Timestamp(3, 1))
                                      : common::Filter::between(
                                            Timestamp(3, 0), Timestamp(4, 0)))
                       .build();
    const auto metrics = readParquetWithStatsFilter(
        file->getPath(), rowType, filters, true, config.timestampUnit);
    EXPECT_EQ(metrics.inputRowGroups, 3);
    ASSERT_TRUE(metrics.rowGroupsAfterStats.has_value());
    EXPECT_EQ(*metrics.rowGroupsAfterStats, impossible ? 0 : 1);
    EXPECT_EQ(metrics.outputRows, impossible ? 0 : 2);
  }
}

TEST_F(TableScanTest, splitOffsetAndLength) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  // Note that the number of row groups selected within `halfFileSize` may
  // change in the future and this test may start failing. In such a case,
  // just adjust the duckdb sql string accordingly.
  const auto halfFileSize = fs::file_size(filePath->getPath()) / 2;

  // First half of file - OFFSET 0 LIMIT 6000
  assertQuery(
      tableScanNode(),
      makeCudfHiveConnectorSplit(filePath->getPath(), 0, halfFileSize),
      "SELECT * FROM tmp OFFSET 0 LIMIT 6000");

  // Second half of file - OFFSET 6000 LIMIT 4000
  assertQuery(
      tableScanNode(),
      makeCudfHiveConnectorSplit(filePath->getPath(), halfFileSize),
      "SELECT * FROM tmp OFFSET 6000 LIMIT 4000");

  const auto fileSize = fs::file_size(filePath->getPath());

  // All row groups
  assertQuery(
      tableScanNode(),
      makeCudfHiveConnectorSplit(filePath->getPath(), 0, fileSize),
      "SELECT * FROM tmp");

  // No row groups
  assertQuery(
      tableScanNode(),
      makeCudfHiveConnectorSplit(filePath->getPath(), fileSize),
      "SELECT * FROM tmp LIMIT 0");
}

// A split carries the file size in its properties or, as Presto sends it, in
// the $file_size info column; both survive a serialization round trip.
TEST_F(TableScanTest, splitCarriesFileSize) {
  using cudf_velox::connector::hive::CudfHiveConnectorSplit;
  auto split =
      CudfHiveConnectorSplitBuilder("/data/file.parquet")
          .fileProperties(
              FileProperties{.fileSize = 1'234, .modificationTime = 5'678})
          .build();
  auto copy = CudfHiveConnectorSplit::create(split->serialize());
  ASSERT_TRUE(copy->properties.has_value());
  EXPECT_EQ(copy->properties->fileSize, 1'234);
  EXPECT_EQ(copy->properties->modificationTime, 5'678);
  EXPECT_EQ(copy->fileSize(), 1'234);

  auto fromInfoColumn = CudfHiveConnectorSplitBuilder("/data/file.parquet")
                            .infoColumn("$file_size", "1234")
                            .build();
  EXPECT_FALSE(fromInfoColumn->properties.has_value());
  EXPECT_EQ(fromInfoColumn->fileSize(), 1'234);
  EXPECT_EQ(
      CudfHiveConnectorSplit::create(fromInfoColumn->serialize())->fileSize(),
      1'234);

  auto bare = CudfHiveConnectorSplitBuilder("/data/file.parquet").build();
  EXPECT_FALSE(bare->fileSize().has_value());
  EXPECT_FALSE(
      CudfHiveConnectorSplit::create(bare->serialize())
          ->properties.has_value());

  // A negative size in the properties is no size, so the info column stands
  // in for it, and a valid size in the properties wins over the info column.
  EXPECT_EQ(
      CudfHiveConnectorSplitBuilder("/data/file.parquet")
          .fileProperties(FileProperties{.fileSize = -1})
          .infoColumn("$file_size", "1234")
          .build()
          ->fileSize(),
      1'234);
  EXPECT_FALSE(CudfHiveConnectorSplitBuilder("/data/file.parquet")
                   .fileProperties(FileProperties{.fileSize = -1})
                   .build()
                   ->fileSize()
                   .has_value());
  EXPECT_EQ(
      CudfHiveConnectorSplitBuilder("/data/file.parquet")
          .fileProperties(FileProperties{.fileSize = 1'234})
          .infoColumn("$file_size", "5678")
          .build()
          ->fileSize(),
      1'234);
  for (const auto* notASize : {"", "abc", "-1", "12.5"}) {
    EXPECT_FALSE(CudfHiveConnectorSplitBuilder("/data/file.parquet")
                     .infoColumn("$file_size", notASize)
                     .build()
                     ->fileSize()
                     .has_value())
        << notASize;
  }
}

// Verify that a `count(*)` scan with no projected columns returns the correct
// row count from the Parquet footer
TEST_F(TableScanTest, countStarNoProjectedColumns) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  // Scans no columns, the shape a `SELECT count(*)` plan produces.
  auto countStarPlan = PlanBuilder(pool_.get())
                           .startTableScan()
                           .outputType(ROW({}, {}))
                           .tableHandle(makeTableHandle())
                           .endTableScan()
                           .singleAggregation({}, {"count(1)"})
                           .planNode();

  // Counts the same rows through a decoded column, the oracle for the
  // footer-derived counts below.
  auto countColumnPlan = PlanBuilder(pool_.get())
                             .startTableScan()
                             .outputType(ROW({"c0"}, {INTEGER()}))
                             .tableHandle(makeTableHandle())
                             .endTableScan()
                             .singleAggregation({}, {"count(1)"})
                             .planNode();

  const auto fileSize = fs::file_size(filePath->getPath());
  const auto halfFileSize = fileSize / 2;

  const auto countRows = [&](const core::PlanNodePtr& plan,
                             uint64_t start,
                             uint64_t length) {
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .split(Split(makeCudfHiveConnectorSplit(
                          filePath->getPath(), start, length)))
                      .copyResults(pool_.get(), task);
    EXPECT_EQ(result->size(), 1);
    // A footer-only scan reads no column chunks.
    if (plan == countStarPlan) {
      EXPECT_LT(
          getTableScanRuntimeStat(task, io::kStorageReadBytes), fileSize / 4);
    }
    return result->childAt(0)->as<SimpleVector<int64_t>>()->valueAt(0);
  };

  // A split owns only the row groups that start inside its byte range, so a
  // whole-file footer count would over-count either half.
  const auto firstHalf = countRows(countStarPlan, 0, halfFileSize);
  const auto secondHalf =
      countRows(countStarPlan, halfFileSize, fileSize - halfFileSize);
  EXPECT_EQ(firstHalf, countRows(countColumnPlan, 0, halfFileSize));
  EXPECT_EQ(
      secondHalf,
      countRows(countColumnPlan, halfFileSize, fileSize - halfFileSize));
  EXPECT_EQ(firstHalf + secondHalf, 10'000);

  // A split that starts past the last row group owns no rows.
  EXPECT_EQ(countRows(countStarPlan, fileSize, 1), 0);
}

// A remaining filter that folds to a constant must either keep the row count
// from the footer or skip the split without reading any columns.
TEST_F(TableScanTest, constantRemainingFilter) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  using CountAndSkippedSplits = std::pair<int64_t, int64_t>;
  const auto countRows = [&](const core::TypedExprPtr& remainingFilter) {
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .outputType(ROW({}, {}))
                    .tableHandle(makeTableHandle(
                        "parquet_table", rowType_, {}, remainingFilter))
                    .endTableScan()
                    .singleAggregation({}, {"count(1)"})
                    .planNode();
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .split(makeCudfHiveSplit(filePath->getPath()))
                      .copyResults(pool_.get(), task);
    EXPECT_EQ(result->size(), 1);
    return CountAndSkippedSplits{
        result->childAt(0)->as<SimpleVector<int64_t>>()->valueAt(0),
        getTableScanRuntimeStat(task, "skippedSplits")};
  };

  EXPECT_EQ(
      countRows(std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true)),
      CountAndSkippedSplits(10'000, 0));
  EXPECT_EQ(
      countRows(std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false)),
      CountAndSkippedSplits(0, 1));
  EXPECT_EQ(
      countRows(
          std::make_shared<core::ConstantTypedExpr>(
              BOOLEAN(), Variant::null(TypeKind::BOOLEAN))),
      CountAndSkippedSplits(0, 1));

  // An unsupported non-constant filter that references no column falls back
  // to the CPU data source.
  auto randomFilter = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::CallTypedExpr>(
              DOUBLE(), std::vector<core::TypedExprPtr>{}, "rand"),
          std::make_shared<core::ConstantTypedExpr>(DOUBLE(), -1.0),
      },
      "gt");
  EXPECT_EQ(countRows(randomFilter), CountAndSkippedSplits(10'000, 0));
}

// Verify that extractFiltersFromRemainingFilter extracts simple single-column
// filters from the remaining filter into subfield filters for pushdown.
// When a filter like "c0 = 1" is fully extracted,
// cudfRemainingFilterExpression_ is null and totalRemainingFilterWallNanos is
// 0. Without extraction, the filter runs post-read on the GPU and the stat is
// > 0.
TEST_F(TableScanTest, remainingFilterExtraction) {
  auto rowType = ROW({"c0", "c1", "c2"}, {BIGINT(), BIGINT(), DOUBLE()});
  auto vectors = makeVectors(5, 1'000, rowType);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  // "c0 = 1" is a single-column equality that should be fully extracted into
  // a subfield filter, leaving no remaining filter to evaluate post-read.
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(assignments)
                  .remainingFilter("c0 = 1")
                  .endTableScan()
                  .planNode();

  auto task = assertQuery(plan, {filePath}, "SELECT * FROM tmp WHERE c0 = 1");

  // Verify the filter was fully extracted: no post-read remaining filter ran.
  const auto scanStats = PlanNodeStats::extract(task->taskStats(), plan->id());
  EXPECT_EQ(scanStats.customSum("totalRemainingFilterWallNanos"), 0)
      << "Expected no remaining filter time when filter is fully extracted";
}

// A TIMESTAMP range filter, pushed down or extracted from the remaining
// filter, keeps the rows the CPU scan keeps for each reader timestamp unit,
// including sub-tick file values, pre-epoch bounds and nulls.
TEST_F(TableScanTest, timestampRangeFilter) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  // Pin nanoseconds so reader.timestamp_unit=9 and sub-microsecond filter
  // bounds run on the GPU rather than falling back to CPU.
  config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
  const auto rowType = ROW({"c0", "c1"}, {TIMESTAMP(), BIGINT()});
  const Timestamp bound(1'700'000'000, 0);
  const std::string boundSql = "timestamp '2023-11-14 22:13:20'";
  const std::vector<std::string> filters{
      "c0 > " + boundSql,
      // This value is representable in the nanosecond FILE, even when the
      // requested output unit is coarser. It must exclude the 500ns row.
      "c0 <> timestamp '2023-11-14 22:13:20.000000500'",
      "c0 > timestamp '1969-12-31 23:59:59.9995'",
      "c0 > " + boundSql + " OR c0 IS NULL",
  };

  for (const auto& [cpuReaderUnit, nanosPerTick] :
       {std::pair{"3", 1'000'000},
        std::pair{"6", 1'000},
        std::pair{"9", 1}}) {
    SCOPED_TRACE(cpuReaderUnit);
    const auto ticksFromBound = [&](int64_t ticks) {
      return Timestamp::fromNanos(bound.toNanos() + ticks * nanosPerTick);
    };
    auto filePath = TempFilePath::create();
    writeToFile(
        filePath->getPath(),
        makeRowVector(
            {"c0", "c1"},
            {makeNullableFlatVector<Timestamp>(
                 {ticksFromBound(-2),
                  ticksFromBound(-1),
                  bound,
                  std::nullopt,
                  ticksFromBound(1),
                  ticksFromBound(2),
                  Timestamp(bound.getSeconds(), 500),
                  Timestamp(-1, 999'500'500),
                  Timestamp(-1, 999'499'500)}),
             makeFlatVector<int64_t>({0, 1, 2, 3, 4, 5, 6, 7, 8})}));

    for (const auto& filter : filters) {
      for (const bool pushedDown : {true, false}) {
        SCOPED_TRACE(fmt::format("{} pushedDown={}", filter, pushedDown));
        PlanBuilder planBuilder(pool_.get());
        auto& scan =
            planBuilder.startTableScan()
                .connectorId(kCudfHiveConnectorId)
                .outputType(rowType)
                .dataColumns(rowType)
                .assignments(
                    facebook::velox::exec::test::HiveConnectorTestBase::
                        allRegularColumns(rowType));
        if (pushedDown) {
          scan.subfieldFilter(filter);
        } else {
          scan.remainingFilter(filter);
        }
        const auto plan = scan.endTableScan().planNode();
        const auto run = [&](std::shared_ptr<Task>& task) {
          return AssertQueryBuilder(plan)
              .connectorSessionProperty(
                  kCudfHiveConnectorId,
                  hive::HiveConfig::kReadTimestampUnitSession,
                  cpuReaderUnit)
              .split(makeCudfHiveSplit(filePath->getPath()))
              .copyResults(pool_.get(), task);
        };

        std::shared_ptr<Task> task;
        const auto gpuResult = run(task);
        EXPECT_TRUE(toPlanStats(task->taskStats())
                        .at(plan->id())
                        .operatorStats.contains("CudfToVelox"));
        // A remaining filter is extracted into a subfield filter, leaving no
        // remaining filter to evaluate.
        EXPECT_EQ(
            toPlanStats(task->taskStats())
                .at(plan->id())
                .customStats.at("totalRemainingFilterWallNanos")
                .sum,
            0);
        unregisterCudf();
        SCOPE_EXIT {
          registerCudf();
        };
        const auto cpuResult = run(task);
        assertEqualResults({cpuResult}, {gpuResult});
      }
    }
  }
}

TEST_F(TableScanTest, nestedTimestampConversionPreservesDate) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto dates = makeFlatVector<int32_t>({-1, 1}, DATE());
  auto nested = makeRowVector(
      {"ts", "day"},
      {makeFlatVector<Timestamp>(
           {Timestamp(-1, 999'500'000), Timestamp(0, 500'000)}),
       dates});
  auto input = makeRowVector(
      {"filter_ts", "nested"},
      {makeFlatVector<Timestamp>({Timestamp(1, 0), Timestamp(2, 0)}), nested});
  auto file = TempFilePath::create();
  writeToFile(file->getPath(), input);
  auto plan = PlanBuilder(pool())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(input->rowType())
                  .dataColumns(input->rowType())
                  .subfieldFilter("filter_ts > timestamp '1970-01-01 00:00:00'")
                  .endTableScan()
                  .planNode();
  auto expected = makeRowVector(
      {"filter_ts", "nested"},
      {input->childAt(0),
       makeRowVector(
           {"ts", "day"},
           {makeFlatVector<Timestamp>(
                {Timestamp(-1, 999'000'000), Timestamp(0, 0)}),
            dates})});
  AssertQueryBuilder(plan)
      .split(makeCudfHiveSplit(file->getPath()))
      .assertResults(expected);
}

TEST_F(TableScanTest, mixedFileTimestampUnits) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto input = makeRowVector(
      {"ms", "us"},
      {makeFlatVector<Timestamp>({Timestamp(0, 1'000'000), Timestamp(0, 0)}),
       makeFlatVector<Timestamp>(
           {Timestamp(0, 500'000), Timestamp(0, 500'000)})});
  const auto stream = cudf::get_default_stream();
  auto table = with_arrow::toCudfTable(
      input, pool(), stream, cudf::get_current_device_resource_ref());
  auto columns = table->release();
  columns[0] = cudf::cast(
      columns[0]->view(),
      cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS},
      stream,
      cudf::get_current_device_resource_ref());
  table = std::make_unique<cudf::table>(std::move(columns));
  cudf::io::table_input_metadata metadata(table->view());
  metadata.column_metadata[0].set_name("ms");
  metadata.column_metadata[1].set_name("us");
  auto file = TempFilePath::create();
  auto options = cudf::io::parquet_writer_options::builder(
                     cudf::io::sink_info{file->getPath()}, table->view())
                     .metadata(metadata)
                     .build();
  cudf::io::write_parquet(options, stream);
  auto plan = PlanBuilder(pool())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(input->rowType())
                  .dataColumns(input->rowType())
                  .subfieldFilters(
                      {"ms > timestamp '1970-01-01 00:00:00'",
                       "us > timestamp '1970-01-01 00:00:00'"})
                  .endTableScan()
                  .planNode();
  AssertQueryBuilder(plan)
      .split(makeCudfHiveSplit(file->getPath()))
      .assertResults(makeRowVector(
          {"ms", "us"},
          {makeFlatVector<Timestamp>({Timestamp(0, 1'000'000)}),
           makeFlatVector<Timestamp>({Timestamp(0, 0)})}));
}

// A file with INT96 has all its timestamps, including nanosecond INT64 ones,
// read and filtered as microseconds before the cast to the session unit. The
// filters keep sub-millisecond values, and the year 2500, beyond the
// nanosecond range, survives the read.
TEST_F(TableScanTest, int96TimestampFilter) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  const Timestamp year2500(16'725'225'600, 0);
  auto input = makeRowVector(
      {"int96", "int64"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1, 0), Timestamp(1, 500'000), year2500}),
       makeFlatVector<Timestamp>(
           {Timestamp(2, 0), Timestamp(2, 500'000), Timestamp(3, 0)})});
  const auto stream = cudf::get_default_stream();
  auto table = with_arrow::toCudfTable(
      input, pool(), stream, cudf::get_current_device_resource_ref());
  auto columns = table->release();
  columns[1] = cudf::cast(
      columns[1]->view(),
      cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS},
      stream,
      cudf::get_current_device_resource_ref());
  table = std::make_unique<cudf::table>(std::move(columns));
  cudf::io::table_input_metadata metadata(table->view());
  metadata.column_metadata[0].set_name("int96").set_int96_timestamps(true);
  metadata.column_metadata[1].set_name("int64");
  auto file = TempFilePath::create();
  cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(
          cudf::io::sink_info{file->getPath()}, table->view())
          .metadata(metadata)
          .build(),
      stream);
  // Either filter keeps the last two rows.
  const auto expected = makeRowVector(
      {"int96", "int64"},
      {makeFlatVector<Timestamp>({Timestamp(1, 0), year2500}),
       makeFlatVector<Timestamp>({Timestamp(2, 0), Timestamp(3, 0)})});
  for (const auto& filter :
       {"int96 > timestamp '1970-01-01 00:00:01'",
        "int64 > timestamp '1970-01-01 00:00:02'"}) {
    SCOPED_TRACE(filter);
    auto plan = PlanBuilder(pool())
                    .startTableScan()
                    .connectorId(kCudfHiveConnectorId)
                    .outputType(input->rowType())
                    .dataColumns(input->rowType())
                    .subfieldFilter(filter)
                    .endTableScan()
                    .planNode();
    AssertQueryBuilder(plan)
        .split(makeCudfHiveSplit(file->getPath()))
        .assertResults(expected);
  }
}

// Rebuild both physical decimal widths and timestamp units on every split.
TEST_F(TableScanTest, mixedDecimalTimestampFilter) {
  const auto type = ROW({"ts", "price"}, {TIMESTAMP(), DECIMAL(5, 2)});
  std::vector<std::shared_ptr<TempFilePath>> files;
  for (const auto precision :
       {TimestampPrecision::kMicroseconds, TimestampPrecision::kMilliseconds}) {
    auto file = TempFilePath::create();
    writeCompactDecimalParquet(
        file,
        makeRowVector(
            {"ts", "price"},
            {makeFlatVector<Timestamp>(
                 {Timestamp(0, 500'000), Timestamp(0, 2'000'000)}),
             makeFlatVector<int64_t>({100, 200}, DECIMAL(5, 2))}),
        precision);
    files.push_back(file);
  }
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(type)
                  .dataColumns(type)
                  .subfieldFilters(
                      {"ts > timestamp '1970-01-01 00:00:00'",
                       "price <= CAST('2.00' AS DECIMAL(5,2))"})
                  .endTableScan()
                  .planNode();
  auto expected = makeRowVector(
      {"ts", "price"},
      {makeFlatVector<Timestamp>(
           {Timestamp(0, 0), Timestamp(0, 2'000'000), Timestamp(0, 2'000'000)}),
       makeFlatVector<int64_t>({100, 200, 200}, DECIMAL(5, 2))});
  auto task =
      AssertQueryBuilder(plan)
          .maxDrivers(1)
          .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "2")
          .splits(makeCudfHiveConnectorSplits(files))
          .assertResults(expected);
  const auto planStats = toPlanStats(task->taskStats());
  const auto& stats = planStats.at(plan->id()).customStats;
  ASSERT_TRUE(
      stats.contains(std::string(TableScanStatNames::kPreloadedSplits)));
  EXPECT_GT(stats.at(std::string(TableScanStatNames::kPreloadedSplits)).sum, 0);
}

TEST_F(TableScanTest, remainingFilterEligibility) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto data = makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3, 4}));
  const auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto testFilter = [&](const std::string& filter,
                        const RowVectorPtr& expected,
                        bool expectCudfScan) {
    SCOPED_TRACE(filter);

    auto scanPlan = PlanBuilder(pool_.get())
                        .startTableScan()
                        .connectorId(kCudfHiveConnectorId)
                        .outputType(rowType)
                        .dataColumns(rowType)
                        .assignments(assignments)
                        .remainingFilter(filter)
                        .endTableScan()
                        .planNode();

    // A file no earlier scan read; see wasCudfScanUsed().
    const auto filePath = TempFilePath::create();
    writeToFile(filePath->getPath(), data);

    std::shared_ptr<Task> task;
    auto actual = AssertQueryBuilder(scanPlan)
                      .config(CudfConfig::kCudfEnabled, true)
                      .splits(makeCudfHiveConnectorSplits({filePath}))
                      .copyResults(pool(), task);

    assertEqualResults({expected}, {actual});
    EXPECT_EQ(wasCudfScanUsed(task, scanPlan->id()), expectCudfScan);
  };

  // A supported, non-extractable remaining filter keeps the scan on GPU.
  testFilter(
      "c0 % 2 = 0",
      makeNamedRowVector("c0", makeFlatVector<int64_t>({2, 4})),
      true);

  // An unsupported nested function falls back to the CPU Hive data source.
  testFilter(
      "to_big_endian_64(c0) = to_big_endian_64(CAST(1 AS BIGINT))",
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1})),
      false);

  // The data source extracts this filter into a subfield filter the cuDF AST
  // cannot express, so the scan falls back to the CPU Hive data source.
  testFilter(
      "c0 not in (1, 3)",
      makeNamedRowVector("c0", makeFlatVector<int64_t>({2, 4})),
      false);

  // The data source extracts this filter into a sample rate. The cuDF data
  // source does not sample, so the scan falls back to the CPU Hive data source.
  {
    SCOPED_TRACE("rand() < 0.5");
    const auto sampledFilePath = TempFilePath::create();
    auto scanPlan =
        makeRemainingFilterPlan(data, "rand() < 0.5", sampledFilePath);
    std::shared_ptr<Task> task;
    auto actual = AssertQueryBuilder(scanPlan)
                      .config(CudfConfig::kCudfEnabled, true)
                      .splits(makeCudfHiveConnectorSplits({sampledFilePath}))
                      .copyResults(pool(), task);
    EXPECT_LE(actual->size(), data->size());
    EXPECT_FALSE(wasCudfScanUsed(task, scanPlan->id()));
  }

  // The connector picks a data source again for each split it preloads, so
  // these scans read several splits.
  const auto testPreloadedSplits = [&](const std::string& filter,
                                       bool expectCudfScan) {
    SCOPED_TRACE(fmt::format("Preloaded splits: {}", filter));
    const auto scanPlan = PlanBuilder(pool_.get())
                              .startTableScan()
                              .connectorId(kCudfHiveConnectorId)
                              .outputType(rowType)
                              .dataColumns(rowType)
                              .assignments(assignments)
                              .remainingFilter(filter)
                              .endTableScan()
                              .planNode();

    // Files no earlier scan read; see wasCudfScanUsed().
    const auto filePaths = makeFilePaths(3);
    for (const auto& filePath : filePaths) {
      writeToFile(filePath->getPath(), data);
    }

    std::shared_ptr<Task> task;
    const auto actual =
        AssertQueryBuilder(scanPlan)
            .config(CudfConfig::kCudfEnabled, true)
            .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "2")
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .copyResults(pool(), task);

    assertEqualResults(
        {makeNamedRowVector("c0", makeFlatVector<int64_t>({2, 4, 2, 4, 2, 4}))},
        {actual});
    EXPECT_EQ(wasCudfScanUsed(task, scanPlan->id()), expectCudfScan);
    const auto planStats =
        PlanNodeStats::extract(task->taskStats(), scanPlan->id());
    const auto& customStats = planStats.customStats;
    ASSERT_EQ(
        customStats.count(std::string(TableScanStatNames::kPreloadedSplits)),
        1);
    EXPECT_GT(
        customStats.at(std::string(TableScanStatNames::kPreloadedSplits)).sum,
        0);
  };
  testPreloadedSplits("c0 % 2 = 0", true);
  testPreloadedSplits("c0 not in (1, 3)", false);
}

TEST_F(TableScanTest, subfieldFilterEligibility) {
  auto rowType = ROW("c0", BIGINT());
  auto data = makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3, 4}));
  const auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto testFilter = [&](const std::string& filter,
                        const RowVectorPtr& expected,
                        bool expectCudfScan) {
    SCOPED_TRACE(filter);

    auto scanPlan = PlanBuilder(pool_.get())
                        .startTableScan()
                        .connectorId(kCudfHiveConnectorId)
                        .outputType(rowType)
                        .dataColumns(rowType)
                        .assignments(assignments)
                        .subfieldFilter(filter)
                        .endTableScan()
                        .planNode();

    // A file no earlier scan read; see wasCudfScanUsed().
    const auto filePath = TempFilePath::create();
    writeToFile(filePath->getPath(), data);

    std::shared_ptr<Task> task;
    auto actual = AssertQueryBuilder(scanPlan)
                      .config(CudfConfig::kCudfEnabled, true)
                      .splits(makeCudfHiveConnectorSplits({filePath}))
                      .copyResults(pool(), task);

    assertEqualResults({expected}, {actual});
    EXPECT_EQ(wasCudfScanUsed(task, scanPlan->id()), expectCudfScan);
  };

  testFilter(
      "c0 in (1, 3)",
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 3})),
      true);

  // The cuDF AST has no negated list of values, so the scan falls back to the
  // CPU Hive data source.
  testFilter(
      "c0 not in (1, 3)",
      makeNamedRowVector("c0", makeFlatVector<int64_t>({2, 4})),
      false);

  // The cuDF data source reads top-level columns only, so a filter on a nested
  // field falls back to the CPU Hive data source.
  {
    SCOPED_TRACE("s.a = 1");
    const auto nestedType = ROW({{"s", ROW("a", BIGINT())}, {"c1", BIGINT()}});
    const auto nestedFilePath = TempFilePath::create();
    writeToFile(
        nestedFilePath->getPath(),
        makeRowVector(
            {"s", "c1"},
            {makeNamedRowVector("a", makeFlatVector<int64_t>({1, 2})),
             makeFlatVector<int64_t>({10, 20})}));
    auto scanPlan = PlanBuilder(pool_.get())
                        .startTableScan()
                        .connectorId(kCudfHiveConnectorId)
                        .outputType(ROW("c1", BIGINT()))
                        .dataColumns(nestedType)
                        .subfieldFilter("s.a = 1")
                        .endTableScan()
                        .planNode();
    std::shared_ptr<Task> task;
    auto actual = AssertQueryBuilder(scanPlan)
                      .config(CudfConfig::kCudfEnabled, true)
                      .splits(makeCudfHiveConnectorSplits({nestedFilePath}))
                      .copyResults(pool(), task);
    assertEqualResults(
        {makeNamedRowVector("c1", makeFlatVector<int64_t>({10}))}, {actual});
    EXPECT_FALSE(wasCudfScanUsed(task, scanPlan->id()));
  }
}

TEST_F(TableScanTest, remainingFilterTimestampTimezoneEligibility) {
  auto rowType = ROW({"event_ts"}, {TIMESTAMP()});
  auto data = makeNamedRowVector(
      "event_ts",
      makeFlatVector<Timestamp>(
          {
              Timestamp(1767297600, 0), // 2026-01-01 20:00:00 UTC.
              Timestamp(1767258000, 0), // 2026-01-01 09:00:00 UTC.
          },
          TIMESTAMP()));
  const auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto testFilter = [&](const std::string& filter,
                        bool adjustTimestampToTimezone,
                        const RowVectorPtr& expected,
                        bool expectCudfScan) {
    SCOPED_TRACE(filter);

    auto scanPlan = PlanBuilder(pool_.get())
                        .startTableScan()
                        .connectorId(kCudfHiveConnectorId)
                        .outputType(rowType)
                        .dataColumns(rowType)
                        .assignments(assignments)
                        .remainingFilter(filter)
                        .endTableScan()
                        .planNode();

    // A file no earlier scan read; see wasCudfScanUsed().
    const auto filePath = TempFilePath::create();
    writeToFile(filePath->getPath(), data);

    std::shared_ptr<Task> task;
    auto actual = AssertQueryBuilder(scanPlan)
                      .config(CudfConfig::kCudfEnabled, true)
                      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
                      .config(
                          QueryConfig::kAdjustTimestampToTimezone,
                          adjustTimestampToTimezone ? "true" : "false")
                      .splits(makeCudfHiveConnectorSplits({filePath}))
                      .copyResults(pool(), task);

    assertEqualResults({expected}, {actual});
    EXPECT_EQ(wasCudfScanUsed(task, scanPlan->id()), expectCudfScan);
  };

  auto firstRow = makeNamedRowVector(
      "event_ts",
      makeFlatVector<Timestamp>(
          {Timestamp(1767297600, 0)},
          TIMESTAMP())); // 2026-01-01 20:00:00 UTC.
  auto noRows = makeRowVector(rowType, 0);

  // Without session-timezone adjustment, day truncation is safe on GPU.
  testFilter(
      "date_trunc('day', event_ts) = TIMESTAMP '2026-01-01 00:00:00'",
      false,
      data,
      true);

  // Day truncation must use CPU session-timezone semantics when adjustment is
  // enabled.
  testFilter(
      "date_trunc('day', event_ts) = TIMESTAMP '2026-01-01 18:30:00'",
      true,
      noRows,
      false);

  // Minute truncation is timezone-insensitive and remains eligible. With
  // adjustment enabled the literal is Asia/Kolkata time, so 01:30 on January 2
  // there is the first row's 20:00 UTC on January 1.
  testFilter(
      "date_trunc('minute', event_ts) = TIMESTAMP '2026-01-02 01:30:00'",
      true,
      firstRow,
      true);
}

TEST_F(TableScanTest, remainingFilterCastFromVarcharEligibility) {
  auto rowType = ROW({{"c0", VARCHAR()}, {"c1", BIGINT()}});
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<std::string>({"1.5", "x", "inf", "0.5"}),
       makeFlatVector<int64_t>({1, 2, 3, 4})});
  const auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto testFilter =
      [&](const std::string& filter,
          const std::unordered_map<std::string, std::string>& sessionConfig,
          const RowVectorPtr& expected,
          bool expectCudfScan) {
        SCOPED_TRACE(filter);

        auto scanPlan = PlanBuilder(pool_.get())
                            .startTableScan()
                            .connectorId(kCudfHiveConnectorId)
                            .outputType(rowType)
                            .dataColumns(rowType)
                            .assignments(assignments)
                            .remainingFilter(filter)
                            .endTableScan()
                            .planNode();

        // A file no earlier scan read; see wasCudfScanUsed().
        const auto filePath = TempFilePath::create();
        writeToFile(filePath->getPath(), data);

        std::shared_ptr<Task> task;
        auto actual = AssertQueryBuilder(scanPlan)
                          .config(CudfConfig::kCudfEnabled, true)
                          .configs(sessionConfig)
                          .splits(makeCudfHiveConnectorSplits({filePath}))
                          .copyResults(pool(), task);

        assertEqualResults({expected}, {actual});
        EXPECT_EQ(wasCudfScanUsed(task, scanPlan->id()), expectCudfScan);
      };

  const std::string tryCastFilter = "try_cast(c0 as double) > 1.0";
  auto firstRow = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<std::string>({"1.5"}), makeFlatVector<int64_t>({1})});

  // The connector does not see the session's cast settings, so a cast from
  // VARCHAR stays on the CPU data source in every session.
  testFilter(tryCastFilter, {}, firstRow, false);

  // The GPU cast would follow Presto's strict rules and drop 'inf', which
  // this session accepts.
  testFilter(
      tryCastFilter,
      {{core::QueryConfig::kCastStringToFloatingPointLenientInfNan, "true"}},
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<std::string>({"1.5", "inf"}),
           makeFlatVector<int64_t>({1, 3})}),
      false);

  testFilter(
      tryCastFilter,
      {{core::QueryConfig::kLegacyCast, "true"}},
      firstRow,
      false);

  // A cast of a literal folds away before the check, so the scan stays on the
  // GPU.
  testFilter(
      "c1 % 2 = cast('0' as bigint)",
      {},
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<std::string>({"x", "0.5"}),
           makeFlatVector<int64_t>({2, 4})}),
      true);

  // Under legacy_cast the CPU reads a TIMESTAMP literal in UTC rather than the
  // session time zone. The literal is under an OR, so it stays in the remaining
  // filter, which the data source would fold without legacy_cast and miss the
  // row.
  // TODO: Expect the row instead of the error once the data source folds with
  // the session QueryConfig (facebookincubator/velox#19476).
  {
    const auto timestampData = makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<Timestamp>({Timestamp(1'767'314'700, 0)}),
         makeFlatVector<std::string>({"x"})});
    const auto timestampFilePath = TempFilePath::create();
    const auto scanPlan = makeRemainingFilterPlan(
        timestampData,
        "c1 = 'y' or c0 = TIMESTAMP '2026-01-02 00:45:00'",
        timestampFilePath);
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(scanPlan)
            .config(CudfConfig::kCudfEnabled, true)
            .config(core::QueryConfig::kLegacyCast, "true")
            .config(core::QueryConfig::kAdjustTimestampToTimezone, "true")
            .config(core::QueryConfig::kSessionTimezone, "Asia/Kolkata")
            .splits(makeCudfHiveConnectorSplits({timestampFilePath}))
            .copyResults(pool()),
        "Remaining filter with a cast that legacy_cast may change is not supported by the cuDF data source");
  }
}

// The data source folds the remaining filter without legacy_cast, so under
// legacy_cast a scan stays on the GPU only when every cast in its remaining
// filter is on the list legacy_cast leaves as is. Each filter is under an OR
// with another column, so it stays in the remaining filter.
// TODO: Expect every filter on the GPU once the data source folds with the
// session QueryConfig (facebookincubator/velox#19476).
TEST_F(TableScanTest, remainingFilterLegacyCastEligibility) {
  const auto data = makeRowVector(
      {"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
      {
          makeFlatVector<int32_t>({1, 2}),
          makeFlatVector<double>({1.0, 3.0}),
          makeFlatVector<bool>({true, false}),
          makeFlatVector<int32_t>({20'455, 20'456}, DATE()),
          makeFlatVector<int64_t>({150, 250}, DECIMAL(18, 2)),
          makeFlatVector<std::string>({"10000000.0", "x"}),
          makeFlatVector<std::string>({"x", "x"}),
      });
  const auto filePath = TempFilePath::create();
  const auto rowType = asRowType(data->type());

  // Expects a GPU scan to return the rows a CPU scan returns under
  // legacy_cast.
  const auto testParity = [&](const core::PlanNodePtr& scanPlan) {
    SCOPED_TRACE(scanPlan->toString(/*detailed=*/true));
    // Files no earlier scan read; see wasCudfScanUsed().
    const auto cpuFilePath = TempFilePath::create();
    writeToFile(cpuFilePath->getPath(), data);
    const auto gpuFilePath = TempFilePath::create();
    writeToFile(gpuFilePath->getPath(), data);

    RowVectorPtr expected;
    {
      unregisterCudf();
      SCOPE_EXIT {
        registerCudf();
      };
      expected = AssertQueryBuilder(scanPlan)
                     .config(core::QueryConfig::kLegacyCast, "true")
                     .splits(makeCudfHiveConnectorSplits({cpuFilePath}))
                     .copyResults(pool());
    }
    ASSERT_EQ(expected->size(), 1);

    std::shared_ptr<Task> task;
    const auto actual = AssertQueryBuilder(scanPlan)
                            .config(CudfConfig::kCudfEnabled, true)
                            .config(core::QueryConfig::kLegacyCast, "true")
                            .splits(makeCudfHiveConnectorSplits({gpuFilePath}))
                            .copyResults(pool(), task);
    assertEqualResults({expected}, {actual});
    EXPECT_TRUE(wasCudfScanUsed(task, scanPlan->id()));
  };

  // Returns a scan with 'filter' under an OR with another column.
  const auto makePlan = [&](const std::string& filter) {
    return makeRemainingFilterPlan(data, "c6 = 'y' or " + filter, filePath);
  };

  // Casts between BOOLEAN, integer, REAL, DOUBLE, DECIMAL and DATE types.
  testParity(makePlan("cast(c0 as bigint) = 1"));
  testParity(makePlan("cast(c0 as double) = c1"));
  testParity(makePlan("cast(c1 as bigint) = cast(c0 as bigint)"));
  testParity(makePlan("cast(c2 as bigint) = cast(c0 as bigint)"));
  testParity(makePlan("cast(c4 as double) = c1 + 0.5"));
  // Casts from VARCHAR to DECIMAL and DATE.
  testParity(makePlan("c4 = cast('1.50' as decimal(18, 2))"));
  // The parser folds a cast of a VARCHAR literal to DATE, so this filter is
  // built as expressions.
  {
    const auto varcharConstant = [](const std::string& value) {
      return std::make_shared<core::ConstantTypedExpr>(VARCHAR(), value);
    };
    const auto equals = [](core::TypedExprPtr left, core::TypedExprPtr right) {
      return std::make_shared<core::CallTypedExpr>(
          BOOLEAN(),
          std::vector<core::TypedExprPtr>{std::move(left), std::move(right)},
          "eq");
    };
    const auto filter = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        std::vector<core::TypedExprPtr>{
            equals(
                std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c6"),
                varcharConstant("y")),
            equals(
                std::make_shared<core::FieldAccessTypedExpr>(DATE(), "c3"),
                std::make_shared<core::CastTypedExpr>(
                    DATE(),
                    varcharConstant("2026-01-02"),
                    /*isTryCast=*/false)),
        },
        "or");
    testParity(
        PlanBuilder(pool_.get())
            .startTableScan()
            .outputType(rowType)
            .tableHandle(makeTableHandle("parquet_table", rowType, {}, filter))
            .endTableScan()
            .planNode());
  }

  // Under legacy_cast the CPU prints 10000000.0 as '10000000.0' rather than
  // '1.0E7', which the data source would fold to and miss the row.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(
          makeRemainingFilterPlan(
              data, "c6 = 'y' or c5 = cast(10000000.0 as varchar)", filePath))
          .config(CudfConfig::kCudfEnabled, true)
          .config(core::QueryConfig::kLegacyCast, "true")
          .splits(makeCudfHiveConnectorSplits({filePath}))
          .copyResults(pool()),
      "Remaining filter with a cast that legacy_cast may change is not supported by the cuDF data source");
}

// The connector does not see legacy_cast, under which the CPU prints a
// TIMESTAMP with a 'T' separator, so a remaining filter that casts a TIMESTAMP
// to VARCHAR stays on the CPU data source. A constant beside a column becomes a
// subfield filter through the session's evaluator, so the constant cast here is
// under an OR, where the data source would fold it without legacy_cast.
TEST_F(TableScanTest, remainingFilterCastTimestampToVarcharEligibility) {
  const auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<Timestamp>(
           {Timestamp(0, 0), Timestamp(1'767'314'700, 0)}),
       makeFlatVector<std::string>({"1970-01-01 00:00:00.000", "x"})});

  auto testFilter =
      [&](const std::string& filter,
          const std::unordered_map<std::string, std::string>& sessionConfig,
          const RowVectorPtr& expected) {
        SCOPED_TRACE(filter);

        const auto filePath = TempFilePath::create();
        auto scanPlan = makeRemainingFilterPlan(data, filter, filePath);
        std::shared_ptr<Task> task;
        auto actual = AssertQueryBuilder(scanPlan)
                          .config(CudfConfig::kCudfEnabled, true)
                          .configs(sessionConfig)
                          .splits(makeCudfHiveConnectorSplits({filePath}))
                          .copyResults(pool(), task);

        assertEqualResults({expected}, {actual});
        EXPECT_FALSE(wasCudfScanUsed(task, scanPlan->id()));
      };

  const auto secondRow = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<Timestamp>({Timestamp(1'767'314'700, 0)}),
       makeFlatVector<std::string>({"x"})});

  testFilter("cast(c0 as varchar) like '2026-%'", {}, secondRow);

  const std::string constantCastFilter =
      "c1 = cast(TIMESTAMP '1970-01-01 00:00:00' as varchar) "
      "or c0 = TIMESTAMP '2026-01-02 00:45:00'";
  testFilter(constantCastFilter, {}, data);

  // Under legacy_cast the constant reads '1970-01-01T00:00:00.000', so only the
  // second row passes.
  testFilter(
      constantCastFilter,
      {{core::QueryConfig::kLegacyCast, "true"}},
      secondRow);
}

// A real scan is what puts the adapter's decision and the connector's in one
// pipeline, so it is what catches them disagreeing; wasCudfScanUsed() asserts
// they agree. Each case also runs a project after the scan, which must run on
// the GPU exactly when the query config allows it, with a CudfFromVelox after
// a scan the connector reads on the CPU. See 'cudf.enabled' in
// docs/configs.rst for the two inputs.
TEST_F(TableScanTest, cudfEnabledEligibility) {
  const auto rowType = ROW("c0", BIGINT());
  const auto data = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})});
  const auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  // 'queryConfigEnabled' is the query's own value and 'sessionProperty' is
  // what an engine copies into the catalog the scan reads, each std::nullopt
  // when nothing is set.
  const auto testScan = [&](bool processWideEnabled,
                            std::optional<bool> queryConfigEnabled,
                            std::optional<bool> sessionProperty,
                            bool expectCudfScan) {
    SCOPED_TRACE(
        fmt::format(
            "process-wide: {}, query config: {}, session property: {}",
            processWideEnabled,
            optionalToString(queryConfigEnabled),
            optionalToString(sessionProperty)));

    auto& config = CudfConfig::getInstance();
    const bool savedEnabled = config.enabled;
    SCOPE_EXIT {
      config.enabled = savedEnabled;
    };
    config.enabled = processWideEnabled;

    const auto run = [&](const core::PlanNodePtr& plan,
                         const RowVectorPtr& expected) {
      // A file no earlier scan read; see wasCudfDataSourceUsed().
      const auto filePath = TempFilePath::create();
      writeToFile(filePath->getPath(), data);

      AssertQueryBuilder builder(plan);
      if (queryConfigEnabled.has_value()) {
        builder.config(CudfConfig::kCudfEnabled, *queryConfigEnabled);
      }
      if (sessionProperty.has_value()) {
        builder.connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfConfig::kCudfEnabled,
            *sessionProperty ? "true" : "false");
      }

      std::shared_ptr<Task> task;
      const auto actual =
          builder.splits(makeCudfHiveConnectorSplits({filePath}))
              .copyResults(pool(), task);
      assertEqualResults({expected}, {actual});
      return task;
    };

    core::PlanNodeId scanNodeId;
    const auto makeScan = [&]() {
      return PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(rowType)
          .dataColumns(rowType)
          .assignments(assignments)
          .endTableScan()
          .capturePlanNodeId(scanNodeId);
    };

    {
      SCOPED_TRACE("scan only");
      const auto task = run(makeScan().planNode(), data);
      EXPECT_EQ(wasCudfScanUsed(task, scanNodeId), expectCudfScan);
    }

    {
      SCOPED_TRACE("scan followed by a project");
      // What the driver adapter reads: the query's value, or else the
      // process-wide one.
      const bool queryUsesCudf =
          queryConfigEnabled.value_or(processWideEnabled);
      const auto task =
          run(makeScan().project({"c0 + 1 AS c1"}).planNode(),
              makeRowVector({"c1"}, {makeFlatVector<int64_t>({2, 3, 4})}));
      EXPECT_EQ(wasCudfDataSourceUsed(task, scanNodeId), expectCudfScan);
      const auto operatorStats = task->taskStats().operatorStats();
      EXPECT_EQ(operatorStats.count("CudfFilterProject") > 0, queryUsesCudf);
      EXPECT_EQ(
          operatorStats.count("CudfFromVelox") > 0,
          queryUsesCudf && !expectCudfScan);
    }
  };

  // The baseline the other cases vary from: both inputs say the query may use
  // the GPU.
  testScan(
      /*processWideEnabled=*/true,
      /*queryConfigEnabled=*/true,
      /*sessionProperty=*/true,
      /*expectCudfScan=*/true);

  // The catalog turns cuDF off for a query the adapter converts. The scan has
  // to stay on the CPU, and the adapter has to know that.
  testScan(
      /*processWideEnabled=*/true,
      /*queryConfigEnabled=*/true,
      /*sessionProperty=*/false,
      /*expectCudfScan=*/false);

  // "Disable globally, enable per query", the setup CudfConfig::enabled
  // documents. The engine copied nothing into the catalog, so the connector
  // reads the process-wide default and leaves the scan on the CPU.
  testScan(
      /*processWideEnabled=*/false,
      /*queryConfigEnabled=*/true,
      /*sessionProperty=*/std::nullopt,
      /*expectCudfScan=*/false);

  // The same setup with the value copied into the catalog, the only case where
  // the catalog's value turns a scan on: the scan reads on the GPU too.
  testScan(
      /*processWideEnabled=*/false,
      /*queryConfigEnabled=*/true,
      /*sessionProperty=*/true,
      /*expectCudfScan=*/true);

  // The query turned cuDF off and the engine copied that to the catalog. The
  // whole pipeline is CPU, which is the case the connector gating added.
  testScan(
      /*processWideEnabled=*/true,
      /*queryConfigEnabled=*/false,
      /*sessionProperty=*/false,
      /*expectCudfScan=*/false);

  // Disabled globally, with nothing set per query: the connector reads the
  // process-wide default too, so the whole pipeline is CPU.
  testScan(
      /*processWideEnabled=*/false,
      /*queryConfigEnabled=*/std::nullopt,
      /*sessionProperty=*/std::nullopt,
      /*expectCudfScan=*/false);
}

// A query may override a catalog with a connector of its own, and TableScan
// reads through that override. The adapter has to ask the same connector, or
// it compiles a GPU scan that the query's CPU connector does not produce.
TEST_F(TableScanTest, queryScopedConnectorEligibility) {
  const auto rowType = ROW("c0", BIGINT());
  const auto data = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})});

  // A CPU Hive connector under the cuDF catalog's id, for this query only.
  auto queryRegistry = facebook::velox::connector::ConnectorRegistry::create(
      &facebook::velox::connector::ConnectorRegistry::global());
  queryRegistry->insert(
      kCudfHiveConnectorId,
      facebook::velox::connector::hive::HiveConnectorFactory().newConnector(
          kCudfHiveConnectorId,
          std::make_shared<config::ConfigBase>(
              std::unordered_map<std::string, std::string>{}),
          ioExecutor_.get()));
  auto queryCtx =
      core::QueryCtx::Builder()
          .executor(executor_.get())
          .pool(memory::memoryManager()->addRootPool("queryScopedConnector"))
          .queryId("queryScopedConnector")
          .build();
  queryCtx->setRegistry(
      facebook::velox::connector::ConnectorRegistry::kRegistryKey,
      queryRegistry);

  core::PlanNodeId scanNodeId;
  const auto plan = PlanBuilder(pool_.get())
                        .startTableScan()
                        .connectorId(kCudfHiveConnectorId)
                        .outputType(rowType)
                        .dataColumns(rowType)
                        .assignments(
                            facebook::velox::exec::test::HiveConnectorTestBase::
                                allRegularColumns(rowType))
                        .endTableScan()
                        .capturePlanNodeId(scanNodeId)
                        .planNode();

  // A file no earlier scan read; see wasCudfDataSourceUsed().
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  std::shared_ptr<Task> task;
  const auto actual = AssertQueryBuilder(plan)
                          .queryCtx(queryCtx)
                          .splits(makeCudfHiveConnectorSplits({filePath}))
                          .copyResults(pool(), task);
  assertEqualResults({data}, {actual});
  EXPECT_FALSE(wasCudfScanUsed(task, scanNodeId));
}

// A query that turns cuDF off in the query config alone leaves its operators
// on the CPU, while the connector still reads its catalog's process-wide
// default. A scan the connector would read on the GPU fails the query with a
// user error naming the catalog, rather than inside the CPU operator that gets
// the GPU vectors. A scan the connector reads on the CPU anyway still runs.
TEST_F(TableScanTest, queryConfigAloneDisablingCudf) {
  const auto rowType = ROW("c0", BIGINT());
  const auto data =
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3, 4})});
  const auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  const auto makePlan = [&](const std::string& remainingFilter) {
    return PlanBuilder(pool_.get())
        .startTableScan()
        .connectorId(kCudfHiveConnectorId)
        .outputType(rowType)
        .dataColumns(rowType)
        .assignments(assignments)
        .remainingFilter(remainingFilter)
        .endTableScan()
        .project({"c0 + 1 AS result"})
        .planNode();
  };

  // Runs 'plan' with cuDF off in the query config and nothing copied into the
  // catalog, which this fixture leaves enabled process-wide.
  const auto run = [&](const core::PlanNodePtr& plan,
                       std::shared_ptr<Task>& task) {
    // A file no earlier scan read; see wasCudfScanUsed().
    const auto filePath = TempFilePath::create();
    writeToFile(filePath->getPath(), data);
    return AssertQueryBuilder(plan)
        .config(CudfConfig::kCudfEnabled, false)
        .splits(makeCudfHiveConnectorSplits({filePath}))
        .copyResults(pool(), task);
  };

  {
    SCOPED_TRACE("scan the connector reads on the GPU");
    std::shared_ptr<Task> task;
    VELOX_ASSERT_USER_THROW(
        run(makePlan("c0 % 2 = 0"), task),
        "cudf.enabled must be false in the connector session properties of "
        "each catalog a query reads when cuDF is disabled for the query: " +
            std::string(kCudfHiveConnectorId));
  }

  {
    SCOPED_TRACE("scan the connector reads on the CPU");
    // The data source extracts this filter into a subfield filter the cuDF
    // AST cannot express; see remainingFilterEligibility.
    const auto plan = makePlan("c0 not in (1, 3)");
    std::shared_ptr<Task> task;
    const auto actual = run(plan, task);
    assertEqualResults(
        {makeRowVector({"result"}, {makeFlatVector<int64_t>({3, 5})})},
        {actual});
    EXPECT_FALSE(wasCudfScanUsed(task, plan->sources()[0]->id()));
  }
}

TEST_F(TableScanTest, decimalSubfieldFilter) {
  auto rowType = ROW({"c0", "c1"}, {DECIMAL(5, 2), BIGINT()});
  auto vector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({100, -500, -700, -500}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3, 4})});

  std::vector<RowVectorPtr> vectors = {vector};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::BigintRange>(
                  int64_t{-500}, int64_t{-500}, /*nullAllowed*/ false))
          .build();

  auto tableHandle = makeTableHandle(
      "parquet_table", rowType, std::move(subfieldFilters), nullptr);
  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT c0, c1 FROM tmp WHERE c0 = CAST('-5.00' AS DECIMAL(5, 2))");
}

TEST_F(TableScanTest, mixedCaseDecimalFilterUsesSplitPhysicalType) {
  auto fileVector = makeRowVector(
      {"Price", "Value"},
      {makeFlatVector<int64_t>({100, -500, -700}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3})});
  auto filePath = TempFilePath::create();
  writeCompactDecimalParquet(filePath, fileVector);
  createDuckDbTable({fileVector});

  auto rowType = ROW({{"price", DECIMAL(18, 2)}, {"value", BIGINT()}});
  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "price",
                         std::make_unique<common::BigintRange>(
                             -500, -500, /*nullAllowed=*/false))
                     .build();
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(makeTableHandle(
                      "parquet_table", rowType, std::move(filters), nullptr))
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  AssertQueryBuilder(duckDbQueryRunner_)
      .plan(plan)
      .connectorSessionProperty(
          kCudfHiveConnectorId,
          facebook::velox::connector::hive::HiveConfig::
              kFileColumnNamesReadAsLowerCaseSession,
          "true")
      .splits(makeCudfHiveConnectorSplits({filePath}))
      .assertResults(
          "SELECT Price, Value FROM tmp "
          "WHERE Price = CAST('-5.00' AS DECIMAL(5, 2))");
}

TEST_F(TableScanTest, decimalFilterUsesSplitPhysicalType) {
  // Both file schemas fit the table's wider logical precision.
  auto rowType = ROW({{"c0", DECIMAL(18, 2)}, {"c1", BIGINT()}});
  auto decimal32Vector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({100, -500, -700}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3})});
  auto decimal64Vector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({200, -500, -800}, DECIMAL(18, 2)),
       makeFlatVector<int64_t>({4, 5, 6})});

  auto decimal32Path = TempFilePath::create();
  auto decimal64Path = TempFilePath::create();
  writeCompactDecimalParquet(decimal32Path, decimal32Vector);
  writeToFile(decimal64Path->getPath(), {decimal64Vector});
  createDuckDbTable({makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(
           {100, -500, -700, 200, -500, -800}, DECIMAL(18, 2)),
       makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6})})});

  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             int64_t{-500},
                             int64_t{-500},
                             /*nullAllowed*/ false))
                     .build();
  auto tableHandle =
      makeTableHandle("parquet_table", rowType, std::move(filters), nullptr);
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  const auto expected =
      "SELECT c0, c1 FROM tmp "
      "WHERE c0 = CAST('-5.00' AS DECIMAL(5, 2))";
  for (const auto& paths :
       {std::vector{decimal32Path, decimal64Path},
        std::vector{decimal64Path, decimal32Path}}) {
    // A missing file is skipped before its footer is read for the filter.
    auto splits = makeCudfHiveConnectorSplits(paths);
    splits.insert(
        splits.begin() + 1,
        makeCudfHiveConnectorSplit(paths.front()->getPath() + ".missing"));
    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .maxDrivers(1)
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            hive::HiveConfig::kIgnoreMissingFilesSession,
            "true")
        .splits(splits)
        .assertResults(expected);
  }
}

TEST_F(TableScanTest, decimalFilterUsesSplitScale) {
  auto rowType = ROW({{"c0", DECIMAL(12, 4)}, {"c1", BIGINT()}});
  auto fileVector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({30000000, 123}, DECIMAL(9, 2)),
       makeFlatVector<int64_t>({1, 2})});
  auto filePath = TempFilePath::create();
  writeCompactDecimalParquet(filePath, fileVector);
  createDuckDbTable({makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({3000000000, 12300}, DECIMAL(12, 4)),
       makeFlatVector<int64_t>({1, 2})})});

  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             int64_t{3000000000},
                             int64_t{3000000000},
                             /*nullAllowed*/ false))
                     .build();
  auto tableHandle =
      makeTableHandle("parquet_table", rowType, std::move(filters), nullptr);
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT * FROM tmp WHERE c0 = CAST('300000.0000' AS DECIMAL(12, 4))");
}

TEST_F(TableScanTest, decimalFilterRejectsFileScaleAboveTableScale) {
  auto fileVector =
      makeRowVector({makeFlatVector<int64_t>({12399}, DECIMAL(7, 4))});
  auto filePath = TempFilePath::create();
  writeCompactDecimalParquet(filePath, fileVector);

  auto rowType = ROW({{"c0", DECIMAL(5, 2)}});
  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             123, 123, /*nullAllowed=*/false))
                     .build();
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(makeTableHandle(
                      "parquet_table", rowType, std::move(filters), nullptr))
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  VELOX_ASSERT_THROW(
      assertQuery(plan, {filePath}, "SELECT CAST(1.23 AS DECIMAL(5, 2))"),
      "Parquet decimal scale of 'c0' exceeds the table scale");
}

TEST_F(TableScanTest, decimalFilterUsesRawIntegerStorage) {
  auto rowType = ROW({{"c0", DECIMAL(10, 0)}, {"c1", BIGINT()}});
  auto fileVector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int32_t>({123, 456}), makeFlatVector<int64_t>({1, 2})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), {fileVector});
  createDuckDbTable({makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({123, 456}, DECIMAL(10, 0)),
       makeFlatVector<int64_t>({1, 2})})});

  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             123, 123, /*nullAllowed=*/false))
                     .build();
  auto tableHandle =
      makeTableHandle("parquet_table", rowType, std::move(filters), nullptr);
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT * FROM tmp WHERE c0 = CAST(123 AS DECIMAL(10, 0))");
}

TEST_F(TableScanTest, decimalFilterUsesAnnotatedIntegerStorage) {
  auto fileVector =
      makeRowVector({makeFlatVector<int8_t>({-100, 0, 100}, TINYINT())});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), {fileVector});
  createDuckDbTable({fileVector});

  auto rowType = ROW({{"c0", DECIMAL(10, 0)}});
  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             -100, -100, /*nullAllowed=*/false))
                     .build();
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(makeTableHandle(
                      "parquet_table", rowType, std::move(filters), nullptr))
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT CAST(c0 AS DECIMAL(10, 0)) FROM tmp WHERE c0 = -100");
}

TEST_F(TableScanTest, nullableDecimalFilterUsesSplitPhysicalType) {
  // The file retains precision 5; the table schema widens it to precision 12.
  auto rowType = ROW({{"c0", DECIMAL(12, 2)}, {"c1", BIGINT()}});
  auto outputType = ROW("c1", BIGINT());
  auto mixedPath = TempFilePath::create();
  auto allNullPath = TempFilePath::create();
  auto nonNullPath = TempFilePath::create();
  writeCompactDecimalParquet(
      mixedPath,
      makeRowVector(
          {"c0", "c1"},
          {makeNullableFlatVector<int64_t>(
               {std::nullopt, -500, 200}, DECIMAL(5, 2)),
           makeFlatVector<int64_t>({1, 2, 3})}));
  writeCompactDecimalParquet(
      allNullPath,
      makeRowVector(
          {"c0", "c1"},
          {makeNullableFlatVector<int64_t>(
               {std::nullopt, std::nullopt, std::nullopt}, DECIMAL(5, 2)),
           makeFlatVector<int64_t>({4, 5, 6})}));
  writeCompactDecimalParquet(
      nonNullPath,
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<int64_t>({100, -500, 200}, DECIMAL(5, 2)),
           makeFlatVector<int64_t>({7, 8, 9})}));

  for (const bool nullAllowed : {false, true}) {
    auto check = [&](std::unique_ptr<common::Filter> filter,
                     bool matchesNonNull) {
      SCOPED_TRACE(filter->toString());
      common::SubfieldFilters filters;
      filters.emplace(common::Subfield("c0"), std::move(filter));
      auto tableHandle = makeTableHandle(
          "parquet_table", rowType, std::move(filters), nullptr);
      auto plan = PlanBuilder()
                      .startTableScan()
                      .outputType(outputType)
                      .tableHandle(tableHandle)
                      .assignments(
                          facebook::velox::exec::test::HiveConnectorTestBase::
                              allRegularColumns(outputType))
                      .endTableScan()
                      .planNode();
      std::vector<int64_t> expectedIds;
      if (nullAllowed) {
        expectedIds = {1, 4, 5, 6};
      }
      if (matchesNonNull) {
        expectedIds.insert(expectedIds.end(), {2, 8});
      }
      auto expected =
          makeNamedRowVector("c1", makeFlatVector<int64_t>(expectedIds));
      AssertQueryBuilder(plan)
          .maxDrivers(1)
          .splits(makeCudfHiveConnectorSplits(
              {mixedPath, allNullPath, nonNullPath}))
          .assertResults(expected);
    };
    check(std::make_unique<common::BigintRange>(-500, -500, nullAllowed), true);
    // These bounds fit the logical decimal, but no DECIMAL32 value matches.
    check(
        std::make_unique<common::BigintRange>(
            3'000'000'000, 4'000'000'000, nullAllowed),
        false);
    check(common::createBigintValues({-500, 3'000'000'000}, nullAllowed), true);
    check(
        common::createBigintValues({3'000'000'000, 3'000'000'002}, nullAllowed),
        false);
  }
}

TEST_F(TableScanTest, decimalRemainingFilter) {
  auto rowType = ROW({"c0", "c1"}, {DECIMAL(5, 2), BIGINT()});
  auto vector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({100, -500, -700, -500}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3, 4})});

  std::vector<RowVectorPtr> vectors = {vector};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(assignments)
                  .remainingFilter("c0 = CAST('-5.00' AS DECIMAL(5, 2))")
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT c0, c1 FROM tmp WHERE c0 = CAST('-5.00' AS DECIMAL(5, 2))");
}

// The text of a DATE depends on no session setting, so a remaining filter that
// casts one to VARCHAR runs on the data source.
TEST_F(TableScanTest, remainingFilterCastDateToVarchar) {
  const auto day = DATE()->toDays("2026-01-02");
  const auto filePath = TempFilePath::create();
  auto plan = makeRemainingFilterPlan(
      makeNamedRowVector("c0", makeFlatVector<int32_t>({day, 0}, DATE())),
      "cast(c0 as varchar) like '2026-%'",
      filePath);
  AssertQueryBuilder(plan)
      .splits(makeCudfHiveConnectorSplits({filePath}))
      .assertResults(
          makeNamedRowVector("c0", makeFlatVector<int32_t>({day}, DATE())));
}

TEST_F(TableScanTest, unsupportedScanColumnProjectedOut) {
  auto rowType = ROW({"k", "m"}, {BIGINT(), MAP(BIGINT(), BIGINT())});
  auto filePath = writeUnsupportedMapInput();

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(assignments)
                  .endTableScan()
                  .project({"k"})
                  .planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                    .split(makeCudfHiveConnectorSplit(filePath->getPath()))
                    .copyResults(pool(), task);
  auto expected = makeNamedRowVector("k", makeFlatVector<int64_t>({1, 2}));
  facebook::velox::test::assertEqualVectors(expected, result);

  const auto operatorStats = task->taskStats().operatorStats();
  EXPECT_EQ(operatorStats.count("CudfFilterProject"), 0);
  EXPECT_EQ(operatorStats.count("FilterProject"), 1);
}

TEST_F(TableScanTest, unsupportedScanOutputFallsBack) {
  auto rowType = ROW({"k", "m"}, {BIGINT(), MAP(BIGINT(), BIGINT())});
  auto filePath = writeUnsupportedMapInput();

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({1, 2}),
       makeMapVector<int64_t, int64_t>({{{10, 100}}, {{20, 200}}})});
  AssertQueryBuilder(plan)
      .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
      .split(makeCudfHiveConnectorSplit(filePath->getPath()))
      .assertResults(expected);
}

// Velox's parquet writer stores DECIMAL(7, 2) as INT32 when
// enableStoreDecimalAsInteger is true, and cuDF's reader maps INT32 decimals
// to DECIMAL32. Velox short decimals are always DECIMAL64, so the scan output
// must be cast from DECIMAL32 to DECIMAL64.
TEST_F(TableScanTest, lowPrecisionDecimalScan) {
  auto rowType = ROW({"d"}, {DECIMAL(7, 2)});
  auto vector = makeNamedRowVector(
      "d",
      makeNullableFlatVector<int64_t>(
          {12345, std::nullopt, -2500, 300}, DECIMAL(7, 2)));
  assertDecimalScanRoundTrip(vector, rowType);
}

TEST_F(TableScanTest, lowPrecisionDecimalScanNoCast) {
  auto rowType = ROW({"d"}, {DECIMAL(12, 4)});
  auto vector = makeNamedRowVector(
      "d",
      makeNullableFlatVector<int64_t>(
          {123456789, std::nullopt, -999999}, DECIMAL(12, 4)));
  assertDecimalScanRoundTrip(vector, rowType);
}

TEST_F(TableScanTest, nestedDecimalScan) {
  auto rowType = ROW({"s"}, {ROW({"x", "d"}, {INTEGER(), DECIMAL(7, 2)})});
  auto vector = makeNamedRowVector(
      "s",
      makeRowVector(
          {"x", "d"},
          {makeNullableFlatVector<int32_t>({1, 2, std::nullopt}),
           makeNullableFlatVector<int64_t>(
               {100, std::nullopt, -200}, DECIMAL(7, 2))}));
  assertDecimalScanRoundTrip(vector, rowType);
}

TEST_F(TableScanTest, arrayDecimalScan) {
  auto rowType = ROW({"a"}, {ARRAY(DECIMAL(7, 2))});
  auto elements = makeNullableFlatVector<int64_t>(
      {100, 200, std::nullopt, 300}, DECIMAL(7, 2));
  auto vector = makeNamedRowVector("a", makeArrayVector({0, 2}, elements));
  assertDecimalScanRoundTrip(vector, rowType);
}

// Exercises the recursive cast through struct -> struct -> list nesting so a
// decimal buried several levels deep is normalized. Schema:
// struct<int, decimal, struct<int, list<decimal>>>.
TEST_F(TableScanTest, multiLevelNestedDecimalScan) {
  auto rowType =
      ROW({"s"},
          {ROW(
              {"x", "d", "nested"},
              {INTEGER(),
               DECIMAL(7, 2),
               ROW({"y", "a"}, {INTEGER(), ARRAY(DECIMAL(7, 2))})})});
  auto listElements = makeNullableFlatVector<int64_t>(
      {100, 200, std::nullopt, 300, 400}, DECIMAL(7, 2));
  auto vector = makeNamedRowVector(
      "s",
      makeRowVector(
          {"x", "d", "nested"},
          {makeNullableFlatVector<int32_t>({1, 2, std::nullopt}),
           makeNullableFlatVector<int64_t>(
               {100, std::nullopt, -200}, DECIMAL(7, 2)),
           makeRowVector(
               {"y", "a"},
               {makeNullableFlatVector<int32_t>({10, std::nullopt, 30}),
                makeArrayVector({0, 2, 4}, listElements)})}));
  assertDecimalScanRoundTrip(vector, rowType);
}

TEST_F(TableScanTest, timestampScanFollowsReaderPrecision) {
  const auto stream = cudf::get_default_stream();
  auto writeParquetWithUnit = [&](const std::string& path,
                                  const RowVectorPtr& vec,
                                  cudf::type_id fileUnit,
                                  bool int96) {
    auto& config = CudfConfig::getInstance();
    const auto saved = config.timestampUnit;
    SCOPE_EXIT {
      config.timestampUnit = saved;
    };
    config.timestampUnit = fileUnit;
    auto table = with_arrow::toCudfTable(
        vec, pool(), stream, cudf::get_current_device_resource_ref());
    cudf::io::table_input_metadata metadata(table->view());
    metadata.column_metadata[0].set_name("ts");
    if (int96) {
      metadata.column_metadata[0].set_int96_timestamps(true);
    }
    metadata.column_metadata[1].set_name("id");
    cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(
            cudf::io::sink_info{path}, table->view())
            .metadata(metadata)
            .build(),
        stream);
  };

  const auto rowType = ROW({"ts", "id"}, {TIMESTAMP(), BIGINT()});
  const auto usData = makeRowVector(
      {"ts", "id"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 123'456'000),
            Timestamp(1'700'000'001, 500'000),
            Timestamp(-1, 999'500'000)}),
       makeFlatVector<int64_t>({1, 2, 3})});
  const auto nsData = makeRowVector(
      {"ts", "id"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 123'456'789),
            Timestamp(1'700'000'001, 500'123),
            Timestamp(-1, 999'500'500)}),
       makeFlatVector<int64_t>({1, 2, 3})});

  auto usFile = TempFilePath::create();
  auto nsFile = TempFilePath::create();
  auto int96File = TempFilePath::create();
  writeParquetWithUnit(
      usFile->getPath(), usData, cudf::type_id::TIMESTAMP_MICROSECONDS, false);
  writeParquetWithUnit(
      nsFile->getPath(), nsData, cudf::type_id::TIMESTAMP_NANOSECONDS, false);
  writeParquetWithUnit(
      int96File->getPath(),
      usData,
      cudf::type_id::TIMESTAMP_MICROSECONDS,
      true);

  for (const auto& [label, path] :
       {std::pair{"us", usFile->getPath()},
        std::pair{"ns", nsFile->getPath()},
        std::pair{"int96", int96File->getPath()}}) {
    for (const std::optional<std::string>& precision :
         {std::optional<std::string>{std::nullopt},
          std::optional<std::string>{"6"}}) {
      for (const bool withFilter : {false, true}) {
        SCOPED_TRACE(fmt::format(
            "file={} precision={} filter={}",
            label,
            precision.value_or("default"),
            withFilter));
        PlanBuilder pb(pool_.get());
        auto& scan =
            pb.startTableScan()
                .connectorId(kCudfHiveConnectorId)
                .outputType(rowType)
                .dataColumns(rowType)
                .assignments(
                    facebook::velox::exec::test::HiveConnectorTestBase::
                        allRegularColumns(rowType));
        if (withFilter) {
          scan.subfieldFilter("ts >= timestamp '2023-11-14 22:13:20'");
        }
        const auto plan = scan.endTableScan().planNode();

        auto run = [&](std::shared_ptr<Task>& task) {
          AssertQueryBuilder builder(plan);
          if (precision.has_value()) {
            builder.connectorSessionProperty(
                kCudfHiveConnectorId,
                hive::HiveConfig::kReadTimestampUnitSession,
                *precision);
          }
          return builder.split(makeCudfHiveSplit(path))
              .copyResults(pool_.get(), task);
        };

        std::shared_ptr<Task> gpuTask;
        const auto gpuResult = run(gpuTask);
        EXPECT_TRUE(toPlanStats(gpuTask->taskStats())
                        .at(plan->id())
                        .operatorStats.contains("CudfToVelox"));

        unregisterCudf();
        SCOPE_EXIT {
          registerCudf();
        };
        std::shared_ptr<Task> cpuTask;
        const auto cpuResult = run(cpuTask);
        assertEqualResults({cpuResult}, {gpuResult});
      }
    }
  }
}

TEST_F(TableScanTest, timestampNanosecondReaderPrecisionFallsBack) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  const auto rowType = ROW({"ts", "id"}, {TIMESTAMP(), BIGINT()});
  auto data = makeRowVector(
      {"ts", "id"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 123'456'789),
            Timestamp(1'700'000'001, 987'654'321)}),
       makeFlatVector<int64_t>({1, 2})});

  auto file = TempFilePath::create();
  {
    config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
    const auto stream = cudf::get_default_stream();
    auto table = with_arrow::toCudfTable(
        data, pool(), stream, cudf::get_current_device_resource_ref());
    cudf::io::table_input_metadata metadata(table->view());
    metadata.column_metadata[0].set_name("ts");
    metadata.column_metadata[1].set_name("id");
    cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(
            cudf::io::sink_info{file->getPath()}, table->view())
            .metadata(metadata)
            .build(),
        stream);
  }
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;

  auto plan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(rowType)
          .dataColumns(rowType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .endTableScan()
          .project({"ts", "id + 1 AS id1"})
          .planNode();

  auto run = [&](std::shared_ptr<Task>& task) {
    return AssertQueryBuilder(plan)
        .config(CudfConfig::kCudfAllowCpuFallback, "true")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            hive::HiveConfig::kReadTimestampUnitSession,
            "9")
        .split(makeCudfHiveSplit(file->getPath()))
        .copyResults(pool_.get(), task);
  };

  std::shared_ptr<Task> gpuTask;
  const auto gpuResult = run(gpuTask);
  for (const auto& pipelineStats : gpuTask->taskStats().pipelineStats) {
    for (const auto& opStats : pipelineStats.operatorStats) {
      EXPECT_FALSE(opStats.operatorType.starts_with("Cudf"))
          << "Unexpected cuDF operator: " << opStats.operatorType;
    }
  }

  unregisterCudf();
  SCOPE_EXIT {
    registerCudf();
  };
  std::shared_ptr<Task> cpuTask;
  const auto cpuResult = run(cpuTask);
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(TableScanTest, timestampFilterSubMicrosecondBoundReadsOnCpu) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  const auto rowType = ROW({"ts", "id"}, {TIMESTAMP(), BIGINT()});
  auto data = makeRowVector(
      {"ts", "id"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0),
            Timestamp(1'700'000'000, 500),
            Timestamp(1'700'000'000, 1'000)}),
       makeFlatVector<int64_t>({1, 2, 3})});

  auto file = TempFilePath::create();
  {
    config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
    const auto stream = cudf::get_default_stream();
    auto table = with_arrow::toCudfTable(
        data, pool(), stream, cudf::get_current_device_resource_ref());
    cudf::io::table_input_metadata metadata(table->view());
    metadata.column_metadata[0].set_name("ts").set_int96_timestamps(true);
    metadata.column_metadata[1].set_name("id");
    cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(
            cudf::io::sink_info{file->getPath()}, table->view())
            .metadata(metadata)
            .build(),
        stream);
  }
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;

  auto filters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "ts",
              common::Filter::greaterThanOrEqual(Timestamp(1'700'000'000, 500)))
          .build();
  auto subfieldPlan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .outputType(rowType)
          .tableHandle(
              makeTableHandle("parquet_table", rowType, std::move(filters)))
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .endTableScan()
          .planNode();

  // Equivalent remaining-filter-only scan (empty subfieldFilters; the 500ns
  // TimestampRange is extracted from the remaining filter at scan time).
  auto remainingFilterExpr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(TIMESTAMP(), "ts"),
          std::make_shared<core::ConstantTypedExpr>(
              TIMESTAMP(), variant(Timestamp(1'700'000'000, 500)))},
      "gte");
  auto remainingFilterPlan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .outputType(rowType)
          .tableHandle(makeTableHandle(
              "parquet_table", rowType, {}, remainingFilterExpr))
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .endTableScan()
          .planNode();

  // Non-extractable comparison with an unrepresentable 500ns constant.
  auto coalesceExpr = std::make_shared<core::CallTypedExpr>(
      TIMESTAMP(),
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(TIMESTAMP(), "ts"),
          std::make_shared<core::FieldAccessTypedExpr>(TIMESTAMP(), "ts")},
      "coalesce");
  auto nonExtractableRemainingExpr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          coalesceExpr,
          std::make_shared<core::ConstantTypedExpr>(
              TIMESTAMP(), variant(Timestamp(1'700'000'000, 500)))},
      "gte");
  auto nonExtractablePlan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .outputType(rowType)
          .tableHandle(makeTableHandle(
              "parquet_table", rowType, {}, nonExtractableRemainingExpr))
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .endTableScan()
          .planNode();

  for (const auto& [label, plan] :
       {std::pair{"subfield", subfieldPlan},
        std::pair{"remainingFilter", remainingFilterPlan},
        std::pair{"nonExtractable", nonExtractablePlan}}) {
    SCOPED_TRACE(label);
    auto run = [&](std::shared_ptr<Task>& task) {
      return AssertQueryBuilder(plan)
          .config(CudfConfig::kCudfAllowCpuFallback, "true")
          .split(makeCudfHiveSplit(file->getPath()))
          .copyResults(pool_.get(), task);
    };

    std::shared_ptr<Task> gpuTask;
    const auto gpuResult = run(gpuTask);
    EXPECT_FALSE(toPlanStats(gpuTask->taskStats())
                     .at(plan->id())
                     .operatorStats.contains("CudfToVelox"));

    // Disabling CPU fallback must reject the scan-only plan.
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan)
            .config(CudfConfig::kCudfAllowCpuFallback, "false")
            .split(makeCudfHiveSplit(file->getPath()))
            .copyResults(pool_.get()),
        "Replacement with cuDF operator failed");

    unregisterCudf();
    SCOPE_EXIT {
      registerCudf();
    };
    std::shared_ptr<Task> cpuTask;
    const auto cpuResult = run(cpuTask);
    assertEqualResults({cpuResult}, {gpuResult});
  }

  // Combined sampling (rand() < 0.5) + extracted 500ns bound must still be
  // rejected when cudf.allow_cpu_fallback=false, even though sampling would
  // otherwise be the first rejection diagnostic.
  auto randLessThanHalf = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::CallTypedExpr>(
              DOUBLE(), std::vector<core::TypedExprPtr>{}, "rand"),
          std::make_shared<core::ConstantTypedExpr>(DOUBLE(), variant(0.5))},
      "lt");
  auto samplingAndBoundExpr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{randLessThanHalf, remainingFilterExpr},
      "and");
  auto samplingAndBoundPlan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .outputType(rowType)
          .tableHandle(makeTableHandle(
              "parquet_table", rowType, {}, samplingAndBoundExpr))
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .endTableScan()
          .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(samplingAndBoundPlan)
          .config(CudfConfig::kCudfAllowCpuFallback, "false")
          .split(makeCudfHiveSplit(file->getPath()))
          .copyResults(pool_.get()),
      "Replacement with cuDF operator failed");

  // Unrelated CPU-scan control (sampling alone, no unrepresentable TIMESTAMP):
  // the scan-only no-fallback policy for timestamps must not broaden to
  // unrelated CPU scans.
  auto samplingOnlyPlan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .outputType(rowType)
          .tableHandle(
              makeTableHandle("parquet_table", rowType, {}, randLessThanHalf))
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .endTableScan()
          .planNode();
  std::shared_ptr<Task> samplingTask;
  ASSERT_NO_THROW(
      AssertQueryBuilder(samplingOnlyPlan)
          .config(CudfConfig::kCudfAllowCpuFallback, "false")
          .split(makeCudfHiveSplit(file->getPath()))
          .copyResults(pool_.get(), samplingTask));
  EXPECT_FALSE(toPlanStats(samplingTask->taskStats())
                   .at(samplingOnlyPlan->id())
                   .operatorStats.contains("CudfToVelox"));
}

TEST_F(TableScanTest, timestampUnusedSchemaColumnPrecisionRunsOnGpu) {
  const auto fullType = ROW({"id", "ts"}, {BIGINT(), TIMESTAMP()});
  const auto outputType = ROW({"id"}, {BIGINT()});
  auto data = makeRowVector(
      {"id", "ts"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0),
            Timestamp(1'700'000'001, 0),
            Timestamp(1'700'000'002, 0)})});
  auto file = TempFilePath::create();
  writeToFile(file->getPath(), data);

  // Unfiltered ID-only plain Hive scan does not read or evaluate 'ts', so
  // reader.timestamp_unit=9 must NOT force fallback even with fallback off.
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(outputType)
                  .dataColumns(fullType)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(fullType))
                  .endTableScan()
                  .planNode();

  auto run = [&](std::shared_ptr<Task>& task) {
    return AssertQueryBuilder(plan)
        .config(CudfConfig::kCudfAllowCpuFallback, "false")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            hive::HiveConfig::kReadTimestampUnitSession,
            "9")
        .split(makeCudfHiveSplit(file->getPath()))
        .copyResults(pool_.get(), task);
  };

  std::shared_ptr<Task> gpuTask;
  const auto gpuResult = run(gpuTask);
  EXPECT_TRUE(wasCudfDataSourceUsed(gpuTask, plan->id()));

  unregisterCudf();
  SCOPE_EXIT {
    registerCudf();
  };
  std::shared_ptr<Task> cpuTask;
  const auto cpuResult = run(cpuTask);
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(TableScanTest, timestampUnprojectedRemainingFilterPrecisionFallsBack) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  const auto fullType =
      ROW({"id", "ts1", "ts2"}, {BIGINT(), TIMESTAMP(), TIMESTAMP()});
  const auto outputType = ROW({"id"}, {BIGINT()});
  auto data = makeRowVector(
      {"id", "ts1", "ts2"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0), Timestamp(1'700'000'001, 500)}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 1), Timestamp(1'700'000'001, 500)})});

  auto file = TempFilePath::create();
  {
    config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
    const auto stream = cudf::get_default_stream();
    auto table = with_arrow::toCudfTable(
        data, pool(), stream, cudf::get_current_device_resource_ref());
    cudf::io::table_input_metadata metadata(table->view());
    metadata.column_metadata[0].set_name("id");
    metadata.column_metadata[1].set_name("ts1");
    metadata.column_metadata[2].set_name("ts2");
    cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(
            cudf::io::sink_info{file->getPath()}, table->view())
            .metadata(metadata)
            .build(),
        stream);
  }
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;

  auto plan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(outputType)
          .dataColumns(fullType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(fullType))
          .remainingFilter("ts1 = ts2")
          .endTableScan()
          .planNode();

  auto run = [&](std::shared_ptr<Task>& task) {
    return AssertQueryBuilder(plan)
        .config(CudfConfig::kCudfAllowCpuFallback, "true")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            hive::HiveConfig::kReadTimestampUnitSession,
            "9")
        .split(makeCudfHiveSplit(file->getPath()))
        .copyResults(pool_.get(), task);
  };

  std::shared_ptr<Task> gpuTask;
  const auto gpuResult = run(gpuTask);
  EXPECT_FALSE(wasCudfDataSourceUsed(gpuTask, plan->id()));

  unregisterCudf();
  SCOPE_EXIT {
    registerCudf();
  };
  std::shared_ptr<Task> cpuTask;
  const auto cpuResult = run(cpuTask);
  assertEqualResults({cpuResult}, {gpuResult});
  // Only id=2 matches (id=1 differs by 1ns).
  EXPECT_EQ(gpuResult->size(), 1);
}

TEST_F(TableScanTest, timestampMillisStatsOutsideUnitRangeFails) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  // Year 300000 fits in INT64 ms (~9.4e15 ms) but overflows INT64 us.
  const Timestamp year300000(9'404'000'000'000LL, 0);
  auto input = makeRowVector({"ts"}, {makeFlatVector<Timestamp>({year300000})});
  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  const auto stream = cudf::get_default_stream();
  auto table = with_arrow::toCudfTable(
      input, pool(), stream, cudf::get_current_device_resource_ref());
  cudf::io::table_input_metadata metadata(table->view());
  metadata.column_metadata[0].set_name("ts");
  auto file = TempFilePath::create();
  cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(
          cudf::io::sink_info{file->getPath()}, table->view())
          .metadata(metadata)
          .build(),
      stream);

  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(input->rowType())
                  .dataColumns(input->rowType())
                  .endTableScan()
                  .planNode();
  VELOX_ASSERT_USER_THROW(
      AssertQueryBuilder(plan)
          .split(makeCudfHiveSplit(file->getPath()))
          .copyResults(pool_.get()),
      "cudf.timestamp_unit=us");
}

TEST_F(TableScanTest, timestampMillisStatsInRangeReads) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  // 0001-01-01 00:00:00 through 9999-12-31 23:59:59.999.
  auto input = makeRowVector(
      {"ts"},
      {makeFlatVector<Timestamp>(
          {Timestamp(-62'135'596'800LL, 0),
           Timestamp(0, 0),
           Timestamp(253'402'300'799LL, 999'000'000)})});
  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  const auto stream = cudf::get_default_stream();
  auto table = with_arrow::toCudfTable(
      input, pool(), stream, cudf::get_current_device_resource_ref());
  cudf::io::table_input_metadata metadata(table->view());
  metadata.column_metadata[0].set_name("ts");
  auto file = TempFilePath::create();
  cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(
          cudf::io::sink_info{file->getPath()}, table->view())
          .metadata(metadata)
          .build(),
      stream);

  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(input->rowType())
                  .dataColumns(input->rowType())
                  .endTableScan()
                  .planNode();
  auto run = [&]() {
    return AssertQueryBuilder(plan)
        .split(makeCudfHiveSplit(file->getPath()))
        .copyResults(pool_.get());
  };
  auto gpuResult = run();
  unregisterCudf();
  SCOPE_EXIT {
    registerCudf();
  };
  auto cpuResult = run();
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(TableScanTest, timestampMillisMissingStatsProceeds) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  const Timestamp year300000(9'404'000'000'000LL, 0);
  auto input = makeRowVector({"ts"}, {makeFlatVector<Timestamp>({year300000})});
  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  const auto stream = cudf::get_default_stream();
  auto table = with_arrow::toCudfTable(
      input, pool(), stream, cudf::get_current_device_resource_ref());
  cudf::io::table_input_metadata metadata(table->view());
  metadata.column_metadata[0].set_name("ts");
  auto file = TempFilePath::create();
  cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(
          cudf::io::sink_info{file->getPath()}, table->view())
          .metadata(metadata)
          .stats_level(cudf::io::statistics_freq::STATISTICS_NONE)
          .build(),
      stream);

  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(input->rowType())
                  .dataColumns(input->rowType())
                  .endTableScan()
                  .planNode();
  // Without statistics, the interim guard does not reject the split.
  auto result = AssertQueryBuilder(plan)
                    .split(makeCudfHiveSplit(file->getPath()))
                    .copyResults(pool_.get());
  EXPECT_EQ(result->size(), 1);
}

TEST_F(TableScanTest, timestampMicrosNanosFilesNotStatsChecked) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  const auto stream = cudf::get_default_stream();
  for (const auto fileUnit :
       {cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    auto input = makeRowVector(
        {"ts"},
        {makeFlatVector<Timestamp>(
            {Timestamp(1'700'000'000, 123'000'000),
             Timestamp(1'700'000'001, 456'000'000)})});
    config.timestampUnit = fileUnit;
    auto table = with_arrow::toCudfTable(
        input, pool(), stream, cudf::get_current_device_resource_ref());
    cudf::io::table_input_metadata metadata(table->view());
    metadata.column_metadata[0].set_name("ts");
    auto file = TempFilePath::create();
    cudf::io::write_parquet(
        cudf::io::parquet_writer_options::builder(
            cudf::io::sink_info{file->getPath()}, table->view())
            .metadata(metadata)
            .build(),
        stream);

    config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .connectorId(kCudfHiveConnectorId)
                    .outputType(input->rowType())
                    .dataColumns(input->rowType())
                    .endTableScan()
                    .planNode();
    auto run = [&]() {
      return AssertQueryBuilder(plan)
          .split(makeCudfHiveSplit(file->getPath()))
          .copyResults(pool_.get());
    };
    auto gpuResult = run();
    unregisterCudf();
    SCOPE_EXIT {
      registerCudf();
    };
    auto cpuResult = run();
    assertEqualResults({cpuResult}, {gpuResult});
  }
}

TEST_F(TableScanTest, timestampMicrosStatsOutsideNanosecondRangeFails) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  const Timestamp year2500(16'725'225'600LL, 0);
  auto input = makeRowVector({"ts"}, {makeFlatVector<Timestamp>({year2500})});
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  const auto stream = cudf::get_default_stream();
  auto table = with_arrow::toCudfTable(
      input, pool(), stream, cudf::get_current_device_resource_ref());
  cudf::io::table_input_metadata metadata(table->view());
  metadata.column_metadata[0].set_name("ts");
  auto file = TempFilePath::create();
  cudf::io::write_parquet(
      cudf::io::parquet_writer_options::builder(
          cudf::io::sink_info{file->getPath()}, table->view())
          .metadata(metadata)
          .build(),
      stream);

  config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(input->rowType())
                  .dataColumns(input->rowType())
                  .endTableScan()
                  .planNode();
  VELOX_ASSERT_USER_THROW(
      AssertQueryBuilder(plan)
          .split(makeCudfHiveSplit(file->getPath()))
          .copyResults(pool_.get()),
      "cudf.timestamp_unit=ns");
}

TEST_F(TableScanTest, timestampScanJoinsConvertedCpuData) {
  const auto scanType = ROW({"ts", "id"}, {TIMESTAMP(), BIGINT()});
  auto scanData = makeRowVector(
      {"ts", "id"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0),
            Timestamp(1'700'000'010, 0),
            Timestamp(1'700'000'020, 0)}),
       makeFlatVector<int64_t>({1, 2, 3})});
  auto file = TempFilePath::create();
  writeToFile(file->getPath(), scanData);

  auto rightData = makeRowVector(
      {"r_ts", "r_val"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'010, 0), Timestamp(1'700'000'020, 0)}),
       makeFlatVector<int64_t>({100, 200})});

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId scanId;
  core::PlanNodeId joinId;
  auto plan =
      PlanBuilder(planNodeIdGenerator, pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(scanType)
          .dataColumns(scanType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(scanType))
          .subfieldFilter("ts >= timestamp '2023-11-14 22:13:30'")
          .endTableScan()
          .capturePlanNodeId(scanId)
          .hashJoin(
              {"ts"},
              {"r_ts"},
              PlanBuilder(planNodeIdGenerator, pool_.get())
                  .values({rightData})
                  .planNode(),
              "",
              {"id", "ts", "r_val"})
          .capturePlanNodeId(joinId)
          .planNode();

  auto run = [&](std::shared_ptr<Task>& task) {
    return AssertQueryBuilder(plan)
        .split(scanId, makeCudfHiveSplit(file->getPath()))
        .copyResults(pool_.get(), task);
  };

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = run(gpuTask);
  EXPECT_TRUE(wasCudfDataSourceUsed(gpuTask, scanId));
  const auto gpuStats = toPlanStats(gpuTask->taskStats());
  EXPECT_TRUE(gpuStats.at(joinId).operatorStats.contains("CudfHashJoinProbe"));

  unregisterCudf();
  SCOPE_EXIT {
    registerCudf();
  };
  std::shared_ptr<Task> cpuTask;
  auto cpuResult = run(cpuTask);
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(TableScanTest, timestampFunctionAndAggregateOutputs) {
  const auto scanType = ROW({"grp", "ts"}, {BIGINT(), TIMESTAMP()});
  auto scanData = makeRowVector(
      {"grp", "ts"},
      {makeFlatVector<int64_t>({1, 1, 2}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0),
            Timestamp(1'700'002'800, 0),
            Timestamp(1'700'003'600, 0)})});
  // Use two distinct unread files so cache hits do not suppress
  // kDwioStorageReadBytes on either scan branch.
  auto leftFile = TempFilePath::create();
  auto rightFile = TempFilePath::create();
  writeToFile(leftFile->getPath(), scanData);
  writeToFile(rightFile->getPath(), scanData);

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId scanLeftId;
  core::PlanNodeId scanRightId;
  core::PlanNodeId projectId;
  core::PlanNodeId aggId;
  core::PlanNodeId compareId;
  auto aggBranch =
      PlanBuilder(planNodeIdGenerator, pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(scanType)
          .dataColumns(scanType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(scanType))
          .endTableScan()
          .capturePlanNodeId(scanRightId)
          .singleAggregation({"grp"}, {"max(ts) AS max_ts"})
          .capturePlanNodeId(aggId)
          .project({"grp AS r_grp", "max_ts"})
          .planNode();

  auto plan =
      PlanBuilder(planNodeIdGenerator, pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(scanType)
          .dataColumns(scanType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(scanType))
          .endTableScan()
          .capturePlanNodeId(scanLeftId)
          .project({"grp", "ts", "ts = date_trunc('hour', ts) AS on_hour"})
          .capturePlanNodeId(projectId)
          .hashJoin(
              {"grp"},
              {"r_grp"},
              aggBranch,
              "",
              {"grp", "ts", "on_hour", "max_ts"})
          .project({"grp", "on_hour", "ts = max_ts AS is_max"})
          .capturePlanNodeId(compareId)
          .planNode();

  auto run = [&](std::shared_ptr<Task>& task) {
    return AssertQueryBuilder(plan)
        .split(scanLeftId, makeCudfHiveSplit(leftFile->getPath()))
        .split(scanRightId, makeCudfHiveSplit(rightFile->getPath()))
        .copyResults(pool_.get(), task);
  };

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = run(gpuTask);
  EXPECT_TRUE(wasCudfDataSourceUsed(gpuTask, scanLeftId));
  const auto gpuStats = toPlanStats(gpuTask->taskStats());
  EXPECT_TRUE(
      gpuStats.at(projectId).operatorStats.contains("CudfFilterProject"));
  EXPECT_TRUE(
      gpuStats.at(compareId).operatorStats.contains("CudfFilterProject"));
  bool hasCudfAgg = false;
  for (const auto& [opType, _] : gpuStats.at(aggId).operatorStats) {
    if (opType.starts_with("CudfAggregation") ||
        opType.starts_with("CudfGroupby") ||
        opType.starts_with("CudfReduce")) {
      hasCudfAgg = true;
    }
  }
  EXPECT_TRUE(hasCudfAgg);

  unregisterCudf();
  SCOPE_EXIT {
    registerCudf();
  };
  std::shared_ptr<Task> cpuTask;
  auto cpuResult = run(cpuTask);
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(TableScanTest, timestampSentinelsAndFarDates) {
  // 0001-01-01 00:00:00, 1500-06-01 00:00:00, 2500-06-01 00:00:00,
  // 9999-12-31 23:59:59.999999.
  const std::vector<Timestamp> sentinels{
      Timestamp(-62'135'596'800LL, 0),
      Timestamp(-14'818'752'000LL, 0),
      Timestamp(16'738'358'400LL, 0),
      Timestamp(253'402'300'799LL, 999'999'000)};

  const auto scanType = ROW({"id", "ts"}, {BIGINT(), TIMESTAMP()});
  auto scanData = makeRowVector(
      {"id", "ts"},
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeFlatVector<Timestamp>(sentinels)});
  auto file = TempFilePath::create();
  writeToFile(file->getPath(), scanData);

  auto rightData = makeRowVector(
      {"r_id", "r_ts"},
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeFlatVector<Timestamp>(sentinels)});

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId scanId;
  core::PlanNodeId projectId;
  auto plan =
      PlanBuilder(planNodeIdGenerator, pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(scanType)
          .dataColumns(scanType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(scanType))
          .endTableScan()
          .capturePlanNodeId(scanId)
          .hashJoin(
              {"id"},
              {"r_id"},
              PlanBuilder(planNodeIdGenerator, pool_.get())
                  .values({rightData})
                  .planNode(),
              "",
              {"id", "ts", "r_ts"})
          .project({"id", "ts", "r_ts", "ts = r_ts AS eq"})
          .capturePlanNodeId(projectId)
          .planNode();

  auto run = [&](std::shared_ptr<Task>& task) {
    return AssertQueryBuilder(plan)
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            hive::HiveConfig::kReadTimestampUnitSession,
            "6")
        .split(scanId, makeCudfHiveSplit(file->getPath()))
        .copyResults(pool_.get(), task);
  };

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = run(gpuTask);
  const auto gpuStats = toPlanStats(gpuTask->taskStats());
  EXPECT_TRUE(
      gpuStats.at(projectId).operatorStats.contains("CudfFilterProject"));

  unregisterCudf();
  SCOPE_EXIT {
    registerCudf();
  };
  std::shared_ptr<Task> cpuTask;
  auto cpuResult = run(cpuTask);
  assertEqualResults({cpuResult}, {gpuResult});
}

TEST_F(TableScanTest, timestampScanJoinsCpuCastVarchar) {
  const auto scanType = ROW({"id", "ts"}, {BIGINT(), TIMESTAMP()});
  // 2024-01-01 12:00:00.123456 stored at microseconds in Parquet.
  auto scanData = makeRowVector(
      {"id", "ts"},
      {makeFlatVector<int64_t>({1}),
       makeFlatVector<Timestamp>({Timestamp(1'704'110'400LL, 123'456'000)})});
  auto file = TempFilePath::create();
  writeToFile(file->getPath(), scanData);

  // Values node holds only VARCHAR (no TIMESTAMP, so P2 does not trigger).
  // CAST(s AS timestamp) runs on CPU and converts to cuDF at us.
  auto rightData = makeRowVector(
      {"s"},
      {makeFlatVector<std::string>(
          {"2024-01-01 12:00:00.123456", "2024-01-01 12:00:00.123"})});

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId scanId;
  core::PlanNodeId joinId;
  core::PlanNodeId projectId;
  auto plan =
      PlanBuilder(planNodeIdGenerator, pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(scanType)
          .dataColumns(scanType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(scanType))
          .endTableScan()
          .capturePlanNodeId(scanId)
          .hashJoin(
              {"ts"},
              {"cast_ts"},
              PlanBuilder(planNodeIdGenerator, pool_.get())
                  .values({rightData})
                  .project({"s", "CAST(s AS timestamp) AS cast_ts"})
                  .planNode(),
              "",
              {"id", "ts", "s", "cast_ts"})
          .capturePlanNodeId(joinId)
          .project({"id", "ts", "s", "ts = cast_ts AS eq"})
          .capturePlanNodeId(projectId)
          .planNode();

  auto run = [&](std::shared_ptr<Task>& task) {
    return AssertQueryBuilder(plan)
        .config(CudfConfig::kCudfAllowCpuFallback, "true")
        .split(scanId, makeCudfHiveSplit(file->getPath()))
        .copyResults(pool_.get(), task);
  };

  std::shared_ptr<Task> gpuTask;
  auto gpuResult = run(gpuTask);
  EXPECT_TRUE(wasCudfDataSourceUsed(gpuTask, scanId));
  const auto gpuStats = toPlanStats(gpuTask->taskStats());
  EXPECT_TRUE(gpuStats.at(joinId).operatorStats.contains("CudfHashJoinProbe"));
  EXPECT_TRUE(
      gpuStats.at(projectId).operatorStats.contains("CudfFilterProject"));

  unregisterCudf();
  SCOPE_EXIT {
    registerCudf();
  };
  std::shared_ptr<Task> cpuTask;
  auto cpuResult = run(cpuTask);
  assertEqualResults({cpuResult}, {gpuResult});
  // Only the millisecond string matches the scan value floored to ms.
  EXPECT_EQ(gpuResult->size(), 1);
}
