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

/// Basic end-to-end read tests for the cudf Iceberg connector.

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSource.h"
#include "velox/experimental/cudf/connectors/hive/iceberg/CudfIcebergDataSource.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/tests/iceberg/CudfDeletionVectorTestUtils.h"
#include "velox/experimental/cudf/tests/iceberg/CudfIcebergTestBase.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/encode/Base64.h"
#include "velox/common/file/FileSystems.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/connectors/hive/iceberg/IcebergColumnHandle.h"
#include "velox/connectors/hive/iceberg/IcebergDataSource.h"
#include "velox/connectors/hive/iceberg/IcebergDeleteFile.h"
#include "velox/connectors/hive/iceberg/IcebergMetadataColumns.h"
#include "velox/connectors/hive/iceberg/IcebergSplit.h"
#include "velox/connectors/hive/iceberg/tests/utils/IcebergPlanBuilder.h"
#include "velox/dwio/common/FileSink.h"
#include "velox/dwio/common/tests/utils/DataFiles.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/writer/Writer.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/TableScan.h"
#include "velox/exec/TableScanStatNames.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/type/Timestamp.h"
#include "velox/type/TimestampConversion.h"

#include <cudf/types.hpp>

#include <folly/Random.h>
#include <folly/ScopeGuard.h>
#include <folly/String.h>
#include <folly/lang/Bits.h>

#include <atomic>

using namespace facebook::velox::exec::test;
using namespace facebook::velox::exec;
using namespace facebook::velox::connector::hive::iceberg;
using namespace facebook::velox::cudf_velox::iceberg::test;
using facebook::velox::common::testutil::TempFilePath;
using facebook::velox::connector::hive::HiveColumnHandle;
using facebook::velox::connector::hive::iceberg::test::IcebergPlanBuilder;

namespace facebook::velox::cudf_velox::exec::test {

namespace {

class CountingBufferedInputBuilder final
    : public ::facebook::velox::connector::BufferedInputBuilder {
 public:
  explicit CountingBufferedInputBuilder(
      std::shared_ptr<::facebook::velox::connector::BufferedInputBuilder>
          delegate)
      : delegate_(std::move(delegate)) {}

  std::unique_ptr<dwio::common::BufferedInput> create(
      const FileHandle& fileHandle,
      const dwio::common::ReaderOptions& readerOptions,
      const ::facebook::velox::connector::ConnectorQueryCtx* connectorQueryCtx,
      std::shared_ptr<io::IoStatistics> ioStatistics,
      std::shared_ptr<IoStats> ioStats,
      folly::Executor* executor,
      const folly::F14FastMap<std::string, std::string>& fileReadOps = {})
      override {
    createCount_.fetch_add(1, std::memory_order_relaxed);
    return delegate_->create(
        fileHandle,
        readerOptions,
        connectorQueryCtx,
        std::move(ioStatistics),
        std::move(ioStats),
        executor,
        fileReadOps);
  }

  uint64_t createCount() const {
    return createCount_.load(std::memory_order_relaxed);
  }

 private:
  std::shared_ptr<::facebook::velox::connector::BufferedInputBuilder> delegate_;
  std::atomic_uint64_t createCount_{0};
};

} // namespace

class CudfIcebergReadTest : public CudfIcebergTestBase {
 protected:
  static constexpr int rowCount = 20000;

  void writeCompactDecimalParquet(
      const std::string& filePath,
      const RowVectorPtr& vector) {
    auto fs = filesystems::getFileSystem(filePath, {});
    auto sink = std::make_unique<dwio::common::WriteFileSink>(
        fs->openFileForWrite(
            filePath,
            {.shouldCreateParentDirectories = true,
             .shouldThrowOnFileAlreadyExists = false}),
        filePath);
    auto writerPool = rootPool_->addAggregateChild("CompactDecimalWriter");
    dwio::common::WriterOptions options;
    options.memoryPool = writerPool.get();
    auto parquetOptions = std::make_shared<parquet::ParquetWriterOptions>();
    parquetOptions->enableStoreDecimalAsInteger = true;
    options.formatSpecificOptions = std::move(parquetOptions);
    parquet::Writer writer(
        std::move(sink), options, writerPool, vector->rowType());
    writer.write(vector);
    writer.close();
  }

  static std::vector<int64_t> makeContinuousIncreasingValues(
      int64_t begin,
      int64_t end) {
    std::vector<int64_t> values;
    values.resize(end - begin);
    std::iota(values.begin(), values.end(), begin);
    return values;
  }

  std::vector<int64_t> makeRandomIncreasingValues(int64_t begin, int64_t end) {
    VELOX_CHECK(begin < end);
    std::mt19937 gen{0};
    std::vector<int64_t> values;
    values.reserve(end - begin);
    for (int i = begin; i < end; i++) {
      if (folly::Random::rand32(0, 10, gen) > 8) {
        values.push_back(i);
      }
    }
    return values;
  }

  /// @rowGroupSizesForFiles The key is the file name, and the value is a vector
  /// of RowGroup sizes.
  /// @deleteFilesForBaseDatafiles The key is the delete file name, and the
  /// value contains the information about the content of this delete file.
  void assertPositionalDeletes(
      const std::map<std::string, std::vector<int64_t>>& rowGroupSizesForFiles,
      const std::unordered_map<
          std::string,
          std::multimap<std::string, std::vector<int64_t>>>&
          deleteFilesForBaseDatafiles,
      int32_t numPrefetchSplits = 0,
      int32_t splitCount = 1) {
    std::map<std::string, std::shared_ptr<TempFilePath>> dataFilePaths =
        writeDataFiles(rowGroupSizesForFiles);
    std::unordered_map<
        std::string,
        std::pair<int64_t, std::shared_ptr<TempFilePath>>>
        deleteFilePaths = writePositionDeleteFiles(
            deleteFilesForBaseDatafiles, dataFilePaths);

    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;

    for (const auto& dataFile : dataFilePaths) {
      std::string baseFileName = dataFile.first;
      std::string baseFilePath = dataFile.second->getPath();

      std::vector<IcebergDeleteFile> deleteFiles;

      for (auto const& deleteFile : deleteFilesForBaseDatafiles) {
        std::string deleteFileName = deleteFile.first;
        std::multimap<std::string, std::vector<int64_t>> deleteFileContent =
            deleteFile.second;

        if (deleteFileContent.count(baseFileName) != 0) {
          auto deleteFilePath =
              deleteFilePaths[deleteFileName].second->getPath();
          IcebergDeleteFile icebergDeleteFile(
              FileContent::kPositionalDeletes,
              deleteFilePath,
              dwio::common::FileFormat::DWRF,
              deleteFilePaths[deleteFileName].first,
              getFileSize(deleteFilePath));
          deleteFiles.push_back(icebergDeleteFile);
        }
      }

      auto icebergSplits =
          makeIcebergSplits(baseFilePath, deleteFiles, {}, splitCount);
      splits.insert(splits.end(), icebergSplits.begin(), icebergSplits.end());
    }

    const auto [duckdbSql, expectedDeletedRows] =
        getDuckDBQuery(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);
    auto plan = PlanBuilder()
                    .startTableScan()
                    .connectorId(kCudfIcebergConnectorId)
                    .outputType(ROW({"c0"}, {BIGINT()}))
                    .endTableScan()
                    .planNode();
    auto task = assertQuery(plan, splits, duckdbSql, numPrefetchSplits);

    const auto scanStats =
        PlanNodeStats::extract(task->taskStats(), plan->id());
    EXPECT_EQ(
        scanStats.hasCustomStat("icebergDeletedRows")
            ? scanStats.customSum("icebergDeletedRows")
            : 0,
        expectedDeletedRows);
    if (numPrefetchSplits > 0) {
      EXPECT_GT(scanStats.customSum(TableScanStatNames::kPreloadedSplits), 0);
    }
    // TODO (mh): enable once we start to track gpu memory
    // ASSERT_TRUE(scanStats.peakMemoryBytes > 0);
  }

  void assertSingleBaseFileSingleDeleteFile(
      const std::vector<int64_t>& deletePositionsVec) {
    std::map<std::string, std::vector<int64_t>> rowGroupSizesForFiles = {
        {"data_file_1", {10000, 10000}}};
    std::unordered_map<
        std::string,
        std::multimap<std::string, std::vector<int64_t>>>
        deleteFilesForBaseDatafiles = {
            {"delete_file_1", {{"data_file_1", deletePositionsVec}}}};
    assertPositionalDeletes(
        rowGroupSizesForFiles, deleteFilesForBaseDatafiles, 0);
  }

  void assertMultipleBaseFileSingleDeleteFile(
      const std::vector<int64_t>& deletePositionsVec) {
    int64_t previousFileRowCount = 500;
    int64_t afterFileRowCount = 500;
    assertPositionalDeletes(
        {
            {"data_file_0", {previousFileRowCount}},
            {"data_file_1", {10000, 10000}},
            {"data_file_2", {afterFileRowCount}},
        },
        {{"delete_file_1", {{"data_file_1", deletePositionsVec}}}},
        0);
  }

  void assertSingleBaseFileMultipleDeleteFiles(
      const std::vector<std::vector<int64_t>>& deletePositionsVecs) {
    std::map<std::string, std::vector<int64_t>> rowGroupSizesForFiles = {
        {"data_file_1", {10000, 10000}}};
    std::unordered_map<
        std::string,
        std::multimap<std::string, std::vector<int64_t>>>
        deleteFilesForBaseDatafiles;
    for (int i = 0; i < deletePositionsVecs.size(); i++) {
      std::string deleteFileName = fmt::format("delete_file_{}", i);
      deleteFilesForBaseDatafiles[deleteFileName] = {
          {"data_file_1", deletePositionsVecs[i]}};
    }
    assertPositionalDeletes(
        rowGroupSizesForFiles, deleteFilesForBaseDatafiles, 0);
  }

  void assertMultipleSplits(
      const std::vector<int64_t>& deletePositions,
      int32_t fileCount,
      int32_t numPrefetchSplits,
      int rowCountPerFile = rowCount,
      int32_t splitCountPerFile = 1) {
    std::map<std::string, std::vector<int64_t>> rowGroupSizesForFiles;
    for (int32_t i = 0; i < fileCount; i++) {
      std::string dataFileName = fmt::format("data_file_{}", i);
      rowGroupSizesForFiles[dataFileName] = {rowCountPerFile};
    }
    std::unordered_map<
        std::string,
        std::multimap<std::string, std::vector<int64_t>>>
        deleteFilesForBaseDatafiles;
    for (int i = 0; i < fileCount; i++) {
      std::string deleteFileName = fmt::format("delete_file_{}", i);
      deleteFilesForBaseDatafiles[deleteFileName] = {
          {fmt::format("data_file_{}", i), deletePositions}};
    }
    assertPositionalDeletes(
        rowGroupSizesForFiles,
        deleteFilesForBaseDatafiles,
        numPrefetchSplits,
        splitCountPerFile);
  }

 private:
  std::map<std::string, std::shared_ptr<TempFilePath>> writeDataFiles(
      std::map<std::string, std::vector<int64_t>> rowGroupSizesForFiles) {
    std::map<std::string, std::shared_ptr<TempFilePath>> dataFilePaths;
    std::vector<RowVectorPtr> dataVectorsJoined;
    dataVectorsJoined.reserve(rowGroupSizesForFiles.size());

    int64_t startingValue = 0;
    for (auto& dataFile : rowGroupSizesForFiles) {
      dataFilePaths[dataFile.first] = TempFilePath::create();

      std::vector<RowVectorPtr> dataVectors =
          makeVectors(dataFile.second, startingValue);
      writeToFile(dataFilePaths[dataFile.first]->getPath(), dataVectors);

      for (int i = 0; i < dataVectors.size(); i++) {
        dataVectorsJoined.push_back(dataVectors[i]);
      }
    }

    createDuckDbTable(dataVectorsJoined);
    return dataFilePaths;
  }

  std::unordered_map<
      std::string,
      std::pair<int64_t, std::shared_ptr<TempFilePath>>>
  writePositionDeleteFiles(
      const std::unordered_map<
          std::string,
          std::multimap<std::string, std::vector<int64_t>>>&
          deleteFilesForBaseDatafiles,
      std::map<std::string, std::shared_ptr<TempFilePath>> baseFilePaths) {
    std::unordered_map<
        std::string,
        std::pair<int64_t, std::shared_ptr<TempFilePath>>>
        deleteFilePaths;
    deleteFilePaths.reserve(deleteFilesForBaseDatafiles.size());

    for (auto& deleteFile : deleteFilesForBaseDatafiles) {
      auto deleteFileName = deleteFile.first;
      auto deleteFileContent = deleteFile.second;
      auto deleteFilePath = TempFilePath::create();

      std::vector<RowVectorPtr> deleteFileVectors;
      int64_t totalPositionsInDeleteFile = 0;

      for (auto& deleteFileRowGroup : deleteFileContent) {
        auto baseFileName = deleteFileRowGroup.first;
        auto baseFilePath = baseFilePaths[baseFileName]->getPath();
        auto positionsInRowGroup = deleteFileRowGroup.second;

        auto filePathVector = makeFlatVector<std::string>(
            static_cast<vector_size_t>(positionsInRowGroup.size()),
            [&](vector_size_t) { return baseFilePath; });
        auto deletePosVector = makeFlatVector<int64_t>(positionsInRowGroup);

        RowVectorPtr deleteFileVector = makeRowVector(
            {pathColumn_->name, posColumn_->name},
            {filePathVector, deletePosVector});

        deleteFileVectors.push_back(deleteFileVector);
        totalPositionsInDeleteFile += positionsInRowGroup.size();
      }

      writeDeleteFile(
          DeleteFileFormat::DWRF, deleteFilePath->getPath(), deleteFileVectors);

      deleteFilePaths[deleteFileName] =
          std::make_pair(totalPositionsInDeleteFile, deleteFilePath);
    }

    return deleteFilePaths;
  }

  std::vector<RowVectorPtr> makeVectors(
      std::vector<int64_t> vectorSizes,
      int64_t& startingValue) {
    std::vector<RowVectorPtr> vectors;
    vectors.reserve(vectorSizes.size());
    for (int j = 0; j < vectorSizes.size(); j++) {
      auto data = makeContinuousIncreasingValues(
          startingValue, startingValue + vectorSizes[j]);
      vectors.push_back(makeRowVector({makeFlatVector<int64_t>(data)}));
      startingValue += vectorSizes[j];
    }
    return vectors;
  }

  std::pair<std::string, int64_t> getDuckDBQuery(
      const std::map<std::string, std::vector<int64_t>>& rowGroupSizesForFiles,
      const std::unordered_map<
          std::string,
          std::multimap<std::string, std::vector<int64_t>>>&
          deleteFilesForBaseDatafiles) {
    int64_t totalNumRowsInAllBaseFiles = 0;
    std::map<std::string, int64_t> baseFileSizes;
    for (auto rowGroupSizesInFile : rowGroupSizesForFiles) {
      baseFileSizes[rowGroupSizesInFile.first] += std::accumulate(
          rowGroupSizesInFile.second.begin(),
          rowGroupSizesInFile.second.end(),
          0LL);
      totalNumRowsInAllBaseFiles += baseFileSizes[rowGroupSizesInFile.first];
    }

    std::map<std::string, std::vector<std::vector<int64_t>>>
        deletePosVectorsForAllBaseFiles;
    for (auto& deleteFile : deleteFilesForBaseDatafiles) {
      auto deleteFileContent = deleteFile.second;
      for (auto& rowGroup : deleteFileContent) {
        auto baseFileName = rowGroup.first;
        deletePosVectorsForAllBaseFiles[baseFileName].push_back(
            rowGroup.second);
      }
    }

    std::map<std::string, std::vector<int64_t>>
        flattenedDeletePosVectorsForAllBaseFiles;
    int64_t totalNumDeletePositions = 0;
    for (auto& deleteVectorsForBaseFile : deletePosVectorsForAllBaseFiles) {
      auto baseFileName = deleteVectorsForBaseFile.first;
      auto deletePositionVectors = deleteVectorsForBaseFile.second;
      std::vector<int64_t> deletePositionVector =
          flattenAndDedup(deletePositionVectors, baseFileSizes[baseFileName]);
      flattenedDeletePosVectorsForAllBaseFiles[baseFileName] =
          deletePositionVector;
      totalNumDeletePositions += deletePositionVector.size();
    }

    if (totalNumDeletePositions == 0) {
      return {"SELECT * FROM tmp", 0};
    }
    if (totalNumDeletePositions >= totalNumRowsInAllBaseFiles) {
      return {"SELECT * FROM tmp WHERE 1 = 0", totalNumDeletePositions};
    }

    std::vector<int64_t> allDeleteValues;
    int64_t numRowsInPreviousBaseFiles = 0;
    for (auto& baseFileSize : baseFileSizes) {
      auto deletePositions =
          flattenedDeletePosVectorsForAllBaseFiles[baseFileSize.first];
      if (numRowsInPreviousBaseFiles > 0) {
        for (int64_t& deleteValue : deletePositions) {
          deleteValue += numRowsInPreviousBaseFiles;
        }
      }
      allDeleteValues.insert(
          allDeleteValues.end(),
          deletePositions.begin(),
          deletePositions.end());
      numRowsInPreviousBaseFiles += baseFileSize.second;
    }

    return {
        fmt::format(
            "SELECT * FROM tmp WHERE c0 NOT IN ({})",
            folly::join(", ", allDeleteValues)),
        totalNumDeletePositions};
  }

  std::vector<int64_t> flattenAndDedup(
      const std::vector<std::vector<int64_t>>& deletePositionVectors,
      int64_t baseFileSize) {
    std::vector<int64_t> deletePositionVector;
    for (auto& vec : deletePositionVectors) {
      for (auto pos : vec) {
        if (pos >= 0 && pos < baseFileSize) {
          deletePositionVector.push_back(pos);
        }
      }
    }
    std::sort(deletePositionVector.begin(), deletePositionVector.end());
    auto last =
        std::unique(deletePositionVector.begin(), deletePositionVector.end());
    deletePositionVector.erase(last, deletePositionVector.end());
    return deletePositionVector;
  }

  std::shared_ptr<IcebergMetadataColumn> pathColumn_ =
      IcebergMetadataColumn::icebergDeleteFilePathColumn();
  std::shared_ptr<IcebergMetadataColumn> posColumn_ =
      IcebergMetadataColumn::icebergDeletePosColumn();
};

TEST_F(CudfIcebergReadTest, ignoreMissingFiles) {
  auto file = TempFilePath::create();
  auto data = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})});
  writeToFile(file->getPath(), {data});
  auto plan = makeTableScanPlan(data->rowType());
  // The delete file is missing too. Opening it would fail the query, so this
  // checks that delete-file setup is skipped for a missing data file.
  auto missing = [&]() {
    return std::make_shared<HiveIcebergSplit>(
        kCudfIcebergConnectorId,
        file->getPath() + ".missing",
        dwio::common::FileFormat::PARQUET,
        0,
        123,
        std::unordered_map<std::string, std::optional<std::string>>{},
        std::nullopt,
        std::unordered_map<std::string, std::string>{},
        nullptr,
        true,
        std::vector<IcebergDeleteFile>{IcebergDeleteFile(
            FileContent::kPositionalDeletes,
            file->getPath() + ".missing-delete",
            dwio::common::FileFormat::PARQUET,
            1,
            1024)});
  };
  for (const auto preload : {0, 4}) {
    auto splits = makeIcebergSplits(file->getPath());
    splits.insert(splits.begin(), missing());
    splits.push_back(missing());
    auto task = AssertQueryBuilder(plan)
                    .maxDrivers(1)
                    .config(
                        core::QueryConfig::kMaxSplitPreloadPerDriver,
                        std::to_string(preload))
                    .connectorSessionProperty(
                        kCudfIcebergConnectorId,
                        ::facebook::velox::connector::hive::HiveConfig::
                            kIgnoreMissingFilesSession,
                        "true")
                    .splits(splits)
                    .assertResults({data});
    const auto stats = PlanNodeStats::extract(task->taskStats(), plan->id());
    EXPECT_FALSE(stats.hasCustomStat("skippedSplits"));
    EXPECT_FALSE(stats.hasCustomStat("skippedSplitBytes"));
    EXPECT_EQ(stats.customSum("processedSplits"), 1);
  }
}

/// Basic read without any deletes.
TEST_F(CudfIcebergReadTest, basicRead) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto data = makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})});

  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  auto splits = makeIcebergSplits(filePath->getPath());

  auto tableHandle =
      std::make_shared<facebook::velox::connector::hive::HiveTableHandle>(
          kCudfIcebergConnectorId,
          "iceberg_table",
          facebook::velox::common::SubfieldFilters{},
          nullptr,
          rowType);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})});
  AssertQueryBuilder(plan).splits(splits).assertResults({expected});
}

// Like the Hive connector, the Iceberg one has to follow the query's
// 'cudf.enabled' and not just this process': a query the driver adapter left
// on the CPU cannot consume the CudfVectors of a CudfIcebergDataSource.
TEST_F(CudfIcebergReadTest, dataSourceFollowsQueryCudfEnabled) {
  const auto icebergConnector =
      facebook::velox::connector::ConnectorRegistry::tryGet(
          kCudfIcebergConnectorId);
  ASSERT_NE(icebergConnector, nullptr);

  auto rowType = ROW("c0", BIGINT());
  auto tableHandle =
      std::make_shared<facebook::velox::connector::hive::HiveTableHandle>(
          kCudfIcebergConnectorId,
          "iceberg_table",
          /*subfieldFilters=*/facebook::velox::common::SubfieldFilters{},
          /*remainingFilter=*/nullptr,
          /*dataColumns=*/rowType);
  const auto assignments = makeAssignments(rowType, {});

  // Nothing set: the worker-level default, which this fixture leaves enabled.
  const facebook::velox::config::ConfigBase defaultProperties{{}};
  const auto defaultQueryCtx = makeConnectorQueryCtx(&defaultProperties);
  const auto gpuDataSource = icebergConnector->createDataSource(
      rowType, tableHandle, assignments, defaultQueryCtx.get());
  EXPECT_NE(
      dynamic_cast<facebook::velox::cudf_velox::connector::hive::iceberg::
                       CudfIcebergDataSource*>(gpuDataSource.get()),
      nullptr);

  // The query opted out, so the CPU data source reads the same table.
  const facebook::velox::config::ConfigBase disabledProperties{
      {{std::string(facebook::velox::cudf_velox::CudfConfig::kCudfEnabled),
        "false"}}};
  const auto disabledQueryCtx = makeConnectorQueryCtx(&disabledProperties);
  const auto cpuDataSource = icebergConnector->createDataSource(
      rowType, tableHandle, assignments, disabledQueryCtx.get());
  EXPECT_EQ(
      dynamic_cast<facebook::velox::cudf_velox::connector::hive::iceberg::
                       CudfIcebergDataSource*>(cpuDataSource.get()),
      nullptr);
  EXPECT_NE(
      dynamic_cast<
          facebook::velox::connector::hive::iceberg::IcebergDataSource*>(
          cpuDataSource.get()),
      nullptr);
}

TEST_F(CudfIcebergReadTest, reusesFooterMetadataDuringReaderSetup) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto originalBuilder =
      ::facebook::velox::connector::BufferedInputBuilder::getInstance();
  auto countingBuilder =
      std::make_shared<CountingBufferedInputBuilder>(originalBuilder);
  ::facebook::velox::connector::BufferedInputBuilder::registerBuilder(
      countingBuilder);
  SCOPE_EXIT {
    ::facebook::velox::connector::BufferedInputBuilder::registerBuilder(
        originalBuilder);
  };

  AssertQueryBuilder(makeTableScanPlan(rowType))
      .connectorSessionProperty(
          kCudfIcebergConnectorId,
          cudf_velox::connector::hive::CudfHiveConfig::kUseBufferedInputSession,
          "true")
      .splits(makeIcebergSplits(dataFile->getPath()))
      .assertResults({data});

  EXPECT_EQ(countingBuilder->createCount(), 1);
}

/// Read with multiple columns.
TEST_F(CudfIcebergReadTest, multiColumn) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), DOUBLE()});
  auto data = makeRowVector({
      makeFlatVector<int64_t>({10, 20, 30}),
      makeFlatVector<double>({1.1, 2.2, 3.3}),
  });

  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  auto splits = makeIcebergSplits(filePath->getPath());

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector({
      makeFlatVector<int64_t>({10, 20, 30}),
      makeFlatVector<double>({1.1, 2.2, 3.3}),
  });
  AssertQueryBuilder(plan).splits(splits).assertResults({expected});
}

/// Read a larger file to verify chunked reading works.
TEST_F(CudfIcebergReadTest, largerFile) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto values = makeContinuousIncreasingValues(0, 10000);
  auto data = makeRowVector({makeFlatVector<int64_t>(values)});

  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  auto splits = makeIcebergSplits(filePath->getPath());

  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .endTableScan()
                  .planNode();

  assertQuery(plan, splits, "SELECT * FROM tmp", 0);
}

/// Read with multiple data files (multiple splits).
TEST_F(CudfIcebergReadTest, multipleSplits) {
  auto rowType = ROW({"c0"}, {BIGINT()});

  auto data1 = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  auto data2 = makeRowVector({makeFlatVector<int64_t>({4, 5, 6})});

  auto filePath1 = TempFilePath::create();
  auto filePath2 = TempFilePath::create();
  writeToFile(filePath1->getPath(), data1);
  writeToFile(filePath2->getPath(), data2);

  auto splits1 = makeIcebergSplits(filePath1->getPath());
  auto splits2 = makeIcebergSplits(filePath2->getPath());

  std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
      allSplits;
  allSplits.insert(allSplits.end(), splits1.begin(), splits1.end());
  allSplits.insert(allSplits.end(), splits2.begin(), splits2.end());

  createDuckDbTable({data1, data2});

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .endTableScan()
                  .planNode();

  assertQuery(plan, allSplits, "SELECT * FROM tmp", 0);
}

/// Read a single data file as multiple byte-range sub-splits with no deletes
TEST_F(CudfIcebergReadTest, subSplitsNoDeletes) {
  auto rowType = ROW({"c0"}, {BIGINT()});

  // Two separate write() calls produce two row groups.
  auto rowGroup0 = makeRowVector(
      {makeFlatVector<int64_t>(makeContinuousIncreasingValues(0, 10000))});
  auto rowGroup1 = makeRowVector(
      {makeFlatVector<int64_t>(makeContinuousIncreasingValues(10000, 20000))});

  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), {rowGroup0, rowGroup1});
  createDuckDbTable({rowGroup0, rowGroup1});

  auto splits =
      makeIcebergSplits(filePath->getPath(), {}, {}, /*splitCount=*/2);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .endTableScan()
                  .planNode();

  assertQuery(plan, splits, "SELECT * FROM tmp", 0);
}

/// All  missing (schema evolution) columns
TEST_F(CudfIcebergReadTest, allSchemaEvolutionColumns) {
  auto dataVector = makeRowVector(
      {"old_col"},
      {
          makeFlatVector<int64_t>({100, 200, 300}),
      });
  auto dataFilePath = TempFilePath::create();
  writeToFile(dataFilePath->getPath(), dataVector);

  auto newRowType = ROW({"new_col"}, {BIGINT()});
  auto expected = makeRowVector(
      {"new_col"},
      {
          makeNullConstant(TypeKind::BIGINT, 3),
      });

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(newRowType)
                  .dataColumns(newRowType)
                  .endTableScan()
                  .planNode();

  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFilePath->getPath()))
      .assertResults({expected});

  // Filtering a schema-evolution column that is NULL for every row in an old
  // file must return an empty result (Iceberg NULL semantics).
  auto filteredPlan = PlanBuilder()
                          .startTableScan()
                          .connectorId(kCudfIcebergConnectorId)
                          .outputType(newRowType)
                          .dataColumns(newRowType)
                          .subfieldFilter("new_col = 1")
                          .endTableScan()
                          .planNode();

  auto filteredEmptyExpected = makeRowVector(
      {"new_col"},
      {
          makeFlatVector<int64_t>(std::vector<int64_t>{}),
      });

  AssertQueryBuilder(filteredPlan)
      .splits(makeIcebergSplits(dataFilePath->getPath()))
      .assertResults({filteredEmptyExpected});

  // Filter-only evolution col (not in output) with a projected file column.
  auto mixedType = ROW({"old_col", "new_col"}, {BIGINT(), BIGINT()});
  auto fileOnlyOutput = ROW({"old_col"}, {BIGINT()});
  auto filterOnlyPlan = PlanBuilder()
                            .startTableScan()
                            .connectorId(kCudfIcebergConnectorId)
                            .outputType(fileOnlyOutput)
                            .dataColumns(mixedType)
                            .subfieldFilter("new_col = 1")
                            .endTableScan()
                            .planNode();

  AssertQueryBuilder(filterOnlyPlan)
      .splits(makeIcebergSplits(dataFilePath->getPath()))
      .assertResults({makeRowVector(
          {"old_col"}, {makeFlatVector<int64_t>(std::vector<int64_t>{})})});
}

/// Column alias: output column `a` -> physical file column `c0`
TEST_F(CudfIcebergReadTest, columnAliasUsesPhysicalFileName) {
  auto data = makeRowVector(
      {"c0"},
      {
          makeFlatVector<int64_t>({10, 20, 30}),
      });

  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto fileType = ROW({"c0"}, {BIGINT()});
  auto outputType = ROW({"a"}, {BIGINT()});

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(fileType)
                  .columnAliases({{"a", "c0"}})
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector(
      {"a"},
      {
          makeFlatVector<int64_t>({10, 20, 30}),
      });

  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath()))
      .assertResults({expected});
}

/// If a partition field shares a physical column's name, read the physical
/// column instead of substituting the name-keyed partition value, whether the
/// column is projected or only read as an equality-delete key.
TEST_F(CudfIcebergReadTest, transformedPartitionNameCollision) {
  // Every part_col value maps to bucket[4] = 2.
  auto data = makeRowVector(
      {"part_col", "value"},
      {
          makeFlatVector<int64_t>({4, 16, 19}),
          makeFlatVector<std::string>({"a", "b", "c"}),
      });
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  // Simulate bucket[4](part_col) with the partition field named after its
  // source column. part_col is present in the data file, so its physical
  // values win over the name-keyed partition value.
  const std::unordered_map<std::string, std::optional<std::string>>
      partitionKeys = {{"part_col", "2"}};
  const auto rowType = asRowType(data->type());

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .subfieldFilter("part_col = 16")
                  .endTableScan()
                  .planNode();
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({makeRowVector(
          {"part_col", "value"},
          {
              makeFlatVector<int64_t>({16}),
              makeFlatVector<std::string>({"b"}),
          })});

  // An equality delete keyed on the non-projected part_col reads the physical
  // column rather than rejecting it as a partition column.
  auto deleteFile = TempFilePath::create();
  writeDeleteFile(
      DeleteFileFormat::PARQUET,
      deleteFile->getPath(),
      {makeRowVector({"part_col"}, {makeFlatVector<int64_t>({16})})});
  IcebergDeleteFile equalityDelete(
      FileContent::kEqualityDeletes,
      deleteFile->getPath(),
      dwio::common::FileFormat::PARQUET,
      1,
      getFileSize(deleteFile->getPath()),
      /*equalityFieldIds=*/{1});

  auto valueOnlyPlan = PlanBuilder()
                           .startTableScan()
                           .connectorId(kCudfIcebergConnectorId)
                           .outputType(ROW({"value"}, {VARCHAR()}))
                           .dataColumns(rowType)
                           .endTableScan()
                           .planNode();
  AssertQueryBuilder(valueOnlyPlan)
      .splits(makeIcebergSplits(
          dataFile->getPath(), {equalityDelete}, partitionKeys))
      .assertResults({makeRowVector(
          {"value"}, {makeFlatVector<std::string>({"a", "c"})})});
}

/// A data column added after a file was written reads as NULL from that file,
/// even if a transformed partition field shares its name.
TEST_F(CudfIcebergReadTest, schemaEvolutionTransformedPartitionNameCollision) {
  // The file predates the `shard` column. Its partition spec is
  // bucket[4](user_id) with the partition field named `shard`, and every
  // user_id maps to bucket 2.
  auto oldData =
      makeRowVector({"user_id"}, {makeFlatVector<int64_t>({4, 16, 19})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), oldData);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(ROW({"shard"}, {BIGINT()}))
                  .dataColumns(ROW({"user_id", "shard"}, {BIGINT(), BIGINT()}))
                  .endTableScan()
                  .planNode();

  // `shard` is a regular column, so the bucket ordinal cannot supply it.
  const std::unordered_map<std::string, std::optional<std::string>>
      partitionKeys = {{"shard", "2"}};
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({makeRowVector(
          {"shard"}, {makeNullConstant(TypeKind::BIGINT, oldData->size())})});
}

/// Old Hive-migrated files still obtain identity values from their own
/// partition spec after the current spec stops partitioning by that column.
TEST_F(CudfIcebergReadTest, partitionEvolutionPreservesMigratedIdentityColumn) {
  auto data = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto tableType = ROW({{"c0", BIGINT()}, {"country", VARCHAR()}});
  // Both current-schema handles are regular after dropping the partition
  // field. The old file's country value is still supplied by its identity
  // partition metadata, keyed by source field ID 2.
  const auto countryHandle = std::make_shared<IcebergColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kRegular,
      VARCHAR(),
      dwio::common::ParquetFieldId{.fieldId = 2, .children = {}});
  ::facebook::velox::connector::ColumnHandleMap fileAssignments;
  fileAssignments["c0"] = std::make_shared<IcebergColumnHandle>(
      "c0",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      dwio::common::ParquetFieldId{.fieldId = 1, .children = {}});
  auto fullAssignments = fileAssignments;
  fullAssignments["country"] = countryHandle;

  const std::unordered_map<std::string, std::optional<std::string>>
      partitionKeys = {{"country", "US"}};
  for (bool filterOnly : {false, true}) {
    SCOPED_TRACE(filterOnly ? "filter-only" : "projected");
    auto plan =
        PlanBuilder()
            .startTableScan()
            .connectorId(kCudfIcebergConnectorId)
            .outputType(filterOnly ? asRowType(data->type()) : tableType)
            .dataColumns(tableType)
            .assignments(filterOnly ? fileAssignments : fullAssignments)
            .filterColumnHandles({countryHandle})
            .subfieldFilters(
                filterOnly ? std::vector<std::string>{"country = 'US'"}
                           : std::vector<std::string>{})
            .endTableScan()
            .planNode();
    auto splits = makeIcebergSplits(dataFile->getPath(), {}, partitionKeys);
    for (const auto& split : splits) {
      auto icebergSplit = std::dynamic_pointer_cast<HiveIcebergSplit>(split);
      ASSERT_NE(icebergSplit, nullptr);
      icebergSplit->identityPartitionKeys = {{2, "US"}};
    }
    auto expected = filterOnly
        ? data
        : makeRowVector(
              tableType->names(),
              {data->childAt(0),
               makeFlatVector<std::string>({"US", "US", "US"})});
    AssertQueryBuilder(plan).splits(splits).assertResults({expected});
  }
}

/// A nonempty data file in a NULL partition must return one NULL partition
/// value per row
TEST_F(CudfIcebergReadTest, nullPartitionColumn) {
  auto data = makeRowVector(
      {"c0"},
      {
          makeFlatVector<int64_t>({1, 2, 3}),
      });

  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto tableType = ROW({"c0", "country"}, {BIGINT(), VARCHAR()});

  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["c0"] = std::make_shared<HiveColumnHandle>(
      "c0",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT(),
      std::vector<common::Subfield>{});
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});

  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"country", std::nullopt}};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(tableType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector(
      {"c0", "country"},
      {
          data->childAt(0),
          makeNullConstant(TypeKind::VARCHAR, 3),
      });

  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({expected});
}

/// A projection containing only injected columns. e.g., partition column, leads
/// to no columns being read from the data file and the output is synthesized
/// from the injected columns only
TEST_F(CudfIcebergReadTest, partitionOnlyProjection) {
  auto data = makeRowVector(
      {"c0"},
      {
          makeFlatVector<int64_t>({1, 2, 3}),
      });

  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto tableType = ROW({"c0", "country"}, {BIGINT(), VARCHAR()});
  auto outputType = ROW({"country"}, {VARCHAR()});

  const auto countryHandle = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = countryHandle;

  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"country", "US"}};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector(
      {"country"},
      {
          makeFlatVector<std::string>({"US", "US", "US"}),
      });

  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({expected});

  // Filter `country = 'CA'` excludes the partition value 'US', so the output is
  // an empty table. Reader is bypassed due to no physical columns to read.
  auto filteredNoMatchPlan = PlanBuilder()
                                 .startTableScan()
                                 .connectorId(kCudfIcebergConnectorId)
                                 .outputType(outputType)
                                 .dataColumns(tableType)
                                 .assignments(assignments)
                                 .subfieldFilter("country = 'CA'")
                                 .endTableScan()
                                 .planNode();

  auto emptyExpected =
      makeRowVector({"country"}, {makeFlatVector<std::string>({})});

  AssertQueryBuilder(filteredNoMatchPlan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({emptyExpected});

  // A matching subfield filter keeps all rows.
  auto filteredMatchPlan = PlanBuilder()
                               .startTableScan()
                               .connectorId(kCudfIcebergConnectorId)
                               .outputType(outputType)
                               .dataColumns(tableType)
                               .assignments(assignments)
                               .subfieldFilter("country = 'US'")
                               .endTableScan()
                               .planNode();

  AssertQueryBuilder(filteredMatchPlan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({expected});

  // Mixed physical + injected projection with a non-matching filter on the
  // injected partition column must return no rows. The filter cannot be pushed
  // into the parquet reader because `country` is not a file column.
  auto mixedAssignments = assignments;
  mixedAssignments["c0"] = std::make_shared<HiveColumnHandle>(
      "c0",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT(),
      std::vector<common::Subfield>{});

  auto mixedPlan = PlanBuilder()
                       .startTableScan()
                       .connectorId(kCudfIcebergConnectorId)
                       .outputType(tableType)
                       .dataColumns(tableType)
                       .assignments(mixedAssignments)
                       .subfieldFilter("country = 'CA'")
                       .endTableScan()
                       .planNode();

  auto mixedEmptyExpected = makeRowVector(
      {"c0", "country"},
      {
          makeFlatVector<int64_t>(std::vector<int64_t>{}),
          makeFlatVector<std::string>(std::vector<std::string>{}),
      });

  AssertQueryBuilder(mixedPlan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({mixedEmptyExpected});

  // Matching filter on the injected column with a physical column present.
  auto mixedMatchPlan = PlanBuilder()
                            .startTableScan()
                            .connectorId(kCudfIcebergConnectorId)
                            .outputType(tableType)
                            .dataColumns(tableType)
                            .assignments(mixedAssignments)
                            .subfieldFilter("country = 'US'")
                            .endTableScan()
                            .planNode();

  auto mixedMatchExpected = makeRowVector(
      {"c0", "country"},
      {
          data->childAt(0),
          makeFlatVector<std::string>({"US", "US", "US"}),
      });

  AssertQueryBuilder(mixedMatchPlan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({mixedMatchExpected});

  // Filter-only partition (not in output): inject, filter, then strip. The
  // filter-only handle declares `country` as a partition key.
  auto fileOnlyAssignments = facebook::velox::connector::ColumnHandleMap{};
  fileOnlyAssignments["c0"] = mixedAssignments["c0"];
  auto fileOnlyOutput = ROW({"c0"}, {BIGINT()});

  auto filterOnlyMatchPlan = PlanBuilder()
                                 .startTableScan()
                                 .connectorId(kCudfIcebergConnectorId)
                                 .outputType(fileOnlyOutput)
                                 .dataColumns(tableType)
                                 .assignments(fileOnlyAssignments)
                                 .filterColumnHandles({countryHandle})
                                 .subfieldFilter("country = 'US'")
                                 .endTableScan()
                                 .planNode();

  AssertQueryBuilder(filterOnlyMatchPlan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({makeRowVector({"c0"}, {data->childAt(0)})});

  auto filterOnlyNoMatchPlan = PlanBuilder()
                                   .startTableScan()
                                   .connectorId(kCudfIcebergConnectorId)
                                   .outputType(fileOnlyOutput)
                                   .dataColumns(tableType)
                                   .assignments(fileOnlyAssignments)
                                   .filterColumnHandles({countryHandle})
                                   .subfieldFilter("country = 'CA'")
                                   .endTableScan()
                                   .planNode();

  AssertQueryBuilder(filterOnlyNoMatchPlan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({makeRowVector(
          {"c0"}, {makeFlatVector<int64_t>(std::vector<int64_t>{})})});
}

/// All-injected projection with positional deletes and a subfield filter,
/// deferred if there are no physical columns or split into a pushed and
/// deferred filter if it refers to both injected and physical columns.
TEST_F(CudfIcebergReadTest, allInjectedProjectionWithPositionalDeletes) {
  auto data =
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({10, 20, 30, 40, 50})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  // Positional delete removing file rows 0 and 2.
  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto deleteVector = makeRowVector(
      {pathColumn->name, posColumn->name},
      {
          makeFlatVector<std::string>(
              2, [&](vector_size_t) { return dataFile->getPath(); }),
          makeFlatVector<int64_t>({0, 2}),
      });
  writeDeleteFile(
      DeleteFileFormat::DWRF, deleteFilePath->getPath(), {deleteVector});
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()));

  auto tableType = ROW({"country", "c0"}, {VARCHAR(), BIGINT()});
  auto outputType = ROW({"country"}, {VARCHAR()});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"country", "US"}};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .subfieldFilter("country = 'US'")
                  .endTableScan()
                  .planNode();
  auto expected = makeRowVector(
      {"country"}, {makeFlatVector<std::string>({"US", "US", "US"})});
  AssertQueryBuilder(plan)
      .splits(
          makeIcebergSplits(dataFile->getPath(), {deleteFile}, partitionKeys))
      .assertResults({expected});

  // Push the physical predicate and defer the injected predicate.
  assignments["c0"] = std::make_shared<HiveColumnHandle>(
      "c0",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT(),
      std::vector<common::Subfield>{});
  auto mixedPlan = PlanBuilder()
                       .startTableScan()
                       .connectorId(kCudfIcebergConnectorId)
                       .outputType(tableType)
                       .dataColumns(tableType)
                       .assignments(assignments)
                       .subfieldFilters({"c0 != 20", "country = 'US'"})
                       .endTableScan()
                       .planNode();
  auto mixedExpected = makeRowVector(
      {"country", "c0"},
      {
          makeFlatVector<std::string>({"US", "US"}),
          makeFlatVector<int64_t>({40, 50}),
      });
  AssertQueryBuilder(mixedPlan)
      .splits(
          makeIcebergSplits(dataFile->getPath(), {deleteFile}, partitionKeys))
      .assertResults({mixedExpected});

  // The original filter removes rows that pass the pushed physical predicate
  // when the injected predicate does not match.
  std::unordered_map<std::string, std::optional<std::string>> caPartition = {
      {"country", "CA"}};
  auto emptyExpected = makeRowVector(
      {"country", "c0"},
      {
          makeFlatVector<std::string>({}),
          makeFlatVector<int64_t>({}),
      });
  AssertQueryBuilder(mixedPlan)
      .splits(makeIcebergSplits(dataFile->getPath(), {deleteFile}, caPartition))
      .assertResults({emptyExpected});
}

/// Verifies that a `count(*)` with no projected columns counts the footer rows
/// that survive positional deletes.
TEST_F(CudfIcebergReadTest, countStarWithPositionalDeletes) {
  auto data =
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({10, 20, 30, 40, 50})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  // Positional delete removing file rows 0 and 2.
  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto deleteVector = makeRowVector(
      {pathColumn->name, posColumn->name},
      {
          makeFlatVector<std::string>(
              2, [&](vector_size_t) { return dataFile->getPath(); }),
          makeFlatVector<int64_t>({0, 2}),
      });
  writeDeleteFile(
      DeleteFileFormat::DWRF, deleteFilePath->getPath(), {deleteVector});
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()));

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(ROW({}, {}))
                  .dataColumns(data->rowType())
                  .endTableScan()
                  .singleAggregation({}, {"count(1)"})
                  .planNode();

  const auto countRows =
      [&](const std::vector<IcebergDeleteFile>& deleteFiles) {
        std::shared_ptr<facebook::velox::exec::Task> task;
        auto result =
            AssertQueryBuilder(plan)
                .splits(makeIcebergSplits(dataFile->getPath(), deleteFiles))
                .copyResults(pool(), task);
        if (!deleteFiles.empty()) {
          assertDeletedRows(task, 2);
        }
        return result->childAt(0)->as<SimpleVector<int64_t>>()->valueAt(0);
      };

  EXPECT_EQ(countRows({}), 5);
  EXPECT_EQ(countRows({deleteFile}), 3);
}

/// A filter that does not reference an injected column is pushed with rebased
/// column indices and is not reapplied after the read. A wrong rebase filters
/// on the wrong column, so the physical columns hold values that select
/// different rows.
TEST_F(CudfIcebergReadTest, physicalFilterRebasedPastInjectedColumn) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
          makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
      });
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  // 'country' is a Hive-migrated partition column injected at index 0, so the
  // filter on 'c1' must be rebased from index 2 to index 1.
  auto tableType =
      ROW({"country", "c0", "c1"}, {VARCHAR(), BIGINT(), BIGINT()});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  for (const auto& name : {"c0", "c1"}) {
    assignments[name] = std::make_shared<HiveColumnHandle>(
        name,
        HiveColumnHandle::ColumnType::kRegular,
        BIGINT(),
        BIGINT(),
        std::vector<common::Subfield>{});
  }
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"country", "US"}};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(tableType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .subfieldFilter("c1 > 20")
                  .endTableScan()
                  .planNode();
  auto expected = makeRowVector(
      {"country", "c0", "c1"},
      {
          makeFlatVector<std::string>({"US", "US", "US"}),
          makeFlatVector<int64_t>({3, 4, 5}),
          makeFlatVector<int64_t>({30, 40, 50}),
      });
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({expected});

  // Same filter with positional deletes, which prepends file row positions to
  // the reader output alongside the pushed filter.
  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto deleteVector = makeRowVector(
      {pathColumn->name, posColumn->name},
      {
          makeFlatVector<std::string>(
              1, [&](vector_size_t) { return dataFile->getPath(); }),
          makeFlatVector<int64_t>({3}),
      });
  writeDeleteFile(
      DeleteFileFormat::DWRF, deleteFilePath->getPath(), {deleteVector});
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      1,
      getFileSize(deleteFilePath->getPath()));

  auto deletedExpected = makeRowVector(
      {"country", "c0", "c1"},
      {
          makeFlatVector<std::string>({"US", "US"}),
          makeFlatVector<int64_t>({3, 5}),
          makeFlatVector<int64_t>({30, 50}),
      });
  AssertQueryBuilder(plan)
      .splits(
          makeIcebergSplits(dataFile->getPath(), {deleteFile}, partitionKeys))
      .assertResults({deletedExpected});
}

TEST_F(CudfIcebergReadTest, normalizeDecimalsWithInjectedColumn) {
  auto dataFile = TempFilePath::create();
  auto data = makeRowVector(
      {"id", "price"},
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeNullableFlatVector<int64_t>(
           {100, -500, std::nullopt, -700}, DECIMAL(5, 2))});
  writeCompactDecimalParquet(dataFile->getPath(), data);
  auto tableType =
      ROW({{"country", VARCHAR()}, {"id", BIGINT()}, {"price", DECIMAL(5, 2)}});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  for (const auto& name : {"id", "price"}) {
    const auto& type = tableType->findChild(name);
    assignments[name] = std::make_shared<HiveColumnHandle>(
        name,
        HiveColumnHandle::ColumnType::kRegular,
        type,
        type,
        std::vector<common::Subfield>{});
  }
  const std::unordered_map<std::string, std::optional<std::string>>
      partitionKeys{{"country", "US"}};

  auto deletePath = TempFilePath::create();
  auto deletedPosition = makeRowVector(
      {IcebergMetadataColumn::icebergDeleteFilePathColumn()->name,
       IcebergMetadataColumn::icebergDeletePosColumn()->name},
      {makeFlatVector<std::string>({dataFile->getPath()}),
       makeFlatVector<int64_t>({3})});
  writeDeleteFile(
      DeleteFileFormat::DWRF, deletePath->getPath(), {deletedPosition});
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deletePath->getPath(),
      dwio::common::FileFormat::DWRF,
      1,
      getFileSize(deletePath->getPath()));

  for (const bool projectPrice : {false, true}) {
    auto outputType = projectPrice
        ? tableType
        : ROW({{"country", VARCHAR()}, {"id", BIGINT()}});
    for (const bool deferred : {false, true}) {
      // Decimal literals defer the filter when injected columns are present.
      // IS NOT NULL needs no physical-width literal and remains pushed,
      // exercising the prepended row index when positional deletes apply.
      auto plan = PlanBuilder(pool())
                      .startTableScan()
                      .connectorId(kCudfIcebergConnectorId)
                      .outputType(outputType)
                      .dataColumns(tableType)
                      .assignments(assignments)
                      .subfieldFilter(
                          deferred ? "price < CAST('0.00' AS DECIMAL(5, 2))"
                                   : "price IS NOT NULL")
                      .endTableScan()
                      .planNode();
      for (const bool withDeletes : {false, true}) {
        SCOPED_TRACE(
            fmt::format(
                "projectPrice={}, deferred={}, deletes={}",
                projectPrice,
                deferred,
                withDeletes));
        std::vector<int64_t> ids =
            deferred ? std::vector<int64_t>{2} : std::vector<int64_t>{1, 2};
        std::vector<int64_t> prices = deferred
            ? std::vector<int64_t>{-500}
            : std::vector<int64_t>{100, -500};
        if (!withDeletes) {
          ids.push_back(4);
          prices.push_back(-700);
        }
        std::vector<VectorPtr> columns{
            makeFlatVector<std::string>(ids.size(), [](auto) { return "US"; }),
            makeFlatVector<int64_t>(ids)};
        if (projectPrice) {
          columns.push_back(makeFlatVector<int64_t>(prices, DECIMAL(5, 2)));
        }
        auto expected = makeRowVector(outputType->names(), columns);
        AssertQueryBuilder(plan)
            .splits(makeIcebergSplits(
                dataFile->getPath(),
                withDeletes ? std::vector<IcebergDeleteFile>{deleteFile}
                            : std::vector<IcebergDeleteFile>{},
                partitionKeys))
            .assertResults({expected});
      }
    }
  }
}

// A filter-only compact decimal is read after an injected partition column.
// The pushed filter must use the Parquet DECIMAL32 type. A remaining filter
// involving the injected column must see the normalized DECIMAL64 column.
TEST_F(CudfIcebergReadTest, compactDecimalFilterWithInjectedColumn) {
  auto dataFile = TempFilePath::create();
  auto data = makeRowVector(
      {"id", "price"},
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeFlatVector<int64_t>({100, -500, -700, -500}, DECIMAL(5, 2))});
  writeCompactDecimalParquet(dataFile->getPath(), data);

  auto tableType =
      ROW({{"country", VARCHAR()}, {"id", BIGINT()}, {"price", DECIMAL(5, 2)}});
  auto outputType = ROW({{"country", VARCHAR()}, {"id", BIGINT()}});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  assignments["id"] = std::make_shared<HiveColumnHandle>(
      "id",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT(),
      std::vector<common::Subfield>{});

  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "country",
                         std::make_unique<common::BytesRange>(
                             "US", false, false, "US", false, false, false))
                     .add(
                         "price",
                         std::make_unique<common::BigintRange>(
                             int64_t{-500},
                             int64_t{-500},
                             /*nullAllowed*/ false))
                     .build();
  auto plan =
      PlanBuilder(pool())
          .startTableScan()
          .connectorId(kCudfIcebergConnectorId)
          .outputType(outputType)
          .dataColumns(tableType)
          .assignments(assignments)
          .subfieldFiltersMap(filters)
          .remainingFilter(
              "country = 'CA' OR (price < CAST('-4.00' AS DECIMAL(5, 2)) AND id != 2)")
          .endTableScan()
          .planNode();

  const std::unordered_map<std::string, std::optional<std::string>>
      partitionKeys = {{"country", "US"}};
  auto expected = makeRowVector(
      {"country", "id"},
      {makeFlatVector<std::string>({"US"}), makeFlatVector<int64_t>({4})});

  // Delete the second matching row. With a pushed filter, positional deletes
  // prepend a row-index column that must not shift decimal type alignment.
  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto deleteVector = makeRowVector(
      {pathColumn->name, posColumn->name},
      {makeFlatVector<std::string>(
           1, [&](vector_size_t) { return dataFile->getPath(); }),
       makeFlatVector<int64_t>({3})});
  writeDeleteFile(
      DeleteFileFormat::DWRF, deleteFilePath->getPath(), {deleteVector});
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      1,
      getFileSize(deleteFilePath->getPath()));
  auto deletedExpected = makeRowVector(
      {"country", "id"},
      {makeFlatVector<std::string>({}), makeFlatVector<int64_t>({})});

  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
      .assertResults({expected});
  AssertQueryBuilder(plan)
      .splits(
          makeIcebergSplits(dataFile->getPath(), {deleteFile}, partitionKeys))
      .assertResults({deletedExpected});
}

/// A predicate on an injected column holds for the whole split or for none of
/// it.
TEST_F(CudfIcebergReadTest, injectedColumnPredicateFolds) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
          makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
      });
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  // 'country' is a Hive-migrated partition column and 'added' was added after
  // the file was written, so both are injected rather than read.
  auto tableType =
      ROW({"country", "c0", "c1", "added"},
          {VARCHAR(), BIGINT(), BIGINT(), BIGINT()});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  for (const auto& name : {"c0", "c1", "added"}) {
    assignments[name] = std::make_shared<HiveColumnHandle>(
        name,
        HiveColumnHandle::ColumnType::kRegular,
        BIGINT(),
        BIGINT(),
        std::vector<common::Subfield>{});
  }
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"country", "US"}};

  // The pool lets the plan builder parse the IN-list literal below.
  const auto scan = [&](const std::vector<std::string>& filters) {
    return PlanBuilder(pool())
        .startTableScan()
        .connectorId(kCudfIcebergConnectorId)
        .outputType(tableType)
        .dataColumns(tableType)
        .assignments(assignments)
        .subfieldFilters(filters)
        .endTableScan()
        .planNode();
  };
  const auto makeSplits = [&] {
    return makeIcebergSplits(dataFile->getPath(), {}, partitionKeys);
  };

  // Expected rows after the physical predicate 'c1 > 20'.
  auto expected = makeRowVector(
      {"country", "c0", "c1", "added"},
      {
          makeFlatVector<std::string>({"US", "US", "US"}),
          makeFlatVector<int64_t>({3, 4, 5}),
          makeFlatVector<int64_t>({30, 40, 50}),
          makeNullConstant(TypeKind::BIGINT, 3),
      });

  // The partition value fails the filter, so the split holds no matching row
  // and none of its data pages are read.
  auto rejectedPlan = scan({"country = 'CA'", "c1 > 20"});
  auto task = AssertQueryBuilder(rejectedPlan)
                  .splits(makeSplits())
                  .assertEmptyResults();
  const auto scanStats =
      PlanNodeStats::extract(task->taskStats(), rejectedPlan->id());
  EXPECT_EQ(scanStats.rawInputRows, 0);

  // A rejected split counts as skipped rather than processed.
  EXPECT_EQ(scanStats.customSum("skippedSplits"), 1);
  EXPECT_FALSE(scanStats.hasCustomStat("processedSplits"));

  // A column missing from the file is NULL for every row of the split.
  AssertQueryBuilder(scan({"added IS NULL", "c1 > 20"}))
      .splits(makeSplits())
      .assertResults({expected});

  // A NULL that passes only because the filter admits NULLs passes for the
  // whole split too, so the split is read rather than skipped and every row
  // survives. Stands for 'added BETWEEN 5 AND 10 OR added IS NULL', which the
  // SQL parser does not reduce to a subfield filter.
  common::SubfieldFilters nullAllowedFilters;
  nullAllowedFilters[common::Subfield("added")] =
      std::make_unique<common::BigintRange>(5, 10, /*nullAllowed=*/true);
  auto nullAllowedPlan = PlanBuilder(pool())
                             .startTableScan()
                             .connectorId(kCudfIcebergConnectorId)
                             .outputType(tableType)
                             .dataColumns(tableType)
                             .assignments(assignments)
                             .subfieldFiltersMap(nullAllowedFilters)
                             .endTableScan()
                             .planNode();
  auto allRows = makeRowVector(
      {"country", "c0", "c1", "added"},
      {
          makeFlatVector<std::string>({"US", "US", "US", "US", "US"}),
          makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
          makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
          makeNullConstant(TypeKind::BIGINT, 5),
      });
  auto nullAllowedTask = AssertQueryBuilder(nullAllowedPlan)
                             .splits(makeSplits())
                             .assertResults({allRows});
  const auto nullAllowedStats = PlanNodeStats::extract(
      nullAllowedTask->taskStats(), nullAllowedPlan->id());
  EXPECT_EQ(nullAllowedStats.customSum("processedSplits"), 1);
  EXPECT_FALSE(nullAllowedStats.hasCustomStat("skippedSplits"));

  // An IN-list folds as well, though it reaches the filter as a disjunction
  // over several references to the same column.
  AssertQueryBuilder(scan({"country IN ('CA', 'MX')", "c1 > 20"}))
      .splits(makeSplits())
      .assertEmptyResults();
  AssertQueryBuilder(scan({"country IN ('US', 'MX')", "c1 > 20"}))
      .splits(makeSplits())
      .assertResults({expected});
}

/// A split the filter rejects must neither read a delete file nor validate its
/// metadata.
TEST_F(CudfIcebergReadTest, rejectedSplitReadsNoDeleteFile) {
  auto data = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto tableType = ROW({"country", "c0"}, {VARCHAR(), BIGINT()});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  assignments["c0"] = std::make_shared<HiveColumnHandle>(
      "c0",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT(),
      std::vector<common::Subfield>{});
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"country", "US"}};

  const auto scan = [&](const std::string& filter) {
    return PlanBuilder()
        .startTableScan()
        .connectorId(kCudfIcebergConnectorId)
        .outputType(tableType)
        .dataColumns(tableType)
        .assignments(assignments)
        .subfieldFilter(filter)
        .endTableScan()
        .planNode();
  };

  // Each delete file makes a retained split fail, in the reader it needs or in
  // the metadata it validates, and a rejected split has to reach neither.
  const auto assertRejectedSplitSucceeds =
      [&](const IcebergDeleteFile& deleteFile, const std::string& error) {
        AssertQueryBuilder(scan("country = 'CA'"))
            .splits(makeIcebergSplits(
                dataFile->getPath(), {deleteFile}, partitionKeys))
            .assertEmptyResults();
        VELOX_ASSERT_THROW(
            AssertQueryBuilder(scan("country = 'US'"))
                .splits(makeIcebergSplits(
                    dataFile->getPath(), {deleteFile}, partitionKeys))
                .copyResults(pool()),
            error);
      };

  // A positional delete file whose path does not exist.
  assertRejectedSplitSucceeds(
      IcebergDeleteFile(
          FileContent::kPositionalDeletes,
          TempFilePath::create()->getPath() + ".missing",
          dwio::common::FileFormat::DWRF,
          1,
          1024),
      "No such file or directory");

  // A positional delete file whose position bounds do not decode.
  assertRejectedSplitSucceeds(
      IcebergDeleteFile(
          FileContent::kPositionalDeletes,
          TempFilePath::create()->getPath(),
          dwio::common::FileFormat::DWRF,
          1,
          1024,
          /*equalityFieldIds=*/{},
          /*lowerBounds=*/{},
          /*upperBounds=*/
          {{IcebergMetadataColumn::kPosId,
            encoding::Base64::encode("truncated")}}),
      "Unexpected decoded size for positional delete bound.");

  // An equality delete file keyed on the partition column, which is not stored
  // in the data file.
  assertRejectedSplitSucceeds(
      IcebergDeleteFile(
          FileContent::kEqualityDeletes,
          TempFilePath::create()->getPath(),
          dwio::common::FileFormat::DWRF,
          1,
          1024,
          /*equalityFieldIds=*/{1}),
      "Equality deletes on partition columns or columns missing from the data file are not yet supported: country");
}

/// An injected column folds against the merged subfield filter, not the table
/// handle's own weaker one, which would drop a predicate that still holds.
TEST_F(CudfIcebergReadTest, injectedColumnFoldsAgainstExtractedFilter) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
          makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
      });
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto tableType =
      ROW({"country", "c0", "c1"}, {VARCHAR(), BIGINT(), BIGINT()});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  for (const auto& name : {"c0", "c1"}) {
    assignments[name] = std::make_shared<HiveColumnHandle>(
        name,
        HiveColumnHandle::ColumnType::kRegular,
        BIGINT(),
        BIGINT(),
        std::vector<common::Subfield>{});
  }

  // The remaining filter narrows the IN-list down to 'CA', so a split in the
  // 'US' partition holds no matching row.
  auto plan = PlanBuilder(pool())
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(tableType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .subfieldFilters({"country IN ('US', 'CA')"})
                  .remainingFilter("country = 'CA'")
                  .endTableScan()
                  .planNode();

  std::unordered_map<std::string, std::optional<std::string>> rejected = {
      {"country", "US"}};
  auto task = AssertQueryBuilder(plan)
                  .splits(makeIcebergSplits(dataFile->getPath(), {}, rejected))
                  .assertEmptyResults();
  const auto scanStats = PlanNodeStats::extract(task->taskStats(), plan->id());
  EXPECT_EQ(scanStats.rawInputRows, 0);
  EXPECT_EQ(scanStats.customSum("skippedSplits"), 1);

  // The merged filter accepts this partition, so every row survives.
  std::unordered_map<std::string, std::optional<std::string>> accepted = {
      {"country", "CA"}};
  auto expected = makeRowVector(
      {"country", "c0", "c1"},
      {
          makeFlatVector<std::string>({"CA", "CA", "CA", "CA", "CA"}),
          makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
          makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
      });
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, accepted))
      .assertResults({expected});
}

/// Verifies a deletion vector with an injected-only projection.
TEST_F(CudfIcebergReadTest, deletionVectorWithInjectedOnlyProjection) {
  auto dataFile = TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({10, 20, 30, 40, 50})}));

  auto bitmapData = serializeRoaringBitmapNoRun<int64_t>({0, 2});
  auto dvFile = writeDvFile(bitmapData);
  auto dvDelete = makeDvDeleteFile(dvFile->getPath(), bitmapData.size(), 2);

  auto tableType = ROW({"c0", "country"}, {BIGINT(), VARCHAR()});
  auto outputType = ROW({"country"}, {VARCHAR()});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"country", "US"}};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();
  auto expected = makeRowVector(
      {"country"}, {makeFlatVector<std::string>({"US", "US", "US"})});
  auto task = AssertQueryBuilder(plan)
                  .splits(makeIcebergSplits(
                      dataFile->getPath(), {dvDelete}, partitionKeys))
                  .assertResults({expected});
  assertDeletedRows(task, 2);
}

/// Verifies sub-splits over an all-injected projection.
TEST_F(CudfIcebergReadTest, subSplitAllInjectedProjection) {
  auto firstRowGroup = makeRowVector(
      {"c0"}, {makeFlatVector<int64_t>(10'000, [](vector_size_t row) {
        return (static_cast<int64_t>(row) * 1'000'003) % 10'000'019;
      })});
  auto secondRowGroup = makeRowVector(
      {"c0"},
      {makeFlatVector<int64_t>(
          makeContinuousIncreasingValues(10'000, 10'001))});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), {firstRowGroup, secondRowGroup});

  auto tableType = ROW({"c0", "country"}, {BIGINT(), VARCHAR()});
  auto outputType = ROW({"country"}, {VARCHAR()});
  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"country", "US"}};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  // Without deletes.
  auto expected = makeRowVector(
      {"country"}, {makeFlatVector<std::string>(10'001, [](vector_size_t) {
        return "US";
      })});
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(
          dataFile->getPath(), {}, partitionKeys, /*splitCount=*/2))
      .assertResults({expected});

  // With positional deletes.
  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  2, [&](vector_size_t) { return dataFile->getPath(); }),
              makeFlatVector<int64_t>({0, 10'000}),
          })});
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()));

  auto expectedWithDeletes = makeRowVector(
      {"country"},
      {makeFlatVector<std::string>(9'999, [](vector_size_t) { return "US"; })});
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(
          dataFile->getPath(),
          {deleteFile},
          partitionKeys,
          /*splitCount=*/2))
      .assertResults({expectedWithDeletes});
}

/// A remaining filter on an unprojected column (`c1`) adds `c1` to the
/// projection for post-scan filtering and removal
TEST_F(CudfIcebergReadTest, unprojectedRemainingFilterColumn) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>({10, 20, 30, 40}),
          makeFlatVector<int64_t>({1, 2, 3, 4}),
      });

  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto dataType = ROW({"c0", "c1"}, {BIGINT(), BIGINT()});
  auto outputType = ROW({"c0"}, {BIGINT()});

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(dataType)
                  .remainingFilter("c1 % 2 = 0")
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector(
      {"c0"},
      {
          makeFlatVector<int64_t>({20, 40}),
      });

  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath()))
      .assertResults({expected});
}

/// Remaining filter referencing an injected filter-only partition column and an
/// unprojected file column.
TEST_F(CudfIcebergReadTest, remainingFilterOnInjectedColumn) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>({10, 20, 30, 40}),
          makeFlatVector<int64_t>({1, 2, 3, 4}),
      });

  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto tableType =
      ROW({"c0", "c1", "country"}, {BIGINT(), BIGINT(), VARCHAR()});
  auto outputType = ROW({"c0"}, {BIGINT()});

  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["c0"] = std::make_shared<HiveColumnHandle>(
      "c0",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT(),
      std::vector<common::Subfield>{});
  assignments["c1"] = std::make_shared<HiveColumnHandle>(
      "c1",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT(),
      std::vector<common::Subfield>{});
  assignments["country"] = std::make_shared<HiveColumnHandle>(
      "country",
      HiveColumnHandle::ColumnType::kPartitionKey,
      VARCHAR(),
      VARCHAR(),
      std::vector<common::Subfield>{});

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .remainingFilter("country = 'CA' OR c1 % 2 = 0")
                  .endTableScan()
                  .planNode();

  // Partition 'US': `country = 'CA'` is false, so the filter reduces to
  // `c1 % 2 = 0`, keeping c1={2,4} -> c0={20,40}.
  std::unordered_map<std::string, std::optional<std::string>> usPartition = {
      {"country", "US"}};
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, usPartition))
      .assertResults(
          {makeRowVector({"c0"}, {makeFlatVector<int64_t>({20, 40})})});

  // Partition 'CA': `country = 'CA'` is true for every row, so all rows pass.
  std::unordered_map<std::string, std::optional<std::string>> caPartition = {
      {"country", "CA"}};
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {}, caPartition))
      .assertResults(
          {makeRowVector({"c0"}, {makeFlatVector<int64_t>({10, 20, 30, 40})})});
}

// A timezone-less TIMESTAMP partition value is
// interpreted in the default timezone and converted to UTC when the Hive config
// is true.
TEST_F(CudfIcebergReadTest, timestampPartitionHonorsLocalTimeSetting) {
  auto data = makeRowVector(
      {"c0"},
      {
          makeFlatVector<int64_t>({1, 2, 3}),
      });

  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  auto tableType = ROW({"c0", "pkey"}, {BIGINT(), TIMESTAMP()});

  facebook::velox::connector::ColumnHandleMap assignments;
  assignments["c0"] = std::make_shared<HiveColumnHandle>(
      "c0",
      HiveColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT(),
      std::vector<common::Subfield>{});
  assignments["pkey"] = std::make_shared<HiveColumnHandle>(
      "pkey",
      HiveColumnHandle::ColumnType::kPartitionKey,
      TIMESTAMP(),
      TIMESTAMP(),
      std::vector<common::Subfield>{});

  const std::string partitionValue = "2023-10-14 07:00:00";
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys = {
      {"pkey", partitionValue}};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(tableType)
                  .dataColumns(tableType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  auto utcTimestamp =
      util::fromTimestampString(
          StringView(partitionValue), util::TimestampParseMode::kPrestoCast)
          .value();

  auto localTimestamp = utcTimestamp;
  localTimestamp.toGMT(Timestamp::defaultTimezone());

  auto assertValue = [&](bool readAsLocalTime, Timestamp expectedTimestamp) {
    auto expected = makeRowVector(
        {"c0", "pkey"},
        {
            data->childAt(0),
            makeFlatVector<Timestamp>(
                {expectedTimestamp, expectedTimestamp, expectedTimestamp}),
        });

    AssertQueryBuilder(plan)
        .connectorSessionProperty(
            kCudfIcebergConnectorId,
            facebook::velox::connector::hive::HiveConfig::
                kReadTimestampPartitionValueAsLocalTimeSession,
            readAsLocalTime ? "true" : "false")
        .splits(makeIcebergSplits(dataFile->getPath(), {}, partitionKeys))
        .assertResults({expected});
  };

  // Interpret the partition string as already being in UTC.
  assertValue(false, utcTimestamp);

  // Interpret the partition string as local time and convert it to UTC.
  assertValue(true, localTimestamp);
}

// A TIMESTAMP partition column the split reader injects takes the type the
// reader gives file timestamps, whatever unit cuDF expressions default to, so
// an expression can combine the two.
TEST_F(CudfIcebergReadTest, partitionTimestampMixedWithFileTimestamp) {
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
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), input);
  const auto tableType =
      ROW({"flag", "file_ts", "partition_ts"},
          {BOOLEAN(), TIMESTAMP(), TIMESTAMP()});
  const auto fileValues = makeRowVector({input->childAt(1)});
  const auto caseValues = makeRowVector({makeFlatVector<Timestamp>(
      {Timestamp(1'577'836'800, 0), Timestamp(1'700'000'001, 0)})});

  // The reader's timestamp type is pinned through the session to a unit
  // distinct from both default units below, so each scan proves the column
  // follows the reader rather than a fixed unit. The setting takes the
  // enumerator's integer value.
  const auto readerTimestampType = std::to_string(
      static_cast<int32_t>(cudf::type_id::TIMESTAMP_MICROSECONDS));

  // Projects 'projection' over the file and partition timestamps of a split
  // in the partition 'partitionValue', expecting 'expected'.
  const auto check = [&](const std::string& projection,
                         const std::optional<std::string>& partitionValue,
                         const RowVectorPtr& expected) {
    SCOPED_TRACE(projection);
    auto plan = PlanBuilder()
                    .startTableScan()
                    .connectorId(kCudfIcebergConnectorId)
                    .outputType(tableType)
                    .dataColumns(tableType)
                    .assignments(makeAssignments(tableType, {"partition_ts"}))
                    .endTableScan()
                    .project({projection})
                    .planNode();
    AssertQueryBuilder(plan)
        .connectorSessionProperty(
            kCudfIcebergConnectorId,
            facebook::velox::connector::hive::HiveConfig::
                kReadTimestampPartitionValueAsLocalTimeSession,
            "false")
        .connectorSessionProperty(
            kCudfIcebergConnectorId,
            cudf_velox::connector::hive::CudfHiveConfig::kTimestampTypeSession,
            readerTimestampType)
        .splits(makeIcebergSplits(
            dataFile->getPath(), {}, {{"partition_ts", partitionValue}}))
        .assertResults(expected);
  };

  for (const auto& [unit, label] :
       {std::pair{cudf::type_id::TIMESTAMP_MILLISECONDS, "ms default unit"},
        std::pair{cudf::type_id::TIMESTAMP_NANOSECONDS, "ns default unit"}}) {
    SCOPED_TRACE(label);
    config.timestampUnit = unit;
    check("file_ts", std::nullopt, fileValues);
    check("coalesce(partition_ts, file_ts)", std::nullopt, fileValues);
    check(
        "CASE WHEN flag THEN partition_ts ELSE file_ts END",
        "2020-01-01 00:00:00",
        caseValues);
  }
}

TEST_F(CudfIcebergReadTest, timestampPartitionAndFileFilters) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto data = makeRowVector(
      {"file_ts", "id"},
      {makeFlatVector<Timestamp>(
           {Timestamp(0, 0), Timestamp(0, 500'000), Timestamp(0, 1'500'000)}),
       makeFlatVector<int64_t>({0, 1, 2})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);
  const auto type = ROW(
      {"partition_ts", "file_ts", "id"}, {TIMESTAMP(), TIMESTAMP(), BIGINT()});
  auto plan = PlanBuilder(pool())
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(type)
                  .dataColumns(type)
                  .assignments(makeAssignments(type, {"partition_ts"}))
                  .subfieldFilters(
                      {"partition_ts = timestamp '2020-01-01 00:00:00'",
                       "file_ts > timestamp '1970-01-01 00:00:00'"})
                  .endTableScan()
                  .planNode();
  auto splits = makeIcebergSplits(
      dataFile->getPath(), {}, {{"partition_ts", "2019-01-01 00:00:00"}});
  auto matching = makeIcebergSplits(
      dataFile->getPath(), {}, {{"partition_ts", "2020-01-01 00:00:00"}});
  splits.insert(splits.end(), matching.begin(), matching.end());
  auto expected = makeRowVector(
      {"partition_ts", "file_ts", "id"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'577'836'800, 0), Timestamp(1'577'836'800, 0)}),
       makeFlatVector<Timestamp>({Timestamp(0, 0), Timestamp(0, 1'000'000)}),
       makeFlatVector<int64_t>({1, 2})});
  auto task =
      AssertQueryBuilder(plan)
          .maxDrivers(1)
          .connectorSessionProperty(
              kCudfIcebergConnectorId,
              facebook::velox::connector::hive::HiveConfig::
                  kReadTimestampPartitionValueAsLocalTimeSession,
              "false")
          .connectorSessionProperty(
              kCudfIcebergConnectorId,
              cudf_velox::connector::hive::CudfHiveConfig::
                  kTimestampTypeSession,
              std::to_string(
                  static_cast<int>(cudf::type_id::TIMESTAMP_MILLISECONDS)))
          .splits(splits)
          .assertResults(expected);
  EXPECT_TRUE(toPlanStats(task->taskStats())
                  .at(plan->id())
                  .operatorStats.contains("CudfToVelox"));
}

TEST_F(CudfIcebergReadTest, timestampFilterWithEqualityDelete) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto data = makeRowVector(
      {"ts", "id"},
      {makeFlatVector<Timestamp>(
           {Timestamp(0, 500'000), Timestamp(0, 1'500'000), Timestamp(0, 0)}),
       makeFlatVector<int64_t>({0, 1, 2})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);
  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  auto deletePath = TempFilePath::create();
  writeToFile(
      deletePath->getPath(),
      makeRowVector({"ts"}, {makeFlatVector<Timestamp>({Timestamp(0, 0)})}));
  IcebergDeleteFile deleteFile(
      FileContent::kEqualityDeletes,
      deletePath->getPath(),
      dwio::common::FileFormat::PARQUET,
      1,
      getFileSize(deletePath->getPath()),
      /*equalityFieldIds=*/{1});
  for (const auto* bound : {"1970-01-01 00:00:00", "1970-01-01 00:00:00.001"}) {
    auto plan = PlanBuilder(pool())
                    .startTableScan()
                    .connectorId(kCudfIcebergConnectorId)
                    .outputType(data->rowType())
                    .dataColumns(data->rowType())
                    .subfieldFilter(fmt::format("ts > timestamp '{}'", bound))
                    .endTableScan()
                    .planNode();
    AssertQueryBuilder(plan)
        .connectorSessionProperty(
            kCudfIcebergConnectorId,
            cudf_velox::connector::hive::CudfHiveConfig::kTimestampTypeSession,
            std::to_string(
                static_cast<int>(cudf::type_id::TIMESTAMP_MILLISECONDS)))
        .splits(makeIcebergSplits(dataFile->getPath(), {deleteFile}))
        .assertResults(makeRowVector(
            {"ts", "id"},
            {makeFlatVector<Timestamp>({Timestamp(0, 1'000'000)}),
             makeFlatVector<int64_t>({1})}));
  }
}

// The Iceberg connector shares the Hive data source's support check, so a
// remaining filter that casts from VARCHAR stays on the CPU data source.
TEST_F(CudfIcebergReadTest, remainingFilterCastFromVarchar) {
  // The GPU cast from VARCHAR follows Presto's rules and is on in a session
  // with the Presto functions registered.
  cudf_velox::registerPrestoFunctions(
      cudf_velox::CudfConfig::getInstance().functionNamePrefix);
  // The CPU data source reads Parquet through the Velox reader, which the
  // other tests in this suite do not need.
  parquet::registerParquetReaderFactory();
  SCOPE_EXIT {
    parquet::unregisterParquetReaderFactory();
  };

  auto rowType = ROW({{"c0", VARCHAR()}, {"c1", BIGINT()}});
  const auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<std::string>({"1.5", "x", "inf"}),
       makeFlatVector<int64_t>({1, 2, 3})});

  auto testFilter =
      [&](const std::string& filter,
          const std::unordered_map<std::string, std::string>& sessionConfig,
          const RowVectorPtr& expected,
          bool expectCudfScan) {
        SCOPED_TRACE(filter);

        // The CPU Iceberg data source requires an IcebergTableHandle.
        auto plan = IcebergPlanBuilder()
                        .startTableScan(kCudfIcebergConnectorId)
                        .outputType(rowType)
                        .dataColumns(rowType)
                        .remainingFilter(filter)
                        .endTableScan()
                        .planNode();

        // A file no earlier scan read, since only a read from storage reports
        // kDwioStorageReadBytes.
        const auto dataFile = TempFilePath::create();
        writeToFile(dataFile->getPath(), data);

        auto task = AssertQueryBuilder(plan)
                        .config(CudfConfig::kCudfEnabled, true)
                        .configs(sessionConfig)
                        .splits(makeIcebergSplits(dataFile->getPath()))
                        .assertResults(expected);

        // The adapter adds a CudfToVelox operator after a GPU scan, and only
        // the cuDF data source reports kDwioStorageReadBytes, so the two show
        // that the adapter and the connector agree.
        const auto scanStats =
            PlanNodeStats::extract(task->taskStats(), plan->id());
        EXPECT_EQ(
            scanStats.operatorStats.count("CudfToVelox") > 0, expectCudfScan);
        EXPECT_EQ(
            scanStats.hasCustomStat(
                cudf_velox::connector::hive::CudfHiveDataSource::
                    kDwioStorageReadBytes),
            expectCudfScan);
      };

  const std::string tryCastFilter = "try_cast(c0 as double) > 1.0";
  testFilter(
      tryCastFilter,
      {},
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<std::string>({"1.5"}), makeFlatVector<int64_t>({1})}),
      false);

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

  // A filter without a cast from VARCHAR keeps the scan on the GPU.
  testFilter(
      "c1 % 2 = 1",
      {},
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<std::string>({"1.5", "inf"}),
           makeFlatVector<int64_t>({1, 3})}),
      true);
}

/// A remaining filter is allowed with positional deletes
TEST_F(CudfIcebergReadTest, remainingFilterAndPositionalDeletes) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>({10, 20, 30, 40}),
          makeFlatVector<int64_t>({1, 2, 3, 4}),
      });

  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  // Positional delete file removing row 1 (c0=20, c1=2).
  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto deleteVector = makeRowVector(
      {pathColumn->name, posColumn->name},
      {
          makeFlatVector<std::string>(
              1, [&](vector_size_t) { return dataFile->getPath(); }),
          makeFlatVector<int64_t>({1}),
      });
  writeDeleteFile(
      DeleteFileFormat::DWRF, deleteFilePath->getPath(), {deleteVector});

  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      1,
      getFileSize(deleteFilePath->getPath()));

  auto dataType = ROW({"c0", "c1"}, {BIGINT(), BIGINT()});
  auto outputType = ROW({"c0"}, {BIGINT()});

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(dataType)
                  .remainingFilter("c1 % 2 = 0")
                  .endTableScan()
                  .planNode();

  // Row 1 (c1=2) is deleted; of the remaining c1={1,3,4}, `c1 % 2 = 0` keeps
  // c1=4, i.e. c0=40.
  auto expected = makeRowVector(
      {"c0"},
      {
          makeFlatVector<int64_t>({40}),
      });

  auto task = AssertQueryBuilder(plan)
                  .splits(makeIcebergSplits(dataFile->getPath(), {deleteFile}))
                  .assertResults({expected});
  assertDeletedRows(task, 1);
}

// Subfield filter (no injection) and positional deletes. Filter is not
// deferred.
TEST_F(CudfIcebergReadTest, subfieldFilterWithPositionalDeletes) {
  auto data = makeRowVector({makeFlatVector<int64_t>({10, 20, 30, 40})});
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), data);

  // Positional delete file removing (c0=10) and (c0=30).
  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto deleteVector = makeRowVector(
      {pathColumn->name, posColumn->name},
      {
          makeFlatVector<std::string>(
              2, [&](vector_size_t) { return dataFile->getPath(); }),
          makeFlatVector<int64_t>({0, 2}),
      });
  writeDeleteFile(
      DeleteFileFormat::DWRF, deleteFilePath->getPath(), {deleteVector});

  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()));

  // The pushed-down filter keeps gapped file rows {0, 2, 3}. Positional
  // deletes remove rows 0 and 2, leaving c0=40.
  auto dataType = ROW({"c0"}, {BIGINT()});
  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(dataType)
                  .dataColumns(dataType)
                  .subfieldFilter("c0 != 20")
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int64_t>({40})});

  auto task = AssertQueryBuilder(plan)
                  .splits(makeIcebergSplits(dataFile->getPath(), {deleteFile}))
                  .assertResults({expected});
  assertDeletedRows(task, 2);
}

TEST_F(CudfIcebergReadTest, singleBaseFileSinglePositionalDeleteFile) {
  assertSingleBaseFileSingleDeleteFile({{0, 1, 2, 3}});
  assertSingleBaseFileSingleDeleteFile({{0, 9999, 10000, 19999}});
  assertSingleBaseFileSingleDeleteFile({{10000, 10002, 19999}});
  assertSingleBaseFileSingleDeleteFile({makeRandomIncreasingValues(0, 20000)});
  assertSingleBaseFileSingleDeleteFile({});
  assertSingleBaseFileSingleDeleteFile(
      {makeContinuousIncreasingValues(0, 20000)});
  assertSingleBaseFileSingleDeleteFile({{20000, 29999}});
}

TEST_F(CudfIcebergReadTest, multipleBaseFilesSinglePositionalDeleteFile) {
  assertMultipleBaseFileSingleDeleteFile({0, 1, 2, 3});
  assertMultipleBaseFileSingleDeleteFile({0, 9999, 10000, 19999});
  assertMultipleBaseFileSingleDeleteFile({10000, 10002, 19999});
  assertMultipleBaseFileSingleDeleteFile({10000, 10002, 19999});
  assertMultipleBaseFileSingleDeleteFile(
      makeRandomIncreasingValues(0, rowCount));
  assertMultipleBaseFileSingleDeleteFile({});
  assertMultipleBaseFileSingleDeleteFile(
      makeContinuousIncreasingValues(0, rowCount));
}

TEST_F(CudfIcebergReadTest, singleBaseFileMultiplePositionalDeleteFiles) {
  assertSingleBaseFileMultipleDeleteFiles({{1}, {2}, {3}, {4}});
  assertSingleBaseFileMultipleDeleteFiles({{0}, {9999}, {10000}, {19999}});
  assertSingleBaseFileMultipleDeleteFiles({{500, 21000}});
  assertSingleBaseFileMultipleDeleteFiles(
      {makeRandomIncreasingValues(0, 10000),
       makeRandomIncreasingValues(10000, 20000),
       makeRandomIncreasingValues(5000, 15000)});
  assertSingleBaseFileMultipleDeleteFiles(
      {makeContinuousIncreasingValues(0, 10000),
       makeContinuousIncreasingValues(10000, 20000)});
  assertSingleBaseFileMultipleDeleteFiles(
      {makeContinuousIncreasingValues(0, 10000),
       makeContinuousIncreasingValues(10000, 20000),
       makeRandomIncreasingValues(5000, 15000)});
  assertSingleBaseFileMultipleDeleteFiles(
      {makeContinuousIncreasingValues(0, 20000),
       makeContinuousIncreasingValues(0, 20000)});
  assertSingleBaseFileMultipleDeleteFiles(
      {makeRandomIncreasingValues(0, 20000),
       {},
       makeRandomIncreasingValues(5000, 15000)});
  assertSingleBaseFileMultipleDeleteFiles({{}, {}});
}

TEST_F(CudfIcebergReadTest, multipleBaseFileMultiplePositionalDeleteFiles) {
  std::map<std::string, std::vector<int64_t>> rowGroupSizesForFiles;
  std::unordered_map<
      std::string,
      std::multimap<std::string, std::vector<int64_t>>>
      deleteFilesForBaseDatafiles;

  rowGroupSizesForFiles["data_file_1"] = {100, 85};
  rowGroupSizesForFiles["data_file_2"] = {99, 1};

  deleteFilesForBaseDatafiles["delete_file_1"] = {{"data_file_1", {0, 1, 99}}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);

  deleteFilesForBaseDatafiles["delete_file_1"] = {
      {"data_file_1", {100, 101, 184}}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);

  deleteFilesForBaseDatafiles["delete_file_1"] = {
      {"data_file_1", makeRandomIncreasingValues(0, 185)}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);

  deleteFilesForBaseDatafiles["delete_file_1"] = {
      {"data_file_1", makeContinuousIncreasingValues(0, 185)}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);

  deleteFilesForBaseDatafiles["delete_file_1"] = {
      {"data_file_1", makeRandomIncreasingValues(186, 300)}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);

  deleteFilesForBaseDatafiles.clear();
  deleteFilesForBaseDatafiles["delete_file_1"] = {
      {"data_file_1", {0, 100, 102, 184}}, {"data_file_2", {1, 98, 99}}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);

  deleteFilesForBaseDatafiles.clear();
  deleteFilesForBaseDatafiles["delete_file_1"] = {
      {"data_file_1", {0, 1, 2, 3}},
      {"data_file_1", {1, 2, 3, 4}},
      {"data_file_1", makeRandomIncreasingValues(0, 185)},
      {"data_file_2", {1, 3, 5, 7}},
      {"data_file_2", makeRandomIncreasingValues(0, 100)}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);

  deleteFilesForBaseDatafiles.clear();
  deleteFilesForBaseDatafiles["delete_file_1"] = {
      {"data_file_1", {0, 1, 2, 3}}, {"data_file_2", {1, 3, 5, 7}}};
  deleteFilesForBaseDatafiles["delete_file_2"] = {
      {"data_file_1", {1, 2, 3, 4}},
      {"data_file_1", {98, 99, 100, 101, 184}},
      {"data_file_2", {3, 5, 7, 9}},
      {"data_file_2", {98, 99, 100}}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);

  deleteFilesForBaseDatafiles.clear();
  deleteFilesForBaseDatafiles["delete_file_1"] = {
      {"data_file_1", makeRandomIncreasingValues(0, 185)},
      {"data_file_2", makeRandomIncreasingValues(0, 100)}};
  deleteFilesForBaseDatafiles["delete_file_2"] = {
      {"data_file_1", makeRandomIncreasingValues(10, 120)},
      {"data_file_2", makeRandomIncreasingValues(50, 100)}};
  assertPositionalDeletes(rowGroupSizesForFiles, deleteFilesForBaseDatafiles);
}

TEST_F(CudfIcebergReadTest, positionalDeletesMultipleSplits) {
  assertMultipleSplits({1, 2, 3, 4}, 10, 5);
  assertMultipleSplits({1, 2, 3, 4}, 10, 0);
  assertMultipleSplits({1, 2, 3, 4}, 10, 10);
  assertMultipleSplits({0, 9999, 10000, 19999}, 10, 3);
  assertMultipleSplits(makeRandomIncreasingValues(0, 20000), 10, 3);
  assertMultipleSplits(makeContinuousIncreasingValues(0, 20000), 10, 3);
  assertMultipleSplits({}, 10, 3);

  assertMultipleSplits({1, 2, 3, 4}, 10, 5, 30000, 3);
  assertPositionalDeletes(
      {
          {"data_file_0", {500}},
          {"data_file_1", {10000, 10000}},
          {"data_file_2", {500}},
      },
      {{"delete_file_1",
        {{"data_file_1", makeRandomIncreasingValues(0, 20000)}}}},
      0,
      3);

  assertMultipleSplits({1000, 9000, 20000}, 1, 0, 20000, 3);
}

// Applies positional deletes to a nonzero sub-split by absolute file row.
TEST_F(CudfIcebergReadTest, subSplitPositionalDeletes) {
  // Two row groups: (rows 0..89) and (rows 90..99).
  auto dataFile = TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      {makeRowVector(
           {makeFlatVector<int64_t>(makeContinuousIncreasingValues(0, 90))}),
       makeRowVector({makeFlatVector<int64_t>(
           makeContinuousIncreasingValues(90, 100))})});

  // Rows 0, 1, and 2 are outside the selected split; row 95 is inside it.
  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  4, [&](vector_size_t) { return dataFile->getPath(); }),
              makeFlatVector<int64_t>({0, 1, 2, 95}),
          })});
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      4,
      getFileSize(deleteFilePath->getPath()));

  const auto encodePositionBound = [](uint64_t position) {
    const auto littleEndianPosition = folly::Endian::little(position);
    return encoding::Base64::encode(
        std::string_view(
            reinterpret_cast<const char*>(&littleEndianPosition),
            sizeof(littleEndianPosition)));
  };
  auto beforeSplitDeleteFilePath = TempFilePath::create();
  IcebergDeleteFile beforeSplitDeleteFile(
      FileContent::kPositionalDeletes,
      beforeSplitDeleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      1,
      0,
      {},
      {},
      {{posColumn->id, encodePositionBound(2)}});
  auto afterSplitDeleteFilePath = TempFilePath::create();
  IcebergDeleteFile afterSplitDeleteFile(
      FileContent::kPositionalDeletes,
      afterSplitDeleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      1,
      0,
      {},
      {{posColumn->id, encodePositionBound(100)}},
      {});

  // Use only the second sub-split (start != 0), which reads the trailing row
  // group (file rows 90..99).
  auto splits = makeIcebergSplits(
      dataFile->getPath(),
      {deleteFile, beforeSplitDeleteFile, afterSplitDeleteFile},
      {},
      /*splitCount=*/2);
  ASSERT_EQ(splits.size(), 2);
  std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
      secondSplit = {splits.back()};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(ROW({"c0"}, {BIGINT()}))
                  .endTableScan()
                  .planNode();
  auto expected = makeRowVector(
      {makeFlatVector<int64_t>({90, 91, 92, 93, 94, 96, 97, 98, 99})});
  AssertQueryBuilder(plan).splits(secondSplit).assertResults({expected});
}

// Applies a deletion vector to filtered rows in a nonzero sub-split.
TEST_F(CudfIcebergReadTest, deletionVectorWithFilteredSubSplit) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto dataFile = TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      {
          makeRowVector({makeFlatVector<int64_t>(
              90, [](vector_size_t row) { return row; })}),
          makeRowVector({makeFlatVector<int64_t>(
              10, [](vector_size_t row) { return row + 90; })}),
      });

  auto bitmapData = serializeRoaringBitmapNoRun<int64_t>({95});
  auto dvFile = writeDvFile(bitmapData);
  auto dvDelete = makeDvDeleteFile(dvFile->getPath(), bitmapData.size(), 1);
  auto splits =
      makeIcebergSplits(dataFile->getPath(), {dvDelete}, {}, /*splitCount=*/2);
  ASSERT_EQ(splits.size(), 2);
  std::vector<std::shared_ptr<::facebook::velox::connector::ConnectorSplit>>
      secondSplit = {splits.back()};

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .subfieldFilter("c0 != 92")
                  .endTableScan()
                  .planNode();
  auto expected = makeRowVector(
      {makeFlatVector<int64_t>({90, 91, 93, 94, 96, 97, 98, 99})});
  auto task =
      AssertQueryBuilder(plan).splits(secondSplit).assertResults({expected});
  assertDeletedRows(task, 1);
}

// Verifies positional deletes with a row-group filter.
TEST_F(CudfIcebergReadTest, positionalDeleteFileWithRowGroupFilter) {
  auto dataFile = TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      {
          makeRowVector(
              {"id"},
              {makeFlatVector<int64_t>(
                  makeContinuousIncreasingValues(100, 200))}),
          makeRowVector(
              {"id"},
              {makeFlatVector<int64_t>(
                  makeContinuousIncreasingValues(0, 100))}),
          makeRowVector(
              {"id"},
              {makeFlatVector<int64_t>(
                  makeContinuousIncreasingValues(200, 300))}),
      });
  const auto& path = dataFile->getPath();

  const int32_t deletedPositionSize = 100;
  std::vector<int64_t> deletePositions(deletedPositionSize);
  std::iota(deletePositions.begin(), deletePositions.end(), 100);

  auto deleteFilePath = TempFilePath::create();
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  deletedPositionSize, [&](vector_size_t) { return path; }),
              makeFlatVector<int64_t>(deletePositions),
          })});
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      deletedPositionSize,
      getFileSize(deleteFilePath->getPath()));

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(ROW({"id"}, {BIGINT()}))
                  .remainingFilter("id >= 100")
                  .endTableScan()
                  .planNode();
  assertQuery(
      plan,
      makeIcebergSplits(path, {deleteFile}),
      "SELECT i AS id FROM range(100, 300) AS t(i)",
      0);
}

TEST_F(CudfIcebergReadTest, positionalDeleteSequenceNumberApplied) {
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto rowType = ROW({"c0"}, {BIGINT()});

  auto dataFilePath = TempFilePath::create();
  writeToFile(
      dataFilePath->getPath(),
      {makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})})});

  auto deleteFilePath = TempFilePath::create();
  auto baseFilePath = dataFilePath->getPath();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  2, [&](vector_size_t) { return baseFilePath; }),
              makeFlatVector<int64_t>({1, 3}),
          })});

  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()),
      {},
      {},
      {},
      /*dataSequenceNumber=*/10);

  auto splits = makeIcebergSplits(
      baseFilePath,
      {deleteFile},
      {},
      1,
      /*dataSequenceNumber=*/5);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int64_t>({0, 2, 4})});
  AssertQueryBuilder(plan).splits(splits).assertResults({expected});
}

TEST_F(CudfIcebergReadTest, positionalDeleteSequenceNumberSkipped) {
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto rowType = ROW({"c0"}, {BIGINT()});

  auto dataFilePath = TempFilePath::create();
  writeToFile(
      dataFilePath->getPath(),
      {makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})})});

  auto deleteFilePath = TempFilePath::create();
  auto baseFilePath = dataFilePath->getPath();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  2, [&](vector_size_t) { return baseFilePath; }),
              makeFlatVector<int64_t>({1, 3}),
          })});

  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()),
      {},
      {},
      {},
      /*dataSequenceNumber=*/5);

  auto splits = makeIcebergSplits(
      baseFilePath,
      {deleteFile},
      {},
      1,
      /*dataSequenceNumber=*/10);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})});
  AssertQueryBuilder(plan).splits(splits).assertResults({expected});
}

// Subfield filter + positional delete skipped by sequence-number resolution:
// no delete readers remain, so the filter can still be pushed into parquet.
TEST_F(CudfIcebergReadTest, subfieldFilterWithSkippedPositionalDelete) {
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto rowType = ROW({"c0"}, {BIGINT()});

  auto dataFilePath = TempFilePath::create();
  writeToFile(
      dataFilePath->getPath(),
      {makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})})});

  auto deleteFilePath = TempFilePath::create();
  auto baseFilePath = dataFilePath->getPath();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  2, [&](vector_size_t) { return baseFilePath; }),
              makeFlatVector<int64_t>({1, 3}),
          })});

  // Positional delete with dataSequenceNumber (5) < the data file's sequence
  // number (10), so it is skipped by sequence-number resolution.
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()),
      {},
      {},
      {},
      /*dataSequenceNumber=*/5);

  auto splits = makeIcebergSplits(
      baseFilePath,
      {deleteFile},
      {},
      1,
      /*dataSequenceNumber=*/10);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .subfieldFilter("c0 < 4")
                  .endTableScan()
                  .planNode();

  // The delete is skipped, so `c0 < 4` simply keeps {0, 1, 2, 3}.
  auto expected = makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3})});
  AssertQueryBuilder(plan).splits(splits).assertResults({expected});
}

// Subfield filter + positional delete for a different data file.
TEST_F(
    CudfIcebergReadTest,
    subfieldFilterWithPositionalDeleteForDifferentFile) {
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto rowType = ROW({"c0"}, {BIGINT()});

  auto dataFilePath = TempFilePath::create();
  writeToFile(
      dataFilePath->getPath(),
      {makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})})});

  auto baseFilePath = dataFilePath->getPath();
  auto otherDataFilePath = TempFilePath::create();

  // The delete file's positions reference a different data file, so its
  // file_path column statistics exclude `baseFilePath` and `testFilters` prunes
  // the reader during construction.
  auto deleteFilePath = TempFilePath::create();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  2,
                  [&](vector_size_t) { return otherDataFilePath->getPath(); }),
              makeFlatVector<int64_t>({1, 3}),
          })});

  // Equal sequence numbers make the positional delete applicable, ensuring it
  // reaches file-path pruning inside `PositionalDeleteFileReader`.
  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()),
      {},
      {},
      {},
      /*dataSequenceNumber=*/10);

  auto splits = makeIcebergSplits(
      baseFilePath,
      {deleteFile},
      {},
      1,
      /*dataSequenceNumber=*/10);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .subfieldFilter("c0 < 4")
                  .endTableScan()
                  .planNode();

  // The positional delete file contains no entries for this data file, so
  // `c0 < 4` simply keeps {0, 1, 2, 3}.
  auto expected = makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3})});
  AssertQueryBuilder(plan).splits(splits).assertResults({expected});
}

TEST_F(CudfIcebergReadTest, positionalDeleteSequenceNumberEqualApplied) {
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto rowType = ROW({"c0"}, {BIGINT()});

  auto dataFilePath = TempFilePath::create();
  writeToFile(
      dataFilePath->getPath(),
      {makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})})});

  auto deleteFilePath = TempFilePath::create();
  auto baseFilePath = dataFilePath->getPath();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  2, [&](vector_size_t) { return baseFilePath; }),
              makeFlatVector<int64_t>({1, 3}),
          })});

  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()),
      {},
      {},
      {},
      /*dataSequenceNumber=*/5);

  auto splits = makeIcebergSplits(
      baseFilePath,
      {deleteFile},
      {},
      1,
      /*dataSequenceNumber=*/5);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int64_t>({0, 2, 4})});
  AssertQueryBuilder(plan).splits(splits).assertResults({expected});
}

TEST_F(CudfIcebergReadTest, positionalDeleteSequenceNumberZeroDisablesFilter) {
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto rowType = ROW({"c0"}, {BIGINT()});

  auto dataFilePath = TempFilePath::create();
  writeToFile(
      dataFilePath->getPath(),
      {makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})})});

  auto deleteFilePath = TempFilePath::create();
  auto baseFilePath = dataFilePath->getPath();
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      deleteFilePath->getPath(),
      {makeRowVector(
          {pathColumn->name, posColumn->name},
          {
              makeFlatVector<std::string>(
                  2, [&](vector_size_t) { return baseFilePath; }),
              makeFlatVector<int64_t>({1, 3}),
          })});

  IcebergDeleteFile deleteFile(
      FileContent::kPositionalDeletes,
      deleteFilePath->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(deleteFilePath->getPath()),
      {},
      {},
      {},
      /*dataSequenceNumber=*/0);

  auto splits = makeIcebergSplits(
      baseFilePath,
      {deleteFile},
      {},
      1,
      /*dataSequenceNumber=*/100);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(rowType)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int64_t>({0, 2, 4})});
  AssertQueryBuilder(plan).splits(splits).assertResults({expected});
}

/// Edge-case tests from Sirius project

/// Combined positional + equality deletes on the same data file.
/// Verifies that positional deletes (position-based) and equality deletes
/// (value-based) compose correctly when applied sequentially.
TEST_F(CudfIcebergReadTest, combinedPositionalAndEqualityDeletes) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), BIGINT()});

  auto baseData = makeRowVector({
      makeFlatVector<int64_t>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}),
      makeFlatVector<int64_t>({10, 11, 12, 13, 14, 15, 16, 17, 18, 19}),
  });
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), baseData);

  // Positional delete: remove rows at positions 1 and 3 (c0=1, c0=3)
  auto pathColumn = IcebergMetadataColumn::icebergDeleteFilePathColumn();
  auto posColumn = IcebergMetadataColumn::icebergDeletePosColumn();
  auto posDeleteFile = TempFilePath::create();
  auto filePathVec = makeFlatVector<std::string>(
      2, [&](vector_size_t) { return dataFile->getPath(); });
  auto posVec = makeFlatVector<int64_t>({1, 3});
  auto posDeleteVector =
      makeRowVector({pathColumn->name, posColumn->name}, {filePathVec, posVec});
  writeDeleteFile(
      DeleteFileFormat::DWRF,
      posDeleteFile->getPath(),
      std::vector<RowVectorPtr>{posDeleteVector});

  IcebergDeleteFile posIcebergDelete(
      FileContent::kPositionalDeletes,
      posDeleteFile->getPath(),
      dwio::common::FileFormat::DWRF,
      2,
      getFileSize(posDeleteFile->getPath()));

  auto eqDeleteData = makeRowVector({
      makeFlatVector<int64_t>({3, 5, 7}),
  });
  auto eqDeleteFile = TempFilePath::create();
  writeDeleteFile(
      DeleteFileFormat::PARQUET, eqDeleteFile->getPath(), {eqDeleteData});

  IcebergDeleteFile eqIcebergDelete(
      FileContent::kEqualityDeletes,
      eqDeleteFile->getPath(),
      dwio::common::FileFormat::PARQUET,
      3,
      getFileSize(eqDeleteFile->getPath()),
      /*equalityFieldIds=*/{1});

  auto bitmapData = serializeRoaringBitmapNoRun<int64_t>({1, 5, 9});
  auto dvFile = writeDvFile(bitmapData);
  auto dvDelete = makeDvDeleteFile(dvFile->getPath(), bitmapData.size(), 3);

  for (bool countOnly : {false, true}) {
    SCOPED_TRACE(countOnly);
    for (bool filter : {false, true}) {
      SCOPED_TRACE(filter);
      auto builder = PlanBuilder();
      builder.startTableScan()
          .connectorId(kCudfIcebergConnectorId)
          .outputType(countOnly ? ROW({}, {}) : rowType)
          .dataColumns(rowType)
          .subfieldFilters(
              filter ? std::vector<std::string>{"c0 < 9"}
                     : std::vector<std::string>{})
          .endTableScan();
      if (countOnly) {
        builder.singleAggregation({}, {"count(1)"});
      }
      auto expected = countOnly
          ? makeRowVector({makeFlatVector<int64_t>({5})})
          : makeRowVector({
                makeFlatVector<int64_t>({0, 2, 4, 6, 8}),
                makeFlatVector<int64_t>({10, 12, 14, 16, 18}),
            });
      auto task = AssertQueryBuilder(builder.planNode())
                      .splits(makeIcebergSplits(
                          dataFile->getPath(),
                          {posIcebergDelete, eqIcebergDelete, dvDelete}))
                      .assertResults({expected});
      assertDeletedRows(task, filter ? 4 : 5);
    }
  }
}

/// Non-projected equality delete key column.
/// Query selects only c1, but equality delete key is c0.
/// The reader must force-project c0 for filtering then strip it from output.
TEST_F(CudfIcebergReadTest, nonProjectedDeleteKeyColumn) {
  auto fullType = ROW({"c0", "c1"}, {BIGINT(), BIGINT()});
  auto outputType = ROW({"c1"}, {BIGINT()});

  auto baseData = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
      makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
  });
  auto dataFile = TempFilePath::create();
  writeToFile(dataFile->getPath(), baseData);

  // Equality delete on c0 (NOT in the output projection)
  auto eqDeleteData = makeRowVector({
      makeFlatVector<int64_t>({2, 4}),
  });
  auto eqDeleteFile = TempFilePath::create();
  writeDeleteFile(
      DeleteFileFormat::PARQUET, eqDeleteFile->getPath(), {eqDeleteData});

  IcebergDeleteFile eqIcebergDelete(
      FileContent::kEqualityDeletes,
      eqDeleteFile->getPath(),
      dwio::common::FileFormat::PARQUET,
      2,
      getFileSize(eqDeleteFile->getPath()),
      /*equalityFieldIds=*/{1});

  auto splits = makeIcebergSplits(dataFile->getPath(), {eqIcebergDelete});

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(outputType)
                  .dataColumns(fullType)
                  .endTableScan()
                  .planNode();

  auto result = AssertQueryBuilder(plan).splits(splits).copyResults(pool());

  // c0=2,4 deleted -> c1=20,40 removed
  auto expected = makeRowVector({
      makeFlatVector<int64_t>({10, 30, 50}),
  });

  assertEqualResults({expected}, {result});
}

TEST_F(CudfIcebergReadTest, normalizeHiddenDecimalEqualityKey) {
  auto data = makeRowVector(
      {"price", "id"},
      {makeNullableFlatVector<int64_t>(
           {100, -500, std::nullopt, -700}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3, 4})});
  auto dataFile = TempFilePath::create();
  writeCompactDecimalParquet(dataFile->getPath(), data);
  auto deletePath = TempFilePath::create();
  auto keys = makeRowVector(
      {"price"},
      {makeNullableFlatVector<int64_t>({-500, std::nullopt}, DECIMAL(5, 2))});
  writeDeleteFile(DeleteFileFormat::PARQUET, deletePath->getPath(), {keys});
  IcebergDeleteFile deleteFile(
      FileContent::kEqualityDeletes,
      deletePath->getPath(),
      dwio::common::FileFormat::PARQUET,
      2,
      getFileSize(deletePath->getPath()),
      /*equalityFieldIds=*/{1});
  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(ROW("id", BIGINT()))
                  .dataColumns(data->rowType())
                  .endTableScan()
                  .planNode();
  auto expected = makeRowVector({"id"}, {makeFlatVector<int64_t>({1, 4})});
  AssertQueryBuilder(plan)
      .splits(makeIcebergSplits(dataFile->getPath(), {deleteFile}))
      .assertResults({expected});
}

/// Insert-delete-insert interleaving: data written after a delete (higher
/// sequence number) should NOT be affected by that delete.
TEST_F(CudfIcebergReadTest, insertDeleteInsertInterleaving) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), BIGINT()});

  // File 1: original data (seq=1)
  auto data1 = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<int64_t>({10, 20, 30}),
  });
  auto dataFile1 = TempFilePath::create();
  writeToFile(dataFile1->getPath(), data1);

  // File 2: data written AFTER the delete (seq=3)
  auto data2 = makeRowVector({
      makeFlatVector<int64_t>({2, 4}),
      makeFlatVector<int64_t>({200, 400}),
  });
  auto dataFile2 = TempFilePath::create();
  writeToFile(dataFile2->getPath(), data2);

  // Equality delete at seq=2: delete c0=2
  auto eqDeleteData = makeRowVector({
      makeFlatVector<int64_t>({2}),
  });
  auto eqDeleteFile = TempFilePath::create();
  writeDeleteFile(
      DeleteFileFormat::PARQUET, eqDeleteFile->getPath(), {eqDeleteData});

  IcebergDeleteFile eqIcebergDelete(
      FileContent::kEqualityDeletes,
      eqDeleteFile->getPath(),
      dwio::common::FileFormat::PARQUET,
      1,
      getFileSize(eqDeleteFile->getPath()),
      /*equalityFieldIds=*/{1},
      /*lowerBounds=*/{},
      /*upperBounds=*/{},
      /*dataSequenceNumber=*/2);

  // File 1: data seq=1, delete seq=2 -> delete APPLIES (2 > 1)
  auto splits1 = makeIcebergSplits(
      dataFile1->getPath(), {eqIcebergDelete}, {}, 1, /*dataSeq=*/1);
  // File 2: data seq=3, delete seq=2 -> delete SKIPPED (2 < 3)
  auto splits2 = makeIcebergSplits(
      dataFile2->getPath(), {eqIcebergDelete}, {}, 1, /*dataSeq=*/3);

  std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
      allSplits;
  allSplits.insert(allSplits.end(), splits1.begin(), splits1.end());
  allSplits.insert(allSplits.end(), splits2.begin(), splits2.end());

  auto plan = makeTableScanPlan(rowType);
  auto result = AssertQueryBuilder(plan).splits(allSplits).copyResults(pool());

  // File1 loses c0=2 (delete applies), file2 keeps c0=2 (delete skipped)
  auto expected = makeRowVector({
      makeFlatVector<int64_t>({1, 3, 2, 4}),
      makeFlatVector<int64_t>({10, 30, 200, 400}),
  });

  assertEqualResults({expected}, {result});
}

TEST_F(CudfIcebergReadTest, schemaEvolutionRemoveColumn) {
  auto oldRowType = ROW({"c0", "c1", "c2"}, {BIGINT(), INTEGER(), VARCHAR()});
  auto newRowType = ROW({"c0", "c2"}, {BIGINT(), VARCHAR()});

  // Write data file with old schema (c0, c1, c2).
  auto dataVector = makeRowVector(
      oldRowType->names(),
      {
          makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
          makeFlatVector<int32_t>({10, 20, 30, 40, 50}),
          makeFlatVector<std::string>({"a", "b", "c", "d", "e"}),
      });

  auto dataFilePath = TempFilePath::create();
  writeToFile(dataFilePath->getPath(), dataVector);

  auto icebergSplits = makeIcebergSplits(dataFilePath->getPath());

  // Expected result: c0 and c2 have values, c1 is not present.
  auto expected = makeRowVector(
      newRowType->names(),
      {
          dataVector->childAt(0),
          dataVector->childAt(2),
      });

  // Read with new schema (c0 and c2 only, c1 removed).
  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(newRowType)
                  .endTableScan()
                  .planNode();
  AssertQueryBuilder(plan).splits(icebergSplits).assertResults({expected});
}

TEST_F(CudfIcebergReadTest, schemaEvolutionAddColumns) {
  auto oldRowType = ROW({"c0"}, {BIGINT()});
  auto newRowType = ROW({"c0", "c1", "c2"}, {BIGINT(), INTEGER(), VARCHAR()});

  // Write data file with old schema (only c0).
  auto dataVector = makeRowVector({
      makeFlatVector<int64_t>({100, 200, 300}),
  });
  auto dataFilePath = TempFilePath::create();
  writeToFile(dataFilePath->getPath(), dataVector);
  auto icebergSplits = makeIcebergSplits(dataFilePath->getPath());

  // Expected result: c0 has values, c1 and c2 are NULL.
  auto expected = makeRowVector({
      dataVector->childAt(0),
      makeNullConstant(TypeKind::INTEGER, 3),
      makeNullConstant(TypeKind::VARCHAR, 3),
  });

  // Read with new schema (c0, c1, and c2).
  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(newRowType)
                  .dataColumns(newRowType)
                  .endTableScan()
                  .planNode();
  AssertQueryBuilder(plan).splits(icebergSplits).assertResults({expected});
}

// Hive-migrated partition columns: values come from the partitionKeys map,
// not the data file, and are injected by adaptColumns.
TEST_F(CudfIcebergReadTest, partitionColumnsFromHive) {
  auto tableRowType =
      ROW({"c0", "c1", "region", "year"},
          {BIGINT(), INTEGER(), VARCHAR(), INTEGER()});

  // Write data file with only non-partition columns (c0, c1).
  auto dataVector = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<int32_t>({10, 20, 30}),
  });
  auto dataFilePath = TempFilePath::create();
  writeToFile(dataFilePath->getPath(), dataVector);

  // Set partition keys for region and year.
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys;
  partitionKeys["region"] = "US";
  partitionKeys["year"] = "2025";

  auto icebergSplits =
      makeIcebergSplits(dataFilePath->getPath(), {}, partitionKeys);

  const auto assignments = makeAssignments(tableRowType, {"region", "year"});

  // Expected result: c0 and c1 from file, region and year from partition keys.
  auto expected = makeRowVector(
      tableRowType->names(),
      {
          dataVector->childAt(0),
          dataVector->childAt(1),
          makeFlatVector<std::string>({"US", "US", "US"}),
          makeFlatVector<int32_t>({2025, 2025, 2025}),
      });

  // Read with table schema including partition columns.
  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(tableRowType)
                  .dataColumns(tableRowType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();
  AssertQueryBuilder(plan).splits(icebergSplits).assertResults({expected});
}

// Test reading a DATE identity partition column. DATE partition values arrive
// in two encodings: Hive-migrated tables store a date string ("2025-06-05")
// while Iceberg-native tables store days-since-epoch ("20244"). Both must
// decode to the same DATE result.
TEST_F(CudfIcebergReadTest, partitionColumnsDate) {
  auto tableRowType = ROW({"c0", "partitiondate"}, {BIGINT(), DATE()});

  // Write a data file with only the non-partition column c0.
  auto dataVector = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
  });
  auto dataFilePath = TempFilePath::create();
  writeToFile(dataFilePath->getPath(), dataVector);

  // 2025-06-05 is 20244 days since the Unix epoch.
  const int32_t kDays = DATE()->toDays("2025-06-05");

  const auto assignments = makeAssignments(tableRowType, {"partitiondate"});

  auto expected = makeRowVector(
      tableRowType->names(),
      {
          dataVector->childAt(0),
          makeFlatVector<int32_t>({kDays, kDays, kDays}, DATE()),
      });

  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfIcebergConnectorId)
                  .outputType(tableRowType)
                  .dataColumns(tableRowType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  // Encoding 1: Hive-migrated date string.
  {
    std::unordered_map<std::string, std::optional<std::string>> partitionKeys;
    partitionKeys["partitiondate"] = "2025-06-05";
    auto splits = makeIcebergSplits(dataFilePath->getPath(), {}, partitionKeys);
    AssertQueryBuilder(plan).splits(splits).assertResults({expected});
  }

  // Encoding 2: Iceberg-native days-since-epoch.
  {
    std::unordered_map<std::string, std::optional<std::string>> partitionKeys;
    partitionKeys["partitiondate"] = folly::to<std::string>(kDays);
    auto splits = makeIcebergSplits(dataFilePath->getPath(), {}, partitionKeys);
    AssertQueryBuilder(plan).splits(splits).assertResults({expected});
  }
}

} // namespace facebook::velox::cudf_velox::exec::test
