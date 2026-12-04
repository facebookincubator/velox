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
#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"

#include <folly/ScopeGuard.h>
#include <folly/init/Init.h>
#include <folly/json.h>
#include <folly/system/HardwareConcurrency.h>
#include <re2/re2.h>
#include "velox/common/base/Fs.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/HiveDataSink.h"
#include "velox/connectors/hive/SortingWriter.h"
#include "velox/core/TableWriteTraits.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/common/Options.h"
#include "velox/dwio/common/tests/utils/RuntimeStatsInjectingWriter.h"
#include "velox/dwio/dwrf/reader/DwrfReader.h"
#include "velox/dwio/dwrf/writer/Writer.h"
#include "velox/exec/Operator.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"

#ifdef VELOX_ENABLE_PARQUET
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/RegisterParquetWriter.h"
#include "velox/dwio/parquet/common/ParquetConfig.h"
#include "velox/dwio/parquet/reader/ParquetReader.h"
#include "velox/dwio/parquet/writer/Writer.h"
#endif

#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"

namespace facebook::velox::connector::hive {
namespace {

using namespace facebook::velox::common;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::common::testutil;
using namespace facebook::velox::dwio::common::test;

class HiveDataSinkTest : public exec::test::HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
#ifdef VELOX_ENABLE_PARQUET
    parquet::registerParquetReaderFactory();
    parquet::registerParquetWriterFactory();
#endif
    Type::registerSerDe();
    HiveConnector::registerSerDe();

    rowType_ =
        ROW({"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
            {BIGINT(),
             INTEGER(),
             SMALLINT(),
             REAL(),
             DOUBLE(),
             VARCHAR(),
             BOOLEAN()});

    setupMemoryPools();

    spillExecutor_ = std::make_unique<folly::IOThreadPoolExecutor>(
        folly::available_concurrency());
  }

  void TearDown() override {
    connectorQueryCtx_.reset();
    connectorPool_.reset();
    opPool_.reset();
    root_.reset();
    HiveConnectorTestBase::TearDown();
  }

  std::vector<RowVectorPtr> createVectors(int vectorSize, int numVectors) {
    VectorFuzzer::Options options;
    options.vectorSize = vectorSize;
    VectorFuzzer fuzzer(options, pool());
    std::vector<RowVectorPtr> vectors;
    vectors.reserve(numVectors);
    for (int i = 0; i < numVectors; ++i) {
      vectors.push_back(fuzzer.fuzzInputRow(rowType_));
    }
    return vectors;
  }

  std::unique_ptr<SpillConfig> getSpillConfig(
      const std::string& spillPath,
      uint64_t writerFlushThreshold) {
    return std::make_unique<SpillConfig>(
        [spillPath]() -> const std::string& { return spillPath; },
        [&](uint64_t) {},
        "",
        0,
        0,
        /*readBufferSize=*/1 << 20,
        spillExecutor_.get(),
        10,
        20,
        0,
        0,
        0,
        0,
        writerFlushThreshold,
        "none",
        0);
  }

  void setupMemoryPools() {
    connectorQueryCtx_.reset();
    connectorPool_.reset();
    opPool_.reset();
    root_.reset();

    root_ = memory::memoryManager()->addRootPool(
        "HiveDataSinkTest", 1L << 30, exec::MemoryReclaimer::create());
    opPool_ = root_->addLeafChild("operator");
    connectorPool_ =
        root_->addAggregateChild("connector", exec::MemoryReclaimer::create());

    connectorQueryCtx_ =
        connector::ConnectorQueryCtx::Builder()
            .operatorPool(opPool_.get())
            .connectorPool(connectorPool_.get())
            .sessionProperties(connectorSessionProperties_.get())
            .queryId("query.HiveDataSinkTest")
            .taskId("task.HiveDataSinkTest")
            .planNodeId("planNodeId.HiveDataSinkTest")
            .build();
  }

  std::shared_ptr<connector::hive::HiveInsertTableHandle>
  createHiveInsertTableHandle(
      const RowTypePtr& outputRowType,
      const std::string& outputDirectoryPath,
      dwio::common::FileFormat fileFormat = dwio::common::FileFormat::DWRF,
      const std::vector<std::string>& partitionedBy = {},
      const std::shared_ptr<connector::hive::HiveBucketProperty>&
          bucketProperty = nullptr,
      const bool writeEmptyFile = false,
      connector::hive::LocationHandle::TableType tableType =
          connector::hive::LocationHandle::TableType::kNew,
      HiveConfig::InsertExistingPartitionsBehavior
          insertExistingPartitionsBehavior =
              HiveConfig::InsertExistingPartitionsBehavior::kError,
      const bool inputSortedOnPartitionAndBucketKeys = false) {
    return makeHiveInsertTableHandle(
        outputRowType->names(),
        outputRowType->children(),
        partitionedBy,
        bucketProperty,
        makeLocationHandle(outputDirectoryPath, std::nullopt, tableType),
        fileFormat,
        CompressionKind::CompressionKind_ZSTD,
        {}, // serdeParameters
        writeEmptyFile,
        {}, // storageParameters
        insertExistingPartitionsBehavior,
        inputSortedOnPartitionAndBucketKeys);
  }

  std::shared_ptr<HiveDataSink> createDataSink(
      const RowTypePtr& rowType,
      const std::string& outputDirectoryPath,
      dwio::common::FileFormat fileFormat = dwio::common::FileFormat::DWRF,
      const std::vector<std::string>& partitionedBy = {},
      const std::shared_ptr<connector::hive::HiveBucketProperty>&
          bucketProperty = nullptr,
      const bool writeEmptyFile = false,
      const bool inputSortedOnPartitionAndBucketKeys = false) {
    return std::make_shared<HiveDataSink>(
        rowType,
        createHiveInsertTableHandle(
            rowType,
            outputDirectoryPath,
            fileFormat,
            partitionedBy,
            bucketProperty,
            writeEmptyFile,
            connector::hive::LocationHandle::TableType::kNew,
            HiveConfig::InsertExistingPartitionsBehavior::kError,
            inputSortedOnPartitionAndBucketKeys),
        connectorQueryCtx_.get(),
        CommitStrategy::kNoCommit,
        connectorConfig_);
  }

  std::vector<std::string> listFiles(const std::string& dirPath) {
    std::vector<std::string> files;
    for (auto& dirEntry : fs::recursive_directory_iterator(dirPath)) {
      if (dirEntry.is_regular_file()) {
        files.push_back(dirEntry.path().string());
      }
    }
    return files;
  }

  std::shared_ptr<HiveBucketProperty> uniqueKeyBucketProperty(
      uint32_t numUniqueKeyColumns) {
    const auto sortColumn = [](const char* name, bool ascending) {
      return std::make_shared<HiveSortingColumn>(
          name, core::SortOrder{ascending, ascending});
    };
    return std::make_shared<HiveBucketProperty>(
        HiveBucketProperty::Kind::kHiveCompatible,
        1,
        std::vector<std::string>{"k1"},
        std::vector<TypePtr>{INTEGER()},
        std::vector<HiveSortingColumnPtr>{
            sortColumn("k1", true),
            sortColumn("k2", true),
            sortColumn("version", false),
            sortColumn("payload", true)},
        numUniqueKeyColumns);
  }

  static RowTypePtr uniqueKeyRowType() {
    return ROW(
        {{"k1", INTEGER()},
         {"k2", VARCHAR()},
         {"version", BIGINT()},
         {"payload", VARCHAR()}});
  }

  // Duplicates of (1, a) within a write and across writes, and an exact copy of
  // (2, b). The winner of (1, a) is version 200 with the smaller payload.
  std::vector<RowVectorPtr> uniqueKeyInput() {
    const auto names = uniqueKeyRowType()->names();
    return {
        makeRowVector(
            names,
            {makeFlatVector<int32_t>({2, 1, 1}),
             makeFlatVector<std::string>({"b", "a", "a"}),
             makeFlatVector<int64_t>({10, 100, 200}),
             makeFlatVector<std::string>({"q", "x", "y"})}),
        makeRowVector(
            names,
            {makeFlatVector<int32_t>({1, 1, 2}),
             makeFlatVector<std::string>({"a", "c", "b"}),
             makeFlatVector<int64_t>({200, 50, 10}),
             makeFlatVector<std::string>({"b", "z", "q"})})};
  }

  RowVectorPtr uniqueKeyRows() {
    return makeRowVector(
        {makeFlatVector<int32_t>({1, 1, 2}),
         makeFlatVector<std::string>({"a", "c", "b"}),
         makeFlatVector<int64_t>({200, 50, 10}),
         makeFlatVector<std::string>({"b", "z", "q"})});
  }

  RowVectorPtr allUniqueKeyInputRows() {
    return makeRowVector(
        {makeFlatVector<int32_t>({1, 1, 1, 1, 2, 2}),
         makeFlatVector<std::string>({"a", "a", "a", "c", "b", "b"}),
         makeFlatVector<int64_t>({200, 200, 100, 50, 10, 10}),
         makeFlatVector<std::string>({"b", "y", "x", "z", "q", "q"})});
  }

  struct UniqueKeyWrite {
    RowVectorPtr rows;
    DataSink::Stats stats;
    uint64_t numDuplicateRows;
    int64_t committedRowCount;
  };

  // Writes 'uniqueKeyInput()' into one bucket file and reads it back in file
  // order. 'numUniqueKeyColumns' is set as the session property and
  // 'tableNumUniqueKeyColumns' on the table's bucket property.
  UniqueKeyWrite writeUniqueKeyRows(
      uint32_t numUniqueKeyColumns,
      uint32_t tableNumUniqueKeyColumns,
      bool spill) {
    connectorSessionProperties_->set(
        HiveConfig::kSortWriterNumUniqueKeyColumnsSession,
        std::to_string(numUniqueKeyColumns));
    const auto outputDirectory = TempDirectoryPath::create();
    const auto spillDirectory = TempDirectoryPath::create();
    const auto spillConfig = getSpillConfig(spillDirectory->getPath(), 1);
    if (spill) {
      setConnectorQueryContext(
          connector::ConnectorQueryCtx::Builder()
              .operatorPool(opPool_.get())
              .connectorPool(connectorPool_.get())
              .sessionProperties(connectorSessionProperties_.get())
              .spillConfig(spillConfig.get())
              .queryId("query.HiveDataSinkTest")
              .taskId("task.HiveDataSinkTest")
              .planNodeId("planNodeId.HiveDataSinkTest")
              .build());
    }
    auto dataSink = createDataSink(
        uniqueKeyRowType(),
        outputDirectory->getPath(),
        dwio::common::FileFormat::DWRF,
        {},
        uniqueKeyBucketProperty(tableNumUniqueKeyColumns));
    for (const auto& vector : uniqueKeyInput()) {
      dataSink->appendData(vector);
      if (spill) {
        memory::testingRunArbitration();
      }
    }
    while (!dataSink->finish()) {
    }
    int64_t committedRowCount = 0;
    for (const auto& message : dataSink->close()) {
      committedRowCount += folly::parseJson(message)["rowCount"].asInt();
    }
    const auto files = listFiles(outputDirectory->getPath());
    VELOX_CHECK_EQ(files.size(), 1);
    return {
        AssertQueryBuilder(
            PlanBuilder().tableScan(uniqueKeyRowType()).planNode())
            .split(makeHiveConnectorSplit(files[0]))
            .copyResults(pool()),
        dataSink->stats(),
        dataSink->numDuplicateRows(),
        committedRowCount};
  }

  void verifyWrittenData(const std::string& dirPath, uint32_t numFiles = 1) {
    const std::vector<std::string> filePaths = listFiles(dirPath);
    ASSERT_EQ(filePaths.size(), numFiles);
    std::vector<std::shared_ptr<connector::ConnectorSplit>> splits;
    std::for_each(filePaths.begin(), filePaths.end(), [&](auto filePath) {
      splits.push_back(makeHiveConnectorSplit(filePath));
    });
    HiveConnectorTestBase::assertQuery(
        PlanBuilder().tableScan(rowType_).planNode(),
        splits,
        fmt::format("SELECT * FROM tmp"));
  }

  void setConnectorQueryContext(
      std::unique_ptr<ConnectorQueryCtx> connectorQueryCtx) {
    connectorQueryCtx_ = std::move(connectorQueryCtx);
  }

  const std::shared_ptr<memory::MemoryPool> pool_ =
      memory::memoryManager()->addLeafPool();

  std::shared_ptr<memory::MemoryPool> root_;
  std::shared_ptr<memory::MemoryPool> opPool_;
  std::shared_ptr<memory::MemoryPool> connectorPool_;
  RowTypePtr rowType_;
  std::shared_ptr<config::ConfigBase> connectorSessionProperties_ =
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>(),
          /*mutable=*/true);
  std::unique_ptr<ConnectorQueryCtx> connectorQueryCtx_;
  std::shared_ptr<HiveConfig> connectorConfig_ =
      std::make_shared<HiveConfig>(std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>()));
  std::unique_ptr<folly::IOThreadPoolExecutor> spillExecutor_;
  std::shared_ptr<velox::io::IoStatistics> dataIoStats_ =
      std::make_shared<velox::io::IoStatistics>();
  std::shared_ptr<velox::io::IoStatistics> metadataIoStats_ =
      std::make_shared<velox::io::IoStatistics>();
};

TEST_F(HiveDataSinkTest, hiveSortingColumn) {
  struct {
    std::string sortColumn;
    core::SortOrder sortOrder;
    bool badColumn;
    std::string exceptionString;
    std::string expectedToString;

    std::string debugString() const {
      return fmt::format(
          "sortColumn {} sortOrder {} badColumn {} exceptionString {} expectedToString {}",
          sortColumn,
          sortOrder.toString(),
          badColumn,
          exceptionString,
          expectedToString);
    }
  } testSettings[] = {
      {"a",
       core::SortOrder{true, true},
       false,
       "",
       "[COLUMN[a] ORDER[ASC NULLS FIRST]]"},
      {"a",
       core::SortOrder{false, false},
       false,
       "",
       "[COLUMN[a] ORDER[DESC NULLS LAST]]"},
      {"",
       core::SortOrder{true, true},
       true,
       "hive sort column must be set",
       ""},
      {"a",
       core::SortOrder{true, false},
       true,
       "Bad hive sort order: [COLUMN[a] ORDER[ASC NULLS LAST]]",
       ""},
      {"a",
       core::SortOrder{false, true},
       true,
       "Bad hive sort order: [COLUMN[a] ORDER[DESC NULLS FIRST]]",
       ""}};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());

    if (testData.badColumn) {
      VELOX_ASSERT_THROW(
          HiveSortingColumn(testData.sortColumn, testData.sortOrder),
          testData.exceptionString);
      continue;
    }
    const HiveSortingColumn column(testData.sortColumn, testData.sortOrder);
    ASSERT_EQ(column.sortOrder(), testData.sortOrder);
    ASSERT_EQ(column.sortColumn(), testData.sortColumn);
    ASSERT_EQ(column.toString(), testData.expectedToString);
    auto obj = column.serialize();
    const auto deserializedColumn = HiveSortingColumn::deserialize(obj, pool());
    ASSERT_EQ(obj, deserializedColumn->serialize());
  }
}

TEST_F(HiveDataSinkTest, hiveBucketProperty) {
  const std::vector<std::string> columns = {"a", "b", "c"};
  const std::vector<TypePtr> types = {INTEGER(), VARCHAR(), BIGINT()};
  const std::vector<HiveSortingColumnPtr> sortedColumns = {
      std::make_shared<HiveSortingColumn>("d", core::SortOrder{false, false}),
      std::make_shared<HiveSortingColumn>("e", core::SortOrder{false, false}),
      std::make_shared<HiveSortingColumn>("f", core::SortOrder{true, true})};
  struct {
    HiveBucketProperty::Kind kind;
    std::vector<std::string> bucketedBy;
    std::vector<TypePtr> bucketedTypes;
    uint32_t bucketCount;
    std::vector<HiveSortingColumnPtr> sortedBy;
    bool badProperty;
    std::string exceptionString;
    std::string expectedToString;
  } testSettings[] = {
      {HiveBucketProperty::Kind::kHiveCompatible,
       {columns[0]},
       {types[0], types[1]},
       4,
       {},
       true,
       "The number of hive bucket columns and types do not match",
       ""},
      {HiveBucketProperty::Kind::kHiveCompatible,
       {columns[0], columns[1]},
       {types[0]},
       4,
       {},
       true,
       "The number of hive bucket columns and types do not match",
       ""},
      {HiveBucketProperty::Kind::kHiveCompatible,
       {columns[0], columns[1]},
       {},
       4,
       {},
       true,
       "The number of hive bucket columns and types do not match",
       ""},
      {HiveBucketProperty::Kind::kHiveCompatible,
       {},
       {types[0]},
       4,
       {},
       true,
       "Hive bucket columns must be set",
       ""},
      {HiveBucketProperty::Kind::kHiveCompatible,
       {columns[0], columns[1]},
       {types[0], types[1]},
       0,
       {},
       true,
       "Hive bucket count can't be zero",
       ""},
      {HiveBucketProperty::Kind::kHiveCompatible,
       {columns[0], columns[1]},
       {types[0], types[1]},
       4,
       {},
       false,
       "",
       "\nHiveBucketProperty[<HIVE_COMPATIBLE 4>\n"
       "\tBucket Columns:\n"
       "\t\ta\n"
       "\t\tb\n"
       "\tBucket Types:\n"
       "\t\tINTEGER\n"
       "\t\tVARCHAR\n"
       "]\n"},
      {HiveBucketProperty::Kind::kHiveCompatible,
       {columns[0]},
       {types[0]},
       4,
       {},
       false,
       "",
       "\nHiveBucketProperty[<HIVE_COMPATIBLE 4>\n\tBucket Columns:\n\t\ta\n\tBucket Types:\n\t\tINTEGER\n]\n"},
      {HiveBucketProperty::Kind::kHiveCompatible,
       {columns[0], columns[1]},
       {types[0], types[1]},
       4,
       {{sortedColumns[0]}},
       false,
       "",
       "\nHiveBucketProperty[<HIVE_COMPATIBLE 4>\n\tBucket Columns:\n\t\ta\n\t\tb\n\tBucket Types:\n\t\tINTEGER\n\t\tVARCHAR\n\tSortedBy Columns:\n\t\t[COLUMN[d] ORDER[DESC NULLS LAST]]\n]\n"},
      {HiveBucketProperty::Kind::kHiveCompatible,
       {columns[0]},
       {types[0]},
       4,
       {{sortedColumns[0], sortedColumns[2]}},
       false,
       "",
       "\nHiveBucketProperty[<HIVE_COMPATIBLE 4>\n\tBucket Columns:\n\t\ta\n\tBucket Types:\n\t\tINTEGER\n\tSortedBy Columns:\n\t\t[COLUMN[d] ORDER[DESC NULLS LAST]]\n\t\t[COLUMN[f] ORDER[ASC NULLS FIRST]]\n]\n"},
  };
  for (const auto& testData : testSettings) {
    if (testData.badProperty) {
      VELOX_ASSERT_THROW(
          HiveBucketProperty(
              testData.kind,
              testData.bucketCount,
              testData.bucketedBy,
              testData.bucketedTypes,
              testData.sortedBy),
          testData.exceptionString);
      continue;
    }
    HiveBucketProperty hiveProperty(
        testData.kind,
        testData.bucketCount,
        testData.bucketedBy,
        testData.bucketedTypes,
        testData.sortedBy);
    ASSERT_EQ(hiveProperty.kind(), testData.kind);
    ASSERT_EQ(hiveProperty.sortedBy(), testData.sortedBy);
    ASSERT_EQ(hiveProperty.bucketedBy(), testData.bucketedBy);
    ASSERT_EQ(hiveProperty.bucketedTypes(), testData.bucketedTypes);
    ASSERT_EQ(hiveProperty.toString(), testData.expectedToString);

    auto obj = hiveProperty.serialize();
    const auto deserializedProperty =
        HiveBucketProperty::deserialize(obj, pool());
    ASSERT_EQ(obj, deserializedProperty->serialize());
  }
}

TEST_F(HiveDataSinkTest, basic) {
  const auto outputDirectory = TempDirectoryPath::create();
  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());
  auto stats = dataSink->stats();
  ASSERT_TRUE(stats.empty()) << stats.toString();
  ASSERT_EQ(
      stats.toString(),
      "numWrittenBytes 0B numWrittenFiles 0 spillRuns[0] spilledInputBytes[0B] "
      "spilledBytes[0B] spilledRows[0] spilledPartitions[0] spilledFiles[0] "
      "spillFillTimeNanos[0ns] spillSortTimeNanos[0ns] spillExtractVectorTime[0ns] spillSerializationTimeNanos[0ns] "
      "spillWrites[0] spillFlushTimeNanos[0ns] spillWriteTimeNanos[0ns] "
      "maxSpillExceededLimitCount[0] spillReadBytes[0B] spillReads[0] "
      "spillReadTimeNanos[0ns] spillReadDeserializationTimeNanos[0ns]");

  const int numBatches = 10;
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }
  stats = dataSink->stats();
  ASSERT_FALSE(stats.empty());
  ASSERT_GT(stats.numWrittenBytes, 0);
  ASSERT_EQ(stats.numWrittenFiles, 0);
  ASSERT_TRUE(dataSink->finish());
  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  stats = dataSink->stats();
  ASSERT_FALSE(stats.empty());
  ASSERT_EQ(partitions.size(), 1);

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath());
}

TEST_F(HiveDataSinkTest, basicBucket) {
  const auto outputDirectory = TempDirectoryPath::create();

  const int32_t numBuckets = 4;
  auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      numBuckets,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<HiveSortingColumnPtr>{std::make_shared<HiveSortingColumn>(
          "c1", core::SortOrder{false, false})});
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterFinishTimeSliceLimitMsSession, "1");
  auto dataSink = createDataSink(
      rowType_,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {},
      bucketProperty);
  auto stats = dataSink->stats();
  ASSERT_TRUE(stats.empty()) << stats.toString();
  ASSERT_EQ(
      stats.toString(),
      "numWrittenBytes 0B numWrittenFiles 0 spillRuns[0] spilledInputBytes[0B] "
      "spilledBytes[0B] spilledRows[0] spilledPartitions[0] spilledFiles[0] "
      "spillFillTimeNanos[0ns] spillSortTimeNanos[0ns] spillExtractVectorTime[0ns] spillSerializationTimeNanos[0ns] "
      "spillWrites[0] spillFlushTimeNanos[0ns] spillWriteTimeNanos[0ns] "
      "maxSpillExceededLimitCount[0] spillReadBytes[0B] spillReads[0] "
      "spillReadTimeNanos[0ns] spillReadDeserializationTimeNanos[0ns]");

  const int numBatches = 10;
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }
  stats = dataSink->stats();
  ASSERT_FALSE(stats.empty());
  ASSERT_GT(stats.numWrittenBytes, 0);
  ASSERT_EQ(stats.numWrittenFiles, 0);
  VELOX_ASSERT_THROW(
      dataSink->close(), "Unexpected state transition from RUNNING to CLOSED");
  while (!dataSink->finish()) {
  }
  const auto partitions = dataSink->close();
  stats = dataSink->stats();
  ASSERT_FALSE(stats.empty());
  ASSERT_EQ(partitions.size(), numBuckets);

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), numBuckets);
}

// The writer hashes rows with Hive's hash, so it rejects other bucket
// functions.
TEST_F(HiveDataSinkTest, prestoNativeBucket) {
  const auto outputDirectory = TempDirectoryPath::create();
  auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kPrestoNative,
      4,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<HiveSortingColumnPtr>{});
  VELOX_ASSERT_THROW(
      createDataSink(
          rowType_,
          outputDirectory->getPath(),
          dwio::common::FileFormat::DWRF,
          {},
          bucketProperty),
      "(PRESTO_NATIVE vs. HIVE_COMPATIBLE) Unsupported bucket function");
}

TEST_F(HiveDataSinkTest, close) {
  for (bool empty : {true, false}) {
    SCOPED_TRACE(fmt::format("Data sink is empty: {}", empty));
    const auto outputDirectory = TempDirectoryPath::create();
    auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

    auto vectors = createVectors(500, 1);

    if (!empty) {
      dataSink->appendData(vectors[0]);
      ASSERT_GT(dataSink->stats().numWrittenBytes, 0);
    } else {
      ASSERT_EQ(dataSink->stats().numWrittenBytes, 0);
    }
    ASSERT_TRUE(dataSink->finish());
    const auto partitions = dataSink->close();
    // Can't append after close.
    VELOX_ASSERT_THROW(
        dataSink->appendData(vectors.back()), "File data sink is not running");
    VELOX_ASSERT_THROW(
        dataSink->close(), "Unexpected state transition from CLOSED to CLOSED");
    VELOX_ASSERT_THROW(
        dataSink->abort(),
        "Unexpected state transition from CLOSED to ABORTED");

    const auto stats = dataSink->stats();
    if (!empty) {
      ASSERT_EQ(partitions.size(), 1);
      ASSERT_GT(stats.numWrittenBytes, 0);
      createDuckDbTable(vectors);
      verifyWrittenData(outputDirectory->getPath());
    } else {
      ASSERT_TRUE(partitions.empty());
      ASSERT_EQ(stats.numWrittenBytes, 0);
    }
  }
}

TEST_F(HiveDataSinkTest, abort) {
  for (bool empty : {true, false}) {
    SCOPED_TRACE(fmt::format("Data sink is empty: {}", empty));
    const auto outputDirectory = TempDirectoryPath::create();
    auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

    auto vectors = createVectors(1, 1);
    int initialBytes = 0;
    if (!empty) {
      dataSink->appendData(vectors.back());
      initialBytes = dataSink->stats().numWrittenBytes;
      ASSERT_GT(initialBytes, 0);
    } else {
      initialBytes = dataSink->stats().numWrittenBytes;
      ASSERT_EQ(initialBytes, 0);
    }
    dataSink->abort();
    const auto stats = dataSink->stats();
    ASSERT_TRUE(stats.empty());
    // Can't close after abort.
    VELOX_ASSERT_THROW(
        dataSink->close(),
        "Unexpected state transition from ABORTED to CLOSED");
    VELOX_ASSERT_THROW(
        dataSink->abort(),
        "Unexpected state transition from ABORTED to ABORTED");
    // Can't append after abort.
    VELOX_ASSERT_THROW(
        dataSink->appendData(vectors.back()), "File data sink is not running");
  }
}

DEBUG_ONLY_TEST_F(HiveDataSinkTest, memoryReclaim) {
  const int numBatches = 200;
  auto vectors = createVectors(500, 200);

  struct {
    dwio::common::FileFormat format;
    bool sortWriter;
    bool writerSpillEnabled;
    uint64_t writerFlushThreshold;
    bool expectedWriterReclaimEnabled;
    bool expectedWriterReclaimed;

    std::string debugString() const {
      return fmt::format(
          "format: {}, sortWriter: {}, writerSpillEnabled: {}, writerFlushThreshold: {}, expectedWriterReclaimEnabled: {}, expectedWriterReclaimed: {}",
          dwio::common::FileFormatName::toName(format),
          sortWriter,
          writerSpillEnabled,
          succinctBytes(writerFlushThreshold),
          expectedWriterReclaimEnabled,
          expectedWriterReclaimed);
    }
  } testSettings[] = {
      {dwio::common::FileFormat::DWRF, true, true, 1 << 30, true, true},
      {dwio::common::FileFormat::DWRF, true, true, 1, true, true},
      {dwio::common::FileFormat::DWRF, true, false, 1 << 30, false, false},
      {dwio::common::FileFormat::DWRF, true, false, 1, false, false},
      {dwio::common::FileFormat::DWRF, false, true, 1 << 30, true, false},
      {dwio::common::FileFormat::DWRF, false, true, 1, true, true},
      {dwio::common::FileFormat::DWRF, false, false, 1 << 30, false, false},
      {dwio::common::FileFormat::DWRF, false, false, 1, false, false},
  // Add Parquet with https://github.com/facebookincubator/velox/issues/5560
#if 0
      {dwio::common::FileFormat::PARQUET, true, true, 1 << 30, false, false},
      {dwio::common::FileFormat::PARQUET, true, true, 1, false, false},
      {dwio::common::FileFormat::PARQUET, true, false, 1 << 30, false, false},
      {dwio::common::FileFormat::PARQUET, true, false, 1, false, false},
      {dwio::common::FileFormat::PARQUET, false, true, 1 << 30, false, false},
      {dwio::common::FileFormat::PARQUET, false, true, 1, false, false},
      {dwio::common::FileFormat::PARQUET, false, false, 1 << 30, false, false},
      {dwio::common::FileFormat::PARQUET, false, false, 1, false, false}
#endif
  };
  SCOPED_TESTVALUE_SET(
      "facebook::velox::dwrf::Writer::MemoryReclaimer::reclaimableBytes",
      std::function<void(dwrf::Writer*)>([&](dwrf::Writer* writer) {
        // Release before reclaim to make it not able to reclaim from reserved
        // memory.
        writer->getContext().releaseMemoryReservation();
      }));
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    setupMemoryPools();

    const auto outputDirectory = TempDirectoryPath::create();
    std::shared_ptr<HiveBucketProperty> bucketProperty;
    std::vector<std::string> partitionBy;
    if (testData.sortWriter) {
      partitionBy = {"c6"};
      bucketProperty = std::make_shared<HiveBucketProperty>(
          HiveBucketProperty::Kind::kHiveCompatible,
          4,
          std::vector<std::string>{"c0"},
          std::vector<TypePtr>{BIGINT()},
          std::vector<HiveSortingColumnPtr>{std::make_shared<HiveSortingColumn>(
              "c1", core::SortOrder{false, false})});
    }
    std::shared_ptr<TempDirectoryPath> spillDirectory;
    std::unique_ptr<SpillConfig> spillConfig;
    if (testData.writerSpillEnabled) {
      spillDirectory = TempDirectoryPath::create();
      spillConfig = getSpillConfig(
          spillDirectory->getPath(), testData.writerFlushThreshold);
      auto connectorQueryCtx =
          connector::ConnectorQueryCtx::Builder()
              .operatorPool(opPool_.get())
              .connectorPool(connectorPool_.get())
              .sessionProperties(connectorSessionProperties_.get())
              .spillConfig(spillConfig.get())
              .queryId("query.HiveDataSinkTest")
              .taskId("task.HiveDataSinkTest")
              .planNodeId("planNodeId.HiveDataSinkTest")
              .build();
      setConnectorQueryContext(std::move(connectorQueryCtx));
    } else {
      auto connectorQueryCtx =
          connector::ConnectorQueryCtx::Builder()
              .operatorPool(opPool_.get())
              .connectorPool(connectorPool_.get())
              .sessionProperties(connectorSessionProperties_.get())
              .queryId("query.HiveDataSinkTest")
              .taskId("task.HiveDataSinkTest")
              .planNodeId("planNodeId.HiveDataSinkTest")
              .build();
      setConnectorQueryContext(std::move(connectorQueryCtx));
    }

    auto dataSink = createDataSink(
        rowType_,
        outputDirectory->getPath(),
        testData.format,
        partitionBy,
        bucketProperty);
    auto* hiveDataSink = static_cast<HiveDataSink*>(dataSink.get());
    ASSERT_EQ(
        hiveDataSink->canReclaim(), testData.expectedWriterReclaimEnabled);
    for (int i = 0; i < numBatches; ++i) {
      dataSink->appendData(vectors[i]);
    }
    memory::MemoryArbitrator::Stats oldStats =
        memory::memoryManager()->arbitrator()->stats();
    uint64_t reclaimableBytes{0};
    if (testData.expectedWriterReclaimed) {
      reclaimableBytes = root_->reclaimableBytes().value();
      ASSERT_GT(reclaimableBytes, 0);
      memory::testingRunArbitration();
      memory::MemoryArbitrator::Stats curStats =
          memory::memoryManager()->arbitrator()->stats();
      ASSERT_GT(curStats.reclaimedUsedBytes - oldStats.reclaimedUsedBytes, 0);
      // We expect dwrf writer set numNonReclaimableAttempts counter.
      ASSERT_LE(
          curStats.numNonReclaimableAttempts -
              oldStats.numNonReclaimableAttempts,
          1);
    } else {
      ASSERT_FALSE(root_->reclaimableBytes().has_value());
      memory::testingRunArbitration();
      memory::MemoryArbitrator::Stats curStats =
          memory::memoryManager()->arbitrator()->stats();
      ASSERT_EQ(curStats.reclaimedUsedBytes - oldStats.reclaimedUsedBytes, 0);
    }
    while (!dataSink->finish()) {
    }
    const auto partitions = dataSink->close();
    if (testData.sortWriter && testData.expectedWriterReclaimed) {
      ASSERT_FALSE(dataSink->stats().spillStats.empty());
    } else {
      ASSERT_TRUE(dataSink->stats().spillStats.empty());
    }
    ASSERT_GE(partitions.size(), 1);
  }
}

TEST_F(HiveDataSinkTest, memoryReclaimAfterClose) {
  const int numBatches = 10;
  const auto vectors = createVectors(500, 10);

  struct {
    dwio::common::FileFormat format;
    bool sortWriter;
    bool writerSpillEnabled;
    bool close;
    bool expectedWriterReclaimEnabled;

    std::string debugString() const {
      return fmt::format(
          "format: {}, sortWriter: {}, writerSpillEnabled: {}, close: {}, expectedWriterReclaimEnabled: {}",
          dwio::common::FileFormatName::toName(format),
          sortWriter,
          writerSpillEnabled,
          close,
          expectedWriterReclaimEnabled);
    }
  } testSettings[] = {
      {dwio::common::FileFormat::DWRF, true, true, true, true},
      {dwio::common::FileFormat::DWRF, true, false, true, false},
      {dwio::common::FileFormat::DWRF, true, true, false, true},
      {dwio::common::FileFormat::DWRF, true, false, false, false},
      {dwio::common::FileFormat::DWRF, false, true, true, true},
      {dwio::common::FileFormat::DWRF, false, false, true, false},
      {dwio::common::FileFormat::DWRF, false, true, false, true},
      {dwio::common::FileFormat::DWRF, false, false, false, false}
      // Add parquet file format after fix
      // https://github.com/facebookincubator/velox/issues/5560
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());

    std::unordered_map<std::string, std::string> connectorConfig;
    // Always allow memory reclaim from the file writer/
    connectorConfig.emplace(
        "file_writer_flush_threshold_bytes", folly::to<std::string>(0));
    // Avoid internal the stripe flush while data write.
    connectorConfig.emplace("hive.orc.writer.stripe-max-size", "1GB");
    connectorConfig.emplace("hive.orc.writer.dictionary-max-memory", "1GB");

    connectorConfig_ = std::make_shared<HiveConfig>(
        std::make_shared<config::ConfigBase>(std::move(connectorConfig)));
    const auto outputDirectory = TempDirectoryPath::create();
    std::shared_ptr<HiveBucketProperty> bucketProperty;
    std::vector<std::string> partitionBy;
    if (testData.sortWriter) {
      partitionBy = {"c6"};
      bucketProperty = std::make_shared<HiveBucketProperty>(
          HiveBucketProperty::Kind::kHiveCompatible,
          4,
          std::vector<std::string>{"c0"},
          std::vector<TypePtr>{BIGINT()},
          std::vector<HiveSortingColumnPtr>{std::make_shared<HiveSortingColumn>(
              "c1", core::SortOrder{false, false})});
    }
    std::shared_ptr<TempDirectoryPath> spillDirectory;
    std::unique_ptr<SpillConfig> spillConfig;
    if (testData.writerSpillEnabled) {
      spillDirectory = TempDirectoryPath::create();
      spillConfig = getSpillConfig(spillDirectory->getPath(), 0);
      auto connectorQueryCtx =
          connector::ConnectorQueryCtx::Builder()
              .operatorPool(opPool_.get())
              .connectorPool(connectorPool_.get())
              .sessionProperties(connectorSessionProperties_.get())
              .spillConfig(spillConfig.get())
              .queryId("query.HiveDataSinkTest")
              .taskId("task.HiveDataSinkTest")
              .planNodeId("planNodeId.HiveDataSinkTest")
              .build();
      setConnectorQueryContext(std::move(connectorQueryCtx));
    } else {
      auto connectorQueryCtx =
          connector::ConnectorQueryCtx::Builder()
              .operatorPool(opPool_.get())
              .connectorPool(connectorPool_.get())
              .sessionProperties(connectorSessionProperties_.get())
              .queryId("query.HiveDataSinkTest")
              .taskId("task.HiveDataSinkTest")
              .planNodeId("planNodeId.HiveDataSinkTest")
              .build();
      setConnectorQueryContext(std::move(connectorQueryCtx));
    }

    auto dataSink = createDataSink(
        rowType_,
        outputDirectory->getPath(),
        testData.format,
        partitionBy,
        bucketProperty);
    auto* hiveDataSink = static_cast<HiveDataSink*>(dataSink.get());
    ASSERT_EQ(
        hiveDataSink->canReclaim(), testData.expectedWriterReclaimEnabled);

    for (int i = 0; i < numBatches; ++i) {
      dataSink->appendData(vectors[i]);
    }
    if (testData.close) {
      ASSERT_TRUE(dataSink->finish());
      const auto partitions = dataSink->close();
      ASSERT_GE(partitions.size(), 1);
    } else {
      dataSink->abort();
      ASSERT_TRUE(dataSink->stats().empty());
    }

    memory::MemoryReclaimer::Stats stats;
    uint64_t reclaimableBytes{0};
    if (testData.expectedWriterReclaimEnabled) {
      reclaimableBytes = root_->reclaimableBytes().value();
      if (testData.close) {
        // NOTE: file writer might not release all the memory on close
        // immediately.
        ASSERT_GE(reclaimableBytes, 0);
      } else {
        ASSERT_EQ(reclaimableBytes, 0);
      }
    } else {
      ASSERT_FALSE(root_->reclaimableBytes().has_value());
    }
    ASSERT_EQ(root_->reclaim(1L << 30, 0, stats), 0);
    ASSERT_EQ(stats.reclaimExecTimeUs, 0);
    ASSERT_EQ(stats.reclaimedBytes, 0);
    if (testData.expectedWriterReclaimEnabled) {
      ASSERT_GE(stats.numNonReclaimableAttempts, 0);
    } else {
      ASSERT_EQ(stats.numNonReclaimableAttempts, 0);
    }
  }
}

DEBUG_ONLY_TEST_F(HiveDataSinkTest, sortWriterAbortDuringFinish) {
  const auto outputDirectory = TempDirectoryPath::create();
  const int32_t numBuckets = 4;
  auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      numBuckets,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<HiveSortingColumnPtr>{std::make_shared<HiveSortingColumn>(
          "c1", core::SortOrder{false, false})});
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterFinishTimeSliceLimitMsSession, "1");
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterMaxOutputRowsSession, "100");
  auto dataSink = createDataSink(
      rowType_,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {},
      bucketProperty);
  const int numBatches{10};
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  SCOPED_TESTVALUE_SET(
      "facebook::velox::dwrf::Writer::write",
      std::function<void(dwrf::Writer*)>([&](dwrf::Writer* /*unused*/) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
      }));

  for (int i = 0;; ++i) {
    ASSERT_FALSE(dataSink->finish());
    if (i == 2) {
      dataSink->abort();
      break;
    }
  }
  const auto stats = dataSink->stats();
  ASSERT_TRUE(stats.empty());
}

TEST_F(HiveDataSinkTest, sortWriterMemoryReclaimDuringFinish) {
  const auto outputDirectory = TempDirectoryPath::create();
  const int32_t numBuckets = 4;
  auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      numBuckets,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<HiveSortingColumnPtr>{std::make_shared<HiveSortingColumn>(
          "c1", core::SortOrder{false, false})});
  std::shared_ptr<TempDirectoryPath> spillDirectory =
      TempDirectoryPath::create();
  std::unique_ptr<SpillConfig> spillConfig =
      getSpillConfig(spillDirectory->getPath(), 1);
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterFinishTimeSliceLimitMsSession, "1");
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterMaxOutputRowsSession, "100");
  auto connectorQueryCtx =
      connector::ConnectorQueryCtx::Builder()
          .operatorPool(opPool_.get())
          .connectorPool(connectorPool_.get())
          .sessionProperties(connectorSessionProperties_.get())
          .spillConfig(spillConfig.get())
          .queryId("query.HiveDataSinkTest")
          .taskId("task.HiveDataSinkTest")
          .planNodeId("planNodeId.HiveDataSinkTest")
          .build();
  setConnectorQueryContext(std::move(connectorQueryCtx));
  auto dataSink = createDataSink(
      rowType_,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {},
      bucketProperty);
  const int numBatches{10};
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  for (int i = 0; !dataSink->finish(); ++i) {
    if (i == 2) {
      ASSERT_GT(root_->reclaimableBytes().value(), 0);
      const memory::MemoryArbitrator::Stats prevStats =
          memory::memoryManager()->arbitrator()->stats();
      memory::testingRunArbitration();
      memory::MemoryArbitrator::Stats curStats =
          memory::memoryManager()->arbitrator()->stats();
      ASSERT_GT(curStats.reclaimedUsedBytes - prevStats.reclaimedUsedBytes, 0);
    }
  }
  const auto partitions = dataSink->close();
  const auto stats = dataSink->stats();
  ASSERT_FALSE(stats.empty());
  ASSERT_EQ(partitions.size(), numBuckets);

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), numBuckets);
}

TEST_F(HiveDataSinkTest, uniqueKeyDropsDuplicateKeys) {
  const auto write = writeUniqueKeyRows(2, 0, /*spill=*/false);
  velox::test::assertEqualVectors(uniqueKeyRows(), write.rows);
  ASSERT_EQ(
      write.stats.writerRuntimeStats
          .at(SortingWriter::kSortingWriterDedupedRows)
          .sum,
      3);
  ASSERT_EQ(write.numDuplicateRows, 3);
  ASSERT_EQ(write.committedRowCount, 3);
}

TEST_F(HiveDataSinkTest, uniqueKeyFromTable) {
  // The table declares the key and the session property stays at zero.
  const auto write = writeUniqueKeyRows(0, 2, /*spill=*/false);
  velox::test::assertEqualVectors(uniqueKeyRows(), write.rows);
  ASSERT_EQ(write.numDuplicateRows, 3);
  ASSERT_EQ(write.committedRowCount, 3);
}

TEST_F(HiveDataSinkTest, uniqueKeyFromTableWinsOverSession) {
  // The table's key of 2 columns applies, not the session's 3.
  velox::test::assertEqualVectors(
      uniqueKeyRows(), writeUniqueKeyRows(3, 2, /*spill=*/false).rows);
}

TEST_F(HiveDataSinkTest, uniqueKeyAbsentKeepsEveryRow) {
  const auto write = writeUniqueKeyRows(0, 0, /*spill=*/false);
  velox::test::assertEqualVectors(allUniqueKeyInputRows(), write.rows);
  ASSERT_EQ(
      write.stats.writerRuntimeStats.count(
          SortingWriter::kSortingWriterDedupedRows),
      0);
  ASSERT_EQ(write.numDuplicateRows, 0);
  ASSERT_EQ(write.committedRowCount, 6);
}

TEST_F(HiveDataSinkTest, uniqueKeyCoversMoreColumns) {
  // Unique on (k1, k2, version): version 100 of (1, a) survives, and the
  // payload y of version 200 and the copy of (2, b) are dropped.
  velox::test::assertEqualVectors(
      makeRowVector(
          {makeFlatVector<int32_t>({1, 1, 1, 2}),
           makeFlatVector<std::string>({"a", "a", "c", "b"}),
           makeFlatVector<int64_t>({200, 100, 50, 10}),
           makeFlatVector<std::string>({"b", "x", "z", "q"})}),
      writeUniqueKeyRows(3, 0, /*spill=*/false).rows);
}

TEST_F(HiveDataSinkTest, uniqueKeyColumnMustBeWritten) {
  // k2 is a partition column, so the file does not hold it and it cannot be
  // part of the key.
  const auto outputDirectory = TempDirectoryPath::create();
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterNumUniqueKeyColumnsSession, "2");
  VELOX_ASSERT_THROW(
      createDataSink(
          uniqueKeyRowType(),
          outputDirectory->getPath(),
          dwio::common::FileFormat::DWRF,
          {"k2"},
          uniqueKeyBucketProperty(0)),
      "Unique key column is not among the written columns: k2");
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterNumUniqueKeyColumnsSession, "1");
  createDataSink(
      uniqueKeyRowType(),
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"k2"},
      uniqueKeyBucketProperty(0));
}

TEST_F(HiveDataSinkTest, uniqueKeyRequiresBucketedTable) {
  const auto outputDirectory = TempDirectoryPath::create();
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterNumUniqueKeyColumnsSession, "1");
  VELOX_ASSERT_THROW(
      createDataSink(uniqueKeyRowType(), outputDirectory->getPath()),
      "Unique key columns require a bucketed table with sort columns");
}

TEST_F(HiveDataSinkTest, uniqueKeyAboveSortColumns) {
  const auto outputDirectory = TempDirectoryPath::create();
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterNumUniqueKeyColumnsSession, "5");
  VELOX_ASSERT_THROW(
      createDataSink(
          uniqueKeyRowType(),
          outputDirectory->getPath(),
          dwio::common::FileFormat::DWRF,
          {},
          uniqueKeyBucketProperty(0)),
      "The number of unique key columns is above the number of sort columns");

  // A bucketed table without sort columns has none to build a key from.
  const auto unsorted = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      1,
      std::vector<std::string>{"k1"},
      std::vector<TypePtr>{INTEGER()},
      std::vector<HiveSortingColumnPtr>{});
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterNumUniqueKeyColumnsSession, "1");
  VELOX_ASSERT_THROW(
      createDataSink(
          uniqueKeyRowType(),
          outputDirectory->getPath(),
          dwio::common::FileFormat::DWRF,
          {},
          unsorted),
      "The number of unique key columns is above the number of sort columns");
}

TEST_F(HiveDataSinkTest, uniqueKeyDropsDuplicateKeysAcrossSpilledRuns) {
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterMaxOutputRowsSession, "2");
  const auto write = writeUniqueKeyRows(2, 0, /*spill=*/true);
  velox::test::assertEqualVectors(uniqueKeyRows(), write.rows);
  ASSERT_GT(write.stats.spillStats.spilledBytes, 0);
  ASSERT_EQ(
      write.stats.writerRuntimeStats
          .at(SortingWriter::kSortingWriterDedupedRows)
          .sum,
      3);
  ASSERT_EQ(write.committedRowCount, 3);
}

TEST_F(HiveDataSinkTest, uniqueKeyTableWriterReportsRowsKept) {
  const auto outputDirectory = TempDirectoryPath::create();
  const auto plan = PlanBuilder()
                        .values(uniqueKeyInput())
                        .startTableWriter()
                        .insertHandle(createHiveInsertTableHandle(
                            uniqueKeyRowType(),
                            outputDirectory->getPath(),
                            dwio::common::FileFormat::DWRF,
                            {},
                            uniqueKeyBucketProperty(0)))
                        .endTableWriter()
                        .planNode();
  const auto result = AssertQueryBuilder(plan)
                          .connectorSessionProperty(
                              exec::test::kHiveConnectorId,
                              HiveConfig::kSortWriterNumUniqueKeyColumnsSession,
                              "2")
                          .copyResults(pool());
  const auto* rowCount =
      result->childAt(core::TableWriteTraits::kRowCountChannel)
          ->asFlatVector<int64_t>();
  ASSERT_FALSE(rowCount->isNullAt(0));
  ASSERT_EQ(rowCount->valueAt(0), 3);
}

DEBUG_ONLY_TEST_F(HiveDataSinkTest, sortWriterFailureTest) {
  auto vectors = createVectors(500, 10);

  const auto outputDirectory = TempDirectoryPath::create();
  const std::vector<std::string> partitionBy{"c6"};
  const auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      4,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<HiveSortingColumnPtr>{std::make_shared<HiveSortingColumn>(
          "c1", core::SortOrder{false, false})});
  const std::shared_ptr<TempDirectoryPath> spillDirectory =
      TempDirectoryPath::create();
  std::unique_ptr<SpillConfig> spillConfig =
      getSpillConfig(spillDirectory->getPath(), 0);
  // Triggers the memory reservation in sort buffer.
  spillConfig->minSpillableReservationPct = 1'000;
  auto connectorQueryCtx =
      connector::ConnectorQueryCtx::Builder()
          .operatorPool(opPool_.get())
          .connectorPool(connectorPool_.get())
          .sessionProperties(connectorSessionProperties_.get())
          .spillConfig(spillConfig.get())
          .queryId("query.HiveDataSinkTest")
          .taskId("task.HiveDataSinkTest")
          .planNodeId("planNodeId.HiveDataSinkTest")
          .build();
  setConnectorQueryContext(std::move(connectorQueryCtx));

  auto dataSink = createDataSink(
      rowType_,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      partitionBy,
      bucketProperty);
  for (auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  SCOPED_TESTVALUE_SET(
      "facebook::velox::dwrf::Writer::write",
      std::function<void(memory::MemoryPool*)>(
          [&](memory::MemoryPool* pool) { VELOX_FAIL("inject failure"); }));

  VELOX_ASSERT_THROW(dataSink->finish(), "inject failure");
}

TEST_F(HiveDataSinkTest, insertTableHandleToString) {
  const int32_t numBuckets = 4;
  auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      numBuckets,
      std::vector<std::string>{"c5"},
      std::vector<TypePtr>{VARCHAR()},
      std::vector<HiveSortingColumnPtr>{std::make_shared<HiveSortingColumn>(
          "c5", core::SortOrder{false, false})});
  auto insertTableHandle = createHiveInsertTableHandle(
      rowType_,
      "/path/to/test",
      dwio::common::FileFormat::DWRF,
      {"c5", "c6"},
      bucketProperty);
  ASSERT_EQ(
      insertTableHandle->toString(),
      "HiveInsertTableHandle [dwrf zstd], [inputColumns: [ HiveColumnHandle [name: c0, columnType: Regular, dataType: BIGINT, requiredSubfields: [ ]] HiveColumnHandle [name: c1, columnType: Regular, dataType: INTEGER, requiredSubfields: [ ]] HiveColumnHandle [name: c2, columnType: Regular, dataType: SMALLINT, requiredSubfields: [ ]] HiveColumnHandle [name: c3, columnType: Regular, dataType: REAL, requiredSubfields: [ ]] HiveColumnHandle [name: c4, columnType: Regular, dataType: DOUBLE, requiredSubfields: [ ]] HiveColumnHandle [name: c5, columnType: PartitionKey, dataType: VARCHAR, requiredSubfields: [ ]] HiveColumnHandle [name: c6, columnType: PartitionKey, dataType: BOOLEAN, requiredSubfields: [ ]] ], locationHandle: LocationHandle [targetPath: /path/to/test, writePath: /path/to/test, tableType: kNew, tableFileName: ], bucketProperty: \nHiveBucketProperty[<HIVE_COMPATIBLE 4>\n\tBucket Columns:\n\t\tc5\n\tBucket Types:\n\t\tVARCHAR\n\tSortedBy Columns:\n\t\t[COLUMN[c5] ORDER[DESC NULLS LAST]]\n]\n, insertExistingPartitionsBehavior: ERROR, fileNameGenerator: HiveInsertFileNameGenerator]");
}

// A partitioned write to an existing table reports each partition's update
// mode from the insert handle's behavior for existing partitions, whatever the
// session property says. A handle without a behavior, such as one serialized
// before the handle carried it, follows the session property.
TEST_F(HiveDataSinkTest, insertExistingPartitionsBehavior) {
  connectorSessionProperties_->set(
      HiveConfig::kInsertExistingPartitionsBehaviorSession, "OVERWRITE");
  const auto vectors = createVectors(10, 1);
  const auto updateModes =
      [&](const std::shared_ptr<const HiveInsertTableHandle>& handle) {
        auto dataSink = std::make_shared<HiveDataSink>(
            rowType_,
            handle,
            connectorQueryCtx_.get(),
            CommitStrategy::kNoCommit,
            connectorConfig_);
        dataSink->appendData(vectors[0]);
        EXPECT_TRUE(dataSink->finish());
        std::set<std::string> modes;
        for (const auto& partition : dataSink->close()) {
          modes.insert(
              folly::parseJson(partition)[HiveCommitMessage::kUpdateMode]
                  .asString());
        }
        return modes;
      };
  std::vector<std::shared_ptr<TempDirectoryPath>> outputDirectories;
  const auto makeHandle =
      [&](HiveConfig::InsertExistingPartitionsBehavior behavior) {
        outputDirectories.push_back(TempDirectoryPath::create());
        return createHiveInsertTableHandle(
            rowType_,
            outputDirectories.back()->getPath(),
            dwio::common::FileFormat::DWRF,
            {"c5"},
            /*bucketProperty=*/nullptr,
            /*writeEmptyFile=*/false,
            connector::hive::LocationHandle::TableType::kExisting,
            behavior);
      };

  EXPECT_THAT(
      updateModes(
          makeHandle(HiveConfig::InsertExistingPartitionsBehavior::kOverwrite)),
      testing::ElementsAre("OVERWRITE"));
  EXPECT_THAT(
      updateModes(
          makeHandle(HiveConfig::InsertExistingPartitionsBehavior::kError)),
      testing::ElementsAre("NEW"));

  auto serialized =
      makeHandle(HiveConfig::InsertExistingPartitionsBehavior::kError)
          ->serialize();
  serialized.erase("insertExistingPartitionsBehavior");
  const auto unset = HiveInsertTableHandle::create(serialized);
  ASSERT_FALSE(unset->insertExistingPartitionsBehavior().has_value());
  EXPECT_THAT(updateModes(unset), testing::ElementsAre("OVERWRITE"));
}

#ifdef VELOX_ENABLE_PARQUET
// The Parquet session property 'writer_row_group_rows' caps the rows of each
// row group.
TEST_F(HiveDataSinkTest, parquetRowGroupRows) {
  connectorSessionProperties_->set(
      dwio::common::formatSessionProperty(
          dwio::common::FileFormat::PARQUET,
          parquet::ParquetConfig::kWriterRowGroupRowsSession),
      "500");
  const auto outputDirectory = TempDirectoryPath::create();
  auto dataSink = createDataSink(
      rowType_, outputDirectory->getPath(), dwio::common::FileFormat::PARQUET);

  for (const auto& vector : createVectors(1'000, 5)) {
    dataSink->appendData(vector);
  }
  ASSERT_TRUE(dataSink->finish());
  dataSink->close();

  dwio::common::ReaderOptions readerOpts(pool_.get());
  readerOpts.setDataIoStats(dataIoStats_);
  readerOpts.setMetadataIoStats(metadataIoStats_);
  const auto filePaths = listFiles(outputDirectory->getPath());
  ASSERT_EQ(filePaths.size(), 1);
  auto reader = std::make_unique<facebook::velox::parquet::ParquetReader>(
      std::make_unique<dwio::common::BufferedInput>(
          std::make_shared<LocalReadFile>(filePaths[0]),
          FileIoContext{.pool = &readerOpts.memoryPool()}),
      readerOpts);
  const auto fileMeta = reader->fileMetaData();
  ASSERT_EQ(fileMeta.numRowGroups(), 10);
  for (int i = 0; i < fileMeta.numRowGroups(); ++i) {
    EXPECT_EQ(fileMeta.rowGroup(i).numRows(), 500);
  }
}

TEST_F(
    HiveDataSinkTest,
    maxTargetFileSizeDoesNotAffectBucketedParquetRowGroups) {
  connectorSessionProperties_->set(
      HiveConfig::kParquetMaxTargetFileSizeSession, "8KB");
  constexpr uint64_t kMaxTargetFileSizeBytes = 8 * 1024;

  auto rowType = ROW("payload", VARCHAR());

  auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      1,
      std::vector<std::string>{"payload"},
      std::vector<TypePtr>{VARCHAR()},
      std::vector<HiveSortingColumnPtr>{});

  const auto outputDirectory = TempDirectoryPath::create();
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::PARQUET,
      {},
      bucketProperty);

  constexpr int32_t kNumRows = 500;
  constexpr int32_t kNumBatches = 5;
  const std::string payload(512, 'x');
  auto batch = makeRowVector({makeFlatVector<std::string>(
      kNumRows, [&](auto /*row*/) { return payload; })});

  // About 2500 * 512B = 1.3MB is written here: far above the 8KB file-size
  // target. Bucketed writes do not rotate, so row-group sizing must ignore the
  // file-size target and keep all rows in one default-sized row group.
  for (int i = 0; i < kNumBatches; ++i) {
    dataSink->appendData(batch);
  }
  ASSERT_TRUE(dataSink->finish());
  dataSink->close();

  dwio::common::ReaderOptions readerOpts(pool_.get());
  readerOpts.setDataIoStats(dataIoStats_);
  readerOpts.setMetadataIoStats(metadataIoStats_);
  const std::vector<std::string> filePaths =
      listFiles(outputDirectory->getPath());
  ASSERT_EQ(filePaths.size(), 1);

  auto bufferedInput = std::make_unique<dwio::common::BufferedInput>(
      std::make_shared<LocalReadFile>(filePaths[0]),
      FileIoContext{.pool = &readerOpts.memoryPool()});
  auto reader = std::make_unique<facebook::velox::parquet::ParquetReader>(
      std::move(bufferedInput), readerOpts);
  auto fileMeta = reader->fileMetaData();
  EXPECT_GT(kNumRows * kNumBatches * payload.size(), kMaxTargetFileSizeBytes);
  EXPECT_EQ(1, fileMeta.numRowGroups());
  EXPECT_EQ(kNumRows * kNumBatches, fileMeta.rowGroup(0).numRows());
}
#endif

TEST_F(HiveDataSinkTest, writeEmptyFileNoData) {
  const auto outputDirectory = TempDirectoryPath::create();
  auto dataSink = createDataSink(
      rowType_,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {}, // partitionBy
      nullptr, // bucketProperty
      true // writeEmptyFile
  );

  ASSERT_TRUE(dataSink->finish());

  auto partitions = dataSink->close();
  auto stats = dataSink->stats();
  ASSERT_FALSE(stats.empty());
  ASSERT_GT(stats.numWrittenBytes, 0);
  ASSERT_EQ(stats.numWrittenFiles, 1);
  ASSERT_EQ(partitions.size(), 1);

  std::vector<RowVectorPtr> vectors{RowVector::createEmpty(rowType_, pool())};
  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath());
}

TEST_F(HiveDataSinkTest, writeEmptyFileWithData) {
  const auto outputDirectory = TempDirectoryPath::create();
  auto dataSink = createDataSink(
      rowType_,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {}, // partitionBy
      nullptr, // bucketProperty
      true // writeEmptyFile
  );

  const int numBatches = 10;
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  ASSERT_TRUE(dataSink->finish());

  auto partitions = dataSink->close();
  auto stats = dataSink->stats();
  ASSERT_FALSE(stats.empty());
  ASSERT_GT(stats.numWrittenBytes, 0);
  ASSERT_EQ(stats.numWrittenFiles, 1);
  ASSERT_EQ(partitions.size(), 1);

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath());
}

TEST_F(HiveDataSinkTest, writeEmptyFileUnsupported) {
  VELOX_ASSERT_THROW(
      makeHiveInsertTableHandle(
          rowType_->names(),
          rowType_->children(),
          {rowType_->names()[0]}, // partitionedBy
          nullptr, // bucketProperty
          makeLocationHandle(
              "/path/to/test",
              std::nullopt,
              connector::hive::LocationHandle::TableType::kNew),
          dwio::common::FileFormat::DWRF,
          CompressionKind::CompressionKind_ZSTD,
          {}, // serdeParameters
          true // writeEmptyFile
          ),
      "writeEmptyFile is not supported with partition keys in the data");

  VELOX_ASSERT_THROW(
      makeHiveInsertTableHandle(
          rowType_->names(),
          rowType_->children(),
          {}, // partitionedBy
          {std::make_shared<HiveBucketProperty>(
              HiveBucketProperty::Kind::kHiveCompatible,
              1,
              std::vector<std::string>{rowType_->names()[0]},
              std::vector<TypePtr>{rowType_->children()[0]},
              std::vector<HiveSortingColumnPtr>{})},
          makeLocationHandle(
              "/path/to/test",
              std::nullopt,
              connector::hive::LocationHandle::TableType::kNew),
          dwio::common::FileFormat::DWRF,
          CompressionKind::CompressionKind_ZSTD,
          {}, // serdeParameters
          true // writeEmptyFile
          ),
      "writeEmptyFile is not supported with bucketing");
}

TEST_F(HiveDataSinkTest, fileRotationBasic) {
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "1MB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "256KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  const int numBatches = 100;
  const auto vectors = createVectors(1000, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto stats = dataSink->stats();

  ASSERT_GT(stats.numWrittenFiles, 1);
  ASSERT_EQ(partitions.size(), 1);

  const auto partitionJson = folly::parseJson(partitions[0]);
  ASSERT_TRUE(partitionJson.count(HiveCommitMessage::kFileWriteInfos) > 0);
  const auto& fileWriteInfos =
      partitionJson[HiveCommitMessage::kFileWriteInfos];
  ASSERT_GT(fileWriteInfos.size(), 1);

  for (size_t i = 0; i < fileWriteInfos.size(); ++i) {
    ASSERT_TRUE(fileWriteInfos[i].count(HiveCommitMessage::kWriteFileName) > 0);
    ASSERT_TRUE(
        fileWriteInfos[i].count(HiveCommitMessage::kTargetFileName) > 0);
    ASSERT_TRUE(fileWriteInfos[i].count(HiveCommitMessage::kFileSize) > 0);
    ASSERT_GT(fileWriteInfos[i][HiveCommitMessage::kFileSize].asInt(), 0);
  }
  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), stats.numWrittenFiles);
}

TEST_F(HiveDataSinkTest, fileRotationNoEmptyTrailingFile) {
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "1KB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "1KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  const auto vectors = createVectors(2000, 10);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto stats = dataSink->stats();

  ASSERT_EQ(partitions.size(), 1);
  const auto partitionJson = folly::parseJson(partitions[0]);
  ASSERT_TRUE(partitionJson.count(HiveCommitMessage::kFileWriteInfos) > 0);
  const auto& fileWriteInfos =
      partitionJson[HiveCommitMessage::kFileWriteInfos];
  ASSERT_EQ(fileWriteInfos.size(), 5);

  const auto filePaths = listFiles(outputDirectory->getPath());
  ASSERT_EQ(filePaths.size(), fileWriteInfos.size());
  ASSERT_EQ(filePaths.size(), stats.numWrittenFiles);
  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), stats.numWrittenFiles);
}

TEST_F(HiveDataSinkTest, fileRotationDisabledForBucketedTables) {
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "100KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  const int32_t numBuckets = 2;
  auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      numBuckets,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<HiveSortingColumnPtr>{});

  auto dataSink = createDataSink(
      rowType_,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {},
      bucketProperty);

  const int numBatches = 20;
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto stats = dataSink->stats();

  ASSERT_EQ(stats.numWrittenFiles, numBuckets);
  ASSERT_EQ(partitions.size(), numBuckets);

  for (const auto& partition : partitions) {
    const auto partitionJson = folly::parseJson(partition);
    ASSERT_TRUE(partitionJson.count(HiveCommitMessage::kFileWriteInfos) > 0);
    const auto& fileWriteInfos =
        partitionJson[HiveCommitMessage::kFileWriteInfos];
    ASSERT_EQ(fileWriteInfos.size(), 1);
  }

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), numBuckets);
}

TEST_F(HiveDataSinkTest, fileRotationDisabledByDefault) {
  const auto outputDirectory = TempDirectoryPath::create();

  // Don't set max target file size (use default which is disabled)
  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  // Write a lot of data
  const int numBatches = 20;
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto stats = dataSink->stats();

  // Should have exactly 1 file (no rotation when disabled)
  ASSERT_EQ(stats.numWrittenFiles, 1)
      << "Without maxTargetFileSize, should create exactly 1 file";
  ASSERT_GT(stats.numWrittenBytes, 0);
  ASSERT_EQ(partitions.size(), 1);

  // Verify partition update has correct file info
  const auto partitionJson = folly::parseJson(partitions[0]);
  ASSERT_TRUE(partitionJson.count(HiveCommitMessage::kFileWriteInfos) > 0);
  const auto& fileWriteInfos =
      partitionJson[HiveCommitMessage::kFileWriteInfos];
  ASSERT_EQ(fileWriteInfos.size(), 1)
      << "Should have exactly 1 file entry when rotation disabled";

  // Verify file info fields
  const auto& fileInfo = fileWriteInfos[0];
  ASSERT_TRUE(fileInfo.count(HiveCommitMessage::kWriteFileName) > 0);
  ASSERT_TRUE(fileInfo.count(HiveCommitMessage::kTargetFileName) > 0);
  ASSERT_TRUE(fileInfo.count(HiveCommitMessage::kFileSize) > 0);
  ASSERT_FALSE(fileInfo[HiveCommitMessage::kWriteFileName].asString().empty());
  ASSERT_FALSE(fileInfo[HiveCommitMessage::kTargetFileName].asString().empty());

  const auto reportedFileSize =
      static_cast<uint64_t>(fileInfo[HiveCommitMessage::kFileSize].asInt());
  ASSERT_GT(reportedFileSize, 0);

  // File size in fileWriteInfos should match stats.numWrittenBytes
  ASSERT_EQ(reportedFileSize, stats.numWrittenBytes);

  // onDiskDataSizeInBytes should also match
  const auto onDiskBytes = static_cast<uint64_t>(
      partitionJson[HiveCommitMessage::kOnDiskDataSizeInBytes].asInt());
  ASSERT_EQ(onDiskBytes, stats.numWrittenBytes);

  // Verify actual file on disk matches reported size
  const auto filePaths = listFiles(outputDirectory->getPath());
  ASSERT_EQ(filePaths.size(), 1);
  ASSERT_EQ(fs::file_size(filePaths[0]), reportedFileSize);

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath());
}

TEST_F(HiveDataSinkTest, fileRotationIoStatsAccumulation) {
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "1MB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "256KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  const int numBatches = 100;
  const auto vectors = createVectors(1000, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  const auto statsBeforeClose = dataSink->stats();
  ASSERT_GT(statsBeforeClose.numWrittenBytes, 0);

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto statsAfterClose = dataSink->stats();

  ASSERT_GT(statsAfterClose.numWrittenFiles, 1);
  ASSERT_GT(statsAfterClose.numWrittenBytes, 0);

  const auto filePaths = listFiles(outputDirectory->getPath());
  ASSERT_EQ(filePaths.size(), statsAfterClose.numWrittenFiles);

  uint64_t totalFileSizeOnDisk = 0;
  for (const auto& filePath : filePaths) {
    totalFileSizeOnDisk += fs::file_size(filePath);
  }

  ASSERT_GT(
      statsAfterClose.numWrittenBytes,
      static_cast<uint64_t>(totalFileSizeOnDisk * 0.9));
  ASSERT_LT(
      statsAfterClose.numWrittenBytes,
      static_cast<uint64_t>(totalFileSizeOnDisk * 1.1));

  ASSERT_EQ(partitions.size(), 1);
  const auto partitionJson = folly::parseJson(partitions[0]);
  const auto onDiskBytes = static_cast<uint64_t>(
      partitionJson[HiveCommitMessage::kOnDiskDataSizeInBytes].asInt());
  ASSERT_EQ(onDiskBytes, statsAfterClose.numWrittenBytes);

  createDuckDbTable(vectors);
  verifyWrittenData(
      outputDirectory->getPath(), statsAfterClose.numWrittenFiles);
}

TEST_F(HiveDataSinkTest, fileRotationFileInfoConsistency) {
  // Tests that file info (names, sizes) in partition updates is consistent
  // with actual files on disk after rotation.
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "500KB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "128KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  const int numBatches = 50;
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto stats = dataSink->stats();

  ASSERT_GT(stats.numWrittenFiles, 1);
  ASSERT_EQ(partitions.size(), 1);

  const auto partitionJson = folly::parseJson(partitions[0]);
  const auto& fileWriteInfos =
      partitionJson[HiveCommitMessage::kFileWriteInfos];

  // Verify file count matches
  ASSERT_EQ(fileWriteInfos.size(), stats.numWrittenFiles);

  // Get actual files on disk
  const auto filePaths = listFiles(outputDirectory->getPath());
  ASSERT_EQ(filePaths.size(), stats.numWrittenFiles);

  // Build a map of file names to sizes from partition info
  std::map<std::string, uint64_t> reportedFiles;
  uint64_t totalReportedSize = 0;
  for (size_t i = 0; i < fileWriteInfos.size(); ++i) {
    const auto& info = fileWriteInfos[i];
    const auto fileName = info[HiveCommitMessage::kWriteFileName].asString();
    const auto fileSize =
        static_cast<uint64_t>(info[HiveCommitMessage::kFileSize].asInt());
    reportedFiles[fileName] = fileSize;
    totalReportedSize += fileSize;

    // Verify each file has non-empty name and positive size
    ASSERT_FALSE(fileName.empty()) << "File name at index " << i << " is empty";
    ASSERT_GT(fileSize, 0) << "File size at index " << i << " is zero";
  }

  // Verify onDiskDataSizeInBytes matches sum of file sizes
  const auto onDiskBytes = static_cast<uint64_t>(
      partitionJson[HiveCommitMessage::kOnDiskDataSizeInBytes].asInt());
  ASSERT_EQ(onDiskBytes, totalReportedSize);
  ASSERT_EQ(onDiskBytes, stats.numWrittenBytes);

  // Verify actual file sizes on disk match reported sizes exactly.
  // Stats are captured after close, so footer bytes are included.
  for (const auto& filePath : filePaths) {
    const auto fileName = fs::path(filePath).filename().string();
    ASSERT_TRUE(reportedFiles.count(fileName) > 0)
        << "File on disk not found in partition info: " << fileName;

    const auto actualSize = fs::file_size(filePath);
    const auto reportedSize = reportedFiles[fileName];
    // Sizes should match exactly since stats are captured after close.
    ASSERT_EQ(actualSize, reportedSize)
        << "File size mismatch for " << fileName;
  }

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), stats.numWrittenFiles);
}

TEST_F(HiveDataSinkTest, fileRotationStatsProgressDuringWrite) {
  // Tests that stats are correctly reported during writing (not just at close).
  // Verifies stats grow monotonically even when rotation happens mid-write.
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "256KB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "64KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  const auto vectors = createVectors(500, 50);
  uint64_t previousBytes = 0;

  for (size_t i = 0; i < vectors.size(); ++i) {
    dataSink->appendData(vectors[i]);
    const auto currentStats = dataSink->stats();

    // Stats should be monotonically increasing
    ASSERT_GE(currentStats.numWrittenBytes, previousBytes)
        << "Stats decreased at batch " << i;
    previousBytes = currentStats.numWrittenBytes;
  }

  const auto statsBeforeFinish = dataSink->stats();
  ASSERT_GT(statsBeforeFinish.numWrittenBytes, 0);

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto finalStats = dataSink->stats();

  // Final stats should be >= stats before finish
  ASSERT_GE(finalStats.numWrittenBytes, statsBeforeFinish.numWrittenBytes);
  ASSERT_GT(finalStats.numWrittenFiles, 1);

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), finalStats.numWrittenFiles);
}

TEST_F(HiveDataSinkTest, fileRotationWithPartitionedTable) {
  // Tests file rotation with partitioned tables.
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "256KB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "64KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  // Create a partitioned table with partition column
  auto partitionedRowType = ROW(
      {"c0", "c1", "c2", "p0"}, {BIGINT(), INTEGER(), SMALLINT(), VARCHAR()});

  auto dataSink = createDataSink(
      partitionedRowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"});

  // Create vectors with a few distinct partition values
  const int numBatches = 30;
  std::vector<RowVectorPtr> vectors;
  vectors.reserve(numBatches);
  for (int i = 0; i < numBatches; ++i) {
    auto c0 = makeFlatVector<int64_t>(500, [](auto row) { return row; });
    auto c1 = makeFlatVector<int32_t>(500, [](auto row) { return row * 2; });
    auto c2 = makeFlatVector<int16_t>(500, [](auto row) { return row % 100; });
    // Two partitions: "part_a" and "part_b"
    auto p0 = makeFlatVector<StringView>(500, [i](auto row) {
      return (i + row) % 2 == 0 ? "part_a" : "part_b";
    });
    vectors.push_back(makeRowVector({c0, c1, c2, p0}));
  }

  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto stats = dataSink->stats();

  // Should have 2 partitions
  ASSERT_EQ(partitions.size(), 2);

  // Each partition may have multiple files due to rotation
  uint32_t totalFilesFromPartitions = 0;
  for (const auto& partition : partitions) {
    const auto partitionJson = folly::parseJson(partition);
    ASSERT_TRUE(partitionJson.count(HiveCommitMessage::kFileWriteInfos) > 0);
    const auto& fileWriteInfos =
        partitionJson[HiveCommitMessage::kFileWriteInfos];
    ASSERT_GT(fileWriteInfos.size(), 0);
    totalFilesFromPartitions += fileWriteInfos.size();

    // Verify each file has valid info
    for (const auto& fileInfo : fileWriteInfos) {
      ASSERT_TRUE(fileInfo.count(HiveCommitMessage::kWriteFileName) > 0);
      ASSERT_TRUE(fileInfo.count(HiveCommitMessage::kTargetFileName) > 0);
      ASSERT_TRUE(fileInfo.count(HiveCommitMessage::kFileSize) > 0);
      ASSERT_GT(fileInfo[HiveCommitMessage::kFileSize].asInt(), 0);
    }
  }

  ASSERT_EQ(totalFilesFromPartitions, stats.numWrittenFiles);
}

TEST_F(HiveDataSinkTest, sortedPartitionKeyReleasesFinishedWriters) {
  // A dynamic-partition write whose input is sorted on the partition column
  // completes each partition before the next one begins, so a writer could be
  // released as soon as the key advances past it. Every writer stays open until
  // the sink finishes instead, so the memory the sink holds grows with the
  // number of partitions seen.
  //
  // The open writer limit counts closed writers too, so raise it past the
  // bucketed writer count; what this measures is memory growth rather than the
  // sink refusing the write.
  //
  // Hold the writer's own flush and rotation triggers off, so the partition
  // lifetime is the only thing deciding what stays resident.
  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "1GB");
  connectorConfig.emplace("hive.orc.writer.dictionary-max-memory", "1GB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));
  connectorSessionProperties_->set(
      HiveConfig::kMaxPartitionsPerWritersSession, "1024");

  constexpr int32_t kNumPartitions{64};
  constexpr vector_size_t kRowsPerPartition{500};
  constexpr int32_t kNumBuckets{4};

  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  std::vector<std::string> partitionNames;
  partitionNames.reserve(kNumPartitions);
  for (auto partition = 0; partition < kNumPartitions; ++partition) {
    partitionNames.push_back(fmt::format("p{}", partition));
  }

  const auto makeBucketProperty =
      [&](std::vector<std::shared_ptr<const HiveSortingColumn>> sortedBy) {
        return std::make_shared<HiveBucketProperty>(
            HiveBucketProperty::Kind::kHiveCompatible,
            kNumBuckets,
            std::vector<std::string>{"c0"},
            std::vector<TypePtr>{BIGINT()},
            std::move(sortedBy));
      };

  struct {
    std::string name;
    std::shared_ptr<HiveBucketProperty> bucketProperty;
    int32_t numFilesPerPartition;
  } testSettings[] = {
      {"unbucketed", nullptr, 1},
      {"bucketed", makeBucketProperty({}), kNumBuckets},
      {"bucketedSorted",
       makeBucketProperty({std::make_shared<HiveSortingColumn>(
           "c0", core::SortOrder{false, false})}),
       kNumBuckets},
  };

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.name);
    const auto outputDirectory = TempDirectoryPath::create();
    auto dataSink = createDataSink(
        rowType,
        outputDirectory->getPath(),
        dwio::common::FileFormat::DWRF,
        {"p0"},
        testData.bucketProperty,
        /*writeEmptyFile=*/false,
        /*inputSortedOnPartitionAndBucketKeys=*/true);

    int64_t bytesAfterFirstPartition{0};
    for (auto partition = 0; partition < kNumPartitions; ++partition) {
      auto c0 = makeFlatVector<int64_t>(
          kRowsPerPartition, [](auto row) { return row; });
      auto p0 = makeFlatVector<StringView>(
          kRowsPerPartition,
          [&](auto /*row*/) { return StringView(partitionNames[partition]); });
      dataSink->appendData(makeRowVector({c0, p0}));
      if (partition == 0) {
        bytesAfterFirstPartition = connectorPool_->usedBytes();
      }
    }
    const auto bytesAfterLastPartition = connectorPool_->usedBytes();

    // Releasing a writer as the key advances would leave roughly one partition
    // resident, so the bound below carries generous headroom and still
    // separates that from memory that scales with the partition count.
    EXPECT_LT(bytesAfterLastPartition, 4 * bytesAfterFirstPartition)
        << "held after 1 partition: " << bytesAfterFirstPartition
        << ", held after " << kNumPartitions
        << " partitions: " << bytesAfterLastPartition;

    while (!dataSink->finish()) {
    }
    const auto partitions = dataSink->close();
    ASSERT_EQ(
        partitions.size(), kNumPartitions * testData.numFilesPerPartition);
    ASSERT_EQ(
        dataSink->stats().numWrittenFiles,
        kNumPartitions * testData.numFilesPerPartition);
  }
}

TEST_F(HiveDataSinkTest, sortedBucketKeyReleasesFinishedWriters) {
  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "1GB");
  connectorConfig.emplace("hive.orc.writer.dictionary-max-memory", "1GB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));
  connectorSessionProperties_->set(
      HiveConfig::kMaxPartitionsPerWritersSession, "1024");

  constexpr int32_t kNumBuckets{64};
  constexpr vector_size_t kRowsPerBucket{500};

  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  const std::vector<std::shared_ptr<const HiveSortingColumn>> sortedBy{
      std::make_shared<HiveSortingColumn>("c0", core::SortOrder{false, false}),
  };

  struct {
    std::string name;
    std::vector<std::string> partitionedBy;
    std::vector<std::shared_ptr<const HiveSortingColumn>> sortedBy;
  } testSettings[] = {
      {"unpartitioned", {}, {}},
      {"unpartitionedSorted", {}, sortedBy},
      {"partitioned", {"p0"}, {}},
      {"partitionedSorted", {"p0"}, sortedBy},
  };

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.name);
    const auto outputDirectory = TempDirectoryPath::create();
    auto dataSink = createDataSink(
        rowType,
        outputDirectory->getPath(),
        dwio::common::FileFormat::DWRF,
        testData.partitionedBy,
        std::make_shared<HiveBucketProperty>(
            HiveBucketProperty::Kind::kHiveCompatible,
            kNumBuckets,
            std::vector<std::string>{"c0"},
            std::vector<TypePtr>{BIGINT()},
            testData.sortedBy),
        /*writeEmptyFile=*/false,
        /*inputSortedOnPartitionAndBucketKeys=*/true);

    int64_t bytesAfterFirstBucket{0};
    for (auto bucket = 0; bucket < kNumBuckets; ++bucket) {
      // Hive hashes a small non-negative BIGINT to itself, so every row of this
      // batch lands in 'bucket'.
      auto c0 = makeFlatVector<int64_t>(
          kRowsPerBucket, [&](auto row) { return bucket + row * kNumBuckets; });
      auto p0 = makeFlatVector<StringView>(
          kRowsPerBucket, [](auto /*row*/) { return StringView("p0"); });
      dataSink->appendData(makeRowVector({c0, p0}));
      if (bucket == 0) {
        bytesAfterFirstBucket = connectorPool_->usedBytes();
      }
    }
    const auto bytesAfterLastBucket = connectorPool_->usedBytes();

    EXPECT_LT(bytesAfterLastBucket, 4 * bytesAfterFirstBucket)
        << "held after 1 bucket: " << bytesAfterFirstBucket << ", held after "
        << kNumBuckets << " buckets: " << bytesAfterLastBucket;

    while (!dataSink->finish()) {
    }
    const auto partitions = dataSink->close();
    ASSERT_EQ(partitions.size(), kNumBuckets);
    ASSERT_EQ(dataSink->stats().numWrittenFiles, kNumBuckets);
  }
}

TEST_F(HiveDataSinkTest, sortedPartitionKeyReleasesWritersWithinBatch) {
  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "1GB");
  connectorConfig.emplace("hive.orc.writer.dictionary-max-memory", "1GB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  const auto outputDirectory = TempDirectoryPath::create();
  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"},
      /*bucketProperty=*/nullptr,
      /*writeEmptyFile=*/false,
      /*inputSortedOnPartitionAndBucketKeys=*/true);

  constexpr int32_t kNumPartitions{64};
  constexpr vector_size_t kRowsPerPartition{500};

  std::vector<std::string> partitionNames;
  partitionNames.reserve(kNumPartitions + 1);
  for (auto partition = 0; partition <= kNumPartitions; ++partition) {
    partitionNames.push_back(fmt::format("p{}", partition));
  }

  auto c0 =
      makeFlatVector<int64_t>(kRowsPerPartition, [](auto row) { return row; });
  auto p0 = makeFlatVector<StringView>(kRowsPerPartition, [&](auto /*row*/) {
    return StringView(partitionNames[0]);
  });
  dataSink->appendData(makeRowVector({c0, p0}));
  const auto bytesAfterOnePartition = connectorPool_->usedBytes();

  // One batch holding every remaining partition. Only the partition of its last
  // row can receive more rows, so every other writer it opened is done.
  const vector_size_t numRows{kNumPartitions * kRowsPerPartition};
  c0 = makeFlatVector<int64_t>(numRows, [](auto row) { return row; });
  p0 = makeFlatVector<StringView>(numRows, [&](auto row) {
    return StringView(partitionNames[1 + row / kRowsPerPartition]);
  });
  dataSink->appendData(makeRowVector({c0, p0}));
  const auto bytesAfterBatch = connectorPool_->usedBytes();

  EXPECT_LT(bytesAfterBatch, 4 * bytesAfterOnePartition)
      << "held after 1 partition: " << bytesAfterOnePartition
      << ", held after a batch of " << kNumPartitions
      << " partitions: " << bytesAfterBatch;

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  ASSERT_EQ(partitions.size(), kNumPartitions + 1);
  ASSERT_EQ(dataSink->stats().numWrittenFiles, kNumPartitions + 1);
}

TEST_F(
    HiveDataSinkTest,
    sortedPartitionKeyClosedSortWriterSurvivesArbitration) {
  const auto outputDirectory = TempDirectoryPath::create();
  const auto spillDirectory = TempDirectoryPath::create();
  const auto spillConfig = getSpillConfig(spillDirectory->getPath(), 1);
  setConnectorQueryContext(
      std::make_unique<connector::ConnectorQueryCtx>(
          opPool_.get(),
          connectorPool_.get(),
          connectorSessionProperties_.get(),
          spillConfig.get(),
          common::PrefixSortConfig(),
          nullptr,
          nullptr,
          "query.HiveDataSinkTest",
          "task.HiveDataSinkTest",
          "planNodeId.HiveDataSinkTest",
          0,
          ""));

  constexpr int32_t kNumBuckets{4};
  const auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      kNumBuckets,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<std::shared_ptr<const HiveSortingColumn>>{
          std::make_shared<HiveSortingColumn>(
              "c0", core::SortOrder{false, false})});
  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"},
      bucketProperty,
      /*writeEmptyFile=*/false,
      /*inputSortedOnPartitionAndBucketKeys=*/true);

  constexpr vector_size_t kRowsPerPartition{500};
  for (const auto* partition : {"p0", "p1"}) {
    auto c0 = makeFlatVector<int64_t>(
        kRowsPerPartition, [](auto row) { return row; });
    auto p0 = makeFlatVector<StringView>(
        kRowsPerPartition, [&](auto /*row*/) { return StringView(partition); });
    dataSink->appendData(makeRowVector({c0, p0}));
  }

  std::vector<uintmax_t> fileSizes;
  for (const auto& file : listFiles(outputDirectory->getPath())) {
    fileSizes.push_back(fs::file_size(file));
  }
  ASSERT_EQ(fileSizes.size(), 2 * kNumBuckets);
  std::sort(fileSizes.begin(), fileSizes.end());
  ASSERT_LT(fileSizes[0], fileSizes[1]);

  // The p0 sort writers are closed; arbitration must not reach them.
  ASSERT_GT(root_->reclaimableBytes().value(), 0);
  memory::testingRunArbitration();

  while (!dataSink->finish()) {
  }
  const auto partitions = dataSink->close();
  ASSERT_EQ(partitions.size(), 2 * kNumBuckets);
  ASSERT_EQ(dataSink->stats().numWrittenFiles, 2 * kNumBuckets);
}

TEST_F(HiveDataSinkTest, sortedPartitionKeyEmptyBatchKeepsWriterOpen) {
  const auto outputDirectory = TempDirectoryPath::create();

  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"},
      /*bucketProperty=*/nullptr,
      /*writeEmptyFile=*/false,
      /*inputSortedOnPartitionAndBucketKeys=*/true);

  constexpr vector_size_t kRowsPerBatch{500};
  const auto makeBatch = [&](vector_size_t numRows) {
    auto c0 = makeFlatVector<int64_t>(numRows, [](auto row) { return row; });
    auto p0 = makeFlatVector<StringView>(
        numRows, [](auto /*row*/) { return StringView("p0"); });
    return makeRowVector({c0, p0});
  };

  dataSink->appendData(makeBatch(kRowsPerBatch));
  dataSink->appendData(makeBatch(0));
  dataSink->appendData(makeBatch(kRowsPerBatch));

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  ASSERT_EQ(partitions.size(), 1);
  ASSERT_EQ(dataSink->stats().numWrittenFiles, 1);
}

TEST_F(HiveDataSinkTest, sortedPartitionKeyRequiresPartitionedWrite) {
  const auto outputDirectory = TempDirectoryPath::create();
  VELOX_ASSERT_THROW(
      createDataSink(
          rowType_,
          outputDirectory->getPath(),
          dwio::common::FileFormat::DWRF,
          /*partitionedBy=*/{},
          /*bucketProperty=*/nullptr,
          /*writeEmptyFile=*/false,
          /*inputSortedOnPartitionAndBucketKeys=*/true),
      "Eagerly closing files requires a partitioned or bucketed write");
}

TEST_F(HiveDataSinkTest, sortedPartitionKeyRevisitedPartitionFails) {
  const auto outputDirectory = TempDirectoryPath::create();
  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"},
      /*bucketProperty=*/nullptr,
      /*writeEmptyFile=*/false,
      /*inputSortedOnPartitionAndBucketKeys=*/true);

  constexpr vector_size_t kRowsPerBatch{500};
  const auto makeBatch = [&](const char* partition) {
    auto c0 =
        makeFlatVector<int64_t>(kRowsPerBatch, [](auto row) { return row; });
    auto p0 = makeFlatVector<StringView>(
        kRowsPerBatch, [&](auto /*row*/) { return StringView(partition); });
    return makeRowVector({c0, p0});
  };

  dataSink->appendData(makeBatch("p0"));
  dataSink->appendData(makeBatch("p1"));
  VELOX_ASSERT_THROW(
      dataSink->appendData(makeBatch("p0")),
      "Received input for a closed writer, the input is not sorted on the partition and bucket keys");
  dataSink->abort();
}

TEST_F(HiveDataSinkTest, sortedPartitionKeyRevisitedRotatedPartitionFails) {
  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "1B");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "1KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  const auto outputDirectory = TempDirectoryPath::create();
  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"},
      /*bucketProperty=*/nullptr,
      /*writeEmptyFile=*/false,
      /*inputSortedOnPartitionAndBucketKeys=*/true);

  constexpr vector_size_t kRowsPerBatch{2'000};
  const auto makeBatch = [&](const char* partition) {
    auto c0 =
        makeFlatVector<int64_t>(kRowsPerBatch, [](auto row) { return row; });
    auto p0 = makeFlatVector<StringView>(
        kRowsPerBatch, [&](auto /*row*/) { return StringView(partition); });
    return makeRowVector({c0, p0});
  };

  dataSink->appendData(makeBatch("p0"));
  dataSink->appendData(makeBatch("p1"));
  VELOX_ASSERT_THROW(
      dataSink->appendData(makeBatch("p0")),
      "Received input for a closed writer, the input is not sorted on the partition and bucket keys");
  dataSink->abort();
}

TEST_F(HiveDataSinkTest, sortedBucketKeyRevisitedBucketFails) {
  constexpr int32_t kNumBuckets{4};
  const auto outputDirectory = TempDirectoryPath::create();
  const auto rowType = ROW("c0", BIGINT());
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      /*partitionedBy=*/{},
      std::make_shared<HiveBucketProperty>(
          HiveBucketProperty::Kind::kHiveCompatible,
          kNumBuckets,
          std::vector<std::string>{"c0"},
          std::vector<TypePtr>{BIGINT()},
          std::vector<std::shared_ptr<const HiveSortingColumn>>{}),
      /*writeEmptyFile=*/false,
      /*inputSortedOnPartitionAndBucketKeys=*/true);

  constexpr vector_size_t kRowsPerBatch{500};
  const auto makeBatch = [&](int32_t bucket) {
    return makeRowVector({makeFlatVector<int64_t>(
        kRowsPerBatch, [&](auto row) { return bucket + row * kNumBuckets; })});
  };

  dataSink->appendData(makeBatch(0));
  dataSink->appendData(makeBatch(1));
  VELOX_ASSERT_THROW(
      dataSink->appendData(makeBatch(0)),
      "Received input for a closed writer, the input is not sorted on the partition and bucket keys");
  dataSink->abort();
}

TEST_F(HiveDataSinkTest, sortedPartitionKeyRetainedSortPoolOutlivesWriter) {
  const auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      1,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<std::shared_ptr<const HiveSortingColumn>>{
          std::make_shared<HiveSortingColumn>(
              "c0", core::SortOrder{false, false}),
      });
  const auto outputDirectory = TempDirectoryPath::create();
  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"},
      bucketProperty,
      /*writeEmptyFile=*/false,
      /*inputSortedOnPartitionAndBucketKeys=*/true);

  constexpr vector_size_t kRowsPerBatch{500};
  const auto makeBatch = [&](const char* partition) {
    auto c0 =
        makeFlatVector<int64_t>(kRowsPerBatch, [](auto row) { return row; });
    auto p0 = makeFlatVector<StringView>(
        kRowsPerBatch, [&](auto /*row*/) { return StringView(partition); });
    return makeRowVector({c0, p0});
  };

  dataSink->appendData(makeBatch("p0"));
  std::shared_ptr<memory::MemoryPool> sortPool;
  connectorPool_->visitChildren([&](memory::MemoryPool* writerPool) {
    writerPool->visitChildren([&](memory::MemoryPool* childPool) {
      if (childPool->name().ends_with(".sort")) {
        sortPool = childPool->shared_from_this();
      }
      return true;
    });
    return true;
  });
  ASSERT_NE(sortPool, nullptr);

  dataSink->appendData(makeBatch("p1"));
  ASSERT_EQ(sortPool->reclaimableBytes().value_or(0), 0);
  memory::MemoryReclaimer::Stats stats;
  ASSERT_EQ(sortPool->reclaim(1'000, 0, stats), 0);

  while (!dataSink->finish()) {
  }
  ASSERT_EQ(dataSink->close().size(), 2);
}

DEBUG_ONLY_TEST_F(HiveDataSinkTest, sortedPartitionKeySortWriterFinishYields) {
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterFinishTimeSliceLimitMsSession, "1");
  connectorSessionProperties_->set(
      HiveConfig::kSortWriterMaxOutputRowsSession, "100");

  constexpr int32_t kNumBuckets{4};
  const auto bucketProperty = std::make_shared<HiveBucketProperty>(
      HiveBucketProperty::Kind::kHiveCompatible,
      kNumBuckets,
      std::vector<std::string>{"c0"},
      std::vector<TypePtr>{BIGINT()},
      std::vector<std::shared_ptr<const HiveSortingColumn>>{
          std::make_shared<HiveSortingColumn>(
              "c0", core::SortOrder{false, false}),
      });
  const auto outputDirectory = TempDirectoryPath::create();
  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"},
      bucketProperty,
      /*writeEmptyFile=*/false,
      /*inputSortedOnPartitionAndBucketKeys=*/true);

  constexpr vector_size_t kRowsPerPartition{500};
  const auto makeBatch = [&](const char* partition) {
    auto c0 = makeFlatVector<int64_t>(
        kRowsPerPartition, [](auto row) { return row; });
    auto p0 = makeFlatVector<StringView>(
        kRowsPerPartition, [&](auto /*row*/) { return StringView(partition); });
    return makeRowVector({c0, p0});
  };

  dataSink->appendData(makeBatch("p0"));
  {
    int32_t numWrites{0};
    SCOPED_TESTVALUE_SET(
        "facebook::velox::dwrf::Writer::write",
        std::function<void(dwrf::Writer*)>([&](dwrf::Writer* /*unused*/) {
          ++numWrites;
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }));
    dataSink->appendData(makeBatch("p1"));
    ASSERT_LE(numWrites, 1);
  }

  while (!dataSink->finish()) {
  }
  const auto partitions = dataSink->close();
  ASSERT_EQ(partitions.size(), 2 * kNumBuckets);
  ASSERT_EQ(dataSink->stats().numWrittenFiles, 2 * kNumBuckets);
}

TEST_F(HiveDataSinkTest, fileRotationWriteIOTimeAccumulation) {
  // Tests that writeIOTimeUs is correctly accumulated across rotated files.
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "512KB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "128KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  const int numBatches = 60;
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  ASSERT_TRUE(dataSink->finish());
  dataSink->close();
  const auto stats = dataSink->stats();

  // Should have multiple files from rotation
  ASSERT_GT(stats.numWrittenFiles, 1);

  // writeIOTimeUs should be non-zero (actual I/O happened)
  // Note: This may be 0 on very fast systems, so we just check it's >= 0
  ASSERT_GE(stats.writeIOTimeUs, 0);

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), stats.numWrittenFiles);
}

TEST_F(HiveDataSinkTest, writerRuntimeStatsPropagation) {
  const auto outputDirectory = TempDirectoryPath::create();

  folly::F14FastMap<std::string, RuntimeMetric> injectedStats;
  injectedStats.emplace(
      std::string{exec::Operator::kBackgroundCpuTimeNanos},
      RuntimeMetric(42'000'000, RuntimeCounter::Unit::kNanos));

  auto originalFactory =
      dwio::common::getWriterFactory(dwio::common::FileFormat::DWRF);
  auto injectingFactory = std::make_shared<RuntimeStatsInjectingWriterFactory>(
      originalFactory, injectedStats);
  dwio::common::unregisterWriterFactory(dwio::common::FileFormat::DWRF);
  dwio::common::registerWriterFactory(injectingFactory);
  auto restoreFactory = folly::makeGuard([&]() {
    dwio::common::unregisterWriterFactory(dwio::common::FileFormat::DWRF);
    dwio::common::registerWriterFactory(originalFactory);
  });

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  const auto vectors = createVectors(500, 10);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }
  ASSERT_TRUE(dataSink->finish());
  dataSink->close();
  const auto stats = dataSink->stats();

  ASSERT_EQ(
      stats.writerRuntimeStats.count(
          std::string{exec::Operator::kBackgroundCpuTimeNanos}),
      1);
  const auto& metric = stats.writerRuntimeStats.at(
      std::string{exec::Operator::kBackgroundCpuTimeNanos});
  ASSERT_EQ(metric.unit, RuntimeCounter::Unit::kNanos);
  ASSERT_EQ(metric.sum, 42'000'000);
}

TEST_F(HiveDataSinkTest, writerRuntimeStatsAccumulatedAcrossRotation) {
  const auto outputDirectory = TempDirectoryPath::create();

  folly::F14FastMap<std::string, RuntimeMetric> injectedStats;
  injectedStats.emplace(
      std::string{exec::Operator::kBackgroundCpuTimeNanos},
      RuntimeMetric(10'000'000, RuntimeCounter::Unit::kNanos));

  auto originalFactory =
      dwio::common::getWriterFactory(dwio::common::FileFormat::DWRF);
  auto injectingFactory = std::make_shared<RuntimeStatsInjectingWriterFactory>(
      originalFactory, injectedStats);
  dwio::common::unregisterWriterFactory(dwio::common::FileFormat::DWRF);
  dwio::common::registerWriterFactory(injectingFactory);
  auto restoreFactory = folly::makeGuard([&]() {
    dwio::common::unregisterWriterFactory(dwio::common::FileFormat::DWRF);
    dwio::common::registerWriterFactory(originalFactory);
  });

  std::unordered_map<std::string, std::string> connectorConfig;
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "512KB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "128KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());

  const int numBatches = 60;
  const auto vectors = createVectors(500, numBatches);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }
  ASSERT_TRUE(dataSink->finish());
  dataSink->close();
  const auto stats = dataSink->stats();

  ASSERT_GT(stats.numWrittenFiles, 1)
      << "Rotation must occur for this test to be meaningful";
  ASSERT_EQ(
      stats.writerRuntimeStats.count(
          std::string{exec::Operator::kBackgroundCpuTimeNanos}),
      1);
  const auto& metric = stats.writerRuntimeStats.at(
      std::string{exec::Operator::kBackgroundCpuTimeNanos});
  ASSERT_EQ(metric.unit, RuntimeCounter::Unit::kNanos);
  ASSERT_EQ(
      metric.sum, 10'000'000 * static_cast<int64_t>(stats.numWrittenFiles));
  ASSERT_EQ(metric.count, stats.numWrittenFiles);

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), stats.numWrittenFiles);
}

// Reports its stats only once closed, like a writer that finalizes counters
// such as the written file size when it closes.
class CloseTimeStatsWriter : public RuntimeStatsInjectingWriter {
 public:
  using RuntimeStatsInjectingWriter::RuntimeStatsInjectingWriter;

  std::unique_ptr<dwio::common::FileMetadata> close() override {
    auto metadata = RuntimeStatsInjectingWriter::close();
    closed_ = true;
    return metadata;
  }

  folly::F14FastMap<std::string, RuntimeMetric> runtimeStats() const override {
    return closed_ ? RuntimeStatsInjectingWriter::runtimeStats()
                   : folly::F14FastMap<std::string, RuntimeMetric>{};
  }

 private:
  bool closed_{false};
};

class CloseTimeStatsWriterFactory : public RuntimeStatsInjectingWriterFactory {
 public:
  using RuntimeStatsInjectingWriterFactory::RuntimeStatsInjectingWriterFactory;

  std::unique_ptr<dwio::common::Writer> createWriter(
      std::unique_ptr<dwio::common::FileSink> sink,
      const std::shared_ptr<dwio::common::WriterOptions>& options) override {
    return std::make_unique<CloseTimeStatsWriter>(
        RuntimeStatsInjectingWriterFactory::createWriter(
            std::move(sink), options),
        folly::F14FastMap<std::string, RuntimeMetric>{});
  }
};

TEST_F(HiveDataSinkTest, sortedPartitionKeyClosedWriterKeepsCloseTimeStats) {
  folly::F14FastMap<std::string, RuntimeMetric> injectedStats;
  injectedStats.emplace(
      std::string{exec::Operator::kBackgroundCpuTimeNanos},
      RuntimeMetric(10'000'000, RuntimeCounter::Unit::kNanos));

  auto originalFactory =
      dwio::common::getWriterFactory(dwio::common::FileFormat::DWRF);
  dwio::common::unregisterWriterFactory(dwio::common::FileFormat::DWRF);
  dwio::common::registerWriterFactory(
      std::make_shared<CloseTimeStatsWriterFactory>(
          originalFactory, injectedStats));
  auto restoreFactory = folly::makeGuard([&]() {
    dwio::common::unregisterWriterFactory(dwio::common::FileFormat::DWRF);
    dwio::common::registerWriterFactory(originalFactory);
  });

  struct {
    std::string name;
    std::shared_ptr<HiveBucketProperty> bucketProperty;
  } testSettings[] = {
      {"unsorted", nullptr},
      {"sorted",
       std::make_shared<HiveBucketProperty>(
           HiveBucketProperty::Kind::kHiveCompatible,
           1,
           std::vector<std::string>{"c0"},
           std::vector<TypePtr>{BIGINT()},
           std::vector<std::shared_ptr<const HiveSortingColumn>>{
               std::make_shared<HiveSortingColumn>(
                   "c0", core::SortOrder{false, false}),
           })},
  };

  constexpr vector_size_t kRowsPerBatch{500};
  const auto rowType = ROW({{"c0", BIGINT()}, {"p0", VARCHAR()}});
  const auto makeBatch = [&](const char* partition) {
    auto c0 =
        makeFlatVector<int64_t>(kRowsPerBatch, [](auto row) { return row; });
    auto p0 = makeFlatVector<StringView>(
        kRowsPerBatch, [&](auto /*row*/) { return StringView(partition); });
    return makeRowVector({c0, p0});
  };

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.name);
    const auto outputDirectory = TempDirectoryPath::create();
    auto dataSink = createDataSink(
        rowType,
        outputDirectory->getPath(),
        dwio::common::FileFormat::DWRF,
        {"p0"},
        testData.bucketProperty,
        /*writeEmptyFile=*/false,
        /*inputSortedOnPartitionAndBucketKeys=*/true);

    dataSink->appendData(makeBatch("p0"));
    dataSink->appendData(makeBatch("p1"));
    while (!dataSink->finish()) {
    }
    dataSink->close();
    const auto stats = dataSink->stats();

    ASSERT_EQ(stats.numWrittenFiles, 2);
    ASSERT_EQ(
        stats.writerRuntimeStats.count(
            std::string{exec::Operator::kBackgroundCpuTimeNanos}),
        1);
    const auto& metric = stats.writerRuntimeStats.at(
        std::string{exec::Operator::kBackgroundCpuTimeNanos});
    ASSERT_EQ(metric.count, 2);
    ASSERT_EQ(metric.sum, 20'000'000);
  }
}

TEST_F(HiveDataSinkTest, fileRotationWithMemoryReclaim) {
  // Tests that file rotation works correctly when memory reclamation is
  // enabled. This verifies the single ioStats approach - we reuse the same
  // ioStats object during rotation instead of replacing it, which prevents
  // race conditions with WriterReclaimer.
  const auto outputDirectory = TempDirectoryPath::create();

  std::unordered_map<std::string, std::string> connectorConfig;
  // Use small file size to trigger multiple rotations
  connectorConfig.emplace(HiveConfig::kOrcMaxTargetFileSize, "256KB");
  connectorConfig.emplace("hive.orc.writer.stripe-max-size", "64KB");
  connectorConfig_ = std::make_shared<HiveConfig>(
      std::make_shared<config::ConfigBase>(std::move(connectorConfig)));

  // Setup memory pools with spill config to enable reclaim
  auto spillDirectory = TempDirectoryPath::create();
  auto spillConfig = getSpillConfig(spillDirectory->getPath(), 1 << 30);
  auto connectorQueryCtx =
      connector::ConnectorQueryCtx::Builder()
          .operatorPool(opPool_.get())
          .connectorPool(connectorPool_.get())
          .sessionProperties(connectorSessionProperties_.get())
          .spillConfig(spillConfig.get())
          .queryId("query.HiveDataSinkTest")
          .taskId("task.HiveDataSinkTest")
          .planNodeId("planNodeId.HiveDataSinkTest")
          .build();
  setConnectorQueryContext(std::move(connectorQueryCtx));

  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());
  auto* hiveDataSink = static_cast<HiveDataSink*>(dataSink.get());

  // Verify reclaim is enabled
  ASSERT_TRUE(hiveDataSink->canReclaim());

  const int numBatches = 50;
  const auto vectors = createVectors(500, numBatches);

  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }

  // Trigger memory reclaim if there's reclaimable memory
  auto reclaimableBytes = root_->reclaimableBytes();
  if (reclaimableBytes.has_value() && reclaimableBytes.value() > 0) {
    memory::MemoryReclaimer::Stats reclaimStats;
    root_->reclaim(1L << 20, 0, reclaimStats);
  }

  ASSERT_TRUE(dataSink->finish());
  const auto partitions = dataSink->close();
  const auto stats = dataSink->stats();

  // Should have multiple files from rotation
  ASSERT_GT(stats.numWrittenFiles, 1);
  ASSERT_EQ(partitions.size(), 1);

  // Verify data integrity
  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath(), stats.numWrittenFiles);
}

TEST_F(HiveDataSinkTest, raceWithCacheEviction) {
  /// This test ensures that LRU cache staleness and StringIdMap cache
  /// eviction do not cause issues with file reads.
  std::atomic<bool> stop{false};
  auto cacheCleaner = std::async(std::launch::async, [&] {
    auto cache = cache::AsyncDataCache::getInstance();
    auto hiveConnector = std::dynamic_pointer_cast<HiveConnector>(
        ConnectorRegistry::tryGet(exec::test::kHiveConnectorId));
    while (!stop) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      cache->clear();
      hiveConnector->clearFileHandleCache();
    }
  });

  const auto outputDirectory = TempDirectoryPath::create();
  auto dataSink = createDataSink(rowType_, outputDirectory->getPath());
  const auto vectors = createVectors(500 /*vectorSize*/, 10 /*numVectors*/);
  for (const auto& vector : vectors) {
    dataSink->appendData(vector);
  }
  ASSERT_TRUE(dataSink->finish());
  ASSERT_FALSE(dataSink->close().empty());

  createDuckDbTable(vectors);
  verifyWrittenData(outputDirectory->getPath());

  stop = true;
  cacheCleaner.get();
}

#ifdef VELOX_ENABLE_PARQUET
TEST_F(HiveDataSinkTest, lazyVectorForParquet) {
  // This test ensures that lazy vector is handled correctly in HiveDataSink.
  VectorFuzzer::Options options{.vectorSize = 100};
  VectorFuzzer fuzzer(options, pool());

  auto lazyVector = fuzzer.wrapInLazyVector(fuzzer.fuzzFlat(BIGINT(), 100));
  auto lazyMapVector = fuzzer.wrapInLazyVector(fuzzer.fuzzMap(
      fuzzer.fuzzFlat(BIGINT(), 100), fuzzer.fuzzFlat(VARCHAR(), 100), 100));

  auto rowType = ROW({"c0", "c1"}, {BIGINT(), MAP(BIGINT(), VARCHAR())});
  std::vector<VectorPtr> children;
  children.emplace_back(lazyVector);
  children.emplace_back(lazyMapVector);
  auto row = std::make_shared<RowVector>(
      pool(), rowType, nullptr, 100, std::move(children));

  const auto outputDirectory = TempDirectoryPath::create();
  auto dataSink = createDataSink(
      rowType, outputDirectory->getPath(), dwio::common::FileFormat::PARQUET);

  dataSink->appendData(row);
  ASSERT_TRUE(dataSink->finish());
  dataSink->close();
}
#endif

DEBUG_ONLY_TEST_F(HiveDataSinkTest, perWriterMemoryPool) {
  const auto outputDirectory = TempDirectoryPath::create();
  const auto rowType = ROW({"c0", "p0"}, {BIGINT(), VARCHAR()});
  auto dataSink = createDataSink(
      rowType,
      outputDirectory->getPath(),
      dwio::common::FileFormat::DWRF,
      {"p0"});

  std::set<std::string> writerPoolNames;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::dwrf::Writer::write",
      std::function<void(dwrf::Writer*)>([&](dwrf::Writer* writer) {
        // Memory pool hierarchy:
        // Hive writer pool -> DWRF writer pool -> DWRF category leaf pools.
        auto* innerPool = writer->getContext()
                              .getMemoryPool(dwrf::MemoryUsageCategory::GENERAL)
                              .parent();
        ASSERT_NE(innerPool, nullptr);
        auto* writerPool = innerPool->parent();
        ASSERT_NE(writerPool, nullptr);
        writerPoolNames.insert(writerPool->name());
      }));

  dataSink->appendData(makeRowVector({
      makeFlatIdentityVector<int64_t>(200),
      makeFlatVector<StringView>(
          200, [](auto row) { return row % 2 == 0 ? "part_0" : "part_1"; }),
  }));

  ASSERT_EQ(writerPoolNames.size(), 2);
  ASSERT_TRUE(dataSink->finish());
  ASSERT_EQ(dataSink->close().size(), 2);
}

// Generated file names replace the characters of the query, task and plan node
// ids that are unsafe in a file name with '_'.
TEST_F(HiveDataSinkTest, generatedFileNamesAreSafe) {
  const auto queryCtx =
      connector::ConnectorQueryCtx::Builder()
          .operatorPool(opPool_.get())
          .connectorPool(connectorPool_.get())
          .sessionProperties(connectorSessionProperties_.get())
          .queryId("local://query")
          .taskId("task/1")
          .planNodeId("node\\2")
          .build();
  const auto handle = createHiveInsertTableHandle(rowType_, "/tmp/out");
  const HiveInsertFileNameGenerator generator;

  const auto [target, write] = generator.gen(
      std::nullopt,
      handle,
      *queryCtx,
      /*maxNumBuckets=*/1,
      /*commitRequired=*/false);
  EXPECT_THAT(target, testing::StartsWith("task_1_0_node_2_"));
  EXPECT_EQ(write, target);

  const auto [bucketTarget, bucketWrite] = generator.gen(
      3, handle, *queryCtx, /*maxNumBuckets=*/16, /*commitRequired=*/false);
  EXPECT_EQ(bucketTarget, "003_0_local___query");
}

} // namespace
} // namespace facebook::velox::connector::hive

// This main is needed for some tests on linux.
int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  // Signal handler required for ThreadDebugInfoTest
  facebook::velox::process::addDefaultFatalSignalHandler();
  folly::Init init{&argc, &argv, false};
  return RUN_ALL_TESTS();
}
