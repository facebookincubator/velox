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
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/BufferedInputDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/connectors/hive/iceberg/CudfEqualityDeleteFileReader.h"
#include "velox/experimental/cudf/connectors/hive/iceberg/CudfIcebergDeletionHelpers.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/base/Exceptions.h"
#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/common/FileSplitReader.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/connectors/hive/iceberg/IcebergMetadataColumns.h"
#include "velox/dwio/common/ReaderFactory.h"

#include <cudf/io/parquet.hpp>
#include <cudf/join/distinct_hash_join.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <limits>
#include <unordered_map>

namespace facebook::velox::cudf_velox::connector::hive::iceberg {

CudfEqualityDeleteFileReader::CudfEqualityDeleteFileReader(
    const velox_iceberg::IcebergDeleteFile& deleteFile,
    const std::vector<std::string>& equalityColumnNames,
    const std::vector<TypePtr>& equalityColumnTypes,
    const std::string& /*baseFilePath*/,
    FileHandleFactory* fileHandleFactory,
    const velox_connector::ConnectorQueryCtx* connectorQueryCtx,
    folly::Executor* executor,
    const std::shared_ptr<const velox_hive::HiveConfig>& hiveConfig,
    const std::shared_ptr<::facebook::velox::io::IoStatistics>& ioStatistics,
    const std::shared_ptr<::facebook::velox::IoStats>& ioStats,
    const std::string& connectorId)
    : equalityColumnNames_(equalityColumnNames) {
  VELOX_CHECK(
      deleteFile.content == velox_iceberg::FileContent::kEqualityDeletes,
      "Expected equality delete file but got content type: {}",
      static_cast<int>(deleteFile.content));
  VELOX_CHECK_GT(deleteFile.recordCount, 0, "Empty equality delete file.");
  VELOX_CHECK(
      !equalityColumnNames_.empty(),
      "Equality delete file must specify at least one column.");
  VELOX_CHECK_EQ(
      equalityColumnNames.size(),
      equalityColumnTypes.size(),
      "Equality column names and types must have the same size.");

  pool_ = connectorQueryCtx->memoryPool();

  auto deleteFileSchema =
      ROW(std::vector<std::string>(equalityColumnNames),
          std::vector<TypePtr>(equalityColumnTypes));

  auto scanSpec = std::make_shared<common::ScanSpec>("<root>");
  for (size_t i = 0; i < equalityColumnNames.size(); ++i) {
    scanSpec->addField(equalityColumnNames[i], static_cast<int>(i));
  }

  auto deleteSplit = std::make_shared<velox_hive::HiveConnectorSplit>(
      connectorId,
      deleteFile.filePath,
      deleteFile.fileFormat,
      0,
      deleteFile.fileSizeInBytes);

  dwio::common::ReaderOptions deleteReaderOpts(pool_);
  deleteReaderOpts.setDataIoStats(ioStatistics);
  deleteReaderOpts.setMetadataIoStats(ioStatistics);
  ::facebook::velox::connector::FileSplitReader::configureReaderOptions(
      hiveConfig,
      connectorQueryCtx,
      deleteSplit,
      deleteFileSchema,
      /*tableParameters=*/{},
      /*serdeParameters=*/{},
      deleteReaderOpts);

  const FileHandleKey fileHandleKey{
      .filename = deleteFile.filePath,
      .tokenProvider = connectorQueryCtx->fsTokenProvider()};
  FileProperties fileProperties;
  fileProperties.cancellationToken = connectorQueryCtx->cancellationToken();
  auto deleteFileHandleCachePtr =
      fileHandleFactory->generate(fileHandleKey, &fileProperties);
  auto deleteFileInput =
      ::facebook::velox::connector::BufferedInputBuilder::getInstance()->create(
          *deleteFileHandleCachePtr,
          deleteReaderOpts,
          connectorQueryCtx,
          ioStatistics,
          ioStats,
          executor);

  // Directly read the Parquet-format equality delete file to the
  // deleteKeyTable_ using cuDF
  if (deleteFile.fileFormat == dwio::common::FileFormat::PARQUET) {
    directReadEqualityDeleteFile(
        deleteFile,
        std::move(deleteFileInput),
        equalityColumnTypes,
        deleteReaderOpts.fileColumnNamesReadAsLowerCase());
    return;
  }

  auto deleteReader =
      dwio::common::getReaderFactory(deleteReaderOpts.fileFormat())
          ->createReader(std::move(deleteFileInput), deleteReaderOpts);

  dwio::common::RowReaderOptions deleteRowReaderOpts;
  ::facebook::velox::connector::FileSplitReader::configureRowReaderOptions(
      nullptr,
      nullptr,
      deleteSplit,
      scanSpec,
      nullptr,
      deleteFileSchema,
      nullptr,
      {},
      /*serdeParameters=*/{},
      deleteRowReaderOpts);

  auto deleteRowReader = deleteReader->createRowReader(deleteRowReaderOpts);

  // Read the entire delete file in a single batch.
  VectorPtr output = BaseVector::create(deleteFileSchema, 0, pool_);
  auto rowsRead =
      deleteRowReader->next(std::numeric_limits<uint64_t>::max(), output);
  if (rowsRead == 0 or output->size() == 0) {
    return;
  }
  output->loadedVector();
  deleteRows_ = std::dynamic_pointer_cast<RowVector>(output);
  VELOX_CHECK_NOT_NULL(deleteRows_);
  numDeleteKeys_ = deleteRows_->size();
}

void CudfEqualityDeleteFileReader::directReadEqualityDeleteFile(
    const velox_iceberg::IcebergDeleteFile& deleteFile,
    std::shared_ptr<dwio::common::BufferedInput> bufferedInput,
    const std::vector<TypePtr>& equalityColumnTypes,
    bool caseInsensitiveColumnNames) {
  using cudf_velox::connector::hive::BufferedInputDataSource;

  // Create a cuDF data source
  std::shared_ptr<cudf::io::datasource> dataSource;
  auto sourceInfo = [&]() {
    if (bufferedInput) {
      dataSource =
          std::make_shared<BufferedInputDataSource>(std::move(bufferedInput));
      return cudf::io::source_info{dataSource.get()};
    }
    return cudf::io::source_info{deleteFile.filePath};
  }();

  // Read the equality delete file at the configured cuDF timestamp unit and
  // floor timestamp keys to milliseconds, matching Velox CPU's
  // EqualityDeleteFileReader (which uses RowReaderOptions's default precision).
  const auto targetTimestampType =
      cudf::data_type{CudfConfig::getInstance().timestampUnit};
  auto options =
      cudf::io::parquet_reader_options::builder(std::move(sourceInfo))
          .case_sensitive_names(not caseInsensitiveColumnNames)
          .column_names(equalityColumnNames_)
          .timestamp_type(targetTimestampType)
          .build();
  auto stream = cudfGlobalStreamPool().get_stream();
  auto mr = get_output_mr();
  deleteKeyTable_ = castDecimalColumnsToVeloxTypes(
      cudf::io::read_parquet(options, stream, withTempMr(mr)).tbl,
      equalityColumnTypes,
      /*numPrependedColumns=*/0,
      stream,
      mr);
  {
    auto columns = deleteKeyTable_->release();
    for (auto& column : columns) {
      column = normalizeTimestampColumn(
          std::move(column),
          targetTimestampType,
          /*precision=*/3,
          stream,
          mr);
    }
    deleteKeyTable_ = std::make_unique<cudf::table>(std::move(columns));
  }
  stream.sync();

  VELOX_CHECK_NOT_NULL(deleteKeyTable_);
  numDeleteKeys_ = deleteKeyTable_->num_rows();
}

void CudfEqualityDeleteFileReader::buildHashJoin(cuda::stream_ref stream) {
  if (deleteHashJoin_) {
    return;
  }

  // Convert host rows to a GPU table if we came through the non-Parquet path.
  if (!deleteKeyTable_) {
    VELOX_CHECK_NOT_NULL(deleteRows_);
    deleteKeyTable_ =
        with_arrow::toCudfTable(deleteRows_, pool_, stream, get_temp_mr());
    VELOX_CHECK_NOT_NULL(deleteKeyTable_);
    deleteRows_.reset();
  }

  // null_equality::EQUAL per Iceberg spec (NULL == NULL for equality deletes).
  // distinct_hash_join treats all NaNs as equal by default.
  deleteHashJoin_ = std::make_unique<cudf::distinct_hash_join>(
      deleteKeyTable_->view(),
      cudf::null_equality::EQUAL,
      0.5,
      stream,
      get_temp_mr());
}

void CudfEqualityDeleteFileReader::buildEqualityColumnIndices(
    const std::vector<std::string>& inputColumnNames) {
  if (not equalityColumnIndices_.empty()) {
    return;
  }

  std::unordered_map<std::string, cudf::size_type> columnIndexToNameMap;
  columnIndexToNameMap.reserve(inputColumnNames.size());
  auto inputColIndex = 0;
  std::transform(
      inputColumnNames.begin(),
      inputColumnNames.end(),
      std::inserter(columnIndexToNameMap, columnIndexToNameMap.end()),
      [&inputColIndex](const auto& inputColName) {
        return std::make_pair(inputColName, inputColIndex++);
      });

  equalityColumnIndices_.reserve(equalityColumnNames_.size());
  for (const auto& eqColName : equalityColumnNames_) {
    const auto it = columnIndexToNameMap.find(eqColName);
    VELOX_CHECK(
        it != columnIndexToNameMap.end(),
        "Equality delete column not found in input table: {}",
        eqColName);
    equalityColumnIndices_.push_back(it->second);
  }
}

void CudfEqualityDeleteFileReader::applyDeletes(
    cudf::table_view table,
    const std::vector<std::string>& inputColumnNames,
    cudf::mutable_column_view const& deleteMask,
    cuda::stream_ref stream,
    cudf::data_type timestampType,
    uint8_t readTimestampPrecision) {
  const auto numRows = table.num_rows();
  if (empty() or numRows == 0) {
    return;
  }

  // Lazily build hash join and equality column indices if needed
  buildHashJoin(stream);
  buildEqualityColumnIndices(inputColumnNames);

  // Use hash join to find probe indices that match any delete key.
  // inner_join returns (probeIndices, buildindices); we only need the probe
  // side to know which data rows to delete.
  auto probeTable = table.select(equalityColumnIndices_);
  // Normalize probe timestamp keys to the configured unit and CPU reader
  // precision, keeping the columns deferred timestamp filters use unrounded.
  std::vector<std::unique_ptr<cudf::column>> timestampKeys;
  for (auto& key : probeTable) {
    if (auto normalized = normalizeTimestampColumnView(
            key,
            timestampType,
            readTimestampPrecision,
            stream,
            get_temp_mr())) {
      timestampKeys.push_back(std::move(normalized));
      key = timestampKeys.back()->view();
    }
  }
  const auto probeIndices =
      deleteHashJoin_->inner_join(probeTable, stream, tempMrs()).first;

  // Clear `deleteMask` at probe positions if any
  if (not probeIndices->is_empty()) {
    scatterDeletesToMask(deleteMask, *probeIndices, stream, get_temp_mr());
  }
}

} // namespace facebook::velox::cudf_velox::connector::hive::iceberg
