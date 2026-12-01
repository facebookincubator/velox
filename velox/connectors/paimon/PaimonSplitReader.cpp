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
#include "velox/connectors/paimon/PaimonSplitReader.h"

#include <cstring>
#include <limits>

#include "velox/common/base/BitUtil.h"
#include "velox/connectors/common/FileConfig.h"
#include "velox/connectors/common/FileDataSource.h"
#include "velox/dwio/common/BufferUtil.h"
#include "velox/dwio/common/Mutation.h"
#include "velox/dwio/common/Statistics.h"

namespace facebook::velox::connector::paimon {
namespace {

// Table handle of the merge reads, which read the merge columns of a file with
// no filters. Columns missing from the file read as nulls.
//
// TODO: Pass the subfield filters and the remaining filter conjuncts on primary
// key columns to the merge reads, so they skip rows and files as Paimon Java's
// merge reads do when files overlap. Filters on other columns must not apply
// before the merge, since dropping the latest row of a key would return an
// older row instead.
class MergeTableHandle final : public connector::FileTableHandle {
 public:
  MergeTableHandle(
      const connector::FileTableHandle& tableHandle,
      RowTypePtr mergeType)
      : connector::FileTableHandle(
            tableHandle.connectorId(),
            tableHandle.tableName(),
            /*subfieldFilters=*/{},
            /*remainingFilter=*/nullptr,
            std::move(mergeType),
            tableHandle.tableParameters(),
            /*sampleRate=*/1.0,
            tableHandle.dbName()) {}

  std::vector<connector::FileColumnHandlePtr> filterColumnHandles()
      const override {
    return {};
  }
};

} // namespace

PaimonSplitReader::PaimonSplitReader(
    std::shared_ptr<const PaimonConnectorSplit> paimonSplit,
    const std::shared_ptr<const PaimonTableHandle>& tableHandle,
    const std::unordered_map<std::string, connector::FileColumnHandlePtr>*
        partitionKeys,
    const ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<const connector::FileConfig>& fileConfig,
    const RowTypePtr& readerOutputType,
    const std::shared_ptr<io::IoStatistics>& dataIoStats,
    const std::shared_ptr<io::IoStatistics>& metadataIoStats,
    const std::shared_ptr<IoStats>& ioStats,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const std::shared_ptr<common::ScanSpec>& scanSpec)
    : connector::FileSplitReader(
          /*fileSplit=*/nullptr,
          tableHandle,
          partitionKeys,
          connectorQueryCtx,
          fileConfig,
          readerOutputType,
          dataIoStats,
          metadataIoStats,
          ioStats,
          fileHandleFactory,
          executor,
          scanSpec),
      paimonSplit_(std::move(paimonSplit)) {
  VELOX_CHECK_NOT_NULL(paimonSplit_);

  // Build FileConnectorSplits for all files so we can switch between them
  // during multi-file iteration.
  const auto& dataFiles = paimonSplit_->dataFiles();
  fileSplits_.reserve(dataFiles.size());
  for (const auto& dataFile : dataFiles) {
    fileSplits_.emplace_back(makeFileConnectorSplit(*paimonSplit_, dataFile));
  }
  // The base reader starts with the first file. Its constructor only stores
  // the split, so the split is set here instead.
  fileSplit_ = fileSplits_.front();
}

void PaimonSplitReader::prepareSplit(
    std::shared_ptr<common::MetadataFilter> metadataFilter,
    dwio::common::RuntimeStats& runtimeStats,
    const folly::F14FastMap<std::string, std::string>& /*fileReadOps*/) {
  // Save for re-use when advancing to subsequent files.
  metadataFilter_ = std::move(metadataFilter);
  runtimeStats_ = &runtimeStats;
}

uint64_t PaimonSplitReader::next(uint64_t size, VectorPtr& output) {
  while (ensureFileSplitReader()) {
    // TODO: Decode internal columns and row kinds for primary-key/changelog
    // files.
    const auto rowsToRead = baseRowReader_->nextReadSize(size);
    if (rowsToRead == dwio::common::RowReader::kAtEnd) {
      finishFileSplitReader();
      continue;
    }

    dwio::common::Mutation mutation;
    mutation.randomSkip = baseReaderOpts_.randomSkip().get();
    mutation.deletedRows = deletedRows(rowsToRead);
    const auto rowsRead = baseRowReader_->next(rowsToRead, output, &mutation);
    if (rowsRead > 0) {
      return rowsRead;
    }
    // Current file exhausted, try the next one.
    finishFileSplitReader();
  }
  return 0;
}

const uint64_t* PaimonSplitReader::deletedRows(uint64_t numRows) {
  const auto* selection = rowSelection();
  if (selection == nullptr &&
      (deletionVectorReader_ == nullptr ||
       deletionVectorReader_->noMoreData())) {
    return nullptr;
  }

  // The bitmap is reused across batches and files, so set every word this
  // batch reads.
  const auto numBytes = bits::nwords(numRows) * sizeof(uint64_t);
  dwio::common::ensureCapacity<int8_t>(
      deleteBitmap_, numBytes, connectorQueryCtx_->memoryPool());
  auto* deleted = deleteBitmap_->asMutable<uint64_t>();
  const auto rowNumber = baseRowReader_->nextRowNumber();
  if (selection != nullptr) {
    // The selection covers the whole file and marks the rows to return, while
    // 'deleted' covers the batch and marks the rows to skip. The selection
    // already leaves out the rows the deletion vector deletes, so the file has
    // no deletion vector reader.
    VELOX_CHECK_NULL(deletionVectorReader_);
    bits::copyBits(selection, rowNumber, deleted, 0, numRows);
    bits::negate(deleted, static_cast<int32_t>(numRows));
    return deleted;
  }
  std::memset(deleted, 0, numBytes);
  deletionVectorReader_->readDeletePositions(rowNumber, numRows, deleteBitmap_);
  return deleted;
}

bool PaimonSplitReader::ensureFileSplitReader() {
  if (baseReader_ != nullptr) {
    VELOX_CHECK_NOT_NULL(baseRowReader_);
    return true;
  }
  VELOX_CHECK_NULL(baseRowReader_);

  while (currentFileIndex_ < fileSplits_.size()) {
    // Point to the current file.
    fileSplit_ = fileSplits_[currentFileIndex_];
    // The data source configured the reader options for the first file, and
    // some of them depend on the file format, which can change between files.
    // The shared configuration takes a new format only when none is set.
    if (fileSplit_->fileFormat != baseReaderOpts_.fileFormat()) {
      baseReaderOpts_.setFileFormat(dwio::common::FileFormat::UNKNOWN);
      configureBaseReaderOptions();
    }

    // TODO: Add historical-schema adaptation using per-file schema metadata.
    connector::FileSplitReader::prepareSplit(metadataFilter_, *runtimeStats_);
    if (!emptySplit_) {
      maybeCreateDeletionVectorReader();
      return true;
    }
    // Empty preparation may leave a file reader but no row reader. Reset
    // the per-file state before advancing so the next file is prepared.
    baseReader_.reset();
    emptySplit_ = false;
    ++currentFileIndex_;
  }
  return false; // All files exhausted.
}

void PaimonSplitReader::maybeCreateDeletionVectorReader() {
  // finishFileSplitReader() drops the reader of the previous file.
  VELOX_CHECK_NULL(deletionVectorReader_);
  const auto& deletionFile =
      paimonSplit_->dataFiles()[currentFileIndex_].deletionFile;
  if (!deletionFile.has_value() || rowSelection() != nullptr) {
    return;
  }
  deletionVectorReader_ = std::make_unique<PaimonDeletionVectorReader>(
      *deletionFile,
      connectorQueryCtx_->memoryPool(),
      fileConfig_->config(),
      connectorQueryCtx_->fsTokenProvider());
}

std::vector<std::unique_ptr<PaimonMergeStream>>
PaimonSplitReader::openMergeStreams(
    const PaimonTableHandle& tableHandle,
    const RowTypePtr& valueColumns,
    uint64_t batchSize) {
  VELOX_CHECK_GT(batchSize, 0);
  const auto& dataFiles = paimonSplit_->dataFiles();
  // DWRF, ORC and Parquet readers read file column names as lowercase when the
  // session asks for it, while Nimble readers keep the names as written.
  const bool lowerCaseSystemColumns =
      fileConfig_->isFileColumnNamesReadAsLowerCase(
          connectorQueryCtx_->sessionProperties()) &&
      dataFiles.front().fileFormat != dwio::common::FileFormat::NIMBLE;
  const auto layout =
      std::make_shared<const PaimonMergeLayout>(PaimonMergeLayout::create(
          tableHandle, valueColumns, lowerCaseSystemColumns));
  const auto mergeTableHandle =
      std::make_shared<MergeTableHandle>(tableHandle, layout->type);
  // Merge reads have no filters, so they skip no file.
  dwio::common::RuntimeStats mergeRuntimeStats;

  std::vector<std::unique_ptr<PaimonMergeStream>> streams;
  streams.reserve(dataFiles.size());
  for (size_t fileIndex = 0; fileIndex < dataFiles.size(); ++fileIndex) {
    const auto& dataFile = dataFiles[fileIndex];
    // Each reader adapts its ScanSpec to its file, so the files read at once
    // cannot share one.
    //
    // TODO: Pass the filters on primary key columns as 'subfieldFilters', as
    // the MergeTableHandle TODO describes. 'outputSubfields' stays empty, since
    // the merge compares whole keys and sequence fields.
    const auto scanSpec = connector::FileDataSource::makeScanSpec(
        layout->type,
        /*outputSubfields=*/{},
        /*subfieldFilters=*/{},
        layout->type,
        /*partitionKeys=*/{},
        /*infoColumns=*/{},
        /*specialColumns=*/{},
        /*disableStatsBasedFilterReorder=*/false,
        pool_);
    auto reader = connector::FileSplitReader::create(
        makeFileConnectorSplit(*paimonSplit_, dataFile),
        mergeTableHandle,
        partitionKeys_,
        connectorQueryCtx_,
        fileConfig_,
        layout->type,
        dataIoStats_,
        metadataIoStats_,
        ioStats_,
        fileHandleFactory_,
        ioExecutor_,
        scanSpec);
    reader->initialize(
        /*randomSkip=*/nullptr, /*remainingFilterColumns=*/{});
    reader->prepareSplit(/*metadataFilter=*/nullptr, mergeRuntimeStats);
    auto deletionVectorReader = dataFile.deletionFile.has_value()
        ? std::make_unique<PaimonDeletionVectorReader>(
              *dataFile.deletionFile,
              pool_,
              fileConfig_->config(),
              connectorQueryCtx_->fsTokenProvider())
        : nullptr;
    streams.emplace_back(
        std::make_unique<PaimonMergeStream>(
            fileIndex,
            dataFile,
            std::move(reader),
            std::move(deletionVectorReader),
            layout,
            batchSize,
            pool_));
  }
  return streams;
}

void PaimonSplitReader::finishFileSplitReader() {
  VELOX_CHECK_LT(currentFileIndex_, fileSplits_.size());
  VELOX_CHECK_NOT_NULL(baseReader_);
  VELOX_CHECK_NOT_NULL(baseRowReader_);
  ++currentFileIndex_;
  baseReader_ = nullptr;
  baseRowReader_ = nullptr;
  deletionVectorReader_ = nullptr;
  emptySplit_ = false;
}

// static
std::shared_ptr<connector::FileConnectorSplit>
PaimonSplitReader::makeFileConnectorSplit(
    const PaimonConnectorSplit& paimonSplit,
    const PaimonDataFile& dataFile) {
  // TODO: Bind columns by field ID (ColumnMappingMode::kFieldId, or
  // kParquetFieldId for Parquet) for every Paimon table, as Paimon does, so
  // that reads survive renamed and dropped columns. Paimon ORC files keep the
  // IDs in "paimon.id" attributes, and the ORC reader reads only "iceberg.id".

  // Primary-key files put the key, sequence number and row kind columns
  // before the table columns, so bind table columns to file columns by name.
  std::optional<dwio::common::ColumnMappingMode> columnMappingMode;
  if (paimonSplit.tableType() == PaimonTableType::kPrimaryKey) {
    columnMappingMode = dwio::common::ColumnMappingMode::kName;
  }
  return std::make_shared<connector::FileConnectorSplit>(
      paimonSplit.connectorId,
      dataFile.path,
      dataFile.fileFormat,
      /*_start=*/0,
      /*_length=*/std::numeric_limits<uint64_t>::max(),
      /*splitWeight=*/0,
      /*cacheable=*/true,
      /*_properties=*/std::nullopt,
      paimonSplit.partitionKeys(),
      columnMappingMode);
}

} // namespace facebook::velox::connector::paimon
