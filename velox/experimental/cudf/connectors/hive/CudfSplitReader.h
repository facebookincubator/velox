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

#pragma once

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnectorSplit.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReaderByteFetch.h"
#include "velox/experimental/cudf/exec/NvtxHelper.h"

#include "velox/common/io/IoStatistics.h"
#include "velox/common/io/Options.h"
#include "velox/connectors/Connector.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/type/Type.h"

#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/types.hpp>

#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;

using CudfParquetReader =
    cudf::io::parquet::experimental::hybrid_scan_multifile;
using CudfParquetReaderPtr = std::unique_ptr<CudfParquetReader>;

/// Normalizes decimal columns, recursively, to their logical Velox types.
/// columnTypes must describe every column after numPrependedColumns, which
/// are left unchanged. Casts and buffer releases use the supplied stream.
std::unique_ptr<cudf::table> castDecimalColumnsToVeloxTypes(
    std::unique_ptr<cudf::table>&& table,
    std::span<const TypePtr> columnTypes,
    size_t numPrependedColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Returns the cuDF TIMESTAMP unit configured by CudfConfig::timestampUnit.
cudf::type_id constantTimestampType();

/// Recursively converts each TIMESTAMP leaf (excluding TIMESTAMP_DAYS / DATE)
/// to 'targetType' and floors it to 'precision' (3 = ms, 6 = us, 9 = ns) when
/// 'precision' is coarser than both the leaf's source unit and 'targetType'.
std::unique_ptr<cudf::column> normalizeTimestampColumn(
    std::unique_ptr<cudf::column> column,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Non-owning counterpart to normalizeTimestampColumn. Returns nullptr if no
/// TIMESTAMP leaf requires casting or flooring.
std::unique_ptr<cudf::column> normalizeTimestampColumnView(
    cudf::column_view column,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

class CudfSplitReader : public NvtxHelper {
 public:
  CudfSplitReader(
      std::shared_ptr<CudfHiveConnectorSplit> split,
      std::shared_ptr<const ::facebook::velox::connector::hive::HiveTableHandle>
          tableHandle,
      const RowTypePtr& outputType,
      const std::vector<std::string>& readColumnNames,
      FileHandleFactory* fileHandleFactory,
      folly::Executor* executor,
      const ConnectorQueryCtx* connectorQueryCtx,
      const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
      const std::shared_ptr<io::IoStatistics>& ioStatistics,
      const std::shared_ptr<IoStats>& ioStats,
      const cudf::ast::expression* subfieldFilterAst);

  virtual ~CudfSplitReader();

  /// Reads and returns the Parquet file metadatas, cached until prepareSplit()
  /// hands them to the cuDF reader. Returns no metadata when the split is
  /// empty.
  const std::vector<cudf::io::parquet::FileMetaData>& fileMetaDatas();

  /// Sets the split-specific pushdown filter. The expression must remain alive
  /// while the split is being read.
  void setPushdownFilter(const cudf::ast::expression* filter);

  /// Replaces the logical subfield filter with 'filter', built against the
  /// types the file's timestamps are read as, and makes the reader read them
  /// as 'timestampType', or at their native units if it is EMPTY, and cast
  /// them to the session unit after filtering. 'filter' must remain alive
  /// while the split is being read.
  void setNativeTimestampFilter(
      const cudf::ast::expression* filter,
      cudf::data_type timestampType);

  /// Opens the cuDF reader and sets up its options. Returns early without
  /// updating runtime statistics when the split is empty.
  /// @param runtimeStats Reference to the DataSource's runtime statistics
  void prepareSplit(dwio::common::RuntimeStats& runtimeStats);

  /// Returns whether the split is empty because its missing data file is
  /// ignored.
  bool emptySplit() const {
    return emptySplit_;
  }

  /// A table chunk and its row count
  struct TableChunk {
    std::unique_ptr<cudf::table> table;
    vector_size_t numRows{0};
  };

  /// Read the next raw cudf table chunk. Returns nullopt when done.
  virtual std::optional<TableChunk> next(uint64_t size);

  /// Rebinds the query context of a reader prepared in the background to the
  /// context owned by the driver that reads it. Must be called before reading
  /// from a reader that outlives the context it was prepared with.
  void setConnectorQueryCtx(const ConnectorQueryCtx* connectorQueryCtx);

  /// Start the reads of the column chunks of the current pass without waiting
  /// for them. Does nothing when they are already in flight or complete.
  void startColumnChunkFetch();

  /// Get the stream.
  cuda::stream_ref stream() const {
    return stream_;
  }

  /// Releases the reader, data source, parquet metadata and any pending
  /// column chunk fetches.
  virtual void resetSplit();

 protected:
  // Returns the connector config the reader was built with.
  const CudfHiveConfig& cudfHiveConfig() const {
    return *cudfHiveConfig_;
  }

  // Performs split-specific setup after the Parquet footer is loaded.
  virtual void prepareSplitInternal(dwio::common::RuntimeStats& runtimeStats);

  // Returns whether the split is skipped.
  virtual bool isSplitSkipped() const;

  // Return the split-specific filter to push down to the cuDF reader.
  virtual cudf::ast::expression const* pushdownFilter() const;

  // Determine the output memory resource for the cuDF reader.
  virtual rmm::device_async_resource_ref determineCudfMemoryResource() const;

  // Read the next table chunk from the parquet reader. Returns nullopt when no
  // more data. All read decimals, including nested,filter-only and
  // equality-delete key columns, have their logical Velox scale and storage
  // width (DECIMAL64 for short decimals, DECIMAL128 for long decimals) before
  // deferred filters or equality deletes consume the table. A prepended
  // row-index column is not part of the logical read schema.
  virtual std::optional<TableChunk> readNextChunk();

  // Setup the cuDF data source. Marks the split empty when its missing data
  // file is ignored.
  void setupCudfDataSource();

  // Returns whether the session ignores missing files.
  bool ignoreMissingFiles() const;

  // Marks the split empty after an ignored missing data file, dropping its
  // data source and footer metadata.
  void markSplitEmpty();

  // Create the parquet reader and select the row group passes to read.
  void createCudfReader();

  // Read file metadatas and cache `fileColumnNames_`, `baseReadOffset_` and
  // `splitRowCount_` from the Parquet footer.
  void cacheSchemaFromMetadata();

  // Returns the {start row, row count} covered by the split.
  std::pair<std::size_t, std::size_t> computeSplitRowRange() const;

  // Return the logical subfield filter AST used after reading.
  const cudf::ast::expression* subfieldFilterAst() const;

  // Return whether the pushdown filter was built for the current split.
  bool hasSplitSpecificPushdownFilter() const;

  // Returns true if the output column at 'columnIndex' was injected (e.g. an
  // Iceberg partition constant) rather than read from the Parquet file, so
  // reader timestamp precision flooring must not be applied to it.
  virtual bool isInjectedOutputColumn(size_t /*columnIndex*/) const {
    return false;
  }

  std::shared_ptr<CudfHiveConnectorSplit> split_;
  std::shared_ptr<const ::facebook::velox::connector::hive::HiveTableHandle>
      tableHandle_;
  const RowTypePtr outputType_;
  std::vector<std::string> readColumnNames_;
  // Logical types aligned with readColumnNames_, including hidden read columns.
  std::vector<TypePtr> readColumnTypes_;

  FileHandleFactory* fileHandleFactory_;
  folly::Executor* executor_;
  const ConnectorQueryCtx* connectorQueryCtx_;

  std::shared_ptr<io::IoStatistics> ioStatistics_;
  std::shared_ptr<IoStats> ioStats_;

  cuda::stream_ref stream_{cudaStream_t{cudaStreamDefault}};

  // Parquet metadata(s) for the current split(s).
  std::vector<cudf::io::parquet::FileMetaData> fileMetaDatas_;

  // Whether to prepend a row index column to the output.
  bool prependRowIndex_{false};

  // Whether Parquet column names are matched case-insensitively.
  bool caseInsensitiveColumnNames_{false};

  // Top-level column names from the file metadata.
  std::unordered_set<std::string> fileColumnNames_;

  // Whether `readColumnNames_` is just file columns in the same order.
  bool readAllFileColumns_{false};

  // Tracks the absolute row range covered by the split.
  std::size_t baseReadOffset_{0};
  std::size_t splitRowCount_{0};

  // Whether the split reads no columns, so no cuDF reader exists and the row
  // count comes from the Parquet footer.
  bool noColumnsToRead_{false};

  // Set by setNativeTimestampFilter(): the type timestamps are read as before
  // filtering, EMPTY for their native units.
  std::optional<cudf::data_type> nativeTimestampType_;

  // The configured cuDF timestamp unit (CudfConfig::timestampUnit), which
  // callers see timestamps as.
  const cudf::data_type sessionTimestampType_;

  // The CPU reader timestamp precision (3=ms, 6=us, 9=ns) from
  // HiveConfig::readTimestampUnit.
  uint8_t readTimestampPrecision_{3};

 private:
  // Stores row group indices for one Parquet source.
  using RowGroupIndices = std::vector<cudf::size_type>;

  // Stores row group indices by split.
  using RowGroupIndicesBySplit = std::vector<RowGroupIndices>;

  // Stores per-split row group indices by read pass.
  using RowGroupPasses = std::vector<RowGroupIndicesBySplit>;

  // Tracks how far the row group passes of the current split have been read.
  struct RowGroupPassState {
    // Row groups to read, indexed as passes[pass][split][rowGroup], in read
    // order.
    RowGroupPasses passes;

    // The pass being materialized.
    size_t currentPass{0};

    // Whether the chunked read of the current pass has been set up.
    bool isChunkingSetup{false};

    // Owns the device data of the current pass.
    ByteRangeFetch fetch;
  };

  // Setup the cuDF reader options
  void setupReaderOptions();

  // Setup Parquet column and offset indexes for the cudf split reader.
  void setupPageIndexes();

  // Return the row groups to read, grouped into passes bounded by the pass
  // read limit. Empty when the split has no row groups left after pruning.
  RowGroupPasses selectRowGroupPasses();

  // Wait for the column chunks of the current pass, fetching them first if
  // that has not started yet, and set up its chunked read.
  void setupChunkingForCurrentPass(rmm::device_async_resource_ref mr);

  // Wait for any reads of the current pass, then release its column chunk data.
  void releaseCurrentPassData();

  std::shared_ptr<CudfHiveConfig> cudfHiveConfig_;
  memory::MemoryPool* pool_;

  // cuDF split reader stuff.
  std::shared_ptr<cudf::io::datasource> dataSource_;
  cudf::io::parquet_reader_options readerOptions_;
  CudfParquetReaderPtr splitReader_;

  // Row group passes and byte fetch states.
  std::unique_ptr<RowGroupPassState> passState_;
  bool serializeIoRequests_{false};

  // Chunk and pass read limits resolved from the session when the reader is
  // created.
  std::size_t chunkReadLimit_{0};
  std::size_t passReadLimit_{0};

  dwio::common::ReaderOptions baseReaderOpts_;
  const cudf::ast::expression* subfieldFilterAst_;
  cudf::ast::expression const* pushdownFilterExpr_;
  bool hasSplitSpecificPushdownFilter_{false};
  // Set when an ignored missing data file leaves nothing to read.
  bool emptySplit_{false};

  struct TotalScanTimeCallbackData {
    // SteadyTime reading in microseconds when the chunk read started.
    uint64_t startTimeUs;
    std::shared_ptr<io::IoStatistics> ioStatistics;
  };

  static void totalScanTimeCalculator(void* userData);
};

} // namespace facebook::velox::cudf_velox::connector::hive
