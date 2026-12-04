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
#include "velox/experimental/cudf/TimestampUtils.h"
#include "velox/experimental/cudf/connectors/hive/BufferedInputDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/caching/CacheTTLController.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/HiveDataSource.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/functions/lib/string/StringImpl.h"
#ifdef VELOX_ENABLE_ABFS
#include "velox/connectors/hive/storage_adapters/abfs/AbfsUtil.h"
#endif

#include <cudf/column/column.hpp>
#include <cudf/datetime.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/io/types.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda_runtime.h>
#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <system_error>
#include <tuple>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;
using namespace facebook::velox::connector::hive;

namespace {

// Checks whether the `path` uses an ABFS scheme
bool isAbfsPath([[maybe_unused]] const std::string_view path) {
#ifdef VELOX_ENABLE_ABFS
  return ::facebook::velox::filesystems::isAbfsFile(path);
#else
  return false;
#endif
}

// Rebuilds a struct/list column in-place after possibly transforming (e.g.,
// decimal-casting) its children.
template <typename TransformChildrenFn>
std::unique_ptr<cudf::column> rebuildWithTransformedChildren(
    std::unique_ptr<cudf::column> col,
    TransformChildrenFn&& transformFn) {
  auto const type = col->type();
  auto const size = col->size();
  auto const nullCount = col->null_count();
  auto contents = col->release();
  transformFn(contents.children);
  return std::make_unique<cudf::column>(
      type,
      size,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount,
      std::move(contents.children));
}

// Recursively casts columns to the expected Velox type iff the column is:
//  - Decimal type but not the expected Velox type.
//  - Struct type: with any of its children being decimal type but not the
//  expected Velox type. Rebuilt in place with the casted children.
//  - List type: with its `child` being decimal type but not the expected Velox
//  type. Rebuilt in place with the casted children.
std::unique_ptr<cudf::column> castDecimalColumns(
    std::unique_ptr<cudf::column> col,
    const TypePtr& veloxType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Decimal type (base case)
  if (veloxType->isDecimal()) {
    auto const targetType = veloxToCudfDataType(veloxType);
    if (col->type() != targetType) {
      return cudf::cast(col->view(), targetType, stream, withTempMr(mr));
    }
    return col;
  }

  // Struct type
  if (veloxType->kind() == TypeKind::ROW) {
    auto const& rowType = veloxType->asRow();
    auto const numChildren = static_cast<size_t>(col->num_children());
    VELOX_CHECK_EQ(
        numChildren,
        rowType.size(),
        "Scanned STRUCT column has {} fields but the expected schema has {}.",
        numChildren,
        rowType.size());
    return rebuildWithTransformedChildren(std::move(col), [&](auto& children) {
      for (size_t i = 0; i < numChildren; ++i) {
        children[i] = castDecimalColumns(
            std::move(children[i]), rowType.childAt(i), stream, mr);
      }
    });
  }

  // List type
  if (veloxType->kind() == TypeKind::ARRAY) {
    // A LIST column stores [offsets, child]; only the child may hold decimal
    // data.
    VELOX_CHECK_EQ(
        col->num_children(),
        2,
        "LIST column must have exactly 2 children: [offsets, child]");
    return rebuildWithTransformedChildren(std::move(col), [&](auto& children) {
      auto const childIdx = cudf::lists_column_view::child_column_index;
      children[childIdx] = castDecimalColumns(
          std::move(children[childIdx]), veloxType->childAt(0), stream, mr);
    });
  }

  return col;
}

cudf::datetime::rounding_frequency floorFrequencyForPrecision(
    uint8_t precision) {
  switch (precision) {
    case 3:
      return cudf::datetime::rounding_frequency::MILLISECOND;
    case 6:
      return cudf::datetime::rounding_frequency::MICROSECOND;
    default:
      VELOX_FAIL("Unsupported reader timestamp precision: {}", precision);
  }
}

std::unique_ptr<cudf::column> normalizeTimestampLeaf(
    cudf::column_view view,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const auto sourceDigits = timestampUnitPrecisionDigits(view.type().id());
  const auto targetDigits = timestampUnitPrecisionDigits(targetType.id());
  const bool needCast = view.type() != targetType;
  const bool needFloor = precision < targetDigits && precision < sourceDigits;
  if (!needCast && !needFloor) {
    return nullptr;
  }
  std::unique_ptr<cudf::column> result;
  if (needCast) {
    result = cudf::cast(
        view, targetType, stream, withTempMr(needFloor ? get_temp_mr() : mr));
  }
  if (needFloor) {
    result = cudf::datetime::floor_datetimes(
        result ? result->view() : view,
        floorFrequencyForPrecision(precision),
        stream,
        withTempMr(mr));
  }
  return result;
}

int64_t rowGroupOffset(const cudf::io::parquet::RowGroup& rowGroup) {
  if (rowGroup.file_offset.has_value()) {
    return rowGroup.file_offset.value();
  }
  if (rowGroup.columns.front().file_offset != 0) {
    return rowGroup.columns.front().file_offset;
  }
  const auto& column = rowGroup.columns.front().meta_data;
  return column.dictionary_page_offset != 0
      ? std::min(column.dictionary_page_offset, column.data_page_offset)
      : column.data_page_offset;
}

// Interim guard (D11): libcudf currently scales Parquet INT64 timestamp
// columns up without checking for int64 overflow, which silently wraps values
// outside the target unit's range. Remove this guard once libcudf throws on
// Parquet timestamp upscale overflow.
// Known gaps: INT96 columns and column chunks without min/max statistics.
void checkParquetTimestampStats(
    const cudf::io::parquet::FileMetaData& meta,
    const std::string& filePath,
    uint64_t splitStart,
    uint64_t splitSize,
    const std::vector<std::string>& readColumnNames,
    bool caseInsensitiveColumnNames,
    cudf::type_id targetUnit) {
  const auto targetDigits = timestampUnitPrecisionDigits(targetUnit);
  // Only MILLIS (3) or MICROS (6) can be scaled up to a finer unit.
  if (targetDigits <= 3) {
    return;
  }
  if (meta.schema.empty()) {
    return;
  }

  std::unordered_set<std::string> readSet;
  readSet.reserve(readColumnNames.size());
  for (const auto& name : readColumnNames) {
    readSet.insert(
        caseInsensitiveColumnNames
            ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
            : name);
  }

  struct CheckedColumn {
    size_t leafIndex;
    std::string path;
    int64_t scale;
  };
  std::vector<CheckedColumn> checkedColumns;

  using ParquetType = cudf::io::parquet::Type;
  using ConvertedType = cudf::io::parquet::ConvertedType;

  size_t leafIndex = 0;
  auto collectLeaves = [&](auto&& self,
                           int32_t schemaIdx,
                           const std::string& path,
                           bool isRead) -> void {
    const auto& elem = meta.schema[schemaIdx];
    if (elem.children_idx.empty()) {
      if (isRead && elem.type == ParquetType::INT64) {
        std::optional<cudf::type_id> fileUnit;
        if (elem.logical_type.has_value()) {
          const auto& logical = *elem.logical_type;
          if (logical.is_timestamp_millis()) {
            fileUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
          } else if (logical.is_timestamp_micros()) {
            fileUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
          } else if (logical.is_timestamp_nanos()) {
            fileUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
          }
        } else if (elem.converted_type == ConvertedType::TIMESTAMP_MILLIS) {
          fileUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
        } else if (elem.converted_type == ConvertedType::TIMESTAMP_MICROS) {
          fileUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
        }
        if (fileUnit.has_value()) {
          const auto fileDigits = timestampUnitPrecisionDigits(*fileUnit);
          if (fileDigits < targetDigits) {
            int64_t scale = 1;
            for (uint8_t d = fileDigits; d < targetDigits; d += 3) {
              scale *= 1'000;
            }
            checkedColumns.push_back({leafIndex, path, scale});
          }
        }
      }
      ++leafIndex;
      return;
    }
    for (const auto childIdx : elem.children_idx) {
      VELOX_CHECK_LT(
          childIdx,
          meta.schema.size(),
          "Parquet schema child index out of range");
      const auto& childName = meta.schema[childIdx].name;
      self(
          self,
          childIdx,
          path.empty() ? childName : fmt::format("{}.{}", path, childName),
          isRead);
    }
  };

  const auto& root = meta.schema.front();
  for (const auto childIdx : root.children_idx) {
    VELOX_CHECK_LT(
        childIdx, meta.schema.size(), "Parquet schema child index out of range");
    const auto& name = meta.schema[childIdx].name;
    const auto lookupName = caseInsensitiveColumnNames
        ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
        : name;
    collectLeaves(collectLeaves, childIdx, name, readSet.contains(lookupName));
  }

  if (checkedColumns.empty()) {
    return;
  }

  constexpr __int128_t kMin = std::numeric_limits<int64_t>::min();
  constexpr __int128_t kMax = std::numeric_limits<int64_t>::max();
  for (const auto& rowGroup : meta.row_groups) {
    if (rowGroup.columns.empty()) {
      continue;
    }
    const auto offset = rowGroupOffset(rowGroup);
    if (std::cmp_less(offset, splitStart) || offset - splitStart >= splitSize) {
      continue;
    }
    for (const auto& checked : checkedColumns) {
      if (checked.leafIndex >= rowGroup.columns.size()) {
        continue;
      }
      const auto& stats = rowGroup.columns[checked.leafIndex].meta_data.statistics;
      const auto& minBytes = stats.min_value ? stats.min_value : stats.min;
      const auto& maxBytes = stats.max_value ? stats.max_value : stats.max;
      for (const auto* bound : {&minBytes, &maxBytes}) {
        if (!bound->has_value() || (*bound)->size() != sizeof(int64_t)) {
          continue;
        }
        int64_t val = 0;
        std::memcpy(&val, (*bound)->data(), sizeof(int64_t));
        const __int128_t scaled = static_cast<__int128_t>(val) * checked.scale;
        if (scaled < kMin || scaled > kMax) {
          VELOX_USER_FAIL(
              "Parquet file '{}' column '{}' has INT64 timestamp statistics "
              "value {} outside the range of cudf.timestamp_unit={} when "
              "scaled up; libcudf currently wraps out-of-range upscaled "
              "Parquet timestamps",
              filePath,
              checked.path,
              val,
              timestampUnitName(targetUnit));
        }
      }
    }
  }
}

} // namespace

std::unique_ptr<cudf::column> normalizeTimestampColumn(
    std::unique_ptr<cudf::column> column,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (cudf::is_timestamp(column->type()) &&
      column->type().id() != cudf::type_id::TIMESTAMP_DAYS) {
    if (auto normalized = normalizeTimestampLeaf(
            column->view(), targetType, precision, stream, mr)) {
      return normalized;
    }
  } else if (column->num_children() > 0) {
    return rebuildWithTransformedChildren(
        std::move(column), [&](auto& children) {
          for (auto& child : children) {
            child = normalizeTimestampColumn(
                std::move(child), targetType, precision, stream, mr);
          }
        });
  }
  return column;
}

std::unique_ptr<cudf::column> normalizeTimestampColumnView(
    cudf::column_view column,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (cudf::is_timestamp(column.type()) &&
      column.type().id() != cudf::type_id::TIMESTAMP_DAYS) {
    return normalizeTimestampLeaf(column, targetType, precision, stream, mr);
  }
  if (column.num_children() > 0) {
    if (column.offset() != 0) {
      auto copy =
          std::make_unique<cudf::column>(column, stream, withTempMr(mr));
      return normalizeTimestampColumn(
          std::move(copy), targetType, precision, stream, mr);
    }
    bool anyChanged = false;
    std::vector<std::unique_ptr<cudf::column>> children;
    children.reserve(column.num_children());
    for (cudf::size_type i = 0; i < column.num_children(); ++i) {
      auto normalized = normalizeTimestampColumnView(
          column.child(i), targetType, precision, stream, mr);
      if (normalized) {
        anyChanged = true;
      }
      children.push_back(std::move(normalized));
    }
    if (!anyChanged) {
      return nullptr;
    }
    for (cudf::size_type i = 0; i < column.num_children(); ++i) {
      if (!children[i]) {
        children[i] = std::make_unique<cudf::column>(
            column.child(i), stream, withTempMr(mr));
      }
    }
    return std::make_unique<cudf::column>(
        column.type(),
        column.size(),
        rmm::device_buffer{0, stream, mr},
        cudf::copy_bitmask(column, stream, withTempMr(mr)),
        column.null_count(),
        std::move(children));
  }
  return nullptr;
}

std::unique_ptr<cudf::table> castDecimalColumnsToVeloxTypes(
    std::unique_ptr<cudf::table>&& table,
    std::span<const TypePtr> columnTypes,
    size_t numPrependedColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_EQ(
      numPrependedColumns + columnTypes.size(),
      table->view().num_columns(),
      "Read column types must match the cuDF table width");
  auto columns = table->release();
  for (size_t i = 0; i < columnTypes.size(); ++i) {
    const auto columnIndex = numPrependedColumns + i;
    columns[columnIndex] = castDecimalColumns(
        std::move(columns[columnIndex]), columnTypes[i], stream, mr);
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

cudf::type_id constantTimestampType() {
  return CudfConfig::getInstance().timestampUnit;
}

CudfSplitReader::CudfSplitReader(
    std::shared_ptr<CudfHiveConnectorSplit> split,
    std::shared_ptr<const HiveTableHandle> tableHandle,
    const RowTypePtr& outputType,
    const std::vector<std::string>& readColumnNames,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
    const std::shared_ptr<io::IoStatistics>& ioStatistics,
    const std::shared_ptr<IoStats>& ioStats,
    const cudf::ast::expression* subfieldFilterAst)
    : NvtxHelper(
          nvtx3::rgb{80, 171, 241},
          std::nullopt,
          fmt::format("[split:{}]", split ? split->filePath : "unknown")),
      split_(std::move(split)),
      tableHandle_(std::move(tableHandle)),
      outputType_(outputType),
      readColumnNames_(readColumnNames),
      readColumnTypes_(outputType->children()),
      fileHandleFactory_(fileHandleFactory),
      executor_(executor),
      connectorQueryCtx_(connectorQueryCtx),
      ioStatistics_(ioStatistics),
      ioStats_(ioStats),
      sessionTimestampType_(cudf::data_type{CudfConfig::getInstance().timestampUnit}),
      cudfHiveConfig_(cudfHiveConfig),
      pool_(connectorQueryCtx->memoryPool()),
      baseReaderOpts_(pool_),
      subfieldFilterAst_(subfieldFilterAst),
      pushdownFilterExpr_(subfieldFilterAst) {
  VELOX_CHECK_GE(
      readColumnNames_.size(),
      readColumnTypes_.size(),
      "Read columns must include all output columns");
  if (readColumnNames_.size() > readColumnTypes_.size()) {
    const auto& dataColumns = tableHandle_->dataColumns();
    VELOX_CHECK_NOT_NULL(
        dataColumns,
        "Table schema is required to resolve filter-only column types");
    for (size_t i = readColumnTypes_.size(); i < readColumnNames_.size(); ++i) {
      readColumnTypes_.push_back(dataColumns->findChild(readColumnNames_[i]));
    }
  }
  VELOX_DCHECK_EQ(readColumnNames_.size(), readColumnTypes_.size());
  baseReaderOpts_.setDataIoStats(ioStatistics_);
  baseReaderOpts_.setMetadataIoStats(ioStatistics_);

  // The cuDF path doesn't use
  // connector::FileSplitReader::configureReaderOptions() to apply
  // configurations so load-quantum, max-coalesced-bytes and
  // max-coalesced-distance-bytes are applied here so a tuned load-quantum
  // reaches CachedBufferedInput.
  const ::facebook::velox::connector::hive::HiveConfig hiveConfig(
      cudfHiveConfig_->config());
  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();
  baseReaderOpts_.setLoadQuantum(hiveConfig.loadQuantum(sessionProperties));
  baseReaderOpts_.setMaxCoalesceBytes(
      hiveConfig.maxCoalescedBytes(sessionProperties));
  baseReaderOpts_.setMaxCoalesceDistance(
      hiveConfig.maxCoalescedDistanceBytes(sessionProperties));
  caseInsensitiveColumnNames_ =
      hiveConfig.isFileColumnNamesReadAsLowerCase(sessionProperties);
  readTimestampPrecision_ = hiveConfig.readTimestampUnit(sessionProperties);
}

CudfSplitReader::~CudfSplitReader() {
  // A split abandoned before it is read, e.g. when the task is cancelled while
  // the preloader prepares it, can still have reads in flight or queued.
  if (passState_ == nullptr) {
    return;
  }
  try {
    releaseCurrentPassData();
  } catch (const std::exception& e) {
    // The data of a failed read is being dropped anyway, so the failure must
    // not propagate out of the destructor.
    LOG(ERROR) << fmt::format(
        "Failed to discard the reads of an abandoned split. Path: {}. Error: {}.",
        split_ != nullptr ? split_->filePath : "unknown",
        e.what());
  }
}

void CudfSplitReader::prepareSplitInternal(
    dwio::common::RuntimeStats& /*runtimeStats*/) {
  // Read file metadata and cache schema information
  cacheSchemaFromMetadata();

  // No columns to read (e.g. `count(*)`): take the row count from the footer.
  noColumnsToRead_ = readColumnNames_.empty();
  if (noColumnsToRead_) {
    VELOX_CHECK_NULL(
        pushdownFilter(),
        "A footer-derived row count cannot honor a pushed-down filter");
    return;
  }

  createCudfReader();
}

void CudfSplitReader::cacheSchemaFromMetadata() {
  fileMetaDatas();

  VELOX_CHECK_EQ(
      fileMetaDatas_.size(),
      1,
      "Expected a single parquet footer for the split's data file");
  const auto& meta = fileMetaDatas_.front();
  VELOX_CHECK(not meta.schema.empty(), "Parquet footer schema is empty");
  VELOX_CHECK_GE(meta.num_rows, 0, "Parquet footer reports negative row count");
  std::tie(baseReadOffset_, splitRowCount_) = computeSplitRowRange();

  const auto& root = meta.schema.front();
  fileColumnNames_.clear();
  fileColumnNames_.reserve(root.children_idx.size());
  for (const auto childIdx : root.children_idx) {
    VELOX_CHECK_LT(
        childIdx,
        meta.schema.size(),
        "Parquet schema child index out of range");
    const auto& name = meta.schema[childIdx].name;
    fileColumnNames_.insert(
        caseInsensitiveColumnNames_
            ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
            : name);
  }
}

std::pair<std::size_t, std::size_t> CudfSplitReader::computeSplitRowRange()
    const {
  // Note: This function implements the same logic as cuDF's hybrid scan
  // reader's `filter_row_groups_with_byte_range()` API
  std::size_t startRow{0};
  std::size_t numRows{0};
  for (const auto& rowGroup : fileMetaDatas_.front().row_groups) {
    VELOX_CHECK(
        not rowGroup.columns.empty(),
        "Parquet footer reports a row group with no column chunks");
    const auto offset = rowGroupOffset(rowGroup);
    if (std::cmp_less(offset, split_->start)) {
      startRow += rowGroup.num_rows;
    } else if (offset - split_->start < split_->size()) {
      numRows += rowGroup.num_rows;
    }
  }
  return {startRow, numRows};
}

void CudfSplitReader::setPushdownFilter(const cudf::ast::expression* filter) {
  VELOX_CHECK_NOT_NULL(filter);
  pushdownFilterExpr_ = filter;
  hasSplitSpecificPushdownFilter_ = true;
}

void CudfSplitReader::setNativeTimestampFilter(
    const cudf::ast::expression* filter,
    cudf::data_type timestampType) {
  VELOX_CHECK_NOT_NULL(filter);
  subfieldFilterAst_ = filter;
  nativeTimestampType_ = timestampType;
}

void CudfSplitReader::prepareSplit(dwio::common::RuntimeStats& runtimeStats) {
  stream_ = cudfGlobalStreamPool().get_stream();
  fileMetaDatas();
  if (emptySplit_) {
    return;
  }
  prepareSplitInternal(runtimeStats);

  // Update runtime stats.
  if (isSplitSkipped()) {
    runtimeStats.skippedSplits++;
    // An unbounded length means the whole file, whose size the split does not
    // carry, so it contributes no byte count.
    if (split_->length != std::numeric_limits<uint64_t>::max()) {
      runtimeStats.skippedSplitBytes += static_cast<int64_t>(split_->length);
    }
  } else {
    runtimeStats.processedSplits++;
  }
}

std::optional<CudfSplitReader::TableChunk> CudfSplitReader::next(
    uint64_t /*size*/) {
  VELOX_NVTX_OPERATOR_FUNC_RANGE();

  // Record start time before reading chunk
  auto startTimeUs = SteadyTime::now<std::chrono::microseconds>();

  auto chunkOpt = readNextChunk();
  if (!chunkOpt.has_value()) {
    return std::nullopt;
  }

  // Filters applied in readNextChunk() compare at the read units; callers see
  // the configured cuDF timestamp unit floored to the CPU reader precision for
  // physical file columns (injected partition constants keep full precision).
  auto columns = chunkOpt->table->release();
  for (size_t i = 0; i < columns.size(); ++i) {
    if (!isInjectedOutputColumn(i)) {
      columns[i] = normalizeTimestampColumn(
          std::move(columns[i]),
          sessionTimestampType_,
          readTimestampPrecision_,
          stream_,
          get_output_mr());
    }
  }
  chunkOpt->table = std::make_unique<cudf::table>(std::move(columns));

  TotalScanTimeCallbackData* callbackData =
      new TotalScanTimeCallbackData{startTimeUs, ioStatistics_};

  // Launch host callback to calculate timing when scan completes
  cudaLaunchHostFunc(
      stream_.get(), &CudfSplitReader::totalScanTimeCalculator, callbackData);

  return chunkOpt;
}

void CudfSplitReader::setConnectorQueryCtx(
    const ConnectorQueryCtx* connectorQueryCtx) {
  VELOX_CHECK_NOT_NULL(connectorQueryCtx);
  // A preloaded split can be adopted by a driver with a different memory pool.
  // Only the context pointer changes; 'pool_' and its buffers stay with the
  // pool that allocated them.
  connectorQueryCtx_ = connectorQueryCtx;
}

std::optional<CudfSplitReader::TableChunk> CudfSplitReader::readNextChunk() {
  if (noColumnsToRead_) {
    // A Velox vector holds at most `vector_size_t` rows, so the footer row
    // count of a larger split is returned over several tables.
    const auto numRows = std::min<std::size_t>(
        splitRowCount_,
        static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()));
    if (numRows == 0) {
      return std::nullopt;
    }
    splitRowCount_ -= numRows;
    return TableChunk{
        std::make_unique<cudf::table>(
            std::vector<std::unique_ptr<cudf::column>>{}),
        static_cast<vector_size_t>(numRows)};
  }

  VELOX_CHECK_NOT_NULL(splitReader_, "cuDF parquet reader not present");
  VELOX_CHECK_NOT_NULL(passState_, "Row group pass state not present");

  auto outputMr = determineCudfMemoryResource();

  if (passState_->currentPass >= passState_->passes.size()) {
    return std::nullopt;
  }

  if (not passState_->isChunkingSetup) {
    setupChunkingForCurrentPass(outputMr);
    VELOX_CHECK(
        splitReader_->has_next_table_chunk(),
        "cuDF row group pass did not produce a table chunk");
  }

  auto tableWithMetadata = splitReader_->materialize_all_columns_chunk();

  // This was the last chunk of the pass. Drop its fetch buffers and begin
  // I/O for the next pass while the caller consumes this table.
  if (not splitReader_->has_next_table_chunk()) {
    releaseCurrentPassData();
    passState_->isChunkingSetup = false;
    ++passState_->currentPass;
    if (passState_->currentPass < passState_->passes.size()) {
      startColumnChunkFetch();
    } else {
      passState_->passes.clear();
    }
  }

  auto table = castDecimalColumnsToVeloxTypes(
      std::move(tableWithMetadata.tbl),
      readColumnTypes_,
      prependRowIndex_ ? 1 : 0,
      stream_,
      outputMr);
  const auto numRows = table->num_rows();
  return TableChunk{std::move(table), numRows};
}

void CudfSplitReader::startColumnChunkFetch() {
  // Return if there's no passes or if the fetch is already started or if
  // the chunking is already setup.
  if (passState_ == nullptr or
      passState_->currentPass >= passState_->passes.size() or
      passState_->fetch.pending.valid() or passState_->isChunkingSetup) {
    return;
  }

  const auto& rowGroupIndices = passState_->passes[passState_->currentPass];

  // Byte ranges are flattened across sources; the source index map is only
  // needed once a reader spans multiple data sources.
  const auto columnChunkByteRanges =
      splitReader_
          ->all_column_chunks_byte_ranges(rowGroupIndices, readerOptions_)
          .first;

  nvtxRangePush("startColumnChunkFetch");
  passState_->fetch = fetchByteRangesAsync(
      dataSource_,
      columnChunkByteRanges,
      serializeIoRequests_,
      stream_,
      tempMrs());
  nvtxRangePop();
}

void CudfSplitReader::setupChunkingForCurrentPass(
    rmm::device_async_resource_ref mr) {
  // No-op when the fetch was already started while preparing the split.
  startColumnChunkFetch();

  // Wait for all reads of the pass to complete.
  passState_->fetch.wait();

  splitReader_->setup_chunking_for_all_columns(
      chunkReadLimit_,
      passReadLimit_,
      passState_->passes[passState_->currentPass],
      passState_->fetch.data,
      readerOptions_,
      stream_,
      withTempMr(mr));

  passState_->isChunkingSetup = true;
}

void CudfSplitReader::releaseCurrentPassData() {
  // Queued or active reads can still write into the buffers being released.
  passState_->fetch.wait();
  passState_->fetch = {};
}

void CudfSplitReader::resetSplit() {
  if (passState_ != nullptr) {
    releaseCurrentPassData();
  }
  splitReader_.reset();
  passState_.reset();
  dataSource_.reset();
  fileMetaDatas_.clear();
  pushdownFilterExpr_ = subfieldFilterAst_;
  hasSplitSpecificPushdownFilter_ = false;
  emptySplit_ = false;
  fileColumnNames_.clear();
  baseReadOffset_ = 0;
  splitRowCount_ = 0;
  readAllFileColumns_ = false;
  noColumnsToRead_ = false;
}

cudf::ast::expression const* CudfSplitReader::pushdownFilter() const {
  return pushdownFilterExpr_;
}

const cudf::ast::expression* CudfSplitReader::subfieldFilterAst() const {
  return subfieldFilterAst_;
}

bool CudfSplitReader::isSplitSkipped() const {
  return false;
}

bool CudfSplitReader::hasSplitSpecificPushdownFilter() const {
  return hasSplitSpecificPushdownFilter_;
}

namespace {

// Names the split's file for cuDF, with its size when the split carries one,
// so that a remote open skips the request for the size.
cudf::io::source_info makeSourceInfo(const CudfHiveConnectorSplit& split) {
  cudf::io::filepath_source source{.path = split.filePath};
  if (const auto fileSize = split.fileSize()) {
    source.size = static_cast<std::size_t>(*fileSize);
  }
  return cudf::io::source_info{
      std::vector<cudf::io::filepath_source>{std::move(source)}};
}

} // namespace

bool CudfSplitReader::ignoreMissingFiles() const {
  const HiveConfig hiveConfig(cudfHiveConfig_->config());
  return hiveConfig.ignoreMissingFiles(connectorQueryCtx_->sessionProperties());
}

void CudfSplitReader::markSplitEmpty() {
  emptySplit_ = true;
  dataSource_.reset();
  fileMetaDatas_.clear();
}

void CudfSplitReader::setupCudfDataSource() {
  if (dataSource_ or emptySplit_) {
    return;
  }

  const auto useBufferedInput = cudfHiveConfig_->useBufferedInputSession(
      connectorQueryCtx_->sessionProperties());

  VELOX_CHECK(
      not isAbfsPath(split_->filePath) or useBufferedInput,
      "ABFS blobs require buffered input data source. "
      "Set the session property '{}' (or connector property '{}') to 'true'. "
      "Blob Path: {}.",
      CudfHiveConfig::kUseBufferedInputSession,
      CudfHiveConfig::kUseBufferedInput,
      split_->filePath);

  const bool ignoreMissingFiles = this->ignoreMissingFiles();

  // Helper to create a KvikIO data source.
  auto makeKvikioDataSource = [&]() {
    try {
      dataSource_ = std::move(
          cudf::io::make_datasources(makeSourceInfo(*split_)).front());
    } catch (const std::system_error& e) {
      // KvikIO preserves errno for local opens only.
      // TODO: Ignore missing remote files once KvikIO reports them
      // distinctly.
      if (ignoreMissingFiles and
          e.code() == std::errc::no_such_file_or_directory) {
        markSplitEmpty();
        return;
      }
      throw;
    }
  };

  // Use KvikIO data source if we don't want to use the BufferedInput source
  if (not useBufferedInput) {
    VLOG(1) << fmt::format(
        "Using KvikIO data source for file: {}", split_->filePath);
    makeKvikioDataSource();
    return;
  }

  auto fileHandleCachePtr = FileHandleCachedPtr{};
  try {
    const auto fileHandleKey = FileHandleKey{
        .filename = split_->filePath,
        .tokenProvider = connectorQueryCtx_->fsTokenProvider()};
    auto fileProperties = split_->properties.value_or(FileProperties{});
    // The size can also come from the $file_size info column.
    fileProperties.fileSize = split_->fileSize();
    fileProperties.cancellationToken = connectorQueryCtx_->cancellationToken();
    fileHandleCachePtr = fileHandleFactory_->generate(
        fileHandleKey, &fileProperties, ioStats_ ? ioStats_.get() : nullptr);
    VELOX_CHECK_NOT_NULL(fileHandleCachePtr.get());
  } catch (const VeloxRuntimeError& e) {
    if (ignoreMissingFiles) {
      if (e.errorCode() == error_code::kFileNotFound) {
        markSplitEmpty();
        return;
      }
      // Rethrow actual filesystem errors only. Unsupported paths may fall back
      // to KvikIO.
      if (filesystems::isPathSupportedByRegisteredFileSystems(
              split_->filePath)) {
        throw;
      }
    }
    // ABFS blobs can not fall back to KvikIO. Throw the original error.
    if (isAbfsPath(split_->filePath)) {
      VELOX_USER_FAIL(
          "Failed to generate file handle cache for ABFS blob. Ensure "
          "registerAbfsFileSystem() and registerAzureClientProvider() have "
          "been called and the connector config provides Azure credentials. "
          "Blob path: {}. Error: {}.",
          split_->filePath,
          e.what());
    }

    LOG(WARNING) << fmt::format(
        "Failed to generate file handle cache for file. Falling back to KvikIO. Path: {}",
        split_->filePath);
    makeKvikioDataSource();
    return;
  }

  // Here we keep adding new entries to CacheTTLController when new
  // fileHandles are generated, if CacheTTLController was created. Creator of
  // CacheTTLController needs to make sure a size control strategy was
  // available such as removing aged out entries.
  if (auto* cacheTTLController = cache::CacheTTLController::getInstance()) {
    cacheTTLController->addOpenFileInfo(fileHandleCachePtr->uuid.id());
  }

  auto bufferedInput =
      velox::connector::BufferedInputBuilder::getInstance()->create(
          *fileHandleCachePtr,
          baseReaderOpts_,
          connectorQueryCtx_,
          ioStatistics_,
          ioStats_,
          executor_);
  if (not bufferedInput) {
    // ABFS blobs can not fall back to KvikIO
    if (isAbfsPath(split_->filePath)) {
      VELOX_USER_FAIL(
          "Failed to create buffered input data source for the ABFS blob. Ensure that the registered "
          "BufferedInputBuilder is ABFS-aware. Blob path: {}.",
          split_->filePath);
    }

    LOG(WARNING) << fmt::format(
        "Failed to create buffered input data source for file. Falling back to the KvikIO. Path: {}",
        split_->filePath);
    makeKvikioDataSource();
    return;
  }
  dataSource_ =
      std::make_unique<BufferedInputDataSource>(std::move(bufferedInput));
}

void CudfSplitReader::setupReaderOptions() {
  VELOX_CHECK_NOT_NULL(
      dataSource_,
      "CudfSplitReader does not have a datasource. Call setupCudfDataSource() first");

  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();

  // Reader options
  readerOptions_ =
      cudf::io::parquet_reader_options::builder()
          .use_pandas_metadata(
              cudfHiveConfig_->isUsePandasMetadataSession(sessionProperties))
          .use_arrow_schema(
              cudfHiveConfig_->isUseArrowSchemaSession(sessionProperties))
          .allow_mismatched_pq_schemas(
              cudfHiveConfig_->isAllowMismatchedCudfHiveSchemasSession(
                  sessionProperties))
          .timestamp_type(nativeTimestampType_.value_or(sessionTimestampType_))
          // cuDF currently only folds ASCII letters, unlike the CPU reader's
          // UTF-8 folding, so non-ASCII names (rare case) that differ in case
          // do not match.
          .case_sensitive_names(not caseInsensitiveColumnNames_)
          .build();

  // Set skip_bytes and num_bytes if available
  if (split_->start != 0) {
    readerOptions_.set_skip_bytes(split_->start);
  }
  if (split_->size() != std::numeric_limits<uint64_t>::max()) {
    readerOptions_.set_num_bytes(split_->size());
  }

  if (auto* filter = pushdownFilter(); filter != nullptr) {
    readerOptions_.set_filter(*filter);
  }

  // Skip column selection when reading every file column in file order
  if (not readAllFileColumns_) {
    readerOptions_.set_column_names(readColumnNames_);
  }

  if (prependRowIndex_) {
    readerOptions_.enable_prepend_row_index_column(true);
  }
}

rmm::device_async_resource_ref CudfSplitReader::determineCudfMemoryResource()
    const {
  return get_output_mr();
}

const std::vector<cudf::io::parquet::FileMetaData>&
CudfSplitReader::fileMetaDatas() {
  if (not fileMetaDatas_.empty()) {
    return fileMetaDatas_;
  }

  // Setup the datasource
  setupCudfDataSource();
  if (emptySplit_) {
    return fileMetaDatas_;
  }

  // Check that the datasource is set up
  VELOX_CHECK_NOT_NULL(
      dataSource_,
      "CudfSplitReader does not have a datasource. Call setupCudfDataSource() first");

  // Wrap the existing datasource without transferring ownership.
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  sources.push_back(cudf::io::datasource::create(dataSource_.get()));
  try {
    fileMetaDatas_ = cudf::io::read_parquet_footers(sources);
  } catch (const VeloxRuntimeError& e) {
    // An open that knows the file size sends no request to the storage, so a
    // missing file first shows at this read.
    if (ignoreMissingFiles() and e.errorCode() == error_code::kFileNotFound) {
      markSplitEmpty();
      return fileMetaDatas_;
    }
    throw;
  }
  VELOX_CHECK_GE(
      fileMetaDatas_.size(),
      1,
      "CudfSplitReader failed to read any parquet metadatas");
  return fileMetaDatas_;
}

void CudfSplitReader::createCudfReader() {
  fileMetaDatas();

  // Check if we are reading all columns in order
  const auto& schema = fileMetaDatas_.front().schema;
  readAllFileColumns_ = std::ranges::equal(
      schema.front().children_idx, readColumnNames_, {}, [&](auto childIdx) {
        const auto& name = schema[childIdx].name;
        return caseInsensitiveColumnNames_
            ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
            : name;
      });

  // Setup reader options
  setupReaderOptions();

  // A reader spanning multiple sources also needs the byte range source index
  // map to fetch column chunks from the matching data source.
  VELOX_CHECK_EQ(
      fileMetaDatas_.size(),
      1,
      "cuDF parquet reader supports a single parquet metadata per split");

  checkParquetTimestampStats(
      fileMetaDatas_.front(),
      split_->filePath,
      split_->start,
      split_->size(),
      readColumnNames_,
      caseInsensitiveColumnNames_,
      sessionTimestampType_.id());

  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();
  chunkReadLimit_ =
      cudfHiveConfig_->maxChunkReadLimitSession(sessionProperties);
  passReadLimit_ = cudfHiveConfig_->maxPassReadLimitSession(sessionProperties);
  serializeIoRequests_ =
      cudfHiveConfig_->serializeIoRequestsSession(sessionProperties);

  // Create a hybrid scan reader over all sources of the split
  splitReader_ = std::make_unique<CudfParquetReader>(
      std::move(fileMetaDatas_), readerOptions_);

  setupPageIndexes();

  passState_ = std::make_unique<RowGroupPassState>();
  passState_->passes = selectRowGroupPasses();
}

void CudfSplitReader::setupPageIndexes() {
  const auto pageIndexByteRanges = splitReader_->page_index_byte_ranges();

  // No page index bytes
  if (std::ranges::all_of(pageIndexByteRanges, [](const auto& byteRange) {
        return byteRange.is_empty();
      })) {
    return;
  }

  [[maybe_unused]] auto [pageIndexBuffers, pageIndexData] =
      fetchPageIndexes(dataSource_, pageIndexByteRanges);
  splitReader_->setup_page_indexes(pageIndexData);
}

CudfSplitReader::RowGroupPasses CudfSplitReader::selectRowGroupPasses() {
  auto rowGroupIndices = splitReader_->all_row_groups(readerOptions_);

  // Filter row groups using row group byte ranges
  if (readerOptions_.get_skip_bytes() > 0 or
      readerOptions_.get_num_bytes().has_value()) {
    rowGroupIndices = splitReader_->filter_row_groups_with_byte_range(
        rowGroupIndices, readerOptions_);
  }

  // Filter row groups using column chunk statistics
  if (readerOptions_.get_filter().has_value()) {
    rowGroupIndices = splitReader_->filter_row_groups_with_stats(
        rowGroupIndices, readerOptions_, stream_);
  }

  const auto numRowGroups = std::accumulate(
      rowGroupIndices.begin(),
      rowGroupIndices.end(),
      std::size_t{0},
      [](auto sum, const auto& sourceRowGroups) {
        return sum + sourceRowGroups.size();
      });

  // No row groups to read.
  if (numRowGroups == 0) {
    return {};
  }

  // Construct row group passes using all (or selected) columns for pass memory
  // estimation.
  return splitReader_->construct_row_group_passes(
      cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS,
      rowGroupIndices,
      passReadLimit_,
      readerOptions_);
}

void CudfSplitReader::totalScanTimeCalculator(void* userData) {
  TotalScanTimeCallbackData* data =
      static_cast<TotalScanTimeCallbackData*>(userData);

  // Record end time in callback
  auto endTimeUs = SteadyTime::now<std::chrono::microseconds>();

  // Calculate elapsed time in microseconds and convert to nanoseconds
  auto elapsedUs = endTimeUs - data->startTimeUs;
  auto elapsedNs = elapsedUs * 1000; // Convert microseconds to nanoseconds

  // Update totalScanTime
  data->ioStatistics->incTotalScanTimeNs(elapsedNs);

  delete data;
}

} // namespace facebook::velox::cudf_velox::connector::hive
