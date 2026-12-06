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

#include "velox/connectors/hive/iceberg/IcebergDataSink.h"

#include <boost/algorithm/string/case_conv.hpp>
#include <boost/lexical_cast.hpp>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <folly/json.h>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "velox/common/base/Fs.h"
#include "velox/common/encode/Base64.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/connectors/common/FileSplitReader.h"
#include "velox/connectors/hive/PartitionIdGenerator.h"
#include "velox/connectors/hive/iceberg/IcebergColumnHandle.h"
#include "velox/connectors/hive/iceberg/IcebergFieldId.h"
#include "velox/connectors/hive/iceberg/IcebergGeospatialConverter.h"
#include "velox/connectors/hive/iceberg/IcebergStatsCollector.h"

#ifdef VELOX_ENABLE_PARQUET
#include "velox/connectors/hive/iceberg/IcebergParquetStatsCollector.h"
#include "velox/dwio/parquet/writer/Writer.h"
#endif

#include "velox/connectors/hive/iceberg/TransformExprBuilder.h"
#include "velox/connectors/hive/iceberg/WriterOptionsAdapter.h"
#include "velox/dwio/common/TypeWithId.h"
#include "velox/dwio/dwrf/common/Config.h"
#include "velox/dwio/dwrf/common/Statistics.h"
#include "velox/dwio/dwrf/writer/Writer.h"
#include "velox/exec/OperatorUtils.h"
#include "velox/type/Type.h"

using facebook::velox::common::testutil::TestValue;

namespace facebook::velox::connector::hive::iceberg {

namespace {

template <TypeKind Kind>
folly::dynamic extractPartitionValue(
    const VectorPtr& child,
    vector_size_t row) {
  using T = typename TypeTraits<Kind>::NativeType;
  return child->asChecked<SimpleVector<T>>()->valueAt(row);
}

template <>
folly::dynamic extractPartitionValue<TypeKind::VARCHAR>(
    const VectorPtr& child,
    vector_size_t row) {
  return child->asChecked<SimpleVector<StringView>>()->valueAt(row).str();
}

template <>
folly::dynamic extractPartitionValue<TypeKind::VARBINARY>(
    const VectorPtr& child,
    vector_size_t row) {
  return encoding::Base64::encode(
      child->asChecked<SimpleVector<StringView>>()->valueAt(row));
}

template <>
folly::dynamic extractPartitionValue<TypeKind::TIMESTAMP>(
    const VectorPtr& child,
    vector_size_t row) {
  VELOX_DCHECK(child->type()->equivalent(*TIMESTAMP()));
  return child->asChecked<SimpleVector<Timestamp>>()->valueAt(row).toMicros();
}

std::string makeUuid() {
  return boost::lexical_cast<std::string>(boost::uuids::random_generator()());
}

} // namespace

std::pair<std::string, std::string> IcebergFileNameGenerator::gen(
    std::optional<uint32_t> bucketId,
    const HiveInsertTableHandlePtr& insertTableHandle,
    const ConnectorQueryCtx& connectorQueryCtx,
    uint32_t /* maxNumBuckets */,
    bool commitRequired) const {
  auto targetFileName = insertTableHandle->locationHandle()->targetFileName();
  if (targetFileName.empty()) {
    targetFileName = fmt::format("{}", makeUuid());
  }
  auto fileFormat =
      dwio::common::FileFormatName::toName(insertTableHandle->storageFormat());
  auto fileName = fmt::format("{}.{}", targetFileName, fileFormat);
  return {fileName, fileName};
}

folly::dynamic IcebergFileNameGenerator::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = "IcebergFileNameGenerator";
  return obj;
}

std::string IcebergFileNameGenerator::toString() const {
  return "IcebergFileNameGenerator";
}

std::shared_ptr<IcebergFileNameGenerator> IcebergFileNameGenerator::deserialize(
    const folly::dynamic& /* obj */,
    void* /* context */) {
  return std::make_shared<IcebergFileNameGenerator>();
}

void IcebergFileNameGenerator::registerSerDe() {
  auto& registry = DeserializationWithContextRegistryForSharedPtr();
  registry.Register(
      "IcebergFileNameGenerator", IcebergFileNameGenerator::deserialize);
}

IcebergInsertTableHandle::IcebergInsertTableHandle(
    std::vector<IcebergColumnHandlePtr> inputColumns,
    LocationHandlePtr locationHandle,
    dwio::common::FileFormat tableStorageFormat,
    IcebergPartitionSpecPtr partitionSpec,
    std::optional<common::CompressionKind> compressionKind,
    const std::unordered_map<std::string, std::string>& serdeParameters,
    WriteKind writeKind,
    std::unordered_map<std::string, ExistingDeletionVector>
        existingDeletionVectors,
    FileNameGeneratorPtr fileNameGenerator,
    std::vector<std::string> insertedColumns,
    bool includePartitionPaths)
    : HiveInsertTableHandle(
          std::vector<HiveColumnHandlePtr>(
              inputColumns.begin(),
              inputColumns.end()),
          std::move(locationHandle),
          HiveConfig::InsertExistingPartitionsBehavior::kError,
          tableStorageFormat,
          nullptr,
          compressionKind,
          serdeParameters,
          /*writeEmptyFile=*/false,
          std::move(fileNameGenerator)),
      partitionSpec_(partitionSpec),
      writeKind_(writeKind),
      existingDeletionVectors_(std::move(existingDeletionVectors)),
      insertedColumns_(std::move(insertedColumns)),
      includePartitionPaths_(includePartitionPaths) {
  // Data-file writes and merge writes both require the input row type to
  // have inputColumns populated (the data file sub-sink consumes them and
  // the merge sink projects them into a narrow data batch). The
  // deletion-vector path passes a synthetic (file_path, pos) row that is
  // intentionally narrower, so skip the inputColumns check for that path.
  if (writeKind_ == WriteKind::kData || writeKind_ == WriteKind::kMerge) {
    VELOX_USER_CHECK(
        !inputColumns_.empty(),
        "Input columns cannot be empty for Iceberg tables.");
  }
  VELOX_USER_CHECK_NOT_NULL(
      locationHandle_, "Location handle is required for Iceberg tables.");
  VELOX_USER_CHECK(
      isSupportedFileFormat(tableStorageFormat),
      "Unsupported file format for writing Iceberg tables: {}",
      dwio::common::FileFormatName::toName(tableStorageFormat));
}

namespace {

// Creates partition channels by mapping partition spec fields to input column
// indices. For each field in the partition spec, finds the corresponding
// partition key column in the input columns and records its index.
//
// @param inputColumns The input columns from the insert table handle.
// @param partitionSpec The Iceberg partition specification, or nullptr if
// unpartitioned.
// @return A vector of column indices representing the partition channels. Each
// index corresponds to a partition field in the spec and points to the
// matching partition key column in the input. Returns an empty vector if
// partitionSpec is nullptr.
std::vector<column_index_t> createPartitionChannels(
    const std::vector<HiveColumnHandlePtr>& inputColumns,
    const IcebergPartitionSpecPtr& partitionSpec) {
  std::vector<column_index_t> channels;
  if (!partitionSpec) {
    return channels;
  }

  // Build a map from partition key column names to their indices in the input.
  std::unordered_map<std::string, column_index_t> partitionKeyMap;
  for (auto i = 0; i < inputColumns.size(); ++i) {
    if (inputColumns[i]->isPartitionKey()) {
      partitionKeyMap[inputColumns[i]->name()] = i;
    }
  }

  // For each field in the partition spec, find its corresponding input column
  // index.
  channels.reserve(partitionSpec->fields.size());
  for (const auto& field : partitionSpec->fields) {
    if (auto it = partitionKeyMap.find(field.name);
        it != partitionKeyMap.end()) {
      channels.push_back(it->second);
    }
  }

  return channels;
}

std::vector<column_index_t> createDataChannels(
    const IcebergInsertTableHandlePtr& insertTableHandle) {
  std::vector<column_index_t> dataChannels(
      insertTableHandle->inputColumns().size());
  std::iota(dataChannels.begin(), dataChannels.end(), 0);
  return dataChannels;
}

// Creates a RowType schema for transformed partition values based on the
// partition specification. This RowType is used to wrap the transformed
// partition columns before passing them to the partition ID generator.
//
// For each partition field in the spec:
// - The column type is the result type of the partition transform (e.g.,
//   INTEGER for year transform, DATE for day transform).
// - The column name is the source column name for identity transforms, or
//   "columnName_transformName" for non-identity transforms (e.g., "birth_year"
//   for a year transform on a birth column).
//
// @param partitionSpec The Iceberg partition specification, or nullptr if
// unpartitioned.
// @return A RowType containing one column per partition field with appropriate
// names and types. Returns nullptr if partitionSpec is nullptr.
RowTypePtr createPartitionRowType(
    const IcebergPartitionSpecPtr& partitionSpec) {
  if (!partitionSpec) {
    return nullptr;
  }

  std::vector<TypePtr> partitionKeyTypes;
  std::vector<std::string> partitionKeyNames;

  // Build column names and types for each partition field.
  // Identity transforms use the source column name directly.
  // Non-identity transforms use "columnName_transformName" format.
  for (const auto& field : partitionSpec->fields) {
    partitionKeyTypes.emplace_back(field.resultType());
    std::string key = field.transformType == TransformType::kIdentity
        ? field.name
        : fmt::format(
              "{}_{}",
              field.name,
              TransformTypeName::toName(field.transformType));
    partitionKeyNames.emplace_back(std::move(key));
  }

  return ROW(std::move(partitionKeyNames), std::move(partitionKeyTypes));
}

// Builds the CommitTaskData JSON object Presto consumes for one written file.
// Iceberg "content" is derived from the sink's WriteKind: INSERT (kData) emits
// "DATA"; the V3 deletion-vector path (kDeletionVector) emits
// "POSITION_DELETES" because Iceberg classifies deletion vectors as a
// Puffin-encoded form of position deletes for catalog accounting.
folly::dynamic buildIcebergCommitData(
    std::string path,
    uint64_t fileSizeInBytes,
    folly::dynamic metrics,
    int32_t partitionSpecId,
    std::string fileFormat,
    bool isDeletionVector) {
  folly::dynamic commitData = folly::dynamic::object;
  commitData["path"] = std::move(path);
  commitData["fileSizeInBytes"] = fileSizeInBytes;
  commitData["metrics"] = std::move(metrics);
  commitData["partitionSpecJson"] = partitionSpecId;
  // Sort order evolution is not supported. Default id 0 (unsorted order).
  commitData["sortOrderId"] = 0;
  commitData["fileFormat"] = std::move(fileFormat);
  commitData["content"] = isDeletionVector ? "POSITION_DELETES" : "DATA";
  return commitData;
}

} // namespace

IcebergDataSink::IcebergDataSink(
    RowTypePtr inputType,
    IcebergInsertTableHandlePtr insertTableHandle,
    const ConnectorQueryCtx* connectorQueryCtx,
    CommitStrategy commitStrategy,
    const std::shared_ptr<const HiveConfig>& hiveConfig,
    const IcebergConfigPtr& icebergConfig)
    : IcebergDataSink(
          std::move(inputType),
          insertTableHandle,
          connectorQueryCtx,
          commitStrategy,
          hiveConfig,
          createPartitionChannels(
              insertTableHandle->inputColumns(),
              insertTableHandle->partitionSpec()),
          createDataChannels(insertTableHandle),
          createPartitionRowType(insertTableHandle->partitionSpec()),
          icebergConfig) {}

IcebergDataSink::IcebergDataSink(
    RowTypePtr inputType,
    IcebergInsertTableHandlePtr insertTableHandle,
    const ConnectorQueryCtx* connectorQueryCtx,
    CommitStrategy commitStrategy,
    const std::shared_ptr<const HiveConfig>& hiveConfig,
    const std::vector<column_index_t>& partitionChannels,
    const std::vector<column_index_t>& dataChannels,
    RowTypePtr partitionRowType,
    const IcebergConfigPtr& icebergConfig)
    : HiveDataSink(
          inputType,
          insertTableHandle,
          connectorQueryCtx,
          commitStrategy,
          hiveConfig,
          0,
          nullptr,
          partitionChannels,
          dataChannels,
          !partitionChannels.empty()
              ? std::make_unique<PartitionIdGenerator>(
                    partitionRowType,
                    [&partitionChannels]() {
                      std::vector<column_index_t> transformedChannels(
                          partitionChannels.size());
                      std::iota(
                          transformedChannels.begin(),
                          transformedChannels.end(),
                          0);
                      return transformedChannels;
                    }(),
                    hiveConfig->maxPartitionsPerWriters(
                        connectorQueryCtx->sessionProperties()),
                    connectorQueryCtx->memoryPool())
              : nullptr),
      partitionSpec_(insertTableHandle->partitionSpec()),
      transformEvaluator_(
          !partitionChannels.empty() ? std::make_unique<TransformEvaluator>(
                                           TransformExprBuilder::toExpressions(
                                               partitionSpec_,
                                               partitionChannels_,
                                               inputType_,
                                               icebergConfig->functionPrefix()),
                                           connectorQueryCtx_)
                                     : nullptr),
      icebergPartitionName_(
          partitionSpec_ != nullptr
              ? std::make_unique<IcebergPartitionName>(partitionSpec_)
              : nullptr),
      partitionRowType_(std::move(partitionRowType)),
      icebergInsertTableHandle_(insertTableHandle) {
  // Reading an Iceberg geometry or geography column re-encodes the file's ISO
  // WKB into Velox's internal geometry encoding (see
  // IcebergGeospatialConverter). The write side does not perform the inverse
  // conversion yet, and both GEOMETRY and SPHERICALGEOGRAPHY are
  // VARBINARY-backed, so such a vector written here would land on disk as
  // Velox's internal bytes rather than the ISO WKB the Iceberg spec requires.
  // That file would be unreadable by this reader and by every other Iceberg
  // engine. Reject the write instead of silently producing a non-conforming
  // file; this mirrors the read-side guards that reject non-Parquet formats and
  // non-XY geometries.
  VELOX_USER_CHECK(
      !containsGeospatial(inputType_),
      "Writing an Iceberg geometry or geography column is not supported: the "
      "Iceberg writer does not convert Velox's internal geometry encoding to "
      "ISO WKB. Geospatial support in the Iceberg connector is currently "
      "read-only.");
  VELOX_USER_CHECK(
      !insertTableHandle->inputSortedOnPartitionAndBucketKeys(),
      "Eagerly closing files is not supported for Iceberg writes");

  commitPartitionValue_.resize(maxOpenWriters_);

  // Pre-compute write-default constant vectors for columns omitted from the
  // INSERT statement. Also build the column handle list for the stats
  // collector.
  // Statement column names arrive lowercased by the engine
  // (ConnectorMetadata::normalizeIdentifier), while handle names carry the
  // Iceberg schema's spelling verbatim, so both sides are folded to match on
  // a mixed-case schema.
  std::unordered_set<std::string> insertedColumnSet;
  for (const auto& name : insertTableHandle->insertedColumns()) {
    insertedColumnSet.insert(boost::algorithm::to_lower_copy(name));
  }

  std::vector<IcebergColumnHandlePtr> columnHandles;
  const auto& inputColumns = insertTableHandle->inputColumns();
  columnHandles.reserve(inputColumns.size());
  for (size_t i = 0; i < inputColumns.size(); ++i) {
    auto columnHandle =
        checkedPointerCast<const IcebergColumnHandle>(inputColumns[i]);
    columnHandles.emplace_back(columnHandle);

    // A column needs a write-default only when:
    // 1. It has a write-default value set.
    // 2. It was omitted from the INSERT (absent from insertedColumnSet).
    const auto& writeDefaultValue = columnHandle->writeDefaultValue();
    const bool isOmittedColumn = !insertedColumnSet.empty() &&
        !insertedColumnSet.contains(
            boost::algorithm::to_lower_copy(columnHandle->name()));
    if (writeDefaultValue.has_value() && isOmittedColumn) {
      writeDefaultColumns_.push_back(
          {static_cast<column_index_t>(i),
           connector::newConstantFromString(
               inputType_->childAt(i),
               writeDefaultValue.value(),
               connectorQueryCtx_->memoryPool(),
               /*isLocalTimestamp=*/false,
               /*isDaysSinceEpoch=*/false)});
    }
  }

  // Statistics extraction and field-id wiring are format-specific; the factory
  // returns the matching collector, or nullptr for formats without support.
  statsCollector_ = IcebergStatsCollector::create(
      insertTableHandle->storageFormat(), columnHandles, inputType_);
}

namespace {

// Returns the index of the first non-null row, or -1 when every row is null.
// Runs on every write batch, so it uses the cheapest test the encoding
// allows: a constant carries one value for the whole batch, and a flat
// vector's null bits count a word at a time. Only the failure path pays a
// per-row scan, to name the offending row in the error message.
vector_size_t findFirstNonNullRow(
    const BaseVector& vector,
    vector_size_t size) {
  switch (vector.encoding()) {
    case VectorEncoding::Simple::CONSTANT:
      return vector.isNullAt(0) ? -1 : 0;
    case VectorEncoding::Simple::FLAT: {
      const auto* rawNulls = vector.rawNulls();
      if (rawNulls == nullptr) {
        return size == 0 ? -1 : 0;
      }
      if (bits::countNulls(rawNulls, 0, size) == static_cast<uint64_t>(size)) {
        return -1;
      }
      break;
    }
    default:
      // Dictionary and other wrappings resolve nulls through their indices,
      // and a wrapper-level null count says nothing about the base, so the
      // per-row test below is the only correct option.
      break;
  }

  for (vector_size_t row = 0; row < size; ++row) {
    if (!vector.isNullAt(row)) {
      return row;
    }
  }
  return -1;
}

} // namespace

void IcebergDataSink::appendData(RowVectorPtr input) {
  if (!writeDefaultColumns_.empty()) {
    std::vector<VectorPtr> children(input->children());
    for (const auto& writeDefault : writeDefaultColumns_) {
      // Omission is a statement-level decision fixed at plan time: every row
      // in every batch of an omitted column is null. A non-null value means
      // the planner misclassified the column, and substituting the default
      // would silently discard user data, so check in optimized builds too.
      const auto firstNonNullRow =
          findFirstNonNullRow(*children[writeDefault.index], input->size());
      VELOX_CHECK_EQ(
          firstNonNullRow,
          -1,
          "Non-null value found at row {} in write-default column '{}' "
          "(channel {}). Omitted INSERT columns must be entirely null.",
          firstNonNullRow,
          inputType_->nameOf(writeDefault.index),
          writeDefault.index);
      children[writeDefault.index] = BaseVector::wrapInConstant(
          input->size(), 0, writeDefault.constantVector);
    }
    input = std::make_shared<RowVector>(
        input->pool(),
        input->type(),
        input->nulls(),
        input->size(),
        std::move(children));
  }
  HiveDataSink::appendData(input);
}

std::vector<std::string> IcebergDataSink::commitMessage() const {
  std::vector<std::string> commitTasks;
  commitTasks.reserve(writerInfo_.size());

  for (auto i = 0; i < writerInfo_.size(); ++i) {
    const auto& writerInfo = writerInfo_.at(i);
    VELOX_CHECK_NOT_NULL(writerInfo);

    // Following metadata (json format) is consumed by Presto CommitTaskData.
    // It contains the minimal subset of metadata.
    VELOX_CHECK_EQ(writerInfo->writtenFiles.size(), dataFileStats_[i].size());
    for (auto fileIdx = 0; fileIdx < writerInfo->writtenFiles.size();
         ++fileIdx) {
      const auto& fileInfo = writerInfo->writtenFiles[fileIdx];
      folly::dynamic commitData = buildIcebergCommitData(
          (fs::path(writerInfo->writerParameters.targetDirectory()) /
           fileInfo.targetFileName)
              .string(),
          fileInfo.fileSize,
          dataFileStats_[i][fileIdx]->toJson(),
          icebergInsertTableHandle_->partitionSpec()
              ? icebergInsertTableHandle_->partitionSpec()->specId
              : 0,
          toManifestFormatString(icebergInsertTableHandle_->storageFormat()),
          icebergInsertTableHandle_->writeKind() ==
              IcebergInsertTableHandle::WriteKind::kDeletionVector);
      const auto& splitOffsets = dataFileStats_[i][fileIdx]->splitOffsets;
      if (!splitOffsets.empty()) {
        commitData["splitOffsets"] =
            folly::dynamic::array(splitOffsets.begin(), splitOffsets.end());
      }
      if (!commitPartitionValue_.empty() &&
          !commitPartitionValue_[i].isNull()) {
        commitData["partitionDataJson"] = folly::toJson(
            folly::dynamic::object(
                "partitionValues", commitPartitionValue_[i]));
      }
      auto commitDataJson = folly::toJson(commitData);
      commitTasks.push_back(commitDataJson);
    }
  }
  return commitTasks;
}

void IcebergDataSink::computePartitionAndBucketIds(const RowVectorPtr& input) {
  VELOX_CHECK(isPartitioned());
  VELOX_CHECK_NOT_NULL(transformEvaluator_);
  VELOX_CHECK_NOT_NULL(partitionIdGenerator_);
  // Step 1: Apply transforms to input partition columns.
  auto transformedColumns = transformEvaluator_->evaluate(input);

  // Step 2: Create RowVector based on transformed columns.
  const auto& transformedRowVector = std::make_shared<RowVector>(
      connectorQueryCtx_->memoryPool(),
      partitionRowType_,
      nullptr,
      input->size(),
      std::move(transformedColumns));
  partitionIdGenerator_->run(transformedRowVector, partitionIds_);
}

std::string IcebergDataSink::getPartitionName(uint32_t partitionId) const {
  VELOX_CHECK_NOT_NULL(icebergPartitionName_);

  return icebergPartitionName_->partitionName(
      partitionId,
      partitionIdGenerator_->partitionValues(),
      partitionKeyAsLowerCase_);
}

WriterParameters IcebergDataSink::getWriterParameters(
    const std::optional<std::string>& partition,
    std::optional<uint32_t> bucketId) const {
  auto parameters = HiveDataSink::getWriterParameters(partition, bucketId);
  if (icebergInsertTableHandle_->includePartitionPaths()) {
    return parameters;
  }
  const auto& locationHandle = icebergInsertTableHandle_->locationHandle();
  return WriterParameters{
      parameters.updateMode(),
      parameters.partitionName(),
      parameters.targetFileName(),
      locationHandle->targetPath(),
      parameters.writeFileName(),
      locationHandle->writePath()};
}

uint32_t IcebergDataSink::ensureWriter(const WriterId& id) {
  auto writerId = HiveDataSink::ensureWriter(id);
  if (isPartitioned() && commitPartitionValue_[writerId].isNull()) {
    commitPartitionValue_[writerId] = makeCommitPartitionValue(writerId);
  }
  return writerId;
}

std::shared_ptr<dwio::common::WriterOptions>
IcebergDataSink::createWriterOptions(size_t writerIndex) const {
  auto options = HiveDataSink::createWriterOptions(writerIndex);

  // Build a synthetic top-level IcebergFieldId tree from inputColumns_ to
  // carry per-column Iceberg field IDs across the adapter boundary. This
  // matches IcebergParquetStatsCollector's parquetFieldIds() shape: a
  // root container whose `children` are one entry per input column. The
  // tree is consumed by the format-specific adapter (NIMBLE today;
  // others can opt in by overriding applyPostConfigs in their adapter).
  IcebergFieldId icebergFieldIds{};
  icebergFieldIds.children.reserve(
      icebergInsertTableHandle_->inputColumns().size());
  // Parallel Iceberg V3 type-attribute tree, one child per input column,
  // drawn from each IcebergColumnHandle::icebergMetadata(). Walked in
  // lockstep with icebergFieldIds by the NIMBLE adapter.
  IcebergFieldMetadata icebergMetadata;
  icebergMetadata.children.reserve(
      icebergInsertTableHandle_->inputColumns().size());
  for (const auto& column : icebergInsertTableHandle_->inputColumns()) {
    const auto& icebergColumn =
        checkedPointerCast<const IcebergColumnHandle>(column);
    const auto& srcField = icebergColumn->field();
    // Convert dwio ParquetFieldId to connector-local IcebergFieldId at
    // boundary.
    std::function<IcebergFieldId(const dwio::common::ParquetFieldId&)> convert =
        [&](const dwio::common::ParquetFieldId& src) -> IcebergFieldId {
      IcebergFieldId dst{};
      dst.fieldId = src.fieldId;
      dst.children.reserve(src.children.size());
      for (const auto& child : src.children) {
        dst.children.emplace_back(convert(child));
      }
      return dst;
    };
    icebergFieldIds.children.emplace_back(convert(srcField));
    icebergMetadata.children.emplace_back(icebergColumn->icebergMetadata());
  }

  // Dispatch format-specific Iceberg overrides through the adapter so each
  // supported format (Parquet, DWRF, Nimble) gets its pre/post-processConfigs
  // hooks applied uniformly.
  const auto adapter = createWriterOptionsAdapter(
      icebergInsertTableHandle_->storageFormat(),
      std::move(icebergFieldIds),
      std::move(icebergMetadata));
  if (adapter != nullptr) {
    adapter->applyPreConfigs(*options);
  }

  // Wire Iceberg field ids into the writer options. The collector applies the
  // wiring only when 'options' matches its format and is a no-op otherwise.
  if (statsCollector_ != nullptr) {
    statsCollector_->configureWriterOptions(*options);
  }

  if (adapter != nullptr) {
    adapter->applyPostConfigs(*options);
  }

  return options;
}

folly::dynamic IcebergDataSink::makeCommitPartitionValue(
    uint32_t writerIndex) const {
  folly::dynamic partitionValues = folly::dynamic::array();
  const auto& transformedValues = partitionIdGenerator_->partitionValues();
  for (auto i = 0; i < partitionChannels_.size(); ++i) {
    const auto& child = transformedValues->childAt(i);
    if (child->isNullAt(writerIndex)) {
      partitionValues.push_back(nullptr);
    } else {
      partitionValues.push_back(VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
          extractPartitionValue, child->typeKind(), child, writerIndex));
    }
  }
  return partitionValues;
}

void IcebergDataSink::closeWriterAndCollectStats(size_t index) {
  auto metadata = writers_[index]->close();
  const bool fileAdded = getCurrentFileBytes(index) > 0;

  // Finalize file info (capture file size, add to writtenFiles).
  finalizeWriterFile(index);

  if (!fileAdded) {
    return;
  }
  // Collect format-specific per-file statistics: DWRF/ORC read the live
  // writer's footer, Parquet consumes the close() metadata. A null result
  // falls through to the row-count-only estimate below.
  if (statsCollector_ != nullptr) {
    if (auto stats = statsCollector_->collect(*writers_[index], metadata)) {
      dataFileStats_[index].emplace_back(std::move(stats));
      return;
    }
  }

  // Fallback path for any format without a usable stats collector or footer
  // (e.g. ORC written by a non-dwrf writer): we don't have file-level metadata
  // that exposes row count, so derive it from writerInfo_->numWrittenRows. That
  // counter accumulates across all files written by this writer (rotated files
  // included), so compute per-file recordCount as the delta since the previous
  // closeWriterAndCollectStats call for this writer index.
  //
  // Without this, the manifest writes recordCount=0 for every DWRF/ORC file,
  // which makes the DELETE/UPDATE/MERGE planner believe each file is empty
  // and skip it entirely (no rewrite, no DV puffin, no visible delete).
  if (reportedRowsPerWriter_.size() <= index) {
    reportedRowsPerWriter_.resize(index + 1, 0);
  }
  const int64_t totalRows = writerInfo_[index]->numWrittenRows;
  const int64_t thisFileRows = totalRows - reportedRowsPerWriter_[index];
  reportedRowsPerWriter_[index] = totalRows;

  auto stats = std::make_shared<IcebergDataFileStatistics>();
  stats->numRecords = thisFileRows;
  // Column-level stats (min/max/null counts) are empty on this fallback path.
  // That only degrades predicate pruning (a perf optimization), not
  // correctness.
  dataFileStats_[index].emplace_back(std::move(stats));
}

void IcebergDataSink::rotateWriter(size_t index) {
  VELOX_CHECK_LT(index, writers_.size());
  VELOX_CHECK_NOT_NULL(writers_[index]);

  // Ensure dataFileStats_ has an entry for this writer index.
  if (dataFileStats_.size() <= index) {
    dataFileStats_.resize(index + 1);
  }

  // Close the writer to flush the footer and obtain file metadata, then
  // aggregate Iceberg stats from the metadata. The base rotateWriter() would
  // also call writers_[index]->close() but discards the returned metadata.
  // We close the writer ourselves to capture the metadata, then reset the
  // writer to prevent double close.
  {
    const memory::NonReclaimableSectionGuard nonReclaimableGuard(
        writerInfo_[index]->nonReclaimableSectionHolder.get());
    closeWriterAndCollectStats(index);
  }

  // Release old writer. The new writer will be created lazily on the next
  // write call.
  writers_[index].reset();

  ++writerInfo_[index]->fileSequenceNumber;
}

void IcebergDataSink::closeInternal() {
  VELOX_CHECK_NE(state_, State::kRunning);
  VELOX_CHECK_NE(state_, State::kFinishing);

  TestValue::adjust(
      "facebook::velox::connector::hive::FileDataSink::closeInternal", this);

  if (state_ == State::kClosed) {
    // Ensure dataFileStats_ has entries for all writers.
    dataFileStats_.resize(writers_.size());

    for (auto i = 0; i < writers_.size(); ++i) {
      if (writers_[i] == nullptr) {
        // Writer was rotated and is null. Stats for rotated files were already
        // collected in rotateWriter(). No final file to close.
        continue;
      }
      const memory::NonReclaimableSectionGuard nonReclaimableGuard(
          writerInfo_[i]->nonReclaimableSectionHolder.get());
      closeWriterAndCollectStats(i);
    }
  } else {
    for (auto i = 0; i < writers_.size(); ++i) {
      if (writers_[i] == nullptr) {
        continue;
      }
      memory::NonReclaimableSectionGuard nonReclaimableGuard(
          writerInfo_[i]->nonReclaimableSectionHolder.get());
      writers_[i]->abort();
    }
  }
}

} // namespace facebook::velox::connector::hive::iceberg
