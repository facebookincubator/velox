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

#include "velox/dwio/nimble/selective/StripeRowSelector.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <optional>
#include <utility>

#include "velox/common/Casts.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/selective/ColumnReader.h"
#include "velox/dwio/nimble/selective/LoadedStripeStreams.h"
#include "velox/dwio/nimble/selective/NimbleData.h"

namespace facebook::nimble {

using namespace facebook::velox;

namespace {

// Rows per selective read. Bounds the readers' row and value buffers when a
// stripe selects many rows.
constexpr vector_size_t kMaxRowsPerRead{10'000};

// Returns the field name of a path element that validateFilters() accepted as
// a struct field.
const std::string& fieldName(const common::Subfield::PathElement& element) {
  return element.asChecked<common::Subfield::NestedField>()->name();
}

// Returns the key that a path element names in a flat map, in the string form
// of the flat map's key names. validateFilters() accepted 'element' as a key.
std::string flatMapKeyName(const common::Subfield::PathElement& element) {
  if (element.kind() == common::SubfieldKind::kStringSubscript) {
    return element.asChecked<common::Subfield::StringSubscript>()->index();
  }
  return std::to_string(
      element.asChecked<common::Subfield::LongSubscript>()->index());
}

// Returns the range of keys that a flat map with integer keys of 'kind' holds,
// or nullopt when its keys are not integers.
std::optional<std::pair<int64_t, int64_t>> integerKeyRange(ScalarKind kind) {
  switch (kind) {
    case ScalarKind::Int8:
      return std::pair<int64_t, int64_t>{
          std::numeric_limits<int8_t>::min(),
          std::numeric_limits<int8_t>::max()};
    case ScalarKind::Int16:
      return std::pair<int64_t, int64_t>{
          std::numeric_limits<int16_t>::min(),
          std::numeric_limits<int16_t>::max()};
    case ScalarKind::Int32:
      return std::pair<int64_t, int64_t>{
          std::numeric_limits<int32_t>::min(),
          std::numeric_limits<int32_t>::max()};
    case ScalarKind::Int64:
      return std::pair<int64_t, int64_t>{
          std::numeric_limits<int64_t>::min(),
          std::numeric_limits<int64_t>::max()};
    default:
      return std::nullopt;
  }
}

// Checks that 'element', a step into flat map 'flatMap', names a key that the
// key type holds: a string subscript for string keys, and an integer subscript
// in range for integer keys.
void validateFlatMapKey(
    const FlatMapType& flatMap,
    const common::Subfield::PathElement& element,
    const common::Subfield& subfield) {
  NIMBLE_USER_CHECK(
      element.kind() != common::SubfieldKind::kNestedField,
      "Filter steps into a field that is not a struct: {}",
      subfield.toString());
  NIMBLE_USER_CHECK(
      element.kind() == common::SubfieldKind::kStringSubscript ||
          element.kind() == common::SubfieldKind::kLongSubscript,
      "Filters on map keys, map values or array elements remove entries "
      "instead of rows and are not supported: {}",
      subfield.toString());
  const auto keyRange = integerKeyRange(flatMap.keyScalarKind());
  if (!keyRange.has_value()) {
    NIMBLE_USER_CHECK(
        element.kind() == common::SubfieldKind::kStringSubscript,
        "Filter on a flat map with string keys needs a string subscript: {}",
        subfield.toString());
    return;
  }
  NIMBLE_USER_CHECK(
      element.kind() == common::SubfieldKind::kLongSubscript,
      "Filter on a flat map with integer keys needs an integer subscript: {}",
      subfield.toString());
  const auto key =
      element.asChecked<common::Subfield::LongSubscript>()->index();
  NIMBLE_USER_CHECK(
      key >= keyRange->first && key <= keyRange->second,
      "Filter names a flat map key out of range of the key type: {}",
      subfield.toString());
}

// Returns true if a filter of 'filters' targets a key of a flat map column
// that 'outputType' returns.
bool filtersReturnedFlatMapKeys(
    const common::SubfieldFilters& filters,
    const velox::RowType& outputType) {
  return std::any_of(filters.begin(), filters.end(), [&](const auto& entry) {
    const auto& path = entry.first.path();
    return path.size() > 1 &&
        path[1]->kind() != common::SubfieldKind::kNestedField &&
        outputType.containsChild(entry.first.baseName());
  });
}

// Adds the child specs that reading a filtered struct, array or map field
// needs. The readers of these fields require child specs even when the filter
// only tests for null. A struct field that no filter reads gets a null
// constant, which is never read; an array gets its elements and a map its keys
// and values. A flat map read as a struct takes its filtered keys as fields.
void addRequiredChildren(
    const velox::Type& type,
    common::ScanSpec& spec,
    memory::MemoryPool* pool) {
  switch (type.kind()) {
    case TypeKind::ROW: {
      const auto& rowType = type.asRow();
      for (uint32_t i = 0; i < rowType.size(); ++i) {
        if (spec.childByName(rowType.nameOf(i)) == nullptr) {
          spec.getOrCreateChild(rowType.nameOf(i))
              ->setConstantValue(
                  BaseVector::createNullConstant(
                      rowType.childAt(i), /*size=*/1, pool));
        }
      }
      break;
    }
    case TypeKind::ARRAY:
      if (spec.childByName(common::ScanSpec::kArrayElementsFieldName) ==
          nullptr) {
        spec.addArrayElementFieldRecursively(*type.childAt(0));
      }
      break;
    case TypeKind::MAP:
      if (spec.isFlatMapAsStruct()) {
        break;
      }
      if (spec.childByName(common::ScanSpec::kMapKeysFieldName) == nullptr) {
        spec.addMapKeyFieldRecursively(*type.childAt(0));
      }
      if (spec.childByName(common::ScanSpec::kMapValuesFieldName) == nullptr) {
        spec.addMapValueFieldRecursively(*type.childAt(1));
      }
      break;
    default:
      break;
  }
}

// Builds a scan spec over 'type' that applies 'filters' and, when 'outputType'
// is not null, returns the columns of 'outputType' at their positions in it.
// Other fields are read only to evaluate the filters. A filter on a flat map
// key reads the flat map as a struct whose fields are the filtered keys, so
// 'outputType' must not return such a flat map. Creates every filter path
// before adding required children, so a null constant never stands in for a
// filtered field.
std::shared_ptr<common::ScanSpec> makeScanSpec(
    const velox::RowType& type,
    const common::SubfieldFilters& filters,
    const velox::RowType* outputType,
    memory::MemoryPool* pool) {
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  if (outputType != nullptr) {
    for (column_index_t i = 0; i < outputType->size(); ++i) {
      scanSpec->addFieldRecursively(
          outputType->nameOf(i), *outputType->childAt(i), i);
    }
  }
  std::vector<std::pair<common::ScanSpec*, const velox::Type*>> targets;
  targets.reserve(filters.size());
  for (const auto& [subfield, filter] : filters) {
    auto* spec = scanSpec.get();
    const velox::Type* fieldType = &type;
    for (const auto& element : subfield.path()) {
      if (fieldType->isMap()) {
        // validateFilters() accepts a step into a map only as a flat map key.
        spec->setFlatMapAsStruct(true);
        spec = spec->getOrCreateChild(flatMapKeyName(*element));
        fieldType = fieldType->asMap().valueType().get();
        continue;
      }
      const auto& name = fieldName(*element);
      fieldType = fieldType->asRow().findChild(name).get();
      spec = spec->getOrCreateChild(name);
    }
    spec->setFilter(filter);
    targets.emplace_back(spec, fieldType);
  }
  for (const auto& [spec, fieldType] : targets) {
    addRequiredChildren(*fieldType, *spec, pool);
  }
  return scanSpec;
}

// Returns a filter that passes the keys of 'flatMap' and nothing else. Key
// names that an integer key cannot hold, such as an absent requested key,
// match no key and are left out.
std::unique_ptr<common::Filter> makeKeysFilter(const FlatMapType& flatMap) {
  if (!integerKeyRange(flatMap.keyScalarKind()).has_value()) {
    std::vector<std::string> keys;
    keys.reserve(flatMap.childrenCount());
    for (size_t i = 0; i < flatMap.childrenCount(); ++i) {
      keys.push_back(flatMap.nameAt(i));
    }
    if (keys.empty()) {
      return std::make_unique<common::AlwaysFalse>();
    }
    return std::make_unique<common::BytesValues>(keys, /*nullAllowed=*/false);
  }
  std::vector<int64_t> keys;
  keys.reserve(flatMap.childrenCount());
  for (size_t i = 0; i < flatMap.childrenCount(); ++i) {
    const auto& name = flatMap.nameAt(i);
    int64_t key{0};
    const auto [end, error] =
        std::from_chars(name.data(), name.data() + name.size(), key);
    if (error == std::errc{} && end == name.data() + name.size()) {
      keys.push_back(key);
    }
  }
  if (keys.empty()) {
    return std::make_unique<common::AlwaysFalse>();
  }
  return common::createBigintValues(keys, /*nullAllowed=*/false);
}

// Builds a scan spec over 'schema', the projected schema of the selector, that
// returns the columns of 'outputType' at their positions in it, without
// filters. 'outputSchema' is the projected schema of the returned columns. A
// returned flat map that 'schema' projects with more keys than 'outputSchema',
// the filtered ones, gets a filter on its keys that passes the returned keys
// only.
std::shared_ptr<common::ScanSpec> makeOutputScanSpec(
    const Type& schema,
    const Type& outputSchema,
    const velox::RowType& outputType) {
  auto scanSpec = std::make_shared<common::ScanSpec>("root");
  const auto& row = schema.asRow();
  const auto& outputRow = outputSchema.asRow();
  for (column_index_t i = 0; i < outputType.size(); ++i) {
    auto* spec = scanSpec->addFieldRecursively(
        outputType.nameOf(i), *outputType.childAt(i), i);
    const auto& outputColumn = *outputRow.childAt(i);
    if (!outputColumn.isFlatMap()) {
      continue;
    }
    const auto columnIndex = row.findChild(outputType.nameOf(i));
    NIMBLE_CHECK(
        columnIndex.has_value(),
        "The selector projection must contain every returned column: {}",
        outputType.nameOf(i));
    // The selector projects the returned keys plus the filtered ones.
    if (row.childAt(*columnIndex)->asFlatMap().childrenCount() ==
        outputColumn.asFlatMap().childrenCount()) {
      continue;
    }
    spec->childByName(common::ScanSpec::kMapKeysFieldName)
        ->setFilter(makeKeysFilter(outputColumn.asFlatMap()));
  }
  return scanSpec;
}

// Returns the file stream id at each stream id of 'projection', given the
// stream id of each projection position.
std::vector<uint32_t> fileStreamIdsByStreamId(
    const NimbleTypeProjection& projection,
    const std::vector<uint32_t>& streamIds) {
  NIMBLE_CHECK_EQ(
      streamIds.size(),
      projection.streamOffsets.size(),
      "Projected schema and projection stream counts must match");
  if (streamIds.empty()) {
    return {};
  }
  std::vector<uint32_t> fileStreamIds(
      *std::max_element(streamIds.begin(), streamIds.end()) + 1,
      std::numeric_limits<uint32_t>::max());
  for (size_t position = 0; position < streamIds.size(); ++position) {
    fileStreamIds[streamIds[position]] = projection.streamOffsets[position];
  }
  return fileStreamIds;
}

} // namespace

StripeRowSelector::StripeRowSelector(
    std::shared_ptr<const NimbleTypeProjection> projection,
    const common::SubfieldFilters& filters,
    std::shared_ptr<const NimbleTypeProjection> outputProjection,
    const Encoding::Options& encodingOptions,
    memory::MemoryPool* pool)
    : projection_{std::move(projection)},
      pool_{pool},
      type_{asRowType(convertToVeloxType(*projection_->nimbleType))},
      typeWithId_{dwio::common::TypeWithId::create(type_)},
      scanSpec_{[&] {
        validateFilters(filters, *projection_->nimbleType);
        return makeScanSpec(*type_, filters, /*outputType=*/nullptr, pool_);
      }()},
      outputType_{
          outputProjection == nullptr
              ? nullptr
              : asRowType(convertToVeloxType(*outputProjection->nimbleType))},
      valuesScanSpec_{
          outputType_ == nullptr ||
                  filtersReturnedFlatMapKeys(filters, *outputType_)
              ? nullptr
              : makeScanSpec(*type_, filters, outputType_.get(), pool_)},
      outputScanSpec_{
          outputType_ != nullptr &&
                  filtersReturnedFlatMapKeys(filters, *outputType_)
              ? makeOutputScanSpec(
                    *projection_->nimbleType,
                    *outputProjection->nimbleType,
                    *outputType_)
              : nullptr},
      encodingFactory_{encodingOptions},
      streamIds_{projectionStreamOffsets(
          *projection_->nimbleType,
          /*stringStreams=*/nullptr)},
      fileStreamIds_{fileStreamIdsByStreamId(*projection_, streamIds_)},
      streamsById_(fileStreamIds_.size()) {
  NIMBLE_USER_CHECK(!filters.empty(), "StripeRowSelector needs a filter");
}

StripeRowSelector::~StripeRowSelector() = default;

void StripeRowSelector::validateFilters(
    const common::SubfieldFilters& filters,
    const Type& schema) {
  for (const auto& [subfield, filter] : filters) {
    NIMBLE_USER_CHECK_NOT_NULL(
        filter, "Filter must not be null: {}", subfield.toString());
    const auto& path = subfield.path();
    NIMBLE_USER_CHECK(!path.empty(), "Filter must name a column");
    const Type* parent = &schema;
    for (size_t i = 0; i < path.size(); ++i) {
      const auto& element = *path[i];
      if (parent->isFlatMap()) {
        validateFlatMapKey(parent->asFlatMap(), element, subfield);
        NIMBLE_USER_CHECK_EQ(
            i + 1,
            path.size(),
            "Filters inside the value of a flat map key are not supported: {}",
            subfield.toString());
        break;
      }
      NIMBLE_USER_CHECK(
          element.kind() == common::SubfieldKind::kNestedField,
          "Filters on map keys, map values or array elements remove entries "
          "instead of rows and are not supported: {}",
          subfield.toString());
      NIMBLE_USER_CHECK(
          parent->isRow(),
          "Filter steps into a field that is not a struct: {}",
          subfield.toString());
      const auto& rowType = parent->asRow();
      const auto childIndex = rowType.findChild(fieldName(element));
      NIMBLE_USER_CHECK(
          childIndex.has_value(),
          "Filter names a field that is not in the schema: {}",
          subfield.toString());
      parent = rowType.childAt(*childIndex).get();
      if (parent->isHybridFlatMap()) {
        NIMBLE_UNSUPPORTED(
            "Filters on Hybrid FlatMap columns are not supported: {}",
            subfield.toString());
      }
    }
  }
}

void StripeRowSelector::select(
    std::span<const std::string_view> streams,
    uint32_t stripe,
    std::shared_ptr<const index::ChunkStatsGroup> chunkStats,
    std::span<const RowRange> rowRanges,
    std::vector<uint32_t>& selectedRows,
    std::vector<RowVectorPtr>* values) {
  NIMBLE_CHECK_EQ(
      streams.size(),
      streamIds_.size(),
      "Loaded streams must match the projection");
  NIMBLE_CHECK(
      values == nullptr || readsValues(),
      "The selector was built without returned columns");
  std::fill(streamsById_.begin(), streamsById_.end(), std::string_view{});
  for (size_t position = 0; position < streams.size(); ++position) {
    streamsById_[streamIds_[position]] = streams[position];
  }
  const bool withChunkIndexes = chunkStats != nullptr;
  LoadedStripeStreams loadedStreams(
      streamsById_,
      stripe,
      std::move(chunkStats),
      withChunkIndexes ? std::span<const uint32_t>{fileStreamIds_}
                       : std::span<const uint32_t>{});
  NimbleParams params(
      *pool_,
      splitStats_,
      projection_->nimbleType,
      loadedStreams,
      /*rowSizeTracker=*/nullptr,
      encodingFactory_);
  // The root is left off the top level, so returned columns are read during
  // read() instead of into lazy vectors that the next read would invalidate.
  auto reader = buildColumnReader(
      type_,
      typeWithId_,
      params,
      values == nullptr || valuesScanSpec_ == nullptr ? *scanSpec_
                                                      : *valuesScanSpec_,
      /*isRoot=*/true);
  // Reads the returned columns at the rows 'reader' selects when one pass
  // cannot read them. Shares the loaded streams, which each reader consumes
  // through its own input streams.
  std::optional<NimbleParams> outputParams;
  std::unique_ptr<dwio::common::SelectiveColumnReader> outputReader;
  if (values != nullptr && outputScanSpec_ != nullptr) {
    outputParams.emplace(
        *pool_,
        splitStats_,
        projection_->nimbleType,
        loadedStreams,
        /*rowSizeTracker=*/nullptr,
        encodingFactory_);
    outputReader = buildColumnReader(
        type_, typeWithId_, *outputParams, *outputScanSpec_, /*isRoot=*/true);
  }

  uint32_t firstRow{0};
  const auto readRows = [&]() {
    if (rows_.empty()) {
      return;
    }
    reader->read(
        firstRow,
        RowSet(rows_.data(), rows_.size()),
        /*incomingNulls=*/nullptr);
    const auto outputRows = reader->outputRows();
    for (const auto row : outputRows) {
      selectedRows.push_back(firstRow + static_cast<uint32_t>(row));
    }
    if (values != nullptr && !outputRows.empty()) {
      auto* valuesReader = reader.get();
      if (outputReader != nullptr) {
        outputReader->read(firstRow, outputRows, /*incomingNulls=*/nullptr);
        valuesReader = outputReader.get();
      }
      VectorPtr batch = BaseVector::create(outputType_, 0, pool_);
      valuesReader->getValues(valuesReader->outputRows(), &batch);
      values->push_back(checkedPointerCast<RowVector>(batch));
    }
    rows_.clear();
  };
  rows_.clear();
  for (const auto& range : rowRanges) {
    for (auto row = range.startRow; row < range.endRow; ++row) {
      if (rows_.empty()) {
        firstRow = row;
      }
      rows_.push_back(static_cast<vector_size_t>(row - firstRow));
      if (rows_.size() == kMaxRowsPerRead) {
        readRows();
      }
    }
  }
  readRows();
}

} // namespace facebook::nimble
