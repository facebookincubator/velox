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
#include <limits>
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

// Returns the field name of a path element that validateFilters() accepted.
const std::string& fieldName(const common::Subfield::PathElement& element) {
  return element.asChecked<common::Subfield::NestedField>()->name();
}

// Adds the child specs that reading a filtered struct, array or map field
// needs. The readers of these fields require child specs even when the filter
// only tests for null. A struct field that no filter reads gets a null
// constant, which is never read; an array gets its elements and a map its keys
// and values.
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
// Other fields are read only to evaluate the filters. Creates every filter path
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
    RowTypePtr outputType,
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
      outputType_{std::move(outputType)},
      valuesScanSpec_{
          outputType_ == nullptr
              ? nullptr
              : makeScanSpec(*type_, filters, outputType_.get(), pool_)},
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
    for (const auto& element : path) {
      if (parent->isFlatMap()) {
        NIMBLE_NOT_IMPLEMENTED(
            "Filters on flat map keys are not supported yet: {}",
            subfield.toString());
      }
      NIMBLE_USER_CHECK(
          element->kind() == common::SubfieldKind::kNestedField,
          "Filters on map keys, map values or array elements remove entries "
          "instead of rows and are not supported: {}",
          subfield.toString());
      NIMBLE_USER_CHECK(
          parent->isRow(),
          "Filter steps into a field that is not a struct: {}",
          subfield.toString());
      const auto& rowType = parent->asRow();
      const auto childIndex = rowType.findChild(fieldName(*element));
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
      values == nullptr ? *scanSpec_ : *valuesScanSpec_,
      /*isRoot=*/true);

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
      VectorPtr batch = BaseVector::create(outputType_, 0, pool_);
      reader->getValues(outputRows, &batch);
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
