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

#include "velox/dwio/nimble/selective/SelectiveNimbleIndexReader.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#include "velox/common/time/CpuWallTimer.h"
#include "velox/dwio/common/FlatMapHelper.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/index/ClusterIndex.h"
#include "velox/dwio/nimble/selective/ColumnReader.h"
#include "velox/dwio/nimble/selective/ReaderBase.h"
#include "velox/dwio/nimble/selective/RowSizeTracker.h"
#include "velox/dwio/nimble/serializer/StreamReader.h"
#include "velox/serializers/KeyEncoder.h"
#include "velox/type/Filter.h"

namespace facebook::nimble {

using namespace facebook::velox;
using RuntimeCounter = velox::RuntimeCounter;

namespace {

Encoding::Options encodingOptions(
    const TabletReader& tablet,
    const dwio::common::RowReaderOptions& rowOptions) {
  Encoding::Options options;
  options.useVarintRowCount = tablet.properties().compactRowCountEncoding();
  options.enableFsstDecodeCache = rowOptions.nimbleFsstDecodeRepeatedPayloads();
  return options;
}

// Converts nimble SortOrders to velox::core::SortOrders.
std::vector<velox::core::SortOrder> toVeloxSortOrders(
    const std::vector<SortOrder>& sortOrders,
    size_t numBoundColumns) {
  std::vector<velox::core::SortOrder> veloxSortOrders;
  veloxSortOrders.reserve(numBoundColumns);
  for (size_t i = 0; i < numBoundColumns; ++i) {
    veloxSortOrders.push_back(sortOrders[i].toVeloxSortOrder());
  }
  return veloxSortOrders;
}

// Returns an empty RowVector of 'type' for the column readers to read into. It
// holds a RowVector for each ROW field, recursively, since the struct readers
// fill the vector that they are given. The other fields get no vector: their
// readers set their own buffers, so empty vectors made up front would only add
// allocations that the read replaces. A FlatMap read as a struct has one field
// per key, so a lookup batch would make thousands of them per stripe fragment.
VectorPtr makeReadOutput(const TypePtr& type, memory::MemoryPool* pool) {
  const auto& rowType = type->asRow();
  std::vector<VectorPtr> children(rowType.size());
  for (size_t i = 0; i < children.size(); ++i) {
    if (rowType.childAt(i)->isRow()) {
      children[i] = makeReadOutput(rowType.childAt(i), pool);
    }
  }
  return std::make_shared<RowVector>(
      pool, type, /*nulls=*/nullptr, /*length=*/0, std::move(children));
}

// Returns true when 'type' or a type nested in it is a HybridFlatMap, which
// StreamReader does not read.
bool hasHybridFlatMap(const facebook::nimble::Type& type) {
  switch (type.kind()) {
    case Kind::HybridFlatMap:
      return true;
    case Kind::Row: {
      const auto& row = type.asRow();
      for (size_t i = 0; i < row.childrenCount(); ++i) {
        if (hasHybridFlatMap(*row.childAt(i))) {
          return true;
        }
      }
      return false;
    }
    case Kind::FlatMap: {
      const auto& flatMap = type.asFlatMap();
      for (size_t i = 0; i < flatMap.childrenCount(); ++i) {
        if (hasHybridFlatMap(*flatMap.childAt(i))) {
          return true;
        }
      }
      return false;
    }
    case Kind::Array:
      return hasHybridFlatMap(*type.asArray().elements());
    case Kind::ArrayWithOffsets:
      return hasHybridFlatMap(*type.asArrayWithOffsets().elements());
    case Kind::SlidingWindowArray:
      return hasHybridFlatMap(*type.asSlidingWindowArray().elements());
    case Kind::Map:
      return hasHybridFlatMap(*type.asMap().keys()) ||
          hasHybridFlatMap(*type.asMap().values());
    case Kind::SlidingWindowMap:
      return hasHybridFlatMap(*type.asSlidingWindowMap().keys()) ||
          hasHybridFlatMap(*type.asSlidingWindowMap().values());
    default:
      return false;
  }
}

// Returns true when 'requested', a type that the lookup asks for, has the
// shape of 'file', the type of the file: the same nested kinds, with the fields
// of each row in the same order under the same names. Scalars may differ,
// since StreamReader converts them as the requested type asks.
bool sameShape(const velox::Type& requested, const velox::Type& file) {
  if (requested.isPrimitiveType() || file.isPrimitiveType()) {
    return requested.isPrimitiveType() && file.isPrimitiveType();
  }
  if (requested.kind() != file.kind() || requested.size() != file.size()) {
    return false;
  }
  if (requested.isRow()) {
    const auto& requestedRow = requested.asRow();
    const auto& fileRow = file.asRow();
    for (size_t i = 0; i < requestedRow.size(); ++i) {
      if (requestedRow.nameOf(i) != fileRow.nameOf(i)) {
        return false;
      }
    }
  }
  for (size_t i = 0; i < requested.size(); ++i) {
    if (!sameShape(*requested.childAt(i), *file.childAt(i))) {
      return false;
    }
  }
  return true;
}

// Returns true when 'spec' returns its own value as the file holds it, as
// encoding views do. Column readers apply pruning, element limits,
// transforms, extractions and delta updates, and encoding views do not. Leaves
// the filter and the nested specs of 'spec' to the caller.
bool returnsFileValue(const velox::common::ScanSpec& spec) {
  return spec.readFromFile() && spec.projectOut() && !spec.hasTransform() &&
      spec.extractionType() == velox::common::ScanSpec::ExtractionType::kNone &&
      spec.deltaUpdate() == nullptr &&
      spec.maxArrayElementsCount() == std::numeric_limits<vector_size_t>::max();
}

// Returns true when 'spec' and every spec nested in it return their values as
// the file holds them, with no filter. ScanSpec::hasFilter() skips filters on
// map keys, map values and array elements, which this does not.
bool returnsWholeFileValue(const velox::common::ScanSpec& spec) {
  if (spec.filter() != nullptr || !returnsFileValue(spec)) {
    return false;
  }
  for (const auto& child : spec.children()) {
    if (!returnsWholeFileValue(*child)) {
      return false;
    }
  }
  return true;
}

// Returns true when 'type', the type that a lookup reads a FlatMap of type
// 'map' as, is a struct of fields of the type of the values of the map.
bool isStructOfMapValues(const velox::Type& type, const velox::Type& map) {
  if (!type.isRow()) {
    return false;
  }
  const auto& valueType = map.asMap().valueType();
  for (const auto& field : type.asRow().children()) {
    if (!field->equivalent(*valueType)) {
      return false;
    }
  }
  return true;
}

// Returns the number of keys of 'flatMap'. The writer gives an empty FlatMap
// one child with an empty name, which is not a key of the map.
size_t numFlatMapKeys(const FlatMapType& flatMap) {
  if (flatMap.childrenCount() == 1 && flatMap.nameAt(0).empty()) {
    return 0;
  }
  return flatMap.childrenCount();
}

// Returns 'flatMap' cut to the keys at 'keyIndices', in that order. The kept
// keys keep their stream descriptors, so their streams keep their file stream
// ids.
std::shared_ptr<const FlatMapType> selectFlatMapKeys(
    const FlatMapType& flatMap,
    const std::vector<size_t>& keyIndices) {
  std::vector<std::string> names;
  std::vector<std::unique_ptr<StreamDescriptor>> inMapDescriptors;
  std::vector<std::shared_ptr<const facebook::nimble::Type>> children;
  names.reserve(keyIndices.size());
  inMapDescriptors.reserve(keyIndices.size());
  children.reserve(keyIndices.size());
  for (const auto index : keyIndices) {
    names.emplace_back(flatMap.nameAt(index));
    inMapDescriptors.emplace_back(
        std::make_unique<StreamDescriptor>(flatMap.inMapDescriptorAt(index)));
    children.emplace_back(flatMap.childAt(index));
  }
  return std::make_shared<const FlatMapType>(
      flatMap.nullsDescriptor(),
      flatMap.keyScalarKind(),
      std::move(names),
      std::move(inMapDescriptors),
      std::move(children));
}

// Returns 'flatMap' cut to the keys that 'fields', the fields of the struct
// that reads it, ask for, in the order of 'fields'. Sets 'fieldIndices' to the
// index of each field among the kept keys, or nullopt for a field that reads
// as null: one that 'columnSpec' prunes or the file lacks. Returns null when no
// field reads a key of the file, or when 'columnSpec' prunes values nested in
// a key, which encoding views do not.
std::shared_ptr<const FlatMapType> pruneFlatMap(
    const FlatMapType& flatMap,
    const velox::RowType& fields,
    const velox::common::ScanSpec& columnSpec,
    std::vector<std::optional<size_t>>& fieldIndices) {
  // Indexes the keys of the file once: FlatMapType::findChild() scans them, and
  // a struct can ask for thousands.
  const auto numKeys = numFlatMapKeys(flatMap);
  folly::F14FastMap<std::string_view, size_t> fileKeys;
  fileKeys.reserve(numKeys);
  for (size_t i = 0; i < numKeys; ++i) {
    fileKeys.emplace(flatMap.nameAt(i), i);
  }

  std::vector<size_t> keyIndices;
  fieldIndices.assign(fields.size(), std::nullopt);
  for (size_t i = 0; i < fields.size(); ++i) {
    const auto& key = fields.nameOf(i);
    const auto* fieldSpec = columnSpec.childByName(key);
    if (fieldSpec == nullptr || fieldSpec->isConstant() ||
        !fieldSpec->projectOut()) {
      continue;
    }
    if (!returnsWholeFileValue(*fieldSpec)) {
      return nullptr;
    }
    const auto it = fileKeys.find(key);
    if (it == fileKeys.end()) {
      continue;
    }
    fieldIndices[i] = keyIndices.size();
    keyIndices.push_back(it->second);
  }
  if (keyIndices.empty()) {
    return nullptr;
  }
  return selectFlatMapKeys(flatMap, keyIndices);
}

// Returns true when 'key', a key of a FlatMap, passes 'filter', with the key
// parsed as a 'T', as column readers parse and test it.
template <typename T>
bool keyPassesFilter(
    const velox::common::Filter& filter,
    std::string_view key) {
  return velox::common::applyFilter(
      filter, dwio::common::flatmap::parseKeyValue<T>(key).get());
}

// Returns 'flatMap', a FlatMap that 'columnSpec' reads as a MAP with keys of
// 'keyKind', cut to the keys that pass the filter on its keys, which is how
// subfield pruning of a map, such as features[3], reaches the reader. Column
// readers read those keys only, in file order, and so do the kept keys.
// Returns 'flatMap' itself when no filter prunes its keys. Returns null when no
// key of the file passes, or when 'columnSpec' prunes the values of the map,
// which encoding views do not.
std::shared_ptr<const facebook::nimble::Type> pruneFlatMapKeys(
    const std::shared_ptr<const facebook::nimble::Type>& flatMap,
    TypeKind keyKind,
    const velox::common::ScanSpec& columnSpec) {
  const velox::common::Filter* keysFilter{nullptr};
  for (const auto& child : columnSpec.children()) {
    const auto& name = child->fieldName();
    if (name == velox::common::ScanSpec::kMapKeysFieldName) {
      if (!returnsFileValue(*child) || !child->children().empty()) {
        return nullptr;
      }
      keysFilter = child->filter();
    } else if (
        name != velox::common::ScanSpec::kMapValuesFieldName ||
        !returnsWholeFileValue(*child)) {
      return nullptr;
    }
  }
  if (keysFilter == nullptr) {
    return flatMap;
  }

  bool (*passes)(const velox::common::Filter&, std::string_view){nullptr};
  switch (keyKind) {
    case TypeKind::TINYINT:
      passes = keyPassesFilter<int8_t>;
      break;
    case TypeKind::SMALLINT:
      passes = keyPassesFilter<int16_t>;
      break;
    case TypeKind::INTEGER:
      passes = keyPassesFilter<int32_t>;
      break;
    case TypeKind::BIGINT:
      passes = keyPassesFilter<int64_t>;
      break;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      passes = keyPassesFilter<StringView>;
      break;
    default:
      return nullptr;
  }
  const auto& fileFlatMap = flatMap->asFlatMap();
  const auto numKeys = numFlatMapKeys(fileFlatMap);
  std::vector<size_t> keyIndices;
  for (size_t i = 0; i < numKeys; ++i) {
    if (passes(*keysFilter, fileFlatMap.nameAt(i))) {
      keyIndices.push_back(i);
    }
  }
  if (keyIndices.empty()) {
    return nullptr;
  }
  return selectFlatMapKeys(fileFlatMap, keyIndices);
}

// Returns the bytes of 'input', a stream of the loaded stripe, as one view, or
// an empty view for an absent stream. Copies a stream that the input returns in
// several pieces into a buffer from 'pool' that it adds to 'copies', which
// keeps the bytes while the stripe is bound.
std::string_view streamBytes(
    dwio::common::SeekableInputStream* input,
    memory::MemoryPool* pool,
    std::vector<BufferPtr>& copies) {
  if (input == nullptr) {
    return {};
  }
  std::vector<std::string_view> pieces;
  const void* data{nullptr};
  int32_t size{0};
  size_t numBytes{0};
  while (input->Next(&data, &size)) {
    pieces.emplace_back(
        static_cast<const char*>(data), static_cast<size_t>(size));
    numBytes += static_cast<size_t>(size);
  }
  if (pieces.size() <= 1) {
    return pieces.empty() ? std::string_view{} : pieces.front();
  }
  auto& copy =
      copies.emplace_back(AlignedBuffer::allocate<char>(numBytes, pool));
  auto* rawCopy = copy->asMutable<char>();
  for (const auto& piece : pieces) {
    std::memcpy(rawCopy, piece.data(), piece.size());
    rawCopy += piece.size();
  }
  return {copy->as<char>(), numBytes};
}

} // namespace

velox::RowTypePtr SelectiveNimbleIndexReader::adaptOutputTypeForReader(
    const velox::RowTypePtr& outputType,
    const velox::RowTypePtr& fileType,
    const velox::common::ScanSpec& scanSpec) {
  auto columnNames = outputType->names();
  auto columnTypes = outputType->children();
  bool adapted = false;
  for (size_t i = 0; i < outputType->size(); ++i) {
    const auto* childSpec = scanSpec.childByName(outputType->nameOf(i));
    // fileTypeIdx may be nullopt when the column exists in the output schema
    // but not in the file schema (schema evolution).
    const auto fileTypeIdx =
        fileType->getChildIdxIfExists(outputType->nameOf(i));
    if (childSpec != nullptr && childSpec->isFlatMapAsStruct() &&
        fileTypeIdx.has_value()) {
      // Flatmap-as-struct: use the file's MAP type so the column reader knows
      // the physical format. The ScanSpec's isFlatMapAsStruct flag tells the
      // reader to produce struct output.
      NIMBLE_CHECK(
          outputType->childAt(i)->isRow() &&
          fileType->childAt(*fileTypeIdx)->isMap());
      columnTypes[i] = fileType->childAt(*fileTypeIdx);
      adapted = true;
    }
  }

  // Adds the columns that 'scanSpec' reads only for their filters, with their
  // file types, so that the column readers can read them. An index lookup
  // leaves them out of its output type, as an index join does with a filter
  // on a column that the query does not return. Their specs have no output
  // channel, so the readers fill only the columns of 'outputType'.
  for (const auto& childSpec : scanSpec.children()) {
    if (childSpec->projectOut() || childSpec->isConstant() ||
        outputType->containsChild(childSpec->fieldName())) {
      continue;
    }
    const auto fileTypeIdx =
        fileType->getChildIdxIfExists(childSpec->fieldName());
    if (fileTypeIdx.has_value()) {
      columnNames.push_back(childSpec->fieldName());
      columnTypes.push_back(fileType->childAt(*fileTypeIdx));
      adapted = true;
    }
  }
  return adapted ? velox::ROW(std::move(columnNames), std::move(columnTypes))
                 : outputType;
}

void SelectiveNimbleIndexReader::RequestState::incPendingStripes() {
  ++pendingStripes;
}

void SelectiveNimbleIndexReader::RequestState::decPendingStripes() {
  NIMBLE_CHECK_GT(pendingStripes, 0);
  --pendingStripes;
}

std::string SelectiveNimbleIndexReader::ReadSegment::toString() const {
  std::string requestIndicesStr;
  for (size_t i = 0; i < requestIndices.size(); ++i) {
    if (i > 0) {
      requestIndicesStr += ", ";
    }
    requestIndicesStr += std::to_string(requestIndices[i]);
  }
  return fmt::format(
      "ReadSegment{{rowRange: {}, requestIndices: [{}]}}",
      rowRange.toString(),
      requestIndicesStr);
}

void SelectiveNimbleIndexReader::OutputChunk::dropRef() {
  NIMBLE_CHECK_GT(refCount, 0);
  if (--refCount == 0) {
    data.reset();
  }
}

SelectiveNimbleIndexReader::SelectiveNimbleIndexReader(
    std::shared_ptr<ReaderBase> readerBase,
    const dwio::common::RowReaderOptions& options)
    : readerBase_(std::move(readerBase)),
      options_(options),
      encodingFactory_(
          std::make_unique<const EncodingFactory>(
              encodingOptions(readerBase_->tablet(), options))),
      rowSizeTracker_(
          std::make_unique<RowSizeTracker>(readerBase_->fileSchemaWithId())),
      hasFilters_(options.scanSpec()->hasFilter()),
      outputType_(
          options.requestedType() ? options.requestedType()
                                  : readerBase_->fileSchema()),
      fileOutputType_(adaptOutputTypeForReader(
          outputType_,
          readerBase_->fileSchema(),
          *options.scanSpec())),
      clusterIndex_{readerBase_->tablet().clusterIndex()},
      numStripes_{static_cast<int32_t>(readerBase_->tablet().stripeCount())},
      streams_{readerBase_},
      stats_{
          {std::string(dwio::common::IndexReader::kIndexStripeLoadWallNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
          {std::string(dwio::common::IndexReader::kIndexStripeLoadCpuNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
          {std::string(dwio::common::IndexReader::kIndexDataDecodeWallNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
          {std::string(dwio::common::IndexReader::kIndexDataDecodeCpuNanos),
           velox::RuntimeMetric(velox::RuntimeCounter::Unit::kNanos)},
      } {
  initEncodingViews();
}

SelectiveNimbleIndexReader::~SelectiveNimbleIndexReader() {
  columnReader_.reset();

  // Releases the views before the bytes they point into.
  streamReader_.reset();
}

void SelectiveNimbleIndexReader::startLookup(
    const velox::serializer::IndexBounds& indexBounds,
    const Options& options) {
  reset();

  numRequests_ = indexBounds.numRows();
  // Encode the index bounds.
  encodedKeyBounds_ = encodeIndexBounds(indexBounds);
  NIMBLE_CHECK_EQ(
      encodedKeyBounds_.size(),
      numRequests_,
      "Encoded key bounds size mismatch");

  // Cache options for use during output tracking.
  requestOptions_ = options;

  // Build stripe to request mapping.
  resolveRequestStripes();

  // Initialize request output tracking.
  nextOutputRequest_ = 0;
  lastReadyOutputRequest_ = -1;
  readyOutputRows_ = 0;
  if (streamReader_ != nullptr) {
    // Without filters, every row in the range of a request is an output row.
    viewRequestRows_.resize(numRequests_);
    for (size_t i = 0; i < numRequests_; ++i) {
      uint64_t numRows = requestStates_[i].rowRange.numRows();
      if (requestOptions_.maxRowsPerRequest > 0) {
        numRows =
            std::min<uint64_t>(numRows, requestOptions_.maxRowsPerRequest);
      }
      viewRequestRows_[i] = static_cast<vector_size_t>(numRows);
      if (numRows > 0) {
        lastViewRequest_ = static_cast<vector_size_t>(i);
      }
    }
  }

  // Report lookup stats.
  addStat(dwio::common::IndexReader::kNumIndexLookupRequests, numRequests_);
  addStat(dwio::common::IndexReader::kNumIndexLookupStripes, stripes_.size());
}

bool SelectiveNimbleIndexReader::hasNext() const {
  if (streamReader_ != nullptr) {
    return numRequests_ > 0 && nextViewRequest_ <= lastViewRequest_;
  }
  return numRequests_ > 0 &&
      (stripeIndex_ < stripes_.size() || readyOutputRows_ > 0 ||
       nextOutputRequest_ <= lastReadyOutputRequest_);
}

std::unique_ptr<connector::IndexSource::Result>
SelectiveNimbleIndexReader::next(vector_size_t maxOutputRows) {
  NIMBLE_CHECK_GT(numRequests_, 0, "No lookup in progress");
  if (streamReader_ != nullptr) {
    return nextWithEncodingViews(maxOutputRows);
  }

  // Process stripes until we can produce output or finish.
  while (stripeIndex_ < stripes_.size() && !canProduceOutput(maxOutputRows)) {
    if (!loadStripe()) {
      continue;
    }
    NIMBLE_CHECK(stripeLoaded_);

    // Process segments within this stripe.
    while (readSegmentIndex_ < readSegments_.size() &&
           !canProduceOutput(maxOutputRows)) {
      auto& segment = readSegments_[readSegmentIndex_];
      RowVectorPtr segmentOutput;
      const uint64_t readRows = readStripeFragment(segmentOutput);
      NIMBLE_CHECK_EQ(readRows, segment.rowRange.numRows());
      addStripeSegmentOutput(segment, segmentOutput);
      advanceStripeReadSegment();
    }

    advanceStripe();
  }

  return produceOutput();
}

std::vector<velox::serializer::EncodedKeyBounds>
SelectiveNimbleIndexReader::encodeIndexBounds(
    const velox::serializer::IndexBounds& indexBounds) {
  NIMBLE_CHECK_NOT_NULL(clusterIndex_);
  if (keyEncoder_ == nullptr) {
    const auto& sortOrders = clusterIndex_->sortOrders();
    keyEncoder_ = velox::serializer::KeyEncoder::create(
        indexBounds.indexColumns,
        asRowType(indexBounds.type()),
        toVeloxSortOrders(sortOrders, indexBounds.indexColumns.size()),
        readerBase_->pool());
  }
  return keyEncoder_->encodeIndexBounds(indexBounds);
}

void SelectiveNimbleIndexReader::resolveRequestStripes() {
  NIMBLE_CHECK(stripes_.empty());
  NIMBLE_CHECK(stripeToRequests_.empty());
  requestStates_.resize(numRequests_);

  // Batch lookup all requests at once.
  const auto result = clusterIndex_->lookup(
      *index::IndexLookup::LookupRequest::rangeScan(encodedKeyBounds_));

  uint64_t numMatchedRows = 0;
  for (size_t requestIdx = 0; requestIdx < numRequests_; ++requestIdx) {
    const auto locations = result[requestIdx];
    if (locations.empty()) {
      continue;
    }
    numMatchedRows += locations[0].numRows();
    requestStates_[requestIdx].rowRange = locations[0];
  }
  planRequestStripes(0);

  uint64_t numScannedRows = 0;
  for (const auto stripe : stripes_) {
    numScannedRows += stripeRowCount(stripe);
  }
  addStat(dwio::common::IndexReader::kNumIndexScannedRows, numScannedRows);
  addStat(dwio::common::IndexReader::kNumIndexMatchedRows, numMatchedRows);
}

void SelectiveNimbleIndexReader::planRequestStripes(
    vector_size_t firstRequest) {
  const auto& tablet = readerBase_->tablet();
  stripes_.clear();
  stripeToRequests_.clear();
  for (auto requestIdx = firstRequest;
       requestIdx < static_cast<vector_size_t>(numRequests_);
       ++requestIdx) {
    auto& state = requestStates_[requestIdx];
    state.pendingStripes = 0;
    state.outputRows = 0;
    state.outputRefs.clear();
    if (state.rowRange.empty()) {
      continue;
    }

    const auto startStripe =
        static_cast<int32_t>(tablet.rowToStripe(state.rowRange.startRow));
    auto endStripe = std::min(
        numStripes_,
        static_cast<int32_t>(
            tablet.rowToStripe(state.rowRange.endRow - 1) + 1));
    NIMBLE_CHECK_LT(startStripe, endStripe);

    // Add stripes to the mapping.
    // For no-filter case, we can prune stripes based on exact row counts
    // since input rows == output rows. We compute the exact row count per
    // stripe by intersecting the file-level row range with the stripe
    // boundaries. For filter case, we cannot prune stripes since we don't
    // know output rows ahead of time. Instead, truncation based on actual
    // output rows happens during output tracking in
    // trackStripeSegmentOutputRefs().
    uint64_t accumulatedRows = 0;
    for (uint32_t stripe = startStripe; stripe < endStripe; ++stripe) {
      stripeToRequests_[stripe].push_back(requestIdx);
      state.incPendingStripes();

      if (!hasFilters_ && requestOptions_.maxRowsPerRequest > 0) {
        NIMBLE_CHECK_LT(accumulatedRows, requestOptions_.maxRowsPerRequest);
        accumulatedRows += stripeRowRange(stripe, state.rowRange).numRows();
        if (accumulatedRows >= requestOptions_.maxRowsPerRequest) {
          break;
        }
      }
    }
  }

  // Collect and sort unique stripes.
  stripes_.reserve(stripeToRequests_.size());
  for (const auto& [stripe, _] : stripeToRequests_) {
    stripes_.push_back(stripe);
  }
  std::sort(stripes_.begin(), stripes_.end());
}

bool SelectiveNimbleIndexReader::loadStripe() {
  if (stripeLoaded_) {
    return true;
  }
  // Skip stripes if all requests have been removed due to stripe pruning.
  while (stripeIndex_ < stripes_.size()) {
    const uint32_t stripeIndex = stripes_[stripeIndex_];
    auto it = stripeToRequests_.find(stripeIndex);
    NIMBLE_CHECK(it != stripeToRequests_.end());
    if (it->second.empty()) {
      ++stripeIndex_;
      continue;
    }
    prepareStripeReading(stripeIndex);
    NIMBLE_CHECK(!readSegments_.empty());
    stripeLoaded_ = true;
    return true;
  }
  return false;
}

void SelectiveNimbleIndexReader::prepareStripeReading(uint32_t stripeIndex) {
  readSegments_.clear();
  readSegmentIndex_ = 0;

  auto it = stripeToRequests_.find(stripeIndex);
  NIMBLE_CHECK(it != stripeToRequests_.end());
  NIMBLE_CHECK(!it->second.empty());

  auto& requestIndices = it->second;

  // Load the stripe and build column reader.
  initStripeColumnReader(stripeIndex);

  // Compute stripe-relative row ranges from cached file-level row ranges.
  std::vector<RowRange> stripeRowRanges;
  stripeRowRanges.reserve(requestIndices.size());
  for (vector_size_t requestIndex : requestIndices) {
    stripeRowRanges.emplace_back(
        stripeRowRange(stripeIndex, requestStates_[requestIndex].rowRange));
  }

  // Filter out empty ranges and store per-request row ranges.
  // For no-filter case, also truncate row ranges based on
  // requestOptions_.maxRowsPerRequest since input rows == output rows.
  std::vector<std::pair<vector_size_t, RowRange>> requestRanges;
  requestRanges.reserve(requestIndices.size());
  for (size_t i = 0; i < requestIndices.size(); ++i) {
    auto& state = requestStates_[requestIndices[i]];
    NIMBLE_CHECK_GT(state.pendingStripes, 0);
    state.stripeRowRange = stripeRowRanges[i];
    NIMBLE_CHECK(
        !state.stripeRowRange.empty(),
        "Stripe row range should not be empty for a mapped request");

    // For no-filter case, truncate row range if accumulated output would
    // exceed requestOptions_.maxRowsPerRequest. This avoids reading
    // unnecessary data.
    if (!hasFilters_ && requestOptions_.maxRowsPerRequest > 0) {
      NIMBLE_CHECK_GT(requestOptions_.maxRowsPerRequest, state.outputRows);
      const auto remainingRows =
          requestOptions_.maxRowsPerRequest - state.outputRows;
      if (state.stripeRowRange.numRows() >=
          static_cast<vector_size_t>(remainingRows)) {
        state.stripeRowRange.endRow =
            state.stripeRowRange.startRow + remainingRows;
      }
    }

    requestRanges.emplace_back(requestIndices[i], state.stripeRowRange);
  }
  buildStripeReadSegments(requestRanges);
}

void SelectiveNimbleIndexReader::buildStripeReadSegments(
    const std::vector<std::pair<vector_size_t, RowRange>>& requestRanges) {
  if (!hasFilters_) {
    mergeStripeRowRanges(requestRanges);
  } else {
    splitStripeRowRanges(requestRanges);
  }
  NIMBLE_CHECK(!readSegments_.empty());
  addStat(
      dwio::common::IndexReader::kNumIndexLookupReadSegments,
      readSegments_.size());

  readSegmentIndex_ = 0;
  prepareStripeSegmentRead();
}

void SelectiveNimbleIndexReader::mergeStripeRowRanges(
    const std::vector<std::pair<vector_size_t, RowRange>>& requestRanges) {
  NIMBLE_CHECK(!hasFilters_);
  // No filter case: merge row ranges for efficient reading with seek.
  // Each request will reference the appropriate portion of the merged read.

  // Sort ranges by start row.
  std::vector<RowRange> sortedRanges;
  sortedRanges.reserve(requestRanges.size());
  for (const auto& [_, range] : requestRanges) {
    sortedRanges.push_back(range);
  }
  std::sort(
      sortedRanges.begin(),
      sortedRanges.end(),
      [](const auto& a, const auto& b) { return a.startRow < b.startRow; });

  // Merge overlapping ranges.
  std::vector<RowRange> mergedRanges;
  RowRange current = sortedRanges[0];
  for (size_t i = 1; i < sortedRanges.size(); ++i) {
    const auto& range = sortedRanges[i];
    if (range.startRow <= current.endRow) {
      current.endRow = std::max(current.endRow, range.endRow);
    } else {
      mergedRanges.push_back(current);
      current = range;
    }
  }
  mergedRanges.push_back(current);

  // Create one read segment per merged range.
  // Each segment references all requests that overlap with it.
  for (const auto& mergedRange : mergedRanges) {
    ReadSegment segment;
    segment.rowRange = mergedRange;
    for (const auto& [requestIdx, range] : requestRanges) {
      // Check if merged range contains the request range.
      if (mergedRange.contains(range)) {
        segment.requestIndices.push_back(requestIdx);
      }
    }
    // Each merged range must have at least one contained request.
    NIMBLE_CHECK(
        !segment.requestIndices.empty(),
        "Merged range [{}, {}) has no contained requests",
        mergedRange.startRow,
        mergedRange.endRow);
    readSegments_.push_back(std::move(segment));
  }
}

void SelectiveNimbleIndexReader::splitStripeRowRanges(
    const std::vector<std::pair<vector_size_t, RowRange>>& requestRanges) {
  NIMBLE_CHECK(hasFilters_);
  // Filter case: split overlapping ranges into non-overlapping segments.
  // Example: [0,100) and [50,150) -> [0,50), [50,100), [100,150)
  // Each segment is read separately, and requests reference their segments.

  // Collect all unique boundary points.
  std::vector<uint32_t> boundaries;
  boundaries.reserve(requestRanges.size() * 2);
  for (const auto& [_, range] : requestRanges) {
    boundaries.push_back(range.startRow);
    boundaries.push_back(range.endRow);
  }
  std::sort(boundaries.begin(), boundaries.end());
  boundaries.erase(
      std::unique(boundaries.begin(), boundaries.end()), boundaries.end());

  // Create segments from consecutive boundary points.
  for (size_t i = 0; i + 1 < boundaries.size(); ++i) {
    RowRange segmentRange{boundaries[i], boundaries[i + 1]};
    NIMBLE_CHECK(!segmentRange.empty());

    // Find which requests contain this segment.
    std::vector<vector_size_t> segmentRequestIndices;
    for (const auto& [requestIdx, range] : requestRanges) {
      if (range.contains(segmentRange)) {
        segmentRequestIndices.push_back(requestIdx);
      }
    }

    // Skip segments in gaps between non-overlapping request ranges.
    if (segmentRequestIndices.empty()) {
      continue;
    }
    ReadSegment segment;
    segment.rowRange = segmentRange;
    segment.requestIndices = std::move(segmentRequestIndices);
    readSegments_.push_back(std::move(segment));
  }
}

void SelectiveNimbleIndexReader::initStripeColumnReader(uint32_t stripeIndex) {
  // advanceStripe() and reset() destroy the tree of the earlier stripe, which
  // puts its FlatMap key readers in 'flatMapKeyNodePool_' for this tree to
  // rebind.
  NIMBLE_CHECK_NULL(
      columnReader_, "The tree of the earlier stripe must be destroyed first.");
  addStat(dwio::common::RowReader::kNumStripeLoads, 1);
  loadedStripes_.insert(stripeIndex);

  CpuWallTiming timing;
  {
    CpuWallTimer timer(timing);

    // buildColumnReader() rebinds the kept FlatMap key readers to the stripe
    // that 'streams_' reads, so move 'streams_' there first.
    streams_.setStripe(stripeIndex);
    NimbleParams params(
        *readerBase_->pool(),
        splitStats_,
        readerBase_->nimbleSchema(),
        streams_,
        options_.trackRowSize() ? rowSizeTracker_.get() : nullptr,
        *encodingFactory_,
        options_.preserveFlatMapsInMemory(),
        /*nimblePreserveDictionaryEncoding=*/false,
        /*lazyIoColumns=*/nullptr,
        /*lazyColumnIo=*/false,
        /*dictionaryAwareReads=*/options_.nimbleDictionaryAwareReads(),
        /*scanFastPath=*/options_.nimbleScanFastPath(),
        &flatMapKeyNodePool_,
        // produceOutput() copies every row right away, so fields read eagerly.
        /*generateLazyChildren=*/false);

    columnReader_ = buildColumnReader(
        fileOutputType_,
        readerBase_->fileSchemaWithId(),
        params,
        *options_.scanSpec(),
        true);
    rowSizeTracker_->finalizeProjection();
    columnReader_->setIsTopLevel();

    streams_.load();
  }
  addStat(
      dwio::common::IndexReader::kIndexStripeLoadWallNanos, timing.wallNanos);
  addStat(dwio::common::IndexReader::kIndexStripeLoadCpuNanos, timing.cpuNanos);
}

uint64_t SelectiveNimbleIndexReader::readStripeFragment(RowVectorPtr& output) {
  if (readSegmentIndex_ >= readSegments_.size()) {
    return 0;
  }

  const auto& segment = readSegments_[readSegmentIndex_];
  const auto rowsToRead = segment.rowRange.endRow - segment.rowRange.startRow;
  NIMBLE_CHECK_GT(rowsToRead, 0);

  VectorPtr readOutput = makeReadOutput(outputType_, readerBase_->pool());
  CpuWallTiming timing;
  {
    CpuWallTimer timer(timing);
    columnReader_->next(rowsToRead, readOutput, /*mutation=*/nullptr);
  }
  addStat(
      dwio::common::IndexReader::kIndexDataDecodeWallNanos, timing.wallNanos);
  addStat(dwio::common::IndexReader::kIndexDataDecodeCpuNanos, timing.cpuNanos);
  if (readOutput->size() > 0) {
    readOutput->loadedVector();
  }
  output = checkedPointerCast<RowVector>(readOutput);
  return rowsToRead;
}

void SelectiveNimbleIndexReader::advanceStripeReadSegment() {
  ++readSegmentIndex_;
  prepareStripeSegmentRead();
}

void SelectiveNimbleIndexReader::prepareStripeSegmentRead() {
  if (readSegmentIndex_ < readSegments_.size()) {
    columnReader_->seekTo(
        readSegments_[readSegmentIndex_].rowRange.startRow,
        /*readsNullsOnly=*/false);
  }
}

void SelectiveNimbleIndexReader::advanceStripe() {
  if (readSegmentIndex_ >= readSegments_.size()) {
    ++stripeIndex_;
    stripeLoaded_ = false;
    readSegments_.clear();
    readSegmentIndex_ = 0;
    columnReader_.reset();
  }
}

bool SelectiveNimbleIndexReader::canProduceOutput(
    vector_size_t maxOutputRows) const {
  return readyOutputRows_ >= maxOutputRows;
}

void SelectiveNimbleIndexReader::addStripeSegmentOutput(
    const ReadSegment& segment,
    RowVectorPtr output) {
  NIMBLE_CHECK_NOT_NULL(output);
  const auto outputRows = output->size();
  if (outputRows == 0) {
    updatePendingStripes(segment);
  } else {
    outputSegments_.emplace_back(std::move(output));
    const size_t outputIndex = outputSegments_.size() - 1;
    trackStripeSegmentOutputRefs(segment, outputIndex, outputRows);
    NIMBLE_CHECK_GT(outputSegments_[outputIndex].refCount, 0);
  }
  updateReadyOutputRequests();
}

void SelectiveNimbleIndexReader::trackStripeSegmentOutputRefs(
    const ReadSegment& segment,
    size_t outputIndex,
    vector_size_t outputRows) {
  NIMBLE_CHECK_GT(outputRows, 0);
  const auto startRow = segment.rowRange.startRow;
  const auto readRows = segment.rowRange.numRows();

  if (!hasFilters_) {
    // No filter: outputRows == readRows. Each request extracts its portion
    // based on its row range. Row range truncation is already done in
    // prepareStripeReading.
    NIMBLE_CHECK_EQ(outputRows, readRows);
    const auto readEndRow = segment.rowRange.endRow;
    for (vector_size_t requestIdx : segment.requestIndices) {
      auto& state = requestStates_[requestIdx];
      const auto& stripeRange = state.stripeRowRange;
      const auto overlapStart = std::max(startRow, stripeRange.startRow);
      const auto overlapEnd = std::min(readEndRow, stripeRange.endRow);
      const auto overlapRows = overlapEnd - overlapStart;

      state.outputRefs.emplace_back(
          RequestState::OutputReference{
              outputIndex,
              RowRange{overlapStart - startRow, overlapEnd - startRow}});
      outputSegments_[outputIndex].addRef();
      state.outputRows += overlapRows;
      VELOX_DCHECK(
          requestOptions_.maxRowsPerRequest == 0 ||
              state.outputRows <= requestOptions_.maxRowsPerRequest,
          "Output rows {} exceeds maxRowsPerRequest {} for request {}",
          state.outputRows,
          requestOptions_.maxRowsPerRequest,
          requestIdx);
    }
  } else {
    // With filter: outputRows <= readRows. Each request in the segment
    // gets the filtered output. Apply truncation if
    // requestOptions_.maxRowsPerRequest is set.
    NIMBLE_CHECK_LE(outputRows, readRows);

    for (vector_size_t requestIdx : segment.requestIndices) {
      auto& state = requestStates_[requestIdx];

      // Calculate how many rows to add, respecting the limit.
      auto rowsToAdd = outputRows;
      if (requestOptions_.maxRowsPerRequest > 0) {
        if (requestOptions_.maxRowsPerRequest == state.outputRows) {
          continue;
        }
        const auto remainingRows =
            requestOptions_.maxRowsPerRequest - state.outputRows;
        if (outputRows >= static_cast<vector_size_t>(remainingRows)) {
          rowsToAdd = remainingRows;
          removeRequestFromSubsequentStripes(requestIdx, stripeIndex_ + 1);
        }
      }

      state.outputRefs.emplace_back(
          RequestState::OutputReference{
              outputIndex, RowRange{0, static_cast<uint32_t>(rowsToAdd)}});
      outputSegments_[outputIndex].addRef();
      state.outputRows += rowsToAdd;
    }
  }
  updatePendingStripes(segment);
}

void SelectiveNimbleIndexReader::updatePendingStripes(
    const ReadSegment& segment) {
  for (vector_size_t requestIdx : segment.requestIndices) {
    const auto& stripeRange = requestStates_[requestIdx].stripeRowRange;
    if (segment.rowRange.endRow >= stripeRange.endRow) {
      --requestStates_[requestIdx].pendingStripes;
    }
  }
}

void SelectiveNimbleIndexReader::updateReadyOutputRequests() {
  for (auto i = lastReadyOutputRequest_ + 1;
       i < static_cast<vector_size_t>(numRequests_);
       ++i) {
    if (requestStates_[i].pendingStripes != 0) {
      break;
    }
    lastReadyOutputRequest_ = i;
    readyOutputRows_ += requestStates_[i].outputRows;
    // Skip empty output request.
    if (requestStates_[i].empty() && i == nextOutputRequest_) {
      ++nextOutputRequest_;
    }
  }
}

std::unique_ptr<connector::IndexSource::Result>
SelectiveNimbleIndexReader::produceOutput() {
  if (readyOutputRows_ == 0) {
    NIMBLE_CHECK_EQ(stripeIndex_, stripes_.size());
    reset();
    return nullptr;
  }

  NIMBLE_CHECK_LE(nextOutputRequest_, lastReadyOutputRequest_);

  // Count total output rows from all ready requests.
  vector_size_t totalOutputRows = 0;
  for (auto i = nextOutputRequest_; i <= lastReadyOutputRequest_; ++i) {
    totalOutputRows += requestStates_[i].outputRows;
  }
  NIMBLE_CHECK_EQ(totalOutputRows, readyOutputRows_);

  // Allocate output buffers for all ready requests.
  RowVectorPtr output = BaseVector::create<RowVector>(
      outputType_, totalOutputRows, readerBase_->pool());
  auto inputHits = AlignedBuffer::allocate<vector_size_t>(
      totalOutputRows, readerBase_->pool());
  auto* rawInputHits = inputHits->asMutable<vector_size_t>();

  // Build output for all ready requests. Collects the rows that each output
  // chunk gives, indexed like 'outputSegments_', so that one copyRanges() call
  // per chunk grows the nested children of 'output' once instead of once per
  // request.
  std::vector<std::vector<BaseVector::CopyRange>> chunkRanges(
      outputSegments_.size());
  vector_size_t outputOffset = 0;
  for (auto requestIdx = nextOutputRequest_;
       requestIdx <= lastReadyOutputRequest_;
       ++requestIdx) {
    const auto& state = requestStates_[requestIdx];
    if (state.empty()) {
      continue;
    }

    for (const auto& ref : state.outputRefs) {
      const auto numRows = static_cast<vector_size_t>(
          ref.rowRange.endRow - ref.rowRange.startRow);
      chunkRanges[ref.chunkIndex].push_back({
          static_cast<vector_size_t>(ref.rowRange.startRow),
          outputOffset,
          numRows,
      });

      // Fill inputHits with the request index for each output row.
      std::fill(
          rawInputHits + outputOffset,
          rawInputHits + outputOffset + numRows,
          requestIdx);

      outputOffset += numRows;
    }
  }
  NIMBLE_CHECK_EQ(outputOffset, totalOutputRows);

  for (size_t chunkIndex = 0; chunkIndex < chunkRanges.size(); ++chunkIndex) {
    const auto& ranges = chunkRanges[chunkIndex];
    if (ranges.empty()) {
      continue;
    }
    auto& chunk = outputSegments_[chunkIndex];
    output->copyRanges(chunk.data.get(), ranges);
    for (size_t i = 0; i < ranges.size(); ++i) {
      chunk.dropRef();
    }
  }

  nextOutputRequest_ = lastReadyOutputRequest_ + 1;
  readyOutputRows_ = 0;
  return std::make_unique<connector::IndexSource::Result>(
      std::move(inputHits), std::move(output));
}

void SelectiveNimbleIndexReader::removeRequestFromSubsequentStripes(
    velox::vector_size_t requestIdx,
    size_t startStripeIdx) {
  auto& state = requestStates_[requestIdx];
  // We must have at least one pending stripe (the current stripe) that will
  // be processed. We only remove from subsequent stripes.
  NIMBLE_CHECK_GE(state.pendingStripes, 1);
  for (size_t i = startStripeIdx;
       i < stripes_.size() && state.pendingStripes > 1;
       ++i) {
    const auto stripe = stripes_[i];
    auto& requests = stripeToRequests_[stripe];
    auto it = std::find(requests.begin(), requests.end(), requestIdx);
    NIMBLE_CHECK(
        it != requests.end(),
        "Request {} must exist in stripe {} as stripes are contiguous",
        requestIdx,
        stripe);
    requests.erase(it);
    state.decPendingStripes();
  }
}

void SelectiveNimbleIndexReader::reset() {
  numRequests_ = 0;
  requestOptions_ = {};
  encodedKeyBounds_.clear();
  stripes_.clear();
  stripeToRequests_.clear();
  stripeIndex_ = 0;
  stripeLoaded_ = false;
  readSegments_.clear();
  readSegmentIndex_ = 0;
  requestStates_.clear();
  outputSegments_.clear();
  nextOutputRequest_ = 0;
  lastReadyOutputRequest_ = -1;
  readyOutputRows_ = 0;
  columnReader_.reset();
  viewRequestRows_.clear();
  nextViewRequest_ = 0;
  lastViewRequest_ = -1;
}

folly::F14FastMap<std::string, velox::RuntimeMetric>
SelectiveNimbleIndexReader::stats() const {
  folly::F14FastMap<std::string, velox::RuntimeMetric> result;
  // Only emit metrics that received at least one addValue() call.
  // Pre-initialized timing entries that were never written are skipped.
  for (const auto& [name, metric] : stats_) {
    if (metric.count > 0) {
      result.emplace(name, metric);
    }
  }
  if (!loadedStripes_.empty()) {
    result[std::string(
        dwio::common::IndexReader::kNumIndexDistinctStripesLoaded)] =
        RuntimeMetric(static_cast<int64_t>(loadedStripes_.size()));
  }
  if (const auto numReusedKeyNodes = flatMapKeyNodePool_.numReusedKeyNodes();
      numReusedKeyNodes > 0) {
    result[std::string(kNumReusedFlatMapKeyNodes)] =
        RuntimeMetric(static_cast<int64_t>(numReusedKeyNodes));
  }
  return result;
}

void SelectiveNimbleIndexReader::initEncodingViews() {
  if (!options_.nimbleIndexLookupEncodingView()) {
    return;
  }
  const auto& tablet = readerBase_->tablet();

  // StreamReader returns top-level null rows, which lookups do not, and binds
  // no file or external dictionaries.
  bool eligible = !hasFilters_ && !tablet.properties().hasTopLevelNulls() &&
      !tablet.hasStripeDictionaries() &&
      !tablet.hasFileOrExternalDictionaries();

  // Projects each column that lookups read under its output name. Matches the
  // output columns to the file by name in fileSchema(), whose names can differ
  // from those of nimbleSchema(), and takes the column of nimbleSchema() at
  // the same position.
  const auto& nimbleSchema = readerBase_->nimbleSchema()->asRow();
  const auto& fileType = readerBase_->fileSchema();
  const auto& scanSpec = *options_.scanSpec();
  std::vector<std::string> names;
  std::vector<std::shared_ptr<const facebook::nimble::Type>> children;
  std::vector<TypePtr> requestedTypes;
  std::vector<ViewColumn> columns(outputType_->size());
  StreamReader::Options readerOptions;
  for (size_t i = 0; eligible && i < outputType_->size(); ++i) {
    const auto& name = outputType_->nameOf(i);
    const auto* columnSpec = scanSpec.childByName(name);
    if (columnSpec != nullptr && columnSpec->isConstant()) {
      columns[i].constantValue = columnSpec->constantValue();
      continue;
    }

    // StreamReader does not read HybridFlatMaps.
    const auto fileIndex = fileType->getChildIdxIfExists(name);
    if (columnSpec == nullptr || !returnsFileValue(*columnSpec) ||
        !fileIndex.has_value() ||
        hasHybridFlatMap(*nimbleSchema.childAt(fileIndex.value()))) {
      eligible = false;
      break;
    }
    const auto& fileColumn = nimbleSchema.childAt(fileIndex.value());
    const auto& fileColumnType = fileType->childAt(fileIndex.value());
    const auto& outputColumnType = outputType_->childAt(i);
    std::shared_ptr<const facebook::nimble::Type> projectedColumn;
    TypePtr requestedType = outputColumnType;
    if (columnSpec->isFlatMapAsStruct()) {
      // Reads the requested keys only, as a struct of the values of the map.
      if (fileColumn->isFlatMap() &&
          isStructOfMapValues(*outputColumnType, *fileColumnType)) {
        projectedColumn = pruneFlatMap(
            fileColumn->asFlatMap(),
            outputColumnType->asRow(),
            *columnSpec,
            columns[i].structFields);
      }
      requestedType = fileColumnType;
      readerOptions.readFlatMapFieldAsStruct.insert(name);
    } else if (sameShape(*outputColumnType, *fileColumnType)) {
      if (fileColumn->isFlatMap()) {
        projectedColumn = pruneFlatMapKeys(
            fileColumn, fileColumnType->asMap().keyType()->kind(), *columnSpec);
      } else if (returnsWholeFileValue(*columnSpec)) {
        projectedColumn = fileColumn;
      }
    }
    if (projectedColumn == nullptr) {
      eligible = false;
      break;
    }
    columns[i].readerColumn = names.size();
    names.emplace_back(name);
    children.emplace_back(std::move(projectedColumn));
    requestedTypes.emplace_back(std::move(requestedType));
  }
  if (!eligible || names.empty()) {
    addStat(kNumEncodingViewIneligibleReaders, 1);
    return;
  }

  readerOptions.requestedType = ROW(names, std::move(requestedTypes));
  auto projectedType = std::make_shared<const facebook::nimble::RowType>(
      nimbleSchema.nullsDescriptor(), std::move(names), std::move(children));
  try {
    streamReader_ = std::make_unique<StreamReader>(
        projectedType, readerBase_->pool(), std::move(readerOptions));
  } catch (const NimbleException& e) {
    VLOG(1) << "Index lookups read through column readers: " << e.what();
    addStat(kNumEncodingViewIneligibleReaders, 1);
    return;
  }
  viewStreamIds_ =
      projectionStreamOffsets(*projectedType, /*stringStreams=*/nullptr);
  viewColumns_ = std::move(columns);
}

std::unique_ptr<connector::IndexSource::Result>
SelectiveNimbleIndexReader::nextWithEncodingViews(vector_size_t maxOutputRows) {
  // Returns whole requests until their rows reach maxOutputRows, as the column
  // reader path does.
  const auto firstRequest = nextViewRequest_;
  auto endRequest = firstRequest;
  vector_size_t numOutputRows{0};
  while (endRequest <= lastViewRequest_ &&
         (numOutputRows == 0 || numOutputRows < maxOutputRows)) {
    numOutputRows += viewRequestRows_[endRequest];
    ++endRequest;
  }
  if (numOutputRows == 0) {
    nextViewRequest_ = static_cast<vector_size_t>(numRequests_);
    return nullptr;
  }

  // Lays out the rows of the requests of the batch in request order.
  const auto numBatchRequests = endRequest - firstRequest;
  std::vector<vector_size_t> requestOffsets(numBatchRequests + 1, 0);
  for (vector_size_t i = 0; i < numBatchRequests; ++i) {
    requestOffsets[i + 1] =
        requestOffsets[i] + viewRequestRows_[firstRequest + i];
  }
  std::vector<vector_size_t> requestRowsRead(numBatchRequests, 0);

  // A source row range of a stripe and where its rows go in the output.
  struct Piece {
    RowRange source;
    vector_size_t target;
  };
  std::vector<Piece> pieces;
  std::vector<Piece> laterPieces;
  std::vector<RowRange> sourceRanges;
  std::vector<BaseVector::CopyRange> outputRanges;
  VectorPtr output = BaseVector::create(
      streamReader_->outputType(), numOutputRows, readerBase_->pool());
  try {
    for (const auto stripe : stripes_) {
      const auto it = stripeToRequests_.find(stripe);
      if (it == stripeToRequests_.end()) {
        continue;
      }
      pieces.clear();
      for (const auto requestIdx : it->second) {
        if (requestIdx < firstRequest || requestIdx >= endRequest) {
          continue;
        }
        const auto batchIndex = requestIdx - firstRequest;
        const auto remainingRows =
            viewRequestRows_[requestIdx] - requestRowsRead[batchIndex];
        auto range =
            stripeRowRange(stripe, requestStates_[requestIdx].rowRange);
        if (range.empty() || remainingRows == 0) {
          continue;
        }
        range.endRow = range.startRow +
            std::min(range.numRows(), static_cast<uint32_t>(remainingRows));
        pieces.push_back(
            {range, requestOffsets[batchIndex] + requestRowsRead[batchIndex]});
        requestRowsRead[batchIndex] +=
            static_cast<vector_size_t>(range.numRows());
      }
      if (pieces.empty()) {
        continue;
      }
      bindEncodingViewStripe(stripe);
      addStat(kNumEncodingViewStripes, 1);

      // Reads the pieces in source order. Each read takes disjoint source
      // ranges, so a piece that overlaps the last one of a read, as duplicate
      // keys do, waits for the next read.
      std::sort(pieces.begin(), pieces.end(), [](const auto& a, const auto& b) {
        return a.source.startRow < b.source.startRow;
      });
      CpuWallTiming timing;
      {
        CpuWallTimer timer(timing);
        while (!pieces.empty()) {
          sourceRanges.clear();
          outputRanges.clear();
          laterPieces.clear();
          vector_size_t numSourceRows{0};
          for (const auto& piece : pieces) {
            if (!sourceRanges.empty() &&
                piece.source.startRow < sourceRanges.back().endRow) {
              laterPieces.push_back(piece);
              continue;
            }
            const auto numRows =
                static_cast<vector_size_t>(piece.source.numRows());

            // Extends the last range when the piece continues it in both the
            // source and the output.
            if (!sourceRanges.empty() &&
                piece.source.startRow == sourceRanges.back().endRow &&
                piece.target ==
                    outputRanges.back().targetIndex +
                        outputRanges.back().count) {
              sourceRanges.back().endRow = piece.source.endRow;
              outputRanges.back().count += numRows;
            } else {
              sourceRanges.push_back(piece.source);
              outputRanges.push_back({numSourceRows, piece.target, numRows});
            }
            numSourceRows += numRows;
          }
          streamReader_->read(sourceRanges, outputRanges, output);
          addStat(
              dwio::common::IndexReader::kNumIndexLookupReadSegments,
              sourceRanges.size());
          pieces.swap(laterPieces);
        }
      }
      addStat(
          dwio::common::IndexReader::kIndexDataDecodeWallNanos,
          timing.wallNanos);
      addStat(
          dwio::common::IndexReader::kIndexDataDecodeCpuNanos, timing.cpuNanos);
    }
  } catch (const NimbleUserError& e) {
    if (e.errorCode() != error_code::NotSupported) {
      throw;
    }
    VLOG(1) << "Index lookups switch to column readers: " << e.what();
    fallBackToColumnReaders(firstRequest);
    return next(maxOutputRows);
  }

  auto inputHits = AlignedBuffer::allocate<vector_size_t>(
      numOutputRows, readerBase_->pool());
  auto* rawInputHits = inputHits->asMutable<vector_size_t>();
  for (vector_size_t i = 0; i < numBatchRequests; ++i) {
    NIMBLE_CHECK_EQ(
        requestRowsRead[i],
        viewRequestRows_[firstRequest + i],
        "Encoding views must read every row of a request");
    std::fill(
        rawInputHits + requestOffsets[i],
        rawInputHits + requestOffsets[i + 1],
        firstRequest + i);
  }
  nextViewRequest_ = endRequest;
  return std::make_unique<connector::IndexSource::Result>(
      std::move(inputHits), alignEncodingViewOutput(output));
}

void SelectiveNimbleIndexReader::bindEncodingViewStripe(uint32_t stripe) {
  if (viewBoundStripe_ == stripe) {
    return;
  }

  // Releases the views before the bytes they point into.
  streamReader_->reset();
  viewBoundStripe_.reset();
  viewStreamInputs_.clear();
  viewStreamCopies_.clear();
  addStat(dwio::common::RowReader::kNumStripeLoads, 1);
  loadedStripes_.insert(stripe);

  CpuWallTiming timing;
  {
    CpuWallTimer timer(timing);
    streams_.setStripe(static_cast<int>(stripe));
    viewStreamInputs_.resize(viewStreamIds_.size());
    for (size_t i = 0; i < viewStreamIds_.size(); ++i) {
      viewStreamInputs_[i] =
          streams_.enqueue(static_cast<int>(viewStreamIds_[i]));
    }
    streams_.load();
    std::vector<std::string_view> streams(viewStreamIds_.size());
    for (size_t i = 0; i < viewStreamIds_.size(); ++i) {
      streams[i] = streamBytes(
          viewStreamInputs_[i].get(), readerBase_->pool(), viewStreamCopies_);
    }
    streamReader_->setStreams(
        streams,
        /*streamBufferHolders=*/{},
        /*alphabets=*/{},
        encodingFactory_->options());
  }
  viewBoundStripe_ = stripe;
  addStat(
      dwio::common::IndexReader::kIndexStripeLoadWallNanos, timing.wallNanos);
  addStat(dwio::common::IndexReader::kIndexStripeLoadCpuNanos, timing.cpuNanos);
}

RowVectorPtr SelectiveNimbleIndexReader::alignEncodingViewOutput(
    const VectorPtr& output) const {
  auto* pool = readerBase_->pool();
  const auto* row = output->asChecked<RowVector>();
  const auto size = row->size();
  std::vector<VectorPtr> children(outputType_->size());
  for (size_t i = 0; i < outputType_->size(); ++i) {
    const auto& column = viewColumns_[i];
    const auto& type = outputType_->childAt(i);
    if (!column.readerColumn.has_value()) {
      children[i] = BaseVector::wrapInConstant(size, 0, column.constantValue);
      continue;
    }
    auto child = row->childAt(column.readerColumn.value());
    if (!column.structFields.empty()) {
      // Takes the fields of the struct in output order, with a null field for
      // each key that the reader does not read.
      const auto* fields = child->asChecked<RowVector>();
      const auto& fieldTypes = type->asRow();
      std::vector<VectorPtr> outputFields(column.structFields.size());
      for (size_t field = 0; field < column.structFields.size(); ++field) {
        const auto& index = column.structFields[field];
        outputFields[field] = index.has_value()
            ? fields->childAt(index.value())
            : BaseVector::createNullConstant(
                  fieldTypes.childAt(field), size, pool);
      }
      child = std::make_shared<RowVector>(
          pool, type, fields->nulls(), size, std::move(outputFields));
    }
    children[i] = std::move(child);
  }
  return std::make_shared<RowVector>(
      pool, outputType_, row->nulls(), size, std::move(children));
}

void SelectiveNimbleIndexReader::fallBackToColumnReaders(
    vector_size_t firstRequest) {
  addStat(kNumEncodingViewFallbacks, 1);

  // Releases the views before the bytes they point into.
  streamReader_.reset();
  viewBoundStripe_.reset();
  viewStreamInputs_.clear();
  viewStreamCopies_.clear();
  viewStreamIds_.clear();
  viewColumns_.clear();
  viewRequestRows_.clear();

  // The requests before 'firstRequest' are returned, so the column readers
  // read the stripes of the others only.
  planRequestStripes(firstRequest);
  stripeIndex_ = 0;
  stripeLoaded_ = false;
  readSegments_.clear();
  readSegmentIndex_ = 0;
  outputSegments_.clear();
  nextOutputRequest_ = firstRequest;
  lastReadyOutputRequest_ = firstRequest - 1;
  readyOutputRows_ = 0;
}

} // namespace facebook::nimble
