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

#include <numeric>

#include <folly/container/F14Set.h>
#include <folly/hash/Hash.h>

#include "velox/vector/FlatMapVector.h"

#include "velox/common/base/RuntimeMetrics.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/SimpleVector.h"

namespace facebook::velox {
namespace {

// Up to # of elements to show as debug string for `toString()`.
constexpr vector_size_t kToStringMaxFlatMapElements = 5;
constexpr std::string_view kToStringDelimiter{", "};

} // namespace

FlatMapVector::FlatMapVector(
    velox::memory::MemoryPool* pool,
    const TypePtr& type,
    BufferPtr nulls,
    vector_size_t length,
    VectorPtr distinctKeys,
    std::vector<VectorPtr> mapValues,
    std::vector<BufferPtr> inMaps,
    std::optional<vector_size_t> nullCount,
    bool sortedKeys)
    : BaseVector(
          pool,
          type,
          VectorEncoding::Simple::FLAT_MAP,
          std::move(nulls),
          length,
          std::nullopt,
          nullCount),
      mapValues_(std::move(mapValues)),
      inMaps_(std::move(inMaps)),
      sortedKeys_(sortedKeys) {
  VELOX_CHECK(type->isMap(), "FlatMapVector requires a MAP type.");
  distinctKeys_ = BaseVector::getOrCreateEmpty(
      std::move(distinctKeys), type->childAt(0), pool);
  setDistinctKeysImpl(distinctKeys_);

  VELOX_CHECK_EQ(
      numDistinctKeys(),
      mapValues_.size(),
      "Wrong number of map value vectors.");
  VELOX_CHECK_LE(
      inMaps_.size(), numDistinctKeys(), "Wrong number of in map buffers.");
  for (const auto& inMap : inMaps_) {
    VELOX_DCHECK_BUFFER_ALIGNED(inMap, bool);
  }
}

void FlatMapVector::setDistinctKeys(VectorPtr distinctKeys, bool sortedKeys) {
  setDistinctKeysImpl(std::move(distinctKeys));
  mapValues_.resize(numDistinctKeys());
  inMaps_.clear();
  sortedKeys_ = sortedKeys;
}

void FlatMapVector::setDistinctKeysImpl(VectorPtr distinctKeys) {
  VELOX_CHECK(distinctKeys != nullptr);
  VELOX_CHECK(
      *distinctKeys->type() == *keyType(),
      "Unexpected key type: {}",
      distinctKeys->type()->toString());

  distinctKeys_ = std::move(distinctKeys);
  keyIndex_ = std::make_shared<folly::DelayedInit<detail::FlatMapKeyIndex>>();
}

void FlatMapVector::shareKeyIndex(const FlatMapVector& other) {
  if (distinctKeys_ == other.distinctKeys_) {
    keyIndex_ = other.keyIndex_;
  }
}

bool FlatMapVector::testingSharesKeyIndex(const FlatMapVector& other) const {
  return keyIndex_ == other.keyIndex_;
}

const detail::FlatMapKeyIndex& FlatMapVector::keyIndex() const {
  return keyIndex_->try_emplace_with(
      [this] { return detail::FlatMapKeyIndex(*distinctKeys_); });
}

void FlatMapVector::ensureWritableKeyIndex() {
  if (keyIndex_.use_count() == 1) {
    return;
  }
  auto index = std::make_shared<folly::DelayedInit<detail::FlatMapKeyIndex>>();
  if (keyIndex_->has_value()) {
    index->try_emplace(keyIndex_->value());
  }
  keyIndex_ = std::move(index);
}

void FlatMapVector::appendDistinctKey(
    const VectorPtr& sourceDistinctKeys,
    column_index_t sourceChannel) {
  ensureWritableKeyIndex();
  const vector_size_t targetChannel = distinctKeys_->size();

  distinctKeys_->resize(targetChannel + 1);
  distinctKeys_->copy(
      sourceDistinctKeys.get(), targetChannel, sourceChannel, 1);
  mapValues_.resize(distinctKeys_->size());

  // An index that is not built yet picks up the new key when it is built.
  if (keyIndex_->has_value()) {
    keyIndex_->value().appendLast(*distinctKeys_);
  }
  sortedKeys_ = false;
}

std::optional<column_index_t> FlatMapVector::getKeyChannel(
    int32_t scalarValue) const {
  return keyIndex().find(*distinctKeys_, scalarValue);
}

std::optional<column_index_t> FlatMapVector::getKeyChannel(
    int64_t scalarValue) const {
  return keyIndex().find(*distinctKeys_, scalarValue);
}

std::optional<column_index_t> FlatMapVector::getKeyChannel(
    StringView scalarValue) const {
  return keyIndex().find(*distinctKeys_, scalarValue);
}

std::optional<column_index_t> FlatMapVector::getKeyChannel(
    const VectorPtr& keysVector,
    vector_size_t index) const {
  return keyIndex().find(*distinctKeys_, *keysVector, index);
}

namespace {

// Returns the channel of a constant key in every selected row, or kNoChannel
// when the key is null or the flat map does not have it. 'lookUp(index)' looks
// up the key at 'index' of the decoded base in the distinct keys.
template <typename TLookUp>
std::vector<column_index_t> getConstantKeyChannels(
    const SelectivityVector& rows,
    const DecodedVector& keys,
    const TLookUp& lookUp) {
  std::vector<column_index_t> channels(rows.end(), FlatMapVector::kNoChannel);
  if (!rows.hasSelections() || keys.isNullAt(rows.begin())) {
    return channels;
  }
  if (const auto channel = lookUp(keys.index(rows.begin()))) {
    rows.applyToSelected(
        [&](vector_size_t row) { channels[row] = channel.value(); });
  }
  return channels;
}

// Returns the channel of each selected row's key, or kNoChannel.
// 'keyIndex(row)' maps a row to its index in the decoded base and
// 'isNullAt(row)' tells whether its key is null. Both are inlined, so each
// combination compiles to a loop without per-row checks of the mapping or
// of the nulls.
template <typename TLookUp, typename TKeyIndex, typename TIsNullAt>
std::vector<column_index_t> getKeyChannelsLoop(
    const SelectivityVector& rows,
    const TLookUp& lookUp,
    const TKeyIndex& keyIndex,
    const TIsNullAt& isNullAt) {
  std::vector<column_index_t> channels(rows.end(), FlatMapVector::kNoChannel);
  rows.applyToSelected([&](vector_size_t row) {
    if (!isNullAt(row)) {
      channels[row] = lookUp(keyIndex(row)).value_or(FlatMapVector::kNoChannel);
    }
  });
  return channels;
}

// Returns the channel of each selected row's key, or kNoChannel, picking the
// row mapping and the null check once.
template <typename TLookUp>
std::vector<column_index_t> getKeyChannelsImpl(
    const SelectivityVector& rows,
    const DecodedVector& keys,
    const TLookUp& lookUp) {
  if (keys.isConstantMapping()) {
    return getConstantKeyChannels(rows, keys, lookUp);
  }

  // Keys that cannot be null skip the null check.
  auto loop = [&](auto keyIndex) {
    if (keys.mayHaveNulls()) {
      return getKeyChannelsLoop(rows, lookUp, keyIndex, [&](vector_size_t row) {
        return keys.isNullAt(row);
      });
    }
    return getKeyChannelsLoop(
        rows, lookUp, keyIndex, [](vector_size_t) { return false; });
  };

  if (keys.isIdentityMapping()) {
    return loop([](vector_size_t row) { return row; });
  }
  return loop([rawIndices = keys.indices()](vector_size_t row) {
    return rawIndices[row];
  });
}

} // namespace

std::vector<column_index_t> FlatMapVector::getKeyChannels(
    const SelectivityVector& rows,
    const DecodedVector& keys) const {
  // Typed lookups for the key types that have one. Keys with custom comparison
  // take the generic lookup, which compares them the way their type does.
  if (!keys.base()->type()->providesCustomComparison()) {
    switch (keys.base()->typeKind()) { // NOLINT(clang-diagnostic-switch-enum)
      case TypeKind::INTEGER:
        return getKeyChannelsImpl(
            rows,
            keys,
            [&, rawKeys = keys.data<int32_t>()](vector_size_t index) {
              return getKeyChannel(rawKeys[index]);
            });
      case TypeKind::BIGINT:
        return getKeyChannelsImpl(
            rows,
            keys,
            [&, rawKeys = keys.data<int64_t>()](vector_size_t index) {
              return getKeyChannel(rawKeys[index]);
            });
      case TypeKind::VARCHAR:
      case TypeKind::VARBINARY:
        return getKeyChannelsImpl(
            rows,
            keys,
            [&, rawKeys = keys.data<StringView>()](vector_size_t index) {
              return getKeyChannel(rawKeys[index]);
            });
      default:
        break;
    }
  }

  return getKeyChannelsImpl(rows, keys, [&](vector_size_t index) {
    return keyIndex().find(*distinctKeys_, *keys.base(), index);
  });
}

namespace {

// Returns a flat vector with the values of the flat vector `values` and
// `nulls` as its nulls, sharing the buffers of `values`.
template <TypeKind kKind>
VectorPtr
flatWithNulls(const BaseVector& values, BufferPtr nulls, vector_size_t size) {
  using T = typename TypeTraits<kKind>::NativeType;
  const auto& flat = *values.asUnchecked<FlatVector<T>>();
  return std::make_shared<FlatVector<T>>(
      flat.pool(),
      flat.type(),
      std::move(nulls),
      size,
      flat.values(),
      std::vector<BufferPtr>(flat.stringBuffers()));
}

} // namespace

// An in-map bit is set when the row contains the key, the same convention as
// a null bit for a non-null row, so the in-map buffer can serve as nulls.
VectorPtr FlatMapVector::projectChannel(column_index_t channel) const {
  const auto& values = mapValuesAt(channel);
  const auto* rawInMap = rawInMapsAt(channel);
  const auto* rawMapNulls = rawNulls();

  // The key is in every row and no map is null: return the values as they are.
  if (rawInMap == nullptr && rawMapNulls == nullptr) {
    return values;
  }

  // The projection is a view over the values, so new buffers come from their
  // pool.
  auto* pool = values->pool();

  // Nulls for the rows whose map is null or lacks the key. Either buffer
  // serves as is when it is the only source of nulls.
  BufferPtr nulls;
  bool ownsNulls = false;
  if (rawMapNulls == nullptr) {
    nulls = inMapsAt(channel);
  } else if (rawInMap == nullptr) {
    nulls = nulls_;
  } else {
    nulls = allocateNulls(size(), pool);
    bits::andBits(
        nulls->asMutable<uint64_t>(), rawMapNulls, rawInMap, 0, size());
    ownsNulls = true;
  }

  // Flat values: share their buffers in a new flat vector, also keeping their
  // own nulls, which are combined into the buffer above when it is new.
  if (values->isFlatEncoding()) {
    if (values->rawNulls() != nullptr) {
      if (ownsNulls) {
        bits::andBits(
            nulls->asMutable<uint64_t>(), values->rawNulls(), 0, size());
      } else {
        auto combined = allocateNulls(size(), pool);
        bits::andBits(
            combined->asMutable<uint64_t>(),
            values->rawNulls(),
            nulls->as<uint64_t>(),
            0,
            size());
        nulls = std::move(combined);
      }
    }
    return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH_ALL(
        flatWithNulls, values->typeKind(), *values, std::move(nulls), size());
  }

  // Other encodings: wrap the values in a dictionary with these nulls and
  // identity indices.
  BufferPtr indices = allocateIndices(size(), pool);
  auto* rawIndices = indices->asMutable<vector_size_t>();
  std::iota(rawIndices, rawIndices + size(), 0);
  return BaseVector::wrapInDictionary(
      std::move(nulls), std::move(indices), size(), values);
}

vector_size_t FlatMapVector::sizeAt(vector_size_t index) const {
  VELOX_CHECK_LT(index, size());
  vector_size_t size = 0;

  for (vector_size_t i = 0; i < numDistinctKeys(); i++) {
    if (i < inMaps_.size() && inMaps_[i] != nullptr) {
      size += bits::isBitSet(inMaps_[i]->as<uint64_t>(), index);
    } else {
      // By default assume the key exists.
      ++size;
    }
  }
  return size;
}

void FlatMapVector::prepareForReuse() {
  BaseVector::prepareForReuse();

  bool keepKeys = distinctKeys_.use_count() == 1 && keyIndex_.use_count() == 1;
  for (column_index_t channel = 0; keepKeys && channel < mapValues_.size();
       ++channel) {
    keepKeys = BaseVector::recursivelyReusable(mapValues_[channel]) &&
        (channel >= inMaps_.size() || inMaps_[channel] == nullptr ||
         inMaps_[channel]->isMutable());
  }
  if (!keepKeys) {
    setDistinctKeys(BaseVector::create(keyType(), 0, pool_));
    return;
  }

  inMaps_.resize(mapValues_.size());
  for (column_index_t channel = 0; channel < mapValues_.size(); ++channel) {
    auto& inMap = inMaps_[channel];
    if (inMap == nullptr || inMap->capacity() < bits::nbytes(size())) {
      inMap = AlignedBuffer::allocate<bool>(size(), pool_, false);
    } else {
      bits::fillBits(inMap->asMutable<uint64_t>(), 0, size(), false);
    }
    if (mapValues_[channel] != nullptr) {
      BaseVector::prepareForReuse(mapValues_[channel], size());
    }
  }
}

void FlatMapVector::resize(vector_size_t newSize, bool setNotNull) {
  const auto oldSize = size();
  BaseVector::resize(newSize, setNotNull);

  // Resize all the map values vectors.
  for (vector_size_t i = 0; i < numDistinctKeys(); i++) {
    auto& values = mapValues_[i];
    if (values != nullptr) {
      VELOX_CHECK(!values->isLazy(), "Resize on a lazy vector is not allowed.");

      // If we are just reducing the size of the vector, its safe
      // to skip uniqueness check since effectively we are just changing
      // the length.
      if (newSize > oldSize && values->size() < newSize) {
        VELOX_CHECK_EQ(
            values.use_count(), 1, "Resizing shared map values vector");
        values->resize(newSize, setNotNull);
      }
      if (newSize > oldSize && i < inMaps_.size() && inMaps_[i] != nullptr &&
          inMaps_[i]->size() < bits::nbytes(newSize)) {
        VELOX_CHECK(inMaps_[i]->unique(), "Resizing shared in map vector");
        if (!inMaps_[i]->isMutable()) {
          // Can't reallocate an immutable buffer, must create new buffer.
          auto newInMap = AlignedBuffer::allocate<bool>(newSize, pool_, 0);
          memcpy(
              newInMap->asMutable<uint64_t>(),
              inMaps_[i]->as<uint64_t>(),
              bits::nbytes(oldSize));
          inMaps_[i] = std::move(newInMap);
        } else {
          AlignedBuffer::reallocate<bool>(&inMaps_[i], newSize, 0);
        }
      }
    }
  }
}

VectorPtr FlatMapVector::slice(vector_size_t offset, vector_size_t length)
    const {
  std::vector<VectorPtr> mapValues(mapValues_.size());
  for (int i = 0; i < mapValues_.size(); ++i) {
    mapValues[i] = mapValues_[i]->slice(offset, length);
  }

  std::vector<BufferPtr> inMaps(inMaps_.size());
  for (int i = 0; i < inMaps_.size(); ++i) {
    if (inMaps_[i]) {
      inMaps[i] = Buffer::slice<bool>(inMaps_[i], offset, length, pool_);
    }
  }

  auto result = std::make_shared<FlatMapVector>(
      pool_,
      type_,
      sliceNulls(offset, length),
      length,
      distinctKeys_,
      std::move(mapValues),
      std::move(inMaps),
      std::nullopt,
      sortedKeys_);
  result->shareKeyIndex(*this);
  return result;
}

VectorPtr FlatMapVector::testingCopyPreserveEncodings(
    velox::memory::MemoryPool* pool) const {
  std::vector<VectorPtr> copiedMapValues(mapValues_.size());
  std::vector<BufferPtr> copiedInMaps(inMaps_.size());
  std::transform(
      mapValues_.begin(),
      mapValues_.end(),
      copiedMapValues.begin(),
      [&pool](const auto& mapValue) {
        return mapValue->testingCopyPreserveEncodings(pool);
      });

  auto selfPool = pool ? pool : pool_;

  for (auto i = 0; i < inMaps_.size(); ++i) {
    copiedInMaps[i] = AlignedBuffer::copy(selfPool, inMaps_[i]);
  }

  return std::make_shared<FlatMapVector>(
      selfPool,
      type_,
      AlignedBuffer::copy(selfPool, nulls_),
      length_,
      distinctKeys_->testingCopyPreserveEncodings(pool),
      std::move(copiedMapValues),
      std::move(copiedInMaps),
      nullCount_,
      sortedKeys_);
}

std::string FlatMapVector::toString(vector_size_t index) const {
  VELOX_CHECK_LT(index, length_, "Vector index should be less than length.");
  if (isNullAt(index)) {
    return "null";
  }

  vector_size_t size = sizeAt(index);

  if (size == 0) {
    return "<empty>";
  }

  std::stringstream out;
  out << size << " elements {";
  const vector_size_t limitedSize = std::min(size, kToStringMaxFlatMapElements);
  vector_size_t printedElements = 0;

  for (vector_size_t i = 0;
       i < numDistinctKeys() && printedElements < kToStringMaxFlatMapElements;
       ++i) {
    if (!isInMap(i, index)) {
      continue;
    }

    if (printedElements > 0) {
      out << kToStringDelimiter;
    }

    out << distinctKeys_->toString(i) << " => "
        << mapValues_[i]->toString(index);
    ++printedElements;
  }

  if (size > limitedSize) {
    if (limitedSize) {
      out << kToStringDelimiter;
    }
    out << "...";
  }
  out << "}";
  return out.str();
}

bool FlatMapVector::containsNullAt(vector_size_t index) const {
  if (BaseVector::isNullAt(index)) {
    return true;
  }

  // If the key/value pair exists in the map, return true if either the key or
  // value are nulls (mirroring the MapVector behavior).
  for (vector_size_t i = 0; i < numDistinctKeys(); i++) {
    if (isInMap(i, index)) {
      if (distinctKeys_->containsNullAt(i)) {
        return true;
      }

      if (mapValues_[i]->containsNullAt(index)) {
        return true;
      }
    }
  }
  return false;
}

namespace {

uint64_t vectorSize(const BaseVector& vector, uint64_t* totalStringBufferSize) {
  return totalStringBufferSize != nullptr
      ? vector.retainedSize(*totalStringBufferSize)
      : vector.estimateFlatSize();
}

uint64_t sizeOfIfNew(
    const VectorPtr& vector,
    folly::F14FastSet<const BaseVector*>& counted,
    uint64_t* totalStringBufferSize) {
  return counted.insert(vector.get()).second
      ? vectorSize(*vector, totalStringBufferSize)
      : 0;
}

uint64_t valueSize(
    const VectorPtr& vector,
    folly::F14FastSet<const BaseVector*>& counted,
    uint64_t* totalStringBufferSize) {
  if (vector->type()->isPrimitiveType()) {
    return vectorSize(*vector, totalStringBufferSize);
  }
  const auto encoding = vector->encoding();
  const uint64_t nullsSize = vector->nulls() ? vector->nulls()->capacity() : 0;
  uint64_t size{0};
  if (encoding == VectorEncoding::Simple::ARRAY) {
    const auto* array = vector->asUnchecked<ArrayVector>();
    size = nullsSize + array->offsets()->capacity() +
        array->sizes()->capacity() +
        sizeOfIfNew(array->elements(), counted, totalStringBufferSize);
  } else if (encoding == VectorEncoding::Simple::MAP) {
    const auto* map = vector->asUnchecked<MapVector>();
    size = nullsSize + map->offsets()->capacity() + map->sizes()->capacity() +
        sizeOfIfNew(map->mapKeys(), counted, totalStringBufferSize) +
        sizeOfIfNew(map->mapValues(), counted, totalStringBufferSize);
  } else if (encoding == VectorEncoding::Simple::ROW) {
    size = nullsSize;
    for (const auto& child : vector->asUnchecked<RowVector>()->children()) {
      if (child) {
        size += sizeOfIfNew(child, counted, totalStringBufferSize);
      }
    }
  }
  return size;
}

// Sums the sizes of the values of each key.
uint64_t mapValuesSize(
    const std::vector<VectorPtr>& mapValues,
    uint64_t* totalStringBufferSize) {
  folly::F14FastSet<const BaseVector*> counted;
  uint64_t size{0};
  for (const auto& values : mapValues) {
    if (values) {
      size += valueSize(values, counted, totalStringBufferSize);
    }
  }
  return size;
}

} // namespace

uint64_t FlatMapVector::retainedSizeImpl(
    uint64_t& totalStringBufferSize) const {
  auto size = BaseVector::retainedSizeImpl();
  if (distinctKeys_) {
    size += distinctKeys_->retainedSize(totalStringBufferSize);
  }
  size += mapValuesSize(mapValues_, &totalStringBufferSize);
  for (const auto& inMap : inMaps_) {
    if (inMap) {
      size += inMap->capacity();
    }
  }
  return size;
}

uint64_t FlatMapVector::estimateFlatSize() const {
  auto size = BaseVector::retainedSizeImpl();
  if (distinctKeys_) {
    size += distinctKeys_->estimateFlatSize();
  }
  size += mapValuesSize(mapValues_, nullptr);
  for (const auto& inMap : inMaps_) {
    if (inMap) {
      size += inMap->capacity();
    }
  }
  return size;
}

uint64_t FlatMapVector::hashValueAt(vector_size_t index) const {
  if (isNullAt(index)) {
    return BaseVector::kNullHash;
  }

  uint64_t hash = BaseVector::kNullHash;

  for (vector_size_t i = 0; i < numDistinctKeys(); i++) {
    if (isInMap(i, index)) {
      hash = bits::commutativeHashMix(hash, distinctKeys_->hashValueAt(i));
      hash = bits::commutativeHashMix(hash, mapValues_[i]->hashValueAt(index));
    }
  }
  return hash;
}

std::unique_ptr<SimpleVector<uint64_t>> FlatMapVector::hashAll() const {
  // Method not implemented for any complex vectors in ComplexVectors.h also.
  VELOX_NYI();
}

std::vector<vector_size_t> FlatMapVector::sortedKeyIndices(
    vector_size_t index) const {
  std::vector<vector_size_t> indices;
  indices.reserve(numDistinctKeys());

  for (vector_size_t i = 0; i < numDistinctKeys(); i++) {
    if (isInMap(i, index)) {
      indices.push_back(i);
    }
  }

  if (!sortedKeys_ && distinctKeys_) {
    distinctKeys_->sortIndices(indices, CompareFlags());
  }
  return indices;
}

std::optional<int32_t> FlatMapVector::compareToMap(
    const MapVector* otherMap,
    vector_size_t index,
    vector_size_t wrappedOtherIndex,
    CompareFlags flags) const {
  if (keyType()->kind() != otherMap->mapKeys()->typeKind() ||
      valueType()->kind() != otherMap->mapValues()->typeKind()) {
    VELOX_FAIL(
        "Compare of maps of different key/value types: {} and {}",
        BaseVector::toString(),
        otherMap->BaseVector::toString());
  }

  // We first get sorted key indices for both maps.
  auto leftIndices = sortedKeyIndices(index);
  auto rightIndices = otherMap->sortedKeyIndices(wrappedOtherIndex);

  // If equalsOnly and maps have different sizes, we can bail fast.
  if (flags.equalsOnly && leftIndices.size() != rightIndices.size()) {
    int result = leftIndices.size() - rightIndices.size();
    return flags.ascending ? result : result * -1;
  }

  // Compare each key value pair, using the sorted key order.
  auto compareSize = std::min(leftIndices.size(), rightIndices.size());
  bool resultIsIndeterminate = false;

  for (auto i = 0; i < compareSize; ++i) {
    // First compare the keys.
    auto result = distinctKeys_->compare(
        otherMap->mapKeys().get(), leftIndices[i], rightIndices[i], flags);

    // Key mismatch; comparison can stop.
    if (result == kIndeterminate) {
      VELOX_DCHECK(
          flags.equalsOnly,
          "Compare should have thrown when null is encountered in child.");
      resultIsIndeterminate = true;
    } else if (result.value() != 0) {
      return result;
    }
    // If keys are same, compare values.
    else {
      auto valueResult = mapValues_[leftIndices[i]]->compare(
          otherMap->mapValues().get(), index, rightIndices[i], flags);

      // If value mismatch, comparison can also stop.
      if (valueResult == kIndeterminate) {
        VELOX_DCHECK(
            flags.equalsOnly,
            "Compare should have thrown when null is encountered in child.");
        resultIsIndeterminate = true;
      } else if (valueResult.value() != 0) {
        return valueResult;
      }
    }
  }

  if (resultIsIndeterminate) {
    return kIndeterminate;
  }

  // If one map was smaller than the other.
  int result = leftIndices.size() - rightIndices.size();
  return flags.ascending ? result : result * -1;
}

std::optional<int32_t> FlatMapVector::compareToFlatMap(
    const FlatMapVector* otherFlatMap,
    vector_size_t index,
    vector_size_t wrappedOtherIndex,
    CompareFlags flags) const {
  if (keyType()->kind() != otherFlatMap->keyType()->kind() ||
      valueType()->kind() != otherFlatMap->valueType()->kind()) {
    VELOX_FAIL(
        "Compare of maps of different key/value types: {} and {}",
        BaseVector::toString(),
        otherFlatMap->BaseVector::toString());
  }

  // We first get sorted key indices for both maps.
  auto leftIndices = sortedKeyIndices(index);
  auto rightIndices = otherFlatMap->sortedKeyIndices(wrappedOtherIndex);

  // If equalsOnly and maps have different sizes, we can bail fast.
  if (flags.equalsOnly && leftIndices.size() != rightIndices.size()) {
    int result = leftIndices.size() - rightIndices.size();
    return flags.ascending ? result : result * -1;
  }

  // Compare each key value pair, using the sorted key order.
  auto compareSize = std::min(leftIndices.size(), rightIndices.size());
  bool resultIsIndeterminate = false;

  for (auto i = 0; i < compareSize; ++i) {
    // First compare the keys.
    auto result = distinctKeys_->compare(
        otherFlatMap->distinctKeys_.get(),
        leftIndices[i],
        rightIndices[i],
        flags);

    // Key mismatch; comparison can stop.
    if (result == kIndeterminate) {
      VELOX_DCHECK(
          flags.equalsOnly,
          "Compare should have thrown when null is encountered in child.");
      resultIsIndeterminate = true;
    } else if (result.value() != 0) {
      return result;
    }
    // If keys are same, compare values.
    else {
      auto valueResult = mapValues_[leftIndices[i]]->compare(
          otherFlatMap->mapValues_[rightIndices[i]].get(),
          index,
          wrappedOtherIndex,
          flags);

      // If value mismatch, comparison can also stop.
      if (valueResult == kIndeterminate) {
        VELOX_DCHECK(
            flags.equalsOnly,
            "Compare should have thrown when null is encountered in child.");
        resultIsIndeterminate = true;
      } else if (valueResult.value() != 0) {
        return valueResult;
      }
    }
  }

  if (resultIsIndeterminate) {
    return kIndeterminate;
  }

  // If one map was smaller than the other.
  int result = leftIndices.size() - rightIndices.size();
  return flags.ascending ? result : result * -1;
}

// This function's logic is largely based on MapVector::compare().
std::optional<int32_t> FlatMapVector::compare(
    const BaseVector* other,
    vector_size_t index,
    vector_size_t otherIndex,
    CompareFlags flags) const {
  VELOX_CHECK(
      flags.nullAsValue() || flags.equalsOnly, "Map is not orderable type");

  // If maps are null.
  bool isNull = isNullAt(index);
  bool otherNull = other->isNullAt(otherIndex);
  if (isNull || otherNull) {
    return BaseVector::compareNulls(isNull, otherNull, flags);
  }

  // Validate we have compatible map types for comparison.
  auto otherValue = other->wrappedVector();
  auto wrappedOtherIndex = other->wrappedIndex(otherIndex);

  if (otherValue->encoding() == VectorEncoding::Simple::FLAT_MAP) {
    return compareToFlatMap(
        otherValue->as<FlatMapVector>(), index, wrappedOtherIndex, flags);
  } else if (otherValue->encoding() == VectorEncoding::Simple::MAP) {
    return compareToMap(
        otherValue->as<MapVector>(), index, wrappedOtherIndex, flags);
  } else {
    VELOX_FAIL(
        "Compare of FLAT_MAP and non-MAP: {} and {}",
        BaseVector::toString(),
        otherValue->BaseVector::toString());
  }
}

void FlatMapVector::copyInMapRanges(
    column_index_t targetChannel,
    const uint64_t* sourceInMaps,
    const folly::Range<const BaseVector::CopyRange*>& ranges) {
  // This means that the key being copied exists in all maps from both source
  // and target; nothing to update.
  if (sourceInMaps == nullptr && rawInMapsAt(targetChannel) == nullptr) {
    return;
  }

  auto* targetInMaps = ensureInMapAt(targetChannel);

  // If there is source in map, we need to copy the buffer range regions from
  // it.
  if (sourceInMaps != nullptr) {
    applyToEachRange(
        ranges,
        [targetInMaps, sourceInMaps](
            auto targetIndex, auto sourceIndex, auto count) {
          bits::copyBits(
              sourceInMaps, sourceIndex, targetInMaps, targetIndex, count);
        });
  }
  // If the buffer doesn't exist, it means the key is available on every row. In
  // such case we just need to set the right ranges.
  else {
    applyToEachRange(
        ranges,
        [targetInMaps](auto targetIndex, auto /* sourceIndex */, auto count) {
          bits::fillBits(targetInMaps, targetIndex, targetIndex + count, true);
        });
  }
}

uint64_t* FlatMapVector::ensureInMapAt(column_index_t channel) {
  auto& inMap = inMapsAt(channel, /*resize=*/true);
  if (inMap == nullptr) {
    inMap = AlignedBuffer::allocate<bool>(size(), pool(), true);
  } else if (!inMap->isMutable()) {
    inMap = AlignedBuffer::copy(pool(), inMap);
  }
  return inMap->asMutable<uint64_t>();
}

bool FlatMapVector::mergeChannels(
    const SelectivityVector& rows,
    const VectorPtr& values,
    BufferPtr inMap,
    bool isShared,
    vector_size_t size,
    memory::MemoryPool* pool,
    bool throwOnDuplicateKeys,
    const BaseVector& keys,
    vector_size_t keyIndex,
    VectorPtr& resultValues,
    BufferPtr& resultInMap) {
  SelectivityVector keyRows(rows);
  if (inMap != nullptr) {
    keyRows.deselectNulls(inMap->as<uint64_t>(), rows.begin(), rows.end());
  }
  SelectivityVector resultKeyRows(rows);
  if (resultInMap != nullptr) {
    resultKeyRows.deselectNulls(
        resultInMap->as<uint64_t>(), rows.begin(), rows.end());
  }
  if (throwOnDuplicateKeys &&
      bits::hasIntersection(
          keyRows.asRange().bits(),
          resultKeyRows.asRange().bits(),
          rows.begin(),
          rows.end())) {
    VELOX_USER_FAIL("Duplicate map key was found: {}", keys.toString(keyIndex));
  }

  // When the later channel holds the key in every row the earlier one does,
  // its values win in all of them, so the merged channel shares them instead.
  if (bits::isSubset(
          resultKeyRows.asRange().bits(),
          keyRows.asRange().bits(),
          rows.begin(),
          rows.end())) {
    resultValues = values;
    resultInMap = std::move(inMap);
    return true;
  }

  if (isShared) {
    auto mergedInMap = AlignedBuffer::allocate<bool>(size, pool, false);
    bits::copyBits(
        resultKeyRows.asRange().bits(),
        0,
        mergedInMap->asMutable<uint64_t>(),
        0,
        rows.end());
    resultKeyRows.deselect(keyRows);
    auto mergedValues = BaseVector::create(resultValues->type(), size, pool);
    mergedValues->copy(resultValues.get(), resultKeyRows, nullptr);
    resultValues = std::move(mergedValues);
    resultInMap = std::move(mergedInMap);
  }
  resultValues->copy(values.get(), keyRows, nullptr);
  bits::orBits(
      resultInMap->asMutable<uint64_t>(),
      keyRows.asRange().bits(),
      rows.begin(),
      rows.end());
  return false;
}

void FlatMapVector::copyRanges(
    const BaseVector* source,
    const folly::Range<const CopyRange*>& ranges) {
  if (ranges.empty()) {
    return;
  }

  source = source->loadedVector();

  // An UNKNOWN or null constant source may have no map under it, so check for
  // it first.
  if (detail::isAllNullVector(*source)) {
    setNulls(mutableRawNulls(), ranges, true);
    return;
  }

  switch (source->wrappedVector()->encoding()) {
    case VectorEncoding::Simple::MAP:
      copyMapRanges(source, ranges);
      return;
    case VectorEncoding::Simple::FLAT_MAP:
      if (const auto* sourceFlatMap = source->as<FlatMapVector>()) {
        copyFlatMapRanges(sourceFlatMap, ranges);
      } else {
        copyWrappedFlatMapRanges(source, ranges);
      }
      return;
    default:
      VELOX_FAIL(
          "FlatMapVector::copyRanges expects a map source, got {}.",
          source->toString());
  }
}

void FlatMapVector::copyWrappedFlatMapRanges(
    const BaseVector* source,
    const folly::Range<const CopyRange*>& ranges) {
  // Translate the rows of the wrapper into rows of the flat map under it.
  std::vector<CopyRange> leafRanges;
  applyToEachRow(ranges, [&](auto targetIndex, auto sourceIndex) {
    if (source->isNullAt(sourceIndex)) {
      setNull(targetIndex, true);
    } else {
      leafRanges.push_back({source->wrappedIndex(sourceIndex), targetIndex, 1});
    }
  });
  copyFlatMapRanges(
      source->wrappedVector()->asUnchecked<FlatMapVector>(), leafRanges);
}

void FlatMapVector::copyMapRanges(
    const BaseVector* source,
    const folly::Range<const CopyRange*>& ranges) {
  const auto* map = source->wrappedVector()->asUnchecked<MapVector>();
  const auto& keys = map->mapKeys();

  // The copied rows are overwritten, so every key starts out absent from them.
  for (column_index_t channel = 0; channel < numDistinctKeys(); ++channel) {
    auto* inMap = ensureInMapAt(channel);
    applyToEachRange(ranges, [&](auto targetIndex, auto, auto count) {
      bits::fillBits(inMap, targetIndex, targetIndex + count, false);
    });
  }

  const bool setNotNulls = mayHaveNulls() || source->mayHaveNulls();

  // Where each key's values come from in the map's values, per key channel.
  std::vector<std::vector<CopyRange>> valueRanges(numDistinctKeys());

  // First pass: mark each copied entry's key as present and record its value.
  applyToEachRow(ranges, [&](auto targetIndex, auto sourceIndex) {
    if (source->isNullAt(sourceIndex)) {
      setNull(targetIndex, true);
      return;
    }
    if (setNotNulls) {
      setNull(targetIndex, false);
    }

    // Row in the map under any dictionary or constant wrapping.
    const auto row = source->wrappedIndex(sourceIndex);
    const auto offset = map->offsetAt(row);

    // Each entry goes to the channel of its key.
    for (auto entry = offset; entry < offset + map->sizeAt(row); ++entry) {
      VELOX_CHECK(!keys->isNullAt(entry), "Map key cannot be null");
      auto channel = getKeyChannel(keys, entry);

      // A key this flat map lacks gets a new channel, absent from other rows.
      if (!channel.has_value()) {
        channel = numDistinctKeys();
        appendDistinctKey(keys, entry);
        inMapsAt(*channel, true) =
            AlignedBuffer::allocate<bool>(size(), pool(), false);
        mapValues_.back() = BaseVector::create(valueType(), size(), pool());
        valueRanges.emplace_back();
      }

      bits::setBit(mutableRawInMapsAt(*channel), targetIndex);
      valueRanges[*channel].push_back({entry, targetIndex, 1});
    }
  });

  // Second pass: copy the values into each key's vector.
  for (column_index_t channel = 0; channel < valueRanges.size(); ++channel) {
    if (!valueRanges[channel].empty()) {
      mapValues_[channel]->copyRanges(
          map->mapValues().get(), valueRanges[channel]);
    }
  }
}

void FlatMapVector::copyFlatMapRanges(
    const FlatMapVector* sourceFlatMap,
    const folly::Range<const CopyRange*>& ranges) {
  // If source may have nulls, copy top-level nulls from the ranges first.
  if (sourceFlatMap->mayHaveNulls()) {
    copyNulls(mutableRawNulls(), sourceFlatMap->rawNulls(), ranges);
  } else if (rawNulls() != nullptr) {
    setNulls(mutableRawNulls(), ranges, false);
  }

  auto startingNumDistinctKeys = numDistinctKeys();

  // First, for each distinct key in the source vector, we look for a key match
  // on the target. If there is not, we create a new distinct key, then copy the
  // map values and update the in map buffers.
  for (column_index_t i = 0; i < sourceFlatMap->distinctKeys_->size(); ++i) {
    const auto channel = getKeyChannel(sourceFlatMap->distinctKeys_, i)
                             .value_or(distinctKeys_->size());

    if (channel == distinctKeys_->size()) {
      // First append the new key to the distinct keys internal vector.
      appendDistinctKey(sourceFlatMap->distinctKeys_, i);

      // Then we allocate a new key values vector and in map buffer.
      inMapsAt(channel, true) =
          AlignedBuffer::allocate<bool>(size(), pool(), false);
      mapValues_.back() = BaseVector::createEmptyLike(
          sourceFlatMap->mapValues_[i].get(), size(), pool());
    }

    // Finally, copy the map values and update the in map buffers.
    mapValues_[channel]->copyRanges(sourceFlatMap->mapValues_[i].get(), ranges);
    copyInMapRanges(channel, sourceFlatMap->rawInMapsAt(i), ranges);
  }

  // Keys that exist in the target but not in the source may need to be updated
  // (since they could have got overwritten/erased).
  for (column_index_t i = 0; i < startingNumDistinctKeys; ++i) {
    // If a key doesn't exist in the source, we need to go and clean its in map
    // buffer entries for all rows in range.
    if (sourceFlatMap->getKeyChannel(distinctKeys_, i) == std::nullopt) {
      auto* targetInMaps = ensureInMapAt(i);

      applyToEachRange(
          ranges,
          [targetInMaps](auto targetIndex, auto /* sourceIndex */, auto count) {
            bits::fillBits(
                targetInMaps, targetIndex, targetIndex + count, false);
          });
    }
  }
}

void FlatMapVector::ensureWritable(const SelectivityVector& rows) {
  // Top-level and mapValues row ids are the same, so we can just propagate the
  // selectivity vector.
  for (size_t i = 0; i < numDistinctKeys(); ++i) {
    BaseVector::ensureWritable(
        rows, valueType(), BaseVector::pool_, mapValues_[i]);
  }

  for (auto& inMap : inMaps_) {
    // Similar to top-level nulls, if the buffer is not mutable, copy on write
    // it over.
    if (inMap && !inMap->isMutable()) {
      BufferPtr newInMap = AlignedBuffer::allocate<bool>(size(), pool_);
      auto rawNewInMap = newInMap->asMutable<uint64_t>();
      memcpy(rawNewInMap, inMap->as<uint64_t>(), bits::nbytes(size()));
      inMap = std::move(newInMap);
    }
  }

  // Distinct keys may be associated with all rows, hence all values already
  // written must be preserved.
  BaseVector::ensureWritable(
      SelectivityVector::empty(), keyType(), BaseVector::pool_, distinctKeys_);
  BaseVector::ensureWritable(rows);
}

FlatMapVectorPtr FlatMapVector::fromMapVector(const MapVector& map) {
  // Start from a flat map with no keys.
  auto flatMap = std::make_shared<FlatMapVector>(
      map.pool(),
      map.type(),
      nullptr,
      map.size(),
      BaseVector::create(map.type()->asMap().keyType(), 0, map.pool()),
      std::vector<VectorPtr>{},
      std::vector<BufferPtr>{});

  // Copy every row; copyRanges() adds each key the first time it appears.
  flatMap->copy(&map, 0, 0, map.size());
  return flatMap;
}

// This function will copy map value elements from the individual mapValues_
// std::vector into a single flattened one that can be used by a MapVector.
//
// It does so by copying map values in a columnar fashion, using a
// scatter-like operation. This prevents the lack of cache locality for reads in
// a gather-like operation.
MapVectorPtr FlatMapVector::toMapVector() const {
  RuntimeStatWallTimer timer{kMapConversionWallNanos};
  // We first need to count how many key/value pairs per row. We do so by
  // couting how many "full" maps we have (when inMap buffers are not
  // materialized), then counting the ones that have inMap buffers.
  size_t partialKeyCount = 0;
  for (vector_size_t i = 0; i < numDistinctKeys(); i++) {
    if (i < inMaps_.size() && inMaps_[i] != nullptr) {
      ++partialKeyCount;
    }
  }
  size_t fullKeys = numDistinctKeys() - partialKeyCount;

  // Allocate the sizes vector with the minimum size of each record (the number
  // of `fullKeys`).
  auto sizes = AlignedBuffer::allocate<vector_size_t>(length_, pool_, fullKeys);
  auto* rawSizes = sizes->asMutable<vector_size_t>();

  // Then add the remaining ones.
  for (vector_size_t i = 0; i < inMaps_.size(); i++) {
    if (inMaps_[i] != nullptr) {
      bits::forEachBit(
          inMaps_[i]->as<uint64_t>(),
          0,
          length_,
          true,
          [rawSizes](int32_t idx) { ++rawSizes[idx]; });
    }
  }

  // At this point we have the accurate size for each record. Allocate and
  // populate the offsets buffer, and count how many elements the flattened
  // vectors will have (the total number of key/value pairs).
  auto offsets = allocateIndices(length_, pool_);
  auto* rawOffsets = offsets->asMutable<vector_size_t>();

  vector_size_t totalElements = 0;
  for (vector_size_t i = 0; i < length_; i++) {
    rawOffsets[i] = totalElements;
    totalElements += rawSizes[i];
  }

  // We now zero out the sizes buffer again. The sizes buffer will be used to
  // count how many elements have been added to each row, to offset the scatter
  // operation.
  std::fill(rawSizes, rawSizes + length_, 0);

  auto mapValues = BaseVector::create(valueType(), totalElements, pool_);

  // We also populate the indices that will wrap the distinct keys vector, to
  // increase its cardinality.
  auto keyDictIndices = allocateIndices(totalElements, pool_);
  auto* rawKeyDictIndices = keyDictIndices->asMutable<vector_size_t>();

  // The main scatter loop. Scan each map values vector, and copy the elements
  // to the right offsets in the flattened output.
  std::vector<CopyRange> ranges;
  for (vector_size_t i = 0; i < mapValues_.size(); i++) {
    if (mapValues_[i] != nullptr) {
      ranges.clear();
      for (vector_size_t j = 0; j < length_; j++) {
        // If needed, this check could be unrolled out of the loop (in many
        // cases the inMap buffer doesn't exist).
        if (isInMap(i, j)) {
          ranges.push_back({j, rawOffsets[j] + rawSizes[j], 1});
          rawKeyDictIndices[rawOffsets[j] + rawSizes[j]] = i;
          ++rawSizes[j];
        }
      }
      mapValues->copyRanges(mapValues_[i].get(), ranges);
    }
  }

  addThreadLocalRuntimeStat(kNumMapConversions, RuntimeCounter(1));
  addThreadLocalRuntimeStat(
      kNumMapConversionEntries, RuntimeCounter(totalElements));

  auto mapKeys = distinctKeys_
      ? BaseVector::wrapInDictionary(
            nullptr, keyDictIndices, totalElements, distinctKeys_)
      : nullptr;
  return std::make_shared<MapVector>(
      pool_,
      type_,
      nulls_,
      length_,
      offsets,
      sizes,
      std::move(mapKeys),
      std::move(mapValues),
      nullCount_,
      sortedKeys_);
}

} // namespace facebook::velox
