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

#include "velox/dwio/nimble/index/tests/NimbleIndexTestBase.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/SchemaSerialization.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/index/tests/ClusterIndexTestUtils.h"
#include "velox/dwio/nimble/serializer/Serializer.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/dwio/nimble/tablet/FileProperties.h"
#include "velox/dwio/nimble/tablet/TabletWriter.h"
#include "velox/dwio/nimble/writer/ChunkedStreamWriter.h"
#include "velox/dwio/nimble/writer/FlushPolicy.h"
#include "velox/type/Filter.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::nimble::test {
namespace {

constexpr vector_size_t kRowsPerBatch{100};
constexpr int kNumBatches{3};

// Reads the value of 'key' in the maps of 'column' of 'rows' at 'row', or null
// when the map is null, lacks the key or holds a null value for it.
template <typename TKey, typename TValue>
std::optional<TValue> mapValueAt(
    const RowVector& rows,
    const std::string& column,
    vector_size_t row,
    TKey key) {
  DecodedVector maps(*rows.childAt(column));
  if (maps.isNullAt(row)) {
    return std::nullopt;
  }
  const auto* base = maps.base()->template asChecked<MapVector>();
  DecodedVector keys(*base->mapKeys());
  DecodedVector values(*base->mapValues());
  const auto index = maps.index(row);
  const auto offset = base->offsetAt(index);
  for (auto entry = offset; entry < offset + base->sizeAt(index); ++entry) {
    if (keys.valueAt<TKey>(entry) != key) {
      continue;
    }
    if (values.isNullAt(entry)) {
      return std::nullopt;
    }
    return values.valueAt<TValue>(entry);
  }
  return std::nullopt;
}

// Returns 'rows' with the maps of 'column' holding only the entries whose key
// is in 'keys', which is what a projection of those keys of a flat map
// returns.
template <typename TKey>
RowVectorPtr withMapKeys(
    const RowVectorPtr& rows,
    const std::string& column,
    const std::vector<TKey>& keys,
    memory::MemoryPool* pool) {
  const auto& maps = rows->childAt(column);
  DecodedVector decodedMaps(*maps);
  const auto* base = decodedMaps.base()->template asChecked<MapVector>();
  DecodedVector decodedKeys(*base->mapKeys());
  const auto numRows = maps->size();
  auto offsets = allocateOffsets(numRows, pool);
  auto sizes = allocateSizes(numRows, pool);
  auto nulls = allocateNulls(numRows, pool);
  auto* rawOffsets = offsets->asMutable<vector_size_t>();
  auto* rawSizes = sizes->asMutable<vector_size_t>();
  auto* rawNulls = nulls->asMutable<uint64_t>();
  std::vector<vector_size_t> entries;
  for (vector_size_t row = 0; row < numRows; ++row) {
    rawOffsets[row] = static_cast<vector_size_t>(entries.size());
    if (decodedMaps.isNullAt(row)) {
      bits::setNull(rawNulls, row);
      continue;
    }
    const auto index = decodedMaps.index(row);
    const auto offset = base->offsetAt(index);
    for (auto entry = offset; entry < offset + base->sizeAt(index); ++entry) {
      if (std::find(
              keys.begin(), keys.end(), decodedKeys.valueAt<TKey>(entry)) !=
          keys.end()) {
        entries.push_back(entry);
      }
    }
    rawSizes[row] =
        static_cast<vector_size_t>(entries.size()) - rawOffsets[row];
  }
  const auto numEntries = static_cast<vector_size_t>(entries.size());
  auto indices = allocateIndices(numEntries, pool);
  std::copy(
      entries.begin(), entries.end(), indices->asMutable<vector_size_t>());
  auto children = rows->children();
  children[rows->type()->asRow().getChildIdx(column)] =
      std::make_shared<MapVector>(
          pool,
          maps->type(),
          std::move(nulls),
          numRows,
          std::move(offsets),
          std::move(sizes),
          BaseVector::wrapInDictionary(
              /*nulls=*/nullptr, indices, numEntries, base->mapKeys()),
          BaseVector::wrapInDictionary(
              /*nulls=*/nullptr, indices, numEntries, base->mapValues()));
  return std::make_shared<RowVector>(
      pool, rows->type(), /*nulls=*/nullptr, rows->size(), std::move(children));
}

// A value that locateValue() found: the vector that holds it and its row
// there.
using LocatedValue = std::pair<const BaseVector*, vector_size_t>;

// Locates the value of 'subfield' at row 'row' of 'rows', or returns nullopt
// when the value is null. A null struct or map on the path, or a flat map key
// that the map lacks, makes the value null, as the selective readers see it.
std::optional<LocatedValue> locateValue(
    const RowVector& rows,
    const Subfield& subfield,
    vector_size_t row) {
  const BaseVector* vector = &rows;
  vector_size_t index = row;
  for (const auto& element : subfield.path()) {
    DecodedVector decoded(*vector);
    if (decoded.isNullAt(index)) {
      return std::nullopt;
    }
    const auto* base = decoded.base();
    const auto baseIndex = decoded.index(index);
    if (element->kind() == velox::common::SubfieldKind::kNestedField) {
      vector =
          base->asChecked<RowVector>()
              ->childAt(element->asChecked<Subfield::NestedField>()->name())
              .get();
      index = baseIndex;
      continue;
    }
    const auto* map = base->asChecked<MapVector>();
    DecodedVector keys(*map->mapKeys());
    const auto keyMatches = [&](vector_size_t entry) {
      if (element->kind() == velox::common::SubfieldKind::kStringSubscript) {
        return keys.valueAt<StringView>(entry) ==
            StringView(
                   element->asChecked<Subfield::StringSubscript>()->index());
      }
      const auto key = element->asChecked<Subfield::LongSubscript>()->index();
      return map->mapKeys()->typeKind() == TypeKind::INTEGER
          ? keys.valueAt<int32_t>(entry) == key
          : keys.valueAt<int64_t>(entry) == key;
    };
    const auto offset = map->offsetAt(baseIndex);
    auto entry = offset;
    while (entry < offset + map->sizeAt(baseIndex) && !keyMatches(entry)) {
      ++entry;
    }
    if (entry == offset + map->sizeAt(baseIndex)) {
      return std::nullopt;
    }
    vector = map->mapValues().get();
    index = entry;
  }
  if (vector->isNullAt(index)) {
    return std::nullopt;
  }
  return LocatedValue{vector, index};
}

// Returns 'value', which locateValue() found, as a T.
template <typename T>
T valueOf(const LocatedValue& value) {
  DecodedVector decoded(*value.first);
  return decoded.valueAt<T>(value.second);
}

// Returns 'value', an INTEGER or BIGINT that locateValue() found, as int64.
int64_t int64Of(const LocatedValue& value) {
  if (value.first->typeKind() == TypeKind::INTEGER) {
    return valueOf<int32_t>(value);
  }
  return valueOf<int64_t>(value);
}

// Returns true if 'filter' passes 'value', which locateValue() returned.
bool passesFilter(
    const velox::common::Filter& filter,
    const std::optional<LocatedValue>& value) {
  if (!value.has_value()) {
    return filter.testNull();
  }
  const auto& [vector, index] = *value;
  DecodedVector decoded(*vector);
  switch (vector->typeKind()) {
    case TypeKind::BOOLEAN:
      return filter.testBool(decoded.valueAt<bool>(index));
    case TypeKind::INTEGER:
      return filter.testInt64(decoded.valueAt<int32_t>(index));
    case TypeKind::BIGINT:
      return filter.testInt64(decoded.valueAt<int64_t>(index));
    case TypeKind::REAL:
      return filter.testFloat(decoded.valueAt<float>(index));
    case TypeKind::DOUBLE:
      return filter.testDouble(decoded.valueAt<double>(index));
    case TypeKind::VARCHAR: {
      const auto bytes = decoded.valueAt<StringView>(index);
      return filter.testBytes(bytes.data(), static_cast<int32_t>(bytes.size()));
    }
    case TypeKind::TIMESTAMP:
      return filter.testTimestamp(decoded.valueAt<Timestamp>(index));
    case TypeKind::ROW:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
      return filter.testNonNull();
    default:
      VELOX_FAIL("Unexpected filtered type: {}", vector->type());
  }
}

// Returns true if row 'row' of 'rows', which holds every filtered subfield,
// passes every filter of 'filters'.
bool passesFilters(
    const RowVector& rows,
    vector_size_t row,
    const velox::common::SubfieldFilters& filters) {
  return std::all_of(filters.begin(), filters.end(), [&](const auto& entry) {
    return passesFilter(*entry.second, locateValue(rows, entry.first, row));
  });
}

// Joins 'values' with ", ".
std::string join(const std::vector<std::string>& values) {
  std::string joined;
  for (const auto& value : values) {
    if (!joined.empty()) {
      joined += ", ";
    }
    joined += value;
  }
  return joined;
}

// Deterministic random choices of the filter fuzzer.
class FuzzRandom {
 public:
  explicit FuzzRandom(uint32_t seed) : engine_{seed} {}

  // Returns true with 'probability'.
  bool chance(double probability) {
    return std::uniform_real_distribution<double>{0.0, 1.0}(engine_) <
        probability;
  }

  // Returns a value in [lower, upper].
  int64_t uniform(int64_t lower, int64_t upper) {
    return std::uniform_int_distribution<int64_t>{lower, upper}(engine_);
  }

  template <typename T>
  const T& pick(const std::vector<T>& values) {
    return values[uniform(0, static_cast<int64_t>(values.size()) - 1)];
  }

  template <typename T>
  void shuffle(std::vector<T>& values) {
    std::shuffle(values.begin(), values.end(), engine_);
  }

 private:
  std::mt19937 engine_;
};

// Checks that a filtered projector returns what the unfiltered projector
// returns for the same requests, narrowed to the rows that pass the filters.
class NimbleIndexProjectorFilterTest : public NimbleIndexProjectorTest {
 protected:
  // Decides whether a row of an unfiltered projection passes the filters.
  using RowPredicate =
      std::function<bool(const RowVector& rows, vector_size_t row)>;

  static RowTypePtr rowType() {
    return ROW({
        {"key", BIGINT()},
        {"a", INTEGER()},
        {"b", VARCHAR()},
        {"s", ROW({{"x", BIGINT()}, {"y", VARCHAR()}})},
        {"arr", ARRAY(INTEGER())},
    });
  }

  // Writes kNumBatches batches of kRowsPerBatch rows sorted on 'key', over
  // several stripes. Every column has nulls except 'key' and 'a'.
  void writeTestData() {
    std::vector<RowVectorPtr> batches;
    for (int batch = 0; batch < kNumBatches; ++batch) {
      const int64_t firstKey = batch * kRowsPerBatch;
      std::vector<std::optional<StringView>> bValues;
      std::vector<std::optional<StringView>> yValues;
      std::vector<std::optional<std::vector<std::optional<int32_t>>>> arrays;
      for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
        const auto key = firstKey + row;
        // StringView keeps strings of at most 12 bytes inline, so the values
        // outlive these strings.
        const auto b = fmt::format("b{}", key);
        bValues.push_back(
            key % 7 == 0 ? std::nullopt : std::optional<StringView>{b});
        const auto y = fmt::format("y{}", key);
        yValues.emplace_back(y);
        arrays.push_back(
            key % 13 == 0 ? std::nullopt
                          : std::optional<std::vector<std::optional<int32_t>>>{
                                {static_cast<int32_t>(key),
                                 static_cast<int32_t>(key + 1)}});
      }
      auto structs = vectorMaker_->rowVector(
          {"x", "y"},
          {vectorMaker_->flatVector<int64_t>(
               kRowsPerBatch, [&](auto row) { return (firstKey + row) * 3; }),
           vectorMaker_->flatVectorNullable<StringView>(yValues)});
      for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
        if ((firstKey + row) % 11 == 0) {
          structs->setNull(row, true);
        }
      }
      batches.push_back(vectorMaker_->rowVector(
          {"key", "a", "b", "s", "arr"},
          {vectorMaker_->flatVector<int64_t>(
               kRowsPerBatch, [&](auto row) { return firstKey + row; }),
           vectorMaker_->flatVector<int32_t>(
               kRowsPerBatch,
               [&](auto row) {
                 return static_cast<int32_t>((firstKey + row) % 10);
               }),
           vectorMaker_->flatVectorNullable<StringView>(bValues),
           structs,
           vectorMaker_->arrayVectorNullable<int32_t>(arrays)}));
    }
    writeData(batches, {"key"}, /*flatMapColumns=*/{}, /*stripeSize=*/2 << 10);
    ASSERT_GT(openSinkTablet()->stripeCount(), 1);
  }

  // Writes kNumBatches batches of kRowsPerBatch rows sorted on 'key', over
  // several stripes, with a column for each kind of selective column reader.
  // 'bucket' is key % 4. Strings are longer than 12 bytes, so StringView does
  // not hold them inline. 'features' is a flat map with keys "a", "b" and "c",
  // 'darr' a dictionary array and 'dmap' a deduplicated map.
  void writeEveryColumnType() {
    const auto longString = [](std::string_view prefix, int64_t value) {
      return fmt::format("{}-{:012}", prefix, value);
    };
    std::vector<RowVectorPtr> batches;
    for (int batch = 0; batch < kNumBatches; ++batch) {
      const int64_t firstKey = batch * kRowsPerBatch;
      const auto keyAt = [firstKey](vector_size_t row) {
        return firstKey + row;
      };
      std::vector<std::string> strings(kRowsPerBatch);
      std::vector<std::string> elements(2 * kRowsPerBatch);
      std::vector<std::string> mapValues(kRowsPerBatch);
      std::vector<std::string> innerStrings(kRowsPerBatch);
      std::vector<std::vector<std::pair<StringView, std::optional<int64_t>>>>
          features(kRowsPerBatch);
      for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
        const auto key = keyAt(row);
        strings[row] = longString("string", key);
        elements[2 * row] = longString("element", 2 * key);
        elements[2 * row + 1] = longString("element", 2 * key + 1);
        mapValues[row] = longString("value", key);
        innerStrings[row] = longString("inner", key);
        if (key % 2 == 0) {
          features[row].emplace_back("a", key);
        }
        if (key % 3 == 0) {
          features[row].emplace_back("b", key * 10);
        }
        if (key % 5 == 0) {
          features[row].emplace_back("c", key * 100);
        }
      }
      auto structs = vectorMaker_->rowVector(
          {"x", "inner"},
          {vectorMaker_->flatVector<int64_t>(
               kRowsPerBatch, [&](auto row) { return keyAt(row) * 3; }),
           vectorMaker_->rowVector(
               {"z"},
               {vectorMaker_->flatVector<StringView>(
                   kRowsPerBatch,
                   [&](auto row) { return StringView(innerStrings[row]); })})});
      for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
        if (keyAt(row) % 11 == 0) {
          structs->setNull(row, true);
        }
      }
      batches.push_back(vectorMaker_->rowVector(
          {"key",
           "bucket",
           "flag",
           "d",
           "ts",
           "str",
           "arr",
           "m",
           "s",
           "features",
           "darr",
           "dmap"},
          {
              vectorMaker_->flatVector<int64_t>(kRowsPerBatch, keyAt),
              vectorMaker_->flatVector<int32_t>(
                  kRowsPerBatch,
                  [&](auto row) {
                    return static_cast<int32_t>(keyAt(row) % 4);
                  }),
              vectorMaker_->flatVector<bool>(
                  kRowsPerBatch, [&](auto row) { return keyAt(row) % 3 == 0; }),
              vectorMaker_->flatVector<double>(
                  kRowsPerBatch,
                  [&](auto row) { return keyAt(row) * 0.5; },
                  [&](auto row) { return keyAt(row) % 5 == 0; }),
              vectorMaker_->flatVector<Timestamp>(
                  kRowsPerBatch,
                  [&](auto row) {
                    return Timestamp(keyAt(row), keyAt(row) * 1'001);
                  }),
              vectorMaker_->flatVector<StringView>(
                  kRowsPerBatch,
                  [&](auto row) { return StringView(strings[row]); },
                  [&](auto row) { return keyAt(row) % 6 == 0; }),
              vectorMaker_->arrayVector<StringView>(
                  kRowsPerBatch,
                  [](auto /*row*/) { return 2; },
                  [&](auto row, auto index) {
                    return StringView(elements[2 * row + index]);
                  },
                  [&](auto row) { return keyAt(row) % 7 == 0; }),
              vectorMaker_->mapVector<int32_t, StringView>(
                  kRowsPerBatch,
                  [](auto /*row*/) { return 1; },
                  [&](auto row, auto /*index*/) {
                    return static_cast<int32_t>(keyAt(row) % 3);
                  },
                  [&](auto row, auto /*index*/) {
                    return StringView(mapValues[row]);
                  },
                  [&](auto row) { return keyAt(row) % 13 == 0; }),
              structs,
              vectorMaker_->mapVector<StringView, int64_t>(features),
              vectorMaker_->arrayVector<int64_t>(
                  kRowsPerBatch,
                  [](auto /*row*/) { return 2; },
                  [&](auto row, auto index) {
                    return keyAt(row) / 10 + index;
                  }),
              vectorMaker_->mapVector<int32_t, int64_t>(
                  kRowsPerBatch,
                  [](auto /*row*/) { return 1; },
                  [](auto /*row*/, auto /*index*/) { return 1; },
                  [&](auto row, auto /*index*/) { return keyAt(row) / 10; }),
          }));
    }
    WriterOptions options;
    options.encodingSelectionPolicyCreator = encodingViewSelectionPolicy();
    options.clusterIndexConfig = makeClusterIndexConfig({"key"});
    options.flatMapColumns = {{"features", {}}};
    options.dictionaryArrayColumns = {"darr"};
    options.deduplicatedMapColumns = {"dmap"};
    options.chunkCompression = {.type = CompressionType::Uncompressed};
    options.flushPolicyFactory = [] {
      return std::make_unique<LambdaFlushPolicy>(
          [](const StripeProgress& progress) {
            return progress.stripeRawSize >= (4 << 10);
          });
    };
    writeBatches(batches, std::move(options));
    ASSERT_GT(openSinkTablet()->stripeCount(), 1);
  }

  // Writes 'batches', sorted on 'key', one stripe per batch, with 'features'
  // stored as a Hybrid FlatMap that keeps keys 1 and 2 in one group and other
  // keys in the Default group. The Nimble writer does not write Hybrid FlatMap
  // columns, so the stripes come from the serializer.
  void writeHybridFlatMapData(
      const RowTypePtr& type,
      const std::vector<RowVectorPtr>& batches) {
    Serializer serializer{
        SerializerOptions{
            .version = SerializationVersion::kSerialization,
            .hybridFlatMapColumns =
                {{"features",
                  makeHybridFlatMapConfig(ScalarKind::Int32, {{"1", "2"}})}},
        },
        type,
        leafPool_.get()};
    index::test::TestClusterIndexMetadataWriter indexWriter{
        *leafPool_,
        {"key"},
        {SortOrder{.ascending = true}},
        /*enforceKeyOrder=*/true,
        /*noDuplicateKey=*/true};
    sinkData_.clear();
    auto writeFile = std::make_unique<InMemoryWriteFile>(&sinkData_);
    auto tabletWriter = TabletWriter::create(
        writeFile.get(),
        *leafPool_,
        {
            .metadataFlushThreshold = 1 << 20,
            .streamDeduplicationEnabled = false,
            .stripeGroupFlushCallback =
                indexWriter.createStripeGroupFlushCallback(),
            .closeCallback = indexWriter.createCloseCallback(),
        });
    int64_t firstKey{0};
    for (const auto& batch : batches) {
      const auto numRows = static_cast<uint32_t>(batch->size());
      const std::string serialized{
          serializer.serialize(batch, OrderedRanges::of(0, batch->size()))};
      serde::StreamDataParser parser{leafPool_.get()};
      ASSERT_EQ(parser.initialize(serialized), numRows);
      std::vector<std::unique_ptr<Buffer>> chunkBuffers;
      std::vector<Stream> streams;
      parser.iterateStreams([&](uint32_t streamOffset,
                                std::string_view streamData) {
        auto chunkBuffer = std::make_unique<Buffer>(*leafPool_);
        ChunkedStreamWriter chunkWriter{*chunkBuffer};
        auto content = chunkWriter.encode(streamData);
        streams.push_back(
            {.offset = streamOffset,
             .chunks = {{.rowCount = numRows, .content = std::move(content)}}});
        chunkBuffers.push_back(std::move(chunkBuffer));
      });
      std::vector<index::test::KeyChunkSpec> keyChunks;
      keyChunks.reserve(numRows);
      for (uint32_t row = 0; row < numRows; ++row) {
        auto key = makePointLookup(type, {"key"}, firstKey + row);
        ASSERT_TRUE(key.lowerKey.has_value());
        keyChunks.push_back({.rowCount = 1, .key = *key.lowerKey});
      }
      indexWriter.addStripe(keyChunks);
      tabletWriter->writeStripe(numRows, std::move(streams));
      firstKey += numRows;
    }
    const auto schema = SchemaReader::getSchema(
        serializer.schemaBuilder().schemaNodes(), leafPool_.get());
    SchemaSerializer schemaSerializer{leafPool_.get()};
    tabletWriter->writeOptionalSection(
        std::string{kSchemaSection}, schemaSerializer.serialize(*schema));
    tabletWriter->writeOptionalSection(
        std::string{kPropertiesSection},
        FileProperties(
            /*compactRowCountEncoding=*/true,
            /*clusterIndexKeyColumnStorageOmitted=*/false,
            /*clusterIndexKeyColumnsWithOmittedStorage=*/{})
            .serialize());
    tabletWriter->close();
    writeFile->close();
    resetReaders();
  }

  // Requests that overlap, span stripes, end past the data, and look up keys
  // that pass and keys that do not.
  std::unique_ptr<const index::IndexLookup::LookupRequest> makeRequest() {
    const auto type = rowType();
    return index::IndexLookup::LookupRequest::rangeScan({
        makeRangeLookup(type, {"key"}, 10, 120),
        makeRangeLookup(type, {"key"}, 100, 250),
        makePointLookup(type, {"key"}, 33),
        makePointLookup(type, {"key"}, 34),
        makePointLookup(type, {"key"}, 35),
        makeRangeLookup(type, {"key"}, 280, 400),
    });
  }

  // Creates a projector that returns 'outputSubfields' of the rows passing
  // 'filters'.
  std::unique_ptr<NimbleIndexProjector> createFilteredProjector(
      const std::vector<Subfield>& outputSubfields,
      const velox::common::SubfieldFilters& filters) {
    dwio::common::ReaderOptions readerOptions(leafPool_.get());
    configureReaderOptions(
        readerOptions,
        /*setDataIoStats=*/true,
        /*setMetadataIoStats=*/true,
        /*setIndexIoStats=*/true,
        /*cacheData=*/false,
        /*verifyStreamChecksums=*/false);
    ensureTabletReaderCache();
    return NimbleIndexProjector::create(
        *tabletReaderCache_,
        makeFileHandle(),
        outputSubfields,
        filters,
        /*readFlatMapFieldAsStruct=*/{},
        /*blockCache=*/nullptr,
        readerOptions);
  }

  static std::vector<Subfield> toSubfields(
      const std::vector<std::string>& columns) {
    std::vector<Subfield> subfields;
    subfields.reserve(columns.size());
    for (const auto& column : columns) {
      subfields.emplace_back(column);
    }
    return subfields;
  }

  // Returns the rows of 'rows' in [offset, offset + size) that pass
  // 'predicate', narrowed to 'outputColumns'.
  RowVectorPtr selectRows(
      const RowVectorPtr& rows,
      vector_size_t offset,
      vector_size_t size,
      const std::vector<std::string>& outputColumns,
      const RowPredicate& predicate) {
    std::vector<vector_size_t> selected;
    for (vector_size_t row = offset; row < offset + size; ++row) {
      if (predicate(*rows, row)) {
        selected.push_back(row);
      }
    }
    const auto numRows = static_cast<vector_size_t>(selected.size());
    const auto indices = vectorMaker_->flatVector<vector_size_t>(selected);
    std::vector<VectorPtr> children;
    children.reserve(outputColumns.size());
    for (const auto& column : outputColumns) {
      children.push_back(
          BaseVector::wrapInDictionary(
              /*nulls=*/nullptr,
              indices->values(),
              numRows,
              rows->childAt(column)));
    }
    return vectorMaker_->rowVector(outputColumns, children);
  }

  // Projects 'loadedColumns' without filters and returns, for each request,
  // the rows that pass 'predicate', narrowed to 'outputColumns'.
  std::vector<RowVectorPtr> expectedResponses(
      const std::vector<std::string>& loadedColumns,
      const std::vector<std::string>& outputColumns,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options,
      const RowPredicate& predicate) {
    auto projector = createProjector(toSubfields(loadedColumns));
    const auto result = projectRows(*projector, request, options);
    std::vector<RowVectorPtr> expected;
    expected.reserve(result.responses.size());
    for (const auto& response : result.responses) {
      expected.push_back(selectRows(
          result.values,
          response.offset,
          response.size,
          outputColumns,
          predicate));
    }
    return expected;
  }

  // Same as expectedResponses(), from the deserialized projectStreams()
  // output, for columns that projectRows() does not read.
  std::vector<RowVectorPtr> expectedStreamResponses(
      const std::vector<std::string>& loadedColumns,
      const std::vector<std::string>& outputColumns,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options,
      const RowPredicate& predicate) {
    auto projector = createProjector(toSubfields(loadedColumns));
    const auto result = projector->projectStreams(request, options);
    std::vector<RowVectorPtr> expected;
    for (const auto& response : result.responses) {
      const auto rows = deserializeSlices(*projector, response.slices);
      expected.push_back(
          selectRows(rows, 0, rows->size(), outputColumns, predicate));
    }
    return expected;
  }

  // Deserializes the slices of one projectStreams() response.
  RowVectorPtr deserializeSlices(
      const NimbleIndexProjector& projector,
      const std::vector<folly::IOBuf>& slices) {
    std::vector<folly::IOBuf> coalesced;
    std::vector<std::string_view> batches;
    coalesced.reserve(slices.size());
    for (const auto& slice : slices) {
      coalesced.push_back(coalesceChunkSlice(slice));
      batches.emplace_back(
          reinterpret_cast<const char*>(coalesced.back().data()),
          coalesced.back().length());
    }
    return std::static_pointer_cast<RowVector>(
        deserializeProjectedBatches(projector, batches));
  }

  // Checks that projectRows() of 'projector' returns 'expected' for each
  // request.
  void verifyRows(
      NimbleIndexProjector& projector,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options,
      const std::vector<RowVectorPtr>& expected) {
    const auto rows = projectRows(projector, request, options);
    ASSERT_EQ(rows.responses.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      SCOPED_TRACE(fmt::format("projectRows request {}", i));
      const auto& response = rows.responses[i];
      ASSERT_EQ(response.size, expected[i]->size());
      velox::test::assertEqualVectors(
          expected[i], rows.values->slice(response.offset, response.size));
    }
  }

  // Checks that projectStreams() of 'projector' returns 'expected' for each
  // request.
  void verifyStreams(
      NimbleIndexProjector& projector,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options,
      const std::vector<RowVectorPtr>& expected) {
    const auto streams = projector.projectStreams(request, options);
    ASSERT_EQ(streams.responses.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      SCOPED_TRACE(fmt::format("projectStreams request {}", i));
      const auto& slices = streams.responses[i].slices;
      if (expected[i]->size() == 0) {
        EXPECT_TRUE(slices.empty());
        continue;
      }
      velox::test::assertEqualVectors(
          expected[i], deserializeSlices(projector, slices));
    }
  }

  // Checks that 'projector' returns 'expected' for each request, through both
  // projectRows() and projectStreams().
  void verifyResponses(
      NimbleIndexProjector& projector,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options,
      const std::vector<RowVectorPtr>& expected) {
    verifyRows(projector, request, options, expected);
    verifyStreams(projector, request, options, expected);
  }

  // Columns of the fuzzed data, in schema order.
  static const std::vector<std::string>& fuzzColumns() {
    static const std::vector<std::string> columns{
        "key",
        "i32",
        "i64",
        "flag",
        "d",
        "r",
        "str",
        "ts",
        "s",
        "arr",
        "m",
        "features",
        "ifeatures",
    };
    return columns;
  }

  // Values of the VARCHAR fields of the fuzzed data, sorted. Half are longer
  // than 12 bytes, so StringView does not hold them inline.
  static const std::vector<std::string>& fuzzStrings() {
    static const std::vector<std::string> strings = [] {
      std::vector<std::string> values;
      for (int i = 0; i < 6; ++i) {
        values.push_back(fmt::format("s{}", i));
        values.push_back(fmt::format("long-fuzz-string-{:04}", i));
      }
      std::sort(values.begin(), values.end());
      return values;
    }();
    return strings;
  }

  // Returns 'size' values from 'makeValue', each null with 'nullRate'.
  template <typename T, typename MakeValue>
  static std::vector<std::optional<T>> fuzzValues(
      FuzzRandom& random,
      vector_size_t size,
      double nullRate,
      MakeValue makeValue) {
    std::vector<std::optional<T>> values(size);
    for (auto& value : values) {
      if (!random.chance(nullRate)) {
        value = makeValue();
      }
    }
    return values;
  }

  // Sets each row of 'vector' null with 'nullRate'.
  static void
  setFuzzNulls(FuzzRandom& random, BaseVector& vector, double nullRate) {
    for (vector_size_t row = 0; row < vector.size(); ++row) {
      if (random.chance(nullRate)) {
        vector.setNull(row, true);
      }
    }
  }

  // Writes 'numRows' random rows sorted on 'key', the row number, in batches
  // over several stripes, and returns the batches. Each other column has nulls
  // at its own random rate. 'features' and 'ifeatures' are flat maps with keys
  // "a" to "d" and 1 to 4, whose values can be null.
  std::vector<RowVectorPtr> writeFuzzData(
      FuzzRandom& random,
      vector_size_t numRows) {
    const std::vector<double> rates{0.0, 0.1, 0.5};
    std::vector<double> nullRates(fuzzColumns().size());
    for (size_t i = 1; i < nullRates.size(); ++i) {
      nullRates[i] = random.pick(rates);
    }
    const auto nullRateOf = [&](std::string_view column) {
      return nullRates
          [std::find(fuzzColumns().begin(), fuzzColumns().end(), column) -
           fuzzColumns().begin()];
    };
    const auto randomString = [&] {
      return StringView(random.pick(fuzzStrings()));
    };
    std::vector<RowVectorPtr> batches;
    for (vector_size_t firstRow = 0; firstRow < numRows;) {
      const auto batchSize = static_cast<vector_size_t>(
          std::min<int64_t>(numRows - firstRow, random.uniform(50, 200)));
      const auto i32 =
          fuzzValues<int32_t>(random, batchSize, nullRateOf("i32"), [&] {
            return static_cast<int32_t>(random.uniform(0, 99));
          });
      const auto i64 =
          fuzzValues<int64_t>(random, batchSize, nullRateOf("i64"), [&] {
            return random.uniform(0, 999'999);
          });
      const auto flag =
          fuzzValues<bool>(random, batchSize, nullRateOf("flag"), [&] {
            return random.chance(0.5);
          });
      const auto d =
          fuzzValues<double>(random, batchSize, nullRateOf("d"), [&] {
            return static_cast<double>(random.uniform(0, 9'999)) / 100;
          });
      const auto r = fuzzValues<float>(random, batchSize, nullRateOf("r"), [&] {
        return static_cast<float>(random.uniform(0, 999)) / 10;
      });
      const auto str = fuzzValues<StringView>(
          random, batchSize, nullRateOf("str"), randomString);
      const auto ts =
          fuzzValues<Timestamp>(random, batchSize, nullRateOf("ts"), [&] {
            return Timestamp(
                random.uniform(0, 9'999),
                static_cast<uint64_t>(random.uniform(0, 999'999'999)));
          });

      const auto structNulls = nullRateOf("s");
      const auto x = fuzzValues<int64_t>(random, batchSize, structNulls, [&] {
        return random.uniform(0, 49);
      });
      const auto y =
          fuzzValues<StringView>(random, batchSize, structNulls, randomString);
      const auto z = fuzzValues<int32_t>(random, batchSize, structNulls, [&] {
        return static_cast<int32_t>(random.uniform(0, 19));
      });
      auto inner = vectorMaker_->rowVector(
          {"z"}, {vectorMaker_->flatVectorNullable<int32_t>(z)});
      setFuzzNulls(random, *inner, structNulls);
      auto structs = vectorMaker_->rowVector(
          {"x", "y", "inner"},
          {vectorMaker_->flatVectorNullable<int64_t>(x),
           vectorMaker_->flatVectorNullable<StringView>(y),
           inner});
      setFuzzNulls(random, *structs, structNulls);

      std::vector<std::optional<std::vector<std::optional<int32_t>>>> arrays(
          batchSize);
      for (auto& array : arrays) {
        if (random.chance(nullRateOf("arr"))) {
          continue;
        }
        array.emplace();
        const auto size = random.uniform(0, 3);
        for (int64_t i = 0; i < size; ++i) {
          array->emplace_back(static_cast<int32_t>(random.uniform(0, 9)));
        }
      }

      // Null map rows hold no entries.
      std::vector<bool> isMapNull(batchSize);
      std::vector<bool> isFeaturesNull(batchSize);
      std::vector<bool> isIntegerFeaturesNull(batchSize);
      std::vector<std::vector<std::pair<int32_t, std::optional<StringView>>>>
          mapEntries(batchSize);
      std::vector<std::vector<std::pair<StringView, std::optional<int64_t>>>>
          featureEntries(batchSize);
      std::vector<std::vector<std::pair<int32_t, std::optional<double>>>>
          integerFeatureEntries(batchSize);
      for (vector_size_t row = 0; row < batchSize; ++row) {
        isMapNull[row] = random.chance(nullRateOf("m"));
        for (int32_t key = 0; key < 4 && !isMapNull[row]; ++key) {
          if (random.chance(0.4)) {
            mapEntries[row].emplace_back(key, randomString());
          }
        }
        isFeaturesNull[row] = random.chance(nullRateOf("features"));
        for (const auto* key : {"a", "b", "c", "d"}) {
          if (!isFeaturesNull[row] && random.chance(0.5)) {
            featureEntries[row].emplace_back(
                StringView(key),
                random.chance(0.1)
                    ? std::nullopt
                    : std::optional<int64_t>(random.uniform(0, 99)));
          }
        }
        isIntegerFeaturesNull[row] = random.chance(nullRateOf("ifeatures"));
        for (int32_t key = 1; key <= 4 && !isIntegerFeaturesNull[row]; ++key) {
          if (random.chance(0.5)) {
            integerFeatureEntries[row].emplace_back(
                key,
                random.chance(0.1)
                    ? std::nullopt
                    : std::optional<double>(
                          static_cast<double>(random.uniform(0, 9'999)) / 100));
          }
        }
      }
      const auto setNulls = [](BaseVector& vector,
                               const std::vector<bool>& isNull) {
        for (vector_size_t row = 0; row < vector.size(); ++row) {
          if (isNull[row]) {
            vector.setNull(row, true);
          }
        }
      };
      auto maps = vectorMaker_->mapVector<int32_t, StringView>(mapEntries);
      setNulls(*maps, isMapNull);
      auto features =
          vectorMaker_->mapVector<StringView, int64_t>(featureEntries);
      setNulls(*features, isFeaturesNull);
      auto integerFeatures =
          vectorMaker_->mapVector<int32_t, double>(integerFeatureEntries);
      setNulls(*integerFeatures, isIntegerFeaturesNull);

      batches.push_back(vectorMaker_->rowVector(
          fuzzColumns(),
          {
              vectorMaker_->flatVector<int64_t>(
                  batchSize, [&](auto row) { return firstRow + row; }),
              vectorMaker_->flatVectorNullable<int32_t>(i32),
              vectorMaker_->flatVectorNullable<int64_t>(i64),
              vectorMaker_->flatVectorNullable<bool>(flag),
              vectorMaker_->flatVectorNullable<double>(d),
              vectorMaker_->flatVectorNullable<float>(r),
              vectorMaker_->flatVectorNullable<StringView>(str),
              vectorMaker_->flatVectorNullable<Timestamp>(ts),
              structs,
              vectorMaker_->arrayVectorNullable<int32_t>(arrays),
              maps,
              features,
              integerFeatures,
          }));
      firstRow += batchSize;
    }
    writeData(
        batches,
        {"key"},
        /*flatMapColumns=*/{{"features", {}}, {"ifeatures", {}}},
        /*stripeSize=*/random.pick(std::vector<uint64_t>{2 << 10, 8 << 10}));
    return batches;
  }

  // Value domain of a subfield the filter fuzzer filters on.
  enum class FuzzKind {
    kInteger,
    kBoolean,
    kDouble,
    kReal,
    kString,
    kTimestamp,
    // A struct, array or map, which takes only null filters.
    kComplex,
  };

  // A subfield the filter fuzzer filters on. 'lower' and 'upper' bound the
  // numeric values of the fuzzed data, for filters on keys the file lacks.
  struct FuzzTarget {
    std::string subfield;
    FuzzKind kind;
    int64_t lower{0};
    int64_t upper{0};
  };

  static std::vector<FuzzTarget> fuzzTargets(vector_size_t numRows) {
    return {
        {"key", FuzzKind::kInteger, -1, numRows},
        {"i32", FuzzKind::kInteger, 0, 99},
        {"i64", FuzzKind::kInteger, 0, 999'999},
        {"flag", FuzzKind::kBoolean},
        {"d", FuzzKind::kDouble, 0, 100},
        {"r", FuzzKind::kReal, 0, 100},
        {"str", FuzzKind::kString},
        {"ts", FuzzKind::kTimestamp, 0, 9'999},
        {"s.x", FuzzKind::kInteger, 0, 49},
        {"s.y", FuzzKind::kString},
        {"s.inner.z", FuzzKind::kInteger, 0, 19},
        {"s", FuzzKind::kComplex},
        {"s.inner", FuzzKind::kComplex},
        {"arr", FuzzKind::kComplex},
        {"m", FuzzKind::kComplex},
        {"features", FuzzKind::kComplex},
        {"features[\"a\"]", FuzzKind::kInteger, 0, 99},
        {"features[\"b\"]", FuzzKind::kInteger, 0, 99},
        {"features[\"d\"]", FuzzKind::kInteger, 0, 99},
        {"features[\"zz\"]", FuzzKind::kInteger, 0, 99},
        {"ifeatures", FuzzKind::kComplex},
        {"ifeatures[1]", FuzzKind::kDouble, 0, 100},
        {"ifeatures[3]", FuzzKind::kDouble, 0, 100},
        {"ifeatures[99]", FuzzKind::kDouble, 0, 100},
    };
  }

  // Returns up to 'count' values of 'subfield' from random rows of 'batches'.
  // Returns fewer when the data holds few non-null values, and none for a
  // flat map key the file lacks.
  static std::vector<LocatedValue> sampleFuzzValues(
      FuzzRandom& random,
      const std::vector<RowVectorPtr>& batches,
      const std::string& subfield,
      int64_t count) {
    const Subfield path(subfield);
    std::vector<LocatedValue> values;
    for (int64_t attempt = 0;
         attempt < 10 * count && static_cast<int64_t>(values.size()) < count;
         ++attempt) {
      const auto& batch = random.pick(batches);
      const auto value = locateValue(
          *batch,
          path,
          static_cast<vector_size_t>(random.uniform(0, batch->size() - 1)));
      if (value.has_value()) {
        values.push_back(*value);
      }
    }
    return values;
  }

  // Makes a random filter on 'target'. Its values come from the rows of
  // 'batches', so that it passes some of them, or from the bounds of 'target'
  // when the data holds no value.
  static std::shared_ptr<velox::common::Filter> makeFuzzFilter(
      FuzzRandom& random,
      const FuzzTarget& target,
      const std::vector<RowVectorPtr>& batches) {
    const bool nullAllowed = random.chance(0.3);
    if (target.kind == FuzzKind::kComplex || random.chance(0.15)) {
      if (random.chance(0.5)) {
        return std::make_shared<velox::common::IsNull>();
      }
      return std::make_shared<velox::common::IsNotNull>();
    }
    const auto samples = sampleFuzzValues(
        random, batches, target.subfield, random.uniform(2, 8));
    // Exclusive bounds only on a range that holds more than one value.
    const auto exclusive = [&](bool singleValue) {
      return !singleValue && random.chance(0.3);
    };
    switch (target.kind) {
      case FuzzKind::kInteger: {
        std::vector<int64_t> values;
        values.reserve(samples.size());
        for (const auto& sample : samples) {
          values.push_back(int64Of(sample));
        }
        if (values.empty()) {
          values = {
              random.uniform(target.lower, target.upper),
              random.uniform(target.lower, target.upper),
          };
        }
        if (random.chance(0.5)) {
          const auto [lower, upper] =
              std::minmax(values.front(), values.back());
          return std::make_shared<velox::common::BigintRange>(
              lower, upper, nullAllowed);
        }
        return velox::common::createBigintValues(values, nullAllowed);
      }
      case FuzzKind::kBoolean:
        return std::make_shared<velox::common::BoolValue>(
            samples.empty() ? random.chance(0.5)
                            : valueOf<bool>(samples.front()),
            nullAllowed);
      case FuzzKind::kDouble: {
        std::vector<double> values;
        values.reserve(samples.size());
        for (const auto& sample : samples) {
          values.push_back(valueOf<double>(sample));
        }
        if (values.empty()) {
          values = {
              static_cast<double>(random.uniform(target.lower, target.upper)),
              static_cast<double>(random.uniform(target.lower, target.upper)),
          };
        }
        const auto [lower, upper] = std::minmax(values.front(), values.back());
        return std::make_shared<velox::common::DoubleRange>(
            lower,
            /*lowerUnbounded=*/false,
            /*lowerExclusive=*/exclusive(lower == upper),
            upper,
            /*upperUnbounded=*/false,
            /*upperExclusive=*/exclusive(lower == upper),
            nullAllowed);
      }
      case FuzzKind::kReal: {
        std::vector<float> values;
        values.reserve(samples.size());
        for (const auto& sample : samples) {
          values.push_back(valueOf<float>(sample));
        }
        if (values.empty()) {
          values = {
              static_cast<float>(random.uniform(target.lower, target.upper)),
              static_cast<float>(random.uniform(target.lower, target.upper)),
          };
        }
        const auto [lower, upper] = std::minmax(values.front(), values.back());
        return std::make_shared<velox::common::FloatRange>(
            lower,
            /*lowerUnbounded=*/false,
            /*lowerExclusive=*/exclusive(lower == upper),
            upper,
            /*upperUnbounded=*/false,
            /*upperExclusive=*/exclusive(lower == upper),
            nullAllowed);
      }
      case FuzzKind::kString: {
        std::vector<std::string> values;
        values.reserve(samples.size());
        for (const auto& sample : samples) {
          values.emplace_back(valueOf<StringView>(sample));
        }
        if (values.empty()) {
          values = {random.pick(fuzzStrings()), random.pick(fuzzStrings())};
        }
        if (random.chance(0.5)) {
          values.emplace_back("absent");
          return std::make_shared<velox::common::BytesValues>(
              values, nullAllowed);
        }
        const auto [lower, upper] = std::minmax(values.front(), values.back());
        return std::make_shared<velox::common::BytesRange>(
            lower,
            /*lowerUnbounded=*/false,
            /*lowerExclusive=*/exclusive(lower == upper),
            upper,
            /*upperUnbounded=*/false,
            /*upperExclusive=*/exclusive(lower == upper),
            nullAllowed);
      }
      case FuzzKind::kTimestamp: {
        std::vector<Timestamp> values;
        values.reserve(samples.size());
        for (const auto& sample : samples) {
          values.push_back(valueOf<Timestamp>(sample));
        }
        if (values.empty()) {
          values = {
              Timestamp(random.uniform(target.lower, target.upper), 0),
              Timestamp(random.uniform(target.lower, target.upper), 0),
          };
        }
        const auto [lower, upper] = std::minmax(values.front(), values.back());
        return std::make_shared<velox::common::TimestampRange>(
            lower, upper, nullAllowed);
      }
      case FuzzKind::kComplex:
        break;
    }
    VELOX_UNREACHABLE();
  }

  // One random case of the filter fuzzer.
  struct FuzzCase {
    velox::common::SubfieldFilters filters;
    // Returned subfields: 'key', other whole columns and flat map keys.
    std::vector<std::string> output;
    // Returned columns, in schema order.
    std::vector<std::string> outputColumns;
    // Returned keys of 'features' and of 'ifeatures'.
    std::vector<StringView> returnedFeatures;
    std::vector<int32_t> returnedIntegerFeatures;
    std::vector<velox::serializer::EncodedKeyBounds> keyBounds;
    // 'keyBounds' as text, for tracing.
    std::vector<std::string> requestBounds;
    NimbleIndexProjector::Options options;

    std::string debugString() const {
      std::vector<std::string> filterStrings;
      for (const auto& [subfield, filter] : filters) {
        filterStrings.push_back(
            fmt::format("{} {}", subfield.toString(), filter->toString()));
      }
      return fmt::format(
          "filters [{}], output [{}], requests [{}], maxRows {}, maxBytes {}, "
          "maxRowsPerRequest {}, maxOverfetchRowsRatio {}, needResumeKey {}",
          join(filterStrings),
          join(output),
          join(requestBounds),
          options.maxRows,
          options.maxBytes,
          options.maxRowsPerRequest,
          options.maxOverfetchRowsRatio,
          options.needResumeKey);
    }
  };

  FuzzCase makeFuzzCase(
      FuzzRandom& random,
      const std::vector<RowVectorPtr>& batches,
      vector_size_t numRows) {
    FuzzCase fuzzCase;
    // 'key' has a stream in every stripe, so the filtered projector skips no
    // stripe that the unfiltered one reads.
    fuzzCase.output.emplace_back("key");
    for (const auto* column :
         {"i32", "i64", "flag", "d", "r", "str", "ts", "s", "arr", "m"}) {
      if (random.chance(0.35)) {
        fuzzCase.output.emplace_back(column);
      }
    }
    for (const auto* key : {"a", "b", "c", "d", "zz"}) {
      if (random.chance(0.3)) {
        fuzzCase.output.push_back(fmt::format("features[\"{}\"]", key));
        fuzzCase.returnedFeatures.emplace_back(key);
      }
    }
    for (const int32_t key : {1, 2, 3, 4, 99}) {
      if (random.chance(0.3)) {
        fuzzCase.output.push_back(fmt::format("ifeatures[{}]", key));
        fuzzCase.returnedIntegerFeatures.push_back(key);
      }
    }

    auto targets = fuzzTargets(numRows);
    random.shuffle(targets);
    const auto numFilters = random.uniform(1, 3);
    for (int64_t i = 0; i < numFilters; ++i) {
      fuzzCase.filters.emplace(
          Subfield(targets[i].subfield),
          makeFuzzFilter(random, targets[i], batches));
    }
    // A filter on a flat map column itself needs one of its keys loaded.
    const auto loadsKeyOf = [&](const std::string& column) {
      const auto isKey = [&](const Subfield& subfield) {
        return subfield.baseName() == column && subfield.path().size() > 1;
      };
      return std::any_of(
                 fuzzCase.output.begin(),
                 fuzzCase.output.end(),
                 [&](const auto& output) { return isKey(Subfield(output)); }) ||
          std::any_of(
                 fuzzCase.filters.begin(),
                 fuzzCase.filters.end(),
                 [&](const auto& entry) { return isKey(entry.first); });
    };
    if (fuzzCase.filters.contains(Subfield("features")) &&
        !loadsKeyOf("features")) {
      fuzzCase.output.emplace_back("features[\"b\"]");
      fuzzCase.returnedFeatures.emplace_back("b");
    }
    if (fuzzCase.filters.contains(Subfield("ifeatures")) &&
        !loadsKeyOf("ifeatures")) {
      fuzzCase.output.emplace_back("ifeatures[2]");
      fuzzCase.returnedIntegerFeatures.push_back(2);
    }
    for (const auto& column : fuzzColumns()) {
      if (std::any_of(
              fuzzCase.output.begin(),
              fuzzCase.output.end(),
              [&](const auto& output) {
                return Subfield(output).baseName() == column;
              })) {
        fuzzCase.outputColumns.push_back(column);
      }
    }

    const auto type = rowType();
    const auto numRequests = random.uniform(1, 6);
    for (int64_t i = 0; i < numRequests; ++i) {
      if (random.chance(0.3)) {
        const auto key = random.uniform(-2, numRows + 2);
        fuzzCase.keyBounds.push_back(makePointLookup(type, {"key"}, key));
        fuzzCase.requestBounds.push_back(std::to_string(key));
        continue;
      }
      const auto lower = random.uniform(-5, numRows);
      const auto upper = lower + random.uniform(1, numRows / 2);
      fuzzCase.keyBounds.push_back(
          makeRangeLookup(type, {"key"}, lower, upper));
      fuzzCase.requestBounds.push_back(fmt::format("[{}, {})", lower, upper));
    }

    auto& options = fuzzCase.options;
    options.needResumeKey = random.chance(0.8);
    if (random.chance(0.4)) {
      options.maxRowsPerRequest = random.uniform(1, numRows / 4);
    }
    if (random.chance(0.3)) {
      options.maxRows = random.uniform(1, numRows / 2);
    }
    if (random.chance(0.3)) {
      options.maxBytes = random.uniform(512, 16 << 10);
    }
    options.maxOverfetchRowsRatio = random.pick(std::vector<double>{1.0, 0.0});
    return fuzzCase;
  }

  // Returns the subfields a filtered projector of 'fuzzCase' loads: the
  // returned ones, then the filtered ones that no returned subfield covers.
  static std::vector<Subfield> fuzzLoadedSubfields(const FuzzCase& fuzzCase) {
    const auto output = toSubfields(fuzzCase.output);
    auto loaded = toSubfields(fuzzCase.output);
    for (const auto& [subfield, _] : fuzzCase.filters) {
      if (std::none_of(
              output.begin(), output.end(), [&](const auto& outputSubfield) {
                return outputSubfield.isPrefix(subfield);
              })) {
        loaded.push_back(subfield.clone());
      }
    }
    return loaded;
  }

  // Returns, for each request, the rows that the projectRows() output of
  // 'unfiltered' holds and the filters of 'fuzzCase' pass, narrowed to the
  // returned columns and flat map keys, or null for no rows, and the resume
  // key. 'unfiltered' projects the subfields the filtered projector loads, so
  // the two plan the same rows.
  std::vector<std::pair<RowVectorPtr, std::optional<std::string>>>
  expectedFuzzResponses(
      const FuzzCase& fuzzCase,
      NimbleIndexProjector& unfiltered,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options) {
    const auto result = projectRows(unfiltered, request, options);
    std::vector<std::pair<RowVectorPtr, std::optional<std::string>>> expected;
    expected.reserve(result.responses.size());
    for (const auto& response : result.responses) {
      auto rows = selectRows(
          result.values,
          response.offset,
          response.size,
          fuzzCase.outputColumns,
          [&](const RowVector& rowVector, vector_size_t row) {
            return passesFilters(rowVector, row, fuzzCase.filters);
          });
      if (rows->size() == 0) {
        rows = nullptr;
      }
      if (rows != nullptr && rows->type()->asRow().containsChild("features")) {
        rows = withMapKeys<StringView>(
            rows, "features", fuzzCase.returnedFeatures, leafPool_.get());
      }
      if (rows != nullptr && rows->type()->asRow().containsChild("ifeatures")) {
        rows = withMapKeys<int32_t>(
            rows,
            "ifeatures",
            fuzzCase.returnedIntegerFeatures,
            leafPool_.get());
      }
      expected.emplace_back(std::move(rows), response.resumeKey);
    }
    return expected;
  }

  // A request's rows from projectRows() of a filtered projector, and its
  // resume key.
  struct FuzzResponse {
    RowVectorPtr rows;
    std::optional<std::string> resumeKey;
  };

  // Projects 'request' with 'filtered' and checks projectRows() and
  // projectStreams() against expectedFuzzResponses(). Returns the
  // projectRows() response of each request.
  std::vector<FuzzResponse> verifyFuzzRound(
      const FuzzCase& fuzzCase,
      NimbleIndexProjector& filtered,
      NimbleIndexProjector& unfiltered,
      const index::IndexLookup::LookupRequest& request,
      const NimbleIndexProjector::Options& options) {
    const auto expected =
        expectedFuzzResponses(fuzzCase, unfiltered, request, options);
    const auto rows = projectRows(filtered, request, options);
    const auto streams = filtered.projectStreams(request, options);
    std::vector<FuzzResponse> responses;
    if (rows.responses.size() != expected.size() ||
        streams.responses.size() != expected.size()) {
      ADD_FAILURE() << "Response counts differ: projectRows "
                    << rows.responses.size() << ", projectStreams "
                    << streams.responses.size() << ", expected "
                    << expected.size();
      return responses;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
      SCOPED_TRACE(fmt::format("request {}", i));
      const auto& [expectedRows, expectedResumeKey] = expected[i];
      const auto& response = rows.responses[i];
      auto actualRows = std::static_pointer_cast<RowVector>(
          rows.values->slice(response.offset, response.size));
      const auto& slices = streams.responses[i].slices;
      if (expectedRows == nullptr) {
        EXPECT_EQ(response.size, 0);
        // The resume key of a request without rows travels in a header-only
        // slice.
        EXPECT_EQ(slices.size(), expectedResumeKey.has_value() ? 1U : 0U);
        for (const auto& slice : slices) {
          EXPECT_EQ(readEmbeddedRowRange(slice).numRows(), 0);
        }
      } else if (slices.empty()) {
        velox::test::assertEqualVectors(expectedRows, actualRows);
        ADD_FAILURE() << "projectStreams() returned no slices";
      } else {
        velox::test::assertEqualVectors(expectedRows, actualRows);
        velox::test::assertEqualVectors(
            expectedRows, deserializeSlices(filtered, slices));
      }
      EXPECT_EQ(response.resumeKey, expectedResumeKey);
      EXPECT_EQ(streams.responses[i].resumeKey, expectedResumeKey);
      responses.push_back({std::move(actualRows), response.resumeKey});
    }
    return responses;
  }

  // Checks that the rows of 'pieces', in order, are the rows of 'expected', or
  // that there are none when 'expected' is null.
  static void expectSameRows(
      const std::vector<RowVectorPtr>& pieces,
      const RowVectorPtr& expected) {
    vector_size_t expectedRow{0};
    for (const auto& piece : pieces) {
      for (vector_size_t row = 0; row < piece->size(); ++row) {
        ASSERT_NE(expected, nullptr);
        ASSERT_LT(expectedRow, expected->size());
        ASSERT_TRUE(piece->equalValueAt(expected.get(), row, expectedRow))
            << "row " << expectedRow << ": expected "
            << expected->toString(expectedRow) << " got "
            << piece->toString(row);
        ++expectedRow;
      }
    }
    EXPECT_EQ(expectedRow, expected == nullptr ? 0 : expected->size());
  }
};

// Reads 'column' of 'rows' as a nullable int64 at 'row'.
std::optional<int64_t>
int64At(const RowVector& rows, const std::string& column, vector_size_t row) {
  const auto& vector = rows.childAt(column);
  if (vector->isNullAt(row)) {
    return std::nullopt;
  }
  if (vector->typeKind() == TypeKind::INTEGER) {
    return vector->asChecked<SimpleVector<int32_t>>()->valueAt(row);
  }
  return vector->asChecked<SimpleVector<int64_t>>()->valueAt(row);
}

TEST_P(NimbleIndexProjectorFilterTest, returnsUnfilteredRowsThatPassFilters) {
  writeTestData();
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("a"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/2, /*upper=*/4, /*nullAllowed=*/false));
  filters.emplace(Subfield("b"), std::make_shared<velox::common::IsNotNull>());
  filters.emplace(
      Subfield("s.x"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/60,
          std::numeric_limits<int64_t>::max(),
          /*nullAllowed=*/false));
  const auto predicate = [](const RowVector& rows, vector_size_t row) {
    const auto a = int64At(rows, "a", row);
    if (!a.has_value() || *a < 2 || *a > 4) {
      return false;
    }
    if (rows.childAt("b")->isNullAt(row)) {
      return false;
    }
    const auto& structs = rows.childAt("s");
    if (structs->isNullAt(row)) {
      return false;
    }
    const auto& x = structs->asChecked<RowVector>()->childAt("x");
    return !x->isNullAt(row) &&
        x->asChecked<SimpleVector<int64_t>>()->valueAt(row) >= 60;
  };
  const auto request = makeRequest();
  const auto expected =
      expectedResponses({"a", "b", "s"}, {"a", "s"}, *request, {}, predicate);
  // Key 33 has a null 's', key 34 passes, and key 35 has a = 5.
  ASSERT_EQ(expected[2]->size(), 0);
  ASSERT_EQ(expected[3]->size(), 1);
  ASSERT_EQ(expected[4]->size(), 0);

  auto projector = createFilteredProjector(toSubfields({"a", "s"}), filters);
  EXPECT_EQ(
      projector->projectedNimbleType()->asRow().childrenCount(), size_t{2});
  verifyResponses(*projector, *request, {}, expected);
  EXPECT_GT(projector->stats().numFilterInputRows, 0);
}

TEST_P(NimbleIndexProjectorFilterTest, filtersNullsOfComplexColumns) {
  writeTestData();
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("arr"), std::make_shared<velox::common::IsNotNull>());
  filters.emplace(Subfield("s"), std::make_shared<velox::common::IsNull>());
  const auto predicate = [](const RowVector& rows, vector_size_t row) {
    return !rows.childAt("arr")->isNullAt(row) &&
        rows.childAt("s")->isNullAt(row);
  };
  const auto request = makeRequest();
  const auto expected =
      expectedResponses({"key", "s", "arr"}, {"key"}, *request, {}, predicate);
  // Key 33 has a null 's'; keys 34 and 35 do not.
  ASSERT_EQ(expected[2]->size(), 1);
  ASSERT_EQ(expected[3]->size(), 0);
  ASSERT_EQ(expected[4]->size(), 0);

  auto projector = createFilteredProjector(toSubfields({"key"}), filters);
  verifyResponses(*projector, *request, {}, expected);
}

TEST_P(NimbleIndexProjectorFilterTest, filtersNullableColumnAtScatteredRows) {
  // 'd' is null where key % 3 == 0. Point lookups of keys 1 and 5 read rows 1
  // and 5 of one stripe around the null at row 3, and the column readers load
  // rows a full SIMD width at a time.
  writeData(
      {vectorMaker_->rowVector(
          {"key", "d"},
          {vectorMaker_->flatVector<int64_t>(
               kRowsPerBatch, [](auto row) { return row; }),
           vectorMaker_->flatVector<double>(
               kRowsPerBatch,
               [](auto row) { return static_cast<double>(row) * 0.5; },
               [](auto row) { return row % 3 == 0; })})},
      {"key"});
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("d"),
      std::make_shared<velox::common::DoubleRange>(
          /*lower=*/0.0,
          /*lowerUnbounded=*/false,
          /*lowerExclusive=*/false,
          /*upper=*/1'000.0,
          /*upperUnbounded=*/false,
          /*upperExclusive=*/false,
          /*nullAllowed=*/false));
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makePointLookup(rowType(), {"key"}, 1),
      makePointLookup(rowType(), {"key"}, 5),
  });
  const auto expected = expectedResponses(
      {"key", "d"},
      {"key", "d"},
      *request,
      {},
      [](const RowVector& rows, vector_size_t row) {
        return !rows.childAt("d")->isNullAt(row);
      });
  auto projector = createFilteredProjector(toSubfields({"key", "d"}), filters);
  verifyResponses(*projector, *request, {}, expected);
}

TEST_P(NimbleIndexProjectorFilterTest, returnsEveryColumnKind) {
  writeEveryColumnType();
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("bucket"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/1, /*upper=*/2, /*nullAllowed=*/false));
  const auto predicate = [](const RowVector& rows, vector_size_t row) {
    const auto bucket = int64At(rows, "bucket", row);
    return bucket.has_value() && *bucket >= 1 && *bucket <= 2;
  };
  const auto withBucket = [](std::vector<std::string> columns) {
    columns.emplace_back("bucket");
    return columns;
  };
  const auto request = makeRequest();
  {
    SCOPED_TRACE("projectRows");
    const std::vector<std::string> output{
        "key",
        "flag",
        "d",
        "ts",
        "str",
        "arr",
        "m",
        "s",
        "features[\"a\"]",
        "features[\"b\"]",
        "features[\"missing\"]",
        "darr",
        "dmap",
    };
    const auto expected = expectedResponses(
        withBucket(output),
        {"key",
         "flag",
         "d",
         "ts",
         "str",
         "arr",
         "m",
         "s",
         "features",
         "darr",
         "dmap"},
        *request,
        {},
        predicate);
    auto projector = createFilteredProjector(toSubfields(output), filters);
    verifyRows(*projector, *request, {}, expected);
  }
  {
    // The Deserializer reads no dictionary arrays or deduplicated maps.
    SCOPED_TRACE("projectStreams");
    const std::vector<std::string> output{
        "key",
        "flag",
        "d",
        "ts",
        "str",
        "arr",
        "m",
        "s",
        "features[\"a\"]",
        "features[\"b\"]",
        "features[\"missing\"]",
    };
    const auto expected = expectedResponses(
        withBucket(output),
        {"key", "flag", "d", "ts", "str", "arr", "m", "s", "features"},
        *request,
        {},
        predicate);
    auto projector = createFilteredProjector(toSubfields(output), filters);
    verifyStreams(*projector, *request, {}, expected);
  }
}

TEST_P(NimbleIndexProjectorFilterTest, readsLargeStripesInSeveralReads) {
  // One stripe, so the request ranges below take several selective reads, and
  // the range around row 15'000 spans two of them.
  constexpr vector_size_t kRows{25'000};
  std::vector<std::string> strings(kRows);
  for (vector_size_t row = 0; row < kRows; ++row) {
    strings[row] = fmt::format("string-{:012}", row);
  }
  writeData(
      {vectorMaker_->rowVector(
          {"key", "bucket", "str"},
          {vectorMaker_->flatVector<int64_t>(
               kRows, [](auto row) { return static_cast<int64_t>(row); }),
           vectorMaker_->flatVector<int32_t>(
               kRows, [](auto row) { return static_cast<int32_t>(row % 4); }),
           vectorMaker_->flatVector<StringView>(
               kRows, [&](auto row) { return StringView(strings[row]); })})},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/64 << 20);
  ASSERT_EQ(openSinkTablet()->stripeCount(), 1);
  const auto type =
      ROW({{"key", BIGINT()}, {"bucket", INTEGER()}, {"str", VARCHAR()}});
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(type, {"key"}, 5'000, 22'000),
      makeRangeLookup(type, {"key"}, 14'990, 15'010),
      makePointLookup(type, {"key"}, 15'001),
  });
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("bucket"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/1, /*upper=*/2, /*nullAllowed=*/false));
  const auto expected = expectedResponses(
      {"key", "bucket", "str"},
      {"key", "str"},
      *request,
      {},
      [](const RowVector& rows, vector_size_t row) {
        const auto bucket = int64At(rows, "bucket", row);
        return bucket.has_value() && *bucket >= 1 && *bucket <= 2;
      });
  ASSERT_EQ(expected[2]->size(), 1);

  auto projector =
      createFilteredProjector(toSubfields({"key", "str"}), filters);
  verifyResponses(*projector, *request, {}, expected);
}

TEST_P(NimbleIndexProjectorFilterTest, returnsHybridFlatMapStreams) {
  using Entry = std::pair<int32_t, std::optional<int64_t>>;
  constexpr vector_size_t kRows{4};
  const auto type =
      ROW({{"key", BIGINT()}, {"features", MAP(INTEGER(), BIGINT())}});
  const auto makeBatch = [&](int64_t firstKey,
                             const std::vector<std::vector<Entry>>& maps) {
    return vectorMaker_->rowVector(
        {"key", "features"},
        {vectorMaker_->flatVector<int64_t>(
             kRows, [firstKey](auto row) { return firstKey + row; }),
         vectorMaker_->mapVector<int32_t, int64_t>(maps)});
  };
  writeHybridFlatMapData(
      type,
      {
          makeBatch(0, {{{1, 10}, {2, 20}}, {{1, 11}, {7, 71}}, {{2, 22}}, {}}),
          makeBatch(4, {{{1, 14}}, {{7, 75}, {1, 15}}, {{2, 26}, {7, 76}}, {}}),
          makeBatch(8, {{{1, 18}, {2, 28}}, {{7, 79}}, {{1, 110}}, {{7, 711}}}),
      });
  const auto request = index::IndexLookup::LookupRequest::rangeScan({
      makeRangeLookup(type, {"key"}, 0, 3 * kRows),
      makePointLookup(type, {"key"}, 5),
  });
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("key"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/3, /*upper=*/9, /*nullAllowed=*/false));
  const auto expected = expectedStreamResponses(
      {"key", "features[1]", "features[7]"},
      {"features"},
      *request,
      {},
      [](const RowVector& rows, vector_size_t row) {
        const auto key = int64At(rows, "key", row);
        return key.has_value() && *key >= 3 && *key <= 9;
      });
  ASSERT_EQ(expected[0]->size(), 7);

  auto projector = createFilteredProjector(
      toSubfields({"features[1]", "features[7]"}), filters);
  ASSERT_TRUE(
      projector->projectedNimbleType()->asRow().childAt(0)->isHybridFlatMap());
  verifyStreams(*projector, *request, {}, expected);
  // projectRows() reads no Hybrid FlatMap columns, filtered or not.
  NIMBLE_ASSERT_THROW(
      projectRows(*projector, *request, {}),
      "Hybrid FlatMap projection requires group-aware projection");
}

TEST_P(NimbleIndexProjectorFilterTest, filterOnlyNullsDoNotRequireBarrier) {
  constexpr vector_size_t kRows{6};
  const auto skippedType = ROW({{"score", INTEGER()}});
  const auto type = ROW({
      {"key", BIGINT()},
      {"kept", INTEGER()},
      {"skipped", skippedType},
  });
  auto skipped = std::make_shared<RowVector>(
      leafPool_.get(),
      skippedType,
      nullptr,
      kRows,
      std::vector<VectorPtr>{vectorMaker_->flatVector<int32_t>(
          kRows, [](auto row) { return static_cast<int32_t>(100 + row); })});
  skipped->setNull(2, true);
  skipped->setNull(3, true);
  writeData(
      {vectorMaker_->rowVector(
          {"key", "kept", "skipped"},
          {vectorMaker_->flatVector<int64_t>(
               kRows, [](auto row) { return static_cast<int64_t>(row); }),
           vectorMaker_->flatVector<int32_t>(
               kRows, [](auto row) { return static_cast<int32_t>(10 + row); }),
           skipped})},
      {"key"},
      /*flatMapColumns=*/{},
      /*stripeSize=*/1 << 20);
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("skipped"), std::make_shared<velox::common::IsNotNull>());
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(type, {"key"}, 0, kRows)});

  // Rows 0, 1, 4 and 5 pass, so the stripe is packed whole with the null
  // stream of 'skipped' loaded but not returned.
  auto projector = createFilteredProjector(toSubfields({"kept"}), filters);
  const auto result = projector->projectStreams(*request, {});
  ASSERT_EQ(result.responses[0].slices.size(), 2);
  for (const auto& slice : result.responses[0].slices) {
    EXPECT_FALSE(readEmbeddedTabletChunkHeader(slice).requiredBarrier);
  }
}

TEST_P(NimbleIndexProjectorFilterTest, limitsBoundScannedRows) {
  writeTestData();
  NimbleIndexProjector::Options options;
  options.maxRowsPerRequest = 20;
  options.needResumeKey = true;
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(rowType(), {"key"}, 0, 300)});

  velox::common::SubfieldFilters passing;
  passing.emplace(
      Subfield("a"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/0, /*upper=*/4, /*nullAllowed=*/false));
  const auto expected = expectedResponses(
      {"key", "a"},
      {"key"},
      *request,
      options,
      [](const RowVector& rows, vector_size_t row) {
        return int64At(rows, "a", row) <= 4;
      });
  // The limit counts the 20 rows scanned, half of which pass.
  ASSERT_EQ(expected[0]->size(), 10);

  auto unfiltered = createProjector(toSubfields({"key"}));
  const auto unfilteredResult = unfiltered->projectStreams(*request, options);
  ASSERT_TRUE(unfilteredResult.responses[0].resumeKey.has_value());

  auto filtered = createFilteredProjector(toSubfields({"key"}), passing);
  verifyResponses(*filtered, *request, options, expected);
  EXPECT_EQ(
      filtered->projectStreams(*request, options).responses[0].resumeKey,
      unfilteredResult.responses[0].resumeKey);

  // A request whose scanned rows all fail still gets its resume key, in a
  // header-only slice for callers that keep only the slices.
  velox::common::SubfieldFilters failing;
  failing.emplace(
      Subfield("a"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/100, /*upper=*/200, /*nullAllowed=*/false));
  auto rejecting = createFilteredProjector(toSubfields({"key"}), failing);
  const auto rejected = rejecting->projectStreams(*request, options);
  EXPECT_EQ(
      rejected.responses[0].resumeKey, unfilteredResult.responses[0].resumeKey);
  ASSERT_EQ(rejected.responses[0].slices.size(), 1);
  const auto header =
      readEmbeddedTabletChunkHeader(rejected.responses[0].slices[0]);
  EXPECT_EQ(header.rowRange, RowRange(0, 0));
  EXPECT_EQ(header.resumeKey, unfilteredResult.responses[0].resumeKey);
}

TEST_P(NimbleIndexProjectorFilterTest, skipsStripesWithoutReturnedStreams) {
  // Stripe 1 holds feature "b" only, so a projection of feature "a" loads no
  // returned stream there, while the filter on 'key' still loads one.
  writeData(
      {singleFeatureBatch(0, "a"),
       singleFeatureBatch(kFeatureRowsPerBatch, "b"),
       singleFeatureBatch(2 * kFeatureRowsPerBatch, "a")},
      {"key"},
      /*flatMapColumns=*/{{"features", {}}},
      /*stripeSize=*/1);
  ASSERT_EQ(openSinkTablet()->stripeCount(), 3);
  const auto type = singleFeatureRowType();
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(type, {"key"}, 0, 3 * kFeatureRowsPerBatch)});

  std::vector<Subfield> output;
  output.emplace_back("features[\"a\"]");
  auto unfiltered = createProjector(output);
  const auto unfilteredRows = projectRows(*unfiltered, *request, {});

  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("key"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/2,
          std::numeric_limits<int64_t>::max(),
          /*nullAllowed=*/false));
  auto filtered = createFilteredProjector(output, filters);
  // The unfiltered projector skips stripe 1, and the filter drops keys 0
  // and 1 from stripe 0.
  ASSERT_EQ(unfilteredRows.values->size(), 2 * kFeatureRowsPerBatch);
  const auto expected = std::static_pointer_cast<RowVector>(
      unfilteredRows.values->slice(2, 2 * kFeatureRowsPerBatch - 2));
  verifyResponses(*filtered, *request, {}, {expected});
}

// A filtered projector returns the FlatMap columns that
// readFlatMapFieldAsStruct names as structs, as an unfiltered one does.
TEST_P(NimbleIndexProjectorFilterTest, returnsFlatMapsAsStructs) {
  writeData(
      {singleFeatureBatch(0, "a"),
       singleFeatureBatch(kFeatureRowsPerBatch, "a")},
      {"key"},
      /*flatMapColumns=*/{{"features", {}}});
  const auto type = singleFeatureRowType();
  const auto request = index::IndexLookup::LookupRequest::rangeScan(
      {makeRangeLookup(type, {"key"}, 0, 2 * kFeatureRowsPerBatch)});
  std::vector<Subfield> output;
  output.emplace_back("features[\"a\"]");
  dwio::common::ReaderOptions readerOptions(leafPool_.get());
  configureReaderOptions(
      readerOptions,
      /*setDataIoStats=*/true,
      /*setMetadataIoStats=*/true,
      /*setIndexIoStats=*/true,
      /*cacheData=*/false,
      /*verifyStreamChecksums=*/false);
  ensureTabletReaderCache();
  const folly::F14FastSet<std::string> structColumns{"features"};

  auto unfiltered = NimbleIndexProjector::create(
      *tabletReaderCache_,
      makeFileHandle(),
      output,
      structColumns,
      /*blockCache=*/nullptr,
      readerOptions);
  const auto unfilteredRows = projectRows(*unfiltered, *request, {});
  ASSERT_EQ(unfilteredRows.values->size(), 2 * kFeatureRowsPerBatch);
  ASSERT_TRUE(unfilteredRows.values->childAt(0)->type()->isRow());

  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("key"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/2,
          std::numeric_limits<int64_t>::max(),
          /*nullAllowed=*/false));
  auto filtered = NimbleIndexProjector::create(
      *tabletReaderCache_,
      makeFileHandle(),
      output,
      filters,
      structColumns,
      /*blockCache=*/nullptr,
      readerOptions);
  const auto rows = projectRows(*filtered, *request, {});
  velox::test::assertEqualVectors(
      unfilteredRows.values->slice(2, 2 * kFeatureRowsPerBatch - 2),
      rows.values);
}

TEST_P(NimbleIndexProjectorFilterTest, rejectsUnsupportedFilters) {
  writeTestData();
  const auto makeFilters = [](std::string_view subfield) {
    velox::common::SubfieldFilters filters;
    filters.emplace(
        Subfield(std::string{subfield}),
        std::make_shared<velox::common::IsNotNull>());
    return filters;
  };
  {
    SCOPED_TRACE("array element");
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(toSubfields({"key"}), makeFilters("arr[1]")),
        "Filters on map keys, map values or array elements remove entries "
        "instead of rows and are not supported");
  }
  {
    SCOPED_TRACE("unknown column");
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(toSubfields({"key"}), makeFilters("missing")),
        "Filter names a field that is not in the schema");
  }
  {
    SCOPED_TRACE("field of a scalar");
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(toSubfields({"key"}), makeFilters("a.x")),
        "Filter steps into a field that is not a struct");
  }
  {
    SCOPED_TRACE("iterator load");
    auto projector =
        createFilteredProjector(toSubfields({"key"}), makeFilters("b"));
    NIMBLE_ASSERT_USER_THROW(
        projector->loadStripeStreams(/*stripeOffset=*/0, /*numStripes=*/1),
        "A filtered projector cannot load stripes for iterators");
  }
}

TEST_P(NimbleIndexProjectorFilterTest, filtersOnFlatMapKeys) {
  writeEveryColumnType();
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("features[\"b\"]"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/300, /*upper=*/2'400, /*nullAllowed=*/false));
  // Feature "b" is key * 10 in rows whose key is a multiple of 3.
  const auto predicate = [](const RowVector& rows, vector_size_t row) {
    const auto b = mapValueAt<StringView, int64_t>(rows, "features", row, "b");
    return b.has_value() && *b >= 300 && *b <= 2'400;
  };
  const auto request = makeRequest();
  const auto expected = expectedResponses(
      {"key", "str", "features[\"b\"]"},
      {"key", "str"},
      *request,
      {},
      predicate);
  // Key 33 passes, and keys 34 and 35 are not multiples of 3.
  ASSERT_EQ(expected[2]->size(), 1);
  ASSERT_EQ(expected[3]->size(), 0);

  auto projector =
      createFilteredProjector(toSubfields({"key", "str"}), filters);
  verifyResponses(*projector, *request, {}, expected);
}

// Filtering a key of a returned flat map reads the flat map as a struct to
// select rows, then as a map at the selected rows.
TEST_P(NimbleIndexProjectorFilterTest, filtersOnKeysOfReturnedFlatMap) {
  writeEveryColumnType();
  velox::common::SubfieldFilters filters;
  filters.emplace(
      Subfield("features[\"a\"]"),
      std::make_shared<velox::common::BigintRange>(
          /*lower=*/20, /*upper=*/200, /*nullAllowed=*/false));
  // Feature "a" is the key in rows whose key is even.
  const auto predicate = [](const RowVector& rows, vector_size_t row) {
    const auto a = mapValueAt<StringView, int64_t>(rows, "features", row, "a");
    return a.has_value() && *a >= 20 && *a <= 200;
  };
  const auto request = makeRequest();
  {
    SCOPED_TRACE("filtered key returned");
    const std::vector<std::string> output{
        "key", "features[\"a\"]", "features[\"b\"]"};
    const auto expected =
        expectedResponses(output, {"key", "features"}, *request, {}, predicate);
    auto projector = createFilteredProjector(toSubfields(output), filters);
    verifyResponses(*projector, *request, {}, expected);
  }
  {
    SCOPED_TRACE("other keys returned");
    auto expected = expectedResponses(
        {"key", "features[\"b\"]", "features[\"c\"]", "features[\"a\"]"},
        {"key", "features"},
        *request,
        {},
        predicate);
    for (auto& rows : expected) {
      rows = withMapKeys<StringView>(
          rows, "features", {"b", "c"}, leafPool_.get());
    }
    auto projector = createFilteredProjector(
        toSubfields({"key", "features[\"b\"]", "features[\"c\"]"}), filters);
    verifyResponses(*projector, *request, {}, expected);
  }
}

// A key the file lacks is null in every row, whether or not the flat map is
// returned.
TEST_P(NimbleIndexProjectorFilterTest, filtersOnFlatMapKeyMissingFromFile) {
  writeEveryColumnType();
  const auto request = makeRequest();
  const std::vector<std::pair<std::shared_ptr<velox::common::Filter>, bool>>
      filtersAndOutcomes{
          {std::make_shared<velox::common::IsNull>(), true},
          {std::make_shared<velox::common::BigintRange>(
               /*lower=*/0, /*upper=*/100, /*nullAllowed=*/false),
           false},
          {std::make_shared<velox::common::BigintRange>(
               /*lower=*/0, /*upper=*/100, /*nullAllowed=*/true),
           true},
      };
  for (const bool returnFeatures : {false, true}) {
    for (const auto& [filter, passes] : filtersAndOutcomes) {
      SCOPED_TRACE(
          fmt::format(
              "returnFeatures {}, filter {}",
              returnFeatures,
              filter->toString()));
      std::vector<std::string> output{"key"};
      std::vector<std::string> outputColumns{"key"};
      if (returnFeatures) {
        output.emplace_back("features[\"a\"]");
        outputColumns.emplace_back("features");
      }
      auto loaded = output;
      loaded.emplace_back("features[\"missing\"]");
      velox::common::SubfieldFilters filters;
      filters.emplace(Subfield("features[\"missing\"]"), filter);
      auto expected = expectedResponses(
          loaded,
          outputColumns,
          *request,
          {},
          [passes](const RowVector& /*rows*/, vector_size_t /*row*/) {
            return passes;
          });
      if (returnFeatures) {
        for (auto& rows : expected) {
          rows =
              withMapKeys<StringView>(rows, "features", {"a"}, leafPool_.get());
        }
      }
      auto projector = createFilteredProjector(toSubfields(output), filters);
      verifyResponses(*projector, *request, {}, expected);
    }
  }
}

TEST_P(NimbleIndexProjectorFilterTest, filtersOnIntegerFlatMapKeys) {
  // 'ifeatures' is null where key % 11 == 0. Elsewhere key 1 holds key * 0.5
  // where the key is even, key 2 holds key * 1.5 where key % 3 == 0, null where
  // key % 9 == 0, and key 3 holds -key where key % 5 == 0.
  std::vector<RowVectorPtr> batches;
  for (int batch = 0; batch < kNumBatches; ++batch) {
    const int64_t firstKey = batch * kRowsPerBatch;
    std::vector<std::vector<std::pair<int32_t, std::optional<double>>>> maps(
        kRowsPerBatch);
    for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
      const auto key = firstKey + row;
      if (key % 11 == 0) {
        continue;
      }
      if (key % 2 == 0) {
        maps[row].emplace_back(1, static_cast<double>(key) * 0.5);
      }
      if (key % 3 == 0) {
        maps[row].emplace_back(
            2,
            key % 9 == 0
                ? std::nullopt
                : std::optional<double>(static_cast<double>(key) * 1.5));
      }
      if (key % 5 == 0) {
        maps[row].emplace_back(3, -static_cast<double>(key));
      }
    }
    auto features = vectorMaker_->mapVector<int32_t, double>(maps);
    for (vector_size_t row = 0; row < kRowsPerBatch; ++row) {
      if ((firstKey + row) % 11 == 0) {
        features->setNull(row, true);
      }
    }
    batches.push_back(vectorMaker_->rowVector(
        {"key", "ifeatures"},
        {vectorMaker_->flatVector<int64_t>(
             kRowsPerBatch, [&](auto row) { return firstKey + row; }),
         features}));
  }
  writeData(
      batches,
      {"key"},
      /*flatMapColumns=*/{{"ifeatures", {}}},
      /*stripeSize=*/2 << 10);
  ASSERT_GT(openSinkTablet()->stripeCount(), 1);
  const auto featureAt =
      [](const RowVector& rows, vector_size_t row, int32_t key) {
        return mapValueAt<int32_t, double>(rows, "ifeatures", row, key);
      };
  const auto request = makeRequest();
  {
    SCOPED_TRACE("value filter on a key of a returned flat map");
    velox::common::SubfieldFilters filters;
    filters.emplace(
        Subfield("ifeatures[2]"),
        std::make_shared<velox::common::DoubleRange>(
            /*lower=*/30.0,
            /*lowerUnbounded=*/false,
            /*lowerExclusive=*/false,
            /*upper=*/300.0,
            /*upperUnbounded=*/false,
            /*upperExclusive=*/false,
            /*nullAllowed=*/false));
    auto expected = expectedResponses(
        {"key", "ifeatures[1]", "ifeatures[3]", "ifeatures[2]"},
        {"key", "ifeatures"},
        *request,
        {},
        [&](const RowVector& rows, vector_size_t row) {
          const auto value = featureAt(rows, row, 2);
          return value.has_value() && *value >= 30.0 && *value <= 300.0;
        });
    for (auto& rows : expected) {
      rows = withMapKeys<int32_t>(rows, "ifeatures", {1, 3}, leafPool_.get());
    }
    auto projector = createFilteredProjector(
        toSubfields({"key", "ifeatures[1]", "ifeatures[3]"}), filters);
    verifyResponses(*projector, *request, {}, expected);
  }
  {
    SCOPED_TRACE("filter that allows nulls on a key of a returned flat map");
    velox::common::SubfieldFilters filters;
    filters.emplace(
        Subfield("ifeatures[1]"),
        std::make_shared<velox::common::DoubleRange>(
            /*lower=*/0.0,
            /*lowerUnbounded=*/false,
            /*lowerExclusive=*/false,
            /*upper=*/50.0,
            /*upperUnbounded=*/false,
            /*upperExclusive=*/false,
            /*nullAllowed=*/true));
    // Key 2 holds null values, which the returned maps keep.
    const std::vector<std::string> output{
        "key", "ifeatures[1]", "ifeatures[2]"};
    const auto expected = expectedResponses(
        output,
        {"key", "ifeatures"},
        *request,
        {},
        [&](const RowVector& rows, vector_size_t row) {
          const auto value = featureAt(rows, row, 1);
          return !value.has_value() || (*value >= 0.0 && *value <= 50.0);
        });
    auto projector = createFilteredProjector(toSubfields(output), filters);
    verifyResponses(*projector, *request, {}, expected);
  }
  {
    SCOPED_TRACE("null filters on a flat map and on its key");
    velox::common::SubfieldFilters filters;
    filters.emplace(
        Subfield("ifeatures"), std::make_shared<velox::common::IsNotNull>());
    filters.emplace(
        Subfield("ifeatures[3]"), std::make_shared<velox::common::IsNull>());
    // A key projection keeps the nulls of the flat map.
    const auto expected = expectedResponses(
        {"key", "ifeatures[3]"},
        {"key"},
        *request,
        {},
        [&](const RowVector& rows, vector_size_t row) {
          return !rows.childAt("ifeatures")->isNullAt(row) &&
              !featureAt(rows, row, 3).has_value();
        });
    auto projector = createFilteredProjector(toSubfields({"key"}), filters);
    verifyResponses(*projector, *request, {}, expected);
  }
  {
    SCOPED_TRACE("subscripts the key type cannot hold");
    const auto makeFilters = [](std::string_view subfield) {
      velox::common::SubfieldFilters filters;
      filters.emplace(
          Subfield(std::string{subfield}),
          std::make_shared<velox::common::IsNotNull>());
      return filters;
    };
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(
            toSubfields({"key"}), makeFilters("ifeatures[\"1\"]")),
        "Filter on a flat map with integer keys needs an integer subscript");
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(
            toSubfields({"key"}), makeFilters("ifeatures[4294967296]")),
        "Filter names a flat map key out of range of the key type");
  }
}

TEST_P(NimbleIndexProjectorFilterTest, rejectsUnsupportedFlatMapKeyFilters) {
  writeData(
      {singleFeatureBatch(0, "a")},
      {"key"},
      /*flatMapColumns=*/{{"features", {}}});
  struct TestParam {
    std::string subfield;
    std::string error;

    std::string debugString() const {
      return fmt::format("subfield {}", subfield);
    }
  };
  const std::vector<TestParam> testSettings{
      {"features[\"a\"].x",
       "Filters inside the value of a flat map key are not supported"},
      {"features[1]",
       "Filter on a flat map with string keys needs a string subscript"},
      {"features[*]",
       "Filters on map keys, map values or array elements remove entries "
       "instead of rows and are not supported"},
      {"features.a", "Filter steps into a field that is not a struct"},
      {"features",
       "A filter on a flat map column needs one of the column's keys among "
       "the returned or filtered subfields"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    velox::common::SubfieldFilters filters;
    filters.emplace(
        Subfield(testData.subfield),
        std::make_shared<velox::common::IsNotNull>());
    NIMBLE_ASSERT_USER_THROW(
        createFilteredProjector(toSubfields({"key"}), filters), testData.error);
  }
}

// Checks over random data, filters, returned subfields, requests and limits
// that a filtered projector returns the rows of the unfiltered projector of
// the same loaded subfields that pass the filters, with the same resume keys,
// and that continuing truncated requests from their resume keys returns the
// rows of one projection without limits.
TEST_P(NimbleIndexProjectorFilterTest, fuzzAgainstUnfilteredProjection) {
  constexpr uint32_t kNumSeeds{20};
  for (uint32_t seed = 0; seed < kNumSeeds; ++seed) {
    FuzzRandom random{seed};
    const auto numRows = static_cast<vector_size_t>(random.uniform(300, 1'200));
    const auto batches = writeFuzzData(random, numRows);
    const auto fuzzCase = makeFuzzCase(random, batches, numRows);
    SCOPED_TRACE(
        fmt::format(
            "seed {}, rows {}, {}", seed, numRows, fuzzCase.debugString()));
    auto unfiltered = createProjector(fuzzLoadedSubfields(fuzzCase));
    auto filtered =
        createFilteredProjector(toSubfields(fuzzCase.output), fuzzCase.filters);

    // Rows of each request of 'fuzzCase', over all rounds.
    std::vector<std::vector<RowVectorPtr>> requestRows(
        fuzzCase.keyBounds.size());
    // Request of 'fuzzCase' that each request of the round continues.
    std::vector<size_t> requestIndices(requestRows.size());
    std::iota(requestIndices.begin(), requestIndices.end(), 0);
    auto keyBounds = fuzzCase.keyBounds;
    for (int round = 0; !keyBounds.empty(); ++round) {
      ASSERT_LT(round, 1'000);
      SCOPED_TRACE(fmt::format("round {}", round));
      const auto request =
          index::IndexLookup::LookupRequest::rangeScan(keyBounds);
      const auto responses = verifyFuzzRound(
          fuzzCase, *filtered, *unfiltered, *request, fuzzCase.options);
      if (HasFailure()) {
        return;
      }
      std::vector<velox::serializer::EncodedKeyBounds> next;
      std::vector<size_t> nextIndices;
      for (size_t i = 0; i < responses.size(); ++i) {
        if (responses[i].rows->size() > 0) {
          requestRows[requestIndices[i]].push_back(responses[i].rows);
        }
        if (responses[i].resumeKey.has_value()) {
          next.push_back(
              velox::serializer::EncodedKeyBounds{
                  .lowerKey = responses[i].resumeKey,
                  .upperKey = keyBounds[i].upperKey,
              });
          nextIndices.push_back(requestIndices[i]);
        }
      }
      keyBounds = std::move(next);
      requestIndices = std::move(nextIndices);
    }
    if (!fuzzCase.options.needResumeKey) {
      continue;
    }
    const auto expected = expectedFuzzResponses(
        fuzzCase,
        *unfiltered,
        *index::IndexLookup::LookupRequest::rangeScan(fuzzCase.keyBounds),
        {});
    ASSERT_EQ(expected.size(), requestRows.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      SCOPED_TRACE(fmt::format("request {} over all rounds", i));
      expectSameRows(requestRows[i], expected[i].first);
    }
    if (HasFailure()) {
      return;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllCacheParams,
    NimbleIndexProjectorFilterTest,
    ::testing::ValuesIn(NimbleIndexProjectorFilterTest::getTestParams()),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return fmt::format(
          "cacheMeta{}_pin{}",
          info.param.cacheMetadata ? "On" : "Off",
          info.param.pinMetadata ? "On" : "Off");
    });

} // namespace
} // namespace facebook::nimble::test
