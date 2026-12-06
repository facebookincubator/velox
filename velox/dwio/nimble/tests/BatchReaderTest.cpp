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
#include <folly/system/HardwareConcurrency.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "folly/FileUtil.h"
#include "folly/Random.h"
#include "folly/executors/CPUThreadPoolExecutor.h"
#include "folly/executors/ManualExecutor.h"
#include "velox/common/Casts.h"
#include "velox/common/base/BitUtil.h"
#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/FileHandle.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/caching/ScanTracker.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/io/Options.h"
#include "velox/common/memory/MallocAllocator.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/dwio/common/ColumnSelector.h"
#include "velox/dwio/common/OnDemandUnitLoader.h"
#include "velox/dwio/common/ParallelUnitLoader.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/ChunkedStream.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/common/SharedDictionaryConfig.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/common/tests/NimbleFileWriter.h"
#include "velox/dwio/nimble/common/tests/TestUtils.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/reader/BatchReader.h"
#include "velox/dwio/nimble/reader/NimbleReaderFactory.h"
#include "velox/dwio/nimble/serializer/Options.h"
#include "velox/dwio/nimble/tablet/BlockCache.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/tests/TabletTestUtils.h"
#include "velox/dwio/nimble/tests/HybridFlatMapGroup.h"
#include "velox/dwio/nimble/tests/SharedDictionaryTestUtils.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/type/CppToType.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatMapVector.h"
#include "velox/vector/NullsBuilder.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorMaker.h"

using namespace facebook;

DEFINE_string(
    output_test_file_path,
    "",
    "If provided, files created during tests will be writtern to this path. "
    "Each test will overwrite the previous file, so this is mainly useful when a single test is executed.");

DEFINE_uint32(
    reader_tests_seed,
    0,
    "If provided, this seed will be used when executing tests. "
    "Otherwise, a random seed will be used.");

using nimble::test::makeSharedDictionaryInput;
using nimble::test::SharedDictionarySource;
using nimble::test::SharedDictionaryTestResolver;
using nimble::test::sharedDictionaryValueUniverse;
using nimble::test::sharedDictionaryWriterOptions;
using nimble::test::writeWithRandomStripes;
using nimble::testing::TrackingReadFile;

namespace {

using nimble::test::makeTestTabletOptions;

struct VeloxMapGeneratorConfig {
  // A RowType containing a group of map feature column types.
  std::shared_ptr<const velox::RowType> featureTypes{};

  velox::TypeKind keyType{};

  std::string stringKeyPrefix = "test_";

  // Maximum number of key value pairs per row in a map column.
  uint32_t maxNumKVPerRow = 10;

  // If true, produces map columns containing different number of key value
  // pairs in each row. Otherwise, every row will have 'maxNumKVPerRow' key
  // value pairs.
  bool variantNumKV = true;

  unsigned long seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                                   : folly::Random::rand32();
  bool hasNulls = true;

  // TODO: Put VeloxFuzzer::Options directly inside VeloxMapGeneratorConfig.
  // Length of generated string field.
  uint32_t stringLength = 20;

  // If true, generated string field will have variable length, maxing at
  // 'stringLength'.
  bool stringVariableLength = true;

  bool allowConstant = true;
};

// Generates a RowVector containing a set of feature MapVector with
// fixed set of keys in each row.
class VeloxMapGenerator {
 public:
  VeloxMapGenerator(
      velox::memory::MemoryPool* pool,
      VeloxMapGeneratorConfig config)
      : leafPool_{pool}, config_{config}, rng_(config_.seed), buffer_(*pool) {
    LOG(INFO) << "seed: " << config_.seed;
  }

  velox::VectorPtr generateBatch(velox::vector_size_t numRows) {
    auto offsets = velox::allocateOffsets(numRows, leafPool_);
    auto rawOffsets = offsets->template asMutable<velox::vector_size_t>();
    auto sizes = velox::allocateSizes(numRows, leafPool_);
    auto rawSizes = sizes->template asMutable<velox::vector_size_t>();
    velox::vector_size_t childSize = 0;
    for (auto i = 0; i < numRows; ++i) {
      rawOffsets[i] = childSize;
      auto numMapKV = config_.variantNumKV
          ? folly::Random::rand32(rng_) % (config_.maxNumKVPerRow + 1)
          : config_.maxNumKVPerRow;
      rawSizes[i] = numMapKV;
      childSize += numMapKV;
    }

    // create keys
    auto keys = generateKeys(numRows, childSize, rawSizes);
    auto offset = 0;

    // encode keys
    if (folly::Random::oneIn(2, rng_)) {
      offset = 0;
      auto indices = velox::AlignedBuffer::allocate<velox::vector_size_t>(
          childSize, leafPool_);
      auto rawIndices = indices->asMutable<velox::vector_size_t>();
      for (auto i = 0; i < numRows; ++i) {
        auto mapSize = rawSizes[i];
        for (auto j = 0; j < mapSize; ++j) {
          rawIndices[offset + j] = offset + mapSize - j - 1;
        }
        offset += mapSize;
      }
      keys = velox::BaseVector::wrapInDictionary(
          nullptr, indices, childSize, keys);
    }

    velox::VectorFuzzer fuzzer(
        {
            .vectorSize = static_cast<size_t>(childSize),
            .nullRatio = config_.hasNulls ? 0.1 : 0,
            .dictionaryHasNulls = config_.hasNulls,
            .stringLength = config_.stringLength,
            .stringVariableLength = config_.stringVariableLength,
            .containerLength = 5,
            .containerVariableLength = true,
            .allowConstantVector = config_.allowConstant,
        },
        leafPool_,
        config_.seed);

    // Generate a random null vector.
    velox::NullsBuilder builder{numRows, leafPool_};
    if (config_.hasNulls) {
      for (auto i = 0; i < numRows; ++i) {
        if (folly::Random::oneIn(10, rng_)) {
          builder.setNull(i);
        }
      }
    }
    auto nulls = builder.build();
    std::vector<velox::VectorPtr> children;
    for (auto& featureColumn : config_.featureTypes->children()) {
      velox::VectorPtr map = std::make_shared<velox::MapVector>(
          leafPool_,
          featureColumn,
          nulls,
          numRows,
          offsets,
          sizes,
          keys,
          fuzzer.fuzz(featureColumn->asMap().valueType()));
      // Encode map
      if (folly::Random::oneIn(2, rng_)) {
        map = fuzzer.fuzzDictionary(map);
      }
      children.push_back(map);
    }

    return std::make_shared<velox::RowVector>(
        leafPool_, config_.featureTypes, nullptr, numRows, std::move(children));
  }

  std::mt19937& rng() {
    return rng_;
  }

 private:
  std::shared_ptr<velox::BaseVector> generateKeys(
      velox::vector_size_t numRows,
      velox::vector_size_t childSize,
      velox::vector_size_t* rawSizes) {
    switch (config_.keyType) {
#define SCALAR_CASE(veloxKind, cppType)                                      \
  case velox::TypeKind::veloxKind: {                                         \
    auto keys =                                                              \
        velox::BaseVector::create(velox::veloxKind(), childSize, leafPool_); \
    auto rawKeyValues = keys->asFlatVector<cppType>()->mutableRawValues();   \
    auto offset = 0;                                                         \
    for (auto i = 0; i < numRows; ++i) {                                     \
      for (auto j = 0; j < rawSizes[i]; ++j) {                               \
        rawKeyValues[offset++] = folly::to<cppType>(j);                      \
      }                                                                      \
    }                                                                        \
    return keys;                                                             \
  }
      SCALAR_CASE(TINYINT, int8_t)
      SCALAR_CASE(SMALLINT, int16_t)
      SCALAR_CASE(INTEGER, int32_t)
      SCALAR_CASE(BIGINT, int64_t)

#undef SCALAR_CASE
      case velox::TypeKind::VARCHAR: {
        auto keys =
            velox::BaseVector::create(velox::VARCHAR(), childSize, leafPool_);
        auto flatVector = keys->asFlatVector<velox::StringView>();
        auto offset = 0;
        for (auto i = 0; i < numRows; ++i) {
          for (auto j = 0; j < rawSizes[i]; ++j) {
            auto key = config_.stringKeyPrefix + folly::to<std::string>(j);
            flatVector->set(
                offset++, {key.data(), static_cast<int32_t>(key.size())});
          }
        }
        return keys;
      }
      default:
        NIMBLE_UNSUPPORTED("Unsupported Key Type");
    }
  }

  velox::memory::MemoryPool* leafPool_;
  VeloxMapGeneratorConfig config_;
  std::mt19937 rng_;
  nimble::Buffer buffer_;
};

template <typename T>
void fillKeysVector(
    velox::VectorPtr& vector,
    velox::vector_size_t offset,
    T& key) {
  auto flatVectorMutable =
      static_cast<velox::FlatVector<T>&>(*vector).mutableRawValues();
  flatVectorMutable[offset] = key;
}

template <typename T>
std::string getStringKey(T key) {
  return folly::to<std::string>(key);
}

template <>
std::string getStringKey(velox::StringView key) {
  return std::string(key);
}

// utility function to convert an input Map velox::VectorPtr to outVector if
// isKeyPresent
template <typename T>
void filterFlatMap(
    const velox::VectorPtr& vector,
    velox::VectorPtr& outVector,
    std::function<bool(std::string& key)> isKeyPresent) {
  auto mapVector = vector->as<velox::MapVector>();
  auto offsets = mapVector->rawOffsets();
  auto sizes = mapVector->rawSizes();
  auto keysVector = mapVector->mapKeys()->asFlatVector<T>();
  auto valuesVector = mapVector->mapValues();

  if (outVector == nullptr) {
    outVector = velox::BaseVector::create(
        vector->type(), vector->size(), vector->pool());
  }
  auto resultVector = outVector->as<velox::MapVector>();
  auto newKeysVector = resultVector->mapKeys();
  velox::VectorPtr newValuesVector = velox::BaseVector::create(
      mapVector->mapValues()->type(), 0, mapVector->pool());
  auto* offsetsPtr = resultVector->mutableOffsets(vector->size())
                         ->asMutable<velox::vector_size_t>();
  auto* lengthsPtr = resultVector->mutableSizes(vector->size())
                         ->asMutable<velox::vector_size_t>();
  newKeysVector->resize(keysVector->size());
  newValuesVector->resize(valuesVector->size());
  resultVector->setNullCount(vector->size());

  velox::vector_size_t offset = 0;
  for (velox::vector_size_t index = 0; index < mapVector->size(); ++index) {
    offsetsPtr[index] = offset;
    if (!mapVector->isNullAt(index)) {
      resultVector->setNull(index, false);
      for (velox::vector_size_t i = offsets[index];
           i < offsets[index] + sizes[index];
           ++i) {
        auto keyValue = keysVector->valueAtFast(i);
        auto&& stringKeyValue = getStringKey(keyValue);
        if (isKeyPresent(stringKeyValue)) {
          fillKeysVector(newKeysVector, offset, keyValue);
          newValuesVector->copy(valuesVector.get(), offset, i, 1);
          ++offset;
        }
      }
    } else {
      resultVector->setNull(index, true);
    }
    lengthsPtr[index] = offset - offsetsPtr[index];
  }

  newKeysVector->resize(offset, false);
  newValuesVector->resize(offset, false);
  resultVector->setKeysAndValues(
      std::move(newKeysVector), std::move(newValuesVector));
}

// compare two map vector, where expected map will be converted a new vector
// based on isKeyPresent Functor
template <typename T>
void compareFlatMapAsFilteredMap(
    velox::VectorPtr expected,
    velox::VectorPtr actual,
    std::function<bool(std::string&)> isKeyPresent) {
  auto flat = velox::BaseVector::create(
      expected->type(), expected->size(), expected->pool());
  flat->copy(expected.get(), 0, 0, expected->size());
  auto expectedRow = flat->as<velox::RowVector>();
  auto actualRow = actual->as<velox::RowVector>();
  EXPECT_EQ(expectedRow->childrenSize(), actualRow->childrenSize());
  for (auto i = 0; i < expectedRow->childrenSize(); ++i) {
    velox::VectorPtr outVector;
    filterFlatMap<T>(expectedRow->childAt(i), outVector, isKeyPresent);
    for (int j = 0; j < outVector->size(); j++) {
      ASSERT_TRUE(outVector->equalValueAt(actualRow->childAt(i).get(), j, j))
          << "Content mismatch at index " << j
          << "\nReference: " << outVector->toString(j)
          << "\nResult: " << actualRow->childAt(i)->toString(j);
    }
  }
}

template <typename TData, typename TRequested>
void verifyUpcastedScalars(
    const velox::VectorPtr& expected,
    uint32_t& idxInExpected,
    const velox::VectorPtr& result,
    uint32_t readSize) {
  ASSERT_TRUE(expected->isScalar() && result->isScalar());
  auto flatExpected = expected->asFlatVector<TData>();
  auto flatResult = result->asFlatVector<TRequested>();
  for (uint32_t i = 0; i < result->size(); ++i) {
    EXPECT_EQ(expected->isNullAt(idxInExpected), result->isNullAt(i))
        << "Unexpected null status. index: " << i << ", readSize: " << readSize;
    if (!result->isNullAt(i)) {
      if constexpr (
          nimble::isIntegralType<TData>() || nimble::isBoolType<TData>()) {
        EXPECT_EQ(
            static_cast<TRequested>(flatExpected->valueAtFast(idxInExpected)),
            flatResult->valueAtFast(i))
            << "Unexpected value. index: " << i << ", readSize: " << readSize;
      } else {
        EXPECT_DOUBLE_EQ(
            static_cast<TRequested>(flatExpected->valueAtFast(idxInExpected)),
            flatResult->valueAtFast(i))
            << "Unexpected value. index: " << i << ", readSize: " << readSize;
      }
    }
    ++idxInExpected;
  }
}

size_t streamsReadCount(
    velox::memory::MemoryPool& pool,
    velox::ReadFile* readFile,
    const std::vector<nimble::testing::Chunk>& chunks) {
  // Assumed for the algorithm
  NIMBLE_CHECK_EQ(false, readFile->shouldCoalesce());
  auto tablet = nimble::TabletReader::create(
      std::shared_ptr<velox::ReadFile>(readFile, [](auto*) {}),
      &pool,
      makeTestTabletOptions(&pool));
  NIMBLE_CHECK_GE(tablet->stripeCount(), 1);
  auto stripeIdentifier = tablet->stripeIdentifier(0);
  std::vector<nimble::TabletReader::StreamMetadata> locations(
      tablet->streamCount(stripeIdentifier));
  tablet->streamLocations(stripeIdentifier, locations);
  std::unordered_set<uint32_t> streamOffsets;
  LOG(INFO) << "Number of streams: " << locations.size();
  for (const auto& location : locations) {
    LOG(INFO) << "Stream offset: " << location.offset;
    streamOffsets.insert(location.offset);
  }
  size_t readCount = 0;
  auto fileSize = readFile->size();
  for (const auto [offset, size] : chunks) {
    // This is to prevent the case when the file is too small, then entire file
    // is read from 0 to the end. It can also happen that we don't read from 0
    // to the end, but just the last N bytes (a big block at the end). If that
    // read coincidently starts at the beginning of a stream, I may think that
    // I'm reading a stream. So I'm also guarding against it.
    if (streamOffsets.contains(offset) && (offset + size) != fileSize) {
      ++readCount;
    }
  }
  return readCount;
}

// Returns the set of stream offsets that exist on disk for a given stripe.
std::unordered_set<nimble::offset_size> existingStreamOffsets(
    velox::memory::MemoryPool& pool,
    velox::ReadFile* readFile,
    uint32_t stripeIndex) {
  auto tablet = nimble::TabletReader::create(
      std::shared_ptr<velox::ReadFile>(readFile, [](auto*) {}),
      &pool,
      makeTestTabletOptions(&pool));
  NIMBLE_CHECK_LT(stripeIndex, tablet->stripeCount(), "Stripe out of range");
  auto stripeId = tablet->stripeIdentifier(stripeIndex);
  const auto streamCount = tablet->streamCount(stripeId);
  std::vector<nimble::TabletReader::StreamMetadata> streamLocations(
      streamCount);
  tablet->streamLocations(stripeId, streamLocations);
  std::unordered_set<nimble::offset_size> result;
  for (nimble::offset_size i = 0; i < streamCount; ++i) {
    if (streamLocations[i].size > 0) {
      result.insert(i);
    }
  }
  return result;
}

} // namespace

struct TestParam {
  bool skipConstantFlatMapInMapStreams;
  bool enableCache{false};
  bool pinMetadata{false};

  std::string debugString() const {
    return fmt::format(
        "skipConstantInMap_{}_cache_{}_pinMetadata_{}",
        skipConstantFlatMapInMapStreams,
        enableCache,
        pinMetadata);
  }
};

class BatchReaderTest : public ::testing::TestWithParam<TestParam> {
 public:
  static std::vector<TestParam> getTestParams() {
    std::vector<TestParam> params;
    for (bool cache : {false, true}) {
      for (bool pin : {false, true}) {
        for (bool skip : {false, true}) {
          params.emplace_back(TestParam{skip, cache, pin});
        }
      }
    }
    return params;
  }

  static std::vector<TestParam> getFsstTestParams() {
    return getTestParams();
  }

  // Pruned set for the chunked rerun. Chunking is a writer-side concern and
  // is independent of the reader-side dimensions, so rerunning the full matrix
  // under chunking would double a heavyweight suite to find nothing. Only
  // skipConstantFlatMapInMapStreams is crossed, since that is the writer
  // decision chunking actually interacts with.
  static std::vector<TestParam> getChunkedTestParams() {
    std::vector<TestParam> params;
    for (const bool skip : {false, true}) {
      params.emplace_back(
          TestParam{/*skipConstantFlatMapInMapStreams=*/skip,
                    /*enableCache=*/false,
                    /*pinMetadata=*/false});
    }
    return params;
  }

  static std::vector<TestParam> getMetadataReuseTestParams() {
    std::vector<TestParam> params;
    for (const auto& param : getTestParams()) {
      if (param.enableCache) {
        params.push_back(param);
      }
    }
    return params;
  }

 protected:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
  }

  void SetUp() override {
    rootPool_ = velox::memory::memoryManager()->addRootPool("default_root");
    leafPool_ = rootPool_->addLeafChild("default_leaf");
    scanTracker_ = std::make_shared<velox::cache::ScanTracker>(
        "testTracker", nullptr, 256 << 10);
    ioExecutor_ = std::make_unique<folly::CPUThreadPoolExecutor>(10);
    if (GetParam().enableCache) {
      allocator_ = std::make_shared<velox::memory::MallocAllocator>(
          velox::memory::MemoryAllocator::Options{
              .capacity = 512 << 20, .reservationByteLimit = 0});
      cache_ = velox::cache::AsyncDataCache::create(allocator_.get());
    }
  }

  void TearDown() override {
    ioExecutor_.reset();
    if (cache_ != nullptr) {
      cache_->shutdown();
    }
    cache_.reset();
    allocator_.reset();
  }

  bool skipConstantFlatMapInMapStreams() const {
    return GetParam().skipConstantFlatMapInMapStreams;
  }

  bool enableCache() const {
    return GetParam().enableCache;
  }

  bool pinMetadata() const {
    return GetParam().pinMetadata;
  }

  // Creates a TabletReader with cache options applied.
  std::shared_ptr<nimble::TabletReader> createTablet(
      std::shared_ptr<velox::ReadFile> readFile,
      velox::memory::MemoryPool* pool,
      std::shared_ptr<const nimble::ExternalDictionaryResolver>
          externalDictionaryResolver = nullptr) {
    nimble::TabletReader::Options tabletOptions;
    tabletOptions.pinMetadata = pinMetadata();
    tabletOptions.cacheMetadata = enableCache();
    tabletOptions.externalDictionaryResolver =
        std::move(externalDictionaryResolver);
    ioReaderOptions_ = std::make_unique<velox::io::ReaderOptions>(pool);
    ioReaderOptions_->setDataIoStats(dataIoStats_);
    ioReaderOptions_->setMetadataIoStats(metadataIoStats_);
    ioReaderOptions_->setIndexIoStats(indexIoStats_);
    tabletOptions.ioOptions = *ioReaderOptions_;
    if (enableCache()) {
      auto& ids = velox::fileIds();
      auto fileIdStr = fmt::format("testFile_{}", nextFileId_++);
      fileHandle_ = std::make_unique<velox::FileHandle>();
      fileHandle_->file = readFile;
      fileHandle_->uuid = velox::StringIdLease(ids, fileIdStr);
      fileHandle_->groupId = velox::StringIdLease(ids, "testGroup");
      tabletOptions.blockCache = nimble::getBlockCache(cache_.get());
      tabletOptions.fileHandle = fileHandle_.get();
    }
    return nimble::TabletReader::create(readFile, pool, tabletOptions);
  }

  // Creates a BatchReader with cache support when enabled.
  std::unique_ptr<nimble::BatchReader> createBatchReader(
      std::shared_ptr<velox::ReadFile> readFile,
      velox::memory::MemoryPool& pool,
      std::shared_ptr<const velox::dwio::common::ColumnSelector> selector =
          nullptr,
      nimble::BatchReadParams params = {}) {
    params = configureWithTestParam(std::move(params));
    if (enableCache() || pinMetadata()) {
      auto tablet =
          createTablet(readFile, &pool, params.externalDictionaryResolver);
      return std::make_unique<nimble::BatchReader>(
          std::move(tablet), pool, std::move(selector), std::move(params));
    }
    return std::make_unique<nimble::BatchReader>(
        readFile.get(), pool, std::move(selector), std::move(params));
  }

  // Whether writers built by this fixture chunk their streams. Overridden by
  // BatchReaderChunkedTest, which reruns the chunk-sensitive tests with
  // chunking on rather than having each of them loop over both modes.
  virtual bool enableChunking() const {
    return false;
  }

  // Chunk-sensitive test bodies, shared so BatchReaderChunkedTest can rerun
  // them with chunking on without duplicating the bodies.
  void verifyFlatMapAllTrueInMapWithAllNullValues();

  void verifyFlatMapNullValuesThenNonNullAcrossChunks();

  void verifyFlatMapAllNullValuesAcrossChunks();

  void verifyHybridFlatMapNullAndEmptyMaps();

  nimble::WriterOptions createFlatMapWriterOptions() const {
    nimble::WriterOptions options;
    options.enableChunking = enableChunking();
    options.skipConstantFlatMapInMapStreams = skipConstantFlatMapInMapStreams();
    return options;
  }

  nimble::BatchReadParams configureWithTestParam(
      nimble::BatchReadParams params) const {
    params.encodingFactory =
        [](velox::memory::MemoryPool& pool,
           std::string_view data,
           std::function<void*(uint32_t)> stringBufferFactory)
        -> std::unique_ptr<nimble::Encoding> {
      return nimble::EncodingFactory().create(
          pool,
          data,
          std::move(stringBufferFactory),
          nimble::Encoding::Options{});
    };
    return params;
  }

  nimble::BatchReadParams createReadParams() const {
    nimble::BatchReadParams params;
    return configureWithTestParam(std::move(params));
  }

  static bool vectorEquals(
      const velox::VectorPtr& expected,
      const velox::VectorPtr& actual,
      velox::vector_size_t index) {
    return expected->equalValueAt(actual.get(), index, index);
  }

  void validateSharedDictionaryRead(
      const velox::RowVectorPtr& expected,
      const std::string& file,
      std::shared_ptr<const nimble::ExternalDictionaryResolver>
          externalDictionaryResolver,
      std::span<const uint32_t> readSizes) {
    auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
        std::dynamic_pointer_cast<const velox::RowType>(expected->type()));
    nimble::BatchReadParams readParams;
    readParams.externalDictionaryResolver =
        std::move(externalDictionaryResolver);
    auto reader = createBatchReader(readFile, *leafPool_, selector, readParams);

    velox::VectorPtr result;
    velox::vector_size_t rowOffset{0};
    size_t readIndex{0};
    while (rowOffset < expected->size()) {
      const auto readSize = std::min<velox::vector_size_t>(
          static_cast<velox::vector_size_t>(
              readSizes[readIndex++ % readSizes.size()]),
          expected->size() - rowOffset);
      ASSERT_TRUE(reader->next(readSize, result));
      ASSERT_LE(result->size(), readSize);
      for (auto row = 0; row < result->size(); ++row) {
        const auto expectedRow = rowOffset + row;
        ASSERT_TRUE(expected->equalValueAt(result.get(), expectedRow, row))
            << "Content mismatch at row " << expectedRow
            << "\nReference: " << expected->toString(expectedRow)
            << "\nResult: " << result->toString(row);
      }
      rowOffset += result->size();
    }
    ASSERT_FALSE(reader->next(1, result));

    auto skipReader =
        createBatchReader(readFile, *leafPool_, selector, readParams);
    const auto skipOffset = expected->size() / 3;
    ASSERT_EQ(skipReader->skipRows(skipOffset), skipOffset);
    ASSERT_TRUE(skipReader->next(/*rowCount=*/32, result));
    ASSERT_EQ(result->size(), 32);
    for (auto row = 0; row < result->size(); ++row) {
      const auto expectedRow = skipOffset + row;
      ASSERT_TRUE(expected->equalValueAt(result.get(), expectedRow, row))
          << "Content mismatch after skip at row " << expectedRow
          << "\nReference: " << expected->toString(expectedRow)
          << "\nResult: " << result->toString(row);
    }
  }

  void verifyReadersEqual(
      std::unique_ptr<nimble::BatchReader> lhs,
      std::unique_ptr<nimble::BatchReader> rhs,
      int32_t expectedNumTotalArrays,
      int32_t expectedNumUniqueArrays) {
    velox::VectorPtr leftResult;
    velox::VectorPtr rightResult;
    // Read all arrays (if there are any)
    ASSERT_EQ(
        lhs->next(expectedNumTotalArrays, leftResult),
        expectedNumTotalArrays > 0);
    ASSERT_EQ(
        rhs->next(expectedNumTotalArrays, rightResult),
        expectedNumTotalArrays > 0);

    // If empty, leftResult & rightResult point to 0 page,
    // so we terminate early.
    if (expectedNumTotalArrays == 0) {
      return;
    }

    // Ensure no extra data floating in left/right
    // Done before reading data to ensure we're comparing full result vectors
    // Read into new vectors to ensure no accidental rewriting
    // of leftResult and rightResult
    velox::VectorPtr leftResultRemainder;
    velox::VectorPtr rightResultRemainder;
    ASSERT_FALSE(lhs->next(1, leftResultRemainder));
    ASSERT_FALSE(rhs->next(1, rightResultRemainder));

    ASSERT_EQ(
        leftResult->wrappedVector()
            ->as<velox::RowVector>()
            ->childAt(0)
            ->loadedVector()
            ->wrappedVector()
            ->size(),
        expectedNumUniqueArrays);
    ASSERT_EQ(
        rightResult->wrappedVector()
            ->as<velox::RowVector>()
            ->childAt(0)
            ->loadedVector()
            ->wrappedVector()
            ->size(),
        expectedNumUniqueArrays);

    for (int i = 0; i < expectedNumTotalArrays; ++i) {
      ASSERT_TRUE(vectorEquals(leftResult, rightResult, i))
          << "Mismatch at index: " << i;
    }
  }

  void testVeloxTypeFromNimbleSchema(
      velox::memory::MemoryPool& memoryPool,
      nimble::WriterOptions writerOptions,
      const velox::RowVectorPtr& vector) {
    const auto& veloxRowType =
        std::dynamic_pointer_cast<const velox::RowType>(vector->type());
    auto file =
        nimble::test::createNimbleFile(*rootPool_, vector, writerOptions);
    auto inMemFile = velox::InMemoryReadFile(file);

    nimble::BatchReader batchReader(
        &inMemFile,
        memoryPool,
        std::make_shared<velox::dwio::common::ColumnSelector>(veloxRowType));
    const auto& veloxTypeResult = convertToVeloxType(*batchReader.schema());

    EXPECT_EQ(*veloxRowType, *veloxTypeResult)
        << "Expected: " << veloxRowType->toString()
        << ", actual: " << veloxTypeResult->toString();
  }

  template <typename T>
  void getFieldDefaultValue(nimble::Vector<T>& input, uint32_t index) {
    if constexpr (std::is_same_v<T, std::string>) {
      input[index] = std::string();
    } else {
      static_assert(
          T() == 0, "Default Constructor value is not zero initialized");
      input[index] = T();
    }
  }

  template <typename T>
  void
  verifyDefaultValue(T valueToBeUpdatedWith, T defaultValue, int32_t size) {
    nimble::Vector<T> testData(leafPool_.get(), size);
    for (int i = 0; i < testData.size(); ++i) {
      getFieldDefaultValue<T>(testData, i);
      ASSERT_EQ(testData[i], defaultValue);
      testData[i] = valueToBeUpdatedWith;
      getFieldDefaultValue<T>(testData, i);
      ASSERT_EQ(testData[i], defaultValue);
    }
  }

  template <typename T>
  void testFlatMapNullValues() {
    auto type = velox::ROW(
        {{"fld", velox::MAP(velox::INTEGER(), velox::CppToType<T>::create())}});

    std::string file;
    auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);

    facebook::nimble::WriterOptions writerOptions;
    writerOptions.flatMapColumns["fld"];

    nimble::Writer writer(
        type, std::move(writeFile), *rootPool_, std::move(writerOptions));

    facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
    auto values = vectorMaker.flatVectorNullable<T>(
        {std::nullopt, std::nullopt, std::nullopt});
    auto keys = vectorMaker.flatVector<int32_t>({1, 2, 3});
    auto vector = vectorMaker.rowVector(
        {"fld"}, {vectorMaker.mapVector({0, 1, 2}, keys, values)});

    writer.write(vector);
    writer.close();

    nimble::BatchReadParams readParams = createReadParams();
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), readParams);

    velox::VectorPtr output;
    auto size = 3;
    reader.next(size, output);
    for (auto i = 0; i < size; ++i) {
      EXPECT_TRUE(vectorEquals(vector, output, i));
    }
  }

  std::vector<velox::VectorPtr> writeFile(
      std::mt19937& rng,
      const velox::RowTypePtr& type,
      std::function<velox::VectorPtr(const velox::RowTypePtr&, int)> generator,
      size_t batchCount,
      std::string& file,
      nimble::WriterOptions writerOptions) {
    auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
    bool flushDecision;
    bool chunkDecision;
    writerOptions.enableChunking = true;
    writerOptions.minStreamChunkRawSize = folly::Random::rand32(30, rng);
    writerOptions.flushPolicyFactory = [&]() {
      return std::make_unique<nimble::LambdaFlushPolicy>(
          /*flushLambda=*/[&](auto&) { return flushDecision; },
          /*chunkLambda=*/[&](auto&) { return chunkDecision; });
    };

    std::vector<velox::VectorPtr> expected;
    nimble::Writer writer(
        type, std::move(writeFile), *rootPool_, std::move(writerOptions));
    bool perBatchFlush = folly::Random::oneIn(2, rng);
    for (auto i = 0; i < batchCount; ++i) {
      auto vector = generator(type, i);
      int32_t rowIndex = 0;
      while (rowIndex < vector->size()) {
        flushDecision = false;
        chunkDecision = false;
        auto batchSize = vector->size() - rowIndex;
        // Randomly produce chunks
        if (folly::Random::oneIn(2, rng)) {
          batchSize = folly::Random::rand32(0, batchSize, rng) + 1;
          chunkDecision = true;
        }
        if ((perBatchFlush || folly::Random::oneIn(5, rng)) &&
            (rowIndex + batchSize == vector->size())) {
          flushDecision = true;
        }
        writer.write(vector->slice(rowIndex, batchSize));
        rowIndex += batchSize;
      }
      expected.push_back(vector);
    }
    writer.close();

    if (!FLAGS_output_test_file_path.empty()) {
      folly::writeFile(file, FLAGS_output_test_file_path.c_str());
    }

    return expected;
  }

  template <typename T = int32_t>
  void writeAndVerify(
      std::mt19937& rng,
      velox::memory::MemoryPool& pool,
      const velox::RowTypePtr& type,
      std::function<velox::VectorPtr(const velox::RowTypePtr&)> generator,
      std::function<bool(
          const velox::VectorPtr&,
          const velox::VectorPtr&,
          velox::vector_size_t)> validator,
      size_t batchCount,
      nimble::WriterOptions writerOptions = {},
      nimble::BatchReadParams readParams = {},
      std::function<bool(std::string&)> isKeyPresent = nullptr,
      std::function<void(const velox::VectorPtr&)> comparator = nullptr,
      bool multiSkip = false,
      bool checkMemoryLeak = false) {
    // Merge the base parameters with any additional params
    readParams = configureWithTestParam(std::move(readParams));

    std::string file;
    auto generatorWithIndex = [&](const velox::RowTypePtr& rowType,
                                  int /* index */) {
      return generator(rowType);
    };
    auto expected = writeFile(
        rng, type, generatorWithIndex, batchCount, file, writerOptions);

    auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    // new pool with to limit already used memory and with tracking enabled
    auto leakDetectPool =
        facebook::velox::memory::deprecatedDefaultMemoryManager().addRootPool(
            "memory_leak_detect");
    auto readerPool = leakDetectPool->addLeafChild("reader_pool");

    auto reader =
        createBatchReader(readFile, *readerPool, selector, readParams);
    if (folly::Random::oneIn(2, rng)) {
      LOG(INFO) << "using executor";
      readParams.decodingExecutor =
          std::make_shared<folly::CPUThreadPoolExecutor>(1);
    }

    auto rootTypeFromSchema = convertToVeloxType(*reader->schema());
    EXPECT_EQ(*type, *rootTypeFromSchema)
        << "Expected: " << type->toString()
        << ", actual: " << rootTypeFromSchema->toString();

    velox::VectorPtr result;
    velox::vector_size_t numIncrements = 0, prevMemory = 0;
    for (auto i = 0; i < expected.size(); ++i) {
      auto& current = expected.at(i);
      ASSERT_TRUE(reader->next(current->size(), result));
      ASSERT_EQ(result->size(), current->size());
      if (comparator) {
        comparator(result);
      }
      if (isKeyPresent) {
        compareFlatMapAsFilteredMap<T>(current, result, isKeyPresent);
      } else {
        for (auto j = 0; j < result->size(); ++j) {
          ASSERT_TRUE(validator(current, result, j))
              << "Content mismatch at batch " << i << " at row " << j
              << "\nReference: " << current->toString(j)
              << "\nResult: " << result->toString(j);
        }
      }

      // validate skip
      if (i % 2 == 0) {
        auto reader1 = createBatchReader(readFile, pool, selector, readParams);
        auto reader2 = createBatchReader(readFile, pool, selector, readParams);
        auto rowCount = expected.at(0)->size();
        velox::vector_size_t remaining = rowCount;
        uint32_t skipCount = 0;
        do {
          auto toSkip = folly::Random::rand32(1, remaining, rng);
          velox::VectorPtr result1;
          velox::VectorPtr result2;
          reader1->next(toSkip, result1);
          reader2->skipRows(toSkip);
          remaining -= toSkip;

          if (remaining > 0) {
            auto toRead = folly::Random::rand32(1, remaining, rng);
            reader1->next(toRead, result1);
            reader2->next(toRead, result2);

            ASSERT_EQ(result1->size(), result2->size());

            for (auto j = 0; j < result1->size(); ++j) {
              ASSERT_TRUE(vectorEquals(result1, result2, j))
                  << "Content mismatch at index " << j
                  << " skipCount  = " << skipCount
                  << " remaining = " << remaining << " to read = " << toRead
                  << "\nReference: " << result1->toString(j)
                  << "\nResult: " << result2->toString(j);
            }

            remaining -= toRead;
          }
          skipCount += 1;
        } while (multiSkip && remaining > 0);
      }

      // validate memory usage
      if (readerPool->usedBytes() > prevMemory) {
        numIncrements++;
      }
      prevMemory = readerPool->usedBytes();
    }
    ASSERT_FALSE(reader->next(1, result));
    if (checkMemoryLeak) {
      EXPECT_LE(numIncrements, 3 * expected.size() / 4);
    }
  }

  std::unique_ptr<nimble::BatchReader> getReaderForLifeCycleTest(
      const std::shared_ptr<const velox::RowType> schema,
      size_t batchSize,
      std::mt19937& rng,
      nimble::WriterOptions writerOptions = {},
      nimble::BatchReadParams readParams = {}) {
    // Merge the base parameters
    readParams = configureWithTestParam(std::move(readParams));

    velox::VectorFuzzer fuzzer(
        {.vectorSize = batchSize, .nullRatio = 0.5},
        leafPool_.get(),
        folly::Random::rand32(rng));
    auto vector = fuzzer.fuzzInputFlatRow(schema);
    auto file =
        nimble::test::createNimbleFile(*rootPool_, vector, writerOptions);

    auto readFile = std::make_shared<velox::InMemoryReadFile>(file);

    auto tablet = nimble::TabletReader::create(
        readFile, leafPool_.get(), makeTestTabletOptions(leafPool_.get()));
    auto selector =
        std::make_shared<velox::dwio::common::ColumnSelector>(schema);
    std::unique_ptr<nimble::BatchReader> reader =
        std::make_unique<nimble::BatchReader>(
            tablet, *leafPool_, std::move(selector), readParams);
    return reader;
  }

  std::unique_ptr<nimble::BatchReader> getReaderForWrite(
      velox::memory::MemoryPool& pool,
      const velox::RowTypePtr& type,
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>
          generators,
      size_t batchSize,
      bool multiSkip = false,
      bool checkMemoryLeak = false) {
    int decodeCounterUnused = 0;
    return getReaderForWriteWithDecodeCounter(
        pool, type, generators, decodeCounterUnused);
  }

  std::unique_ptr<nimble::BatchReader> getReaderForWriteWithDecodeCounter(
      velox::memory::MemoryPool& pool,
      const velox::RowTypePtr& type,
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>
          generators,
      int& decodeCounter) {
    nimble::WriterOptions writerOptions;
    // Merge the base parameters
    nimble::BatchReadParams readParams = createReadParams();

    std::string file;
    auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
    writerOptions.enableChunking = true;
    writerOptions.flushPolicyFactory = [&]() {
      return std::make_unique<nimble::LambdaFlushPolicy>(
          /*flushLambda=*/[&](auto&) { return false; });
    };
    writerOptions.dictionaryArrayColumns.insert("dictionaryArray");
    writerOptions.vectorDecoderVisitor = [&decodeCounter]() {
      ++decodeCounter;
    };

    nimble::Writer writer(
        type, std::move(writeFile), *rootPool_, std::move(writerOptions));

    for (int i = 0; i < generators.size(); ++i) {
      auto vectorGenerator = generators.at(i);
      auto vector = vectorGenerator(type);
      // In the future, we can take in batchSize as param and try every size
      writer.write(vector);
    }
    writer.close();

    auto readFile = std::make_unique<velox::InMemoryReadFile>(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);

    return std::make_unique<nimble::BatchReader>(
        std::move(readFile),
        *leafPool_,
        std::move(selector),
        std::move(readParams));
  }

  void verifySlidingWindowMap(
      int deduplicatedMapCount,
      const std::vector<int32_t>& keys,
      const std::vector<float>& values,
      const std::vector<int32_t>& offsets,
      const std::vector<int32_t>& nulls = {}) {
    auto type = velox::ROW({
        {"slidingWindowMap", velox::MAP(velox::INTEGER(), velox::REAL())},
    });

    auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
    uint32_t seed = folly::Random::rand32();
    LOG(INFO) << "seed: " << seed;

    nimble::WriterOptions writerOptions;
    writerOptions.deduplicatedMapColumns.insert("slidingWindowMap");
    velox::test::VectorMaker vectorMaker{leafPool_.get()};

    auto iterations = 20;
    auto batches = 20;
    std::mt19937 rng{seed};
    bool checkMemoryLeak = true;

    /* Check the inner map */
    auto compare = [&](const velox::VectorPtr& vector) {
      ASSERT_EQ(
          vector->wrappedVector()
              ->as<velox::RowVector>()
              ->childAt(0)
              ->loadedVector()
              ->wrappedVector()
              ->size(),
          deduplicatedMapCount);
    };

    for (auto i = 0; i < iterations; ++i) {
      auto keysVector = vectorMaker.flatVector<int32_t>(keys);
      auto valuesVector = vectorMaker.flatVector<float>(values);

      writeAndVerify(
          rng,
          *leafPool_.get(),
          rowType,
          [&](auto& /*type*/) {
            return vectorMaker.rowVector(
                {"slidingWindowMap"},
                {
                    vectorMaker.mapVector(
                        offsets, keysVector, valuesVector, nulls),
                });
          },
          vectorEquals,
          batches,
          writerOptions,
          {},
          nullptr,
          compare,
          false,
          checkMemoryLeak);
    }
  }

  velox::VectorPtr wrapInDictionarySingleIndex(
      velox::VectorPtr vectorToEncode) {
    auto offsetBuffer = velox::AlignedBuffer::allocate<velox::vector_size_t>(
        1 /* numValues */, leafPool_.get(), 0 /* initValue */);
    return velox::BaseVector::wrapInDictionary(
        nullptr, offsetBuffer, 1, vectorToEncode);
  }

  template <typename T>
  velox::VectorPtr createEncodedDictionaryVectorNullable(
      const std::vector<std::optional<velox::vector_size_t>>& offsets,
      const std::vector<std::vector<T>>& dictionaryValues) {
    velox::test::VectorMaker vectorMaker{leafPool_.get()};
    auto offsetBuffer = velox::AlignedBuffer::allocate<velox::vector_size_t>(
        offsets.size() /* numValues */, leafPool_.get(), 0 /* initValue */);
    auto nullBuffer = velox::AlignedBuffer::allocate<uint64_t>(
        velox::bits::nwords(offsets.size()), leafPool_.get());
    auto* offsetPtr = offsetBuffer->asMutable<velox::vector_size_t>();
    auto* nullPtr = nullBuffer->template asMutable<uint64_t>();
    bool hasNulls = false;
    for (int i = 0; i < offsets.size(); ++i) {
      if (offsets[i].has_value()) {
        velox::bits::setNull(nullPtr, i, false);
        offsetPtr[i] = offsets[i].value();
      } else {
        hasNulls = true;
        velox::bits::setNull(nullPtr, i, true);
      }
    }

    auto array = vectorMaker.arrayVector<T>(dictionaryValues);
    auto dictionaryArrayEncoded = velox::BaseVector::wrapInDictionary(
        hasNulls ? nullBuffer : nullptr, offsetBuffer, offsets.size(), array);

    return dictionaryArrayEncoded;
  }

  template <typename T>
  std::function<velox::VectorPtr(const velox::RowTypePtr&)>
  getDictionaryGenerator(
      velox::test::VectorMaker& vectorMaker,
      const std::vector<std::optional<velox::vector_size_t>>& offsets,
      const std::vector<std::vector<T>>& dictionaryValues) {
    auto dictionaryArrayGenerator = [&, offsets, dictionaryValues](
                                        auto& /*type*/) {
      return vectorMaker.rowVector(
          {"dictionaryArray"},
          {
              createEncodedDictionaryVectorNullable(offsets, dictionaryValues),
          });
    };
    return dictionaryArrayGenerator;
  }

  template <typename T>
  std::function<velox::VectorPtr(const velox::RowTypePtr&)> getArrayGenerator(
      velox::test::VectorMaker& vectorMaker,
      const std::vector<std::vector<T>>& arrayValues) {
    auto arrayVectorGenerator = [&, arrayValues](auto& /*type*/) {
      return vectorMaker.rowVector(
          {"dictionaryArray"},
          {
              vectorMaker.arrayVector<T>(arrayValues),
          });
    };
    return arrayVectorGenerator;
  }

  template <typename T>
  std::function<velox::VectorPtr(const velox::RowTypePtr&)>
  getArrayGeneratorNullable(
      velox::test::VectorMaker& vectorMaker,
      const std::vector<std::optional<std::vector<std::optional<T>>>>&
          arrayValues) {
    auto arrayVectorGenerator = [&](auto& /*type*/) {
      return vectorMaker.rowVector(
          {"dictionaryArray"},
          {
              vectorMaker.arrayVectorNullable<T>(arrayValues),
          });
    };
    return arrayVectorGenerator;
  }

  template <typename T>
  void verifyDictionaryEncodedPassthrough(
      const std::vector<std::optional<velox::vector_size_t>>& offsets,
      const std::vector<std::vector<T>>& dictionaryValues,
      const std::vector<std::vector<T>>& arrayValues) {
    auto type = velox::ROW({
        {"dictionaryArray", velox::ARRAY(velox::CppToType<T>::create())},
    });
    auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

    velox::test::VectorMaker vectorMaker{leafPool_.get()};

    auto dictionaryGenerators = {
        getDictionaryGenerator(vectorMaker, offsets, dictionaryValues)};
    auto arrayGenerators = {getArrayGenerator(vectorMaker, arrayValues)};

    int decodeDictionaryCount = 0;
    int decodeArrayCount = 0;
    auto dictionaryReader = getReaderForWriteWithDecodeCounter(
        *leafPool_, rowType, dictionaryGenerators, decodeDictionaryCount);
    auto arrayReader = getReaderForWriteWithDecodeCounter(
        *leafPool_, rowType, arrayGenerators, decodeArrayCount);

    ASSERT_EQ(decodeDictionaryCount, 0);
    ASSERT_EQ(decodeArrayCount, 0);

    // if dictionaryValues is empty with null offsets,
    // our loaded wrapped vector will contain a single null
    auto expectedNumUniqueArrays =
        dictionaryValues.size() > 0 ? dictionaryValues.size() : 1;

    verifyReadersEqual(
        std::move(dictionaryReader),
        std::move(arrayReader),
        offsets.size(),
        expectedNumUniqueArrays);
  }

  template <typename T>
  void verifyDictionaryEncodedPassthroughNullable(
      const std::vector<std::optional<velox::vector_size_t>>& offsets,
      const std::vector<std::vector<T>>& dictionaryValues,
      const std::vector<std::optional<std::vector<std::optional<T>>>>&
          arrayValues) {
    auto type = velox::ROW({
        {"dictionaryArray", velox::ARRAY(velox::CppToType<T>::create())},
    });
    auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

    velox::test::VectorMaker vectorMaker{leafPool_.get()};
    // Test duplicate in first index
    auto dictionaryGenerators = {
        getDictionaryGenerator(vectorMaker, offsets, dictionaryValues)};
    auto arrayGenerators = {
        getArrayGeneratorNullable(vectorMaker, arrayValues)};

    int decodeDictionaryCount = 0;
    int decodeArrayCount = 0;
    auto dictionaryReader = getReaderForWriteWithDecodeCounter(
        *leafPool_, rowType, dictionaryGenerators, decodeDictionaryCount);
    auto arrayReader = getReaderForWriteWithDecodeCounter(
        *leafPool_, rowType, arrayGenerators, decodeArrayCount);

    ASSERT_EQ(decodeDictionaryCount, 0);
    ASSERT_EQ(decodeArrayCount, 0);

    // if dictionaryValues is empty with null offsets,
    // our loaded wrapped vector will contain a single null
    auto expectedNumUniqueArrays =
        dictionaryValues.size() > 0 ? dictionaryValues.size() : 1;

    verifyReadersEqual(
        std::move(dictionaryReader),
        std::move(arrayReader),
        offsets.size(), /* expectedNumTotalArrays */
        expectedNumUniqueArrays);
  }

  template <typename T>
  void verifyDictionaryEncodedPassthroughCached(
      const std::vector<std::optional<velox::vector_size_t>>& firstWriteOffsets,
      const std::vector<std::vector<T>>& firstWriteDictValues,
      const std::vector<std::optional<velox::vector_size_t>>&
          secondWriteOffsets,
      const std::vector<std::vector<T>>& secondWriteDictValues,
      const std::vector<std::optional<std::vector<std::optional<T>>>>&
          arrayValues,
      const std::vector<std::optional<velox::vector_size_t>>&
          expectedCombinedOffsets,
      const std::vector<std::vector<T>>& expectedCombinedValues,
      int expectedTotalArrays,
      int expectedUniqueArrays) {
    auto type = velox::ROW({
        {"dictionaryArray", velox::ARRAY(velox::INTEGER())},
    });
    auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
    velox::test::VectorMaker vectorMaker{leafPool_.get()};

    auto dictionaryGeneratorsDoubleWrite = {
        getDictionaryGenerator(
            vectorMaker, firstWriteOffsets, firstWriteDictValues),
        getDictionaryGenerator(
            vectorMaker, secondWriteOffsets, secondWriteDictValues)};

    auto arrayGenerators = {
        getArrayGeneratorNullable(vectorMaker, arrayValues)};
    auto left =
        getReaderForWrite(*leafPool_, type, dictionaryGeneratorsDoubleWrite, 1);
    auto right = getReaderForWrite(*leafPool_, type, arrayGenerators, 1);

    verifyReadersEqual(
        std::move(left),
        std::move(right),
        expectedTotalArrays,
        expectedUniqueArrays);

    left =
        getReaderForWrite(*leafPool_, type, dictionaryGeneratorsDoubleWrite, 1);

    auto combinedDictGenerator = {getDictionaryGenerator(
        vectorMaker, expectedCombinedOffsets, expectedCombinedValues)};
    right = getReaderForWrite(*leafPool_, type, combinedDictGenerator, 1);

    verifyReadersEqual(
        std::move(left),
        std::move(right),
        expectedTotalArrays,
        expectedUniqueArrays);
  }

  template <typename T>
  void verifyFlatMapPassthrough(
      const std::vector<std::string>& features,
      const std::vector<
          std::vector<std::optional<std::vector<std::optional<T>>>>>&
          valueArrays) {
    auto type = velox::ROW(
        {{"id_list_features",
          velox::MAP(velox::INTEGER(), velox::ARRAY(velox::BIGINT()))}});
    auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

    nimble::WriterOptions writerOptions;
    writerOptions.flatMapColumns["id_list_features"];

    uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                                : folly::Random::rand32();
    VeloxMapGeneratorConfig generatorConfig{
        .seed = seed,
    };
    LOG(INFO) << "seed: " << seed;
    VeloxMapGenerator generator(leafPool_.get(), generatorConfig);
    velox::test::VectorMaker vectorMaker{leafPool_.get()};

    nimble::BatchReadParams params = createReadParams();
    params.readFlatMapFieldAsStruct.insert("id_list_features");
    for (int i = 0; i < features.size(); ++i) {
      params.flatMapFeatureSelector["id_list_features"].features.push_back(
          features[i]);
    }

    // Checks that for each flatmap, the child at each key is equal at index
    auto compareFlatMapToFlatMap = [](const velox::VectorPtr& expected,
                                      const velox::VectorPtr& actual,
                                      velox::vector_size_t index) {
      auto expectedRow = expected->as<velox::RowVector>();
      auto actualRow = actual->as<velox::RowVector>();
      EXPECT_EQ(expectedRow->childrenSize(), actualRow->childrenSize());
      for (auto i = 0; i < expectedRow->childrenSize(); ++i) {
        auto expectedColumnType = expectedRow->type()->childAt(i);
        auto actualColumnType = actualRow->type()->childAt(i);
        EXPECT_EQ(expectedColumnType->kind(), actualColumnType->kind());
        if (actualColumnType->kind() != velox::TypeKind::ROW) {
          continue;
        } else {
          auto expectedFlatMap = expectedRow->childAt(i);
          auto actualFlatMap = actualRow->childAt(i);
          bool match =
              expectedFlatMap->equalValueAt(actualFlatMap.get(), index, index);
          if (!match) {
            return false;
          }
        }
      }
      return true;
    };

    auto batches = 20;
    writeAndVerify(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) {
          std::vector<velox::VectorPtr> children;
          for (int i = 0; i < valueArrays.size(); ++i) {
            children.push_back(
                vectorMaker.arrayVectorNullable<T>(valueArrays[i]));
          }
          return vectorMaker.rowVector(
              {"id_list_features"},
              {vectorMaker.rowVector(features, children)});
        },
        compareFlatMapToFlatMap,
        batches,
        writerOptions,
        params);
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_;
  std::shared_ptr<velox::memory::MemoryPool> leafPool_;

  // Cache infrastructure (only initialized when enableCache is true).
  std::shared_ptr<velox::memory::MallocAllocator> allocator_;
  std::shared_ptr<velox::cache::AsyncDataCache> cache_;
  const std::shared_ptr<velox::io::IoStatistics> dataIoStats_{
      std::make_shared<velox::io::IoStatistics>()};
  const std::shared_ptr<velox::io::IoStatistics> metadataIoStats_{
      std::make_shared<velox::io::IoStatistics>()};
  const std::shared_ptr<velox::io::IoStatistics> indexIoStats_{
      std::make_shared<velox::io::IoStatistics>()};
  std::shared_ptr<velox::cache::ScanTracker> scanTracker_;
  std::unique_ptr<folly::CPUThreadPoolExecutor> ioExecutor_;
  // Held alive for the duration of createTablet/createBatchReader.
  std::unique_ptr<velox::FileHandle> fileHandle_;
  std::unique_ptr<velox::io::ReaderOptions> ioReaderOptions_;
  uint64_t nextFileId_{0};
};

class FsstStringBatchReaderTest : public BatchReaderTest {};

class MetadataReuseTest : public BatchReaderTest {};

// Reruns the chunk-sensitive tests with the writer chunking its streams.
// Carried by a separate fixture rather than a loop inside each test so the
// chunked runs show up as their own cases, and so the chunked matrix can stay
// pruned independently of the base one.
class BatchReaderChunkedTest : public BatchReaderTest {
 protected:
  bool enableChunking() const override {
    return true;
  }
};

nimble::EncodingLayout makeFsstEncodingLayout() {
  return nimble::EncodingLayout{
      nimble::EncodingType::Fsst,
      {},
      nimble::CompressionType::Uncompressed,
      {nimble::EncodingLayout{
           nimble::EncodingType::Trivial,
           {},
           nimble::CompressionType::Uncompressed},
       nimble::EncodingLayout{
           nimble::EncodingType::Trivial,
           {},
           nimble::CompressionType::Uncompressed}}};
}

// A StripeGroup metadata format: a layout, and for kStreamMajor whether it uses
// the sparse layout.
struct StripeGroupFormat {
  nimble::StripeGroup::EncodingLayout layout;
  bool sparseLayout{false};

  std::string debugString() const {
    if (layout == nimble::StripeGroup::EncodingLayout::kRaw) {
      return "Raw";
    }
    return sparseLayout ? "StreamMajorSparse" : "StreamMajor";
  }
};

// Exercises read-path stream-selection across every StripeGroup metadata
// format. Parameterized on the format alone (independent of BatchReaderTest's
// cache/pin matrix) because these tests only assert which streams are read.
class BatchReaderStripeGroupFormatTest
    : public ::testing::TestWithParam<StripeGroupFormat> {
 protected:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
  }

  void SetUp() override {
    rootPool_ = velox::memory::memoryManager()->addRootPool("default_root");
    leafPool_ = rootPool_->addLeafChild("default_leaf");
  }

  // Sets `options` to write the StripeGroup metadata format under test.
  void setStripeGroupFormat(nimble::WriterOptions& options) const {
    options.experimentalStripeGroupEncodingLayout = GetParam().layout;
    options.experimentalStripeGroupSparseLayout = GetParam().sparseLayout;
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_;
  std::shared_ptr<velox::memory::MemoryPool> leafPool_;
};

TEST_P(BatchReaderStripeGroupFormatTest, dontReadUnselectedColumnsFromFile) {
  auto type = velox::ROW({
      {"tinyint_val", velox::TINYINT()},
      {"smallint_val", velox::SMALLINT()},
      {"int_val", velox::INTEGER()},
      {"long_val", velox::BIGINT()},
      {"float_val", velox::REAL()},
      {"double_val", velox::DOUBLE()},
      {"string_val", velox::VARCHAR()},
      {"array_val", velox::ARRAY(velox::BIGINT())},
      {"map_val", velox::MAP(velox::INTEGER(), velox::BIGINT())},
  });

  size_t batchSize = 100;
  auto selectedColumnNames =
      std::vector<std::string>{"tinyint_val", "double_val"};

  velox::VectorFuzzer fuzzer({.vectorSize = batchSize}, leafPool_.get());
  auto vector = fuzzer.fuzzInputFlatRow(type);

  uint32_t readSize = 1;
  nimble::WriterOptions writerOptions;
  setStripeGroupFormat(writerOptions);
  auto file = nimble::test::createNimbleFile(*rootPool_, vector, writerOptions);
  for (auto useChainedBuffers : {false, true}) {
    nimble::testing::InMemoryTrackableReadFile readFile(
        file, useChainedBuffers);
    // We want to check stream by stream if they are being read
    readFile.setShouldCoalesce(false);

    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
        std::dynamic_pointer_cast<const velox::RowType>(vector->type()),
        selectedColumnNames);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), nimble::BatchReadParams{});

    velox::VectorPtr result;
    reader.next(readSize, result);

    auto chunks = readFile.chunks();

    for (auto [offset, size] : chunks) {
      LOG(INFO) << "Stream read: " << offset;
    }

    EXPECT_EQ(
        streamsReadCount(*leafPool_, &readFile, chunks),
        selectedColumnNames.size());
  }
}

TEST_P(BatchReaderStripeGroupFormatTest, dontReadUnprojectedFeaturesFromFile) {
  auto type = velox::ROW({
      {"float_features", velox::MAP(velox::INTEGER(), velox::REAL())},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

  int batchSize = 500;
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();

  VeloxMapGeneratorConfig generatorConfig{
      .featureTypes = rowType,
      .keyType = velox::TypeKind::INTEGER,
      .maxNumKVPerRow = 10,
      .seed = seed,
      .hasNulls = false,
  };

  VeloxMapGenerator generator(leafPool_.get(), generatorConfig);
  auto vector = generator.generateBatch(batchSize);

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["float_features"];
  setStripeGroupFormat(writerOptions);

  auto file = nimble::test::createNimbleFile(
      *rootPool_, vector, std::move(writerOptions));

  for (auto useChainedBuffers : {false, true}) {
    facebook::nimble::testing::InMemoryTrackableReadFile readFile(
        file, useChainedBuffers);
    // We want to check stream by stream if they are being read
    readFile.setShouldCoalesce(false);

    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
        std::dynamic_pointer_cast<const velox::RowType>(vector->type()));

    nimble::BatchReadParams params;
    params.readFlatMapFieldAsStruct.insert("float_features");
    auto& selectedFeatures =
        params.flatMapFeatureSelector["float_features"].features;
    std::mt19937 rng(seed);
    for (int i = 0; i < generatorConfig.maxNumKVPerRow; ++i) {
      if (folly::Random::oneIn(2, rng)) {
        selectedFeatures.push_back(folly::to<std::string>(i));
      }
    }
    // Features list can't be empty.
    if (selectedFeatures.empty()) {
      selectedFeatures = {folly::to<std::string>(
          folly::Random::rand32(generatorConfig.maxNumKVPerRow))};
    }

    LOG(INFO) << "Selected features (" << selectedFeatures.size()
              << ") :" << folly::join(", ", selectedFeatures);

    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), params);

    uint32_t readSize = 1000;
    velox::VectorPtr result;
    reader.next(readSize, result);

    auto selectedFeaturesSet = std::unordered_set<std::string>(
        selectedFeatures.cbegin(), selectedFeatures.cend());

    // We have those streams: Row, FlatMap, N*(Values + inMap)
    // Row: Empty stream. Not read.
    // FlatMap: Empty if !hasNulls
    // N: Number of features
    // Values: Empty if all rows are null (if inMap all false)
    // inMap: Non-empty
    //
    // Therefore the formula is: 0 + 0 + N*(Values*any(inMap) + inMap)
    ASSERT_FALSE(generatorConfig.hasNulls);
    int expectedNonEmptyStreamsCount = 0; // 0 if !hasNulls
    auto rowResult = result->as<velox::RowVector>();
    ASSERT_EQ(rowResult->childrenSize(), 1); // FlatMap
    auto flatMap = rowResult->childAt(0)->as<velox::RowVector>();

    for (int feature = 0; feature < flatMap->childrenSize(); ++feature) {
      // Each feature will have at least inMap stream
      ++expectedNonEmptyStreamsCount;
      if (selectedFeaturesSet.contains(
              flatMap->type()->asRow().nameOf(feature))) {
        auto columnResult = flatMap->childAt(feature);
        for (int row = 0; row < columnResult->size(); ++row) {
          // Values stream for this column will only exist if there's at least
          // one element inMap in this column (if not all rows are null at
          // either row level or element level)
          if (!flatMap->isNullAt(row) && !columnResult->isNullAt(row)) {
            ++expectedNonEmptyStreamsCount;
            // exit row iteration, we know that there's at least one element
            break;
          }
        }
      }
    }

    auto chunks = readFile.chunks();

    LOG(INFO) << "Total streams read: " << chunks.size();
    for (auto [offset, size] : chunks) {
      LOG(INFO) << "Stream read: " << offset;
    }

    EXPECT_EQ(
        streamsReadCount(*leafPool_, &readFile, chunks),
        expectedNonEmptyStreamsCount);
  }
}

TEST_P(BatchReaderStripeGroupFormatTest, readsFlatMapKeysMissingFromStripes) {
  // Each stripe holds keys of its own plus one key every stripe has, so most
  // key streams have data in some stripes only.
  constexpr int32_t kStripeCount{4};
  constexpr int32_t kRowsPerStripe{5};
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  std::vector<velox::VectorPtr> batches;
  for (int32_t stripe = 0; stripe < kStripeCount; ++stripe) {
    std::vector<velox::vector_size_t> offsets;
    std::vector<int32_t> keys;
    std::vector<int64_t> values;
    for (int32_t row = 0; row < kRowsPerStripe; ++row) {
      offsets.push_back(static_cast<velox::vector_size_t>(keys.size()));
      for (const int32_t key : {stripe, stripe + kStripeCount, 100}) {
        keys.push_back(key);
        values.push_back(key * 1'000 + row);
      }
    }
    batches.push_back(vectorMaker.rowVector(
        {"features"},
        {vectorMaker.mapVector(
            offsets,
            vectorMaker.flatVector<int32_t>(keys),
            vectorMaker.flatVector<int64_t>(values))}));
  }

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["features"];
  setStripeGroupFormat(writerOptions);
  // Each vector is flushed into its own stripe.
  const auto file =
      nimble::test::createNimbleFile(*rootPool_, batches, writerOptions);

  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
      std::dynamic_pointer_cast<const velox::RowType>(batches[0]->type()));
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), nimble::BatchReadParams{});
  for (int32_t stripe = 0; stripe < kStripeCount; ++stripe) {
    SCOPED_TRACE(fmt::format("stripe={}", stripe));
    velox::VectorPtr result;
    ASSERT_TRUE(reader.next(kRowsPerStripe, result));
    ASSERT_EQ(result->size(), kRowsPerStripe);
    for (int32_t row = 0; row < kRowsPerStripe; ++row) {
      EXPECT_TRUE(batches[stripe]->equalValueAt(result.get(), row, row));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    BatchReaderStripeGroupFormatTestSuite,
    BatchReaderStripeGroupFormatTest,
    ::testing::Values(
        StripeGroupFormat{nimble::StripeGroup::EncodingLayout::kRaw},
        StripeGroupFormat{nimble::StripeGroup::EncodingLayout::kStreamMajor},
        StripeGroupFormat{
            nimble::StripeGroup::EncodingLayout::kStreamMajor,
            /*sparseLayout=*/true}),
    [](const ::testing::TestParamInfo<StripeGroupFormat>& info) {
      return info.param.debugString();
    });

TEST_P(BatchReaderTest, sharedDictionary) {
  const auto valueUniverse = sharedDictionaryValueUniverse();
  const std::array<nimble::SharedDictionaryScope, 3> scopes{
      nimble::SharedDictionaryScope::Stripe,
      nimble::SharedDictionaryScope::File,
      nimble::SharedDictionaryScope::External};
  const std::array<uint32_t, 3> readSizes{127, 64, 251};

  for (const bool nullableData : {false, true}) {
    for (const auto scope : scopes) {
      SCOPED_TRACE(
          fmt::format("scope={}, nullableData={}", scope, nullableData));
      const uint32_t dictionaryId =
          scope == nimble::SharedDictionaryScope::Stripe ? 0 : 17;
      std::shared_ptr<const nimble::ExternalDictionaryResolver> resolver;
      if (scope == nimble::SharedDictionaryScope::External) {
        resolver = std::make_shared<SharedDictionaryTestResolver>(
            std::vector<std::pair<uint32_t, std::vector<int32_t>>>{
                {dictionaryId, valueUniverse}},
            leafPool_.get());
      }

      const std::vector<SharedDictionarySource> sources{{
          .columnName = "shared",
          .dictionaryKey = 10,
          .scope = scope,
          .dictionaryId = dictionaryId,
      }};
      auto input = makeSharedDictionaryInput(
          leafPool_.get(),
          /*rowCount=*/2'000,
          sources,
          valueUniverse,
          nullableData);
      const auto file = writeWithRandomStripes(
          rootPool_.get(),
          input,
          sharedDictionaryWriterOptions(
              sources,
              {.skipConstantFlatMapInMapStreams =
                   skipConstantFlatMapInMapStreams(),
               .externalDictionaryResolver = resolver}),
          /*seed=*/0xB1170000u + dictionaryId + nullableData);

      if (!FLAGS_output_test_file_path.empty()) {
        folly::writeFile(file, FLAGS_output_test_file_path.c_str());
      }

      validateSharedDictionaryRead(input, file, resolver, readSizes);
    }
  }
}

TEST_P(BatchReaderTest, sharedDictionaryRandomizedSourcesAndStripes) {
  constexpr uint32_t kSeed{0xB117D1C7};
  SCOPED_TRACE(fmt::format("seed={}", kSeed));

  const auto valueUniverse = sharedDictionaryValueUniverse();
  const std::vector<SharedDictionarySource> sources{
      {
          .columnName = "stripe",
          .dictionaryKey = 10,
          .scope = nimble::SharedDictionaryScope::Stripe,
          .dictionaryId = 0,
      },
      {
          .columnName = "file",
          .dictionaryKey = 20,
          .scope = nimble::SharedDictionaryScope::File,
          .dictionaryId = 7,
      },
      {
          .columnName = "external",
          .dictionaryKey = 30,
          .scope = nimble::SharedDictionaryScope::External,
          .dictionaryId = 17,
      },
  };
  auto resolver = std::make_shared<SharedDictionaryTestResolver>(
      std::vector<std::pair<uint32_t, std::vector<int32_t>>>{
          {sources.back().dictionaryId, valueUniverse}},
      leafPool_.get());
  auto input = makeSharedDictionaryInput(
      leafPool_.get(),
      /*rowCount=*/1'024,
      sources,
      valueUniverse,
      /*nullableData=*/true);
  const auto file = writeWithRandomStripes(
      rootPool_.get(),
      input,
      sharedDictionaryWriterOptions(
          sources,
          {.skipConstantFlatMapInMapStreams = skipConstantFlatMapInMapStreams(),
           .externalDictionaryResolver = resolver}),
      kSeed);

  {
    auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
    auto tabletOptions = makeTestTabletOptions(leafPool_.get());
    tabletOptions.externalDictionaryResolver = resolver;
    auto tablet =
        nimble::TabletReader::create(readFile, leafPool_.get(), tabletOptions);
    EXPECT_GT(tablet->stripeCount(), 1);
  }

  const std::array<uint32_t, 4> readSizes{89, 17, 233, 5};
  validateSharedDictionaryRead(input, file, resolver, readSizes);
}

TEST_P(BatchReaderTest, readComplexData) {
  auto type = velox::ROW({
      {"tinyint_val", velox::TINYINT()},
      {"smallint_val", velox::SMALLINT()},
      {"int_val", velox::INTEGER()},
      {"long_val", velox::BIGINT()},
      {"float_val", velox::REAL()},
      {"double_val", velox::DOUBLE()},
      {"bool_val", velox::BOOLEAN()},
      {"string_val", velox::VARCHAR()},
      {"array_val", velox::ARRAY(velox::BIGINT())},
      {"map_val", velox::MAP(velox::INTEGER(), velox::BIGINT())},
      {"struct_val",
       velox::ROW({
           {"float_val", velox::REAL()},
           {"double_val", velox::DOUBLE()},
       })},
      {"nested_val",
       velox::MAP(
           velox::INTEGER(),
           velox::ROW({
               {"float_val", velox::REAL()},
               {"array_val",
                velox::ARRAY(velox::MAP(velox::INTEGER(), velox::BIGINT()))},
           }))},
  });

  auto typeUpcast = velox::ROW({
      {"tinyint_val", velox::SMALLINT()},
      {"smallint_val", velox::INTEGER()},
      {"int_val", velox::BIGINT()},
      {"long_val", velox::BIGINT()},
      {"float_val", velox::DOUBLE()},
      {"double_val", velox::DOUBLE()},
      {"bool_val", velox::INTEGER()},
      {"string_val", velox::VARCHAR()},
      {"array_val", velox::ARRAY(velox::BIGINT())},
      {"map_val", velox::MAP(velox::INTEGER(), velox::BIGINT())},
      {"struct_val",
       velox::ROW({
           {"float_val", velox::REAL()},
           {"double_val", velox::DOUBLE()},
       })},
      {"nested_val",
       velox::MAP(
           velox::INTEGER(),
           velox::ROW({
               {"float_val", velox::REAL()},
               {"array_val",
                velox::ARRAY(velox::MAP(velox::INTEGER(), velox::BIGINT()))},
           }))},
  });

  for (size_t batchSize : {5, 1234}) {
    velox::VectorFuzzer fuzzer({.vectorSize = batchSize}, leafPool_.get());
    auto vector = fuzzer.fuzzInputFlatRow(type);
    auto file = nimble::test::createNimbleFile(*rootPool_, vector);

    for (bool upcast : {false, true}) {
      for (uint32_t readSize : {1, 2, 5, 7, 20, 100, 555, 2000}) {
        velox::InMemoryReadFile readFile(file);
        auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
            std::dynamic_pointer_cast<const velox::RowType>(
                upcast ? typeUpcast : vector->type()));
        nimble::BatchReader reader(
            &readFile, *leafPool_, std::move(selector), createReadParams());

        velox::vector_size_t rowIndex = 0;
        std::vector<uint32_t> childRowIndices(
            vector->as<velox::RowVector>()->childrenSize(), 0);
        velox::VectorPtr result;
        while (reader.next(readSize, result)) {
          ASSERT_EQ(result->type()->kind(), velox::TypeKind::ROW);
          if (upcast) {
            verifyUpcastedScalars<int8_t, int16_t>(
                vector->as<velox::RowVector>()->childAt(0),
                childRowIndices[0],
                result->as<velox::RowVector>()->childAt(0),
                readSize);
            verifyUpcastedScalars<int16_t, int32_t>(
                vector->as<velox::RowVector>()->childAt(1),
                childRowIndices[1],
                result->as<velox::RowVector>()->childAt(1),
                readSize);
            verifyUpcastedScalars<int32_t, int64_t>(
                vector->as<velox::RowVector>()->childAt(2),
                childRowIndices[2],
                result->as<velox::RowVector>()->childAt(2),
                readSize);
            verifyUpcastedScalars<int64_t, int64_t>(
                vector->as<velox::RowVector>()->childAt(3),
                childRowIndices[3],
                result->as<velox::RowVector>()->childAt(3),
                readSize);
            verifyUpcastedScalars<float, double>(
                vector->as<velox::RowVector>()->childAt(4),
                childRowIndices[4],
                result->as<velox::RowVector>()->childAt(4),
                readSize);
            verifyUpcastedScalars<double, double>(
                vector->as<velox::RowVector>()->childAt(5),
                childRowIndices[5],
                result->as<velox::RowVector>()->childAt(5),
                readSize);
            verifyUpcastedScalars<bool, int32_t>(
                vector->as<velox::RowVector>()->childAt(6),
                childRowIndices[6],
                result->as<velox::RowVector>()->childAt(6),
                readSize);
          } else {
            for (velox::vector_size_t i = 0; i < result->size(); ++i) {
              ASSERT_TRUE(vector->equalValueAt(result.get(), rowIndex, i))
                  << "Content mismatch at index " << rowIndex
                  << "\nReference: " << vector->toString(rowIndex)
                  << "\nResult: " << result->toString(i);

              ++rowIndex;
            }
          }
        }
      }
    }
  }
}

DEBUG_ONLY_TEST_P(BatchReaderTest, parallelDecode) {
  velox::common::testutil::TestValue::enable();

  const auto nestedType = velox::ROW({
      {"integer", velox::BIGINT()},
      {"floatingPoint", velox::DOUBLE()},
  });
  const auto type = velox::ROW({
      {"left", nestedType},
      {"right", nestedType},
  });
  velox::VectorFuzzer fuzzer(
      {.vectorSize = 50, .nullRatio = 0}, leafPool_.get());
  const auto input = fuzzer.fuzzInputRow(type);
  const auto file = nimble::test::createNimbleFile(*rootPool_, input);
  const auto readFile = std::make_shared<velox::InMemoryReadFile>(file);

  constexpr uint32_t kMaxDecodeParallelism{4};
  folly::CPUThreadPoolExecutor executor{kMaxDecodeParallelism};

  // Keep the decode pool count aligned with the parallel task budget.
  std::vector<std::shared_ptr<velox::memory::MemoryPool>> decodePoolOwners;
  decodePoolOwners.reserve(kMaxDecodeParallelism);
  nimble::BatchReadParams params;
  params.decodeExecutor = &executor;
  params.maxDecodeParallelism = kMaxDecodeParallelism;
  params.minStreamsPerDecodeTask = 1;
  for (uint32_t i = 0; i < kMaxDecodeParallelism; ++i) {
    decodePoolOwners.emplace_back(
        rootPool_->addLeafChild(fmt::format("parallel_decode_{}", i)));
    params.decodePools.emplace_back(decodePoolOwners.back().get());
  }

  velox::VectorPtr result;
  {
    std::vector<uint32_t> plannedTaskCounts;
    SCOPED_TESTVALUE_SET(
        "facebook::nimble::DecodePlanBuilder::build",
        std::function<void(const uint32_t*)>([&](const uint32_t* taskCount) {
          plannedTaskCounts.emplace_back(*taskCount);
        }));
    std::atomic_uint32_t numParallelRowDecodes{0};
    std::atomic_bool unexpectedTaskCount{false};
    SCOPED_TESTVALUE_SET(
        "facebook::nimble::decodeChildRanges",
        std::function<void(const uint32_t*)>([&](const uint32_t* taskCount) {
          if (*taskCount != 2) {
            unexpectedTaskCount = true;
          }
          ++numParallelRowDecodes;
        }));

    auto reader = createBatchReader(readFile, *leafPool_, nullptr, params);
    ASSERT_TRUE(reader->next(input->size(), result));
    EXPECT_FALSE(reader->next(1, result));

    const std::vector<uint32_t> expectedTaskCounts{2, 2, 2};
    EXPECT_EQ(plannedTaskCounts, expectedTaskCounts);
    EXPECT_EQ(numParallelRowDecodes, expectedTaskCounts.size());
    EXPECT_FALSE(unexpectedTaskCount);
  }

  ASSERT_EQ(result->size(), input->size());
  for (velox::vector_size_t row = 0; row < result->size(); ++row) {
    EXPECT_TRUE(input->equalValueAt(result.get(), row, row));
  }
  EXPECT_GT(decodePoolOwners[0]->stats().cumulativeBytes, 0);
  EXPECT_GT(decodePoolOwners[1]->stats().cumulativeBytes, 0);

  auto skipReader = createBatchReader(readFile, *leafPool_, nullptr, params);
  constexpr uint32_t kNumSkippedRows{17};
  EXPECT_EQ(skipReader->skipRows(kNumSkippedRows), kNumSkippedRows);
  ASSERT_TRUE(skipReader->next(input->size(), result));
  ASSERT_EQ(result->size(), input->size() - kNumSkippedRows);
  for (velox::vector_size_t row = 0; row < result->size(); ++row) {
    EXPECT_TRUE(input->equalValueAt(result.get(), row + kNumSkippedRows, row));
  }
}

TEST_P(BatchReaderTest, lifetime) {
  velox::StringView s{"012345678901234567890123456789"};
  std::vector<velox::StringView> strings{s, s, s, s, s};
  std::vector<std::vector<velox::StringView>> stringsOfStrings{
      strings, strings, strings, strings, strings};
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  auto vector = vectorMaker.rowVector(
      {vectorMaker.flatVector<int32_t>({1, 2, 3, 4, 5}),
       vectorMaker.flatVector(strings),
       vectorMaker.arrayVector<velox::StringView>(stringsOfStrings),
       vectorMaker.mapVector<int32_t, velox::StringView>(
           5,
           /*sizeAt*/ [](auto row) { return row; },
           /*keyAt*/ [](auto row) { return row; },
           /*valueAt*/
           [&s](auto /* row */) { return s; }),
       vectorMaker.rowVector(
           /* childNames */ {"a", "b"},
           /* children */
           {vectorMaker.flatVector<float>({1., 2., 3., 4., 5.}),
            vectorMaker.flatVector(strings)})});

  velox::VectorPtr result;
  {
    auto file = nimble::test::createNimbleFile(*rootPool_, vector);
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
        std::dynamic_pointer_cast<const velox::RowType>(vector->type()));
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());

    ASSERT_TRUE(reader.next(vector->size(), result));
    ASSERT_FALSE(reader.next(vector->size(), result));
  }

  // At this point, the reader is dropped, so the vector should be
  // self-contained and doesn't rely on the reader state.

  ASSERT_EQ(vector->size(), result->size());
  ASSERT_EQ(result->type()->kind(), velox::TypeKind::ROW);

  for (int32_t i = 0; i < result->size(); ++i) {
    ASSERT_TRUE(vector->equalValueAt(result.get(), i, i))
        << "Content mismatch at index " << i
        << "\nReference: " << vector->toString(i)
        << "\nResult: " << result->toString(i);
  }
}

TEST_P(FsstStringBatchReaderTest, fsstStringBatchReader) {
  constexpr int kRows = 2'000;
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  auto vector = vectorMaker.rowVector(
      {vectorMaker.flatVector<int64_t>(kRows, [](auto i) { return i; }),
       vectorMaker.flatVector<std::string>(kRows, [](auto i) {
         return fmt::format("common/prefix/for/fsst/batch/{}", i % 32);
       })});

  nimble::WriterOptions writerOptions;
  writerOptions.fsstCompressionTargetRatio = 10.0;
  writerOptions.encodingLayoutTree.emplace(
      nimble::Kind::Row,
      std::unordered_map<
          nimble::EncodingLayoutTree::StreamIdentifier,
          nimble::EncodingLayout>{},
      "",
      std::vector<nimble::EncodingLayoutTree>{
          nimble::EncodingLayoutTree{nimble::Kind::Scalar, {}, "c0"},
          nimble::EncodingLayoutTree{
              nimble::Kind::Scalar,
              {{nimble::EncodingLayoutTree::StreamIdentifiers::Scalar::
                    ScalarStream,
                makeFsstEncodingLayout()}},
              "c1"}});
  auto file = nimble::test::createNimbleFile(*rootPool_, vector, writerOptions);

  auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
      std::dynamic_pointer_cast<const velox::RowType>(vector->type()));
  auto reader = createBatchReader(readFile, *leafPool_, std::move(selector));

  velox::VectorPtr result;
  int32_t offset = 0;
  while (offset < kRows) {
    ASSERT_TRUE(reader->next(137, result));
    for (int32_t i = 0; i < result->size(); ++i) {
      ASSERT_TRUE(vector->equalValueAt(result.get(), offset + i, i))
          << "Mismatch at row " << (offset + i);
    }
    offset += result->size();
  }
  ASSERT_FALSE(reader->next(1, result));
}

TEST_P(BatchReaderTest, allValuesNulls) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  auto vector = vectorMaker.rowVector(
      {vectorMaker.flatVectorNullable<int32_t>(
           {std::nullopt, std::nullopt, std::nullopt}),
       vectorMaker.flatVectorNullable<double>(
           {std::nullopt, std::nullopt, std::nullopt}),
       velox::BaseVector::createNullConstant(
           velox::ROW({{"foo", velox::INTEGER()}}), 3, leafPool_.get()),
       velox::BaseVector::createNullConstant(
           velox::MAP(velox::INTEGER(), velox::BIGINT()), 3, leafPool_.get()),
       velox::BaseVector::createNullConstant(
           velox::ARRAY(velox::INTEGER()), 3, leafPool_.get())});

  auto projectedType = velox::ROW({
      {"c0", velox::INTEGER()},
      {"c1", velox::DOUBLE()},
      {"c2", velox::ROW({{"foo", velox::INTEGER()}})},
      {"c3", velox::MAP(velox::INTEGER(), velox::BIGINT())},
      {"c4", velox::ARRAY(velox::INTEGER())},
  });
  velox::VectorPtr result;
  {
    nimble::WriterOptions options;
    options.flatMapColumns["c3"];
    options.dictionaryArrayColumns.insert("c4");
    auto file = nimble::test::createNimbleFile(*rootPool_, vector, options);
    velox::InMemoryReadFile readFile(file);
    nimble::BatchReadParams params = createReadParams();
    params.readFlatMapFieldAsStruct.insert("c3");
    params.flatMapFeatureSelector.insert({"c3", {{"1"}}});
    auto selector =
        std::make_shared<velox::dwio::common::ColumnSelector>(projectedType);
    nimble::BatchReader reader(&readFile, *leafPool_, selector, params);

    ASSERT_TRUE(reader.next(vector->size(), result));
    ASSERT_FALSE(reader.next(vector->size(), result));
  }

  // At this point, the reader is dropped, so the vector should be
  // self-contained and doesn't rely on the reader state.

  ASSERT_EQ(vector->size(), result->size());
  auto& vectorType = result->type();
  ASSERT_EQ(vectorType->kind(), velox::TypeKind::ROW);
  ASSERT_EQ(vectorType->size(), projectedType->size());
  ASSERT_EQ(vectorType->childAt(3)->kind(), velox::TypeKind::ROW);
  ASSERT_EQ(vectorType->childAt(4)->kind(), velox::TypeKind::ARRAY);

  auto resultRow = result->asChecked<velox::RowVector>();
  for (int32_t i = 0; i < result->size(); ++i) {
    for (auto j = 0; j < vectorType->size(); ++j) {
      ASSERT_TRUE(resultRow->childAt(j)->isNullAt(i));
    }
  }
}

TEST_P(BatchReaderTest, stringBuffers) {
  // Creating a string column with 10 identical strings.
  // We will perform 2 reads of 5 rows each, and compare the string buffers
  // generated.
  // Note: all strings are long enough to force Velox to store them in string
  // buffers instead of inlining them.
  std::string s{"012345678901234567890123456789"};
  std::vector<std::string> column{s, s, s, s, s, s, s, s, s, s};
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  auto vector = vectorMaker.rowVector({vectorMaker.flatVector(column)});

  velox::VectorPtr result;
  auto file = nimble::test::createNimbleFile(*rootPool_, vector);
  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
      std::dynamic_pointer_cast<const velox::RowType>(vector->type()));
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());

  ASSERT_TRUE(reader.next(5, result));

  ASSERT_EQ(5, result->size());
  ASSERT_EQ(result->type()->kind(), velox::TypeKind::ROW);
  auto rowVector = result->as<velox::RowVector>();
  ASSERT_EQ(1, rowVector->childrenSize());
  const auto& buffers1 = rowVector->childAt(0)
                             ->as<velox::FlatVector<velox::StringView>>()
                             ->stringBuffers();
  EXPECT_LE(
      1,
      rowVector->childAt(0)
          ->as<velox::FlatVector<velox::StringView>>()
          ->stringBuffers()
          .size());

  // Capture string buffer size after first batch read
  auto bufferSizeFirst = std::accumulate(
      buffers1.begin(), buffers1.end(), 0, [](int sum, const auto& buffer) {
        return sum + buffer->size();
      });

  ASSERT_TRUE(reader.next(5, result));
  rowVector = result->as<velox::RowVector>();
  ASSERT_EQ(1, rowVector->childrenSize());
  const auto& buffers2 = rowVector->childAt(0)
                             ->as<velox::FlatVector<velox::StringView>>()
                             ->stringBuffers();

  ASSERT_EQ(5, result->size());
  EXPECT_LE(
      1,
      rowVector->childAt(0)
          ->as<velox::FlatVector<velox::StringView>>()
          ->stringBuffers()
          .size());

  // Capture string buffer size after second batch read. Since both batched
  // contain exactly the same strings ,batch sizes should match.
  auto bufferSizeSecond = std::accumulate(
      buffers2.begin(), buffers2.end(), 0, [](int sum, const auto& buffer) {
        return sum + buffer->size();
      });

  EXPECT_EQ(bufferSizeFirst, bufferSizeSecond);
}

TEST_P(BatchReaderTest, nullVectors) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  // In the following table, the first 5 rows contain nulls and the last 5
  // rows don't.
  auto vector = vectorMaker.rowVector(
      {vectorMaker.flatVectorNullable<int32_t>(
           {1, 2, std::nullopt, 4, 5, 6, 7, 8, 9, 10}),
       vectorMaker.flatVectorNullable<velox::StringView>(
           {"1", std::nullopt, "3", "4", "5", "6", "7", "8", "9", "10"}),
       vectorMaker.arrayVectorNullable<double>(
           {std::vector<std::optional<double>>{1.0, 2.2, std::nullopt},
            {},
            std::nullopt,
            std::vector<std::optional<double>>{1.1, 2.0},
            {},
            std::vector<std::optional<double>>{6.1},
            std::vector<std::optional<double>>{7.1},
            std::vector<std::optional<double>>{8.1},
            std::vector<std::optional<double>>{9.1},
            std::vector<std::optional<double>>{10.1}}),
       vectorMaker.mapVector<int32_t, int64_t>(
           10,
           /*sizeAt*/ [](auto row) { return row; },
           /*keyAt*/ [](auto row) { return row; },
           /*valueAt*/
           [](auto row) { return row; },
           /*isNullAt*/ [](auto row) { return row < 5 && row % 2 == 0; }),
       vectorMaker.rowVector(
           /* childNames */ {"a", "b"},
           /* children */
           {vectorMaker.flatVector<int32_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
            vectorMaker.flatVector<double>(
                {1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.10})})});
  vector->childAt(4)->setNull(2, true); // Set null in row vector

  auto file = nimble::test::createNimbleFile(*rootPool_, vector);
  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
      std::dynamic_pointer_cast<const velox::RowType>(vector->type()));

  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());

  velox::VectorPtr result;

  // When reader is reading the first 5 rows
  // vectors should indicate that nulls exist.
  ASSERT_TRUE(reader.next(5, result));
  ASSERT_EQ(5, result->size());
  ASSERT_EQ(velox::TypeKind::ROW, result->type()->kind());

  auto rowVector = result->as<velox::RowVector>();

  ASSERT_EQ(5, rowVector->childrenSize());
  EXPECT_TRUE(rowVector->childAt(0)->mayHaveNulls());
  EXPECT_TRUE(rowVector->childAt(1)->mayHaveNulls());
  EXPECT_TRUE(rowVector->childAt(2)->mayHaveNulls());
  EXPECT_TRUE(rowVector->childAt(3)->mayHaveNulls());
  EXPECT_TRUE(rowVector->childAt(4)->mayHaveNulls());

  for (int32_t i = 0; i < result->size(); ++i) {
    ASSERT_TRUE(vector->equalValueAt(result.get(), i, i))
        << "Content mismatch at index " << i
        << "\nReference: " << vector->toString(i)
        << "\nResult: " << result->toString(i);
  }

  // When reader is reading the last 5 rows, it should identify that no null
  // exist and optimize vectors to efficiently indicate that.
  ASSERT_TRUE(reader.next(5, result));
  rowVector = result->as<velox::RowVector>();

  EXPECT_FALSE(rowVector->childAt(0)->mayHaveNulls());
  EXPECT_FALSE(rowVector->childAt(1)->mayHaveNulls());
  EXPECT_FALSE(rowVector->childAt(2)->mayHaveNulls());
  EXPECT_FALSE(rowVector->childAt(3)->mayHaveNulls());
  EXPECT_FALSE(rowVector->childAt(4)->mayHaveNulls());

  for (int32_t i = 0; i < result->size(); ++i) {
    ASSERT_TRUE(vector->equalValueAt(result.get(), i + 5, i))
        << "Content mismatch at index " << i + 5
        << "\nReference: " << vector->toString(i + 5)
        << "\nResult: " << result->toString(i);
  }

  ASSERT_FALSE(reader.next(1, result));
}

TEST_P(BatchReaderTest, slidingWindowMapSizeOne) {
  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 1,
      /* keys */ {1, 2},
      /* values */ {0.1, 0.2},
      /* offsets */ {0});

  // Nullable cases
  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 1,
      /* keys */ {1, 2},
      /* values */ {0.1, 0.2},
      /* offsets */ {0, 2},
      /* nulls */ {1});
}

TEST_P(BatchReaderTest, slidingWindowMapSizeTwo) {
  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 1,
      /* keys */ {1, 2, 1, 2},
      /* values */ {0.1, 0.2, 0.1, 0.2},
      /* offsets */ {0, 2});

  // Nullable cases
  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 1,
      /* keys */ {1, 2, 1, 2},
      /* values */ {0.1, 0.2, 0.1, 0.2},
      /* offsets */ {0, 2, 2},
      /* nulls */ {1});
}

TEST_P(BatchReaderTest, slidingWindowMapEmpty) {
  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 1,
      /* keys */ {},
      /* values */ {},
      /* offsets */ {0});

  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 1,
      /* keys */ {},
      /* values */ {},
      /* offsets */ {0, 0, 0});

  // Nullable cases
  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 1,
      /* keys */ {},
      /* values */ {},
      /* offsets */ {0, 0, 0, 0},
      /* nulls */ {1});
}

TEST_P(BatchReaderTest, slidingWindowMapMixedEmptyLength) {
  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 5,
      /* keys */ {1, 2, 2, 1, 1, 2, 4, 4},
      /* values */ {0.1, 0.2, 0.2, 0.1, 0.1, 0.3, 0.4, 0.4},
      /* offsets */ {0, 2, 4, 4, 4, 6, 6, 6, 6, 7});

  // Nullable cases
  verifySlidingWindowMap(
      /* deduplicatedMapCount */ 5,
      /* keys */ {1, 2, 2, 1, 1, 2, 4, 4},
      /* values */ {0.1, 0.2, 0.2, 0.1, 0.1, 0.3, 0.4, 0.4},
      /* offsets */ {0, 2, 4, 4, 4, 6, 6, 6, 6, 7, 7},
      /* nulls */ {9});
}

TEST_P(BatchReaderTest, arrayWithOffsetsCaching) {
  auto type = velox::ROW({
      {"dictionaryArray", velox::ARRAY(velox::INTEGER())},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  // Test cache hit on second write
  auto generator = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{1, 2, 3},
                 {1, 2, 3},
                 {1, 2, 3, 4, 5},
                 {1, 2, 3, 4, 5},
                 {1, 2, 3, 4, 5},
                 {1, 2, 3, 4, 5}}),
        });
  };
  auto halfGenerator = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{1, 2, 3}, {1, 2, 3}, {1, 2, 3, 4, 5}}),
        });
  };
  auto otherHalfGenerator = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}}),
        });
  };

  auto leftGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {generator});
  auto rightGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {halfGenerator, otherHalfGenerator});
  auto expectedTotalArrays = 6;
  auto expectedUniqueArrays = 2;
  auto left = getReaderForWrite(*leafPool_, rowType, leftGenerators, 1);
  auto right = getReaderForWrite(*leafPool_, rowType, rightGenerators, 1);

  verifyReadersEqual(
      std::move(left),
      std::move(right),
      expectedTotalArrays,
      expectedUniqueArrays);

  // Test cache miss on second write
  // We can re-use the totalGenerator since the total output is unchanged
  auto halfGeneratorCacheMiss = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>({{1, 2, 3}, {1, 2, 3}}),
        });
  };
  auto otherHalfGeneratorCacheMiss = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{1, 2, 3, 4, 5},
                 {1, 2, 3, 4, 5},
                 {1, 2, 3, 4, 5},
                 {1, 2, 3, 4, 5}}),
        });
  };

  rightGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {halfGeneratorCacheMiss, otherHalfGeneratorCacheMiss});
  expectedTotalArrays = 6;
  expectedUniqueArrays = 2;
  left = getReaderForWrite(*leafPool_, rowType, leftGenerators, 1);
  right = getReaderForWrite(*leafPool_, rowType, rightGenerators, 1);

  verifyReadersEqual(
      std::move(left),
      std::move(right),
      expectedTotalArrays,
      expectedUniqueArrays);

  // Check cached value against null on next write.
  auto fullGeneratorWithNull = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVectorNullable<int32_t>(
                {std::vector<std::optional<int32_t>>{1, 2, 3},
                 std::vector<std::optional<int32_t>>{1, 2, 3},
                 std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5},
                 std::nullopt,
                 std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5},
                 std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5}}),
        });
  };
  auto halfGeneratorNoNull = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVectorNullable<int32_t>(
                {std::vector<std::optional<int32_t>>{1, 2, 3},
                 std::vector<std::optional<int32_t>>{1, 2, 3},
                 std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5}}),
        });
  };
  auto otherHalfGeneratorWithNull = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVectorNullable<int32_t>(
                {std::nullopt,
                 std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5},
                 std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5}}),
        });
  };

  leftGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {fullGeneratorWithNull});
  rightGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {halfGeneratorNoNull, otherHalfGeneratorWithNull});

  expectedTotalArrays = 6; // null array included in count
  expectedUniqueArrays = 2; // {{1, 2, 3}, {1, 2, 3, 4, 5}}
  left = getReaderForWrite(*leafPool_, rowType, leftGenerators, 1);
  right = getReaderForWrite(*leafPool_, rowType, rightGenerators, 1);

  verifyReadersEqual(
      std::move(left),
      std::move(right),
      expectedTotalArrays,
      expectedUniqueArrays);

  // Check cache stores last valid value, and not null.
  // Re-use total generator from previous test case
  auto halfGeneratorWithNull = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVectorNullable<int32_t>(
                {std::vector<std::optional<int32_t>>{1, 2, 3},
                 std::vector<std::optional<int32_t>>{1, 2, 3},
                 std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5},
                 std::nullopt}),
        });
  };
  auto otherHalfGeneratorNoNull = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVectorNullable<int32_t>(
                {std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5},
                 std::vector<std::optional<int32_t>>{1, 2, 3, 4, 5}}),
        });
  };
  rightGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {halfGeneratorWithNull, otherHalfGeneratorNoNull});

  expectedTotalArrays = 6; // null array included in count
  expectedUniqueArrays = 2; // {{1, 2, 3}, {1, 2, 3, 4, 5}}
  left = getReaderForWrite(*leafPool_, rowType, leftGenerators, 1);
  right = getReaderForWrite(*leafPool_, rowType, rightGenerators, 1);

  verifyReadersEqual(
      std::move(left),
      std::move(right),
      expectedTotalArrays,
      expectedUniqueArrays);

  // Check cached value against empty vector
  auto fullGeneratorWithEmpty = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{1, 2, 3},
                 {1, 2, 3},
                 {1, 2, 3, 4, 5},
                 {},
                 {1, 2, 3, 4, 5},
                 {1, 2, 3, 4, 5}}),
        });
  };

  auto halfGeneratorNoEmpty = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{1, 2, 3}, {1, 2, 3}, {1, 2, 3, 4, 5}}),
        });
  };
  auto otherHalfGeneratorWithEmpty = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{}, {1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}}),
        });
  };

  leftGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {fullGeneratorWithEmpty});
  rightGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {halfGeneratorNoEmpty, otherHalfGeneratorWithEmpty});
  expectedTotalArrays = 6; // empty array included in count
  expectedUniqueArrays = 4; // {{1, 2, 3}, {1, 2, 3, 4, 5}, {}, {1, 2, 3, 4, 5}}
  left = getReaderForWrite(*leafPool_, rowType, leftGenerators, 1);
  right = getReaderForWrite(*leafPool_, rowType, rightGenerators, 1);

  verifyReadersEqual(
      std::move(left),
      std::move(right),
      expectedTotalArrays,
      expectedUniqueArrays);

  // Test empty vector stored in cache from first write
  // Re-use total generator from last test case
  auto halfGeneratorWithEmpty = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{1, 2, 3}, {1, 2, 3}, {1, 2, 3, 4, 5}, {}}),
        });
  };
  auto otherHalfGeneratorNoEmpty = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            vectorMaker.arrayVector<int32_t>(
                {{1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}}),
        });
  };

  leftGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {fullGeneratorWithEmpty});
  rightGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>(
          {halfGeneratorWithEmpty, otherHalfGeneratorNoEmpty});
  expectedTotalArrays = 6; // empty array included in count
  expectedUniqueArrays = 4; // {{1, 2, 3}, {1, 2, 3, 4, 5}, {}, {1, 2, 3, 4, 5}}
  left = getReaderForWrite(*leafPool_, rowType, leftGenerators, 1);
  right = getReaderForWrite(*leafPool_, rowType, rightGenerators, 1);

  verifyReadersEqual(
      std::move(left),
      std::move(right),
      expectedTotalArrays,
      expectedUniqueArrays);
}

TEST_P(BatchReaderTest, dictionaryEncodedPassthrough) {
  // test duplicate in first index
  auto offsets = std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2};
  auto dictionaryValues =
      std::vector<std::vector<int32_t>>{{10, 15, 20}, {30, 40, 50}, {3, 4, 5}};
  auto fullArrayVector = std::vector<std::vector<int32_t>>{
      {10, 15, 20}, {10, 15, 20}, {30, 40, 50}, {3, 4, 5}};
  verifyDictionaryEncodedPassthrough(
      offsets, dictionaryValues, fullArrayVector);

  // test duplicate in middle index
  offsets = std::vector<std::optional<velox::vector_size_t>>{0, 1, 1, 2};
  dictionaryValues =
      std::vector<std::vector<int32_t>>{{10, 15}, {30, 40, 50, 60}, {3, 4, 5}};
  fullArrayVector = std::vector<std::vector<int32_t>>{
      {10, 15}, {30, 40, 50, 60}, {30, 40, 50, 60}, {3, 4, 5}};
  verifyDictionaryEncodedPassthrough(
      offsets, dictionaryValues, fullArrayVector);

  // test duplicate in last index
  offsets = std::vector<std::optional<velox::vector_size_t>>{0, 1, 2, 2, 2};
  dictionaryValues = std::vector<std::vector<int32_t>>{
      {10, 15}, {30, 40, 50, 60}, {3, 4, 5, 6, 7}};
  fullArrayVector = std::vector<std::vector<int32_t>>{
      {10, 15},
      {30, 40, 50, 60},
      {3, 4, 5, 6, 7},
      {3, 4, 5, 6, 7},
      {3, 4, 5, 6, 7}};
  verifyDictionaryEncodedPassthrough(
      offsets, dictionaryValues, fullArrayVector);

  // test all duplicated
  offsets = std::vector<std::optional<velox::vector_size_t>>{0, 0, 0, 0, 0};
  dictionaryValues = std::vector<std::vector<int32_t>>{{10, 15, 20}};
  fullArrayVector = std::vector<std::vector<int32_t>>{
      {10, 15, 20}, {10, 15, 20}, {10, 15, 20}, {10, 15, 20}, {10, 15, 20}};
  verifyDictionaryEncodedPassthrough(
      offsets, dictionaryValues, fullArrayVector);

  // test none duplictaed
  offsets = std::vector<std::optional<velox::vector_size_t>>{0, 1, 2, 3, 4};
  dictionaryValues = std::vector<std::vector<int32_t>>{
      {10, 15, 20}, {11, 14, 21}, {12, 13, 22}, {0, 0, 0}, {100, 99, 98}};
  fullArrayVector = std::vector<std::vector<int32_t>>{
      {10, 15, 20}, {11, 14, 21}, {12, 13, 22}, {0, 0, 0}, {100, 99, 98}};
  verifyDictionaryEncodedPassthrough(
      offsets, dictionaryValues, fullArrayVector);

  // test all empty
  offsets = std::vector<std::optional<velox::vector_size_t>>{};
  dictionaryValues = std::vector<std::vector<int32_t>>{};
  fullArrayVector = std::vector<std::vector<int32_t>>{};
  verifyDictionaryEncodedPassthrough(
      offsets, dictionaryValues, fullArrayVector);

  // test null in first index
  offsets =
      std::vector<std::optional<velox::vector_size_t>>{std::nullopt, 0, 1, 2};
  dictionaryValues =
      std::vector<std::vector<int32_t>>{{10, 15, 20}, {30, 40, 50}, {3, 4, 5}};
  auto fullArrayVectorNullable =
      std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
          std::nullopt,
          std::vector<std::optional<int32_t>>{10, 15, 20},
          std::vector<std::optional<int32_t>>{30, 40, 50},
          std::vector<std::optional<int32_t>>{3, 4, 5}};
  verifyDictionaryEncodedPassthroughNullable(
      offsets, dictionaryValues, fullArrayVectorNullable);

  // test duplicates split over null in middle
  offsets = std::vector<std::optional<velox::vector_size_t>>{
      std::nullopt, 0, std::nullopt, 0, 1};
  dictionaryValues =
      std::vector<std::vector<int32_t>>{{10, 15, 20}, {30, 40, 50, 60}};
  fullArrayVectorNullable =
      std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
          std::nullopt,
          std::vector<std::optional<int32_t>>{10, 15, 20},
          std::nullopt,
          std::vector<std::optional<int32_t>>{10, 15, 20},
          std::vector<std::optional<int32_t>>{30, 40, 50, 60}};
  verifyDictionaryEncodedPassthroughNullable(
      offsets, dictionaryValues, fullArrayVectorNullable);

  // test duplicates split over multiple nulls in middle
  offsets = std::vector<std::optional<velox::vector_size_t>>{
      std::nullopt, 0, std::nullopt, std::nullopt, 0, 1};
  dictionaryValues =
      std::vector<std::vector<int32_t>>{{10, 15, 20}, {30, 40, 50, 60}};
  fullArrayVectorNullable =
      std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
          std::nullopt,
          std::vector<std::optional<int32_t>>{10, 15, 20},
          std::nullopt,
          std::nullopt,
          std::vector<std::optional<int32_t>>{10, 15, 20},
          std::vector<std::optional<int32_t>>{30, 40, 50, 60}};
  verifyDictionaryEncodedPassthroughNullable(
      offsets, dictionaryValues, fullArrayVectorNullable);

  // test all null
  offsets = std::vector<std::optional<velox::vector_size_t>>{
      std::nullopt, std::nullopt, std::nullopt};
  dictionaryValues = std::vector<std::vector<int32_t>>{};
  fullArrayVectorNullable =
      std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
          std::nullopt, std::nullopt, std::nullopt};
  verifyDictionaryEncodedPassthroughNullable(
      offsets, dictionaryValues, fullArrayVectorNullable);
}

TEST_P(BatchReaderTest, dictionaryEncodedPassthroughDecoding) {
  auto offsets = std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2};
  auto dictionaryValues =
      std::vector<std::vector<int32_t>>{{10, 15, 20}, {30, 40, 50}, {3, 4, 5}};
  auto type = velox::ROW({
      {"dictionaryArray", velox::ARRAY(velox::CppToType<int32_t>::create())},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  auto dictionaryGeneratorWrapped = [&](auto& /*type*/) {
    return vectorMaker.rowVector(
        {"dictionaryArray"},
        {
            wrapInDictionarySingleIndex(createEncodedDictionaryVectorNullable(
                offsets, dictionaryValues)),
        });
  };

  auto dictionaryGenerators =
      std::vector<std::function<velox::VectorPtr(const velox::RowTypePtr&)>>{
          dictionaryGeneratorWrapped};

  int decodeDictionaryCount = 0;
  auto dictionaryReader = getReaderForWriteWithDecodeCounter(
      *leafPool_, rowType, dictionaryGenerators, decodeDictionaryCount);

  ASSERT_EQ(decodeDictionaryCount, 1);
}

TEST_P(BatchReaderTest, dictionaryEncodingPassthroughCaching) {
  auto firstWriteOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2};
  auto firstWriteDictValues =
      std::vector<std::vector<int32_t>>{{10, 15, 20}, {30, 40, 50}, {3, 4, 5}};

  auto secondWriteOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2};
  auto secondWriteDictValues =
      std::vector<std::vector<int32_t>>{{3, 4, 5}, {9, 9, 9}, {0, 1, 2}};

  auto expectedCombinedOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2, 2, 2, 3, 4};
  auto expectedCombinedValues = std::vector<std::vector<int32_t>>{
      {10, 15, 20}, {30, 40, 50}, {3, 4, 5}, {9, 9, 9}, {0, 1, 2}};

  auto arrayValues =
      std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
          std::vector<std::optional<int32_t>>{10, 15, 20},
          std::vector<std::optional<int32_t>>{10, 15, 20},
          std::vector<std::optional<int32_t>>{30, 40, 50},
          std::vector<std::optional<int32_t>>{3, 4, 5},
          std::vector<std::optional<int32_t>>{3, 4, 5},
          std::vector<std::optional<int32_t>>{3, 4, 5},
          std::vector<std::optional<int32_t>>{9, 9, 9},
          std::vector<std::optional<int32_t>>{0, 1, 2}};

  auto expectedTotalArrays = 8;
  auto expectedUniqueArrays = 5;

  verifyDictionaryEncodedPassthroughCached(
      firstWriteOffsets,
      firstWriteDictValues,
      secondWriteOffsets,
      secondWriteDictValues,
      arrayValues,
      expectedCombinedOffsets,
      expectedCombinedValues,
      expectedTotalArrays,
      expectedUniqueArrays);

  // cache empty vector
  firstWriteOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2};
  firstWriteDictValues =
      std::vector<std::vector<int32_t>>{{10, 15}, {30, 40, 50}, {}};

  secondWriteOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2};
  secondWriteDictValues =
      std::vector<std::vector<int32_t>>{{}, {9, 9, 9, 9}, {0, 1, 2}};

  expectedCombinedOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2, 2, 2, 3, 4};
  expectedCombinedValues = std::vector<std::vector<int32_t>>{
      {10, 15}, {30, 40, 50}, {}, {9, 9, 9, 9}, {0, 1, 2}};

  arrayValues = std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
      std::vector<std::optional<int32_t>>{10, 15},
      std::vector<std::optional<int32_t>>{10, 15},
      std::vector<std::optional<int32_t>>{30, 40, 50},
      std::vector<std::optional<int32_t>>{},
      std::vector<std::optional<int32_t>>{},
      std::vector<std::optional<int32_t>>{},
      std::vector<std::optional<int32_t>>{9, 9, 9, 9},
      std::vector<std::optional<int32_t>>{0, 1, 2}};

  expectedTotalArrays = 8;
  expectedUniqueArrays = 5;

  verifyDictionaryEncodedPassthroughCached(
      firstWriteOffsets,
      firstWriteDictValues,
      secondWriteOffsets,
      secondWriteDictValues,
      arrayValues,
      expectedCombinedOffsets,
      expectedCombinedValues,
      expectedTotalArrays,
      expectedUniqueArrays);

  // null does not get cached on first write
  firstWriteOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, std::nullopt};
  firstWriteDictValues =
      std::vector<std::vector<int32_t>>{{10, 15}, {30, 40, 50}};

  secondWriteOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2};
  secondWriteDictValues =
      std::vector<std::vector<int32_t>>{{30, 40, 50}, {9, 9, 9, 9}, {0, 1, 2}};

  expectedCombinedOffsets = std::vector<std::optional<velox::vector_size_t>>{
      0, 0, 1, std::nullopt, 1, 1, 2, 3};
  expectedCombinedValues = std::vector<std::vector<int32_t>>{
      {10, 15}, {30, 40, 50}, {9, 9, 9, 9}, {0, 1, 2}};

  arrayValues = std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
      std::vector<std::optional<int32_t>>{10, 15},
      std::vector<std::optional<int32_t>>{10, 15},
      std::vector<std::optional<int32_t>>{30, 40, 50},
      std::nullopt,
      std::vector<std::optional<int32_t>>{30, 40, 50},
      std::vector<std::optional<int32_t>>{30, 40, 50},
      std::vector<std::optional<int32_t>>{9, 9, 9, 9},
      std::vector<std::optional<int32_t>>{0, 1, 2}};

  expectedTotalArrays = 8;
  expectedUniqueArrays = 4;

  verifyDictionaryEncodedPassthroughCached(
      firstWriteOffsets,
      firstWriteDictValues,
      secondWriteOffsets,
      secondWriteDictValues,
      arrayValues,
      expectedCombinedOffsets,
      expectedCombinedValues,
      expectedTotalArrays,
      expectedUniqueArrays);

  // null in first element of second write still allows for cache hit
  firstWriteOffsets = std::vector<std::optional<velox::vector_size_t>>{0, 0, 1};
  firstWriteDictValues =
      std::vector<std::vector<int32_t>>{{10, 15}, {30, 40, 50}};

  secondWriteOffsets = std::vector<std::optional<velox::vector_size_t>>{
      std::nullopt, 0, 0, 1, 2};
  secondWriteDictValues =
      std::vector<std::vector<int32_t>>{{30, 40, 50}, {9, 9, 9, 9}, {0, 1, 2}};

  expectedCombinedOffsets = std::vector<std::optional<velox::vector_size_t>>{
      0, 0, 1, std::nullopt, 1, 1, 2, 3};
  expectedCombinedValues = std::vector<std::vector<int32_t>>{
      {10, 15}, {30, 40, 50}, {9, 9, 9, 9}, {0, 1, 2}};

  arrayValues = std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
      std::vector<std::optional<int32_t>>{10, 15},
      std::vector<std::optional<int32_t>>{10, 15},
      std::vector<std::optional<int32_t>>{30, 40, 50},
      std::nullopt,
      std::vector<std::optional<int32_t>>{30, 40, 50},
      std::vector<std::optional<int32_t>>{30, 40, 50},
      std::vector<std::optional<int32_t>>{9, 9, 9, 9},
      std::vector<std::optional<int32_t>>{0, 1, 2}};

  expectedTotalArrays = 8;
  expectedUniqueArrays = 4;

  verifyDictionaryEncodedPassthroughCached(
      firstWriteOffsets,
      firstWriteDictValues,
      secondWriteOffsets,
      secondWriteDictValues,
      arrayValues,
      expectedCombinedOffsets,
      expectedCombinedValues,
      expectedTotalArrays,
      expectedUniqueArrays);

  // cache miss
  firstWriteOffsets = std::vector<std::optional<velox::vector_size_t>>{0, 0, 1};
  firstWriteDictValues =
      std::vector<std::vector<int32_t>>{{10, 15}, {30, 40, 50}};

  secondWriteOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2};
  secondWriteDictValues = std::vector<std::vector<int32_t>>{
      {30, 40, 50, 60}, {9, 9, 9, 9}, {0, 1, 2}};

  expectedCombinedOffsets =
      std::vector<std::optional<velox::vector_size_t>>{0, 0, 1, 2, 2, 3, 4};
  expectedCombinedValues = std::vector<std::vector<int32_t>>{
      {10, 15}, {30, 40, 50}, {30, 40, 50, 60}, {9, 9, 9, 9}, {0, 1, 2}};

  arrayValues = std::vector<std::optional<std::vector<std::optional<int32_t>>>>{
      std::vector<std::optional<int32_t>>{10, 15},
      std::vector<std::optional<int32_t>>{10, 15},
      std::vector<std::optional<int32_t>>{30, 40, 50},
      std::vector<std::optional<int32_t>>{30, 40, 50, 60},
      std::vector<std::optional<int32_t>>{30, 40, 50, 60},
      std::vector<std::optional<int32_t>>{9, 9, 9, 9},
      std::vector<std::optional<int32_t>>{0, 1, 2}};

  expectedTotalArrays = 7;
  expectedUniqueArrays = 5;

  verifyDictionaryEncodedPassthroughCached(
      firstWriteOffsets,
      firstWriteDictValues,
      secondWriteOffsets,
      secondWriteDictValues,
      arrayValues,
      expectedCombinedOffsets,
      expectedCombinedValues,
      expectedTotalArrays,
      expectedUniqueArrays);

  // Null at border (both sides)
  // Empty vector caching
  // Cache miss
  // Differently sized arrays at border

  ASSERT_TRUE(true);
}

TEST_P(BatchReaderTest, fuzzSimple) {
  auto type = velox::ROW({
      {"bool_val", velox::BOOLEAN()},
      {"byte_val", velox::TINYINT()},
      {"short_val", velox::SMALLINT()},
      {"int_val", velox::INTEGER()},
      {"long_val", velox::BIGINT()},
      {"float_val", velox::REAL()},
      {"double_val", velox::DOUBLE()},
      {"string_val", velox::VARCHAR()},
      {"binary_val", velox::VARBINARY()},
      // VectorFuzzer generates timestamps within a constrained range
      // (approx +/- 68 years from epoch), which fits within Nimble's
      // int64 microseconds storage, so no overflow occurs.
      {"ts_val", velox::TIMESTAMP()},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;

  // Small batches creates more edge cases.
  size_t batchSize = 10;
  velox::VectorFuzzer noNulls(
      {
          .vectorSize = batchSize,
          .nullRatio = 0,
          .stringLength = 20,
          .stringVariableLength = true,
      },
      leafPool_.get(),
      seed);

  velox::VectorFuzzer hasNulls{
      {
          .vectorSize = batchSize,
          .nullRatio = 0.05,
          .stringLength = 10,
          .stringVariableLength = true,
      },
      leafPool_.get(),
      seed};

  auto iterations = 20;
  auto batches = 20;
  std::mt19937 rng{seed};

  for (auto parallelismFactor : {0U, 1U, folly::available_concurrency()}) {
    LOG(INFO) << "Parallelism Factor: " << parallelismFactor;

    // Executor needs to outlive writerOptions since the latter has a keepAlive
    // on the former.
    std::shared_ptr<folly::CPUThreadPoolExecutor> executor;
    nimble::WriterOptions writerOptions;

    if (parallelismFactor > 0) {
      executor =
          std::make_shared<folly::CPUThreadPoolExecutor>(parallelismFactor);
      writerOptions.encodingExecutor = folly::getKeepAliveToken(*executor);
    }

    for (auto i = 0; i < iterations; ++i) {
      writeAndVerify(
          rng,
          *leafPool_,
          rowType,
          [&](auto& type) { return noNulls.fuzzInputRow(type); },
          vectorEquals,
          batches,
          writerOptions);
      writeAndVerify(
          rng,
          *leafPool_,
          rowType,
          [&](auto& type) { return hasNulls.fuzzInputRow(type); },
          vectorEquals,
          batches,
          writerOptions);
    }
  }
}

TEST_P(BatchReaderTest, fuzzComplex) {
  auto type = velox::ROW(
      {{"array", velox::ARRAY(velox::REAL())},
       {"dict_array", velox::ARRAY(velox::REAL())},
       {"map", velox::MAP(velox::INTEGER(), velox::DOUBLE())},
       {"row",
        velox::ROW({
            {"a", velox::REAL()},
            {"b", velox::INTEGER()},
        })},
       {"row",
        velox::ROW(
            {{"nested_row",
              velox::ROW(
                  {{"nested_nested_row", velox::ROW({{"a", velox::INTEGER()}})},
                   {"b", velox::INTEGER()}})}})},
       {"map",
        velox::MAP(velox::INTEGER(), velox::ROW({{"a", velox::INTEGER()}}))},
       {"nested",
        velox::ARRAY(
            velox::ROW({
                {"a", velox::INTEGER()},
                {"b", velox::MAP(velox::REAL(), velox::REAL())},
            }))},
       {"nested_map_array1",
        velox::MAP(velox::INTEGER(), velox::ARRAY(velox::REAL()))},
       {"nested_map_array2",
        velox::MAP(velox::INTEGER(), velox::ARRAY(velox::INTEGER()))},
       {"dict_map", velox::MAP(velox::INTEGER(), velox::INTEGER())},
       {"timestamp", velox::TIMESTAMP()},
       {"timestamp_array", velox::ARRAY(velox::TIMESTAMP())},
       {"timestamp_map", velox::MAP(velox::INTEGER(), velox::TIMESTAMP())},
       {"row_with_timestamp",
        velox::ROW({
            {"timestamp", velox::TIMESTAMP()},
        })},
       {"timestamp_array_nested",
        velox::ARRAY(velox::ARRAY(velox::TIMESTAMP()))},
       {"timestamp_nested_map_array",
        velox::MAP(velox::TIMESTAMP(), velox::ARRAY(velox::TIMESTAMP()))},
       {"row_with_timestamp_nested",
        velox::ROW({
            {"nested",
             velox::ROW({
                 {"timestamp", velox::TIMESTAMP()},
             })},
        })}});
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;

  // Small batches creates more edge cases.
  size_t batchSize = 10;
  velox::VectorFuzzer noNulls(
      {
          .vectorSize = batchSize,
          .nullRatio = 0,
          .stringLength = 20,
          .stringVariableLength = true,
          .containerLength = 5,
          .containerVariableLength = true,
      },
      leafPool_.get(),
      seed);

  velox::VectorFuzzer hasNulls{
      {
          .vectorSize = batchSize,
          .nullRatio = 0.05,
          .stringLength = 10,
          .stringVariableLength = true,
          .containerLength = 5,
          .containerVariableLength = true,
      },
      leafPool_.get(),
      seed};

  auto iterations = 20;
  auto batches = 20;
  std::mt19937 rng{seed};

  // Executor needs to outlive writerOptions since the latter has a keepAlive on
  // the former.
  std::shared_ptr<folly::CPUThreadPoolExecutor> executor;

  for (auto parallelismFactor : {0U, 1U, folly::available_concurrency()}) {
    LOG(INFO) << "Parallelism Factor: " << parallelismFactor;

    nimble::WriterOptions writerOptions;
    writerOptions.dictionaryArrayColumns.insert("nested_map_array1");
    writerOptions.dictionaryArrayColumns.insert("nested_map_array2");
    writerOptions.dictionaryArrayColumns.insert("dict_array");
    writerOptions.deduplicatedMapColumns.insert("dict_map");

    if (parallelismFactor > 0) {
      executor =
          std::make_shared<folly::CPUThreadPoolExecutor>(parallelismFactor);
      writerOptions.encodingExecutor = folly::getKeepAliveToken(*executor);
    }

    for (auto i = 0; i < iterations; ++i) {
      writeAndVerify(
          rng,
          *leafPool_.get(),
          rowType,
          [&](auto& type) { return noNulls.fuzzInputRow(type); },
          vectorEquals,
          batches,
          writerOptions);
      writeAndVerify(
          rng,
          *leafPool_,
          rowType,
          [&](auto& type) { return hasNulls.fuzzInputRow(type); },
          vectorEquals,
          batches,
          writerOptions);
    }
  }
}

// Round-trips (writer -> reader) the exact complex column types observed in the
// DWRF->Nimble migration workload (D113606229): bigint/varchar arrays,
// string-keyed maps, and a bigint-keyed boolean-valued map. fuzzComplex covers
// INTEGER-keyed maps and REAL arrays but none of these key/value combos, so
// this pins the round-trip for them, with and without nulls.
TEST_P(BatchReaderTest, fuzzMigrationComplexTypes) {
  auto type = velox::ROW({
      {"array_bigint", velox::ARRAY(velox::BIGINT())},
      {"array_varchar", velox::ARRAY(velox::VARCHAR())},
      {"map_varchar_varchar", velox::MAP(velox::VARCHAR(), velox::VARCHAR())},
      {"map_varchar_double", velox::MAP(velox::VARCHAR(), velox::DOUBLE())},
      {"map_bigint_boolean", velox::MAP(velox::BIGINT(), velox::BOOLEAN())},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;

  size_t batchSize = 10;
  velox::VectorFuzzer noNulls(
      {
          .vectorSize = batchSize,
          .nullRatio = 0,
          .stringLength = 20,
          .stringVariableLength = true,
          .containerLength = 5,
          .containerVariableLength = true,
      },
      leafPool_.get(),
      seed);
  velox::VectorFuzzer hasNulls(
      {
          .vectorSize = batchSize,
          .nullRatio = 0.1,
          .stringLength = 10,
          .stringVariableLength = true,
          .containerLength = 5,
          .containerVariableLength = true,
      },
      leafPool_.get(),
      seed);

  auto iterations = 10;
  auto batches = 10;
  std::mt19937 rng{seed};
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify(
        rng,
        *leafPool_,
        rowType,
        [&](auto& rowType) { return noNulls.fuzzInputRow(rowType); },
        vectorEquals,
        batches);
    writeAndVerify(
        rng,
        *leafPool_,
        rowType,
        [&](auto& rowType) { return hasNulls.fuzzInputRow(rowType); },
        vectorEquals,
        batches);
  }
}

TEST_P(BatchReaderTest, arrayWithOffsets) {
  auto type = velox::ROW({
      {"dictionaryArray", velox::ARRAY(velox::INTEGER())},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;

  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  auto iterations = 20;
  auto batches = 20;
  std::mt19937 rng{seed};
  int expectedNumArrays = 0;
  bool checkMemoryLeak = true;

  auto compare = [&](const velox::VectorPtr& vector) {
    ASSERT_EQ(
        vector->wrappedVector()
            ->as<velox::RowVector>()
            ->childAt(0)
            ->loadedVector()
            ->wrappedVector()
            ->size(),
        expectedNumArrays);
  };
  for (auto i = 0; i < iterations; ++i) {
    expectedNumArrays = 1;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>({{1, 2}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>({{1, 2}, {1, 2}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>({{}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>({{}, {}, {}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    expectedNumArrays = 3;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>(
                      {{1, 2}, {1, 2}, {2, 3}, {5, 6, 7}, {5, 6, 7}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>(
                      {{1, 2}, {1, 2}, {2, 3}, {}, {}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>(
                      {{}, {}, {2, 3}, {5, 6, 7}, {5, 6, 7}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>(
                      {{1, 2}, {1, 2}, {}, {5, 6, 7}, {5, 6, 7}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    expectedNumArrays = 4;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVector<int32_t>(
                      {{1, 3}, {1, 2}, {}, {5, 6, 7}, {5, 6, 7}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    expectedNumArrays = 5;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  // The middle element is a 0 length element and not null
                  vectorMaker.arrayVector<int32_t>(
                      {{1, 3}, {1, 2}, {}, {1, 2}, {5, 6, 7}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  // The middle element is a 0 length element and not null
                  vectorMaker.arrayVector<int32_t>(
                      {{1, 3}, {1, 2}, {}, {1, 2}, {5, 6, 7}}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);
  }
}

TEST_P(BatchReaderTest, arrayWithOffsetsNullable) {
  auto type = velox::ROW({
      {"dictionaryArray", velox::ARRAY(velox::INTEGER())},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;

  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  auto iterations = 20;
  auto batches = 20;
  std::mt19937 rng{seed};
  int expectedNumArrays = 0;
  bool checkMemoryLeak = true;

  auto compare = [&](const velox::VectorPtr& vector) {
    ASSERT_EQ(
        vector->wrappedVector()
            ->as<velox::RowVector>()
            ->childAt(0)
            ->loadedVector()
            ->wrappedVector()
            ->size(),
        expectedNumArrays);
  };
  for (auto i = 0; i < iterations; ++i) {
    expectedNumArrays = 1;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVectorNullable<int32_t>({{}, std::nullopt}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVectorNullable<int32_t>({std::nullopt}),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    expectedNumArrays = 2;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVectorNullable<int32_t>({
                      std::vector<std::optional<int32_t>>{1, 2, std::nullopt},
                      {},
                      std::vector<std::optional<int32_t>>{1, 2, std::nullopt},
                      std::nullopt,
                      std::vector<std::optional<int32_t>>{1, 2, std::nullopt},
                      std::vector<std::optional<int32_t>>{1, 2, std::nullopt},
                      std::vector<std::optional<int32_t>>{1, 2},
                  }),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    expectedNumArrays = 2;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVectorNullable<int32_t>({
                      std::vector<std::optional<int32_t>>{1, 3},
                      std::vector<std::optional<int32_t>>{1, 2},
                      {},
                      std::vector<std::optional<int32_t>>{1, 2},
                      std::nullopt,
                      std::vector<std::optional<int32_t>>{1, 2},
                  }),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    expectedNumArrays = 1;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVectorNullable<int32_t>({
                      std::vector<std::optional<int32_t>>{1, 2},
                      std::vector<std::optional<int32_t>>{1, 2},
                      {},
                      std::nullopt,
                      std::vector<std::optional<int32_t>>{1, 2},
                  }),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    expectedNumArrays = 1;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVectorNullable<int32_t>({
                      std::vector<std::optional<int32_t>>{1, 2},
                      std::vector<std::optional<int32_t>>{1, 2},
                      std::vector<std::optional<int32_t>>{1, 2},
                      {},
                      std::nullopt,
                  }),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);

    expectedNumArrays = 1;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVectorNullable<int32_t>({
                      {},
                      std::nullopt,
                      std::vector<std::optional<int32_t>>{1, 2},
                      std::vector<std::optional<int32_t>>{1, 2},
                      std::vector<std::optional<int32_t>>{1, 2},
                  }),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        false,
        checkMemoryLeak);
  }
}

TEST_P(BatchReaderTest, arrayWithOffsetsMultiskips) {
  auto type = velox::ROW({
      {"dictionaryArray", velox::ARRAY(velox::INTEGER())},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;

  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  auto iterations = 50;
  auto batches = 20;
  std::mt19937 rng{seed};
  int expectedNumArrays = 0;
  bool checkMemoryLeak = true;

  auto compare = [&](const velox::VectorPtr& vector) {
    ASSERT_EQ(
        vector->wrappedVector()
            ->as<velox::RowVector>()
            ->childAt(0)
            ->loadedVector()
            ->wrappedVector()
            ->size(),
        expectedNumArrays);
  };

  auto strideVector = [&](const std::vector<std::vector<int32_t>>& vector) {
    std::vector<std::vector<int32_t>> stridedVector;

    for (auto const& vec : vector) {
      for (uint32_t idx = 0; idx < folly::Random::rand32(1, 5, rng); ++idx) {
        stridedVector.push_back(vec);
      }
    }
    return stridedVector;
  };

  for (auto i = 0; i < iterations; ++i) {
    expectedNumArrays = 6;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  // The middle element is a 0 length element and not null
                  vectorMaker.arrayVector<int32_t>(strideVector(
                      {{1, 2}, {1, 2, 3}, {}, {1, 2, 3}, {}, {4, 5, 6, 7}})),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        true,
        checkMemoryLeak);

    expectedNumArrays = 3;
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector(
              {"dictionaryArray"},
              {
                  vectorMaker.arrayVectorNullable<int32_t>({
                      std::vector<std::optional<int32_t>>{1, 2},
                      std::vector<std::optional<int32_t>>{1, 2, 3},
                      std::nullopt,
                      std::vector<std::optional<int32_t>>{1, 2, 3},
                      std::nullopt,
                      std::vector<std::optional<int32_t>>{4, 5, 6, 7},
                  }),
              });
        },
        vectorEquals,
        batches,
        writerOptions,
        {},
        nullptr,
        compare,
        true,
        checkMemoryLeak);
  }
}

namespace {

using NullableWindow = std::optional<std::vector<std::optional<int64_t>>>;

// Generates sliding window rows: mostly slides of the previous window by a
// few values, mixed with identical rows, sub-windows, resets, empty rows,
// null rows and null elements.
std::vector<NullableWindow> makeSlidingWindows(
    std::mt19937& rng,
    uint32_t numRows) {
  std::vector<NullableWindow> rows;
  rows.reserve(numRows);
  std::vector<std::optional<int64_t>> window;
  int64_t nextValue{0};
  const auto newValue = [&]() -> std::optional<int64_t> {
    if (rng() % 20 == 0) {
      return std::nullopt;
    }
    return nextValue++;
  };
  for (uint32_t row = 0; row < numRows; ++row) {
    switch (rng() % 10) {
      case 0:
        rows.emplace_back(std::nullopt);
        continue;
      case 1:
        rows.emplace_back(std::vector<std::optional<int64_t>>{});
        continue;
      case 2: {
        window.clear();
        const auto size = 1 + rng() % 8;
        for (uint32_t i = 0; i < size; ++i) {
          window.emplace_back(newValue());
        }
        break;
      }
      case 3: {
        if (window.empty()) {
          break;
        }
        const auto begin = static_cast<std::ptrdiff_t>(rng() % window.size());
        const auto size =
            static_cast<std::ptrdiff_t>(1 + rng() % (window.size() - begin));
        rows.emplace_back(
            std::vector<std::optional<int64_t>>(
                window.begin() + begin, window.begin() + begin + size));
        continue;
      }
      default: {
        const auto numDropped = static_cast<std::ptrdiff_t>(
            std::min<size_t>(rng() % 3, window.size()));
        window.erase(window.begin(), window.begin() + numDropped);
        const auto numAdded = rng() % 3;
        for (uint32_t i = 0; i < numAdded; ++i) {
          window.emplace_back(newValue());
        }
        break;
      }
    }
    rows.emplace_back(window);
  }
  return rows;
}

} // namespace

TEST_P(BatchReaderTest, slidingWindowArray) {
  const auto rowType = velox::ROW({
      {"events", velox::ARRAY(velox::BIGINT())},
  });
  const uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                                    : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng{seed};
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  nimble::WriterOptions writerOptions;
  writerOptions.slidingWindowArrayColumns.insert("events");
  const auto generator = [&](const velox::RowTypePtr& /*type*/) {
    return vectorMaker.rowVector(
        {"events"},
        {vectorMaker.arrayVectorNullable<int64_t>(
            makeSlidingWindows(rng, 1 + rng() % 200))});
  };
  for (const bool multiSkip : {false, true}) {
    SCOPED_TRACE(fmt::format("multiSkip {}", multiSkip));
    for (int iteration = 0; iteration < 10; ++iteration) {
      writeAndVerify(
          rng,
          *leafPool_,
          rowType,
          generator,
          vectorEquals,
          /*batchCount=*/10,
          writerOptions,
          /*readParams=*/{},
          /*isKeyPresent=*/nullptr,
          /*comparator=*/nullptr,
          multiSkip);
    }
  }
}

TEST_P(BatchReaderTest, slidingWindowArraySharesElements) {
  const auto rowType = velox::ROW({
      {"events", velox::ARRAY(velox::BIGINT())},
  });
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  // Every row slides the previous 100-value window by one value. The file
  // stores the 1'099 distinct positions once, and the rows read back point
  // into one shared elements vector of that size.
  std::mt19937_64 rng{42};
  std::vector<int64_t> events(1'099);
  for (auto& event : events) {
    event = static_cast<int64_t>(rng());
  }
  std::vector<std::vector<int64_t>> windows;
  windows.reserve(1'000);
  for (std::ptrdiff_t row = 0; row < 1'000; ++row) {
    windows.emplace_back(events.begin() + row, events.begin() + row + 100);
  }
  const auto data = vectorMaker.rowVector(
      {"events"}, {vectorMaker.arrayVector<int64_t>(windows)});

  nimble::WriterOptions writerOptions;
  writerOptions.slidingWindowArrayColumns.insert("events");
  std::string file;
  nimble::Writer writer(
      rowType,
      std::make_unique<velox::InMemoryWriteFile>(&file),
      *rootPool_,
      std::move(writerOptions));
  writer.write(data);
  writer.close();

  const auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  auto reader = createBatchReader(readFile, *leafPool_);
  EXPECT_EQ(
      reader->schema()->asRow().childAt(0)->kind(),
      nimble::Kind::SlidingWindowArray);
  velox::VectorPtr result;
  ASSERT_TRUE(reader->next(data->size(), result));
  ASSERT_EQ(result->size(), data->size());
  for (velox::vector_size_t row = 0; row < data->size(); ++row) {
    ASSERT_TRUE(vectorEquals(data, result, row)) << "Mismatch at row " << row;
  }
  const auto* array =
      result->as<velox::RowVector>()->childAt(0)->as<velox::ArrayVector>();
  ASSERT_NE(array, nullptr);
  EXPECT_EQ(array->elements()->size(), events.size());
}

TEST_P(BatchReaderTest, slidingWindowArrayMatchesBase) {
  using Window = std::vector<std::optional<int64_t>>;
  struct TestParam {
    std::string testName;
    std::vector<NullableWindow> rows;
    // Number of values the file stores for 'rows'.
    velox::vector_size_t numStoredElements;

    std::string debugString() const {
      return fmt::format(
          "{}, numStoredElements {}", testName, numStoredElements);
    }
  };

  // Holds rows of 999 zeros, each ending in its own value.
  std::vector<NullableWindow> repetitiveRows;
  repetitiveRows.reserve(20);
  for (int64_t row = 1; row <= 20; ++row) {
    Window window(1'000, int64_t{0});
    window.back() = row;
    repetitiveRows.emplace_back(std::move(window));
  }
  const std::vector<TestParam> testSettings = {
      // The search falls back from the partial match [1, 2, 1] to its border
      // [1], and the row shares [1, 2, 1, 3] at a slide of two.
      {"periodicOverlap", {Window{1, 2, 1, 2, 1, 3}, Window{1, 2, 1, 3, 9}}, 7},
      // The row fits inside the base at a slide of one, past the partial
      // match [5, 5] at no slide.
      {"containedAfterPartialMatch",
       {Window{5, 5, 5, 6, 5, 5}, Window{5, 5, 6}},
       6},
      // A null element matches only a null element, not 0.
      {"nullElement", {Window{7, std::nullopt}, Window{0, 9}}, 4},
      // A row never starts before the row before it: [1, 2] does not reuse
      // the stored [1, 2] once [3, 4] starts at offset 2.
      {"offsetsNeverDecrease",
       {Window{1, 2, 3, 4}, Window{3, 4}, Window{1, 2}},
       6},
      // Every slide matches the zeros and fails at the last base value, so
      // every row is stored in full.
      {"repetitiveValues", repetitiveRows, 20'000},
  };

  const auto rowType = velox::ROW({
      {"events", velox::ARRAY(velox::BIGINT())},
  });
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto data = vectorMaker.rowVector(
        {"events"}, {vectorMaker.arrayVectorNullable<int64_t>(testData.rows)});

    nimble::WriterOptions writerOptions;
    writerOptions.slidingWindowArrayColumns.insert("events");
    std::string file;
    nimble::Writer writer(
        rowType,
        std::make_unique<velox::InMemoryWriteFile>(&file),
        *rootPool_,
        std::move(writerOptions));
    writer.write(data);
    writer.close();

    const auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
    auto reader = createBatchReader(readFile, *leafPool_);
    velox::VectorPtr result;
    ASSERT_TRUE(reader->next(data->size(), result));
    ASSERT_EQ(result->size(), data->size());
    for (velox::vector_size_t row = 0; row < data->size(); ++row) {
      ASSERT_TRUE(vectorEquals(data, result, row)) << "Mismatch at row " << row;
    }
    const auto* array =
        result->as<velox::RowVector>()->childAt(0)->as<velox::ArrayVector>();
    ASSERT_NE(array, nullptr);
    EXPECT_EQ(array->elements()->size(), testData.numStoredElements);
  }
}

TEST_P(BatchReaderTest, slidingWindowArrayFloatBits) {
  const auto rowType = velox::ROW({
      {"scores", velox::ARRAY(velox::REAL())},
  });
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto nanA = std::bit_cast<float>(uint32_t{0x7fc00001});
  const auto nanB = std::bit_cast<float>(uint32_t{0x7fc00002});
  // Row 1 must share only -0.0 with row 0: matching +0.0 to -0.0 or one NaN
  // payload to another would read back different bits.
  const std::vector<std::vector<float>> windows{
      {0.0f, -0.0f},
      {-0.0f, nanA},
      {nanB, nanA},
      {nanA, nanB},
  };
  const auto data = vectorMaker.rowVector(
      {"scores"}, {vectorMaker.arrayVector<float>(windows)});

  nimble::WriterOptions writerOptions;
  writerOptions.slidingWindowArrayColumns.insert("scores");
  std::string file;
  nimble::Writer writer(
      rowType,
      std::make_unique<velox::InMemoryWriteFile>(&file),
      *rootPool_,
      std::move(writerOptions));
  writer.write(data);
  writer.close();

  const auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  auto reader = createBatchReader(readFile, *leafPool_);
  velox::VectorPtr result;
  ASSERT_TRUE(reader->next(data->size(), result));
  const auto* array =
      result->as<velox::RowVector>()->childAt(0)->as<velox::ArrayVector>();
  ASSERT_NE(array, nullptr);
  const auto* elements = array->elements()->asFlatVector<float>();
  ASSERT_NE(elements, nullptr);
  for (size_t row = 0; row < windows.size(); ++row) {
    SCOPED_TRACE(fmt::format("row {}", row));
    const auto rowIndex = static_cast<velox::vector_size_t>(row);
    ASSERT_EQ(array->sizeAt(rowIndex), windows[row].size());
    const auto offset = array->offsetAt(rowIndex);
    for (velox::vector_size_t i = 0; i < array->sizeAt(rowIndex); ++i) {
      EXPECT_EQ(
          std::bit_cast<uint32_t>(elements->valueAt(offset + i)),
          std::bit_cast<uint32_t>(windows[row][i]));
    }
  }
}

TEST_P(BatchReaderTest, slidingWindowArrayDictionaryInput) {
  const auto rowType = velox::ROW({
      {"events", velox::ARRAY(velox::BIGINT())},
  });
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  // The dictionary picks base rows 2, 1, null, 0 and 0, so the input rows
  // slide [1, 2, 3] forward one value at a time. The writer must read each
  // window at its base row.
  const auto data = vectorMaker.rowVector(
      {"events"},
      {createEncodedDictionaryVectorNullable<int64_t>(
          {2, 1, std::nullopt, 0, 0}, {{3, 4, 5}, {2, 3, 4}, {1, 2, 3}})});
  const auto expected = vectorMaker.rowVector(
      {"events"},
      {vectorMaker.arrayVectorNullable<int64_t>({
          std::vector<std::optional<int64_t>>{1, 2, 3},
          std::vector<std::optional<int64_t>>{2, 3, 4},
          std::nullopt,
          std::vector<std::optional<int64_t>>{3, 4, 5},
          std::vector<std::optional<int64_t>>{3, 4, 5},
      })});

  nimble::WriterOptions writerOptions;
  writerOptions.slidingWindowArrayColumns.insert("events");
  std::string file;
  nimble::Writer writer(
      rowType,
      std::make_unique<velox::InMemoryWriteFile>(&file),
      *rootPool_,
      std::move(writerOptions));
  writer.write(data);
  writer.close();

  const auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  auto reader = createBatchReader(readFile, *leafPool_);
  velox::VectorPtr result;
  ASSERT_TRUE(reader->next(data->size(), result));
  ASSERT_EQ(result->size(), expected->size());
  for (velox::vector_size_t row = 0; row < expected->size(); ++row) {
    ASSERT_TRUE(vectorEquals(expected, result, row))
        << "Mismatch at row " << row;
  }

  // The rows share the five distinct values.
  const auto* array =
      result->as<velox::RowVector>()->childAt(0)->as<velox::ArrayVector>();
  ASSERT_NE(array, nullptr);
  EXPECT_EQ(array->elements()->size(), 5);
}

TEST_P(BatchReaderTest, slidingWindowArrayDictionaryElements) {
  const auto rowType = velox::ROW({
      {"events", velox::ARRAY(velox::BIGINT())},
  });
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  // The elements are a dictionary over [1, 2, 3, 4, null] that reads
  // [1, 2, 3, 2, 3, 4, 3, 4, null], so the writer decodes them. The rows
  // [1, 2, 3], [2, 3, 4] and [3, 4, null] slide forward one value at a time.
  const std::vector<velox::vector_size_t> dictionaryIndices{
      0, 1, 2, 1, 2, 3, 2, 3, 4};
  const auto numElements =
      static_cast<velox::vector_size_t>(dictionaryIndices.size());
  auto indices = velox::allocateIndices(numElements, leafPool_.get());
  std::copy(
      dictionaryIndices.begin(),
      dictionaryIndices.end(),
      indices->asMutable<velox::vector_size_t>());
  const auto elements = velox::BaseVector::wrapInDictionary(
      /*nulls=*/nullptr,
      indices,
      numElements,
      vectorMaker.flatVectorNullable<int64_t>({1, 2, 3, 4, std::nullopt}));
  const std::vector<velox::vector_size_t> offsets{0, 3, 6};
  const auto data = vectorMaker.rowVector(
      {"events"}, {vectorMaker.arrayVector(offsets, elements)});
  const auto expected = vectorMaker.rowVector(
      {"events"},
      {vectorMaker.arrayVectorNullable<int64_t>({
          std::vector<std::optional<int64_t>>{1, 2, 3},
          std::vector<std::optional<int64_t>>{2, 3, 4},
          std::vector<std::optional<int64_t>>{3, 4, std::nullopt},
      })});

  nimble::WriterOptions writerOptions;
  writerOptions.slidingWindowArrayColumns.insert("events");
  std::string file;
  nimble::Writer writer(
      rowType,
      std::make_unique<velox::InMemoryWriteFile>(&file),
      *rootPool_,
      std::move(writerOptions));
  writer.write(data);
  writer.close();

  const auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  auto reader = createBatchReader(readFile, *leafPool_);
  velox::VectorPtr result;
  ASSERT_TRUE(reader->next(data->size(), result));
  ASSERT_EQ(result->size(), expected->size());
  for (velox::vector_size_t row = 0; row < expected->size(); ++row) {
    ASSERT_TRUE(vectorEquals(expected, result, row))
        << "Mismatch at row " << row;
  }

  // The rows store [1, 2, 3, 4, null] once.
  const auto* array =
      result->as<velox::RowVector>()->childAt(0)->as<velox::ArrayVector>();
  ASSERT_NE(array, nullptr);
  EXPECT_EQ(array->elements()->size(), 5);
}

TEST_P(BatchReaderTest, slidingWindowArrayUnsupported) {
  {
    const auto rowType = velox::ROW({
        {"names", velox::ARRAY(velox::VARCHAR())},
    });
    nimble::WriterOptions writerOptions;
    writerOptions.slidingWindowArrayColumns.insert("names");
    std::string file;
    NIMBLE_ASSERT_THROW(
        nimble::Writer(
            rowType,
            std::make_unique<velox::InMemoryWriteFile>(&file),
            *rootPool_,
            std::move(writerOptions)),
        "Sliding window arrays of this element type are not supported");
  }
  {
    const auto rowType = velox::ROW({
        {"events", velox::ARRAY(velox::BIGINT())},
    });
    nimble::WriterOptions writerOptions;
    writerOptions.slidingWindowArrayColumns.insert("events");
    writerOptions.dictionaryArrayColumns.insert("events");
    std::string file;
    NIMBLE_ASSERT_USER_THROW(
        nimble::Writer(
            rowType,
            std::make_unique<velox::InMemoryWriteFile>(&file),
            *rootPool_,
            std::move(writerOptions)),
        "Column must not be in both dictionaryArrayColumns and "
        "slidingWindowArrayColumns");
  }
}

// convert map to struct
template <typename T = int32_t>
bool compareFlatMap(
    const velox::VectorPtr& expected,
    const velox::VectorPtr& actual,
    velox::vector_size_t index) {
  auto mapVector = expected->as<velox::MapVector>();
  auto offsets = mapVector->rawOffsets();
  auto sizes = mapVector->rawSizes();
  auto keysVector = mapVector->mapKeys()->asFlatVector<T>();
  auto valuesVector = mapVector->mapValues();

  auto structVector = actual->as<velox::RowVector>();
  folly::F14FastMap<std::string, velox::vector_size_t> columnOffsets(
      structVector->childrenSize());
  for (auto i = 0; i < structVector->childrenSize(); ++i) {
    columnOffsets[structVector->type()->asRow().nameOf(i)] = i;
  }

  std::unordered_set<std::string> keys;
  if (!mapVector->isNullAt(index)) {
    for (auto i = offsets[index]; i < offsets[index] + sizes[index]; ++i) {
      auto key = keysVector->valueAtFast(i);
      keys.insert(folly::to<std::string>(key));
      if (!valuesVector->equalValueAt(
              structVector->childAt(columnOffsets[folly::to<std::string>(key)])
                  .get(),
              i,
              index)) {
        return false;
      }
    }
  }
  // missing keys should be null
  for (const auto& columnOffset : columnOffsets) {
    if (!keys.contains(folly::to<std::string>(columnOffset.first)) &&
        !structVector->childAt(columnOffset.second)->isNullAt(index)) {
      return false;
    }
  }

  return true;
}

template <typename T = int32_t>
bool compareMapToFlatMap(
    const velox::VectorPtr& expected,
    const velox::VectorPtr& actual,
    velox::vector_size_t index) {
  auto flat = velox::BaseVector::create(
      expected->type(), expected->size(), expected->pool());
  flat->copy(expected.get(), 0, 0, expected->size());
  auto expectedRow = flat->as<velox::RowVector>();
  auto actualRow = actual->as<velox::RowVector>();
  EXPECT_EQ(expectedRow->childrenSize(), actualRow->childrenSize());
  for (auto i = 0; i < expectedRow->childrenSize(); ++i) {
    auto columnType = actualRow->type()->childAt(i);
    if (columnType->kind() != velox::TypeKind::ROW) {
      return false;
    }
    if (!compareFlatMap<T>(
            expectedRow->childAt(i), actualRow->childAt(i), index)) {
      return false;
    }
  }
  return true;
}

TEST_P(BatchReaderTest, flatMapDictionaryWrappedFlatMapVector) {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  constexpr int numRows = 4;
  constexpr int numKeys = 3;
  auto keysVector = vectorMaker.flatVector<int32_t>({1, 2, 3});
  std::vector<velox::VectorPtr> mapValues;
  mapValues.push_back(vectorMaker.flatVector<int64_t>({10, 11, 12, 13}));
  mapValues.push_back(vectorMaker.flatVector<int64_t>({20, 21, 22, 23}));
  mapValues.push_back(vectorMaker.flatVector<int64_t>({30, 31, 32, 33}));

  std::vector<velox::BufferPtr> inMaps;
  for (int i = 0; i < numKeys; ++i) {
    auto inMap = velox::AlignedBuffer::allocate<bool>(numRows, leafPool_.get());
    auto rawInMap = inMap->asMutable<uint64_t>();
    for (int row = 0; row < numRows; ++row) {
      velox::bits::setBit(rawInMap, row, true);
    }
    inMaps.push_back(std::move(inMap));
  }

  auto flatMapVector = std::make_shared<velox::FlatMapVector>(
      leafPool_.get(),
      velox::MAP(velox::INTEGER(), velox::BIGINT()),
      velox::BufferPtr(nullptr),
      numRows,
      keysVector,
      std::move(mapValues),
      std::move(inMaps));

  auto indices = velox::AlignedBuffer::allocate<velox::vector_size_t>(
      numRows, leafPool_.get());
  auto rawIndices = indices->asMutable<velox::vector_size_t>();
  rawIndices[0] = 2;
  rawIndices[1] = 0;
  rawIndices[2] = 3;
  rawIndices[3] = 1;
  auto dictionaryWrapped = velox::BaseVector::wrapInDictionary(
      velox::BufferPtr(nullptr), indices, numRows, flatMapVector);

  auto rowVector = vectorMaker.rowVector({"flat_map"}, {dictionaryWrapped});

  auto expected = vectorMaker.rowVector(
      {"flat_map"},
      {vectorMaker.mapVector<int32_t, int64_t>(
          {{{1, 12}, {2, 22}, {3, 32}},
           {{1, 10}, {2, 20}, {3, 30}},
           {{1, 13}, {2, 23}, {3, 33}},
           {{1, 11}, {2, 21}, {3, 31}}})});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  writer.write(rowVector);
  writer.close();

  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());
  velox::VectorPtr output;
  uint64_t rowCount = numRows;
  ASSERT_TRUE(reader.next(rowCount, output));
  ASSERT_EQ(output->size(), numRows);
  for (auto i = 0; i < numRows; ++i) {
    EXPECT_TRUE(vectorEquals(expected, output, i)) << "Mismatch at row " << i;
  }
}

TEST_P(BatchReaderTest, flatMapMigrationTypes) {
  auto type = velox::ROW({
      {"map_bigint_boolean", velox::MAP(velox::BIGINT(), velox::BOOLEAN())},
      {"map_varchar_double", velox::MAP(velox::VARCHAR(), velox::DOUBLE())},
  });

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  auto expected = vectorMaker.rowVector(
      {"map_bigint_boolean", "map_varchar_double"},
      {
          vectorMaker.mapVector<int64_t, bool>(
              {{{100, true}, {200, false}, {300, true}},
               {{100, false}, {200, true}, {300, false}},
               {{100, true}, {200, true}, {300, false}},
               {{100, false}, {200, false}, {300, true}}}),
          vectorMaker.mapVector<std::string, double>(
              {{{"f0", 1.5}, {"f1", 2.5}, {"f2", 3.5}},
               {{"f0", 4.5}, {"f1", 5.5}, {"f2", 6.5}},
               {{"f0", 7.5}, {"f1", 8.5}, {"f2", 9.5}},
               {{"f0", 10.5}, {"f1", 11.5}, {"f2", 12.5}}}),
      });
  auto numRows = expected->size();

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["map_bigint_boolean"];
  writerOptions.flatMapColumns["map_varchar_double"];
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  writer.write(expected);
  writer.close();

  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());
  velox::VectorPtr output;
  uint64_t rowCount = numRows;
  ASSERT_TRUE(reader.next(rowCount, output));
  ASSERT_EQ(output->size(), numRows);
  for (auto i = 0; i < numRows; ++i) {
    EXPECT_TRUE(vectorEquals(expected, output, i)) << "Mismatch at row " << i;
  }
}

TEST_P(BatchReaderTest, flatMapNullValues) {
  testFlatMapNullValues<int8_t>();
  testFlatMapNullValues<int16_t>();
  testFlatMapNullValues<int32_t>();
  testFlatMapNullValues<int64_t>();
  testFlatMapNullValues<float>();
  testFlatMapNullValues<double>();
  testFlatMapNullValues<velox::StringView>();
}

// Verify that the writer skips encoding all-true in-map streams and the reader
// correctly handles missing in-map streams as "all rows are in-map".
TEST_P(BatchReaderTest, flatMapSkipAllTrueInMapStream) {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  // Create map data where every row has the same set of keys (1, 2, 3).
  // This means the in-map stream for each key is all-true and should be
  // skipped by the writer.
  auto vector = vectorMaker.rowVector(
      {"flat_map"},
      {vectorMaker.mapVector<int32_t, int64_t>(
          {{{1, 10}, {2, 20}, {3, 30}},
           {{1, 11}, {2, 21}, {3, 31}},
           {{1, 12}, {2, 22}, {3, 32}},
           {{1, 13}, {2, 23}, {3, 33}}})});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  writer.write(vector);
  writer.close();

  // Verify in-map streams on disk. All 3 in-map streams should be absent
  // when skipConstantFlatMapInMapStreams is enabled (all are constant
  // all-true).
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    const auto& flatMap = reader.schema()->asRow().childAt(0)->asFlatMap();
    auto offsets = existingStreamOffsets(*leafPool_, &readFile, 0);
    for (size_t i = 0; i < flatMap.childrenCount(); ++i) {
      const auto inMapOffset = flatMap.inMapDescriptorAt(i).offset();
      if (skipConstantFlatMapInMapStreams()) {
        EXPECT_FALSE(offsets.count(inMapOffset))
            << "in-map stream for key " << flatMap.nameAt(i)
            << " should be absent on disk (all-true, skipped)";
      } else {
        EXPECT_TRUE(offsets.count(inMapOffset))
            << "in-map stream for key " << flatMap.nameAt(i)
            << " should be present on disk (optimization disabled)";
      }
    }
  }

  // Read back as map and verify roundtrip.
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    velox::VectorPtr output;
    uint64_t rowCount = 4;
    ASSERT_TRUE(reader.next(rowCount, output));
    ASSERT_EQ(output->size(), 4);
    for (auto i = 0; i < 4; ++i) {
      EXPECT_TRUE(vectorEquals(vector, output, i)) << "Mismatch at row " << i;
    }
  }

  // Read back as struct (flatmap feature selection) and verify.
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReadParams readParams = createReadParams();
    readParams.readFlatMapFieldAsStruct.insert("flat_map");
    readParams.flatMapFeatureSelector["flat_map"].features = {"1", "2", "3"};
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), readParams);
    velox::VectorPtr output;
    uint64_t rowCount = 4;
    ASSERT_TRUE(reader.next(rowCount, output));
    auto* rowVector = output->as<velox::RowVector>();
    ASSERT_NE(rowVector, nullptr);
    auto* structChild = rowVector->childAt(0)->as<velox::RowVector>();
    ASSERT_NE(structChild, nullptr);
    // All 3 keys should be present as struct children.
    ASSERT_EQ(structChild->childrenSize(), 3);
    for (auto i = 0; i < 4; ++i) {
      // No nulls — every row has all keys.
      for (size_t k = 0; k < 3; ++k) {
        EXPECT_FALSE(structChild->childAt(k)->isNullAt(i))
            << "Key " << k << " should not be null at row " << i;
      }
    }
  }
}

void BatchReaderTest::verifyFlatMapAllTrueInMapWithAllNullValues() {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  auto keys = vectorMaker.flatVector<int32_t>({1, 1, 1, 1});
  auto values = vectorMaker.flatVectorNullable<int64_t>(
      {std::nullopt, std::nullopt, std::nullopt, std::nullopt});
  auto vector = vectorMaker.rowVector(
      {"flat_map"}, {vectorMaker.mapVector({0, 1, 2, 3}, keys, values)});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  writer.write(vector);
  writer.close();

  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    const auto& flatMap = reader.schema()->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(flatMap.childrenCount(), 1);
    // Every value is null, so no value stream reaches disk. That leaves the
    // in-map stream as the only record that the key is present at all, so the
    // constant in-map skip must not drop it -- otherwise the key is
    // byte-indistinguishable from one absent from the stripe.
    EXPECT_TRUE(existingStreamOffsets(*leafPool_, &readFile, 0)
                    .count(flatMap.inMapDescriptorAt(0).offset()));
  }

  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    velox::VectorPtr output;
    uint64_t rowCount = 4;
    ASSERT_TRUE(reader.next(rowCount, output));
    ASSERT_EQ(output->size(), 4);
    for (auto i = 0; i < 4; ++i) {
      EXPECT_TRUE(vectorEquals(vector, output, i)) << "Mismatch at row " << i;
    }
  }
}

TEST_P(BatchReaderTest, flatMapAllTrueInMapWithAllNullValues) {
  verifyFlatMapAllTrueInMapWithAllNullValues();
}

TEST_P(BatchReaderChunkedTest, flatMapAllTrueInMapWithAllNullValues) {
  verifyFlatMapAllTrueInMapWithAllNullValues();
}

// Same invariant as flatMapAllTrueInMapWithAllNullValues, with string values.
// Covers NullableContentStringStreamData, whose data() is only valid once
// materialized. Deciding at stripe close, from what each stream actually
// encoded, is what keeps this path off that trap.
TEST_P(BatchReaderTest, flatMapAllTrueInMapWithAllNullStringValues) {
  auto type = velox::ROW(
      {{"flat_map", velox::MAP(velox::INTEGER(), velox::VARCHAR())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  auto keys = vectorMaker.flatVector<int32_t>({1, 1, 1, 1});
  auto values = vectorMaker.flatVectorNullable<velox::StringView>(
      {std::nullopt, std::nullopt, std::nullopt, std::nullopt});
  auto vector = vectorMaker.rowVector(
      {"flat_map"}, {vectorMaker.mapVector({0, 1, 2, 3}, keys, values)});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  writer.write(vector);
  writer.close();

  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());
  velox::VectorPtr output;
  ASSERT_TRUE(reader.next(4, output));
  ASSERT_EQ(output->size(), 4);
  for (auto i = 0; i < 4; ++i) {
    EXPECT_TRUE(vectorEquals(vector, output, i)) << "Mismatch at row " << i;
  }
}

// Two stripes: the key is in every row of the first (all-true in-map, dropped
// because the value stream proves presence) and in only one row of the second
// (mixed in-map, which must reach disk). The all-true mark lives on the schema
// descriptor, which outlives a stripe, so it has to be reassigned per stripe
// rather than only set. Left stale, the sweep would drop the second stripe's
// real in-map stream and the absent key would read back as present.
TEST_P(BatchReaderTest, flatMapAllTrueInMapThenMixedAcrossStripes) {
  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  std::vector<velox::VectorPtr> vectors{
      vectorMaker.rowVector(
          {"flat_map"},
          {vectorMaker.mapVector<int32_t, int64_t>({{{1, 10}}, {{1, 11}}})}),
      vectorMaker.rowVector(
          {"flat_map"},
          {vectorMaker.mapVector<int32_t, int64_t>({{{1, 12}}, {}})}),
  };

  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  auto file = nimble::test::createNimbleFile(
      *rootPool_, vectors, std::move(writerOptions), /*flushAfterWrite=*/true);

  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());

  velox::VectorPtr result;
  for (const auto& expected : vectors) {
    ASSERT_TRUE(reader.next(expected->size(), result));
    ASSERT_EQ(expected->size(), result->size());
    for (auto i = 0; i < expected->size(); ++i) {
      EXPECT_TRUE(expected->equalValueAt(result.get(), i, i))
          << "Mismatch at row " << i;
    }
  }
}

namespace {

// Writer options that emit one chunk per write call, so multi-batch tests
// exercise real chunk boundaries instead of deferring everything to the final
// chunk at stripe close.
nimble::WriterOptions chunkPerWriteOptions(nimble::WriterOptions options) {
  options.minStreamChunkRawSize = 0;
  options.flatMapColumns["flat_map"];
  options.flushPolicyFactory = []() {
    return std::make_unique<nimble::LambdaFlushPolicy>(
        /*flushLambda=*/[](auto&) { return false; },
        /*chunkLambda=*/[](auto&) { return true; });
  };
  return options;
}

// Writer options that chunk every write call and enable chunking, for tests
// that need the chunked write path specifically rather than the fixture's
// parameterization. Because minStreamChunkRawSize is 0, every mid-stripe pass
// emits, so streams here end up split across several chunks.
nimble::WriterOptions chunkedFlatMapOptions(nimble::WriterOptions options) {
  options.enableChunking = true;
  return chunkPerWriteOptions(std::move(options));
}

// Chunking enabled with the default chunk sizing. A one-byte-per-row in-map
// stream stays well under minStreamChunkRawSize, so it defers past every
// mid-stripe pass and reaches disk as a single chunk -- the shape a real flat
// map workload produces.
nimble::WriterOptions chunkedSingleChunkFlatMapOptions(
    nimble::WriterOptions options) {
  options.enableChunking = true;
  options.flatMapColumns["flat_map"];
  return options;
}

} // namespace

// Chunked writes suppress constant in-map streams too. The stream is cleared
// before encoding, in the single-threaded prologue of the closing pass, so it
// simply encodes to nothing.
TEST_P(BatchReaderTest, flatMapSkipAllTrueInMapStreamChunked) {
  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  auto batch = [&](int64_t base) {
    return vectorMaker.rowVector(
        {"flat_map"},
        {vectorMaker.mapVector<int32_t, int64_t>(
            {{{1, base}}, {{1, base + 1}}})});
  };
  std::vector<velox::VectorPtr> vectors{batch(10), batch(20), batch(30)};

  auto file = nimble::test::createNimbleFile(
      *rootPool_,
      vectors,
      chunkedSingleChunkFlatMapOptions(createFlatMapWriterOptions()),
      /*flushAfterWrite=*/false);

  {
    velox::InMemoryReadFile readFile(file);
    auto selector =
        std::make_shared<velox::dwio::common::ColumnSelector>(velox::ROW(
            {{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}}));
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    const auto& flatMap = reader.schema()->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(flatMap.childrenCount(), 1);
    const auto offsets = existingStreamOffsets(*leafPool_, &readFile, 0);
    const auto inMapOffset = flatMap.inMapDescriptorAt(0).offset();
    if (skipConstantFlatMapInMapStreams()) {
      EXPECT_FALSE(offsets.count(inMapOffset))
          << "all-true in-map stream should be dropped on the chunked path";
    } else {
      EXPECT_TRUE(offsets.count(inMapOffset));
    }
  }

  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());
  velox::VectorPtr result;
  for (const auto& expected : vectors) {
    ASSERT_TRUE(reader.next(expected->size(), result));
    ASSERT_EQ(expected->size(), result->size());
    for (auto i = 0; i < expected->size(); ++i) {
      EXPECT_TRUE(expected->equalValueAt(result.get(), i, i))
          << "Mismatch at row " << i;
    }
  }
}

// An in-map stream already split across chunks mid-stripe opts out of the
// optimization and reaches disk even when it is all-true. Clearing it would
// discard only the rows still pending, leaving the chunks already encoded to
// decode as a stream shorter than the stripe.
//
// This costs the space saving, never correctness, and real writes rarely get
// here: an in-map stream is one byte per row, so it has to pass
// minStreamChunkRawSize (512KiB, ~524k rows for a single key) while the flush
// policy is also reporting memory pressure. The chunk-per-write options below
// force it by setting minStreamChunkRawSize to 0.
TEST_P(BatchReaderTest, flatMapMultiChunkInMapOptsOutOfSkip) {
  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  auto batch = [&](int64_t base) {
    return vectorMaker.rowVector(
        {"flat_map"},
        {vectorMaker.mapVector<int32_t, int64_t>(
            {{{1, base}}, {{1, base + 1}}})});
  };
  std::vector<velox::VectorPtr> vectors{batch(10), batch(20), batch(30)};

  auto file = nimble::test::createNimbleFile(
      *rootPool_,
      vectors,
      chunkedFlatMapOptions(createFlatMapWriterOptions()),
      /*flushAfterWrite=*/false);

  {
    velox::InMemoryReadFile readFile(file);
    auto selector =
        std::make_shared<velox::dwio::common::ColumnSelector>(velox::ROW(
            {{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}}));
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    const auto& flatMap = reader.schema()->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(flatMap.childrenCount(), 1);
    EXPECT_TRUE(existingStreamOffsets(*leafPool_, &readFile, 0)
                    .count(flatMap.inMapDescriptorAt(0).offset()))
        << "a multi-chunk in-map stream must not be dropped";
  }

  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());
  velox::VectorPtr result;
  for (const auto& expected : vectors) {
    ASSERT_TRUE(reader.next(expected->size(), result));
    ASSERT_EQ(expected->size(), result->size());
    for (auto i = 0; i < expected->size(); ++i) {
      EXPECT_TRUE(expected->equalValueAt(result.get(), i, i))
          << "Mismatch at row " << i;
    }
  }
}

// The all-null invariant holds on the chunked path: with no value stream to
// prove the key was present, the all-true in-map stream is the only record of
// it and must survive even though it is constant.
TEST_P(BatchReaderTest, flatMapAllNullValuesKeepsInMapChunked) {
  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  auto allNullBatch = [&]() {
    return vectorMaker.rowVector(
        {"flat_map"},
        {vectorMaker.mapVector(
            {0, 1},
            vectorMaker.flatVector<int32_t>({1, 1}),
            vectorMaker.flatVectorNullable<int64_t>(
                {std::nullopt, std::nullopt}))});
  };
  std::vector<velox::VectorPtr> vectors{
      allNullBatch(), allNullBatch(), allNullBatch()};

  auto file = nimble::test::createNimbleFile(
      *rootPool_,
      vectors,
      chunkedFlatMapOptions(createFlatMapWriterOptions()),
      /*flushAfterWrite=*/false);

  {
    velox::InMemoryReadFile readFile(file);
    auto selector =
        std::make_shared<velox::dwio::common::ColumnSelector>(velox::ROW(
            {{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}}));
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    const auto& flatMap = reader.schema()->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(flatMap.childrenCount(), 1);
    EXPECT_TRUE(existingStreamOffsets(*leafPool_, &readFile, 0)
                    .count(flatMap.inMapDescriptorAt(0).offset()))
        << "in-map stream is the key's only record and must be kept";
  }

  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());
  velox::VectorPtr result;
  for (const auto& expected : vectors) {
    ASSERT_TRUE(reader.next(expected->size(), result));
    ASSERT_EQ(expected->size(), result->size());
    for (auto i = 0; i < expected->size(); ++i) {
      EXPECT_TRUE(expected->equalValueAt(result.get(), i, i))
          << "Mismatch at row " << i;
    }
  }
}

// A key present in some rows and absent in others produces a mixed in-map
// stream, which is not Constant and so is never dropped -- including when the
// all-true chunks come first and the mixed one only later.
TEST_P(BatchReaderTest, flatMapMixedInMapAcrossChunksKeepsStream) {
  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  std::vector<velox::VectorPtr> vectors{
      vectorMaker.rowVector(
          {"flat_map"},
          {vectorMaker.mapVector<int32_t, int64_t>({{{1, 10}}, {{1, 11}}})}),
      vectorMaker.rowVector(
          {"flat_map"},
          {vectorMaker.mapVector<int32_t, int64_t>({{{1, 12}}, {}})}),
  };

  auto file = nimble::test::createNimbleFile(
      *rootPool_,
      vectors,
      chunkedFlatMapOptions(createFlatMapWriterOptions()),
      /*flushAfterWrite=*/false);

  {
    velox::InMemoryReadFile readFile(file);
    auto selector =
        std::make_shared<velox::dwio::common::ColumnSelector>(velox::ROW(
            {{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}}));
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    const auto& flatMap = reader.schema()->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(flatMap.childrenCount(), 1);
    EXPECT_TRUE(existingStreamOffsets(*leafPool_, &readFile, 0)
                    .count(flatMap.inMapDescriptorAt(0).offset()))
        << "a mixed in-map stream must reach disk";
  }

  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());
  velox::VectorPtr result;
  for (const auto& expected : vectors) {
    ASSERT_TRUE(reader.next(expected->size(), result));
    ASSERT_EQ(expected->size(), result->size());
    for (auto i = 0; i < expected->size(); ++i) {
      EXPECT_TRUE(expected->equalValueAt(result.get(), i, i))
          << "Mismatch at row " << i;
    }
  }
}

// A key whose values are null in an early batch and non-null in a later one
// must survive the chunk boundary between them. The writer defers a chunk
// while the stream is still empty of payload, and a deferred attempt consumes
// nothing -- it stays "first chunk" and its rows fold into the next emitted
// chunk. Were they dropped instead, the value stream would be short and every
// later row would decode shifted.
void BatchReaderTest::verifyFlatMapNullValuesThenNonNullAcrossChunks() {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  std::vector<velox::VectorPtr> vectors{
      vectorMaker.rowVector(
          {"flat_map"},
          {vectorMaker.mapVector(
              {0, 1},
              vectorMaker.flatVector<int32_t>({1, 1}),
              vectorMaker.flatVectorNullable<int64_t>(
                  {std::nullopt, std::nullopt}))}),
      vectorMaker.rowVector(
          {"flat_map"},
          {vectorMaker.mapVector(
              {0, 1},
              vectorMaker.flatVector<int32_t>({1, 1}),
              vectorMaker.flatVectorNullable<int64_t>({10, 20}))}),
  };

  auto file = nimble::test::createNimbleFile(
      *rootPool_,
      vectors,
      chunkPerWriteOptions(createFlatMapWriterOptions()),
      /*flushAfterWrite=*/false);
  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());

  velox::VectorPtr result;
  for (const auto& expected : vectors) {
    ASSERT_TRUE(reader.next(expected->size(), result));
    ASSERT_EQ(expected->size(), result->size());
    for (auto i = 0; i < expected->size(); ++i) {
      EXPECT_TRUE(expected->equalValueAt(result.get(), i, i))
          << "Mismatch at row " << i;
    }
  }
}

TEST_P(BatchReaderTest, flatMapNullValuesThenNonNullAcrossChunks) {
  verifyFlatMapNullValuesThenNonNullAcrossChunks();
}

TEST_P(BatchReaderChunkedTest, flatMapNullValuesThenNonNullAcrossChunks) {
  verifyFlatMapNullValuesThenNonNullAcrossChunks();
}

// All values null for the key across several chunks, so no value stream is
// written at all. The in-map stream is then the key's only record and must
// survive, the same invariant as the single-batch case but with the stream
// spanning chunk boundaries.
void BatchReaderTest::verifyFlatMapAllNullValuesAcrossChunks() {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  auto allNullBatch = [&]() {
    return vectorMaker.rowVector(
        {"flat_map"},
        {vectorMaker.mapVector(
            {0, 1},
            vectorMaker.flatVector<int32_t>({1, 1}),
            vectorMaker.flatVectorNullable<int64_t>(
                {std::nullopt, std::nullopt}))});
  };
  std::vector<velox::VectorPtr> vectors{
      allNullBatch(), allNullBatch(), allNullBatch()};

  auto file = nimble::test::createNimbleFile(
      *rootPool_,
      vectors,
      chunkPerWriteOptions(createFlatMapWriterOptions()),
      /*flushAfterWrite=*/false);
  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());

  velox::VectorPtr result;
  for (const auto& expected : vectors) {
    ASSERT_TRUE(reader.next(expected->size(), result));
    ASSERT_EQ(expected->size(), result->size());
    for (auto i = 0; i < expected->size(); ++i) {
      EXPECT_TRUE(expected->equalValueAt(result.get(), i, i))
          << "Mismatch at row " << i;
    }
  }
}

TEST_P(BatchReaderTest, flatMapAllNullValuesAcrossChunks) {
  verifyFlatMapAllNullValuesAcrossChunks();
}

TEST_P(BatchReaderChunkedTest, flatMapAllNullValuesAcrossChunks) {
  verifyFlatMapAllNullValuesAcrossChunks();
}

void BatchReaderTest::verifyHybridFlatMapNullAndEmptyMaps() {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto makeStripe = [&](const std::vector<std::string>& maps) {
    return vectorMaker.rowVector(
        {"hybrid_map"},
        {vectorMaker.mapVectorFromJson<int32_t, int64_t>(maps)});
  };
  constexpr int32_t kNumRows{20};
  std::vector<std::string> manyMaps;
  manyMaps.reserve(kNumRows);
  for (int32_t row = 0; row < kNumRows; ++row) {
    manyMaps.push_back(row % 3 == 0 ? "null" : fmt::format("{{1: {}}}", row));
  }
  manyMaps[1] = "{1: null}";
  manyMaps[2] = "{1: 2, 7: 72}";
  // Key 7 is in Default, which also gains 9 and 11 in later stripes. Stripes 1
  // and 2 have no keys, so only their nulls streams are written. Stripe 3 has
  // only Default keys, so the explicit group has no streams there. Stripe 5
  // holds only null values in the explicit group, so the group has no value
  // stream there.
  const std::vector<velox::VectorPtr> stripes{
      makeStripe({"{1: 10, 7: 70}", "null", "{}", "{2: null}"}),
      makeStripe({"null", "null"}),
      makeStripe({"{}", "{}"}),
      makeStripe({"{7: 71}", "{9: 90}"}),
      makeStripe({"{11: 110}", "{1: 11}"}),
      makeStripe({"{1: null}", "{2: null, 7: 72}"}),
      makeStripe(manyMaps),
  };

  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.hybridFlatMapColumns.emplace(
      "hybrid_map",
      nimble::test::makeHybridFlatMap(
          nimble::ScalarKind::Int32,
          {{"1", "2"}},
          nimble::HybridFlatMap::KeyPresenceMode::kBitmap));
  // With chunking on, the last stripe's nulls stream and explicit group
  // value stream exceed this size and split into several chunks.
  writerOptions.maxStreamChunkRawSize = 16;
  const auto file = nimble::test::createNimbleFile(
      *rootPool_, stripes, std::move(writerOptions));

  auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  auto tablet = nimble::TabletReader::create(
      readFile, leafPool_.get(), makeTestTabletOptions(leafPool_.get()));
  ASSERT_EQ(tablet->stripeCount(), stripes.size());

  auto reader = createBatchReader(readFile, *leafPool_);
  const auto& hybridMap =
      reader->schema()->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(hybridMap.groupCount(), 2);
  EXPECT_THAT(hybridMap.groupAt(0).groupKeys, testing::ElementsAre("1", "2"));
  EXPECT_THAT(
      hybridMap.defaultGroup().groupKeys, testing::ElementsAre("7", "9", "11"));

  velox::VectorPtr result;
  for (const auto& expected : stripes) {
    ASSERT_TRUE(reader->next(expected->size(), result));
    ASSERT_EQ(result->size(), expected->size());
    for (velox::vector_size_t row = 0; row < expected->size(); ++row) {
      EXPECT_TRUE(vectorEquals(expected, result, row))
          << "Mismatch at row " << row;
    }
  }
  EXPECT_FALSE(reader->next(1, result));

  if (enableChunking()) {
    const auto stripeId = tablet->stripeIdentifier(tablet->stripeCount() - 1);
    const auto countChunks = [&](const nimble::StreamDescriptor& descriptor) {
      const std::vector<uint32_t> streamIds{descriptor.offset()};
      auto streamLoaders = tablet->load(stripeId, streamIds);
      nimble::InMemoryChunkedStream chunkedStream{
          *leafPool_, std::move(streamLoaders[0])};
      uint32_t numChunks{0};
      while (chunkedStream.hasNext()) {
        chunkedStream.nextChunk();
        ++numChunks;
      }
      return numChunks;
    };
    EXPECT_GT(countChunks(hybridMap.nullsDescriptor()), 1);
    EXPECT_GT(
        countChunks(
            hybridMap.groupAt(0).valueType->asScalar().scalarDescriptor()),
        1);
  }
}

TEST_P(BatchReaderTest, hybridFlatMapNullAndEmptyMaps) {
  verifyHybridFlatMapNullAndEmptyMaps();
}

TEST_P(BatchReaderChunkedTest, hybridFlatMapNullAndEmptyMaps) {
  verifyHybridFlatMapNullAndEmptyMaps();
}

// A ROW value whose fields are all null is not null. Neither the value nor its
// fields, the nested ROW `c` included, write a stream, so the group has no
// value stream in the first stripe. The value reads back as written.
TEST_P(BatchReaderTest, hybridFlatMapRowValuesWithNullFields) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  // Returns the map {1: {a: a, b: b, c: {d: d}}}.
  const auto makeStripe = [&](const velox::VectorPtr& a,
                              const velox::VectorPtr& b,
                              const velox::VectorPtr& d) {
    return vectorMaker.rowVector(
        {"hybrid_map"},
        {vectorMaker.mapVector(
            {0},
            vectorMaker.flatVector<int32_t>({1}),
            vectorMaker.rowVector(
                {"a", "b", "c"}, {a, b, vectorMaker.rowVector({"d"}, {d})}))});
  };
  const std::vector<velox::VectorPtr> stripes{
      makeStripe(
          vectorMaker.flatVectorNullable<int64_t>({std::nullopt}),
          vectorMaker.flatVectorNullable<velox::StringView>({std::nullopt}),
          vectorMaker.flatVectorNullable<int64_t>({std::nullopt})),
      makeStripe(
          vectorMaker.flatVector<int64_t>({5}),
          vectorMaker.flatVector<velox::StringView>({"x"}),
          vectorMaker.flatVector<int64_t>({7})),
  };

  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.hybridFlatMapColumns.emplace(
      "hybrid_map",
      nimble::test::makeHybridFlatMap(
          nimble::ScalarKind::Int32,
          {{"1"}},
          nimble::HybridFlatMap::KeyPresenceMode::kBitmap));
  const auto file = nimble::test::createNimbleFile(
      *rootPool_, stripes, std::move(writerOptions));

  auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  auto reader = createBatchReader(readFile, *leafPool_);
  velox::VectorPtr result;
  for (const auto& expected : stripes) {
    ASSERT_TRUE(reader->next(expected->size(), result));
    ASSERT_EQ(result->size(), expected->size());
    for (velox::vector_size_t row = 0; row < expected->size(); ++row) {
      EXPECT_TRUE(vectorEquals(expected, result, row))
          << "Mismatch at row " << row << ": expected "
          << expected->toString(row) << " got " << result->toString(row);
    }
  }
  EXPECT_FALSE(reader->next(1, result));
}

TEST_P(BatchReaderTest, hybridFlatMapRejectsNestedProjection) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  const auto input = vectorMaker.rowVector(
      {"hybrid_map"},
      {vectorMaker.mapVector(
          {0},
          vectorMaker.flatVector<int32_t>({1}),
          vectorMaker.rowVector(
              {"a", "b"},
              {vectorMaker.flatVector<int64_t>({6}),
               vectorMaker.flatVector<int64_t>({7})}))});
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.hybridFlatMapColumns.emplace(
      "hybrid_map",
      nimble::test::makeHybridFlatMap(
          nimble::ScalarKind::Int32,
          {{"1"}},
          nimble::HybridFlatMap::KeyPresenceMode::kBitmap));
  const auto file = nimble::test::createNimbleFile(
      *rootPool_, input, std::move(writerOptions));
  auto readFile = std::make_shared<velox::InMemoryReadFile>(file);

  for (const auto* column : {"hybrid_map.[VALUE].b", "hybrid_map.[KEY]"}) {
    SCOPED_TRACE(column);
    NIMBLE_ASSERT_USER_THROW(
        createBatchReader(
            readFile,
            *leafPool_,
            std::make_shared<velox::dwio::common::ColumnSelector>(
                velox::asRowType(input->type()),
                std::vector<std::string>{column})),
        "Nested projection inside a Hybrid FlatMap value is not supported: hybrid_map");
  }
}

// The file's values are ROW(a, b) and the reader requests ROW(a), so it never
// loads the streams of `b`. In the second stripe, `a` holds only nulls, so the
// group's only value stream there is `b`'s. The value is still a non-null row.
TEST_P(BatchReaderTest, hybridFlatMapReadsNarrowerRowValues) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  // Returns the map {1: value}, where value is a row of the given fields.
  const auto makeStripe = [&](const std::vector<std::string>& names,
                              const std::vector<velox::VectorPtr>& fields) {
    return vectorMaker.rowVector(
        {"hybrid_map"},
        {vectorMaker.mapVector(
            {0},
            vectorMaker.flatVector<int32_t>({1}),
            vectorMaker.rowVector(names, fields))});
  };
  const auto makeBigint = [&](int64_t value) {
    return vectorMaker.flatVector<int64_t>({value});
  };
  const auto makeNullBigint = [&]() {
    return vectorMaker.flatVectorNullable<int64_t>({std::nullopt});
  };
  const std::vector<velox::VectorPtr> stripes{
      makeStripe({"a", "b"}, {makeBigint(5), makeBigint(6)}),
      makeStripe({"a", "b"}, {makeNullBigint(), makeBigint(7)}),
  };
  const std::vector<velox::VectorPtr> expectedStripes{
      makeStripe({"a"}, {makeBigint(5)}),
      makeStripe({"a"}, {makeNullBigint()}),
  };

  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.hybridFlatMapColumns.emplace(
      "hybrid_map",
      nimble::test::makeHybridFlatMap(
          nimble::ScalarKind::Int32,
          {{"1"}},
          nimble::HybridFlatMap::KeyPresenceMode::kBitmap));
  const auto file = nimble::test::createNimbleFile(
      *rootPool_, stripes, std::move(writerOptions));

  auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
  auto reader = createBatchReader(
      readFile,
      *leafPool_,
      std::make_shared<velox::dwio::common::ColumnSelector>(
          velox::asRowType(expectedStripes[0]->type())));
  velox::VectorPtr result;
  for (const auto& expected : expectedStripes) {
    ASSERT_TRUE(reader->next(expected->size(), result));
    ASSERT_EQ(result->size(), expected->size());
    for (velox::vector_size_t row = 0; row < expected->size(); ++row) {
      EXPECT_TRUE(vectorEquals(expected, result, row))
          << "Mismatch at row " << row << ": expected "
          << expected->toString(row) << " got " << result->toString(row);
    }
  }
  EXPECT_FALSE(reader->next(1, result));
}

// Verify mixed in-map streams: some keys present in all rows (all-true,
// skipped), some keys present in only some rows (not all-true, written).
TEST_P(BatchReaderTest, flatMapSkipAllTrueInMapStreamMixed) {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  // Key 1 is in all rows (in-map stream all-true, should be skipped).
  // Key 2 is in rows 0,1 only (in-map stream has false, should be written).
  // Key 3 is in rows 2,3 only (in-map stream has false, should be written).
  auto vector = vectorMaker.rowVector(
      {"flat_map"},
      {vectorMaker.mapVector<int32_t, int64_t>(
          {{{1, 10}, {2, 20}},
           {{1, 11}, {2, 21}},
           {{1, 12}, {3, 32}},
           {{1, 13}, {3, 33}}})});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  writer.write(vector);
  writer.close();

  // Verify in-map streams on disk. Key 1 is all-true (should be absent when
  // enabled). Keys 2 and 3 are mixed (should always be present).
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    const auto& flatMap = reader.schema()->asRow().childAt(0)->asFlatMap();
    auto offsets = existingStreamOffsets(*leafPool_, &readFile, 0);
    // Key 1: all-true.
    const auto inMap0 = flatMap.inMapDescriptorAt(0).offset();
    if (skipConstantFlatMapInMapStreams()) {
      EXPECT_FALSE(offsets.count(inMap0))
          << "in-map for key 1 should be absent (all-true, skipped)";
    } else {
      EXPECT_TRUE(offsets.count(inMap0))
          << "in-map for key 1 should be present (optimization disabled)";
    }
    // Keys 2 and 3: mixed, always present.
    EXPECT_TRUE(offsets.count(flatMap.inMapDescriptorAt(1).offset()))
        << "in-map for key 2 should be present (mixed)";
    EXPECT_TRUE(offsets.count(flatMap.inMapDescriptorAt(2).offset()))
        << "in-map for key 3 should be present (mixed)";
  }

  // Read back as map and verify.
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    velox::VectorPtr output;
    uint64_t rowCount = 4;
    ASSERT_TRUE(reader.next(rowCount, output));
    ASSERT_EQ(output->size(), 4);
    for (auto i = 0; i < 4; ++i) {
      EXPECT_TRUE(vectorEquals(vector, output, i)) << "Mismatch at row " << i;
    }
  }

  // Read back as struct selecting all keys.
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReadParams readParams = createReadParams();
    readParams.readFlatMapFieldAsStruct.insert("flat_map");
    readParams.flatMapFeatureSelector["flat_map"].features = {"1", "2", "3"};
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), readParams);
    velox::VectorPtr output;
    uint64_t rowCount = 4;
    ASSERT_TRUE(reader.next(rowCount, output));
    auto* rowVector = output->as<velox::RowVector>();
    auto* structChild = rowVector->childAt(0)->as<velox::RowVector>();
    ASSERT_EQ(structChild->childrenSize(), 3);
    // Key 1 (index 0): present in all rows.
    for (auto i = 0; i < 4; ++i) {
      EXPECT_FALSE(structChild->childAt(0)->isNullAt(i));
    }
    // Key 2 (index 1): present in rows 0,1 only.
    EXPECT_FALSE(structChild->childAt(1)->isNullAt(0));
    EXPECT_FALSE(structChild->childAt(1)->isNullAt(1));
    EXPECT_TRUE(structChild->childAt(1)->isNullAt(2));
    EXPECT_TRUE(structChild->childAt(1)->isNullAt(3));
    // Key 3 (index 2): present in rows 2,3 only.
    EXPECT_TRUE(structChild->childAt(2)->isNullAt(0));
    EXPECT_TRUE(structChild->childAt(2)->isNullAt(1));
    EXPECT_FALSE(structChild->childAt(2)->isNullAt(2));
    EXPECT_FALSE(structChild->childAt(2)->isNullAt(3));
  }
}

// Verify that the writer skips encoding all-false in-map streams (key absent
// from all rows in a stripe) and the reader correctly handles this by skipping
// the key. Uses multi-stripe write where key 3 appears only in stripe 2.
TEST_P(BatchReaderTest, flatMapSkipAllFalseInMapStream) {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  // Stripe 1: keys 1,2 only. Key 3 will be all-false in this stripe.
  auto batch1 = vectorMaker.rowVector(
      {"flat_map"},
      {vectorMaker.mapVector<int32_t, int64_t>(
          {{{1, 10}, {2, 20}}, {{1, 11}, {2, 21}}})});

  // Stripe 2: keys 1,3 only. Key 2 will be all-false in this stripe.
  auto batch2 = vectorMaker.rowVector(
      {"flat_map"},
      {vectorMaker.mapVector<int32_t, int64_t>(
          {{{1, 12}, {3, 32}}, {{1, 13}, {3, 33}}})});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  // Force a flush after each batch to create separate stripes.
  writerOptions.flushPolicyFactory = [&]() {
    return std::make_unique<nimble::LambdaFlushPolicy>(
        [](auto&) { return true; });
  };
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  writer.write(batch1);
  writer.write(batch2);
  writer.close();

  // Verify in-map streams on disk per stripe.
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    const auto& flatMap = reader.schema()->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(flatMap.childrenCount(), 3);
    const auto inMap0 = flatMap.inMapDescriptorAt(0).offset(); // key 1
    const auto inMap1 = flatMap.inMapDescriptorAt(1).offset(); // key 2
    const auto inMap2 = flatMap.inMapDescriptorAt(2).offset(); // key 3

    // Stripe 0: keys 1,2 present (all-true), key 3 absent (all-false).
    auto offsets0 = existingStreamOffsets(*leafPool_, &readFile, 0);
    if (skipConstantFlatMapInMapStreams()) {
      EXPECT_FALSE(offsets0.count(inMap0))
          << "key 1 in-map should be absent (all-true)";
      EXPECT_FALSE(offsets0.count(inMap1))
          << "key 2 in-map should be absent (all-true)";
      EXPECT_FALSE(offsets0.count(inMap2))
          << "key 3 in-map should be absent (all-false)";
    } else {
      EXPECT_TRUE(offsets0.count(inMap0)) << "key 1 in-map should be present";
      EXPECT_TRUE(offsets0.count(inMap1)) << "key 2 in-map should be present";
      // key 3 not yet discovered in stripe 0 — may not exist in schema at all
    }

    // Stripe 1: keys 1,3 present (all-true), key 2 absent (all-false).
    auto offsets1 = existingStreamOffsets(*leafPool_, &readFile, 1);
    if (skipConstantFlatMapInMapStreams()) {
      EXPECT_FALSE(offsets1.count(inMap0))
          << "key 1 in-map should be absent (all-true)";
      EXPECT_FALSE(offsets1.count(inMap1))
          << "key 2 in-map should be absent (all-false)";
      EXPECT_FALSE(offsets1.count(inMap2))
          << "key 3 in-map should be absent (all-true)";
    } else {
      EXPECT_TRUE(offsets1.count(inMap0)) << "key 1 in-map should be present";
      // key 2 all-false — even without optimization, all-false in-map is
      // already skipped by the writer.
      EXPECT_TRUE(offsets1.count(inMap2)) << "key 3 in-map should be present";
    }
  }

  // Read back as map and verify both stripes.
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    velox::VectorPtr output;
    uint64_t rowCount = 2;
    // Stripe 1: {1:10, 2:20}, {1:11, 2:21}
    ASSERT_TRUE(reader.next(rowCount, output));
    ASSERT_EQ(output->size(), 2);
    for (auto i = 0; i < 2; ++i) {
      EXPECT_TRUE(vectorEquals(batch1, output, i)) << "Mismatch at row " << i;
    }
    // Stripe 2: {1:12, 3:32}, {1:13, 3:33}
    ASSERT_TRUE(reader.next(rowCount, output));
    ASSERT_EQ(output->size(), 2);
    for (auto i = 0; i < 2; ++i) {
      EXPECT_TRUE(vectorEquals(batch2, output, i)) << "Mismatch at row " << i;
    }
  }

  // Read back as struct selecting all keys and verify null pattern.
  {
    folly::CPUThreadPoolExecutor executor{4};
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReadParams readParams = createReadParams();
    readParams.readFlatMapFieldAsStruct.insert("flat_map");
    readParams.flatMapFeatureSelector["flat_map"].features = {"1", "2", "3"};
    readParams.decodeExecutor = &executor;
    readParams.maxDecodeParallelism = 4;
    readParams.minStreamsPerDecodeTask = 1;
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), readParams);
    velox::VectorPtr output;
    uint64_t rowCount = 2;

    // Stripe 1: key 1 and 2 present, key 3 absent (all-false, skipped).
    ASSERT_TRUE(reader.next(rowCount, output));
    auto* rowVector = output->as<velox::RowVector>();
    auto* structChild = rowVector->childAt(0)->as<velox::RowVector>();
    ASSERT_EQ(structChild->childrenSize(), 3);
    for (auto i = 0; i < 2; ++i) {
      EXPECT_FALSE(structChild->childAt(0)->isNullAt(i)) << "key 1, row " << i;
      EXPECT_FALSE(structChild->childAt(1)->isNullAt(i)) << "key 2, row " << i;
      EXPECT_TRUE(structChild->childAt(2)->isNullAt(i)) << "key 3, row " << i;
    }

    // Stripe 2: key 1 and 3 present, key 2 absent (all-false, skipped).
    ASSERT_TRUE(reader.next(rowCount, output));
    rowVector = output->as<velox::RowVector>();
    structChild = rowVector->childAt(0)->as<velox::RowVector>();
    ASSERT_EQ(structChild->childrenSize(), 3);
    for (auto i = 0; i < 2; ++i) {
      EXPECT_FALSE(structChild->childAt(0)->isNullAt(i)) << "key 1, row " << i;
      EXPECT_TRUE(structChild->childAt(1)->isNullAt(i)) << "key 2, row " << i;
      EXPECT_FALSE(structChild->childAt(2)->isNullAt(i)) << "key 3, row " << i;
    }
  }
}

// Verify roundtrip with null map rows alongside all-true in-map streams.
TEST_P(BatchReaderTest, flatMapSkipAllTrueInMapStreamWithNulls) {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  // Rows: {1:10, 2:20}, null, {1:12, 2:22}, {1:13, 2:23}
  // For non-null rows, both keys are always present (all-true in-map).
  auto keys = vectorMaker.flatVector<int32_t>({1, 2, 1, 2, 1, 2});
  auto values = vectorMaker.flatVector<int64_t>({10, 20, 12, 22, 13, 23});
  auto offsets = velox::allocateOffsets(4, leafPool_.get());
  auto sizes = velox::allocateSizes(4, leafPool_.get());
  auto rawOffsets = offsets->asMutable<velox::vector_size_t>();
  auto rawSizes = sizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 0;
  rawSizes[0] = 2;
  rawOffsets[1] = 0;
  rawSizes[1] = 0;
  rawOffsets[2] = 2;
  rawSizes[2] = 2;
  rawOffsets[3] = 4;
  rawSizes[3] = 2;
  auto nulls = velox::allocateNulls(4, leafPool_.get());
  auto rawNulls = nulls->asMutable<uint64_t>();
  velox::bits::setNull(rawNulls, 1);
  auto mapVector = std::make_shared<velox::MapVector>(
      leafPool_.get(),
      velox::MAP(velox::INTEGER(), velox::BIGINT()),
      nulls,
      4,
      offsets,
      sizes,
      keys,
      values);
  auto vector = vectorMaker.rowVector({"flat_map"}, {mapVector});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  writer.write(vector);
  writer.close();

  // Read back as map and verify.
  {
    velox::InMemoryReadFile readFile(file);
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());
    velox::VectorPtr output;
    uint64_t rowCount = 4;
    ASSERT_TRUE(reader.next(rowCount, output));
    ASSERT_EQ(output->size(), 4);
    for (auto i = 0; i < 4; ++i) {
      EXPECT_TRUE(vectorEquals(vector, output, i)) << "Mismatch at row " << i;
    }
  }
}

TEST_P(BatchReaderTest, slidingWindowMapNestedInFlatMap) {
  auto type = velox::ROW({
      {"nested_map",
       velox::MAP(
           velox::INTEGER(), velox::MAP(velox::INTEGER(), velox::REAL()))},
  });

  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  uint32_t seed = folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;

  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  auto innerMap = vectorMaker.mapVector(

      /*offsets=*/{0, 2, 4, 6, 7},
      /*keys=*/vectorMaker.flatVector<int32_t>({1, 2, 2, 1, 1, 2, 4, 4}),
      /*values=*/
      vectorMaker.flatVector<float>({0.1, 0.2, 0.2, 0.1, 0.1, 0.3, 0.4, 0.4}),
      /*nulls=*/{});

  auto outerMap = vectorMaker.mapVector(
      /*offsets=*/{0, 1, 2, 3, 4},
      /*keys=*/vectorMaker.flatVector<int32_t>({1, 1, 1, 1, 1}),
      /*values=*/{innerMap},
      /*null=s*/ {});

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["nested_map"];
  nimble::BatchReadParams params;
  params.readFlatMapFieldAsStruct.insert("nested_map");
  params.flatMapFeatureSelector.insert({"nested_map", {{"1"}}});
  writerOptions.deduplicatedMapColumns.insert("nested_map");

  int deduplicatedMapCount = 3;
  auto iterations = 10;
  auto batches = 20;
  std::mt19937 rng{seed};
  bool checkMemoryLeak = true;
  /* Check the inner map is a deduplicated map */
  auto compare = [&](const velox::VectorPtr& vector) {
    auto structVector =
        vector->as<velox::RowVector>()->childAt(0)->as<velox::RowVector>();
    ASSERT_EQ(
        structVector->childAt(0)->wrappedVector()->size(),
        deduplicatedMapCount);
  };
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify(
        rng,
        *leafPool_.get(),
        rowType,
        [&](auto& /*type*/) {
          return vectorMaker.rowVector({"nested_map"}, {outerMap});
        },
        compareMapToFlatMap<int32_t>,
        batches,
        writerOptions,
        params,
        nullptr,
        compare,
        false,
        checkMemoryLeak);
  }
}

TEST_P(BatchReaderTest, flatmapPassthroughBasicTest) {
  // normal flatmap
  auto features = std::vector<std::string>{"123", "234", "345", "456"};
  auto valueArrays = std::vector<
      std::vector<std::optional<std::vector<std::optional<int64_t>>>>>{
      {std::vector<std::optional<int64_t>>{1, 2},
       std::vector<std::optional<int64_t>>{1, 2, 3},
       std::vector<std::optional<int64_t>>{4, 5, 6, 7}},
      {std::vector<std::optional<int64_t>>{2, 3},
       std::vector<std::optional<int64_t>>{2, 3, 4},
       std::vector<std::optional<int64_t>>{6, 9, 12, 15}},
      {std::vector<std::optional<int64_t>>{9, 10},
       std::vector<std::optional<int64_t>>{10, 20, 30},
       std::vector<std::optional<int64_t>>{2, 6, 18, 48}},
      {std::vector<std::optional<int64_t>>{9},
       std::vector<std::optional<int64_t>>{10},
       std::vector<std::optional<int64_t>>{2}}};

  verifyFlatMapPassthrough(features, valueArrays);

  // single column
  features = std::vector<std::string>{"210"};
  valueArrays = std::vector<
      std::vector<std::optional<std::vector<std::optional<int64_t>>>>>{
      {std::vector<std::optional<int64_t>>{1, 2, 3},
       std::vector<std::optional<int64_t>>{9, 10, 11},
       std::vector<std::optional<int64_t>>{20, 30, 40},
       std::vector<std::optional<int64_t>>{43, 43, 43}}};
  verifyFlatMapPassthrough(features, valueArrays);

  // single row depth
  features = std::vector<std::string>{"123", "234", "456"};
  valueArrays = std::vector<
      std::vector<std::optional<std::vector<std::optional<int64_t>>>>>{
      {std::vector<std::optional<int64_t>>{1, 2}},
      {std::vector<std::optional<int64_t>>{3, 4}},
      {std::vector<std::optional<int64_t>>{4, 5}}};
  verifyFlatMapPassthrough(features, valueArrays);

  // empty rows
  features = std::vector<std::string>{"123", "234", "456"};
  valueArrays = std::vector<
      std::vector<std::optional<std::vector<std::optional<int64_t>>>>>{
      {std::nullopt}, {std::nullopt}, {std::nullopt}};
  verifyFlatMapPassthrough(features, valueArrays);
}

TEST_P(BatchReaderTest, flatMapPassthroughFuzzer) {
  auto type = velox::ROW(
      {{"id_list_features",
        velox::MAP(velox::INTEGER(), velox::ARRAY(velox::BIGINT()))}});
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

  // Type for fuzzer is a ROW instead of MAP to create a vector of flatmap
  // while indicating to the writer to expect a MAP type.
  auto fuzzType = velox::ROW(
      {{"id_list_features",
        velox::ROW(
            {{"0", velox::ARRAY(velox::BIGINT())},
             {"1", velox::ARRAY(velox::BIGINT())},
             {"2", velox::ARRAY(velox::BIGINT())},
             {"3", velox::ARRAY(velox::BIGINT())},
             {"4", velox::ARRAY(velox::BIGINT())}})}});
  auto fuzzRow = std::dynamic_pointer_cast<const velox::RowType>(fuzzType);

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["id_list_features"];

  nimble::BatchReadParams params;
  params.readFlatMapFieldAsStruct.insert("id_list_features");
  for (auto i = 0; i < 5; ++i) {
    params.flatMapFeatureSelector["id_list_features"].features.push_back(
        folly::to<std::string>(i));
  }
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  VeloxMapGeneratorConfig generatorConfig{
      .seed = seed,
  };
  VeloxMapGenerator generator(leafPool_.get(), generatorConfig);

  auto compareFlatMapToFlatMap = [](const velox::VectorPtr& expected,
                                    const velox::VectorPtr& actual,
                                    velox::vector_size_t index) {
    auto expectedRow = expected->as<velox::RowVector>();
    auto actualRow = actual->as<velox::RowVector>();
    EXPECT_EQ(expectedRow->childrenSize(), actualRow->childrenSize());
    for (auto i = 0; i < expectedRow->childrenSize(); ++i) {
      auto expectedColumnType = expectedRow->type()->childAt(i);
      auto actualColumnType = actualRow->type()->childAt(i);
      EXPECT_EQ(expectedColumnType->kind(), actualColumnType->kind());
      if (actualColumnType->kind() != velox::TypeKind::ROW) {
        continue;
      } else {
        auto expectedFlatMap = expectedRow->childAt(i);
        auto actualFlatMap = actualRow->childAt(i);
        EXPECT_EQ(expectedFlatMap->size(), actualFlatMap->size());
        bool match =
            expectedFlatMap->equalValueAt(actualFlatMap.get(), index, index);
        if (!match) {
          return false;
        }
      }
    }
    return true;
  };

  size_t batchSize = 5;
  velox::VectorFuzzer fuzzer(
      {
          .vectorSize = batchSize,
          .nullRatio = 0.2,
          .stringLength = 20,
          .stringVariableLength = true,
          .containerLength = 6,
          .containerVariableLength = true,
      },
      leafPool_.get(),
      seed);

  auto iterations = 10;
  auto batches = 10;
  for (int i = 0; i < iterations; ++i) {
    writeAndVerify(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return fuzzer.fuzzInputFlatRow(fuzzRow); },
        compareFlatMapToFlatMap,
        batches,
        writerOptions,
        params);
  }
}

TEST_P(BatchReaderTest, mapToFlatMapAndPassthrough) {
  auto mapType = velox::ROW(
      {{"id_list_features",
        velox::MAP(velox::INTEGER(), velox::ARRAY(velox::BIGINT()))}});
  auto type = std::dynamic_pointer_cast<const velox::RowType>(mapType);

  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  VeloxMapGeneratorConfig generatorConfig{
      .featureTypes = mapType,
      .keyType = velox::TypeKind::INTEGER,
      .maxNumKVPerRow = 10,
      .variantNumKV = true,
      .seed = seed};
  VeloxMapGenerator generator(leafPool_.get(), generatorConfig);
  auto& rng = generator.rng();

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["id_list_features"];
  auto numFeatures = 5;
  auto numRows = 6;
  auto vectorGenerator = [&](const velox::RowTypePtr&, int) {
    return generator.generateBatch(numRows);
  };

  auto batchCount = 10;

  // First write, with a map input, converted to flatmap by nimble writer
  std::string file;
  auto expected =
      writeFile(rng, type, vectorGenerator, batchCount, file, writerOptions);

  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  // new pool with to limit already used memory and with tracking enabled
  auto leakDetectPool =
      facebook::velox::memory::deprecatedDefaultMemoryManager().addRootPool(
          "memory_leak_detect");
  auto readerPool = leakDetectPool->addLeafChild("reader_pool");

  nimble::BatchReadParams readParams = createReadParams();
  readParams.readFlatMapFieldAsStruct.insert("id_list_features");
  for (auto i = 0; i < numFeatures; ++i) {
    readParams.flatMapFeatureSelector["id_list_features"].features.push_back(
        folly::to<std::string>(i));
  }

  nimble::BatchReader reader(
      &readFile, *readerPool.get(), selector, readParams);

  auto rootTypeFromSchema = convertToVeloxType(*reader.schema());
  EXPECT_EQ(*type, *rootTypeFromSchema)
      << "Expected: " << type->toString()
      << ", actual: " << rootTypeFromSchema->toString();

  std::vector<velox::VectorPtr> fullReadResult;
  for (auto i = 0; i < expected.size(); ++i) {
    velox::VectorPtr result;
    auto& current = expected.at(i);
    ASSERT_TRUE(reader.next(current->size(), result));

    // ensure result is all flatmaps
    auto rowVector = result->as<velox::RowVector>();
    for (int childIdx = 0; childIdx < rowVector->childrenSize(); ++childIdx) {
      ASSERT_TRUE(
          result->as<velox::RowVector>()->childAt(childIdx)->type()->kind() ==
          velox::TypeKind::ROW);
    }
    fullReadResult.push_back(std::move(result));
  }
  velox::VectorPtr lastResult;
  ASSERT_FALSE(reader.next(1, lastResult));

  auto readResultGenerator = [&](const velox::RowTypePtr&, int index) {
    return fullReadResult.at(index);
  };
  std::string newFile;

  // Do second write, this time with a flatmap input
  auto nextExpected = writeFile(
      rng, type, readResultGenerator, batchCount, newFile, writerOptions);

  // sanity check, they should be the exact same vectors.
  EXPECT_EQ(nextExpected.size(), fullReadResult.size());

  velox::InMemoryReadFile flatMapReadFile(newFile);
  nimble::BatchReader flatReader(
      &flatMapReadFile, *readerPool.get(), selector, readParams);

  auto flatRootTypeFromSchema = convertToVeloxType(*flatReader.schema());
  EXPECT_EQ(*type, *flatRootTypeFromSchema)
      << "Expected: " << type->toString()
      << ", actual: " << flatRootTypeFromSchema->toString();

  // fullReadResult and nextExpected are interchangeable at this point
  for (auto i = 0; i < fullReadResult.size(); ++i) {
    velox::VectorPtr flatResult;
    auto& current = fullReadResult.at(i);
    ASSERT_TRUE(flatReader.next(current->size(), flatResult));
    ASSERT_EQ(current->size(), flatResult->size());
    for (int j = 0; j < current->size(); ++j) {
      ASSERT_TRUE(current->equalValueAt(flatResult.get(), j, j));
    }
  }
  velox::VectorPtr lastFlatResult;
  ASSERT_FALSE(flatReader.next(1, lastFlatResult));
}

TEST_P(BatchReaderTest, flatMapToStruct) {
  auto floatFeatures = velox::MAP(velox::INTEGER(), velox::REAL());
  auto idListFeatures =
      velox::MAP(velox::INTEGER(), velox::ARRAY(velox::BIGINT()));
  auto idScoreListFeatures =
      velox::MAP(velox::INTEGER(), velox::MAP(velox::BIGINT(), velox::REAL()));
  auto rowColumn = velox::MAP(
      velox::INTEGER(),
      velox::ROW({{"a", velox::INTEGER()}, {"b", velox::REAL()}}));

  auto type = velox::ROW({
      {"float_features", floatFeatures},
      {"id_list_features", idListFeatures},
      {"id_score_list_features", idScoreListFeatures},
      {"row_column", rowColumn},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

  VeloxMapGeneratorConfig generatorConfig{
      .featureTypes = rowType,
      .keyType = velox::TypeKind::INTEGER,
      .maxNumKVPerRow = 10};
  VeloxMapGenerator generator(leafPool_.get(), generatorConfig);

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["float_features"];
  writerOptions.flatMapColumns["id_list_features"];
  writerOptions.flatMapColumns["id_score_list_features"];
  writerOptions.flatMapColumns["row_column"];

  nimble::BatchReadParams params;
  params.readFlatMapFieldAsStruct.insert("float_features");
  params.readFlatMapFieldAsStruct.insert("id_list_features");
  params.readFlatMapFieldAsStruct.insert("id_score_list_features");
  params.readFlatMapFieldAsStruct.insert("row_column");
  for (auto i = 0; i < 10; ++i) {
    params.flatMapFeatureSelector["float_features"].features.push_back(
        folly::to<std::string>(i));
    params.flatMapFeatureSelector["id_list_features"].features.push_back(
        folly::to<std::string>(i));
    params.flatMapFeatureSelector["id_score_list_features"].features.push_back(
        folly::to<std::string>(i));
    params.flatMapFeatureSelector["row_column"].features.push_back(
        folly::to<std::string>(i));
  }

  auto iterations = 20;
  auto batches = 10;
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return generator.generateBatch(10); },
        compareMapToFlatMap<int32_t>,
        batches,
        writerOptions,
        params);
  }
}

TEST_P(BatchReaderTest, flatMapToStructForComplexType) {
  auto rowColumn = velox::MAP(
      velox::INTEGER(),
      velox::ROW(
          {{"a", velox::INTEGER()},
           {"b", velox::MAP(velox::INTEGER(), velox::ARRAY(velox::REAL()))}}));

  auto type = velox::ROW({
      {"row_column", rowColumn},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

  VeloxMapGeneratorConfig generatorConfig{
      .featureTypes = rowType,
      .keyType = velox::TypeKind::INTEGER,
      .maxNumKVPerRow = 10};
  VeloxMapGenerator generator(leafPool_.get(), generatorConfig);

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["row_column"];

  nimble::BatchReadParams params;
  params.readFlatMapFieldAsStruct.insert("row_column");
  for (auto i = 0; i < 10; ++i) {
    params.flatMapFeatureSelector["row_column"].features.push_back(
        folly::to<std::string>(i));
  }

  auto iterations = 20;
  auto batches = 10;
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return generator.generateBatch(10); },
        compareMapToFlatMap<int32_t>,
        batches,
        writerOptions,
        params);
  }
}

TEST_P(BatchReaderTest, stringKeyFlatMapAsStruct) {
  auto stringKeyFeatures = velox::MAP(velox::VARCHAR(), velox::REAL());
  auto type = velox::ROW({
      {"string_key_feature", stringKeyFeatures},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["string_key_feature"];

  VeloxMapGeneratorConfig generatorConfig{
      .featureTypes = rowType,
      .keyType = velox::TypeKind::VARCHAR,
      .stringKeyPrefix = "testKeyString_",
      .maxNumKVPerRow = 10,
  };
  VeloxMapGenerator generator(leafPool_.get(), generatorConfig);

  nimble::BatchReadParams params;
  params.readFlatMapFieldAsStruct.emplace("string_key_feature");
  for (auto i = 0; i < 10; ++i) {
    params.flatMapFeatureSelector["string_key_feature"].features.push_back(
        "testKeyString_" + folly::to<std::string>(i));
  }

  auto iterations = 10;
  auto batches = 20;
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return generator.generateBatch(10); },
        compareMapToFlatMap<velox::StringView>,
        batches,
        writerOptions,
        params);
  }

  iterations = 20;
  batches = 10;
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return generator.generateBatch(10); },
        compareMapToFlatMap<velox::StringView>,
        batches,
        writerOptions,
        params);
  }
}

TEST_P(BatchReaderTest, flatMapAsMapEncoding) {
  auto floatFeatures = velox::MAP(velox::INTEGER(), velox::REAL());
  auto idListFeatures =
      velox::MAP(velox::INTEGER(), velox::ARRAY(velox::BIGINT()));
  auto idScoreListFeatures =
      velox::MAP(velox::INTEGER(), velox::MAP(velox::BIGINT(), velox::REAL()));
  auto deduplicatedIdScoreListFeatures =
      velox::MAP(velox::INTEGER(), velox::MAP(velox::BIGINT(), velox::REAL()));
  auto deduplicatedIdListFeatures =
      velox::MAP(velox::INTEGER(), velox::ARRAY(velox::BIGINT()));
  auto type = velox::ROW({
      {"float_features", floatFeatures},
      {"id_list_features", idListFeatures},
      {"id_score_list_features", idScoreListFeatures},
      {"deduplicated_id_score_list_features", deduplicatedIdScoreListFeatures},
      {"deduplicated_id_list_features", deduplicatedIdListFeatures},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
  VeloxMapGeneratorConfig generatorConfig{
      .featureTypes = rowType,
      .keyType = velox::TypeKind::INTEGER,
  };
  VeloxMapGenerator generator(leafPool_.get(), generatorConfig);

  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["float_features"];
  writerOptions.flatMapColumns["id_list_features"];
  writerOptions.flatMapColumns["id_score_list_features"];
  writerOptions.flatMapColumns["deduplicated_id_score_list_features"];
  writerOptions.flatMapColumns["deduplicated_id_list_features"];
  writerOptions.deduplicatedMapColumns.emplace(
      "deduplicated_id_score_list_features");
  writerOptions.dictionaryArrayColumns.emplace("deduplicated_id_list_features");
  // Verify the flatmap read without feature selection they are read as
  // MapEncoding
  nimble::BatchReadParams params;
  auto iterations = 10;
  auto batches = 10;
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return generator.generateBatch(10); },
        vectorEquals,
        batches,
        writerOptions,
        params);
  }

  for (auto i = 0; i < 10; ++i) {
    params.flatMapFeatureSelector["float_features"].features.push_back(
        folly::to<std::string>(i));
    params.flatMapFeatureSelector["id_list_features"].features.push_back(
        folly::to<std::string>(i));
    params.flatMapFeatureSelector["id_score_list_features"].features.push_back(
        folly::to<std::string>(i));
    params.flatMapFeatureSelector["deduplicated_id_score_list_features"]
        .features.push_back(folly::to<std::string>(i));
    params.flatMapFeatureSelector["deduplicated_id_list_features"]
        .features.push_back(folly::to<std::string>(i));
  }

  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return generator.generateBatch(10); },
        vectorEquals,
        batches,
        writerOptions,
        params);
  }

  {
    // Selecting only odd values column from flat map
    params.flatMapFeatureSelector.clear();
    for (auto i = 0; i < 10; ++i) {
      if (i % 2 == 1) {
        params.flatMapFeatureSelector["float_features"].features.push_back(
            folly::to<std::string>(i));
        params.flatMapFeatureSelector["id_list_features"].features.push_back(
            folly::to<std::string>(i));
        params.flatMapFeatureSelector["id_score_list_features"]
            .features.push_back(folly::to<std::string>(i));
        params.flatMapFeatureSelector["deduplicated_id_score_list_features"]
            .features.push_back(folly::to<std::string>(i));
        params.flatMapFeatureSelector["deduplicated_id_list_features"]
            .features.push_back(folly::to<std::string>(i));
      }
    }

    std::unordered_set<std::string> floatFeaturesLookup{
        params.flatMapFeatureSelector["float_features"].features.begin(),
        params.flatMapFeatureSelector["float_features"].features.end()};
    std::unordered_set<std::string> idListFeaturesLookup{
        params.flatMapFeatureSelector["id_list_features"].features.begin(),
        params.flatMapFeatureSelector["id_list_features"].features.end()};
    std::unordered_set<std::string> idScoreListFeaturesLookup{
        params.flatMapFeatureSelector["id_score_list_features"]
            .features.begin(),
        params.flatMapFeatureSelector["id_score_list_features"].features.end()};
    std::unordered_set<std::string> deduplicatedIdScoreListFeaturesLookp{
        params.flatMapFeatureSelector["deduplicated_id_score_list_features"]
            .features.begin(),
        params.flatMapFeatureSelector["deduplicated_id_score_list_features"]
            .features.end()};
    std::unordered_set<std::string> deduplicatedIdListFeaturesLookp{
        params.flatMapFeatureSelector["deduplicated_id_list_features"]
            .features.begin(),
        params.flatMapFeatureSelector["deduplicated_id_list_features"]
            .features.end()};
    auto isKeyPresent = [&](std::string& key) {
      return floatFeaturesLookup.find(key) != floatFeaturesLookup.end() ||
          idListFeaturesLookup.find(key) != idListFeaturesLookup.end() ||
          idScoreListFeaturesLookup.find(key) !=
          idScoreListFeaturesLookup.end() ||
          deduplicatedIdScoreListFeaturesLookp.find(key) !=
          deduplicatedIdScoreListFeaturesLookp.end() ||
          deduplicatedIdListFeaturesLookp.find(key) !=
          deduplicatedIdListFeaturesLookp.end();
    };
    for (auto i = 0; i < iterations; ++i) {
      writeAndVerify(
          generator.rng(),
          *leafPool_,
          rowType,
          [&](auto&) { return generator.generateBatch(10); },
          vectorEquals,
          batches,
          writerOptions,
          params,
          isKeyPresent);
    }
  }

  {
    // Exclude odd values column from flat map
    params.flatMapFeatureSelector.clear();
    std::unordered_set<std::string> floatFeaturesLookup;
    std::unordered_set<std::string> idListFeaturesLookup;
    std::unordered_set<std::string> idScoreListFeaturesLookup;
    std::unordered_set<std::string> deduplicatedIdScoreListFeaturesLookp;
    std::unordered_set<std::string> deduplicatedIdListFeaturesLookp;

    params.flatMapFeatureSelector["float_features"].mode =
        nimble::SelectionMode::Exclude;
    params.flatMapFeatureSelector["id_list_features"].mode =
        nimble::SelectionMode::Exclude;
    params.flatMapFeatureSelector["id_score_list_features"].mode =
        nimble::SelectionMode::Exclude;
    params.flatMapFeatureSelector["deduplicated_id_score_list_features"].mode =
        nimble::SelectionMode::Exclude;
    params.flatMapFeatureSelector["deduplicated_id_list_features"].mode =
        nimble::SelectionMode::Exclude;
    for (auto i = 0; i < 10; ++i) {
      std::string iStr = folly::to<std::string>(i);
      if (i % 2 == 1) {
        params.flatMapFeatureSelector["float_features"].features.push_back(
            iStr);
        params.flatMapFeatureSelector["id_list_features"].features.push_back(
            iStr);
        params.flatMapFeatureSelector["id_score_list_features"]
            .features.push_back(iStr);
        params.flatMapFeatureSelector["deduplicated_id_score_list_features"]
            .features.push_back(iStr);
        params.flatMapFeatureSelector["deduplicated_id_list_features"]
            .features.push_back(iStr);
      } else {
        floatFeaturesLookup.insert(iStr);
        idListFeaturesLookup.insert(iStr);
        idScoreListFeaturesLookup.insert(iStr);
        deduplicatedIdScoreListFeaturesLookp.insert(iStr);
        deduplicatedIdListFeaturesLookp.insert(iStr);
      }
    }

    auto isKeyPresent = [&](std::string& key) {
      return floatFeaturesLookup.find(key) != floatFeaturesLookup.end() ||
          idListFeaturesLookup.find(key) != idListFeaturesLookup.end() ||
          idScoreListFeaturesLookup.find(key) !=
          idScoreListFeaturesLookup.end() ||
          deduplicatedIdScoreListFeaturesLookp.find(key) !=
          deduplicatedIdScoreListFeaturesLookp.end() ||
          deduplicatedIdListFeaturesLookp.find(key) !=
          deduplicatedIdListFeaturesLookp.end();
    };
    for (auto i = 0; i < iterations; ++i) {
      writeAndVerify(
          generator.rng(),
          *leafPool_,
          rowType,
          [&](auto&) { return generator.generateBatch(10); },
          vectorEquals,
          batches,
          writerOptions,
          params,
          isKeyPresent);
    }
  }
}

TEST_P(BatchReaderTest, stringKeyFlatMapAsMapEncoding) {
  auto stringKeyFeatures = velox::MAP(velox::VARCHAR(), velox::REAL());
  auto type = velox::ROW({
      {"string_key_feature", stringKeyFeatures},
  });
  auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);

  VeloxMapGeneratorConfig generatorConfig{
      .featureTypes = rowType,
      .keyType = velox::TypeKind::VARCHAR,
      .stringKeyPrefix = "testKeyString_",
  };
  VeloxMapGenerator generator(leafPool_.get(), generatorConfig);

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["string_key_feature"];

  nimble::BatchReadParams params;
  // Selecting only keys with even index to it
  for (auto i = 0; i < 10; ++i) {
    if (i % 2 == 0) {
      params.flatMapFeatureSelector["string_key_feature"].features.push_back(
          "testKeyString_" + folly::to<std::string>(i));
    }
  }

  std::unordered_set<std::string> stringKeyFeature{
      params.flatMapFeatureSelector["string_key_feature"].features.begin(),
      params.flatMapFeatureSelector["string_key_feature"].features.end()};

  auto isKeyPresent = [&](std::string& key) {
    return stringKeyFeature.find(key) != stringKeyFeature.end();
  };

  auto iterations = 10;

  // Keeping the batchCount 1 produces the case where flatmap readers nulls
  // column is empty, as decodedmap produce the mayHavenulls as false
  auto batches = 1;
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify<velox::StringView>(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return generator.generateBatch(10); },
        nullptr, /* for key present use a fix function */
        batches,
        writerOptions,
        params,
        isKeyPresent);
  }

  iterations = 20;
  batches = 10;
  for (auto i = 0; i < iterations; ++i) {
    writeAndVerify<velox::StringView>(
        generator.rng(),
        *leafPool_,
        rowType,
        [&](auto&) { return generator.generateBatch(10); },
        nullptr, /* for key present use a fix function */
        batches,
        writerOptions,
        params,
        isKeyPresent);
  }
}

class TestNimbleReaderFactory {
 public:
  TestNimbleReaderFactory(
      velox::memory::MemoryPool& leafPool,
      velox::memory::MemoryPool& rootPool,
      std::vector<velox::VectorPtr> vectors,
      const nimble::WriterOptions& writerOptions = {})
      : file_{std::make_unique<velox::InMemoryReadFile>(
            nimble::test::createNimbleFile(rootPool, vectors, writerOptions))},
        type_{velox::checkedPointerCast<const velox::RowType>(
            vectors[0]->type())},
        pool_{&leafPool} {}

  nimble::BatchReader createReader(const nimble::BatchReadParams& params = {}) {
    auto selector =
        std::make_shared<velox::dwio::common::ColumnSelector>(type_);
    return nimble::BatchReader(
        file_.get(), *this->pool_, std::move(selector), params);
  }

  std::shared_ptr<nimble::TabletReader> createTablet() {
    return nimble::TabletReader::create(
        std::shared_ptr<velox::ReadFile>(file_.get(), [](auto*) {}),
        pool_,
        makeTestTabletOptions(pool_));
  }

 private:
  const std::unique_ptr<velox::InMemoryReadFile> file_;
  const std::shared_ptr<const velox::RowType> type_;
  velox::memory::MemoryPool* const pool_;
};

// With `withMap`, appends a MAP(INTEGER, BIGINT) column "m" whose rows cycle
// through null, empty and non-empty maps, and some of whose values are null.
// Its values are drawn from the rng only when it is appended, so a seed yields
// the same vectors for callers without it.
std::vector<velox::VectorPtr> createSkipSeekVectors(
    velox::memory::MemoryPool& pool,
    const std::vector<int>& rowsPerStripe,
    bool withMap) {
  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng{seed};

  std::vector<velox::VectorPtr> vectors(rowsPerStripe.size());
  velox::test::VectorMaker vectorMaker{&pool};

  for (auto i = 0; i < rowsPerStripe.size(); ++i) {
    std::string s;
    std::vector<std::string> names{"a", "b", "dictionaryArray"};
    std::vector<velox::VectorPtr> children{
        vectorMaker.flatVector<int32_t>(
            rowsPerStripe[i],
            /* valueAt */
            [&rng](auto /* row */) { return folly::Random::rand32(rng); },
            /* isNullAt */ [](auto row) { return row % 2 == 1; }),
        vectorMaker.flatVector<velox::StringView>(
            rowsPerStripe[i],
            /* valueAt */
            [&s, &rng](auto /* row */) {
              s = "arf_" + folly::to<std::string>(folly::Random::rand32(rng));
              return velox::StringView(s.data(), s.size());
            },
            /* isNullAt */ [](auto row) { return row % 2 == 1; }),
        vectorMaker.arrayVector<int32_t>(
            rowsPerStripe[i],
            /* sizeAt */
            [](auto /* row */) { return 1; },
            /* valueAt */
            [](auto row) {
              /* duplicated values to check cache usage */
              return row / 4;
            })};
    if (withMap) {
      names.push_back("m");
      // A map holds at most three consecutive elements, so keying elements by
      // index modulo 5 keeps each map's keys distinct.
      children.push_back(vectorMaker.mapVector<int32_t, int64_t>(
          rowsPerStripe[i],
          /* sizeAt */ [](auto row) { return row % 4; },
          /* keyAt */ [](auto index) { return index % 5 + 1; },
          /* valueAt */
          [&rng](auto /* index */) { return folly::Random::rand32(rng); },
          /* isNullAt */ [](auto row) { return row % 3 == 2; },
          /* valueIsNullAt */ [](auto index) { return index % 7 == 3; }));
    }
    vectors[i] = vectorMaker.rowVector(names, children);
  }

  return vectors;
}

void readAndVerifyContent(
    nimble::BatchReader& reader,
    std::vector<velox::VectorPtr> expectedVectors,
    uint32_t rowsToRead,
    uint32_t expectedNumberOfRows,
    uint32_t expectedStripe,
    velox::vector_size_t expectedRowInStripe) {
  velox::VectorPtr result;
  EXPECT_TRUE(reader.next(rowsToRead, result));
  ASSERT_EQ(result->type()->kind(), velox::TypeKind::ROW);
  velox::RowVector* rowVec = result->as<velox::RowVector>();
  ASSERT_EQ(rowVec->childAt(0)->type()->kind(), velox::TypeKind::INTEGER);
  ASSERT_EQ(rowVec->childAt(1)->type()->kind(), velox::TypeKind::VARCHAR);
  ASSERT_EQ(rowVec->childAt(2)->type()->kind(), velox::TypeKind::ARRAY);
  const int curRows = result->size();
  ASSERT_EQ(curRows, expectedNumberOfRows);
  ASSERT_LT(expectedStripe, expectedVectors.size());
  auto& expected = expectedVectors[expectedStripe];

  for (velox::vector_size_t i = 0; i < curRows; ++i) {
    if (!expected->equalValueAt(result.get(), i + expectedRowInStripe, i)) {
      ASSERT_TRUE(
          expected->equalValueAt(result.get(), i + expectedRowInStripe, i))
          << "Content mismatch at index " << i
          << "\nReference: " << expected->toString(i + expectedRowInStripe)
          << "\nResult: " << result->toString(i);
    }
  }
}

TEST_P(BatchReaderTest, readerSeekTest) {
  // Generate an Nimble file with 3 stripes and 10 rows each
  auto vectors =
      createSkipSeekVectors(*leafPool_, {10, 10, 10}, /*withMap=*/false);
  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");

  TestNimbleReaderFactory readerFactory(
      *leafPool_, *rootPool_, vectors, writerOptions);
  auto reader = readerFactory.createReader();
  auto rowNumber = reader.getRowNumber();
  EXPECT_EQ(0, rowNumber);

  auto rowResult = reader.skipRows(0);
  EXPECT_EQ(0, rowResult);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(0, rowNumber);
  rowResult = reader.seekToRow(0);
  EXPECT_EQ(0, rowResult);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(0, rowNumber);

  // [Stripe# 0, Current Pos: 0] seek to 1 position
  rowResult = reader.seekToRow(1);
  EXPECT_EQ(rowResult, 1);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 1);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 1,
      /* expectedNumberOfRows */ 1,
      /* expectedStripe */ 0,
      /* expectedRowInStripe */ 1);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(2, rowNumber);

  // [Stripe# 0, Current Pos: 2] seek to 5 position
  rowResult = reader.seekToRow(5);
  rowNumber = reader.getRowNumber();
  // [Stripe# 0, Current Pos: 5] seeks start from rowIdx 0
  EXPECT_EQ(rowResult, 5);
  EXPECT_EQ(rowNumber, 5);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 6,
      /* expectedNumberOfRows */ 5,
      /* expectedStripe */ 0,
      /* expectedRowInStripe */ 5);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 10);

  // [Stripe# 0, Current Pos: 10] seek to 10 position
  rowResult = reader.seekToRow(10);
  rowNumber = reader.getRowNumber();
  // [Stripe# 1, Current Pos: 0]
  EXPECT_EQ(rowResult, 10);
  EXPECT_EQ(rowNumber, 10);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 10,
      /* expectedNumberOfRows */ 10,
      /* expectedStripe */ 1,
      /* expectedRowInStripe */ 0);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(20, rowNumber);

  // [Stripe# 2, Current Pos: 0]
  rowResult = reader.seekToRow(29);
  rowNumber = reader.getRowNumber();
  // [Stripe# 2, Current Pos: 9]
  EXPECT_EQ(rowResult, 29);
  EXPECT_EQ(rowNumber, 29);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 2,
      /* expectedNumberOfRows */ 1,
      /* expectedStripe */ 2,
      /* expectedRowInStripe */ 9);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(30, rowNumber);

  // seek past
  {
    rowResult = reader.seekToRow(32);
    // Seeks with rows >= totalRows in Nimble file, seeks to lastRow
    EXPECT_EQ(rowResult, 30);
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 30);

    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 30);
  }
}

TEST_P(BatchReaderTest, readerSkipTest) {
  // Generate an Nimble file with 3 stripes and 10 rows each
  auto vectors =
      createSkipSeekVectors(*leafPool_, {10, 10, 10}, /*withMap=*/false);
  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");

  TestNimbleReaderFactory readerFactory(
      *leafPool_, *rootPool_, vectors, writerOptions);
  auto reader = readerFactory.createReader();
  auto rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 0);

  // Current position in Comments below represent the position in stripe
  // [Stripe# 0, Current Pos: 0], After skip [Stripe# 0, Current Pos: 1]
  auto rowResult = reader.skipRows(1);
  EXPECT_EQ(rowResult, 1);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 1);
  // readAndVerifyContent() moves the rowPosition in reader
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 1,
      /* expectedNumberOfRows */ 1,
      /* expectedStripe */ 0,
      /* expectedRowInStripe */ 1);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 2);

  // [Stripe# 0, Current Pos: 2], After skip [Stripe# 0, Current Pos: 7]
  rowResult = reader.skipRows(5);
  EXPECT_EQ(rowResult, 5);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 7);

  // reader don't read across stripe so expectedRow is 3
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 4,
      /* expectedNumberOfRows */ 3,
      /* expectedStripe */ 0,
      /* expectedRowInStripe */ 7);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 10);

  // [Stripe# 1, Current Pos: 0], After skip [Stripe# 2, Current Pos: 0]
  rowResult = reader.skipRows(10);
  EXPECT_EQ(rowResult, 10);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 20);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 1,
      /* expectedNumberOfRows */ 1,
      /* expectedStripe */ 2,
      /* expectedRowInStripe */ 0);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 21);

  // [Stripe# 2, Current Pos: 1], After skip [Stripe# 2, Current Pos: 9]
  rowResult = reader.skipRows(8);
  EXPECT_EQ(rowResult, 8);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 29);
  // reader don't read across stripe so expectedRow is 1
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 2,
      /* expectedNumberOfRows */ 1,
      /* expectedStripe */ 2,
      /* expectedRowInStripe */ 9);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 30);

  {
    // [Stripe# 3, Current Pos: 0], Reached EOF
    rowResult = reader.skipRows(5);
    EXPECT_EQ(rowResult, 0);
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 30);

    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 30);
  }

  // Try to seek to start and test skip
  rowResult = reader.seekToRow(0);
  EXPECT_EQ(0, rowResult);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(0, rowNumber);

  // [Stripe# 0, Current Pos: 0], After skip [Stripe# 1, Current Pos: 2]
  rowResult = reader.skipRows(12);
  EXPECT_EQ(rowResult, 12);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 12);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 10,
      /* expectedNumberOfRows */ 8,
      /* expectedStripe */ 1,
      /* expectedRowInStripe */ 2);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 20);

  // Test continuous skip calls and then readandVerify
  reader.seekToRow(0);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 0);

  // [Stripe# 0, Current Pos: 0], After skip [Stripe# 1, Current Pos: 0]
  for (int i = 0; i < 10; ++i) {
    rowResult = reader.skipRows(1);
    EXPECT_EQ(rowResult, 1);
    EXPECT_EQ(reader.getRowNumber(), ++rowNumber);
  }

  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 1,
      /* expectedNumberOfRows */ 1,
      /* expectedStripe */ 1,
      /* expectedRowInStripe */ 0);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 11);

  // Continuous skip calls across stripe
  // [Stripe# 1, Current Pos: 1], After skip [Stripe# 2, Current Pos: 9]
  for (int i = 0; i < 6; ++i) {
    rowResult = reader.skipRows(3);
    rowNumber += 3;
    EXPECT_EQ(reader.getRowNumber(), rowNumber);
  }
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 2,
      /* expectedNumberOfRows */ 1,
      /* expectedStripe */ 2,
      /* expectedRowInStripe */ 9);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 30);
  {
    // Current position: EOF
    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 30);
  }

  // Read the data(This also move the reader state) follow by skips and verify
  reader.seekToRow(0);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 0);
  for (int i = 0; i < 11; ++i) {
    readAndVerifyContent(
        reader,
        vectors,
        /* rowsToRead */ 1,
        /* expectedNumberOfRows */ 1,
        /* expectedStripe */ (i / 10),
        /* expectedRowInStripe */ (i % 10));
    EXPECT_EQ(reader.getRowNumber(), ++rowNumber);
  }
  // [Stripe# 1, Current Pos: 1], After skip [Stripe# 1, Current Pos: 6]
  rowResult = reader.skipRows(5);
  EXPECT_EQ(rowResult, 5);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 16);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 5,
      /* expectedNumberOfRows */ 4,
      /* expectedStripe */ 1,
      /* expectedRowInStripe */ 6);
  rowNumber = reader.getRowNumber();
  EXPECT_EQ(rowNumber, 20);

  {
    // verify the skip to more rows then file have
    reader.seekToRow(0);
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 0);
    // [Stripe# 0, Current Pos: 0], After skip EOF
    rowResult = reader.skipRows(32);
    EXPECT_EQ(30, rowResult);
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 30);
    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));

    reader.seekToRow(0);
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 0);
    // [Stripe# 0, Current Pos: 0], After skip [Stripe# 2, Current Pos: 2]
    rowResult = reader.skipRows(22);
    EXPECT_EQ(22, rowResult);
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 22);
    readAndVerifyContent(
        reader,
        vectors,
        /* rowsToRead */ 9,
        /* expectedNumberOfRows */ 8,
        /* expectedStripe */ 2,
        /* expectedRowInStripe */ 2);
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 30);

    EXPECT_FALSE(reader.next(1, result));
    rowNumber = reader.getRowNumber();
    EXPECT_EQ(rowNumber, 30);
  }
}

TEST_P(BatchReaderTest, readerSkipSingleStripeTest) {
  // Generate an Nimble file with 1 stripe and 12 rows
  auto vectors = createSkipSeekVectors(*leafPool_, {12}, /*withMap=*/false);
  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");

  TestNimbleReaderFactory readerFactory(
      *leafPool_, *rootPool_, vectors, writerOptions);
  auto reader = readerFactory.createReader();

  // Current position in Comments below represent the position in stripe
  // [Stripe# 0, Current Pos: 0], After skip [Stripe# 0, Current Pos: 1]
  auto rowResult = reader.skipRows(1);
  EXPECT_EQ(rowResult, 1);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 12,
      /* expectedNumberOfRows */ 11,
      /* expectedStripe */ 0,
      /* expectedRowInStripe */ 1);

  // Current pos : EOF, try to read skip past it
  {
    rowResult = reader.skipRows(13);
    EXPECT_EQ(rowResult, 0);
    rowResult = reader.skipRows(1);
    EXPECT_EQ(rowResult, 0);
    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));
  }

  // Seek to position 2 and then skip 11 rows to reach EOF
  rowResult = reader.seekToRow(2);
  EXPECT_EQ(rowResult, 2);
  rowResult = reader.skipRows(11);
  EXPECT_EQ(rowResult, 10);
  {
    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));
  }

  // Seek to 0 and skip 13 rows
  rowResult = reader.seekToRow(0);
  EXPECT_EQ(rowResult, 0);
  rowResult = reader.skipRows(13);
  EXPECT_EQ(rowResult, 12);
  {
    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));
  }
}

TEST_P(BatchReaderTest, readerSeekSingleStripeTest) {
  // Generate an Nimble file with 1 stripes and 11 rows
  auto vectors = createSkipSeekVectors(*leafPool_, {11}, /*withMap=*/false);
  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");

  TestNimbleReaderFactory readerFactory(
      *leafPool_, *rootPool_, vectors, writerOptions);
  auto reader = readerFactory.createReader();

  // Current position in Comments below represent the position in stripe
  // [Stripe# 0, Current Pos: 0], After skip [Stripe# 0, Current Pos: 5]
  auto rowResult = reader.seekToRow(5);
  EXPECT_EQ(rowResult, 5);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 12,
      /* expectedNumberOfRows */ 6,
      /* expectedStripe */ 0,
      /* expectedRowInStripe */ 5);

  // Current pos : EOF, try to read skip past it
  {
    rowResult = reader.seekToRow(15);
    EXPECT_EQ(rowResult, 11);
    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));
    rowResult = reader.seekToRow(10000);
    EXPECT_EQ(rowResult, 11);
    EXPECT_FALSE(reader.next(1, result));
  }
}

TEST_P(BatchReaderTest, readerSkipUnevenStripesTest) {
  // Generate an Nimble file with 4 stripes
  auto vectors =
      createSkipSeekVectors(*leafPool_, {12, 15, 25, 18}, /*withMap=*/false);
  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");

  TestNimbleReaderFactory readerFactory(
      *leafPool_, *rootPool_, vectors, writerOptions);
  auto reader = readerFactory.createReader();

  // Current position in Comments below represent the position in stripe
  // [Stripe# 0, Current Pos: 0], After skip [Stripe# 2, Current Pos: 8]
  auto rowResult = reader.skipRows(35);
  EXPECT_EQ(rowResult, 35);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 12,
      /* expectedNumberOfRows */ 12,
      /* expectedStripe */ 2,
      /* expectedRowInStripe */ 8);

  // [Stripe# 2, Current Pos: 20], After skip EOF
  {
    rowResult = reader.skipRows(25);
    EXPECT_EQ(rowResult, 23);
    velox::VectorPtr result;
    EXPECT_FALSE(reader.next(1, result));
  }
}

TEST_P(BatchReaderTest, hybridFlatMapSkipsAndSeeksAcrossStripes) {
  auto vectors =
      createSkipSeekVectors(*leafPool_, {12, 15, 25, 18}, /*withMap=*/true);
  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");
  writerOptions.hybridFlatMapColumns.emplace(
      "m",
      nimble::test::makeHybridFlatMap(
          nimble::ScalarKind::Int32,
          {{"1", "2"}, {"4"}},
          nimble::HybridFlatMap::KeyPresenceMode::kBitmap));
  // Splits the group value streams into several chunks, so skips cross chunk
  // boundaries. Key-presence and in-map streams are never chunked.
  writerOptions.minStreamChunkRawSize = 0;
  writerOptions.maxStreamChunkRawSize = 32;

  TestNimbleReaderFactory readerFactory(
      *leafPool_, *rootPool_, vectors, writerOptions);
  auto reader = readerFactory.createReader();

  // [Stripe# 0, Current Pos: 0], After skip [Stripe# 0, Current Pos: 5]
  EXPECT_EQ(reader.skipRows(5), 5);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 4,
      /* expectedNumberOfRows */ 4,
      /* expectedStripe */ 0,
      /* expectedRowInStripe */ 5);

  // [Stripe# 0, Current Pos: 9], After skip [Stripe# 2, Current Pos: 7]
  EXPECT_EQ(reader.skipRows(25), 25);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 10,
      /* expectedNumberOfRows */ 10,
      /* expectedStripe */ 2,
      /* expectedRowInStripe */ 7);

  // [Stripe# 2, Current Pos: 17], After skip [Stripe# 2, Current Pos: 20]
  EXPECT_EQ(reader.skipRows(3), 3);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 10,
      /* expectedNumberOfRows */ 5,
      /* expectedStripe */ 2,
      /* expectedRowInStripe */ 20);

  // [Stripe# 3, Current Pos: 0], After seek [Stripe# 1, Current Pos: 8]
  EXPECT_EQ(reader.seekToRow(20), 20);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 10,
      /* expectedNumberOfRows */ 7,
      /* expectedStripe */ 1,
      /* expectedRowInStripe */ 8);

  // [Stripe# 2, Current Pos: 0], After seek [Stripe# 3, Current Pos: 8]
  EXPECT_EQ(reader.seekToRow(60), 60);
  readAndVerifyContent(
      reader,
      vectors,
      /* rowsToRead */ 20,
      /* expectedNumberOfRows */ 10,
      /* expectedStripe */ 3,
      /* expectedRowInStripe */ 8);

  velox::VectorPtr result;
  EXPECT_FALSE(reader.next(1, result));
}

// this test is created to keep an eye on the default value for T() for
// primitive type. Recently it came to our notice that T() does zero
// initialize the value for optimized builds. T() we have used a bit in the
// code to zero out the result. This is a dummy test to fail fast if it is not
// zero initialized for primitive types
TEST_P(BatchReaderTest, testPrimitiveFieldDefaultValue) {
  verifyDefaultValue<velox::vector_size_t>(2, 0, 10);
  verifyDefaultValue<int8_t>(2, 0, 30);
  verifyDefaultValue<uint8_t>(2, 0, 30);
  verifyDefaultValue<int16_t>(2, 0, 30);
  verifyDefaultValue<uint16_t>(2, 0, 30);
  verifyDefaultValue<int64_t>(2, 0, 30);
  verifyDefaultValue<uint64_t>(2, 0, 30);
  verifyDefaultValue<uint32_t>(2, 0.0, 30);
  verifyDefaultValue<float>(2.1, 0.0, 30);
  verifyDefaultValue<bool>(true, false, 30);
  verifyDefaultValue<double>(3.2, 0.0, 30);
  verifyDefaultValue<std::string>("test", "", 30);
}

struct RangeTestParams {
  uint64_t rangeStart;
  uint64_t rangeEnd;
  uint32_t firstRow;

  // Tuple arguments: rowsToRead, expectedNumberOfRows, expectedStripe,
  // expectedRowInStripe, expectedRowNumber
  std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>>
      expectedReads;

  // Tuple arguments: seekToRow, expectedSeekResult
  std::vector<std::tuple<uint32_t, uint32_t>> expectedSeeks;

  // Tuple arguments: skipRows, expectedSkipResult, expectedRowNumber
  std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> expectedSkips;
};

TEST_P(BatchReaderTest, rangeReads) {
  // Generate an Nimble file with 4 stripes
  auto vectors =
      createSkipSeekVectors(*leafPool_, {10, 15, 25, 9}, /*withMap=*/false);
  nimble::WriterOptions writerOptions;
  writerOptions.dictionaryArrayColumns.insert("dictionaryArray");

  TestNimbleReaderFactory readerFactory(
      *leafPool_, *rootPool_, vectors, writerOptions);

  auto test = [&readerFactory, &vectors](RangeTestParams params) {
    nimble::BatchReadParams readParams;
    readParams.fileRangeStartOffset = params.rangeStart;
    readParams.fileRangeEndOffset = params.rangeEnd;
    auto reader = readerFactory.createReader(readParams);
    EXPECT_EQ(reader.getRowNumber(), params.firstRow);

    for (const auto& expectedRead : params.expectedReads) {
      readAndVerifyContent(
          reader,
          vectors,
          /* rowsToRead */ std::get<0>(expectedRead),
          /* expectedNumberOfRows */ std::get<1>(expectedRead),
          /* expectedStripe */ std::get<2>(expectedRead),
          /* expectedRowInStripe */ std::get<3>(expectedRead));
      EXPECT_EQ(reader.getRowNumber(), std::get<4>(expectedRead));
    }

    {
      velox::VectorPtr result;
      EXPECT_FALSE(reader.next(1, result));
    }

    for (const auto& expectedSeek : params.expectedSeeks) {
      EXPECT_EQ(
          std::get<1>(expectedSeek),
          reader.seekToRow(std::get<0>(expectedSeek)));
      EXPECT_EQ(reader.getRowNumber(), std::get<1>(expectedSeek));
    }

    reader.seekToRow(0);
    EXPECT_EQ(reader.getRowNumber(), params.firstRow);
    for (const auto& expectedSkip : params.expectedSkips) {
      EXPECT_EQ(
          std::get<1>(expectedSkip),
          reader.skipRows(std::get<0>(expectedSkip)));
      EXPECT_EQ(reader.getRowNumber(), std::get<2>(expectedSkip));
    }

    reader.seekToRow(0);
    EXPECT_EQ(reader.getRowNumber(), params.firstRow);
    for (const auto& expectedRead : params.expectedReads) {
      readAndVerifyContent(
          reader,
          vectors,
          /* rowsToRead */ std::get<0>(expectedRead),
          /* expectedNumberOfRows */ std::get<1>(expectedRead),
          /* expectedStripe */ std::get<2>(expectedRead),
          /* expectedRowInStripe */ std::get<3>(expectedRead));
      EXPECT_EQ(reader.getRowNumber(), std::get<4>(expectedRead));
    }

    {
      velox::VectorPtr result;
      EXPECT_FALSE(reader.next(1, result));
    }
  };

  // Try to read all data in the file. Since we cover the entire file (end is
  // bigger than the file size), we expect to be able to read all lines.
  LOG(INFO) << "--> Range covers the entire file";
  LOG(INFO) << "File:     |--s0--|--s1--|--s2--|--s3--|";
  LOG(INFO) << "Range:    |---------------------------------|";
  LOG(INFO) << "Expected: |--s0--|--s1--|--s2--|--s3--|";
  test({
      .rangeStart = 0,
      .rangeEnd = 100'000'000,
      .firstRow = 0,

      // Reads stop at stripe boundaries, so we need to invoke several reads
      // to read the entire file.
      .expectedReads =
          {{30, 10, 0, 0, 10},
           {30, 15, 1, 0, 25},
           {30, 25, 2, 0, 50},
           {30, 9, 3, 0, 59}},

      // Seeks should be allowed to anywhere in this file (rows 0 to 59)
      .expectedSeeks =
          {{0, 0},
           {5, 5},
           {10, 10},
           {15, 15},
           {25, 25},
           {30, 30},
           {45, 45},
           {50, 50},
           {55, 55},
           {59, 59},
           {60, 59}},

      // Skips should cover the entire file (59 rows)
      .expectedSkips =
          {{0, 0, 0}, {10, 10, 10}, {20, 20, 30}, {30, 29, 59}, {1, 0, 59}},
  });

  // Test a range covering only the first stripe.
  // Using range starting at 0 guarantees we cover the first stripe.
  // Since first stripe is much greater than 1 byte, using range ending at 1,
  // guarantees we don't cover any other stripe other than the fisrt stripe.
  LOG(INFO) << "--> Range covers beginning of first stripe";
  LOG(INFO) << "File:     |--s0--|--s1--|--s2--|--s3--|";
  LOG(INFO) << "Range:    |---|";
  LOG(INFO) << "Expected: |--s0--|";
  test({
      .rangeStart = 0,
      .rangeEnd = 1,
      .firstRow = 0,

      // Reads should only find rows in stripe 0.
      .expectedReads = {{5, 5, 0, 0, 5}, {10, 5, 0, 5, 10}},

      // Seeks should be allowed to access rows in  first stripe only (rows 0
      // to 10)
      .expectedSeeks =
          {{0, 0}, {5, 5}, {10, 10}, {15, 10}, {30, 10}, {59, 10}, {60, 10}},

      // Skips should cover first stripe only (59 rows)
      .expectedSkips = {{0, 0, 0}, {5, 5, 5}, {10, 5, 10}, {1, 0, 10}},
  });

  auto tablet = readerFactory.createTablet();

  // Test a range starting somewhere in the first stripe (but not at zero
  // offset) to exactly the end of the first stripe. This should be resolved
  // to zero stripes.
  LOG(INFO) << "--> Range covers end of stripe 0";
  LOG(INFO) << "File:     |--s0--|--s1--|--s2--|--s3--|";
  LOG(INFO) << "Range:       |---|";
  LOG(INFO) << "Expected: <empty>>";
  test({
      .rangeStart = 1,
      .rangeEnd = tablet->stripeOffset(1),
      .firstRow = 0,

      // No read should succeed, as we have zero stripes to read from
      .expectedReads = {},

      // All seeks should be ignored
      .expectedSeeks =
          {{0, 0}, {5, 0}, {10, 0}, {15, 0}, {30, 0}, {59, 0}, {60, 0}},

      // All skips should be ignored
      .expectedSkips = {{0, 0, 0}, {5, 0, 0}, {59, 0, 0}},
  });

  // Test a range starting somewhere in stripe 0 (but not at zero) to somwhere
  // in stripe 1. This should resolve to only stripe 1.
  LOG(INFO) << "--> Range covers beginning of stripe 1";
  LOG(INFO) << "File:     |--s0--|--s1--|--s2--|--s3--|";
  LOG(INFO) << "Range:       |------|";
  LOG(INFO) << "Expected:        |--s1--|";

  test({
      .rangeStart = 1,
      .rangeEnd = tablet->stripeOffset(1) + 1,
      .firstRow = 10,

      // Reads should all resolve to stripe 1
      .expectedReads = {{5, 5, 1, 0, 15}, {20, 10, 1, 5, 25}},

      // Seeks should succeed if they are in range [10, 25). Otherwise, they
      // should return the edges of stripe 1.
      .expectedSeeks =
          {{0, 10},
           {5, 10},
           {10, 10},
           {15, 15},
           {25, 25},
           {26, 25},
           {59, 25},
           {60, 25}},

      // Skips should allow skipping only 15 rows (number of rows in stripe 1)
      .expectedSkips = {{0, 0, 10}, {5, 5, 15}, {11, 10, 25}, {1, 0, 25}},
  });

  // Test a range starting exactly on stripe 1 to somwhere
  // in stripe 2. This should resolve to only stripe 1.
  LOG(INFO) << "--> Range starts at beginning of stripe 2";
  LOG(INFO) << "File:     |--s0--|--s1--|--s2--|--s3--|";
  LOG(INFO) << "Range:           |---|";
  LOG(INFO) << "Expected:        |--s1--|";
  test({
      .rangeStart = tablet->stripeOffset(1),
      .rangeEnd = tablet->stripeOffset(1) + 1,
      .firstRow = 10,

      // Reads should all resolve to stripe 1
      .expectedReads = {{5, 5, 1, 0, 15}, {20, 10, 1, 5, 25}},

      // Seeks should succeed if they are in range [10, 25). Otherwise, they
      // should return the edges of stripe 1.
      .expectedSeeks =
          {{0, 10},
           {5, 10},
           {10, 10},
           {15, 15},
           {25, 25},
           {26, 25},
           {59, 25},
           {60, 25}},

      // Skips should allow skipping only 15 rows (number of rows in stripe 1)
      .expectedSkips = {{0, 0, 10}, {5, 5, 15}, {11, 10, 25}, {1, 0, 25}},
  });

  // Test a range spanning multiple stripes. We'll start somewhere in stripe 0
  // and end somewhere in stripe 2. This should resolve to stripes 1 and 2.
  LOG(INFO) << "--> Range spans stripes (0, 1 ,2)";
  LOG(INFO) << "File:     |--s0--|--s1--|--s2--|--s3--|";
  LOG(INFO) << "Range:        |------------|";
  LOG(INFO) << "Expected:        |--s1--|--s2--|";
  test({
      .rangeStart = tablet->stripeOffset(1) - 1,
      .rangeEnd = tablet->stripeOffset(2) + 1,
      .firstRow = 10,

      // Reads should all resolve to stripes 1 and 2 (rows [15 to 50)).
      // Reads stop at stripe boundaries, so we need to invoke several reads
      // to continue to the next stripe.
      .expectedReads =
          {{5, 5, 1, 0, 15},
           {20, 10, 1, 5, 25},
           {20, 20, 2, 0, 45},
           {20, 5, 2, 20, 50}},

      // Seeks should succeed if they are in range [10, 50). Otherwise, they
      // should return the edges of stripe 1 and 2.
      .expectedSeeks =
          {{0, 10},
           {5, 10},
           {10, 10},
           {15, 15},
           {25, 25},
           {26, 26},
           {49, 49},
           {50, 50},
           {59, 50},
           {60, 50}},

      // Skips should allow skipping only 40 rows (number of rows in stripes 1
      // and 2)
      .expectedSkips =
          {{0, 0, 10},
           {5, 5, 15},
           {11, 11, 26},
           {23, 23, 49},
           {2, 1, 50},
           {1, 0, 50}},
  });

  // Test a range spanning multiple stripes. We'll start at the beginning of
  // stripe 1 and end somewhere in stripe 3. This should resolve to stripes 1,
  // 2 and 3.
  LOG(INFO) << "--> Range spans stripes (1 ,2, 3)";
  LOG(INFO) << "File:     |--s0--|--s1--|--s2--|--s3--|";
  LOG(INFO) << "Range:           |----------------|";
  LOG(INFO) << "Expected:        |--s1--|--s2--|--s3--|";
  test({
      .rangeStart = tablet->stripeOffset(1),
      .rangeEnd = tablet->stripeOffset(3) + 1,
      .firstRow = 10,

      // Reads should all resolve to stripes 1, 2 and 3 (rows [15 to 59)).
      // Reads stop at stripe boundaries, so we need to invoke several reads
      // to continue to the next stripe.
      .expectedReads =
          {{5, 5, 1, 0, 15},
           {20, 10, 1, 5, 25},
           {20, 20, 2, 0, 45},
           {20, 5, 2, 20, 50},
           {20, 9, 3, 0, 59}},

      // Seeks should succeed if they are in range [10, 59). Otherwise, they
      // should return the edges of stripe 1 and 3.
      .expectedSeeks =
          {{0, 10},
           {5, 10},
           {10, 10},
           {15, 15},
           {25, 25},
           {26, 26},
           {49, 49},
           {50, 50},
           {59, 59},
           {60, 59}},

      // Skips should allow skipping only 49 rows (number of rows in stripes 1
      // to 3)
      .expectedSkips =
          {{0, 0, 10},
           {5, 5, 15},
           {11, 11, 26},
           {32, 32, 58},
           {2, 1, 59},
           {1, 0, 59}},
  });

  // Test last stripe.
  LOG(INFO) << "--> Range covers stripe 3";
  LOG(INFO) << "File:     |--s0--|--s1--|--s2--|--s3--|";
  LOG(INFO) << "Range:                         |----------|";
  LOG(INFO) << "Expected:                      |--s3--|";
  test({
      .rangeStart = tablet->stripeOffset(3),
      .rangeEnd = 100'000'000,
      .firstRow = 50,

      // Reads should all resolve to stripe 3 (rows 50 to 59).
      .expectedReads = {{5, 5, 3, 0, 55}, {5, 4, 3, 5, 59}},

      // Seeks should succeed if they are in range [50, 59). Otherwise, they
      // should return the edges of stripe 3.
      .expectedSeeks =
          {{0, 50},
           {10, 50},
           {15, 50},
           {26, 50},
           {49, 50},
           {50, 50},
           {59, 59},
           {60, 59}},

      // Skips should allow skipping only 9 rows (number of rows in stripe 3)
      .expectedSkips = {{0, 0, 50}, {5, 5, 55}, {5, 4, 59}, {1, 0, 59}},
  });
}

TEST_P(BatchReaderTest, testScalarFieldLifeCycle) {
  const auto testScalarFieldLifeCycle =
      [&](const std::shared_ptr<const velox::RowType> schema,
          int32_t batchSize,
          std::mt19937& rng) {
        velox::VectorPtr result;
        auto reader = getReaderForLifeCycleTest(schema, 4 * batchSize, rng);
        EXPECT_TRUE(reader->next(batchSize, result));
        // Hold the reference to values Buffers
        auto child = result->as<velox::RowVector>()->childAt(0);
        velox::Buffer* rawNulls = child->nulls().get();
        velox::BufferPtr values = child->values();
        // Reset the child so that it can be reused
        child.reset();

        // Observe the RowVector without owning it, so the reader can still
        // reuse it. The pointer expires when the RowVector is destroyed.
        std::weak_ptr<velox::BaseVector> row = result;
        EXPECT_TRUE(reader->next(batchSize, result));
        child = result->as<velox::RowVector>()->childAt(0);
        if (rawNulls && child->nulls().get()) {
          EXPECT_EQ(rawNulls, child->nulls().get());
        }
        EXPECT_NE(values.get(), child->values().get());
        EXPECT_EQ(row.lock().get(), result.get());

        // Hold the reference to NULL buffer
        velox::BufferPtr nulls = child->nulls();
        velox::Buffer* rawValues = child->values().get();
        child.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        child = result->as<velox::RowVector>()->childAt(0);
        if (nulls.get() && child->nulls().get()) {
          EXPECT_NE(nulls.get(), child->nulls().get());
        }
        EXPECT_EQ(rawValues, child->values().get());
        EXPECT_EQ(row.lock().get(), result.get());

        rawNulls = nulls.get();
        // Don't release the child ScalarVector to row vector. With
        // recursivelyReusable, holding a child reference makes the RowVector
        // non-reusable, so it gets replaced along with all buffers.
        EXPECT_TRUE(reader->next(batchSize, result));
        auto child1 = result->as<velox::RowVector>()->childAt(0);
        EXPECT_NE(child, child1);
        EXPECT_NE(row.lock().get(), result.get());
      };

  const uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                                    : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng{seed};
  const std::vector<std::shared_ptr<const velox::RowType>> types = {
      velox::ROW({{"tinyInt", velox::TINYINT()}}),
      velox::ROW({{"smallInt", velox::SMALLINT()}}),
      velox::ROW({{"int", velox::INTEGER()}}),
      velox::ROW({{"bigInt", velox::BIGINT()}}),
      velox::ROW({{"Real", velox::REAL()}}),
      velox::ROW({{"Double", velox::DOUBLE()}}),
      velox::ROW({{"VARCHAR", velox::VARCHAR()}}),
  };
  for (auto& type : types) {
    LOG(INFO) << "Field Type: " << type->nameOf(0);
    for (int i = 0; i < 10; ++i) {
      testScalarFieldLifeCycle(type, 10, rng);
    }
  }
}

TEST_P(BatchReaderTest, testArrayFieldLifeCycle) {
  const uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                                    : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng{seed};
  const auto type = velox::ROW({{"arr_val", velox::ARRAY(velox::BIGINT())}});
  auto testArrayFieldLifeCycle =
      [&](const std::shared_ptr<const velox::RowType> type,
          int32_t batchSize,
          std::mt19937& rng) {
        velox::VectorPtr result;
        auto reader = getReaderForLifeCycleTest(type, 4 * batchSize, rng);
        EXPECT_TRUE(reader->next(batchSize, result));
        // Hold the reference to internal Buffers and element doesn't change
        auto child = velox::checkedPointerCast<velox::ArrayVector>(
            result->as<velox::RowVector>()->childAt(0));
        velox::BufferPtr offsets = child->offsets();
        child.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        child = velox::checkedPointerCast<velox::ArrayVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(offsets, child->offsets());

        // Hold the reference to Elements vector. With recursivelyReusable,
        // holding the elements reference makes the ArrayVector non-reusable
        // (even though child is reset), which makes the RowVector non-reusable.
        auto elements = child->elements();
        child.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        child = velox::checkedPointerCast<velox::ArrayVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(elements, child->elements());

        // Don't release the child Array vector to row vector. With
        // recursivelyReusable, holding a child reference makes the RowVector
        // non-reusable, so it gets replaced along with all buffers.
        EXPECT_TRUE(reader->next(batchSize, result));
        auto child1 = velox::checkedPointerCast<velox::ArrayVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(child, child1);
      };
  for (int i = 0; i < 10; ++i) {
    testArrayFieldLifeCycle(type, 10, rng);
  }
}

TEST_P(BatchReaderTest, testMapFieldLifeCycle) {
  const auto testMapFieldLifeCycle =
      [&](const std::shared_ptr<const velox::RowType> type,
          int32_t batchSize,
          std::mt19937& rng) {
        velox::VectorPtr result;
        auto reader = getReaderForLifeCycleTest(type, 5 * batchSize, rng);
        EXPECT_TRUE(reader->next(batchSize, result));
        // Hold the reference to internal Buffers and element doesn't change
        auto child = velox::checkedPointerCast<velox::MapVector>(
            result->as<velox::RowVector>()->childAt(0));
        velox::BufferPtr sizes = child->sizes();
        child.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        child = velox::checkedPointerCast<velox::MapVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(sizes, child->sizes());

        // Hold the reference to keys vector, no reused
        auto mapKeys = child->mapKeys();
        child.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        child = velox::checkedPointerCast<velox::MapVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(mapKeys, child->mapKeys());

        // Hold the reference to values vector, other buffer should be reused
        auto mapValues = child->mapValues();
        child.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        child = velox::checkedPointerCast<velox::MapVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(mapValues, child->mapValues());

        // Don't release the child Map vector to row vector. With
        // recursivelyReusable, holding a child reference makes the RowVector
        // non-reusable, so it gets replaced along with all buffers.
        EXPECT_TRUE(reader->next(batchSize, result));
        auto child1 = velox::checkedPointerCast<velox::MapVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(child, child1);
      };
  const uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                                    : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng{seed};
  const auto type =
      velox::ROW({{"map_val", velox::MAP(velox::INTEGER(), velox::REAL())}});
  for (int i = 0; i < 10; ++i) {
    testMapFieldLifeCycle(type, 10, rng);
  }
}

TEST_P(BatchReaderTest, testFlatMapAsMapFieldLifeCycle) {
  const auto testFlatMapFieldLifeCycle =
      [&](const std::shared_ptr<const velox::RowType> type,
          int32_t batchSize,
          std::mt19937& rng) {
        velox::VectorPtr result;
        nimble::WriterOptions writeOptions;
        writeOptions.flatMapColumns["flat_map"];
        auto reader =
            getReaderForLifeCycleTest(type, 5 * batchSize, rng, writeOptions);
        EXPECT_TRUE(reader->next(batchSize, result));
        // Hold the reference to internal Buffers and element doesn't change
        auto mapChild = velox::checkedPointerCast<velox::MapVector>(
            result->as<velox::RowVector>()->childAt(0));
        velox::BufferPtr mapChildSizes = mapChild->sizes();
        mapChild.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        mapChild = velox::checkedPointerCast<velox::MapVector>(
            result->asChecked<velox::RowVector>()->childAt(0));
        EXPECT_NE(mapChildSizes, mapChild->sizes());

        // Hold the reference to keys vector, other buffer should be reused
        auto mapKeys = mapChild->mapKeys();
        mapChild.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        mapChild = velox::checkedPointerCast<velox::MapVector>(
            result->asChecked<velox::RowVector>()->childAt(0));
        EXPECT_NE(mapKeys, mapChild->mapKeys());
        // Don't release the Child map vector to row vector, all the buffers
        // in array should not be resused.
        // With recursivelyReusable, holding a child reference makes the
        // RowVector non-reusable, so it gets replaced.
        EXPECT_TRUE(reader->next(batchSize, result));
        auto mapChild1 = velox::checkedPointerCast<velox::MapVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(mapChild, mapChild1);
      };
  const uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                                    : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng{seed};
  const auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::REAL())}});
  for (int i = 0; i < 10; ++i) {
    testFlatMapFieldLifeCycle(type, 10, rng);
  }
}

TEST_P(BatchReaderTest, testRowFieldLifeCycle) {
  const auto testRowFieldLifeCycle =
      [&](const std::shared_ptr<const velox::RowType> type,
          int32_t batchSize,
          std::mt19937& rng) {
        velox::VectorPtr result;
        auto reader = getReaderForLifeCycleTest(type, 5 * batchSize, rng);
        EXPECT_TRUE(reader->next(batchSize, result));
        // Hold the reference to internal Buffers and element doesn't change
        auto child = velox::checkedPointerCast<velox::RowVector>(
            result->as<velox::RowVector>()->childAt(0));
        velox::BufferPtr nulls = child->nulls();
        child.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        child = velox::checkedPointerCast<velox::RowVector>(
            result->as<velox::RowVector>()->childAt(0));
        if (nulls && child->nulls()) {
          EXPECT_NE(nulls, child->nulls());
        }
        // Hold a reference to one of child vector. With recursivelyReusable,
        // holding a child reference makes the RowVector non-reusable, so it
        // gets replaced.
        auto childAtIdx0 = child->childAt(0);
        child.reset();
        EXPECT_TRUE(reader->next(batchSize, result));
        child = velox::checkedPointerCast<velox::RowVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(childAtIdx0, child->childAt(0));

        // Don't release the child Row vector to row vector. With
        // recursivelyReusable, holding a child reference makes the RowVector
        // non-reusable, so it gets replaced along with all buffers.
        EXPECT_TRUE(reader->next(batchSize, result));
        auto child1 = velox::checkedPointerCast<velox::RowVector>(
            result->as<velox::RowVector>()->childAt(0));
        EXPECT_NE(child, child1);
      };

  const auto type = velox::ROW(
      {{"row_val",
        velox::ROW(
            {{"a", velox::INTEGER()}, {"b", velox::ARRAY(velox::BIGINT())}})}});
  const uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                                    : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng{seed};
  for (int i = 0; i < 20; ++i) {
    testRowFieldLifeCycle(type, 10, rng);
  }
}

TEST_P(BatchReaderTest, veloxTypeFromNimbleSchema) {
  auto type = velox::ROW({
      {"tinyint_val", velox::TINYINT()},
      {"smallint_val", velox::SMALLINT()},
      {"int_val", velox::INTEGER()},
      {"long_val", velox::BIGINT()},
      {"float_val", velox::REAL()},
      {"double_val", velox::DOUBLE()},
      {"binary_val", velox::VARBINARY()},
      {"string_val", velox::VARCHAR()},
      {"array_val", velox::ARRAY(velox::BIGINT())},
      {"map_val", velox::MAP(velox::INTEGER(), velox::BIGINT())},
      {"struct_val",
       velox::ROW({
           {"float_val", velox::REAL()},
           {"double_val", velox::DOUBLE()},
       })},
      {"nested_map_row_val",
       velox::MAP(
           velox::INTEGER(),
           velox::ROW({
               {"float_val", velox::REAL()},
               {"array_val",
                velox::ARRAY(velox::MAP(velox::INTEGER(), velox::BIGINT()))},
           }))},
      {"dictionary_array_val", velox::ARRAY(velox::BIGINT())},
  });

  velox::VectorFuzzer fuzzer({.vectorSize = 100}, leafPool_.get());
  auto vector = fuzzer.fuzzInputFlatRow(type);

  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["nested_map_row_val"];
  writerOptions.dictionaryArrayColumns.insert("dictionary_array_val");
  testVeloxTypeFromNimbleSchema(*leafPool_, writerOptions, vector);
}

TEST_P(BatchReaderTest, veloxTypeFromNimbleSchemaEmptyFlatMap) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  uint32_t numRows = 5;
  auto vector = vectorMaker.rowVector(
      {"col_0", "col_1"},
      {
          vectorMaker.flatVector<int32_t>(
              numRows,
              [](velox::vector_size_t row) { return 1000 + row; },
              [](velox::vector_size_t row) { return row == 1; }),
          vectorMaker.mapVector<velox::StringView, int32_t>(
              numRows,
              /*sizeAt*/
              [](velox::vector_size_t /* mapRow */) { return 0; },
              /*keyAt*/
              [](velox::vector_size_t /* mapRow */,
                 velox::vector_size_t /* row */) { return ""; },
              /*valueAt*/
              [](velox::vector_size_t /* mapRow */,
                 velox::vector_size_t /* row */) { return 0; },
              /*isNullAt*/
              [](velox::vector_size_t /* mapRow */) { return true; }),
      });
  nimble::WriterOptions writerOptions;
  writerOptions.flatMapColumns["col_1"];
  testVeloxTypeFromNimbleSchema(*leafPool_, writerOptions, vector);
}

TEST_P(BatchReaderTest, missingMetadata) {
  if (nimble::detail::defaultMetadata().empty()) {
    GTEST_SKIP() << "This build injects no default metadata "
                    "(WriterDefaultMetadataOSS.cpp returns an empty map), so a "
                    "file written without explicit metadata has none to read "
                    "back and the lazy-load chunk counts do not apply.";
  }
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  auto vector =
      vectorMaker.rowVector({vectorMaker.flatVector<int32_t>({1, 2, 3})});

  nimble::WriterOptions options;
  auto file = nimble::test::createNimbleFile(*rootPool_, vector, options);
  for (auto useChainedBuffers : {false, true}) {
    nimble::testing::InMemoryTrackableReadFile readFile(
        file, useChainedBuffers);

    nimble::BatchReader reader(
        &readFile, *leafPool_, nullptr, createReadParams());
    {
      readFile.resetChunks();
      const auto& metadata = reader.metadata();
      // Default metadata injects at least one entry
      ASSERT_LE(1, metadata.size());
      EXPECT_EQ(1, readFile.chunks().size());
    }

    {
      // Metadata is loaded lazily, so reading again just to be sure all is
      // well.
      readFile.resetChunks();
      const auto& metadata = reader.metadata();
      ASSERT_LE(1, metadata.size());
      EXPECT_EQ(0, readFile.chunks().size());
    }
  }
}

TEST_P(BatchReaderTest, withMetadata) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  auto vector =
      vectorMaker.rowVector({vectorMaker.flatVector<int32_t>({1, 2, 3})});

  nimble::WriterOptions options{
      .metadata = {{"key 1", "value 1"}, {"key 2", "value 2"}},
  };
  auto file = nimble::test::createNimbleFile(*rootPool_, vector, options);
  for (auto useChainedBuffers : {false, true}) {
    nimble::testing::InMemoryTrackableReadFile readFile(
        file, useChainedBuffers);

    nimble::BatchReader reader(&readFile, *leafPool_);

    {
      readFile.resetChunks();
      auto metadata = reader.metadata();
      ASSERT_EQ(2, metadata.size());
      ASSERT_TRUE(metadata.contains("key 1"));
      ASSERT_TRUE(metadata.contains("key 2"));
      ASSERT_EQ("value 1", metadata["key 1"]);
      ASSERT_EQ("value 2", metadata["key 2"]);

      EXPECT_EQ(1, readFile.chunks().size());
    }

    {
      // Metadata is loaded lazily, so reading again just to be sure all is
      // well.
      readFile.resetChunks();
      auto metadata = reader.metadata();
      ASSERT_EQ(2, metadata.size());
      ASSERT_TRUE(metadata.contains("key 1"));
      ASSERT_TRUE(metadata.contains("key 2"));
      ASSERT_EQ("value 1", metadata["key 1"]);
      ASSERT_EQ("value 2", metadata["key 2"]);

      EXPECT_EQ(0, readFile.chunks().size());
    }
  }
}

TEST_P(BatchReaderTest, inaccurateSchemaWithSelection) {
  // Some compute engines (e.g. Presto) sometimes don't have the full schema
  // to pass into the reader (if column projection is used). The reader needs
  // the schema in order to correctly construct the output vector. However,
  // for unprojected columns, the reader just need to put a placeholder null
  // column (so ordinals will work as expected), and the actual column type
  // doesn't matter. In this case, we expect the compute engine to construct a
  // column selector, with dummy nodes in the schema for the unprojected
  // columns. This test verifies that the reader handles this correctly.
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  auto vector = vectorMaker.rowVector(
      {"int1", "int2", "string", "double", "row1", "row2", "int3", "int4"},
      {vectorMaker.flatVector<int32_t>({11, 12, 13, 14, 15}),
       vectorMaker.flatVector<int32_t>({21, 22, 23, 24, 25}),
       vectorMaker.flatVector({"s1", "s2", "s3", "s4", "s5"}),
       vectorMaker.flatVector<double>({1.1, 2.2, 3.3, 4.4, 5.5}),
       vectorMaker.rowVector(
           /* childNames */ {"a1", "b1"},
           /* children */
           {vectorMaker.flatVector<int32_t>({111, 112, 113, 114, 115}),
            vectorMaker.flatVector({"s111", "s112", "s113", "s114", "s115"})}),
       vectorMaker.rowVector(
           /* childNames */ {"a2", "b2"},
           /* children */
           {vectorMaker.flatVector<int32_t>({211, 212, 213, 214, 215}),
            vectorMaker.flatVector({"s211", "s212", "s213", "s214", "s215"})}),
       vectorMaker.flatVector<int32_t>({31, 32, 33, 34, 35}),
       vectorMaker.flatVector<int32_t>({41, 42, 43, 44, 45})});

  velox::VectorPtr result;
  {
    auto file = nimble::test::createNimbleFile(*rootPool_, vector);
    velox::InMemoryReadFile readFile(file);
    auto inaccurateType = velox::ROW({
        {"c1", velox::VARCHAR()},
        {"c2", velox::INTEGER()},
        {"c3", velox::VARCHAR()},
        {"c4", velox::VARCHAR()},
        {"c5", velox::VARCHAR()},
        {"c6", velox::ROW({velox::INTEGER(), velox::VARCHAR()})},
        {"c7", velox::INTEGER()},
        // We didn't add the last column on purpose, to test that the reader
        // can handle smaller schemas.
    });

    std::unordered_set<uint64_t> projected{1, 2, 5, 6};
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
        inaccurateType,
        std::vector<uint64_t>{projected.begin(), projected.end()});
    nimble::BatchReader reader(
        &readFile, *leafPool_, std::move(selector), createReadParams());

    ASSERT_TRUE(reader.next(vector->size(), result));
    const auto& rowResult = result->as<velox::RowVector>();
    ASSERT_EQ(inaccurateType->size(), rowResult->childrenSize());
    for (auto i = 0; i < rowResult->childrenSize(); ++i) {
      const auto& child = rowResult->childAt(i);
      if (!projected.contains(i)) {
        ASSERT_EQ(rowResult->childAt(i), nullptr);
      } else {
        ASSERT_EQ(5, child->size());
        for (auto j = 0; j < child->size(); ++j) {
          ASSERT_FALSE(child->isNullAt(j));
          ASSERT_TRUE(child->equalValueAt(vector->childAt(i).get(), j, j));
        }
      }
    }
    ASSERT_FALSE(reader.next(vector->size(), result));
  }
}

TEST_P(BatchReaderTest, chunkStreamsWithNulls) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  std::vector<facebook::velox::VectorPtr> vectors{
      vectorMaker.rowVector({
          vectorMaker.flatVectorNullable<int32_t>(
              {std::nullopt, std::nullopt, std::nullopt}),
          vectorMaker.flatVectorNullable<int32_t>(
              {2, std::nullopt, std::nullopt}),
          vectorMaker.flatVectorNullable<int32_t>(
              {std::nullopt, std::nullopt, std::nullopt}),
      }),
      vectorMaker.rowVector({
          vectorMaker.flatVectorNullable<int32_t>(
              {std::nullopt, std::nullopt, std::nullopt}),
          vectorMaker.flatVectorNullable<int32_t>(
              {std::nullopt, std::nullopt, std::nullopt}),
          vectorMaker.flatVectorNullable<int32_t>(
              {std::nullopt, std::nullopt, std::nullopt}),
      }),
      vectorMaker.rowVector({
          vectorMaker.flatVectorNullable<int32_t>(
              {std::nullopt, std::nullopt, std::nullopt}),
          vectorMaker.flatVectorNullable<int32_t>(
              {2, std::nullopt, std::nullopt}),
          vectorMaker.flatVectorNullable<int32_t>(
              {std::nullopt, 3, std::nullopt}),
      })};

  for (auto enableChunking : {false, true}) {
    nimble::WriterOptions options{
        .minStreamChunkRawSize = 0,
        .flushPolicyFactory =
            [&]() {
              return std::make_unique<nimble::LambdaFlushPolicy>(
                  /*flushLambda=*/[&](auto&) { return false; },
                  /*chunkLambda=*/[&](auto&) { return true; });
            },
        .enableChunking = enableChunking};
    auto file = nimble::test::createNimbleFile(
        *rootPool_, vectors, options, /* flushAfterWrite */ false);
    velox::InMemoryReadFile readFile(file);
    nimble::BatchReader reader(
        &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

    velox::VectorPtr result;
    for (const auto& expected : vectors) {
      ASSERT_TRUE(reader.next(expected->size(), result));
      ASSERT_EQ(expected->size(), result->size());
      for (auto i = 0; i < expected->size(); ++i) {
        LOG(INFO) << expected->toString(i);
        ASSERT_TRUE(expected->equalValueAt(result.get(), i, i))
            << "Content mismatch at index " << i
            << "\nReference: " << expected->toString(i)
            << "\nResult: " << result->toString(i);
      }
    }

    // Verify that chunking actually produced the expected number of chunks.
    // With chunkLambda returning true and minStreamChunkRawSize=0, each
    // write() call should produce a separate chunk. Without the
    // minStreamChunkRawSize=0 fix, small writes would be merged into one
    // chunk.
    if (enableChunking) {
      nimble::BatchReader chunkReader(
          &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());
      const auto& tablet = chunkReader.tabletReader();
      const auto stripeId = tablet.stripeIdentifier(0);
      uint32_t maxChunkCount = 0;
      const auto streamCount = tablet.streamCount(stripeId);
      std::vector<uint32_t> streamIds(streamCount);
      std::iota(streamIds.begin(), streamIds.end(), 0);
      auto streamLoaders = tablet.load(stripeId, streamIds);
      for (uint32_t s = 0; s < streamLoaders.size(); ++s) {
        if (!streamLoaders[s]) {
          continue;
        }
        nimble::InMemoryChunkedStream chunked{
            *leafPool_, std::move(streamLoaders[s])};
        uint32_t chunkCount = 0;
        while (chunked.hasNext()) {
          chunked.nextChunk();
          ++chunkCount;
        }
        // At least one stream should have multiple chunks, confirming the
        // chunking policy was honored with minStreamChunkRawSize=0.
        maxChunkCount = std::max(maxChunkCount, chunkCount);
      }
      // At least one stream should have 3 chunks (one per write() call).
      EXPECT_GE(maxChunkCount, 3)
          << "No stream has enough chunks — chunking policy may not be honored";
    }
  }
}

TEST_P(BatchReaderTest, estimatedRowSizeSimple) {
  const uint32_t rowCount = 100;
  const double kMaxErrorRate = 0.2;
  auto testPrimitive = [&, rootPool = rootPool_, leafPool = leafPool_](
                           velox::TypePtr type, uint64_t typeSize) {
    for (bool hasNull : {true, false}) {
      velox::VectorFuzzer::Options fuzzerOpts_;
      fuzzerOpts_.vectorSize = rowCount;
      if (hasNull) {
        fuzzerOpts_.nullRatio = 0.2;
      }
      velox::VectorFuzzer fuzzer(fuzzerOpts_, leafPool.get());
      auto vector = fuzzer.fuzzInputFlatRow(velox::ROW({{"simple_col", type}}));
      auto file = nimble::test::createNimbleFile(*rootPool, vector);
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, nullptr, createReadParams());
      velox::VectorPtr result;
      ASSERT_EQ(
          nimble::BatchReader::kConservativeEstimatedRowSize,
          reader.estimatedRowSize());
      reader.next(1, result);
      if (type->isFixedWidth()) {
        ASSERT_EQ(typeSize, reader.estimatedRowSize());
      } else {
        const auto expectedRowSize =
            (fuzzerOpts_.stringLength + 16) * (1 - fuzzerOpts_.nullRatio);
        int64_t estimateDifference =
            reader.estimatedRowSize() - expectedRowSize;
        ASSERT_LE(
            std::abs(estimateDifference) * 1.0 / expectedRowSize,
            kMaxErrorRate);
      }
    }
  };

  testPrimitive(velox::BOOLEAN(), 0);
  testPrimitive(
      velox::TINYINT(),
      sizeof(velox::TypeTraits<velox::TypeKind::TINYINT>::NativeType));
  testPrimitive(
      velox::SMALLINT(),
      sizeof(velox::TypeTraits<velox::TypeKind::SMALLINT>::NativeType));
  testPrimitive(
      velox::INTEGER(),
      sizeof(velox::TypeTraits<velox::TypeKind::INTEGER>::NativeType));
  testPrimitive(
      velox::BIGINT(),
      sizeof(velox::TypeTraits<velox::TypeKind::BIGINT>::NativeType));
  testPrimitive(
      velox::REAL(),
      sizeof(velox::TypeTraits<velox::TypeKind::REAL>::NativeType));
  testPrimitive(
      velox::DOUBLE(),
      sizeof(velox::TypeTraits<velox::TypeKind::DOUBLE>::NativeType));
  testPrimitive(
      velox::TIMESTAMP(),
      sizeof(velox::TypeTraits<velox::TypeKind::TIMESTAMP>::NativeType));
  // HUGEINT is currently not supported. Remove the throw test when it is.
  ASSERT_THROW(
      testPrimitive(
          velox::HUGEINT(),
          sizeof(velox::TypeTraits<velox::TypeKind::HUGEINT>::NativeType)),
      nimble::NimbleUserError);
  testPrimitive(velox::VARCHAR(), 0);
}

// TODO: soon we should get rid of row estimates entirely, so we are just tuning
// the current heuristics. The Encodings with the newer memory handling would
// boost the reported retained size (without actually allocating more memory).
// This is ok for velox compute engines because they don't use the c++ Nimble
// batch readers.
TEST_P(BatchReaderTest, estimatedRowSizeComplex) {
  // For string cases and with null cases, it is really hard to get an even
  // close estimation as velox always over provision memory for vectors. Loose
  // or very loose error rate is applied to the test verification as there is no
  // other way of binding the estimate verification with velox implementations.
  const double kMaxErrorRate = 0.2;
  const double kMaxErrorRateLoose = 0.5;
  const double kMaxErrorRateVeryLoose = 0.7;

  auto testMultiValue = [&](uint32_t numRows,
                            uint32_t numElements,
                            bool isArray) {
    velox::VectorFuzzer::Options fuzzerOpts;
    fuzzerOpts.vectorSize = numRows;
    fuzzerOpts.containerLength = numElements;
    fuzzerOpts.complexElementsMaxSize =
        fuzzerOpts.vectorSize * fuzzerOpts.containerLength;
    fuzzerOpts.containerHasNulls = false;
    fuzzerOpts.containerVariableLength = false;
    fuzzerOpts.stringLength = velox::StringView::kInlineSize;
    fuzzerOpts.stringVariableLength = false;
    std::vector<velox::TypePtr> testElementTypes{
        velox::BIGINT(), velox::VARCHAR()};
    for (auto type : testElementTypes) {
      auto dbgGuard = folly::makeGuard([&] {
        LOG(INFO) << "Testing " << (isArray ? "array" : "map") << " with "
                  << type->toString() << " numRows " << numRows
                  << " numElements " << numElements;
      });
      velox::VectorFuzzer fuzzer(fuzzerOpts, leafPool_.get());
      velox::VectorPtr vector;
      if (isArray) {
        vector = fuzzer.fuzzInputFlatRow(
            velox::ROW({{"flat_array_col", velox::ARRAY(type)}}));
      } else {
        vector = fuzzer.fuzzInputFlatRow(
            velox::ROW({{"flat_map_col", velox::MAP(type, type)}}));
      }

      auto file = nimble::test::createNimbleFile(*rootPool_, vector);

      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, nullptr, createReadParams());
      velox::VectorPtr result;
      ASSERT_EQ(
          nimble::BatchReader::kConservativeEstimatedRowSize,
          reader.estimatedRowSize());
      // Read 1 less row so that it does not reach stripe boundary.
      reader.next(numRows - 1, result);
      int64_t estimateBasedOnRetainedSize = result->retainedSize() / numRows;
      int64_t estimateDifference =
          reader.estimatedRowSize() - estimateBasedOnRetainedSize;
      auto maxErrorRate = type->kindEquals(velox::VARCHAR())
          ? kMaxErrorRateLoose
          : kMaxErrorRate;
      ASSERT_LE(
          std::abs(estimateDifference) * 1.0 / estimateBasedOnRetainedSize,
          maxErrorRate);
      dbgGuard.dismiss();
    }
  };

  // Test regular map
  testMultiValue(300, 100, false);
  // Test regular array
  testMultiValue(300, 100, true);

  auto testFlatMap = [&](uint32_t rowCount,
                         uint32_t numFeatures,
                         bool readFlatMapFieldAsStruct,
                         bool hasNulls,
                         double maxErrorRateFixed,
                         double maxErrorRateString) {
    std::vector<velox::TypePtr> testElementTypes{
        velox::BIGINT(), velox::VARCHAR()};
    for (auto& type : testElementTypes) {
      std::stringstream dbgStr;
      dbgStr << "Testing "
             << (readFlatMapFieldAsStruct ? "FlatMapAsStruct" : "MergedFlatMap")
             << " with " << type->toString() << " numRows " << rowCount
             << " numFeatures " << numFeatures << " hasNulls "
             << (hasNulls ? "true" : "false");
      auto dbgGuard = folly::makeGuard([&] { LOG(INFO) << dbgStr.str(); });
      VeloxMapGeneratorConfig generatorConfig{
          .featureTypes =
              velox::ROW({{"flat_map_col", velox::MAP(type, type)}}),
          .keyType = type->kind(),
          .maxNumKVPerRow = numFeatures,
          .variantNumKV = false,
          .seed = 1387939242,
          .hasNulls = hasNulls,
          // Use inline size for better control size estimate by utilizing
          // BaseVector::retainedSize()
          .stringLength = velox::StringView::kInlineSize,
          .stringVariableLength = false,
          .allowConstant = false,
      };
      VeloxMapGenerator generator(leafPool_.get(), generatorConfig);
      auto vector = generator.generateBatch(rowCount);

      nimble::WriterOptions writerOptions;
      writerOptions.flatMapColumns["flat_map_col"];

      // TODO: Remove the customized policy after estimation is supported for
      // all encoding types.
      writerOptions.encodingSelectionPolicyCreator =
          [encodingFactory = nimble::ManualEncodingSelectionPolicyFactory{{
               {nimble::EncodingType::Constant, 1.0},
               {nimble::EncodingType::Trivial, 0.7},
               {nimble::EncodingType::FixedBitWidth, 0.9},
               {nimble::EncodingType::MainlyConstant, 1000.0},
               {nimble::EncodingType::SparseBool, 1.0},
               {nimble::EncodingType::Dictionary, 1000.0},
               {nimble::EncodingType::RLE, 1000.0},
               {nimble::EncodingType::Varint, 1000.0},
           }}](nimble::DataType dataType)
          -> std::unique_ptr<nimble::EncodingSelectionPolicyBase> {
        return encodingFactory.createPolicy(dataType);
      };
      auto file =
          nimble::test::createNimbleFile(*rootPool_, vector, writerOptions);

      nimble::BatchReadParams readParams = createReadParams();
      if (readFlatMapFieldAsStruct) {
        readParams.readFlatMapFieldAsStruct.insert("flat_map_col");
        for (auto i = 0; i < numFeatures; ++i) {
          if (type->kind() == velox::TypeKind::BIGINT) {
            readParams.flatMapFeatureSelector["flat_map_col"]
                .features.push_back(folly::to<std::string>(i));
          } else {
            ASSERT_EQ(type->kind(), velox::TypeKind::VARCHAR);
            readParams.flatMapFeatureSelector["flat_map_col"]
                .features.push_back(
                    fmt::format("{}{}", generatorConfig.stringKeyPrefix, i));
          }
        }
      }

      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(&readFile, *leafPool_, nullptr, readParams);
      velox::VectorPtr result;
      ASSERT_EQ(
          nimble::BatchReader::kConservativeEstimatedRowSize,
          reader.estimatedRowSize());
      // Read 1 less row so that it does not reach stripe boundary.
      reader.next(rowCount - 1, result);
      int64_t estimateBasedOnRetainedSize = result->retainedSize() / rowCount;
      int64_t estimatedRowSize = reader.estimatedRowSize();
      dbgStr << " actual " << estimatedRowSize << " expected "
             << estimateBasedOnRetainedSize;
      int64_t estimateDifference =
          estimatedRowSize - estimateBasedOnRetainedSize;
      const auto maxErrorRate = type->kindEquals(velox::VARCHAR())
          ? maxErrorRateString
          : maxErrorRateFixed;
      ASSERT_LE(
          std::abs(estimateDifference) * 1.0 / estimateBasedOnRetainedSize,
          maxErrorRate);
      dbgGuard.dismiss();
    }
  };

  // Testing StructFlatMapFieldReader
  testFlatMap(
      /* rowCount= */ 1000,
      /* numFeatures= */ 100,
      /* readFlatMapFieldAsStruct= */ true,
      /* hasNulls= */ false,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
  testFlatMap(
      /* rowCount= */ 1000,
      /* numFeatures= */ 100,
      /* readFlatMapFieldAsStruct= */ true,
      /* hasNulls= */ true,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateVeryLoose);
  testFlatMap(
      /* rowCount= */ 50,
      /* numFeatures= */ 1000,
      /* readFlatMapFieldAsStruct= */ true,
      /* hasNulls= */ false,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
  testFlatMap(
      /* rowCount= */ 50,
      /* numFeatures= */ 1000,
      /* readFlatMapFieldAsStruct= */ true,
      /* hasNulls= */ true,
      /* maxErrorRateFixed= */ kMaxErrorRateLoose,
      /* maxErrorRateString= */ kMaxErrorRateVeryLoose);

  // Testing MergedFlatMapFieldReader
  testFlatMap(
      /* rowCount= */ 500,
      /* numFeatures= */ 100,
      /* readFlatMapFieldAsStruct= */ false,
      /* hasNulls= */ true,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
  testFlatMap(
      /* rowCount= */ 500,
      /* numFeatures= */ 100,
      /* readFlatMapFieldAsStruct= */ false,
      /* hasNulls= */ false,
      /* maxErrorRateFixed= */ kMaxErrorRateLoose,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
  testFlatMap(
      /* rowCount= */ 50,
      /* numFeatures= */ 1000,
      /* readFlatMapFieldAsStruct= */ false,
      /* hasNulls= */ true,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
  testFlatMap(
      /* rowCount= */ 50,
      /* numFeatures= */ 1000,
      /* readFlatMapFieldAsStruct= */ false,
      /* hasNulls= */ false,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
}

TEST_P(BatchReaderTest, estimatedRowSizeMix) {
  const double kMaxErrorRate = 0.2;
  const double kMaxErrorRateLoose = 0.4;

  auto testMix = [&](uint32_t numRows,
                     uint32_t numElements,
                     std::function<velox::TypePtr(velox::TypePtr)>&& typeFunc,
                     bool hasNulls,
                     double maxErrorRateFixed,
                     double maxErrorRateString) {
    velox::VectorFuzzer::Options fuzzerOpts;
    fuzzerOpts.vectorSize = numRows;
    fuzzerOpts.nullRatio = hasNulls ? 0.1 : 0;
    fuzzerOpts.containerLength = numElements;
    fuzzerOpts.containerHasNulls = hasNulls;
    fuzzerOpts.complexElementsMaxSize = fuzzerOpts.vectorSize *
        (fuzzerOpts.containerLength * fuzzerOpts.containerLength);
    fuzzerOpts.containerVariableLength = false;

    std::vector<velox::TypePtr> testElementTypes{
        /*velox::BIGINT() ,*/ velox::VARCHAR()};
    for (auto& elementType : testElementTypes) {
      velox::VectorFuzzer fuzzer(fuzzerOpts, leafPool_.get());
      velox::VectorPtr vector;
      vector = fuzzer.fuzzInputFlatRow(
          velox::ROW({{"flat_mix_col", typeFunc(elementType)}}));

      nimble::WriterOptions writerOptions;
      writerOptions.enableChunking = false;
      // TODO: Remove the customized policy after estimation is supported
      // for all encoding types.
      writerOptions.encodingSelectionPolicyCreator =
          [encodingFactory = nimble::ManualEncodingSelectionPolicyFactory{{
               {nimble::EncodingType::Constant, 1.0},
               {nimble::EncodingType::Trivial, 0.7},
               {nimble::EncodingType::FixedBitWidth, 0.9},
               {nimble::EncodingType::MainlyConstant, 1000.0},
               {nimble::EncodingType::SparseBool, 1.0},
               {nimble::EncodingType::Dictionary, 1000.0},
               {nimble::EncodingType::RLE, 1000.0},
               {nimble::EncodingType::Varint, 1000.0},
           }}](nimble::DataType dataType)
          -> std::unique_ptr<nimble::EncodingSelectionPolicyBase> {
        return encodingFactory.createPolicy(dataType);
      };
      auto file =
          nimble::test::createNimbleFile(*rootPool_, vector, writerOptions);

      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, nullptr, createReadParams());
      velox::VectorPtr result;
      ASSERT_EQ(
          nimble::BatchReader::kConservativeEstimatedRowSize,
          reader.estimatedRowSize());
      reader.next(numRows - 1, result);
      int64_t estimateBasedOnRetainedSize = result->retainedSize() / numRows;
      int64_t estimateDifference =
          reader.estimatedRowSize() - estimateBasedOnRetainedSize;
      const auto maxErrorRate = elementType->kindEquals(velox::VARCHAR())
          ? maxErrorRateString
          : maxErrorRateFixed;
      ASSERT_LE(
          std::abs(estimateDifference) * 1.0 / estimateBasedOnRetainedSize,
          maxErrorRate);
    }
  };

  // ARRAY(MAP(T, T))
  testMix(
      /* numRows= */
      50,
      /* numElements= */ 100,
      /* typeFunc= */
      [](auto elementType) {
        return velox::ARRAY(velox::MAP(elementType, elementType));
      },
      /* hasNulls */ false,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
  testMix(
      /* numRows= */
      50,
      /* numElements= */ 100,
      /* typeFunc= */
      [](auto elementType) {
        return velox::ARRAY(velox::MAP(elementType, elementType));
      },
      /* hasNulls */ true,
      /* maxErrorRateFixed= */ kMaxErrorRateLoose,
      /* maxErrorRateString= */ kMaxErrorRateLoose);

  // MAP(ARRAY(T), ARRAY(T))
  testMix(
      /* numRows= */
      50,
      /* numElements= */ 100,
      /* typeFunc= */
      [](auto elementType) {
        return velox::MAP(velox::ARRAY(elementType), velox::ARRAY(elementType));
      },
      /* hasNulls */ false,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
  testMix(
      /* numRows= */
      50,
      /* numElements= */ 100,
      /* typeFunc= */
      [](auto elementType) {
        return velox::MAP(velox::ARRAY(elementType), velox::ARRAY(elementType));
      },
      /* hasNulls */ true,
      /* maxErrorRateFixed= */ kMaxErrorRate,
      /* maxErrorRateString= */ kMaxErrorRateLoose);
}

TEST_P(BatchReaderTest, readNonExistingFlatMapFeature) {
  auto testFlatMap = [&](uint32_t rowCount,
                         uint32_t numFeatures,
                         bool readFlatMapFieldAsStruct,
                         bool hasNulls) {
    velox::TypePtr type = velox::BIGINT();
    std::stringstream dbgStr;
    dbgStr << "Testing "
           << (readFlatMapFieldAsStruct ? "FlatMapAsStruct" : "MergedFlatMap")
           << " with " << type->toString() << " numRows " << rowCount
           << " numFeatures " << numFeatures << " hasNulls "
           << (hasNulls ? "true" : "false");
    auto dbgGuard = folly::makeGuard([&] { LOG(INFO) << dbgStr.str(); });
    VeloxMapGeneratorConfig generatorConfig{
        .featureTypes = velox::ROW({{"flat_map_col", velox::MAP(type, type)}}),
        .keyType = type->kind(),
        .maxNumKVPerRow = numFeatures,
        .variantNumKV = false,
        .seed = 1387939242,
        .hasNulls = hasNulls,
        // Use inline size for better control size estimate by utilizing
        // BaseVector::retainedSize()
        .stringLength = velox::StringView::kInlineSize,
        .stringVariableLength = false,
    };
    VeloxMapGenerator generator(leafPool_.get(), generatorConfig);
    auto vector = generator.generateBatch(rowCount);

    nimble::WriterOptions writerOptions;
    writerOptions.flatMapColumns["flat_map_col"];

    // TODO: Remove the customized policy after estimation is supported for
    // all encoding types.
    writerOptions.encodingSelectionPolicyCreator =
        [encodingFactory = nimble::ManualEncodingSelectionPolicyFactory{{
             {nimble::EncodingType::Constant, 1.0},
             {nimble::EncodingType::Trivial, 0.7},
             {nimble::EncodingType::FixedBitWidth, 0.9},
             {nimble::EncodingType::MainlyConstant, 1000.0},
             {nimble::EncodingType::SparseBool, 1.0},
             {nimble::EncodingType::Dictionary, 1000.0},
             {nimble::EncodingType::RLE, 1000.0},
             {nimble::EncodingType::Varint, 1000.0},
         }}](nimble::DataType dataType)
        -> std::unique_ptr<nimble::EncodingSelectionPolicyBase> {
      return encodingFactory.createPolicy(dataType);
    };
    auto file =
        nimble::test::createNimbleFile(*rootPool_, vector, writerOptions);

    nimble::BatchReadParams readParams = createReadParams();
    if (readFlatMapFieldAsStruct) {
      readParams.readFlatMapFieldAsStruct.insert("flat_map_col");
    }
    // Insert non-existing feature id.
    readParams.flatMapFeatureSelector["flat_map_col"].features.push_back(
        folly::to<std::string>(-1));

    velox::InMemoryReadFile readFile(file);
    nimble::BatchReader reader(&readFile, *leafPool_, nullptr, readParams);
    velox::VectorPtr result;
    ASSERT_EQ(
        nimble::BatchReader::kConservativeEstimatedRowSize,
        reader.estimatedRowSize());
    const uint64_t numReadRows = rowCount / 2;
    reader.next(numReadRows, result);
    if (readFlatMapFieldAsStruct) {
      ASSERT_EQ(
          result->as<velox::RowVector>()
              ->childAt(0)
              ->as<velox::RowVector>()
              ->childAt(0)
              ->getNullCount()
              .value(),
          numReadRows);
    } else {
      ASSERT_EQ(
          result->as<velox::RowVector>()
              ->childAt(0)
              ->as<velox::MapVector>()
              ->mapKeys()
              ->size(),
          0);
      ASSERT_EQ(
          result->as<velox::RowVector>()
              ->childAt(0)
              ->as<velox::MapVector>()
              ->mapValues()
              ->size(),
          0);
    }
    reader.estimatedRowSize();
    reader.next(numReadRows, result);
    if (readFlatMapFieldAsStruct) {
      ASSERT_EQ(
          result->as<velox::RowVector>()
              ->childAt(0)
              ->as<velox::RowVector>()
              ->childAt(0)
              ->getNullCount()
              .value(),
          numReadRows);
    } else {
      ASSERT_EQ(
          result->as<velox::RowVector>()
              ->childAt(0)
              ->as<velox::MapVector>()
              ->mapKeys()
              ->size(),
          0);
      ASSERT_EQ(
          result->as<velox::RowVector>()
              ->childAt(0)
              ->as<velox::MapVector>()
              ->mapValues()
              ->size(),
          0);
    }
    dbgGuard.dismiss();
  };

  testFlatMap(
      /* rowCount= */ 50,
      /* numFeatures= */ 10,
      /* readFlatMapFieldAsStruct= */ false,
      /* hasNulls= */ false);
  testFlatMap(
      /* rowCount= */ 50,
      /* numFeatures= */ 10,
      /* readFlatMapFieldAsStruct= */ true,
      /* hasNulls= */ false);
  testFlatMap(
      /* rowCount= */ 50,
      /* numFeatures= */ 10,
      /* readFlatMapFieldAsStruct= */ false,
      /* hasNulls= */ true);
  testFlatMap(
      /* rowCount= */ 50,
      /* numFeatures= */ 10,
      /* readFlatMapFieldAsStruct= */ true,
      /* hasNulls= */ true);
}

TEST_P(BatchReaderTest, vectorVectorResetWithBufferReuse) {
  {
    velox::test::VectorMaker vectorMaker{leafPool_.get()};
    std::vector<facebook::velox::VectorPtr> vectors{
        vectorMaker.rowVector({
            vectorMaker.flatVector<long>(
                1000,
                [](auto row) { return row; },
                [](auto row) { return row % 3 == 0; }),
        }),
    };

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(10, result));

      // Holding a reference to the nulls will cause both the nulls and the
      // vector to be reset while reading. The 'values' will be reused.
      auto v = result->as<velox::RowVector>()->childAt(0)->nulls();

      ASSERT_TRUE(reader.next(990, result));
    }

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(1, result));

      // Holding a reference to the values will cause both the values and the
      // vector to be reset while reading. The 'nulls' will be reused.
      auto v = result->as<velox::RowVector>()->childAt(0)->values();

      ASSERT_TRUE(reader.next(999, result));
    }
  }

  {
    velox::test::VectorMaker vectorMaker{leafPool_.get()};
    std::vector<facebook::velox::VectorPtr> vectors{
        vectorMaker.rowVector({
            vectorMaker.arrayVector<long>(
                1000,
                [](auto row) { return row; },
                [](auto index) { return index; },
                [](auto row) { return row % 3 == 0; }),
        }),
    };

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(10, result));

      // Holding a reference to the 'nulls' will cause both the 'nulls' and the
      // vector to be reset while reading. Other buffers will be reused.
      auto v = result->as<velox::RowVector>()->childAt(0)->nulls();

      ASSERT_TRUE(reader.next(990, result));
    }

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(1, result));

      // Holding a reference to the 'sizes' will cause both the 'sizes' and the
      // vector to be reset while reading. Other buffers will be reused.
      auto v = result->as<velox::RowVector>()
                   ->childAt(0)
                   ->as<velox::ArrayVector>()
                   ->sizes();

      ASSERT_TRUE(reader.next(999, result));
    }

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(1, result));

      // Holding a reference to the 'offsets' will cause both the 'offsets' and
      // the vector to be reset while reading. Other buffers will be reused.
      auto v = result->as<velox::RowVector>()
                   ->childAt(0)
                   ->as<velox::ArrayVector>()
                   ->offsets();

      ASSERT_TRUE(reader.next(999, result));
    }
  }

  {
    velox::test::VectorMaker vectorMaker{leafPool_.get()};
    std::vector<facebook::velox::VectorPtr> vectors{
        vectorMaker.rowVector({
            vectorMaker.mapVector<long, long>(
                1000,
                [](auto row) { return row; },
                [](auto index) { return index; },
                [](auto index) { return index; },
                [](auto row) { return row % 3 == 0; }),
        }),
    };

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(10, result));

      // Holding a reference to the 'nulls' will cause both the 'nulls' and the
      // vector to be reset while reading. Other buffers will be reused.
      auto v = result->as<velox::RowVector>()->childAt(0)->nulls();

      ASSERT_TRUE(reader.next(990, result));
    }

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(1, result));

      // Holding a reference to the 'sizes' will cause both the 'sizes' and the
      // vector to be reset while reading. Other buffers will be reused.
      auto v = result->as<velox::RowVector>()
                   ->childAt(0)
                   ->as<velox::MapVector>()
                   ->sizes();

      ASSERT_TRUE(reader.next(999, result));
    }

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(1, result));

      // Holding a reference to the 'offsets' will cause both the 'offsets' and
      // the vector to be reset while reading. Other buffers will be reused.
      auto v = result->as<velox::RowVector>()
                   ->childAt(0)
                   ->as<velox::MapVector>()
                   ->offsets();

      ASSERT_TRUE(reader.next(999, result));
    }
  }

  {
    velox::test::VectorMaker vectorMaker{leafPool_.get()};
    std::vector<facebook::velox::VectorPtr> vectors{
        vectorMaker.rowVector({
            vectorMaker.rowVector({
                vectorMaker.flatVector<long>(
                    1000,
                    [](auto row) { return row; },
                    [](auto row) { return row % 3 == 0; }),
            }),
        }),
    };

    {
      auto file = nimble::test::createNimbleFile(*rootPool_, vectors, {});
      velox::InMemoryReadFile readFile(file);
      nimble::BatchReader reader(
          &readFile, *leafPool_, /* selector */ nullptr, createReadParams());

      velox::VectorPtr result;
      ASSERT_TRUE(reader.next(10, result));

      // Holding a reference to the 'nulls' will cause both the 'nulls' and the
      // vector to be reset while reading. There are no other buffers...
      auto v = result->as<velox::RowVector>()->childAt(0)->nulls();

      ASSERT_TRUE(reader.next(990, result));
    }
  }
}

TEST_P(BatchReaderTest, nextDoesNotOverwriteSlicedBuffers) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  // Nulls in every batch give the child both a nulls and a values buffer.
  const auto input = vectorMaker.rowVector({
      vectorMaker.flatVector<int64_t>(
          128,
          [](auto row) { return row; },
          [](auto row) { return row % 3 == 0; }),
  });
  const auto file = nimble::test::createNimbleFile(*rootPool_, input, {});
  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, /*selector=*/nullptr, createReadParams());

  velox::VectorPtr result;
  ASSERT_TRUE(reader.next(64, result));

  // The slice views the child's nulls and values buffers without referencing
  // the child, so the next read reuses the child but must not decode into
  // those buffers. A byte-aligned offset makes the sliced nulls a view too.
  constexpr velox::vector_size_t kOffset{48};
  const auto slice = result->slice(kOffset, 16);
  ASSERT_TRUE(reader.next(64, result));

  for (velox::vector_size_t row = 0; row < slice->size(); ++row) {
    ASSERT_TRUE(input->equalValueAt(slice.get(), kOffset + row, row))
        << "Row " << row << ": expected " << input->toString(kOffset + row)
        << ", got " << slice->toString(row);
  }
}

// Timestamp tests that might not be covered by fuzzer
TEST_P(BatchReaderTest, timestampAllNulls) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  auto vector = vectorMaker.rowVector(
      {"timestamp"},
      {vectorMaker.flatVector<velox::Timestamp>(
          1000,
          [](auto) { return velox::Timestamp(0, 0); },
          [](auto) { return true; })}); // all nulls

  auto file = nimble::test::createNimbleFile(*rootPool_, vector, {});
  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, nullptr, createReadParams());

  velox::VectorPtr result;
  ASSERT_TRUE(reader.next(1000, result));

  auto child = result->as<velox::RowVector>()->childAt(0);
  for (auto i = 0; i < 1000; ++i) {
    ASSERT_TRUE(child->isNullAt(i));
  }
}

// Test that all-null top-level row vector short-circuits correctly
TEST_P(BatchReaderTest, rowVectorAllNulls) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  // Create a row vector with a child column, where ALL top-level rows are null
  constexpr velox::vector_size_t rowCount = 100;
  auto childVector = vectorMaker.flatVector<int64_t>(
      rowCount, [](auto i) { return i * 10; }); // child values won't be read

  // Create nulls buffer where ALL rows are null
  velox::BufferPtr nulls =
      velox::AlignedBuffer::allocate<bool>(rowCount, leafPool_.get(), false);

  auto vector = std::make_shared<velox::RowVector>(
      leafPool_.get(),
      velox::ROW({{"col1", velox::BIGINT()}}),
      nulls,
      rowCount,
      std::vector<velox::VectorPtr>{childVector});

  // Verify input: all rows should be null
  for (auto i = 0; i < rowCount; ++i) {
    ASSERT_TRUE(vector->isNullAt(i)) << "Input row " << i << " should be null";
  }

  auto file = nimble::test::createNimbleFile(*rootPool_, vector, {});
  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(
      &readFile, *leafPool_, nullptr, createReadParams());

  velox::VectorPtr result;
  ASSERT_TRUE(reader.next(rowCount, result));

  ASSERT_EQ(result->size(), rowCount);
  for (auto i = 0; i < rowCount; ++i) {
    EXPECT_TRUE(result->isNullAt(i)) << "Result row " << i << " should be null";
  }
  EXPECT_EQ(result->getNullCount().value(), rowCount);
}

TEST_P(BatchReaderTest, timestampLargeRowCount) {
  velox::test::VectorMaker vectorMaker{leafPool_.get()};

  const velox::vector_size_t rowCount = 10'000'000;
  auto vector = vectorMaker.rowVector(
      {"timestamp"},
      {vectorMaker.flatVector<velox::Timestamp>(
          rowCount,
          [](auto i) { return velox::Timestamp(i, i % rowCount); },
          [](auto i) { return i % 11 == 0; })});

  auto file = nimble::test::createNimbleFile(*rootPool_, vector, {});
  velox::InMemoryReadFile readFile(file);
  nimble::BatchReader reader(&readFile, *leafPool_);

  velox::VectorPtr result;
  velox::vector_size_t totalReads = 0;
  while (reader.next(1'000, result)) {
    auto child = result->as<velox::RowVector>()->childAt(0);
    auto* timestamps = child->asFlatVector<velox::Timestamp>();
    for (auto j = 0; j < result->size(); ++j) {
      const auto i = totalReads + j;
      if (i % 11 == 0) {
        ASSERT_TRUE(child->isNullAt(j));
      } else {
        ASSERT_FALSE(child->isNullAt(j));
        const auto expected = velox::Timestamp(i, i % rowCount);
        ASSERT_EQ(timestamps->valueAt(j), expected);
      }
    }
    totalReads += result->size();
  }
  ASSERT_EQ(totalReads, rowCount);
}

// Verifies that within the same TabletReader, the second BatchReader pass
// does not re-read metadata. The weak-pointer cache retains entries while the
// tablet is alive, so metadata is always reused regardless of pinMetadata,
// cacheMetadata, or whether cache infrastructure is provided.
TEST_P(MetadataReuseTest, metadataReuseWithSameReader) {
  struct TestCase {
    bool pinMetadata;
    bool cacheMetadata;
    bool provideCache;
    bool expectRamHit;

    std::string debugString() const {
      return fmt::format(
          "pinMetadata={}, cacheMetadata={}, provideCache={}, "
          "expectRamHit={}",
          pinMetadata,
          cacheMetadata,
          provideCache,
          expectRamHit);
    }
  };

  std::vector<TestCase> testCases = {
      {true, true, true, true},
      {true, false, true, false},
      {false, true, true, true},
      {false, false, true, false},
      {false, true, false, false},
      {false, false, false, false},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    velox::test::VectorMaker vectorMaker(leafPool_.get());
    auto data = vectorMaker.flatVector<int64_t>(100, [](auto i) { return i; });
    auto input = vectorMaker.rowVector({data});
    auto file = nimble::test::createNimbleFile(*rootPool_, input);

    auto delegate = std::make_shared<velox::InMemoryReadFile>(file);
    auto trackingFile = std::make_shared<TrackingReadFile>(delegate);

    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
        std::dynamic_pointer_cast<const velox::RowType>(input->type()));

    nimble::TabletReader::Options tabletOptions;
    tabletOptions.pinMetadata = testCase.pinMetadata;
    tabletOptions.cacheMetadata = testCase.cacheMetadata;
    velox::io::ReaderOptions ioOpts(leafPool_.get());
    ioOpts.setDataIoStats(dataIoStats_);
    ioOpts.setMetadataIoStats(metadataIoStats_);
    ioOpts.setIndexIoStats(indexIoStats_);
    tabletOptions.ioOptions = ioOpts;
    std::unique_ptr<velox::FileHandle> fileHandle;
    if (testCase.provideCache) {
      auto& ids = velox::fileIds();
      auto fileIdStr = fmt::format(
          "sameReaderTest_pin{}_cache{}_provide{}",
          testCase.pinMetadata,
          testCase.cacheMetadata,
          testCase.provideCache);
      fileHandle = std::make_unique<velox::FileHandle>();
      fileHandle->file = trackingFile;
      fileHandle->uuid = velox::StringIdLease(ids, fileIdStr);
      fileHandle->groupId = velox::StringIdLease(ids, fileIdStr + "_group");
      tabletOptions.blockCache = nimble::getBlockCache(cache_.get());
      tabletOptions.fileHandle = fileHandle.get();
    }

    auto tablet = nimble::TabletReader::create(
        trackingFile, leafPool_.get(), tabletOptions);
    auto readParams = createReadParams();

    auto reader1 = std::make_unique<nimble::BatchReader>(
        tablet, *leafPool_, selector, readParams);
    velox::VectorPtr result;
    ASSERT_TRUE(reader1->next(100, result));
    ASSERT_EQ(result->size(), 100);
    ASSERT_FALSE(reader1->next(1, result));

    const auto stripeGroupsMeta = tablet->stripeGroupsMetadata();
    ASSERT_EQ(stripeGroupsMeta.size(), 1);
    const auto metadataBoundary = stripeGroupsMeta[0].offset();

    ASSERT_GT(trackingFile->maxReadOffset(), metadataBoundary)
        << "First pass should read metadata from the file";

    const auto ramHitsAfterFirstPass = metadataIoStats_->ramHit().count();

    // Second pass: new BatchReader on the same TabletReader. Metadata is
    // always reused within the same tablet regardless of settings.
    trackingFile->resetMaxReadOffset();
    auto reader2 = std::make_unique<nimble::BatchReader>(
        tablet, *leafPool_, selector, readParams);
    ASSERT_TRUE(reader2->next(100, result));
    ASSERT_EQ(result->size(), 100);
    ASSERT_FALSE(reader2->next(1, result));

    ASSERT_LE(trackingFile->maxReadOffset(), metadataBoundary)
        << "Second pass should not re-read metadata. "
        << "maxReadOffset=" << trackingFile->maxReadOffset()
        << " metadataBoundary=" << metadataBoundary;

    if (testCase.expectRamHit) {
      ASSERT_GT(metadataIoStats_->ramHit().count(), ramHitsAfterFirstPass)
          << "Second pass should have RAM cache hits";
    } else {
      ASSERT_EQ(metadataIoStats_->ramHit().count(), ramHitsAfterFirstPass)
          << "Second pass should have no new RAM cache hits";
    }
  }
}

// Tests metadata reuse across separate TabletReader instances. Only
// cacheMetadata persists across TabletReader opens via AsyncDataCache.
// pinMetadata only holds strong references within the same TabletReader.
TEST_P(MetadataReuseTest, metadataReuseCrossReaders) {
  struct TestCase {
    bool pinMetadata;
    bool cacheMetadata;
    bool provideCache;
    bool expectCrossReaderReuse;
    bool expectRamHit;

    std::string debugString() const {
      return fmt::format(
          "pinMetadata={}, cacheMetadata={}, provideCache={}, "
          "expectCrossReaderReuse={}, expectRamHit={}",
          pinMetadata,
          cacheMetadata,
          provideCache,
          expectCrossReaderReuse,
          expectRamHit);
    }
  };

  std::vector<TestCase> testCases = {
      {true, true, true, true, true},
      {true, false, true, false, false},
      {false, true, true, true, true},
      {false, false, true, false, false},
      // cacheMetadata is set but cache is not provided — silently falls back
      // to direct IO, so cross-reader reuse and RAM hits are not expected.
      {false, true, false, false, false},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    velox::test::VectorMaker vectorMaker(leafPool_.get());
    auto data = vectorMaker.flatVector<int64_t>(100, [](auto i) { return i; });
    auto input = vectorMaker.rowVector({data});
    auto file = nimble::test::createNimbleFile(*rootPool_, input);

    auto delegate = std::make_shared<velox::InMemoryReadFile>(file);
    auto trackingFile = std::make_shared<TrackingReadFile>(delegate);

    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
        std::dynamic_pointer_cast<const velox::RowType>(input->type()));

    auto& ids = velox::fileIds();
    auto fileIdStr = fmt::format(
        "metadataNoRereadTest_pin{}_cache{}",
        testCase.pinMetadata,
        testCase.cacheMetadata);
    velox::StringIdLease fileId(ids, fileIdStr);
    velox::StringIdLease groupId(ids, fileIdStr + "_group");

    auto makeTablet =
        [&](const std::shared_ptr<velox::io::IoStatistics>& metadataStats,
            std::unique_ptr<velox::FileHandle>& fileHandleOut) {
          nimble::TabletReader::Options tabletOptions;
          tabletOptions.pinMetadata = testCase.pinMetadata;
          tabletOptions.cacheMetadata = testCase.cacheMetadata;
          velox::io::ReaderOptions ioOpts(leafPool_.get());
          ioOpts.setDataIoStats(dataIoStats_);
          ioOpts.setMetadataIoStats(metadataStats);
          ioOpts.setIndexIoStats(indexIoStats_);
          tabletOptions.ioOptions = ioOpts;
          if (testCase.provideCache) {
            fileHandleOut = std::make_unique<velox::FileHandle>();
            fileHandleOut->file = trackingFile;
            fileHandleOut->uuid = fileId;
            fileHandleOut->groupId = groupId;
            tabletOptions.blockCache = nimble::getBlockCache(cache_.get());
            tabletOptions.fileHandle = fileHandleOut.get();
          }
          return nimble::TabletReader::create(
              trackingFile, leafPool_.get(), tabletOptions);
        };

    // First open + first pass.
    auto metadataIoStats1 = std::make_shared<velox::io::IoStatistics>();
    std::unique_ptr<velox::FileHandle> fh1;
    auto tablet1 = makeTablet(metadataIoStats1, fh1);

    const auto stripeGroupsMeta = tablet1->stripeGroupsMetadata();
    ASSERT_EQ(stripeGroupsMeta.size(), 1);
    const auto metadataBoundary = stripeGroupsMeta[0].offset();

    auto readParams = createReadParams();
    auto reader1 = std::make_unique<nimble::BatchReader>(
        tablet1, *leafPool_, selector, readParams);
    velox::VectorPtr result;
    ASSERT_TRUE(reader1->next(100, result));
    ASSERT_EQ(result->size(), 100);
    ASSERT_FALSE(reader1->next(1, result));

    ASSERT_GT(trackingFile->maxReadOffset(), metadataBoundary)
        << "First pass should read metadata from the file";
    ASSERT_GT(metadataIoStats1->rawBytesRead(), 0)
        << "First pass should record metadata IO";

    // Cross-reader: destroy everything and open a new TabletReader.
    reader1.reset();
    tablet1.reset();
    fh1.reset();
    trackingFile->resetMaxReadOffset();

    auto metadataIoStats2 = std::make_shared<velox::io::IoStatistics>();
    std::unique_ptr<velox::FileHandle> fh2;
    auto tablet2 = makeTablet(metadataIoStats2, fh2);
    auto reader3 = std::make_unique<nimble::BatchReader>(
        tablet2, *leafPool_, selector, readParams);
    ASSERT_TRUE(reader3->next(100, result));
    ASSERT_EQ(result->size(), 100);

    if (testCase.expectCrossReaderReuse) {
      ASSERT_LE(trackingFile->maxReadOffset(), metadataBoundary)
          << "Cross-reader should not re-read metadata. "
          << "maxReadOffset=" << trackingFile->maxReadOffset()
          << " metadataBoundary=" << metadataBoundary;
      ASSERT_EQ(metadataIoStats2->read().sum(), 0)
          << "Cross-reader should not read any metadata from the file";
    } else {
      ASSERT_GT(trackingFile->maxReadOffset(), metadataBoundary)
          << "Cross-reader should re-read metadata. "
          << "maxReadOffset=" << trackingFile->maxReadOffset()
          << " metadataBoundary=" << metadataBoundary;
      ASSERT_GT(metadataIoStats2->rawBytesRead(), 0)
          << "Cross-reader should record metadata IO";
    }

    if (testCase.expectRamHit) {
      ASSERT_GT(metadataIoStats2->ramHit().count(), 0)
          << "Should have RAM cache hits";
    } else {
      ASSERT_EQ(metadataIoStats2->ramHit().count(), 0)
          << "Should have no RAM cache hits";
    }
  }
}

// Regression test: string-keyed flatmap writers store StringView keys in
// F14FastMap. StringView is non-owning, so if the underlying string data (from
// the input vector) is freed before a rehash, the map keys become dangling.
// This test reproduces the issue by writing many batches with distinct string
// keys, where each batch vector is destroyed before the next write.
// A flat map's key vector holds one entry per map entry, but it used to be
// sized from the row count, which shrinks its values buffer. The resize back up
// to the entry count is skipped whenever FlatVector::resize is handed the size
// the vector already has, so two consecutive batches carrying the same number
// of map entries left the key vector claiming more entries than its buffer
// held. A plain read never noticed, because only wrapping a vector in a
// dictionary validates it; a filtered read that drops rows aborted in
// FlatVector::validate with "values_->size() >= byteSize".
TEST_P(BatchReaderTest, flatMapKeyBufferSurvivesEqualEntryCountBatches) {
  constexpr velox::vector_size_t kRowCount = 40;
  constexpr velox::vector_size_t kBatchSize = 10;
  constexpr velox::vector_size_t kEntriesPerRow = 3;

  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::INTEGER(), velox::BIGINT())}});

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());
  // Every row carries the same three keys, so every batch reports an identical
  // total entry count and the second batch is the one that hits the skipped
  // resize. Entries per row must exceed kBatchSize for the undersized buffer to
  // be observable.
  auto vector = vectorMaker.rowVector(
      {"flat_map"},
      {vectorMaker.mapVector<int32_t, int64_t>(
          kRowCount,
          [](velox::vector_size_t /*row*/) { return kEntriesPerRow; },
          [](velox::vector_size_t idx) { return idx % kEntriesPerRow; },
          [](velox::vector_size_t idx) { return idx; })});

  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  auto file = nimble::test::createNimbleFile(*rootPool_, vector, writerOptions);

  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  nimble::BatchReader reader(
      &readFile, *leafPool_, selector, createReadParams());

  velox::VectorPtr result;
  velox::vector_size_t rowsRead = 0;
  while (reader.next(kBatchSize, result)) {
    // The assertion that fails without the fix: a vector's key buffer has to
    // cover the number of entries it claims. Velox only runs this from
    // DictionaryVector, so assert it directly rather than relying on a
    // filtered read to trip it.
    ASSERT_NO_THROW(result->validate({}))
        << "invalid vector after reading rows [" << rowsRead << ", "
        << rowsRead + result->size() << ")";
    rowsRead += result->size();
  }
  EXPECT_EQ(rowsRead, kRowCount);
}

TEST_P(BatchReaderTest, flatMapStringKeyOwnership) {
  auto type =
      velox::ROW({{"flat_map", velox::MAP(velox::VARCHAR(), velox::BIGINT())}});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  auto writerOptions = createFlatMapWriterOptions();
  writerOptions.flatMapColumns["flat_map"];
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));

  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  // Write many batches, each with new unique string keys. The vector from each
  // batch is destroyed before the next write, so any StringView pointing into
  // the vector's string buffers becomes dangling. With enough keys, F14FastMap
  // will rehash and access the dangling keys.
  constexpr int kBatches = 50;
  constexpr int kKeysPerBatch = 20;
  for (int batch = 0; batch < kBatches; ++batch) {
    // Build key and value flat vectors for this batch's single row.
    // Generate key strings first so StringViews can reference them.
    std::vector<std::string> keyStrings;
    keyStrings.reserve(kKeysPerBatch);
    for (int k = 0; k < kKeysPerBatch; ++k) {
      keyStrings.push_back(fmt::format("key_batch_{}_col_{}", batch, k));
    }
    auto keys = vectorMaker.flatVector<velox::StringView>(kKeysPerBatch);
    auto values = vectorMaker.flatVector<int64_t>(kKeysPerBatch);
    for (int k = 0; k < kKeysPerBatch; ++k) {
      keys->set(k, velox::StringView(keyStrings[k]));
      values->set(k, batch * 100 + k);
    }
    // Single row: offset=0, size=kKeysPerBatch.
    auto offsets = velox::allocateOffsets(1, leafPool_.get());
    auto sizes = velox::allocateSizes(1, leafPool_.get());
    offsets->asMutable<velox::vector_size_t>()[0] = 0;
    sizes->asMutable<velox::vector_size_t>()[0] = kKeysPerBatch;
    auto mapVector = std::make_shared<velox::MapVector>(
        leafPool_.get(),
        velox::MAP(velox::VARCHAR(), velox::BIGINT()),
        nullptr,
        1,
        offsets,
        sizes,
        keys,
        values);
    auto vector = vectorMaker.rowVector({"flat_map"}, {mapVector});
    writer.write(vector);
    // Vector is destroyed here, freeing string buffers.
  }
  writer.close();

  // Read back and verify all rows are present.
  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());
  velox::VectorPtr output;
  uint64_t totalRows = kBatches;
  ASSERT_TRUE(reader.next(totalRows, output));
  ASSERT_EQ(output->size(), kBatches);
}

TEST_P(BatchReaderTest, openZLCompressionRoundTrip) {
  // E2E: write numeric columns (covering every width OpenZL has a numeric graph
  // for) plus double/string columns that exercise the zstd-fallback path, with
  // the OpenZL codec forced. Verify the data round-trips across all reader
  // parameter combinations (cache/pin/skip).
  auto type = velox::ROW({
      {"i8", velox::TINYINT()},
      {"i16", velox::SMALLINT()},
      {"i32", velox::INTEGER()},
      {"i64", velox::BIGINT()},
      {"f32", velox::REAL()},
      {"f64", velox::DOUBLE()},
      {"str", velox::VARCHAR()},
  });

  velox::test::VectorMaker vectorMaker{leafPool_.get()};
  constexpr velox::vector_size_t kRowCount = 1000;

  auto generator = [&](const velox::RowTypePtr& rowType) -> velox::VectorPtr {
    return vectorMaker.rowVector(
        rowType->names(),
        {
            vectorMaker.flatVector<int8_t>(
                kRowCount,
                [](auto row) { return static_cast<int8_t>(row % 7); }),
            vectorMaker.flatVector<int16_t>(
                kRowCount,
                [](auto row) { return static_cast<int16_t>(row % 100); }),
            vectorMaker.flatVector<int32_t>(
                kRowCount,
                [](auto row) { return static_cast<int32_t>(1000 + row % 50); }),
            vectorMaker.flatVector<int64_t>(
                kRowCount,
                [](auto row) { return static_cast<int64_t>(row / 4); }),
            vectorMaker.flatVector<float>(
                kRowCount,
                [](auto row) { return static_cast<float>(row % 16); }),
            vectorMaker.flatVector<double>(
                kRowCount,
                [](auto row) { return static_cast<double>(row % 32); }),
            vectorMaker.flatVector<std::string>(
                kRowCount,
                [](auto row) { return "value_" + std::to_string(row % 20); }),
        });
  };

  nimble::WriterOptions writerOptions;
  // The default write path drives compression off the encoding selection policy
  // (not WriterOptions::compressionOptions), so force OpenZL via the
  // factory so the codec is actually exercised end-to-end.
  writerOptions.encodingSelectionPolicyCreator =
      [factory =
           nimble::ManualEncodingSelectionPolicyFactory{
               nimble::ManualEncodingSelectionPolicyFactory::
                   defaultEncodingReadFactors(),
               nimble::CompressionOptions{
                   .compressionAcceptRatio = 100,
                   .compressionType = nimble::CompressionType::OpenZL,
                   .openzlMinCompressionSize = 0,
               }}](nimble::DataType dataType)
      -> std::unique_ptr<nimble::EncodingSelectionPolicyBase> {
    return factory.createPolicy(dataType);
  };

  uint32_t seed = FLAGS_reader_tests_seed > 0 ? FLAGS_reader_tests_seed
                                              : folly::Random::rand32();
  LOG(INFO) << "seed: " << seed;
  std::mt19937 rng{seed};

  writeAndVerify(
      rng,
      *leafPool_,
      type,
      generator,
      vectorEquals,
      /* batchCount */ 3,
      writerOptions);
}

// ---------------------------------------------------------------------------
// End-to-end attributes propagation through the writer/reader pipeline.
//
// Validates WriterOptions::schemaAttributes round-trips through the
// writer pipeline, the schema flatbuffer, and back through BatchReader to
// the deserialized Type tree exposed by reader.schema(). Node ids are pre-order
// (TypeWithId::id()); ids with no matching node must be ignored.
// ---------------------------------------------------------------------------
TEST_P(BatchReaderTest, attributesByColumnRoundTrip) {
  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  // ROW{id BIGINT, user ROW{name VARCHAR, age INTEGER}}
  auto userType =
      velox::ROW({"name", "age"}, {velox::VARCHAR(), velox::INTEGER()});
  auto type = velox::ROW({"id", "user"}, {velox::BIGINT(), userType});

  facebook::nimble::WriterOptions writerOptions;
  // Pre-order node ids: id=1, user=2, user.name=3, user.age=4. Node 99 has no
  // matching schema node and must be ignored.
  writerOptions.schemaAttributes[1] = {
      {"key.a", "1"},
      {"key.b", "true"},
      {"key.c", "LONG"},
  };
  writerOptions.schemaAttributes[2] = {
      {"key.a", "2"},
      {"key.b", "false"},
  };
  writerOptions.schemaAttributes[3] = {
      {"key.a", "3"},
      {"key.b", "true"},
  };
  writerOptions.schemaAttributes[99] = {
      {"key.a", "999"},
  };

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  auto users = vectorMaker.rowVector(
      {"name", "age"},
      {vectorMaker.flatVector<velox::StringView>({"alice", "bob"}),
       vectorMaker.flatVector<int32_t>({30, 25})});
  auto vector = vectorMaker.rowVector(
      {"id", "user"}, {vectorMaker.flatVector<int64_t>({100, 200}), users});
  writer.write(vector);
  writer.close();

  // Read back and inspect the deserialized Type tree's attributes().
  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());
  const auto& root = reader.schema();
  ASSERT_EQ(nimble::Kind::Row, root->kind());
  EXPECT_TRUE(root->attributes().empty());

  const auto& rowSchema = root->asRow();
  ASSERT_EQ(2, rowSchema.childrenCount());
  EXPECT_EQ("id", rowSchema.nameAt(0));
  EXPECT_EQ("user", rowSchema.nameAt(1));

  // Top-level leaf attributes.
  const auto& idType = rowSchema.childAt(0);
  EXPECT_EQ(nimble::Kind::Scalar, idType->kind());
  const std::vector<std::pair<std::string, std::string>> kIdAttrs = {
      {"key.a", "1"},
      {"key.b", "true"},
      {"key.c", "LONG"},
  };
  EXPECT_EQ(kIdAttrs, idType->attributes());

  // Nested-struct attributes on the parent row.
  const auto& userTypeSchema = rowSchema.childAt(1);
  ASSERT_EQ(nimble::Kind::Row, userTypeSchema->kind());
  const std::vector<std::pair<std::string, std::string>> kUserAttrs = {
      {"key.a", "2"},
      {"key.b", "false"},
  };
  EXPECT_EQ(kUserAttrs, userTypeSchema->attributes());

  // Nested-struct attributes on a leaf reached by dotted path.
  const auto& userRowSchema = userTypeSchema->asRow();
  ASSERT_EQ(2, userRowSchema.childrenCount());
  EXPECT_EQ("name", userRowSchema.nameAt(0));
  const auto& nameType = userRowSchema.childAt(0);
  EXPECT_EQ(nimble::Kind::Scalar, nameType->kind());
  const std::vector<std::pair<std::string, std::string>> kNameAttrs = {
      {"key.a", "3"},
      {"key.b", "true"},
  };
  EXPECT_EQ(kNameAttrs, nameType->attributes());

  // `age` was never annotated -- must surface as empty (the unresolved
  // "user.does_not_exist" path must have been dropped without bleeding
  // into a sibling).
  const auto& ageType = userRowSchema.childAt(1);
  EXPECT_TRUE(ageType->attributes().empty());
}

// ---------------------------------------------------------------------------
// Node-id addressing of ARRAY / MAP children through schemaAttributes.
//
// Validates that the list element and map key/value nodes (pre-order ids)
// round-trip their attributes. Ids with no matching node must be ignored.
// ---------------------------------------------------------------------------
TEST_P(BatchReaderTest, attributesByColumnRoundTripCollections) {
  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  // ROW{tags ARRAY<INTEGER>, props MAP<INTEGER, BIGINT>}
  auto type = velox::ROW(
      {"tags", "props"},
      {velox::ARRAY(velox::INTEGER()),
       velox::MAP(velox::INTEGER(), velox::BIGINT())});

  facebook::nimble::WriterOptions writerOptions;
  // Pre-order node ids: tags=1, element=2, props=3, key=4, value=5.
  writerOptions.schemaAttributes[1] = {{"iceberg.id", "1"}};
  writerOptions.schemaAttributes[2] = {{"iceberg.id", "2"}};
  writerOptions.schemaAttributes[3] = {{"iceberg.id", "3"}};
  writerOptions.schemaAttributes[4] = {{"iceberg.id", "4"}};
  writerOptions.schemaAttributes[5] = {{"iceberg.id", "5"}};
  // A node id past the end of the schema must be ignored.
  writerOptions.schemaAttributes[99] = {{"iceberg.id", "999"}};

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  auto tags = vectorMaker.arrayVector<int32_t>({{1, 2}, {3}});
  auto props = vectorMaker.mapVector<int32_t, int64_t>(
      /*size*/
      2,
      /*sizeAt*/ [](auto /*row*/) { return 1; },
      /*keyAt*/ [](auto row) { return row; },
      /*valueAt*/ [](auto row) { return row; });
  auto vector = vectorMaker.rowVector({"tags", "props"}, {tags, props});
  writer.write(vector);
  writer.close();

  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());
  const auto& root = reader.schema();
  const auto& rowSchema = root->asRow();
  ASSERT_EQ(2, rowSchema.childrenCount());

  // List: attributes on the array node and on its element.
  const auto& tagsType = rowSchema.childAt(0);
  ASSERT_EQ(nimble::Kind::Array, tagsType->kind());
  const std::vector<std::pair<std::string, std::string>> kTagsAttrs = {
      {"iceberg.id", "1"}};
  EXPECT_EQ(kTagsAttrs, tagsType->attributes());
  const auto& elementType = tagsType->asArray().elements();
  const std::vector<std::pair<std::string, std::string>> kElementAttrs = {
      {"iceberg.id", "2"}};
  EXPECT_EQ(kElementAttrs, elementType->attributes());

  // Map: attributes on the map node and on its key / value.
  const auto& propsType = rowSchema.childAt(1);
  ASSERT_EQ(nimble::Kind::Map, propsType->kind());
  const std::vector<std::pair<std::string, std::string>> kPropsAttrs = {
      {"iceberg.id", "3"}};
  EXPECT_EQ(kPropsAttrs, propsType->attributes());
  const auto& mapType = propsType->asMap();
  const std::vector<std::pair<std::string, std::string>> kKeyAttrs = {
      {"iceberg.id", "4"}};
  EXPECT_EQ(kKeyAttrs, mapType.keys()->attributes());
  const std::vector<std::pair<std::string, std::string>> kValueAttrs = {
      {"iceberg.id", "5"}};
  EXPECT_EQ(kValueAttrs, mapType.values()->attributes());
}

// Backward-compat: a writer that does NOT set schemaAttributes must
// produce a NIMBLE file whose deserialized Type tree exposes empty
// attributes on every node. Pins the no-op upgrade path for every
// existing NIMBLE writer.
TEST_P(BatchReaderTest, attributesByColumnEmptyByDefault) {
  facebook::velox::test::VectorMaker vectorMaker(leafPool_.get());

  auto type = velox::ROW({"a", "b"}, {velox::BIGINT(), velox::VARCHAR()});

  std::string file;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&file);
  facebook::nimble::WriterOptions writerOptions; // defaults
  nimble::Writer writer(
      type, std::move(writeFile), *rootPool_, std::move(writerOptions));
  auto vector = vectorMaker.rowVector(
      {"a", "b"},
      {vectorMaker.flatVector<int64_t>({1, 2}),
       vectorMaker.flatVector<velox::StringView>({"x", "y"})});
  writer.write(vector);
  writer.close();

  velox::InMemoryReadFile readFile(file);
  auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(type);
  nimble::BatchReader reader(
      &readFile, *leafPool_, std::move(selector), createReadParams());
  const auto& root = reader.schema();
  ASSERT_EQ(nimble::Kind::Row, root->kind());
  EXPECT_TRUE(root->attributes().empty());
  const auto& rowSchema = root->asRow();
  ASSERT_EQ(2, rowSchema.childrenCount());
  EXPECT_TRUE(rowSchema.childAt(0)->attributes().empty());
  EXPECT_TRUE(rowSchema.childAt(1)->attributes().empty());
}

INSTANTIATE_TEST_SUITE_P(
    FsstStringBatchReaderTestSuite,
    FsstStringBatchReaderTest,
    ::testing::ValuesIn(BatchReaderTest::getFsstTestParams()),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return info.param.debugString();
    });

INSTANTIATE_TEST_SUITE_P(
    MetadataReuseTestSuite,
    MetadataReuseTest,
    ::testing::ValuesIn(BatchReaderTest::getMetadataReuseTestParams()),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return info.param.debugString();
    });

INSTANTIATE_TEST_SUITE_P(
    BatchReaderTestSuite,
    BatchReaderTest,
    ::testing::ValuesIn(BatchReaderTest::getTestParams()),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return info.param.debugString();
    });

INSTANTIATE_TEST_SUITE_P(
    BatchReaderChunkedTestSuite,
    BatchReaderChunkedTest,
    ::testing::ValuesIn(BatchReaderTest::getChunkedTestParams()),
    [](const ::testing::TestParamInfo<TestParam>& info) {
      return info.param.debugString();
    });

namespace {

template <typename Factory>
class RecordingUnitLoaderFactory : public Factory {
 public:
  RecordingUnitLoaderFactory() : Factory(nullptr) {}

  std::unique_ptr<velox::dwio::common::UnitLoader> create(
      std::vector<std::unique_ptr<velox::dwio::common::LoadUnit>> units,
      uint64_t rowsToSkip) override {
    ++numCreates;
    return Factory::create(std::move(units), rowsToSkip);
  }

  int numCreates{0};
};

} // namespace

TEST_P(BatchReaderTest, projectedStripePrefetchMatchesOnDemand) {
  auto vectors =
      createSkipSeekVectors(*leafPool_, {80, 83, 81, 73}, /*withMap=*/false);
  auto file = std::make_shared<velox::InMemoryReadFile>(
      nimble::test::createNimbleFile(*rootPool_, vectors));
  auto executor = std::make_shared<folly::ManualExecutor>();
  enum class FactoryKind { kDefault, kOnDemand, kParallel };
  for (auto factoryKind :
       {FactoryKind::kDefault,
        FactoryKind::kOnDemand,
        FactoryKind::kParallel}) {
    SCOPED_TRACE(static_cast<int>(factoryKind));
    const bool prefetch = factoryKind == FactoryKind::kParallel;
    velox::dwio::common::ReaderOptions options(leafPool_.get());
    auto reader = velox::nimble::detail::createBatchReader(options, file, {});
    size_t numPrefetchScheduled{0};
    size_t numBlockedOnIoCallbacks{0};
    auto factory =
        std::make_shared<velox::dwio::common::ParallelUnitLoaderFactory>(
            executor.get(),
            2,
            velox::dwio::common::ParallelUnitLoaderOptions{
                .metricCallback =
                    [&](auto event, auto) {
                      if (event ==
                          velox::dwio::common::UnitLoader::Event::
                              kPrefetchScheduled) {
                        ++numPrefetchScheduled;
                      }
                    },
                .blockedOnIoCallback =
                    [&](auto) { ++numBlockedOnIoCallbacks; }});
    auto onDemandFactory = std::make_shared<RecordingUnitLoaderFactory<
        velox::dwio::common::OnDemandUnitLoaderFactory>>();
    auto selector = std::make_shared<velox::dwio::common::ColumnSelector>(
        velox::checkedPointerCast<const velox::RowType>(vectors[0]->type()),
        std::vector<std::string>{"a", "b"});
    velox::dwio::common::RowReaderOptions rowOptions;
    auto scanSpec = std::make_shared<velox::common::ScanSpec>("root");
    for (int column = 0; column < 2; ++column) {
      auto* field = scanSpec->getOrCreateChild(
          velox::common::Subfield(column == 0 ? "a" : "b"));
      field->setProjectOut(true);
      field->setChannel(column);
    }
    rowOptions.setScanSpec(scanSpec);
    rowOptions.select(selector);
    size_t numStripeCountCallbacks{0};
    rowOptions.setStripeCountCallback([&](auto) { ++numStripeCountCallbacks; });
    if (prefetch) {
      rowOptions.setUnitLoaderFactory(factory);
    } else if (factoryKind == FactoryKind::kOnDemand) {
      rowOptions.setUnitLoaderFactory(onDemandFactory);
    }
    auto rowReader = reader->createRowReader(rowOptions);
    EXPECT_EQ(
        onDemandFactory->numCreates,
        factoryKind == FactoryKind::kOnDemand ? 1 : 0);
    EXPECT_EQ(numStripeCountCallbacks, 1);
    for (const auto& expected : vectors) {
      velox::VectorPtr result;
      ASSERT_EQ(rowReader->next(128, result), expected->size());
      ASSERT_NE(result, nullptr);
      ASSERT_EQ(result->size(), expected->size());
      const auto* expectedRow = expected->as<velox::RowVector>();
      const auto* actualRow = result->as<velox::RowVector>();
      ASSERT_EQ(actualRow->childrenSize(), 2);
      for (int column = 0; column < 2; ++column) {
        for (velox::vector_size_t row = 0; row < result->size(); ++row) {
          ASSERT_TRUE(expectedRow->childAt(column)->equalValueAt(
              actualRow->childAt(column).get(), row, row));
        }
      }
    }
    velox::VectorPtr result;
    EXPECT_EQ(rowReader->next(128, result), 0);
    EXPECT_EQ(numBlockedOnIoCallbacks, prefetch ? vectors.size() : 0);
    EXPECT_EQ(numPrefetchScheduled, prefetch ? vectors.size() - 1 : 0);
  }
}
