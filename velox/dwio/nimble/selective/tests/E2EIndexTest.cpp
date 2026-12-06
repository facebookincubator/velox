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

#include <fmt/format.h>
#include <fmt/ranges.h> // IWYU pragma: keep
#include <gtest/gtest.h>

#include <folly/ScopeGuard.h>
#include <folly/executors/CPUThreadPoolExecutor.h>

#include "velox/common/base/ConcurrentRuntimeStatWriter.h"
#include "velox/common/base/RandomUtil.h"
#include "velox/common/base/RuntimeMetrics.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/FileHandle.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/caching/ScanTracker.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/memory/MallocAllocator.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/common/CachedBufferedInput.h"
#include "velox/dwio/common/DirectBufferedInput.h"
#include "velox/dwio/common/Mutation.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/tests/utils/E2EFilterTestBase.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/SchemaSerialization.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/PrefixEncoding.h"
#include "velox/dwio/nimble/index/ClusterIndexConfig.h"
#include "velox/dwio/nimble/reader/NimbleReaderFactory.h"
#include "velox/dwio/nimble/selective/SelectiveNimbleIndexReader.h"
#include "velox/dwio/nimble/selective/SelectiveNimbleReader.h"
#include "velox/dwio/nimble/tablet/BlockCache.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/TabletReaderCache.h"
#include "velox/dwio/nimble/tablet/tests/TabletTestUtils.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/type/Filter.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorMaker.h"

namespace facebook::nimble::test {

using namespace velox;
using namespace velox::common;
using namespace velox::dwio::common;
using index::ClusterIndexConfigBuilder;

namespace {

// Builds a name for prefix encoding with optional restart interval suffix.
std::string makePrefixEncodingName(
    std::string_view baseName,
    std::optional<uint32_t> prefixRestartInterval) {
  std::string name(baseName);
  if (prefixRestartInterval.has_value()) {
    name += "_restart" + std::to_string(prefixRestartInterval.value());
  }
  return name;
}

// Creates an EncodingLayout for index tests with the given parameters.
EncodingLayout makeIndexEncodingLayout(
    EncodingType encodingType,
    CompressionType compressionType,
    std::optional<uint32_t> prefixRestartInterval) {
  std::vector<std::optional<const EncodingLayout>> children;
  if (encodingType == EncodingType::Trivial) {
    // Trivial encoding for string data needs a child encoding for lengths.
    children.emplace_back(
        EncodingLayout{
            EncodingType::Trivial, {}, CompressionType::Uncompressed});
  }
  EncodingLayout::Config config;
  if (prefixRestartInterval.has_value()) {
    config = EncodingLayout::Config{
        {{std::string(PrefixEncoding::kRestartIntervalConfigKey),
          std::to_string(prefixRestartInterval.value())}}};
  }
  return EncodingLayout{
      encodingType, std::move(config), compressionType, std::move(children)};
}

} // namespace

// Defines the encoding layout configuration for index tests.
struct IndexEncodingParam {
  std::string name;
  EncodingType encodingType;
  CompressionType compressionType;
  SortOrder sortOrder;
  std::optional<uint32_t> prefixRestartInterval;
  bool enableChunkIndex{false};
  bool pinMetadata{false};
  bool enableCache{false};

  static IndexEncodingParam prefix(
      std::optional<uint32_t> prefixRestartInterval = std::nullopt,
      bool enableChunkIndex = false,
      bool pinMetadata = false,
      bool enableCache = false) {
    return IndexEncodingParam{
        makePrefixEncodingName("Prefix", prefixRestartInterval) +
            (enableChunkIndex ? "_ChunkIndex" : "") +
            (pinMetadata ? "_PinMetadata" : "") + (enableCache ? "_Cache" : ""),
        EncodingType::Prefix,
        CompressionType::Uncompressed,
        SortOrder{.ascending = true},
        prefixRestartInterval,
        enableChunkIndex,
        pinMetadata,
        enableCache};
  }

  static IndexEncodingParam trivialZstd(
      bool enableChunkIndex = false,
      bool pinMetadata = false,
      bool enableCache = false) {
    return IndexEncodingParam{
        std::string("TrivialZstd") + (enableChunkIndex ? "_ChunkIndex" : "") +
            (pinMetadata ? "_PinMetadata" : "") + (enableCache ? "_Cache" : ""),
        EncodingType::Trivial,
        CompressionType::Zstd,
        SortOrder{.ascending = true},
        std::nullopt,
        enableChunkIndex,
        pinMetadata,
        enableCache};
  }

  static IndexEncodingParam prefixDesc(
      std::optional<uint32_t> prefixRestartInterval = std::nullopt,
      bool enableChunkIndex = false,
      bool pinMetadata = false,
      bool enableCache = false) {
    return IndexEncodingParam{
        makePrefixEncodingName("PrefixDesc", prefixRestartInterval) +
            (enableChunkIndex ? "_ChunkIndex" : "") +
            (pinMetadata ? "_PinMetadata" : "") + (enableCache ? "_Cache" : ""),
        EncodingType::Prefix,
        CompressionType::Uncompressed,
        SortOrder{.ascending = false},
        prefixRestartInterval,
        enableChunkIndex,
        pinMetadata,
        enableCache};
  }

  static IndexEncodingParam trivialZstdDesc(
      bool enableChunkIndex = false,
      bool pinMetadata = false,
      bool enableCache = false) {
    return IndexEncodingParam{
        std::string("TrivialZstdDesc") +
            (enableChunkIndex ? "_ChunkIndex" : "") +
            (pinMetadata ? "_PinMetadata" : "") + (enableCache ? "_Cache" : ""),
        EncodingType::Trivial,
        CompressionType::Zstd,
        SortOrder{.ascending = false},
        std::nullopt,
        enableChunkIndex,
        pinMetadata,
        enableCache};
  }

  EncodingLayout makeEncodingLayout() const {
    return makeIndexEncodingLayout(
        encodingType, compressionType, prefixRestartInterval);
  }
};

class E2EIndexTestBase : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance({});
    registerSelectiveNimbleReaderFactory();
  }

  void SetUp() override {
    rootPool_ = memory::memoryManager()->addRootPool("E2EIndexTest");
    leafPool_ = rootPool_->addLeafChild("E2EIndexTestLeaf");
    vectorMaker_ = std::make_unique<velox::test::VectorMaker>(leafPool_.get());
    dataIoStats_ = std::make_shared<io::IoStatistics>();
    metadataIoStats_ = std::make_shared<io::IoStatistics>();
    indexIoStats_ = std::make_shared<io::IoStatistics>();
    scanTracker_ =
        std::make_shared<cache::ScanTracker>("testTracker", nullptr, 256 << 10);
    ioExecutor_ = std::make_unique<folly::CPUThreadPoolExecutor>(10);
  }

  void setUpCache() {
    allocator_ = std::make_shared<memory::MallocAllocator>(
        memory::MemoryAllocator::Options{
            .capacity = 512 << 20, .reservationByteLimit = 0});
    cache_ = cache::AsyncDataCache::create(allocator_.get());
  }

  void tearDownCache() {
    ioExecutor_.reset();
    if (cache_ != nullptr) {
      cache_->shutdown();
    }
    cache_.reset();
    allocator_.reset();
  }

  void TearDown() override {
    tearDownCache();
    vectorMaker_.reset();
    leafPool_.reset();
    rootPool_.reset();
  }

  // Recursively adds child specs for nested types.
  void addChildSpecs(ScanSpec* spec, const TypePtr& type) {
    switch (type->kind()) {
      case TypeKind::ROW: {
        auto rowType = std::dynamic_pointer_cast<const velox::RowType>(type);
        for (size_t i = 0; i < rowType->size(); ++i) {
          auto* childSpec = spec->addField(
              rowType->nameOf(i), static_cast<column_index_t>(i));
          addChildSpecs(childSpec, rowType->childAt(i));
        }
        break;
      }
      case TypeKind::ARRAY: {
        auto* childSpec = spec->addField(ScanSpec::kArrayElementsFieldName, 0);
        addChildSpecs(childSpec, type->childAt(0));
        break;
      }
      case TypeKind::MAP: {
        auto* keySpec = spec->addField(ScanSpec::kMapKeysFieldName, 0);
        addChildSpecs(keySpec, type->childAt(0));
        auto* valueSpec = spec->addField(ScanSpec::kMapValuesFieldName, 1);
        addChildSpecs(valueSpec, type->childAt(1));
        break;
      }
      default:
        // Leaf types (primitives) don't need child specs.
        break;
    }
  }

  // Creates a ScanSpec with the given filters.
  std::unique_ptr<ScanSpec> createScanSpec(
      const RowTypePtr& rowType,
      const std::unordered_map<std::string, std::unique_ptr<Filter>>& filters) {
    auto scanSpec = std::make_unique<ScanSpec>("root");
    for (size_t i = 0; i < rowType->size(); ++i) {
      auto* childSpec = scanSpec->addField(
          rowType->nameOf(i), static_cast<column_index_t>(i));
      auto it = filters.find(rowType->nameOf(i));
      if (it != filters.end()) {
        childSpec->setFilter(it->second->clone());
      }
      // Recursively add child specs for nested types.
      addChildSpecs(childSpec, rowType->childAt(i));
    }
    return scanSpec;
  }

  // Writes data to an in-memory file with the given index columns.
  // indexColumns must not be empty.
  // Uses small stripe size (16KB) and small chunk size (4KB) to generate
  // multiple stripes and write groups for better test coverage.
  void writeData(
      const std::vector<RowVectorPtr>& batches,
      const std::vector<std::string>& indexColumns,
      std::optional<EncodingLayout> encodingLayout = std::nullopt,
      SortOrder sortOrder = SortOrder{.ascending = true},
      bool noDuplicateKey = true,
      bool enableChunkIndex = false) {
    ASSERT_FALSE(indexColumns.empty()) << "indexColumns must not be empty";

    sinkData_.clear();
    auto writeFile = std::make_unique<InMemoryWriteFile>(&sinkData_);

    WriterOptions options;
    options.enableChunking = true;
    options.enableChunkIndex = enableChunkIndex;
    auto clusterIndexConfig =
        ClusterIndexConfigBuilder{}
            .withKeyColumns(indexColumns)
            .withSortOrders(
                std::vector<SortOrder>(indexColumns.size(), sortOrder))
            .withEnforceKeyOrder(true)
            .withNoDuplicateKey(noDuplicateKey);
    if (encodingLayout.has_value()) {
      clusterIndexConfig.withEncodingLayout(std::move(encodingLayout).value());
    }
    options.clusterIndexConfig = clusterIndexConfig.build();

    // Use small stripe and chunk sizes to generate multiple stripes and write
    // groups for better index test coverage.
    constexpr uint64_t kSmallStripeSize = 16 << 10; // 16KB
    constexpr uint64_t kSmallChunkSize = 4 << 10; // 4KB
    options.flushPolicyFactory = [=]() {
      return std::make_unique<LambdaFlushPolicy>(
          [](const StripeProgress& progress) {
            return progress.stripeRawSize >= kSmallStripeSize;
          },
          [](const StripeProgress& progress) {
            return progress.stripeRawSize >= kSmallChunkSize;
          });
    };
    // Set minimum stream chunk size to allow small chunks.
    options.minStreamChunkRawSize = kSmallChunkSize;

    auto rowType = asRowType(batches[0]->type());
    Writer writer(
        rowType, std::move(writeFile), *rootPool_, std::move(options));
    for (const auto& batch : batches) {
      writer.write(batch);
    }
    writer.close();
  }

  // Creates a reader for the written data with optional random skip.
  virtual std::unique_ptr<Reader> createReader(
      double sampleRate = 1.0,
      uint32_t randomSeed = 0) {
    std::shared_ptr<random::RandomSkipTracker> randomSkip;
    if (sampleRate < 1.0) {
      random::setSeed(randomSeed);
      randomSkip = std::make_shared<random::RandomSkipTracker>(sampleRate);
    }
    return createReader(std::move(randomSkip));
  }

  // Creates a reader for the written data that samples with 'randomSkip', if
  // set.
  std::unique_ptr<Reader> createReader(
      std::shared_ptr<random::RandomSkipTracker> randomSkip) {
    auto readFile =
        std::make_shared<InMemoryReadFile>(std::string_view(sinkData_));
    dwio::common::ReaderOptions readerOptions(leafPool_.get());
    readerOptions.setDataIoStats(dataIoStats_);
    readerOptions.setMetadataIoStats(metadataIoStats_);
    readerOptions.setIndexIoStats(indexIoStats_);
    readerOptions.setFileFormat(FileFormat::NIMBLE);
    readerOptions.setLoadClusterIndex(true);
    setUpReaderOptions(readerOptions);
    readerOptions.setRandomSkip(std::move(randomSkip));

    std::unique_ptr<BufferedInput> input;
    auto& ids = fileIds();
    const auto readerId = readerIdCounter_++;
    StringIdLease fileId(ids, fmt::format("testFile_{}", readerId));
    StringIdLease groupId(ids, fmt::format("testGroup_{}", readerId));
    io::ReaderOptions ioReaderOpts(&readerOptions.memoryPool());
    ioReaderOpts.setDataIoStats(dataIoStats_);
    ioReaderOpts.setMetadataIoStats(metadataIoStats_);
    if (cache_ != nullptr) {
      input = std::make_unique<CachedBufferedInput>(
          readFile,
          MetricsLog::voidLog(),
          std::move(fileId),
          cache_.get(),
          scanTracker_,
          std::move(groupId),
          dataIoStats_,
          nullptr,
          ioExecutor_.get(),
          ioReaderOpts,
          FileIoContext{.pool = &ioReaderOpts.memoryPool()});
    } else {
      input = std::make_unique<DirectBufferedInput>(
          readFile,
          MetricsLog::voidLog(),
          std::move(fileId),
          scanTracker_,
          std::move(groupId),
          dataIoStats_,
          nullptr,
          ioExecutor_.get(),
          ioReaderOpts,
          FileIoContext{.pool = &ioReaderOpts.memoryPool()});
    }
    auto factory = getReaderFactory(FileFormat::NIMBLE);
    return factory->createReader(std::move(input), readerOptions);
  }

  // Override to customize reader options (e.g., pinMetadata).
  virtual void setUpReaderOptions(dwio::common::ReaderOptions& /*opts*/) {}

  // Reads all rows with the given filters and optionally disables index.
  std::vector<RowVectorPtr> readWithFilters(
      Reader& reader,
      const RowTypePtr& requestedType,
      const std::unordered_map<std::string, std::unique_ptr<Filter>>& filters,
      bool indexEnabled,
      int64_t& numIndexFilterConversions,
      std::optional<SplitRowRange> splitRowRange = std::nullopt) {
    RowReaderOptions rowReaderOptions;
    rowReaderOptions.setRequestedType(requestedType);
    rowReaderOptions.setSplitRowRange(splitRowRange);

    // Clone filters because createScanSpec modifies them.
    std::unordered_map<std::string, std::unique_ptr<Filter>> filtersCopy;
    for (const auto& [name, filter] : filters) {
      filtersCopy[name] = filter->clone();
    }
    auto scanSpec = createScanSpec(requestedType, filtersCopy);
    rowReaderOptions.setScanSpec(std::move(scanSpec));

    // Set index enabled option.
    rowReaderOptions.setIndexEnabled(indexEnabled);

    // Set up a stat writer to capture runtime stats.
    ConcurrentRuntimeStatWriter statWriter;
    RuntimeStatWriterScopeGuard guard(&statWriter);

    auto rowReader = reader.createRowReader(rowReaderOptions);

    std::vector<RowVectorPtr> results;
    VectorPtr result = BaseVector::create(requestedType, 1, leafPool_.get());
    while (rowReader->next(1'000, result) > 0) {
      // Materialize lazy loaded vectors before storing the result.
      result->loadedVector();
      results.push_back(std::dynamic_pointer_cast<RowVector>(result));
    }

    // Get the number of index filter conversions from runtime stats captured
    // by our writer.
    const auto stats = statWriter.runtimeStats();
    const auto it =
        stats.find(std::string(RowReader::kNumIndexFilterConversions));
    numIndexFilterConversions = it != stats.end() ? it->second.sum : 0;

    return results;
  }

  struct ChunkStatsReadResult {
    std::vector<RowVectorPtr> rows;
    RuntimeStats stats;
    int64_t numStripeLoads{0};
  };

  void writeChunkStatsData(
      const std::vector<RowVectorPtr>& batches,
      bool enableChunkStats = true,
      uint32_t maxChunkStringStatSize =
          ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
      uint64_t minStreamChunkRawSize = 0,
      uint32_t batchesPerStripe = 0,
      ChunkStatsVersion chunkStatsVersion = ChunkStatsVersion::kV2,
      const std::vector<std::string>& indexColumns = {},
      bool enableStreamDeduplication = false) {
    sinkData_.clear();
    auto writeFile = std::make_unique<InMemoryWriteFile>(&sinkData_);
    auto batchesInStripe = std::make_shared<uint32_t>(0);
    Writer writer(
        asRowType(batches.front()->type()),
        std::move(writeFile),
        *rootPool_,
        {
            .enableChunkStats = enableChunkStats,
            .chunkStatsVersion = chunkStatsVersion,
            .chunkStatsMinAvgChunks = 0,
            .maxChunkStringStatSize = maxChunkStringStatSize,
            .clusterIndexConfig = indexColumns.empty()
                ? nullptr
                : ClusterIndexConfigBuilder{}
                      .withKeyColumns(indexColumns)
                      .withSortOrders(
                          std::vector<SortOrder>(
                              indexColumns.size(),
                              SortOrder{.ascending = true}))
                      .withEnforceKeyOrder(true)
                      .build(),
            .minStreamChunkRawSize = minStreamChunkRawSize,
            .flushPolicyFactory =
                [batchesInStripe, batchesPerStripe]() {
                  return std::make_unique<LambdaFlushPolicy>(
                      [batchesInStripe,
                       batchesPerStripe](const StripeProgress&) {
                        if (batchesPerStripe == 0 ||
                            ++*batchesInStripe < batchesPerStripe) {
                          return false;
                        }
                        *batchesInStripe = 0;
                        return true;
                      },
                      [](const StripeProgress&) { return true; });
                },
            .enableChunking = true,
            .enableStreamDeduplication = enableStreamDeduplication,
        });
    for (const auto& batch : batches) {
      writer.write(batch);
    }
    writer.close();
  }

  ChunkStatsReadResult readChunkStatsData(
      const RowTypePtr& rowType,
      const std::unordered_map<std::string, std::unique_ptr<Filter>>& filters,
      double sampleRate = 1.0,
      uint32_t randomSeed = 0,
      bool lazyColumnIo = false,
      bool indexEnabled = false,
      std::optional<SplitRowRange> splitRowRange = std::nullopt,
      std::optional<std::pair<uint64_t, uint64_t>> byteRange = std::nullopt) {
    auto reader = createReader(sampleRate, randomSeed);
    RowReaderOptions rowReaderOptions;
    if (byteRange.has_value()) {
      rowReaderOptions.range(byteRange->first, byteRange->second);
    }
    rowReaderOptions.setRequestedType(rowType);
    rowReaderOptions.setScanSpec(createScanSpec(rowType, filters));
    rowReaderOptions.setLazyColumnIo(lazyColumnIo);
    rowReaderOptions.setIndexEnabled(indexEnabled);
    rowReaderOptions.setSplitRowRange(splitRowRange);
    ConcurrentRuntimeStatWriter statWriter;
    RuntimeStatWriterScopeGuard guard(&statWriter);
    auto rowReader = reader->createRowReader(rowReaderOptions);

    ChunkStatsReadResult readResult;
    VectorPtr result = BaseVector::create(rowType, 1, leafPool_.get());
    while (rowReader->next(1'000, result) > 0) {
      result->loadedVector();
      readResult.rows.push_back(std::dynamic_pointer_cast<RowVector>(result));
    }
    rowReader->updateRuntimeStats(readResult.stats);
    const auto runtimeStats = statWriter.runtimeStats();
    const auto it = runtimeStats.find(std::string(RowReader::kNumStripeLoads));
    readResult.numStripeLoads = it != runtimeStats.end() ? it->second.sum : 0;
    return readResult;
  }

  static std::vector<int64_t> bigintValues(
      const std::vector<RowVectorPtr>& batches,
      const std::string& column) {
    std::vector<int64_t> values;
    for (const auto& batch : batches) {
      auto* flat = batch->childAt(column)->asFlatVector<int64_t>();
      for (vector_size_t i = 0; i < batch->size(); ++i) {
        values.push_back(flat->valueAt(i));
      }
    }
    return values;
  }

  static size_t countRows(const std::vector<RowVectorPtr>& batches) {
    size_t numRows{0};
    for (const auto& batch : batches) {
      numRows += batch->size();
    }
    return numRows;
  }

  // Compares two sets of results for equality.
  void verifyResultsEqual(
      const std::vector<RowVectorPtr>& withIndex,
      const std::vector<RowVectorPtr>& withoutIndex) {
    // Flatten both results into single vectors for comparison.
    std::vector<VectorPtr> withIndexFlat;
    std::vector<VectorPtr> withoutIndexFlat;

    size_t totalRowsWithIndex = 0;
    size_t totalRowsWithoutIndex = 0;

    for (const auto& batch : withIndex) {
      totalRowsWithIndex += batch->size();
      withIndexFlat.push_back(batch);
    }
    for (const auto& batch : withoutIndex) {
      totalRowsWithoutIndex += batch->size();
      withoutIndexFlat.push_back(batch);
    }

    ASSERT_EQ(totalRowsWithIndex, totalRowsWithoutIndex)
        << "Row count mismatch: with index = " << totalRowsWithIndex
        << ", without index = " << totalRowsWithoutIndex;

    // Compare row by row.
    size_t idxWithIndex = 0;
    size_t rowWithIndex = 0;
    size_t idxWithoutIndex = 0;
    size_t rowWithoutIndex = 0;

    for (size_t i = 0; i < totalRowsWithIndex; ++i) {
      // Advance to next batch if needed.
      while (rowWithIndex >= withIndex[idxWithIndex]->size()) {
        rowWithIndex = 0;
        ++idxWithIndex;
      }
      while (rowWithoutIndex >= withoutIndex[idxWithoutIndex]->size()) {
        rowWithoutIndex = 0;
        ++idxWithoutIndex;
      }

      const auto& batchWithIndex = withIndex[idxWithIndex];
      const auto& batchWithoutIndex = withoutIndex[idxWithoutIndex];

      ASSERT_TRUE(batchWithIndex->equalValueAt(
          batchWithoutIndex.get(), rowWithIndex, rowWithoutIndex))
          << "Row " << i << " differs between with-index and without-index";

      ++rowWithIndex;
      ++rowWithoutIndex;
    }
  }

  // Generates sorted key column data.
  template <typename T>
  VectorPtr makeSortedFlatVector(size_t size, T startValue, T step) {
    std::vector<T> values(size);
    for (size_t i = 0; i < size; ++i) {
      values[i] = startValue + static_cast<T>(i) * step;
    }
    return vectorMaker_->flatVector(values);
  }

  // Generates a complex column using VectorFuzzer.
  VectorPtr
  makeFuzzedComplexVector(const TypePtr& type, size_t size, size_t seed = 0) {
    VectorFuzzer::Options options;
    options.vectorSize = size;
    options.nullRatio = 0.1;
    VectorFuzzer fuzzer(options, leafPool_.get(), seed);
    return fuzzer.fuzz(type);
  }

  std::shared_ptr<memory::MemoryPool> rootPool_;
  std::shared_ptr<memory::MemoryPool> leafPool_;
  std::unique_ptr<velox::test::VectorMaker> vectorMaker_;
  std::string sinkData_;
  uint32_t readerIdCounter_{0};

  // Cache infrastructure (only initialized when enableCache is true).
  std::shared_ptr<memory::MallocAllocator> allocator_;
  std::shared_ptr<cache::AsyncDataCache> cache_;
  std::shared_ptr<io::IoStatistics> dataIoStats_;
  std::shared_ptr<io::IoStatistics> metadataIoStats_;
  std::shared_ptr<io::IoStatistics> indexIoStats_;
  std::shared_ptr<cache::ScanTracker> scanTracker_;
  std::unique_ptr<folly::CPUThreadPoolExecutor> ioExecutor_;
};

class E2EIndexTest : public E2EIndexTestBase,
                     public ::testing::WithParamInterface<IndexEncodingParam> {
 protected:
  void SetUp() override {
    E2EIndexTestBase::SetUp();
    if (GetParam().enableCache) {
      setUpCache();
    }
  }

  void setUpReaderOptions(dwio::common::ReaderOptions& opts) override {
    opts.setPinMetadata(GetParam().pinMetadata);
  }

  // Returns the encoding layout from the test parameter.
  EncodingLayout getEncodingLayout() const {
    return GetParam().makeEncodingLayout();
  }

  // Returns true if the sort order is ascending.
  bool isAscending() const {
    return GetParam().sortOrder.ascending;
  }

  // Generates sorted key column data based on the test parameter's sort order.
  template <typename T>
  VectorPtr makeSortedFlatVector(size_t size, T startValue, T step) {
    std::vector<T> values(size);
    if (isAscending()) {
      for (size_t i = 0; i < size; ++i) {
        values[i] = startValue + static_cast<T>(i) * step;
      }
    } else {
      // For descending order, generate values in reverse.
      for (size_t i = 0; i < size; ++i) {
        values[i] = startValue + static_cast<T>(size - 1 - i) * step;
      }
    }
    return vectorMaker_->flatVector(values);
  }

  // Generates sorted key data using the test parameter's sort order.
  // Uses the shared generateStrictSortedVector() or generateSortedVector()
  // utility from E2EFilterTestBase.
  // keyType: The type of the key column (BIGINT, DOUBLE, REAL, TIMESTAMP,
  //          VARCHAR)
  // numRows: Total number of rows to generate
  // rowsPerBatch: Number of rows per batch
  // startValue: The starting value for the monotonically increasing sequence
  // withDuplicates: If true, generates 1-3 random duplicates for each key
  std::vector<RowVectorPtr> generateKeyData(
      const TypePtr& keyType,
      size_t numRows,
      size_t rowsPerBatch,
      int64_t startValue = 0,
      bool withDuplicates = false) {
    const bool ascending = isAscending();
    std::vector<RowVectorPtr> batches;
    const size_t numBatches = numRows / rowsPerBatch;

    for (size_t batchIdx = 0; batchIdx < numBatches; ++batchIdx) {
      const size_t globalRowOffset = batchIdx * rowsPerBatch;
      VectorPtr keyVector;
      if (withDuplicates) {
        keyVector = dwio::common::E2EFilterTestBase::generateSortedVector(
            keyType,
            rowsPerBatch,
            globalRowOffset,
            startValue,
            numRows,
            ascending,
            leafPool_.get());
      } else {
        keyVector = dwio::common::E2EFilterTestBase::generateStrictSortedVector(
            keyType,
            rowsPerBatch,
            globalRowOffset,
            startValue,
            numRows,
            ascending,
            leafPool_.get());
      }
      auto dataVector = makeFuzzedComplexVector(
          ARRAY(INTEGER()), rowsPerBatch, batchIdx * 12345);
      auto nestedVector = makeFuzzedComplexVector(
          ROW({{"nested", MAP(INTEGER(), VARCHAR())}}),
          rowsPerBatch,
          batchIdx * 54321);
      batches.push_back(vectorMaker_->rowVector(
          {"key", "data", "nested"}, {keyVector, dataVector, nestedVector}));
    }
    return batches;
  }

  // Writes data using the test parameter's encoding layout and sort order.
  void writeDataWithParam(
      const std::vector<RowVectorPtr>& batches,
      const std::vector<std::string>& indexColumns,
      bool noDuplicateKey = true) {
    writeData(
        batches,
        indexColumns,
        getEncodingLayout(),
        GetParam().sortOrder,
        noDuplicateKey,
        GetParam().enableChunkIndex);
  }
};

TEST_F(E2EIndexTestBase, v2ChunkStatsPruneSupportedTypesAndNulls) {
  const auto rowType = ROW(
      {{"integer", BIGINT()}, {"boolean", BOOLEAN()}, {"string", VARCHAR()}});
  std::vector<RowVectorPtr> batches{
      vectorMaker_->rowVector(
          {"integer", "boolean", "string"},
          {vectorMaker_->flatVector<int64_t>({0, 1, 2, 3}),
           vectorMaker_->flatVector<bool>({false, false, false, false}),
           vectorMaker_->flatVector<StringView>({"", "a", "b", "c"})}),
      vectorMaker_->rowVector(
          {"integer", "boolean", "string"},
          {vectorMaker_->flatVector<int64_t>({100, 101, 102, 103}),
           vectorMaker_->flatVector<bool>({true, true, true, true}),
           vectorMaker_->flatVector<StringView>({"m", "n", "o", "p"})}),
  };
  auto nullIntegers = vectorMaker_->flatVector<int64_t>({0, 0, 0, 0});
  auto nullBooleans =
      vectorMaker_->flatVector<bool>({false, false, false, false});
  auto nullStrings = vectorMaker_->flatVector<StringView>({"", "", "", ""});
  for (vector_size_t row = 0; row < 4; ++row) {
    nullIntegers->setNull(row, true);
    nullBooleans->setNull(row, true);
    nullStrings->setNull(row, true);
  }
  batches.push_back(vectorMaker_->rowVector(
      {"integer", "boolean", "string"},
      {nullIntegers, nullBooleans, nullStrings}));
  writeChunkStatsData(batches);
  const auto onlyM = vectorMaker_->rowVector(
      {"integer", "boolean", "string"},
      {vectorMaker_->flatVector<int64_t>({100}),
       vectorMaker_->flatVector<bool>({true}),
       vectorMaker_->flatVector<StringView>({"m"})});

  const auto verifyRead = [&](std::string column,
                              std::unique_ptr<Filter> filter,
                              std::vector<RowVectorPtr> expectedRows,
                              int64_t expectedSkippedRows) {
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters.emplace(std::move(column), std::move(filter));
    const auto result = readChunkStatsData(rowType, filters);
    verifyResultsEqual(result.rows, expectedRows);
    EXPECT_EQ(result.stats.chunkSkippedRows, expectedSkippedRows);
    EXPECT_EQ(result.stats.processedRows, 12);
  };

  verifyRead(
      "integer",
      std::make_unique<BigintRange>(100, 103, false),
      {batches[1]},
      8);
  verifyRead(
      "boolean", std::make_unique<BoolValue>(true, false), {batches[1]}, 8);
  verifyRead(
      "string",
      std::make_unique<BytesValues>(
          std::vector<std::string>{"m"}, /*nullAllowed=*/false),
      {onlyM},
      8);
  verifyRead("integer", std::make_unique<IsNull>(), {batches[2]}, 8);
  verifyRead(
      "integer", std::make_unique<IsNotNull>(), {batches[0], batches[1]}, 4);
}

TEST_F(E2EIndexTestBase, v1ChunkStatsDoNotPrune) {
  const auto rowType = ROW("value", BIGINT());
  std::vector<RowVectorPtr> batches{
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({0, 1, 2, 3})}),
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({100, 101, 102, 103})}),
  };
  writeChunkStatsData(
      batches,
      /*enableChunkStats=*/true,
      ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
      /*minStreamChunkRawSize=*/0,
      /*batchesPerStripe=*/0,
      ChunkStatsVersion::kV1);

  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["value"] = std::make_unique<BigintRange>(100, 103, false);
  const auto result = readChunkStatsData(rowType, filters);

  verifyResultsEqual(result.rows, {batches[1]});
  EXPECT_EQ(result.stats.chunkSkippedRows, 0);
  EXPECT_EQ(result.stats.processedRows, 8);
}

TEST_F(E2EIndexTestBase, v2ChunkStatsSkipPrunedStripeBeforeLoad) {
  const auto rowType = ROW("value", BIGINT());
  std::vector<RowVectorPtr> batches{
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({0, 1, 2, 3})}),
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({100, 101, 102, 103})}),
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({200, 201, 202, 203})}),
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({300, 301, 302, 303})}),
  };
  writeChunkStatsData(
      batches,
      /*enableChunkStats=*/true,
      ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
      /*minStreamChunkRawSize=*/0,
      /*batchesPerStripe=*/2);

  // Every chunk of the first stripe is below the filter range.
  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["value"] = std::make_unique<BigintRange>(200, 303, false);
  const auto result = readChunkStatsData(rowType, filters);

  verifyResultsEqual(result.rows, {batches[2], batches[3]});
  EXPECT_EQ(result.numStripeLoads, 1);
  EXPECT_EQ(result.stats.skippedStrides, 1);
  EXPECT_EQ(result.stats.chunkSkippedRows, 8);
  EXPECT_EQ(result.stats.processedRows, 16);
}

TEST_F(E2EIndexTestBase, v2ChunkStatsSkipMiddleAndLastStripesWithLazyColumnIo) {
  const auto rowType = ROW({"value", "payload"}, BIGINT());
  std::vector<RowVectorPtr> batches;
  batches.reserve(4);
  for (int64_t stripe = 0; stripe < 4; ++stripe) {
    batches.push_back(vectorMaker_->rowVector(
        {"value", "payload"},
        {vectorMaker_->flatVector<int64_t>(
             4, [stripe](auto row) { return stripe * 100 + row; }),
         vectorMaker_->flatVector<int64_t>(
             4, [stripe](auto row) { return stripe * 10 + row; })}));
  }
  writeChunkStatsData(
      batches,
      /*enableChunkStats=*/true,
      ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
      /*minStreamChunkRawSize=*/0,
      /*batchesPerStripe=*/1);

  // The second and last stripes match neither range. Each is skipped while the
  // previous stripe's reader, which reads 'payload' lazily, is still alive.
  std::vector<std::unique_ptr<BigintRange>> ranges;
  ranges.push_back(std::make_unique<BigintRange>(0, 3, false));
  ranges.push_back(std::make_unique<BigintRange>(200, 203, false));
  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["value"] =
      std::make_unique<BigintMultiRange>(std::move(ranges), false);
  const auto result = readChunkStatsData(
      rowType,
      filters,
      /*sampleRate=*/1.0,
      /*randomSeed=*/0,
      /*lazyColumnIo=*/true);

  verifyResultsEqual(result.rows, {batches[0], batches[2]});
  EXPECT_EQ(result.numStripeLoads, 2);
  EXPECT_EQ(result.stats.skippedStrides, 2);
  EXPECT_EQ(result.stats.chunkSkippedRows, 8);
  EXPECT_EQ(result.stats.processedRows, 16);
}

TEST_F(E2EIndexTestBase, v2ChunkStatsSkipLoadedStripeAfterDynamicFilter) {
  const auto rowType = ROW("value", BIGINT());
  writeChunkStatsData({vectorMaker_->rowVector(
      {"value"}, {vectorMaker_->flatVector<int64_t>({0, 1, 2, 3})})});

  auto scanSpec = std::make_shared<ScanSpec>("root");
  auto* valueSpec = scanSpec->addField("value", 0);
  auto reader = createReader();
  RowReaderOptions rowReaderOptions;
  rowReaderOptions.setRequestedType(rowType);
  rowReaderOptions.setScanSpec(scanSpec);
  ConcurrentRuntimeStatWriter statWriter;
  RuntimeStatWriterScopeGuard guard(&statWriter);
  auto rowReader = reader->createRowReader(rowReaderOptions);

  // The stripe is loaded before a filter that rules it out arrives.
  EXPECT_EQ(rowReader->nextRowNumber(), 0);
  valueSpec->setFilter(std::make_unique<BigintRange>(100, 103, false));
  rowReader->resetFilterCaches();
  EXPECT_EQ(rowReader->nextRowNumber(), RowReader::kAtEnd);

  RuntimeStats stats;
  rowReader->updateRuntimeStats(stats);
  EXPECT_EQ(
      statWriter.runtimeStats().at(std::string(RowReader::kNumStripeLoads)).sum,
      1);
  EXPECT_EQ(stats.skippedStrides, 1);
  EXPECT_EQ(stats.chunkSkippedRows, 4);
  EXPECT_EQ(stats.processedRows, 4);
}

TEST_F(E2EIndexTestBase, v2ChunkStatsSkipStripeInsideIndexBounds) {
  const auto rowType = ROW({"key", "value"}, BIGINT());
  // Three stripes of two 4-row chunks; each value below fills one chunk.
  const std::vector<int64_t> chunkValues{0, 1'000, 0, 0, 1'000, 0};
  std::vector<RowVectorPtr> batches;
  batches.reserve(chunkValues.size());
  for (size_t chunk = 0; chunk < chunkValues.size(); ++chunk) {
    const auto firstKey = static_cast<int64_t>(chunk * 4);
    const auto value = chunkValues[chunk];
    batches.push_back(vectorMaker_->rowVector(
        {"key", "value"},
        {vectorMaker_->flatVector<int64_t>(
             4, [firstKey](auto row) { return firstKey + row; }),
         vectorMaker_->flatVector<int64_t>(
             4, [value](auto /*row*/) { return value; })}));
  }
  writeChunkStatsData(
      batches,
      /*enableChunkStats=*/true,
      ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
      /*minStreamChunkRawSize=*/0,
      /*batchesPerStripe=*/2,
      ChunkStatsVersion::kV2,
      /*indexColumns=*/{"key"});

  // The index bounds keep rows 4-19. The middle stripe has no matching value,
  // so it is skipped before it loads.
  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["key"] = std::make_unique<BigintRange>(4, 19, false);
  filters["value"] = std::make_unique<BigintRange>(1'000, 1'000, false);
  const auto result = readChunkStatsData(
      rowType,
      filters,
      /*sampleRate=*/1.0,
      /*randomSeed=*/0,
      /*lazyColumnIo=*/false,
      /*indexEnabled=*/true);

  verifyResultsEqual(result.rows, {batches[1], batches[4]});
  EXPECT_EQ(result.numStripeLoads, 2);
  EXPECT_EQ(result.stats.skippedStrides, 1);
  EXPECT_EQ(result.stats.chunkSkippedRows, 8);
  EXPECT_EQ(result.stats.processedRows, 16);
}

TEST_F(E2EIndexTestBase, v2ChunkStatsPruneFloatingPointTypes) {
  const auto rowType = ROW({{"real", REAL()}, {"double", DOUBLE()}});
  std::vector<RowVectorPtr> batches{
      vectorMaker_->rowVector(
          {"real", "double"},
          {vectorMaker_->flatVector<float>({0, 1, 2, 3}),
           vectorMaker_->flatVector<double>({0, 1, 2, 3})}),
      vectorMaker_->rowVector(
          {"real", "double"},
          {vectorMaker_->flatVector<float>({100, 101, 102, 103}),
           vectorMaker_->flatVector<double>({100, 101, 102, 103})}),
      vectorMaker_->rowVector(
          {"real", "double"},
          {vectorMaker_->flatVector<float>({200, 201, 202, 203}),
           vectorMaker_->flatVector<double>({200, 201, 202, 203})}),
  };
  writeChunkStatsData(batches);

  const auto verifyRead = [&](std::string column,
                              std::unique_ptr<Filter> filter) {
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters.emplace(std::move(column), std::move(filter));
    const auto result = readChunkStatsData(rowType, filters);
    verifyResultsEqual(result.rows, {batches[1]});
    EXPECT_EQ(result.stats.chunkSkippedRows, 8);
    EXPECT_EQ(result.stats.processedRows, 12);
  };

  verifyRead(
      "real",
      std::make_unique<FloatRange>(
          100,
          /*lowerUnbounded=*/false,
          /*lowerExclusive=*/false,
          103,
          /*upperUnbounded=*/false,
          /*upperExclusive=*/false,
          /*nullAllowed=*/false));
  verifyRead(
      "double",
      std::make_unique<DoubleRange>(
          100,
          /*lowerUnbounded=*/false,
          /*lowerExclusive=*/false,
          103,
          /*upperUnbounded=*/false,
          /*upperExclusive=*/false,
          /*nullAllowed=*/false));
}

TEST_F(E2EIndexTestBase, v2ChunkStatsMergeRangesAcrossColumns) {
  const auto rowType = ROW({"first", "second"}, BIGINT());
  std::vector<RowVectorPtr> batches{
      vectorMaker_->rowVector(
          {"first", "second"},
          {vectorMaker_->flatVector<int64_t>({0, 1, 2, 3}),
           vectorMaker_->flatVector<int64_t>({200, 201, 202, 203})}),
      vectorMaker_->rowVector(
          {"first", "second"},
          {vectorMaker_->flatVector<int64_t>({100, 101, 102, 103}),
           vectorMaker_->flatVector<int64_t>({0, 1, 2, 3})}),
      vectorMaker_->rowVector(
          {"first", "second"},
          {vectorMaker_->flatVector<int64_t>({200, 201, 202, 203}),
           vectorMaker_->flatVector<int64_t>({200, 201, 202, 203})}),
  };
  writeChunkStatsData(batches);

  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["first"] = std::make_unique<BigintRange>(50, 250, false);
  filters["second"] = std::make_unique<BigintRange>(50, 250, false);
  const auto result = readChunkStatsData(rowType, filters);

  verifyResultsEqual(result.rows, {batches[2]});
  EXPECT_EQ(result.stats.chunkSkippedRows, 8);
  EXPECT_EQ(result.stats.processedRows, 12);
}

// The scan spec names only the last of the file's columns, as a query of a wide
// table names few of its columns.
TEST_F(E2EIndexTestBase, v2ChunkStatsPruneWithPartialScanSpec) {
  const auto fileType = ROW({"first", "second", "value"}, BIGINT());
  std::vector<RowVectorPtr> batches;
  batches.reserve(3);
  for (int64_t batch = 0; batch < 3; ++batch) {
    batches.push_back(vectorMaker_->rowVector(
        {"first", "second", "value"},
        {vectorMaker_->flatVector<int64_t>(
             4, [batch](auto row) { return batch * 10 + row; }),
         vectorMaker_->flatVector<int64_t>(
             4, [batch](auto row) { return batch * 20 + row; }),
         vectorMaker_->flatVector<int64_t>(
             4, [batch](auto row) { return batch * 100 + row; })}));
  }
  writeChunkStatsData(batches);

  const auto scanType = ROW("value", BIGINT());
  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["value"] = std::make_unique<BigintRange>(100, 103, false);
  auto reader = createReader(/*sampleRate=*/1.0, /*randomSeed=*/0);
  RowReaderOptions rowReaderOptions;
  rowReaderOptions.setRequestedType(fileType);
  rowReaderOptions.setScanSpec(createScanSpec(scanType, filters));
  auto rowReader = reader->createRowReader(rowReaderOptions);

  std::vector<RowVectorPtr> rows;
  VectorPtr result = BaseVector::create(scanType, 1, leafPool_.get());
  while (rowReader->next(1'000, result) > 0) {
    result->loadedVector();
    rows.push_back(std::dynamic_pointer_cast<RowVector>(result));
  }
  RuntimeStats stats;
  rowReader->updateRuntimeStats(stats);

  verifyResultsEqual(
      rows, {vectorMaker_->rowVector({"value"}, {batches[1]->childAt(2)})});
  EXPECT_EQ(stats.chunkSkippedRows, 8);
  EXPECT_EQ(stats.processedRows, 12);
}

TEST_F(E2EIndexTestBase, v2ChunkStatsUnalignedChunksAcrossStripes) {
  const auto rowType = ROW({{"narrow", TINYINT()}, {"wide", BIGINT()}});
  std::vector<RowVectorPtr> batches;
  for (int8_t batch = 0; batch < 6; ++batch) {
    const auto firstRow = static_cast<int8_t>(batch * 4);
    const bool matchesWideFilter = batch == 1 || batch == 3 || batch == 5;
    batches.push_back(vectorMaker_->rowVector(
        {"narrow", "wide"},
        {vectorMaker_->flatVector<int8_t>(
             4, [firstRow](auto row) { return firstRow + row; }),
         vectorMaker_->flatVector<int64_t>(4, [matchesWideFilter](auto row) {
           return matchesWideFilter ? row : 100 + row;
         })}));
  }
  writeChunkStatsData(
      batches,
      /*enableChunkStats=*/true,
      ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
      /*minStreamChunkRawSize=*/24,
      /*batchesPerStripe=*/3);

  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["narrow"] = std::make_unique<BigintRange>(4, 19, false);
  filters["wide"] = std::make_unique<BigintRange>(0, 3, false);
  const auto result = readChunkStatsData(rowType, filters);
  const auto expected = vectorMaker_->rowVector(
      {"narrow", "wide"},
      {vectorMaker_->flatVector<int8_t>({4, 5, 6, 7, 12, 13, 14, 15}),
       vectorMaker_->flatVector<int64_t>({0, 1, 2, 3, 0, 1, 2, 3})});

  verifyResultsEqual(result.rows, {expected});
  EXPECT_EQ(result.stats.chunkSkippedRows, 12);
  EXPECT_EQ(result.stats.processedRows, 24);
}

TEST_F(E2EIndexTestBase, v2ChunkStatsRefreshAfterDynamicFilter) {
  const auto rowType = ROW("value", BIGINT());
  std::vector<RowVectorPtr> batches{
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({0, 1, 2, 3})}),
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({100, 101, 102, 103})}),
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({200, 201, 202, 203})}),
  };
  writeChunkStatsData(batches);

  auto scanSpec = std::make_shared<ScanSpec>("root");
  auto* valueSpec = scanSpec->addField("value", 0);
  auto reader = createReader();
  RowReaderOptions rowReaderOptions;
  rowReaderOptions.setRequestedType(rowType);
  rowReaderOptions.setScanSpec(scanSpec);
  auto rowReader = reader->createRowReader(rowReaderOptions);

  std::vector<RowVectorPtr> rows;
  VectorPtr result = BaseVector::create(rowType, 1, leafPool_.get());
  EXPECT_EQ(rowReader->next(2, result), 2);
  result->loadedVector();
  rows.push_back(std::dynamic_pointer_cast<RowVector>(result));
  valueSpec->setFilter(std::make_unique<BigintRange>(200, 203, false));
  rowReader->resetFilterCaches();

  while (rowReader->next(4, result) > 0) {
    result->loadedVector();
    rows.push_back(std::dynamic_pointer_cast<RowVector>(result));
  }
  const auto expected = vectorMaker_->rowVector(
      {"value"},
      {vectorMaker_->flatVector<int64_t>({0, 1, 200, 201, 202, 203})});
  verifyResultsEqual(rows, {expected});
  RuntimeStats stats;
  rowReader->updateRuntimeStats(stats);
  EXPECT_EQ(stats.chunkSkippedRows, 6);
  EXPECT_EQ(stats.processedRows, 12);
}

TEST_F(E2EIndexTestBase, v2ChunkStatsUpdateNextRowNumber) {
  const auto rowType = ROW("value", BIGINT());
  std::vector<RowVectorPtr> batches{
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({0, 1, 2, 3})}),
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({100, 101, 102, 103})}),
      vectorMaker_->rowVector(
          {"value"}, {vectorMaker_->flatVector<int64_t>({200, 201, 202, 203})}),
  };
  writeChunkStatsData(batches);

  {
    auto scanSpec = std::make_shared<ScanSpec>("root");
    scanSpec->addField("value", 0)
        ->setFilter(std::make_unique<BigintRange>(100, 203, false));
    auto reader = createReader();
    RowReaderOptions rowReaderOptions;
    rowReaderOptions.setRequestedType(rowType);
    rowReaderOptions.setScanSpec(scanSpec);
    auto rowReader = reader->createRowReader(rowReaderOptions);

    EXPECT_EQ(rowReader->nextRowNumber(), 4);
    RuntimeStats stats;
    rowReader->updateRuntimeStats(stats);
    EXPECT_EQ(stats.chunkSkippedRows, 4);
    EXPECT_EQ(stats.processedRows, 4);
  }

  {
    auto scanSpec = std::make_shared<ScanSpec>("root");
    std::vector<std::unique_ptr<BigintRange>> ranges;
    ranges.push_back(std::make_unique<BigintRange>(0, 3, false));
    ranges.push_back(std::make_unique<BigintRange>(200, 203, false));
    scanSpec->addField("value", 0)
        ->setFilter(
            std::make_unique<BigintMultiRange>(std::move(ranges), false));
    auto reader = createReader();
    RowReaderOptions rowReaderOptions;
    rowReaderOptions.setRequestedType(rowType);
    rowReaderOptions.setScanSpec(scanSpec);
    auto rowReader = reader->createRowReader(rowReaderOptions);

    VectorPtr result = BaseVector::create(rowType, 1, leafPool_.get());
    EXPECT_EQ(rowReader->next(4, result), 4);
    EXPECT_EQ(rowReader->nextRowNumber(), 8);
  }

  {
    auto scanSpec = std::make_shared<ScanSpec>("root");
    auto* valueSpec = scanSpec->addField("value", 0);
    auto reader = createReader();
    RowReaderOptions rowReaderOptions;
    rowReaderOptions.setRequestedType(rowType);
    rowReaderOptions.setScanSpec(scanSpec);
    auto rowReader = reader->createRowReader(rowReaderOptions);

    EXPECT_EQ(rowReader->nextRowNumber(), 0);
    valueSpec->setFilter(std::make_unique<BigintRange>(200, 203, false));
    rowReader->resetFilterCaches();
    EXPECT_EQ(rowReader->nextRowNumber(), 8);
  }
}

TEST_F(E2EIndexTestBase, v2ChunkStatsPreserveRandomSampling) {
  const auto rowType = ROW("value", BIGINT());
  std::vector<RowVectorPtr> batches;
  batches.reserve(10);
  for (int64_t chunk = 0; chunk < 10; ++chunk) {
    batches.push_back(vectorMaker_->rowVector(
        {"value"}, {vectorMaker_->flatVector<int64_t>(20, [chunk](auto row) {
          return chunk * 100 + row;
        })}));
  }
  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["value"] = std::make_unique<BigintRange>(500, 999, false);

  constexpr double kSampleRate{0.5};
  constexpr uint32_t kRandomSeed{42};
  writeChunkStatsData(batches);
  const auto withStats =
      readChunkStatsData(rowType, filters, kSampleRate, kRandomSeed);
  EXPECT_EQ(withStats.stats.chunkSkippedRows, 0);

  writeChunkStatsData(batches, /*enableChunkStats=*/false);
  const auto withoutStats =
      readChunkStatsData(rowType, filters, kSampleRate, kRandomSeed);
  verifyResultsEqual(withStats.rows, withoutStats.rows);
}

TEST_F(E2EIndexTestBase, v2SingleChunkUsesNullCountsWithoutBounds) {
  const auto rowType = ROW("value", VARCHAR());
  auto values = vectorMaker_->flatVector<StringView>(
      {"oversized-a", "oversized-b", "oversized-c", "oversized-d"});
  writeChunkStatsData(
      {vectorMaker_->rowVector({"value"}, {values})},
      /*enableChunkStats=*/true,
      /*maxChunkStringStatSize=*/3);

  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["value"] = std::make_unique<IsNull>();
  const auto result = readChunkStatsData(rowType, filters);
  EXPECT_EQ(countRows(result.rows), 0);
  EXPECT_EQ(result.stats.chunkSkippedRows, 4);
  EXPECT_EQ(result.stats.processedRows, 4);
}

// Two stripes of 8 rows: [0..3, 100..103] and [200..203, 300..303].
class SplitRowRangeTest : public E2EIndexTestBase {
 protected:
  void SetUp() override {
    E2EIndexTestBase::SetUp();
    for (int64_t base : {0, 100, 200, 300}) {
      batches_.push_back(vectorMaker_->rowVector(
          {"value"},
          {vectorMaker_->flatVector<int64_t>(
              {base, base + 1, base + 2, base + 3})}));
    }
    writeChunkStatsData(
        batches_,
        /*enableChunkStats=*/true,
        ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
        /*minStreamChunkRawSize=*/0,
        /*batchesPerStripe=*/2);
  }

  void TearDown() override {
    batches_.clear();
    E2EIndexTestBase::TearDown();
  }

  ChunkStatsReadResult read(
      SplitRowRange splitRowRange,
      std::unordered_map<std::string, std::unique_ptr<Filter>> filters = {},
      std::optional<std::pair<uint64_t, uint64_t>> byteRange = std::nullopt) {
    return readChunkStatsData(
        rowType_,
        filters,
        /*sampleRate=*/1.0,
        /*randomSeed=*/0,
        /*lazyColumnIo=*/false,
        /*indexEnabled=*/false,
        splitRowRange,
        byteRange);
  }

  const RowTypePtr rowType_ = ROW("value", BIGINT());
  std::vector<RowVectorPtr> batches_;
};

TEST_F(SplitRowRangeTest, readsOnlyRowsInRange) {
  struct TestCase {
    SplitRowRange range;
    std::vector<int64_t> expected;
    int64_t expectedStripeLoads;
  };
  const std::vector<TestCase> testCases = {
      {{3, 7}, {3, 100, 101, 102, 103, 200, 201}, 2},
      {{9, 2}, {201, 202}, 1},
      {{0, 8}, {0, 1, 2, 3, 100, 101, 102, 103}, 1},
      {{14, 100}, {302, 303}, 1},
      {{16, 4}, {}, 0},
      {{5, 0}, {}, 0},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(
        fmt::format(
            "firstRow={}, numRows={}",
            testCase.range.firstRow,
            testCase.range.numRows));
    const auto result = read(testCase.range);
    EXPECT_EQ(bigintValues(result.rows, "value"), testCase.expected);
    EXPECT_EQ(result.numStripeLoads, testCase.expectedStripeLoads);
  }
}

TEST_F(SplitRowRangeTest, adjacentRangesReadEveryRowOnce) {
  std::vector<int64_t> values;
  for (uint64_t firstRow = 0; firstRow < 16; firstRow += 3) {
    const auto result = read({firstRow, 3});
    const auto rangeValues = bigintValues(result.rows, "value");
    values.insert(values.end(), rangeValues.begin(), rangeValues.end());
  }
  EXPECT_EQ(
      values,
      std::vector<int64_t>(
          {0,
           1,
           2,
           3,
           100,
           101,
           102,
           103,
           200,
           201,
           202,
           203,
           300,
           301,
           302,
           303}));
}

TEST_F(SplitRowRangeTest, appliesFiltersInsideRange) {
  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["value"] = std::make_unique<BigintRange>(100, 300, false);
  const auto result = read({2, 8}, std::move(filters));
  EXPECT_EQ(
      bigintValues(result.rows, "value"),
      std::vector<int64_t>({100, 101, 102, 103, 200, 201}));
}

TEST_F(SplitRowRangeTest, batchReaderRejectsRange) {
  auto readFile =
      std::make_shared<InMemoryReadFile>(std::string_view(sinkData_));
  dwio::common::ReaderOptions readerOptions(leafPool_.get());
  readerOptions.setFileFormat(FileFormat::NIMBLE);
  auto reader = velox::nimble::detail::createBatchReader(
      readerOptions, readFile, FileIoContext{});
  RowReaderOptions rowReaderOptions;
  rowReaderOptions.setRequestedType(rowType_);
  rowReaderOptions.setScanSpec(createScanSpec(rowType_, {}));
  rowReaderOptions.setSplitRowRange(SplitRowRange{0, 2});
  VELOX_ASSERT_THROW(
      reader->createRowReader(rowReaderOptions),
      "Split row ranges require the selective Nimble reader");
}

TEST_F(SplitRowRangeTest, countsRowsFromSplitStart) {
  // The first stripe starts at byte 0, so a split starting at byte 1 holds
  // only the second stripe, and a split of byte 0 only the first.
  const std::pair<uint64_t, uint64_t> secondStripe{
      1, std::numeric_limits<uint64_t>::max()};
  const std::pair<uint64_t, uint64_t> firstStripe{0, 1};
  EXPECT_EQ(
      bigintValues(read({}, {}, secondStripe).rows, "value"),
      std::vector<int64_t>({200, 201, 202, 203, 300, 301, 302, 303}));

  struct TestCase {
    std::pair<uint64_t, uint64_t> byteRange;
    SplitRowRange range;
    std::vector<int64_t> expected;
  };
  const std::vector<TestCase> testCases = {
      {secondStripe, {0, 2}, {200, 201}},
      {secondStripe, {6, 100}, {302, 303}},
      {secondStripe, {8, 1}, {}},
      // Stops at the end of the split instead of reading the next stripe.
      {firstStripe, {6, 100}, {102, 103}},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(
        fmt::format(
            "offset={}, firstRow={}, numRows={}",
            testCase.byteRange.first,
            testCase.range.firstRow,
            testCase.range.numRows));
    const auto result = read(testCase.range, {}, testCase.byteRange);
    EXPECT_EQ(bigintValues(result.rows, "value"), testCase.expected);
  }
}

// Sampling a split row range picks the rows that one trial per row of the
// split, in order, picks inside the range. Reading the range twice with one
// sampler also checks the trials for the rows after the range.
TEST_F(SplitRowRangeTest, randomSampling) {
  // Four stripes of 2'500 rows; 'value' is the file row number.
  constexpr int64_t kNumRows = 10'000;
  constexpr int64_t kStripeRows = 2'500;
  std::vector<RowVectorPtr> batches;
  for (int64_t firstRow = 0; firstRow < kNumRows; firstRow += 500) {
    batches.push_back(vectorMaker_->rowVector(
        {"value"},
        {vectorMaker_->flatVector<int64_t>(
            500, [firstRow](auto row) { return firstRow + row; })}));
  }
  writeChunkStatsData(
      batches,
      /*enableChunkStats=*/true,
      ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
      /*minStreamChunkRawSize=*/0,
      /*batchesPerStripe=*/5);

  constexpr auto kAll = std::numeric_limits<uint64_t>::max();
  // The first stripe starts at byte 0, so a split starting at byte 1 holds
  // the last three stripes.
  const std::pair<uint64_t, uint64_t> wholeFile{0, kAll};
  const std::pair<uint64_t, uint64_t> fromSecondStripe{1, kAll};
  struct TestCase {
    std::pair<uint64_t, uint64_t> byteRange;
    int64_t splitStartRow;
    SplitRowRange range;
  };
  const std::vector<TestCase> testCases = {
      {wholeFile, 0, {0, kAll}},
      {wholeFile, 0, {1, 2}},
      {wholeFile, 0, {2'000, 1'000}},
      {wholeFile, 0, {2'600, 2'000}},
      {wholeFile, 0, {3'000, 5'000}},
      {wholeFile, 0, {9'000, kAll}},
      {fromSecondStripe, kStripeRows, {0, 2'500}},
      {fromSecondStripe, kStripeRows, {100, 4'000}},
      {fromSecondStripe, kStripeRows, {6'000, kAll}},
  };
  const std::unordered_map<std::string, std::unique_ptr<Filter>> noFilters;
  for (const auto& testCase : testCases) {
    const auto splitNumRows = kNumRows - testCase.splitStartRow;
    for (const double sampleRate : {0.5, 0.1, 0.001, 0.0002}) {
      for (uint32_t seed = 1; seed <= 20; ++seed) {
        SCOPED_TRACE(
            fmt::format(
                "offset={}, firstRow={}, numRows={}, sampleRate={}, seed={}",
                testCase.byteRange.first,
                testCase.range.firstRow,
                testCase.range.numRows,
                sampleRate,
                seed));
        random::setSeed(seed);
        auto randomSkip =
            std::make_shared<random::RandomSkipTracker>(sampleRate);
        auto reader = createReader(randomSkip);
        dwio::common::Mutation mutation;
        mutation.randomSkip = randomSkip.get();
        std::vector<int64_t> actual;
        for (int pass = 0; pass < 2; ++pass) {
          RowReaderOptions rowReaderOptions;
          rowReaderOptions.range(
              testCase.byteRange.first, testCase.byteRange.second);
          rowReaderOptions.setRequestedType(rowType_);
          rowReaderOptions.setScanSpec(createScanSpec(rowType_, noFilters));
          rowReaderOptions.setSplitRowRange(testCase.range);
          auto rowReader = reader->createRowReader(rowReaderOptions);
          VectorPtr result = BaseVector::create(rowType_, 1, leafPool_.get());
          while (rowReader->next(1'000, result, &mutation) > 0) {
            // Sampled rows can come back wrapped in a dictionary.
            const auto* values = result->as<RowVector>()
                                     ->childAt(0)
                                     ->loadedVector()
                                     ->as<SimpleVector<int64_t>>();
            for (vector_size_t i = 0; i < result->size(); ++i) {
              actual.push_back(values->valueAt(i));
            }
          }
        }

        random::setSeed(seed);
        random::RandomSkipTracker sampler(sampleRate);
        const auto firstRow = static_cast<int64_t>(
            std::min<uint64_t>(testCase.range.firstRow, splitNumRows));
        const auto endRow = firstRow +
            static_cast<int64_t>(std::min<uint64_t>(
                testCase.range.numRows, splitNumRows - firstRow));
        std::vector<int64_t> expected;
        for (int pass = 0; pass < 2; ++pass) {
          for (int64_t row = 0; row < splitNumRows; ++row) {
            if (sampler.testOne() && row >= firstRow && row < endRow) {
              expected.push_back(testCase.splitStartRow + row);
            }
          }
        }
        EXPECT_EQ(actual, expected);
      }
    }
  }
}

// Index bounds on a split that doesn't start at the file's first stripe: the
// split row range counts from the split's first row, the index from the
// file's, and the reader reads their intersection within the split.
TEST_F(E2EIndexTestBase, splitRowRangeWithIndexCountsFromSplitStart) {
  // Three stripes of 8 rows; 'key' is the file row number.
  const auto rowType = ROW("key", BIGINT());
  std::vector<RowVectorPtr> batches;
  for (int64_t firstKey = 0; firstKey < 24; firstKey += 4) {
    batches.push_back(vectorMaker_->rowVector(
        {"key"}, {vectorMaker_->flatVector<int64_t>(4, [firstKey](auto row) {
          return firstKey + row;
        })}));
  }
  writeChunkStatsData(
      batches,
      /*enableChunkStats=*/true,
      ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
      /*minStreamChunkRawSize=*/0,
      /*batchesPerStripe=*/2,
      ChunkStatsVersion::kV2,
      /*indexColumns=*/{"key"});

  // The first stripe starts at byte 0, so a split starting at byte 1 holds
  // the second and third stripes, and a split of byte 0 only the first.
  const std::pair<uint64_t, uint64_t> wholeFile{
      0, std::numeric_limits<uint64_t>::max()};
  const std::pair<uint64_t, uint64_t> fromSecondStripe{
      1, std::numeric_limits<uint64_t>::max()};
  const std::pair<uint64_t, uint64_t> firstStripe{0, 1};

  struct TestCase {
    std::pair<uint64_t, uint64_t> byteRange;
    SplitRowRange range;
    int64_t minKey;
    int64_t maxKey;
    std::vector<int64_t> expected;
    int64_t expectedStripeLoads;
  };
  const std::vector<TestCase> testCases = {
      {wholeFile, {4, 10}, 6, 20, {6, 7, 8, 9, 10, 11, 12, 13}, 2},
      {fromSecondStripe, {2, 6}, 12, 30, {12, 13, 14, 15}, 1},
      {fromSecondStripe, {0, 16}, 0, 9, {8, 9}, 1},
      {fromSecondStripe,
       {3, 10},
       0,
       100,
       {11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
       2},
      // The index range starts where the split row range ends.
      {fromSecondStripe, {0, 4}, 12, 13, {}, 0},
      // The index range is before the split.
      {fromSecondStripe, {0, 16}, 0, 7, {}, 0},
      // Stops at the end of the split although the index range goes on.
      {firstStripe, {4, 100}, 6, 20, {6, 7}, 1},
      // The index range is after the split.
      {firstStripe, {0, 8}, 8, 10, {}, 0},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(
        fmt::format(
            "offset={}, firstRow={}, numRows={}, keys=[{}, {}]",
            testCase.byteRange.first,
            testCase.range.firstRow,
            testCase.range.numRows,
            testCase.minKey,
            testCase.maxKey));
    for (const bool indexEnabled : {true, false}) {
      SCOPED_TRACE(fmt::format("indexEnabled={}", indexEnabled));
      std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
      filters["key"] = std::make_unique<BigintRange>(
          testCase.minKey, testCase.maxKey, false);
      const auto result = readChunkStatsData(
          rowType,
          filters,
          /*sampleRate=*/1.0,
          /*randomSeed=*/0,
          /*lazyColumnIo=*/false,
          indexEnabled,
          testCase.range,
          testCase.byteRange);
      EXPECT_EQ(bigintValues(result.rows, "key"), testCase.expected);
      if (indexEnabled) {
        EXPECT_EQ(result.numStripeLoads, testCase.expectedStripeLoads);
      }
    }
  }
}

// An all-null struct's null stream and an all-false BOOLEAN column have the
// same bytes, so stream deduplication stores them once. The null stream counts
// each false as a null, while the BOOLEAN column has none. Each stream must
// keep its own chunk null counts, or 'b = false' skips every row when the
// struct comes first.
TEST_F(E2EIndexTestBase, v2ChunkStatsDeduplicatedStreamsKeepOwnNullCounts) {
  constexpr vector_size_t kNumRows{100};
  for (const bool structFirst : {true, false}) {
    SCOPED_TRACE(fmt::format("structFirst: {}", structFirst));
    auto structs = vectorMaker_->rowVector(
        {"x"}, {vectorMaker_->flatVector<int64_t>(kNumRows, [](auto row) {
          return row;
        })});
    for (vector_size_t row = 0; row < kNumRows; ++row) {
      structs->setNull(row, true);
    }
    auto booleans =
        vectorMaker_->flatVector<bool>(kNumRows, [](auto) { return false; });
    const auto batch = structFirst
        ? vectorMaker_->rowVector({"s", "b"}, {structs, booleans})
        : vectorMaker_->rowVector({"b", "s"}, {booleans, structs});
    writeChunkStatsData(
        {batch},
        /*enableChunkStats=*/true,
        ChunkStatsWriter::Options::kDefaultMaxChunkStringStatSize,
        /*minStreamChunkRawSize=*/0,
        /*batchesPerStripe=*/0,
        ChunkStatsVersion::kV2,
        /*indexColumns=*/{},
        /*enableStreamDeduplication=*/true);

    auto readFile = std::make_shared<InMemoryReadFile>(sinkData_);
    auto tablet = TabletReader::create(
        readFile,
        leafPool_.get(),
        test::makeTestTabletOptions(leafPool_.get()));
    const auto section =
        tablet->loadOptionalSection(std::string(kSchemaSection));
    ASSERT_TRUE(section.has_value());
    const auto schema =
        SchemaDeserializer::deserialize(section->content().data());
    const auto& root = schema->asRow();
    const uint32_t structColumn = structFirst ? 0 : 1;
    const auto structNulls =
        root.childAt(structColumn)->asRow().nullsDescriptor().offset();
    const auto booleanValues =
        root.childAt(1 - structColumn)->asScalar().scalarDescriptor().offset();

    // Both streams point at the same bytes.
    ASSERT_EQ(tablet->stripeCount(), 1);
    const auto stripe = tablet->stripeIdentifier(0);
    EXPECT_EQ(
        tablet->streamOffset(stripe, structNulls),
        tablet->streamOffset(stripe, booleanValues));

    // Each stream reports its own null counts.
    ASSERT_NE(stripe.chunkStats(), nullptr);
    const auto streamNullCount = [&](uint32_t streamId) {
      const auto streamIndex = stripe.chunkStats()->createStreamIndex(
          0, streamId, tablet->streamSize(stripe, streamId));
      NIMBLE_CHECK_NOT_NULL(streamIndex);
      uint32_t nullCount{0};
      const auto [startChunk, endChunk] = streamIndex->chunkRange();
      for (auto chunk = startChunk; chunk < endChunk; ++chunk) {
        const auto chunkNullCount = streamIndex->chunkNullCount(chunk);
        NIMBLE_CHECK(chunkNullCount.has_value());
        nullCount += *chunkNullCount;
      }
      return nullCount;
    };
    EXPECT_EQ(streamNullCount(structNulls), kNumRows);
    EXPECT_EQ(streamNullCount(booleanValues), 0);

    // 'b = false' matches every row.
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["b"] = std::make_unique<BoolValue>(false, /*nullAllowed=*/false);
    const auto result = readChunkStatsData(asRowType(batch->type()), filters);
    EXPECT_EQ(countRows(result.rows), kNumRows);
    verifyResultsEqual(result.rows, {batch});
    EXPECT_EQ(result.stats.chunkSkippedRows, 0);
  }
}

// Test with single bigint key column covering various boundary conditions.
TEST_P(E2EIndexTest, singleBigintKey) {
  // Key values range from kMinKey to kMinKey + kNumRows - 1 (for unique keys).
  // With duplicates, there are fewer unique keys but the same total row count.
  constexpr int64_t kMinKey = 1'000;
  constexpr size_t kNumRows = 10'000;
  constexpr size_t kRowsPerBatch = 1'000;
  const int64_t kMaxKey = kMinKey + kNumRows - 1;

  struct TestCase {
    std::string name;
    int64_t filterLower;
    int64_t filterUpper;
    bool withDuplicates;

    std::string debugString() const {
      return fmt::format(
          "name={}, filterLower={}, filterUpper={}, withDuplicates={}",
          name,
          filterLower,
          filterUpper,
          withDuplicates);
    }
  };

  const int64_t kNumericMin = std::numeric_limits<int64_t>::min();
  const int64_t kNumericMax = std::numeric_limits<int64_t>::max();

  // Base filter configurations to test.
  std::vector<std::tuple<std::string, int64_t, int64_t>> filterConfigs = {
      {"pointLookupMiddle", 5'000, 5'000},
      {"pointLookupAtMin", kMinKey, kMinKey},
      {"pointLookupAtMax", kMaxKey, kMaxKey},
      {"rangeMiddle", 3'000, 7'000},
      {"rangeFromMin", kMinKey, 5'000},
      {"rangeToMax", 5'000, kMaxKey},
      {"fullRange", kMinKey, kMaxKey},
      {"lowerBelowMin", 0, 5'000},
      {"upperAboveMax", 5'000, kMaxKey + 1'000},
      {"bothBoundsAboveMax", kMaxKey + 100, kMaxKey + 200},
      {"bothBoundsBelowMin", 0, 500},
      {"pointLookupBelowMin", 500, 500},
      {"pointLookupAboveMax", kMaxKey + 100, kMaxKey + 100},
      // Numeric limits test cases.
      {"lowerAtNumericMin", kNumericMin, 5'000},
      {"upperAtNumericMax", 5'000, kNumericMax},
      {"fullNumericRange", kNumericMin, kNumericMax},
  };

  // Generate test cases for both with and without duplicates.
  // Group by withDuplicates to minimize data regeneration.
  std::vector<TestCase> testCases;
  for (bool withDuplicates : {false, true}) {
    for (const auto& [name, lower, upper] : filterConfigs) {
      std::string testName = withDuplicates ? name + "WithDuplicates" : name;
      testCases.push_back({testName, lower, upper, withDuplicates});
    }
  }

  auto rowType =
      ROW({"key", "data", "nested"},
          {BIGINT(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});

  // Track current duplicate mode to regenerate data only when needed.
  std::optional<bool> currentWithDuplicates;

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    // Regenerate data only when duplicate mode changes.
    if (!currentWithDuplicates.has_value() ||
        currentWithDuplicates.value() != testCase.withDuplicates) {
      auto batches = generateKeyData(
          BIGINT(), kNumRows, kRowsPerBatch, kMinKey, testCase.withDuplicates);
      // noDuplicateKey should be false when data has duplicates
      writeDataWithParam(batches, {"key"}, !testCase.withDuplicates);
      currentWithDuplicates = testCase.withDuplicates;
    }

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["key"] = std::make_unique<BigintRange>(
        testCase.filterLower, testCase.filterUpper, false);

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, 1);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with single double key column covering various boundary conditions.
TEST_P(E2EIndexTest, singleDoubleKey) {
  // Key values range from kMinKey to kMinKey + kNumRows - 1 (for unique keys).
  // With duplicates, there are fewer unique keys but the same total row count.
  constexpr double kMinKey = 1'000.0;
  constexpr size_t kNumRows = 10'000;
  constexpr size_t kRowsPerBatch = 1'000;
  const double kMaxKey = kMinKey + kNumRows - 1;

  struct TestCase {
    std::string name;
    double filterLower;
    double filterUpper;
    bool withDuplicates;

    std::string debugString() const {
      return fmt::format(
          "name={}, filterLower={}, filterUpper={}, withDuplicates={}",
          name,
          filterLower,
          filterUpper,
          withDuplicates);
    }
  };

  const double kNumericMin = std::numeric_limits<double>::lowest();
  const double kNumericMax = std::numeric_limits<double>::max();
  const double kNegInfinity = -std::numeric_limits<double>::infinity();
  const double kPosInfinity = std::numeric_limits<double>::infinity();

  // Base filter configurations to test.
  std::vector<std::tuple<std::string, double, double>> filterConfigs = {
      {"pointLookupMiddle", 5'000.0, 5'000.0},
      {"pointLookupAtMin", kMinKey, kMinKey},
      {"pointLookupAtMax", kMaxKey, kMaxKey},
      {"rangeMiddle", 3'000.0, 7'000.0},
      {"rangeFromMin", kMinKey, 5'000.0},
      {"rangeToMax", 5'000.0, kMaxKey},
      {"fullRange", kMinKey, kMaxKey},
      {"lowerBelowMin", 0.0, 5'000.0},
      {"upperAboveMax", 5'000.0, kMaxKey + 1'000.0},
      {"bothBoundsAboveMax", kMaxKey + 100.0, kMaxKey + 200.0},
      {"bothBoundsBelowMin", 0.0, 500.0},
      {"pointLookupBelowMin", 500.0, 500.0},
      {"pointLookupAboveMax", kMaxKey + 100.0, kMaxKey + 100.0},
      // Numeric limits test cases.
      {"lowerAtNumericMin", kNumericMin, 5'000.0},
      {"upperAtNumericMax", 5'000.0, kNumericMax},
      {"fullNumericRange", kNumericMin, kNumericMax},
      // Infinity test cases.
      {"lowerAtNegInfinity", kNegInfinity, 5'000.0},
      {"upperAtPosInfinity", 5'000.0, kPosInfinity},
      {"fullInfinityRange", kNegInfinity, kPosInfinity},
  };

  // Generate test cases for both with and without duplicates.
  // Group by withDuplicates to minimize data regeneration.
  std::vector<TestCase> testCases;
  for (bool withDuplicates : {false, true}) {
    for (const auto& [name, lower, upper] : filterConfigs) {
      std::string testName = withDuplicates ? name + "WithDuplicates" : name;
      testCases.push_back({testName, lower, upper, withDuplicates});
    }
  }

  auto rowType =
      ROW({"key", "data", "nested"},
          {DOUBLE(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});

  // Track current duplicate mode to regenerate data only when needed.
  std::optional<bool> currentWithDuplicates;

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    // Regenerate data only when duplicate mode changes.
    if (!currentWithDuplicates.has_value() ||
        currentWithDuplicates.value() != testCase.withDuplicates) {
      auto batches = generateKeyData(
          DOUBLE(), kNumRows, kRowsPerBatch, kMinKey, testCase.withDuplicates);
      // noDuplicateKey should be false when data has duplicates
      writeDataWithParam(batches, {"key"}, !testCase.withDuplicates);
      currentWithDuplicates = testCase.withDuplicates;
    }

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["key"] = std::make_unique<DoubleRange>(
        testCase.filterLower,
        false,
        false,
        testCase.filterUpper,
        false,
        false,
        false);

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, 1);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with single float key column covering various boundary conditions.
TEST_P(E2EIndexTest, singleFloatKey) {
  // Key values range from kMinKey to kMinKey + kNumRows - 1 (for unique keys).
  // With duplicates, there are fewer unique keys but the same total row count.
  constexpr float kMinKey = 1'000.0f;
  constexpr size_t kNumRows = 10'000;
  constexpr size_t kRowsPerBatch = 1'000;
  const float kMaxKey = kMinKey + kNumRows - 1;

  struct TestCase {
    std::string name;
    float filterLower;
    float filterUpper;
    bool withDuplicates;

    std::string debugString() const {
      return fmt::format(
          "name={}, filterLower={}, filterUpper={}, withDuplicates={}",
          name,
          filterLower,
          filterUpper,
          withDuplicates);
    }
  };

  const float kNumericMin = std::numeric_limits<float>::lowest();
  const float kNumericMax = std::numeric_limits<float>::max();
  const float kNegInfinity = -std::numeric_limits<float>::infinity();
  const float kPosInfinity = std::numeric_limits<float>::infinity();

  // Base filter configurations to test.
  std::vector<std::tuple<std::string, float, float>> filterConfigs = {
      {"pointLookupMiddle", 5'000.0f, 5'000.0f},
      {"pointLookupAtMin", kMinKey, kMinKey},
      {"pointLookupAtMax", kMaxKey, kMaxKey},
      {"rangeMiddle", 3'000.0f, 7'000.0f},
      {"rangeFromMin", kMinKey, 5'000.0f},
      {"rangeToMax", 5'000.0f, kMaxKey},
      {"fullRange", kMinKey, kMaxKey},
      {"lowerBelowMin", 0.0f, 5'000.0f},
      {"upperAboveMax", 5'000.0f, kMaxKey + 1'000.0f},
      {"bothBoundsAboveMax", kMaxKey + 100.0f, kMaxKey + 200.0f},
      {"bothBoundsBelowMin", 0.0f, 500.0f},
      {"pointLookupBelowMin", 500.0f, 500.0f},
      {"pointLookupAboveMax", kMaxKey + 100.0f, kMaxKey + 100.0f},
      // Numeric limits test cases.
      {"lowerAtNumericMin", kNumericMin, 5'000.0f},
      {"upperAtNumericMax", 5'000.0f, kNumericMax},
      {"fullNumericRange", kNumericMin, kNumericMax},
      // Infinity test cases.
      {"lowerAtNegInfinity", kNegInfinity, 5'000.0f},
      {"upperAtPosInfinity", 5'000.0f, kPosInfinity},
      {"fullInfinityRange", kNegInfinity, kPosInfinity},
  };

  // Generate test cases for both with and without duplicates.
  // Group by withDuplicates to minimize data regeneration.
  std::vector<TestCase> testCases;
  for (bool withDuplicates : {false, true}) {
    for (const auto& [name, lower, upper] : filterConfigs) {
      std::string testName = withDuplicates ? name + "WithDuplicates" : name;
      testCases.push_back({testName, lower, upper, withDuplicates});
    }
  }

  auto rowType = ROW(
      {"key", "data", "nested"},
      {REAL(), ARRAY(INTEGER()), ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});

  // Track current duplicate mode to regenerate data only when needed.
  std::optional<bool> currentWithDuplicates;

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    // Regenerate data only when duplicate mode changes.
    if (!currentWithDuplicates.has_value() ||
        currentWithDuplicates.value() != testCase.withDuplicates) {
      auto batches = generateKeyData(
          REAL(), kNumRows, kRowsPerBatch, kMinKey, testCase.withDuplicates);
      // noDuplicateKey should be false when data has duplicates
      writeDataWithParam(batches, {"key"}, !testCase.withDuplicates);
      currentWithDuplicates = testCase.withDuplicates;
    }

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["key"] = std::make_unique<FloatRange>(
        testCase.filterLower,
        false,
        false,
        testCase.filterUpper,
        false,
        false,
        false);

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, 1);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with single timestamp key column covering various boundary conditions.
TEST_P(E2EIndexTest, singleTimestampKey) {
  // Key values range from kMinKey to kMinKey + kNumRows - 1 seconds (for unique
  // keys). With duplicates, there are fewer unique keys but the same total row
  // count.
  constexpr int64_t kMinKeySeconds = 1'000'000;
  constexpr size_t kNumRows = 10'000;
  constexpr size_t kRowsPerBatch = 1'000;
  const int64_t kMaxKeySeconds = kMinKeySeconds + kNumRows - 1;

  struct TestCase {
    std::string name;
    Timestamp filterLower;
    Timestamp filterUpper;
    bool withDuplicates;

    std::string debugString() const {
      return fmt::format(
          "name={}, filterLower=({}, {}), filterUpper=({}, {}), withDuplicates={}",
          name,
          filterLower.getSeconds(),
          filterLower.getNanos(),
          filterUpper.getSeconds(),
          filterUpper.getNanos(),
          withDuplicates);
    }
  };

  const Timestamp kMinKey(kMinKeySeconds, 0);
  const Timestamp kMaxKey(kMaxKeySeconds, 0);
  const Timestamp kNumericMin = Timestamp::minMillis();
  const Timestamp kNumericMax = Timestamp::maxMillis();

  // Base filter configurations to test.
  std::vector<std::tuple<std::string, Timestamp, Timestamp>> filterConfigs = {
      {"pointLookupMiddle", Timestamp(1'005'000, 0), Timestamp(1'005'000, 0)},
      {"pointLookupAtMin", kMinKey, kMinKey},
      {"pointLookupAtMax", kMaxKey, kMaxKey},
      {"rangeMiddle", Timestamp(1'003'000, 0), Timestamp(1'007'000, 0)},
      {"rangeFromMin", kMinKey, Timestamp(1'005'000, 0)},
      {"rangeToMax", Timestamp(1'005'000, 0), kMaxKey},
      {"fullRange", kMinKey, kMaxKey},
      {"lowerBelowMin", Timestamp(0, 0), Timestamp(1'005'000, 0)},
      {"upperAboveMax",
       Timestamp(1'005'000, 0),
       Timestamp(kMaxKeySeconds + 1'000, 0)},
      {"bothBoundsAboveMax",
       Timestamp(kMaxKeySeconds + 100, 0),
       Timestamp(kMaxKeySeconds + 200, 0)},
      {"bothBoundsBelowMin", Timestamp(0, 0), Timestamp(500, 0)},
      {"pointLookupBelowMin", Timestamp(500, 0), Timestamp(500, 0)},
      {"pointLookupAboveMax",
       Timestamp(kMaxKeySeconds + 100, 0),
       Timestamp(kMaxKeySeconds + 100, 0)},
      // Numeric limits test cases.
      {"lowerAtNumericMin", kNumericMin, Timestamp(1'005'000, 0)},
      {"upperAtNumericMax", Timestamp(1'005'000, 0), kNumericMax},
      {"fullNumericRange", kNumericMin, kNumericMax},
  };

  // Generate test cases for both with and without duplicates.
  // Group by withDuplicates to minimize data regeneration.
  std::vector<TestCase> testCases;
  for (bool withDuplicates : {false, true}) {
    for (const auto& [name, lower, upper] : filterConfigs) {
      std::string testName = withDuplicates ? name + "WithDuplicates" : name;
      testCases.push_back({testName, lower, upper, withDuplicates});
    }
  }

  auto rowType =
      ROW({"key", "data", "nested"},
          {TIMESTAMP(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});

  // Track current duplicate mode to regenerate data only when needed.
  std::optional<bool> currentWithDuplicates;

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    // Regenerate data only when duplicate mode changes.
    if (!currentWithDuplicates.has_value() ||
        currentWithDuplicates.value() != testCase.withDuplicates) {
      auto batches = generateKeyData(
          TIMESTAMP(),
          kNumRows,
          kRowsPerBatch,
          kMinKeySeconds,
          testCase.withDuplicates);
      // noDuplicateKey should be false when data has duplicates
      writeDataWithParam(batches, {"key"}, !testCase.withDuplicates);
      currentWithDuplicates = testCase.withDuplicates;
    }

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["key"] = std::make_unique<TimestampRange>(
        testCase.filterLower, testCase.filterUpper, false);

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, 1);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with single boolean key column.
// Boolean keys naturally have duplicates since there are only two possible
// values (true/false).
TEST_P(E2EIndexTest, singleBoolKey) {
  constexpr size_t kNumRows = 2'000;
  constexpr size_t kRowsPerBatch = 200;

  struct TestCase {
    std::string name;
    bool filterValue;

    std::string debugString() const {
      return fmt::format("name={}, filterValue={}", name, filterValue);
    }
  };

  // Test both possible boolean filter values.
  std::vector<TestCase> testCases = {
      {"filterFalse", false},
      {"filterTrue", true},
  };

  auto rowType = ROW({"key", "data"}, {BOOLEAN(), ARRAY(INTEGER())});

  // Generate sorted boolean keys based on sort order.
  // Ascending: false first, then true.
  // Descending: true first, then false.
  const bool ascending = GetParam().sortOrder.ascending;
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<bool> keyValues(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      size_t globalRow = batchIdx * kRowsPerBatch + i;
      // First half of rows get the "smaller" value, second half get the
      // "larger" value. For ascending: false < true. For descending: true <
      // false.
      bool isSecondHalf = globalRow >= kNumRows / 2;
      keyValues[i] = ascending ? isSecondHalf : !isSecondHalf;
    }
    auto keyVector = vectorMaker_->flatVector(keyValues);
    auto dataVector = makeFuzzedComplexVector(
        ARRAY(INTEGER()), kRowsPerBatch, batchIdx * 12345);
    batches.push_back(
        vectorMaker_->rowVector({"key", "data"}, {keyVector, dataVector}));
  }

  // Boolean keys naturally have duplicates, so noDuplicateKey = false
  writeDataWithParam(batches, {"key"}, false);

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["key"] = std::make_unique<BoolValue>(testCase.filterValue, false);

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, 1);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with single varchar key column covering various boundary conditions.
TEST_P(E2EIndexTest, singleVarcharKey) {
  // Key values are formatted strings "key_00001000" to "key_00010999" (for
  // unique keys). With duplicates, there are fewer unique keys but the same
  // total row count.
  constexpr int64_t kMinKeyNum = 1'000;
  constexpr size_t kNumRows = 10'000;
  constexpr size_t kRowsPerBatch = 1'000;
  const int64_t kMaxKeyNum = kMinKeyNum + kNumRows - 1;

  // Helper to format key number to string.
  auto formatKey = [](int64_t num) { return fmt::format("key_{:08d}", num); };

  const std::string kMinKey = formatKey(kMinKeyNum);
  const std::string kMaxKey = formatKey(kMaxKeyNum);

  struct TestCase {
    std::string name;
    std::string filterLower;
    std::string filterUpper;
    bool isPointLookup;
    bool withDuplicates;

    std::string debugString() const {
      return fmt::format(
          "name={}, filterLower={}, filterUpper={}, isPointLookup={}, withDuplicates={}",
          name,
          filterLower,
          filterUpper,
          isPointLookup,
          withDuplicates);
    }
  };

  // Base filter configurations to test.
  // For point lookups, we use BytesValues filter.
  // For range queries, we use BytesRange filter.
  std::vector<std::tuple<std::string, std::string, std::string, bool>>
      filterConfigs = {
          // Point lookups using BytesValues.
          {"pointLookupMiddle", formatKey(5'000), formatKey(5'000), true},
          {"pointLookupAtMin", kMinKey, kMinKey, true},
          {"pointLookupAtMax", kMaxKey, kMaxKey, true},
          {"pointLookupBelowMin", formatKey(500), formatKey(500), true},
          {"pointLookupAboveMax",
           formatKey(kMaxKeyNum + 100),
           formatKey(kMaxKeyNum + 100),
           true},
          // Range queries using BytesRange.
          {"rangeMiddle", formatKey(3'000), formatKey(7'000), false},
          {"rangeFromMin", kMinKey, formatKey(5'000), false},
          {"rangeToMax", formatKey(5'000), kMaxKey, false},
          {"fullRange", kMinKey, kMaxKey, false},
          {"lowerBelowMin", formatKey(0), formatKey(5'000), false},
          {"upperAboveMax",
           formatKey(5'000),
           formatKey(kMaxKeyNum + 1'000),
           false},
          {"bothBoundsAboveMax",
           formatKey(kMaxKeyNum + 100),
           formatKey(kMaxKeyNum + 200),
           false},
          {"bothBoundsBelowMin", formatKey(0), formatKey(500), false},
          // String boundary test cases.
          {"lowerAtEmptyString", "", formatKey(5'000), false},
          {"prefixRange", "key_0000", "key_0001", false},
          {"singleCharRange", "k", "l", false},
      };

  // Generate test cases for both with and without duplicates.
  // Group by withDuplicates to minimize data regeneration.
  std::vector<TestCase> testCases;
  // for (bool withDuplicates : {false, true}) {
  for (bool withDuplicates : {false}) {
    for (const auto& [name, lower, upper, isPoint] : filterConfigs) {
      std::string testName = withDuplicates ? name + "WithDuplicates" : name;
      testCases.push_back({testName, lower, upper, isPoint, withDuplicates});
    }
  }

  auto rowType =
      ROW({"key", "data", "nested"},
          {VARCHAR(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});

  // Track current duplicate mode to regenerate data only when needed.
  std::optional<bool> currentWithDuplicates;

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    // Regenerate data only when duplicate mode changes.
    if (!currentWithDuplicates.has_value() ||
        currentWithDuplicates.value() != testCase.withDuplicates) {
      auto batches = generateKeyData(
          VARCHAR(),
          kNumRows,
          kRowsPerBatch,
          kMinKeyNum,
          testCase.withDuplicates);
      // noDuplicateKey should be false when data has duplicates
      writeDataWithParam(batches, {"key"}, !testCase.withDuplicates);
      currentWithDuplicates = testCase.withDuplicates;
    }

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (testCase.isPointLookup) {
      // Use BytesValues for point lookups.
      filters["key"] = std::make_unique<BytesValues>(
          std::vector<std::string>{testCase.filterLower}, false);
    } else {
      // Use BytesRange for range queries.
      filters["key"] = std::make_unique<BytesRange>(
          testCase.filterLower,
          false,
          false,
          testCase.filterUpper,
          false,
          false,
          false);
    }

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    // For descending order, VARCHAR index filter conversion is not supported.
    const int64_t expectedConversions = isAscending() ? 1 : 0;
    EXPECT_EQ(numConversionsWithIndex, expectedConversions);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

TEST_P(E2EIndexTest, twoKeyColumnsPointAndRange) {
  constexpr size_t kNumRows = 5'000;
  constexpr size_t kRowsPerBatch = 500;

  auto rowType =
      ROW({"key1", "key2", "data"},
          {BIGINT(), VARCHAR(), ROW({{"nested", ARRAY(INTEGER())}})});

  const bool ascending = isAscending();
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<int64_t> key1Values(kRowsPerBatch);
    std::vector<std::string> key2Values(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      const size_t globalIdx = batchIdx * kRowsPerBatch + i;
      const size_t effectiveIdx =
          ascending ? globalIdx : (kNumRows - 1 - globalIdx);
      // key1: each value repeated 10 times.
      key1Values[i] = effectiveIdx / 10;
      // key2: sorted within each key1 group.
      key2Values[i] = fmt::format("val_{:05d}", effectiveIdx % 10);
    }
    auto key1Vector = vectorMaker_->flatVector(key1Values);
    auto key2Vector = vectorMaker_->flatVector(key2Values);

    auto dataVector = makeFuzzedComplexVector(
        ROW({{"nested", ARRAY(INTEGER())}}), kRowsPerBatch, batchIdx * 11111);
    batches.push_back(vectorMaker_->rowVector(
        {"key1", "key2", "data"}, {key1Vector, key2Vector, dataVector}));
  }

  writeDataWithParam(batches, {"key1", "key2"});

  // Point lookup on key1 (= 100), range on key2.
  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["key1"] = std::make_unique<BigintRange>(100, 100, false);
  filters["key2"] = std::make_unique<BytesRange>(
      "val_00002", false, false, "val_00008", false, false, false);

  auto reader = createReader();

  int64_t numConversionsWithIndex = 0;
  auto resultsWithIndex = readWithFilters(
      *reader,
      rowType,
      filters,
      /*indexEnabled=*/true,
      numConversionsWithIndex);

  int64_t numConversionsWithoutIndex = 0;
  auto resultsWithoutIndex = readWithFilters(
      *reader,
      rowType,
      filters,
      /*indexEnabled=*/false,
      numConversionsWithoutIndex);

  verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

  // For ascending order, both key columns should be converted (2 conversions).
  // For descending order, VARCHAR index filter conversion is not supported,
  // so only key1 (BIGINT) is converted (1 conversion).
  const int64_t expectedConversions = ascending ? 2 : 1;
  EXPECT_EQ(numConversionsWithIndex, expectedConversions);
  EXPECT_EQ(numConversionsWithoutIndex, 0);
}

// Test with two bigint key columns covering all filter-to-index conversion
// combinations. This verifies that:
// - Point + Point: both columns converted (2 conversions)
// - Point + Range: both columns converted (2 conversions)
// - Range + Point: only first column converted (1 conversion)
// - Range + Range: only first column converted (1 conversion)
// - No filter on key1 + filter on key2: no conversion (0 conversions)
// - Filter gap (key1 and key3 but not key2): only key1 converted (1 conversion)
// Includes nested complex types in the data column.
TEST_P(E2EIndexTest, twoBigintKeysFilterCombinations) {
  constexpr size_t kNumRows = 5'000;
  constexpr size_t kRowsPerBatch = 500;

  // Generate data with two bigint keys.
  // key1 has duplicates (each value repeated 10 times), key2 is sorted within
  // each key1 group.
  auto rowType =
      ROW({"key1", "key2", "data", "nested"},
          {BIGINT(),
           BIGINT(),
           ARRAY(MAP(INTEGER(), VARCHAR())),
           ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}})});

  const bool ascending = isAscending();
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<int64_t> key1Values(kRowsPerBatch);
    std::vector<int64_t> key2Values(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      const size_t globalIdx = batchIdx * kRowsPerBatch + i;
      const size_t effectiveIdx =
          ascending ? globalIdx : (kNumRows - 1 - globalIdx);
      // key1: 0, 0, ..., 0 (10x), 1, 1, ..., 1 (10x), etc.
      key1Values[i] = effectiveIdx / 10;
      // key2: 0, 1, 2, ..., 9, 0, 1, 2, ..., 9, etc. (sorted within key1 group)
      key2Values[i] = effectiveIdx % 10;
    }
    auto key1Vector = vectorMaker_->flatVector(key1Values);
    auto key2Vector = vectorMaker_->flatVector(key2Values);
    auto dataVector = makeFuzzedComplexVector(
        ARRAY(MAP(INTEGER(), VARCHAR())), kRowsPerBatch, batchIdx * 33333);
    auto nestedVector = makeFuzzedComplexVector(
        ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}}),
        kRowsPerBatch,
        batchIdx * 44444);
    batches.push_back(vectorMaker_->rowVector(
        {"key1", "key2", "data", "nested"},
        {key1Vector, key2Vector, dataVector, nestedVector}));
  }

  writeDataWithParam(batches, {"key1", "key2"});

  struct TestCase {
    std::string name;
    std::unique_ptr<Filter> key1Filter;
    std::unique_ptr<Filter> key2Filter;
    int64_t expectedConversions;

    std::string debugString() const {
      return fmt::format(
          "name={}, expectedConversions={}, key1Filter={}, key2Filter={}",
          name,
          expectedConversions,
          key1Filter ? key1Filter->toString() : "null",
          key2Filter ? key2Filter->toString() : "null");
    }
  };

  std::vector<TestCase> testCases;

  // Point + Point: both columns converted.
  testCases.push_back(
      {"pointPoint",
       std::make_unique<BigintRange>(100, 100, false),
       std::make_unique<BigintRange>(5, 5, false),
       2});

  // Point + Range: both columns converted.
  testCases.push_back(
      {"pointRange",
       std::make_unique<BigintRange>(100, 100, false),
       std::make_unique<BigintRange>(2, 8, false),
       2});

  // Range + Point: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangePoint",
       std::make_unique<BigintRange>(50, 150, false),
       std::make_unique<BigintRange>(5, 5, false),
       1});

  // Range + Range: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangeRange",
       std::make_unique<BigintRange>(50, 150, false),
       std::make_unique<BigintRange>(2, 8, false),
       1});

  // No filter on key1, filter on key2: no conversion.
  testCases.push_back(
      {"noFilterOnKey1",
       nullptr,
       std::make_unique<BigintRange>(5, 5, false),
       0});

  // Only filter on key1 (point): 1 conversion.
  testCases.push_back(
      {"onlyKey1Point",
       std::make_unique<BigintRange>(100, 100, false),
       nullptr,
       1});

  // Only filter on key1 (range): 1 conversion.
  testCases.push_back(
      {"onlyKey1Range",
       std::make_unique<BigintRange>(50, 150, false),
       nullptr,
       1});

  for (auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (testCase.key1Filter) {
      filters["key1"] = testCase.key1Filter->clone();
    }
    if (testCase.key2Filter) {
      filters["key2"] = testCase.key2Filter->clone();
    }

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, testCase.expectedConversions);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with three bigint key columns to verify filter gap behavior.
// When there's a gap in the filter chain (filter on key1 and key3, but not
// key2), extraction stops at the missing filter on key2.
// Includes nested complex types in the data column.
TEST_P(E2EIndexTest, threeBigintKeysFilterGap) {
  constexpr size_t kNumRows = 3'000;
  constexpr size_t kRowsPerBatch = 300;

  auto rowType =
      ROW({"key1", "key2", "key3", "data", "nested"},
          {BIGINT(),
           BIGINT(),
           BIGINT(),
           ARRAY(MAP(INTEGER(), VARCHAR())),
           ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}})});

  const bool ascending = isAscending();
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<int64_t> key1Values(kRowsPerBatch);
    std::vector<int64_t> key2Values(kRowsPerBatch);
    std::vector<int64_t> key3Values(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      const size_t globalIdx = batchIdx * kRowsPerBatch + i;
      const size_t effectiveIdx =
          ascending ? globalIdx : (kNumRows - 1 - globalIdx);
      // key1: each value repeated 100 times.
      key1Values[i] = effectiveIdx / 100;
      // key2: each value repeated 10 times within key1 group.
      key2Values[i] = (effectiveIdx / 10) % 10;
      // key3: unique within key1+key2 group.
      key3Values[i] = effectiveIdx % 10;
    }
    auto key1Vector = vectorMaker_->flatVector(key1Values);
    auto key2Vector = vectorMaker_->flatVector(key2Values);
    auto key3Vector = vectorMaker_->flatVector(key3Values);
    auto dataVector = makeFuzzedComplexVector(
        ARRAY(MAP(INTEGER(), VARCHAR())), kRowsPerBatch, batchIdx * 55555);
    auto nestedVector = makeFuzzedComplexVector(
        ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}}),
        kRowsPerBatch,
        batchIdx * 66666);
    batches.push_back(vectorMaker_->rowVector(
        {"key1", "key2", "key3", "data", "nested"},
        {key1Vector, key2Vector, key3Vector, dataVector, nestedVector}));
  }

  writeDataWithParam(batches, {"key1", "key2", "key3"});

  struct TestCase {
    std::string name;
    std::unique_ptr<Filter> key1Filter;
    std::unique_ptr<Filter> key2Filter;
    std::unique_ptr<Filter> key3Filter;
    int64_t expectedConversions;

    std::string debugString() const {
      return fmt::format(
          "name={}, expectedConversions={}, key1Filter={}, key2Filter={}, key3Filter={}",
          name,
          expectedConversions,
          key1Filter ? key1Filter->toString() : "null",
          key2Filter ? key2Filter->toString() : "null",
          key3Filter ? key3Filter->toString() : "null");
    }
  };

  std::vector<TestCase> testCases;

  // Point + Point + Point: all three columns converted.
  testCases.push_back(
      {"pointPointPoint",
       std::make_unique<BigintRange>(10, 10, false),
       std::make_unique<BigintRange>(5, 5, false),
       std::make_unique<BigintRange>(3, 3, false),
       3});

  // Point + Point + Range: all three columns converted.
  testCases.push_back(
      {"pointPointRange",
       std::make_unique<BigintRange>(10, 10, false),
       std::make_unique<BigintRange>(5, 5, false),
       std::make_unique<BigintRange>(1, 8, false),
       3});

  // Point + Range + Point: only first two columns converted (range stops).
  testCases.push_back(
      {"pointRangePoint",
       std::make_unique<BigintRange>(10, 10, false),
       std::make_unique<BigintRange>(2, 7, false),
       std::make_unique<BigintRange>(3, 3, false),
       2});

  // Range + Point + Point: only first column converted (range stops).
  testCases.push_back(
      {"rangePointPoint",
       std::make_unique<BigintRange>(5, 15, false),
       std::make_unique<BigintRange>(5, 5, false),
       std::make_unique<BigintRange>(3, 3, false),
       1});

  // Filter gap: point on key1 + no filter on key2 + point on key3.
  // Only key1 converted because of the gap at key2.
  testCases.push_back(
      {"gapAtKey2",
       std::make_unique<BigintRange>(10, 10, false),
       nullptr,
       std::make_unique<BigintRange>(3, 3, false),
       1});

  // No filter on key1: no conversion even with filters on key2 and key3.
  testCases.push_back(
      {"noFilterOnKey1",
       nullptr,
       std::make_unique<BigintRange>(5, 5, false),
       std::make_unique<BigintRange>(3, 3, false),
       0});

  for (auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (testCase.key1Filter) {
      filters["key1"] = testCase.key1Filter->clone();
    }
    if (testCase.key2Filter) {
      filters["key2"] = testCase.key2Filter->clone();
    }
    if (testCase.key3Filter) {
      filters["key3"] = testCase.key3Filter->clone();
    }

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, testCase.expectedConversions);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with two double key columns covering all filter-to-index conversion
// combinations. Includes nested complex types in the data column.
TEST_P(E2EIndexTest, twoDoubleKeysFilterCombinations) {
  constexpr size_t kNumRows = 5'000;
  constexpr size_t kRowsPerBatch = 500;

  auto rowType =
      ROW({"key1", "key2", "data", "nested"},
          {DOUBLE(),
           DOUBLE(),
           ARRAY(MAP(INTEGER(), VARCHAR())),
           ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}})});

  const bool ascending = isAscending();
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<double> key1Values(kRowsPerBatch);
    std::vector<double> key2Values(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      const size_t globalIdx = batchIdx * kRowsPerBatch + i;
      const size_t effectiveIdx =
          ascending ? globalIdx : (kNumRows - 1 - globalIdx);
      // key1: 0.0, 0.0, ..., 0.0 (10x), 1.0, 1.0, ..., 1.0 (10x), etc.
      key1Values[i] = static_cast<double>(effectiveIdx / 10);
      // key2: 0.0, 1.0, 2.0, ..., 9.0 (sorted within key1 group)
      key2Values[i] = static_cast<double>(effectiveIdx % 10);
    }
    auto key1Vector = vectorMaker_->flatVector(key1Values);
    auto key2Vector = vectorMaker_->flatVector(key2Values);
    auto dataVector = makeFuzzedComplexVector(
        ARRAY(MAP(INTEGER(), VARCHAR())), kRowsPerBatch, batchIdx * 111);
    auto nestedVector = makeFuzzedComplexVector(
        ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}}),
        kRowsPerBatch,
        batchIdx * 222);
    batches.push_back(vectorMaker_->rowVector(
        {"key1", "key2", "data", "nested"},
        {key1Vector, key2Vector, dataVector, nestedVector}));
  }

  writeDataWithParam(batches, {"key1", "key2"});

  struct TestCase {
    std::string name;
    std::unique_ptr<Filter> key1Filter;
    std::unique_ptr<Filter> key2Filter;
    int64_t expectedConversions;

    std::string debugString() const {
      return fmt::format(
          "name={}, expectedConversions={}, key1Filter={}, key2Filter={}",
          name,
          expectedConversions,
          key1Filter ? key1Filter->toString() : "null",
          key2Filter ? key2Filter->toString() : "null");
    }
  };

  std::vector<TestCase> testCases;

  // Point + Point: both columns converted.
  testCases.push_back(
      {"pointPoint",
       std::make_unique<DoubleRange>(
           100.0, false, false, 100.0, false, false, false),
       std::make_unique<DoubleRange>(
           5.0, false, false, 5.0, false, false, false),
       2});

  // Point + Range: both columns converted.
  testCases.push_back(
      {"pointRange",
       std::make_unique<DoubleRange>(
           100.0, false, false, 100.0, false, false, false),
       std::make_unique<DoubleRange>(
           2.0, false, false, 8.0, false, false, false),
       2});

  // Range + Point: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangePoint",
       std::make_unique<DoubleRange>(
           50.0, false, false, 150.0, false, false, false),
       std::make_unique<DoubleRange>(
           5.0, false, false, 5.0, false, false, false),
       1});

  // Range + Range: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangeRange",
       std::make_unique<DoubleRange>(
           50.0, false, false, 150.0, false, false, false),
       std::make_unique<DoubleRange>(
           2.0, false, false, 8.0, false, false, false),
       1});

  // No filter on key1, filter on key2: no conversion.
  testCases.push_back(
      {"noFilterOnKey1",
       nullptr,
       std::make_unique<DoubleRange>(
           5.0, false, false, 5.0, false, false, false),
       0});

  // Only filter on key1 (point): 1 conversion.
  testCases.push_back(
      {"onlyKey1Point",
       std::make_unique<DoubleRange>(
           100.0, false, false, 100.0, false, false, false),
       nullptr,
       1});

  // Only filter on key1 (range): 1 conversion.
  testCases.push_back(
      {"onlyKey1Range",
       std::make_unique<DoubleRange>(
           50.0, false, false, 150.0, false, false, false),
       nullptr,
       1});

  for (auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (testCase.key1Filter) {
      filters["key1"] = testCase.key1Filter->clone();
    }
    if (testCase.key2Filter) {
      filters["key2"] = testCase.key2Filter->clone();
    }

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, testCase.expectedConversions);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with two float key columns covering all filter-to-index conversion
// combinations. Includes nested complex types in the data column.
TEST_P(E2EIndexTest, twoFloatKeysFilterCombinations) {
  constexpr size_t kNumRows = 5'000;
  constexpr size_t kRowsPerBatch = 500;

  auto rowType =
      ROW({"key1", "key2", "data", "nested"},
          {REAL(),
           REAL(),
           ARRAY(MAP(INTEGER(), VARCHAR())),
           ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}})});

  const bool ascending = isAscending();
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<float> key1Values(kRowsPerBatch);
    std::vector<float> key2Values(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      const size_t globalIdx = batchIdx * kRowsPerBatch + i;
      const size_t effectiveIdx =
          ascending ? globalIdx : (kNumRows - 1 - globalIdx);
      // key1: 0.0f, 0.0f, ..., 0.0f (10x), 1.0f, 1.0f, ..., 1.0f (10x), etc.
      key1Values[i] = static_cast<float>(effectiveIdx / 10);
      // key2: 0.0f, 1.0f, 2.0f, ..., 9.0f (sorted within key1 group)
      key2Values[i] = static_cast<float>(effectiveIdx % 10);
    }
    auto key1Vector = vectorMaker_->flatVector(key1Values);
    auto key2Vector = vectorMaker_->flatVector(key2Values);
    auto dataVector = makeFuzzedComplexVector(
        ARRAY(MAP(INTEGER(), VARCHAR())), kRowsPerBatch, batchIdx * 333);
    auto nestedVector = makeFuzzedComplexVector(
        ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}}),
        kRowsPerBatch,
        batchIdx * 444);
    batches.push_back(vectorMaker_->rowVector(
        {"key1", "key2", "data", "nested"},
        {key1Vector, key2Vector, dataVector, nestedVector}));
  }

  writeDataWithParam(batches, {"key1", "key2"});

  struct TestCase {
    std::string name;
    std::unique_ptr<Filter> key1Filter;
    std::unique_ptr<Filter> key2Filter;
    int64_t expectedConversions;

    std::string debugString() const {
      return fmt::format(
          "name={}, expectedConversions={}, key1Filter={}, key2Filter={}",
          name,
          expectedConversions,
          key1Filter ? key1Filter->toString() : "null",
          key2Filter ? key2Filter->toString() : "null");
    }
  };

  std::vector<TestCase> testCases;

  // Point + Point: both columns converted.
  testCases.push_back(
      {"pointPoint",
       std::make_unique<FloatRange>(
           100.0f, false, false, 100.0f, false, false, false),
       std::make_unique<FloatRange>(
           5.0f, false, false, 5.0f, false, false, false),
       2});

  // Point + Range: both columns converted.
  testCases.push_back(
      {"pointRange",
       std::make_unique<FloatRange>(
           100.0f, false, false, 100.0f, false, false, false),
       std::make_unique<FloatRange>(
           2.0f, false, false, 8.0f, false, false, false),
       2});

  // Range + Point: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangePoint",
       std::make_unique<FloatRange>(
           50.0f, false, false, 150.0f, false, false, false),
       std::make_unique<FloatRange>(
           5.0f, false, false, 5.0f, false, false, false),
       1});

  // Range + Range: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangeRange",
       std::make_unique<FloatRange>(
           50.0f, false, false, 150.0f, false, false, false),
       std::make_unique<FloatRange>(
           2.0f, false, false, 8.0f, false, false, false),
       1});

  // No filter on key1, filter on key2: no conversion.
  testCases.push_back(
      {"noFilterOnKey1",
       nullptr,
       std::make_unique<FloatRange>(
           5.0f, false, false, 5.0f, false, false, false),
       0});

  // Only filter on key1 (point): 1 conversion.
  testCases.push_back(
      {"onlyKey1Point",
       std::make_unique<FloatRange>(
           100.0f, false, false, 100.0f, false, false, false),
       nullptr,
       1});

  // Only filter on key1 (range): 1 conversion.
  testCases.push_back(
      {"onlyKey1Range",
       std::make_unique<FloatRange>(
           50.0f, false, false, 150.0f, false, false, false),
       nullptr,
       1});

  for (auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (testCase.key1Filter) {
      filters["key1"] = testCase.key1Filter->clone();
    }
    if (testCase.key2Filter) {
      filters["key2"] = testCase.key2Filter->clone();
    }

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, testCase.expectedConversions);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with two boolean key columns covering filter-to-index conversion
// combinations. Note: Boolean only supports point lookups (BoolValue filter),
// not range filters. Includes nested complex types in the data column.
// Two boolean keys have exactly 4 unique combinations when strictly ordered:
// (false, false), (false, true), (true, false), (true, true).
TEST_P(E2EIndexTest, twoBoolKeysFilterCombinations) {
  constexpr size_t kNumRows = 4'000;
  constexpr size_t kRowsPerBatch = 400;

  const auto rowType =
      ROW({"key1", "key2", "data", "nested"},
          {BOOLEAN(),
           BOOLEAN(),
           ARRAY(MAP(INTEGER(), VARCHAR())),
           ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}})});

  // Generate sorted boolean keys based on sort order.
  // Ascending: key1 starts false then true; key2 sorted within key1 groups
  // Descending: key1 starts true then false; key2 sorted within key1 groups
  const bool ascending = GetParam().sortOrder.ascending;
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<bool> key1Values(kRowsPerBatch);
    std::vector<bool> key2Values(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      size_t globalIdx = batchIdx * kRowsPerBatch + i;
      // key1: first half vs second half (ascending: false then true)
      bool isSecondHalfKey1 = globalIdx >= kNumRows / 2;
      key1Values[i] = ascending ? isSecondHalfKey1 : !isSecondHalfKey1;
      // key2: sorted within key1 group (first half false, second half true)
      const size_t halfSize = kNumRows / 4;
      bool isSecondHalfKey2;
      if (globalIdx < kNumRows / 2) {
        isSecondHalfKey2 = (globalIdx % (kNumRows / 2)) >= halfSize;
      } else {
        isSecondHalfKey2 =
            ((globalIdx - kNumRows / 2) % (kNumRows / 2)) >= halfSize;
      }
      key2Values[i] = ascending ? isSecondHalfKey2 : !isSecondHalfKey2;
    }
    auto key1Vector = vectorMaker_->flatVector(key1Values);
    auto key2Vector = vectorMaker_->flatVector(key2Values);
    auto dataVector = makeFuzzedComplexVector(
        ARRAY(MAP(INTEGER(), VARCHAR())), kRowsPerBatch, batchIdx * 555);
    auto nestedVector = makeFuzzedComplexVector(
        ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}}),
        kRowsPerBatch,
        batchIdx * 666);
    batches.push_back(vectorMaker_->rowVector(
        {"key1", "key2", "data", "nested"},
        {key1Vector, key2Vector, dataVector, nestedVector}));
  }

  // Boolean keys naturally have duplicates, so noDuplicateKey = false
  writeDataWithParam(batches, {"key1", "key2"}, false);

  struct TestCase {
    std::string name;
    std::unique_ptr<Filter> key1Filter;
    std::unique_ptr<Filter> key2Filter;
    int64_t expectedConversions;

    std::string debugString() const {
      return fmt::format(
          "name={}, expectedConversions={}, key1Filter={}, key2Filter={}",
          name,
          expectedConversions,
          key1Filter ? key1Filter->toString() : "null",
          key2Filter ? key2Filter->toString() : "null");
    }
  };

  std::vector<TestCase> testCases;
  // Point + Point (false, false): both columns converted.
  testCases.push_back(
      {"pointPointFalseFalse",
       std::make_unique<BoolValue>(false, false),
       std::make_unique<BoolValue>(false, false),
       2});
  // Point + Point (false, true): both columns converted.
  testCases.push_back(
      {"pointPointFalseTrue",
       std::make_unique<BoolValue>(false, false),
       std::make_unique<BoolValue>(true, false),
       2});
  // Point + Point (true, false): both columns converted.
  testCases.push_back(
      {"pointPointTrueFalse",
       std::make_unique<BoolValue>(true, false),
       std::make_unique<BoolValue>(false, false),
       2});

  // Point + Point (true, true): both columns converted.
  testCases.push_back(
      {"pointPointTrueTrue",
       std::make_unique<BoolValue>(true, false),
       std::make_unique<BoolValue>(true, false),
       2});

  // No filter on key1, filter on key2: no conversion.
  testCases.push_back(
      {"noFilterOnKey1", nullptr, std::make_unique<BoolValue>(true, false), 0});

  // Only filter on key1: 1 conversion.
  testCases.push_back(
      {"onlyKey1", std::make_unique<BoolValue>(false, false), nullptr, 1});

  for (auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (testCase.key1Filter) {
      filters["key1"] = testCase.key1Filter->clone();
    }
    if (testCase.key2Filter) {
      filters["key2"] = testCase.key2Filter->clone();
    }

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, testCase.expectedConversions);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with two varchar key columns covering all filter-to-index conversion
// combinations. Includes nested complex types in the data column.
TEST_P(E2EIndexTest, twoVarcharKeysFilterCombinations) {
  constexpr size_t kNumRows = 5'000;
  constexpr size_t kRowsPerBatch = 500;

  const auto rowType =
      ROW({"key1", "key2", "data", "nested"},
          {VARCHAR(),
           VARCHAR(),
           ARRAY(MAP(INTEGER(), VARCHAR())),
           ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}})});

  auto formatKey1 = [](size_t idx) { return fmt::format("k1_{:05d}", idx); };
  auto formatKey2 = [](size_t idx) { return fmt::format("k2_{:05d}", idx); };

  const bool ascending = isAscending();

  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<std::string> key1Values(kRowsPerBatch);
    std::vector<std::string> key2Values(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      const size_t globalIdx = batchIdx * kRowsPerBatch + i;
      const size_t effectiveIdx =
          ascending ? globalIdx : (kNumRows - 1 - globalIdx);
      // key1: k1_00000 (10x), k1_00001 (10x), etc.
      key1Values[i] = formatKey1(effectiveIdx / 10);
      // key2: k2_00000, k2_00001, ..., k2_00009 (sorted within key1 group)
      key2Values[i] = formatKey2(effectiveIdx % 10);
    }

    auto key1Vector = vectorMaker_->flatVector(key1Values);
    auto key2Vector = vectorMaker_->flatVector(key2Values);
    auto dataVector = makeFuzzedComplexVector(
        ARRAY(MAP(INTEGER(), VARCHAR())), kRowsPerBatch, batchIdx * 777);
    auto nestedVector = makeFuzzedComplexVector(
        ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}}),
        kRowsPerBatch,
        batchIdx * 888);
    batches.push_back(vectorMaker_->rowVector(
        {"key1", "key2", "data", "nested"},
        {key1Vector, key2Vector, dataVector, nestedVector}));
  }

  writeDataWithParam(batches, {"key1", "key2"});

  struct TestCase {
    std::string name;
    std::unique_ptr<Filter> key1Filter;
    std::unique_ptr<Filter> key2Filter;
    // Expected conversions for ascending order.
    // For descending order, VARCHAR index filter conversion is not supported,
    // so expectedConversions is always 0.
    int64_t expectedConversions;

    std::string debugString() const {
      return fmt::format(
          "name={}, expectedConversions={}, key1Filter={}, key2Filter={}",
          name,
          expectedConversions,
          key1Filter ? key1Filter->toString() : "null",
          key2Filter ? key2Filter->toString() : "null");
    }
  };

  std::vector<TestCase> testCases;

  // Point + Point (using BytesValues): both columns converted.
  testCases.push_back(
      {"pointPoint",
       std::make_unique<BytesValues>(
           std::vector<std::string>{formatKey1(100)}, false),
       std::make_unique<BytesValues>(
           std::vector<std::string>{formatKey2(5)}, false),
       2});

  // Point + Range: both columns converted.
  testCases.push_back(
      {"pointRange",
       std::make_unique<BytesValues>(
           std::vector<std::string>{formatKey1(100)}, false),
       std::make_unique<BytesRange>(
           formatKey2(2), false, false, formatKey2(8), false, false, false),
       2});

  // Range + Point: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangePoint",
       std::make_unique<BytesRange>(
           formatKey1(50), false, false, formatKey1(150), false, false, false),
       std::make_unique<BytesValues>(
           std::vector<std::string>{formatKey2(5)}, false),
       1});

  // Range + Range: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangeRange",
       std::make_unique<BytesRange>(
           formatKey1(50), false, false, formatKey1(150), false, false, false),
       std::make_unique<BytesRange>(
           formatKey2(2), false, false, formatKey2(8), false, false, false),
       1});

  // No filter on key1, filter on key2: no conversion.
  testCases.push_back(
      {"noFilterOnKey1",
       nullptr,
       std::make_unique<BytesValues>(
           std::vector<std::string>{formatKey2(5)}, false),
       0});

  // Only filter on key1 (point): 1 conversion.
  testCases.push_back(
      {"onlyKey1Point",
       std::make_unique<BytesValues>(
           std::vector<std::string>{formatKey1(100)}, false),
       nullptr,
       1});

  // Only filter on key1 (range): 1 conversion.
  testCases.push_back(
      {"onlyKey1Range",
       std::make_unique<BytesRange>(
           formatKey1(50), false, false, formatKey1(150), false, false, false),
       nullptr,
       1});

  for (auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (testCase.key1Filter) {
      filters["key1"] = testCase.key1Filter->clone();
    }
    if (testCase.key2Filter) {
      filters["key2"] = testCase.key2Filter->clone();
    }

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    // For descending order, VARCHAR index filter conversion is not supported.
    const int64_t expectedConversions =
        ascending ? testCase.expectedConversions : 0;
    EXPECT_EQ(numConversionsWithIndex, expectedConversions);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// Test with two timestamp key columns covering all filter-to-index conversion
// combinations. Includes nested complex types in the data column to ensure
// index filtering works correctly with complex nested data.
TEST_P(E2EIndexTest, twoTimestampKeysFilterCombinations) {
  constexpr size_t kNumRows = 5'000;
  constexpr size_t kRowsPerBatch = 500;
  constexpr int64_t kBaseSeconds = 1'000'000;

  // Include nested complex types similar to single key tests.
  auto rowType =
      ROW({"key1", "key2", "data", "nested"},
          {TIMESTAMP(),
           TIMESTAMP(),
           ARRAY(MAP(INTEGER(), VARCHAR())),
           ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}})});

  const bool ascending = isAscending();
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<Timestamp> key1Values(kRowsPerBatch);
    std::vector<Timestamp> key2Values(kRowsPerBatch);
    for (size_t i = 0; i < kRowsPerBatch; ++i) {
      const size_t globalIdx = batchIdx * kRowsPerBatch + i;
      const size_t effectiveIdx =
          ascending ? globalIdx : (kNumRows - 1 - globalIdx);
      // key1: base, base, ..., base (10x), base+1, base+1, ..., base+1 (10x)
      key1Values[i] = Timestamp(kBaseSeconds + effectiveIdx / 10, 0);
      // key2: 0, 1, 2, ..., 9 seconds (sorted within key1 group)
      key2Values[i] = Timestamp(effectiveIdx % 10, 0);
    }
    auto key1Vector = vectorMaker_->flatVector(key1Values);
    auto key2Vector = vectorMaker_->flatVector(key2Values);
    auto dataVector = makeFuzzedComplexVector(
        ARRAY(MAP(INTEGER(), VARCHAR())), kRowsPerBatch, batchIdx * 555);
    auto nestedVector = makeFuzzedComplexVector(
        ROW({{"inner", MAP(VARCHAR(), ARRAY(BIGINT()))}}),
        kRowsPerBatch,
        batchIdx * 666);
    batches.push_back(vectorMaker_->rowVector(
        {"key1", "key2", "data", "nested"},
        {key1Vector, key2Vector, dataVector, nestedVector}));
  }

  writeDataWithParam(batches, {"key1", "key2"});

  struct TestCase {
    std::string name;
    std::unique_ptr<Filter> key1Filter;
    std::unique_ptr<Filter> key2Filter;
    int64_t expectedConversions;

    std::string debugString() const {
      return fmt::format(
          "name={}, expectedConversions={}, key1Filter={}, key2Filter={}",
          name,
          expectedConversions,
          key1Filter ? key1Filter->toString() : "null",
          key2Filter ? key2Filter->toString() : "null");
    }
  };

  std::vector<TestCase> testCases;

  Timestamp key1Point(kBaseSeconds + 100, 0);
  Timestamp key1RangeLower(kBaseSeconds + 50, 0);
  Timestamp key1RangeUpper(kBaseSeconds + 150, 0);
  Timestamp key2Point(5, 0);
  Timestamp key2RangeLower(2, 0);
  Timestamp key2RangeUpper(8, 0);

  // Point + Point: both columns converted.
  testCases.push_back(
      {"pointPoint",
       std::make_unique<TimestampRange>(key1Point, key1Point, false),
       std::make_unique<TimestampRange>(key2Point, key2Point, false),
       2});

  // Point + Range: both columns converted.
  testCases.push_back(
      {"pointRange",
       std::make_unique<TimestampRange>(key1Point, key1Point, false),
       std::make_unique<TimestampRange>(key2RangeLower, key2RangeUpper, false),
       2});

  // Range + Point: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangePoint",
       std::make_unique<TimestampRange>(key1RangeLower, key1RangeUpper, false),
       std::make_unique<TimestampRange>(key2Point, key2Point, false),
       1});

  // Range + Range: only first column converted (range stops extraction).
  testCases.push_back(
      {"rangeRange",
       std::make_unique<TimestampRange>(key1RangeLower, key1RangeUpper, false),
       std::make_unique<TimestampRange>(key2RangeLower, key2RangeUpper, false),
       1});

  // No filter on key1, filter on key2: no conversion.
  testCases.push_back(
      {"noFilterOnKey1",
       nullptr,
       std::make_unique<TimestampRange>(key2Point, key2Point, false),
       0});

  // Only filter on key1 (point): 1 conversion.
  testCases.push_back(
      {"onlyKey1Point",
       std::make_unique<TimestampRange>(key1Point, key1Point, false),
       nullptr,
       1});

  // Only filter on key1 (range): 1 conversion.
  testCases.push_back(
      {"onlyKey1Range",
       std::make_unique<TimestampRange>(key1RangeLower, key1RangeUpper, false),
       nullptr,
       1});

  for (auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (testCase.key1Filter) {
      filters["key1"] = testCase.key1Filter->clone();
    }
    if (testCase.key2Filter) {
      filters["key2"] = testCase.key2Filter->clone();
    }

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, testCase.expectedConversions);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

INSTANTIATE_TEST_SUITE_P(
    E2EIndexTestSuite,
    E2EIndexTest,
    ::testing::Values(
        IndexEncodingParam::prefix(),
        IndexEncodingParam::prefix(1),
        IndexEncodingParam::prefix(1024),
        IndexEncodingParam::trivialZstd(),
        IndexEncodingParam::prefixDesc(),
        IndexEncodingParam::prefixDesc(1),
        IndexEncodingParam::prefixDesc(1024),
        IndexEncodingParam::trivialZstdDesc(),
        // With chunk index enabled.
        IndexEncodingParam::prefix(std::nullopt, true),
        IndexEncodingParam::trivialZstd(true),
        IndexEncodingParam::prefixDesc(std::nullopt, true),
        IndexEncodingParam::trivialZstdDesc(true),
        // With pinMetadata enabled.
        IndexEncodingParam::prefix(std::nullopt, false, true),
        IndexEncodingParam::prefixDesc(std::nullopt, false, true),
        IndexEncodingParam::prefix(std::nullopt, true, true),
        IndexEncodingParam::prefixDesc(std::nullopt, true, true),
        // With cache enabled.
        IndexEncodingParam::prefix(std::nullopt, false, false, true),
        IndexEncodingParam::prefixDesc(std::nullopt, false, false, true),
        // With cache and pinMetadata enabled.
        IndexEncodingParam::prefix(std::nullopt, false, true, true),
        IndexEncodingParam::prefixDesc(std::nullopt, false, true, true)),
    [](const ::testing::TestParamInfo<IndexEncodingParam>& info) {
      return info.param.name;
    });

// Fuzzer test that generates random wide and nested types with index columns
// at various positions. Tests different filter combinations including point
// lookups, ranges, and filters on non-index columns.

// Parameter struct for fuzzer tests including seed and sort order.
struct FuzzerTestParam {
  uint32_t seed;
  SortOrder sortOrder;
  EncodingType encodingType;
  CompressionType compressionType;
  std::optional<uint32_t> restartInterval;

  static FuzzerTestParam make(
      uint32_t seed,
      SortOrder sortOrder,
      EncodingType encodingType,
      CompressionType compressionType,
      std::optional<uint32_t> restartInterval = std::nullopt) {
    return FuzzerTestParam{
        seed, sortOrder, encodingType, compressionType, restartInterval};
  }

  bool isAscending() const {
    return sortOrder.ascending;
  }

  EncodingLayout makeEncodingLayout() const {
    return makeIndexEncodingLayout(
        encodingType, compressionType, restartInterval);
  }

  std::string name() const {
    std::string result = fmt::format("seed_{}", seed);
    result += isAscending() ? "_asc" : "_desc";
    result += encodingType == EncodingType::Prefix ? "_prefix" : "_trivial";
    if (compressionType == CompressionType::Zstd) {
      result += "_zstd";
    }
    if (restartInterval.has_value()) {
      result += fmt::format("_restart{}", restartInterval.value());
    }
    return result;
  }
};

class E2EIndexFuzzerTest
    : public E2EIndexTestBase,
      public ::testing::WithParamInterface<FuzzerTestParam> {
 protected:
  // Supported index column types.
  static constexpr std::array<TypeKind, 8> kIndexableTypes = {
      TypeKind::BOOLEAN,
      TypeKind::TINYINT,
      TypeKind::SMALLINT,
      TypeKind::INTEGER,
      TypeKind::BIGINT,
      TypeKind::REAL,
      TypeKind::DOUBLE,
      TypeKind::VARCHAR,
  };

  // Complex types for non-index columns.
  std::vector<TypePtr> getComplexTypes() {
    return {
        ARRAY(INTEGER()),
        ARRAY(VARCHAR()),
        MAP(INTEGER(), VARCHAR()),
        MAP(VARCHAR(), BIGINT()),
        ROW({{"nested_int", INTEGER()}, {"nested_str", VARCHAR()}}),
        ROW(
            {{"inner_array", ARRAY(DOUBLE())},
             {"inner_map", MAP(VARCHAR(), INTEGER())}}),
        ARRAY(ROW({{"x", INTEGER()}, {"y", DOUBLE()}})),
        MAP(VARCHAR(), ARRAY(INTEGER())),
    };
  }

  // Generates a random indexable type.
  TypePtr randomIndexableType(std::mt19937& rng) {
    std::uniform_int_distribution<size_t> dist(0, kIndexableTypes.size() - 1);
    return createScalarType(kIndexableTypes[dist(rng)]);
  }

  // Generates a random complex type.
  TypePtr randomComplexType(std::mt19937& rng) {
    auto complexTypes = getComplexTypes();
    std::uniform_int_distribution<size_t> dist(0, complexTypes.size() - 1);
    return complexTypes[dist(rng)];
  }

  // Generates sorted key column data.
  // For types with limited ranges (BOOLEAN, TINYINT, SMALLINT), values will
  // have duplicates since the number of rows exceeds the type's range. For
  // ascending order: values increase (0, 1, 2, ...) For descending order:
  // values decrease (numRows-1, numRows-2, ...)
  VectorPtr generateSortedKeyColumn(
      const TypePtr& type,
      size_t numRows,
      size_t batchOffset,
      size_t totalRows,
      bool ascending) {
    const auto effectiveOffset = [&](size_t i) -> size_t {
      const size_t globalIdx = batchOffset + i;
      return ascending ? globalIdx : (totalRows - 1 - globalIdx);
    };

    switch (type->kind()) {
      case TypeKind::BOOLEAN: {
        // Boolean only has 2 values, so we split rows into two halves.
        // Ascending: first half = false, second half = true.
        // Descending: first half = true, second half = false.
        std::vector<bool> values(numRows);
        for (size_t i = 0; i < numRows; ++i) {
          size_t globalIdx = batchOffset + i;
          bool isSecondHalf = globalIdx >= totalRows / 2;
          values[i] = ascending ? isSecondHalf : !isSecondHalf;
        }
        return vectorMaker_->flatVector(values);
      }
      case TypeKind::TINYINT: {
        constexpr int8_t kModulo = 126;
        std::vector<int8_t> values(numRows);
        for (size_t i = 0; i < numRows; ++i) {
          values[i] = static_cast<int8_t>(effectiveOffset(i) % kModulo);
        }
        return vectorMaker_->flatVector(values);
      }
      case TypeKind::SMALLINT: {
        constexpr int16_t kModulo = 32766;
        std::vector<int16_t> values(numRows);
        for (size_t i = 0; i < numRows; ++i) {
          values[i] = static_cast<int16_t>(effectiveOffset(i) % kModulo);
        }
        return vectorMaker_->flatVector(values);
      }
      case TypeKind::INTEGER: {
        std::vector<int32_t> values(numRows);
        for (size_t i = 0; i < numRows; ++i) {
          values[i] = static_cast<int32_t>(effectiveOffset(i));
        }
        return vectorMaker_->flatVector(values);
      }
      case TypeKind::BIGINT: {
        std::vector<int64_t> values(numRows);
        for (size_t i = 0; i < numRows; ++i) {
          values[i] = static_cast<int64_t>(effectiveOffset(i));
        }
        return vectorMaker_->flatVector(values);
      }
      case TypeKind::REAL: {
        std::vector<float> values(numRows);
        for (size_t i = 0; i < numRows; ++i) {
          values[i] = static_cast<float>(effectiveOffset(i));
        }
        return vectorMaker_->flatVector(values);
      }
      case TypeKind::DOUBLE: {
        std::vector<double> values(numRows);
        for (size_t i = 0; i < numRows; ++i) {
          values[i] = static_cast<double>(effectiveOffset(i));
        }
        return vectorMaker_->flatVector(values);
      }
      case TypeKind::VARCHAR: {
        std::vector<std::string> values(numRows);
        for (size_t i = 0; i < numRows; ++i) {
          values[i] = fmt::format("key_{:08d}", effectiveOffset(i));
        }
        return vectorMaker_->flatVector(values);
      }
      default:
        VELOX_UNREACHABLE("Unsupported type: {}", type->toString());
    }
  }

  // Generates a filter for the given type and filter kind.
  enum class FilterKind { POINT, RANGE, NONE };

  std::unique_ptr<Filter> generateFilter(
      const TypePtr& type,
      FilterKind kind,
      size_t totalRows,
      std::mt19937& rng) {
    if (kind == FilterKind::NONE) {
      return nullptr;
    }

    // Calculate effective range based on type to match data generation.
    // Data values are ((batchOffset + i) / dupFactor) % modulo for wrapped
    // types.
    size_t effectiveRange;
    switch (type->kind()) {
      case TypeKind::TINYINT:
        effectiveRange = 127; // Matches modulo in generateSortedKeyColumn.
        break;
      case TypeKind::SMALLINT:
        effectiveRange = 32000; // Matches modulo in generateSortedKeyColumn.
        break;
      default:
        effectiveRange = totalRows;
        break;
    }

    // Pick a value in the middle range for point lookups.
    // Pick a range covering ~20% of data for range filters.
    const size_t midPoint = effectiveRange / 2;
    const size_t rangeStart = effectiveRange / 4;
    const size_t rangeEnd = effectiveRange * 3 / 4;

    switch (type->kind()) {
      case TypeKind::BOOLEAN: {
        // Boolean only supports point lookup.
        std::uniform_int_distribution<int> dist(0, 1);
        return std::make_unique<BoolValue>(dist(rng) == 1, false);
      }
      case TypeKind::TINYINT: {
        if (kind == FilterKind::POINT) {
          auto val = static_cast<int64_t>(midPoint);
          return std::make_unique<BigintRange>(val, val, false);
        } else {
          return std::make_unique<BigintRange>(
              static_cast<int64_t>(rangeStart),
              static_cast<int64_t>(rangeEnd),
              false);
        }
      }
      case TypeKind::SMALLINT: {
        if (kind == FilterKind::POINT) {
          auto val = static_cast<int64_t>(midPoint);
          return std::make_unique<BigintRange>(val, val, false);
        } else {
          return std::make_unique<BigintRange>(
              static_cast<int64_t>(rangeStart),
              static_cast<int64_t>(rangeEnd),
              false);
        }
      }
      case TypeKind::INTEGER: {
        if (kind == FilterKind::POINT) {
          auto val = static_cast<int64_t>(midPoint);
          return std::make_unique<BigintRange>(val, val, false);
        } else {
          return std::make_unique<BigintRange>(
              static_cast<int64_t>(rangeStart),
              static_cast<int64_t>(rangeEnd),
              false);
        }
      }
      case TypeKind::BIGINT: {
        if (kind == FilterKind::POINT) {
          auto val = static_cast<int64_t>(midPoint);
          return std::make_unique<BigintRange>(val, val, false);
        } else {
          return std::make_unique<BigintRange>(
              static_cast<int64_t>(rangeStart),
              static_cast<int64_t>(rangeEnd),
              false);
        }
      }
      case TypeKind::REAL: {
        if (kind == FilterKind::POINT) {
          auto val = static_cast<float>(midPoint);
          return std::make_unique<FloatRange>(
              val, false, false, val, false, false, false);
        } else {
          return std::make_unique<FloatRange>(
              static_cast<float>(rangeStart),
              false,
              false,
              static_cast<float>(rangeEnd),
              false,
              false,
              false);
        }
      }
      case TypeKind::DOUBLE: {
        if (kind == FilterKind::POINT) {
          auto val = static_cast<double>(midPoint);
          return std::make_unique<DoubleRange>(
              val, false, false, val, false, false, false);
        } else {
          return std::make_unique<DoubleRange>(
              static_cast<double>(rangeStart),
              false,
              false,
              static_cast<double>(rangeEnd),
              false,
              false,
              false);
        }
      }
      case TypeKind::VARCHAR: {
        if (kind == FilterKind::POINT) {
          auto val = fmt::format("key_{:08d}", midPoint);
          return std::make_unique<BytesValues>(
              std::vector<std::string>{val}, false);
        } else {
          return std::make_unique<BytesRange>(
              fmt::format("key_{:08d}", rangeStart),
              false,
              false,
              fmt::format("key_{:08d}", rangeEnd),
              false,
              false,
              false);
        }
      }
      default:
        return nullptr;
    }
  }

  // Checks if a filter is a point filter (single value lookup).
  bool isPointFilter(const Filter* filter) {
    if (filter == nullptr) {
      return false;
    }
    switch (filter->kind()) {
      case velox::common::FilterKind::kBoolValue:
        return true;
      case velox::common::FilterKind::kBytesValues: {
        const auto* bytesValues = filter->as<BytesValues>();
        return bytesValues->values().size() == 1;
      }
      case velox::common::FilterKind::kBigintRange:
        return filter->as<BigintRange>()->isSingleValue();
      case velox::common::FilterKind::kDoubleRange: {
        const auto* range = filter->as<DoubleRange>();
        return !range->lowerUnbounded() && !range->upperUnbounded() &&
            !range->lowerExclusive() && !range->upperExclusive() &&
            range->lower() == range->upper();
      }
      case velox::common::FilterKind::kFloatRange: {
        const auto* range = filter->as<FloatRange>();
        return !range->lowerUnbounded() && !range->upperUnbounded() &&
            !range->lowerExclusive() && !range->upperExclusive() &&
            range->lower() == range->upper();
      }
      case velox::common::FilterKind::kTimestampRange:
        return filter->as<TimestampRange>()->isSingleValue();
      case velox::common::FilterKind::kBytesRange:
        return filter->as<BytesRange>()->isSingleValue();
      default:
        return false;
    }
  }

  // Checks if a filter is a range filter (non-point range).
  bool isRangeFilter(const Filter* filter) {
    if (filter == nullptr) {
      return false;
    }
    switch (filter->kind()) {
      case velox::common::FilterKind::kBigintRange:
      case velox::common::FilterKind::kDoubleRange:
      case velox::common::FilterKind::kFloatRange:
      case velox::common::FilterKind::kTimestampRange:
      case velox::common::FilterKind::kBytesRange:
        return !isPointFilter(filter);
      default:
        return false;
    }
  }

  // Generates a random filter kind.
  FilterKind randomFilterKind(std::mt19937& rng, bool allowNone = true) {
    std::uniform_int_distribution<int> dist(0, allowNone ? 2 : 1);
    int val = dist(rng);
    if (val == 0) {
      return FilterKind::POINT;
    }
    if (val == 1) {
      return FilterKind::RANGE;
    }
    return FilterKind::NONE;
  }
};

TEST_P(E2EIndexFuzzerTest, randomSchemaAndFilters) {
  const auto& param = GetParam();
  const uint32_t seed = param.seed;
  const bool ascending = param.isAscending();
  std::mt19937 rng(seed);

  // Configuration.
  constexpr size_t kNumRows = 20'000;
  constexpr size_t kRowsPerBatch = 500;
  constexpr size_t kMinColumns = 5;
  constexpr size_t kMaxColumns = 10;
  constexpr size_t kMinIndexColumns = 1;
  constexpr size_t kMaxIndexColumns = 3;

  // Generate random schema.
  std::uniform_int_distribution<size_t> numColsDist(kMinColumns, kMaxColumns);
  std::uniform_int_distribution<size_t> numIndexColsDist(
      kMinIndexColumns, kMaxIndexColumns);

  const size_t numColumns = numColsDist(rng);
  const size_t numIndexColumns = std::min(numIndexColsDist(rng), numColumns);

  // Randomly select positions for index columns.
  std::vector<size_t> allPositions(numColumns);
  std::iota(allPositions.begin(), allPositions.end(), 0);
  std::shuffle(allPositions.begin(), allPositions.end(), rng);

  std::vector<size_t> indexPositions(
      allPositions.begin(), allPositions.begin() + numIndexColumns);
  std::sort(indexPositions.begin(), indexPositions.end());

  std::set<size_t> indexPositionSet(
      indexPositions.begin(), indexPositions.end());

  // Generate column types and names.
  std::vector<std::string> columnNames;
  std::vector<TypePtr> columnTypes;
  std::vector<std::string> indexColumnNames;

  for (size_t i = 0; i < numColumns; ++i) {
    std::string name = fmt::format("col_{}", i);
    columnNames.push_back(name);

    if (indexPositionSet.count(i) > 0) {
      // Index column - must be indexable type.
      columnTypes.push_back(randomIndexableType(rng));
      indexColumnNames.push_back(name);
    } else {
      // Non-index column - can be complex type.
      std::uniform_int_distribution<int> typeChoice(0, 1);
      if (typeChoice(rng) == 0) {
        columnTypes.push_back(randomComplexType(rng));
      } else {
        columnTypes.push_back(randomIndexableType(rng));
      }
    }
  }

  const auto rowType = ROW(std::move(columnNames), std::move(columnTypes));

  SCOPED_TRACE(
      fmt::format(
          "seed={}, numColumns={}, numIndexColumns={}, indexColumns=[{}], rowType={}",
          seed,
          numColumns,
          numIndexColumns,
          fmt::join(indexColumnNames, ", "),
          rowType->toString()));

  // Generate data.
  std::vector<RowVectorPtr> batches;
  for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
    std::vector<VectorPtr> columns;

    for (size_t colIdx = 0; colIdx < rowType->size(); ++colIdx) {
      const auto& colType = rowType->childAt(colIdx);

      if (indexPositionSet.count(colIdx) > 0) {
        // Generate sorted key column with strictly ordered unique values.
        columns.push_back(generateSortedKeyColumn(
            colType,
            kRowsPerBatch,
            batchIdx * kRowsPerBatch,
            kNumRows,
            ascending));
      } else {
        // Generate fuzzed non-index column.
        columns.push_back(makeFuzzedComplexVector(
            colType, kRowsPerBatch, batchIdx * 12345 + colIdx * 67890));
      }
    }

    batches.push_back(vectorMaker_->rowVector(rowType->names(), columns));
  }

  writeData(
      batches, indexColumnNames, param.makeEncodingLayout(), param.sortOrder);
  // Generate multiple filter combinations.
  constexpr int kNumFilterIterations = 10;

  for (int filterIter = 0; filterIter < kNumFilterIterations; ++filterIter) {
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;

    // Generate filters for index columns.
    // First index column must have a filter for any conversion to happen.
    int expectedConversions{0};
    bool rangeEncountered{false};

    for (size_t i = 0; i < indexColumnNames.size(); ++i) {
      const auto& colName = indexColumnNames[i];
      const auto& colType = rowType->findChild(colName);

      FilterKind kind;
      if (i == 0) {
        // First index column - always have a filter (50% chance each type).
        std::uniform_int_distribution<int> firstFilterDist(0, 1);
        kind =
            firstFilterDist(rng) == 0 ? FilterKind::POINT : FilterKind::RANGE;
      } else {
        // Subsequent index columns - 70% chance of filter.
        std::uniform_int_distribution<int> hasFilterDist(0, 9);
        if (hasFilterDist(rng) < 7) {
          kind = randomFilterKind(rng, /*allowNone=*/false);
        } else {
          kind = FilterKind::NONE;
        }
      }

      auto filter = generateFilter(colType, kind, kNumRows, rng);
      if (filter) {
        // Count expected conversions.
        // Note: For descending order, VARCHAR filter conversion is not
        // supported.
        if (!rangeEncountered) {
          const auto& colType = rowType->findChild(colName);
          const bool isVarchar = colType->kind() == TypeKind::VARCHAR;
          if (isVarchar && !ascending) {
            // VARCHAR with descending order stops the conversion chain.
            break;
          }
          ++expectedConversions;
          if (isRangeFilter(filter.get())) {
            rangeEncountered = true;
          }
        }
        filters[colName] = std::move(filter);
      } else {
        break;
      }
    }

    // Optionally add filters on non-index columns (should not affect index).
    std::uniform_int_distribution<int> nonIndexFilterDist(0, 2);
    for (size_t colIdx = 0; colIdx < rowType->size(); ++colIdx) {
      if (indexPositionSet.count(colIdx) > 0) {
        continue;
      }

      const auto& colName = rowType->nameOf(colIdx);
      const auto& colType = rowType->childAt(colIdx);

      // Only add filters to scalar non-index columns.
      if (!colType->isPrimitiveType()) {
        continue;
      }

      if (nonIndexFilterDist(rng) == 0) {
        auto filter = generateFilter(colType, FilterKind::RANGE, kNumRows, rng);
        if (filter) {
          filters[colName] = std::move(filter);
        }
      }
    }

    // Build filter description for SCOPED_TRACE.
    std::string filterDesc;
    for (const auto& [name, filter] : filters) {
      if (!filterDesc.empty()) {
        filterDesc += ", ";
      }
      filterDesc += fmt::format("{}={}", name, filter->toString());
    }

    SCOPED_TRACE(
        fmt::format(
            "filterIter={}, expectedConversions={}, filters=[{}]",
            filterIter,
            expectedConversions,
            filterDesc));

    // Test without random skip first.
    {
      auto reader = createReader();

      int64_t numConversionsWithIndex = 0;
      auto resultsWithIndex = readWithFilters(
          *reader,
          rowType,
          filters,
          /*indexEnabled=*/true,
          numConversionsWithIndex);

      int64_t numConversionsWithoutIndex = 0;
      auto resultsWithoutIndex = readWithFilters(
          *reader,
          rowType,
          filters,
          /*indexEnabled=*/false,
          numConversionsWithoutIndex);

      verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

      EXPECT_EQ(numConversionsWithIndex, expectedConversions);
      EXPECT_EQ(numConversionsWithoutIndex, 0);
    }

    // Test with random skip enabled (50% sample rate).
    // This verifies that random skip tracker is properly updated when rows
    // are skipped due to index bounds.
    {
      constexpr double kSampleRate = 0.5;
      const uint32_t randomSeed = seed + filterIter;

      SCOPED_TRACE(
          fmt::format(
              "randomSkip: sampleRate={}, seed={}", kSampleRate, randomSeed));

      auto readerWithIndex = createReader(kSampleRate, randomSeed);
      int64_t numConversionsWithIndex = 0;
      auto resultsWithIndex = readWithFilters(
          *readerWithIndex,
          rowType,
          filters,
          /*indexEnabled=*/true,
          numConversionsWithIndex);

      auto readerWithoutIndex = createReader(kSampleRate, randomSeed);
      int64_t numConversionsWithoutIndex = 0;
      auto resultsWithoutIndex = readWithFilters(
          *readerWithoutIndex,
          rowType,
          filters,
          /*indexEnabled=*/false,
          numConversionsWithoutIndex);

      verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

      EXPECT_EQ(numConversionsWithIndex, expectedConversions);
      EXPECT_EQ(numConversionsWithoutIndex, 0);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    E2EIndexFuzzerTestSuite,
    E2EIndexFuzzerTest,
    ::testing::Values(
        // Ascending order with Prefix encoding.
        FuzzerTestParam::make(
            42,
            SortOrder{.ascending = true},
            EncodingType::Prefix,
            CompressionType::Uncompressed),
        FuzzerTestParam::make(
            123,
            SortOrder{.ascending = true},
            EncodingType::Prefix,
            CompressionType::Uncompressed),
        FuzzerTestParam::make(
            456,
            SortOrder{.ascending = true},
            EncodingType::Prefix,
            CompressionType::Uncompressed),
        // Ascending order with Trivial encoding and Zstd compression.
        FuzzerTestParam::make(
            42,
            SortOrder{.ascending = true},
            EncodingType::Trivial,
            CompressionType::Zstd),
        FuzzerTestParam::make(
            123,
            SortOrder{.ascending = true},
            EncodingType::Trivial,
            CompressionType::Zstd),
        // Descending order with Prefix encoding.
        // Note: VARCHAR filter conversion is not supported for descending
        // order.
        FuzzerTestParam::make(
            42,
            SortOrder{.ascending = false},
            EncodingType::Prefix,
            CompressionType::Uncompressed),
        FuzzerTestParam::make(
            123,
            SortOrder{.ascending = false},
            EncodingType::Prefix,
            CompressionType::Uncompressed),
        // Descending order with Trivial encoding and Zstd compression.
        FuzzerTestParam::make(
            42,
            SortOrder{.ascending = false},
            EncodingType::Trivial,
            CompressionType::Zstd),
        // Prefix encoding with custom restart intervals.
        FuzzerTestParam::make(
            42,
            SortOrder{.ascending = true},
            EncodingType::Prefix,
            CompressionType::Uncompressed,
            1),
        FuzzerTestParam::make(
            42,
            SortOrder{.ascending = true},
            EncodingType::Prefix,
            CompressionType::Uncompressed,
            16),
        FuzzerTestParam::make(
            42,
            SortOrder{.ascending = true},
            EncodingType::Prefix,
            CompressionType::Uncompressed,
            1024)),
    [](const ::testing::TestParamInfo<FuzzerTestParam>& info) {
      return info.param.name();
    });

// Test with filters that are not eligible for index conversion.
// These include unsupported filter types, filters that allow nulls, and
// filters on non-index columns.
TEST_P(E2EIndexTest, filtersNotEligibleForIndexConversion) {
  constexpr size_t kNumRows = 2'000;
  constexpr size_t kRowsPerBatch = 200;

  const bool ascending = isAscending();

  // Test unsupported filter types and filters allowing nulls.
  {
    struct TestCase {
      std::string name;
      std::unique_ptr<Filter> filter;

      std::string debugString() const {
        return fmt::format("name={}", name);
      }
    };

    auto rowType = ROW({"key", "data"}, {BIGINT(), ARRAY(INTEGER())});

    std::vector<RowVectorPtr> batches;
    for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
      std::vector<int64_t> keyValues(kRowsPerBatch);
      for (size_t i = 0; i < kRowsPerBatch; ++i) {
        const size_t globalIdx = batchIdx * kRowsPerBatch + i;
        const size_t effectiveIdx =
            ascending ? globalIdx : (kNumRows - 1 - globalIdx);
        keyValues[i] = static_cast<int64_t>(effectiveIdx);
      }
      auto keyVector = vectorMaker_->flatVector(keyValues);
      auto dataVector = makeFuzzedComplexVector(
          ARRAY(INTEGER()), kRowsPerBatch, batchIdx * 99999);
      batches.push_back(
          vectorMaker_->rowVector({"key", "data"}, {keyVector, dataVector}));
    }

    writeDataWithParam(batches, {"key"});

    std::vector<TestCase> testCases;
    // IsNotNull filter is NOT supported for index conversion.
    testCases.push_back({"isNotNull", std::make_unique<IsNotNull>()});
    // Filter with nullAllowed = true is NOT supported.
    testCases.push_back(
        {"rangeWithNullAllowed",
         std::make_unique<BigintRange>(100, 500, true)});

    for (auto& testCase : testCases) {
      SCOPED_TRACE(testCase.debugString());

      std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
      filters["key"] = testCase.filter->clone();

      auto reader = createReader();

      int64_t numConversionsWithIndex = 0;
      auto resultsWithIndex = readWithFilters(
          *reader,
          rowType,
          filters,
          /*indexEnabled=*/true,
          numConversionsWithIndex);

      int64_t numConversionsWithoutIndex = 0;
      auto resultsWithoutIndex = readWithFilters(
          *reader,
          rowType,
          filters,
          /*indexEnabled=*/false,
          numConversionsWithoutIndex);

      verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

      EXPECT_EQ(numConversionsWithIndex, 0);
      EXPECT_EQ(numConversionsWithoutIndex, 0);
    }
  }

  // Test filter on non-index column.
  {
    SCOPED_TRACE("filterOnNonIndexColumn");

    auto rowType =
        ROW({"key", "value", "data"}, {BIGINT(), BIGINT(), ARRAY(INTEGER())});

    std::vector<RowVectorPtr> batches;
    for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
      std::vector<int64_t> keyValues(kRowsPerBatch);
      for (size_t i = 0; i < kRowsPerBatch; ++i) {
        const size_t globalIdx = batchIdx * kRowsPerBatch + i;
        const size_t effectiveIdx =
            ascending ? globalIdx : (kNumRows - 1 - globalIdx);
        keyValues[i] = static_cast<int64_t>(effectiveIdx);
      }
      auto keyVector = vectorMaker_->flatVector(keyValues);
      std::vector<int64_t> valueValues(kRowsPerBatch);
      for (size_t i = 0; i < kRowsPerBatch; ++i) {
        valueValues[i] = i % 100;
      }
      auto valueVector = vectorMaker_->flatVector(valueValues);
      auto dataVector = makeFuzzedComplexVector(
          ARRAY(INTEGER()), kRowsPerBatch, batchIdx * 14141);
      batches.push_back(vectorMaker_->rowVector(
          {"key", "value", "data"}, {keyVector, valueVector, dataVector}));
    }

    writeDataWithParam(batches, {"key"});

    // Filter on "value" which is NOT an index column.
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["value"] = std::make_unique<BigintRange>(50, 60, false);

    auto reader = createReader();

    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *reader,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    EXPECT_EQ(numConversionsWithIndex, 0);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }

  // Test VARCHAR with descending order - not convertible for both point lookup
  // and range scan.
  if (!ascending) {
    SCOPED_TRACE("varcharDescendingNotConvertible");

    auto rowType = ROW({"key", "data"}, {VARCHAR(), ARRAY(INTEGER())});

    std::vector<RowVectorPtr> batches;
    for (size_t batchIdx = 0; batchIdx < kNumRows / kRowsPerBatch; ++batchIdx) {
      std::vector<std::string> keyValues(kRowsPerBatch);
      for (size_t i = 0; i < kRowsPerBatch; ++i) {
        const size_t globalIdx = batchIdx * kRowsPerBatch + i;
        const size_t effectiveIdx = kNumRows - 1 - globalIdx;
        keyValues[i] = fmt::format("key_{:08d}", effectiveIdx);
      }
      auto keyVector = vectorMaker_->flatVector(keyValues);
      auto dataVector = makeFuzzedComplexVector(
          ARRAY(INTEGER()), kRowsPerBatch, batchIdx * 77777);
      batches.push_back(
          vectorMaker_->rowVector({"key", "data"}, {keyVector, dataVector}));
    }

    writeDataWithParam(batches, {"key"});

    struct TestCase {
      std::string name;
      std::unique_ptr<Filter> filter;

      std::string debugString() const {
        return fmt::format("name={}", name);
      }
    };

    std::vector<TestCase> testCases;
    // Point lookup (BytesValues) with descending order is NOT supported.
    testCases.push_back(
        {"pointLookupDescending",
         std::make_unique<BytesValues>(
             std::vector<std::string>{"key_00000100", "key_00000200"}, false)});
    // Range scan (BytesRange) with descending order is NOT supported.
    testCases.push_back(
        {"rangeScanDescending",
         std::make_unique<BytesRange>(
             "key_00000100",
             false,
             false,
             "key_00000500",
             false,
             false,
             false)});

    for (auto& testCase : testCases) {
      SCOPED_TRACE(testCase.debugString());

      std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
      filters["key"] = testCase.filter->clone();

      auto reader = createReader();

      int64_t numConversionsWithIndex = 0;
      auto resultsWithIndex = readWithFilters(
          *reader,
          rowType,
          filters,
          /*indexEnabled=*/true,
          numConversionsWithIndex);

      int64_t numConversionsWithoutIndex = 0;
      auto resultsWithoutIndex = readWithFilters(
          *reader,
          rowType,
          filters,
          /*indexEnabled=*/false,
          numConversionsWithoutIndex);

      verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

      EXPECT_EQ(numConversionsWithIndex, 0);
      EXPECT_EQ(numConversionsWithoutIndex, 0);
    }
  }
}

// Test that random skip (random sampling) produces the same results with and
// without cluster index enabled.
// without cluster index enabled. This verifies that the random skip tracker
// is properly updated when rows are skipped due to index bounds.
TEST_P(E2EIndexTest, randomSkipWithIndex) {
  constexpr int64_t kMinKey = 1'000;
  constexpr size_t kNumRows = 10'000;
  constexpr size_t kRowsPerBatch = 1'000;

  auto rowType =
      ROW({"key", "data", "nested"},
          {BIGINT(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});

  // Use the shared generateKeyData() utility with the startValue being kMinKey.
  auto batches = generateKeyData(BIGINT(), kNumRows, kRowsPerBatch, kMinKey);
  writeDataWithParam(batches, {"key"});

  struct TestCase {
    std::string name;
    int64_t filterLower;
    int64_t filterUpper;
    double sampleRate;
    uint32_t randomSeed;

    std::string debugString() const {
      return fmt::format(
          "name={}, filterLower={}, filterUpper={}, sampleRate={}, randomSeed={}",
          name,
          filterLower,
          filterUpper,
          sampleRate,
          randomSeed);
    }
  };

  std::vector<TestCase> testCases = {
      // Various sample rates with middle range filter.
      {"sampleRate50pctMiddleRange", 3'000, 7'000, 0.5, 42},
      {"sampleRate25pctMiddleRange", 3'000, 7'000, 0.25, 42},
      {"sampleRate75pctMiddleRange", 3'000, 7'000, 0.75, 42},
      {"sampleRate10pctMiddleRange", 3'000, 7'000, 0.1, 42},

      // Different filter ranges with 50% sample rate.
      {"sampleRate50pctFromMin", kMinKey, 5'000, 0.5, 42},
      {"sampleRate50pctToMax", 5'000, kMinKey + kNumRows - 1, 0.5, 42},
      {"sampleRate50pctFullRange", kMinKey, kMinKey + kNumRows - 1, 0.5, 42},
      {"sampleRate50pctNarrowRange", 4'500, 5'500, 0.5, 42},

      // Point lookup with sampling (edge case).
      {"sampleRate50pctPointLookup", 5'000, 5'000, 0.5, 42},

      // Different random seeds to ensure determinism.
      {"sampleRate50pctSeed123", 3'000, 7'000, 0.5, 123},
      {"sampleRate50pctSeed456", 3'000, 7'000, 0.5, 456},
      {"sampleRate50pctSeed789", 3'000, 7'000, 0.5, 789},

      // Very low sample rate (more skipping).
      {"sampleRate5pctMiddleRange", 3'000, 7'000, 0.05, 42},
      {"sampleRate1pctMiddleRange", 3'000, 7'000, 0.01, 42},

      // Very high sample rate (less skipping).
      {"sampleRate95pctMiddleRange", 3'000, 7'000, 0.95, 42},
      {"sampleRate99pctMiddleRange", 3'000, 7'000, 0.99, 42},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());

    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["key"] = std::make_unique<BigintRange>(
        testCase.filterLower, testCase.filterUpper, false);

    // Read with index enabled and random skip.
    // Create a new reader for each read since random skip is configured in
    // ReaderOptions.
    auto readerWithIndex =
        createReader(testCase.sampleRate, testCase.randomSeed);
    int64_t numConversionsWithIndex = 0;
    auto resultsWithIndex = readWithFilters(
        *readerWithIndex,
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex);

    // Read without index but with same random skip configuration.
    // Using the same seed ensures deterministic comparison.
    auto readerWithoutIndex =
        createReader(testCase.sampleRate, testCase.randomSeed);
    int64_t numConversionsWithoutIndex = 0;
    auto resultsWithoutIndex = readWithFilters(
        *readerWithoutIndex,
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex);

    // Results should be identical regardless of index usage.
    verifyResultsEqual(resultsWithIndex, resultsWithoutIndex);

    // Index should be used when enabled.
    EXPECT_EQ(numConversionsWithIndex, 1);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// A split row range and index bounds both narrow the rows; the reader reads
// their intersection.
TEST_P(E2EIndexTest, splitRowRangeWithIndex) {
  auto rowType =
      ROW({"key", "data", "nested"},
          {BIGINT(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});
  auto batches = generateKeyData(BIGINT(), 10'000, 1'000, /*startValue=*/1'000);
  writeDataWithParam(batches, {"key"});

  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["key"] = std::make_unique<BigintRange>(3'000, 7'000, false);
  const SplitRowRange range{2'500, 3'000};

  int64_t numConversionsWithIndex = 0;
  auto withIndex = readWithFilters(
      *createReader(),
      rowType,
      filters,
      /*indexEnabled=*/true,
      numConversionsWithIndex,
      range);
  int64_t numConversionsWithoutIndex = 0;
  auto withoutIndex = readWithFilters(
      *createReader(),
      rowType,
      filters,
      /*indexEnabled=*/false,
      numConversionsWithoutIndex,
      range);
  int64_t numConversionsNoRange = 0;
  auto noRange = readWithFilters(
      *createReader(),
      rowType,
      filters,
      /*indexEnabled=*/true,
      numConversionsNoRange);

  EXPECT_EQ(numConversionsWithIndex, 1);
  EXPECT_EQ(numConversionsWithoutIndex, 0);
  verifyResultsEqual(withIndex, withoutIndex);
  EXPECT_GT(countRows(withIndex), 0);
  EXPECT_LT(countRows(withIndex), countRows(noRange));
}

// Checks the rows read for split row ranges and index bounds that overlap in
// different ways. The index bounds are given as file row positions and turned
// into key bounds, so the cases hold for both sort orders.
TEST_P(E2EIndexTest, splitRowRangeIntersectsIndexBounds) {
  constexpr size_t kNumRows = 10'000;
  auto rowType =
      ROW({"key", "data", "nested"},
          {BIGINT(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});
  auto batches =
      generateKeyData(BIGINT(), kNumRows, 1'000, /*startValue=*/1'000);
  writeDataWithParam(batches, {"key"});
  const auto fileKeys = bigintValues(batches, "key");
  constexpr auto kUnbounded = std::numeric_limits<uint64_t>::max();

  struct TestCase {
    std::string name;
    SplitRowRange range;
    // File rows [firstIndexRow, lastIndexRow] whose keys the index bounds
    // select.
    size_t firstIndexRow;
    size_t lastIndexRow;
  };
  const std::vector<TestCase> testCases = {
      {"indexInsideRange", {2'000, 5'000}, 3'000, 4'000},
      {"rangeInsideIndex", {4'000, 500}, 1'000, 8'000},
      {"indexOverlapsRangeStart", {3'000, 3'000}, 1'000, 4'000},
      {"indexOverlapsRangeEnd", {3'000, 3'000}, 5'000, 9'000},
      {"sameRows", {2'500, 1'000}, 2'500, 3'499},
      {"indexBeforeRange", {5'000, 1'000}, 1'000, 2'000},
      {"indexAfterRange", {0, 1'000}, 5'000, 6'000},
      {"indexStartsAtRangeEnd", {0, 1'000}, 1'000, 2'000},
      {"indexEndsBeforeRangeStart", {1'000, 1'000}, 0, 999},
      {"singleRow", {4'321, 1}, 4'000, 5'000},
      {"singleIndexRow", {4'000, 1'000}, 4'321, 4'321},
      {"unboundedRange", {9'000, kUnbounded}, 8'500, kNumRows - 1},
      {"emptyRange", {4'000, 0}, 0, kNumRows - 1},
      {"rangePastEnd", {20'000, 10}, 0, kNumRows - 1},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    const auto lowerKey = std::min(
        fileKeys[testCase.firstIndexRow], fileKeys[testCase.lastIndexRow]);
    const auto upperKey = std::max(
        fileKeys[testCase.firstIndexRow], fileKeys[testCase.lastIndexRow]);
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["key"] = std::make_unique<BigintRange>(lowerKey, upperKey, false);

    std::vector<int64_t> expected;
    const auto firstRow = std::min<uint64_t>(testCase.range.firstRow, kNumRows);
    const auto endRow = firstRow +
        std::min<uint64_t>(testCase.range.numRows, kNumRows - firstRow);
    for (auto row = firstRow; row < endRow; ++row) {
      if (fileKeys[row] >= lowerKey && fileKeys[row] <= upperKey) {
        expected.push_back(fileKeys[row]);
      }
    }

    for (const bool indexEnabled : {true, false}) {
      SCOPED_TRACE(fmt::format("indexEnabled={}", indexEnabled));
      int64_t numConversions = 0;
      const auto rows = readWithFilters(
          *createReader(),
          rowType,
          filters,
          indexEnabled,
          numConversions,
          testCase.range);
      EXPECT_EQ(bigintValues(rows, "key"), expected);
      // An empty split row range ends the read before the index lookup.
      EXPECT_EQ(numConversions, indexEnabled && endRow > firstRow ? 1 : 0);
    }
  }
}

// A key the index can't find, so the index lookup itself returns no rows.
TEST_P(E2EIndexTest, splitRowRangeWithEmptyIndexLookup) {
  auto rowType =
      ROW({"key", "data", "nested"},
          {BIGINT(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});
  auto batches = generateKeyData(BIGINT(), 10'000, 1'000, /*startValue=*/1'000);
  writeDataWithParam(batches, {"key"});

  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters["key"] = std::make_unique<BigintRange>(50'000, 60'000, false);
  int64_t numConversions = 0;
  const auto rows = readWithFilters(
      *createReader(),
      rowType,
      filters,
      /*indexEnabled=*/true,
      numConversions,
      SplitRowRange{2'000, 3'000});
  EXPECT_EQ(countRows(rows), 0);
  EXPECT_EQ(numConversions, 1);
}

// Sampling with both a split row range and index bounds keeps the same rows as
// sampling with the range alone: rows skipped by either narrowing must advance
// the random skip tracker exactly once.
TEST_P(E2EIndexTest, randomSkipWithSplitRowRangeAndIndex) {
  auto rowType =
      ROW({"key", "data", "nested"},
          {BIGINT(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});
  auto batches = generateKeyData(BIGINT(), 10'000, 1'000, /*startValue=*/1'000);
  writeDataWithParam(batches, {"key"});

  struct TestCase {
    SplitRowRange range;
    int64_t lowerKey;
    int64_t upperKey;
    double sampleRate;
    uint32_t randomSeed;
  };
  const std::vector<TestCase> testCases = {
      {{2'000, 5'000}, 3'000, 7'000, 0.5, 42},
      {{2'000, 5'000}, 3'000, 7'000, 0.1, 123},
      {{4'000, 500}, 1'000, 10'999, 0.5, 42},
      {{0, 3'000}, 2'500, 9'000, 0.25, 456},
      {{6'000, 4'000}, 1'000, 7'500, 0.75, 789},
      {{0, 1'000}, 6'000, 7'000, 0.5, 42},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(
        fmt::format(
            "firstRow={}, numRows={}, keys=[{}, {}], sampleRate={}, seed={}",
            testCase.range.firstRow,
            testCase.range.numRows,
            testCase.lowerKey,
            testCase.upperKey,
            testCase.sampleRate,
            testCase.randomSeed));
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["key"] = std::make_unique<BigintRange>(
        testCase.lowerKey, testCase.upperKey, false);

    int64_t numConversionsWithIndex = 0;
    const auto withIndex = readWithFilters(
        *createReader(testCase.sampleRate, testCase.randomSeed),
        rowType,
        filters,
        /*indexEnabled=*/true,
        numConversionsWithIndex,
        testCase.range);
    int64_t numConversionsWithoutIndex = 0;
    const auto withoutIndex = readWithFilters(
        *createReader(testCase.sampleRate, testCase.randomSeed),
        rowType,
        filters,
        /*indexEnabled=*/false,
        numConversionsWithoutIndex,
        testCase.range);
    verifyResultsEqual(withIndex, withoutIndex);
    EXPECT_EQ(numConversionsWithIndex, 1);
    EXPECT_EQ(numConversionsWithoutIndex, 0);
  }
}

// The filter converted to index bounds is restored on the shared scan spec
// after the read, also when the split row range leaves no rows to read.
TEST_P(E2EIndexTest, filterRestorationWithSplitRowRange) {
  auto rowType =
      ROW({"key", "data", "nested"},
          {BIGINT(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});
  auto batches = generateKeyData(BIGINT(), 10'000, 1'000, /*startValue=*/1'000);
  writeDataWithParam(batches, {"key"});
  const auto fileKeys = bigintValues(batches, "key");
  // Index bounds selecting file rows 3'000 to 7'000 in either sort order.
  const auto lowerKey = std::min(fileKeys[3'000], fileKeys[7'000]);
  const auto upperKey = std::max(fileKeys[3'000], fileKeys[7'000]);

  auto scanSpec = std::make_shared<ScanSpec>("root");
  for (size_t i = 0; i < rowType->size(); ++i) {
    auto* childSpec =
        scanSpec->addField(rowType->nameOf(i), static_cast<column_index_t>(i));
    addChildSpecs(childSpec, rowType->childAt(i));
  }
  auto* keySpec = scanSpec->childByName("key");
  keySpec->setFilter(std::make_unique<BigintRange>(lowerKey, upperKey, false));

  // Overlapping, disjoint, empty, and past the end of the file.
  for (const auto& range : std::vector<SplitRowRange>{
           {2'000, 5'000}, {0, 1'000}, {5'000, 0}, {20'000, 10}}) {
    SCOPED_TRACE(
        fmt::format("firstRow={}, numRows={}", range.firstRow, range.numRows));
    RowReaderOptions rowReaderOptions;
    rowReaderOptions.setRequestedType(rowType);
    rowReaderOptions.setScanSpec(scanSpec);
    rowReaderOptions.setIndexEnabled(true);
    rowReaderOptions.setSplitRowRange(range);
    auto reader = createReader();
    auto rowReader = reader->createRowReader(rowReaderOptions);

    VectorPtr result = BaseVector::create(rowType, 1, leafPool_.get());
    while (rowReader->next(1'000, result) > 0) {
    }

    ASSERT_NE(keySpec->filter(), nullptr);
    ASSERT_EQ(keySpec->filter()->kind(), FilterKind::kBigintRange);
    const auto* filter = static_cast<const BigintRange*>(keySpec->filter());
    EXPECT_EQ(filter->lower(), lowerKey);
    EXPECT_EQ(filter->upper(), upperKey);
  }
}

// Test that filters converted to index bounds are properly restored after each
// row reader completes. This is important for multiple split execution modes
// where the scan spec is shared across split readers.
TEST_P(E2EIndexTest, filterRestorationAcrossMultipleSplits) {
  constexpr int64_t kMinKey = 1'000;
  constexpr size_t kNumRows = 10'000;
  constexpr size_t kRowsPerBatch = 1'000;

  auto rowType =
      ROW({"key", "data", "nested"},
          {BIGINT(),
           ARRAY(INTEGER()),
           ROW({{"nested", MAP(INTEGER(), VARCHAR())}})});

  // Use the shared generateKeyData() utility with the startValue being kMinKey.
  auto batches = generateKeyData(BIGINT(), kNumRows, kRowsPerBatch, kMinKey);
  writeDataWithParam(batches, {"key"});

  // Create a shared scan spec with a filter that will be converted to index
  // bounds.
  auto scanSpec = std::make_shared<ScanSpec>("root");
  for (size_t i = 0; i < rowType->size(); ++i) {
    auto* childSpec =
        scanSpec->addField(rowType->nameOf(i), static_cast<column_index_t>(i));
    addChildSpecs(childSpec, rowType->childAt(i));
  }
  scanSpec->childByName("key")->setFilter(
      std::make_unique<BigintRange>(3'000, 7'000, false));

  auto* keySpec = scanSpec->childByName("key");
  auto reader = createReader();

  RowReaderOptions rowReaderOptions;
  rowReaderOptions.setRequestedType(rowType);
  rowReaderOptions.setScanSpec(scanSpec);
  rowReaderOptions.setIndexEnabled(true);

  auto rowReader = reader->createRowReader(rowReaderOptions);

  // Verify filter is removed after row reader init.
  EXPECT_EQ(keySpec->filter(), nullptr);

  // Read all data to completion.
  VectorPtr result = BaseVector::create(rowType, 1, leafPool_.get());
  while (rowReader->next(1'000, result) > 0) {
  }

  // Verify filter is restored after row reader completes.
  ASSERT_NE(keySpec->filter(), nullptr);
  EXPECT_EQ(keySpec->filter()->kind(), FilterKind::kBigintRange);
}

// Verifies that createIndexReader() throws a clear error (not SIGSEGV) when
// the Nimble file has no cluster index — both with data and with an empty file.
TEST_F(E2EIndexTestBase, createIndexReaderWithoutClusterIndex) {
  auto rowType = ROW({"a", "b"}, {VARCHAR(), INTEGER()});
  auto batch = vectorMaker_->rowVector(
      {"a", "b"},
      {vectorMaker_->flatVector<StringView>({"foo", "bar", "baz"}),
       vectorMaker_->flatVector<int32_t>({1, 2, 3})});

  // Test with both non-empty and empty files.
  for (bool writeRows : {true, false}) {
    SCOPED_TRACE(fmt::format("writeRows={}", writeRows));
    sinkData_.clear();
    auto writeFile = std::make_unique<InMemoryWriteFile>(&sinkData_);
    WriterOptions options;
    Writer writer(
        rowType, std::move(writeFile), *rootPool_, std::move(options));
    if (writeRows) {
      writer.write(batch);
    }
    writer.close();

    auto reader = createReader();
    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setRequestedType(rowType);
    auto scanSpec = createScanSpec(rowType, {});
    rowReaderOpts.setScanSpec(std::move(scanSpec));

    // Files without cluster index return nullptr instead of throwing.
    EXPECT_EQ(reader->createIndexReader(rowReaderOpts), nullptr);
  }
}

TEST_F(E2EIndexTestBase, createIndexReaderRejectsHiddenKeyReadAccess) {
  auto rowType = ROW({"key", "value"}, {BIGINT(), INTEGER()});
  auto storedType = ROW({"value"}, {INTEGER()});
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>({1, 2, 3}),
       vectorMaker_->flatVector<int32_t>({10, 20, 30})});

  sinkData_.clear();
  auto writeFile = std::make_unique<InMemoryWriteFile>(&sinkData_);
  WriterOptions options;
  options.clusterIndexConfig =
      ClusterIndexConfigBuilder{}
          .withKeyColumns({"key"})
          .withSortOrders({SortOrder{.ascending = true}})
          .withEnforceKeyOrder(true)
          .build();
  options.experimentalOmitClusterIndexKeyColumnStorage = true;

  Writer writer(rowType, std::move(writeFile), *rootPool_, std::move(options));
  writer.write(batch);
  writer.close();

  // Hidden key columns are still usable for cluster index bounds.
  {
    auto reader = createReader();
    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setRequestedType(storedType);
    rowReaderOpts.setScanSpec(createScanSpec(storedType, {}));
    auto indexReader = reader->createIndexReader(rowReaderOpts);
    ASSERT_NE(indexReader, nullptr);

    auto bound = vectorMaker_->rowVector(
        {"key"}, {vectorMaker_->flatVector<int64_t>({2})});
    serializer::IndexBounds bounds;
    bounds.indexColumns = {"key"};
    bounds.set(
        serializer::IndexBound{bound, /*inclusive=*/true},
        serializer::IndexBound{bound, /*inclusive=*/true});
    indexReader->startLookup(bounds, {});

    ASSERT_TRUE(indexReader->hasNext());
    auto result = indexReader->next(10);
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->output->size(), 1);
    EXPECT_EQ(
        result->output->childAt(0)->asFlatVector<int32_t>()->valueAt(0), 20);
    EXPECT_FALSE(indexReader->hasNext());
  }

  struct Scenario {
    std::string name;
    RowTypePtr requestedType;
    bool remainingFilter;
    std::string expectedMessage;
  };
  const std::vector<Scenario> scenarios{
      {
          // Hidden key columns cannot be read from normal data streams.
          .name = "projection",
          .requestedType = rowType,
          .remainingFilter = false,
          .expectedMessage =
              "Cluster index key column 'key' cannot be projected",
      },
      {
          // Remaining filters require normal data streams; index bounds are
          // the supported hidden-key filter path.
          .name = "remainingFilter",
          .requestedType = storedType,
          .remainingFilter = true,
          .expectedMessage =
              "Cluster index key column 'key' cannot be used as a remaining scan filter",
      },
  };

  for (const auto& scenario : scenarios) {
    SCOPED_TRACE(fmt::format("scenario={}", scenario.name));
    auto reader = createReader();
    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setRequestedType(scenario.requestedType);
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    if (scenario.remainingFilter) {
      filters["key"] = std::make_unique<BigintRange>(1, 3, false);
    }
    rowReaderOpts.setScanSpec(createScanSpec(rowType, filters));

    NIMBLE_ASSERT_THROW(
        reader->createIndexReader(rowReaderOpts), scenario.expectedMessage);
  }
}

// A lookup with a filter on a column that it does not return, as an index join
// pushes down a filter on a column that the query does not select: the scan
// spec reads the column for its filter only, and the requested type leaves it
// out.
TEST_F(E2EIndexTestBase, indexLookupFiltersOnUnreturnedColumn) {
  auto rowType = ROW({
      {"key", BIGINT()},
      {"value", BIGINT()},
      {"name", VARCHAR()},
  });
  auto batch = vectorMaker_->rowVector(
      rowType->names(),
      {vectorMaker_->flatVector<int64_t>({1, 2, 3, 4, 5}),
       vectorMaker_->flatVector<int64_t>({10, 20, 30, 40, 50}),
       vectorMaker_->flatVector<std::string>({"a", "b", "c", "d", "e"})});
  {
    WriterOptions options;
    options.clusterIndexConfig =
        ClusterIndexConfigBuilder{}
            .withKeyColumns({"key"})
            .withSortOrders({SortOrder{.ascending = true}})
            .withEnforceKeyOrder(true)
            .build();
    Writer writer(
        rowType,
        std::make_unique<InMemoryWriteFile>(&sinkData_),
        *rootPool_,
        std::move(options));
    writer.write(batch);
    writer.close();
  }

  auto outputType = ROW({{"key", BIGINT()}, {"name", VARCHAR()}});
  auto scanSpec = createScanSpec(outputType, {});
  scanSpec->getOrCreateChild("value")->setFilter(
      std::make_shared<BigintRange>(20, 40, /*nullAllowed=*/false));
  auto reader = createReader();
  RowReaderOptions rowReaderOpts;
  rowReaderOpts.setRequestedType(outputType);
  rowReaderOpts.setScanSpec(std::move(scanSpec));
  auto indexReader = reader->createIndexReader(rowReaderOpts);
  ASSERT_NE(indexReader, nullptr);

  // Keys 1 to 5; the values of keys 2, 3 and 4 pass the filter.
  auto lower = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>({1})});
  auto upper = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>({5})});
  serializer::IndexBounds bounds;
  bounds.indexColumns = {"key"};
  bounds.set(
      serializer::IndexBound{lower, /*inclusive=*/true},
      serializer::IndexBound{upper, /*inclusive=*/true});
  indexReader->startLookup(bounds, {});
  ASSERT_TRUE(indexReader->hasNext());
  auto result = indexReader->next(10);
  ASSERT_NE(result, nullptr);
  auto expected = vectorMaker_->rowVector(
      outputType->names(),
      {vectorMaker_->flatVector<int64_t>({2, 3, 4}),
       vectorMaker_->flatVector<std::string>({"b", "c", "d"})});
  ASSERT_EQ(result->output->size(), expected->size());
  for (vector_size_t row = 0; row < expected->size(); ++row) {
    EXPECT_TRUE(result->output->equalValueAt(expected.get(), row, row))
        << "row " << row << ": " << result->output->toString(row);
  }
  EXPECT_FALSE(indexReader->hasNext());
}

TEST_F(E2EIndexTestBase, indexReadersShareCachedTablet) {
  auto rowType = ROW({{"key", BIGINT()}, {"value", INTEGER()}});
  auto batch = vectorMaker_->rowVector(
      {"key", "value"},
      {vectorMaker_->flatVector<int64_t>({1, 2, 3}),
       vectorMaker_->flatVector<int32_t>({10, 20, 30})});

  sinkData_.clear();
  WriterOptions options;
  options.clusterIndexConfig =
      ClusterIndexConfigBuilder{}
          .withKeyColumns({"key"})
          .withSortOrders({SortOrder{.ascending = true}})
          .withEnforceKeyOrder(true)
          .build();
  Writer writer(
      rowType,
      std::make_unique<InMemoryWriteFile>(&sinkData_),
      *rootPool_,
      std::move(options));
  writer.write(batch);
  writer.close();

  // getBlockCache() keeps one BlockCache per data cache, which must not outlive
  // the data cache.
  setUpCache();
  testingResetBlockCache();
  SCOPE_EXIT {
    testingResetBlockCache();
  };

  // The options of the first reader decide how the shared tablet keeps the
  // file metadata and the cluster index between lookups.
  struct TestParam {
    // ReaderOptions::pinMetadata().
    bool pinMetadata;
    // ReaderOptions::pinIndex().
    bool pinIndex;
    // ReaderOptions::cacheMetadata(), with a data cache and a file handle.
    bool cacheMetadata;
    // ReaderOptions::cacheIndex(), with a data cache and a file handle.
    bool cacheIndex;

    bool cache() const {
      return cacheMetadata || cacheIndex;
    }

    std::string debugString() const {
      return fmt::format(
          "pinMetadata {}, pinIndex {}, cacheMetadata {}, cacheIndex {}",
          pinMetadata,
          pinIndex,
          cacheMetadata,
          cacheIndex);
    }
  };
  std::vector<TestParam> testSettings;
  for (const bool pinMetadata : {false, true}) {
    for (const bool pinIndex : {false, true}) {
      for (const bool cacheMetadata : {false, true}) {
        for (const bool cacheIndex : {false, true}) {
          testSettings.emplace_back(
              pinMetadata, pinIndex, cacheMetadata, cacheIndex);
        }
      }
    }
  }
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const CachedTabletReader* tablet{nullptr};
    int32_t numTablets{0};
    TabletReaderCache::Options cacheOptions;
    cacheOptions.numShards = 1;
    cacheOptions.maxEntries = 1;
    cacheOptions.executor = std::make_shared<folly::CPUThreadPoolExecutor>(1);
    cacheOptions.onCreate = [&](const CachedTabletReader& created) {
      tablet = &created;
      ++numTablets;
    };
    cacheOptions.onRelease = [](const CachedTabletReader& /*released*/) {};
    TabletReaderCache tabletReaderCache(cacheOptions);
    unregisterSelectiveNimbleReaderFactory();
    registerSelectiveNimbleReaderFactory(&tabletReaderCache);
    SCOPE_EXIT {
      unregisterSelectiveNimbleReaderFactory();
      registerSelectiveNimbleReaderFactory();
    };

    // The data cache outlives each case, so each case reads the file under its
    // own name, which keeps it from hitting the entries of an earlier case.
    const auto fileName =
        fmt::format("sharedTabletFile {}", testData.debugString());

    // Looks up 'key' through a new reader. The reader's file handle goes away
    // with the reader, while the shared tablet stays.
    const auto expectLookup = [&](int64_t key, int32_t expectedValue) {
      SCOPED_TRACE(fmt::format("key {}", key));
      auto readFile =
          std::make_shared<InMemoryReadFile>(std::string_view(sinkData_));
      const FileHandle fileHandle{
          readFile,
          StringIdLease(fileIds(), fileName),
          StringIdLease(fileIds(), "sharedTabletGroup")};
      dwio::common::ReaderOptions readerOptions(leafPool_.get());
      readerOptions.setFileFormat(FileFormat::NIMBLE);
      readerOptions.setLoadClusterIndex(true);
      // Reads only the footer at open. A larger read would also hold the only
      // stripe group, which the tablet then pins whatever the options say.
      readerOptions.setFooterSpeculativeIoSize(0);
      readerOptions.setPinMetadata(testData.pinMetadata);
      readerOptions.setPinIndex(testData.pinIndex);
      readerOptions.setCacheMetadata(testData.cacheMetadata);
      readerOptions.setCacheIndex(testData.cacheIndex);
      if (testData.cache()) {
        readerOptions.setFileHandle(&fileHandle);
        readerOptions.setCache(cache_.get());
      }
      auto reader =
          getReaderFactory(FileFormat::NIMBLE)
              ->createReader(
                  std::make_unique<BufferedInput>(
                      readFile, velox::FileIoContext{.pool = leafPool_.get()}),
                  readerOptions);
      RowReaderOptions rowReaderOpts;
      rowReaderOpts.setRequestedType(rowType);
      rowReaderOpts.setScanSpec(createScanSpec(rowType, {}));
      auto indexReader = reader->createIndexReader(rowReaderOpts);
      ASSERT_NE(indexReader, nullptr);

      auto bound = vectorMaker_->rowVector(
          {"key"}, {vectorMaker_->flatVector<int64_t>({key})});
      serializer::IndexBounds bounds;
      bounds.indexColumns = {"key"};
      bounds.set(
          serializer::IndexBound{bound, /*inclusive=*/true},
          serializer::IndexBound{bound, /*inclusive=*/true});
      indexReader->startLookup(bounds, {});
      ASSERT_TRUE(indexReader->hasNext());
      auto result = indexReader->next(10);
      ASSERT_NE(result, nullptr);
      ASSERT_EQ(result->output->size(), 1);
      EXPECT_EQ(
          result->output->childAt(1)->asFlatVector<int32_t>()->valueAt(0),
          expectedValue);
      EXPECT_FALSE(indexReader->hasNext());
    };

    const auto numNewEntries = cache_->refreshStats().numNew;
    expectLookup(/*key=*/2, /*expectedValue=*/20);
    ASSERT_EQ(numTablets, 1);
    const auto metadataBytes = tablet->metadataIoStats().rawBytesRead();
    const auto indexBytes = tablet->indexIoStats().rawBytesRead();
    EXPECT_GT(metadataBytes, 0);
    const auto cacheStats = cache_->refreshStats();
    // Only a tablet that caches metadata or the index adds entries to the data
    // cache: the stripe group that the lookup loads, or the index partition and
    // the key chunk that it reads.
    EXPECT_EQ(cacheStats.numNew > numNewEntries, testData.cache());

    // A second reader shares the tablet. Its cluster index keeps the loaded
    // partition, and the last decoded key chunk of the partition even when it
    // does not pin the index. The second lookup needs the same chunk of this
    // one-chunk file, so it reads no index data. Unless the tablet pins
    // metadata, the lookup loads the stripe group again, from the data cache
    // when the tablet caches metadata. A load from the data cache counts as
    // read bytes too.
    expectLookup(/*key=*/3, /*expectedValue=*/30);
    EXPECT_EQ(numTablets, 1);
    EXPECT_EQ(tablet->indexIoStats().rawBytesRead(), indexBytes);
    if (testData.pinMetadata) {
      EXPECT_EQ(tablet->metadataIoStats().rawBytesRead(), metadataBytes);
    } else {
      EXPECT_GT(tablet->metadataIoStats().rawBytesRead(), metadataBytes);
    }
    EXPECT_EQ(
        cache_->refreshStats().numHit > cacheStats.numHit,
        testData.cacheMetadata && !testData.pinMetadata);

    // A reader that does not load the cluster index builds its own tablet.
    const auto numLookups = tabletReaderCache.stats().numLookups;
    dwio::common::ReaderOptions readerOptions(leafPool_.get());
    readerOptions.setFileFormat(FileFormat::NIMBLE);
    auto reader = getReaderFactory(FileFormat::NIMBLE)
                      ->createReader(
                          std::make_unique<BufferedInput>(
                              std::make_shared<InMemoryReadFile>(
                                  std::string_view(sinkData_)),
                              velox::FileIoContext{.pool = leafPool_.get()}),
                          readerOptions);
    EXPECT_EQ(reader->numberOfRows().value(), 3);
    EXPECT_EQ(tabletReaderCache.stats().numLookups, numLookups);
  }
}

namespace {

// Reads through 'stream', and counts itself in 'numLiveStreams[load]' while it
// is alive.
class LiveCountedStream : public SeekableInputStream {
 public:
  LiveCountedStream(
      std::unique_ptr<SeekableInputStream> stream,
      std::shared_ptr<std::vector<int64_t>> numLiveStreams,
      size_t load)
      : stream_{std::move(stream)},
        numLiveStreams_{std::move(numLiveStreams)},
        load_{load} {
    ++(*numLiveStreams_)[load_];
  }

  ~LiveCountedStream() override {
    --(*numLiveStreams_)[load_];
  }

  bool Next(const void** data, int32_t* size) override {
    return stream_->Next(data, size);
  }

  void BackUp(int32_t count) override {
    stream_->BackUp(count);
  }

  bool SkipInt64(int64_t count) override {
    return stream_->SkipInt64(count);
  }

  int64_t ByteCount() const override {
    return stream_->ByteCount();
  }

  void seekToPosition(PositionProvider& position) override {
    stream_->seekToPosition(position);
  }

  std::string getName() const override {
    return stream_->getName();
  }

  size_t positionSize() const override {
    return stream_->positionSize();
  }

 private:
  const std::unique_ptr<SeekableInputStream> stream_;
  const std::shared_ptr<std::vector<int64_t>> numLiveStreams_;
  // The number of loads before 'stream_' was enqueued.
  const size_t load_;
};

// Counts the streams that a reader tree enqueues in vain or keeps too long:
//
// - A stream enqueued again before the load that reads it. A reader tree
//   enqueues each stream it reads once per stripe, so a stream enqueued again
//   was enqueued for a reader that was then discarded.
// - A stream of an earlier stripe that is still alive when the next stripe
//   loads. A reader kept for a later stripe must not keep the data it read.
class StreamCountingInput : public DirectBufferedInput {
 public:
  using DirectBufferedInput::DirectBufferedInput;

  std::unique_ptr<SeekableInputStream> enqueue(
      velox::common::Region region,
      const StreamIdentifier* sid) override {
    if (sid != nullptr && !enqueuedStreams_.insert(sid->getId()).second) {
      ++numRepeatedEnqueues_;
    }
    auto stream = DirectBufferedInput::enqueue(region, sid);
    if (sid == nullptr || stream == nullptr) {
      return stream;
    }
    return std::make_unique<LiveCountedStream>(
        std::move(stream), numLiveStreams_, numLiveStreams_->size() - 1);
  }

  void load(const LogType logType) override {
    // The streams enqueued before the last load belong to earlier stripes.
    int64_t numStaleStreams{0};
    for (size_t load = 0; load + 1 < numLiveStreams_->size(); ++load) {
      numStaleStreams += (*numLiveStreams_)[load];
    }
    maxStaleStreams_ = std::max(maxStaleStreams_, numStaleStreams);
    numLiveStreams_->emplace_back(0);
    enqueuedStreams_.clear();
    DirectBufferedInput::load(logType);
  }

  int64_t numRepeatedEnqueues() const {
    return numRepeatedEnqueues_;
  }

  // Returns the most streams of earlier stripes that were alive at a load.
  int64_t maxStaleStreams() const {
    return maxStaleStreams_;
  }

 private:
  // The live streams, by the number of loads before they were enqueued. The
  // last entry counts the streams enqueued since the last load.
  const std::shared_ptr<std::vector<int64_t>> numLiveStreams_{
      std::make_shared<std::vector<int64_t>>(1, 0)};
  // The streams enqueued since the last load.
  std::set<int32_t> enqueuedStreams_;
  int64_t numRepeatedEnqueues_{0};
  int64_t maxStaleStreams_{0};
};

} // namespace

TEST_F(E2EIndexTestBase, indexLookupsReuseFlatMapKeyReaders) {
  constexpr int32_t kNumStripes{5};
  constexpr int32_t kRowsPerStripe{4};
  auto rowType = ROW({
      {"key", BIGINT()},
      {"features", MAP(INTEGER(), ARRAY(BIGINT()))},
      {"scores", MAP(INTEGER(), REAL())},
      {"labels", MAP(INTEGER(), ARRAY(VARCHAR()))},
  });

  // Reads each map as a struct with one field per key.
  auto structType = ROW({
      {"key", BIGINT()},
      {"features", ROW({"1", "2", "3"}, ARRAY(BIGINT()))},
      {"scores", ROW({"1", "2"}, REAL())},
      {"labels", ROW({"1", "2"}, ARRAY(VARCHAR()))},
  });

  // A map column of 'rowType'.
  struct Column {
    // The rows of each stripe that have each key, one string per key and one
    // character per stripe: 'a' for every row, 'h' for rows 0 and 1, and '-'
    // for none.
    std::vector<std::string> presence;

    // Returns the values of key 'key' in the rows of 'stripe' as if every row
    // had the key.
    std::function<VectorPtr(int32_t stripe, int32_t key)> makeValues;
  };
  const auto hasKey =
      [](const std::string& presence, int32_t stripe, int32_t row) {
        return presence[stripe] == 'a' || (presence[stripe] == 'h' && row < 2);
      };

  // A writer that skips constant in-map streams writes the in-map stream of a
  // key only in its 'h' stripes, so the reader of a key that moves between 'a'
  // and 'h' stripes is built anew.
  const std::vector<Column> columns{
      {{"a-aah", "aah-h", "-haha"},
       [&](int32_t stripe, int32_t key) {
         std::vector<std::optional<std::vector<std::optional<int64_t>>>> values;
         for (int32_t row = 0; row < kRowsPerStripe; ++row) {
           // Key 3 has only empty arrays in stripe 3. That stripe has no
           // elements stream for the key, so its reader is built anew there,
           // with a NullColumnReader for the elements, which stripe 4 cannot
           // rebind either.
           if (key == 3 && (stripe == 3 || (stripe == 2 && row == 0))) {
             values.emplace_back(std::vector<std::optional<int64_t>>{});
           } else if (stripe == 1 && row == 2) {
             values.emplace_back(
                 std::vector<std::optional<int64_t>>{std::nullopt, key});
           } else {
             values.emplace_back(
                 std::vector<std::optional<int64_t>>{
                     stripe * 100 + row * 10 + key, key});
           }
         }
         return vectorMaker_->arrayVectorNullable<int64_t>(values);
       }},
      {{"aa-aa", "-hhah"},
       [&](int32_t stripe, int32_t key) {
         std::vector<std::optional<float>> values;
         for (int32_t row = 0; row < kRowsPerStripe; ++row) {
           if (stripe == 3 && row == 2 && key == 1) {
             values.emplace_back(std::nullopt);
           } else {
             values.emplace_back(
                 static_cast<float>(stripe * 100 + row * 10 + key) / 10.0f);
           }
         }
         return vectorMaker_->flatVectorNullable<float>(values);
       }},

      // No reader of strings can be rebound, so the reader of every key is
      // built anew in every stripe.
      {{"aahaa", "h-ah-"},
       [&](int32_t stripe, int32_t key) {
         std::vector<std::optional<std::vector<std::optional<StringView>>>>
             values;
         for (int32_t row = 0; row < kRowsPerStripe; ++row) {
           // Short enough for StringView to inline.
           const auto label = fmt::format("{}.{}.{}", stripe, row, key);
           values.emplace_back(
               std::vector<std::optional<StringView>>{StringView(label)});
         }
         return vectorMaker_->arrayVectorNullable<StringView>(
             values, ARRAY(VARCHAR()));
       }},
  };

  // The rows of each stripe as written, and as read with the maps as structs.
  std::vector<RowVectorPtr> mapBatches;
  std::vector<RowVectorPtr> structBatches;
  for (int32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    std::vector<int64_t> keys;
    keys.reserve(kRowsPerStripe);
    for (int32_t row = 0; row < kRowsPerStripe; ++row) {
      keys.push_back(stripe * 10 + row);
    }
    std::vector<VectorPtr> maps{vectorMaker_->flatVector<int64_t>(keys)};
    std::vector<VectorPtr> structs{maps[0]};
    for (const auto& column : columns) {
      const auto numKeys = static_cast<int32_t>(column.presence.size());

      // A struct read returns null in the rows that lack the key.
      std::vector<VectorPtr> fields;
      for (int32_t key = 1; key <= numKeys; ++key) {
        auto field = column.makeValues(stripe, key);
        for (int32_t row = 0; row < kRowsPerStripe; ++row) {
          if (!hasKey(column.presence[key - 1], stripe, row)) {
            field->setNull(row, /*isNull=*/true);
          }
        }
        fields.push_back(std::move(field));
      }
      std::vector<vector_size_t> offsets;
      std::vector<int32_t> mapKeys;
      auto mapValues =
          BaseVector::create(fields[0]->type(), /*size=*/0, leafPool_.get());
      for (int32_t row = 0; row < kRowsPerStripe; ++row) {
        offsets.push_back(static_cast<vector_size_t>(mapKeys.size()));
        for (int32_t key = 1; key <= numKeys; ++key) {
          if (hasKey(column.presence[key - 1], stripe, row)) {
            const auto entry = static_cast<vector_size_t>(mapKeys.size());
            mapValues->resize(entry + 1);
            mapValues->copy(fields[key - 1].get(), entry, row, /*count=*/1);
            mapKeys.push_back(key);
          }
        }
      }
      maps.push_back(vectorMaker_->mapVector(
          offsets, vectorMaker_->flatVector<int32_t>(mapKeys), mapValues));
      const auto& fieldNames =
          structType->childAt(static_cast<uint32_t>(structs.size()))
              ->asRow()
              .names();
      structs.push_back(vectorMaker_->rowVector(fieldNames, fields));
    }
    mapBatches.push_back(vectorMaker_->rowVector(rowType->names(), maps));
    structBatches.push_back(
        vectorMaker_->rowVector(structType->names(), structs));
  }

  // Writes each batch as one stripe.
  const auto writeFile = [&](bool skipConstantInMapStreams) {
    sinkData_.clear();
    WriterOptions options;
    options.clusterIndexConfig =
        ClusterIndexConfigBuilder{}
            .withKeyColumns({"key"})
            .withSortOrders({SortOrder{.ascending = true}})
            .withEnforceKeyOrder(true)
            .build();
    for (const auto* name : {"features", "scores", "labels"}) {
      options.flatMapColumns.emplace(name, std::set<std::string>{});
    }
    options.skipConstantFlatMapInMapStreams = skipConstantInMapStreams;
    options.flushPolicyFactory = []() {
      return std::make_unique<LambdaFlushPolicy>(
          [](const StripeProgress&) { return true; },
          [](const StripeProgress&) { return true; });
    };
    Writer writer(
        rowType,
        std::make_unique<InMemoryWriteFile>(&sinkData_),
        *rootPool_,
        std::move(options));
    for (const auto& batch : mapBatches) {
      writer.write(batch);
    }
    writer.close();
  };

  // Looks up rows 0 and 2 of every stripe in one batch, so one reader reads
  // all the stripes and leaves rows of each stripe unread when it moves on.
  const std::vector<int32_t> lookupRows{0, 2};
  std::vector<int64_t> lookupKeys;
  for (int32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    for (const auto row : lookupRows) {
      lookupKeys.push_back(stripe * 10 + row);
    }
  }
  auto bound = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>(lookupKeys)});
  serializer::IndexBounds bounds;
  bounds.indexColumns = {"key"};
  bounds.set(
      serializer::IndexBound{bound, /*inclusive=*/true},
      serializer::IndexBound{bound, /*inclusive=*/true});

  struct TestParam {
    bool skipConstantInMapStreams;
    bool flatMapAsStruct;

    // Key readers reused by a later stripe instead of built anew.
    int64_t numReusedKeyNodes;

    std::string debugString() const {
      return fmt::format(
          "skipConstantInMapStreams {}, flatMapAsStruct {}, numReusedKeyNodes {}",
          skipConstantInMapStreams,
          flatMapAsStruct,
          numReusedKeyNodes);
    }
  };

  // Without skipping, the feature readers are reused 7 times and the score
  // readers 6 times. Skipping builds anew the readers of the keys that move
  // between 'a' and 'h' stripes, which leaves 4 and 4.
  const std::vector<TestParam> testSettings{
      {false, false, 13},
      {false, true, 13},
      {true, false, 8},
      {true, true, 8},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    writeFile(testData.skipConstantInMapStreams);
    const auto& outputType = testData.flatMapAsStruct ? structType : rowType;
    const auto& expectedBatches =
        testData.flatMapAsStruct ? structBatches : mapBatches;
    auto scanSpec = createScanSpec(outputType, {});
    if (testData.flatMapAsStruct) {
      for (const auto* name : {"features", "scores", "labels"}) {
        scanSpec->childByName(name)->setFlatMapAsStruct(true);
      }
    }

    // Reads like createReader(), through an input that counts the streams
    // enqueued again and the streams of earlier stripes still alive. The
    // reader would read a file this small in one piece through another input
    // instead.
    dwio::common::ReaderOptions readerOptions(leafPool_.get());
    readerOptions.setDataIoStats(dataIoStats_);
    readerOptions.setMetadataIoStats(metadataIoStats_);
    readerOptions.setIndexIoStats(indexIoStats_);
    readerOptions.setFileFormat(FileFormat::NIMBLE);
    readerOptions.setLoadClusterIndex(true);
    readerOptions.setFilePreloadThreshold(0);
    io::ReaderOptions ioReaderOptions(leafPool_.get());
    ioReaderOptions.setDataIoStats(dataIoStats_);
    ioReaderOptions.setMetadataIoStats(metadataIoStats_);
    const auto readerId = readerIdCounter_++;
    auto input = std::make_unique<StreamCountingInput>(
        std::make_shared<InMemoryReadFile>(std::string_view(sinkData_)),
        MetricsLog::voidLog(),
        StringIdLease(fileIds(), fmt::format("testFile_{}", readerId)),
        scanTracker_,
        StringIdLease(fileIds(), fmt::format("testGroup_{}", readerId)),
        dataIoStats_,
        /*ioStats=*/nullptr,
        ioExecutor_.get(),
        ioReaderOptions,
        FileIoContext{.pool = &ioReaderOptions.memoryPool()});
    const auto* countingInput = input.get();
    auto reader = getReaderFactory(FileFormat::NIMBLE)
                      ->createReader(std::move(input), readerOptions);
    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setRequestedType(outputType);
    rowReaderOpts.setScanSpec(std::move(scanSpec));
    auto indexReader = reader->createIndexReader(rowReaderOpts);
    ASSERT_NE(indexReader, nullptr);
    indexReader->startLookup(bounds, {});

    vector_size_t numRows{0};
    while (indexReader->hasNext()) {
      auto result = indexReader->next(1'000);
      ASSERT_NE(result, nullptr);
      for (vector_size_t row = 0; row < result->output->size(); ++row) {
        const auto lookup = numRows + row;
        const auto& expected = expectedBatches[lookup / lookupRows.size()];
        const auto expectedRow = lookupRows[lookup % lookupRows.size()];
        ASSERT_TRUE(
            result->output->equalValueAt(expected.get(), row, expectedRow))
            << "lookup " << lookup << ": " << result->output->toString(row)
            << " vs " << expected->toString(expectedRow);
      }
      numRows += result->output->size();
    }
    EXPECT_EQ(numRows, lookupKeys.size());

    const auto stats = indexReader->stats();
    const auto it = stats.find(
        std::string(SelectiveNimbleIndexReader::kNumReusedFlatMapKeyNodes));
    ASSERT_NE(it, stats.end());
    EXPECT_EQ(it->second.sum, testData.numReusedKeyNodes);

    // A rebind that fails enqueues no stream, so the reader built instead
    // enqueues each stream once.
    EXPECT_EQ(countingInput->numRepeatedEnqueues(), 0);

    // A key reader kept for a later stripe drops the streams of the stripe it
    // read, for example the reader of features key 1 while stripe 1, which
    // lacks the key, loads.
    EXPECT_EQ(countingInput->maxStaleStreams(), 0);
  }
}

namespace {

// The rows that one index lookup returns, with the request of each row and the
// stats of the reader after the lookup.
struct LookupRows {
  std::vector<RowVectorPtr> outputs;
  std::vector<vector_size_t> requests;
  folly::F14FastMap<std::string, RuntimeMetric> stats;

  // Returns the sum of the stat 'name', or 0 when the reader reports none.
  int64_t statSum(std::string_view name) const {
    const auto it = stats.find(std::string(name));
    return it == stats.end() ? 0 : it->second.sum;
  }
};

// Runs the lookup of 'bounds' through 'indexReader' in batches of up to
// 'maxOutputRows' rows.
LookupRows readLookup(
    velox::dwio::common::IndexReader& indexReader,
    const serializer::IndexBounds& bounds,
    vector_size_t maxOutputRows) {
  indexReader.startLookup(bounds, {});
  LookupRows rows;
  while (indexReader.hasNext()) {
    auto result = indexReader.next(maxOutputRows);
    if (result == nullptr) {
      break;
    }
    const auto* inputHits = result->inputHits->as<vector_size_t>();
    for (vector_size_t row = 0; row < result->output->size(); ++row) {
      rows.requests.push_back(inputHits[row]);
    }
    rows.outputs.push_back(result->output);
  }
  rows.stats = indexReader.stats();
  return rows;
}

// Expects 'actual' to return the rows of 'expected', for the same requests.
void expectSameLookupRows(
    const LookupRows& expected,
    const LookupRows& actual) {
  ASSERT_EQ(actual.requests, expected.requests);
  size_t expectedBatch{0};
  size_t actualBatch{0};
  vector_size_t expectedRow{0};
  vector_size_t actualRow{0};
  for (size_t i = 0; i < expected.requests.size(); ++i) {
    while (expectedRow == expected.outputs[expectedBatch]->size()) {
      ++expectedBatch;
      expectedRow = 0;
    }
    while (actualRow == actual.outputs[actualBatch]->size()) {
      ++actualBatch;
      actualRow = 0;
    }
    const auto& actualOutput = actual.outputs[actualBatch];
    const auto& expectedOutput = expected.outputs[expectedBatch];
    ASSERT_TRUE(actualOutput->equalValueAt(
        expectedOutput.get(), actualRow, expectedRow))
        << "row " << i << ": " << actualOutput->toString(actualRow) << " vs "
        << expectedOutput->toString(expectedRow);
    ++expectedRow;
    ++actualRow;
  }
}

// Returns writer options that write each batch as one stripe, with a cluster
// index on column 'key'.
WriterOptions indexedStripePerBatchOptions() {
  WriterOptions options;
  options.clusterIndexConfig =
      ClusterIndexConfigBuilder{}
          .withKeyColumns({"key"})
          .withSortOrders({SortOrder{.ascending = true}})
          .withEnforceKeyOrder(true)
          .build();
  options.flushPolicyFactory = []() {
    return std::make_unique<LambdaFlushPolicy>(
        [](const StripeProgress&) { return true; },
        [](const StripeProgress&) { return true; });
  };
  return options;
}

// Returns a scan spec that reads every field of 'rowType'. Unlike
// createScanSpec(), it marks map keys, map values and array elements as such,
// so that a filter on map keys, the subfield pruning of a map, is not a row
// filter to ScanSpec::hasFilter().
std::shared_ptr<ScanSpec> makeScanSpec(const RowTypePtr& rowType) {
  auto scanSpec = std::make_shared<ScanSpec>("root");
  scanSpec->addAllChildFields(*rowType);
  return scanSpec;
}

} // namespace

// Lookups through encoding views return the rows that column readers return:
// for maps with integer and string keys, for maps cut to some keys by subfield
// pruning, for maps read as structs of every key or of some keys in another
// order, with a key that the file lacks, next to a map read as a map, a
// constant column, duplicate and missing lookup keys, and batches of a few
// rows.
TEST_F(E2EIndexTestBase, encodingViewLookupsMatchColumnReaders) {
  constexpr int32_t kNumStripes{4};
  constexpr int32_t kRowsPerStripe{5};
  auto rowType = ROW({
      {"key", BIGINT()},
      {"name", VARCHAR()},
      {"day", DATE()},
      {"features", MAP(INTEGER(), BIGINT())},
      {"scores", MAP(INTEGER(), REAL())},
      {"labels", MAP(VARCHAR(), BIGINT())},
  });

  // Each key of each map is in some rows only.
  std::vector<RowVectorPtr> batches;
  for (int32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    std::vector<int64_t> keys;
    std::vector<std::optional<std::string>> names;
    std::vector<int32_t> days;
    std::vector<vector_size_t> featureOffsets;
    std::vector<int32_t> featureKeys;
    std::vector<int64_t> featureValues;
    std::vector<vector_size_t> scoreOffsets;
    std::vector<int32_t> scoreKeys;
    std::vector<float> scoreValues;
    std::vector<vector_size_t> labelOffsets;
    std::vector<std::string> labelKeys;
    std::vector<int64_t> labelValues;
    for (int32_t row = 0; row < kRowsPerStripe; ++row) {
      keys.push_back(stripe * 10 + row);
      names.push_back(
          row % 4 == 3
              ? std::nullopt
              : std::optional<std::string>(fmt::format("n{}.{}", stripe, row)));
      days.push_back(stripe * 100 + row);
      featureOffsets.push_back(static_cast<vector_size_t>(featureKeys.size()));
      for (int32_t key = 1; key <= 3; ++key) {
        if ((stripe + row + key) % 3 != 0) {
          featureKeys.push_back(key);
          featureValues.push_back(stripe * 1'000 + row * 10 + key);
        }
      }
      scoreOffsets.push_back(static_cast<vector_size_t>(scoreKeys.size()));
      for (int32_t key = 1; key <= 2; ++key) {
        if ((row + key) % 2 == 0 || stripe == 3) {
          scoreKeys.push_back(key);
          scoreValues.push_back(
              static_cast<float>(stripe * 100 + row * 10 + key) / 10.0f);
        }
      }
      labelOffsets.push_back(static_cast<vector_size_t>(labelKeys.size()));
      for (int32_t key = 0; key < 3; ++key) {
        if ((stripe * 2 + row + key) % 3 != 1) {
          labelKeys.emplace_back(1, static_cast<char>('a' + key));
          labelValues.push_back(stripe * 1'000 + row * 10 + key);
        }
      }
    }
    auto features = vectorMaker_->mapVector(
        featureOffsets,
        vectorMaker_->flatVector<int32_t>(featureKeys),
        vectorMaker_->flatVector<int64_t>(featureValues));
    if (stripe == 1) {
      features->setNull(2, /*isNull=*/true);
    }
    batches.push_back(vectorMaker_->rowVector(
        rowType->names(),
        {vectorMaker_->flatVector<int64_t>(keys),
         vectorMaker_->flatVectorNullable<std::string>(names),
         vectorMaker_->flatVector<int32_t>(days, DATE()),
         features,
         vectorMaker_->mapVector(
             scoreOffsets,
             vectorMaker_->flatVector<int32_t>(scoreKeys),
             vectorMaker_->flatVector<float>(scoreValues)),
         vectorMaker_->mapVector(
             labelOffsets,
             vectorMaker_->flatVector<std::string>(labelKeys),
             vectorMaker_->flatVector<int64_t>(labelValues))}));
  }
  {
    auto options = indexedStripePerBatchOptions();
    for (const auto* name : {"features", "scores", "labels"}) {
      options.flatMapColumns.emplace(name, std::set<std::string>{});
    }
    Writer writer(
        rowType,
        std::make_unique<InMemoryWriteFile>(&sinkData_),
        *rootPool_,
        std::move(options));
    for (const auto& batch : batches) {
      writer.write(batch);
    }
    writer.close();
  }

  // Keys of several stripes out of order, with a duplicate and a key that no
  // row has.
  const std::vector<int64_t> lookupKeys{0, 12, 12, 31, 99, 3, 20, 34, 1};
  auto bound = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>(lookupKeys)});
  serializer::IndexBounds bounds;
  bounds.indexColumns = {"key"};
  bounds.set(
      serializer::IndexBound{bound, /*inclusive=*/true},
      serializer::IndexBound{bound, /*inclusive=*/true});

  auto structType = ROW({
      {"key", BIGINT()},
      {"name", VARCHAR()},
      {"day", DATE()},
      {"features", ROW({"1", "2", "3"}, BIGINT())},
      {"scores", ROW({"1", "2"}, REAL())},
      {"labels", MAP(VARCHAR(), BIGINT())},
  });
  // Some keys in another order, a key that the file lacks, and a constant
  // column that the file lacks.
  auto subsetType = ROW({
      {"key", BIGINT()},
      {"name", VARCHAR()},
      {"day", DATE()},
      {"features", ROW({"3", "1", "9"}, BIGINT())},
      {"scores", ROW({"2"}, REAL())},
      {"labels", MAP(VARCHAR(), BIGINT())},
      {"part", VARCHAR()},
  });
  const auto asStruct = [](ScanSpec& spec) {
    for (const auto* name : {"features", "scores"}) {
      spec.childByName(name)->setFlatMapAsStruct(true);
    }
  };
  const auto asStructWithConstant = [&](ScanSpec& spec) {
    asStruct(spec);
    spec.childByName("part")->setConstantValue(
        BaseVector::createConstant(
            VARCHAR(), velox::Variant("p1"), 1, leafPool_.get()));
  };
  // Keys 1 and 3 of features, key 2 of scores, and keys "b" and "c" of labels.
  const auto someKeys = [](ScanSpec& spec) {
    spec.childByName("features")
        ->childByName(ScanSpec::kMapKeysFieldName)
        ->setFilter(createBigintValues({1, 3}, /*nullAllowed=*/false));
    spec.childByName("scores")
        ->childByName(ScanSpec::kMapKeysFieldName)
        ->setFilter(std::make_unique<BigintRange>(2, 2, /*nullAllowed=*/false));
    spec.childByName("labels")
        ->childByName(ScanSpec::kMapKeysFieldName)
        ->setFilter(
            std::make_unique<BytesValues>(
                std::vector<std::string>{"b", "c"}, /*nullAllowed=*/false));
  };

  struct TestParam {
    std::string name;
    RowTypePtr outputType;
    std::function<void(ScanSpec&)> configureSpec;
    vector_size_t maxOutputRows;

    std::string debugString() const {
      return fmt::format("{}, maxOutputRows {}", name, maxOutputRows);
    }
  };
  const std::vector<TestParam> testSettings{
      {"map", rowType, nullptr, 1'000},
      {"map", rowType, nullptr, 2},
      {"map of some keys", rowType, someKeys, 1'000},
      {"map of some keys", rowType, someKeys, 2},
      {"struct", structType, asStruct, 1'000},
      {"struct", structType, asStruct, 2},
      {"struct subset", subsetType, asStructWithConstant, 1'000},
      {"struct subset", subsetType, asStructWithConstant, 3},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto lookUp = [&](bool encodingView) {
      auto reader = createReader();
      auto scanSpec = makeScanSpec(testData.outputType);
      if (testData.configureSpec != nullptr) {
        testData.configureSpec(*scanSpec);
      }
      RowReaderOptions rowReaderOpts;
      rowReaderOpts.setRequestedType(testData.outputType);
      rowReaderOpts.setScanSpec(std::move(scanSpec));
      rowReaderOpts.setNimbleIndexLookupEncodingView(encodingView);
      auto indexReader = reader->createIndexReader(rowReaderOpts);
      VELOX_CHECK_NOT_NULL(indexReader);
      return readLookup(*indexReader, bounds, testData.maxOutputRows);
    };
    const auto expected = lookUp(/*encodingView=*/false);
    const auto actual = lookUp(/*encodingView=*/true);

    // Every lookup key but 99 has one row.
    EXPECT_EQ(expected.requests.size(), lookupKeys.size() - 1);
    expectSameLookupRows(expected, actual);
    EXPECT_GT(
        actual.statSum(SelectiveNimbleIndexReader::kNumEncodingViewStripes), 0);
    EXPECT_EQ(
        actual.statSum(SelectiveNimbleIndexReader::kNumEncodingViewFallbacks),
        0);
    EXPECT_EQ(
        actual.statSum(
            SelectiveNimbleIndexReader::kNumEncodingViewIneligibleReaders),
        0);
    EXPECT_EQ(
        expected.statSum(SelectiveNimbleIndexReader::kNumEncodingViewStripes),
        0);
  }
}

// A lookup through encoding views that reaches an encoding without a view, here
// Prefix, switches the reader to column readers, which return the same rows,
// and the reader keeps them for later lookups.
TEST_F(E2EIndexTestBase, encodingViewLookupsFallBackToColumnReaders) {
  constexpr int32_t kNumStripes{3};
  constexpr int32_t kRowsPerStripe{4};
  auto rowType = ROW({
      {"name", VARCHAR()},
      {"key", BIGINT()},
      {"value", BIGINT()},
  });
  std::vector<RowVectorPtr> batches;
  std::vector<int64_t> lookupKeys;
  for (int32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    std::vector<std::string> names;
    std::vector<int64_t> keys;
    std::vector<int64_t> values;
    for (int32_t row = 0; row < kRowsPerStripe; ++row) {
      names.emplace_back(fmt::format("n{}.{}", stripe, row));
      keys.push_back(stripe * 10 + row);
      values.push_back(stripe * 100 + row);
      lookupKeys.push_back(stripe * 10 + row);
    }
    batches.push_back(vectorMaker_->rowVector(
        rowType->names(),
        {vectorMaker_->flatVector<std::string>(names),
         vectorMaker_->flatVector<int64_t>(keys),
         vectorMaker_->flatVector<int64_t>(values)}));
  }
  {
    // Encodes the names, the first column, with Prefix.
    auto options = indexedStripePerBatchOptions();
    using StreamLayouts = std::
        unordered_map<EncodingLayoutTree::StreamIdentifier, EncodingLayout>;
    options.encodingLayoutTree.emplace(
        Kind::Row,
        StreamLayouts{},
        "",
        std::vector<EncodingLayoutTree>{EncodingLayoutTree{
            Kind::Scalar,
            StreamLayouts{
                {EncodingLayoutTree::StreamIdentifiers::Scalar::ScalarStream,
                 EncodingLayout{
                     EncodingType::Prefix, {}, CompressionType::Uncompressed}}},
            "name"}});
    Writer writer(
        rowType,
        std::make_unique<InMemoryWriteFile>(&sinkData_),
        *rootPool_,
        std::move(options));
    for (const auto& batch : batches) {
      writer.write(batch);
    }
    writer.close();
  }

  auto bound = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>(lookupKeys)});
  serializer::IndexBounds bounds;
  bounds.indexColumns = {"key"};
  bounds.set(
      serializer::IndexBound{bound, /*inclusive=*/true},
      serializer::IndexBound{bound, /*inclusive=*/true});
  const auto makeIndexReader = [&](Reader& reader, bool encodingView) {
    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setRequestedType(rowType);
    rowReaderOpts.setScanSpec(createScanSpec(rowType, {}));
    rowReaderOpts.setNimbleIndexLookupEncodingView(encodingView);
    auto indexReader = reader.createIndexReader(rowReaderOpts);
    VELOX_CHECK_NOT_NULL(indexReader);
    return indexReader;
  };

  auto columnReader = createReader();
  auto columnIndexReader =
      makeIndexReader(*columnReader, /*encodingView=*/false);
  const auto expected =
      readLookup(*columnIndexReader, bounds, /*maxOutputRows=*/1);
  ASSERT_EQ(expected.requests.size(), lookupKeys.size());

  // Returns one request per batch, so the column readers continue a lookup.
  auto viewReader = createReader();
  auto viewIndexReader = makeIndexReader(*viewReader, /*encodingView=*/true);
  const auto actual = readLookup(*viewIndexReader, bounds, /*maxOutputRows=*/1);
  expectSameLookupRows(expected, actual);
  EXPECT_EQ(
      actual.statSum(SelectiveNimbleIndexReader::kNumEncodingViewFallbacks), 1);
  EXPECT_EQ(
      actual.statSum(SelectiveNimbleIndexReader::kNumEncodingViewStripes), 0);

  // The next lookup reads through column readers from the start.
  const auto again =
      readLookup(*viewIndexReader, bounds, /*maxOutputRows=*/1'000);
  expectSameLookupRows(expected, again);
  EXPECT_EQ(
      again.statSum(SelectiveNimbleIndexReader::kNumEncodingViewFallbacks), 1);
}

// A lookup with a filter reads through column readers even when the options
// enable encoding views.
TEST_F(E2EIndexTestBase, encodingViewLookupsWithFiltersUseColumnReaders) {
  constexpr int32_t kNumStripes{2};
  constexpr int32_t kRowsPerStripe{4};
  auto rowType = ROW({{"key", BIGINT()}, {"value", BIGINT()}});
  std::vector<RowVectorPtr> batches;
  std::vector<int64_t> lookupKeys;
  for (int32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    std::vector<int64_t> keys;
    std::vector<int64_t> values;
    for (int32_t row = 0; row < kRowsPerStripe; ++row) {
      keys.push_back(stripe * 10 + row);
      values.push_back(stripe * 100 + row);
      lookupKeys.push_back(stripe * 10 + row);
    }
    batches.push_back(vectorMaker_->rowVector(
        rowType->names(),
        {vectorMaker_->flatVector<int64_t>(keys),
         vectorMaker_->flatVector<int64_t>(values)}));
  }
  {
    Writer writer(
        rowType,
        std::make_unique<InMemoryWriteFile>(&sinkData_),
        *rootPool_,
        indexedStripePerBatchOptions());
    for (const auto& batch : batches) {
      writer.write(batch);
    }
    writer.close();
  }

  auto bound = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>(lookupKeys)});
  serializer::IndexBounds bounds;
  bounds.indexColumns = {"key"};
  bounds.set(
      serializer::IndexBound{bound, /*inclusive=*/true},
      serializer::IndexBound{bound, /*inclusive=*/true});
  const auto lookUp = [&](bool encodingView) {
    std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
    filters["value"] =
        std::make_unique<BigintRange>(2, 102, /*nullAllowed=*/false);
    auto reader = createReader();
    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setRequestedType(rowType);
    rowReaderOpts.setScanSpec(createScanSpec(rowType, filters));
    rowReaderOpts.setNimbleIndexLookupEncodingView(encodingView);
    auto indexReader = reader->createIndexReader(rowReaderOpts);
    VELOX_CHECK_NOT_NULL(indexReader);
    return readLookup(*indexReader, bounds, /*maxOutputRows=*/1'000);
  };
  const auto expected = lookUp(/*encodingView=*/false);
  // Values 2, 3, 100, 101 and 102 pass the filter.
  EXPECT_EQ(expected.requests.size(), 5);
  const auto actual = lookUp(/*encodingView=*/true);
  expectSameLookupRows(expected, actual);
  EXPECT_EQ(
      actual.statSum(
          SelectiveNimbleIndexReader::kNumEncodingViewIneligibleReaders),
      1);
  EXPECT_EQ(
      actual.statSum(SelectiveNimbleIndexReader::kNumEncodingViewStripes), 0);
}

// A lookup that prunes values nested in a column, which column readers prune
// and encoding views do not, reads through column readers even when the
// options enable encoding views: a filter on the keys of a map that the file
// does not flatten, or on the keys of a FlatMap that keeps none of them, a
// pruned field of a struct, and a limit on the elements of an array.
TEST_F(E2EIndexTestBase, encodingViewLookupsWithPrunedValuesUseColumnReaders) {
  constexpr int32_t kNumStripes{2};
  constexpr int32_t kRowsPerStripe{4};
  auto rowType = ROW({
      {"key", BIGINT()},
      {"tags", MAP(INTEGER(), BIGINT())},
      {"features", MAP(INTEGER(), BIGINT())},
      {"point", ROW({"x", "y"}, BIGINT())},
      {"values", ARRAY(BIGINT())},
  });

  // Each map has keys 1 and 2 in every row, and each array 2 elements.
  std::vector<RowVectorPtr> batches;
  std::vector<int64_t> lookupKeys;
  for (int32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    std::vector<int64_t> keys;
    std::vector<vector_size_t> offsets;
    std::vector<int32_t> mapKeys;
    std::vector<int64_t> values;
    for (int32_t row = 0; row < kRowsPerStripe; ++row) {
      const int64_t key = stripe * 10 + row;
      keys.push_back(key);
      lookupKeys.push_back(key);
      offsets.push_back(static_cast<vector_size_t>(values.size()));
      for (int32_t mapKey = 1; mapKey <= 2; ++mapKey) {
        mapKeys.push_back(mapKey);
        values.push_back(key * 10 + mapKey);
      }
    }
    auto map = vectorMaker_->mapVector(
        offsets,
        vectorMaker_->flatVector<int32_t>(mapKeys),
        vectorMaker_->flatVector<int64_t>(values));
    batches.push_back(vectorMaker_->rowVector(
        rowType->names(),
        {vectorMaker_->flatVector<int64_t>(keys),
         map,
         map,
         vectorMaker_->rowVector(
             {"x", "y"},
             {vectorMaker_->flatVector<int64_t>(keys),
              vectorMaker_->flatVector<int64_t>(keys)}),
         vectorMaker_->arrayVector(
             offsets, vectorMaker_->flatVector<int64_t>(values))}));
  }
  {
    auto options = indexedStripePerBatchOptions();
    options.flatMapColumns.emplace("features", std::set<std::string>{});
    Writer writer(
        rowType,
        std::make_unique<InMemoryWriteFile>(&sinkData_),
        *rootPool_,
        std::move(options));
    for (const auto& batch : batches) {
      writer.write(batch);
    }
    writer.close();
  }

  auto bound = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>(lookupKeys)});
  serializer::IndexBounds bounds;
  bounds.indexColumns = {"key"};
  bounds.set(
      serializer::IndexBound{bound, /*inclusive=*/true},
      serializer::IndexBound{bound, /*inclusive=*/true});

  struct TestParam {
    std::string name;
    std::function<void(ScanSpec&)> pruneValues;

    std::string debugString() const {
      return name;
    }
  };
  const std::vector<TestParam> testSettings{
      {"keys of a map",
       [](ScanSpec& spec) {
         spec.childByName("tags")
             ->childByName(ScanSpec::kMapKeysFieldName)
             ->setFilter(
                 std::make_unique<BigintRange>(1, 1, /*nullAllowed=*/false));
       }},
      {"keys of a FlatMap that the file lacks",
       [](ScanSpec& spec) {
         spec.childByName("features")
             ->childByName(ScanSpec::kMapKeysFieldName)
             ->setFilter(
                 std::make_unique<BigintRange>(7, 9, /*nullAllowed=*/false));
       }},
      {"field of a struct",
       [&](ScanSpec& spec) {
         spec.childByName("point")->childByName("y")->setConstantValue(
             BaseVector::createNullConstant(BIGINT(), 1, leafPool_.get()));
       }},
      {"elements of an array",
       [](ScanSpec& spec) {
         spec.childByName("values")->setMaxArrayElementsCount(1);
       }},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto lookUp = [&](bool encodingView) {
      auto scanSpec = makeScanSpec(rowType);
      testData.pruneValues(*scanSpec);
      auto reader = createReader();
      RowReaderOptions rowReaderOpts;
      rowReaderOpts.setRequestedType(rowType);
      rowReaderOpts.setScanSpec(std::move(scanSpec));
      rowReaderOpts.setNimbleIndexLookupEncodingView(encodingView);
      auto indexReader = reader->createIndexReader(rowReaderOpts);
      VELOX_CHECK_NOT_NULL(indexReader);
      return readLookup(*indexReader, bounds, /*maxOutputRows=*/1'000);
    };
    const auto expected = lookUp(/*encodingView=*/false);
    ASSERT_EQ(expected.requests.size(), lookupKeys.size());
    const auto actual = lookUp(/*encodingView=*/true);
    expectSameLookupRows(expected, actual);
    EXPECT_EQ(
        actual.statSum(
            SelectiveNimbleIndexReader::kNumEncodingViewIneligibleReaders),
        1);
    EXPECT_EQ(
        actual.statSum(SelectiveNimbleIndexReader::kNumEncodingViewStripes), 0);
  }
}

// Reads a FlatMap column of each value type, so that each kind of column reader
// reads the values. The next stripe rebinds the key readers whose readers
// can rebind, as SelectiveColumnReader::rebindable() tells, and builds the
// others anew.
TEST_F(E2EIndexTestBase, indexLookupsReuseFlatMapKeyReadersByValueType) {
  constexpr int32_t kNumStripes{3};
  constexpr int32_t kRowsPerStripe{4};
  constexpr int32_t kNumKeys{2};
  struct TestParam {
    TypePtr valueType;

    // True if a later stripe rebinds the reader of the values.
    bool rebindable;

    std::string debugString() const {
      return fmt::format(
          "valueType {}, rebindable {}", valueType->toString(), rebindable);
    }
  };
  const std::vector<TestParam> testSettings{
      {BOOLEAN(), false},
      {TINYINT(), false},
      {SMALLINT(), true},
      {INTEGER(), true},
      {BIGINT(), true},
      {REAL(), true},
      {DOUBLE(), true},
      {VARCHAR(), false},
      {TIMESTAMP(), false},
      {ARRAY(BIGINT()), true},
      {ARRAY(ARRAY(DOUBLE())), true},
      {ARRAY(VARCHAR()), false},
      {MAP(INTEGER(), BIGINT()), false},
      {ROW({"a", "b"}, BIGINT()), false},
  };

  // Arrays and maps have 2 entries each, so no stripe lacks the stream of
  // their elements.
  VectorFuzzer::Options fuzzerOptions;
  fuzzerOptions.containerLength = 2;
  fuzzerOptions.containerVariableLength = false;
  fuzzerOptions.timestampPrecision =
      VectorFuzzer::Options::TimestampPrecision::kMicroSeconds;
  VectorFuzzer fuzzer(fuzzerOptions, leafPool_.get(), /*seed=*/0);

  // Looks up rows 0 and 2 of every stripe in one batch.
  const std::vector<int32_t> lookupRows{0, 2};
  std::vector<int64_t> lookupKeys;
  for (int32_t stripe = 0; stripe < kNumStripes; ++stripe) {
    for (const auto row : lookupRows) {
      lookupKeys.push_back(stripe * 10 + row);
    }
  }
  auto bound = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>(lookupKeys)});
  serializer::IndexBounds bounds;
  bounds.indexColumns = {"key"};
  bounds.set(
      serializer::IndexBound{bound, /*inclusive=*/true},
      serializer::IndexBound{bound, /*inclusive=*/true});

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto rowType = ROW({
        {"key", BIGINT()},
        {"values", MAP(INTEGER(), testData.valueType)},
    });

    // Every map has keys 1 and 2, and the value of key 2 in row 2 is null.
    std::vector<RowVectorPtr> batches;
    for (int32_t stripe = 0; stripe < kNumStripes; ++stripe) {
      std::vector<int64_t> keys;
      std::vector<vector_size_t> offsets;
      std::vector<int32_t> mapKeys;
      for (int32_t row = 0; row < kRowsPerStripe; ++row) {
        keys.push_back(stripe * 10 + row);
        offsets.push_back(row * kNumKeys);
        for (int32_t key = 1; key <= kNumKeys; ++key) {
          mapKeys.push_back(key);
        }
      }
      auto values =
          fuzzer.fuzzFlat(testData.valueType, kRowsPerStripe * kNumKeys);
      values->setNull(2 * kNumKeys + 1, /*isNull=*/true);
      batches.push_back(vectorMaker_->rowVector(
          {"key", "values"},
          {vectorMaker_->flatVector<int64_t>(keys),
           vectorMaker_->mapVector(
               offsets, vectorMaker_->flatVector<int32_t>(mapKeys), values)}));
    }

    // Writes each batch as one stripe.
    sinkData_.clear();
    WriterOptions options;
    options.clusterIndexConfig =
        ClusterIndexConfigBuilder{}
            .withKeyColumns({"key"})
            .withSortOrders({SortOrder{.ascending = true}})
            .withEnforceKeyOrder(true)
            .build();
    options.flatMapColumns.emplace("values", std::set<std::string>{});
    options.flushPolicyFactory = []() {
      return std::make_unique<LambdaFlushPolicy>(
          [](const StripeProgress&) { return true; },
          [](const StripeProgress&) { return true; });
    };
    Writer writer(
        rowType,
        std::make_unique<InMemoryWriteFile>(&sinkData_),
        *rootPool_,
        std::move(options));
    for (const auto& batch : batches) {
      writer.write(batch);
    }
    writer.close();

    auto reader = createReader();
    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setRequestedType(rowType);
    rowReaderOpts.setScanSpec(createScanSpec(rowType, {}));
    auto indexReader = reader->createIndexReader(rowReaderOpts);
    ASSERT_NE(indexReader, nullptr);
    indexReader->startLookup(bounds, {});

    vector_size_t numRows{0};
    while (indexReader->hasNext()) {
      auto result = indexReader->next(1'000);
      ASSERT_NE(result, nullptr);
      for (vector_size_t row = 0; row < result->output->size(); ++row) {
        const auto lookup = numRows + row;
        const auto& expected = batches[lookup / lookupRows.size()];
        const auto expectedRow = lookupRows[lookup % lookupRows.size()];
        ASSERT_TRUE(
            result->output->equalValueAt(expected.get(), row, expectedRow))
            << "lookup " << lookup << ": " << result->output->toString(row)
            << " vs " << expected->toString(expectedRow);
      }
      numRows += result->output->size();
    }
    EXPECT_EQ(numRows, lookupKeys.size());

    // The reader reports the stat only when it reuses a key reader.
    const auto stats = indexReader->stats();
    const auto it = stats.find(
        std::string(SelectiveNimbleIndexReader::kNumReusedFlatMapKeyNodes));
    if (!testData.rebindable) {
      EXPECT_EQ(it, stats.end());
      continue;
    }
    ASSERT_NE(it, stats.end());
    EXPECT_EQ(it->second.sum, kNumKeys * (kNumStripes - 1));
  }
}

TEST_F(E2EIndexTestBase, indexLookupsReuseFlatMapKeyReadersAfterNullMaps) {
  auto rowType = ROW({{"key", BIGINT()}, {"scores", MAP(INTEGER(), REAL())}});

  // Reads the map as a struct with one field per key.
  auto structType = ROW({{"key", BIGINT()}, {"scores", ROW({"1"}, REAL())}});

  // Writes two stripes of 4 rows. Every map has key 1, and row 2 of stripe 0
  // has a null map.
  sinkData_.clear();
  WriterOptions options;
  options.clusterIndexConfig =
      ClusterIndexConfigBuilder{}
          .withKeyColumns({"key"})
          .withSortOrders({SortOrder{.ascending = true}})
          .withEnforceKeyOrder(true)
          .build();
  options.flatMapColumns.emplace("scores", std::set<std::string>{});
  options.flushPolicyFactory = []() {
    return std::make_unique<LambdaFlushPolicy>(
        [](const StripeProgress&) { return true; },
        [](const StripeProgress&) { return true; });
  };
  Writer writer(
      rowType,
      std::make_unique<InMemoryWriteFile>(&sinkData_),
      *rootPool_,
      std::move(options));
  writer.write(vectorMaker_->rowVector(
      {"key", "scores"},
      {vectorMaker_->flatVector<int64_t>({0, 1, 2, 3}),
       vectorMaker_->mapVector(
           {0, 1, 2, 2},
           vectorMaker_->flatVector<int32_t>({1, 1, 1}),
           vectorMaker_->flatVector<float>({1.0f, 1.5f, 2.5f}),
           /*nulls=*/{2})}));
  writer.write(vectorMaker_->rowVector(
      {"key", "scores"},
      {vectorMaker_->flatVector<int64_t>({10, 11, 12, 13}),
       vectorMaker_->mapVector(
           {0, 1, 2, 3},
           vectorMaker_->flatVector<int32_t>({1, 1, 1, 1}),
           vectorMaker_->flatVector<float>({2.0f, 2.5f, 3.0f, 3.5f}))}));
  writer.close();

  // Looks up rows 0 and 2 of both stripes with an IS NOT NULL filter on the
  // map. The filter drops row 2 of stripe 0 before the reader of key 1 reads
  // it, so the reader counts the row as a parent null and still holds it when
  // stripe 1 rebinds the reader.
  auto bound = vectorMaker_->rowVector(
      {"key"}, {vectorMaker_->flatVector<int64_t>({0, 2, 10, 12})});
  serializer::IndexBounds bounds;
  bounds.indexColumns = {"key"};
  bounds.set(
      serializer::IndexBound{bound, /*inclusive=*/true},
      serializer::IndexBound{bound, /*inclusive=*/true});
  std::unordered_map<std::string, std::unique_ptr<Filter>> filters;
  filters.emplace("scores", std::make_unique<IsNotNull>());

  const auto expectedKeys = vectorMaker_->flatVector<int64_t>({0, 10, 12});
  const auto expectedValues =
      vectorMaker_->flatVector<float>({1.0f, 2.0f, 3.0f});
  const auto expectedMaps = vectorMaker_->rowVector(
      {"key", "scores"},
      {expectedKeys,
       vectorMaker_->mapVector(
           {0, 1, 2},
           vectorMaker_->flatVector<int32_t>({1, 1, 1}),
           expectedValues)});
  const auto expectedStructs = vectorMaker_->rowVector(
      {"key", "scores"},
      {expectedKeys, vectorMaker_->rowVector({"1"}, {expectedValues})});

  struct TestParam {
    bool flatMapAsStruct;

    std::string debugString() const {
      return fmt::format("flatMapAsStruct {}", flatMapAsStruct);
    }
  };
  const std::vector<TestParam> testSettings{{false}, {true}};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto& outputType = testData.flatMapAsStruct ? structType : rowType;
    const auto& expected =
        testData.flatMapAsStruct ? expectedStructs : expectedMaps;
    auto scanSpec = createScanSpec(outputType, filters);
    if (testData.flatMapAsStruct) {
      scanSpec->childByName("scores")->setFlatMapAsStruct(true);
    }
    auto reader = createReader();
    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setRequestedType(outputType);
    rowReaderOpts.setScanSpec(std::move(scanSpec));
    auto indexReader = reader->createIndexReader(rowReaderOpts);
    ASSERT_NE(indexReader, nullptr);
    indexReader->startLookup(bounds, {});

    vector_size_t numRows{0};
    while (indexReader->hasNext()) {
      auto result = indexReader->next(1'000);
      ASSERT_NE(result, nullptr);
      for (vector_size_t row = 0; row < result->output->size(); ++row) {
        const auto expectedRow = numRows + row;
        ASSERT_LT(expectedRow, expected->size());
        ASSERT_TRUE(
            result->output->equalValueAt(expected.get(), row, expectedRow))
            << result->output->toString(row) << " vs "
            << expected->toString(expectedRow);
      }
      numRows += result->output->size();
    }
    EXPECT_EQ(numRows, expected->size());

    // The reader of key 1 is rebound to stripe 1.
    const auto stats = indexReader->stats();
    const auto it = stats.find(
        std::string(SelectiveNimbleIndexReader::kNumReusedFlatMapKeyNodes));
    ASSERT_NE(it, stats.end());
    EXPECT_EQ(it->second.sum, 1);
  }
}

// TODO: add schema revolution tests like column renaming to make sure selective
// reader can handle properly for the index columns.
} // namespace facebook::nimble::test
