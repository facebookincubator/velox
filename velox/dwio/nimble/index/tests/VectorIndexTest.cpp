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

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVF.h>
#include <fmt/format.h>
#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "velox/common/base/BitUtil.h"
#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/FileHandle.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/file/File.h"
#include "velox/common/io/Options.h"
#include "velox/common/memory/MallocAllocator.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/index/VectorIndex.h"
#ifdef VELOX_ENABLE_FAISS_GPU
#include "velox/dwio/nimble/index/VectorIndexGpu.h"
#endif
#include "velox/dwio/nimble/index/VectorIndexWriter.h"
#include "velox/dwio/nimble/tablet/BlockCache.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/VectorIndexGenerated.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::nimble::index::test {
namespace {

// Recall metrics for comparing ANN results against brute-force ground truth.
struct RecallMetrics {
  float recallAt1{0};
  float recallAt5{0};
  float recallAt10{0};

  std::string debugString() const {
    return fmt::format(
        "recall@1={:.1f}%, recall@5={:.1f}%, recall@10={:.1f}%",
        recallAt1 * 100,
        recallAt5 * 100,
        recallAt10 * 100);
  }
};

// In-memory file that reports direct I/O with 'alignment'.
class DirectIoReadFile final : public velox::InMemoryReadFile {
 public:
  DirectIoReadFile(std::string content, uint64_t alignment)
      : velox::InMemoryReadFile{std::move(content)}, alignment_{alignment} {}

  bool directIo(uint64_t& alignment) const override {
    alignment = alignment_;
    return true;
  }

 private:
  const uint64_t alignment_;
};

// Captures the two physical layers emitted by VectorIndexWriter.
struct WrittenIndexes {
  // Stores all FAISS data sections at their recorded offsets.
  std::string indexData;

  // Stores the optional VectorIndexDirectory section.
  std::string directoryData;
};

class VectorIndexTest : public ::testing::Test {
 public:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

 protected:
  static constexpr uint32_t kDimensions = 32;
  static constexpr int kSeed = 42;

  void SetUp() override {
    pool_ = velox::memory::memoryManager()->addRootPool("VectorIndexTest");
    leafPool_ = pool_->addLeafChild("leaf");
  }

  velox::memory::MemoryPool* pool() {
    return leafPool_.get();
  }

  velox::RowTypePtr createType() {
    return velox::ROW(
        {{"id", velox::INTEGER()}, {"embedding", velox::ARRAY(velox::REAL())}});
  }

  // Generates uniform random vectors in [0, 1].
  std::vector<float> generateRandomVectors(
      size_t numVectors,
      uint32_t dimensions,
      int seed = kSeed) {
    std::mt19937 randomGenerator(seed);
    std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
    std::vector<float> vectors(numVectors * dimensions);
    for (auto& value : vectors) {
      value = distribution(randomGenerator);
    }
    return vectors;
  }

  // Creates a RowVector with id + embedding columns from a flat float array.
  velox::RowVectorPtr makeInputFromVectors(
      const std::vector<float>& vectors,
      uint32_t dimensions,
      int32_t startId = 0) {
    const auto numRows =
        static_cast<velox::vector_size_t>(vectors.size() / dimensions);

    auto idsVector =
        velox::BaseVector::create(velox::INTEGER(), numRows, pool());
    auto* rawIds = idsVector->asFlatVector<int32_t>()->mutableRawValues();
    for (int32_t i = 0; i < numRows; ++i) {
      rawIds[i] = startId + i;
    }

    const auto totalElements =
        numRows * static_cast<velox::vector_size_t>(dimensions);
    auto elementsVector =
        velox::BaseVector::create(velox::REAL(), totalElements, pool());
    auto* rawElements =
        elementsVector->asFlatVector<float>()->mutableRawValues();
    std::memcpy(rawElements, vectors.data(), vectors.size() * sizeof(float));

    auto arrayVector = std::make_shared<velox::ArrayVector>(
        pool(),
        velox::ARRAY(velox::REAL()),
        nullptr,
        numRows,
        velox::allocateOffsets(numRows, pool()),
        velox::allocateSizes(numRows, pool()),
        elementsVector);

    auto* rawOffsets =
        arrayVector->mutableOffsets(numRows)->asMutable<velox::vector_size_t>();
    auto* rawSizes =
        arrayVector->mutableSizes(numRows)->asMutable<velox::vector_size_t>();
    for (int32_t i = 0; i < numRows; ++i) {
      rawOffsets[i] = i * static_cast<velox::vector_size_t>(dimensions);
      rawSizes[i] = static_cast<velox::vector_size_t>(dimensions);
    }

    return std::make_shared<velox::RowVector>(
        pool(),
        createType(),
        nullptr,
        numRows,
        std::vector<velox::VectorPtr>{idsVector, arrayVector});
  }

  // Creates a single-index writer for focused unit tests.
  std::unique_ptr<VectorIndexWriter> createWriter(
      const VectorIndexConfig& config,
      const velox::RowTypePtr& type) {
    const std::array configs{config};
    return VectorIndexWriter::create(configs, type, pool());
  }

  // Closes a writer and captures its directory and data sections.
  WrittenIndexes closeWriter(VectorIndexWriter& writer) {
    WrittenIndexes written;
    const CreateMetadataSectionFn createMetadataFn =
        [&written](std::string_view content) {
          const auto offset = written.indexData.size();
          written.indexData.append(content);
          return MetadataSection{
              offset,
              static_cast<uint32_t>(content.size()),
              CompressionType::Uncompressed,
              static_cast<uint32_t>(content.size()),
          };
        };
    const WriteOptionalSectionFn writeMetadataFn =
        [&written](const std::string& name, std::string_view content) {
          EXPECT_EQ(name, kVectorIndexSection);
          written.directoryData = std::string(content);
        };
    writer.close(createMetadataFn, writeMetadataFn);
    return written;
  }

  // Writes vectors and captures the directory and referenced data sections.
  WrittenIndexes writeIndex(
      const VectorIndexConfig& config,
      const std::vector<velox::RowVectorPtr>& batches) {
    auto type = createType();
    auto writer = createWriter(config, type);
    EXPECT_NE(writer, nullptr);

    for (const auto& batch : batches) {
      writer->write(batch);
    }

    return closeWriter(*writer);
  }

  // Writes one flat vector data set using the supplied index configuration.
  WrittenIndexes writeIndexFromVectors(
      const VectorIndexConfig& config,
      const std::vector<float>& vectors) {
    return writeIndex(
        config, {makeInputFromVectors(vectors, config.dimensions)});
  }

  // Parses the directory from the captured optional section.
  VectorIndexDirectory readDirectory(const WrittenIndexes& written) {
    auto directoryBuffer = MetadataBuffer::decompress(
        written.directoryData, CompressionType::Uncompressed, pool());
    velox::io::ReaderOptions ioOptions(pool());
    ioOptions.setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
    IndexLookup::Options indexOptions{
        .file = std::make_shared<velox::InMemoryReadFile>(written.indexData),
        .ioOptions = &ioOptions,
    };
    return VectorIndexDirectory::create(
        Section{MetadataBuffer{toPinnedBuffer(std::move(directoryBuffer))}},
        indexOptions);
  }

  // Materializes the single index expected by most focused tests.
  std::shared_ptr<const VectorIndex> readIndex(const WrittenIndexes& written) {
    const auto directory = readDirectory(written);
    NIMBLE_CHECK_EQ(directory.numIndexes(), 1);
    return directory.load("embedding");
  }

  // Returns one descriptor from the captured directory FlatBuffer.
  const serialization::VectorIndex* serializedIndex(
      const WrittenIndexes& written,
      uint32_t index = 0) {
    const auto* directory =
        flatbuffers::GetRoot<serialization::VectorIndexDirectory>(
            written.directoryData.data());
    NIMBLE_CHECK_NOT_NULL(directory);
    NIMBLE_CHECK_NOT_NULL(directory->indices());
    NIMBLE_CHECK_LT(index, directory->indices()->size());
    const auto* descriptor = directory->indices()->Get(index);
    NIMBLE_CHECK_NOT_NULL(descriptor);
    return descriptor;
  }

  // Computes recall by comparing ANN results against brute-force ground truth.
  // Uses FAISS IndexFlat as the exact search baseline.
  RecallMetrics computeRecall(
      const WrittenIndexes& written,
      const std::vector<float>& dataVectors,
      const std::vector<float>& queryVectors,
      uint32_t dimensions,
      uint32_t numNeighbors,
      uint32_t numProbes,
      VectorDistanceMetric metric) {
    const auto numData = dataVectors.size() / dimensions;
    const auto numQueries = queryVectors.size() / dimensions;

    // Build brute-force ground truth.
    const auto faissMetric = (metric == VectorDistanceMetric::kL2)
        ? faiss::METRIC_L2
        : faiss::METRIC_INNER_PRODUCT;
    faiss::IndexFlat groundTruth(dimensions, faissMetric);

    // For cosine, normalize data vectors before adding to ground truth.
    std::vector<float> normalizedData;
    if (metric == VectorDistanceMetric::kCosine) {
      normalizedData = dataVectors;
      for (size_t i = 0; i < numData; ++i) {
        float norm = 0;
        for (uint32_t j = 0; j < dimensions; ++j) {
          norm += normalizedData[i * dimensions + j] *
              normalizedData[i * dimensions + j];
        }
        norm = std::sqrt(norm);
        if (norm > 0) {
          for (uint32_t j = 0; j < dimensions; ++j) {
            normalizedData[i * dimensions + j] /= norm;
          }
        }
      }
      groundTruth.add(
          static_cast<faiss::idx_t>(numData), normalizedData.data());
    } else {
      groundTruth.add(static_cast<faiss::idx_t>(numData), dataVectors.data());
    }

    // Search ground truth.
    std::vector<float> expectedDistances(numQueries * numNeighbors);
    std::vector<faiss::idx_t> expectedLabels(numQueries * numNeighbors);

    // For cosine, normalize query vectors too.
    std::vector<float> normalizedQueries;
    const float* queryData = queryVectors.data();
    if (metric == VectorDistanceMetric::kCosine) {
      normalizedQueries = queryVectors;
      for (size_t i = 0; i < numQueries; ++i) {
        float norm = 0;
        for (uint32_t j = 0; j < dimensions; ++j) {
          norm += normalizedQueries[i * dimensions + j] *
              normalizedQueries[i * dimensions + j];
        }
        norm = std::sqrt(norm);
        if (norm > 0) {
          for (uint32_t j = 0; j < dimensions; ++j) {
            normalizedQueries[i * dimensions + j] /= norm;
          }
        }
      }
      queryData = normalizedQueries.data();
    }

    groundTruth.search(
        static_cast<faiss::idx_t>(numQueries),
        queryData,
        static_cast<faiss::idx_t>(numNeighbors),
        expectedDistances.data(),
        expectedLabels.data());

    // Search via VectorIndex.
    auto reader = readIndex(written);

    uint32_t recallAt1Matches{0};
    uint32_t recallAt5Matches{0};
    uint32_t recallAt10Matches{0};

    for (size_t queryIndex = 0; queryIndex < numQueries; ++queryIndex) {
      const auto queryOffset = static_cast<std::ptrdiff_t>(
          queryIndex * static_cast<size_t>(dimensions));
      const auto nextQueryOffset = static_cast<std::ptrdiff_t>(
          (queryIndex + 1) * static_cast<size_t>(dimensions));
      std::vector<float> queryVector(
          queryVectors.begin() + queryOffset,
          queryVectors.begin() + nextQueryOffset);

      VectorIndex::SearchConfig searchConfig{
          .numQueries = 1,
          .queryVectors = queryVector,
          .numNeighbors = numNeighbors,
          .searchOptions =
              std::make_shared<VectorIndex::IvfSearchOptions>(numProbes),
      };
      const auto searchResult = reader->search(searchConfig);
      const auto results = searchResult.results(0);

      const auto countMatches = [&](uint32_t requestedNeighbors) {
        const auto resultWidth = std::min(requestedNeighbors, numNeighbors);
        const auto numComparedResults =
            std::min(resultWidth, static_cast<uint32_t>(results.size()));
        uint32_t numMatches{0};
        for (uint32_t resultIndex = 0; resultIndex < numComparedResults;
             ++resultIndex) {
          for (uint32_t expectedIndex = 0; expectedIndex < resultWidth;
               ++expectedIndex) {
            if (results[resultIndex].rowId ==
                expectedLabels[queryIndex * numNeighbors + expectedIndex]) {
              ++numMatches;
              break;
            }
          }
        }
        return numMatches;
      };

      recallAt1Matches += countMatches(1);
      recallAt5Matches += countMatches(5);
      recallAt10Matches += countMatches(10);
    }

    RecallMetrics metrics;
    metrics.recallAt1 =
        static_cast<float>(recallAt1Matches) / static_cast<float>(numQueries);
    metrics.recallAt5 = static_cast<float>(recallAt5Matches) /
        static_cast<float>(numQueries * std::min(5U, numNeighbors));
    metrics.recallAt10 = static_cast<float>(recallAt10Matches) /
        static_cast<float>(numQueries * std::min(10U, numNeighbors));
    return metrics;
  }

  VectorIndexConfig makeConfig(
      VectorIndexType indexType,
      VectorDistanceMetric metric = VectorDistanceMetric::kL2,
      uint32_t dimensions = kDimensions,
      uint32_t numPartitions = 8) {
    return VectorIndexConfig{
        .columnName = "embedding",
        .dimensions = dimensions,
        .metric = metric,
        .indexType = indexType,
        .numPartitions = numPartitions,
    };
  }

  // Compares one query's ordered row IDs and scores.
  template <typename ActualResults, typename ExpectedResults>
  void expectSearchResultsEqual(
      const ActualResults& actual,
      const ExpectedResults& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t neighborIndex = 0; neighborIndex < expected.size();
         ++neighborIndex) {
      EXPECT_EQ(actual[neighborIndex].rowId, expected[neighborIndex].rowId);
      EXPECT_FLOAT_EQ(
          actual[neighborIndex].score, expected[neighborIndex].score);
    }
  }

  // Compares all query ranges in two search results.
  void expectSearchResultsEqual(
      const VectorIndex::SearchResults& actual,
      const VectorIndex::SearchResults& expected) {
    ASSERT_EQ(actual.numQueries(), expected.numQueries());
    for (size_t queryIndex = 0; queryIndex < expected.numQueries();
         ++queryIndex) {
      expectSearchResultsEqual(
          actual.results(queryIndex), expected.results(queryIndex));
    }
  }

  std::shared_ptr<velox::memory::MemoryPool> pool_;
  std::shared_ptr<velox::memory::MemoryPool> leafPool_;
};

TEST_F(VectorIndexTest, recallNumProbesEffect) {
  const uint32_t numVectors = 1'000;
  const uint32_t numQueries = 20;
  const uint32_t numNeighbors = 10;

  auto data = generateRandomVectors(numVectors, kDimensions);
  auto queries = generateRandomVectors(numQueries, kDimensions, /*seed=*/99);

  auto config = makeConfig(VectorIndexType::kIvfFlat);
  auto batch = makeInputFromVectors(data, kDimensions);
  auto written = writeIndex(config, {batch});
  ASSERT_FALSE(written.directoryData.empty());

  // Low numProbes: lower recall.
  auto metricsLow = computeRecall(
      written,
      data,
      queries,
      kDimensions,
      numNeighbors,
      1,
      VectorDistanceMetric::kL2);
  // High numProbes (all partitions): should approach 100% recall.
  auto metricsHigh = computeRecall(
      written,
      data,
      queries,
      kDimensions,
      numNeighbors,
      8,
      VectorDistanceMetric::kL2);

  LOG(INFO) << "numProbes=1: " << metricsLow.debugString();
  LOG(INFO) << "numProbes=8: " << metricsHigh.debugString();

  // Higher numProbes should yield equal or better recall.
  EXPECT_GE(metricsHigh.recallAt1, metricsLow.recallAt1);
  EXPECT_GE(metricsHigh.recallAt10, metricsLow.recallAt10);
}

TEST_F(VectorIndexTest, concurrentSearchUsesPerRequestNumProbes) {
  const uint32_t numVectors = 1'000;
  const uint32_t numNeighbors = 50;
  const auto data = generateRandomVectors(numVectors, kDimensions);
  const auto batch = makeInputFromVectors(data, kDimensions);
  const auto written =
      writeIndex(makeConfig(VectorIndexType::kIvfFlat), {batch});
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);

  const auto searchRows = [&query](
                              const VectorIndex& index, uint32_t numProbes) {
    const auto searchResult = index.search(
        {.numQueries = 1,
         .queryVectors = query,
         .numNeighbors = numNeighbors,
         .searchOptions =
             std::make_shared<VectorIndex::IvfSearchOptions>(numProbes)});
    const auto results = searchResult.results(0);
    std::vector<int64_t> rows;
    rows.reserve(results.size());
    for (const auto& result : results) {
      rows.emplace_back(result.rowId);
    }
    return rows;
  };

  const auto expectedReader = readIndex(written);
  const auto expectedNarrow = searchRows(*expectedReader, 1);
  const auto expectedWide = searchRows(*expectedReader, 8);
  ASSERT_NE(expectedNarrow, expectedWide);

  constexpr uint32_t kNumConcurrentSearches = 16;
  std::barrier start{kNumConcurrentSearches};
  const auto concurrentReader = readIndex(written);
  std::vector<std::future<std::vector<int64_t>>> searches;
  searches.reserve(kNumConcurrentSearches);
  for (uint32_t i = 0; i < kNumConcurrentSearches; ++i) {
    const uint32_t numProbes = i % 2 == 0 ? 1 : 8;
    searches.emplace_back(std::async(std::launch::async, [&, numProbes] {
      start.arrive_and_wait();
      return searchRows(*concurrentReader, numProbes);
    }));
  }

  for (uint32_t i = 0; i < searches.size(); ++i) {
    SCOPED_TRACE(fmt::format("search={}", i));
    EXPECT_EQ(searches[i].get(), i % 2 == 0 ? expectedNarrow : expectedWide);
  }
}

TEST_F(VectorIndexTest, searchMatchesAcrossBatchSizes) {
  struct TestParam {
    VectorIndexType indexType;
    std::shared_ptr<const VectorIndex::SearchOptions> searchOptions;
  };

  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumQueries{3};
  constexpr uint32_t kNumNeighbors{5};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);

  const std::array testParams{
      TestParam{
          .indexType = VectorIndexType::kIvfFlat,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      },
      TestParam{
          .indexType = VectorIndexType::kIvfRaBitQ,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      },
#ifndef DISABLE_META_INTERNAL_FAISS_IVF_RABITQ_FAST_SCAN
      TestParam{
          .indexType = VectorIndexType::kIvfRaBitQFastScan,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      },
#endif
      TestParam{
          .indexType = VectorIndexType::kHnswSq8,
          .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(32),
      },
  };

  for (const auto& param : testParams) {
    SCOPED_TRACE(
        fmt::format("indexType={}", static_cast<int>(param.indexType)));
    const auto written =
        writeIndexFromVectors(makeConfig(param.indexType), data);
    const auto reader = readIndex(written);

    const auto batchResults = reader->search({
        .numQueries = kNumQueries,
        .queryVectors = queries,
        .numNeighbors = kNumNeighbors,
        .searchOptions = param.searchOptions,
    });
    ASSERT_EQ(batchResults.numQueries(), kNumQueries);

    for (uint32_t query = 0; query < kNumQueries; ++query) {
      const auto queryOffset =
          static_cast<std::ptrdiff_t>(static_cast<size_t>(query) * kDimensions);
      const auto queryBegin = queries.begin() + queryOffset;
      const auto expected = reader->search({
          .numQueries = 1,
          .queryVectors = std::vector<float>(
              queryBegin,
              queryBegin + static_cast<std::ptrdiff_t>(kDimensions)),
          .numNeighbors = kNumNeighbors,
          .searchOptions = param.searchOptions,
      });
      expectSearchResultsEqual(
          batchResults.results(query), expected.results(0));
    }
  }
}

TEST_F(VectorIndexTest, searchResultsDerivesCounts) {
  VectorIndex::SearchResults results{
      std::vector<VectorIndex::SearchResult>{{.rowId = 7, .score = 1.0}},
      std::vector<size_t>{0, 1},
      VectorIndex::SearchStats{
          .numQueries = 9,
          .numResults = 9,
          .partitionAssignmentTiming = {},
          .searchTiming = {},
          .ivf = {},
      },
  };

  EXPECT_EQ(results.stats().numQueries, 1);
  EXPECT_EQ(results.stats().numResults, 1);
}

TEST_F(VectorIndexTest, searchStats) {
  constexpr uint32_t kNumQueries{3};
  const auto data = generateRandomVectors(500, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);

  {
    const auto written =
        writeIndexFromVectors(makeConfig(VectorIndexType::kIvfFlat), data);
    const auto results = readIndex(written)->search({
        .numQueries = kNumQueries,
        .queryVectors = queries,
        .numNeighbors = 5,
        .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
    });

    EXPECT_EQ(results.stats().numQueries, kNumQueries);
    EXPECT_EQ(results.stats().numResults, results.totalNumResults());
    EXPECT_EQ(results.stats().partitionAssignmentTiming.count, 1);
    EXPECT_EQ(results.stats().searchTiming.count, 1);
    ASSERT_TRUE(results.stats().ivf.has_value());
    EXPECT_GT(results.stats().ivf->numPartitionsScanned, 0);
    EXPECT_GT(results.stats().ivf->numDistanceComputations, 0);
    EXPECT_GT(results.stats().ivf->numHeapUpdates, 0);
  }

#ifndef DISABLE_META_INTERNAL_FAISS_IVF_RABITQ_FAST_SCAN
  {
    const auto written = writeIndexFromVectors(
        makeConfig(VectorIndexType::kIvfRaBitQFastScan), data);
    const auto results = readIndex(written)->search({
        .numQueries = kNumQueries,
        .queryVectors = queries,
        .numNeighbors = 5,
        .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
    });

    EXPECT_EQ(results.stats().numQueries, kNumQueries);
    EXPECT_EQ(results.stats().numResults, results.totalNumResults());
    EXPECT_EQ(results.stats().partitionAssignmentTiming.count, 1);
    EXPECT_EQ(results.stats().searchTiming.count, 1);
    EXPECT_FALSE(results.stats().ivf.has_value());
  }
#endif

  {
    const auto written =
        writeIndexFromVectors(makeConfig(VectorIndexType::kHnswSq8), data);
    const auto results = readIndex(written)->search({
        .numQueries = kNumQueries,
        .queryVectors = queries,
        .numNeighbors = 5,
        .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(32),
    });

    EXPECT_EQ(results.stats().numQueries, kNumQueries);
    EXPECT_EQ(results.stats().numResults, results.totalNumResults());
    EXPECT_EQ(results.stats().partitionAssignmentTiming.count, 0);
    EXPECT_EQ(results.stats().searchTiming.count, 1);
    EXPECT_FALSE(results.stats().ivf.has_value());
  }
}

TEST_F(VectorIndexTest, searchRejectsInvalidConfig) {
  constexpr uint32_t kNumVectors{100};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto ivfWritten =
      writeIndexFromVectors(makeConfig(VectorIndexType::kIvfFlat), data);
  const auto ivfReader = readIndex(ivfWritten);

  NIMBLE_ASSERT_USER_THROW(
      ivfReader->search({
          .numQueries = 0,
          .queryVectors = {},
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      }),
      "Query vector batch must not be empty");
  NIMBLE_ASSERT_USER_THROW(
      ivfReader->search({
          .numQueries = 0,
          .queryVectors = std::vector<float>(kDimensions, 0.0f),
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      }),
      "Number of query vectors must be positive");
  NIMBLE_ASSERT_USER_THROW(
      ivfReader->search({
          .numQueries = 1,
          .queryVectors = std::vector<float>(kDimensions + 1, 0.0f),
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      }),
      "Query vector batch size does not match");
  NIMBLE_ASSERT_USER_THROW(
      ivfReader->search({
          .numQueries = 1,
          .queryVectors = std::vector<float>(kDimensions, 0.0f),
          .numNeighbors = 0,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      }),
      "Number of neighbors must be positive");
  NIMBLE_ASSERT_USER_THROW(
      ivfReader->search({
          .numQueries = 1,
          .queryVectors = std::vector<float>(kDimensions, 0.0f),
          .searchOptions = nullptr,
      }),
      "Search options must be set");
  NIMBLE_ASSERT_USER_THROW(
      ivfReader->search({
          .numQueries = 1,
          .queryVectors = std::vector<float>(kDimensions, 0.0f),
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(0),
      }),
      "Number of probed partitions must be positive");
  NIMBLE_ASSERT_USER_THROW(
      ivfReader->search({
          .numQueries = 1,
          .queryVectors = std::vector<float>(kDimensions, 0.0f),
          .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(32),
      }),
      "IVF index requires IVF search options");

  const auto hnswWritten =
      writeIndexFromVectors(makeConfig(VectorIndexType::kHnswSq8), data);
  const auto hnswReader = readIndex(hnswWritten);
  NIMBLE_ASSERT_USER_THROW(
      hnswReader->search({
          .numQueries = 1,
          .queryVectors = std::vector<float>(kDimensions, 0.0f),
          .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(0),
      }),
      "HNSW search depth must be positive");
  NIMBLE_ASSERT_USER_THROW(
      hnswReader->search({
          .numQueries = 1,
          .queryVectors = std::vector<float>(kDimensions, 0.0f),
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      }),
      "HNSW index requires HNSW search options");
}

TEST_F(VectorIndexTest, searchControlsAndRestoresThreadCount) {
  constexpr uint32_t kNumVectors{100};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written =
      writeIndexFromVectors(makeConfig(VectorIndexType::kIvfFlat), data);
  const auto reader = readIndex(written);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);

  NIMBLE_ASSERT_USER_THROW(
      reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numSearchThreads = 0,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      }),
      "Number of search threads must be positive");

  const auto originalNumThreads = omp_get_max_threads();
  omp_set_num_threads(2);
  const auto configuredNumThreads = omp_get_max_threads();
  SCOPE_EXIT {
    omp_set_num_threads(originalNumThreads);
  };

  const auto results = reader->search({
      .numQueries = 1,
      .queryVectors = query,
      .numSearchThreads = 1,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
  });
  EXPECT_FALSE(results.results(0).empty());
  EXPECT_EQ(omp_get_max_threads(), configuredNumThreads);

  NIMBLE_ASSERT_USER_THROW(
      reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numSearchThreads = 1,
          .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(32),
      }),
      "IVF index requires IVF search options");
  EXPECT_EQ(omp_get_max_threads(), configuredNumThreads);
}

template <typename SearchParameters>
constexpr bool supportsEnsureTopKFull() {
  return requires(SearchParameters parameters) { parameters.ensure_topk_full; };
}

TEST_F(VectorIndexTest, searchLimitsScannedCodes) {
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written =
      writeIndexFromVectors(makeConfig(VectorIndexType::kIvfFlat), data);
  const auto reader = readIndex(written);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);

  const auto limited = reader->search({
      .numQueries = 1,
      .queryVectors = query,
      .numNeighbors = kNumNeighbors,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
          std::numeric_limits<uint32_t>::max(),
          /*maxCodes=*/1,
          /*ensureTopKFull=*/false),
  });
  EXPECT_LE(limited.totalNumResults(), 1);
  EXPECT_EQ(limited.stats().searchTiming.count, 1);

  const auto filled = reader->search({
      .numQueries = 1,
      .queryVectors = query,
      .numNeighbors = kNumNeighbors,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
          std::numeric_limits<uint32_t>::max(),
          /*maxCodes=*/1,
          /*ensureTopKFull=*/true),
  });
  EXPECT_EQ(filled.totalNumResults(), kNumNeighbors);
  if constexpr (supportsEnsureTopKFull<faiss::SearchParametersIVF>()) {
    EXPECT_EQ(filled.stats().searchTiming.count, 1);
  } else {
    EXPECT_EQ(filled.stats().searchTiming.count, 2);
  }
}

TEST_F(VectorIndexTest, searchClampsOversizedSearchParameters) {
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumQueries{3};
  constexpr uint32_t kNumNeighbors{10};
  constexpr uint32_t kNumPartitions{8};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);

  const auto ivfWritten = writeIndexFromVectors(
      makeConfig(
          VectorIndexType::kIvfFlat,
          VectorDistanceMetric::kL2,
          kDimensions,
          kNumPartitions),
      data);
  const auto ivfReader = readIndex(ivfWritten);
  const auto allPartitions = ivfReader->search({
      .numQueries = kNumQueries,
      .queryVectors = queries,
      .numNeighbors = kNumNeighbors,
      .searchOptions =
          std::make_shared<VectorIndex::IvfSearchOptions>(kNumPartitions),
  });
  const auto oversizedNumProbes = ivfReader->search({
      .numQueries = kNumQueries,
      .queryVectors = queries,
      .numNeighbors = kNumNeighbors,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
          std::numeric_limits<uint32_t>::max()),
  });
  expectSearchResultsEqual(oversizedNumProbes, allPartitions);

  const auto hnswWritten =
      writeIndexFromVectors(makeConfig(VectorIndexType::kHnswSq8), data);
  const auto hnswReader = readIndex(hnswWritten);
  const auto fullDepth = hnswReader->search({
      .numQueries = kNumQueries,
      .queryVectors = queries,
      .numNeighbors = kNumNeighbors,
      .searchOptions =
          std::make_shared<VectorIndex::HnswSearchOptions>(kNumVectors),
  });
  const auto oversizedDepth = hnswReader->search({
      .numQueries = kNumQueries,
      .queryVectors = queries,
      .numNeighbors = kNumNeighbors,
      .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(
          std::numeric_limits<uint32_t>::max()),
  });
  expectSearchResultsEqual(oversizedDepth, fullDepth);
}

TEST_F(VectorIndexTest, searchNormalizesEachCosineQuery) {
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written = writeIndexFromVectors(
      makeConfig(VectorIndexType::kIvfFlat, VectorDistanceMetric::kCosine),
      data);
  const auto reader = readIndex(written);

  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  auto queries = query;
  std::transform(
      query.begin(), query.end(), std::back_inserter(queries), [](float value) {
        return value * 7.0f;
      });
  const auto originalQueries = queries;
  VectorIndex::SearchConfig config{
      .numQueries = 2,
      .queryVectors = std::move(queries),
      .numNeighbors = kNumNeighbors,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
  };

  const auto results = reader->search(config);

  EXPECT_EQ(config.queryVectors, originalQueries);
  ASSERT_EQ(results.numQueries(), 2);
  const auto firstQuery = results.results(0);
  const auto secondQuery = results.results(1);
  ASSERT_EQ(firstQuery.size(), secondQuery.size());
  for (size_t neighborIndex = 0; neighborIndex < firstQuery.size();
       ++neighborIndex) {
    EXPECT_EQ(
        firstQuery[neighborIndex].rowId, secondQuery[neighborIndex].rowId);
    EXPECT_FLOAT_EQ(
        firstQuery[neighborIndex].score, secondQuery[neighborIndex].score);
  }
}

TEST_F(VectorIndexTest, searchKeepsUnderfilledQueriesSeparate) {
  constexpr uint32_t kNumVectors{100};
  constexpr uint32_t kNumQueries{3};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written = writeIndexFromVectors(
      makeConfig(
          VectorIndexType::kIvfFlat,
          VectorDistanceMetric::kL2,
          kDimensions,
          /*numPartitions=*/20),
      data);
  const auto reader = readIndex(written);

  const auto results = reader->search({
      .numQueries = kNumQueries,
      .queryVectors = std::vector<float>(
          data.begin(),
          data.begin() +
              static_cast<std::ptrdiff_t>(kNumQueries * kDimensions)),
      .numNeighbors = kNumVectors,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(1),
  });

  ASSERT_EQ(results.numQueries(), kNumQueries);
  for (size_t queryIndex = 0; queryIndex < kNumQueries; ++queryIndex) {
    const auto queryResults = results.results(queryIndex);
    ASSERT_FALSE(queryResults.empty());
    EXPECT_LT(queryResults.size(), kNumVectors);
    EXPECT_EQ(queryResults.front().rowId, queryIndex);
  }
}

TEST_F(VectorIndexTest, searchFiltersRowsBeforeTopK) {
  struct TestParam {
    VectorIndexType indexType;
    std::shared_ptr<const VectorIndex::SearchOptions> searchOptions;
  };

  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{20};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  std::vector<uint8_t> allowedRowBitmap(velox::bits::nbytes(kNumVectors));
  for (uint32_t row = 0; row < kNumVectors; row += 5) {
    allowedRowBitmap[row / 8] |= static_cast<uint8_t>(1U << (row % 8));
  }

  std::vector<VectorIndex::SearchResult> expectedResults;
  for (uint32_t row = 0; row < kNumVectors; row += 5) {
    float squaredDistance{0};
    for (uint32_t dimension = 0; dimension < kDimensions; ++dimension) {
      const auto difference = query[dimension] -
          data[static_cast<size_t>(row) * kDimensions + dimension];
      squaredDistance += difference * difference;
    }
    expectedResults.push_back({
        .rowId = row,
        .score = squaredDistance,
    });
  }
  std::ranges::sort(expectedResults, {}, &VectorIndex::SearchResult::score);
  expectedResults.resize(kNumNeighbors);

  const std::array testParams{
      TestParam{
          .indexType = VectorIndexType::kIvfFlat,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
              std::numeric_limits<uint32_t>::max()),
      },
      TestParam{
          .indexType = VectorIndexType::kIvfRaBitQ,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
              std::numeric_limits<uint32_t>::max()),
      },
#ifndef DISABLE_META_INTERNAL_FAISS_IVF_RABITQ_FAST_SCAN
      TestParam{
          .indexType = VectorIndexType::kIvfRaBitQFastScan,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
              std::numeric_limits<uint32_t>::max()),
      },
#endif
      TestParam{
          .indexType = VectorIndexType::kHnswSq8,
          .searchOptions =
              std::make_shared<VectorIndex::HnswSearchOptions>(kNumVectors),
      },
  };

  for (const auto& param : testParams) {
    SCOPED_TRACE(
        fmt::format("indexType={}", static_cast<int>(param.indexType)));
    const auto written = writeIndex(
        makeConfig(param.indexType), {makeInputFromVectors(data, kDimensions)});
    const auto reader = readIndex(written);
    auto queries = query;
    queries.insert(queries.end(), query.begin(), query.end());
    const auto searchResults = reader->search({
        .numQueries = 2,
        .queryVectors = std::move(queries),
        .numNeighbors = kNumNeighbors,
        .searchOptions = param.searchOptions,
        .rowSelection = VectorIndex::SearchConfig::RowSelection::fromBitmap(
            allowedRowBitmap),
    });
    ASSERT_EQ(searchResults.numQueries(), 2);
    for (size_t queryIndex = 0; queryIndex < searchResults.numQueries();
         ++queryIndex) {
      const auto results = searchResults.results(queryIndex);
      ASSERT_EQ(results.size(), kNumNeighbors);
      for (const auto& result : results) {
        EXPECT_EQ(result.rowId % 5, 0);
      }
      if (param.indexType == VectorIndexType::kIvfFlat) {
        expectSearchResultsEqual(results, expectedResults);
      }
    }
  }
}

TEST_F(VectorIndexTest, searchFiltersRowsByRangeBeforeTopK) {
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{20};
  const RowRange allowedRows{100, 200};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(data, kDimensions)});
  const auto reader = readIndex(written);

  const auto searchResults = reader->search({
      .numQueries = 1,
      .queryVectors = query,
      .numNeighbors = kNumNeighbors,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
          std::numeric_limits<uint32_t>::max()),
      .rowSelection =
          VectorIndex::SearchConfig::RowSelection::fromRange(allowedRows),
  });
  const auto results = searchResults.results(0);

  ASSERT_EQ(results.size(), kNumNeighbors);
  for (const auto& result : results) {
    EXPECT_GE(result.rowId, allowedRows.startRow);
    EXPECT_LT(result.rowId, allowedRows.endRow);
  }
}

TEST_F(VectorIndexTest, searchRejectsInvalidRowSelection) {
  constexpr uint32_t kNumVectors{100};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(data, kDimensions)});
  const auto reader = readIndex(written);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);

  {
    const std::vector<uint8_t> invalidBitmap{1};
    NIMBLE_ASSERT_USER_THROW(
        reader->search({
            .numQueries = 1,
            .queryVectors = query,
            .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
            .rowSelection = VectorIndex::SearchConfig::RowSelection::fromBitmap(
                invalidBitmap),
        }),
        "Row selection bitmap size does not match the index");
  }

  {
    NIMBLE_ASSERT_USER_THROW(
        reader->search({
            .numQueries = 1,
            .queryVectors = query,
            .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
            .rowSelection = VectorIndex::SearchConfig::RowSelection::fromRange(
                RowRange{10, 5}),
        }),
        "Row selection range must be ordered");
  }

  {
    NIMBLE_ASSERT_USER_THROW(
        reader->search({
            .numQueries = 1,
            .queryVectors = query,
            .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
            .rowSelection = VectorIndex::SearchConfig::RowSelection::fromRange(
                RowRange{0, kNumVectors + 1}),
        }),
        "Row selection range exceeds the index row count");
  }
}

TEST_F(VectorIndexTest, searchReturnsEmptyWhenFilterRejectsEveryRow) {
  constexpr uint32_t kNumVectors{100};
  constexpr uint32_t kNumQueries{2};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(data, kDimensions)});
  const auto reader = readIndex(written);
  const std::vector<uint8_t> allowedRowBitmap(velox::bits::nbytes(kNumVectors));
  const auto searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
      std::numeric_limits<uint32_t>::max());

  const auto searchResults = reader->search({
      .numQueries = kNumQueries,
      .queryVectors = std::vector<float>(
          data.begin(), data.begin() + kNumQueries * kDimensions),
      .searchOptions = searchOptions,
      .rowSelection =
          VectorIndex::SearchConfig::RowSelection::fromBitmap(allowedRowBitmap),
  });
  ASSERT_EQ(searchResults.numQueries(), kNumQueries);
  EXPECT_EQ(searchResults.totalNumResults(), 0);
  EXPECT_TRUE(searchResults.results(0).empty());
  EXPECT_TRUE(searchResults.results(1).empty());
}

TEST_F(VectorIndexTest, searchCompactsUnderfilledResults) {
  constexpr uint32_t kNumVectors{100};
  constexpr uint32_t kNumQueries{2};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(data, kDimensions)});
  const auto reader = readIndex(written);

  const auto searchResults = reader->search({
      .numQueries = kNumQueries,
      .queryVectors = std::vector<float>(
          data.begin(), data.begin() + kNumQueries * kDimensions),
      .numNeighbors = kNumNeighbors,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
          std::numeric_limits<uint32_t>::max()),
      .rowSelection =
          VectorIndex::SearchConfig::RowSelection::fromRange(RowRange{0, 3}),
  });

  ASSERT_EQ(searchResults.numQueries(), kNumQueries);
  EXPECT_EQ(searchResults.totalNumResults(), 6);
  for (size_t queryIndex = 0; queryIndex < searchResults.numQueries();
       ++queryIndex) {
    std::vector<int64_t> rowIds;
    for (const auto& result : searchResults.results(queryIndex)) {
      rowIds.push_back(result.rowId);
    }
    std::ranges::sort(rowIds);
    EXPECT_EQ(rowIds, std::vector<int64_t>({0, 1, 2}));
  }
}

// ---------------------------------------------------------------------------
// Exact match tests: deterministic vectors where the answer is known.
// ---------------------------------------------------------------------------

TEST_F(VectorIndexTest, exactMatchIvfFlat) {
  const uint32_t dimensions = 8;
  const int32_t numRows = 200;

  // Deterministic vectors use i * 0.1 + j * 0.01 for element j in row i.
  std::vector<float> vectors(numRows * dimensions);
  for (int32_t i = 0; i < numRows; ++i) {
    for (uint32_t j = 0; j < dimensions; ++j) {
      vectors[i * dimensions + j] =
          static_cast<float>(i) * 0.1f + static_cast<float>(j) * 0.01f;
    }
  }

  auto config = makeConfig(
      VectorIndexType::kIvfFlat, VectorDistanceMetric::kL2, dimensions, 4);
  auto batch = makeInputFromVectors(vectors, dimensions);
  auto written = writeIndex(config, {batch});
  ASSERT_FALSE(written.directoryData.empty());

  auto reader = readIndex(written);
  ASSERT_NE(reader, nullptr);

  // Query with exact vector for row 42.
  std::vector<float> queryVector(dimensions);
  for (uint32_t j = 0; j < dimensions; ++j) {
    queryVector[j] = 42 * 0.1f + static_cast<float>(j) * 0.01f;
  }

  VectorIndex::SearchConfig searchConfig{
      .numQueries = 1,
      .queryVectors = queryVector,
      .numNeighbors = 5,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(4),
  };
  const auto searchResult = reader->search(searchConfig);
  const auto results = searchResult.results(0);

  ASSERT_FALSE(results.empty());
  EXPECT_EQ(results[0].rowId, 42);
  EXPECT_NEAR(results[0].score, 0.0f, 1e-4f);

  // Neighbors should be row 41 and 43.
  ASSERT_GE(results.size(), 3);
  std::set<int64_t> neighborIds;
  for (size_t i = 1; i < results.size(); ++i) {
    neighborIds.insert(results[i].rowId);
  }
  EXPECT_TRUE(neighborIds.count(41) > 0 || neighborIds.count(43) > 0);
}

TEST_F(VectorIndexTest, l2ScoreOrdering) {
  const uint32_t dimensions = 8;
  const int32_t numRows = 200;

  std::vector<float> vectors(numRows * dimensions);
  for (int32_t i = 0; i < numRows; ++i) {
    for (uint32_t j = 0; j < dimensions; ++j) {
      vectors[i * dimensions + j] =
          static_cast<float>(i) * 0.1f + static_cast<float>(j) * 0.01f;
    }
  }

  auto config = makeConfig(
      VectorIndexType::kIvfFlat, VectorDistanceMetric::kL2, dimensions, 4);
  auto batch = makeInputFromVectors(vectors, dimensions);
  auto written = writeIndex(config, {batch});

  auto reader = readIndex(written);

  std::vector<float> queryVector(dimensions, 0.5f);
  VectorIndex::SearchConfig searchConfig{
      .numQueries = 1,
      .queryVectors = queryVector,
      .numNeighbors = 10,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(4),
  };
  const auto searchResult = reader->search(searchConfig);
  const auto results = searchResult.results(0);

  // Squared L2 scores are monotonically non-decreasing.
  for (size_t i = 1; i < results.size(); ++i) {
    EXPECT_GE(results[i].score, results[i - 1].score)
        << "Score not sorted at position " << i;
  }
}

// ---------------------------------------------------------------------------
// Serialization round-trip tests.
// ---------------------------------------------------------------------------

TEST_F(VectorIndexTest, serializationRoundTrip) {
  const uint32_t numVectors = 500;
  auto data = generateRandomVectors(numVectors, kDimensions);

  auto config = makeConfig(VectorIndexType::kIvfSq8);
  auto batch = makeInputFromVectors(data, kDimensions);
  auto written = writeIndex(config, {batch});
  ASSERT_FALSE(written.directoryData.empty());

  // Deserialize and verify metadata.
  auto reader = readIndex(written);
  ASSERT_NE(reader, nullptr);
  EXPECT_EQ(reader->columnName(), "embedding");
  EXPECT_EQ(reader->dimensions(), kDimensions);
  EXPECT_EQ(reader->metric(), VectorDistanceMetric::kL2);
  EXPECT_EQ(reader->indexType(), VectorIndexType::kIvfSq8);
  EXPECT_EQ(reader->numVectors(), numVectors);

  // Search should return valid results.
  auto queries = generateRandomVectors(5, kDimensions, /*seed=*/77);
  const auto searchResult = reader->search({
      .numQueries = 5,
      .queryVectors = std::move(queries),
      .numNeighbors = 5,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
  });
  ASSERT_EQ(searchResult.numQueries(), 5);
  for (size_t queryIndex = 0; queryIndex < 5; ++queryIndex) {
    const auto results = searchResult.results(queryIndex);
    ASSERT_FALSE(results.empty());
    for (const auto& result : results) {
      EXPECT_GE(result.rowId, 0);
      EXPECT_LT(result.rowId, static_cast<int64_t>(numVectors));
      EXPECT_GE(result.score, 0.0f);
    }
  }
}

TEST_F(VectorIndexTest, retainsPoolBackedSerializedIndex) {
  constexpr uint32_t kNumVectors{500};
  const auto written = [&] {
    const auto data = generateRandomVectors(kNumVectors, kDimensions);
    return writeIndex(
        makeConfig(VectorIndexType::kIvfRaBitQ),
        {makeInputFromVectors(data, kDimensions)});
  }();

  const auto bytesBeforeLoad = pool()->usedBytes();
  auto reader = readIndex(written);
  ASSERT_NE(reader, nullptr);
  EXPECT_GE(pool()->usedBytes() - bytesBeforeLoad, written.indexData.size());

  reader.reset();
  EXPECT_EQ(pool()->usedBytes(), bytesBeforeLoad);
}

#ifndef DISABLE_META_INTERNAL_FAISS_IVF_RABITQ_FAST_SCAN
TEST_F(VectorIndexTest, releasesPoolBackedSerializedFastScanIndex) {
  constexpr uint32_t kNumVectors{500};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfRaBitQFastScan),
      {makeInputFromVectors(data, kDimensions)});

  const auto bytesBeforeLoad = pool()->usedBytes();
  const auto reader = readIndex(written);
  ASSERT_NE(reader, nullptr);
  EXPECT_LT(pool()->usedBytes() - bytesBeforeLoad, written.indexData.size());

  std::vector<float> queryVector(data.begin(), data.begin() + kDimensions);
  const auto searchResult = reader->search({
      .numQueries = 1,
      .queryVectors = std::move(queryVector),
      .numNeighbors = 5,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
  });
  EXPECT_FALSE(searchResult.results(0).empty());
}
#else
TEST_F(VectorIndexTest, fastScanRequiresSupportedFaiss) {
  const auto data = generateRandomVectors(100, kDimensions);
  NIMBLE_ASSERT_USER_THROW(
      writeIndex(
          makeConfig(VectorIndexType::kIvfRaBitQFastScan),
          {makeInputFromVectors(data, kDimensions)}),
      "IVF RaBitQ FastScan requires a FAISS build with FastScan support");
}
#endif

TEST_F(VectorIndexTest, truncatedFaissIndexRejected) {
  constexpr uint32_t kNumVectors{100};
  auto written = std::make_shared<WrittenIndexes>(writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(
          generateRandomVectors(kNumVectors, kDimensions), kDimensions)}));
  ASSERT_GT(written->indexData.size(), 1);
  written->indexData.resize(written->indexData.size() / 2);

  EXPECT_THROW(
      VectorIndex::create(
          VectorIndex::Metadata{
              .columnName = "embedding",
              .dimensions = kDimensions,
              .metric = VectorDistanceMetric::kL2,
              .indexType = VectorIndexType::kIvfFlat,
              .numVectors = kNumVectors,
          },
          written->indexData,
          written),
      NimbleUserError);
}

TEST_F(VectorIndexTest, mismatchedFaissMetadataRejected) {
  constexpr uint32_t kNumVectors{200};
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(
          generateRandomVectors(kNumVectors, kDimensions), kDimensions)});
  const auto* original = serializedIndex(written);
  ASSERT_NE(original->config(), nullptr);
  ASSERT_NE(original->index_data(), nullptr);

  struct TestCase {
    serialization::VectorDistanceMetric metric;
    serialization::VectorIndexType indexType;
  };
  const std::array testCases{
      TestCase{
          serialization::VectorDistanceMetric_Cosine,
          serialization::VectorIndexType_IVF_FLAT,
      },
      TestCase{
          serialization::VectorDistanceMetric_L2,
          serialization::VectorIndexType_IVF_SQ8,
      },
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(
        fmt::format(
            "metric={}, indexType={}",
            static_cast<int>(testCase.metric),
            static_cast<int>(testCase.indexType)));
    flatbuffers::FlatBufferBuilder builder;
    const auto config = serialization::CreateVectorIndexMeta(
        builder,
        builder.CreateString(original->config()->column_name()->string_view()),
        original->config()->dimensions(),
        testCase.metric,
        testCase.indexType,
        original->config()->num_partitions(),
        original->config()->num_vectors());
    const auto originalSection = original->index_data();
    const auto section = serialization::CreateMetadataSection(
        builder,
        originalSection->offset(),
        originalSection->size(),
        originalSection->compression_type(),
        originalSection->uncompressed_size());
    const auto descriptor =
        serialization::CreateVectorIndex(builder, config, section);
    builder.Finish(
        serialization::CreateVectorIndexDirectory(
            builder, builder.CreateVector(&descriptor, 1)));

    auto mismatched = written;
    mismatched.directoryData.assign(
        reinterpret_cast<const char*>(builder.GetBufferPointer()),
        builder.GetSize());
    NIMBLE_ASSERT_THROW(readIndex(mismatched), "FAISS index");
  }
}

TEST_F(VectorIndexTest, zeroVectorMetadataRejected) {
  constexpr uint32_t kNumVectors{100};
  const auto written = std::make_shared<const WrittenIndexes>(writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(
          generateRandomVectors(kNumVectors, kDimensions), kDimensions)}));

  NIMBLE_ASSERT_THROW(
      VectorIndex::create(
          VectorIndex::Metadata{
              .columnName = "embedding",
              .dimensions = kDimensions,
              .metric = VectorDistanceMetric::kL2,
              .indexType = VectorIndexType::kIvfFlat,
              .numVectors = 0,
          },
          written->indexData,
          written),
      "VectorIndex vector count must be positive");
}

TEST_F(VectorIndexTest, writerRoundTripWithMultipleIndexes) {
  constexpr uint32_t kNumVectors{200};
  constexpr uint32_t kQueryRow{42};
  const auto firstData = generateRandomVectors(kNumVectors, kDimensions);
  const auto secondData =
      generateRandomVectors(kNumVectors, kDimensions, /*seed=*/99);
  const auto firstInput = makeInputFromVectors(firstData, kDimensions);
  const auto secondInput = makeInputFromVectors(secondData, kDimensions);
  const auto type = velox::ROW({
      {"id", velox::INTEGER()},
      {"first_embedding", velox::ARRAY(velox::REAL())},
      {"second_embedding", velox::ARRAY(velox::REAL())},
  });
  const auto input = std::make_shared<velox::RowVector>(
      pool(),
      type,
      nullptr,
      kNumVectors,
      std::vector<velox::VectorPtr>{
          firstInput->childAt(0),
          firstInput->childAt(1),
          secondInput->childAt(1),
      });

  auto firstConfig = makeConfig(VectorIndexType::kIvfFlat);
  firstConfig.columnName = "first_embedding";
  auto secondConfig = makeConfig(VectorIndexType::kIvfSq8);
  secondConfig.columnName = "second_embedding";
  WriterOptions writerOptions;
  writerOptions.vectorIndexConfigs = {firstConfig, secondConfig};
  writerOptions.vectorIndexWriterFactory = VectorIndexWriter::create;

  std::string fileData;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&fileData);
  Writer writer(type, std::move(writeFile), *pool_, std::move(writerOptions));
  writer.write(input);
  writer.close();

  auto readFile =
      std::make_shared<velox::InMemoryReadFile>(std::string_view{fileData});
  TabletReader::Options readerOptions;
  readerOptions.ioOptions.emplace(pool())
      .setMetadataIoStats(std::make_shared<velox::io::IoStatistics>())
      .setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
  const auto tablet = TabletReader::create(readFile, pool(), readerOptions);
  auto directory =
      tablet->loadOptionalSection(std::string{kVectorIndexSection});
  ASSERT_TRUE(directory.has_value());

  velox::io::ReaderOptions indexIoOptions(pool());
  indexIoOptions.setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
  IndexLookup::Options indexOptions{
      .file = readFile,
      .ioOptions = &indexIoOptions,
  };
  const auto vectorIndexDirectory =
      VectorIndexDirectory::create(std::move(directory.value()), indexOptions);
  ASSERT_EQ(vectorIndexDirectory.numIndexes(), 2);

  const std::array expectedColumns{"first_embedding", "second_embedding"};
  const std::array<const std::vector<float>*, 2> data{
      &firstData,
      &secondData,
  };
  for (size_t i = 0; i < expectedColumns.size(); ++i) {
    SCOPED_TRACE(fmt::format("column={}", expectedColumns[i]));
    EXPECT_TRUE(vectorIndexDirectory.contains(expectedColumns[i]));
    const auto vectorIndex = vectorIndexDirectory.load(expectedColumns[i]);
    const auto queryBegin = data[i]->begin() + kQueryRow * kDimensions;
    const std::vector<float> query(queryBegin, queryBegin + kDimensions);
    const auto searchResult = vectorIndex->search({
        .numQueries = 1,
        .queryVectors = query,
        .numNeighbors = 1,
        .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
    });
    const auto results = searchResult.results(0);
    ASSERT_EQ(results.size(), 1);
    EXPECT_EQ(results.front().rowId, kQueryRow);
  }

  EXPECT_FALSE(vectorIndexDirectory.contains("missing"));
  NIMBLE_ASSERT_THROW(
      vectorIndexDirectory.load("missing"),
      "Vector index column does not exist");
}

TEST_F(VectorIndexTest, blockCacheServesIndexData) {
  const auto written = writeIndexFromVectors(
      makeConfig(VectorIndexType::kIvfFlat),
      generateRandomVectors(100, kDimensions));
  const auto file =
      std::make_shared<velox::InMemoryReadFile>(written.indexData);
  auto allocator = std::make_shared<velox::memory::MallocAllocator>(
      velox::memory::MemoryAllocator::Options{.capacity = 1UL << 30});
  auto cache = velox::cache::AsyncDataCache::create(allocator.get());
  testingResetBlockCache();
  velox::FileHandle fileHandle;
  fileHandle.file = file;
  fileHandle.uuid = velox::StringIdLease(
      velox::fileIds(), "VectorIndexTest.blockCacheServesIndexData");

  // Loads the index through a new directory over the block cache. Returns the
  // index IO counters.
  const auto loadWithNewDirectory =
      [&](std::optional<uint32_t> maxCacheEntrySize) {
        auto ioStats = std::make_shared<velox::io::IoStatistics>();
        velox::io::ReaderOptions ioOptions(pool());
        ioOptions.setIndexIoStats(ioStats);
        const IndexLookup::Options indexOptions{
            .file = file,
            .ioOptions = &ioOptions,
            .maxCacheEntrySize = maxCacheEntrySize,
            .blockCache = getBlockCache(cache.get()),
            .fileHandle = fileHandle,
        };
        const auto directory = VectorIndexDirectory::create(
            Section{MetadataBuffer{toPinnedBuffer(
                MetadataBuffer::decompress(
                    written.directoryData,
                    CompressionType::Uncompressed,
                    pool()))}},
            indexOptions);
        EXPECT_NE(directory.load("embedding"), nullptr);
        return ioStats;
      };

  // An index above maxCacheEntrySize bypasses the cache.
  loadWithNewDirectory(/*maxCacheEntrySize=*/1);
  EXPECT_GT(loadWithNewDirectory(/*maxCacheEntrySize=*/1)->read().sum(), 0);

  EXPECT_GT(loadWithNewDirectory(std::nullopt)->read().sum(), 0);
  EXPECT_EQ(loadWithNewDirectory(std::nullopt)->read().sum(), 0)
      << "The second directory reads the index from the cache";

  testingResetBlockCache();
  cache->shutdown();
}

// A reader builds a vector index's input when the index first loads, after
// create() returns, so the caller may have released its file handle by then.
TEST_F(VectorIndexTest, cachedVectorIndexLoadsAfterFileHandleIsReleased) {
  constexpr uint32_t kNumVectors{200};
  constexpr uint32_t kQueryRow{42};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  WriterOptions writerOptions;
  writerOptions.vectorIndexConfigs = {makeConfig(VectorIndexType::kIvfFlat)};
  writerOptions.vectorIndexWriterFactory = VectorIndexWriter::create;
  std::string fileData;
  Writer writer(
      createType(),
      std::make_unique<velox::InMemoryWriteFile>(&fileData),
      *pool_,
      std::move(writerOptions));
  writer.write(makeInputFromVectors(data, kDimensions));
  writer.close();

  const auto readFile =
      std::make_shared<velox::InMemoryReadFile>(std::string_view{fileData});
  auto allocator = std::make_shared<velox::memory::MallocAllocator>(
      velox::memory::MemoryAllocator::Options{.capacity = 1UL << 30});
  auto cache = velox::cache::AsyncDataCache::create(allocator.get());
  testingResetBlockCache();
  std::shared_ptr<TabletReader> tablet;
  {
    auto fileHandle = std::make_unique<velox::FileHandle>();
    fileHandle->file = readFile;
    fileHandle->uuid = velox::StringIdLease(
        velox::fileIds(),
        "VectorIndexTest.cachedVectorIndexLoadsAfterFileHandleIsReleased");
    TabletReader::Options readerOptions;
    readerOptions.cacheIndex = true;
    readerOptions.blockCache = getBlockCache(cache.get());
    readerOptions.fileHandle = fileHandle.get();
    readerOptions.ioOptions.emplace(pool())
        .setMetadataIoStats(std::make_shared<velox::io::IoStatistics>())
        .setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
    tablet = TabletReader::create(readFile, pool(), readerOptions);
  }

  auto vectorIndex = tablet->vectorIndex("embedding");
  ASSERT_NE(vectorIndex, nullptr);
  const auto queryBegin = data.begin() + kQueryRow * kDimensions;
  const std::vector<float> query(queryBegin, queryBegin + kDimensions);
  const auto searchResult = vectorIndex->search({
      .numQueries = 1,
      .queryVectors = query,
      .numNeighbors = 1,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
  });
  const auto results = searchResult.results(0);
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results.front().rowId, kQueryRow);

  vectorIndex.reset();
  tablet.reset();
  testingResetBlockCache();
  cache->shutdown();
}

TEST_F(VectorIndexTest, readsAlignedBlocks) {
  constexpr uint64_t kAlignment{4'096};
  const auto written = writeIndexFromVectors(
      makeConfig(VectorIndexType::kIvfFlat),
      generateRandomVectors(100, kDimensions));
  const auto indexSize = written.indexData.size();
  ASSERT_NE(indexSize % kAlignment, 0);

  // Bytes past the index let an aligned read extend beyond it.
  const auto file = std::make_shared<DirectIoReadFile>(
      written.indexData + std::string(kAlignment, '\0'), kAlignment);

  auto ioStats = std::make_shared<velox::io::IoStatistics>();
  velox::io::ReaderOptions ioOptions(pool());
  ioOptions.setIndexIoStats(ioStats);
  const IndexLookup::Options indexOptions{
      .file = file,
      .ioOptions = &ioOptions,
  };
  const auto directory = VectorIndexDirectory::create(
      Section{MetadataBuffer{toPinnedBuffer(
          MetadataBuffer::decompress(
              written.directoryData, CompressionType::Uncompressed, pool()))}},
      indexOptions);
  EXPECT_NE(directory.load("embedding"), nullptr);
  EXPECT_EQ(ioStats->read().sum(), velox::bits::roundUp(indexSize, kAlignment));
}

TEST_F(VectorIndexTest, partitionMetadataMatchesBuiltIndex) {
  constexpr uint32_t kNumVectors = 100;
  auto config = makeConfig(VectorIndexType::kIvfFlat);
  config.numPartitions = 8;
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written =
      writeIndex(config, {makeInputFromVectors(data, kDimensions)});

  const auto* index = serializedIndex(written);
  ASSERT_NE(index, nullptr);
  ASSERT_NE(index->config(), nullptr);
  EXPECT_EQ(index->config()->num_partitions(), 2);
}

TEST_F(VectorIndexTest, hnswMetadataHasNoIvfPartitions) {
  constexpr uint32_t kNumVectors = 100;
  auto config = makeConfig(VectorIndexType::kHnswSq8);
  config.numPartitions = 8;
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written =
      writeIndex(config, {makeInputFromVectors(data, kDimensions)});

  const auto* index = serializedIndex(written);
  ASSERT_NE(index, nullptr);
  ASSERT_NE(index->config(), nullptr);
  EXPECT_EQ(index->config()->num_partitions(), 0);
}

TEST_F(VectorIndexTest, hnswSearchDepth) {
  constexpr uint32_t kNumVectors{200};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kHnswSq8),
      {makeInputFromVectors(data, kDimensions)});
  const auto reader = readIndex(written);

  auto searchConfig = VectorIndex::SearchConfig{
      .numQueries = 1,
      .queryVectors =
          std::vector<float>(data.begin(), data.begin() + kDimensions),
      .numNeighbors = 1,
      .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(16),
  };
  const auto searchResult = reader->search(searchConfig);
  const auto results = searchResult.results(0);
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results.front().rowId, 0);

  searchConfig.searchOptions =
      std::make_shared<VectorIndex::HnswSearchOptions>(0);
  NIMBLE_ASSERT_THROW(
      reader->search(searchConfig), "HNSW search depth must be positive");
}

TEST_F(VectorIndexTest, metadataAllIndexTypes) {
  struct TestParam {
    VectorIndexType indexType;
    VectorDistanceMetric metric;
    std::shared_ptr<const VectorIndex::SearchOptions> searchOptions;
    std::string debugString() const {
      return fmt::format(
          "indexType={}, metric={}",
          static_cast<int>(indexType),
          static_cast<int>(metric));
    }
  };

  std::vector<TestParam> testParams = {
      {
          .indexType = VectorIndexType::kIvfFlat,
          .metric = VectorDistanceMetric::kL2,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      },
      {
          .indexType = VectorIndexType::kIvfSq8,
          .metric = VectorDistanceMetric::kCosine,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      },
      {
          .indexType = VectorIndexType::kIvfPq,
          .metric = VectorDistanceMetric::kDotProduct,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      },
      {
          .indexType = VectorIndexType::kIvfRaBitQ,
          .metric = VectorDistanceMetric::kL2,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      },
#ifndef DISABLE_META_INTERNAL_FAISS_IVF_RABITQ_FAST_SCAN
      {
          .indexType = VectorIndexType::kIvfRaBitQFastScan,
          .metric = VectorDistanceMetric::kL2,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
      },
#endif
      {
          .indexType = VectorIndexType::kHnswSq8,
          .metric = VectorDistanceMetric::kL2,
          .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(32),
      },
  };

  for (const auto& param : testParams) {
    SCOPED_TRACE(param.debugString());

    auto config = makeConfig(param.indexType, param.metric);
    if (param.indexType == VectorIndexType::kIvfPq) {
      config.pqSubQuantizers = 8;
    }
    auto data = generateRandomVectors(500, kDimensions);
    auto batch = makeInputFromVectors(data, kDimensions);
    auto written = writeIndex(config, {batch});
    ASSERT_FALSE(written.directoryData.empty());

    auto reader = readIndex(written);
    ASSERT_NE(reader, nullptr);
    EXPECT_EQ(reader->indexType(), param.indexType);
    EXPECT_EQ(reader->metric(), param.metric);
    EXPECT_EQ(reader->dimensions(), kDimensions);
    EXPECT_EQ(reader->numVectors(), 500);

    const auto searchResult = reader->search({
        .numQueries = 1,
        .queryVectors =
            std::vector<float>(data.begin(), data.begin() + kDimensions),
        .numNeighbors = 10,
        .searchOptions = param.searchOptions,
    });
    const auto results = searchResult.results(0);
    ASSERT_FALSE(results.empty());
    EXPECT_LE(results.size(), 10);
    for (const auto& result : results) {
      EXPECT_GE(result.rowId, 0);
      EXPECT_LT(result.rowId, 500);
      EXPECT_TRUE(std::isfinite(result.score));
    }
  }
}

// ---------------------------------------------------------------------------
// Multiple batch / incremental write tests.
// ---------------------------------------------------------------------------

TEST_F(VectorIndexTest, multipleBatchesAccumulate) {
  const uint32_t numVectorsPerBatch = 200;
  const uint32_t numBatches = 5;
  const uint32_t totalVectors = numVectorsPerBatch * numBatches;

  auto config = makeConfig(VectorIndexType::kIvfFlat);

  std::vector<velox::RowVectorPtr> batches;
  for (uint32_t batchIndex = 0; batchIndex < numBatches; ++batchIndex) {
    auto data = generateRandomVectors(
        numVectorsPerBatch, kDimensions, kSeed + static_cast<int>(batchIndex));
    batches.push_back(makeInputFromVectors(
        data,
        kDimensions,
        static_cast<int32_t>(batchIndex * numVectorsPerBatch)));
  }

  auto written = writeIndex(config, batches);
  ASSERT_FALSE(written.directoryData.empty());

  auto reader = readIndex(written);
  ASSERT_NE(reader, nullptr);
  EXPECT_EQ(reader->numVectors(), totalVectors);

  // Search should find vectors from any batch.
  auto queries = generateRandomVectors(10, kDimensions, /*seed=*/77);
  const auto searchResult = reader->search({
      .numQueries = 10,
      .queryVectors = std::move(queries),
      .numNeighbors = 5,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
  });
  ASSERT_EQ(searchResult.numQueries(), 10);
  for (size_t queryIndex = 0; queryIndex < 10; ++queryIndex) {
    const auto results = searchResult.results(queryIndex);
    ASSERT_FALSE(results.empty());
    for (const auto& result : results) {
      EXPECT_GE(result.rowId, 0);
      EXPECT_LT(result.rowId, static_cast<int64_t>(totalVectors));
    }
  }
}

TEST_F(VectorIndexTest, invalidBatchDoesNotMutateOtherIndexes) {
  constexpr velox::vector_size_t kNumVectors{100};
  const auto firstInput = makeInputFromVectors(
      generateRandomVectors(kNumVectors, kDimensions), kDimensions);
  const auto secondInput = makeInputFromVectors(
      generateRandomVectors(kNumVectors, kDimensions, /*seed=*/99),
      kDimensions);
  const auto type = velox::ROW({
      {"id", velox::INTEGER()},
      {"first_embedding", velox::ARRAY(velox::REAL())},
      {"second_embedding", velox::ARRAY(velox::REAL())},
  });
  const auto input = std::make_shared<velox::RowVector>(
      pool(),
      type,
      nullptr,
      kNumVectors,
      std::vector<velox::VectorPtr>{
          firstInput->childAt(0),
          firstInput->childAt(1),
          secondInput->childAt(1),
      });

  auto firstConfig = makeConfig(VectorIndexType::kIvfFlat);
  firstConfig.columnName = "first_embedding";
  auto secondConfig = makeConfig(VectorIndexType::kIvfSq8);
  secondConfig.columnName = "second_embedding";
  const std::array configs{firstConfig, secondConfig};
  auto writer = VectorIndexWriter::create(configs, type, pool());

  input->childAt(2)->setNull(0, true);
  NIMBLE_ASSERT_THROW(
      writer->write(input), "Vector index column contains a null row");
  input->childAt(2)->setNull(0, false);
  writer->write(input);

  const auto written = closeWriter(*writer);
  const auto* directory =
      flatbuffers::GetRoot<serialization::VectorIndexDirectory>(
          written.directoryData.data());
  ASSERT_NE(directory, nullptr);
  ASSERT_NE(directory->indices(), nullptr);
  ASSERT_EQ(directory->indices()->size(), configs.size());
  for (const auto* descriptor : *directory->indices()) {
    ASSERT_NE(descriptor, nullptr);
    ASSERT_NE(descriptor->config(), nullptr);
    EXPECT_EQ(descriptor->config()->num_vectors(), kNumVectors);
  }
}

// ---------------------------------------------------------------------------
// Edge cases and error handling.
// ---------------------------------------------------------------------------

TEST_F(VectorIndexTest, emptyInputOmitsSections) {
  auto config = makeConfig(VectorIndexType::kIvfFlat);
  auto type = createType();
  auto writer = createWriter(config, type);

  bool dataSectionWritten = false;
  bool sectionWritten = false;
  const CreateMetadataSectionFn createMetadataFn =
      [&dataSectionWritten](std::string_view) {
        dataSectionWritten = true;
        return MetadataSection{};
      };
  auto writeMetadataFn = [&sectionWritten](
                             const std::string&, std::string_view) {
    sectionWritten = true;
  };
  writer->close(createMetadataFn, writeMetadataFn);
  EXPECT_FALSE(dataSectionWritten);
  EXPECT_FALSE(sectionWritten);
}

TEST_F(VectorIndexTest, configuredWithoutWriterFactoryFails) {
  const auto type = createType();
  WriterOptions writerOptions;
  writerOptions.vectorIndexConfigs = {makeConfig(VectorIndexType::kIvfFlat)};
  // vectorIndexWriterFactory deliberately left unset.

  std::string fileData;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&fileData);
  NIMBLE_ASSERT_USER_THROW(
      Writer(type, std::move(writeFile), *pool(), std::move(writerOptions)),
      "WriterOptions::vectorIndexWriterFactory must be set");
}

TEST_F(VectorIndexTest, emptyFileOmitsVectorIndex) {
  const auto type = createType();
  WriterOptions writerOptions;
  writerOptions.vectorIndexConfigs = {makeConfig(VectorIndexType::kIvfFlat)};
  writerOptions.vectorIndexWriterFactory = VectorIndexWriter::create;

  std::string fileData;
  auto writeFile = std::make_unique<velox::InMemoryWriteFile>(&fileData);
  Writer writer(type, std::move(writeFile), *pool(), std::move(writerOptions));
  writer.close();

  auto readFile = std::make_shared<velox::InMemoryReadFile>(fileData);
  TabletReader::Options readerOptions;
  readerOptions.ioOptions.emplace(pool())
      .setMetadataIoStats(std::make_shared<velox::io::IoStatistics>())
      .setIndexIoStats(std::make_shared<velox::io::IoStatistics>());
  const auto tablet = TabletReader::create(readFile, pool(), readerOptions);
  EXPECT_FALSE(tablet->hasOptionalSection(std::string{kVectorIndexSection}));
}

TEST_F(VectorIndexTest, noConfig) {
  auto type = createType();
  NIMBLE_ASSERT_THROW(
      VectorIndexWriter::create(
          std::span<const VectorIndexConfig>{}, type, pool()),
      "Vector index configs must not be empty");
}

TEST_F(VectorIndexTest, nullVectorRejected) {
  auto writer =
      createWriter(makeConfig(VectorIndexType::kIvfFlat), createType());
  const auto data = generateRandomVectors(10, kDimensions);
  const auto batch = makeInputFromVectors(data, kDimensions);
  batch->childAt(1)->setNull(3, true);

  NIMBLE_ASSERT_THROW(
      writer->write(batch), "Vector index column contains a null row");
}

TEST_F(VectorIndexTest, topLevelNullRejected) {
  auto writer =
      createWriter(makeConfig(VectorIndexType::kIvfFlat), createType());
  const auto data = generateRandomVectors(10, kDimensions);
  const auto batch = makeInputFromVectors(data, kDimensions);
  batch->setNull(3, true);

  NIMBLE_ASSERT_THROW(
      writer->write(batch), "Input contains a null top-level row");
}

TEST_F(VectorIndexTest, usesTopLevelRowCount) {
  constexpr velox::vector_size_t kNumRows{5};
  const auto data = generateRandomVectors(10, kDimensions);
  const auto batch = makeInputFromVectors(data, kDimensions);
  const auto shorterBatch = std::make_shared<velox::RowVector>(
      pool(), createType(), nullptr, kNumRows, batch->children());

  const auto written =
      writeIndex(makeConfig(VectorIndexType::kIvfFlat), {shorterBatch});
  const auto* index = serializedIndex(written);
  ASSERT_NE(index, nullptr);
  ASSERT_NE(index->config(), nullptr);
  EXPECT_EQ(index->config()->num_vectors(), kNumRows);
}

TEST_F(VectorIndexTest, dictionaryEncodedVectors) {
  constexpr velox::vector_size_t kNumVectors{100};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto input = makeInputFromVectors(data, kDimensions);
  const auto* arrayVector = input->childAt(1)->as<velox::ArrayVector>();
  ASSERT_NE(arrayVector, nullptr);

  const auto numElements = kNumVectors * kDimensions;
  auto elementIndices =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(numElements, pool());
  auto* rawElementIndices = elementIndices->asMutable<velox::vector_size_t>();
  for (velox::vector_size_t i = 0; i < numElements; ++i) {
    rawElementIndices[i] = i;
  }
  const auto encodedElements = velox::BaseVector::wrapInDictionary(
      nullptr, elementIndices, numElements, arrayVector->elements());
  const auto encodedArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::REAL()),
      nullptr,
      kNumVectors,
      arrayVector->offsets(),
      arrayVector->sizes(),
      encodedElements);

  auto rowIndices =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(kNumVectors, pool());
  auto* rawRowIndices = rowIndices->asMutable<velox::vector_size_t>();
  for (velox::vector_size_t row = 0; row < kNumVectors; ++row) {
    rawRowIndices[row] = kNumVectors - row - 1;
  }
  const auto encodedEmbedding = velox::BaseVector::wrapInDictionary(
      nullptr, rowIndices, kNumVectors, encodedArray);
  const auto encodedInput = std::make_shared<velox::RowVector>(
      pool(),
      createType(),
      nullptr,
      kNumVectors,
      std::vector<velox::VectorPtr>{input->childAt(0), encodedEmbedding});

  auto config = makeConfig(VectorIndexType::kIvfFlat);
  config.numPartitions = 2;
  const auto written = writeIndex(config, {encodedInput});
  const auto reader = readIndex(written);
  const auto queryBegin = data.end() - kDimensions;
  const auto searchResult = reader->search({
      .numQueries = 1,
      .queryVectors = std::vector<float>(queryBegin, data.end()),
      .numNeighbors = 1,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(2),
  });
  const auto results = searchResult.results(0);

  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results.front().rowId, 0);
}

TEST_F(VectorIndexTest, nullVectorElementRejected) {
  auto writer =
      createWriter(makeConfig(VectorIndexType::kIvfFlat), createType());
  const auto data = generateRandomVectors(10, kDimensions);
  const auto batch = makeInputFromVectors(data, kDimensions);
  batch->childAt(1)->as<velox::ArrayVector>()->elements()->setNull(
      kDimensions + 1, true);

  NIMBLE_ASSERT_THROW(
      writer->write(batch), "Vector index column contains a null element");
}

TEST_F(VectorIndexTest, invalidPqConfigurationRejected) {
  auto config = makeConfig(VectorIndexType::kIvfPq);

  for (const uint32_t numSubQuantizers : {0, 3}) {
    SCOPED_TRACE(fmt::format("numSubQuantizers={}", numSubQuantizers));
    config.pqSubQuantizers = numSubQuantizers;
    NIMBLE_ASSERT_THROW(createWriter(config, createType()), "PQ");
  }

  config.pqSubQuantizers = 8;
  for (const uint8_t bitsPerCode : {0, 25}) {
    SCOPED_TRACE(fmt::format("bitsPerCode={}", bitsPerCode));
    config.pqBits = bitsPerCode;
    NIMBLE_ASSERT_THROW(createWriter(config, createType()), "PQ bits per code");
  }
}

TEST_F(VectorIndexTest, invalidIndexSizeLimitRejected) {
  for (const uint64_t maxIndexSizeBytes :
       std::array<uint64_t, 2>{0, kMaxVectorIndexSizeBytes + 1}) {
    SCOPED_TRACE(fmt::format("maxIndexSizeBytes={}", maxIndexSizeBytes));
    auto config = makeConfig(VectorIndexType::kIvfFlat);
    config.maxIndexSizeBytes = maxIndexSizeBytes;
    NIMBLE_ASSERT_THROW(
        createWriter(config, createType()), "Vector index size limit");
  }
}

TEST_F(VectorIndexTest, bufferedVectorSizeLimitExceeded) {
  auto config = makeConfig(VectorIndexType::kIvfFlat);
  config.maxBufferedVectorSizeBytes = 9 * kDimensions * sizeof(float);
  auto writer = createWriter(config, createType());
  const auto input =
      makeInputFromVectors(generateRandomVectors(10, kDimensions), kDimensions);

  NIMBLE_ASSERT_THROW(writer->write(input), "Buffered vector data exceeds");
}

TEST_F(VectorIndexTest, dimensionMismatchOnSearch) {
  auto data = generateRandomVectors(200, kDimensions);
  auto config = makeConfig(VectorIndexType::kIvfFlat);
  auto batch = makeInputFromVectors(data, kDimensions);
  auto written = writeIndex(config, {batch});

  auto reader = readIndex(written);
  ASSERT_NE(reader, nullptr);

  VectorIndex::SearchConfig searchConfig{
      .numQueries = 1,
      .queryVectors = std::vector<float>(kDimensions + 1, 0.0f),
      .numNeighbors = 5,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
  };
  NIMBLE_ASSERT_THROW(
      reader->search(searchConfig), "Query vector batch size does not match");
}

TEST_F(VectorIndexTest, emptyDirectoryRejected) {
  NIMBLE_ASSERT_THROW(
      readDirectory({}), "Vector index directory must not be empty");
}

TEST_F(VectorIndexTest, missingIoStatsDeferredUntilLoad) {
  constexpr uint32_t kNumVectors{100};
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(
          generateRandomVectors(kNumVectors, kDimensions), kDimensions)});
  auto directoryBuffer = MetadataBuffer::decompress(
      written.directoryData, CompressionType::Uncompressed, pool());
  velox::io::ReaderOptions ioOptions(pool());
  IndexLookup::Options indexOptions{
      .file = std::make_shared<velox::InMemoryReadFile>(written.indexData),
      .ioOptions = &ioOptions,
  };

  const auto directory = VectorIndexDirectory::create(
      Section{MetadataBuffer{toPinnedBuffer(std::move(directoryBuffer))}},
      indexOptions);
  EXPECT_TRUE(directory.contains("embedding"));
  NIMBLE_ASSERT_THROW(directory.load("embedding"), "indexIoStats must be set");
}

TEST_F(VectorIndexTest, invalidDirectoryLimitsRejected) {
  constexpr uint32_t kNumVectors{100};
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(
          generateRandomVectors(kNumVectors, kDimensions), kDimensions)});
  const auto* original = serializedIndex(written);
  ASSERT_NE(original->config(), nullptr);
  ASSERT_NE(original->index_data(), nullptr);

  struct TestCase {
    uint32_t dimensions;
    uint64_t numVectors;
    uint32_t indexSize;
    uint32_t uncompressedSize;
  };
  const auto* originalSection = original->index_data();
  const auto originalUncompressedSize = originalSection->uncompressed_size();
  const std::array testCases{
      TestCase{
          0,
          kNumVectors,
          originalSection->size(),
          originalUncompressedSize,
      },
      TestCase{
          static_cast<uint32_t>(std::numeric_limits<int>::max()) + 1,
          kNumVectors,
          originalSection->size(),
          originalUncompressedSize,
      },
      TestCase{
          kDimensions,
          0,
          originalSection->size(),
          originalUncompressedSize,
      },
      TestCase{
          kDimensions,
          static_cast<uint64_t>(std::numeric_limits<faiss::idx_t>::max()) + 1,
          originalSection->size(),
          originalUncompressedSize,
      },
      TestCase{
          kDimensions,
          kNumVectors,
          0,
          originalUncompressedSize,
      },
      TestCase{
          kDimensions,
          kNumVectors,
          static_cast<uint32_t>(kMaxVectorIndexSizeBytes + 1),
          originalUncompressedSize,
      },
      TestCase{
          kDimensions,
          kNumVectors,
          originalSection->size(),
          static_cast<uint32_t>(kMaxVectorIndexSizeBytes + 1),
      },
      TestCase{kDimensions, kNumVectors, originalSection->size(), 0},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(
        fmt::format(
            "dimensions={}, numVectors={}, indexSize={}, uncompressedSize={}",
            testCase.dimensions,
            testCase.numVectors,
            testCase.indexSize,
            testCase.uncompressedSize));
    flatbuffers::FlatBufferBuilder builder;
    const auto config = serialization::CreateVectorIndexMeta(
        builder,
        builder.CreateString(original->config()->column_name()->string_view()),
        testCase.dimensions,
        original->config()->metric(),
        original->config()->index_type(),
        original->config()->num_partitions(),
        testCase.numVectors);
    const auto section = serialization::CreateMetadataSection(
        builder,
        originalSection->offset(),
        testCase.indexSize,
        originalSection->compression_type(),
        testCase.uncompressedSize);
    const auto descriptor =
        serialization::CreateVectorIndex(builder, config, section);
    builder.Finish(
        serialization::CreateVectorIndexDirectory(
            builder, builder.CreateVector(&descriptor, 1)));

    auto invalid = written;
    invalid.directoryData.assign(
        reinterpret_cast<const char*>(builder.GetBufferPointer()),
        builder.GetSize());
    NIMBLE_ASSERT_THROW(readDirectory(invalid), "VectorIndex");
  }
}

TEST_F(VectorIndexTest, invalidDirectoryEnumsRejectedAsCorruptFile) {
  constexpr uint32_t kNumVectors{100};
  const auto written = writeIndex(
      makeConfig(VectorIndexType::kIvfFlat),
      {makeInputFromVectors(
          generateRandomVectors(kNumVectors, kDimensions), kDimensions)});
  const auto* original = serializedIndex(written);
  ASSERT_NE(original->config(), nullptr);
  ASSERT_NE(original->index_data(), nullptr);

  enum class Field {
    kMetric,
    kIndexType,
    kCompressionType,
  };
  const std::array fields{
      Field::kMetric,
      Field::kIndexType,
      Field::kCompressionType,
  };

  for (const auto field : fields) {
    SCOPED_TRACE(fmt::format("field={}", static_cast<int>(field)));
    flatbuffers::FlatBufferBuilder builder;
    builder.ForceDefaults(true);
    const auto config = serialization::CreateVectorIndexMeta(
        builder,
        builder.CreateString(original->config()->column_name()->string_view()),
        original->config()->dimensions(),
        serialization::VectorDistanceMetric_Cosine,
        serialization::VectorIndexType_IVF_SQ8,
        original->config()->num_partitions(),
        original->config()->num_vectors());
    const auto section = serialization::CreateMetadataSection(
        builder,
        original->index_data()->offset(),
        original->index_data()->size(),
        serialization::CompressionType_Zstd,
        original->index_data()->uncompressed_size());
    const auto descriptorOffset =
        serialization::CreateVectorIndex(builder, config, section);
    builder.Finish(
        serialization::CreateVectorIndexDirectory(
            builder, builder.CreateVector(&descriptorOffset, 1)));

    WrittenIndexes invalid{
        .indexData = written.indexData,
        .directoryData = std::string(
            reinterpret_cast<const char*>(builder.GetBufferPointer()),
            builder.GetSize()),
    };
    const auto* directory =
        flatbuffers::GetRoot<serialization::VectorIndexDirectory>(
            invalid.directoryData.data());
    auto* descriptor =
        const_cast<serialization::VectorIndex*>(directory->indices()->Get(0));
    if (field == Field::kCompressionType) {
      auto* sectionTable = reinterpret_cast<flatbuffers::Table*>(
          const_cast<serialization::MetadataSection*>(
              descriptor->index_data()));
      ASSERT_TRUE(sectionTable->SetField<uint8_t>(
          serialization::MetadataSection::VT_COMPRESSION_TYPE, 255));
    } else {
      auto* configTable = reinterpret_cast<flatbuffers::Table*>(
          const_cast<serialization::VectorIndexMeta*>(descriptor->config()));
      const auto fieldOffset = field == Field::kMetric
          ? serialization::VectorIndexMeta::VT_METRIC
          : serialization::VectorIndexMeta::VT_INDEX_TYPE;
      ASSERT_TRUE(configTable->SetField<int8_t>(fieldOffset, 127));
    }
    EXPECT_THROW(readDirectory(invalid), NimbleUserError);
  }
}

TEST_F(VectorIndexTest, numNeighborsLargerThanDataset) {
  auto data = generateRandomVectors(50, kDimensions);
  auto config = makeConfig(VectorIndexType::kIvfFlat);
  config.numPartitions = 2;
  auto batch = makeInputFromVectors(data, kDimensions);
  auto written = writeIndex(config, {batch});

  auto reader = readIndex(written);
  ASSERT_NE(reader, nullptr);

  std::vector<float> queryVector(kDimensions, 0.5f);
  VectorIndex::SearchConfig searchConfig{
      .numQueries = 1,
      .queryVectors = queryVector,
      .numNeighbors = 100,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(2),
  };
  const auto searchResult = reader->search(searchConfig);
  const auto results = searchResult.results(0);

  // Should return at most the number of vectors in the dataset.
  EXPECT_LE(results.size(), 50);
  EXPECT_FALSE(results.empty());
}

TEST_F(VectorIndexTest, singleVector) {
  std::vector<float> data(kDimensions, 1.0f);
  auto config = makeConfig(VectorIndexType::kIvfFlat);
  config.numPartitions = 1;
  auto batch = makeInputFromVectors(data, kDimensions);
  auto written = writeIndex(config, {batch});
  ASSERT_FALSE(written.directoryData.empty());

  auto reader = readIndex(written);
  ASSERT_NE(reader, nullptr);
  EXPECT_EQ(reader->numVectors(), 1);

  VectorIndex::SearchConfig searchConfig{
      .numQueries = 1,
      .queryVectors = std::vector<float>(kDimensions, 1.0f),
      .numNeighbors = 1,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(1),
  };
  const auto searchResult = reader->search(searchConfig);
  const auto results = searchResult.results(0);
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].rowId, 0);
  EXPECT_NEAR(results[0].score, 0.0f, 1e-6f);
}

TEST_F(VectorIndexTest, maxIndexSizeExceeded) {
  auto data = generateRandomVectors(500, kDimensions);
  auto config = makeConfig(VectorIndexType::kIvfFlat);
  config.maxIndexSizeBytes = 1;

  auto type = createType();
  auto writer = createWriter(config, type);
  auto batch = makeInputFromVectors(data, kDimensions);
  writer->write(batch);

  bool dataSectionWritten = false;
  bool sectionWritten = false;
  const CreateMetadataSectionFn createMetadataFn =
      [&dataSectionWritten](std::string_view) {
        dataSectionWritten = true;
        return MetadataSection{};
      };
  auto writeMetadataFn = [&sectionWritten](
                             const std::string&, std::string_view) {
    sectionWritten = true;
  };
  NIMBLE_ASSERT_THROW(
      writer->close(createMetadataFn, writeMetadataFn),
      "Serialized vector index exceeds the configured limit");
  EXPECT_FALSE(dataSectionWritten);
  EXPECT_FALSE(sectionWritten);
}

TEST_F(VectorIndexTest, missingUncompressedIndexSizeRejected) {
  constexpr uint32_t kNumVectors{100};
  auto writer =
      createWriter(makeConfig(VectorIndexType::kIvfFlat), createType());
  writer->write(makeInputFromVectors(
      generateRandomVectors(kNumVectors, kDimensions), kDimensions));

  bool sectionWritten{false};
  const CreateMetadataSectionFn createMetadataFn =
      [](std::string_view content) {
        return MetadataSection{
            0,
            static_cast<uint32_t>(content.size()),
            CompressionType::Uncompressed,
        };
      };
  const WriteOptionalSectionFn writeMetadataFn =
      [&sectionWritten](const std::string&, std::string_view) {
        sectionWritten = true;
      };

  NIMBLE_ASSERT_THROW(
      writer->close(createMetadataFn, writeMetadataFn),
      "Persisted vector index must record its uncompressed size");
  EXPECT_FALSE(sectionWritten);
}

// Returns the fraction of expected row IDs that the actual results contain.
double rowIdOverlap(
    folly::Range<const VectorIndex::SearchResult*> actual,
    folly::Range<const VectorIndex::SearchResult*> expected) {
  if (expected.empty()) {
    return 1.0;
  }
  std::set<int64_t> actualRows;
  for (const auto& result : actual) {
    actualRows.insert(result.rowId);
  }
  size_t numMatches{0};
  for (const auto& result : expected) {
    numMatches += actualRows.count(result.rowId);
  }
  return static_cast<double>(numMatches) / static_cast<double>(expected.size());
}

double meanRowIdOverlap(
    const VectorIndex::SearchResults& actual,
    const VectorIndex::SearchResults& expected) {
  double totalOverlap{0};
  for (size_t queryIndex = 0; queryIndex < expected.numQueries();
       ++queryIndex) {
    totalOverlap +=
        rowIdOverlap(actual.results(queryIndex), expected.results(queryIndex));
  }
  return totalOverlap / static_cast<double>(expected.numQueries());
}

TEST_F(VectorIndexTest, gpuSearchMatchesCpu) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  struct TestParam {
    VectorIndexType indexType;
    VectorDistanceMetric metric;
    // Quantized codes are scored with different arithmetic on the GPU.
    double minOverlap;
  };
  constexpr uint32_t kNumVectors{2'000};
  constexpr uint32_t kNumQueries{50};
  constexpr uint32_t kNumNeighbors{10};
  constexpr uint32_t kNumPartitions{16};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);

  const std::array testParams{
      TestParam{VectorIndexType::kIvfFlat, VectorDistanceMetric::kL2, 1.0},
      TestParam{VectorIndexType::kIvfFlat, VectorDistanceMetric::kCosine, 1.0},
      TestParam{
          VectorIndexType::kIvfFlat, VectorDistanceMetric::kDotProduct, 1.0},
      TestParam{VectorIndexType::kIvfSq8, VectorDistanceMetric::kL2, 0.9},
      TestParam{VectorIndexType::kIvfSq8, VectorDistanceMetric::kCosine, 0.9},
      TestParam{VectorIndexType::kIvfPq, VectorDistanceMetric::kL2, 0.8},
  };
  for (const auto& param : testParams) {
    SCOPED_TRACE(
        fmt::format(
            "indexType={}, metric={}",
            static_cast<int>(param.indexType),
            static_cast<int>(param.metric)));
    const auto reader = readIndex(writeIndexFromVectors(
        makeConfig(param.indexType, param.metric, kDimensions, kNumPartitions),
        data));
    const auto search = [&](bool useGpu) {
      return reader->search({
          .numQueries = kNumQueries,
          .queryVectors = queries,
          .numNeighbors = kNumNeighbors,
          .searchOptions =
              std::make_shared<VectorIndex::IvfSearchOptions>(kNumPartitions),
          .useGpu = useGpu,
      });
    };
    const auto cpuResults = search(/*useGpu=*/false);
    const auto gpuResults = search(/*useGpu=*/true);
    EXPECT_FALSE(cpuResults.stats().usedGpu);
    ASSERT_TRUE(gpuResults.stats().usedGpu);
    EXPECT_FALSE(gpuResults.stats().ivf.has_value());
    ASSERT_EQ(gpuResults.numQueries(), kNumQueries);

    double totalOverlap{0};
    for (size_t queryIndex = 0; queryIndex < kNumQueries; ++queryIndex) {
      const auto gpu = gpuResults.results(queryIndex);
      const auto cpu = cpuResults.results(queryIndex);
      ASSERT_EQ(gpu.size(), cpu.size());
      totalOverlap += rowIdOverlap(gpu, cpu);
      if (param.indexType == VectorIndexType::kIvfFlat) {
        for (size_t i = 0; i < cpu.size(); ++i) {
          EXPECT_EQ(gpu[i].rowId, cpu[i].rowId);
          EXPECT_NEAR(gpu[i].score, cpu[i].score, 1e-4);
        }
      }
    }
    EXPECT_GE(totalOverlap / kNumQueries, param.minOverlap);
  }
}

TEST_F(VectorIndexTest, gpuIvfPqReturnsShortResults) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }

  constexpr uint32_t kNumVectors{1'024};
  constexpr uint32_t kNumNearVectors{256};
  constexpr uint32_t kDimensions{8};
  constexpr uint32_t kNumNeighbors{300};
  auto data = generateRandomVectors(kNumVectors, kDimensions);
  // Build two separated partitions, with fewer than kNumNeighbors in the
  // partition nearest the first query.
  for (size_t i = kNumNearVectors * kDimensions; i < data.size(); ++i) {
    data[i] += 100.0f;
  }

  auto config = makeConfig(
      VectorIndexType::kIvfPq, VectorDistanceMetric::kL2, kDimensions, 2);
  config.pqBits = 4;
  auto reader = readIndex(writeIndexFromVectors(config, data));
  std::vector<float> queries(2 * kDimensions, 0.0f);
  std::fill(queries.begin() + kDimensions, queries.end(), 100.0f);
  const auto results = reader->search({
      .numQueries = 2,
      .queryVectors = queries,
      .numNeighbors = kNumNeighbors,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(1),
      .useGpu = true,
  });

  ASSERT_TRUE(results.stats().usedGpu);
  ASSERT_EQ(results.numQueries(), 2);
  ASSERT_EQ(results.results(0).size(), kNumNearVectors);
  ASSERT_EQ(results.results(1).size(), kNumNeighbors);
  for (const auto& result : results.results(0)) {
    EXPECT_LT(result.rowId, kNumNearVectors);
  }
  for (const auto& result : results.results(1)) {
    EXPECT_GE(result.rowId, kNumNearVectors);
  }
}

TEST_F(VectorIndexTest, gpuSearchAppliesRowSelection) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{20};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  std::vector<uint8_t> everyFifthRow(velox::bits::nbytes(kNumVectors));
  for (uint32_t row = 0; row < kNumVectors; row += 5) {
    everyFifthRow[row / 8] |= static_cast<uint8_t>(1U << (row % 8));
  }
  const RowRange rowRange{100, 200};
  const auto reader = readIndex(
      writeIndexFromVectors(makeConfig(VectorIndexType::kIvfFlat), data));

  const std::array selections{
      VectorIndex::SearchConfig::RowSelection::fromBitmap(everyFifthRow),
      VectorIndex::SearchConfig::RowSelection::fromRange(rowRange),
  };
  for (size_t selectionIndex = 0; selectionIndex < selections.size();
       ++selectionIndex) {
    SCOPED_TRACE(fmt::format("selection={}", selectionIndex));
    const auto search = [&](bool useGpu) {
      return reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numNeighbors = kNumNeighbors,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(
              std::numeric_limits<uint32_t>::max()),
          .rowSelection = selections[selectionIndex],
          .useGpu = useGpu,
      });
    };
    const auto cpuResults = search(/*useGpu=*/false);
    const auto gpuResults = search(/*useGpu=*/true);
    ASSERT_TRUE(gpuResults.stats().usedGpu);
    const auto results = gpuResults.results(0);
    ASSERT_EQ(results.size(), kNumNeighbors);
    for (const auto& result : results) {
      if (selectionIndex == 0) {
        EXPECT_EQ(result.rowId % 5, 0);
      } else {
        EXPECT_GE(result.rowId, rowRange.startRow);
        EXPECT_LT(result.rowId, rowRange.endRow);
      }
    }
    EXPECT_EQ(rowIdOverlap(results, cpuResults.results(0)), 1.0);
  }
}

TEST_F(VectorIndexTest, gpuSearchFallsBackToCpu) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{500};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  const auto usedGpu =
      [&](VectorIndexType indexType,
          std::shared_ptr<const VectorIndex::SearchOptions> searchOptions,
          bool useGpu) {
        const auto reader =
            readIndex(writeIndexFromVectors(makeConfig(indexType), data));
        return reader
            ->search({
                .numQueries = 1,
                .queryVectors = query,
                .numNeighbors = 10,
                .searchOptions = std::move(searchOptions),
                .useGpu = useGpu,
            })
            .stats()
            .usedGpu;
      };
  const auto ivfOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8);

#ifdef VELOX_ENABLE_FAISS_GPU
  EXPECT_FALSE(GpuVectorIndex::supports(VectorIndexType::kIvfRaBitQFastScan));
#endif
  EXPECT_FALSE(usedGpu(VectorIndexType::kIvfFlat, ivfOptions, false));
  EXPECT_TRUE(usedGpu(
      VectorIndexType::kHnswSq8,
      std::make_shared<VectorIndex::HnswSearchOptions>(32),
      true));
  EXPECT_TRUE(usedGpu(VectorIndexType::kIvfRaBitQ, ivfOptions, true));
  EXPECT_TRUE(usedGpu(
      VectorIndexType::kCagra,
      std::make_shared<VectorIndex::HnswSearchOptions>(32),
      true));
  EXPECT_FALSE(usedGpu(
      VectorIndexType::kIvfFlat,
      std::make_shared<VectorIndex::IvfSearchOptions>(8, 100, false),
      true));
  EXPECT_TRUE(usedGpu(VectorIndexType::kIvfFlat, ivfOptions, true));
}

TEST_F(VectorIndexTest, gpuCagraSearchAgreesWithCpu) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{1'000};
  constexpr uint32_t kNumQueries{20};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);
  const std::array metrics{
      VectorDistanceMetric::kL2,
      VectorDistanceMetric::kCosine,
      VectorDistanceMetric::kDotProduct,
  };
  for (const auto metric : metrics) {
    SCOPED_TRACE(static_cast<int>(metric));
    const auto reader = readIndex(writeIndexFromVectors(
        makeConfig(VectorIndexType::kCagra, metric), data));
    const auto search = [&](bool useGpu) {
      return reader->search({
          .numQueries = kNumQueries,
          .queryVectors = queries,
          .numNeighbors = kNumNeighbors,
          .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(64),
          .useGpu = useGpu,
      });
    };
    const auto cpuResults = search(/*useGpu=*/false);
    const auto gpuResults = search(/*useGpu=*/true);
    EXPECT_FALSE(cpuResults.stats().usedGpu);
    ASSERT_TRUE(gpuResults.stats().usedGpu);
    ASSERT_EQ(gpuResults.numQueries(), kNumQueries);
    for (size_t queryIndex = 0; queryIndex < kNumQueries; ++queryIndex) {
      ASSERT_EQ(gpuResults.results(queryIndex).size(), kNumNeighbors);
      ASSERT_EQ(cpuResults.results(queryIndex).size(), kNumNeighbors);
    }
    EXPECT_GE(meanRowIdOverlap(gpuResults, cpuResults), 0.4);
  }
}

TEST_F(VectorIndexTest, gpuCagraAppliesRowSelection) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  std::vector<uint8_t> everyFifthRow(velox::bits::nbytes(kNumVectors));
  for (uint32_t row = 0; row < kNumVectors; row += 5) {
    everyFifthRow[row / 8] |= static_cast<uint8_t>(1U << (row % 8));
  }
  const RowRange rowRange{100, 200};
  const auto reader = readIndex(
      writeIndexFromVectors(makeConfig(VectorIndexType::kCagra), data));
  const std::array selections{
      VectorIndex::SearchConfig::RowSelection::fromBitmap(everyFifthRow),
      VectorIndex::SearchConfig::RowSelection::fromRange(rowRange),
  };
  for (size_t selectionIndex = 0; selectionIndex < selections.size();
       ++selectionIndex) {
    SCOPED_TRACE(fmt::format("selection={}", selectionIndex));
    const auto search = [&](bool useGpu) {
      return reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numNeighbors = kNumNeighbors,
          .searchOptions =
              std::make_shared<VectorIndex::HnswSearchOptions>(128),
          .rowSelection = selections[selectionIndex],
          .useGpu = useGpu,
      });
    };
    const auto cpuResults = search(/*useGpu=*/false);
    const auto gpuResults = search(/*useGpu=*/true);
    ASSERT_TRUE(gpuResults.stats().usedGpu);
    const auto results = gpuResults.results(0);
    ASSERT_EQ(results.size(), kNumNeighbors);
    for (const auto& result : results) {
      if (selectionIndex == 0) {
        EXPECT_EQ(result.rowId % 5, 0);
      } else {
        EXPECT_GE(result.rowId, rowRange.startRow);
        EXPECT_LT(result.rowId, rowRange.endRow);
      }
    }
    EXPECT_GE(rowIdOverlap(results, cpuResults.results(0)), 0.4);
  }
}

TEST_F(VectorIndexTest, gpuHnswSearchAgreesWithCpu) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumQueries{20};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);
  const std::array metrics{
      VectorDistanceMetric::kL2,
      VectorDistanceMetric::kCosine,
      VectorDistanceMetric::kDotProduct,
  };
  for (const auto metric : metrics) {
    SCOPED_TRACE(static_cast<int>(metric));
    const auto reader = readIndex(writeIndexFromVectors(
        makeConfig(VectorIndexType::kHnswSq8, metric), data));
    const auto search = [&](bool useGpu) {
      return reader->search({
          .numQueries = kNumQueries,
          .queryVectors = queries,
          .numNeighbors = kNumNeighbors,
          .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(64),
          .useGpu = useGpu,
      });
    };
    const auto cpuResults = search(/*useGpu=*/false);
    const auto gpuResults = search(/*useGpu=*/true);
    EXPECT_FALSE(cpuResults.stats().usedGpu);
    ASSERT_TRUE(gpuResults.stats().usedGpu);
    for (size_t queryIndex = 0; queryIndex < kNumQueries; ++queryIndex) {
      ASSERT_EQ(gpuResults.results(queryIndex).size(), kNumNeighbors);
      ASSERT_EQ(cpuResults.results(queryIndex).size(), kNumNeighbors);
    }
    // The GPU index is a CAGRA graph of the reconstructed SQ8 vectors.
    EXPECT_GE(meanRowIdOverlap(gpuResults, cpuResults), 0.3);
  }
}

TEST_F(VectorIndexTest, gpuHnswAppliesRowSelection) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  std::vector<uint8_t> everyFifthRow(velox::bits::nbytes(kNumVectors));
  for (uint32_t row = 0; row < kNumVectors; row += 5) {
    everyFifthRow[row / 8] |= static_cast<uint8_t>(1U << (row % 8));
  }
  const RowRange rowRange{100, 200};
  const auto reader = readIndex(
      writeIndexFromVectors(makeConfig(VectorIndexType::kHnswSq8), data));
  const std::array selections{
      VectorIndex::SearchConfig::RowSelection::fromBitmap(everyFifthRow),
      VectorIndex::SearchConfig::RowSelection::fromRange(rowRange),
  };
  for (size_t selectionIndex = 0; selectionIndex < selections.size();
       ++selectionIndex) {
    SCOPED_TRACE(fmt::format("selection={}", selectionIndex));
    const auto search = [&](bool useGpu) {
      return reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numNeighbors = kNumNeighbors,
          .searchOptions =
              std::make_shared<VectorIndex::HnswSearchOptions>(128),
          .rowSelection = selections[selectionIndex],
          .useGpu = useGpu,
      });
    };
    const auto cpuResults = search(/*useGpu=*/false);
    const auto gpuResults = search(/*useGpu=*/true);
    ASSERT_TRUE(gpuResults.stats().usedGpu);
    const auto results = gpuResults.results(0);
    ASSERT_EQ(results.size(), kNumNeighbors);
    for (const auto& result : results) {
      if (selectionIndex == 0) {
        EXPECT_EQ(result.rowId % 5, 0);
      } else {
        EXPECT_GE(result.rowId, rowRange.startRow);
        EXPECT_LT(result.rowId, rowRange.endRow);
      }
    }
    EXPECT_GE(rowIdOverlap(results, cpuResults.results(0)), 0.3);
  }
}

// The probed partition holds fewer vectors than requested, so the search
// returns fewer results. cuVS leaves the unfilled slots in an unspecified
// state, which must neither fail the row ID validation nor reach the results.
TEST_F(VectorIndexTest, gpuSearchShortResults) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{1'000};
  constexpr uint32_t kNumQueries{20};
  constexpr uint32_t kNumPartitions{16};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);
  for (const auto indexType :
       {VectorIndexType::kIvfPq,
        VectorIndexType::kIvfFlat,
        VectorIndexType::kIvfSq8}) {
    for (const auto metric :
         {VectorDistanceMetric::kL2, VectorDistanceMetric::kCosine}) {
      const auto reader = readIndex(writeIndexFromVectors(
          makeConfig(indexType, metric, kDimensions, kNumPartitions), data));
      // From fewer neighbors than the probed partition holds, to far more.
      for (const uint32_t numNeighbors : {10U, 100U, 200U, 300U}) {
        SCOPED_TRACE(
            fmt::format(
                "indexType={}, metric={}, numNeighbors={}",
                static_cast<int>(indexType),
                static_cast<int>(metric),
                numNeighbors));
        const auto search = [&](bool useGpu) {
          return reader->search({
              .numQueries = kNumQueries,
              .queryVectors = queries,
              .numNeighbors = numNeighbors,
              .searchOptions =
                  std::make_shared<VectorIndex::IvfSearchOptions>(1),
              .useGpu = useGpu,
          });
        };
        const auto cpuResults = search(/*useGpu=*/false);
        const auto gpuResults = search(/*useGpu=*/true);
        // One partition is too short for the cuVS IVF-PQ radix selector.
        EXPECT_EQ(
            gpuResults.stats().usedGpu,
            indexType != VectorIndexType::kIvfPq || numNeighbors <= 256);
        ASSERT_EQ(gpuResults.numQueries(), kNumQueries);
        for (size_t queryIndex = 0; queryIndex < kNumQueries; ++queryIndex) {
          const auto gpu = gpuResults.results(queryIndex);
          const auto cpu = cpuResults.results(queryIndex);
          // Both return everything in the probed partition, up to the request.
          EXPECT_EQ(gpu.size(), cpu.size()) << "query " << queryIndex;
          std::unordered_set<int64_t> rowIds;
          for (size_t i = 0; i < gpu.size(); ++i) {
            EXPECT_GE(gpu[i].rowId, 0);
            EXPECT_LT(gpu[i].rowId, static_cast<int64_t>(kNumVectors));
            EXPECT_TRUE(rowIds.insert(gpu[i].rowId).second);
            if (i > 0) {
              // Each id kept its own score: scores are in order, best first.
              if (metric == VectorDistanceMetric::kL2) {
                EXPECT_LE(gpu[i - 1].score, gpu[i].score);
              } else {
                EXPECT_GE(gpu[i - 1].score, gpu[i].score);
              }
            }
          }
          EXPECT_GE(rowIdOverlap(gpu, cpu), 0.9) << "query " << queryIndex;
        }
      }
    }
  }
}

TEST_F(VectorIndexTest, gpuIvfPqCandidateBufferLimit) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{1'000};
  constexpr uint32_t kNumPartitions{16};
  constexpr uint32_t kNumNeighbors{257};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  const auto reader = readIndex(writeIndexFromVectors(
      makeConfig(
          VectorIndexType::kIvfPq,
          VectorDistanceMetric::kL2,
          kDimensions,
          kNumPartitions),
      data));
  using RowSelection = VectorIndex::SearchConfig::RowSelection;
  for (const auto& selection :
       {RowSelection::all(),
        RowSelection::fromRange(RowRange{0, kNumVectors - 1})}) {
    VectorIndex::SearchConfig config{
        .numQueries = 1,
        .queryVectors = query,
        .numNeighbors = kNumNeighbors,
        .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(1),
        .rowSelection = selection,
    };
    const auto cpu = reader->search(config);
    ASSERT_GT(cpu.totalNumResults(), 1);
    ASSERT_LT(cpu.totalNumResults(), kNumNeighbors);

    config.useGpu = true;
    const auto fallback = reader->search(config);
    EXPECT_FALSE(fallback.stats().usedGpu);
    expectSearchResultsEqual(fallback, cpu);

    // Probing four partitions provides enough slots for the same request.
    config.searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(4);
    const auto gpu = reader->search(config);
    ASSERT_TRUE(gpu.stats().usedGpu);
    config.useGpu = false;
    const auto cpuWithMoreProbes = reader->search(config);
    EXPECT_EQ(gpu.totalNumResults(), cpuWithMoreProbes.totalNumResults());
  }
}

// A row selection that passes few or no rows leaves most slots unfilled.
TEST_F(VectorIndexTest, gpuSearchShortResultsWithRowSelection) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{1'000};
  constexpr uint32_t kNumNeighbors{300};
  constexpr uint32_t kNumPartitions{16};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries = generateRandomVectors(4, kDimensions, /*seed=*/99);
  std::vector<uint8_t> onlyRowFive(velox::bits::nbytes(kNumVectors));
  onlyRowFive[0] = 1U << 5;
  const std::vector<uint8_t> noRows(velox::bits::nbytes(kNumVectors));
  for (const auto indexType :
       {VectorIndexType::kIvfPq,
        VectorIndexType::kIvfFlat,
        VectorIndexType::kIvfSq8}) {
    const auto reader = readIndex(writeIndexFromVectors(
        makeConfig(
            indexType, VectorDistanceMetric::kL2, kDimensions, kNumPartitions),
        data));
    const auto search = [&](VectorIndex::SearchConfig::RowSelection selection) {
      return reader->search({
          .numQueries = 4,
          .queryVectors = queries,
          .numNeighbors = kNumNeighbors,
          .searchOptions =
              std::make_shared<VectorIndex::IvfSearchOptions>(kNumPartitions),
          .rowSelection = std::move(selection),
          .useGpu = true,
      });
    };
    SCOPED_TRACE(static_cast<int>(indexType));

    const auto none =
        search(VectorIndex::SearchConfig::RowSelection::fromBitmap(noRows));
    const auto emptyRange = search(
        VectorIndex::SearchConfig::RowSelection::fromRange(RowRange{100, 100}));
    for (size_t queryIndex = 0; queryIndex < 4; ++queryIndex) {
      EXPECT_TRUE(none.results(queryIndex).empty());
      EXPECT_TRUE(emptyRange.results(queryIndex).empty());
    }

    const auto one = search(
        VectorIndex::SearchConfig::RowSelection::fromBitmap(onlyRowFive));
    for (size_t queryIndex = 0; queryIndex < 4; ++queryIndex) {
      const auto results = one.results(queryIndex);
      ASSERT_EQ(results.size(), 1);
      EXPECT_EQ(results[0].rowId, 5);
    }
  }
}

// RaBitQ stays on the CPU where the pinned cuVS search fails: a partition too
// large for the kernel's shared memory, and a large Top-K that probes only
// some partitions.
TEST_F(VectorIndexTest, gpuRaBitQLargePartitionsAndTopK) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  {
    constexpr uint32_t kNumVectors{100'000};
    const auto data = generateRandomVectors(kNumVectors, kDimensions);
    const auto queries = generateRandomVectors(2, kDimensions, /*seed=*/99);
    const auto reader = readIndex(writeIndexFromVectors(
        makeConfig(
            VectorIndexType::kIvfRaBitQ,
            VectorDistanceMetric::kL2,
            kDimensions,
            /*numPartitions=*/1),
        data));
    for (const uint32_t numNeighbors : {10U, 64U, 65U, 300U}) {
      SCOPED_TRACE(numNeighbors);
      const auto results = reader->search({
          .numQueries = 2,
          .queryVectors = queries,
          .numNeighbors = numNeighbors,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(1),
          .useGpu = true,
      });
      for (size_t queryIndex = 0; queryIndex < 2; ++queryIndex) {
        EXPECT_EQ(results.results(queryIndex).size(), numNeighbors);
      }
    }
  }
  {
    constexpr uint32_t kNumVectors{1'000};
    constexpr uint32_t kNumPartitions{16};
    const auto data = generateRandomVectors(kNumVectors, kDimensions);
    const auto queries = generateRandomVectors(4, kDimensions, /*seed=*/99);
    const auto reader = readIndex(writeIndexFromVectors(
        makeConfig(
            VectorIndexType::kIvfRaBitQ,
            VectorDistanceMetric::kL2,
            kDimensions,
            kNumPartitions),
        data));
    const auto search = [&](uint32_t numProbes, bool useGpu) {
      return reader->search({
          .numQueries = 4,
          .queryVectors = queries,
          .numNeighbors = 300,
          .searchOptions =
              std::make_shared<VectorIndex::IvfSearchOptions>(numProbes),
          .useGpu = useGpu,
      });
    };
    const auto partial = search(/*numProbes=*/1, /*useGpu=*/true);
    EXPECT_FALSE(partial.stats().usedGpu);
    const auto cpu = search(/*numProbes=*/1, /*useGpu=*/false);
    for (size_t queryIndex = 0; queryIndex < 4; ++queryIndex) {
      EXPECT_EQ(
          partial.results(queryIndex).size(), cpu.results(queryIndex).size());
    }
    // Probing every partition supplies enough candidates.
    const auto all = search(kNumPartitions, /*useGpu=*/true);
    EXPECT_TRUE(all.stats().usedGpu);
    for (size_t queryIndex = 0; queryIndex < 4; ++queryIndex) {
      EXPECT_EQ(all.results(queryIndex).size(), 300);
    }
  }
}

// A wide CAGRA graph still searches for a single query.
TEST_F(VectorIndexTest, gpuWideCagraGraphSingleQuery) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{2'000};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  for (const auto indexType :
       {VectorIndexType::kCagra, VectorIndexType::kHnswSq8}) {
    // The graph degree is twice the number of connections.
    for (const uint32_t numConnections : {32U, 64U, 96U, 128U}) {
      SCOPED_TRACE(
          fmt::format(
              "indexType={}, numConnections={}",
              static_cast<int>(indexType),
              numConnections));
      auto config = makeConfig(indexType);
      config.hnswNumConnections = numConnections;
      const auto reader = readIndex(writeIndexFromVectors(config, data));
      const auto results = reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numNeighbors = kNumNeighbors,
          .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(64),
          .useGpu = true,
      });
      ASSERT_TRUE(results.stats().usedGpu);
      EXPECT_EQ(results.results(0).size(), kNumNeighbors);
    }
  }
}

// CAGRA searches up to 1,024 neighbors on the GPU, as the local vector index.
TEST_F(VectorIndexTest, gpuCagraNeighborLimit) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{2'000};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  for (const auto indexType :
       {VectorIndexType::kCagra, VectorIndexType::kHnswSq8}) {
    const auto reader =
        readIndex(writeIndexFromVectors(makeConfig(indexType), data));
    for (const uint32_t numNeighbors : {1'024U, 1'025U}) {
      SCOPED_TRACE(
          fmt::format(
              "indexType={}, numNeighbors={}",
              static_cast<int>(indexType),
              numNeighbors));
      const auto results = reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numNeighbors = numNeighbors,
          .searchOptions =
              std::make_shared<VectorIndex::HnswSearchOptions>(2'000),
          .useGpu = true,
      });
      EXPECT_EQ(results.stats().usedGpu, numNeighbors <= 1'024);
      EXPECT_EQ(results.results(0).size(), numNeighbors);
    }
  }
}

TEST_F(VectorIndexTest, gpuRaBitQSearchAgreesWithCpu) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumQueries{20};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);
  const auto reader = readIndex(
      writeIndexFromVectors(makeConfig(VectorIndexType::kIvfRaBitQ), data));
  const auto options = std::make_shared<VectorIndex::IvfSearchOptions>(8);
  const auto search = [&](bool useGpu) {
    return reader->search({
        .numQueries = kNumQueries,
        .queryVectors = queries,
        .numNeighbors = kNumNeighbors,
        .searchOptions = options,
        .useGpu = useGpu,
    });
  };
  const auto cpuResults = search(/*useGpu=*/false);
  const auto gpuResults = search(/*useGpu=*/true);
  EXPECT_FALSE(cpuResults.stats().usedGpu);
  ASSERT_TRUE(gpuResults.stats().usedGpu);
  for (size_t queryIndex = 0; queryIndex < kNumQueries; ++queryIndex) {
    ASSERT_EQ(gpuResults.results(queryIndex).size(), kNumNeighbors);
    ASSERT_EQ(cpuResults.results(queryIndex).size(), kNumNeighbors);
  }
  // The GPU index is a cuVS IVF-RaBitQ index of the decoded vectors.
  EXPECT_GE(meanRowIdOverlap(gpuResults, cpuResults), 0.2);
}

TEST_F(VectorIndexTest, gpuRaBitQStaysOnCpu) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  const auto ivfOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8);
  const std::array metrics{
      VectorDistanceMetric::kCosine,
      VectorDistanceMetric::kDotProduct,
  };
  for (const auto metric : metrics) {
    SCOPED_TRACE(static_cast<int>(metric));
    const auto reader = readIndex(writeIndexFromVectors(
        makeConfig(VectorIndexType::kIvfRaBitQ, metric), data));
    const auto cpuResults = reader->search({
        .numQueries = 1,
        .queryVectors = query,
        .numNeighbors = kNumNeighbors,
        .searchOptions = ivfOptions,
        .useGpu = false,
    });
    const auto gpuResults = reader->search({
        .numQueries = 1,
        .queryVectors = query,
        .numNeighbors = kNumNeighbors,
        .searchOptions = ivfOptions,
        .useGpu = true,
    });
    EXPECT_FALSE(gpuResults.stats().usedGpu);
    expectSearchResultsEqual(gpuResults, cpuResults);
  }

  const auto reader = readIndex(
      writeIndexFromVectors(makeConfig(VectorIndexType::kIvfRaBitQ), data));
  std::vector<uint8_t> everyFifthRow(velox::bits::nbytes(kNumVectors));
  for (uint32_t row = 0; row < kNumVectors; row += 5) {
    everyFifthRow[row / 8] |= static_cast<uint8_t>(1U << (row % 8));
  }
  const auto filtered = [&](bool useGpu) {
    return reader->search({
        .numQueries = 1,
        .queryVectors = query,
        .numNeighbors = kNumNeighbors,
        .searchOptions = ivfOptions,
        .rowSelection =
            VectorIndex::SearchConfig::RowSelection::fromBitmap(everyFifthRow),
        .useGpu = useGpu,
    });
  };
  const auto cpuFiltered = filtered(/*useGpu=*/false);
  const auto gpuFiltered = filtered(/*useGpu=*/true);
  EXPECT_FALSE(gpuFiltered.stats().usedGpu);
  expectSearchResultsEqual(gpuFiltered, cpuFiltered);
  ASSERT_EQ(gpuFiltered.results(0).size(), kNumNeighbors);
  for (const auto& result : gpuFiltered.results(0)) {
    EXPECT_EQ(result.rowId % 5, 0);
  }
}

TEST_F(VectorIndexTest, gpuNewIndexesAreThreadSafe) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumQueries{8};
  constexpr int kNumThreads{4};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);
  struct Case {
    VectorIndexType indexType;
    std::shared_ptr<const VectorIndex::SearchOptions> searchOptions;
  };
  const std::array cases{
      Case{
          VectorIndexType::kCagra,
          std::make_shared<VectorIndex::HnswSearchOptions>(32)},
      Case{
          VectorIndexType::kHnswSq8,
          std::make_shared<VectorIndex::HnswSearchOptions>(32)},
      Case{
          VectorIndexType::kIvfRaBitQ,
          std::make_shared<VectorIndex::IvfSearchOptions>(8)},
  };
  for (const auto& testCase : cases) {
    SCOPED_TRACE(static_cast<int>(testCase.indexType));
    const auto reader =
        readIndex(writeIndexFromVectors(makeConfig(testCase.indexType), data));
    const auto search = [&] {
      return reader->search({
          .numQueries = kNumQueries,
          .queryVectors = queries,
          .numNeighbors = 10,
          .searchOptions = testCase.searchOptions,
          .useGpu = true,
      });
    };
    const auto expected = search();
    ASSERT_TRUE(expected.stats().usedGpu);
    std::vector<std::future<VectorIndex::SearchResults>> futures;
    for (int thread = 0; thread < kNumThreads; ++thread) {
      futures.push_back(std::async(std::launch::async, search));
    }
    for (auto& future : futures) {
      const auto actual = future.get();
      ASSERT_TRUE(actual.stats().usedGpu);
      expectSearchResultsEqual(actual, expected);
    }
  }
}

TEST_F(VectorIndexTest, gpuSearchIsThreadSafe) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{2'000};
  constexpr uint32_t kNumQueries{16};
  constexpr int kNumThreads{8};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);
  const auto reader = readIndex(
      writeIndexFromVectors(makeConfig(VectorIndexType::kIvfFlat), data));
  const auto search = [&] {
    return reader->search({
        .numQueries = kNumQueries,
        .queryVectors = queries,
        .numNeighbors = 10,
        .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
        .useGpu = true,
    });
  };
  const auto expected = search();
  ASSERT_TRUE(expected.stats().usedGpu);

  std::vector<std::future<VectorIndex::SearchResults>> futures;
  for (int thread = 0; thread < kNumThreads; ++thread) {
    futures.push_back(std::async(std::launch::async, search));
  }
  for (auto& future : futures) {
    expectSearchResultsEqual(future.get(), expected);
  }
}

TEST_F(VectorIndexTest, gpuIvfFiltersWithFewerRowsThanRequested) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{12'000};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  std::vector<uint8_t> bitmap(velox::bits::nbytes(kNumVectors));
  bitmap[0] = 1U << 5;
  const auto empty = VectorIndex::SearchConfig::RowSelection::fromRange({0, 0});
  const auto oneRow =
      VectorIndex::SearchConfig::RowSelection::fromRange({5, 6});
  const auto bitmapSelection =
      VectorIndex::SearchConfig::RowSelection::fromBitmap(bitmap);
  for (auto type : {VectorIndexType::kIvfFlat, VectorIndexType::kIvfPq}) {
    SCOPED_TRACE(static_cast<int>(type));
    const auto reader =
        readIndex(writeIndexFromVectors(makeConfig(type), data));
    for (const auto& selection : {empty, oneRow, bitmapSelection}) {
      const auto result = reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numNeighbors = 5,
          .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
          .rowSelection = selection,
          .useGpu = true,
      });
      ASSERT_TRUE(result.stats().usedGpu);
      if (selection.range() && selection.range()->endRow == 0) {
        EXPECT_TRUE(result.results(0).empty());
      } else {
        ASSERT_EQ(result.results(0).size(), 1);
        EXPECT_EQ(result.results(0)[0].rowId, 5);
      }
    }
  }
}

TEST_F(VectorIndexTest, gpuIvfReturnsScoreOrderedResults) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{12'000};
  constexpr uint32_t kNumQueries{19};
  constexpr uint32_t kNumNeighbors{1'025};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);
  for (auto type :
       {VectorIndexType::kIvfFlat,
        VectorIndexType::kIvfPq,
        VectorIndexType::kIvfSq8,
        VectorIndexType::kIvfRaBitQ}) {
    SCOPED_TRACE(static_cast<int>(type));
    const auto reader =
        readIndex(writeIndexFromVectors(makeConfig(type), data));
    const auto result = reader->search({
        .numQueries = kNumQueries,
        .queryVectors = queries,
        .numNeighbors = kNumNeighbors,
        .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(8),
        .useGpu = true,
    });
    ASSERT_TRUE(result.stats().usedGpu);
    for (size_t i = 0; i < kNumQueries; ++i) {
      const auto row = result.results(i);
      ASSERT_EQ(row.size(), kNumNeighbors);
      EXPECT_TRUE(
          std::ranges::is_sorted(
              row, std::less<>{}, &VectorIndex::SearchResult::score));
    }
  }
}

TEST_F(VectorIndexTest, gpuRaBitQFallsBackForLargePartialSearch) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  constexpr uint32_t kNumVectors{1'024};
  constexpr uint32_t kQueriedPartitionSize{32};
  auto data = generateRandomVectors(kNumVectors, kDimensions);
  for (size_t i = kQueriedPartitionSize * kDimensions; i < data.size(); ++i) {
    data[i] += 100;
  }
  const auto reader = readIndex(writeIndexFromVectors(
      makeConfig(
          VectorIndexType::kIvfRaBitQ,
          VectorDistanceMetric::kL2,
          kDimensions,
          /*numPartitions=*/2),
      data));
  VectorIndex::SearchConfig config{
      .numQueries = 1,
      .queryVectors = std::vector<float>(kDimensions, 0),
      .numNeighbors = 64,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(1),
      .useGpu = true,
  };
  const auto small = reader->search(config);
  EXPECT_TRUE(small.stats().usedGpu);
  EXPECT_EQ(small.results(0).size(), kQueriedPartitionSize);

  config.numNeighbors = 300;
  const auto large = reader->search(config);
  EXPECT_FALSE(large.stats().usedGpu);
  EXPECT_EQ(large.results(0).size(), kQueriedPartitionSize);

  config.searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(2);
  const auto allPartitions = reader->search(config);
  EXPECT_TRUE(allPartitions.stats().usedGpu);
  EXPECT_EQ(allPartitions.results(0).size(), 300);
}

TEST_F(VectorIndexTest, gpuCagraFallsBackAboveSupportedNeighborCount) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  const auto data = generateRandomVectors(4096, kDimensions);
  for (auto type : {VectorIndexType::kCagra, VectorIndexType::kHnswSq8}) {
    SCOPED_TRACE(static_cast<int>(type));
    const auto reader =
        readIndex(writeIndexFromVectors(makeConfig(type), data));
    VectorIndex::SearchConfig config{
        .numQueries = 1,
        .queryVectors = generateRandomVectors(1, kDimensions, /*seed=*/99),
        .numNeighbors = 1024,
        .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(1024),
        .useGpu = true,
    };
    const auto inRange = reader->search(config);
    EXPECT_TRUE(inRange.stats().usedGpu);
    EXPECT_FALSE(inRange.results(0).empty());
    config.numNeighbors = 1025;
    const auto fallback = reader->search(config);
    EXPECT_FALSE(fallback.stats().usedGpu);
    EXPECT_FALSE(fallback.results(0).empty());
  }
}

TEST_F(VectorIndexTest, gpuSingleQuerySearchesWideCagraGraphs) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  const auto data = generateRandomVectors(4096, kDimensions);
  for (auto kind : {VectorIndexType::kCagra, VectorIndexType::kHnswSq8}) {
    SCOPED_TRACE(static_cast<int>(kind));
    auto indexConfig = makeConfig(kind);
    indexConfig.hnswNumConnections = 128;
    const auto index = readIndex(writeIndexFromVectors(indexConfig, data));
    VectorIndex::SearchConfig config{
        .numQueries = 1,
        .queryVectors = generateRandomVectors(1, kDimensions),
        .numNeighbors = 10,
        .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(128),
        .useGpu = true,
    };
    const auto result = index->search(config);
    EXPECT_TRUE(result.stats().usedGpu);
    EXPECT_EQ(result.totalNumResults(), 10);

    config.searchOptions =
        std::make_shared<VectorIndex::HnswSearchOptions>(4096);
    const auto fallback = index->search(config);
    EXPECT_FALSE(fallback.stats().usedGpu);
    EXPECT_EQ(fallback.totalNumResults(), 10);
  }
}

TEST_F(VectorIndexTest, gpuRaBitQFallsBackForOversizedSharedMemory) {
  if (!VectorIndex::gpuSearchAvailable()) {
    GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
  }
  const auto data = generateRandomVectors(100'000, kDimensions);
  const auto index = readIndex(writeIndexFromVectors(
      makeConfig(
          VectorIndexType::kIvfRaBitQ,
          VectorDistanceMetric::kL2,
          kDimensions,
          /*numPartitions=*/1),
      data));
  VectorIndex::SearchConfig config{
      .numQueries = 1,
      .queryVectors = generateRandomVectors(1, kDimensions),
      .numNeighbors = 10,
      .searchOptions = std::make_shared<VectorIndex::IvfSearchOptions>(1),
      .useGpu = true,
  };
  const auto fallback = index->search(config);
  EXPECT_FALSE(fallback.stats().usedGpu);
  ASSERT_EQ(fallback.totalNumResults(), 10);
  config.useGpu = false;
  const auto cpu = index->search(config);
  expectSearchResultsEqual(fallback, cpu);
  config.useGpu = true;
  config.numNeighbors = 65;
  const auto gpu = index->search(config);
  EXPECT_TRUE(gpu.stats().usedGpu);
  EXPECT_EQ(gpu.totalNumResults(), 65);
}

} // namespace
} // namespace facebook::nimble::index::test
