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

#pragma once

#include <faiss/IndexFlat.h>
#include <faiss/impl/IDSelector.h>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "velox/common/file/File.h"
#include "velox/common/io/Options.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/index/VectorIndex.h"
#include "velox/dwio/nimble/index/VectorIndexWriter.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/VectorIndexGenerated.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::nimble::index::test {

// Recall metrics for comparing ANN results against brute-force ground truth.
struct RecallMetrics {
  float recallAt1{0};
  float recallAt5{0};
  float recallAt10{0};
  // Whether every search ran on the GPU.
  bool usedGpu{false};

  std::string debugString() const {
    return fmt::format(
        "recall@1={:.1f}%, recall@5={:.1f}%, recall@10={:.1f}%",
        recallAt1 * 100,
        recallAt5 * 100,
        recallAt10 * 100);
  }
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
    return computeRecall(
        written,
        dataVectors,
        queryVectors,
        dimensions,
        numNeighbors,
        std::make_shared<VectorIndex::IvfSearchOptions>(numProbes),
        metric,
        /*useGpu=*/false,
        VectorIndex::SearchConfig::RowSelection::all());
  }

  // Computes recall of searches with 'searchOptions' on the GPU or the CPU,
  // against the exact neighbors among the rows 'rowSelection' selects.
  RecallMetrics computeRecall(
      const WrittenIndexes& written,
      const std::vector<float>& dataVectors,
      const std::vector<float>& queryVectors,
      uint32_t dimensions,
      uint32_t numNeighbors,
      std::shared_ptr<const VectorIndex::SearchOptions> searchOptions,
      VectorDistanceMetric metric,
      bool useGpu,
      const VectorIndex::SearchConfig::RowSelection& rowSelection) {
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

    std::unique_ptr<faiss::IDSelector> selector;
    if (const auto bitmap = rowSelection.bitmap()) {
      selector =
          std::make_unique<faiss::IDSelectorBitmap>(numData, bitmap->data());
    } else if (const auto range = rowSelection.range()) {
      selector = std::make_unique<faiss::IDSelectorRange>(
          range->startRow, range->endRow);
    }
    faiss::SearchParameters groundTruthParameters;
    groundTruthParameters.sel = selector.get();
    groundTruth.search(
        static_cast<faiss::idx_t>(numQueries),
        queryData,
        static_cast<faiss::idx_t>(numNeighbors),
        expectedDistances.data(),
        expectedLabels.data(),
        &groundTruthParameters);

    // Search via VectorIndex.
    auto reader = readIndex(written);

    uint32_t recallAt1Matches{0};
    uint32_t recallAt5Matches{0};
    uint32_t recallAt10Matches{0};
    bool usedGpu{true};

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
          .searchOptions = searchOptions,
          .rowSelection = rowSelection,
          .useGpu = useGpu,
      };
      const auto searchResult = reader->search(searchConfig);
      usedGpu = usedGpu && searchResult.stats().usedGpu;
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
    metrics.usedGpu = usedGpu;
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

} // namespace facebook::nimble::index::test
