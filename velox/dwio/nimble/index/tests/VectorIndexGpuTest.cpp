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
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <set>
#include <unordered_set>
#include <vector>

#include "velox/common/base/BitUtil.h"
#include "velox/dwio/nimble/index/VectorIndex.h"
#include "velox/dwio/nimble/index/VectorIndexGpu.h"
#include "velox/dwio/nimble/index/tests/VectorIndexTestBase.h"

namespace facebook::nimble::index::test {
namespace {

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

// Tests that need a GPU. The fixture skips them once, in SetUp().
class VectorIndexGpuTest : public VectorIndexTest {
 protected:
  void SetUp() override {
    VectorIndexTest::SetUp();
    if (!VectorIndex::gpuSearchAvailable()) {
      GTEST_SKIP() << "Requires FAISS GPU support and a CUDA device";
    }
  }

  // Checks that a GPU search of a graph index written with 'config' finds
  // the exact nearest rows among those 'rowSelection' selects about as well as
  // the CPU search does. The GPU searches a CAGRA graph, which need not be the
  // CPU's graph, so their results can differ.
  void expectGraphRecall(
      const VectorIndexConfig& config,
      const std::vector<float>& data,
      const std::vector<float>& queries,
      uint32_t numNeighbors,
      const VectorIndex::SearchConfig::RowSelection& rowSelection) {
    const auto written = writeIndexFromVectors(config, data);
    const auto options = std::make_shared<VectorIndex::HnswSearchOptions>(128);
    const auto recall = [&](bool useGpu) {
      return computeRecall(
          written,
          data,
          queries,
          config.dimensions,
          numNeighbors,
          options,
          config.metric,
          useGpu,
          rowSelection);
    };
    const auto cpu = recall(/*useGpu=*/false);
    const auto gpu = recall(/*useGpu=*/true);
    SCOPED_TRACE(
        fmt::format("CPU {}, GPU {}", cpu.debugString(), gpu.debugString()));
    ASSERT_TRUE(gpu.usedGpu);
    EXPECT_GE(gpu.recallAt10, kMinGraphRecall);
    EXPECT_GE(gpu.recallAt10, cpu.recallAt10 - kGraphRecallMargin);
  }

  // The fewest exact neighbors a GPU graph search finds.
  static constexpr float kMinGraphRecall{0.95};
  // How many fewer exact neighbors a GPU graph search may find than the CPU.
  static constexpr float kGraphRecallMargin{0.03};
};

TEST_F(VectorIndexGpuTest, gpuSearchMatchesCpu) {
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

TEST_F(VectorIndexGpuTest, gpuIvfPqReturnsShortResults) {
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

TEST_F(VectorIndexGpuTest, gpuSearchAppliesRowSelection) {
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

TEST_F(VectorIndexGpuTest, gpuSearchFallsBackToCpu) {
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

  EXPECT_FALSE(GpuVectorIndex::supports(VectorIndexType::kIvfRaBitQ));
  EXPECT_FALSE(GpuVectorIndex::supports(VectorIndexType::kIvfRaBitQFastScan));
  EXPECT_FALSE(usedGpu(VectorIndexType::kIvfFlat, ivfOptions, false));
  EXPECT_TRUE(usedGpu(
      VectorIndexType::kHnswSq8,
      std::make_shared<VectorIndex::HnswSearchOptions>(32),
      true));
  EXPECT_FALSE(usedGpu(VectorIndexType::kIvfRaBitQ, ivfOptions, true));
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

TEST_F(VectorIndexGpuTest, gpuCagraSearchAgreesWithCpu) {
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
    expectGraphRecall(
        makeConfig(VectorIndexType::kCagra, metric),
        data,
        queries,
        kNumNeighbors,
        VectorIndex::SearchConfig::RowSelection::all());
  }
}

TEST_F(VectorIndexGpuTest, gpuCagraAppliesRowSelection) {
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  std::vector<uint8_t> everyFifthRow(velox::bits::nbytes(kNumVectors));
  for (uint32_t row = 0; row < kNumVectors; row += 5) {
    everyFifthRow[row / 8] |= static_cast<uint8_t>(1U << (row % 8));
  }
  const RowRange rowRange{100, 200};
  const auto config = makeConfig(VectorIndexType::kCagra);
  const auto reader = readIndex(writeIndexFromVectors(config, data));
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
    expectGraphRecall(
        config, data, query, kNumNeighbors, selections[selectionIndex]);
  }
}

TEST_F(VectorIndexGpuTest, gpuHnswSearchAgreesWithCpu) {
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
    // The GPU index is a CAGRA graph of the reconstructed SQ8 vectors.
    expectGraphRecall(
        makeConfig(VectorIndexType::kHnswSq8, metric),
        data,
        queries,
        kNumNeighbors,
        VectorIndex::SearchConfig::RowSelection::all());
  }
}

TEST_F(VectorIndexGpuTest, gpuHnswAppliesRowSelection) {
  constexpr uint32_t kNumVectors{500};
  constexpr uint32_t kNumNeighbors{10};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
  std::vector<uint8_t> everyFifthRow(velox::bits::nbytes(kNumVectors));
  for (uint32_t row = 0; row < kNumVectors; row += 5) {
    everyFifthRow[row / 8] |= static_cast<uint8_t>(1U << (row % 8));
  }
  const RowRange rowRange{100, 200};
  const auto config = makeConfig(VectorIndexType::kHnswSq8);
  const auto reader = readIndex(writeIndexFromVectors(config, data));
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
    expectGraphRecall(
        config, data, query, kNumNeighbors, selections[selectionIndex]);
  }
}

// The probed partition holds fewer vectors than requested, so the search
// returns fewer results. cuVS leaves the unfilled slots in an unspecified
// state, which must neither fail the row ID validation nor reach the results.
TEST_F(VectorIndexGpuTest, gpuSearchShortResults) {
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

TEST_F(VectorIndexGpuTest, gpuIvfPqCandidateBufferLimit) {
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
TEST_F(VectorIndexGpuTest, gpuSearchShortResultsWithRowSelection) {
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

// A wide CAGRA graph still searches for a single query, unless the search
// depth could overflow cuVS's visited-node table.
TEST_F(VectorIndexGpuTest, gpuWideCagraGraphSingleQuery) {
  constexpr uint32_t kNumVectors{4'096};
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

      const auto deep = reader->search({
          .numQueries = 1,
          .queryVectors = query,
          .numNeighbors = kNumNeighbors,
          .searchOptions =
              std::make_shared<VectorIndex::HnswSearchOptions>(kNumVectors),
          .useGpu = true,
      });
      EXPECT_EQ(deep.stats().usedGpu, numConnections < 128);
      EXPECT_EQ(deep.results(0).size(), kNumNeighbors);
    }
  }
}

// CAGRA searches up to 1,024 neighbors on the GPU, as the local vector index.
TEST_F(VectorIndexGpuTest, gpuCagraNeighborLimit) {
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

TEST_F(VectorIndexGpuTest, gpuNewIndexesAreThreadSafe) {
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

TEST_F(VectorIndexGpuTest, gpuSearchIsThreadSafe) {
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

TEST_F(VectorIndexGpuTest, gpuIvfFiltersWithFewerRowsThanRequested) {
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

TEST_F(VectorIndexGpuTest, gpuIvfReturnsScoreOrderedResults) {
  constexpr uint32_t kNumVectors{12'000};
  constexpr uint32_t kNumQueries{19};
  constexpr uint32_t kNumNeighbors{1'025};
  const auto data = generateRandomVectors(kNumVectors, kDimensions);
  const auto queries =
      generateRandomVectors(kNumQueries, kDimensions, /*seed=*/99);
  for (auto type :
       {VectorIndexType::kIvfFlat,
        VectorIndexType::kIvfPq,
        VectorIndexType::kIvfSq8}) {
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

// Too few vectors for a GPU CAGRA build, so the writer builds the graph by HNSW
// insertion on the CPU. Its level 0 has empty neighbor slots, which the GPU
// would read as edges to vector 0xFFFFFFFF, so it searches on the CPU.
TEST_F(VectorIndexGpuTest, gpuCpuBuiltCagraSearchesOnCpu) {
  for (const uint32_t numVectors : {1U, 2U, 3U, 4U}) {
    SCOPED_TRACE(numVectors);
    const auto data = generateRandomVectors(numVectors, kDimensions);
    const auto query = generateRandomVectors(1, kDimensions, /*seed=*/99);
    const auto reader = readIndex(
        writeIndexFromVectors(makeConfig(VectorIndexType::kCagra), data));
    VectorIndex::SearchConfig config{
        .numQueries = 1,
        .queryVectors = query,
        .numNeighbors = 10,
        .searchOptions = std::make_shared<VectorIndex::HnswSearchOptions>(64),
        .useGpu = true,
    };
    const auto gpu = reader->search(config);
    EXPECT_FALSE(gpu.stats().usedGpu);
    EXPECT_EQ(gpu.results(0).size(), numVectors);
    config.useGpu = false;
    expectSearchResultsEqual(gpu, reader->search(config));
  }
}

} // namespace
} // namespace facebook::nimble::index::test
