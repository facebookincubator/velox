/*
 * Copyright (c) Meta Platforms, Inc. and its affiliates.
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

#include "velox/common/vectorindex/GpuLocalVectorIndex.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIDMap.h>
#include <faiss/IndexIVF.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/gpu/GpuIndexIVFFlat.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/impl/zerocopy_io.h>
#include <faiss/index_io.h>
#include <faiss/invlists/InvertedLists.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/vectorindex/FaissLocalVectorIndex.h"
#include "velox/common/vectorindex/GpuFaissDevice.h"
#include "velox/common/vectorindex/GpuFaissIndex.h"

namespace facebook::velox::common::vectorindex {
namespace {

constexpr int32_t kDimension{32};
constexpr int64_t kNumEmbeddings{4'000};
constexpr int64_t kNumQueries{64};
constexpr int64_t kK{10};

class GpuLocalVectorIndexTest : public testing::Test {
 protected:
  void SetUp() override {
    if (GpuFaissDevice::numDevices() == 0) {
      GTEST_SKIP() << "No CUDA device";
    }
    gpu_ = accelerator({});
    std::mt19937 random(7);
    embeddings_ = randomUnitEmbeddings(kNumEmbeddings, random);
    queries_ = randomUnitEmbeddings(kNumQueries, random);
    ids_.resize(kNumEmbeddings);
    for (int64_t i = 0; i < kNumEmbeddings; ++i) {
      ids_[i] = 1'000 + 3 * i;
    }
  }

  static std::vector<float> randomUnitEmbeddings(
      int64_t count,
      std::mt19937& random) {
    std::normal_distribution<float> normal;
    std::vector<float> values(count * kDimension);
    for (int64_t i = 0; i < count; ++i) {
      float norm = 0;
      for (int32_t j = 0; j < kDimension; ++j) {
        values[i * kDimension + j] = normal(random);
        norm += values[i * kDimension + j] * values[i * kDimension + j];
      }
      norm = std::sqrt(norm);
      for (int32_t j = 0; j < kDimension; ++j) {
        values[i * kDimension + j] /= norm;
      }
    }
    return values;
  }

  // Builds on the CPU unless 'accelerator' takes the build.
  std::string build(
      VectorIndexKind type,
      const LocalVectorIndexAccelerator* accelerator = nullptr) const {
    std::string bytes;
    FaissLocalVectorIndex::build(
        type,
        VectorIndexMetric::kCosine,
        LocalVectorIndexOptions{},
        Embeddings(embeddings_, kDimension),
        ids_,
        [&](std::string_view chunk) { bytes.append(chunk); },
        accelerator);
    return bytes;
  }

  static std::shared_ptr<LocalVectorIndexAccelerator> accelerator(
      const GpuLocalVectorIndexOptions& options) {
    return makeGpuLocalVectorIndexAccelerator(options);
  }

  struct Results {
    std::vector<int64_t> ids;
    std::vector<float> scores;
  };

  Results search(const FaissLocalVectorIndex& index, int64_t k = kK) const {
    Results results{
        std::vector<int64_t>(kNumQueries * k),
        std::vector<float>(kNumQueries * k)};
    index.search(
        Embeddings(queries_, kDimension), k, results.ids, results.scores);
    return results;
  }

  // The exact 'kK' nearest ids of each query.
  std::vector<int64_t> exactIds() const {
    std::vector<int64_t> exact;
    std::vector<std::pair<float, int64_t>> scored(kNumEmbeddings);
    for (int64_t q = 0; q < kNumQueries; ++q) {
      for (int64_t e = 0; e < kNumEmbeddings; ++e) {
        float dot = 0;
        for (int32_t j = 0; j < kDimension; ++j) {
          dot += queries_[q * kDimension + j] * embeddings_[e * kDimension + j];
        }
        scored[e] = {-dot, ids_[e]};
      }
      std::partial_sort(scored.begin(), scored.begin() + kK, scored.end());
      for (int64_t i = 0; i < kK; ++i) {
        exact.push_back(scored[i].second);
      }
    }
    return exact;
  }

  // The fraction of 'expected' ids that 'actual' finds for the same query.
  static double recall(
      const std::vector<int64_t>& expected,
      const std::vector<int64_t>& actual) {
    int64_t found = 0;
    for (int64_t q = 0; q < kNumQueries; ++q) {
      const std::unordered_set<int64_t> wanted(
          expected.begin() + q * kK, expected.begin() + (q + 1) * kK);
      for (int64_t i = 0; i < kK; ++i) {
        found += wanted.count(actual[q * kK + i]);
      }
    }
    return static_cast<double>(found) / (kNumQueries * kK);
  }

  std::vector<float> embeddings_;
  std::vector<float> queries_;
  std::vector<int64_t> ids_;
  // Searches on the GPU and builds on the CPU.
  std::shared_ptr<LocalVectorIndexAccelerator> gpu_;
};

using GpuLocalVectorIndexDeathTest = GpuLocalVectorIndexTest;

TEST_F(GpuLocalVectorIndexDeathTest, acceleratedIndexAtExit) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  const auto bytes = build(VectorIndexKind::kFlat);
  EXPECT_EXIT(
      {
        // Static, so exit destroys it while the CUDA runtime shuts down.
        static const auto gpu = accelerator({});
        static const FaissLocalVectorIndex index(
            bytes, VectorIndexMetric::kCosine, {}, gpu.get());
        std::exit(index.accelerated() ? EXIT_SUCCESS : EXIT_FAILURE);
      },
      testing::ExitedWithCode(EXIT_SUCCESS),
      "");
}

TEST_F(GpuLocalVectorIndexTest, searchMatchesCpu) {
  const auto exact = exactIds();
  for (const auto type :
       {VectorIndexKind::kFlat,
        VectorIndexKind::kIvfFlat,
        VectorIndexKind::kIvfSq}) {
    SCOPED_TRACE(VectorIndexKindName::toName(type));
    const auto bytes = build(type);
    // Every list, so that the IVF searches are exhaustive on both devices.
    const auto options =
        type == VectorIndexKind::kIvfFlat || type == VectorIndexKind::kIvfSq
        ? LocalVectorIndexOptions{.nprobe = 16'384}
        : LocalVectorIndexOptions{};
    const FaissLocalVectorIndex cpu(bytes, VectorIndexMetric::kCosine, options);
    const FaissLocalVectorIndex gpu(
        bytes, VectorIndexMetric::kCosine, options, gpu_.get());
    EXPECT_FALSE(cpu.accelerated());
    EXPECT_TRUE(gpu.accelerated());

    const auto cpuResults = search(cpu);
    const auto gpuResults = search(gpu);
    switch (type) {
      case VectorIndexKind::kFlat:
      case VectorIndexKind::kIvfFlat:
        EXPECT_EQ(exact, gpuResults.ids);
        for (size_t i = 0; i < cpuResults.scores.size(); ++i) {
          EXPECT_NEAR(cpuResults.scores[i], gpuResults.scores[i], 1e-4);
        }
        break;
      case VectorIndexKind::kIvfSq:
        EXPECT_GE(recall(cpuResults.ids, gpuResults.ids), 0.95);
        break;
      case VectorIndexKind::kHnswSq:
      case VectorIndexKind::kCagra:
        break;
    }
  }
}

TEST_F(GpuLocalVectorIndexTest, hnswSqSearchesOnCpu) {
  const auto bytes = build(VectorIndexKind::kHnswSq);
  const FaissLocalVectorIndex cpu(bytes, VectorIndexMetric::kCosine, {});
  const FaissLocalVectorIndex withGpu(
      bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
  EXPECT_FALSE(withGpu.accelerated());
  EXPECT_EQ(search(cpu).ids, search(withGpu).ids);
}

TEST_F(GpuLocalVectorIndexTest, padding) {
  const std::vector<float> embeddings{1, 0, 0, 1, -1, 0};
  const std::vector<int64_t> ids{10, 20, 30};
  for (const auto type :
       {VectorIndexKind::kFlat,
        VectorIndexKind::kIvfFlat,
        VectorIndexKind::kIvfSq,
        VectorIndexKind::kHnswSq}) {
    SCOPED_TRACE(VectorIndexKindName::toName(type));
    std::string bytes;
    FaissLocalVectorIndex::build(
        type,
        VectorIndexMetric::kCosine,
        LocalVectorIndexOptions{},
        Embeddings(embeddings, 2),
        ids,
        [&](std::string_view chunk) { bytes.append(chunk); });
    const FaissLocalVectorIndex index(
        bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
    EXPECT_EQ(type != VectorIndexKind::kHnswSq, index.accelerated());

    const std::vector<float> query{0.8, 0.6};
    std::vector<int64_t> resultIds(4);
    std::vector<float> scores(4);
    index.search(Embeddings(query, 2), /*k=*/4, resultIds, scores);
    EXPECT_THAT(resultIds, testing::ElementsAre(10, 20, 30, -1));
    EXPECT_NEAR(0.8, scores[0], 0.01);
    EXPECT_NEAR(0.6, scores[1], 0.01);
    EXPECT_NEAR(-0.8, scores[2], 0.05);
  }
}

TEST_F(GpuLocalVectorIndexTest, preservesMaximumEmbeddingId) {
  constexpr auto kMaxId = std::numeric_limits<int64_t>::max();
  const std::vector<float> embeddings{1, 0, 0, 1};
  const std::vector<int64_t> ids{kMaxId, 7};
  const std::vector<float> query{0.8, 0.6};
  for (const auto type :
       {VectorIndexKind::kFlat,
        VectorIndexKind::kIvfFlat,
        VectorIndexKind::kIvfSq}) {
    SCOPED_TRACE(VectorIndexKindName::toName(type));
    std::string bytes;
    FaissLocalVectorIndex::build(
        type,
        VectorIndexMetric::kCosine,
        {},
        Embeddings(embeddings, 2),
        ids,
        [&](std::string_view chunk) { bytes.append(chunk); });
    const FaissLocalVectorIndex index(
        bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
    EXPECT_EQ(index.accelerated(), type == VectorIndexKind::kFlat);

    std::vector<int64_t> resultIds(3);
    std::vector<float> scores(3);
    index.search(Embeddings(query, 2), /*k=*/3, resultIds, scores);
    EXPECT_THAT(
        resultIds,
        testing::ElementsAre(kMaxId, 7, LocalVectorIndex::kPaddingId));
  }
}

TEST_F(GpuLocalVectorIndexTest, cagraStoredFormat) {
  const auto bytes =
      build(VectorIndexKind::kCagra, accelerator({.build = true}).get());

  // The bytes are an IndexHNSWCagra, so the CPU searches them with no GPU.
  const FaissLocalVectorIndex cpu(bytes, VectorIndexMetric::kCosine, {});
  EXPECT_EQ(VectorIndexKind::kCagra, cpu.kind());
  EXPECT_EQ(kNumEmbeddings, cpu.size());
  EXPECT_FALSE(cpu.accelerated());
  const auto exact = exactIds();
  EXPECT_GE(recall(exact, search(cpu).ids), 0.9);

  // The same bytes are cloned to the GPU once, and hnsw.efSearch is the
  // CAGRA intermediate result count.
  const FaissLocalVectorIndex gpu(
      bytes,
      VectorIndexMetric::kCosine,
      LocalVectorIndexOptions{.efSearch = 128},
      gpu_.get());
  EXPECT_TRUE(gpu.accelerated());
  EXPECT_GE(recall(exact, search(gpu).ids), 0.9);
}

// Returns true if every level-0 slot of the stored CAGRA graph has an edge.
bool storesFullCagraGraph(std::string_view bytes) {
  faiss::ZeroCopyIOReader reader(
      reinterpret_cast<uint8_t*>(const_cast<char*>(bytes.data())),
      bytes.size());
  std::unique_ptr<faiss::Index> index(faiss::read_index(&reader));
  return isFullCagraGraph(
      dynamic_cast<const faiss::IndexHNSWCagra&>(
          *dynamic_cast<const faiss::IndexIDMap&>(*index).index));
}

TEST_F(GpuLocalVectorIndexTest, cpuBuiltCagra) {
  const auto bytes = build(VectorIndexKind::kCagra);
  const FaissLocalVectorIndex cpu(bytes, VectorIndexMetric::kCosine, {});
  EXPECT_EQ(VectorIndexKind::kCagra, cpu.kind());
  EXPECT_EQ(kNumEmbeddings, cpu.size());
  const auto exact = exactIds();
  EXPECT_GE(recall(exact, search(cpu).ids), 0.9);

  // The GPU searches level 0 of the HNSW graph only if no slot is empty.
  const FaissLocalVectorIndex gpu(
      bytes,
      VectorIndexMetric::kCosine,
      LocalVectorIndexOptions{.efSearch = 128},
      gpu_.get());
  EXPECT_EQ(storesFullCagraGraph(bytes), gpu.accelerated());
  EXPECT_GE(recall(exact, search(gpu).ids), 0.9);
}

TEST_F(GpuLocalVectorIndexTest, tinyCagraBuildsAndSearchesOnCpu) {
  const auto gpuBuild = accelerator({.build = true});
  const std::vector<float> allEmbeddings{1, 0, 0, 1, -1, 0, 0, -1};
  const std::vector<int64_t> allIds{10, 20, 30, 40};
  const std::vector<float> query{0.8, 0.6};
  // Too few embeddings for a CAGRA graph of degree 4.
  for (int64_t size = 1; size <= 4; ++size) {
    SCOPED_TRACE(size);
    const std::vector<float> embeddings(
        allEmbeddings.begin(), allEmbeddings.begin() + size * 2);
    const std::vector<int64_t> ids(allIds.begin(), allIds.begin() + size);
    std::string bytes;
    FaissLocalVectorIndex::build(
        VectorIndexKind::kCagra,
        VectorIndexMetric::kCosine,
        {},
        Embeddings(embeddings, 2),
        ids,
        [&](std::string_view chunk) { bytes.append(chunk); },
        gpuBuild.get());
    const FaissLocalVectorIndex cpu(bytes, VectorIndexMetric::kCosine, {});
    const FaissLocalVectorIndex withGpu(
        bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
    EXPECT_EQ(size, cpu.size());
    EXPECT_FALSE(withGpu.accelerated());

    std::vector<int64_t> cpuIds(size + 1);
    std::vector<float> cpuScores(size + 1);
    cpu.search(Embeddings(query, 2), size + 1, cpuIds, cpuScores);
    std::vector<int64_t> gpuIds(size + 1);
    std::vector<float> gpuScores(size + 1);
    withGpu.search(Embeddings(query, 2), size + 1, gpuIds, gpuScores);
    EXPECT_EQ(cpuIds, gpuIds);
    EXPECT_THAT(cpuIds, testing::UnorderedElementsAreArray([&] {
                  auto expected = ids;
                  expected.push_back(LocalVectorIndex::kPaddingId);
                  return expected;
                }()));
  }
}

TEST_F(GpuLocalVectorIndexTest, minSearchSize) {
  const auto bytes = build(VectorIndexKind::kFlat);
  EXPECT_FALSE(FaissLocalVectorIndex(
                   bytes,
                   VectorIndexMetric::kCosine,
                   {},
                   accelerator({.minSearchSize = kNumEmbeddings + 1}).get())
                   .accelerated());
  EXPECT_TRUE(FaissLocalVectorIndex(
                  bytes,
                  VectorIndexMetric::kCosine,
                  {},
                  accelerator({.minSearchSize = kNumEmbeddings}).get())
                  .accelerated());
}

TEST_F(GpuLocalVectorIndexTest, kAboveIndexSize) {
  const auto bytes = build(VectorIndexKind::kFlat);
  const FaissLocalVectorIndex index(
      bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
  ASSERT_TRUE(index.accelerated());
  const auto results = search(index, /*k=*/kNumEmbeddings + 1);
  EXPECT_EQ(-1, results.ids.back());
  EXPECT_NE(-1, results.ids[kNumEmbeddings - 1]);
}

TEST_F(GpuLocalVectorIndexTest, gpuBuild) {
  const auto exact = exactIds();
  const auto gpuBuild = accelerator({.build = true});
  for (const auto type : {VectorIndexKind::kIvfFlat, VectorIndexKind::kIvfSq}) {
    SCOPED_TRACE(VectorIndexKindName::toName(type));
    const auto gpuBytes = build(type, gpuBuild.get());
    const auto cpuBytes = build(type);

    // The CPU reads the GPU build's bytes as its own.
    const FaissLocalVectorIndex gpuBuilt(
        gpuBytes,
        VectorIndexMetric::kCosine,
        LocalVectorIndexOptions{.nprobe = 16'384});
    const FaissLocalVectorIndex cpuBuilt(
        cpuBytes,
        VectorIndexMetric::kCosine,
        LocalVectorIndexOptions{.nprobe = 16'384});
    EXPECT_FALSE(gpuBuilt.accelerated());
    EXPECT_EQ(type, gpuBuilt.kind());
    EXPECT_EQ(kNumEmbeddings, gpuBuilt.size());
    EXPECT_EQ(kDimension, gpuBuilt.dimension());
    EXPECT_EQ(cpuBytes.size(), gpuBytes.size());

    const auto gpuResults = search(gpuBuilt);
    if (type == VectorIndexKind::kIvfFlat) {
      EXPECT_EQ(exact, gpuResults.ids);
    } else {
      EXPECT_GE(recall(search(cpuBuilt).ids, gpuResults.ids), 0.95);
    }

    // At the default nprobe, the GPU-trained lists find about what the
    // CPU-trained lists do.
    const FaissLocalVectorIndex gpuDefault(
        gpuBytes, VectorIndexMetric::kCosine, {});
    const FaissLocalVectorIndex cpuDefault(
        cpuBytes, VectorIndexMetric::kCosine, {});
    EXPECT_NEAR(
        recall(exact, search(cpuDefault).ids),
        recall(exact, search(gpuDefault).ids),
        0.1);
  }
}

// Reads a stored index and checks that spherical k-means left unit centroids.
// FAISS does not serialize ClusteringParameters, so cp.spherical reads back
// as its default; the centroid norms are what the bytes record.
void expectSphericalCentroids(std::string_view bytes) {
  faiss::ZeroCopyIOReader reader(
      reinterpret_cast<uint8_t*>(const_cast<char*>(bytes.data())),
      bytes.size());
  std::unique_ptr<faiss::Index> index(faiss::read_index(&reader));
  auto* ivf = dynamic_cast<faiss::IndexIVF*>(index.get());
  if (ivf == nullptr || ivf->quantizer == nullptr) {
    EXPECT_NE(ivf, nullptr);
    return;
  }
  std::vector<float> centroid(ivf->d);
  EXPECT_EQ(ivf->nlist, ivf->quantizer->ntotal);
  for (faiss::idx_t i = 0; i < ivf->quantizer->ntotal; ++i) {
    ivf->quantizer->reconstruct(i, centroid.data());
    float norm = 0;
    for (float value : centroid) {
      norm += value * value;
    }
    EXPECT_NEAR(1.f, std::sqrt(norm), 1e-3) << i;
  }
}

TEST_F(GpuLocalVectorIndexTest, buildOff) {
  const auto withGpu =
      build(VectorIndexKind::kIvfFlat, accelerator({.build = false}).get());
  // Without a GPU build, the bytes are the CPU build's.
  EXPECT_EQ(build(VectorIndexKind::kIvfFlat), withGpu);
}

// The score of a returned id is the cosine of that embedding, larger first,
// and a short result is padded with -1 only after its last neighbor.
void expectScoreContract(
    const std::vector<float>& queries,
    const std::vector<float>& embeddings,
    const std::unordered_map<int64_t, int64_t>& rowOfId,
    const std::vector<int64_t>& ids,
    const std::vector<float>& scores,
    int64_t numQueries,
    int64_t k,
    float tolerance) {
  ASSERT_EQ(ids.size(), static_cast<size_t>(numQueries * k));
  ASSERT_EQ(scores.size(), ids.size());
  const auto dimension =
      static_cast<int64_t>(embeddings.size() / rowOfId.size());
  for (int64_t query = 0; query < numQueries; ++query) {
    bool padded = false;
    float previous = std::numeric_limits<float>::infinity();
    std::unordered_set<int64_t> seen;
    for (int64_t neighbor = 0; neighbor < k; ++neighbor) {
      const auto slot = query * k + neighbor;
      const auto id = ids[slot];
      if (id == LocalVectorIndex::kPaddingId) {
        padded = true;
        continue;
      }
      EXPECT_FALSE(padded) << query << " " << neighbor;
      EXPECT_TRUE(seen.insert(id).second) << id;
      const auto row = rowOfId.at(id);
      float dot = 0;
      for (int64_t axis = 0; axis < dimension; ++axis) {
        dot += queries[query * dimension + axis] *
            embeddings[row * dimension + axis];
      }
      EXPECT_NEAR(dot, scores[slot], tolerance) << query << " " << id;
      EXPECT_LE(scores[slot], previous + tolerance);
      previous = scores[slot];
    }
  }
}

size_t idMismatches(
    const std::vector<int64_t>& left,
    const std::vector<int64_t>& right) {
  size_t mismatches = 0;
  for (size_t i = 0; i < left.size(); ++i) {
    mismatches += left[i] != right[i];
  }
  return mismatches;
}

// One query searched alone agrees with that query's rows in a batch search.
void expectBatchAgrees(
    const FaissLocalVectorIndex& index,
    const std::vector<float>& queries,
    int64_t query,
    const std::vector<int64_t>& batchIds,
    const std::vector<float>& batchScores,
    int64_t k) {
  const auto dimension = static_cast<int32_t>(queries.size() / kNumQueries);
  std::vector<int64_t> ids(k);
  std::vector<float> scores(k);
  index.search(
      Embeddings(queries.data() + query * dimension, /*size=*/1, dimension),
      k,
      ids,
      scores);
  EXPECT_EQ(
      std::vector<int64_t>(
          batchIds.begin() + query * k, batchIds.begin() + (query + 1) * k),
      ids);
  for (int64_t neighbor = 0; neighbor < k; ++neighbor) {
    EXPECT_NEAR(batchScores[query * k + neighbor], scores[neighbor], 1e-4);
  }
}

TEST_F(GpuLocalVectorIndexTest, scoreIsCosineOfReturnedId) {
  std::unordered_map<int64_t, int64_t> rowOfId;
  for (int64_t i = 0; i < kNumEmbeddings; ++i) {
    rowOfId.emplace(ids_[i], i);
  }
  const auto exact = exactIds();

  const auto bytes = build(VectorIndexKind::kFlat);
  const FaissLocalVectorIndex gpuFlat(
      bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
  ASSERT_TRUE(gpuFlat.accelerated());
  const auto gpuFlatResults = search(gpuFlat);
  const FaissLocalVectorIndex cpuFlat(bytes, VectorIndexMetric::kCosine, {});
  const auto cpuFlatResults = search(cpuFlat);
  EXPECT_EQ(0, idMismatches(cpuFlatResults.ids, gpuFlatResults.ids));
  expectScoreContract(
      queries_,
      embeddings_,
      rowOfId,
      gpuFlatResults.ids,
      gpuFlatResults.scores,
      kNumQueries,
      kK,
      1e-4);
  expectBatchAgrees(
      gpuFlat, queries_, 0, gpuFlatResults.ids, gpuFlatResults.scores, kK);
  expectBatchAgrees(
      gpuFlat,
      queries_,
      kNumQueries - 1,
      gpuFlatResults.ids,
      gpuFlatResults.scores,
      kK);

  const auto ivfBytes = build(VectorIndexKind::kIvfFlat);
  for (const int32_t nprobe : {1, 16'384}) {
    SCOPED_TRACE(nprobe);
    const LocalVectorIndexOptions options{.nprobe = nprobe};
    const FaissLocalVectorIndex gpu(
        ivfBytes, VectorIndexMetric::kCosine, options, gpu_.get());
    ASSERT_TRUE(gpu.accelerated());
    const auto gpuResults = search(gpu);
    const FaissLocalVectorIndex cpu(
        ivfBytes, VectorIndexMetric::kCosine, options);
    const auto cpuResults = search(cpu);
    EXPECT_EQ(0, idMismatches(cpuResults.ids, gpuResults.ids));
    for (size_t i = 0; i < cpuResults.scores.size(); ++i) {
      EXPECT_NEAR(cpuResults.scores[i], gpuResults.scores[i], 1e-4);
    }
    expectScoreContract(
        queries_,
        embeddings_,
        rowOfId,
        gpuResults.ids,
        gpuResults.scores,
        kNumQueries,
        kK,
        1e-4);
    if (nprobe == 1) {
      EXPECT_NE(exact, gpuResults.ids);
      expectBatchAgrees(
          gpu, queries_, 0, gpuResults.ids, gpuResults.scores, kK);
    } else {
      EXPECT_EQ(exact, gpuResults.ids);
    }
  }

  const auto cagraBytes =
      build(VectorIndexKind::kCagra, accelerator({.build = true}).get());
  const FaissLocalVectorIndex cagraCpu(
      cagraBytes, VectorIndexMetric::kCosine, {});
  EXPECT_FALSE(cagraCpu.accelerated());
  const auto cagraCpuResults = search(cagraCpu);
  expectScoreContract(
      queries_,
      embeddings_,
      rowOfId,
      cagraCpuResults.ids,
      cagraCpuResults.scores,
      kNumQueries,
      kK,
      1e-3);
  EXPECT_GE(recall(exact, cagraCpuResults.ids), 0.9);

  const FaissLocalVectorIndex cagraGpu(
      cagraBytes,
      VectorIndexMetric::kCosine,
      LocalVectorIndexOptions{.efSearch = 128},
      gpu_.get());
  ASSERT_TRUE(cagraGpu.accelerated());
  const auto cagraGpuResults = search(cagraGpu);
  expectScoreContract(
      queries_,
      embeddings_,
      rowOfId,
      cagraGpuResults.ids,
      cagraGpuResults.scores,
      kNumQueries,
      kK,
      1e-3);
  EXPECT_GE(recall(exact, cagraGpuResults.ids), 0.9);
}

TEST_F(GpuLocalVectorIndexTest, gpuBuiltIndexSearchesOnGpu) {
  const auto exact = exactIds();
  std::unordered_map<int64_t, int64_t> rowOfId;
  for (int64_t i = 0; i < kNumEmbeddings; ++i) {
    rowOfId.emplace(ids_[i], i);
  }

  const auto gpuBuild = accelerator({.build = true});
  const auto ivfBytes = build(VectorIndexKind::kIvfFlat, gpuBuild.get());
  expectSphericalCentroids(ivfBytes);
  const FaissLocalVectorIndex ivf(
      ivfBytes,
      VectorIndexMetric::kCosine,
      LocalVectorIndexOptions{.nprobe = 16'384},
      gpu_.get());
  ASSERT_TRUE(ivf.accelerated());
  const auto ivfResults = search(ivf);
  EXPECT_EQ(exact, ivfResults.ids);
  expectScoreContract(
      queries_,
      embeddings_,
      rowOfId,
      ivfResults.ids,
      ivfResults.scores,
      kNumQueries,
      kK,
      1e-4);

  const auto sqBytes = build(VectorIndexKind::kIvfSq, gpuBuild.get());
  expectSphericalCentroids(sqBytes);
  const auto cpuSq = search(FaissLocalVectorIndex(
      sqBytes,
      VectorIndexMetric::kCosine,
      LocalVectorIndexOptions{.nprobe = 16'384}));
  const FaissLocalVectorIndex sq(
      sqBytes,
      VectorIndexMetric::kCosine,
      LocalVectorIndexOptions{.nprobe = 16'384},
      gpu_.get());
  ASSERT_TRUE(sq.accelerated());
  const auto gpuSq = search(sq);
  EXPECT_GE(recall(cpuSq.ids, gpuSq.ids), 0.95);
  float maxGap = 0;
  size_t compared = 0;
  for (size_t i = 0; i < cpuSq.ids.size(); ++i) {
    if (cpuSq.ids[i] == gpuSq.ids[i] &&
        cpuSq.ids[i] != LocalVectorIndex::kPaddingId) {
      maxGap = std::max(maxGap, std::fabs(cpuSq.scores[i] - gpuSq.scores[i]));
      ++compared;
    }
  }
  EXPECT_GT(compared, cpuSq.ids.size() / 2);
  EXPECT_LT(maxGap, 0.05f);
}

// Flat and IVF agree with the CPU on raw inner products, including tied ids.
TEST_F(GpuLocalVectorIndexTest, rawInnerProductAndTies) {
  const std::vector<float> embeddings{2, 0, 2, 0, 0, 3};
  const std::vector<int64_t> ids{5, 6, 7};
  const std::vector<float> query{2, 1};
  for (const auto type : {VectorIndexKind::kFlat, VectorIndexKind::kIvfFlat}) {
    SCOPED_TRACE(VectorIndexKindName::toName(type));
    std::string bytes;
    FaissLocalVectorIndex::build(
        type,
        VectorIndexMetric::kCosine,
        LocalVectorIndexOptions{},
        Embeddings(embeddings, 2),
        ids,
        [&](std::string_view chunk) { bytes.append(chunk); });
    const FaissLocalVectorIndex gpu(
        bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
    ASSERT_TRUE(gpu.accelerated());
    std::vector<int64_t> gpuIds(3);
    std::vector<float> gpuScores(3);
    gpu.search(Embeddings(query, 2), /*k=*/3, gpuIds, gpuScores);

    const FaissLocalVectorIndex cpu(bytes, VectorIndexMetric::kCosine, {});
    std::vector<int64_t> cpuIds(3);
    std::vector<float> cpuScores(3);
    cpu.search(Embeddings(query, 2), /*k=*/3, cpuIds, cpuScores);

    EXPECT_THAT(gpuIds, testing::UnorderedElementsAre(5, 6, 7));
    EXPECT_THAT(cpuIds, testing::UnorderedElementsAre(5, 6, 7));
    // Dots with (2, 0), (2, 0) and (0, 3). The two equal vectors both stay.
    EXPECT_NEAR(4, gpuScores[0], 1e-3);
    EXPECT_NEAR(4, gpuScores[1], 1e-3);
    EXPECT_NEAR(3, gpuScores[2], 1e-3);
    EXPECT_THAT(
        std::vector<int64_t>(gpuIds.begin(), gpuIds.begin() + 2),
        testing::UnorderedElementsAre(5, 6));
  }
}

TEST_F(GpuLocalVectorIndexTest, ivfSearchReturnsScoreOrderedResults) {
  for (auto kind : {VectorIndexKind::kIvfFlat, VectorIndexKind::kIvfSq}) {
    SCOPED_TRACE(static_cast<int>(kind));
    const auto bytes = build(kind);
    constexpr int64_t k{1'024};
    const FaissLocalVectorIndex index(
        bytes,
        VectorIndexMetric::kCosine,
        LocalVectorIndexOptions{.nprobe = 16'384},
        gpu_.get());
    ASSERT_TRUE(index.accelerated());
    const auto result = search(index, k);
    for (int64_t q = 0; q < kNumQueries; ++q) {
      const auto row = std::span(result.scores).subspan(q * k, k);
      EXPECT_TRUE(std::ranges::is_sorted(row, std::greater<>{}));
    }
  }
}

TEST_F(GpuLocalVectorIndexTest, singleQuerySearchesWideCagraGraph) {
  std::string bytes;
  FaissLocalVectorIndex::build(
      VectorIndexKind::kCagra,
      VectorIndexMetric::kCosine,
      LocalVectorIndexOptions{.m = 128, .efSearch = 128},
      Embeddings(embeddings_, kDimension),
      ids_,
      [&](std::string_view chunk) { bytes.append(chunk); },
      accelerator({.build = true}).get());
  const FaissLocalVectorIndex index(
      bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
  ASSERT_TRUE(index.accelerated());
  std::vector<int64_t> ids(kK);
  std::vector<float> scores(kK);
  index.search(Embeddings(queries_.data(), 1, kDimension), kK, ids, scores);
  EXPECT_TRUE(std::ranges::all_of(ids, [&](auto id) {
    return std::binary_search(ids_.begin(), ids_.end(), id);
  }));
}

TEST_F(GpuLocalVectorIndexTest, failedIvfCloneReleasesDeviceMemory) {
  struct FailingLists : faiss::ArrayInvertedLists {
    explicit FailingLists(const faiss::ArrayInvertedLists& source)
        : faiss::ArrayInvertedLists(source) {}

    const uint8_t* get_codes(size_t list) const override {
      if (list == 1) {
        throw std::bad_alloc();
      }
      return ArrayInvertedLists::get_codes(list);
    }
  };

  faiss::IndexFlatL2 quantizer(kDimension);
  faiss::IndexIVFFlat cpu(&quantizer, kDimension, 8);
  cpu.train(kNumEmbeddings, embeddings_.data());
  cpu.add(kNumEmbeddings, embeddings_.data());
  auto lists = std::make_unique<FailingLists>(
      dynamic_cast<const faiss::ArrayInvertedLists&>(*cpu.invlists));
  cpu.replace_invlists(lists.release(), /*own=*/true);

  faiss::gpu::StandardGpuResources resources;
  resources.noTempMemory();
  resources.getResources()->initializeForDevice(0);
  const auto initialMemory = resources.getMemoryInfo();
  for (int attempt = 0; attempt < 3; ++attempt) {
    EXPECT_THROW(cloneCuvsIndex(resources, 0, cpu), std::bad_alloc);
    EXPECT_EQ(resources.getMemoryInfo(), initialMemory);
  }

  // The id map's copy of a failed clone is freed too.
  faiss::IndexFlatL2 innerQuantizer(kDimension);
  faiss::IndexIVFFlat inner(&innerQuantizer, kDimension, 8);
  inner.train(kNumEmbeddings, embeddings_.data());
  faiss::IndexIDMap idMap(&inner);
  idMap.add_with_ids(kNumEmbeddings, embeddings_.data(), ids_.data());
  auto innerLists = std::make_unique<FailingLists>(
      dynamic_cast<const faiss::ArrayInvertedLists&>(*inner.invlists));
  inner.replace_invlists(innerLists.release(), /*own=*/true);
  for (int attempt = 0; attempt < 3; ++attempt) {
    EXPECT_THROW(cloneCuvsIndex(resources, 0, idMap), std::bad_alloc);
    EXPECT_EQ(resources.getMemoryInfo(), initialMemory);
  }
}

TEST_F(GpuLocalVectorIndexTest, clonesIdMap) {
  faiss::IndexFlatL2 quantizer(kDimension);
  faiss::IndexIVFFlat inner(&quantizer, kDimension, 8);
  inner.train(kNumEmbeddings, embeddings_.data());
  inner.nprobe = 8;
  faiss::IndexIDMap cpu(&inner);
  cpu.add_with_ids(kNumEmbeddings, embeddings_.data(), ids_.data());

  faiss::gpu::StandardGpuResources resources;
  const auto gpu = cloneCuvsIndex(resources, 0, cpu);
  const auto* idMap = dynamic_cast<const faiss::IndexIDMap*>(gpu.get());
  ASSERT_NE(idMap, nullptr);
  EXPECT_NE(
      dynamic_cast<const faiss::gpu::GpuIndexIVFFlat*>(idMap->index), nullptr);
  EXPECT_TRUE(idMap->own_fields);
  EXPECT_EQ(cpu.id_map, idMap->id_map);

  std::vector<float> cpuDistances(kNumQueries * kK);
  std::vector<faiss::idx_t> cpuLabels(kNumQueries * kK);
  cpu.search(
      kNumQueries, queries_.data(), kK, cpuDistances.data(), cpuLabels.data());
  std::vector<float> gpuDistances(kNumQueries * kK);
  std::vector<faiss::idx_t> gpuLabels(kNumQueries * kK);
  gpu->search(
      kNumQueries, queries_.data(), kK, gpuDistances.data(), gpuLabels.data());
  EXPECT_EQ(cpuLabels, gpuLabels);
}

TEST_F(GpuLocalVectorIndexTest, releaseAllRequiresNoIndexes) {
  const auto bytes = build(VectorIndexKind::kFlat);
  {
    const FaissLocalVectorIndex index(
        bytes, VectorIndexMetric::kCosine, {}, gpu_.get());
    ASSERT_TRUE(index.accelerated());
    gpu_.reset();
    VELOX_ASSERT_THROW(
        GpuFaissDevice::releaseAll(),
        "FAISS GPU indexes on CUDA device 0 are still in use");
    EXPECT_EQ(exactIds(), search(index).ids);
  }
  GpuFaissDevice::releaseAll();

  // A later accelerator gets new resources for the device.
  gpu_ = accelerator({});
  EXPECT_TRUE(
      FaissLocalVectorIndex(bytes, VectorIndexMetric::kCosine, {}, gpu_.get())
          .accelerated());
}

} // namespace
} // namespace facebook::velox::common::vectorindex
