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
#include <exception>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include <faiss/IndexHNSW.h>
#include <faiss/IndexIDMap.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/gpu/GpuCloner.h>
#include <faiss/gpu/GpuIndexCagra.h>
#include <faiss/gpu/GpuIndexIVFFlat.h>
#include <faiss/gpu/GpuIndexIVFScalarQuantizer.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/impl/IndexUtils.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/invlists/InvertedLists.h>
#include <glog/logging.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/vectorindex/GpuFaissDevice.h"
#include "velox/common/vectorindex/GpuFaissIndex.h"
#include "velox/common/vectorindex/LocalVectorIndex.h"

namespace facebook::velox::common::vectorindex {
namespace {

// CAGRA keeps at least 'k' candidates; a larger 'k' searches on the CPU.
constexpr int64_t kMaxCagraK{1024};
constexpr auto kCuvsPaddingId = std::numeric_limits<faiss::idx_t>::max();
// Warnings that can repeat for every local index a probe opens.
constexpr int kWarningInterval{1'000};

bool hasCuvsPaddingId(const faiss::IndexIVF& index) {
  for (size_t list = 0; list < index.nlist; ++list) {
    const auto size = index.invlists->list_size(list);
    if (size == 0) {
      continue;
    }
    const faiss::InvertedLists::ScopedIds ids(index.invlists, list);
    const auto* end = ids.ids + size;
    if (std::find(ids.ids, end, kCuvsPaddingId) != end) {
      return true;
    }
  }
  return false;
}

// A local index copied to the device by the FAISS GPU cloner.
class ClonedIndex : public LocalVectorIndexAccelerator::Index {
 public:
  // 'efSearch' and 'cagraDegree' are 0 except for a kCagra graph.
  ClonedIndex(
      std::shared_ptr<GpuFaissDevice> device,
      std::unique_ptr<faiss::Index> index,
      int64_t maxK,
      bool translatePadding,
      size_t efSearch,
      size_t cagraDegree)
      : device_{std::move(device)},
        index_{std::move(index)},
        maxK_{maxK},
        translatePadding_{translatePadding},
        efSearch_{efSearch},
        cagraDegree_{cagraDegree} {}

  ~ClonedIndex() override {
    const std::lock_guard<std::mutex> lock(device_->mutex());
    index_.reset();
  }

  bool search(
      const Embeddings& queries,
      int64_t k,
      std::span<int64_t> ids,
      std::span<float> scores) const override {
    if (k > maxK_) {
      return false;
    }
    // The GPU selection writes past a short index instead of the padding id
    // the CPU search writes. Search only as many neighbors as the index holds
    // and fill the rest here.
    const auto gpuK = std::min(k, std::max<int64_t>(index_->ntotal, 0));
    if (gpuK < 1) {
      return false;
    }
    // Set for a stored CAGRA index: hnsw.efSearch is its intermediate result
    // count. Other cloned indexes keep the nprobe copied with them.
    faiss::gpu::SearchParametersCagra cagraParams;
    const faiss::SearchParameters* params = nullptr;
    if (efSearch_ > 0) {
      cagraParams.itopk_size = std::max(efSearch_, static_cast<size_t>(gpuK));
      if (!configureCagraSearch(cagraDegree_, index_->ntotal, cagraParams)) {
        return false;
      }
      params = &cagraParams;
    }
    std::vector<int64_t> limitedIds;
    std::vector<float> limitedScores;
    auto* searchIds = ids.data();
    auto* searchScores = scores.data();
    if (gpuK < k) {
      limitedIds.resize(queries.size() * gpuK);
      limitedScores.resize(queries.size() * gpuK);
      searchIds = limitedIds.data();
      searchScores = limitedScores.data();
    }
    {
      const std::lock_guard<std::mutex> lock(device_->mutex());
      // FAISS, RAFT and RMM all throw, for example when the device is out of
      // memory. The CPU index can still answer.
      try {
        index_->search(
            queries.size(),
            queries.data(),
            gpuK,
            searchScores,
            searchIds,
            params);
      } catch (const std::exception& e) {
        LOG_EVERY_N(WARNING, kWarningInterval)
            << "Local vector index searches on the CPU: " << e.what();
        return false;
      }
    }
    const auto nearer =
        [similarity = faiss::is_similarity_metric(index_->metric_type)](
            float a, float b) { return similarity ? a > b : a < b; };
    std::vector<std::pair<float, int64_t>> ordered;
    for (size_t query = 0; query < queries.size(); ++query) {
      const auto inputOffset = query * gpuK;
      auto rowIds = ids.subspan(query * k, k);
      auto rowScores = scores.subspan(query * k, k);
      size_t numResults = 0;
      for (int64_t i = 0; i < gpuK; ++i) {
        const auto id = searchIds[inputOffset + i];
        if (id == LocalVectorIndex::kPaddingId ||
            (translatePadding_ && id == kCuvsPaddingId)) {
          continue;
        }
        if (gpuK != k || numResults != i) {
          rowIds[numResults] = id;
          rowScores[numResults] = searchScores[inputOffset + i];
        }
        ++numResults;
      }
      std::fill(
          rowIds.begin() + numResults,
          rowIds.end(),
          LocalVectorIndex::kPaddingId);
      if (std::ranges::is_sorted(rowScores.first(numResults), nearer)) {
        continue;
      }
      ordered.clear();
      ordered.reserve(numResults);
      for (size_t i = 0; i < numResults; ++i) {
        ordered.emplace_back(rowScores[i], rowIds[i]);
      }
      std::ranges::sort(ordered, nearer, &std::pair<float, int64_t>::first);
      for (size_t i = 0; i < numResults; ++i) {
        rowScores[i] = ordered[i].first;
        rowIds[i] = ordered[i].second;
      }
    }
    return true;
  }

 private:
  const std::shared_ptr<GpuFaissDevice> device_;
  std::unique_ptr<faiss::Index> index_;
  const int64_t maxK_;
  const bool translatePadding_;
  const size_t efSearch_;
  const size_t cagraDegree_;
};

// Trains 'cpu' on the device, adds the embeddings, and copies the trained
// quantizer and filled lists back into 'cpu'. Uses the FAISS GPU IVF index
// rather than cuVS's, so training runs the same k-means as the CPU build.
// This is the legacy non-cuVS GPU build path, used only for kIvfFlat and
// kIvfSq. Searches on the built index still clone it with cuVS.
template <typename GpuIvf, typename CpuIvf>
void buildIvf(
    GpuFaissDevice& device,
    CpuIvf& cpu,
    const Embeddings& embeddings,
    std::span<const int64_t> ids) {
  faiss::gpu::GpuClonerOptions options;
  options.use_cuvs = false;
  std::unique_ptr<faiss::Index> index(
      faiss::gpu::index_cpu_to_gpu(
          &device.resources(), device.id(), &cpu, &options));
  auto& gpu = dynamic_cast<GpuIvf&>(*index);
  gpu.cp = cpu.cp;
  gpu.train(embeddings.size(), embeddings.data());
  gpu.add_with_ids(embeddings.size(), embeddings.data(), ids.data());
  gpu.copyTo(&cpu);
}

// Builds a CAGRA graph on the device and stores it in 'index', an IndexIDMap
// over an IndexHNSWCagra, so the written bytes search on CPU and on GPU.
// Returns false, leaving 'index' empty, if the embeddings are too few for a
// CAGRA graph.
bool buildCagra(
    GpuFaissDevice& device,
    faiss::Index& index,
    const Embeddings& embeddings,
    std::span<const int64_t> ids) {
  auto& idMap = dynamic_cast<faiss::IndexIDMap&>(index);
  auto& cpu = dynamic_cast<faiss::IndexHNSWCagra&>(*idMap.index);
  const auto degree =
      cagraGraphDegree(cpu.hnsw.nb_neighbors(0), embeddings.size());
  if (degree == 0) {
    return false;
  }
  faiss::gpu::GpuIndexCagra gpu(
      &device.resources(),
      cpu.d,
      cpu.metric_type,
      cagraBuildConfig(device.id(), degree, embeddings.size()));
  gpu.add(embeddings.size(), embeddings.data());
  // Filled apart from 'index', which stays empty if a step throws. With
  // base_level_only, copyTo keeps the CAGRA graph as the one level.
  auto graph = std::make_unique<faiss::IndexHNSWCagra>(
      cpu.d, static_cast<int>(degree / 2), cpu.metric_type);
  graph->base_level_only = true;
  graph->hnsw.efSearch = cpu.hnsw.efSearch;
  gpu.copyTo(graph.get());
  VELOX_CHECK_EQ(graph->ntotal, static_cast<faiss::idx_t>(ids.size()));
  std::vector<faiss::idx_t> idMapIds(ids.begin(), ids.end());
  delete idMap.index;
  idMap.index = graph.release();
  idMap.id_map = std::move(idMapIds);
  idMap.ntotal = idMap.index->ntotal;
  return true;
}

class GpuAccelerator : public LocalVectorIndexAccelerator {
 public:
  explicit GpuAccelerator(const GpuLocalVectorIndexOptions& options)
      : options_{options}, device_{GpuFaissDevice::get(options.device)} {}

  std::unique_ptr<Index> load(VectorIndexKind kind, const faiss::Index& index)
      const override {
    if (index.ntotal < options_.minSearchSize ||
        kind == VectorIndexKind::kHnswSq) {
      return nullptr;
    }
    const faiss::IndexHNSWCagra* cagra = nullptr;
    if (kind == VectorIndexKind::kCagra) {
      cagra = &dynamic_cast<const faiss::IndexHNSWCagra&>(
          *dynamic_cast<const faiss::IndexIDMap&>(index).index);
      if (!isFullCagraGraph(*cagra)) {
        return nullptr;
      }
    }
    const auto* ivf = dynamic_cast<const faiss::IndexIVF*>(&index);
    // Preserve existing IVF indexes with a valid ID equal to cuVS's sentinel.
    // These indexes search on the CPU because the result labels are ambiguous.
    if (ivf != nullptr && hasCuvsPaddingId(*ivf)) {
      return nullptr;
    }
    const std::lock_guard<std::mutex> lock(device_->mutex());
    try {
      faiss::gpu::DeviceScope scope(device_->id());
      auto copy = cloneCuvsIndex(device_->resources(), device_->id(), index);
      return std::make_unique<ClonedIndex>(
          device_,
          std::move(copy),
          cagra ? kMaxCagraK : faiss::gpu::getMaxKSelection(/*use_cuvs=*/true),
          /*translatePadding=*/ivf != nullptr,
          cagra ? cagra->hnsw.efSearch : 0,
          cagra ? cagra->hnsw.nb_neighbors(0) : 0);
    } catch (const std::exception& e) {
      LOG_EVERY_N(WARNING, kWarningInterval)
          << "Local vector index stays on the CPU: " << e.what();
      return nullptr;
    }
  }

  bool build(
      VectorIndexKind kind,
      faiss::Index& index,
      const Embeddings& embeddings,
      std::span<const int64_t> ids) const override {
    if (!options_.build ||
        static_cast<int64_t>(embeddings.size()) < options_.minBuildSize) {
      return false;
    }
    const std::lock_guard<std::mutex> lock(device_->mutex());
    try {
      faiss::gpu::DeviceScope scope(device_->id());
      switch (kind) {
        case VectorIndexKind::kIvfFlat:
          buildIvf<faiss::gpu::GpuIndexIVFFlat>(
              *device_,
              dynamic_cast<faiss::IndexIVFFlat&>(index),
              embeddings,
              ids);
          return true;
        case VectorIndexKind::kIvfSq:
          buildIvf<faiss::gpu::GpuIndexIVFScalarQuantizer>(
              *device_,
              dynamic_cast<faiss::IndexIVFScalarQuantizer&>(index),
              embeddings,
              ids);
          return true;
        case VectorIndexKind::kCagra:
          return buildCagra(*device_, index, embeddings, ids);
        case VectorIndexKind::kFlat:
        case VectorIndexKind::kHnswSq:
          return false;
      }
    } catch (const std::exception& e) {
      LOG_EVERY_N(WARNING, kWarningInterval)
          << "Local vector index builds on the CPU: " << e.what();
      VELOX_CHECK_EQ(index.ntotal, 0);
    }
    return false;
  }

 private:
  const GpuLocalVectorIndexOptions options_;
  const std::shared_ptr<GpuFaissDevice> device_;
};

} // namespace

std::shared_ptr<LocalVectorIndexAccelerator> makeGpuLocalVectorIndexAccelerator(
    const GpuLocalVectorIndexOptions& options) {
  VELOX_CHECK_GE(
      options.device, 0, "Invalid CUDA device for local vector indexes");
  VELOX_CHECK_LT(
      options.device,
      GpuFaissDevice::numDevices(),
      "No such CUDA device for local vector indexes");
  return std::make_shared<GpuAccelerator>(options);
}

} // namespace facebook::velox::common::vectorindex
