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

#include "velox/common/vectorindex/GpuFaissIndex.h"

#include <algorithm>
#include <bit>

#include <faiss/IndexHNSW.h>
#include <faiss/IndexIDMap.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/gpu/GpuCloner.h>
#include <faiss/gpu/GpuIndexIVFFlat.h>
#include <faiss/gpu/GpuIndexIVFScalarQuantizer.h>

namespace facebook::velox::common::vectorindex {
namespace {

constexpr int kCagraBuildIterations{12};

} // namespace

size_t cagraGraphDegree(size_t requested, int64_t numVectors) {
  if (numVectors < 2) {
    return 0;
  }
  auto degree = std::min<size_t>(requested, numVectors - 1);
  if (degree % 2 != 0) {
    --degree;
  }
  return degree < 4 ? 0 : degree;
}

faiss::gpu::GpuIndexCagraConfig
cagraBuildConfig(int32_t device, size_t graphDegree, int64_t numVectors) {
  faiss::gpu::GpuIndexCagraConfig config;
  config.device = device;
  config.build_algo = faiss::gpu::graph_build_algo::NN_DESCENT;
  config.graph_degree = graphDegree;
  config.intermediate_graph_degree = std::max<size_t>(
      graphDegree, std::min<size_t>(2 * graphDegree, numVectors - 1));
  config.nn_descent_niter = kCagraBuildIterations;
  return config;
}

bool isFullCagraGraph(const faiss::IndexHNSWCagra& graph) {
  const auto& hnsw = graph.hnsw;
  for (faiss::idx_t i = 0; i < graph.ntotal; ++i) {
    size_t begin;
    size_t end;
    hnsw.neighbor_range(i, 0, &begin, &end);
    for (auto j = begin; j < end; ++j) {
      if (hnsw.neighbors[j] < 0) {
        return false;
      }
    }
  }
  return true;
}

bool configureCagraSearch(
    size_t graphDegree,
    size_t numVectors,
    faiss::gpu::SearchParametersCagra& params) {
  // Multi-CTA search reserves 32 of 256 buffer entries for candidates.
  constexpr size_t kMaxMultiCtaGraphDegree{224};
  if (graphDegree <= kMaxMultiCtaGraphDegree) {
    params.algo = faiss::gpu::search_algo::AUTO;
    return true;
  }
  params.algo = faiss::gpu::search_algo::MULTI_KERNEL;

  // cuVS search_plan.cuh allows a 2^13-entry small hash for unfiltered
  // searches and a 2^20-entry regular hash, each at half fill by default.
  constexpr size_t kSmallHashVisitedNodes{1 << 12};
  constexpr size_t kMaxVisitedNodes{1 << 19};
  if (params.itopk_size > kMaxVisitedNodes) {
    return false;
  }
  constexpr size_t kWarpSize{32};
  const auto candidates =
      (params.itopk_size + kWarpSize - 1) / kWarpSize * kWarpSize;
  if (params.sel == nullptr &&
      candidates + graphDegree <= kSmallHashVisitedNodes) {
    return true;
  }

  // Bound cuVS's default iteration count by the padded candidate count
  // plus its initial traversal, which expands by at least two per iteration.
  const auto iterations = candidates + std::bit_width(numVectors - 1);
  return iterations <= (kMaxVisitedNodes - candidates) / graphDegree;
}

namespace {

// Keeps ownership of every partial copy, where the pinned FAISS cloner
// holds them in raw pointers and leaks them when a later step throws.
struct Cloner final : faiss::gpu::ToGpuCloner {
  using ToGpuCloner::ToGpuCloner;

  faiss::Index* clone_Index(const faiss::Index* index) override {
    if (const auto* idMap = dynamic_cast<const faiss::IndexIDMap*>(index)) {
      std::unique_ptr<faiss::Index> inner(clone_Index(idMap->index));
      // Copies the CPU index pointer, replaced before anything can throw.
      auto copy = std::make_unique<faiss::IndexIDMap>(*idMap);
      copy->index = inner.release();
      copy->own_fields = true;
      return copy.release();
    }
    if (const auto* flat = dynamic_cast<const faiss::IndexIVFFlat*>(index)) {
      faiss::gpu::GpuIndexIVFFlatConfig config;
      config.device = device;
      config.use_cuvs = true;
      return std::make_unique<faiss::gpu::GpuIndexIVFFlat>(
                 provider, flat, config)
          .release();
    }
    if (const auto* sq =
            dynamic_cast<const faiss::IndexIVFScalarQuantizer*>(index)) {
      faiss::gpu::GpuIndexIVFScalarQuantizerConfig config;
      config.device = device;
      config.use_cuvs = true;
      return std::make_unique<faiss::gpu::GpuIndexIVFScalarQuantizer>(
                 provider, sq, config)
          .release();
    }
    if (const auto* cagra = dynamic_cast<const faiss::IndexHNSWCagra*>(index)) {
      faiss::gpu::GpuIndexCagraConfig config;
      config.device = device;
      auto gpu = std::make_unique<faiss::gpu::GpuIndexCagra>(
          provider, cagra->d, cagra->metric_type, config);
      gpu->copyFrom_ex(cagra, cagra->get_numeric_type());
      return gpu.release();
    }
    return ToGpuCloner::clone_Index(index);
  }
};

} // namespace

std::unique_ptr<faiss::Index> cloneCuvsIndex(
    faiss::gpu::GpuResourcesProvider& resources,
    int32_t device,
    const faiss::Index& cpuIndex) {
  faiss::gpu::GpuClonerOptions options;
  options.use_cuvs = true;
  Cloner cloner(&resources, device, options);
  return std::unique_ptr<faiss::Index>(cloner.clone_Index(&cpuIndex));
}

} // namespace facebook::velox::common::vectorindex
