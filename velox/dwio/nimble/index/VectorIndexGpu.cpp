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

#include "velox/dwio/nimble/index/VectorIndexGpu.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include <faiss/IndexHNSW.h>
#include <faiss/gpu/GpuIndexCagra.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/impl/IndexUtils.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <glog/logging.h>

#include "velox/common/vectorindex/GpuFaissDevice.h"
#include "velox/common/vectorindex/GpuFaissIndex.h"
#include "velox/dwio/nimble/common/Exceptions.h"

namespace facebook::nimble::index {

using velox::common::vectorindex::GpuFaissDevice;

namespace {

// Warnings that can repeat for every search while the GPU keeps failing.
constexpr int kWarningInterval{1'000};

std::unique_ptr<faiss::gpu::GpuIndexCagra> cagraFromReconstructed(
    GpuFaissDevice& device,
    const faiss::Index& cpuIndex,
    size_t graphDegree) {
  const auto numVectors = cpuIndex.ntotal;
  const auto dimensions = cpuIndex.d;
  if (graphDegree == 0 || dimensions < 1) {
    return nullptr;
  }
  if (cpuIndex.metric_type != faiss::METRIC_L2 &&
      cpuIndex.metric_type != faiss::METRIC_INNER_PRODUCT) {
    return nullptr;
  }
  if (static_cast<size_t>(numVectors) >
      std::numeric_limits<size_t>::max() / static_cast<size_t>(dimensions)) {
    return nullptr;
  }
  std::vector<float> vectors(
      static_cast<size_t>(numVectors) * static_cast<size_t>(dimensions));
  cpuIndex.reconstruct_n(0, numVectors, vectors.data());

  faiss::gpu::DeviceScope scope(device.id());
  auto gpuIndex = std::make_unique<faiss::gpu::GpuIndexCagra>(
      &device.resources(),
      dimensions,
      cpuIndex.metric_type,
      velox::common::vectorindex::cagraBuildConfig(
          device.id(), graphDegree, numVectors));
  gpuIndex->add(numVectors, vectors.data());
  return gpuIndex;
}

} // namespace

bool GpuVectorIndex::supports(VectorIndexType indexType) {
  switch (indexType) {
    case VectorIndexType::kIvfFlat:
    case VectorIndexType::kIvfSq8:
    case VectorIndexType::kIvfPq:
    case VectorIndexType::kHnswSq8:
    case VectorIndexType::kCagra:
      return true;
    case VectorIndexType::kIvfRaBitQ:
    case VectorIndexType::kIvfRaBitQFastScan:
      return false;
  }
  NIMBLE_UNREACHABLE(
      "Unsupported vector index type: {}", static_cast<int>(indexType));
}

std::shared_ptr<const GpuVectorIndex> GpuVectorIndex::create(
    const faiss::Index& cpuIndex,
    VectorIndexType indexType) {
  NIMBLE_CHECK(supports(indexType), "Index type has no GPU implementation");
  try {
    auto device = GpuFaissDevice::get(faiss::gpu::getCurrentDevice());
    const std::lock_guard<std::mutex> lock{device->mutex()};
    faiss::gpu::DeviceScope scope(device->id());
    if (indexType == VectorIndexType::kHnswSq8) {
      const auto& graph = dynamic_cast<const faiss::IndexHNSW&>(cpuIndex);
      const auto degree = velox::common::vectorindex::cagraGraphDegree(
          graph.hnsw.nb_neighbors(0), graph.ntotal);
      auto gpuIndex = cagraFromReconstructed(*device, cpuIndex, degree);
      if (gpuIndex == nullptr) {
        return nullptr;
      }
      return std::shared_ptr<const GpuVectorIndex>(
          new GpuVectorIndex(std::move(device), std::move(gpuIndex), degree));
    }

    size_t degree{0};
    if (indexType == VectorIndexType::kCagra) {
      const auto& cagra = dynamic_cast<const faiss::IndexHNSWCagra&>(cpuIndex);
      if (!velox::common::vectorindex::isFullCagraGraph(cagra)) {
        return nullptr;
      }
      degree = cagra.hnsw.nb_neighbors(0);
    }
    auto gpuIndex = velox::common::vectorindex::cloneCuvsIndex(
        device->resources(), device->id(), cpuIndex);
    return std::shared_ptr<const GpuVectorIndex>(
        new GpuVectorIndex(std::move(device), std::move(gpuIndex), degree));
  } catch (const std::exception& error) {
    LOG_EVERY_N(WARNING, kWarningInterval)
        << "Vector index stays on CPU; GPU setup failed: " << error.what();
    return nullptr;
  }
}

GpuVectorIndex::GpuVectorIndex(
    std::shared_ptr<GpuFaissDevice> device,
    std::unique_ptr<faiss::Index> index,
    size_t cagraDegree)
    : device_{std::move(device)},
      index_{std::move(index)},
      cagraDegree_{cagraDegree} {
  NIMBLE_CHECK(index_ != nullptr, "GPU vector index is empty");
}

GpuVectorIndex::~GpuVectorIndex() {
  const std::lock_guard<std::mutex> lock{device_->mutex()};
  index_.reset();
}

int64_t GpuVectorIndex::maxSelection() {
  return faiss::gpu::getMaxKSelection(/*use_cuvs=*/true);
}

bool GpuVectorIndex::search(
    faiss::idx_t numQueries,
    const float* queryVectors,
    faiss::idx_t maxNumNeighbors,
    float* scores,
    faiss::idx_t* labels,
    const faiss::SearchParametersIVF& params) const {
  // Pass a fresh object so CPU-only fields such as quantizer_params do not
  // reach FAISS GPU, which rejects unknown parameter types.
  faiss::SearchParametersIVF gpuParams;
  gpuParams.nprobe = params.nprobe;
  gpuParams.sel = params.sel;
  const std::lock_guard<std::mutex> lock{device_->mutex()};
  // FAISS, RAFT and RMM all throw, for example when the device is out of
  // memory. The CPU index can still answer.
  try {
    index_->search(
        numQueries, queryVectors, maxNumNeighbors, scores, labels, &gpuParams);
  } catch (const std::exception& error) {
    LOG_EVERY_N(WARNING, kWarningInterval)
        << "Vector index searches on CPU; GPU search failed: " << error.what();
    return false;
  }
  return true;
}

bool GpuVectorIndex::searchCagra(
    faiss::idx_t numQueries,
    const float* queryVectors,
    faiss::idx_t maxNumNeighbors,
    float* scores,
    faiss::idx_t* labels,
    size_t intermediateResults,
    faiss::IDSelector* selector) const {
  faiss::gpu::SearchParametersCagra params;
  params.itopk_size =
      std::max(intermediateResults, static_cast<size_t>(maxNumNeighbors));
  params.sel = selector;
  if (!velox::common::vectorindex::configureCagraSearch(
          cagraDegree_, index_->ntotal, params)) {
    return false;
  }
  const std::lock_guard<std::mutex> lock{device_->mutex()};
  try {
    index_->search(
        numQueries, queryVectors, maxNumNeighbors, scores, labels, &params);
  } catch (const std::exception& error) {
    LOG_EVERY_N(WARNING, kWarningInterval)
        << "Vector index searches on CPU; CAGRA GPU search failed: "
        << error.what();
    return false;
  }
  return true;
}

std::unique_ptr<faiss::Index> buildGpuCagraIndex(
    int dimensions,
    int numConnections,
    faiss::MetricType metric,
    faiss::idx_t numVectors,
    const float* vectors) {
  if (GpuFaissDevice::numDevices() < 1 || vectors == nullptr ||
      numConnections < 1) {
    return nullptr;
  }
  const auto graphDegree = velox::common::vectorindex::cagraGraphDegree(
      static_cast<size_t>(numConnections) * 2, numVectors);
  if (graphDegree == 0) {
    return nullptr;
  }
  try {
    auto device = GpuFaissDevice::get(faiss::gpu::getCurrentDevice());
    const std::lock_guard<std::mutex> lock{device->mutex()};
    faiss::gpu::DeviceScope scope(device->id());
    faiss::gpu::GpuIndexCagra gpuIndex(
        &device->resources(),
        dimensions,
        metric,
        velox::common::vectorindex::cagraBuildConfig(
            device->id(), graphDegree, numVectors));
    gpuIndex.add(numVectors, vectors);

    auto cpuIndex = std::make_unique<faiss::IndexHNSWCagra>(
        dimensions, static_cast<int>(graphDegree / 2), metric);
    // Level 0 is the CAGRA graph. CPU search walks that level directly.
    cpuIndex->base_level_only = true;
    gpuIndex.copyTo(cpuIndex.get());
    return cpuIndex;
  } catch (const std::exception& error) {
    LOG_EVERY_N(WARNING, kWarningInterval)
        << "CAGRA GPU build failed; building the graph on CPU: "
        << error.what();
    return nullptr;
  }
}

} // namespace facebook::nimble::index
