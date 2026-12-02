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

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <faiss/Index.h>
#include <faiss/gpu/GpuIndexCagra.h>

namespace faiss {
struct IndexHNSWCagra;
namespace gpu {
class GpuResourcesProvider;
} // namespace gpu
} // namespace faiss

namespace facebook::velox::common::vectorindex {

/// Returns the even CAGRA graph degree nearest 'requested' that 'numVectors'
/// can fill, or 0 if they are too few for a CAGRA graph. The degree is at
/// least 4, because FAISS copies a CAGRA graph to HNSW with M = degree / 2 and
/// divides by log(M).
size_t cagraGraphDegree(size_t requested, int64_t numVectors);

/// Returns the configuration that builds a CAGRA graph of 'graphDegree' over
/// 'numVectors' vectors on 'device' with NN-descent.
faiss::gpu::GpuIndexCagraConfig
cagraBuildConfig(int32_t device, size_t graphDegree, int64_t numVectors);

/// Returns true if every level-0 neighbor slot of 'graph' holds an edge. A
/// graph built by HNSW insertion on the CPU can leave slots empty, which FAISS
/// copies to the GPU as edges to vector 0xFFFFFFFF, so such a graph searches
/// on the CPU.
bool isFullCagraGraph(const faiss::IndexHNSWCagra& graph);

/// Sets the CAGRA search algorithm in 'params', whose itopk_size and sel are
/// set, for a graph of 'graphDegree' over 'numVectors' vectors. Returns false
/// if the search could overflow cuVS's visited-node table with FAISS's default
/// search width, iterations, and hash fill rate.
bool configureCagraSearch(
    size_t graphDegree,
    size_t numVectors,
    faiss::gpu::SearchParametersCagra& params);

/// Returns a copy of 'cpuIndex' on 'device' that cuVS searches. Copies IVF-Flat
/// and IVF-SQ indexes, IndexHNSWCagra graphs, and ID maps over them without
/// leaking a partial copy when one throws. Other types go through the FAISS
/// GPU cloner.
std::unique_ptr<faiss::Index> cloneCuvsIndex(
    faiss::gpu::GpuResourcesProvider& resources,
    int32_t device,
    const faiss::Index& cpuIndex);

} // namespace facebook::velox::common::vectorindex
