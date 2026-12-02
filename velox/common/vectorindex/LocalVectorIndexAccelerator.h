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

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "velox/common/vectorindex/Embeddings.h"
#include "velox/common/vectorindex/VectorIndexKind.h"

namespace faiss {
struct Index;
} // namespace faiss

namespace facebook::velox::common::vectorindex {

/// Runs the work of FAISS local indexes (see FaissLocalVectorIndex) on a
/// device such as a GPU. A local index keeps its bytes in the FAISS
/// serialization either way, so a plan reads and writes the same intermediate
/// results with or without an accelerator. A query that runs its local indexes
/// on a device sets an accelerator on its QueryCtx under kRegistryKey; its
/// vector search joins and vector_index_build pass it to FaissLocalVectorIndex,
/// which uses the FAISS CPU index for the work the accelerator declines.
class LocalVectorIndexAccelerator {
 public:
  /// The key of the query's accelerator on its QueryCtx. A query without one
  /// does all the work of its local indexes on the CPU.
  static constexpr std::string_view kRegistryKey{"localVectorIndexAccelerator"};

  /// A copy of a local index on the device.
  class Index {
   public:
    virtual ~Index() = default;

    /// Searches as LocalVectorIndex::search() does, with the same arguments
    /// and results. Returns false to have the CPU index search instead, which
    /// overwrites anything this wrote to 'ids' and 'scores'.
    virtual bool search(
        const Embeddings& queries,
        int64_t k,
        std::span<int64_t> ids,
        std::span<float> scores) const = 0;
  };

  virtual ~LocalVectorIndexAccelerator() = default;

  /// Returns a device copy of 'index', a local index of 'kind' read from its
  /// bytes with its search settings applied, or null to search 'index' on the
  /// CPU. The copy may refer to 'index', which outlives it.
  virtual std::unique_ptr<Index> load(
      VectorIndexKind kind,
      const faiss::Index& index) const = 0;

  /// Trains 'index', an empty local index of 'kind' as
  /// FaissLocalVectorIndex::build() makes it, on 'embeddings', then adds them
  /// with 'ids'. Returns false, leaving 'index' empty, to have build() train
  /// and fill it on the CPU. A device build need not give the same bytes as
  /// the CPU build, nor the same bytes on every run.
  virtual bool build(
      VectorIndexKind kind,
      faiss::Index& index,
      const Embeddings& embeddings,
      std::span<const int64_t> ids) const = 0;
};

} // namespace facebook::velox::common::vectorindex
