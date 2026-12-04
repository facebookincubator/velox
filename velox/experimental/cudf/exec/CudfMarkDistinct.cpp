/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CudfMarkDistinct.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <cuda_runtime_api.h>

#include <folly/ScopeGuard.h>

#include <functional>

namespace facebook::velox::cudf_velox {

CudfMarkDistinct::CudfMarkDistinct(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::MarkDistinctNode>& planNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          planNode->outputType(),
          planNode->id(),
          "CudfMarkDistinct",
          nvtx3::rgb{255, 165, 0}, // Orange
          NvtxMethodFlag::kAddInput | NvtxMethodFlag::kGetOutput,
          std::nullopt,
          planNode),
      cudaEvent_(std::make_unique<CudaEvent>(cudaEventDisableTiming)) {
  const auto& inputType = planNode->sources()[0]->outputType();
  for (const auto& key : planNode->distinctKeys()) {
    auto idx = inputType->getChildIdx(key->name());
    distinctKeyIndices_.push_back(static_cast<cudf::size_type>(idx));
  }
}

void CudfMarkDistinct::doAddInput(RowVectorPtr input) {
  VELOX_CHECK_NULL(input_);
  input_ = std::move(input);
}

void CudfMarkDistinct::doClose() {
  // seenFilter_ references seenKeys_. State reads are ordered back onto
  // seenStateStream_ in doGetOutput(), so stream-ordered destruction is safe.
  seenFilter_.reset();
  seenKeys_.reset();
  seenStateStream_.reset();
  cudaEvent_.reset();
  Operator::close();
}

RowVectorPtr CudfMarkDistinct::doGetOutput() {
  if (input_ == nullptr) {
    return nullptr;
  }

  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
  VELOX_CHECK_NOT_NULL(cudfInput, "CudfMarkDistinct expects CudfVector input");

  auto stream = cudfInput->stream();
  auto outputMr = get_output_mr();
  auto tempMr = get_temp_mr();
  auto tableView = cudfInput->getTableView();
  auto numRows = static_cast<cudf::size_type>(tableView.num_rows());

  if (numRows == 0) {
    input_ = nullptr;
    return nullptr;
  }

  // Extract key columns from the input batch.
  auto batchKeys = tableView.select(distinctKeyIndices_);

  // Create marker column (all false initially).
  cudf::numeric_scalar<bool> falseScalar(
      false, true, stream, cudf::memory_resources{tempMr, tempMr});
  auto markerCol = cudf::make_column_from_scalar(
      falseScalar, numRows, stream, cudf::memory_resources{outputMr, tempMr});

  // Find first occurrences within this batch (returns a column of indices).
  auto batchDistinctIdxCol = cudf::distinct_indices(
      batchKeys,
      cudf::duplicate_keep_option::KEEP_FIRST,
      cudf::null_equality::EQUAL,
      cudf::nan_equality::ALL_EQUAL,
      stream,
      cudf::memory_resources{tempMr, tempMr});

  // column_view used to pass indices to gather/scatter.
  std::unique_ptr<cudf::column> newRowIndicesCol;

  if (seenFilter_ == nullptr) {
    // First batch: all first-occurrence rows are new.
    newRowIndicesCol = std::move(batchDistinctIdxCol);

    // Initialize seenKeys_ by gathering the unique key rows using the indices
    // we already computed.
    seenKeys_ = cudf::gather(
        batchKeys,
        newRowIndicesCol->view(),
        cudf::out_of_bounds_policy::DONT_CHECK,
        stream,
        cudf::memory_resources{tempMr, tempMr});
    seenFilter_ = std::make_unique<cudf::filtered_join>(
        seenKeys_->view(), cudf::null_equality::EQUAL, stream, tempMr);
    seenStateStream_ = stream;

  } else {
    VELOX_CHECK(seenStateStream_.has_value());
    // cuDF compares raw values, so a key whose cuDF type differs from the
    // state's, such as a TIMESTAMP in another unit, would match wrong keys.
    VELOX_CHECK(
        cudf::have_same_types(seenKeys_->view(), batchKeys),
        "Distinct keys have different cuDF types than in earlier batches, "
        "such as TIMESTAMP columns in different units");
    const auto stateStream = seenStateStream_.value();
    const std::vector<cuda::stream_ref> stateStreams{stateStream};
    cudf::detail::join_streams(stateStreams, stream);
    // Finish pending reads of the old state on 'stream' before unwinding, so
    // doClose() does not free state buffers on their own stream while in use.
    SCOPE_FAIL {
      const auto err = cudaStreamSynchronize(stream.get());
      if (err != cudaSuccess) {
        LOG(ERROR) << "Failed to synchronize stream while unwinding "
                      "CudfMarkDistinct: "
                   << cudaGetErrorString(err);
      }
    };

    // Subsequent batch: probe the persistent filter — no hash table rebuild.

    // Gather the unique keys from this batch.
    auto uniqueBatchKeys = cudf::gather(
        batchKeys,
        batchDistinctIdxCol->view(),
        cudf::out_of_bounds_policy::DONT_CHECK,
        stream,
        cudf::memory_resources{tempMr, tempMr});

    // Anti-join against the persistent seenFilter_ to find new keys.
    auto newKeyLocalIndices = seenFilter_->anti_join(
        uniqueBatchKeys->view(),
        stream,
        cudf::memory_resources{tempMr, tempMr});
    auto [updatedSeenKeys, remappedCol] = std::invoke(
        [&]() -> std::pair<
                  std::unique_ptr<cudf::table>,
                  std::unique_ptr<cudf::table>> {
          if (newKeyLocalIndices->is_empty()) {
            return {nullptr, nullptr};
          }

          // Map local indices back to original batch row indices via gather.
          // Wrap device_uvector as column_view (same pattern as CudfHashJoin).
          auto localSpan =
              cudf::device_span<cudf::size_type const>{*newKeyLocalIndices};
          auto localCol = cudf::column_view{localSpan};
          auto remappedCol = cudf::gather(
              cudf::table_view{{batchDistinctIdxCol->view()}},
              localCol,
              cudf::out_of_bounds_policy::DONT_CHECK,
              stream,
              cudf::memory_resources{tempMr, tempMr});

          // Append only the new unique keys to seenKeys_ and rebuild the
          // filter.
          auto newKeys = cudf::gather(
              uniqueBatchKeys->view(),
              localCol,
              cudf::out_of_bounds_policy::DONT_CHECK,
              stream,
              cudf::memory_resources{tempMr, tempMr});

          // Append new keys and rebuild the filter. This concatenates all seen
          // keys on every batch that introduces new keys, which is O(D) per
          // such batch. An amortized-doubling scheme (accumulate in a pending
          // table, consolidate when it reaches the size of seenKeys_) would
          // reduce total copy work to O(D), but that pattern does not yet exist
          // in this codebase.
          // CudfHashAggregation::computePartialGroupbyStreaming and
          // computePartialDistinctStreaming use the same unconditional
          // concatenate-per-batch idiom.
          std::vector<cudf::table_view> seenPlusNew = {
              seenKeys_->view(), newKeys->view()};
          return {
              cudf::concatenate(
                  seenPlusNew, stream, cudf::memory_resources{tempMr, tempMr}),
              std::move(remappedCol)};
        });

    if (remappedCol) {
      newRowIndicesCol = std::move(remappedCol->release()[0]);
    }

    // Make the old state stream wait until its last use on this stream before
    // the old state can be destroyed or used by another input stream.
    streamsWaitForStream(*cudaEvent_, stateStreams, stream);

    if (updatedSeenKeys) {
      auto updatedSeenFilter = std::make_unique<cudf::filtered_join>(
          updatedSeenKeys->view(), cudf::null_equality::EQUAL, stream, tempMr);
      seenFilter_ = std::move(updatedSeenFilter);
      seenKeys_ = std::move(updatedSeenKeys);
      seenStateStream_ = stream;
    }
  }

  // Scatter TRUE at new row positions.
  if (newRowIndicesCol && newRowIndicesCol->size() > 0) {
    cudf::numeric_scalar<bool> trueScalar(
        true, true, stream, cudf::memory_resources{tempMr, tempMr});
    std::vector<std::reference_wrapper<const cudf::scalar>> sources = {
        trueScalar};
    cudf::table_view markerTableView({markerCol->view()});
    auto scatteredTable = cudf::scatter(
        sources,
        newRowIndicesCol->view(),
        markerTableView,
        stream,
        cudf::memory_resources{outputMr, tempMr});
    markerCol = std::move(scatteredTable->release()[0]);
  }

  // Append marker column to output.
  auto pool = cudfInput->pool();
  auto size = cudfInput->size();
  auto columns = cudfInput->release()->release();
  columns.push_back(std::move(markerCol));
  cudfInput.reset();
  input_ = nullptr;
  return std::make_shared<CudfVector>(
      pool,
      outputType_,
      size,
      std::make_unique<cudf::table>(std::move(columns)),
      stream);
}

} // namespace facebook::velox::cudf_velox
