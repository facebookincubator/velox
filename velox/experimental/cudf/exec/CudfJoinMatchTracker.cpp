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
#include "velox/experimental/cudf/exec/CudfJoinIndices.h"
#include "velox/experimental/cudf/exec/CudfJoinMatchTracker.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>

namespace facebook::velox::cudf_velox {

CudfJoinMatchTracker::CudfJoinMatchTracker(
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr)
    : flags_(allFalseFlags(numRows, stream, mr)) {}

void CudfJoinMatchTracker::update(
    cudf::column_view matchedIndices,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto matchedInBatch =
      matchedFlags(matchedIndices, flags_->size(), stream, get_temp_mr());
  orFlags(matchedInBatch->view(), stream, mr);
}

void CudfJoinMatchTracker::merge(
    const CudfJoinMatchTracker& peer,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  orFlags(peer.flags(), stream, mr);
}

std::unique_ptr<cudf::column> CudfJoinMatchTracker::matchedIndices(
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  return CudfJoinIndices::fromMask(
      flags(), CudfJoinIndices::MaskType::kMatched, stream, mr);
}

std::unique_ptr<cudf::column> CudfJoinMatchTracker::unmatchedIndices(
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  return CudfJoinIndices::fromMask(
      flags(), CudfJoinIndices::MaskType::kUnmatched, stream, mr);
}

std::unique_ptr<cudf::column> CudfJoinMatchTracker::matchedFlags(
    cudf::column_view matchedIndices,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto rowIndices = CudfJoinIndices::sequence(numRows, stream, get_temp_mr());
  return cudf::contains(
      matchedIndices, rowIndices->view(), stream, withTempMr(mr));
}

std::unique_ptr<cudf::column> CudfJoinMatchTracker::allFalseFlags(
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto falseScalar =
      cudf::numeric_scalar<bool>(false, true, stream, withTempMr(mr));
  return cudf::make_column_from_scalar(
      falseScalar, numRows, stream, withTempMr(mr));
}

void CudfJoinMatchTracker::joinPeerStreams(
    const std::vector<std::optional<cuda::stream_ref>>& probeStreams,
    cuda::stream_ref stream) {
  std::vector<cuda::stream_ref> inputStreams;
  for (const auto& probeStream : probeStreams) {
    if (probeStream.has_value()) {
      inputStreams.push_back(probeStream.value());
    }
  }
  if (!inputStreams.empty()) {
    cudf::detail::join_streams(inputStreams, stream);
  }
}

void CudfJoinMatchTracker::orFlags(
    cudf::column_view otherFlags,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto updatedFlags = cudf::binary_operation(
      flags_->view(),
      otherFlags,
      cudf::binary_operator::BITWISE_OR,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      withTempMr(mr));
  // binary_operation is async on `stream`; the old column destructs via
  // cudaFreeAsync on its allocation stream (not `stream`), so the free
  // can race the kernel. Drain `stream` before the move-assign.
  stream.sync();
  flags_ = std::move(updatedFlags);
}

} // namespace facebook::velox::cudf_velox
