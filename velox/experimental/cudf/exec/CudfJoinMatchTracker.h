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

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <memory>
#include <optional>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Tracks which rows of one join side have matched across join batches, as a
/// BOOL8 flag per row that is OR-accumulated by update() and merge().
class CudfJoinMatchTracker {
 public:
  /// Starts with all numRows rows unmatched. The flags are allocated from mr.
  CudfJoinMatchTracker(
      cudf::size_type numRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  /// Marks the rows present in matchedIndices as matched. The new flags are
  /// allocated from mr. Synchronizes stream before replacing the old flags,
  /// which may have been allocated on another stream.
  void update(
      cudf::column_view matchedIndices,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  /// Marks the rows matched in peer as matched, like update().
  void merge(
      const CudfJoinMatchTracker& peer,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  cudf::column_view flags() const {
    return flags_->view();
  }

  /// Moves the flags out of the tracker, which must not be used afterwards.
  std::unique_ptr<cudf::column> releaseFlags() {
    return std::move(flags_);
  }

  /// Returns the indices of the rows that matched at least once.
  std::unique_ptr<cudf::column> matchedIndices(
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  /// Returns the indices of the rows that never matched.
  std::unique_ptr<cudf::column> unmatchedIndices(
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  /// Returns a BOOL8 column of numRows rows where row i is true if i appears in
  /// matchedIndices. Duplicate indices are allowed.
  static std::unique_ptr<cudf::column> matchedFlags(
      cudf::column_view matchedIndices,
      cudf::size_type numRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  /// Returns a BOOL8 column of numRows false values.
  static std::unique_ptr<cudf::column> allFalseFlags(
      cudf::size_type numRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  /// Makes stream wait for the work submitted so far on each probe stream that
  /// is set. Does nothing if none is set. Call before merge() so that stream
  /// sees the peers' updates, which were made on their probe streams.
  static void joinPeerStreams(
      const std::vector<std::optional<cuda::stream_ref>>& probeStreams,
      cuda::stream_ref stream);

 private:
  void orFlags(
      cudf::column_view otherFlags,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  std::unique_ptr<cudf::column> flags_;
};

} // namespace facebook::velox::cudf_velox
