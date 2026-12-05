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

#include "velox/experimental/cudf/exec/Utilities.h"

#include <cuda/stream>

#include <memory>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Tracks the streams on which a probe driver reads build-side data or its own
/// device state, so that it can host-wait for those reads before releasing
/// that data. Also makes each of those streams wait until the build data is
/// ready.
class CudfJoinReadTracker {
 public:
  /// Records the completion of a stream's reads when destroyed.
  class Read {
   public:
    Read(const Read&) = delete;
    Read& operator=(const Read&) = delete;

    ~Read() {
      tracker_.recordCompletion(stream_);
    }

   private:
    friend class CudfJoinReadTracker;

    Read(CudfJoinReadTracker& tracker, cuda::stream_ref stream)
        : tracker_(tracker), stream_(stream) {}

    CudfJoinReadTracker& tracker_;
    cuda::stream_ref stream_;
  };

  /// Sets the event the build recorded once its data was ready. See
  /// CudfJoinBuildResult::buildReadyEvent.
  void setBuildReadyEvent(std::shared_ptr<CudaEvent> buildReadyEvent);

  /// Makes stream wait until the build data is ready. Every stream that reads
  /// build-side data must wait, not only the first one.
  void waitForBuildReady(cuda::stream_ref stream) const;

  /// Starts reads on stream: registers it, makes it wait until the build data
  /// is ready and returns a guard that records the stream's completion once
  /// the reads have been submitted. Call before submitting the reads, so that
  /// creating the completion event cannot fail once work is in flight.
  /// Re-recording on a reused stream is sufficient because stream ordering
  /// makes the latest recording cover earlier batches.
  [[nodiscard]] Read beginRead(cuda::stream_ref stream);

  /// Host-waits for every stream's reads, then clears the tracker, including
  /// the build-ready event, so later calls do not wait again.
  void waitForCompletion();

 private:
  struct ReadStream {
    cuda::stream_ref stream;
    std::unique_ptr<CudaEvent> completion;
    // Registered but not yet recorded. Stays true if the build-ready wait or
    // the recording failed, in which case cleanup synchronizes the stream.
    bool pending{false};
  };

  ReadStream* findReadStream(cuda::stream_ref stream);

  void registerStream(cuda::stream_ref stream);

  void recordCompletion(cuda::stream_ref stream) noexcept;

  std::shared_ptr<CudaEvent> buildReadyEvent_;

  // One reusable completion event per stream this probe instance has read
  // shared or operator-owned state on. Streams are tracked independently so
  // probe batches on different pool streams can overlap; they only converge
  // in waitForCompletion(). Bounded by the global stream pool size, so a
  // linear search is sufficient.
  std::vector<ReadStream> readStreams_;
};

} // namespace facebook::velox::cudf_velox
