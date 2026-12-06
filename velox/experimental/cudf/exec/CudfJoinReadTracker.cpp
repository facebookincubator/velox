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

#include "velox/experimental/cudf/exec/CudfJoinReadTracker.h"

#include <algorithm>

namespace facebook::velox::cudf_velox {

CudfJoinReadTracker::ReadStream* CudfJoinReadTracker::findReadStream(
    cuda::stream_ref stream) {
  auto it = std::find_if(
      readStreams_.begin(), readStreams_.end(), [&](const ReadStream& rs) {
        return rs.stream.get() == stream.get();
      });
  return it == readStreams_.end() ? nullptr : &*it;
}

void CudfJoinReadTracker::registerStream(cuda::stream_ref stream) {
  auto* readStream = findReadStream(stream);
  if (readStream == nullptr) {
    readStream = &readStreams_.emplace_back(
        ReadStream{
            stream, std::make_unique<CudaEvent>(cudaEventDisableTiming)});
  }
  readStream->pending = true;
}

void CudfJoinReadTracker::recordCompletion(cuda::stream_ref stream) noexcept {
  auto* readStream = findReadStream(stream);
  if (readStream == nullptr) {
    return;
  }
  try {
    readStream->completion->recordFrom(stream);
    readStream->pending = false;
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to record cuDF join probe read completion; "
                 << "cleanup will synchronize the stream instead: " << e.what();
  }
}

void CudfJoinReadTracker::setBuildReadyEvent(
    std::shared_ptr<CudaEvent> buildReadyEvent) {
  buildReadyEvent_ = std::move(buildReadyEvent);
}

void CudfJoinReadTracker::waitForBuildReady(cuda::stream_ref stream) const {
  if (buildReadyEvent_ != nullptr) {
    buildReadyEvent_->waitOn(stream);
  }
}

CudfJoinReadTracker::Read CudfJoinReadTracker::beginRead(
    cuda::stream_ref stream) {
  registerStream(stream);
  waitForBuildReady(stream);
  return Read(*this, stream);
}

void CudfJoinReadTracker::waitForCompletion() {
  for (auto& readStream : readStreams_) {
    if (readStream.pending) {
      readStream.stream.sync();
    } else {
      readStream.completion->synchronize();
    }
  }
  readStreams_.clear();
  buildReadyEvent_.reset();
}

} // namespace facebook::velox::cudf_velox
