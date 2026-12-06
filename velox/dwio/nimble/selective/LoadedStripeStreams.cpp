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

#include "velox/dwio/nimble/selective/LoadedStripeStreams.h"

#include <utility>

#include "velox/dwio/common/SeekableInputStream.h"
#include "velox/dwio/nimble/common/Exceptions.h"

namespace facebook::nimble {

LoadedStripeStreams::LoadedStripeStreams(
    std::span<const std::string_view> streams,
    uint32_t stripe,
    std::shared_ptr<const index::ChunkStatsGroup> chunkStats,
    std::span<const uint32_t> fileStreamIds)
    : streams_{streams},
      stripe_{stripe},
      chunkStats_{std::move(chunkStats)},
      fileStreamIds_{fileStreamIds} {
  if (chunkStats_ != nullptr) {
    NIMBLE_USER_CHECK_EQ(
        fileStreamIds_.size(),
        streams_.size(),
        "Chunk indexes need a file stream id for every stream");
  }
}

bool LoadedStripeStreams::hasStream(int streamId) const {
  return !stream(streamId).empty();
}

std::unique_ptr<velox::dwio::common::SeekableInputStream>
LoadedStripeStreams::enqueue(int streamId, bool lazyColumnIo) {
  NIMBLE_USER_CHECK(!lazyColumnIo, "LoadedStripeStreams has no lazy input");
  const auto data = stream(streamId);
  if (data.empty()) {
    return nullptr;
  }
  return std::make_unique<velox::dwio::common::SeekableArrayInputStream>(
      data.data(), data.size());
}

std::shared_ptr<index::StreamIndex> LoadedStripeStreams::streamIndex(
    int streamId) const {
  if (chunkStats_ == nullptr) {
    return nullptr;
  }
  const auto data = stream(streamId);
  if (data.empty()) {
    return nullptr;
  }
  return chunkStats_->createStreamIndex(
      stripe_, fileStreamIds_[streamId], static_cast<uint32_t>(data.size()));
}

DictionaryAlphabetLoader LoadedStripeStreams::dictionaryAlphabetLoader(
    uint32_t /*valueStreamId*/) {
  return nullptr;
}

LazyInput* LoadedStripeStreams::createLazyInput() {
  NIMBLE_UNSUPPORTED("LoadedStripeStreams has no lazy input");
}

void LoadedStripeStreams::loadLazyInput() {}

std::string_view LoadedStripeStreams::stream(int streamId) const {
  NIMBLE_CHECK_GE(streamId, 0, "Stream id must not be negative");
  if (static_cast<size_t>(streamId) >= streams_.size()) {
    return {};
  }
  return streams_[streamId];
}

} // namespace facebook::nimble
