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

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "velox/dwio/nimble/index/ChunkStatsGroup.h"
#include "velox/dwio/nimble/selective/ReaderBase.h"

namespace facebook::nimble {

/// Serves one stripe's streams from bytes that are already in memory, such as
/// the projected streams NimbleIndexProjector loads for a stripe. Column
/// readers built on it decode straight from those bytes.
///
/// Holds views only, so the stream bytes and the file stream ids must outlive
/// this object. Lazy column I/O is unsupported because every stream is already
/// loaded. Shared dictionaries are unsupported because their alphabet streams
/// are not among the supplied streams.
class LoadedStripeStreams final : public StripeStreamSource {
 public:
  /// 'streams' holds the bytes of each stream at its stream id. An empty view,
  /// or an id past the end, is an absent stream. When 'chunkStats' is not
  /// null, it supplies chunk indexes for stripe 'stripe' of the file, and
  /// 'fileStreamIds' maps each stream id to the file stream id that keys them.
  /// Pass a null 'chunkStats' and an empty 'fileStreamIds' to read without
  /// chunk indexes.
  LoadedStripeStreams(
      std::span<const std::string_view> streams,
      uint32_t stripe,
      std::shared_ptr<const index::ChunkStatsGroup> chunkStats,
      std::span<const uint32_t> fileStreamIds);

  bool hasStream(int streamId) const override;

  /// Returns an input over the stream's bytes without copying them.
  /// 'lazyColumnIo' must be false.
  std::unique_ptr<velox::dwio::common::SeekableInputStream> enqueue(
      int streamId,
      bool lazyColumnIo) override;

  std::shared_ptr<index::StreamIndex> streamIndex(int streamId) const override;

  /// Returns nullptr because loaded streams carry no shared dictionary.
  DictionaryAlphabetLoader dictionaryAlphabetLoader(
      uint32_t valueStreamId) override;

  /// Throws because every stream is already loaded.
  LazyInput* createLazyInput() override;

  /// Does nothing because there is no lazy input to load.
  void loadLazyInput() override;

 private:
  // Returns the bytes of 'streamId', or an empty view when it is absent.
  std::string_view stream(int streamId) const;

  // Bytes of each stream at its stream id.
  const std::span<const std::string_view> streams_;
  // Stripe of the file the streams come from, which keys 'chunkStats_'.
  const uint32_t stripe_;
  // Chunk statistics of the stripe's group, or null to read without chunk
  // indexes.
  const std::shared_ptr<const index::ChunkStatsGroup> chunkStats_;
  // File stream id of each stream id. Empty when 'chunkStats_' is null.
  const std::span<const uint32_t> fileStreamIds_;
};

} // namespace facebook::nimble
