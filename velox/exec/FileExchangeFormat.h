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

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <folly/lang/Bits.h>

namespace facebook::velox::exec::file_exchange {

/// A run of whole pages of a partition file that a reader can read alone. A
/// sink with a chunk size starts a chunk at the first page boundary after
/// each that many bytes. A chunk ends where the next starts, the last at the
/// end of the file.
struct ExchangeChunk {
  uint64_t offset;
  /// The index in the file of the chunk's first page.
  uint64_t firstPage;
  /// CRC32C of the chunk's bytes.
  uint32_t checksum;

  bool operator==(const ExchangeChunk& other) const = default;
};

/// Selects part of the rows of a file, so that several readers of a
/// partition each read a disjoint part of it (velox batchwave
/// PartitionSubset). Parts 0 to numParts - 1 of either way are disjoint and
/// cover the file, and select the same rows on every read.
struct ExchangeRowSubset {
  enum class Way : uint8_t {
    /// Every row: only the row level below applies.
    kAll,
    /// Row r of page p is kept if (pageHash(p) + r) % numParts == part.
    kRow,
    /// The rows whose hash of 'keyChannels' from 'seed' % numParts == part.
    kHash2,
  };

  Way way{Way::kAll};
  int32_t numParts{1};
  int32_t part{0};
  /// Then, of the rows the above keeps, part 'rowPart' of 'numRowParts' by
  /// row.
  int32_t numRowParts{1};
  int32_t rowPart{0};
  std::vector<uint32_t> keyChannels;
  uint64_t seed{0};
  /// Identifies the file among those of the partition, e.g. a hash of its
  /// producer, so that the page hashes of different files differ.
  uint64_t fileHash{0};

  bool operator==(const ExchangeRowSubset& other) const = default;

  /// The hash of page 'pageIndex' of the file, for the row rule.
  uint64_t pageHash(uint64_t pageIndex) const;
};

/// Identifies one committed partition file in backend-private exchange
/// metadata.
struct ExchangeOutputFile {
  std::string path;
  uint64_t size;
  uint32_t checksum;
  /// The file's chunks, if its sink had a chunk size.
  std::vector<ExchangeChunk> chunks{};
  /// Set to read only chunks [first, second) of 'chunks'. Each chunk's
  /// checksum is checked.
  std::optional<std::pair<uint32_t, uint32_t>> chunkRange{};
  /// Set to read part of the rows.
  std::optional<ExchangeRowSubset> subset{};

  /// The offset of the end of chunk 'chunk'.
  uint64_t chunkEnd(size_t chunk) const {
    return chunk + 1 < chunks.size() ? chunks[chunk + 1].offset : size;
  }

  std::string serialize() const;

  static bool serialized(std::string_view value);

  static ExchangeOutputFile deserialize(std::string_view value);
};

// Each page is a big-endian payload size followed by that many payload bytes.
using PageSize = uint64_t;

inline PageSize encodePageSize(uint64_t size) {
  return folly::Endian::big(size);
}

inline uint64_t decodePageSize(PageSize size) {
  return folly::Endian::big(size);
}

} // namespace facebook::velox::exec::file_exchange
