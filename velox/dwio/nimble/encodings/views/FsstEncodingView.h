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

#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>
#include <folly/synchronization/CallOnce.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "velox/buffer/Buffer.h"
#include "velox/dwio/nimble/encodings/FsstEncoding.h"
#include "velox/dwio/nimble/encodings/views/EncodingView.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"

namespace facebook::nimble {

namespace detail {
class BulkStringDecoder;
} // namespace detail

/// A random-access FSST view that decodes strings lazily in cached chunks.
///
/// FSST's native decoder already unrolls four codes and uses wide symbol
/// stores. Chunking amortizes view bookkeeping without forcing callers to
/// materialize the whole stream, and cached chunks keep returned string_views
/// stable.
///
/// A cached view decodes a chunk only once reads have asked for enough of its
/// rows. Until then it decodes just the rows that reads ask for, so a sparse
/// read, such as a take of a few rows of each chunk, costs its own rows and
/// not whole chunks.
///
/// A read that asks for enough rows of several chunks to decode them decodes
/// them into one buffer, which they share. A read of every row of a view, such
/// as a scan, then allocates one buffer, and a caller that holds the buffers of
/// the strings it read, instead of copying them, frees one. Cached views that
/// share Encoding::Options::decodedStringBuffers, such as the views of the
/// chunks of one stream, decode into its buffers instead, so that reads of
/// every row of the views fill a few buffers.
///
/// A read given an addStringBuffer, such as a scan whose caller holds the
/// buffers of the strings it reads instead of copying them, neither takes nor
/// leaves strings among the strings decoded alone, which can lie in the view
/// itself. It takes the rows of decoded chunks from them, decodes every other
/// row straight into its output, in a region of its own, which fills the rest
/// of a buffer and then new buffers, and passes the buffers of those chunks
/// and of the region, each once. A read of ranges takes rows only from the
/// chunks that are decoded already, and neither decodes nor caches a chunk, so
/// that what it keeps does not depend on earlier reads. A read of indices
/// decides for each run of indices in one chunk, as readPhysicalAt() does. A
/// read caches none of the rows it decodes into its region, so a read of the
/// same rows decodes them again, and a read of more indices than the view has
/// rows, such as the reads of the alphabet of a Dictionary, decodes each row
/// that they ask for once. Without Encoding::Options::decodedStringBuffers, a
/// decode sizes its buffer to exactly the bytes that its strings decode to.
///
/// A read holds a lock of the view while it decodes rows alone, so concurrent
/// reads of one view decode such rows one read at a time. Views that share
/// Encoding::Options::decodedStringBuffers must not be read at once, since its
/// buffers are not thread-safe.
class FsstEncodingView final : public TypedEncodingView<std::string_view> {
 public:
  using TypedEncodingView<std::string_view>::read;

  FsstEncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options);

  /// Reads selected rows. Given an `addStringBuffer`, takes the rows of the
  /// chunks that a cached view decodes for them from those chunks, as
  /// readPhysicalAt() decides, and decodes the other rows into a region of the
  /// read with decodeRows(). Reads more indices than the view has rows with
  /// decodeDistinctRows().
  uint32_t read(
      std::span<const uint32_t> indices,
      const std::function<void(uint32_t)>& setNull,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const final;

  /// Reads ordered, disjoint row ranges. A cached view first counts the rows
  /// that the ranges ask for in each chunk, so that it decides once for all of
  /// them whether to decode the chunk. Given an `addStringBuffer`, a cached
  /// view takes the rows of the chunks that are decoded already from them and
  /// decodes the others with decodeRanges() instead, and decodes no chunk, and
  /// other views decode every row with decodeRows().
  uint32_t read(
      std::span<const RowRange> ranges,
      const std::function<void(uint32_t)>& setNull,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      void* output) const final;

 private:
  static constexpr uint32_t kRowsPerChunk = 1'024;

  // A cached view decodes a chunk once reads have asked for this many of its
  // rows, or proportionally fewer of a last chunk with fewer rows. Until then,
  // it decodes each row that a read asks for alone. A row decoded alone costs
  // a little less than its share of a chunk decode, so decoding the chunk does
  // not pay off in the read that triggers it. It pays off in later reads of
  // the chunk's rows, which read them without the exclusive lock and the map
  // lookup that rows decoded alone take on every read.
  //
  // TODO: Retune with a benchmark that reads the same rows more than once.
  static constexpr uint32_t kMinRowsToDecodeChunk = kRowsPerChunk / 4;

  // decodeRanges() decodes rows with the decoded lengths, which it reads for
  // every row of the view, only if its ranges hold at least one over this many
  // of the view's rows, or if an earlier read has read them. A view of a take
  // is new for each take.
  //
  // TODO: Retune with a benchmark.
  static constexpr uint32_t kMinRowsFractionForDecodedLengths = 8;

  // Limits the bytes that one decode call of decodeRanges() takes to this many,
  // unless one row has more, as FsstEncoding does. A call takes one room of the
  // shared buffers, so this keeps a room far below
  // DecodedStringBuffers::kMaxBufferBytes, and a string over the limit alone in
  // its room.
  static constexpr size_t kMaxBytesPerDecode = 64 * 1'024;
  static constexpr size_t kMaxSymbolLength = 8;

  struct DecodedChunk;
  class DecodedStrings;

  // The rows that one decode call of decodeRanges() takes.
  struct DecodeGroup {
    // The row after the last row of the group.
    uint32_t endRow;

    // The bytes that the strings of the group decode to.
    size_t numDecodedBytes;
  };

  std::string_view readTypedAt(uint32_t index) const final;

  // Reads a contiguous row range from the decoded chunk cache, or row by row
  // from a chunk that chunkForRead() leaves undecoded.
  void readPhysical(uint32_t offset, uint32_t length, std::string_view* output)
      const final;

  // Reads arbitrary row indices while reusing the most recently accessed chunk,
  // or row by row from a chunk that chunkForRead() leaves undecoded.
  void readPhysicalAt(
      std::span<const uint32_t> indices,
      std::string_view* output) const final;

  // Reads the compressed length of every row and keeps the compressed offset of
  // every row, so that reads decode chunks of rows. Checks every length against
  // the blob. A cached view does this once, in its first read, so a view that
  // no read uses costs nothing, and the lengths of a cached view fail in its
  // first read, not when the view is created.
  void ensureCompressedLengths() const;

  // Reads the decoded length of every row, once, in the first decode of a
  // chunk.
  void ensureDecodedLengths() const;

  // Validates the decoded length of each of the rows 'firstRow' to 'endRow' of
  // a cached view against the compressed length of its row, with
  // FsstEncoding::validateDecodedLength(), and returns the number of decoded
  // bytes of the rows. The view must have read its decoded lengths.
  size_t getDecodedLengths(uint32_t firstRow, uint32_t endRow) const;

  // Returns the group of rows from 'firstRow' to before 'endRow' of a cached
  // view that one decode call takes: at most kMaxBytesPerDecode bytes. The
  // first row always joins, so a row over the byte limit stands alone.
  // Validates the decoded length of each row of the group like
  // getDecodedLengths(). 'firstRow' must be less than 'endRow', and the view
  // must have read its decoded lengths.
  DecodeGroup nextDecodeGroup(uint32_t firstRow, uint32_t endRow) const;

  // Keeps the lengths stream as a view and decodes only the strings that reads
  // ask for, which skips the validation of every length that a cached view
  // performs.
  void initializeUncached(std::string_view encodedLengths);

  // Returns whether the view holds the compressed offset of every row and
  // decodes chunks of rows.
  bool cachesDecodedChunks() const {
    return this->options_.cacheEncodingView;
  }

  static std::string_view valueAt(
      const DecodedChunk& chunk,
      uint32_t rowInChunk);

  // Returns the compressed bytes of the string of 'row' of a cached view.
  std::string_view compressedValue(uint32_t row) const {
    return {
        blob_.data() + compressedOffsets_[row],
        compressedOffsets_[row + 1] - compressedOffsets_[row]};
  }

  // Returns the bytes that the strings of the rows from 'startRow' up to
  // 'endRow' of a cached view decode to, a pass over their compressed bytes.
  // A decode without the options' decodedStringBuffers reserves that many
  // bytes before it decodes the rows, so that its buffer holds no more than
  // their strings take.
  size_t decodedBytes(uint32_t startRow, uint32_t endRow) const;

  // Returns the compressed bytes of the strings of the rows 'firstRow' to
  // 'endRow' of a cached view, one after another.
  std::string_view compressedValues(uint32_t firstRow, uint32_t endRow) const {
    return {
        blob_.data() + compressedOffsets_[firstRow],
        compressedOffsets_[endRow] - compressedOffsets_[firstRow]};
  }

  // Decodes the string of 'row' alone from its compressed bytes, which start
  // at 'compressedBegin', for a read without cacheEncodingView or a read of a
  // cached view that leaves the row's chunk undecoded. Keeps the string in
  // 'strings' for the lifetime of the view, and returns it again when a row is
  // read again. A view without cacheEncodingView first checks the compressed
  // length against the blob, which a cached view checks for every row when it
  // is created.
  std::string_view decodeValue(
      uint32_t row,
      uint64_t compressedBegin,
      uint32_t compressedSize,
      DecodedStrings& strings) const;

  // Decodes the strings of 'rows' of a cached view alone with decodeValue(),
  // from the compressed offsets of the rows, under one lock of
  // decodedStrings_. 'rows' must not be empty.
  void decodeRows(std::span<const uint32_t> rows, std::string_view* output)
      const;

  // Returns the index of the chunk that holds 'row'.
  static uint32_t rowChunk(uint32_t row) {
    return row / kRowsPerChunk;
  }

  // Returns the number of rows in a chunk: kRowsPerChunk, or fewer for the
  // last chunk.
  uint32_t chunkRows(uint32_t chunkIndex) const;

  // Returns the rows that reads must ask for of a chunk before a cached view
  // decodes it: kMinRowsToDecodeChunk, or proportionally fewer for a last
  // chunk with fewer rows.
  uint32_t minRowsToDecodeChunk(uint32_t chunkIndex) const;

  // Returns the decoded chunk for a read of 'numRows' of its rows. Decodes the
  // chunk and caches it for later reads once reads, this one included, have
  // asked for kMinRowsToDecodeChunk of its rows. Returns nullptr while they
  // have asked for fewer, and the read then decodes its rows itself: alone, or
  // into its region when it is given an addStringBuffer.
  std::shared_ptr<const DecodedChunk> chunkForRead(
      uint32_t chunkIndex,
      uint32_t numRows) const;

  // Prepares the chunks of a read for chunkForRead(): decodes into one buffer,
  // and caches, the chunks that the read asks for at least
  // minRowsToDecodeChunk() rows of and that are not decoded yet, when there
  // are several. The read asks for 'numChunkRows[i]' rows of chunk
  // 'chunkIndex' + i. chunkForRead() then returns these chunks, and decodes a
  // single such chunk on its own.
  void prepareChunks(
      uint32_t chunkIndex,
      std::span<const uint32_t> numChunkRows) const;

  // Returns a decoder of the strings of this view that takes rooms of the
  // options' decodedStringBuffers when they are set, and buffers of its own
  // of exactly the room reserved otherwise, and passes each buffer that holds
  // strings to 'addBuffer', which must outlive the decoder.
  detail::BulkStringDecoder makeBulkStringDecoder(
      const std::function<void(velox::BufferPtr)>& addBuffer) const;

  // Reserves in 'stringDecoder' room for every string of the chunks
  // 'chunkIndices', of 'numCompressedBytes' compressed bytes: the most bytes
  // that they can decode to when it shares buffers and that fits a room of
  // them, which give the bytes that they do not take to later rooms, and else
  // exactly the bytes that they decode to, which takes a pass over their
  // compressed bytes.
  void reserveDecodeBuffer(
      std::span<const uint32_t> chunkIndices,
      size_t numCompressedBytes,
      detail::BulkStringDecoder& stringDecoder) const;

  // Decodes the chunks 'chunkIndices' into one region, which they share, and
  // builds the offsets of each into it. chunkForRead() decodes one chunk with
  // it, and prepareChunks() several. Reserves room for all their strings
  // first, so that the region never moves: exactly the bytes that they decode
  // to when the encoding has decoded lengths, and else with
  // reserveDecodeBuffer(). 'chunkIndices' must not be empty.
  std::vector<std::shared_ptr<DecodedChunk>> decodeChunks(
      std::span<const uint32_t> chunkIndices) const;

  // Reserves in 'stringDecoder', unless it shares buffers, the bytes that the
  // strings of the rows of 'ranges' decode to, but for the rows of the chunks
  // that 'chunks' holds. 'chunks' is as decodeRanges() takes it: empty, or the
  // chunk or null for each chunk from the first that the ranges span.
  void reserveDecodeBuffer(
      std::span<const RowRange> ranges,
      std::span<const std::shared_ptr<const DecodedChunk>> chunks,
      detail::BulkStringDecoder& stringDecoder) const;

  // Reads the rows of 'ranges' of a cached view for a read given an
  // addStringBuffer. Takes the rows of each chunk that 'chunks' holds from
  // it, and decodes every other row straight into 'output', in a region of
  // buffers from makeBulkStringDecoder(), and caches nothing. The rows of a
  // range in one chunk are decoded in groups, one call for each group of
  // nextDecodeGroup(), when the encoding has decoded lengths and the ranges
  // hold enough rows of the view to read them, and one string at a time
  // otherwise. 'chunks' is empty, or holds the decoded chunk or null for each
  // chunk from the first that the ranges span. Passes the buffers of the chunks
  // it read from and of the region that hold its strings to 'addStringBuffer',
  // each once. Without shared buffers, reserves exactly the bytes that its
  // strings decode to first. 'ranges' must be checked and not empty.
  void decodeRanges(
      std::span<const RowRange> ranges,
      std::span<const std::shared_ptr<const DecodedChunk>> chunks,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::string_view* output) const;

  // Reserves in 'stringDecoder', unless it shares buffers, the bytes that the
  // strings of the rows 'indices' decode to, but for the runs of indices whose
  // chunk 'runChunks' holds. Run 'i' ends at 'runEnds[i]', and starts where
  // the run before it ends.
  void reserveDecodeBuffer(
      std::span<const uint32_t> indices,
      std::span<const size_t> runEnds,
      std::span<const DecodedChunk* const> runChunks,
      detail::BulkStringDecoder& stringDecoder) const;

  // Does what decodeRanges() does for the rows 'indices' of a cached view, in
  // any order. Takes the rows of each run of indices in one chunk from the
  // chunk when chunkForRead() returns it for the run, as readPhysicalAt()
  // does. 'indices' must be checked and not empty.
  void decodeRows(
      std::span<const uint32_t> indices,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::string_view* output) const;

  // Reserves in 'stringDecoder', unless it shares buffers, the bytes that the
  // strings of 'sizes[i]' compressed bytes at 'offsets[i]' in the blob decode
  // to.
  void reserveDecodeBuffer(
      std::span<const uint64_t> offsets,
      std::span<const uint32_t> sizes,
      detail::BulkStringDecoder& stringDecoder) const;

  // Decodes the string of each row of a read of a view without
  // cacheEncodingView that is given an addStringBuffer straight into
  // 'output', in a region of buffers, from its compressed bytes, which start
  // at 'offsets[i]' in the blob and take 'sizes[i]' bytes. Checks each string
  // against the blob, as decodeValue() does. Passes the buffers of the region
  // that hold its strings to 'addStringBuffer'. Without shared buffers,
  // reserves exactly the bytes that its strings decode to first.
  void decodeRows(
      std::span<const uint64_t> offsets,
      std::span<const uint32_t> sizes,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::string_view* output) const;

  // Reads 'indices', more of them than the view has rows, for a read given an
  // addStringBuffer: reads each row that they ask for once, then gathers, so
  // that a row that they repeat, such as an entry of the alphabet of a
  // Dictionary, decodes once rather than once for each index. 'indices' must
  // be checked. Takes no setNull, since an FSST view holds no nulls.
  void decodeDistinctRows(
      std::span<const uint32_t> indices,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::string_view* output) const;

  // Imported FSST symbol table used to decode every chunk in this view.
  fsst_decoder_t decoder_{};

  // Compressed string payload, either borrowed from input or pool-owned.
  std::string_view blob_;

  // The nested encodings of the compressed and of the decoded lengths. Both are
  // empty for a view without caching, and the decoded lengths are empty for an
  // encoding without them, which decodeChunks() decodes one string at a time.
  // Neither is read when the view is created, and a take that reads few rows of
  // each chunk decodes no chunk, so it would pay for the decoded lengths of
  // every row.
  std::string_view encodedLengths_;
  std::string_view encodedDecodedLengths_;

  // Set by ensureCompressedLengths(), which every read of a cached view calls
  // first.
  mutable folly::once_flag compressedLengthsRead_;

  // Prefix sums mapping row indices to byte offsets in blob_. Read once, under
  // compressedLengthsRead_.
  mutable std::vector<size_t> compressedOffsets_;

  // Set by ensureDecodedLengths(), which the first decodeChunks() of an
  // encoding with decoded lengths calls.
  mutable folly::once_flag decodedLengthsRead_;

  // The decoded length of each row, which lets decodeChunks() reserve the bytes
  // of the strings of chunks exactly and decode each chunk with one call. Read
  // once, under decodedLengthsRead_.
  mutable std::vector<uint32_t> decodedLengths_;

  // TODO: Limit the number of chunks cached by each FSST view.
  // Lazily decoded chunks indexed by chunk number and shared across readers.
  mutable folly::Synchronized<std::vector<std::shared_ptr<const DecodedChunk>>>
      decodedChunks_;

  // Counts, for each chunk, the rows that reads asked for while the chunk was
  // not decoded, which they decoded themselves. Set only for cached views,
  // under compressedLengthsRead_.
  mutable std::unique_ptr<std::atomic_uint32_t[]> rowsReadAlone_;

  // Reads the compressed length of one row at a time. Set only for single
  // access, which keeps no offsets and no chunks.
  std::unique_ptr<TypedEncodingView<uint32_t>> lengths_;

  // TODO: Free the strings of a chunk's rows read alone once the chunk is
  // decoded, at a point where callers hold no views of them. Callers such as
  // MainlyConstant hold them across reads, so the view cannot tell when on its
  // own. Until then, a cached view keeps fewer than kMinRowsToDecodeChunk of
  // them for each chunk besides the decoded chunk.
  // The strings that decodeValue() decoded, one for each row read alone. Keeps
  // them until the view is destroyed, so that returned views stay valid, and a
  // row read again decodes nothing.
  //
  // Not thread-safe. The view keeps it in folly::Synchronized. A read locks it
  // once for each batch of rows that it decodes alone: the rows of each chunk
  // for a cached view, and the rows of each call for a view without caching.
  class DecodedStrings {
   public:
    DecodedStrings() = default;

    ~DecodedStrings() = default;

    // Returned strings point into 'firstBlock_', so it must not move.
    DecodedStrings(const DecodedStrings&) = delete;
    DecodedStrings& operator=(const DecodedStrings&) = delete;
    DecodedStrings(DecodedStrings&&) = delete;
    DecodedStrings& operator=(DecodedStrings&&) = delete;

    // Returns the string of 'row', or nothing if no read has decoded it.
    std::optional<std::string_view> find(uint32_t row) const;

    // Returns where the next string can take up to 'maxSize' bytes. Allocates
    // a block from 'pool' when the last block has less room. Takes the pool
    // for each call so that the view's folly::Synchronized default-constructs
    // this object, which must not move.
    char* reserve(size_t maxSize, velox::memory::MemoryPool* pool);

    // Keeps the first 'size' bytes of the space that the last reserve()
    // returned as the string of 'row', and returns the string.
    std::string_view add(uint32_t row, size_t size);

   private:
    // Bytes of 'firstBlock_': the strings of a read of a few rows of the view,
    // such as a take of a few rows of each stripe.
    static constexpr size_t kFirstBlockSize{1 << 10};

    // Bytes of each block from the pool, unless one string needs more: about
    // what a cached view decodes alone of a chunk before it decodes the chunk.
    static constexpr size_t kBlockSize{16 << 10};

    // Maps a row to its string in 'firstBlock_' or 'blocks_'.
    folly::F14FastMap<uint32_t, std::string_view> strings_;
    // Holds the first strings, so that a view that decodes a few rows alone
    // allocates nothing from the pool, which costs more than their decoding.
    std::array<char, kFirstBlockSize> firstBlock_{};
    // Hold the strings that come after 'firstBlock_' is full, one after
    // another, and never move them.
    std::vector<velox::BufferPtr> blocks_;
    // The first byte of the last block that no string holds.
    char* free_{firstBlock_.data()};
    // The bytes from 'free_' to the end of the last block.
    size_t freeBytes_{kFirstBlockSize};
  };
  mutable folly::Synchronized<DecodedStrings> decodedStrings_;
};

} // namespace facebook::nimble
