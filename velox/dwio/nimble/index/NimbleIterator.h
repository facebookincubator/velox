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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <folly/Executor.h>
#include <folly/io/IOBufQueue.h>

#include "velox/common/time/CpuWallTimer.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/RowRange.h"
#include "velox/serializers/KeyEncoder.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::memory {
class MemoryPool;
} // namespace facebook::velox::memory

namespace facebook::nimble {

class NimbleIndexProjector;

namespace index {
class KeyCursor;
} // namespace index

/// Iterates index-selected Nimble rows as output entries. Each iterator
/// exclusively owns its non-thread-safe projector and must be used by one
/// thread at a time.
class NimbleIterator {
 public:
  /// Decodes the rows of a stripe into output entries, a key and a value each,
  /// in key order, however many entries a row has. 'keyCursor' supplies one
  /// encoded cluster-index key per row of the stripe. The decoder writes the
  /// bytes of the entries into 'keyStorage' and 'valueStorage', and sets
  /// 'keys' and 'values', which view those storages, to the entries. The
  /// get iterator keeps 'rows' after the call and decodes the next rows into
  /// them when nothing else holds them. A scan releases 'rows' after this call.
  /// A decoder whose entries refer to 'rows' must hold them, for example with
  /// an IOBuf whose free function holds them. This also makes a get iterator
  /// decode the next rows into a new vector. reset() releases retained rows.
  /// A non-empty input must produce at least one entry.
  /// The iterator calls the decoder on the thread consuming the iterator.
  /// I/O prefetch does not call the decoder.
  using EntryDecoder = std::function<void(
      const velox::RowVectorPtr& rows,
      index::KeyCursor& keyCursor,
      folly::IOBufQueue& keyStorage,
      folly::IOBufQueue& valueStorage,
      std::vector<std::string_view>& keys,
      std::vector<std::string_view>& values)>;

  /// Controls stripe prefetch for an index iterator.
  struct Options {
    /// Executor used to load projected encoded streams ahead of the consumer.
    /// Decoding and entry conversion run on the consumer thread. Also runs the
    /// field decode tasks of a stripe when maxDecodeParallelism enables them.
    /// Must accept task submissions while its keep-alive token is held.
    /// Prefetch is disabled when the executor is empty or the stripe limit is
    /// zero.
    folly::Executor::KeepAlive<> prefetchExecutor{};

    /// Maximum stripe slots reserved by queued or running I/O prefetch batches.
    /// Batches target this limit divided by numPrefetchBatches, rounded down,
    /// with a minimum of one stripe. Reservations are held until the batch's
    /// last stripe is dequeued. Zero disables prefetch.
    uint32_t maxPrefetchStripes{1};

    /// Number of batches that the stripe limit is split into, each loaded in
    /// one read. With two, the next batch loads while the consumer reads the
    /// current one. With one, each read loads the whole limit, for the fewest
    /// reads, and the next batch loads after the consumer takes the last
    /// stripe of the current one. Must be positive.
    uint32_t numPrefetchBatches{2};

    /// Reads the CPU and wall clocks around index lookups, plan building,
    /// stripe loads and the decoding and conversion of stripes to fill the
    /// timings of Stats.
    /// Reading the thread CPU clock is a system call, so a point lookup spends
    /// about 3 us on it. The timings stay at zero when this is false.
    bool collectTimings{true};

    /// Builds the lookup structures of an encoding view when it is created, so
    /// that later reads of the view are faster. A scan reads many rows of each
    /// stripe and benefits. A point lookup reads one row and does better
    /// without them, so a get iterator (forGet) binds each stripe without them
    /// and binds a stripe with them once a later get reads the held stripe.
    /// See Encoding::Options::cacheEncodingView.
    bool cacheEncodingView{true};

    /// Serves point lookups: the row iterator keeps the stripe of its last
    /// lookup until it decodes another stripe or resets, so that later lookups
    /// in the stripe, in any order, decode their rows without loading the
    /// stripe again. A get iterator does not prefetch, which would load the
    /// stripes of a lookup ahead instead. A scan iterator decodes each stripe
    /// once and keeps nothing.
    bool forGet{false};

    /// Maximum parallel field decode tasks within a stripe. Zero or one is
    /// serial. Uses prefetchExecutor independently of stripe prefetch.
    uint32_t maxDecodeParallelism{0};

    /// Target minimum scalar streams per planned decode task.
    uint32_t minStreamsPerDecodeTask{1};

    /// Decodes the strings that lie uncompressed in the loaded streams as
    /// views over the loaded bytes instead of copies: each stripe binds the
    /// stream reader with buffers that hold its loaded streams
    /// (makeStreamBufferHolders()). The decoded rows then keep the loaded
    /// bytes of their stripe alive, cached blocks included, for as long as the
    /// rows live. Only a decode that covers at least a quarter of the rows of a
    /// stream's chunks returns views. A point lookup decodes one row of each
    /// stream, so it returns views only in chunks of at most four rows.
    bool zeroCopyStrings{false};
  };

  /// Creates an iterator over the output entries that 'entryDecoder' decodes
  /// from the selected rows. The iterator moves over entries: valid(),
  /// nextRow(), key() and value() refer to the current entry, whose key is the
  /// key that the decoder returned and not the cluster-index key. A row of the
  /// file can have any number of entries.
  /// With Options::forGet, the iterator keeps the stripe of its last
  /// lookup for the next lookups.
  /// When 'projector' co-loads key streams (see
  /// NimbleIndexProjector::create()), a seek reads the key streams that resolve
  /// its bounds in the same load as the first stripe it selects, and each later
  /// stripe load also reads the stripe's key stream. The keys of the rows then
  /// decode from those bytes instead of from reads of the index. A seek of a
  /// get iterator into the stripe that the iterator keeps loads no stripe and
  /// resolves its bounds through the index, and the keys of the stripe's rows
  /// decode from the key chunk that the iterator keeps with the stripe.
  /// Otherwise a seek reads the key chunks before the stripe. After a
  /// prefetched decode failure, reset or seek before reading entries again.
  /// valid() only reports whether the iterator is positioned on an entry.
  /// Requires a thread-safe pool when prefetch or parallel decoding is enabled.
  static std::unique_ptr<NimbleIterator> createRowIterator(
      std::unique_ptr<NimbleIndexProjector> projector,
      velox::memory::MemoryPool* pool,
      EntryDecoder entryDecoder,
      const Options& options);

  /// Statistics accumulated while the iterator projects rows.
  struct Stats {
    /// Number of stripes read from the tablet.
    uint32_t numReadStripes{0};
    /// Number of read stripes served through stream slicing.
    uint32_t numSlicedStripes{0};
    /// Total rows read from storage, including rows outside requested ranges.
    uint64_t numReadRows{0};
    /// Total rows selected for the iterator's output.
    uint64_t numOutputRows{0};
    /// Total selected rows decoded into vectors on the consumer thread.
    uint64_t numMaterializedRows{0};
    /// Total bytes retained by projected stripe streams.
    uint64_t numOutputBytes{0};
    /// Total projected stream bytes planned by NimbleIndexProjector.
    uint64_t numPlannedBytes{0};
    /// Number of loads that read cluster index key streams with stripe
    /// streams.
    uint32_t numKeyStreamCoLoads{0};
    /// Number of stripes that seeks read with key streams and then skipped,
    /// because no selected row came from them, as when a key is missing.
    uint32_t numSkippedStripes{0};

    /// Time spent looking up stripes and row ranges via the tablet index.
    velox::CpuWallTiming lookupTiming{};
    /// Time spent building per-stripe stream and request-range plans.
    velox::CpuWallTiming prepareTiming{};
    /// Time spent loading stripe stream data from tablet.
    velox::CpuWallTiming scanTiming{};
    /// Time spent assembling projected stripe streams.
    velox::CpuWallTiming projectionTiming{};
    /// Time spent decoding projected streams into vectors on the consumer.
    /// With parallel decoding, CPU time excludes the field decode tasks on the
    /// prefetch executor.
    velox::CpuWallTiming decodingTiming{};
    /// Time spent converting decoded rows into entries on the consumer.
    velox::CpuWallTiming conversionTiming{};
  };

  virtual ~NimbleIterator() = default;

  NimbleIterator(const NimbleIterator&) = delete;
  NimbleIterator& operator=(const NimbleIterator&) = delete;
  NimbleIterator(NimbleIterator&&) = delete;
  NimbleIterator& operator=(NimbleIterator&&) = delete;

  /// Positions the iterator at the first row matching the encoded bounds.
  /// Blocks until the prefetch of the previous scan stops. The methods that
  /// block must not run on a thread of `Options::prefetchExecutor`, which the
  /// prefetch needs to stop.
  virtual void seek(const velox::serializer::EncodedKeyBounds& bounds) = 0;

  /// Positions the iterator at the first indexed row. Blocks until the
  /// prefetch of the previous scan stops.
  virtual void seekToFirst() = 0;

  /// Cancels pending prefetch, invalidates the current scan and releases the
  /// stripe that the iterator keeps for later lookups. Blocks until the
  /// prefetch stops.
  virtual void reset() = 0;

  /// Turns the verification of stream checksums on or off for the next seeks,
  /// as ReaderOptions::verifyStreamChecksums() of the projector does at
  /// creation, so that a caller that keeps an iterator between lookups reads
  /// each lookup with its own setting. Must be called after reset().
  virtual void setVerifyStreamChecksums(bool verifyStreamChecksums) = 0;

  /// Returns whether the iterator is positioned on a selected row.
  bool valid() const {
    return hasCurrentRow();
  }

  /// Advances the iterator past its current entry. Invalidates the key and
  /// value views of the current entry. Fails with a user error if the iterator
  /// is not positioned on an entry.
  virtual void nextRow() = 0;

  /// Returns whether an entry follows the current one, which is whether
  /// nextRow() leaves the iterator on an entry. Loads the stripe of the current
  /// entry when the previous entries did not, and never the stripe after it.
  /// Fails with a user error if the iterator is not positioned on an entry.
  virtual bool hasNext() const = 0;

  /// Returns the key of the current entry, and loads its stripe when the
  /// previous entries did not. The view stays valid until the iterator reads an
  /// entry of another stripe, seeks or resets. Fails with a user error if the
  /// iterator is not positioned on an entry.
  virtual std::string_view key() const = 0;

  /// Returns the value of the current entry, and loads its stripe when the
  /// previous entries did not. The view stays valid until the iterator reads an
  /// entry of another stripe, seeks or resets. Fails with a user error if the
  /// iterator is not positioned on an entry.
  virtual std::string_view value() = 0;

  /// Returns cumulative statistics for this iterator.
  /// Call only between iterator operations.
  virtual Stats stats() const = 0;

 protected:
  NimbleIterator() = default;

  // Returns whether the file-level 'row' is before the end of the selected
  // rows.
  bool isBeforeEndRow(uint32_t row) const {
    return rowRange_.has_value() && row < rowRange_->endRow;
  }

  // Returns whether the iterator still has a selected row to emit.
  bool hasCurrentRow() const {
    return isBeforeEndRow(row_);
  }

  // Checks that the iterator is on an entry, which a caller must ensure before
  // it reads one, as valid() reports.
  void checkOnEntry() const {
    NIMBLE_USER_CHECK(hasCurrentRow(), "Iterator is not positioned on a row");
  }

  // Returns the current file-level row, checking that it is selected. Defined
  // here because every row access calls it.
  uint32_t currentRow() const {
    NIMBLE_CHECK(hasCurrentRow(), "Iterator is not positioned on a row");
    return row_;
  }

  // Initializes row navigation from the cursor's resolved file-row bounds.
  void setRowRange(std::optional<RowRange> rowRange);

  // Advances row navigation without changing stripe-loading progress.
  void advanceRows(uint32_t numRows);

 private:
  // File-level bounds selected for this iterator's current scan.
  std::optional<RowRange> rowRange_;
  // Current file-level row, advanced by the iterator.
  uint32_t row_{0};
};

} // namespace facebook::nimble
