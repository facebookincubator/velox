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

#include "velox/experimental/cudf/vector/CudfVector.h"

#include <cudf/hashing.hpp>
#include <cudf/partitioning.hpp>

#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::exec {
struct OperatorStats;
}

namespace facebook::velox::cudf_velox {

/// Number of hash partitions that the buffered state of a final or single
/// grouped aggregation had when its input ended.
inline constexpr std::string_view kGroupbyStatePartitionsStat{
    "groupbyStatePartitions"};

/// Number of rows that the buffered state of a final or single grouped
/// aggregation copied out of the tables that its hash partitions share, to
/// release those tables. Not reported if no row was copied.
inline constexpr std::string_view kGroupbyStateCopiedOutRowsStat{
    "groupbyStateCopiedOutRows"};

/// Describes how rows are routed to targets. A hash of the keys puts every row
/// in one of 'numBuckets' buckets, the way cudf::hash_partition() assigns rows
/// to that many partitions, and target i takes the buckets
/// [bucketBounds[i], bucketBounds[i + 1]).
///
/// Every routing of one PartitionedBufferedState uses the same keys, seed and
/// bucket count, so a row is in the same bucket whenever it is routed. Only the
/// bucket bounds differ from one routing to the next.
struct HashRouting {
  /// Indices of the key columns that are hashed.
  std::vector<cudf::size_type> keyIndices;
  /// Seed of the hash.
  uint32_t seed{cudf::DEFAULT_HASH_SEED};
  /// Number of buckets that the hash values are divided among.
  int32_t numBuckets{1};
  /// Ascending bucket numbers, one more than there are targets. The routed
  /// rows must all be in the buckets [bucketBounds.front(),
  /// bucketBounds.back()).
  std::vector<int32_t> bucketBounds;
  /// Counts the tables made by routeChunkByHash() with this routing that are
  /// mostly unused, see SharedTable. Null if nothing reads the count.
  std::shared_ptr<size_t> numMostlyUnusedTables;

  /// Returns the number of routing targets.
  int32_t numTargets() const {
    return static_cast<int32_t>(bucketBounds.size()) - 1;
  }
};

/// Reorders 'input' so that rows with the same routing target are contiguous.
/// Returns the reordered table and routing.numTargets() + 1 offsets: target i
/// holds rows [offsets[i], offsets[i + 1]). Costs one cudf::hash_partition()
/// of the table, whatever the number of targets.
[[nodiscard]] std::
    pair<std::unique_ptr<cudf::table>, std::vector<cudf::size_type>>
    partitionByHashRouting(
        cudf::table_view input,
        const HashRouting& routing,
        cuda::stream_ref stream,
        rmm::device_async_resource_ref mr);

/// A table that chunks hold slices of, the way routing gives every target a
/// slice of one reordered table. The table lives until its last slice is
/// released, so one small slice can keep all of it allocated. The table knows
/// how many of its rows are in slices that are still held, which tells when
/// copying those slices out would free most of it.
class SharedTable {
 public:
  /// 'numMostlyUnused', if not null, counts the tables that are mostly unused.
  SharedTable(
      std::unique_ptr<cudf::table> table,
      std::shared_ptr<size_t> numMostlyUnused);

  /// Returns a holder of 'numRows' rows of 'table', for a chunk that views
  /// them. The rows are in use until the holder and its copies are gone.
  [[nodiscard]] static std::shared_ptr<SharedTable> holdRows(
      const std::shared_ptr<SharedTable>& table,
      size_t numRows);

  /// Returns the whole table, including the rows that are no longer in use.
  const cudf::table& table() const {
    return *table_;
  }

  /// True if rows are in use, and they are less than half of the table's rows.
  /// Copying the slices that are held then frees more rows than it copies.
  bool mostlyUnused() const;

 private:
  // Sets the number of rows in use and updates the count of mostly unused
  // tables.
  void setNumRowsInUse(size_t numRowsInUse);

  const std::unique_ptr<cudf::table> table_;
  const std::shared_ptr<size_t> numMostlyUnused_;
  size_t numRowsInUse_{0};
};

/// Rows on their way into a leaf: a view of the rows, and what keeps the
/// viewed buffers alive. A chunk with rows is one of three kinds:
/// - an owned chunk, whose view is all of the vector in 'owner',
/// - a borrowed chunk, whose view reads from the vector in 'owner' and is not
///   all of it,
/// - a slice of a table that 'tableOwner' holds and that other chunks may
///   share.
struct InputChunk {
  /// Makes a chunk without rows.
  InputChunk() : stream(cudaStream_t{cudaStreamDefault}) {}

  /// Makes a chunk of 'view'. See the members of the same names.
  InputChunk(
      memory::MemoryPool* pool,
      TypePtr type,
      cudf::table_view view,
      cuda::stream_ref stream,
      CudfVectorPtr owner,
      std::shared_ptr<SharedTable> tableOwner = nullptr,
      uint64_t flatSize = 0)
      : pool(pool),
        type(std::move(type)),
        view(view),
        stream(stream),
        owner(std::move(owner)),
        tableOwner(std::move(tableOwner)),
        flatSize(flatSize) {}

  /// Pool of the vectors that are made of the rows of this chunk.
  memory::MemoryPool* pool{nullptr};
  /// Velox type of the rows in 'view'. Null where no vector is made of the
  /// chunk.
  TypePtr type;
  /// The rows of the chunk.
  cudf::table_view view;
  /// Stream that work on the rows is ordered on. Work on another stream that
  /// reads the rows must wait for this one.
  cuda::stream_ref stream;
  /// The vector that 'view' reads from, for an owned or a borrowed chunk. The
  /// chunk keeps it alive. Null for a slice of a table.
  CudfVectorPtr owner;
  /// Holds the table that 'view' is a slice of, and counts the rows of the
  /// slice as in use. Null for an owned or a borrowed chunk.
  std::shared_ptr<SharedTable> tableOwner;
  /// Approximate size of the rows in bytes. Set by whoever makes the chunk,
  /// and zero where nothing uses it.
  uint64_t flatSize{0};

  /// Returns the number of rows.
  size_t size() const {
    return static_cast<size_t>(view.num_rows());
  }

  /// True if the chunk is a slice of a shared table that is mostly unused.
  bool onMostlyUnusedTable() const {
    return tableOwner != nullptr && tableOwner->mostlyUnused();
  }

  /// True if the chunk has no rows.
  bool empty() const {
    return size() == 0;
  }
};

/// Splits 'input' into one chunk per routing target. The chunks are slices of
/// one table allocated from 'mr', which they share, and each chunk's flat size
/// is its share of that table by rows. A target that gets no rows gets an empty
/// chunk.
[[nodiscard]] std::vector<InputChunk> routeChunkByHash(
    const InputChunk& input,
    const HashRouting& routing,
    rmm::device_async_resource_ref mr);

/// Returns a chunk of all rows of 'table', which the chunk keeps alive.
[[nodiscard]] InputChunk makeOwnedChunk(
    CudfVectorPtr table,
    const TypePtr& type);

/// Returns a chunk of 'view', which selects columns of 'owner'. The chunk keeps
/// 'owner' alive.
[[nodiscard]] InputChunk makeBorrowedChunk(
    CudfVectorPtr owner,
    const TypePtr& type,
    cudf::table_view view);

/// Returns the rows of 'chunk' as a vector of their own: the table that the
/// chunk owns, or a copy of its rows when it is a slice of a table that it
/// shares with other chunks. The chunk must not be a borrowed one.
[[nodiscard]] CudfVectorPtr releaseChunk(InputChunk chunk);

/// Returns one chunk that owns a copy of the rows of 'chunks' and has their
/// flat size. Releases the chunks, and with them their hold on the tables that
/// they are slices of. The chunks must have the same type.
[[nodiscard]] InputChunk copyChunks(std::vector<InputChunk> chunks);

/// Serve as the opaque base type for strategy-owned leaf state.
class BufferedState {
 public:
  virtual ~BufferedState() = default;
};

/// Defines the state that a leaf of PartitionedBufferedState or
/// FlushableBufferedState holds, and the operations on it. Every operator
/// that uses one of them supplies its own implementation.
class BufferedStateOps {
 public:
  virtual ~BufferedStateOps() = default;

  /// Convert one raw input batch into a prepared chunk that PBS can route.
  virtual InputChunk prepareInput(CudfVectorPtr rawInput) = 0;

  /// Return a cheap, conservative upper bound on the row count after adding
  /// `input` to `leaf`.
  virtual size_t estimatedMergedRowUpperBound(
      const BufferedState& leaf,
      const InputChunk& input) const = 0;

  /// Return a cheap, conservative upper bound on leafFlatSize() after adding
  /// `input` to `leaf`. Only called when PBS has a byte limit.
  virtual uint64_t estimatedMergedBytesUpperBound(
      const BufferedState& leaf,
      const InputChunk& input) const = 0;

  /// The most rows and bytes that a leaf can have.
  struct LeafSizeBound {
    size_t rows{0};
    uint64_t bytes{0};
  };

  /// Return a cheap, conservative upper bound on the size of the leaf that
  /// createLeaf() makes of `input`. This is for a strategy whose new leaf
  /// takes memory for every input row before it knows how many of them share
  /// a key. PBS divides an input whose bound is over a limit among parts of
  /// the bucket range first, so that no leaf is created over a limit and then
  /// split. A strategy that returns nothing gets its first chunk in one leaf,
  /// which PBS checks against the limits afterwards. That suits a leaf that
  /// merges its first chunk, or only buffers it.
  virtual std::optional<LeafSizeBound> newLeafSizeUpperBound(
      const InputChunk& /*input*/) const {
    return std::nullopt;
  }

  /// Create a new leaf from the first chunk routed to it.
  virtual std::unique_ptr<BufferedState> createLeaf(InputChunk input) = 0;

  /// Absorb one prepared chunk into an existing leaf.
  virtual void addInputToLeaf(BufferedState& leaf, InputChunk input) = 0;

  /// Merge the rows that `leaf` only buffers, for a strategy that takes input
  /// into a leaf without merging it. Return true if that changed the leaf. PBS
  /// calls this for a leaf that would pass a limit, and splits the leaf only if
  /// merging does not make enough room.
  virtual bool compactLeaf(BufferedState& /*leaf*/) {
    return false;
  }

  /// Replace the chunks of `leaf` that are slices of a mostly unused table
  /// (InputChunk::onMostlyUnusedTable()) by copies, so that the table is
  /// released, and return the number of rows copied. The leaf's row count
  /// stays as it is. PBS calls this for every leaf after an input that left
  /// such a table. A strategy whose leaves keep no chunks has nothing to do.
  virtual size_t releaseMostlyUnusedTables(BufferedState& /*leaf*/) {
    return 0;
  }

  /// Report the logical row count PBS should track for this leaf.
  virtual size_t leafRowCount(const BufferedState& leaf) const = 0;

  /// Report the approximate flat size of this leaf state in bytes.
  // TODO: Move this to BufferedState.
  virtual uint64_t leafFlatSize(const BufferedState& leaf) const = 0;

  /// Split one prepared chunk into one chunk per routing target. The input
  /// remains valid.
  virtual std::vector<InputChunk> routeInput(
      const InputChunk& input,
      const HashRouting& routing) = 0;

  /// Split one leaf into one child state per routing target. The leaf is
  /// consumed, so that its memory can be released as soon as its rows have been
  /// moved.
  virtual std::vector<std::unique_ptr<BufferedState>> repartitionLeaf(
      std::unique_ptr<BufferedState> leaf,
      const HashRouting& routing) = 0;

  /// Finalize one leaf and return one output batch.
  virtual CudfVectorPtr finalizeLeaf(std::unique_ptr<BufferedState> leaf) = 0;

  /// Return partition-key indices in the prepared input schema.
  virtual const std::vector<cudf::size_type>& keyIndices() const = 0;
};

/// Owns hash-partitioned leaves for operators that must buffer grouped state
/// until all input is received.
///
/// PBS only manages the leaves and their row limits. It does not know the
/// concrete type of state stored in a leaf. The caller supplies a
/// `BufferedStateOps` implementation that defines:
/// - how raw input becomes an `InputChunk`,
/// - what concrete `BufferedState` subclass each leaf holds,
/// - how a chunk is added to a leaf,
/// - how a leaf reports its logical row count,
/// - how prepared input is routed to the leaves,
/// - how an overflowing leaf is repartitioned into child leaves,
/// - and how one leaf is finalized into one output batch.
///
/// Use PBS when all rows for the same grouping key must reach the same leaf,
/// but one in-memory leaf may grow past a safe row limit.
///
/// A hash of the grouping keys puts every row in one of a fixed number of
/// buckets. A leaf holds a contiguous range of buckets, and the leaves together
/// cover all of them. PBS starts with one leaf that holds every bucket and
/// needs no routing. A leaf that overflows is replaced by leaves for parts of
/// its bucket range; no other leaf is touched. Since a row's bucket never
/// changes, an incoming batch is hash partitioned once, straight to its leaves,
/// however often they have been split.
///
/// A leaf is split when it would pass the row limit or the byte limit. The
/// bucket count bounds the number of leaves, and a leaf that holds a single
/// bucket cannot be split. Such a leaf keeps growing past both limits, up to
/// the hard row limit. The byte limit is a target only: sizes are estimates,
/// and passing it never fails.
///
/// A strategy may bound the size of a new leaf by its input. The first input of
/// an empty leaf that is over a limit by that bound is then divided among parts
/// of the leaf's bucket range, and no leaf is created for the whole of it. If
/// all of the input stays in one part, its rows mostly share their keys, and
/// the leaf takes them whole and keeps its bucket range.
///
/// A strategy may take input into a leaf without merging it. Before such a leaf
/// is split it is asked to merge what it buffers. It is kept if the input then
/// fits in half of each limit, so that the cost of merging is spread over at
/// least that much input, and split otherwise.
///
/// Routing gives the leaves slices of one table, which lives until every leaf
/// has merged or copied its slice. A leaf that only buffers a small slice would
/// keep the whole table of every batch allocated. After each input, the slices
/// that are left on a table of which less than half is still in use are copied
/// out, which releases the table. A table that is mostly in use stays shared,
/// since copying its slices would cost more than it frees.
///
/// Typical usage:
/// 1. Define a `BufferedStateOps` implementation for the operator.
/// 2. Store any operator-specific state inside a `BufferedState` subclass.
/// 3. Construct PBS with that strategy and a max leaf row count.
/// 4. Call `addInput()` for each incoming `CudfVector`.
/// 5. At the end, call `drainNextOutput()` until it returns `nullptr`.
///
/// `InputChunk` may hold either a borrowed `cudf::table_view` or a materialized
/// table through its owning `CudfVectorPtr`. This allows callers such as final
/// groupby to avoid eager materialization when a permuted view is sufficient.
class PartitionedBufferedState {
 public:
  /// Seed of the routing hash. Differs from the seeds of the exchanges that may
  /// have partitioned the input by the same keys, so that their partitioning
  /// says nothing about the buckets used here.
  static constexpr uint32_t kDefaultHashSeed =
      cudf::DEFAULT_HASH_SEED ^ 0xc2b2ae35U;

  /// Returns the routing hash seed for the operator of the plan node
  /// 'planNodeId'. The seed is a hash of the id, so operators of different
  /// plan nodes rarely share one, and a batch that an upstream operator emitted
  /// from one of its leaves spreads over the buckets of the operator that
  /// receives it. All drivers of a plan node get the same seed.
  static uint32_t hashSeedFor(std::string_view planNodeId);

  /// cudf::hash_partition() has a fast path for up to this many partitions.
  static constexpr int32_t kDefaultNumBuckets = 1024;

  /// Value of Options::maxBytesPerLeaf that turns the byte limit off.
  static constexpr uint64_t kNoByteLimit = std::numeric_limits<uint64_t>::max();

  /// Limits of the leaves and parameters of the routing hash.
  struct Options {
    /// A leaf that would hold more rows than this is split.
    size_t maxRowsPerLeaf{0};
    /// The most rows that a leaf can hold. Only a leaf that cannot be split
    /// grows beyond maxRowsPerLeaf.
    size_t hardMaxRowsPerLeaf{std::numeric_limits<cudf::size_type>::max()};
    /// A leaf whose flat size would exceed this many bytes is split.
    uint64_t maxBytesPerLeaf{kNoByteLimit};
    /// Number of hash buckets, which is the most leaves that the state can
    /// split into. At least 2.
    int32_t numBuckets{kDefaultNumBuckets};
    /// Seed of the routing hash, see hashSeedFor().
    uint32_t hashSeed{kDefaultHashSeed};
  };

  /// Starts with one leaf that holds every bucket. 'ops' must not be null.
  PartitionedBufferedState(
      std::unique_ptr<BufferedStateOps> ops,
      const Options& options);

  /// Prepares 'rawInput' and routes its rows to their leaves. A leaf that
  /// the rows take past a limit is split as the class comment describes.
  /// Ignores an input that is null or has no rows. Throws a user error if a
  /// leaf that holds a single bucket would pass Options::hardMaxRowsPerLeaf.
  void addInput(CudfVectorPtr rawInput);

  /// Finalizes leaves in bucket order until one gives an output, and returns
  /// that output. Returns null when no leaf is left.
  CudfVectorPtr drainNextOutput();

  /// True if no leaf holds state.
  bool empty() const;

  /// Number of leaves, including the ones that hold no rows.
  size_t numLeaves() const {
    return leaves_.size();
  }

  /// Number of rows that were copied out of mostly unused tables.
  size_t numCopiedOutRows() const {
    return numCopiedOutRows_;
  }

 private:
  struct Leaf {
    // The leaf holds the rows of the buckets [bucketBegin, bucketEnd).
    int32_t bucketBegin{0};
    int32_t bucketEnd{0};
    // The row count that the strategy last reported for 'state'.
    size_t rows{0};
    // Null if the leaf is empty.
    std::unique_ptr<BufferedState> state;
  };

  // Adds 'bufferedInput' to the leaf. With 'divideFirst', the first input of
  // an empty leaf is divided among parts of its bucket range when the leaf it
  // makes could be past a limit.
  void
  insert(size_t leafIndex, InputChunk bufferedInput, bool divideFirst = true);

  // Replaces the leaf by leaves for parts of its bucket range and gives each
  // its share of the leaf's state and of 'bufferedInput'. The leaf may be
  // empty if the strategy bounds the size of a new leaf.
  void splitLeafAndAddInput(size_t leafIndex, InputChunk bufferedInput);

  // Has a leaf that is past a limit merge the rows that it only buffers, and
  // splits it if it is still past a limit.
  void ensureLeafWithinLimit(size_t leafIndex);

  bool hasByteLimit() const {
    return options_.maxBytesPerLeaf != kNoByteLimit;
  }

  // True if the leaf would pass 1 / 'divisor' of the row limit or of the byte
  // limit with 'input' added.
  bool wouldPassLimits(
      size_t leafIndex,
      const InputChunk& input,
      size_t divisor) const;

  // True if the leaf is past the row limit or the byte limit.
  bool pastLimits(size_t leafIndex) const;

  // True if the strategy bounds the size of a new leaf, a leaf created from
  // 'input' could be past the row limit or the byte limit, and the empty leaf
  // has more than one bucket to divide the input among.
  bool newLeafCouldPassLimits(size_t leafIndex, const InputChunk& input) const;

  // Has the leaves copy out their slices of the tables that are mostly
  // unused, if there are any.
  void releaseMostlyUnusedTables();

  // Rebuilds the bucket bounds of the leaves after a split.
  void updateRouting();

  std::unique_ptr<BufferedStateOps> ops_;
  const Options options_;
  // In bucket order.
  std::vector<Leaf> leaves_;
  // Routes an incoming batch to 'leaves_'.
  HashRouting routing_;
  // True if a leaf was split after 'routing_' was last rebuilt.
  bool routingStale_{false};
  // Index of the first leaf that drainNextOutput() has yet to finalize.
  size_t nextLeafToDrain_{0};
  size_t numCopiedOutRows_{0};
};

/// Owns one active leaf for operators that may flush early instead of
/// repartitioning on overflow.
///
/// Use this manager for partial and intermediate aggregation steps. It reuses
/// the same `BufferedStateOps` contract as PBS, but emits a leaf when it
/// becomes full instead of splitting it into child partitions.
class FlushableBufferedState {
 public:
  /// A leaf is flushed when it would hold more than 'flushRowLimit' rows, or
  /// when its flat size is over 'flushByteLimit' bytes. 'ops' must not be
  /// null.
  FlushableBufferedState(
      std::unique_ptr<BufferedStateOps> ops,
      size_t flushRowLimit,
      uint64_t flushByteLimit);

  /// A flushed leaf.
  struct Output {
    /// The rows of the leaf. Null if there is nothing to flush.
    CudfVectorPtr vector;
    /// The number of input rows that the leaf was built from. A leaf that is
    /// flushed to make room for an input does not include the rows of that
    /// input.
    int64_t numInputRows{0};
  };

  /// Adds 'rawInput' to the active leaf. A leaf that could pass the row limit
  /// with the input is flushed first, and the input starts a new leaf. A
  /// leaf that is past the row limit with the input is flushed as well.
  /// Flushed leaves wait for getOutput(). Ignores an input that is null or
  /// has no rows.
  void addInput(CudfVectorPtr rawInput);

  /// Returns the oldest flushed leaf. If none waits, flushes the active leaf
  /// if it is over the byte limit or 'noMoreInput' is true, and returns it.
  /// Returns an Output without a vector if there is nothing to flush, or if
  /// the flushed leaf gives no output.
  Output getOutput(bool noMoreInput);

  /// True if there is no active leaf and no flushed leaf waits for
  /// getOutput().
  bool empty() const;

 private:
  // True if the active leaf is over the byte limit.
  bool shouldFlushActiveLeaf() const;

  // Returns the oldest flushed leaf, or an Output without a vector if none
  // waits.
  Output popPendingOutput();

  // Finalizes the active leaf and queues its output, if it gives one.
  void finalizeActiveLeaf();

  std::unique_ptr<BufferedStateOps> ops_;
  const size_t flushRowLimit_;
  const uint64_t flushByteLimit_;
  // The row count that the strategy last reported for 'currentLeaf_'.
  size_t currentLeafRows_{0};
  // The number of input rows received since the last leaf that gave an output
  // was finalized.
  int64_t numInputRowsSinceFlush_{0};
  // The active leaf. Null until the first input after a flush.
  std::unique_ptr<BufferedState> currentLeaf_;
  // The flushed leaves that getOutput() has yet to return.
  std::deque<Output> pendingOutputs_;
};

/// Adds the runtime stats of one flush of a partial aggregation to 'stats':
/// the flushed rows, the flush itself, and the flushed rows as a percentage of
/// the input rows they were built from.
void recordPartialFlushStats(
    const FlushableBufferedState::Output& output,
    exec::OperatorStats& stats);

} // namespace facebook::velox::cudf_velox
