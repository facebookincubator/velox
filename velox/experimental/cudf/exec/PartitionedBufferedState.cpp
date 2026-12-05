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
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/PartitionedBufferedState.h"
#include "velox/experimental/cudf/exec/Utilities.h"

#include "velox/common/base/XxHashInline.h"
#include "velox/exec/HashAggregationStatNames.h"
#include "velox/exec/OperatorStats.h"

#include <cudf/copying.hpp>
#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <iterator>
#include <limits>

namespace facebook::velox::cudf_velox {

std::pair<std::unique_ptr<cudf::table>, std::vector<cudf::size_type>>
partitionByHashRouting(
    cudf::table_view input,
    const HashRouting& routing,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_GE(routing.numTargets(), 1);
  VELOX_CHECK_GE(routing.bucketBounds.front(), 0);
  VELOX_CHECK_LE(routing.bucketBounds.back(), routing.numBuckets);

  // cuDF hashes a LIST or STRUCT row in one of two ways and picks the way by
  // whether any hashed column of the batch has a null
  // (https://github.com/NVIDIA/cudf/issues/11283). A nested key would be in
  // different buckets from one batch to the next.
  for (auto keyIndex : routing.keyIndices) {
    VELOX_NYI_CHECK(
        !cudf::is_nested(input.column(keyIndex).type()),
        "Aggregation state with ARRAY or ROW keys cannot be split into hash "
        "partitions, because cuDF hashes a nested key differently when its "
        "batch has nulls (https://github.com/NVIDIA/cudf/issues/11283). Raise "
        "the partition limits so that the state fits in one partition. Key "
        "column: {}",
        keyIndex);
  }

  // One pass groups the rows by bucket. A target is a range of buckets, so
  // its rows are contiguous in the result.
  // TODO: cudf::hash_partition_indices() (cudf#20891) returns the row indices
  // grouped by bucket instead of the reordered table. With it the rows of one
  // target at a time could be gathered here.
  // TODO: Gather the rows of every target into a table of its own in one
  // pass, once libcudf can do that. The targets would then share no table,
  // and PartitionedBufferedState would not have to copy slices out of a
  // mostly unused table to release it.
  auto [partitioned, bucketOffsets] = cudf::hash_partition(
      input,
      routing.keyIndices,
      routing.numBuckets,
      cudf::hash_id::HASH_MURMUR3,
      routing.seed,
      stream,
      withTempMr(mr));
  VELOX_CHECK_EQ(bucketOffsets.size(), routing.numBuckets + 1);

  std::vector<cudf::size_type> offsets;
  offsets.reserve(routing.bucketBounds.size());
  for (auto bucket : routing.bucketBounds) {
    offsets.push_back(bucketOffsets[bucket]);
  }
  VELOX_CHECK_EQ(
      offsets.front(), 0, "Rows below the first bucket of the routing");
  VELOX_CHECK_EQ(
      offsets.back(),
      input.num_rows(),
      "Rows above the last bucket of the routing");
  return {std::move(partitioned), std::move(offsets)};
}

std::vector<InputChunk> routeChunkByHash(
    const InputChunk& input,
    const HashRouting& routing,
    rmm::device_async_resource_ref mr) {
  std::vector<InputChunk> chunks(routing.numTargets());
  if (input.empty()) {
    return chunks;
  }

  auto [partitioned, offsets] =
      partitionByHashRouting(input.view, routing, input.stream, mr);
  auto sharedTable = std::make_shared<SharedTable>(
      std::move(partitioned), routing.numMostlyUnusedTables);
  // cudf::split() takes the offsets between the parts only.
  const std::vector<cudf::size_type> splits(
      offsets.begin() + 1, offsets.end() - 1);
  auto views = cudf::split(sharedTable->table().view(), splits, input.stream);
  VELOX_CHECK_EQ(views.size(), chunks.size());
  const auto bytesPerRow =
      static_cast<double>(sharedTable->table().alloc_size()) / input.size();
  for (size_t i = 0; i < chunks.size(); ++i) {
    if (views[i].num_rows() > 0) {
      chunks[i] = InputChunk{
          input.pool,
          input.type,
          views[i],
          input.stream,
          nullptr,
          SharedTable::holdRows(sharedTable, views[i].num_rows()),
          static_cast<uint64_t>(bytesPerRow * views[i].num_rows())};
    }
  }
  return chunks;
}

SharedTable::SharedTable(
    std::unique_ptr<cudf::table> table,
    std::shared_ptr<size_t> numMostlyUnused)
    : table_(std::move(table)), numMostlyUnused_(std::move(numMostlyUnused)) {
  VELOX_CHECK_NOT_NULL(table_);
}

// static
std::shared_ptr<SharedTable> SharedTable::holdRows(
    const std::shared_ptr<SharedTable>& table,
    size_t numRows) {
  table->setNumRowsInUse(table->numRowsInUse_ + numRows);
  // The holder keeps the table alive, and gives the rows back when its last
  // copy is gone.
  return std::shared_ptr<SharedTable>(
      table.get(), [table, numRows](SharedTable* /*unused*/) {
        table->setNumRowsInUse(table->numRowsInUse_ - numRows);
      });
}

bool SharedTable::mostlyUnused() const {
  return numRowsInUse_ > 0 &&
      2 * numRowsInUse_ < static_cast<size_t>(table_->num_rows());
}

void SharedTable::setNumRowsInUse(size_t numRowsInUse) {
  const bool wasMostlyUnused = mostlyUnused();
  numRowsInUse_ = numRowsInUse;
  if (numMostlyUnused_ == nullptr || mostlyUnused() == wasMostlyUnused) {
    return;
  }
  if (wasMostlyUnused) {
    --*numMostlyUnused_;
  } else {
    ++*numMostlyUnused_;
  }
}

InputChunk makeOwnedChunk(CudfVectorPtr table, const TypePtr& type) {
  const auto flatSize = table->estimateFlatSize();
  return InputChunk{
      table->pool(),
      type,
      table->getTableView(),
      table->stream(),
      std::move(table),
      nullptr,
      flatSize};
}

InputChunk makeBorrowedChunk(
    CudfVectorPtr owner,
    const TypePtr& type,
    cudf::table_view view) {
  const auto flatSize = owner->estimateFlatSize();
  return InputChunk{
      owner->pool(),
      type,
      view,
      owner->stream(),
      std::move(owner),
      nullptr,
      flatSize};
}

CudfVectorPtr releaseChunk(InputChunk chunk) {
  const auto numRows = chunk.size();
  if (!chunk.owner) {
    // Copy the slice out, so that the table it shares with other chunks can
    // be released.
    std::vector<InputChunk> slice;
    slice.push_back(std::move(chunk));
    chunk = copyChunks(std::move(slice));
  }
  VELOX_CHECK_EQ(chunk.owner->size(), numRows);
  return std::move(chunk.owner);
}

InputChunk copyChunks(std::vector<InputChunk> chunks) {
  VELOX_CHECK(!chunks.empty());
  auto* pool = chunks.front().pool;
  const auto type = chunks.front().type;
  const auto stream = chunks.front().stream;

  uint64_t flatSize{0};
  std::unique_ptr<cudf::table> copy;
  if (chunks.size() == 1) {
    flatSize = chunks.front().flatSize;
    copy = std::make_unique<cudf::table>(
        chunks.front().view, stream, withTempMr(get_output_mr()));
  } else {
    std::vector<cudf::table_view> views;
    std::vector<cuda::stream_ref> inputStreams;
    views.reserve(chunks.size());
    inputStreams.reserve(chunks.size());
    for (const auto& chunk : chunks) {
      flatSize += chunk.flatSize;
      views.push_back(chunk.view);
      inputStreams.push_back(chunk.stream);
    }
    // Makes the chunks' streams wait for the copy, so that releasing the
    // chunks cannot race it.
    copy = concatenateViews(views, inputStreams, stream, get_output_mr());
  }
  chunks.clear();

  const auto numRows = copy->num_rows();
  auto vector = std::make_shared<CudfVector>(
      pool, type, numRows, std::move(copy), stream);
  const auto view = vector->getTableView();
  return InputChunk{
      pool, type, view, stream, std::move(vector), nullptr, flatSize};
}

// static
uint32_t PartitionedBufferedState::hashSeedFor(std::string_view planNodeId) {
  return XXH32(planNodeId.data(), planNodeId.size(), kDefaultHashSeed);
}

PartitionedBufferedState::PartitionedBufferedState(
    std::unique_ptr<BufferedStateOps> ops,
    const Options& options)
    : ops_(std::move(ops)), options_(options) {
  VELOX_CHECK_NOT_NULL(ops_);
  VELOX_CHECK_GT(options_.maxRowsPerLeaf, 0);
  VELOX_CHECK_LE(options_.maxRowsPerLeaf, options_.hardMaxRowsPerLeaf);
  VELOX_CHECK_GT(options_.maxBytesPerLeaf, 0);
  VELOX_CHECK_GE(options_.numBuckets, 2);
  // One leaf holds every bucket.
  leaves_.emplace_back();
  leaves_.back().bucketEnd = options_.numBuckets;
  routing_.keyIndices = ops_->keyIndices();
  routing_.seed = options_.hashSeed;
  routing_.numBuckets = options_.numBuckets;
  routing_.numMostlyUnusedTables = std::make_shared<size_t>(0);
  updateRouting();
}

void PartitionedBufferedState::addInput(CudfVectorPtr rawInput) {
  if (!rawInput || rawInput->size() == 0) {
    return;
  }

  auto prepared = ops_->prepareInput(std::move(rawInput));
  if (prepared.empty()) {
    return;
  }
  nextLeafToDrain_ = 0;

  if (leaves_.size() == 1) {
    insert(0, std::move(prepared));
  } else {
    if (routingStale_) {
      updateRouting();
    }
    // One hash partitioning pass takes the batch to its leaves, however often
    // they have been split.
    auto chunks = ops_->routeInput(prepared, routing_);
    VELOX_CHECK_EQ(chunks.size(), leaves_.size());
    prepared = InputChunk{};
    // A leaf that splits puts its children in its place, which moves the
    // leaves after it. Going backwards keeps the leaves that still wait for
    // their chunk where they were.
    for (auto i = chunks.size(); i-- > 0;) {
      insert(i, std::move(chunks[i]));
    }
  }
  // Every chunk of this input is in a leaf now, so the rows that are still in
  // use of a table are the ones that leaves hold.
  releaseMostlyUnusedTables();
}

CudfVectorPtr PartitionedBufferedState::drainNextOutput() {
  for (; nextLeafToDrain_ < leaves_.size(); ++nextLeafToDrain_) {
    auto& leaf = leaves_[nextLeafToDrain_];
    if (!leaf.state) {
      continue;
    }
    leaf.rows = 0;
    if (auto output = ops_->finalizeLeaf(std::move(leaf.state))) {
      ++nextLeafToDrain_;
      return output;
    }
  }
  return nullptr;
}

bool PartitionedBufferedState::empty() const {
  return std::none_of(leaves_.begin(), leaves_.end(), [](const Leaf& leaf) {
    return leaf.state != nullptr;
  });
}

void PartitionedBufferedState::insert(
    size_t leafIndex,
    InputChunk bufferedInput,
    bool divideFirst) {
  if (bufferedInput.empty()) {
    return;
  }

  // If the leaf is empty, initialize it with the input, unless the leaf that
  // makes could be past a limit. Then divide the input first.
  if (!leaves_[leafIndex].state) {
    if (divideFirst && newLeafCouldPassLimits(leafIndex, bufferedInput)) {
      splitLeafAndAddInput(leafIndex, std::move(bufferedInput));
      return;
    }
    auto state = ops_->createLeaf(std::move(bufferedInput));
    if (state) {
      auto& leaf = leaves_[leafIndex];
      leaf.rows = ops_->leafRowCount(*state);
      leaf.state = std::move(state);
      ensureLeafWithinLimit(leafIndex);
    }
    return;
  }

  // If the leaf is not empty, check if the input can be added to it. If not,
  // split the leaf and the input together.
  if (wouldPassLimits(leafIndex, bufferedInput, 1)) {
    // Merging the rows that the leaf only buffers may make room for the
    // input. The leaf is kept only if the input then fits in half of each
    // limit, so that the cost of merging is spread over at least that much
    // input.
    auto& leaf = leaves_[leafIndex];
    const bool compacted = ops_->compactLeaf(*leaf.state);
    if (compacted) {
      leaf.rows = ops_->leafRowCount(*leaf.state);
    }
    if (!compacted || wouldPassLimits(leafIndex, bufferedInput, 2)) {
      splitLeafAndAddInput(leafIndex, std::move(bufferedInput));
      return;
    }
  }

  auto& leaf = leaves_[leafIndex];
  ops_->addInputToLeaf(*leaf.state, std::move(bufferedInput));
  leaf.rows = ops_->leafRowCount(*leaf.state);
  ensureLeafWithinLimit(leafIndex);
}

void PartitionedBufferedState::splitLeafAndAddInput(
    size_t leafIndex,
    InputChunk bufferedInput) {
  const bool hasState = leaves_[leafIndex].state != nullptr;
  // An empty leaf is only divided together with its first input.
  VELOX_CHECK(hasState || !bufferedInput.empty());

  const auto bucketBegin = leaves_[leafIndex].bucketBegin;
  const auto bucketEnd = leaves_[leafIndex].bucketEnd;
  const auto numLeafBuckets = static_cast<size_t>(bucketEnd - bucketBegin);
  const auto totalRows = leaves_[leafIndex].rows + bufferedInput.size();

  if (numLeafBuckets == 1) {
    // A single bucket cannot be divided, so the leaf takes the input for as
    // long as that keeps it within the hard limit.
    auto& leaf = leaves_[leafIndex];
    VELOX_CHECK(hasState);
    // How many keys land in one bucket depends on the data, so going past the
    // limit is not an internal error.
    VELOX_USER_CHECK_LE(
        totalRows,
        options_.hardMaxRowsPerLeaf,
        "Cannot partition buffered state any further: the distinct keys of "
        "one hash bucket and the rows being added exceed the row limit of a "
        "partition. Number of hash buckets: {}",
        routing_.numBuckets);
    if (!bufferedInput.empty()) {
      ops_->addInputToLeaf(*leaf.state, std::move(bufferedInput));
      leaf.rows = ops_->leafRowCount(*leaf.state);
    }
    return;
  }

  // Divide the leaf's buckets into as many equal parts as bring it within
  // the limits if its rows are spread evenly over them.
  auto requiredChildren =
      (totalRows + options_.maxRowsPerLeaf - 1) / options_.maxRowsPerLeaf;
  if (hasByteLimit()) {
    uint64_t totalBytes;
    if (!hasState) {
      totalBytes = ops_->newLeafSizeUpperBound(bufferedInput)->bytes;
    } else if (bufferedInput.empty()) {
      totalBytes = ops_->leafFlatSize(*leaves_[leafIndex].state);
    } else {
      totalBytes = ops_->estimatedMergedBytesUpperBound(
          *leaves_[leafIndex].state, bufferedInput);
    }
    requiredChildren = std::max<size_t>(
        requiredChildren,
        totalBytes / options_.maxBytesPerLeaf +
            (totalBytes % options_.maxBytesPerLeaf != 0));
  }
  const auto numChildren =
      std::max<size_t>(2, std::min(requiredChildren, numLeafBuckets));

  HashRouting split;
  split.keyIndices = routing_.keyIndices;
  split.seed = routing_.seed;
  split.numBuckets = routing_.numBuckets;
  split.numMostlyUnusedTables = routing_.numMostlyUnusedTables;
  split.bucketBounds.reserve(numChildren + 1);
  for (size_t child = 0; child <= numChildren; ++child) {
    split.bucketBounds.push_back(
        bucketBegin +
        static_cast<int32_t>(numLeafBuckets * child / numChildren));
  }

  auto storedPartitions = hasState
      ? ops_->repartitionLeaf(std::move(leaves_[leafIndex].state), split)
      : std::vector<std::unique_ptr<BufferedState>>(numChildren);
  auto incomingPartitions = bufferedInput.empty()
      ? std::vector<InputChunk>(numChildren)
      : ops_->routeInput(bufferedInput, split);
  VELOX_CHECK_EQ(storedPartitions.size(), numChildren);
  VELOX_CHECK_EQ(incomingPartitions.size(), numChildren);
  // If the first input of an empty leaf stays together, dividing it again
  // would most likely keep it together down to a single bucket, as when its
  // rows share one key. The leaf keeps its bucket range and takes the input
  // whole. It is checked against the limits once it knows its keys.
  if (!hasState &&
      std::any_of(
          incomingPartitions.begin(),
          incomingPartitions.end(),
          [&](const InputChunk& part) {
            return part.size() == bufferedInput.size();
          })) {
    incomingPartitions.clear();
    insert(leafIndex, std::move(bufferedInput), false);
    return;
  }
  bufferedInput = InputChunk{};

  // The children take the place of the leaf, in bucket order.
  std::vector<Leaf> children(numChildren);
  for (size_t child = 0; child < numChildren; ++child) {
    auto& childLeaf = children[child];
    childLeaf.bucketBegin = split.bucketBounds[child];
    childLeaf.bucketEnd = split.bucketBounds[child + 1];
    if (storedPartitions[child]) {
      childLeaf.rows = ops_->leafRowCount(*storedPartitions[child]);
      childLeaf.state = std::move(storedPartitions[child]);
    }
  }
  leaves_.erase(leaves_.begin() + leafIndex);
  leaves_.insert(
      leaves_.begin() + leafIndex,
      std::make_move_iterator(children.begin()),
      std::make_move_iterator(children.end()));
  routingStale_ = true;

  // A child that is still over the limit, as when all rows landed in it, is
  // split again. That moves the children after it, so go backwards.
  for (auto child = numChildren; child-- > 0;) {
    const auto childIndex = leafIndex + child;
    // insert() splits the child again if it does not fit together with its
    // share of the input, so the child is only checked here when it gets no
    // input.
    if (!incomingPartitions[child].empty()) {
      insert(childIndex, std::move(incomingPartitions[child]));
    } else {
      ensureLeafWithinLimit(childIndex);
    }
  }
}

void PartitionedBufferedState::ensureLeafWithinLimit(size_t leafIndex) {
  auto& leaf = leaves_[leafIndex];
  if (!leaf.state || !pastLimits(leafIndex)) {
    return;
  }
  if (ops_->compactLeaf(*leaf.state)) {
    leaf.rows = ops_->leafRowCount(*leaf.state);
    if (!pastLimits(leafIndex)) {
      return;
    }
  }
  splitLeafAndAddInput(leafIndex, InputChunk{});
}

bool PartitionedBufferedState::wouldPassLimits(
    size_t leafIndex,
    const InputChunk& input,
    size_t divisor) const {
  const auto& state = *leaves_[leafIndex].state;
  if (ops_->estimatedMergedRowUpperBound(state, input) >
      options_.maxRowsPerLeaf / divisor) {
    return true;
  }
  return hasByteLimit() &&
      ops_->estimatedMergedBytesUpperBound(state, input) >
      options_.maxBytesPerLeaf / divisor;
}

bool PartitionedBufferedState::pastLimits(size_t leafIndex) const {
  const auto& leaf = leaves_[leafIndex];
  return leaf.rows > options_.maxRowsPerLeaf ||
      (hasByteLimit() &&
       ops_->leafFlatSize(*leaf.state) > options_.maxBytesPerLeaf);
}

bool PartitionedBufferedState::newLeafCouldPassLimits(
    size_t leafIndex,
    const InputChunk& input) const {
  const auto& leaf = leaves_[leafIndex];
  if (leaf.bucketEnd - leaf.bucketBegin == 1) {
    return false;
  }
  const auto bound = ops_->newLeafSizeUpperBound(input);
  if (!bound.has_value()) {
    return false;
  }
  return bound->rows > options_.maxRowsPerLeaf ||
      (hasByteLimit() && bound->bytes > options_.maxBytesPerLeaf);
}

void PartitionedBufferedState::releaseMostlyUnusedTables() {
  if (*routing_.numMostlyUnusedTables == 0) {
    return;
  }
  for (auto& leaf : leaves_) {
    if (leaf.state) {
      numCopiedOutRows_ += ops_->releaseMostlyUnusedTables(*leaf.state);
    }
  }
}

void PartitionedBufferedState::updateRouting() {
  routing_.bucketBounds.clear();
  routing_.bucketBounds.reserve(leaves_.size() + 1);
  for (const auto& leaf : leaves_) {
    VELOX_DCHECK(
        routing_.bucketBounds.empty() ||
        routing_.bucketBounds.back() == leaf.bucketBegin);
    routing_.bucketBounds.push_back(leaf.bucketBegin);
  }
  routing_.bucketBounds.push_back(leaves_.back().bucketEnd);
  routingStale_ = false;
}

FlushableBufferedState::FlushableBufferedState(
    std::unique_ptr<BufferedStateOps> ops,
    size_t flushRowLimit,
    uint64_t flushByteLimit)
    : ops_(std::move(ops)),
      flushRowLimit_(flushRowLimit),
      flushByteLimit_(flushByteLimit) {
  VELOX_CHECK_NOT_NULL(ops_);
  VELOX_CHECK_GT(flushRowLimit_, 0);
}

void FlushableBufferedState::addInput(CudfVectorPtr rawInput) {
  if (!rawInput || rawInput->size() == 0) {
    return;
  }

  const auto numInputRows = rawInput->size();
  auto chunk = ops_->prepareInput(std::move(rawInput));
  if (chunk.empty()) {
    numInputRowsSinceFlush_ += numInputRows;
    return;
  }

  if (currentLeaf_ &&
      ops_->estimatedMergedRowUpperBound(*currentLeaf_, chunk) >
          flushRowLimit_) {
    // The leaf leaves without the rows of this input.
    finalizeActiveLeaf();
  }
  numInputRowsSinceFlush_ += numInputRows;

  if (currentLeaf_) {
    ops_->addInputToLeaf(*currentLeaf_, std::move(chunk));
  } else {
    currentLeaf_ = ops_->createLeaf(std::move(chunk));
    if (!currentLeaf_) {
      return;
    }
  }
  currentLeafRows_ = ops_->leafRowCount(*currentLeaf_);
  if (currentLeafRows_ > flushRowLimit_) {
    finalizeActiveLeaf();
  }
}

bool FlushableBufferedState::shouldFlushActiveLeaf() const {
  return currentLeaf_ && ops_->leafFlatSize(*currentLeaf_) > flushByteLimit_;
}

FlushableBufferedState::Output FlushableBufferedState::getOutput(
    bool noMoreInput) {
  if (auto output = popPendingOutput(); output.vector) {
    return output;
  }

  if (shouldFlushActiveLeaf()) {
    finalizeActiveLeaf();
    return popPendingOutput();
  }

  if (noMoreInput && currentLeaf_) {
    finalizeActiveLeaf();
    return popPendingOutput();
  }

  return {};
}

bool FlushableBufferedState::empty() const {
  return !currentLeaf_ && pendingOutputs_.empty();
}

FlushableBufferedState::Output FlushableBufferedState::popPendingOutput() {
  if (pendingOutputs_.empty()) {
    return {};
  }

  auto output = std::move(pendingOutputs_.front());
  pendingOutputs_.pop_front();
  return output;
}

void FlushableBufferedState::finalizeActiveLeaf() {
  if (!currentLeaf_) {
    return;
  }

  currentLeafRows_ = 0;
  auto output = ops_->finalizeLeaf(std::move(currentLeaf_));
  if (output) {
    pendingOutputs_.push_back({std::move(output), numInputRowsSinceFlush_});
    numInputRowsSinceFlush_ = 0;
  }
}

void recordPartialFlushStats(
    const FlushableBufferedState::Output& output,
    exec::OperatorStats& stats) {
  const int64_t numOutputRows = output.vector->size();
  const double aggregationPct = output.numInputRows == 0
      ? 0
      : (numOutputRows * 1.0) / output.numInputRows * 100;
  stats.addRuntimeStat(
      exec::HashAggregationStatNames::kFlushRowCount,
      RuntimeCounter(numOutputRows));
  stats.addRuntimeStat(
      exec::HashAggregationStatNames::kFlushTimes, RuntimeCounter(1));
  stats.addRuntimeStat(
      exec::HashAggregationStatNames::kPartialAggregationPct,
      RuntimeCounter(static_cast<int64_t>(aggregationPct)));
}

} // namespace facebook::velox::cudf_velox
