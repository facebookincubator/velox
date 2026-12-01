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

#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>
#include <iostream>
#include "velox/exec/HashJoinBridge.h"
#include "velox/experimental/wave/exec/Wave.h"

DEFINE_int32(
    wave_max_reader_batch_rows,
    80 * 1024,
    "Max batch for Wave table scan");

DEFINE_int32(
    wave_block_per_row_elements,
    2048,
    "A row given up on by a variable length function gets a thread block if "
    "its work (elements times the cost of an element) is at least this, else "
    "a warp unless few rows gave up");

namespace facebook::velox::wave {

std::string rowTypeString(const Type& type) {
  return "";
}

std::string AdvanceResult::toString() const {
  if (empty()) {
    return "AdvanceResult::empty";
  }
  return fmt::format(
      "AdvanceResult(.numRows={}, .isRetry={}, .sync={})",
      numRows,
      isRetry,
      syncDrivers       ? "drivers"
          : syncStreams ? "streams"
                        : "none");
}

void AbstractAggregation::reserveState(InstructionStatus& reservedState) {
  instructionStatus = reservedState;
  // A group by produces 8 bytes of grid level state and uses the main main
  // BlockStatus for lane status.
  reservedState.gridState += sizeof(AggregateReturn);
}

int32_t countErrors(BlockStatus* status, int32_t numBlocks, ErrorCode error) {
  int32_t count = 0;
  for (auto i = 0; i < numBlocks; ++i) {
    for (auto j = 0; j < status[i].numRows; ++j) {
      count += status[i].errors[j] == error;
    }
  }
  return count;
}

void restockAllocator(
    AggregateOperatorState& state,
    int32_t size,
    HashPartitionAllocator* allocator,
    Stream& stream) {
  VELOX_CHECK_LT(0, size);
  // If we can get rows by raising the row limit we do this first.
  int32_t adjustedSize = size - allocator->raiseRowLimits(size);
  if (adjustedSize <= 0) {
    TR(fmt::format(
        "Found {} rows of existing space", size / allocator->rowSize));
    return;
  }
  if (allocator->ranges[0].fixedFull) {
    state.ranges.push_back(std::move(allocator->ranges[0]));
    allocator->ranges[0] = std::move(allocator->ranges[1]);
  }
  auto buffer = state.arena->allocate<char>(size);
  state.buffers.push_back(buffer);
  AllocationRange newRange(
      reinterpret_cast<uintptr_t>(buffer->as<char>()),
      size,
      size,
      allocator->rowSize);
  clearFreeRowBits(newRange, stream);
  TR(fmt::format("Made range of {} rows", size / allocator->rowSize));
  if (allocator->ranges[0].empty()) {
    allocator->ranges[0] = std::move(newRange);
  } else {
    allocator->ranges[1] = std::move(newRange);
  }
}

void AggregateOperatorState::setSizesToSafe() {
  auto* table = hostTable();
  auto* allocators = hostAllocators();
  const auto partitions = static_cast<int32_t>(table->partitionMask + 1);
  int32_t bytesPerRow = allocators[0].rowSize;
  const auto spaceInTable =
      static_cast<int32_t>(table->maxEntries - table->numDistinct);
  auto allowedPerPartition = spaceInTable / partitions;
  for (auto i = 0; i < partitions; ++i) {
    auto availableInAllocator = allocators[i].availableFixed() / bytesPerRow;
    if (availableInAllocator > allowedPerPartition) {
      TR(fmt::format(
          "Trim avail from {} to {} rows\n",
          availableInAllocator,
          allowedPerPartition));
      allocators[i].trimRows(allowedPerPartition * bytesPerRow);
    }
  }
}

void resupplyHashTable(
    WaveStream& stream,
    const std::vector<WaveStream*>& otherStreams,
    AbstractInstruction& inst) {
  float kLoadFactor = 5 / 6.0;
  auto* agg = &inst.as<AbstractAggregation>();
  if (stream.mutableExclusiveProcessed()) {
    TR(&stream, "Resupply already processed");
    stream.mutableExclusiveProcessed() = false;
    return;
  }
  auto deviceStream = WaveStream::streamFromReserve();
  auto stateId = agg->state->id;
  auto* state = stream.operatorState(stateId)->as<AggregateOperatorState>();
  auto numSlots = [](GpuHashTableBase* t) {
    return (t->sizeMask + 1) * GpuBucketMembers::kNumSlots;
  };
  state->headerToHost(*deviceStream);
  VELOX_CHECK_EQ(state->hostHead()->debugActiveBlockCounter, 0);
  auto* hashTable = state->hostTable();
  std::vector<WaveStream*> allStreams = {&stream};
  allStreams.insert(allStreams.end(), otherStreams.begin(), otherStreams.end());
  int32_t numFailed = 0;
  bool first = true;
  for (auto* stream : allStreams) {
    auto* gridState =
        stream->gridStatus<AggregateReturn>(*inst.mutableInstructionStatus());
    if (!gridState) {
      TR(stream, "Does not yet have grid State");
      continue;
    }
    bool hasRetries = gridState->numDistinct != 0;
    auto* blockStatus = stream->hostBlockStatus();
    int32_t numBlocks =
        bits::roundUp(stream->numRows(), kBlockSize) / kBlockSize;
    auto numRetry =
        countErrors(blockStatus, numBlocks, ErrorCode::kInsufficientMemory);
    VELOX_CHECK_EQ(hasRetries, numRetry != 0);
    numFailed += numRetry;
    if (!first) {
      stream->mutableExclusiveProcessed() = true;
    }
    first = false;
  }
  int32_t rowSize = agg->rowSize();
  int32_t numPartitions = hashTable->partitionMask + 1;
  int64_t newTableSize =
      bits::nextPowerOfTwo((numFailed + hashTable->numDistinct) / kLoadFactor);
  int64_t newMaxDistinct = newTableSize * kLoadFactor;
  int64_t increment = (rowSize * (newMaxDistinct - hashTable->numDistinct)) /
      (numPartitions == 1 ? 1.0 : numPartitions * 0.8);
  TR(&stream,
     fmt::format(
         "resupply: size={} newSize={} increment={} numFailed={} ht={}\n",
         numSlots(hashTable),
         newTableSize,
         increment,
         numFailed,
         (void*)hashTable));
  for (auto i = 0; i < numPartitions; ++i) {
    auto* allocator = &state->hostAllocators()[i];
    // Many concurrent failed allocation attempts can leave the fill way past
    // limit. Reset fills to limits if over limit.
    allocator->clearOverflows();
    if (allocator->availableFixed() < increment) {
      restockAllocator(
          *state, static_cast<int32_t>(increment), allocator, *deviceStream);
    }
  }
  bool rehash = false;
  WaveBufferPtr oldBuckets;
  int32_t numOldBuckets;
  // Rehash if close to max. We can have growth from variable length
  // accumulators so rehash is not always right.
  if (newTableSize > numSlots(hashTable)) {
    oldBuckets = std::move(state->buckets);
    numOldBuckets = hashTable->sizeMask + 1;
    state->buckets = state->arena->allocate<GpuBucketMembers>(
        newTableSize / GpuBucketMembers::kNumSlots);
    deviceStream->memset(state->buckets->as<char>(), 0, state->buckets->size());
    hashTable->sizeMask = (newTableSize / GpuBucketMembers::kNumSlots) - 1;
    hashTable->buckets = state->buckets->as<GpuBucket>();
    hashTable->maxEntries = newTableSize * kLoadFactor;
    rehash = true;
  }
  state->setSizesToSafe();
  state->headerToDevice(*deviceStream);
  if (rehash) {
    AggregationControl control;
    control.head = state->deviceHead;
    control.oldBuckets = oldBuckets->as<char>();
    control.numOldBuckets = numOldBuckets;
    auto* exe = stream.executableByInstruction(&inst);
    VELOX_CHECK_NOT_NULL(exe);
    auto* program = exe->programShared.get();
    auto entryPointIdx = program->entryPointIdxBySerial(agg->serial);
    reinterpret_cast<WaveKernelStream*>(deviceStream.get())
        ->setupAggregation(control, entryPointIdx, program->kernel());
  }
  deviceStream->wait();
  if (rehash) {
    TR(&stream, fmt::format("rehashed {}\n", (void*)state->hashTable));
  }
  WaveStream::releaseStream(std::move(deviceStream));
}

AdvanceResult AbstractAggregation::canAdvance(
    WaveStream& stream,
    LaunchControl* control,
    OperatorState* state,
    int32_t instructionIdx) const {
  if (keys.empty()) {
    return {};
  }
  auto gridState = stream.gridStatus<AggregateReturn>(instructionStatus);
  if (!gridState) {
    // There is no state if there has been no launch. Not continuable.
    return {};
  }
  if (gridState->numDistinct) {
    TR(&stream, fmt::format("agg need retry: card={}", gridState->numDistinct));
    stream.checkBlockStatuses();
    stream.clearGridStatus<AggregateReturn>(instructionStatus);
    // The hash table needs memory or rehash. Request a Task-wide break to
    // resupply the device side hash table.
    return {
        .numRows = stream.numRows(),
        .continueLabel = continueLabel,
        .isRetry = true,
        .syncDrivers = true,
        .updateStatus = resupplyHashTable,
        .reason = state};
  }
  return {};
}

std::function<std::shared_ptr<OperatorState>(WaveStream& stream)>
AbstractAggregation::stateCreateFunction() {
  return [inst = this](WaveStream& stream) -> std::shared_ptr<OperatorState> {
    auto newState =
        std::make_shared<AggregateOperatorState>(stream.arenaShared());
    newState->isGrouped = !inst->keys.empty();
    newState->rowSize = inst->rowSize();
    newState->maxReadStreams = inst->maxReadStreams;
    stream.makeAggregate(*inst, *newState);
    return newState;
  };
}

std::pair<int64_t, int64_t> countResultRows(
    std::vector<AllocationRange>& ranges,
    int32_t rowSize) {
  int64_t count = 0;
  int64_t bytes = 0;
  for (auto& range : ranges) {
    auto bits = reinterpret_cast<uint64_t*>(range.base);
    int32_t numFree = bits::countBits(bits, 0, range.firstRowOffset * 8);
    if (numFree) {
      TR(fmt::format("freeRows={}\n", numFree));
    }
    auto n = ((range.rowOffset - range.firstRowOffset) / rowSize) - numFree;
    count += n;
    bytes += n * rowSize + (range.capacity - range.stringOffset);
  }
  return {count, bytes};
}

int32_t makeResultRows(
    AllocationRange* ranges,
    int32_t numRanges,
    int32_t rowSize,
    int32_t maxRows,
    int32_t& startRange,
    int32_t& startRow,
    uintptr_t* result) {
  int32_t fill = 0;
  for (; startRange < numRanges; ++startRange) {
    auto& range = ranges[startRange];
    uint64_t* bits = reinterpret_cast<uint64_t*>(range.base);
    auto firstRowOffset = range.firstRowOffset;
    uint32_t offset = startRow * rowSize + firstRowOffset;
    uint32_t limit = range.rowOffset - rowSize;
    for (; offset <= limit; offset += rowSize, ++startRow) {
      if (bits::isBitSet(bits, startRow)) {
        continue;
      }
      result[fill++] = range.base + offset;
      if (fill >= maxRows) {
        ++startRow;
        return fill;
      }
    }
    startRow = 0;
  }
  return fill;
}

void allocatorsToRanges(AggregateOperatorState* aggState) {
  auto* allocators = aggState->hostAllocators();
  const auto numPartitions =
      static_cast<int32_t>(aggState->hostTable()->partitionMask + 1);
  for (auto i = 0; i < numPartitions; ++i) {
    for (auto j = 0; j < 2; j++) {
      if (!allocators[i].ranges[j].empty()) {
        aggState->ranges.push_back(std::move(allocators[i].ranges[j]));
        aggState->ranges.back().clearOverflows(aggState->rowSize);
      }
    }
  }
}

AdvanceResult AbstractReadAggregation::canAdvance(
    WaveStream& stream,
    LaunchControl* control,
    OperatorState* state,
    int32_t instructionIdx) const {
  AdvanceResult result;
  auto* aggState = reinterpret_cast<AggregateOperatorState*>(state);
  int32_t batchSize = FLAGS_wave_max_reader_batch_rows;
  int32_t rowSize = aggState->rowSize;
  std::lock_guard<std::mutex> l(aggState->mutex);
  if (aggState->isGrouped) {
    auto maxReadStreams = aggState->maxReadStreams;
    auto streamIdx = stream.streamIdx();
    if (streamIdx >= maxReadStreams) {
      return result;
    }
    auto deviceStream = WaveStream::streamFromReserve();
    // On first continue set up the device side row ranges.
    if (aggState->isNew) {
      aggState->isNew = false;
      aggState->headerToHost(*deviceStream);
      allocatorsToRanges(aggState);
      aggState->rangeIdx = 0;
      aggState->rowIdx = 0;
      auto [r, b] = countResultRows(aggState->ranges, rowSize);
      aggState->numRows = r;
      aggState->bytes = b;
      aggState->resultRowPointers =
          aggState->arena->allocate<int64_t*>(maxReadStreams);
      auto* head = aggState->hostHead();
      head->numReadStreams = maxReadStreams;
      head->resultRowPointers = aggState->resultRowPointers->as<uintptr_t*>();
      aggState->resultRows.resize(maxReadStreams);
      deviceStream->memset(
          aggState->resultRowPointers->as<char>(),
          0,
          maxReadStreams * sizeof(void*));
      aggState->headerToDevice(*deviceStream);
      aggState->temp =
          getSmallTransferArena().allocate<int64_t*>(batchSize + 1);
    }
    int64_t* tempPtr;
    if (!aggState->resultRows[streamIdx]) {
      aggState->resultRows[streamIdx] =
          aggState->arena->allocate<int64_t*>(batchSize + 1);

      // Put the new array in the per-stream array in device side state.
      tempPtr = aggState->resultRows[streamIdx]->as<int64_t>();
      deviceStream->hostToDeviceAsync(
          aggState->resultRowPointers->as<int64_t*>() + streamIdx,
          &tempPtr,
          sizeof(tempPtr));
    }
    auto numRows = makeResultRows(
        aggState->ranges.data(),
        aggState->ranges.size(),
        rowSize,
        batchSize,
        aggState->rangeIdx,
        aggState->rowIdx,
        aggState->temp->as<uintptr_t>() + 1);
    aggState->temp->as<uintptr_t>()[0] = numRows;
    if (numRows == 0) {
      return result;
    }
    deviceStream->hostToDeviceAsync(
        aggState->resultRows[streamIdx]->as<char>(),
        aggState->temp->as<char>(),
        (numRows + 1) * sizeof(int64_t*));
    deviceStream->wait();
    result.numRows = numRows;
    return result;
  }

  // Single row case.
  if (aggState->isNew) {
    aggState->isNew = false;
    result.numRows = 1;
    result.continueLabel = continueLabel;
    return result;
  }
  return result;
}

AdvanceResult AbstractHashJoinExpand::canAdvance(
    WaveStream& stream,
    LaunchControl* control,
    OperatorState* state,
    int32_t instructionIdx) const {
  auto* gridStatus = stream.gridStatus<HashJoinExpandGridStatus>(status);
  if (!gridStatus) {
    return {};
  }
  if (gridStatus->anyContinuable) {
    stream.clearGridStatus<HashJoinExpandGridStatus>(status);
    return AdvanceResult{
        .numRows = bits::roundUp(stream.numRows(), kBlockSize),
        .continueLabel = continueLabel,
        .isRetry = true};
  }
  return {};
}

void AbstractHashJoinExpand::reserveState(InstructionStatus& state) {
  // 8 bytes per grid.
  status.gridState = state.gridState;
  state.gridState += 8;
  // 8 bytes per lane. 8 for the next
  // row pointer to look at.
  status.blockState = state.blockState;
  state.blockState += kBlockSize * 8;
}

exec::BlockingReason AbstractHashJoinExpand::isBlocked(
    WaveStream& stream,
    OperatorState* state,
    ContinueFuture* future) const {
  if (state) {
    return exec::BlockingReason::kNotBlocked;
  }
  auto hashBuildResult = joinBridge->tableOrFuture(future);
  if (!hashBuildResult.has_value()) {
    VELOX_CHECK(future->valid());
    return exec::BlockingReason::kWaitForJoinBuild;
  }
  auto* map = stream.taskStateMap();
  map->addIfNew(state->id, hashBuildResult.value().waveTable);
  return exec::BlockingReason::kNotBlocked;
}

void AbstractHashBuild::reserveState(InstructionStatus& state) {
  // 8 bytes per grid.
  status.gridState = state.gridState;
  state.gridState += 8;
}

void resupplyJoinTable(
    WaveStream& stream,
    const std::vector<WaveStream*>& otherStreams,
    AbstractInstruction& inst) {
  auto* build = &inst.as<AbstractHashBuild>();
  if (stream.mutableExclusiveProcessed()) {
    TR(&stream, "Build resupply already processed");
    stream.mutableExclusiveProcessed() = false;
    return;
  }
  auto deviceStream = WaveStream::streamFromReserve();
  auto stateId = build->state->id;
  auto* state = stream.operatorState(stateId)->as<HashTableHolder>();
  state->headerToHost(*deviceStream);
  VELOX_CHECK_EQ(state->hostHead()->debugActiveBlockCounter, 0);
  auto* hashTable = state->hostTable();
  std::vector<WaveStream*> allStreams = {&stream};
  allStreams.insert(allStreams.end(), otherStreams.begin(), otherStreams.end());
  int32_t numFailed = 0;
  bool first = true;
  for (auto* stream : allStreams) {
    auto* gridState =
        stream->gridStatus<BuildReturn>(*inst.mutableInstructionStatus());
    if (!gridState) {
      TR(stream, "Does not yet have grid State");
      continue;
    }
    bool hasRetries = gridState->needMore;
    auto* blockStatus = stream->hostBlockStatus();
    int32_t numBlocks =
        bits::roundUp(stream->numRows(), kBlockSize) / kBlockSize;
    auto numRetry =
        countErrors(blockStatus, numBlocks, ErrorCode::kInsufficientMemory);
    VELOX_CHECK_EQ(hasRetries, numRetry != 0);
    numFailed += numRetry;
    if (!first) {
      stream->mutableExclusiveProcessed() = true;
    }
    first = false;
  }
  int32_t rowSize = build->rowSize();
  int32_t numPartitions = hashTable->partitionMask + 1;

  int64_t increment = (rowSize * (numFailed + 1000000)) *
      (numPartitions == 1 ? 1.0 : numPartitions * 0.8);
  TR(&stream,
     fmt::format(
         "resupply: increment ={} numFailed={} ht={}\n",
         increment,
         numFailed,
         (void*)state->hashTable));
  for (auto i = 0; i < numPartitions; ++i) {
    auto* allocator = &state->hostAllocators()[i];
    // Many concurrent failed allocation attempts can leave the fill way past
    // limit. Reset fills to limits if over limit.
    allocator->clearOverflows();
    if (allocator->availableFixed() < increment) {
      restockAllocator(
          *state, static_cast<int32_t>(increment), allocator, *deviceStream);
    }
  }
  state->headerToDevice(*deviceStream);
  deviceStream->wait();
  WaveStream::releaseStream(std::move(deviceStream));
}

namespace {
folly::Synchronized<folly::F14FastMap<int32_t, std::string>>& kernelMessages() {
  static folly::Synchronized<folly::F14FastMap<int32_t, std::string>> messages;
  return messages;
}
} // namespace

void registerKernelMessage(int32_t key, std::string message) {
  auto messages = kernelMessages().wlock();
  auto it = messages->find(key);
  VELOX_CHECK(
      it == messages->end() || it->second == message,
      "Duplicate message registration for key {}",
      key);
  (*messages)[key] = std::move(message);
}

std::string kernelMessage(int32_t key) {
  auto messages = kernelMessages().rlock();
  auto it = messages->find(key);
  if (it == messages->end()) {
    return fmt::format("No message for code {}", key);
  }
  return it->second;
}

namespace {
std::atomic<int64_t> varlenRetryCounter{0};
std::atomic<int64_t> varlenGiveUpCounter{0};
std::atomic<int64_t> varlenBlockPerRowCounter{0};
std::atomic<int64_t> varlenWarpPerRowCounter{0};
} // namespace

int64_t numVarlenBlockPerRowRows() {
  return varlenBlockPerRowCounter;
}

int64_t numVarlenWarpPerRowRows() {
  return varlenWarpPerRowCounter;
}

int64_t numVarlenRetries() {
  return varlenRetryCounter;
}

int64_t numVarlenGiveUpKernels() {
  return varlenGiveUpCounter;
}

int64_t numVarlenUnitsAllocated() {
  return WaveVector::numVarlenUnitsAllocated();
}

int64_t numVarlenInstallments() {
  return WaveVector::numVarlenInstallments();
}

namespace {
// Returns true if a row given up on with 'work' gets a thread block, false
// for a warp. 'fewRows' is true if the rows given up on in the launch would
// leave most of the GPU idle with a warp each.
bool isBlockPerRow(int64_t work, bool fewRows) {
  constexpr int64_t kMinBlockWork = 4 * 32;
  return work >= FLAGS_wave_block_per_row_elements ||
      (fewRows && work >= kMinBlockWork);
}

// Runs the parallel kernel of 'inst' for the rows given up on in
// 'allocator'. Each row gets a thread block or a warp by its work, see
// isBlockPerRow(). Returns after the kernel is complete. Throws if the kernel
// raised an error.
void runGiveUps(
    const AbstractVarlen& inst,
    WaveStream& stream,
    Executable& exe,
    LaunchControl* control,
    VarlenAllocator& allocator) {
  VELOX_CHECK_GE(
      inst.parallelEntryPoint,
      0,
      "Rows given up on but no parallel kernel: {}",
      inst.toString());
  VELOX_CHECK_NOT_NULL(control);
  const int32_t numRows = allocator.numGiveUp;
  auto* device = currentDevice();
  const int64_t residentThreads =
      static_cast<int64_t>(device->numSM) * device->maxThreadsPerSM;
  const bool fewRows = static_cast<int64_t>(numRows) * 32 < residentThreads / 2;
  std::vector<int32_t> blockRows;
  std::vector<int32_t> warpRows;
  for (auto i = 0; i < numRows; ++i) {
    (isBlockPerRow(allocator.giveUpWork[i], fewRows) ? blockRows : warpRows)
        .push_back(allocator.giveUpRows[i]);
  }
  varlenBlockPerRowCounter += static_cast<int64_t>(blockRows.size());
  varlenWarpPerRowCounter += static_cast<int64_t>(warpRows.size());
  constexpr int32_t kWarpsPerBlock = kBlockSize / 32;
  const auto numWarpBlocks =
      static_cast<int32_t>(bits::roundUp(warpRows.size(), kWarpsPerBlock)) /
      kWarpsPerBlock;
  const auto numBlocks = static_cast<int32_t>(blockRows.size()) + numWarpBlocks;
  auto buffer = stream.arena().allocate<char>(
      sizeof(int32_t) * numRows + sizeof(VarlenDispatch) * numBlocks + 8);
  auto* rows = buffer->as<int32_t>();
  std::copy(blockRows.begin(), blockRows.end(), rows);
  std::copy(warpRows.begin(), warpRows.end(), rows + blockRows.size());
  auto* dispatch = reinterpret_cast<VarlenDispatch*>(
      buffer->as<char>() + bits::roundUp(sizeof(int32_t) * numRows, 8));
  for (auto i = 0; i < blockRows.size(); ++i) {
    dispatch[i] = {.first = i, .count = 1, .blockPerRow = 1, .pad = 0};
  }
  for (auto i = 0; i < numWarpBlocks; ++i) {
    const auto first =
        static_cast<int32_t>(blockRows.size()) + i * kWarpsPerBlock;
    dispatch[blockRows.size() + i] = {
        .first = first,
        .count = std::min(kWarpsPerBlock, numRows - first),
        .blockPerRow = 0,
        .pad = 0};
  }
  VarlenParallelParams params{
      *control->toHost(control->params.operands), rows, dispatch};
  void* args[] = {&params};
  auto deviceStream = WaveStream::streamFromReserve();
  VELOX_CHECK_NOT_NULL(exe.programShared);
  exe.programShared->kernel()->launch(
      inst.parallelEntryPoint,
      numBlocks,
      kBlockSize,
      0,
      deviceStream.get(),
      args);
  deviceStream->wait();
  WaveStream::releaseStream(std::move(deviceStream));
  stream.stats().numKernels++;
  if (allocator.giveUpError != 0) {
    VELOX_USER_FAIL(kernelMessage(
        static_cast<int32_t>(allocator.giveUpError & 0xffffffff)));
  }
}
} // namespace

bool AbstractVarlen::needsRetry(WaveStream& stream) const {
  auto* exe = stream.executableByInstruction(this);
  if (!exe) {
    return false;
  }
  auto* vector = exe->operandVector(result->id);
  return vector && vector->varlenNeedsRetry();
}

AdvanceResult AbstractVarlen::canAdvance(
    WaveStream& stream,
    LaunchControl* control,
    OperatorState* /*state*/,
    int32_t /*instructionIdx*/) const {
  auto* exe = stream.executableByInstruction(this);
  if (!exe) {
    return {};
  }
  auto* vector = exe->operandVector(result->id);
  if (!vector || !vector->varlen()) {
    return {};
  }
  auto& allocator = *vector->varlen();
  vector->countVarlenUnits();
  if (!vector->varlenNeedsRetry()) {
    return {};
  }
  ++varlenRetryCounter;
  if (allocator.numGiveUp > 0) {
    ++varlenGiveUpCounter;
    runGiveUps(*this, stream, *exe, control, allocator);
    allocator.numGiveUp = 0;
    allocator.giveUpElements = 0;
    vector->countVarlenUnits();
  }
  vector->growVarlen();
  vector->clearVarlenOutcome();
  return {
      .numRows = stream.numRows(),
      .continueLabel = continueLabel,
      .isRetry = true};
}

std::string AbstractVarlen::toString() const {
  return fmt::format(
      "AbstractVarlen result={} label={}", result->toString(), continueLabel);
}

AdvanceResult AbstractHashBuild::canAdvance(
    WaveStream& stream,
    LaunchControl* control,
    OperatorState* state,
    int32_t instructionIdx) const {
  auto gridState = stream.gridStatus<BuildReturn>(status);
  if (!gridState) {
    // There is no state if there has been no launch. Not continuable.
    return {};
  }
  if (gridState->needMore) {
    TR(&stream, "Build need more retry: card={}");
    stream.checkBlockStatuses();
    stream.clearGridStatus<BuildReturn>(status);
    // The hash table needs memory. Request a Task-wide break to
    // resupply the device side hash table.
    return {
        .numRows = stream.numRows(),
        .continueLabel = continueLabel,
        .isRetry = true,
        .syncDrivers = true,
        .updateStatus = resupplyJoinTable,
        .reason = state};
  }
  return {};
}

int32_t allocatedRowBytes(const AllocationRange& range) {
  return range.rowOffset - range.firstRowOffset;
}

void AbstractHashBuild::pipelineFinished(WaveStream& stream, Program* program) {
  auto deviceStream = WaveStream::streamFromReserve();
  auto stateId = state->id;
  auto state = std::dynamic_pointer_cast<HashTableHolder>(
      stream.operatorStateShared(stateId));
  state->headerToHost(*deviceStream);
  auto* hashTable = state->hostTable();
  allocatorsToRanges(state.get());
  int64_t numRows = 0;
  for (auto i = 0; i < state->ranges.size(); ++i) {
    numRows += allocatedRowBytes(state->ranges[i]);
  }
  numRows /= state->rowSize;
  int64_t newTableSize =
      std::max<int64_t>(64, bits::nextPowerOfTwo((numRows / 4) * 5));
  auto tableBuffer = state->arena->allocate<GpuBucketMembers>(
      newTableSize / GpuBucketMembers::kNumSlots);
  state->buffers.push_back(tableBuffer);
  deviceStream->memset(tableBuffer->as<char>(), 0, tableBuffer->size());
  hashTable->sizeMask = (newTableSize / GpuBucketMembers::kNumSlots) - 1;
  hashTable->buckets = tableBuffer->as<GpuBucket>();
  hashTable->maxEntries = newTableSize;

  state->setSizesToSafe();
  state->headerToDevice(*deviceStream);

  auto entryPointIdx = program->entryPointIdxBySerial(serial);

  struct BuildArgs {
    BuildArgs() = default;
    BuildArgs(GpuHashTableBase* table, void* rows, int32_t numRows)
        : table(table), rows(rows), numRows(numRows) {
      voids[0] = &this->table;
      voids[1] = &this->rows;
      voids[2] = &this->numRows;
    }
    GpuHashTableBase* table;
    void* rows;
    int32_t numRows;
    void* voids[3];
  };

  std::vector<BuildArgs> buildArgs(state->ranges.size());
  for (auto i = 0; i < state->ranges.size(); ++i) {
    buildArgs[i] = BuildArgs(
        state->hashTable,
        reinterpret_cast<void*>(
            state->ranges[i].base + state->ranges[i].firstRowOffset),
        allocatedRowBytes(state->ranges[i]) / state->rowSize);
    auto numBlocks =
        bits::roundUp(buildArgs[i].numRows, kBlockSize) / kBlockSize;
    if (numBlocks == 0) {
      continue;
    }
    program->kernel()->launch(
        entryPointIdx,
        numBlocks,
        kBlockSize,
        0,
        deviceStream.get(),
        buildArgs[i].voids);
  }

  deviceStream->wait();
  TR(&stream, fmt::format("Built {}\n", (void*)state->hashTable));
  WaveStream::releaseStream(std::move(deviceStream));
  joinBridge->setHashTable(std::move(state), false);
}

std::function<std::shared_ptr<OperatorState>(WaveStream& stream)>
AbstractHashBuild::stateCreateFunction() {
  return [inst = this](WaveStream& stream) -> std::shared_ptr<OperatorState> {
    auto newState = std::make_shared<HashTableHolder>(stream.arenaShared());
    newState->isGrouped = true;
    newState->rowSize = inst->rowSize();
    newState->maxReadStreams = 0;
    stream.makeHashBuild(*inst, *newState);
    return newState;
  };
}

} // namespace facebook::velox::wave
