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

#include "velox/experimental/wave/common/Scan.cuh"
#include "velox/experimental/wave/exec/ExprKernel.h"
#include "velox/experimental/wave/exec/Varlen.cuh"
#include "velox/experimental/wave/vector/Operand.h"

namespace facebook::velox::wave {

template <typename T>
inline T* __device__ gridStatus(const WaveShared* shared, int32_t gridState) {
  return reinterpret_cast<T*>(
      roundUp(
          reinterpret_cast<uintptr_t>(
              &shared->status
                   [shared->numBlocks - (shared->blockBase / kBlockSize)]),
          8) +
      gridState);
}

/// Sets the lane status to kError. If 'errorSink' is nullptr, the kernel
/// fails with 'messageEnum'. Otherwise the error is deferred: inside TRY, or
/// inside a null propagating expression, where a null elsewhere in the
/// expression cancels it. The first message is kept in '*errorSink'.
inline __device__ void setError(
    WaveShared* shared,
    ErrorCode& laneStatus,
    int32_t* errorSink,
    int32_t messageEnum,
    int64_t extra = 0) {
  laneStatus = ErrorCode::kError;
  if (errorSink) {
    if (*errorSink == 0) {
      *errorSink = messageEnum;
    }
    return;
  }
  auto* error = gridStatus<KernelError>(shared, 0);
  atomicMax(
      &error->errorKey,
      errorKey(
          shared->blockBase + static_cast<int32_t>(threadIdx.x), messageEnum));
}

/// Sets 'result' to 'x' + 'y'. Returns true if the sum does not fit in T.
template <typename T>
__device__ inline bool addOverflows(T x, T y, T& result) {
  if constexpr (sizeof(T) < sizeof(int64_t)) {
    const int64_t wide = static_cast<int64_t>(x) + y;
    result = static_cast<T>(wide);
    return wide != result;
  } else {
    result =
        static_cast<T>(static_cast<uint64_t>(x) + static_cast<uint64_t>(y));
    return ((x ^ result) & (y ^ result)) < 0;
  }
}

/// Sets 'result' to 'x' - 'y'. Returns true if the difference does not fit
/// in T.
template <typename T>
__device__ inline bool subtractOverflows(T x, T y, T& result) {
  if constexpr (sizeof(T) < sizeof(int64_t)) {
    const int64_t wide = static_cast<int64_t>(x) - y;
    result = static_cast<T>(wide);
    return wide != result;
  } else {
    result =
        static_cast<T>(static_cast<uint64_t>(x) - static_cast<uint64_t>(y));
    return ((x ^ y) & (x ^ result)) < 0;
  }
}

/// Sets 'result' to 'x' * 'y'. Returns true if the product does not fit in
/// T.
template <typename T>
__device__ inline bool multiplyOverflows(T x, T y, T& result) {
  if constexpr (sizeof(T) < sizeof(int64_t)) {
    const int64_t wide = static_cast<int64_t>(x) * y;
    result = static_cast<T>(wide);
    return wide != result;
  } else {
    result =
        static_cast<T>(static_cast<uint64_t>(x) * static_cast<uint64_t>(y));
    return __mul64hi(x, y) != (result >> 63);
  }
}

template <typename T>
inline T* __device__
gridStatus(const WaveShared* shared, const InstructionStatus& status) {
  return gridStatus<T>(shared, status.gridState);
}

/// Returns a pointer to the first byte of block level status in the extra
/// status area above the BlockStatus array for the current block.
template <typename T>
inline T* __device__ blockStatus(
    const WaveShared* shared,
    int32_t gridStatusSize,
    int32_t blockStatusOffset,
    int32_t blockStatusSize = sizeof(T)) {
  return reinterpret_cast<T*>(
      roundUp(
          reinterpret_cast<uintptr_t>(shared->status) +
              shared->numBlocks * sizeof(BlockStatus),
          8) +
      gridStatusSize + (blockStatusOffset * shared->numBlocks) +
      (blockStatusSize * (shared->blockBase / kBlockSize)));
}

inline bool __device__ laneActive(ErrorCode code) {
  return static_cast<uint8_t>(code) <=
      static_cast<uint8_t>(ErrorCode::kContinue);
}

template <typename T>
__device__ inline T& flatValue(void* base, int32_t blockBase) {
  return reinterpret_cast<T*>(base)[blockBase + threadIdx.x];
}

/// Returns true if operand is non null. Sets 'value' to the value of the
/// operand.
template <typename T>
__device__ __forceinline__ bool operandOrNull(
    Operand** operands,
    OperandIndex opIdx,
    int32_t blockBase,
    T& value) {
  auto op = operands[opIdx];
  auto index = threadIdx.x;
  if (auto indicesInOp = op->indices) {
    auto indices = indicesInOp[blockBase / kBlockSize];
    if (indices) {
      index = indices[index];
      if (index == kNullIndex) {
        return false;
      }
    } else {
      index += blockBase;
    }
  } else {
    index = (index + blockBase) & op->indexMask;
  }
  if (op->nulls && op->nulls[index] == kNull) {
    return false;
  }
  value = ValueAt<T>::get(op, index);
  return true;
}

template <bool kMayWrap, typename T>
bool __device__ __forceinline__ valueOrNull(
    Operand** operands,
    OperandIndex opIdx,
    int32_t blockBase,
    T& value) {
  auto op = operands[opIdx];
  auto index = threadIdx.x;
  if (!kMayWrap) {
    index = (index + blockBase) & op->indexMask;
    if (op->nulls && op->nulls[index] == kNull) {
      return false;
    }
    value = ValueAt<T>::get(op, index);
    return true;
  }
  if (auto indicesInOp = op->indices) {
    auto indices = indicesInOp[blockBase / kBlockSize];
    if (indices) {
      index = indices[index];
      if (index == kNullIndex) {
        return false;
      }
    } else {
      index += blockBase;
    }
  } else {
    index = (index + blockBase) & op->indexMask;
  }
  if (op->nulls && op->nulls[index] == kNull) {
    return false;
  }
  value = ValueAt<T>::get(op, index);
  return true;
}

template <bool kMayWrap, typename T>
void __device__ __forceinline__ loadValueOrNull(
    Operand** operands,
    OperandIndex opIdx,
    int32_t blockBase,
    T& value,
    uint32_t& nulls) {
  nulls = (nulls & ~(1U << (opIdx & 31))) |
      (static_cast<uint32_t>(
           valueOrNull<kMayWrap>(operands, opIdx, blockBase, value))
       << (opIdx & 31));
}

template <bool kMayWrap, typename T>
T __device__ __forceinline__
nonNullOperand(Operand** operands, OperandIndex opIdx, int32_t blockBase) {
  auto op = operands[opIdx];
  auto index = threadIdx.x;
  if (!kMayWrap) {
    index = (index + blockBase) & op->indexMask;
    return ValueAt<T>::get(op, index);
  }
  if (auto indicesInOp = op->indices) {
    auto indices = indicesInOp[blockBase / kBlockSize];
    if (indices) {
      index = indices[index];
    } else {
      index += blockBase;
    }
  } else {
    index = (index + blockBase) & op->indexMask;
  }
  return ValueAt<T>::get(op, index);
}

bool __device__ __forceinline__
setRegisterNull(uint32_t& flags, int8_t bit, bool isNull) {
  if (isNull) {
    flags &= ~(1 << bit);
  }
  return isNull;
}

bool __device__ __forceinline__ isRegisterNull(uint32_t flags, int8_t bit) {
  return 0 == (flags & (1 << bit));
}

template <typename T>
__device__ inline T&
flatOperand(Operand** operands, OperandIndex opIdx, int32_t blockBase) {
  auto* op = operands[opIdx];
  if (op->nulls) {
    op->nulls[blockBase + threadIdx.x] = kNotNull;
  }
  return reinterpret_cast<T*>(op->base)[blockBase + threadIdx.x];
}

/// Clears 'bit' from 'flags' if notNull is false. Returns true if bit cleared.
bool __device__ __forceinline__
setNullRegister(uint32_t& flags, int8_t bit, bool notNull) {
  if (!notNull) {
    flags &= ~(1 << bit);
  }
  return !notNull;
}

/// Sets the lane's result to null for opIdx.
__device__ inline void
resultNull(Operand** operands, OperandIndex opIdx, int32_t blockBase) {
  auto* op = operands[opIdx];
  op->nulls[blockBase + threadIdx.x] = kNull;
}

__device__ inline void setNull(
    Operand** operands,
    OperandIndex opIdx,
    int32_t blockBase,
    bool isNull) {
  auto* op = operands[opIdx];
  op->nulls[blockBase + threadIdx.x] = isNull ? kNull : kNotNull;
}

template <typename T>
__device__ inline T&
flatResult(Operand** operands, OperandIndex opIdx, int32_t blockBase) {
  auto* op = operands[opIdx];
  if (op->nulls) {
    op->nulls[blockBase + threadIdx.x] = kNotNull;
  }
  return reinterpret_cast<T*>(op->base)[blockBase + threadIdx.x];
}

template <typename T>
__device__ inline T& flatResult(Operand* op, int32_t blockBase) {
  return flatResult<T>(&op, 0, blockBase);
}

/// Stores 'value' as the lane's result in 'opIdx' and sets it not null.
template <typename T>
__device__ inline void storeResult(
    Operand** operands,
    OperandIndex opIdx,
    int32_t blockBase,
    const T& value) {
  auto* op = operands[opIdx];
  if (op->nulls) {
    op->nulls[blockBase + threadIdx.x] = kNotNull;
  }
  StoreAt<T>::put(op, blockBase + threadIdx.x, value);
}

/// Returns true if the lane's result in the variable length result 'opIdx' was
/// computed by an earlier launch or by a parallel kernel.
__device__ inline bool
varlenRowDone(Operand** operands, OperandIndex opIdx, int32_t blockBase) {
  auto state = operands[opIdx]->varlen->rowState[blockBase + threadIdx.x];
  return state == static_cast<uint8_t>(VarlenRowState::kDone) ||
      state == static_cast<uint8_t>(VarlenRowState::kGiveUpDone);
}

/// Returns true if the parallel kernel raised an error inside TRY for the
/// lane's row of the variable length result 'opIdx'.
__device__ inline bool
varlenRowError(Operand** operands, OperandIndex opIdx, int32_t blockBase) {
  return operands[opIdx]->varlen->rowState[blockBase + threadIdx.x] ==
      static_cast<uint8_t>(VarlenRowState::kGiveUpError);
}

/// Records that a lane of this kernel ran out of space or gave up, so that
/// kernels launched after it in the wave do nothing until the retry.
__device__ inline void setRetryPending(WaveShared* shared) {
  if (shared->retryPending) {
    *shared->retryPending = shared->launchSeq;
  }
}

/// Returns true if the call with the variable length result 'opIdx' turned
/// the lane off in the previous launch: the row ran out of space or gave up.
/// The kernel box of the call runs again for the lane.
__device__ inline bool
varlenRowRetry(Operand** operands, OperandIndex opIdx, int32_t blockBase) {
  auto state = operands[opIdx]->varlen->rowState[blockBase + threadIdx.x];
  return state >= static_cast<uint8_t>(VarlenRowState::kNoSpace);
}

__device__ inline void setVarlenRowState(
    Operand** operands,
    OperandIndex opIdx,
    int32_t blockBase,
    VarlenRowState state) {
  operands[opIdx]->varlen->rowState[blockBase + threadIdx.x] =
      static_cast<uint8_t>(state);
}

#define GENERATED_PREAMBLE(blockOffset)                                        \
  if (params.retryPending && *params.retryPending != 0 &&                      \
      *params.retryPending < params.launchSeq) {                               \
    return;                                                                    \
  }                                                                            \
  extern __shared__ char sharedChar[];                                         \
  WaveShared* shared = reinterpret_cast<WaveShared*>(sharedChar);              \
  if (threadIdx.x == 0) {                                                      \
    shared->operands = params.operands[0];                                     \
    shared->numBlocks = params.numBlocks;                                      \
    shared->numRowsPerThread = params.numRowsPerThread;                        \
    int32_t blocksPerBranch =                                                  \
        (shared->numBlocks + shared->numRowsPerThread - 1) /                   \
        shared->numRowsPerThread;                                              \
    auto branchIdx = blockIdx.x / blocksPerBranch;                             \
    int32_t startBlock =                                                       \
        (blockIdx.x - branchIdx * blocksPerBranch) * shared->numRowsPerThread; \
    shared->programIdx = branchIdx;                                            \
    int32_t numBlocksAbove = shared->numBlocks - startBlock;                   \
    if (numBlocksAbove < shared->numRowsPerThread) {                           \
      shared->numRowsPerThread = numBlocksAbove;                               \
    }                                                                          \
    shared->status = &params.status[startBlock];                               \
    shared->numRows = shared->status->numRows;                                 \
    shared->blockBase = startBlock * kBlockSize;                               \
    shared->states = params.operatorStates[0];                                 \
    shared->nthBlock = 0;                                                      \
    shared->streamIdx = params.streamIdx;                                      \
    shared->launchSeq = params.launchSeq;                                      \
    shared->retryPending = params.retryPending;                                \
    shared->localContinue = false;                                             \
    shared->isContinue = params.startPC != nullptr;                            \
    if (shared->isContinue) {                                                  \
      shared->startLabel = params.startPC[shared->programIdx];                 \
    } else {                                                                   \
      shared->startLabel = -1;                                                 \
    }                                                                          \
    shared->extraWraps = params.extraWraps;                                    \
    shared->numExtraWraps = params.numExtraWraps;                              \
    shared->hasContinue = false;                                               \
    shared->stop = false;                                                      \
  }                                                                            \
  __syncthreads();                                                             \
  int32_t blockBase;                                                           \
  auto operands = shared->operands;                                            \
  ErrorCode laneStatus;                                                        \
  nextBlock:                                                                   \
  blockBase = shared->blockBase;                                               \
  if (!shared->isContinue) {                                                   \
    laneStatus =                                                               \
        threadIdx.x < shared->numRows ? ErrorCode::kOk : ErrorCode::kInactive; \
  } else {                                                                     \
    laneStatus = shared->status->errors[threadIdx.x];                          \
  }

#define PROGRAM_EPILOGUE_MULTI()                          \
  if (laneStatus == ErrorCode::kError ||                  \
      laneStatus == ErrorCode::kInsufficientMemory) {     \
    shared->status->errors[threadIdx.x] = laneStatus;     \
  }                                                       \
  __syncthreads();                                        \
  if (threadIdx.x == 0) {                                 \
    if (++shared->nthBlock >= shared->numRowsPerThread) { \
      shared->stop = true;                                \
    } else {                                              \
      ++shared->status;                                   \
      shared->numRows = shared->status->numRows;          \
      shared->blockBase += kBlockSize;                    \
    }                                                     \
  }                                                       \
  __syncthreads();                                        \
  if (!shared->stop) {                                    \
    goto nextBlock;                                       \
  }

#define PROGRAM_EPILOGUE()                                \
  shared->status->errors[threadIdx.x] = laneStatus;       \
  __syncthreads();                                        \
  if (threadIdx.x == 0) {                                 \
    shared->status->numRows = shared->numRows;            \
    if (++shared->nthBlock >= shared->numRowsPerThread) { \
      shared->stop = true;                                \
    } else {                                              \
      ++shared->status;                                   \
      shared->numRows = shared->status->numRows;          \
      shared->blockBase += kBlockSize;                    \
    }                                                     \
  }                                                       \
  __syncthreads();                                        \
  if (!shared->stop) {                                    \
    goto nextBlock;                                       \
  }

__device__ __forceinline__ void filterKernel(
    bool flag,
    Operand** operands,
    OperandIndex indicesIdx,
    int32_t blockBase,
    WaveShared* shared,
    ErrorCode& laneStatus) {
  bool isPassed = flag && laneActive(laneStatus);
  uint32_t bits = __ballot_sync(0xffffffff, isPassed);
  if ((threadIdx.x & (kWarpThreads - 1)) == 0) {
    reinterpret_cast<int32_t*>(&shared->data)[threadIdx.x / kWarpThreads] =
        __popc(bits);
  }
  __syncthreads();
  if (threadIdx.x < kWarpThreads) {
    constexpr int32_t kNumWarps = kBlockSize / kWarpThreads;
    uint32_t cnt = threadIdx.x < kNumWarps
        ? reinterpret_cast<int32_t*>(&shared->data)[threadIdx.x]
        : 0;
    uint32_t sum;
    using Scan = WarpScan<uint32_t, kBlockSize / kWarpThreads>;
    Scan().exclusiveSum(cnt, sum);
    if (threadIdx.x < kNumWarps) {
      if (threadIdx.x == kNumWarps - 1) {
        shared->numRows = cnt + sum;
      }
      reinterpret_cast<int32_t*>(&shared->data)[threadIdx.x] = sum;
    }
  }
  __syncthreads();
  if (bits & (1 << (threadIdx.x & (kWarpThreads - 1)))) {
    auto* indices = reinterpret_cast<int32_t*>(operands[indicesIdx]->base);
    auto start = blockBase +
        reinterpret_cast<int32_t*>(&shared->data)[threadIdx.x / kWarpThreads];
    auto bit = start +
        __popc(bits & lowMask<uint32_t>(threadIdx.x & (kWarpThreads - 1)));
    indices[bit] = blockBase + threadIdx.x;
  }
  laneStatus =
      threadIdx.x < shared->numRows ? ErrorCode::kOk : ErrorCode::kInactive;
  __syncthreads();
}

__device__ void __forceinline__ wrapKernel(
    const OperandIndex* wraps,
    int32_t numWraps,
    OperandIndex indicesIdx,
    Operand** operands,
    int32_t blockBase,
    WaveShared* shared) {
  Operand* op = operands[indicesIdx];
  auto* filterIndices = reinterpret_cast<int32_t*>(op->base);
  if (filterIndices[blockBase + shared->numRows - 1] ==
      shared->numRows + blockBase - 1) {
    // There is no cardinality change.
    if (threadIdx.x == 0) {
      auto* op = operands[wraps[0]];
      op->indices[blockBase / kBlockSize] = nullptr;
    }
    __syncthreads();
    return;
  }

  struct WrapState {
    int32_t* indices;
  };

  auto* state = reinterpret_cast<WrapState*>(&shared->data);
  bool rowActive = threadIdx.x < shared->numRows;
  int32_t totalWrap = numWraps + shared->numExtraWraps;
  for (auto column = 0; column < totalWrap; ++column) {
    if (threadIdx.x == 0) {
      auto opIndex = column < numWraps ? wraps[column]
                                       : shared->extraWraps + column - numWraps;
      auto* op = operands[opIndex];
      int32_t** opIndices = &op->indices[blockBase / kBlockSize];
      // If there is no indirection or if this is column 0 whose indirection is
      // inited here, use the filter rows.
      if (!*opIndices || column == 0) {
        *opIndices = filterIndices + blockBase;
        state->indices = nullptr;
      } else {
        state->indices = *opIndices;
      }
    }
    __syncthreads();
    // Every thread sees the decision on thred 0 above.
    if (!state->indices) {
      continue;
    }
    int32_t newIndex;
    if (rowActive) {
      newIndex =
          state->indices[filterIndices[blockBase + threadIdx.x] - blockBase];
    }
    // All threads hit this.
    __syncthreads();
    if (rowActive) {
      state->indices[threadIdx.x] = newIndex;
    }
  }
  __syncthreads();
}

__device__ void __forceinline__ wrapKernel(
    const OperandIndex* wraps,
    int32_t numWraps,
    OperandIndex indicesIdx,
    Operand** operands,
    Operand** newWraps,
    Operand** backup,
    int32_t blockBase,
    WaveShared* shared) {
  Operand* op = operands[indicesIdx];
  auto* filterIndices = reinterpret_cast<int32_t*>(op->base);
  if (filterIndices[blockBase + shared->numRows - 1] ==
      shared->numRows + blockBase - 1) {
    // There is no cardinality change.
    if (threadIdx.x == 0) {
      auto* op = operands[wraps[0]];
      op->indices[blockBase / kBlockSize] = nullptr;
    }
    __syncthreads();
    return;
  }

  struct WrapState {
    int32_t* indices;
  };

  auto* state = reinterpret_cast<WrapState*>(&shared->data);
  bool rowActive = threadIdx.x < shared->numRows;
  int32_t totalWrap = numWraps + shared->numExtraWraps;
  for (auto column = 0; column < totalWrap; ++column) {
    if (threadIdx.x == 0) {
      auto opIndex = column < numWraps ? wraps[column]
                                       : shared->extraWraps + column - numWraps;
      auto* op = operands[opIndex];
      int32_t** opIndices = &op->indices[blockBase / kBlockSize];
      // If there is no indirection or if this is column 0 whose indirection is
      // inited here, use the filter rows.
      if (!*opIndices || column == 0) {
        *opIndices = filterIndices + blockBase;
        state->indices = nullptr;
      } else {
        state->indices = *opIndices;
      }
    }
    __syncthreads();
    // Every thread sees the decision on thred 0 above.
    if (!state->indices) {
      continue;
    }
    int32_t newIndex;
    if (rowActive) {
      newIndex =
          state->indices[filterIndices[blockBase + threadIdx.x] - blockBase];
    }
    // All threads hit this.
    __syncthreads();
    if (rowActive) {
      state->indices[threadIdx.x] = newIndex;
    }
  }
  __syncthreads();
}

__device__ void __forceinline__ wrapKernel(
    OperandIndex first,
    const OperandIndex* wraps,
    const OperandIndex* newIndices,
    const OperandIndex* backups,
    int32_t numWraps,
    OperandIndex indicesIdx,
    WaveShared* shared) {
  auto* operands = shared->operands;
  Operand* op = operands[indicesIdx];
  auto* filterIndices = reinterpret_cast<int32_t*>(op->base);

  struct WrapState {
    int32_t* indices;
    int32_t* newIndices;
  };

  auto* state = reinterpret_cast<WrapState*>(&shared->data);
  bool rowActive = threadIdx.x < shared->numRows;

  if (first != kEmpty) {
    if (threadIdx.x == 0) {
      operands[first]->indices[shared->blockBase / kBlockSize] =
          filterIndices + shared->blockBase;
    }
  }

  for (auto column = 0; column < numWraps; ++column) {
    if (threadIdx.x == 0) {
      auto nthBlock = shared->blockBase / kBlockSize;
      auto opIndex = wraps[column];
      auto* op = operands[opIndex];
      int32_t** opIndices = &op->indices[nthBlock];
      // Record previous indirection
      auto backup =
          reinterpret_cast<int32_t**>(operands[backups[column]]->base);
      backup[nthBlock] = *opIndices;
      if (!*opIndices) {
        *opIndices = filterIndices + shared->blockBase;
        state->indices = nullptr;
      } else {
        state->indices = *opIndices;
        state->newIndices =
            reinterpret_cast<int32_t*>(operands[newIndices[column]]->base);
      }
    }
    __syncthreads();
    // Every thread sees the decision on thred 0 above.
    if (!state->indices) {
      continue;
    }
    int32_t newIndex;
    if (rowActive) {
      newIndex = state->indices
                     [filterIndices[shared->blockBase + threadIdx.x] -
                      shared->blockBase];
      state->newIndices[threadIdx.x] = newIndex;
    }
  }
  __syncthreads();
}

template <typename T>
__device__ T value(Operand* operands, OperandIndex opIdx) {
  // Obsolete signature. call sites must be changed.
  //    assert(false);
  *(long*)0 = 0;
  return T{};
}

} // namespace facebook::velox::wave
