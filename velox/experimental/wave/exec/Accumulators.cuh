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

#include <cuda/atomic>
#include "velox/experimental/wave/common/Scan.cuh"

namespace facebook::velox::wave {

template <typename T>
__device__ inline void atomicInc(T* ptr, T inc) {
  atomicAdd(ptr, inc);
}

template <>
__device__ inline void atomicInc(int64_t* ptr, int64_t inc) {
  atomicAdd((unsigned long long*)ptr, (unsigned long long)inc);
}

template <typename AccType, typename IncType, typename Reduce2>
void __device__ __forceinline__ simpleAccumulate(
    uint32_t peers,
    int32_t leader,
    int32_t lane,
    AccType* acc,
    uint32_t nulls,
    uint32_t* aggNulls,
    uint32_t aggNullMask,
    IncType input,
    bool inputIsNull,
    Reduce2 reduce) {
  IncType agg;
  auto toUpdate = peers;
  bool isAny = false;
  for (;;) {
    auto peer = __ffs(toUpdate) - 1;
    auto inc = __shfl_sync(peers, input, peer);
    auto isNull = __shfl_sync(peers, inputIsNull, peer);
    if (lane == leader) {
      if (!isNull) {
        agg = !isAny ? inc : reduce(agg, inc);
        isAny = true;
      }
      if (peer == leader) {
        if (isAny) {
          atomicInc(acc, agg);
          if ((nulls & aggNullMask) == 0) {
            atomicOr(aggNulls, aggNullMask);
            nulls |= aggNullMask;
          }
        }
        break;
      }
    }
    if ((toUpdate &= toUpdate - 1) == 0) {
      return;
    }
  }
}

template <typename T>
__device__ __forceinline__ void sumReduce(
    T input,
    bool isNull,
    ErrorCode laneStatus,
    uint32_t nulls,
    T* result,
    uint32_t* resultNulls,
    uint32_t nullMask,
    void* smem) {
  using Reduce = WarpReduce<T>;
  using Reduce8 = WarpReduce<T, 8>;
  constexpr int32_t kNumWarps = kBlockSize / kWarpThreads;
  T* warpSum = reinterpret_cast<T*>(smem);
  bool* warpAny = reinterpret_cast<bool*>(warpSum + kNumWarps);
  bool nonNull = laneStatus == ErrorCode::kOk && !isNull;
  bool warpFlag = __ballot_sync(0xffffffff, nonNull) != 0;
  T laneValue = nonNull ? input : 0;
  T warpResult = Reduce().reduce(laneValue, [](T x, T y) { return x + y; });
  if ((threadIdx.x & 31) == 0) {
    warpAny[threadIdx.x / kWarpThreads] = warpFlag;
    warpSum[threadIdx.x / kWarpThreads] = warpResult;
  }
  __syncthreads();
  bool anyAtAll;
  if (threadIdx.x < kNumWarps) {
    anyAtAll =
        __ballot_sync(lowMask<uint32_t>(kNumWarps), warpAny[threadIdx.x]) != 0;
  }
  T finalSum;
  if (threadIdx.x < kWarpThreads) {
    finalSum = Reduce8().reduce(
        threadIdx.x < kWarpThreads ? warpSum[threadIdx.x] : 0,
        [](T x, T y) { return x + y; });
    if (threadIdx.x == 0) {
      if (anyAtAll) {
        atomicInc(result, finalSum);
        if ((nulls & nullMask) == 0) {
          atomicOr(resultNulls, nullMask);
        }
      }
    }
  }
}

/// Accumulator of a sum of BIGINT: a 128 bit integer, so that an overflow
/// of the sum is detected regardless of the order of adding.
struct CheckedSum {
  unsigned long long low;
  long long high;
};

__device__ __forceinline__ void add128(
    unsigned long long& low,
    long long& high,
    unsigned long long otherLow,
    long long otherHigh) {
  const auto sum = low + otherLow;
  high += otherHigh + (sum < low ? 1 : 0);
  low = sum;
}

/// Adds 'low' and 'high' to 'sum'. Each add of the low word carries into
/// the high word, so the total is right after all adds.
__device__ __forceinline__ void
atomicAdd128(CheckedSum* sum, unsigned long long low, long long high) {
  const auto old = atomicAdd(&sum->low, low);
  atomicAdd(
      reinterpret_cast<unsigned long long*>(&sum->high),
      static_cast<unsigned long long>(high + (old + low < old ? 1 : 0)));
}

/// True if 'sum' does not fit in BIGINT.
__device__ __forceinline__ bool sumOverflows(const CheckedSum& sum) {
  return sum.high != (static_cast<long long>(sum.low) < 0 ? -1 : 0);
}

/// The grouped update of a sum of BIGINT, see simpleAccumulate().
void __device__ __forceinline__ checkedSumAccumulate(
    uint32_t peers,
    int32_t leader,
    int32_t lane,
    CheckedSum* acc,
    uint32_t nulls,
    uint32_t* aggNulls,
    uint32_t aggNullMask,
    int64_t input,
    bool inputIsNull) {
  unsigned long long low = 0;
  long long high = 0;
  auto toUpdate = peers;
  bool isAny = false;
  for (;;) {
    auto peer = __ffs(toUpdate) - 1;
    auto inc = __shfl_sync(peers, input, peer);
    auto isNull = __shfl_sync(peers, inputIsNull, peer);
    if (lane == leader) {
      if (!isNull) {
        add128(low, high, inc, inc < 0 ? -1 : 0);
        isAny = true;
      }
      if (peer == leader) {
        if (isAny) {
          atomicAdd128(acc, low, high);
          if ((nulls & aggNullMask) == 0) {
            atomicOr(aggNulls, aggNullMask);
            nulls |= aggNullMask;
          }
        }
        break;
      }
    }
    if ((toUpdate &= toUpdate - 1) == 0) {
      return;
    }
  }
}

/// The update of a sum of BIGINT without grouping, see sumReduce().
__device__ __forceinline__ void checkedSumReduce(
    int64_t input,
    bool isNull,
    ErrorCode laneStatus,
    uint32_t nulls,
    CheckedSum* result,
    uint32_t* resultNulls,
    uint32_t nullMask,
    void* smem) {
  constexpr int32_t kNumWarps = kBlockSize / kWarpThreads;
  auto* warpLow = reinterpret_cast<unsigned long long*>(smem);
  auto* warpHigh = reinterpret_cast<long long*>(warpLow + kNumWarps);
  bool* warpAny = reinterpret_cast<bool*>(warpHigh + kNumWarps);
  const bool nonNull = laneStatus == ErrorCode::kOk && !isNull;
  const bool warpFlag = __ballot_sync(0xffffffff, nonNull) != 0;
  const int64_t value = nonNull ? input : 0;
  unsigned long long low = value;
  long long high = value < 0 ? -1 : 0;
  for (auto offset = kWarpThreads / 2; offset > 0; offset /= 2) {
    add128(
        low,
        high,
        __shfl_down_sync(0xffffffff, low, offset),
        __shfl_down_sync(0xffffffff, high, offset));
  }
  if ((threadIdx.x & 31) == 0) {
    warpAny[threadIdx.x / kWarpThreads] = warpFlag;
    warpLow[threadIdx.x / kWarpThreads] = low;
    warpHigh[threadIdx.x / kWarpThreads] = high;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    bool any = false;
    unsigned long long blockLow = 0;
    long long blockHigh = 0;
    for (auto i = 0; i < kNumWarps; ++i) {
      any = any || warpAny[i];
      add128(blockLow, blockHigh, warpLow[i], warpHigh[i]);
    }
    if (any) {
      atomicAdd128(result, blockLow, blockHigh);
      if ((nulls & nullMask) == 0) {
        atomicOr(resultNulls, nullMask);
      }
    }
  }
  // The next update reuses 'smem'.
  __syncthreads();
}

} // namespace facebook::velox::wave
