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

// GPU shadow for velox/common/base/BitUtil.h. Provides only the helpers simple
// function bodies call, such as bits::countBits for BitCountFunction, as
// __host__ __device__ functions.
//
// nvcc parses the real header, so annotating its countBits would also compile.
// It is a shadow because countBits stops on a row whose check failed:
// BitCountFunction keeps running after its width check fails (see the
// Exceptions.h shadow) and would read past the one word it passes, and only
// shadow code can reach the per-row error state that says so.
#pragma once

#include "folly/CPortability.h"
#include "velox/common/base/Macros.h"
// Only under nvcc: a host build cannot parse the sink's __shared__ declaration
// and keeps BitUtil's full behaviour.
#if defined(__CUDACC__)
#include "velox/experimental/cudf/functions/GpuErrorSink.cuh"
#endif

#include <cuda/std/bit>

#include <cstddef>
#include <cstdint>

namespace facebook::velox::bits {

// Declared, not defined: the std::hash and folly::hasher specialisations in
// StringView.h and Timestamp.h name them, and no shadow translation unit
// hashes either type. A call would fail to link.
uint64_t hashBytes(uint64_t seed, const char* data, size_t size);
uint64_t hashMix(uint64_t upper, uint64_t lower) noexcept;

// Counts the set bits in [begin, end), as velox::bits::countBits does. A
// negative bound yields 0 rather than shifting a negative operand.
//
// Calls cuda::std::popcount, not std::popcount. For a 64-bit value,
// libstdc++'s std::popcount calls __builtin_popcountl, which nvcc does not
// support in device code. Under --expt-relaxed-constexpr, nvcc drops that call
// from the kernel without a diagnostic.
VELOX_GPU_COMPATIBLE FOLLY_ALWAYS_INLINE int32_t
countBits(const uint64_t* bits, int32_t begin, int32_t end) {
#if defined(__CUDACC__)
  // A failed VELOX_USER_CHECK does not stop a device body, so BitCountFunction
  // reaches here with a width its check rejected. The row is declined and its
  // count discarded, so return before that width can send a read past the one
  // word the caller holds.
  if (cudf_velox::gpu_sfi::gpuRowFailed()) {
    return 0;
  }
#endif
  if (begin < 0 || end <= begin) {
    return 0;
  }
  constexpr int32_t kWordShift = 6; // log2(64)
  constexpr int32_t kWordMask = 63; // 64 - 1
  const int32_t firstWord = begin >> kWordShift;
  const int32_t lastWord = (end - 1) >> kWordShift;
  const int32_t firstBit = begin & kWordMask;
  const int32_t lastBit = end & kWordMask; // 0 == last word fully covered.

  if (firstWord == lastWord) {
    uint64_t mask = (~uint64_t{0}) << firstBit;
    if (lastBit != 0) {
      mask &= (uint64_t{1} << lastBit) - 1;
    }
    return cuda::std::popcount(bits[firstWord] & mask);
  }

  int32_t count =
      cuda::std::popcount(bits[firstWord] & ((~uint64_t{0}) << firstBit));
  for (int32_t i = firstWord + 1; i < lastWord; ++i) {
    count += cuda::std::popcount(bits[i]);
  }
  const uint64_t tailMask =
      (lastBit == 0) ? (~uint64_t{0}) : ((uint64_t{1} << lastBit) - 1);
  count += cuda::std::popcount(bits[lastWord] & tailMask);
  return count;
}

} // namespace facebook::velox::bits
