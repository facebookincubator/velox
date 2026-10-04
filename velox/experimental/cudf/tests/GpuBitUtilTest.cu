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

// Runs the BitUtil.h shadow's countBits on the GPU and checks each range
// against a bit-by-bit count on the host. It runs on the device, where a call
// can compile cleanly and still return something other than on the host.

#include "velox/experimental/cudf/functions/GpuErrorSink.cuh"
#include "velox/experimental/cudf/tests/MapOnDevice.h"

// Resolves to the GPU shadow, which this target puts ahead of the real header.
#include "velox/common/base/BitUtil.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox {
namespace {

constexpr int32_t kNumWords{3};
constexpr int32_t kNumBits{kNumWords * 64};

// The arguments of one countBits call. Each range carries its own copy of the
// words, so that the kernel reads only its input.
struct Range {
  uint64_t words[kNumWords];
  int32_t begin;
  int32_t end;
};

__global__ void
countBitsOnDevice(const Range* ranges, int32_t* counts, int numRanges) {
  // countBits reads this thread's error byte, so the kernel clears it, as
  // GpuErrorSink.cuh requires of a kernel that runs Velox code.
  gpu_sfi::gpuErrorBytes[threadIdx.x] =
      static_cast<uint8_t>(gpu_sfi::GpuErrorKind::kNone);
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < numRanges) {
    counts[i] =
        bits::countBits(ranges[i].words, ranges[i].begin, ranges[i].end);
  }
}

// Counts the set bits of [begin, end) across word boundaries, and returns 0
// for an empty or negative range instead of shifting by a negative amount.
TEST(GpuBitUtilTest, countBits) {
  const auto makeRange = [](int32_t begin, int32_t end) {
    return Range{{0xB5, 0xF0F0F0F0F0F0F0F0ULL, ~uint64_t{0}}, begin, end};
  };

  std::vector<Range> ranges;
  std::vector<int32_t> expected;
  for (int32_t begin = 0; begin <= kNumBits; ++begin) {
    for (int32_t end = begin; end <= kNumBits; ++end) {
      const Range range = makeRange(begin, end);
      int32_t count{0};
      for (int32_t bit = begin; bit < end; ++bit) {
        count +=
            static_cast<int32_t>((range.words[bit / 64] >> (bit % 64)) & 1);
      }
      ranges.push_back(range);
      expected.push_back(count);
    }
  }
  for (const auto& [begin, end] : {
           std::pair<int32_t, int32_t>{-1, 64},
           std::pair<int32_t, int32_t>{-10, -5},
           std::pair<int32_t, int32_t>{10, 5},
       }) {
    ranges.push_back(makeRange(begin, end));
    expected.push_back(0);
  }

  const auto launch = [](const Range* in, int32_t* out, int count) {
    constexpr int kBlockSize{256};
    // One error byte per thread, in dynamic shared memory.
    countBitsOnDevice<<<
        (count + kBlockSize - 1) / kBlockSize,
        kBlockSize,
        kBlockSize>>>(in, out, count);
  };
  const auto counts = mapOnDevice<Range, int32_t>(ranges, launch);
  ASSERT_EQ(counts.size(), expected.size());
  for (size_t i = 0; i < counts.size(); ++i) {
    ASSERT_EQ(counts[i], expected[i])
        << "begin=" << ranges[i].begin << " end=" << ranges[i].end;
  }
}

} // namespace
} // namespace facebook::velox::cudf_velox
