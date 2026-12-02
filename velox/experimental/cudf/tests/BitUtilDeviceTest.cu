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

// Runs bits::countBits and bits::forEachWord on the GPU and checks them against
// the host. They have to run: a device call that nvcc cannot lower, such as
// std::popcount of a 64-bit word, can compile without a diagnostic and still
// return a wrong result. Built against gpu_shadows/, since the real
// Exceptions.h reaches folly code nvcc rejects.

#include "velox/experimental/cudf/tests/MapOnDevice.h"

#include "velox/common/base/BitUtil.h"

#include <thrust/device_vector.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <ostream>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox {
namespace {

constexpr int kBlockSize{256};

int numBlocks(int count) {
  return (count + kBlockSize - 1) / kBlockSize;
}

// A [begin, end) range of bits.
struct Range {
  int32_t begin;
  int32_t end;
};

// Every range in a buffer of 'numBits' bits, empty ones included.
std::vector<Range> allRanges(int32_t numBits) {
  std::vector<Range> ranges;
  for (int32_t begin = 0; begin <= numBits; ++begin) {
    for (int32_t end = begin; end <= numBits; ++end) {
      ranges.push_back({begin, end});
    }
  }
  return ranges;
}

std::vector<uint64_t> randomWords(int32_t numWords, uint64_t seed) {
  std::mt19937_64 generator{seed};
  std::vector<uint64_t> words(numWords);
  for (auto& word : words) {
    word = generator();
  }
  return words;
}

__global__ void countBitsKernel(
    const uint64_t* words,
    const Range* ranges,
    int32_t* counts,
    int numRanges) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < numRanges) {
    counts[i] = bits::countBits(words, ranges[i].begin, ranges[i].end);
  }
}

// Returns bits::countBits() of each range of 'words', computed on the GPU.
std::vector<int32_t> countBitsOnDevice(
    const std::vector<uint64_t>& words,
    const std::vector<Range>& ranges) {
  const thrust::device_vector<uint64_t> deviceWords(words);
  const auto* wordsOnDevice = thrust::raw_pointer_cast(deviceWords.data());
  return cudf_velox::mapOnDevice<Range, int32_t>(
      ranges, [&](const Range* in, int32_t* out, int count) {
        countBitsKernel<<<numBlocks(count), kBlockSize>>>(
            wordsOnDevice, in, out, count);
      });
}

// Counts the set bits of each range one bit at a time, from a prefix sum, so
// that the expected counts depend on neither countBits nor a popcount.
std::vector<int32_t> countBitsOneByOne(
    const std::vector<uint64_t>& words,
    const std::vector<Range>& ranges) {
  const int32_t numBits = static_cast<int32_t>(words.size()) * 64;
  // numSetBefore[bit] is the number of set bits in [0, bit).
  std::vector<int32_t> numSetBefore(numBits + 1, 0);
  for (int32_t bit = 0; bit < numBits; ++bit) {
    numSetBefore[bit + 1] = numSetBefore[bit] +
        static_cast<int32_t>((words[bit / 64] >> (bit % 64)) & 1);
  }
  std::vector<int32_t> counts;
  counts.reserve(ranges.size());
  for (const auto& range : ranges) {
    counts.push_back(numSetBefore[range.end] - numSetBefore[range.begin]);
  }
  return counts;
}

// Expects the device count of each range of 'words' to equal both the host
// count and the one-bit-at-a-time count.
void expectCountBitsMatches(
    std::string_view name,
    const std::vector<uint64_t>& words,
    const std::vector<Range>& ranges) {
  SCOPED_TRACE(name);
  const auto deviceCounts = countBitsOnDevice(words, ranges);
  const auto expectedCounts = countBitsOneByOne(words, ranges);
  ASSERT_EQ(deviceCounts.size(), ranges.size());
  for (size_t i = 0; i < ranges.size(); ++i) {
    const auto [begin, end] = ranges[i];
    ASSERT_EQ(bits::countBits(words.data(), begin, end), expectedCounts[i])
        << "host, begin " << begin << ", end " << end;
    ASSERT_EQ(deviceCounts[i], expectedCounts[i])
        << "device, begin " << begin << ", end " << end;
  }
}

// Every range of a 192-bit buffer, for patterns that set no bits, every bit,
// alternate bits, alternate nibbles and random bits.
TEST(BitUtilDeviceTest, countBitsAllRanges) {
  constexpr int32_t kNumWords{3};
  const auto ranges = allRanges(kNumWords * 64);
  const std::vector<std::pair<std::string_view, std::vector<uint64_t>>>
      patterns = {
          {"zeros", std::vector<uint64_t>(kNumWords, 0)},
          {"ones", std::vector<uint64_t>(kNumWords, ~uint64_t{0})},
          {"0x5555", std::vector<uint64_t>(kNumWords, 0x5555'5555'5555'5555)},
          {"0xF0F0", std::vector<uint64_t>(kNumWords, 0xF0F0'F0F0'F0F0'F0F0)},
          {"random", randomWords(kNumWords, 1)},
      };
  for (const auto& [name, words] : patterns) {
    expectCountBitsMatches(name, words, ranges);
  }
}

// Random ranges of a 1024-word buffer, with word-aligned and empty ones and the
// whole buffer among them.
TEST(BitUtilDeviceTest, countBitsLargeBuffer) {
  constexpr int32_t kNumWords{1'024};
  constexpr int32_t kNumBits{kNumWords * 64};
  const auto words = randomWords(kNumWords, 2);

  std::mt19937 generator{3};
  const auto randomBit = [&](int32_t from, int32_t to) {
    return std::uniform_int_distribution<int32_t>{from, to}(generator);
  };
  const auto randomWordBoundary = [&](int32_t from) {
    return randomBit(from / 64, kNumWords) * 64;
  };
  std::vector<Range> ranges{{0, kNumBits}, {1, kNumBits - 1}, {0, 0}};
  for (int i = 0; i < 4'096; ++i) {
    const int32_t begin = randomBit(0, kNumBits);
    ranges.push_back({begin, randomBit(begin, kNumBits)});
  }
  for (int i = 0; i < 512; ++i) {
    const int32_t begin = randomWordBoundary(0);
    ranges.push_back({begin, randomWordBoundary(begin)});
  }
  for (int i = 0; i < 64; ++i) {
    const int32_t bit = randomBit(0, kNumBits);
    ranges.push_back({bit, bit});
  }
  expectCountBitsMatches("large buffer", words, ranges);
}

// One call of a forEachWord callable: a partial word with its mask, or a full
// word.
struct WordCall {
  int32_t index;
  bool isFull;
  // Zero for a full word.
  uint64_t mask;

  bool operator==(const WordCall&) const = default;
};

void PrintTo(const WordCall& call, std::ostream* os) {
  *os << (call.isFull ? "full " : "partial ") << call.index << " mask 0x"
      << std::hex << call.mask << std::dec;
}

// The calls forEachWord made for one range, in order. 'numCalls' counts calls
// past 'kCapacity' too, so an overflow shows as a mismatch.
template <int32_t kCapacity>
struct WordCalls {
  int32_t numCalls;
  WordCall calls[kCapacity];
};

// Records forEachWord's calls for 'range'. The same source runs on the host and
// on the device.
template <int32_t kCapacity>
VELOX_GPU_COMPATIBLE WordCalls<kCapacity> recordForEachWord(Range range) {
  WordCalls<kCapacity> calls{};
  const auto record = [&calls](WordCall call) {
    if (calls.numCalls < kCapacity) {
      calls.calls[calls.numCalls] = call;
    }
    ++calls.numCalls;
  };
  bits::forEachWord(
      range.begin,
      range.end,
      [&record](int32_t index, uint64_t mask) { record({index, false, mask}); },
      [&record](int32_t index) { record({index, true, 0}); });
  return calls;
}

template <int32_t kCapacity>
__global__ void
forEachWordKernel(const Range* ranges, WordCalls<kCapacity>* calls, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    calls[i] = recordForEachWord<kCapacity>(ranges[i]);
  }
}

template <int32_t kCapacity>
std::vector<WordCall> toVector(const WordCalls<kCapacity>& calls) {
  EXPECT_LE(calls.numCalls, kCapacity);
  return {calls.calls, calls.calls + std::min(calls.numCalls, kCapacity)};
}

// Expects forEachWord to make the same calls on the device as on the host, in
// the same order, for each range.
template <int32_t kCapacity>
void expectForEachWordMatches(const std::vector<Range>& ranges) {
  const auto deviceCalls = cudf_velox::mapOnDevice<Range, WordCalls<kCapacity>>(
      ranges, [](const Range* in, WordCalls<kCapacity>* out, int count) {
        forEachWordKernel<kCapacity>
            <<<numBlocks(count), kBlockSize>>>(in, out, count);
      });
  ASSERT_EQ(deviceCalls.size(), ranges.size());
  for (size_t i = 0; i < ranges.size(); ++i) {
    const auto hostCalls = recordForEachWord<kCapacity>(ranges[i]);
    ASSERT_EQ(deviceCalls[i].numCalls, hostCalls.numCalls)
        << "begin " << ranges[i].begin << ", end " << ranges[i].end;
    ASSERT_EQ(toVector(deviceCalls[i]), toVector(hostCalls))
        << "begin " << ranges[i].begin << ", end " << ranges[i].end;
  }
}

// Every range of three words, then a few that span hundreds of words.
TEST(BitUtilDeviceTest, forEachWord) {
  // A range within three words makes at most three calls.
  expectForEachWordMatches<3>(allRanges(3 * 64));

  constexpr int32_t kNumBits{1'024 * 64};
  expectForEachWordMatches<1'024>({
      {0, kNumBits},
      {1, kNumBits - 1},
      {63, kNumBits - 63},
      {64, kNumBits - 64},
      {100, 40'000},
      {0, 1'000 * 64 + 17},
      {kNumBits - 1, kNumBits},
  });
}

} // namespace
} // namespace facebook::velox
