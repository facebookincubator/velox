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

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/StringFunctions.h"

namespace facebook::velox::wave {
namespace {

// Strings in device memory as StringViews and as pointers and sizes.
struct DeviceStrings {
  GpuAllocator::UniquePtr<char[]> bytes;
  GpuAllocator::UniquePtr<StringView[]> views;
  GpuAllocator::UniquePtr<const char*[]> pointers;
  GpuAllocator::UniquePtr<int32_t[]> sizes;
};

int32_t sign(int32_t value) {
  return value < 0 ? -1 : value > 0 ? 1 : 0;
}

// Compares each pair of 'numStrings' strings. Writes the sign of each
// comparison of StringViews, of a StringView with a pointer and a size, and
// the equalities.
__global__ void compareKernel(
    const StringView* views,
    const char* const* pointers,
    const int32_t* sizes,
    int32_t numStrings,
    int32_t* viewCompare,
    int32_t* mixedCompare,
    bool* viewEquals,
    bool* mixedEquals) {
  const auto numPairs = numStrings * numStrings;
  const auto stride = gridDim.x * blockDim.x;
  for (auto i = threadIdx.x + blockIdx.x * blockDim.x; i < numPairs;
       i += stride) {
    const auto left = i / numStrings;
    const auto right = i % numStrings;
    const auto viewResult = stringCompare(views[left], views[right]);
    const auto mixedResult =
        stringCompare(views[left], pointers[right], sizes[right]);
    viewCompare[i] = viewResult < 0 ? -1 : viewResult > 0 ? 1 : 0;
    mixedCompare[i] = mixedResult < 0 ? -1 : mixedResult > 0 ? 1 : 0;
    viewEquals[i] = stringEquals(views[left], views[right]);
    mixedEquals[i] = stringEquals(views[left], pointers[right], sizes[right]);
  }
}

__global__ void hashKernel(
    const StringView* views,
    const char* const* pointers,
    const int32_t* sizes,
    int32_t numStrings,
    uint32_t* viewHashes,
    uint32_t* pointerHashes) {
  const auto stride = gridDim.x * blockDim.x;
  for (auto i = threadIdx.x + blockIdx.x * blockDim.x; i < numStrings;
       i += stride) {
    viewHashes[i] = stringHash(views[i]);
    pointerHashes[i] = stringHash(pointers[i], sizes[i]);
  }
}

__global__ void setContainsKernel(
    const StringView* table,
    int32_t tableSize,
    const StringView* views,
    const char* const* pointers,
    const int32_t* sizes,
    int32_t numStrings,
    bool* viewResult,
    bool* pointerResult) {
  const auto stride = gridDim.x * blockDim.x;
  for (auto i = threadIdx.x + blockIdx.x * blockDim.x; i < numStrings;
       i += stride) {
    viewResult[i] = stringSetContains(table, tableSize, views[i]);
    pointerResult[i] =
        stringSetContains(table, tableSize, pointers[i], sizes[i]);
  }
}

__global__ void arrayKernel(
    const StringView* array,
    int32_t numStrings,
    const char* const* pointers,
    const int32_t* sizes,
    bool* equal) {
  const auto stride = gridDim.x * blockDim.x;
  for (auto i = threadIdx.x + blockIdx.x * blockDim.x; i < numStrings;
       i += stride) {
    equal[i] = static_cast<int32_t>(array[i].size()) == sizes[i] &&
        compareBytes(stringSetData(array, array[i]), pointers[i], sizes[i]) ==
            0;
  }
}

class StringFunctionsTest : public testing::Test {
 protected:
  void SetUp() override {
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    allocator_ = getAllocator(getDevice());
  }

  // Strings around the prefix and inline sizes, with common prefixes and
  // bytes above 127.
  static std::vector<std::string> makeStrings() {
    return {
        "",
        "a",
        "ab",
        "abc",
        "abcd",
        "abce",
        "abcde",
        "abcdefghijkl",
        "abcdefghijkm",
        "abcdefghijklm",
        "abcdefghijklmnopq",
        "abcdefghijklmnopr",
        "abd",
        "b",
        "\xff",
        "\xff\x01",
        "a\xff",
        "a\x01",
        std::string(1, '\0'),
        std::string(40, 'x'),
        std::string(41, 'x'),
        std::string(39, 'x') + "y",
    };
  }

  DeviceStrings toDevice(const std::vector<std::string>& strings) {
    DeviceStrings result;
    int64_t totalBytes = 1;
    for (const auto& string : strings) {
      totalBytes += static_cast<int64_t>(string.size());
    }
    result.bytes = allocator_->allocate<char>(totalBytes);
    result.views = allocator_->allocate<StringView>(strings.size());
    result.pointers = allocator_->allocate<const char*>(strings.size());
    result.sizes = allocator_->allocate<int32_t>(strings.size());
    int64_t offset = 0;
    for (auto i = 0; i < strings.size(); ++i) {
      char* data = result.bytes.get() + offset;
      std::memcpy(data, strings[i].data(), strings[i].size());
      offset += static_cast<int64_t>(strings[i].size());
      const auto size = static_cast<int32_t>(strings[i].size());
      result.views[i].init(data, size);
      result.pointers[i] = data;
      result.sizes[i] = size;
    }
    return result;
  }

  template <typename T>
  std::vector<T> toVector(const T* data, int64_t size) {
    return std::vector<T>(data, data + size);
  }

  static void synchronize() {
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  GpuAllocator* allocator_{nullptr};
};

TEST_F(StringFunctionsTest, compare) {
  const auto strings = makeStrings();
  const auto numStrings = static_cast<int32_t>(strings.size());
  const auto numPairs = numStrings * numStrings;
  std::vector<int32_t> expectedCompare;
  std::vector<bool> expectedEquals;
  for (const auto& left : strings) {
    for (const auto& right : strings) {
      expectedCompare.push_back(
          sign(std::string_view(left).compare(std::string_view(right))));
      expectedEquals.push_back(left == right);
    }
  }
  auto device = toDevice(strings);
  auto viewCompare = allocator_->allocate<int32_t>(numPairs);
  auto mixedCompare = allocator_->allocate<int32_t>(numPairs);
  auto viewEquals = allocator_->allocate<bool>(numPairs);
  auto mixedEquals = allocator_->allocate<bool>(numPairs);

  compareKernel<<<4, 256>>>(
      device.views.get(),
      device.pointers.get(),
      device.sizes.get(),
      numStrings,
      viewCompare.get(),
      mixedCompare.get(),
      viewEquals.get(),
      mixedEquals.get());
  synchronize();

  EXPECT_EQ(toVector(viewCompare.get(), numPairs), expectedCompare);
  EXPECT_EQ(toVector(mixedCompare.get(), numPairs), expectedCompare);
  EXPECT_EQ(toVector(viewEquals.get(), numPairs), expectedEquals);
  EXPECT_EQ(toVector(mixedEquals.get(), numPairs), expectedEquals);

  std::vector<int32_t> hostCompare;
  std::vector<bool> hostEquals;
  for (auto i = 0; i < numStrings; ++i) {
    for (const auto& right : strings) {
      hostCompare.push_back(sign(stringCompare(device.views[i], right)));
      hostEquals.push_back(stringEquals(device.views[i], right));
    }
  }
  EXPECT_EQ(hostCompare, expectedCompare);
  EXPECT_EQ(hostEquals, expectedEquals);
}

TEST_F(StringFunctionsTest, hash) {
  const auto strings = makeStrings();
  const auto numStrings = static_cast<int32_t>(strings.size());
  auto device = toDevice(strings);
  auto viewHashes = allocator_->allocate<uint32_t>(numStrings);
  auto pointerHashes = allocator_->allocate<uint32_t>(numStrings);

  hashKernel<<<1, 256>>>(
      device.views.get(),
      device.pointers.get(),
      device.sizes.get(),
      numStrings,
      viewHashes.get(),
      pointerHashes.get());
  synchronize();

  std::vector<uint32_t> hostHashes;
  for (const auto& string : strings) {
    hostHashes.push_back(
        stringHash(string.data(), static_cast<int32_t>(string.size())));
  }
  EXPECT_EQ(toVector(viewHashes.get(), numStrings), hostHashes);
  EXPECT_EQ(toVector(pointerHashes.get(), numStrings), hostHashes);
}

TEST_F(StringFunctionsTest, stringSet) {
  const auto probes = makeStrings();
  const auto numProbes = static_cast<int32_t>(probes.size());
  auto device = toDevice(probes);
  // Every other string with a duplicate, once with and once without the
  // empty string.
  for (const bool withEmpty : {true, false}) {
    SCOPED_TRACE(withEmpty);
    std::vector<std::string_view> values;
    for (auto i = withEmpty ? 0 : 2; i < probes.size(); i += 2) {
      values.push_back(probes[i]);
      values.push_back(probes[i]);
    }
    const auto bytes = makeStringSet(values);
    const auto tableSize = stringSetSize(static_cast<int32_t>(values.size()));
    auto table = allocator_->allocate<char>(bytes.size());
    std::memcpy(table.get(), bytes.data(), bytes.size());
    const auto* tableViews = reinterpret_cast<const StringView*>(table.get());
    auto viewResult = allocator_->allocate<bool>(numProbes);
    auto pointerResult = allocator_->allocate<bool>(numProbes);

    setContainsKernel<<<1, 256>>>(
        tableViews,
        tableSize,
        device.views.get(),
        device.pointers.get(),
        device.sizes.get(),
        numProbes,
        viewResult.get(),
        pointerResult.get());
    synchronize();

    const std::unordered_set<std::string_view> set(
        values.begin(), values.end());
    std::vector<bool> expected;
    std::vector<bool> onHost;
    for (const auto& probe : probes) {
      expected.push_back(set.contains(probe));
      onHost.push_back(stringSetContains(tableViews, tableSize, probe));
    }
    EXPECT_EQ(toVector(viewResult.get(), numProbes), expected);
    EXPECT_EQ(toVector(pointerResult.get(), numProbes), expected);
    EXPECT_EQ(onHost, expected);
  }
}

TEST_F(StringFunctionsTest, stringArray) {
  const auto strings = makeStrings();
  const auto numStrings = static_cast<int32_t>(strings.size());
  auto device = toDevice(strings);
  const auto bytes = makeStringArray({strings.begin(), strings.end()});
  auto array = allocator_->allocate<char>(bytes.size());
  std::memcpy(array.get(), bytes.data(), bytes.size());
  auto equal = allocator_->allocate<bool>(numStrings);

  arrayKernel<<<1, 256>>>(
      reinterpret_cast<const StringView*>(array.get()),
      numStrings,
      device.pointers.get(),
      device.sizes.get(),
      equal.get());
  synchronize();

  EXPECT_EQ(
      toVector(equal.get(), numStrings), std::vector<bool>(numStrings, true));
}

} // namespace
} // namespace facebook::velox::wave
