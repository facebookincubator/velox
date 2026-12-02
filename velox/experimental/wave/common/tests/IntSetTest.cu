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
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/IntSet.h"

namespace facebook::velox::wave {
namespace {

template <typename T>
__global__ void
insertKernel(T* table, int32_t tableSize, const T* values, int32_t numValues) {
  const auto stride = gridDim.x * blockDim.x;
  for (auto i = threadIdx.x + blockIdx.x * blockDim.x; i < numValues;
       i += stride) {
    intHashSetInsertAtomic(table, tableSize, values[i]);
  }
}

template <typename T>
__global__ void hashContainsKernel(
    const T* table,
    int32_t tableSize,
    const T* probes,
    int32_t numProbes,
    bool* result) {
  const auto stride = gridDim.x * blockDim.x;
  for (auto i = threadIdx.x + blockIdx.x * blockDim.x; i < numProbes;
       i += stride) {
    result[i] = intHashSetContains(table, tableSize, probes[i]);
  }
}

__global__ void bitmapContainsKernel(
    const uint64_t* bits,
    int64_t min,
    uint64_t range,
    const int64_t* probes,
    int32_t numProbes,
    bool* result) {
  const auto stride = gridDim.x * blockDim.x;
  for (auto i = threadIdx.x + blockIdx.x * blockDim.x; i < numProbes;
       i += stride) {
    result[i] = intBitmapSetContains(bits, min, range, probes[i]);
  }
}

class IntSetTest : public testing::Test {
 protected:
  void SetUp() override {
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    allocator_ = getAllocator(getDevice());
  }

  // Returns 'numValues' values with duplicates, 0, negatives and the extremes
  // of T.
  template <typename T>
  std::vector<T> makeValues(int32_t numValues) {
    std::vector<T> values{
        0, -1, 1, std::numeric_limits<T>::min(), std::numeric_limits<T>::max()};
    std::uniform_int_distribution<T> distribution(
        std::numeric_limits<T>::min(), std::numeric_limits<T>::max());
    while (values.size() < numValues) {
      const T value = distribution(rng_);
      values.push_back(value);
      values.push_back(value);
      values.push_back(value + 1);
    }
    values.resize(numValues);
    return values;
  }

  // Returns the values in 'values' and as many random values.
  template <typename T>
  std::vector<T> makeProbes(const std::vector<T>& values) {
    std::vector<T> probes = values;
    std::uniform_int_distribution<T> distribution(
        std::numeric_limits<T>::min(), std::numeric_limits<T>::max());
    for (auto i = 0; i < values.size(); ++i) {
      probes.push_back(distribution(rng_));
    }
    return probes;
  }

  template <typename T>
  GpuAllocator::UniquePtr<T[]> copyToDevice(const std::vector<T>& values) {
    auto copy = allocator_->allocate<T>(values.size());
    std::memcpy(copy.get(), values.data(), values.size() * sizeof(T));
    return copy;
  }

  // Returns the result of probing 'table' with 'probes' on the device.
  template <typename T>
  std::vector<bool> containsOnDevice(
      const T* table,
      int32_t tableSize,
      const std::vector<T>& probes) {
    auto deviceProbes = copyToDevice(probes);
    auto result = allocator_->allocate<bool>(probes.size());
    hashContainsKernel<<<8, 256>>>(
        table,
        tableSize,
        deviceProbes.get(),
        static_cast<int32_t>(probes.size()),
        result.get());
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return std::vector<bool>(result.get(), result.get() + probes.size());
  }

  template <typename T>
  static std::vector<bool> expectedContains(
      const std::vector<T>& values,
      const std::vector<T>& probes) {
    const std::unordered_set<T> set(values.begin(), values.end());
    std::vector<bool> expected;
    for (auto probe : probes) {
      expected.push_back(set.contains(probe));
    }
    return expected;
  }

  // Builds a table of 'values' with concurrent inserts on the device and
  // checks lookups on the device and the host.
  template <typename T>
  void testDeviceBuild(int32_t numValues) {
    const auto values = makeValues<T>(numValues);
    const auto probes = makeProbes(values);
    const auto tableSize = intHashSetSize(numValues);
    auto table = allocator_->allocate<T>(tableSize);
    std::memset(table.get(), 0, tableSize * sizeof(T));
    auto deviceValues = copyToDevice(values);
    insertKernel<<<8, 256>>>(
        table.get(), tableSize, deviceValues.get(), numValues);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto expected = expectedContains(values, probes);
    EXPECT_EQ(containsOnDevice(table.get(), tableSize, probes), expected);
    std::vector<bool> onHost;
    for (auto probe : probes) {
      onHost.push_back(intHashSetContains(table.get(), tableSize, probe));
    }
    EXPECT_EQ(onHost, expected);
  }

  GpuAllocator* allocator_{nullptr};
  std::mt19937_64 rng_{1};
};

TEST_F(IntSetTest, hashSetBuiltOnDevice) {
  testDeviceBuild<int32_t>(10'000);
  testDeviceBuild<int64_t>(10'000);
  testDeviceBuild<int64_t>(1);
}

TEST_F(IntSetTest, hashSetBuiltOnHost) {
  const auto values = makeValues<int64_t>(1'000);
  const auto probes = makeProbes(values);
  const auto tableSize = intHashSetSize(static_cast<int32_t>(values.size()));
  std::vector<int64_t> hostTable(tableSize, 0);
  for (auto value : values) {
    intHashSetInsert(hostTable.data(), tableSize, value);
  }
  auto table = copyToDevice(hostTable);

  EXPECT_EQ(
      containsOnDevice<int64_t>(table.get(), tableSize, probes),
      expectedContains(values, probes));
}

TEST_F(IntSetTest, hashSetWithoutZero) {
  const std::vector<int64_t> values{5, -5, 1LL << 40};
  const std::vector<int64_t> probes{0, 5, -5, 1LL << 40, 6};
  const auto tableSize = intHashSetSize(static_cast<int32_t>(values.size()));
  std::vector<int64_t> hostTable(tableSize, 0);
  for (auto value : values) {
    intHashSetInsert(hostTable.data(), tableSize, value);
  }
  auto table = copyToDevice(hostTable);

  const std::vector<bool> expected{false, true, true, true, false};
  EXPECT_EQ(
      containsOnDevice<int64_t>(table.get(), tableSize, probes), expected);
}

TEST_F(IntSetTest, bitmapSet) {
  const int64_t min = -100;
  const uint64_t range = 1'000;
  std::vector<int64_t> values;
  for (int64_t value = min; value <= min + static_cast<int64_t>(range);
       value += 7) {
    values.push_back(value);
  }
  values.push_back(min + static_cast<int64_t>(range));
  std::vector<int64_t> hostBits(intBitmapSetWords(range), 0);
  for (auto value : values) {
    intBitmapSetInsert(
        reinterpret_cast<uint64_t*>(hostBits.data()), min, value);
  }
  auto bits = copyToDevice(hostBits);
  std::vector<int64_t> probes;
  for (int64_t value = min - 70; value <= min + 1'070; ++value) {
    probes.push_back(value);
  }
  // Values far from the range wrap around in the offset from 'min'.
  probes.push_back(std::numeric_limits<int64_t>::min());
  probes.push_back(std::numeric_limits<int64_t>::max());
  auto deviceProbes = copyToDevice(probes);
  auto result = allocator_->allocate<bool>(probes.size());

  bitmapContainsKernel<<<8, 256>>>(
      reinterpret_cast<const uint64_t*>(bits.get()),
      min,
      range,
      deviceProbes.get(),
      static_cast<int32_t>(probes.size()),
      result.get());
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  EXPECT_EQ(
      std::vector<bool>(result.get(), result.get() + probes.size()),
      expectedContains(values, probes));
}

} // namespace
} // namespace facebook::velox::wave
