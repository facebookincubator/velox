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

#include "velox/common/memory/ExternalArbitrator.h"

#include <gtest/gtest.h>

#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/Memory.h"

namespace facebook::velox::memory {
namespace {

constexpr std::string_view kKind{"EXTERNAL_TEST"};
constexpr uint64_t kMB{1 << 20};
constexpr uint64_t kReservationBlockSize{4 * kMB};

// Grants memory up to 'limit' and records what is reserved and released.
// Thread-safe, as ExternalArbitrator::Source requires.
class FakeSource : public ExternalArbitrator::Source {
 public:
  void reserve(uint64_t bytes) override {
    // Runs outside the lock: the callback may shrink the pool, which calls
    // release().
    if (onReserve_ != nullptr) {
      onReserve_();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (reservedBytes_ + bytes > limit_) {
      VELOX_FAIL(
          "Source denied reservation: {} reserved, {} requested",
          succinctBytes(reservedBytes_),
          succinctBytes(bytes));
    }
    reservedBytes_ += bytes;
    ++numReserves_;
  }

  void release(uint64_t bytes) override {
    std::lock_guard<std::mutex> lock(mutex_);
    VELOX_CHECK_LE(bytes, reservedBytes_);
    reservedBytes_ -= bytes;
    ++numReleases_;
  }

  void setLimit(uint64_t limit) {
    std::lock_guard<std::mutex> lock(mutex_);
    limit_ = limit;
  }

  // Sets a callback that reserve() runs before it checks the limit, the way an
  // external memory manager reclaims memory before it grants a request. Set it
  // before any concurrent use.
  void setOnReserve(std::function<void()> onReserve) {
    onReserve_ = std::move(onReserve);
  }

  uint64_t reservedBytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reservedBytes_;
  }

  int32_t numReserves() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return numReserves_;
  }

  int32_t numReleases() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return numReleases_;
  }

 private:
  std::function<void()> onReserve_;
  mutable std::mutex mutex_;
  uint64_t limit_{std::numeric_limits<uint64_t>::max()};
  uint64_t reservedBytes_{0};
  int32_t numReserves_{0};
  int32_t numReleases_{0};
};

class ExternalArbitratorTest : public testing::Test {
 protected:
  void SetUp() override {
    MemoryArbitrator::registerFactory(
        std::string(kKind), [this](const MemoryArbitrator::Config& config) {
          return std::make_unique<ExternalArbitrator>(config, &source_);
        });
    MemoryManager::Options options;
    options.arbitratorKind = kKind;
    options.extraArbitratorConfigs = {
        {std::string(
             ExternalArbitrator::ExtraConfig::kMemoryReservationBlockSize),
         fmt::format("{}B", kReservationBlockSize)},
    };
    manager_ = std::make_unique<MemoryManager>(options);
  }

  void TearDown() override {
    manager_.reset();
    MemoryArbitrator::unregisterFactory(std::string(kKind));
  }

  FakeSource source_;
  std::unique_ptr<MemoryManager> manager_;
};

TEST_F(ExternalArbitratorTest, growTakesReservationBlocksFromSource) {
  auto root = manager_->addRootPool("root");
  auto leaf = root->addLeafChild("leaf");

  // The leaf reserves 1MB, which the arbitrator rounds up to one 4MB block from
  // the source.
  auto* small = leaf->allocate(1 << 10);
  EXPECT_EQ(source_.numReserves(), 1);
  EXPECT_EQ(source_.reservedBytes(), 4 * kMB);
  EXPECT_EQ(root->capacity(), 4 * kMB);

  // The leaf reserves 8MB more. The arbitrator reuses the 3MB of free capacity
  // and takes the remaining 5MB from the source, rounded up to 8MB.
  auto* large = leaf->allocate(8 * kMB);
  EXPECT_EQ(source_.numReserves(), 2);
  EXPECT_EQ(source_.reservedBytes(), 12 * kMB);
  EXPECT_EQ(root->capacity(), 12 * kMB);

  leaf->free(large, 8 * kMB);
  leaf->free(small, 1 << 10);
}

TEST_F(ExternalArbitratorTest, sourceDenial) {
  source_.setLimit(kReservationBlockSize);
  auto root = manager_->addRootPool("root");
  auto leaf = root->addLeafChild("leaf");
  auto* buffer = leaf->allocate(1 << 10);

  // The 8MB request reuses 3MB of free capacity and asks the source for 8MB,
  // which exceeds its limit.
  VELOX_ASSERT_THROW(leaf->allocate(8 * kMB), "Source denied reservation");
  // The 3MB taken back from the pool go back to the source.
  EXPECT_EQ(source_.numReserves(), 1);
  EXPECT_EQ(source_.reservedBytes(), kMB);
  EXPECT_EQ(root->capacity(), kMB);

  leaf->free(buffer, 1 << 10);
}

TEST_F(ExternalArbitratorTest, sourceDenialOnFirstGrowth) {
  source_.setLimit(kMB);
  auto root = manager_->addRootPool("root");
  auto leaf = root->addLeafChild("leaf");

  // The pool has no free capacity to take back, so nothing returns to the
  // source.
  VELOX_ASSERT_THROW(leaf->allocate(1 << 10), "Source denied reservation");
  EXPECT_EQ(source_.numReserves(), 0);
  EXPECT_EQ(source_.numReleases(), 0);
  EXPECT_EQ(source_.reservedBytes(), 0);
  EXPECT_EQ(root->capacity(), 0);
}

TEST_F(ExternalArbitratorTest, sourceReclaimsDuringReserve) {
  source_.setLimit(kReservationBlockSize);
  auto root = manager_->addRootPool("root");
  auto leaf = root->addLeafChild("leaf");
  auto* kept = leaf->allocate(1 << 10);
  auto* spilled = leaf->allocate(2 * kMB);
  ASSERT_EQ(source_.reservedBytes(), 4 * kMB);
  ASSERT_EQ(root->reservedBytes(), 3 * kMB);

  // Stands in for a spill that the external manager runs before deciding: frees
  // 'spilled', returns the freed capacity, then denies the request.
  source_.setOnReserve([&]() {
    leaf->free(spilled, 2 * kMB);
    manager_->arbitrator()->shrinkCapacity(root.get(), 0);
  });

  // The 8MB request takes back 1MB of free capacity and asks for 8MB. The spill
  // returns 2MB, and the denial returns the 1MB taken back.
  VELOX_ASSERT_THROW(leaf->allocate(8 * kMB), "Source denied reservation");
  EXPECT_EQ(source_.numReleases(), 2);
  EXPECT_EQ(source_.reservedBytes(), kMB);
  EXPECT_EQ(root->capacity(), kMB);
  EXPECT_EQ(root->reservedBytes(), kMB);

  leaf->free(kept, 1 << 10);
}

TEST_F(ExternalArbitratorTest, maxCapacityExceeded) {
  auto root = manager_->addRootPool("root", kReservationBlockSize);
  auto leaf = root->addLeafChild("leaf");
  auto* buffer = leaf->allocate(1 << 10);

  // Growing by the 3MB of free capacity plus 8MB from the source exceeds the
  // 4MB max capacity.
  VELOX_ASSERT_THROW(
      leaf->allocate(8 * kMB),
      "Memory pool cannot grow beyond its max capacity");
  // The 3MB taken back and the 8MB the source granted all return.
  EXPECT_EQ(source_.numReserves(), 2);
  EXPECT_EQ(source_.reservedBytes(), kMB);
  EXPECT_EQ(root->capacity(), kMB);

  leaf->free(buffer, 1 << 10);
}

TEST_F(ExternalArbitratorTest, shrinkReturnsFreeCapacity) {
  auto root = manager_->addRootPool("root");
  auto leaf = root->addLeafChild("leaf");
  leaf->free(leaf->allocate(1 << 10), 1 << 10);
  ASSERT_EQ(source_.reservedBytes(), 4 * kMB);

  EXPECT_EQ(manager_->arbitrator()->shrinkCapacity(root.get(), kMB), kMB);
  EXPECT_EQ(root->capacity(), 3 * kMB);
  EXPECT_EQ(source_.reservedBytes(), 3 * kMB);
}

TEST_F(ExternalArbitratorTest, shrinkPools) {
  auto root = manager_->addRootPool("root");
  auto leaf = root->addLeafChild("leaf");
  auto* buffer = leaf->allocate(1 << 10);
  ASSERT_EQ(source_.reservedBytes(), 4 * kMB);

  // The pool has no reclaimer, so only its 3MB of free capacity return.
  EXPECT_EQ(manager_->shrinkPools(), 3 * kMB);
  EXPECT_EQ(root->capacity(), kMB);
  EXPECT_EQ(source_.reservedBytes(), kMB);

  leaf->free(buffer, 1 << 10);
}

TEST_F(ExternalArbitratorTest, concurrentGrowth) {
  constexpr int32_t kNumThreads{8};
  constexpr int32_t kNumIterations{1'000};
  auto root = manager_->addRootPool("root");

  // Each thread acts as a driver with its own leaf pool, allocating and
  // freeing sizes from 1KB to 8MB.
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int32_t i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i]() {
      auto leaf = root->addLeafChild(fmt::format("leaf{}", i));
      std::mt19937 random(i);
      std::uniform_int_distribution<uint64_t> sizes(1 << 10, 8 * kMB);
      std::vector<std::pair<void*, uint64_t>> buffers;
      for (int32_t j = 0; j < kNumIterations; ++j) {
        const auto size = sizes(random);
        buffers.emplace_back(leaf->allocate(size), size);
        if (buffers.size() > 4) {
          leaf->free(buffers.front().first, buffers.front().second);
          buffers.erase(buffers.begin());
        }
      }
      for (const auto& [buffer, size] : buffers) {
        leaf->free(buffer, size);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(root->reservedBytes(), 0);
  EXPECT_EQ(source_.reservedBytes(), root->capacity());
  manager_->arbitrator()->shrinkCapacity(root.get(), 0);
  EXPECT_EQ(root->capacity(), 0);
  EXPECT_EQ(source_.reservedBytes(), 0);
}

TEST_F(ExternalArbitratorTest, removePoolReleasesCapacity) {
  {
    auto root = manager_->addRootPool("root");
    auto leaf = root->addLeafChild("leaf");
    leaf->free(leaf->allocate(1 << 10), 1 << 10);
    ASSERT_EQ(source_.reservedBytes(), 4 * kMB);
  }
  EXPECT_EQ(source_.reservedBytes(), 0);

  // The arbitrator accepts a new pool after the previous one is removed.
  auto root = manager_->addRootPool("root");
  EXPECT_EQ(root->capacity(), 0);
}

TEST_F(ExternalArbitratorTest, secondRootPool) {
  auto root = manager_->addRootPool("root");
  VELOX_ASSERT_THROW(
      manager_->addRootPool("second"),
      "ExternalArbitrator must serve only one root pool: second");
}

TEST_F(ExternalArbitratorTest, memoryReservationBlockSize) {
  EXPECT_EQ(
      ExternalArbitrator::ExtraConfig::memoryReservationBlockSize({}),
      128 * kMB);
  EXPECT_EQ(
      ExternalArbitrator::ExtraConfig::memoryReservationBlockSize(
          {{std::string(
                ExternalArbitrator::ExtraConfig::kMemoryReservationBlockSize),
            "16MB"}}),
      16 * kMB);
}

} // namespace
} // namespace facebook::velox::memory
