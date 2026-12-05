/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <fmt/core.h>
#include <folly/Random.h>
#include <glog/logging.h>
#include "velox/common/Casts.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/selection/tests/RandomEncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/tests/SharedDictionaryEncodingTestUtils.h"

namespace facebook::nimble {
namespace {

// Seeds of earlier randomized runs that hit distinct shapes. They run before
// the random seed.
constexpr std::array<uint32_t, 6> kRandomizedRegressionSeeds{
    // No rows.
    1510710912,
    // A single row that misses.
    4244079633,
    // Every row misses, including row 0.
    3269804569,
    // No misses, with nulls and random child encodings.
    1045285987,
    // Dense misses, including the first and last rows.
    3596669405,
    // A one-entry dictionary, sparse misses and nulls.
    3634538590,
};

// One randomized stream per seed: the values, the dictionary that holds some of
// them, and the reads to check.
template <typename T>
class SharedDictionaryEncodingRandomizedTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() final {
    rootPool_ = velox::memory::memoryManager()->addRootPool(
        "SharedDictionaryEncodingRandomizedTest");
    pool_ =
        rootPool_->addLeafChild("SharedDictionaryEncodingRandomizedTestLeaf");
    buffer_ = std::make_unique<Buffer>(*pool_);
  }

  std::function<void*(uint32_t)> stringBufferFactory() {
    return [&](uint32_t totalLength) {
      auto& buffer = stringBuffers_.emplace_back(
          velox::AlignedBuffer::allocate<char>(totalLength, pool_.get()));
      return buffer->asMutable<void>();
    };
  }

  std::unique_ptr<Encoding> createEncoding(
      std::string_view encoded,
      const Encoding::Options& options) {
    return EncodingFactory{options}.create(
        *pool_, encoded, stringBufferFactory());
  }

  // The policy of a SharedDictionary value stream of T whose children select
  // FixedBitWidth, or Trivial where FixedBitWidth does not apply.
  static std::unique_ptr<EncodingSelectionPolicy<T>> fixedPolicy() {
    ManualEncodingSelectionPolicyFactory factory{
        {{EncodingType::FixedBitWidth, 1.0}}, std::nullopt};
    return velox::checkedPointerCast<EncodingSelectionPolicy<T>>(
        factory.createPolicy(TypeTraits<T>::dataType));
  }

  template <typename U>
  static std::unique_ptr<EncodingSelectionPolicy<U>> trivialPolicy() {
    ManualEncodingSelectionPolicyFactory factory{
        {{EncodingType::Trivial, 1.0}}, std::nullopt};
    return velox::checkedPointerCast<EncodingSelectionPolicy<U>>(
        factory.createPolicy(TypeTraits<U>::dataType));
  }

  // Distinct values: the first `entryCount` are the dictionary, the rest are
  // misses. Strings point into `strings_`.
  std::vector<T> distinctValues(size_t count, std::mt19937& rng) {
    std::vector<T> values;
    if constexpr (std::is_same_v<T, std::string_view>) {
      strings_.clear();
      strings_.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        // The empty string is a value like any other.
        strings_.push_back(
            i == 0 ? std::string{}
                   : fmt::format(
                         "v{}{}",
                         i,
                         std::string(
                             std::uniform_int_distribution<size_t>{0, 20}(rng),
                             'x')));
      }
      values.assign(strings_.begin(), strings_.end());
    } else {
      std::vector<T> candidates;
      std::uniform_int_distribution<int64_t> distribution{
          static_cast<int64_t>(std::numeric_limits<T>::lowest()),
          static_cast<int64_t>(std::min<uint64_t>(
              std::numeric_limits<T>::max(),
              std::numeric_limits<int64_t>::max()))};
      // Small types cannot hold `count` distinct values.
      count = std::min<size_t>(
          count,
          sizeof(T) == 1 ? size_t{256} : std::numeric_limits<size_t>::max());
      std::set<T> seen;
      // The type's edges are values like any other.
      for (const T edge :
           {std::numeric_limits<T>::lowest(), std::numeric_limits<T>::max()}) {
        if (values.size() < count && seen.insert(edge).second) {
          values.push_back(edge);
        }
      }
      while (values.size() < count) {
        const auto value = static_cast<T>(distribution(rng));
        if (seen.insert(value).second) {
          values.push_back(value);
        }
      }
    }
    std::shuffle(values.begin(), values.end(), rng);
    return values;
  }

  void runSeed(uint32_t seed) {
    SCOPED_TRACE(
        fmt::format("seed={}, dataType={}", seed, TypeTraits<T>::dataType));
    std::mt19937 rng{seed};
    const auto draw = [&](uint32_t low, uint32_t high) {
      return std::uniform_int_distribution<uint32_t>{low, high}(rng);
    };

    const uint32_t entryCount = draw(0, 3) == 0 ? 1 : draw(1, 200);
    const auto distinct = distinctValues(entryCount + draw(1, 50), rng);
    const std::vector<T> entries{
        distinct.begin(),
        distinct.begin() + std::min<size_t>(entryCount, distinct.size() - 1)};
    const std::span<const T> misses{
        distinct.begin() + entries.size(), distinct.end()};

    // 0 and 1 rows are shapes of their own.
    const uint32_t rowShape = draw(0, 9);
    const uint32_t rowCount =
        rowShape == 0 ? 0 : (rowShape == 1 ? 1 : draw(2, 3'000));
    // No misses, every row a miss, or each row a miss with some probability.
    const uint32_t missMode = draw(0, 2);
    const double missProbability = missMode == 0
        ? 0.0
        : (missMode == 1 ? 1.0
                         : std::uniform_real_distribution<double>{0, 1}(rng));
    const bool missFirstRow = missMode != 0 && draw(0, 1) == 0;
    const bool missLastRow = missMode != 0 && draw(0, 1) == 0;
    const bool nullable = draw(0, 2) == 0;
    const double nullProbability =
        nullable ? std::uniform_real_distribution<double>{0, 1}(rng) : 0.0;
    const bool randomChildEncodings = draw(0, 1) == 0;
    const auto shape = fmt::format(
        "entries={}, misses={}, rows={}, missProbability={}, "
        "missFirstRow={}, missLastRow={}, nullProbability={}, "
        "randomChildEncodings={}",
        entries.size(),
        misses.size(),
        rowCount,
        missProbability,
        missFirstRow,
        missLastRow,
        nullProbability,
        randomChildEncodings);
    SCOPED_TRACE(shape);
    LOG(INFO) << shape;

    // The rows, null rows, and the non-null values the encoding stores.
    std::vector<bool> nullRows(rowCount);
    std::vector<T> values;
    std::vector<uint32_t> indices;
    std::vector<char> inDictionary;
    std::bernoulli_distribution missDistribution{missProbability};
    std::bernoulli_distribution nullDistribution{nullProbability};
    for (uint32_t row = 0; row < rowCount; ++row) {
      nullRows[row] = nullDistribution(rng);
      if (nullRows[row]) {
        continue;
      }
      const bool forcedMiss =
          (missFirstRow && row == 0) || (missLastRow && row + 1 == rowCount);
      if (forcedMiss || missDistribution(rng)) {
        values.push_back(misses[draw(0, misses.size() - 1)]);
        inDictionary.push_back(false);
      } else {
        const auto index = draw(0, entries.size() - 1);
        values.push_back(entries[index]);
        indices.push_back(index);
        inDictionary.push_back(true);
      }
    }
    const bool hasMisses = indices.size() < values.size();
    // Flags are passed only with misses.
    if (!hasMisses) {
      inDictionary.clear();
    }

    std::unique_ptr<EncodingSelectionPolicy<T>> policy;
    if (randomChildEncodings) {
      policy = velox::checkedPointerCast<EncodingSelectionPolicy<T>>(
          testing::RandomEncodingSelectionPolicyFactory{seed}.createPolicy(
              TypeTraits<T>::dataType));
    } else {
      policy = fixedPolicy();
    }
    const std::span<const bool> flags{
        reinterpret_cast<const bool*>(inDictionary.data()),
        inDictionary.size()};
    std::string encoded{SharedDictionaryEncoding<T>::encode(
        std::move(policy),
        SharedDictionaryEncodingInput{
            .indices = indices, .inDictionary = flags},
        values,
        *buffer_)};
    const std::string sharedDictionaryEncoded = encoded;
    if (nullable) {
      std::vector<char> nonNulls(rowCount);
      for (uint32_t row = 0; row < rowCount; ++row) {
        nonNulls[row] = !nullRows[row];
      }
      const std::string nulls{EncodingFactory::encode<bool>(
          trivialPolicy<bool>(),
          std::span<const bool>{
              reinterpret_cast<const bool*>(nonNulls.data()), nonNulls.size()},
          *buffer_)};
      encoded = std::string{NullableEncoding<T>::encodeNullable(
          rowCount, sharedDictionaryEncoded, nulls, *buffer_)};
    }

    // Null rows materialize as T().
    std::vector<T> expected(rowCount);
    for (uint32_t row = 0, valueIndex = 0; row < rowCount; ++row) {
      if (!nullRows[row]) {
        expected[row] = values[valueIndex++];
      }
    }
    const Encoding::Options options{
        .sharedDictionaryAlphabet = test::createSharedDictionaryAlphabet<T>(
            entries, /*candidateEncodings=*/{}, pool_.get())};
    auto encoding = createEncoding(encoded, options);
    ASSERT_EQ(encoding->rowCount(), rowCount);

    // Reads `count` rows and compares them with the expected rows from `row`.
    const auto expectRows = [&](uint32_t row, uint32_t count) {
      Vector<T> output{pool_.get(), count};
      encoding->materialize(count, output.data());
      for (uint32_t i = 0; i < count; ++i) {
        ASSERT_EQ(output[i], expected[row + i]) << "row " << row + i;
      }
    };
    {
      SCOPED_TRACE("materialize");
      expectRows(0, rowCount);
    }
    {
      SCOPED_TRACE("skip and materialize");
      encoding->reset();
      uint32_t row = 0;
      while (row < rowCount) {
        const auto count = std::min(draw(1, 300), rowCount - row);
        if (draw(0, 1) == 0) {
          encoding->skip(count);
        } else {
          expectRows(row, count);
        }
        row += count;
      }
    }

    auto sharedDictionary = createEncoding(sharedDictionaryEncoded, options);
    if (hasMisses) {
      SCOPED_TRACE("misses");
      Vector<uint32_t> output{pool_.get(), values.size()};
      NIMBLE_ASSERT_THROW(
          sharedDictionary->materializeIndices(values.size(), output.data()),
          "Materializing the indices of a shared dictionary encoding with "
          "exceptions is not supported");
      NIMBLE_ASSERT_THROW(
          SharedDictionaryEncoding<T>::slice(
              sharedDictionaryEncoded,
              /*offset=*/0,
              /*length=*/1,
              *buffer_,
              options),
          "Slicing a shared dictionary encoding with exceptions is not "
          "supported yet.");
    } else {
      SCOPED_TRACE("no misses");
      Vector<uint32_t> output{pool_.get(), values.size()};
      sharedDictionary->materializeIndices(values.size(), output.data());
      EXPECT_EQ(std::vector<uint32_t>(output.begin(), output.end()), indices);
    }

    {
      SCOPED_TRACE("rebind");
      // The same encoding reads another stream of the dictionary, with its
      // own row count, misses and child encodings, and then the first again.
      const uint32_t otherRowShape = draw(0, 9);
      const uint32_t otherRowCount =
          otherRowShape == 0 ? 0 : (otherRowShape == 1 ? 1 : draw(2, 3'000));
      const uint32_t otherMissMode = draw(0, 2);
      const double otherMissProbability = otherMissMode == 0
          ? 0.0
          : (otherMissMode == 1
                 ? 1.0
                 : std::uniform_real_distribution<double>{0, 1}(rng));
      const bool otherRandomChildEncodings = draw(0, 1) == 0;
      SCOPED_TRACE(
          fmt::format(
              "otherRows={}, otherMissProbability={}, "
              "otherRandomChildEncodings={}",
              otherRowCount,
              otherMissProbability,
              otherRandomChildEncodings));
      std::vector<T> otherValues;
      std::vector<uint32_t> otherIndices;
      std::vector<char> otherInDictionary;
      std::bernoulli_distribution otherMissDistribution{otherMissProbability};
      for (uint32_t row = 0; row < otherRowCount; ++row) {
        if (otherMissDistribution(rng)) {
          otherValues.push_back(misses[draw(0, misses.size() - 1)]);
          otherInDictionary.push_back(false);
        } else {
          const auto index = draw(0, entries.size() - 1);
          otherValues.push_back(entries[index]);
          otherIndices.push_back(index);
          otherInDictionary.push_back(true);
        }
      }
      // Flags are passed only with misses.
      if (otherIndices.size() == otherValues.size()) {
        otherInDictionary.clear();
      }
      std::unique_ptr<EncodingSelectionPolicy<T>> otherPolicy;
      if (otherRandomChildEncodings) {
        otherPolicy = velox::checkedPointerCast<EncodingSelectionPolicy<T>>(
            testing::RandomEncodingSelectionPolicyFactory{seed + 1}
                .createPolicy(TypeTraits<T>::dataType));
      } else {
        otherPolicy = fixedPolicy();
      }
      const std::string otherEncoded{SharedDictionaryEncoding<T>::encode(
          std::move(otherPolicy),
          SharedDictionaryEncodingInput{
              .indices = otherIndices,
              .inDictionary =
                  std::span<const bool>{
                      reinterpret_cast<const bool*>(otherInDictionary.data()),
                      otherInDictionary.size()}},
          otherValues,
          *buffer_)};

      // Reads every row, then skips and reads random runs.
      const auto expectValues = [&](const std::vector<T>& expectedValues) {
        const auto numRows = static_cast<uint32_t>(expectedValues.size());
        ASSERT_EQ(sharedDictionary->rowCount(), numRows);
        Vector<T> output{pool_.get(), numRows};
        sharedDictionary->materialize(numRows, output.data());
        EXPECT_EQ(std::vector<T>(output.begin(), output.end()), expectedValues);
        sharedDictionary->reset();
        uint32_t row = 0;
        while (row < numRows) {
          const auto count = std::min(draw(1, 300), numRows - row);
          if (draw(0, 1) == 0) {
            sharedDictionary->skip(count);
          } else {
            sharedDictionary->materialize(count, output.data());
            EXPECT_EQ(
                std::vector<T>(output.begin(), output.begin() + count),
                std::vector<T>(
                    expectedValues.begin() + row,
                    expectedValues.begin() + row + count));
          }
          row += count;
        }
      };
      ASSERT_TRUE(
          sharedDictionary->rebind(otherEncoded, stringBufferFactory()));
      expectValues(otherValues);
      ASSERT_TRUE(sharedDictionary->rebind(
          sharedDictionaryEncoded, stringBufferFactory()));
      expectValues(values);
    }
  }

 private:
  std::shared_ptr<velox::memory::MemoryPool> rootPool_;
  std::shared_ptr<velox::memory::MemoryPool> pool_;
  std::unique_ptr<Buffer> buffer_;
  std::vector<velox::BufferPtr> stringBuffers_;
  std::vector<std::string> strings_;
};

using SharedDictionaryValueTypes = ::testing::Types<
    int8_t,
    uint8_t,
    int16_t,
    uint16_t,
    int32_t,
    uint32_t,
    int64_t,
    uint64_t,
    std::string_view>;
TYPED_TEST_SUITE(
    SharedDictionaryEncodingRandomizedTest,
    SharedDictionaryValueTypes);

// SharedDictionaryEncoding<T>::encode() of a random stream against a random
// dictionary that misses some, none or all of its values, read back in full,
// with skips, and after a rebind.
TYPED_TEST(SharedDictionaryEncodingRandomizedTest, roundTrip) {
  for (const auto seed : kRandomizedRegressionSeeds) {
    this->runSeed(seed);
  }
  const uint32_t seed = folly::Random::secureRand32();
  LOG(INFO) << "seed=" << seed;
  this->runSeed(seed);
}

} // namespace
} // namespace facebook::nimble
