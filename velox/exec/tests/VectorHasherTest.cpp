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
#include "velox/exec/VectorHasher.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <array>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/PageBeforeGuard.h"
#include "velox/type/Type.h"
#include "velox/type/tests/utils/CustomTypesForTesting.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::exec {
namespace {

using velox::test::BIGINT_TYPE_WITH_CUSTOM_COMPARISON;

class VectorHasherTest : public testing::Test,
                         public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance({});
  }

  // Returns 'size' hashes, all 0.
  static raw_vector<uint64_t> makeZeroHashes(vector_size_t size) {
    raw_vector<uint64_t> hashes(size);
    std::fill(hashes.begin(), hashes.end(), 0);
    return hashes;
  }

  // Returns 'size' rows with the odd ones selected.
  static SelectivityVector makeOddRows(vector_size_t size) {
    SelectivityVector oddRows(size);
    for (int32_t i = 0; i < size; i += 2) {
      oddRows.setValid(i, false);
    }
    oddRows.updateBounds();
    return oddRows;
  }

  template <typename T>
  void testComputeValueIds(bool withNulls) {
    vector_size_t size = 1'111;
    auto isNullAt =
        withNulls ? velox::test::VectorMaker::nullEvery(5) : nullptr;

    // Values in the middle of the range.
    auto vector = makeFlatVector<T>(
        size, [](vector_size_t row) { return row % 17; }, isNullAt);
    auto outOfRangeVector = makeFlatVector<T>(
        size, [](vector_size_t row) { return row % 19; }, isNullAt);
    testComputeValueIds(vector, outOfRangeVector);
    testComputeValueIds(vector, outOfRangeVector, 27);

    // Values at the lower end of the range.
    vector = makeFlatVector<T>(
        size,
        [](vector_size_t row) {
          return std::numeric_limits<T>::min() + row % 17;
        },
        isNullAt);
    testComputeValueIds(vector);

    // Values at the upper end of the range.
    vector = makeFlatVector<T>(
        size,
        [](vector_size_t row) {
          return std::numeric_limits<T>::max() - 16 + row % 17;
        },
        isNullAt);
    testComputeValueIds(vector);
  }

  void testComputeValueIds(
      const VectorPtr& vector,
      const VectorPtr& outOfRangeVector = nullptr,
      uint64_t multiplier = 1) {
    auto size = vector->size();

    SelectivityVector allRows(size);
    auto hasher = VectorHasher::create(vector->type(), 0);
    auto result = makeZeroHashes(size);
    hasher->decode(*vector, allRows);
    auto ok = hasher->computeValueIds(allRows, result);
    ASSERT_FALSE(ok);

    uint64_t asRange;
    uint64_t asDistinct;
    hasher->cardinality(0, asRange, asDistinct);
    ASSERT_EQ(18, asRange);
    ASSERT_EQ(18, asDistinct);

    auto rangeSize = hasher->enableValueRange(multiplier, 0);
    ASSERT_EQ(18 * multiplier, rangeSize);

    hasher->decode(*vector, allRows);
    ok = hasher->computeValueIds(allRows, result);
    ASSERT_TRUE(ok);
    for (auto i = 0; i < size; i++) {
      if (vector->isNullAt(i)) {
        ASSERT_EQ(0, result[i]) << "at " << i;
      } else {
        ASSERT_EQ((i % 17 + 1) * multiplier, result[i]) << "at " << i;
      }
    }

    auto oddRows = makeOddRows(size);
    result = makeZeroHashes(size);
    hasher->decode(*vector, oddRows);
    ok = hasher->computeValueIds(oddRows, result);
    ASSERT_TRUE(ok);
    for (auto i = 0; i < size; i++) {
      if (i % 2 == 0 || vector->isNullAt(i)) {
        ASSERT_EQ(0, result[i]) << "at " << i;
      } else {
        ASSERT_EQ((i % 17 + 1) * multiplier, result[i]) << "at " << i;
      }
    }

    if (outOfRangeVector) {
      hasher->decode(*outOfRangeVector, allRows);
      ok = hasher->computeValueIds(allRows, result);
      ASSERT_FALSE(ok);

      hasher->cardinality(0, asRange, asDistinct);
      ASSERT_GT(asRange, 18);
      ASSERT_GT(asDistinct, 18);
    }
  }

  // Checks that 'actual' and 'expected' hash the same, row by row.
  static void testCustomComparison(
      const VectorPtr& actual,
      const VectorPtr& expected) {
    // Vector hasher should hash the values in actual to the same hashes as it
    // does when hashing the values in expected.
    ASSERT_EQ(actual->size(), expected->size());

    auto vectorHasher = VectorHasher::create(actual->type(), 1);
    ASSERT_EQ(vectorHasher->channel(), 1);

    SelectivityVector allRows(actual->size());

    auto actualHashes = makeZeroHashes(actual->size());
    vectorHasher->decode(*actual, allRows);
    vectorHasher->hash(allRows, false, actualHashes);

    auto expectedHashes = makeZeroHashes(expected->size());
    vectorHasher->decode(*expected, allRows);
    vectorHasher->hash(allRows, false, expectedHashes);

    for (int32_t i = 0; i < actual->size(); i++) {
      EXPECT_EQ(actualHashes[i], expectedHashes[i])
          << "at " << i << " values: " << actual->toString(i) << " "
          << expected->toString(i);
    }
  }
};

TEST_F(VectorHasherTest, flat) {
  auto hasher = VectorHasher::create(BIGINT(), 1);
  ASSERT_EQ(hasher->channel(), 1);
  ASSERT_EQ(hasher->typeKind(), TypeKind::BIGINT);

  constexpr vector_size_t kSize = 100;
  auto vector = makeFlatVector<int64_t>(
      kSize,
      [](auto row) { return row; },
      velox::test::VectorMaker::nullEvery(5));
  const SelectivityVector allRows(kSize);
  const auto oddRows = makeOddRows(kSize);

  auto hashes = makeZeroHashes(kSize);
  hasher->decode(*vector, oddRows);
  hasher->hash(oddRows, false, hashes);
  for (int32_t i = 0; i < kSize; i++) {
    if (i % 2 == 0) {
      EXPECT_EQ(hashes[i], 0);
    } else if (i % 5 == 0) {
      EXPECT_EQ(hashes[i], VectorHasher::kNullHash) << "at " << i;
    } else {
      EXPECT_EQ(hashes[i], folly::hasher<int64_t>()(i)) << "at " << i;
    }
  }

  hasher->decode(*vector, allRows);
  hasher->hash(allRows, false, hashes);
  for (int32_t i = 0; i < kSize; i++) {
    if (i % 5 == 0) {
      EXPECT_EQ(hashes[i], VectorHasher::kNullHash) << "at " << i;
    } else {
      EXPECT_EQ(hashes[i], folly::hasher<int64_t>()(i)) << "at " << i;
    }
  }

  // Test precompute methods for single null value.
  hasher->precompute(*vector);
  hasher->hashPrecomputed(allRows, false, hashes);
  for (int32_t i = 0; i < kSize; i++) {
    EXPECT_EQ(VectorHasher::kNullHash, hashes[i]);
  }

  // Test precompute methods for single value '7'.
  vector->set(0, 7);
  hasher->precompute(*vector);
  hasher->hashPrecomputed(allRows, false, hashes);
  auto expected = folly::hasher<int64_t>()(7);
  for (int32_t i = 0; i < kSize; i++) {
    EXPECT_EQ(expected, hashes[i]);
  }

  // Test precompute methods for mixed value '7' with value '55'.
  vector->set(0, 55);
  hasher->precompute(*vector);
  hasher->hashPrecomputed(allRows, true, hashes);
  expected = bits::hashMix(expected, folly::hasher<int64_t>()(55));
  for (int32_t i = 0; i < kSize; i++) {
    EXPECT_EQ(expected, hashes[i]);
  }
}

TEST_F(VectorHasherTest, nans) {
  // Sanity check to ensure the NaNs are correctly hashed, that is, all NaNs are
  // considered equal and therefore should have the same hash.
  static const auto kNaN = std::numeric_limits<double>::quiet_NaN();
  static const auto kSNaN = std::numeric_limits<double>::signaling_NaN();
  folly::hasher<double> hasher;
  static const auto kNaNHash = hasher(kNaN);
  auto vectorHasher = VectorHasher::create(DOUBLE(), 1);
  ASSERT_EQ(vectorHasher->channel(), 1);
  ASSERT_EQ(vectorHasher->typeKind(), TypeKind::DOUBLE);

  // Using two different binary representations of NaN.
  std::vector<double> inputValues = {1.0, -1.0, kNaN, kSNaN, 0.0, -0.0};
  auto vector = makeFlatVector<double>(inputValues);

  auto hashes = makeZeroHashes(inputValues.size());
  SelectivityVector allRows(inputValues.size());
  vectorHasher->decode(*vector, allRows);
  vectorHasher->hash(allRows, false, hashes);
  std::vector<uint64_t> expected = {
      hasher(1.0), hasher(-1.0), kNaNHash, kNaNHash, hasher(0.0), hasher(0.0)};
  for (int32_t i = 0; i < inputValues.size(); i++) {
    EXPECT_EQ(hashes[i], expected[i]) << "at " << i;
  }
}

TEST_F(VectorHasherTest, nonNullConstant) {
  auto hasher = VectorHasher::create(INTEGER(), 1);
  auto vector = makeConstant<int32_t>(123, 100);
  const SelectivityVector allRows(vector->size());
  const auto oddRows = makeOddRows(vector->size());

  auto hash = folly::hasher<int32_t>()(123);

  auto hashes = makeZeroHashes(100);
  hasher->decode(*vector, oddRows);
  hasher->hash(oddRows, false, hashes);
  for (int32_t i = 0; i < 100; i++) {
    EXPECT_EQ(hashes[i], (i % 2 == 0) ? 0 : hash) << "at " << i;
  }

  hasher->decode(*vector, allRows);
  hasher->hash(allRows, false, hashes);
  for (int32_t i = 0; i < 100; i++) {
    EXPECT_EQ(hashes[i], hash) << "at " << i;
  }
}

TEST_F(VectorHasherTest, nullConstant) {
  auto hasher = VectorHasher::create(INTEGER(), 1);
  auto vector = makeNullConstant(TypeKind::INTEGER, 100);
  const SelectivityVector allRows(vector->size());
  const auto oddRows = makeOddRows(vector->size());

  auto hashes = makeZeroHashes(100);
  hasher->decode(*vector, oddRows);
  hasher->hash(oddRows, false, hashes);
  for (int32_t i = 0; i < 100; i++) {
    EXPECT_EQ(hashes[i], (i % 2 == 0) ? 0 : VectorHasher::kNullHash)
        << "at " << i;
  }

  hasher->decode(*vector, allRows);
  hasher->hash(allRows, false, hashes);
  for (int32_t i = 0; i < 100; i++) {
    EXPECT_EQ(hashes[i], VectorHasher::kNullHash) << "at " << i;
  }
}

TEST_F(VectorHasherTest, unknown) {
  auto hasher = VectorHasher::create(UNKNOWN(), 1);
  auto vector = makeAllNullFlatVector<UnknownValue>(100);
  const SelectivityVector allRows(vector->size());
  const auto oddRows = makeOddRows(vector->size());

  // Test hashing without mixing.
  auto hashes = makeZeroHashes(100);
  hasher->decode(*vector, oddRows);
  hasher->hash(oddRows, false, hashes);
  for (int32_t i = 0; i < 100; i++) {
    EXPECT_EQ(hashes[i], (i % 2 == 0) ? 0 : VectorHasher::kNullHash)
        << "at " << i;
  }

  hasher->decode(*vector, allRows);
  hasher->hash(allRows, false, hashes);
  for (int32_t i = 0; i < 100; i++) {
    EXPECT_EQ(hashes[i], VectorHasher::kNullHash) << "at " << i;
  }

  // Test mixing.
  std::iota(hashes.begin(), hashes.end(), 0);
  hasher->hash(allRows, true, hashes);
  for (int32_t i = 0; i < 100; i++) {
    auto expected = bits::hashMix(i, VectorHasher::kNullHash);
    EXPECT_EQ(hashes[i], expected) << "at " << i;
  }
}

TEST_F(VectorHasherTest, dictionary) {
  auto hasher = VectorHasher::create(BIGINT(), 1);

  // The values 3 to 12, repeated 10 times.
  auto dictionaryVector = wrapInDictionary(
      makeIndices(100, [](auto row) { return row % 10; }),
      100,
      makeFlatVector<int64_t>(10, [](auto row) { return row + 3; }));
  const SelectivityVector allRows(dictionaryVector->size());
  const auto oddRows = makeOddRows(dictionaryVector->size());

  auto hashes = makeZeroHashes(100);
  hasher->decode(*dictionaryVector, oddRows);
  hasher->hash(oddRows, false, hashes);
  for (int32_t i = 0; i < 100; i++) {
    if (i % 2 == 0) {
      EXPECT_EQ(hashes[i], 0) << "at " << i;
    } else {
      EXPECT_EQ(hashes[i], folly::hasher<int64_t>()(i % 10 + 3)) << "at " << i;
    }
  }

  hasher->decode(*dictionaryVector, allRows);
  hasher->hash(allRows, false, hashes);
  for (int32_t i = 0; i < 100; i++) {
    EXPECT_EQ(hashes[i], folly::hasher<int64_t>()(i % 10 + 3)) << "at " << i;
  }
}

// Tests how strings are mapped to uint64_t (if they fit) and to
// consecutive ids of distinct values for the general case.
TEST_F(VectorHasherTest, stringIds) {
  auto hasher = VectorHasher::create(VARCHAR(), 1);
  const char zeros[9] = {};
  const char digits[10] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
  constexpr vector_size_t kNumZeros = sizeof(zeros);
  auto vector = makeFlatVector<StringView>(
      kNumZeros + sizeof(digits), [&](vector_size_t row) {
        return row < kNumZeros ? StringView(zeros, row)
                               : StringView(digits, row - kNumZeros);
      });
  SelectivityVector rows(vector->size());
  for (vector_size_t row = 0; row < vector->size(); ++row) {
    if (vector->valueAt(row).size() > 7) {
      rows.setValid(row, false);
    }
  }
  rows.updateBounds();
  raw_vector<uint64_t> hashes(vector->size());
  // The test data has strings of 0 - 9 zeros followed by strings of
  // 0-10 digits. The elements where size <= 7 are in 'rows'. These
  // values have an integer range mapping.  We run these elements
  // through the hasher.
  hasher->decode(*vector, rows);
  EXPECT_FALSE(hasher->computeValueIds(rows, hashes));
  uint64_t asRange;
  uint64_t asDistincts;
  // Get the range of ids as min-max range and as count of distincts.
  hasher->cardinality(0, asRange, asDistincts);
  // All fit in range representation since no longer than 7 bytes.
  EXPECT_NE(asRange, VectorHasher::kRangeTooLarge);
  // 15 values + 1 for null. The 0-length string is in common between zeros and
  // digits.
  EXPECT_EQ(asDistincts, 16);
  hasher->enableValueIds(1, 10);
  hasher->decode(*vector, rows);
  EXPECT_TRUE(hasher->computeValueIds(rows, hashes));
  // The 8 first have sequential ids.
  for (auto i = 0; i < 8; ++i) {
    EXPECT_EQ(hashes[i], i + 1);
  }
  hasher->enableValueRange(1, 200);
  hasher->decode(*vector, rows);
  EXPECT_TRUE(hasher->computeValueIds(rows, hashes));
  for (auto i = 0; i < 8; ++i) {
    // Since the range is padded with 100 values above and below, all
    // the values should be >= 101 (0 stands for null).
    EXPECT_GE(hashes[i], 101);
  }

  // Now we process values that do not fit.
  rows.clearAll();
  auto numInRange = 0;
  for (int i = 0; i < vector->size(); ++i) {
    if (vector->valueAt(i).size() > 7) {
      rows.setValid(i, true);
    } else {
      ++numInRange;
    }
  }
  rows.updateBounds();
  VectorHasher::ScratchMemory scratchMemory;
  hasher->lookupValueIds(*vector, rows, scratchMemory, hashes);
  // Since none of the values fit the range, all bits should be clear in rows.
  EXPECT_EQ(rows.countSelected(), 0);
  // We expect a multiplier of 1 * (15 distinct values + 1 for null + 50% for
  // reserve).
  EXPECT_EQ(23, hasher->enableValueIds(1, 50));
  rows.setValidRange(0, sizeof(zeros) + sizeof(digits), true);
  rows.updateBounds();
  // We get ids for values that have been seen, we expect found for all in
  // range.
  hasher->lookupValueIds(*vector, rows, scratchMemory, hashes);
  EXPECT_EQ(numInRange, rows.countSelected());
}

// Tests distinct overflow, starting with a small string.
TEST_F(VectorHasherTest, stringDistinctOverflow) {
  auto hasher = VectorHasher::create(VARCHAR(), 1);

  constexpr uint32_t numRows{10000};

  // 7 vectors, 10000 rows each.
  // The 1st row of every batch has a small string.
  std::vector<FlatVectorPtr<StringView>> batches;
  std::vector<std::vector<std::string>> strings;
  strings.resize(7);
  for (auto i = 0; i < 7; ++i) {
    auto& stringVec = strings[i];
    stringVec.resize(numRows);
    batches.emplace_back(
        makeFlatVector<StringView>(
            numRows, [&i, &stringVec, numRows](vector_size_t row) {
              const auto num = numRows * i + row;
              stringVec[row] = (row != 0)
                  ? fmt::format("abcdefghijabcdefghij{}", num)
                  : fmt::format("s{}", num);
              return StringView(stringVec[row]);
            }));
  }

  SelectivityVector rows(numRows, true);
  raw_vector<uint64_t> hashes{numRows};
  for (auto i = 0; i < 7; ++i) {
    if (i < 5) {
      ASSERT_TRUE(hasher->mayUseValueIds());
      ASSERT_EQ(i * numRows, hasher->numUniqueValues());
    } else {
      ASSERT_FALSE(hasher->mayUseValueIds());
      ASSERT_EQ(0, hasher->numUniqueValues());
    }
    if (hasher->mayUseValueIds()) {
      hasher->decode(*batches[i], rows);
      hasher->computeValueIds(rows, hashes);
    }
  }
}

TEST_F(VectorHasherTest, integerIds) {
  static constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  // A null, then kMin, kMin + 10, kMin + 20 and so on.
  auto ints = makeFlatVector<int64_t>(
      100,
      [](auto row) { return row == 0 ? 0 : kMin + (row - 1) * 10; },
      [](auto row) { return row == 0; });
  auto hasher = VectorHasher::create(BIGINT(), 1);
  raw_vector<uint64_t> hashes(ints->size());
  SelectivityVector rows(ints->size());
  hasher->decode(*ints, rows);
  EXPECT_FALSE(hasher->computeValueIds(rows, hashes));
  EXPECT_EQ(hasher->numUniqueValues(), 99);
  hasher->enableValueRange(1, 50);
  hasher->decode(*ints, rows);
  EXPECT_TRUE(hasher->computeValueIds(rows, hashes));
  // Null is always 0.
  EXPECT_EQ(hashes[0], 0);
  // min int64_t should be 1.
  EXPECT_EQ(hashes[1], 1);
  EXPECT_EQ(hashes[11], 101);
  uint64_t numRange;
  uint64_t numDistinct;
  hasher->cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numDistinct, 100);
  EXPECT_GT(numRange, 1001);
  ints->set(10, 10000);

  hasher->decode(*ints, rows);
  EXPECT_FALSE(hasher->computeValueIds(rows, hashes));
  hasher->cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numRange, VectorHasher::kRangeTooLarge);

  auto filter = hasher->getFilter(false);
  ASSERT_NE(filter, nullptr);
  EXPECT_EQ(filter->kind(), common::FilterKind::kBigintValuesUsingHashTable);
  ASSERT_FALSE(filter->testNull());
  ASSERT_TRUE(filter->testInt64(kMin + 100));
  ASSERT_FALSE(filter->testInt64(kMin + 101));
  ASSERT_FALSE(filter->testInt64(0));

  hasher->resetStats();
  EXPECT_TRUE(hasher->empty());
  EXPECT_EQ(hasher->numUniqueValues(), 0);

  hasher = VectorHasher::create(BIGINT(), 1);
  hasher->enableValueIds(1, VectorHasher::kNoLimit);
  // We add values that are over 100K distinct and with max - min > int64_t max.
  hasher->decode(*ints, rows);
  EXPECT_TRUE(hasher->computeValueIds(rows, hashes));
  // Null is still 0.
  EXPECT_EQ(hashes[0], 0);
  for (int count = 0; count < 1000; ++count) {
    vector_size_t index = 0;
    for (int64_t value = count * 100; value < count * 100 + 100; ++value) {
      ints->set(index++, value);
    }
    hasher->decode(*ints, rows);
    hasher->computeValueIds(rows, hashes);
  }

  hasher->cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numRange, VectorHasher::kRangeTooLarge);
  EXPECT_EQ(numDistinct, VectorHasher::kRangeTooLarge);
}

TEST_F(VectorHasherTest, dateIds) {
  static constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
  // A null, then kMin, kMin + 10, kMin + 20 and so on.
  auto dates = makeFlatVector<int32_t>(
      100,
      [](auto row) { return row == 0 ? 0 : kMin + (row - 1) * 10; },
      [](auto row) { return row == 0; },
      DATE());
  auto hasher = VectorHasher::create(DATE(), 1);
  raw_vector<uint64_t> hashes(dates->size());
  SelectivityVector rows(dates->size());
  hasher->decode(*dates, rows);
  EXPECT_FALSE(hasher->computeValueIds(rows, hashes));
  hasher->enableValueRange(1, 0);
  hasher->decode(*dates, rows);
  EXPECT_TRUE(hasher->computeValueIds(rows, hashes));
  // Hash of null is always 0.
  EXPECT_EQ(hashes[0], 0);
  EXPECT_EQ(hashes[1], 1);
  EXPECT_EQ(hashes[11], 101);

  uint64_t numRange;
  uint64_t numDistinct;
  hasher->cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numDistinct, 100);
  EXPECT_GT(numRange, 100);

  dates->set(10, 10000);
  hasher->decode(*dates, rows);
  EXPECT_FALSE(hasher->computeValueIds(rows, hashes));
  hasher->cardinality(10, numRange, numDistinct);
  // The range is padded up by 10%.
  EXPECT_LE(2360000000, numRange);

  hasher = VectorHasher::create(DATE(), 1);
  hasher->enableValueIds(1, VectorHasher::kNoLimit);
  // We add values that are over 100K distinct and with max - min > int32_t max.
  hasher->decode(*dates, rows);
  EXPECT_TRUE(hasher->computeValueIds(rows, hashes));
  // Hash of null is still 0.
  EXPECT_EQ(hashes[0], 0);
  for (auto count = 0; count < 1000; ++count) {
    vector_size_t index = 0;
    for (int64_t value = count * 100; value < count * 100 + 100; ++value) {
      dates->set(index++, value);
    }
    hasher->decode(*dates, rows);
    hasher->computeValueIds(rows, hashes);
  }

  hasher->cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numRange, 2147583649);
  EXPECT_EQ(numDistinct, VectorHasher::kRangeTooLarge);
}

TEST_F(VectorHasherTest, boolNoNulls) {
  auto bools = makeFlatVector<bool>({true, false, true});
  auto hashes = makeZeroHashes(bools->size());
  SelectivityVector rows(bools->size());
  auto hasher = VectorHasher::create(BOOLEAN(), 1);
  hasher->enableValueRange(2, 2000);
  hasher->decode(*bools, rows);
  EXPECT_TRUE(hasher->computeValueIds(rows, hashes));
  // We expect false is 1 and true is 2, times 2 because of the multiplier
  // passed to enableValueRange().
  EXPECT_EQ(4, hashes[0]);
  EXPECT_EQ(2, hashes[1]);
  EXPECT_EQ(4, hashes[2]);
  uint64_t numRange;
  uint64_t numDistinct;
  hasher->cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numRange, 3);
  EXPECT_EQ(numDistinct, 3);
}

TEST_F(VectorHasherTest, boolWithNulls) {
  auto bools = makeNullableFlatVector<bool>({std::nullopt, false, true});
  auto hashes = makeZeroHashes(bools->size());
  SelectivityVector rows(bools->size());
  auto hasher = VectorHasher::create(BOOLEAN(), 1);
  hasher->enableValueRange(2, 2000);
  hasher->decode(*bools, rows);
  EXPECT_TRUE(hasher->computeValueIds(rows, hashes));
  // We expect null is 0, false is 1 and true is 2, times 2 because of the
  // multiplier passed to enableValueRange().
  EXPECT_EQ(hashes[0], 0);
  EXPECT_EQ(hashes[1], 1 * 2);
  EXPECT_EQ(hashes[2], 2 * 2);
  uint64_t numRange;
  uint64_t numDistinct;
  hasher->cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numRange, 3);
  EXPECT_EQ(numDistinct, 3);
}

TEST_F(VectorHasherTest, merge) {
  constexpr vector_size_t kSize = 100;
  auto vector =
      makeFlatVector<int64_t>(kSize, [](vector_size_t row) { return row; });

  VectorHasher hasher(BIGINT(), 0);
  SelectivityVector rows(kSize);
  raw_vector<uint64_t> hashes(kSize);
  hasher.decode(*vector, rows);
  hasher.computeValueIds(rows, hashes);
  auto otherVector = makeFlatVector<int64_t>(kSize, [](vector_size_t row) {
    return row < kSize / 2 ? row : row + 1000;
  });
  VectorHasher otherHasher(BIGINT(), 0);
  otherHasher.decode(*otherVector, rows);
  otherHasher.computeValueIds(rows, hashes);
  // 'hasher' has 0..99 and 'otherHasher' has 0..49 and 1050..1099.
  VectorHasher emptyHasher(BIGINT(), 0);
  VectorHasher otherEmptyHasher(BIGINT(), 0);
  EXPECT_TRUE(emptyHasher.empty());
  emptyHasher.merge(otherHasher, 1'000'000);
  hasher.merge(emptyHasher, 1'000'000);
  hasher.merge(otherEmptyHasher, 1'000'000);
  uint64_t numRange;
  uint64_t numDistinct;
  hasher.cardinality(0, numRange, numDistinct);
  // [0..1100] plus 1 for null.
  EXPECT_EQ(numRange, 1 + 1000 + kSize);
  // Half the values are in common, plus 1 for null.
  EXPECT_EQ(numDistinct, 1 + kSize + (kSize / 2));

  auto filter = hasher.getFilter(false);
  ASSERT_NE(filter, nullptr);
  EXPECT_EQ(filter->kind(), common::FilterKind::kBigintValuesUsingBitmask);
  ASSERT_FALSE(filter->testNull());
  ASSERT_TRUE(filter->testInt64(56));
  ASSERT_TRUE(filter->testInt64(1066));
  ASSERT_FALSE(filter->testInt64(304));
  ASSERT_FALSE(filter->testInt64(123));

  std::unordered_set<uint64_t> ids;
  hasher.enableValueIds(1, 0);
  hasher.decode(*vector, rows);
  hasher.computeValueIds(rows, hashes);
  for (auto& h : hashes) {
    ids.insert(h);
  }
  hasher.decode(*otherVector, rows);
  hasher.computeValueIds(rows, hashes);
  for (auto& h : hashes) {
    ids.insert(h);
  }

  // Check all values have distinct id. -1 to account for null that
  // does not occur in the data.
  EXPECT_EQ(numDistinct - 1, ids.size());
}

TEST_F(VectorHasherTest, mergeMaxNumDistinct) {
  constexpr vector_size_t kSize = 100;
  SelectivityVector rows(kSize);
  raw_vector<uint64_t> hashes(kSize);

  auto vector1 =
      makeFlatVector<int64_t>(kSize, [](vector_size_t row) { return row; });
  auto vector2 = makeFlatVector<int64_t>(
      kSize, [](vector_size_t row) { return 1000 + row; });
  auto vector3 = makeFlatVector<int64_t>(
      kSize, [](vector_size_t row) { return 2000 + row; });

  VectorHasher hasher1(BIGINT(), 0);
  hasher1.decode(*vector1, rows);
  hasher1.computeValueIds(rows, hashes);

  VectorHasher hasher2(BIGINT(), 0);
  hasher2.decode(*vector2, rows);
  hasher2.computeValueIds(rows, hashes);

  VectorHasher hasher3(BIGINT(), 0);
  hasher3.decode(*vector3, rows);
  hasher3.computeValueIds(rows, hashes);

  hasher1.merge(hasher2, kSize * 2);
  uint64_t numRange;
  uint64_t numDistinct;
  hasher1.cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numDistinct, kSize * 2 + 1);

  hasher1.merge(hasher3, kSize * 2);
  hasher1.cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numDistinct, VectorHasher::kRangeTooLarge);

  hasher1.merge(hasher3, kSize * 10);
  hasher1.cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numDistinct, VectorHasher::kRangeTooLarge);
}

TEST_F(VectorHasherTest, mergeHugeint) {
  constexpr vector_size_t kSize = 10;
  const auto type = DECIMAL(38, 0);
  auto makeValue = [](uint64_t highBits) {
    return HugeInt::build(highBits, 42);
  };
  auto makeValues = [&](uint64_t firstHighBit) {
    std::vector<int128_t> values;
    values.reserve(kSize);
    for (auto i = 0; i < kSize; ++i) {
      values.push_back(makeValue(firstHighBit + i));
    }
    return values;
  };

  auto vector1 = makeFlatVector<int128_t>(makeValues(0), type);
  auto vector2 = makeFlatVector<int128_t>(makeValues(5), type);

  SelectivityVector rows(kSize);
  raw_vector<uint64_t> hashes(kSize);

  VectorHasher hasher1(type, 0);
  hasher1.decode(*vector1, rows);
  hasher1.computeValueIds(rows, hashes);

  VectorHasher hasher2(type, 0);
  hasher2.decode(*vector2, rows);
  hasher2.computeValueIds(rows, hashes);

  hasher1.merge(hasher2, kSize * 2);

  uint64_t numRange;
  uint64_t numDistinct;
  hasher1.cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numRange, VectorHasher::kRangeTooLarge);
  EXPECT_EQ(numDistinct, 16);
  EXPECT_EQ(hasher1.numUniqueValues(), 15);

  auto filter = hasher1.getFilter(false);
  ASSERT_NE(filter, nullptr);
  EXPECT_EQ(filter->kind(), common::FilterKind::kHugeintValuesUsingHashTable);
  EXPECT_TRUE(filter->testInt128(makeValue(0)));
  EXPECT_TRUE(filter->testInt128(makeValue(9)));
  EXPECT_TRUE(filter->testInt128(makeValue(14)));
  EXPECT_FALSE(filter->testInt128(makeValue(15)));

  VectorHasher overflowHasher1(type, 0);
  overflowHasher1.decode(*vector1, rows);
  overflowHasher1.computeValueIds(rows, hashes);

  auto vector3 = makeFlatVector<int128_t>(makeValues(100), type);
  VectorHasher overflowHasher2(type, 0);
  overflowHasher2.decode(*vector3, rows);
  overflowHasher2.computeValueIds(rows, hashes);

  overflowHasher1.merge(overflowHasher2, kSize + 5);
  overflowHasher1.cardinality(0, numRange, numDistinct);
  EXPECT_EQ(numRange, VectorHasher::kRangeTooLarge);
  EXPECT_EQ(numDistinct, VectorHasher::kRangeTooLarge);
  EXPECT_FALSE(overflowHasher1.empty());
  EXPECT_EQ(overflowHasher1.numUniqueValues(), 0);
  EXPECT_EQ(nullptr, overflowHasher1.getFilter(false));
}

TEST_F(VectorHasherTest, computeValueIdsBigint) {
  testComputeValueIds<int64_t>(false);
  testComputeValueIds<int64_t>(true);
}

TEST_F(VectorHasherTest, computeValueIdsHugeint) {
  const auto valueWithLowBits = HugeInt::build(1, 42);
  const auto anotherValueWithSameLowBits = HugeInt::build(2, 42);
  const auto negativeValueWithSameLowBits =
      HugeInt::build(std::numeric_limits<uint64_t>::max(), 42);
  const auto newValue = HugeInt::build(3, 42);

  auto vector = makeNullableFlatVector<int128_t>(
      {std::nullopt,
       valueWithLowBits,
       anotherValueWithSameLowBits,
       valueWithLowBits,
       negativeValueWithSameLowBits,
       anotherValueWithSameLowBits},
      DECIMAL(38, 0));

  auto hasher = VectorHasher::create(vector->type(), 0);
  SelectivityVector rows(vector->size());
  auto result = makeZeroHashes(vector->size());

  hasher->decode(*vector, rows);
  ASSERT_FALSE(hasher->computeValueIds(rows, result));

  uint64_t rangeSize;
  uint64_t distinctSize;
  hasher->cardinality(0, rangeSize, distinctSize);
  ASSERT_EQ(VectorHasher::kRangeTooLarge, rangeSize);
  ASSERT_EQ(4, distinctSize);

  ASSERT_EQ(4, hasher->enableValueIds(1, 0));

  hasher->decode(*vector, rows);
  ASSERT_TRUE(hasher->computeValueIds(rows, result));
  EXPECT_EQ(0, result[0]);
  EXPECT_EQ(result[1], result[3]);
  EXPECT_EQ(result[2], result[5]);
  EXPECT_NE(result[1], result[2]);
  EXPECT_NE(result[1], result[4]);
  EXPECT_NE(result[2], result[4]);

  auto outOfRangeVector = makeFlatVector<int128_t>(
      {valueWithLowBits,
       anotherValueWithSameLowBits,
       negativeValueWithSameLowBits,
       newValue},
      DECIMAL(38, 0));
  SelectivityVector outOfRangeRows(outOfRangeVector->size());
  result = makeZeroHashes(outOfRangeVector->size());
  hasher->decode(*outOfRangeVector, outOfRangeRows);
  ASSERT_FALSE(hasher->computeValueIds(outOfRangeRows, result));
}

TEST_F(VectorHasherTest, lookupValueIdsHugeint) {
  const auto first = HugeInt::build(1, 42);
  const auto second = HugeInt::build(2, 42);
  const auto third = HugeInt::build(3, 42);
  const auto missing = HugeInt::build(4, 42);
  const auto type = DECIMAL(38, 0);

  auto vector = makeFlatVector<int128_t>({first, second, third}, type);
  auto hasher = VectorHasher::create(type, 0);
  SelectivityVector rows(vector->size());
  raw_vector<uint64_t> result(vector->size());

  hasher->decode(*vector, rows);
  hasher->computeValueIds(rows, result);
  hasher->enableValueIds(1, 0);

  auto probe = makeFlatVector<int128_t>({first, missing, second, third}, type);
  SelectivityVector probeRows(probe->size());
  result = makeZeroHashes(probe->size());

  VectorHasher::ScratchMemory scratch;
  hasher->lookupValueIds(*probe, probeRows, scratch, result);

  EXPECT_TRUE(probeRows.isValid(0));
  EXPECT_FALSE(probeRows.isValid(1));
  EXPECT_TRUE(probeRows.isValid(2));
  EXPECT_TRUE(probeRows.isValid(3));
  EXPECT_EQ(probeRows.countSelected(), 3);
  EXPECT_EQ(result[0], 1);
  EXPECT_EQ(result[1], 0);
  EXPECT_EQ(result[2], 2);
  EXPECT_EQ(result[3], 3);
}

TEST_F(VectorHasherTest, hugeintFilter) {
  const auto first = HugeInt::build(1, 42);
  const auto second = HugeInt::build(2, 42);
  const auto third = HugeInt::build(3, 42);
  const auto missing = HugeInt::build(4, 42);

  auto vector =
      makeFlatVector<int128_t>({first, second, first, third}, DECIMAL(38, 0));

  auto hasher = VectorHasher::create(vector->type(), 0);
  SelectivityVector rows(vector->size());
  raw_vector<uint64_t> hashes(vector->size());

  hasher->decode(*vector, rows);
  hasher->computeValueIds(rows, hashes);
  EXPECT_EQ(hasher->numUniqueValues(), 3);

  auto filter = hasher->getFilter(false);
  ASSERT_NE(filter, nullptr);

  EXPECT_EQ(filter->kind(), common::FilterKind::kHugeintValuesUsingHashTable);
  ASSERT_FALSE(filter->testNull());
  EXPECT_TRUE(filter->testInt128(first));
  EXPECT_TRUE(filter->testInt128(second));
  EXPECT_TRUE(filter->testInt128(third));
  EXPECT_FALSE(filter->testInt128(missing));

  auto filterWithNull = hasher->getFilter(true);
  ASSERT_TRUE(filterWithNull->testNull());
  EXPECT_TRUE(filterWithNull->testInt128(first));
  EXPECT_FALSE(filterWithNull->testInt128(missing));

  hasher->resetStats();
  EXPECT_TRUE(hasher->empty());
  EXPECT_EQ(hasher->numUniqueValues(), 0);
}

TEST_F(VectorHasherTest, int128BoundaryCollisions) {
  vector_size_t size = 100;
  auto vector = makeFlatVector<int128_t>(size, [](vector_size_t row) {
    int64_t baseValue = row % 10;
    int128_t highBits = static_cast<int128_t>(row / 10) << 64;
    return highBits + baseValue;
  });

  auto hasher = VectorHasher::create(HUGEINT(), 0);
  SelectivityVector allRows(size);
  raw_vector<uint64_t> result(size);

  // Verify decoded vector path keeps the high bits when collecting distincts.
  hasher->decode(*vector, allRows);
  hasher->computeValueIds(allRows, result);

  uint64_t asRange;
  uint64_t asDistinct;
  hasher->cardinality(0, asRange, asDistinct);
  ASSERT_EQ(size + 1, asDistinct)
      << "Expected " << (size + 1)
      << " distinct values (100 values + 1 for null), but got " << asDistinct
      << ". This indicates hash collisions for int128_t values that differ "
         "only in high bits.";
}

TEST_F(VectorHasherTest, int128BoundaryCollisionsForRows) {
  constexpr int32_t kNumGroups = 100;
  constexpr int32_t kNullByte = sizeof(int64_t) + sizeof(int128_t);
  constexpr int32_t kRowSize = 32;
  constexpr uint8_t kNullMask = 1;

  // Keep row storage aligned to exercise both aligned and unaligned keys.
  struct alignas(16) Row {
    std::array<char, kRowSize> data;
  };
  for (const int32_t valueOffset : {0, 8}) {
    SCOPED_TRACE(valueOffset);
    std::vector<Row> rowData(kNumGroups);
    std::vector<char*> groups(kNumGroups);
    for (auto row = 0; row < kNumGroups; ++row) {
      rowData[row].data.fill(0);
      groups[row] = rowData[row].data.data();
      ASSERT_EQ(
          valueOffset,
          reinterpret_cast<uintptr_t>(groups[row] + valueOffset) %
              alignof(int128_t));

      const int64_t baseValue = row % 10;
      const int128_t highBits = static_cast<int128_t>(row / 10) << 64;
      HugeInt::serialize(highBits + baseValue, groups[row] + valueOffset);
    }

    auto rowHasher = VectorHasher::create(HUGEINT(), 0);
    raw_vector<uint64_t> rowResult(kNumGroups);
    rowHasher->analyze(
        groups.data(), kNumGroups, valueOffset, kNullByte, kNullMask);
    rowHasher->enableValueIds(1, 0);
    ASSERT_TRUE(rowHasher->computeValueIdsForRows(
        groups.data(),
        kNumGroups,
        valueOffset,
        kNullByte,
        kNullMask,
        rowResult));
    for (auto row = 0; row < kNumGroups; ++row) {
      EXPECT_EQ(row + 1, rowResult[row]);
    }
  }
}

TEST_F(VectorHasherTest, timestampRangePrecision) {
  auto millisecondsVector = makeFlatVector<Timestamp>(
      {Timestamp::fromMillis(1), Timestamp::fromMillis(2)});
  SelectivityVector rows(millisecondsVector->size());
  raw_vector<uint64_t> result(millisecondsVector->size());

  auto hasher = VectorHasher::create(TIMESTAMP(), 0);
  hasher->decode(*millisecondsVector, rows);
  ASSERT_FALSE(hasher->computeValueIds(rows, result));

  uint64_t asRange;
  uint64_t asDistinct;
  hasher->cardinality(0, asRange, asDistinct);
  ASSERT_EQ(3, asRange);
  ASSERT_EQ(3, asDistinct);

  ASSERT_EQ(3, hasher->enableValueRange(1, 0));

  hasher->decode(*millisecondsVector, rows);
  ASSERT_TRUE(hasher->computeValueIds(rows, result));

  // Timestamp in range value-id mode must not map sub-millisecond values by
  // truncating them with toMillis(). Exact distinct value ids remain usable.
  auto subMillisecondVector =
      makeFlatVector<Timestamp>({Timestamp::fromMicros(1'001)});
  SelectivityVector subMillisecondRows(subMillisecondVector->size());
  result = makeZeroHashes(subMillisecondVector->size());

  hasher->decode(*subMillisecondVector, subMillisecondRows);
  EXPECT_FALSE(hasher->computeValueIds(subMillisecondRows, result));
  EXPECT_TRUE(hasher->mayUseValueIds());

  hasher->cardinality(0, asRange, asDistinct);
  EXPECT_EQ(VectorHasher::kRangeTooLarge, asRange);
  EXPECT_EQ(4, asDistinct);

  ASSERT_EQ(4, hasher->enableValueIds(1, 0));

  auto exactValues = makeFlatVector<Timestamp>(
      {Timestamp::fromMillis(1),
       Timestamp::fromMicros(1'001),
       Timestamp::fromMillis(2)});
  SelectivityVector exactRows(exactValues->size());
  result = makeZeroHashes(exactValues->size());

  hasher->decode(*exactValues, exactRows);
  ASSERT_TRUE(hasher->computeValueIds(exactRows, result));
  // Values keep the ids assigned when they were first seen: 1ms and 2ms while
  // collecting stats, and 1001us when range mode failed.
  EXPECT_THAT(
      std::vector<uint64_t>(result.begin(), result.end()),
      testing::ElementsAre(1, 3, 2));
}

TEST_F(VectorHasherTest, timestampRangeLimits) {
  // Maps 'limit' to a value range and checks that 'outOfRange', whose
  // milliseconds do not fit in int64_t, gets a distinct value id instead of
  // throwing or being mapped into the range.
  auto testLimit = [&](Timestamp limit, Timestamp outOfRange) {
    auto limitVector = makeFlatVector<Timestamp>({limit});
    SelectivityVector rows(limitVector->size());
    raw_vector<uint64_t> result(limitVector->size());

    auto hasher = VectorHasher::create(TIMESTAMP(), 0);
    hasher->decode(*limitVector, rows);
    ASSERT_FALSE(hasher->computeValueIds(rows, result));

    uint64_t asRange;
    uint64_t asDistinct;
    hasher->cardinality(0, asRange, asDistinct);
    ASSERT_EQ(2, asRange);
    ASSERT_EQ(2, hasher->enableValueRange(1, 0));

    hasher->decode(*limitVector, rows);
    ASSERT_TRUE(hasher->computeValueIds(rows, result));
    EXPECT_EQ(1, result[0]);

    auto outOfRangeVector = makeFlatVector<Timestamp>({outOfRange});
    hasher->decode(*outOfRangeVector, rows);
    ASSERT_FALSE(hasher->computeValueIds(rows, result));

    hasher->cardinality(0, asRange, asDistinct);
    EXPECT_EQ(VectorHasher::kRangeTooLarge, asRange);
    EXPECT_EQ(3, asDistinct);
    ASSERT_EQ(3, hasher->enableValueIds(1, 0));

    auto values = makeFlatVector<Timestamp>({limit, outOfRange});
    SelectivityVector valueRows(values->size());
    result.resize(values->size());
    hasher->decode(*values, valueRows);
    ASSERT_TRUE(hasher->computeValueIds(valueRows, result));
    EXPECT_THAT(
        std::vector<uint64_t>(result.begin(), result.end()),
        testing::ElementsAre(1, 2));
  };

  // Each out-of-range timestamp is one millisecond beyond a limit. Its
  // milliseconds would wrap around to the opposite limit in int64_t.
  const auto minMillis = Timestamp::minMillis();
  const auto maxMillis = Timestamp::maxMillis();
  {
    SCOPED_TRACE("minMillis");
    testLimit(
        minMillis,
        Timestamp(
            maxMillis.getSeconds(),
            maxMillis.getNanos() + Timestamp::kNanosecondsInMillisecond));
  }
  {
    SCOPED_TRACE("maxMillis");
    testLimit(
        maxMillis,
        Timestamp(
            minMillis.getSeconds(),
            minMillis.getNanos() - Timestamp::kNanosecondsInMillisecond));
  }
}

TEST_F(VectorHasherTest, timestampAnalyzePrecision) {
  constexpr int32_t kValueOffset = 0;
  constexpr int32_t kNullByte = sizeof(Timestamp);
  constexpr int32_t kRowSize = sizeof(Timestamp) + 1;
  constexpr uint8_t kNullMask = 1;

  alignas(Timestamp) std::array<char, kRowSize> rowData;
  rowData.fill(0);
  std::vector<char*> groups{rowData.data()};

  auto timestamp = Timestamp::fromMicros(1'001);
  memcpy(groups[0] + kValueOffset, &timestamp, sizeof(Timestamp));

  // Row-wise analyze must not collect range stats by truncating
  // sub-millisecond timestamps with toMillis(). Exact distinct value ids remain
  // usable.
  auto rowHasher = VectorHasher::create(TIMESTAMP(), 0);
  rowHasher->analyze(groups.data(), 1, kValueOffset, kNullByte, kNullMask);

  uint64_t asRange;
  uint64_t asDistinct;
  rowHasher->cardinality(0, asRange, asDistinct);
  EXPECT_EQ(VectorHasher::kRangeTooLarge, asRange);
  EXPECT_EQ(2, asDistinct);
  EXPECT_TRUE(rowHasher->mayUseValueIds());

  ASSERT_EQ(2, rowHasher->enableValueIds(1, 0));
  raw_vector<uint64_t> rowResult(1);
  ASSERT_TRUE(rowHasher->computeValueIdsForRows(
      groups.data(), 1, kValueOffset, kNullByte, kNullMask, rowResult));
  EXPECT_NE(0, rowResult[0]);
}

TEST_F(VectorHasherTest, timestampRangeStatsNotEmpty) {
  auto vector = makeFlatVector<Timestamp>(
      {Timestamp::fromMillis(1), Timestamp::fromMillis(2)});
  SelectivityVector rows(vector->size());
  raw_vector<uint64_t> result(vector->size());

  auto hasher = VectorHasher::create(TIMESTAMP(), 0);
  hasher->decode(*vector, rows);
  ASSERT_FALSE(hasher->computeValueIds(rows, result));

  hasher->resetStats();
  ASSERT_FALSE(hasher->empty());

  VectorHasher mergedHasher(TIMESTAMP(), 0);
  mergedHasher.merge(*hasher, VectorHasher::kMaxDistinct);

  uint64_t asRange;
  uint64_t asDistinct;
  mergedHasher.cardinality(0, asRange, asDistinct);
  EXPECT_EQ(3, asRange);
  EXPECT_EQ(1, asDistinct);
  EXPECT_TRUE(mergedHasher.mayUseValueIds());
}

TEST_F(VectorHasherTest, timestampMergePrecision) {
  auto subMillisecondVector =
      makeFlatVector<Timestamp>({Timestamp::fromMicros(1'001)});
  SelectivityVector subMillisecondRows(subMillisecondVector->size());
  raw_vector<uint64_t> result(subMillisecondVector->size());

  VectorHasher subMillisecondHasher(TIMESTAMP(), 0);
  subMillisecondHasher.decode(*subMillisecondVector, subMillisecondRows);
  ASSERT_FALSE(
      subMillisecondHasher.computeValueIds(subMillisecondRows, result));
  ASSERT_TRUE(subMillisecondHasher.mayUseValueIds());

  // Range precision loss is not an empty state. Exact distinct stats must be
  // propagated through merge().
  auto millisecondsVector =
      makeFlatVector<Timestamp>({Timestamp::fromMillis(1)});
  SelectivityVector millisecondRows(millisecondsVector->size());
  result.resize(millisecondsVector->size());

  VectorHasher millisecondHasher(TIMESTAMP(), 0);
  millisecondHasher.decode(*millisecondsVector, millisecondRows);
  ASSERT_FALSE(millisecondHasher.computeValueIds(millisecondRows, result));
  ASSERT_TRUE(millisecondHasher.mayUseValueIds());

  millisecondHasher.merge(subMillisecondHasher, VectorHasher::kMaxDistinct);

  uint64_t asRange;
  uint64_t asDistinct;
  millisecondHasher.cardinality(0, asRange, asDistinct);
  EXPECT_EQ(VectorHasher::kRangeTooLarge, asRange);
  EXPECT_EQ(3, asDistinct);
  EXPECT_TRUE(millisecondHasher.mayUseValueIds());
}

TEST_F(VectorHasherTest, timestampMergeLookup) {
  // Collects stats for one timestamp, which gets id 1.
  auto makeHasher = [&](Timestamp value) {
    auto vector = makeFlatVector<Timestamp>({value});
    SelectivityVector rows(vector->size());
    auto result = makeZeroHashes(vector->size());
    auto hasher = VectorHasher::create(TIMESTAMP(), 0);
    hasher->decode(*vector, rows);
    EXPECT_FALSE(hasher->computeValueIds(rows, result));
    return hasher;
  };

  // Both values have id 1 in their own hasher and differ by one nanosecond.
  // The merged hasher must keep both values apart and give them different ids.
  auto hasher = makeHasher(Timestamp(0, 1));
  auto otherHasher = makeHasher(Timestamp(0, 2));
  hasher->merge(*otherHasher, VectorHasher::kMaxDistinct);
  ASSERT_EQ(3, hasher->enableValueIds(1, 0));

  auto probe = makeFlatVector<Timestamp>(
      {Timestamp(0, 1), Timestamp(0, 2), Timestamp(0, 3)});
  SelectivityVector probeRows(probe->size());
  auto result = makeZeroHashes(probe->size());
  VectorHasher::ScratchMemory scratch;
  hasher->lookupValueIds(*probe, probeRows, scratch, result);

  EXPECT_TRUE(probeRows.isValid(0));
  EXPECT_TRUE(probeRows.isValid(1));
  EXPECT_FALSE(probeRows.isValid(2));
  EXPECT_THAT(
      std::vector<uint64_t>(result.begin(), result.begin() + 2),
      testing::ElementsAre(1, 2));
}

TEST_F(VectorHasherTest, timestampLookupPrecision) {
  auto build = makeFlatVector<Timestamp>(
      {Timestamp::fromMillis(1),
       Timestamp::fromMicros(1'001),
       Timestamp::fromMicros(1'999)});
  SelectivityVector rows(build->size());
  raw_vector<uint64_t> result(build->size());

  auto hasher = VectorHasher::create(TIMESTAMP(), 0);
  hasher->decode(*build, rows);
  ASSERT_FALSE(hasher->computeValueIds(rows, result));

  uint64_t asRange;
  uint64_t asDistinct;
  hasher->cardinality(0, asRange, asDistinct);
  ASSERT_EQ(VectorHasher::kRangeTooLarge, asRange);
  ASSERT_EQ(4, asDistinct);
  ASSERT_EQ(4, hasher->enableValueIds(1, 0));

  hasher->decode(*build, rows);
  ASSERT_TRUE(hasher->computeValueIds(rows, result));
  EXPECT_THAT(
      std::vector<uint64_t>(result.begin(), result.end()),
      testing::ElementsAre(1, 2, 3));

  auto probe = makeFlatVector<Timestamp>(
      {Timestamp::fromMicros(1'001),
       Timestamp::fromMicros(1'999),
       Timestamp::fromMillis(1),
       Timestamp::fromMicros(1'002)});
  SelectivityVector probeRows(probe->size());
  result = makeZeroHashes(probe->size());

  VectorHasher::ScratchMemory scratch;
  hasher->lookupValueIds(*probe, probeRows, scratch, result);

  EXPECT_TRUE(probeRows.isValid(0));
  EXPECT_TRUE(probeRows.isValid(1));
  EXPECT_TRUE(probeRows.isValid(2));
  EXPECT_FALSE(probeRows.isValid(3));
  EXPECT_EQ(probeRows.countSelected(), 3);
  // Matching probe rows get the build-side ids of the same timestamps.
  EXPECT_THAT(
      std::vector<uint64_t>(result.begin(), result.begin() + 3),
      testing::ElementsAre(2, 3, 1));
}

TEST_F(VectorHasherTest, timestampRangeLookup) {
  auto build = makeFlatVector<Timestamp>({Timestamp::fromMillis(1)});
  SelectivityVector rows(build->size());
  auto result = makeZeroHashes(build->size());

  auto hasher = VectorHasher::create(TIMESTAMP(), 0);
  hasher->decode(*build, rows);
  ASSERT_FALSE(hasher->computeValueIds(rows, result));
  ASSERT_EQ(2, hasher->enableValueRange(1, 0));

  // Only the build key matches. The other probes must miss without throwing:
  // 1ms + 1ns has sub-millisecond precision, and the milliseconds of the last
  // probe overflow int64_t.
  const auto maxMillis = Timestamp::maxMillis();
  auto probe = makeFlatVector<Timestamp>(
      {Timestamp::fromMillis(1),
       Timestamp(0, Timestamp::kNanosecondsInMillisecond + 1),
       Timestamp(
           maxMillis.getSeconds(),
           maxMillis.getNanos() + Timestamp::kNanosecondsInMillisecond)});
  SelectivityVector probeRows(probe->size());
  result = makeZeroHashes(probe->size());

  VectorHasher::ScratchMemory scratch;
  hasher->lookupValueIds(*probe, probeRows, scratch, result);

  EXPECT_TRUE(probeRows.isValid(0));
  EXPECT_EQ(1, probeRows.countSelected());
  EXPECT_EQ(1, result[0]);
}

TEST_F(VectorHasherTest, timestampMaxDistinct) {
  constexpr vector_size_t kNumValues = VectorHasher::kMaxDistinct + 1;

  // Passes rows [begin, end) of 'vector' to 'hasher' as one batch to collect
  // stats.
  auto collectStats = [&](VectorHasher& hasher,
                          const VectorPtr& vector,
                          vector_size_t begin,
                          vector_size_t end) {
    SelectivityVector rows(vector->size(), false);
    rows.setValidRange(begin, end, true);
    rows.updateBounds();
    auto result = makeZeroHashes(vector->size());
    hasher.decode(*vector, rows);
    EXPECT_FALSE(hasher.computeValueIds(rows, result));
  };

  // Sub-millisecond timestamps cannot be mapped by range, only by distinct
  // values. The hasher must fall back to hashing when it sees kMaxDistinct + 1
  // of them, however they are split into batches.
  auto values = makeFlatVector<Timestamp>(
      kNumValues, [](vector_size_t row) { return Timestamp(0, row + 1); });
  {
    SCOPED_TRACE("One batch");
    VectorHasher hasher(TIMESTAMP(), 0);
    collectStats(hasher, values, 0, kNumValues);
    EXPECT_FALSE(hasher.mayUseValueIds());
    EXPECT_EQ(0, hasher.numUniqueValues());
  }
  {
    SCOPED_TRACE("Last value in its own batch");
    VectorHasher hasher(TIMESTAMP(), 0);
    collectStats(hasher, values, 0, kNumValues - 1);
    collectStats(hasher, values, kNumValues - 1, kNumValues);
    EXPECT_FALSE(hasher.mayUseValueIds());
    EXPECT_EQ(0, hasher.numUniqueValues());
  }

  // Millisecond timestamps can still be mapped by range after their distinct
  // values overflow. The hasher must not collect distinct values after that.
  {
    SCOPED_TRACE("After overflow");
    auto millisecondValues = makeFlatVector<Timestamp>(
        kNumValues + 1,
        [](vector_size_t row) { return Timestamp::fromMillis(row); });
    VectorHasher hasher(TIMESTAMP(), 0);
    collectStats(hasher, millisecondValues, 0, kNumValues);
    collectStats(hasher, millisecondValues, kNumValues, kNumValues + 1);
    EXPECT_TRUE(hasher.mayUseValueIds());
    EXPECT_EQ(0, hasher.numUniqueValues());
  }

  // A hash join build merges hashers up to a separate limit, which can be above
  // kMaxDistinct. The merged values must keep their ids.
  {
    SCOPED_TRACE("Merged above kMaxDistinct");
    VectorHasher hasher(TIMESTAMP(), 0);
    collectStats(hasher, values, 0, kNumValues / 2);
    VectorHasher otherHasher(TIMESTAMP(), 0);
    collectStats(otherHasher, values, kNumValues / 2, kNumValues);
    hasher.merge(otherHasher, 1'000'000);
    ASSERT_EQ(kNumValues + 1, hasher.enableValueIds(1, 0));

    SelectivityVector rows(kNumValues);
    auto result = makeZeroHashes(kNumValues);
    hasher.decode(*values, rows);
    ASSERT_TRUE(hasher.computeValueIds(rows, result));
    EXPECT_EQ(
        kNumValues,
        std::unordered_set<uint64_t>(result.begin(), result.end()).size());
  }

  // The join build limit can also be below kMaxDistinct. The merged hasher must
  // then fall back to hashing when the union of the values is over the limit,
  // whichever hasher saw them.
  {
    constexpr size_t kMaxNumDistinct = 2;
    auto makeHasher = [&](const std::vector<Timestamp>& timestamps) {
      auto hasher = VectorHasher::create(TIMESTAMP(), 0);
      if (!timestamps.empty()) {
        auto vector = makeFlatVector<Timestamp>(timestamps);
        collectStats(*hasher, vector, 0, vector->size());
      }
      return hasher;
    };
    auto testMerge = [&](const std::vector<Timestamp>& timestamps,
                         const std::vector<Timestamp>& otherTimestamps) {
      auto hasher = makeHasher(timestamps);
      hasher->merge(*makeHasher(otherTimestamps), kMaxNumDistinct);
      EXPECT_FALSE(hasher->mayUseValueIds());
      EXPECT_EQ(0, hasher->numUniqueValues());
    };

    const Timestamp oneNanosecond(0, 1);
    const Timestamp twoNanoseconds(0, 2);
    const Timestamp threeNanoseconds(0, 3);
    {
      SCOPED_TRACE("Split");
      testMerge({oneNanosecond}, {twoNanoseconds, threeNanoseconds});
    }
    {
      SCOPED_TRACE("Into empty hasher");
      testMerge({}, {oneNanosecond, twoNanoseconds, threeNanoseconds});
    }
    {
      SCOPED_TRACE("From empty hasher");
      testMerge({oneNanosecond, twoNanoseconds, threeNanoseconds}, {});
    }
    {
      SCOPED_TRACE("Duplicates only");
      testMerge(
          {oneNanosecond, twoNanoseconds, threeNanoseconds}, {oneNanosecond});
    }
  }
}

TEST_F(VectorHasherTest, computeValueIdsInteger) {
  testComputeValueIds<int32_t>(false);
  testComputeValueIds<int32_t>(true);
}

TEST_F(VectorHasherTest, computeValueIdsSmallint) {
  testComputeValueIds<int16_t>(false);
  testComputeValueIds<int16_t>(true);
}

TEST_F(VectorHasherTest, computeValueIdsTinyint) {
  testComputeValueIds<int8_t>(false);
  testComputeValueIds<int8_t>(true);
}

TEST_F(VectorHasherTest, computeValueIdsBoolDictionary) {
  vector_size_t size = 1'000;
  auto vector = wrapInDictionary(
      makeIndices(size, [](auto row) { return row % 11; }),
      size,
      makeFlatVector<bool>(11, [](auto row) { return row % 2 == 0; }));

  SelectivityVector allRows(size);
  auto hasher = VectorHasher::create(BOOLEAN(), 0);
  uint64_t rangeSize;
  uint64_t distinctSize;
  hasher->cardinality(0, rangeSize, distinctSize);
  EXPECT_EQ(3, rangeSize);
  EXPECT_EQ(3, distinctSize);
  auto result = makeZeroHashes(size);
  hasher->decode(*vector, allRows);
  auto ok = hasher->computeValueIds(allRows, result);
  ASSERT_TRUE(ok);
  // A boolean counts as a range of 3 and the extra margin has no effect.
  EXPECT_EQ(6, hasher->enableValueRange(2, 11));
}

TEST_F(VectorHasherTest, computeValueIdsStrings) {
  auto b0 = makeFlatVector<StringView>({"2021-02-02", "2021-02-01"});
  auto b1 = makeFlatVector<StringView>({"red", "green"});
  auto b2 = makeFlatVector<StringView>(
      {"apple", "orange", "grapefruit", "banana", "star fruit", "potato"});
  auto b3 =
      makeFlatVector<StringView>({"pine", "birch", "elm", "maple", "chestnut"});
  std::vector<VectorPtr> baseVectors = {b0, b1, b2, b3};

  vector_size_t size = 1'111;

  std::vector<VectorPtr> dictionaryVectors;
  dictionaryVectors.reserve(baseVectors.size());

  for (auto& baseVector : baseVectors) {
    const auto baseSize = baseVector->size();
    dictionaryVectors.emplace_back(wrapInDictionary(
        makeIndices(size, [&](auto row) { return row % baseSize; }),
        size,
        baseVector));
  }

  std::vector<std::unique_ptr<VectorHasher>> hashers;
  hashers.reserve(4);
  for (int i = 0; i < 4; i++) {
    hashers.emplace_back(
        std::make_unique<VectorHasher>(dictionaryVectors[i]->type(), i));
  }

  SelectivityVector allRows(size);
  uint64_t multiplier = 1;
  for (int i = 0; i < 4; i++) {
    auto hasher = hashers[i].get();
    raw_vector<uint64_t> result(size);
    hasher->decode(*dictionaryVectors[i], allRows);
    auto ok = hasher->computeValueIds(allRows, result);
    ASSERT_FALSE(ok);

    uint64_t asRange;
    uint64_t asDistinct;
    hasher->cardinality(0, asRange, asDistinct);
    ASSERT_EQ(baseVectors[i]->size() + 1, asDistinct);

    multiplier = hasher->enableValueIds(multiplier, 0);
  }

  raw_vector<uint64_t> result(size);
  for (int i = 0; i < 4; i++) {
    auto hasher = hashers[i].get();
    hasher->decode(*dictionaryVectors[i], allRows);
    bool ok = hasher->computeValueIds(allRows, result);
    ASSERT_TRUE(ok);
  }

  auto stringAt = [&](vector_size_t i, vector_size_t row) {
    return dictionaryVectors[i]->as<SimpleVector<StringView>>()->valueAt(row);
  };

  auto stringsAt = [&](vector_size_t i) -> std::vector<StringView> {
    return {stringAt(0, i), stringAt(1, i), stringAt(2, i), stringAt(3, i)};
  };

  std::unordered_map<uint64_t, std::vector<StringView>> uniqueValues;
  for (auto i = 0; i < size; i++) {
    auto id = result[i];
    if (uniqueValues.find(id) == uniqueValues.end()) {
      uniqueValues.insert({id, stringsAt(i)});
    } else {
      ASSERT_EQ(uniqueValues.find(id)->second, stringsAt(i)) << "at " << i;
    };
  }

  ASSERT_LE(uniqueValues.size(), multiplier);

  {
    result[42] = 0xAAAAAAAAAAAAAAAA;
    VectorHasher hasher(dictionaryVectors[0]->type(), 0);
    SelectivityVector oneRow(size, false);
    oneRow.setValid(42, true);
    oneRow.updateBounds();
    hasher.decode(*dictionaryVectors[0], oneRow);
    ASSERT_FALSE(hasher.computeValueIds(oneRow, result));
    uint64_t asRange;
    uint64_t asDistinct;
    hasher.cardinality(0, asRange, asDistinct);
    ASSERT_EQ(asDistinct, 2);
    hasher.enableValueIds(1, 0);
    hasher.decode(*dictionaryVectors[0], oneRow);
    ASSERT_TRUE(hasher.computeValueIds(oneRow, result));
    ASSERT_EQ(result[42], 1);
  }
}

// Special values to test in a type.
enum class Value { kNull, kMin, kMax, kZero };

// Returns 'id' as a value of T.
template <typename T>
std::optional<T> specialValue(Value id) {
  switch (id) {
    case Value::kNull:
      return std::nullopt;
    case Value::kMin:
      return std::numeric_limits<T>::min();
    case Value::kMax:
      return std::numeric_limits<T>::max();
    case Value::kZero:
      return 0;
  }
  VELOX_UNREACHABLE();
}

TEST_F(VectorHasherTest, endOfRange) {
  // We sample with large but not end-reaching ranges of different
  // ints.  We check that ranges are rounded up to ends of the data
  // types.  We check that nulls, min and max values in each column
  // combine to make distinct normalized keys. For example the
  // normalized key of max of key 1, null of key 2 must be different
  // from null of key 1, min of key 2. This tests that the ends of
  // ranges are padded properly and that the multipliers of each key
  // cover all the values in range for the key for 8, 16 and 32 bit
  // types. 64 bit types limit the range of max - min to less than 63
  // bits, so we can't have a range that touches both upper and lower
  // bounds of the data type.

  constexpr int64_t kTinyRange = std::numeric_limits<uint8_t>::max();
  constexpr int64_t kSmallRange = std::numeric_limits<uint16_t>::max();
  constexpr int64_t kIntRange = std::numeric_limits<uint32_t>::max();

  // Make samples of 8, 16 and 32 bit values such that when rounding, the
  // extended range will cover both ends of the type.
  auto tinySample = makeFlatVector(std::vector<int8_t>{-100, 110});
  auto smallSample = makeFlatVector(std::vector<int16_t>{-30000, 31000});
  auto intSample =
      makeFlatVector(std::vector<int32_t>{-2001000000, 2000000000});
  auto tinyHasher = VectorHasher::create(TINYINT(), 0);
  auto smallHasher = VectorHasher::create(SMALLINT(), 1);
  auto intHasher = VectorHasher::create(INTEGER(), 2);
  raw_vector<uint64_t> result;
  // Analyze the sample data.
  SelectivityVector rows(2);
  tinyHasher->decode(*tinySample, rows);
  tinyHasher->computeValueIds(rows, result);

  smallHasher->decode(*smallSample, rows);
  smallHasher->computeValueIds(rows, result);

  intHasher->decode(*intSample, rows);
  intHasher->computeValueIds(rows, result);

  // Check that the analysis concluded that the padded ranges extend the width
  // of the data type.
  uint64_t distinct;
  uint64_t range;
  tinyHasher->cardinality(50, range, distinct);
  // Distinct count is 4 because 2 values + 50% is 3 and 1 for the null value.
  EXPECT_EQ(4, distinct);
  EXPECT_EQ(range, kTinyRange + 2);
  smallHasher->cardinality(50, range, distinct);
  EXPECT_EQ(4, distinct);
  EXPECT_EQ(range, kSmallRange + 2);
  intHasher->cardinality(50, range, distinct);
  EXPECT_EQ(4, distinct);
  EXPECT_EQ(range, kIntRange + 2);

  // Set the VectorHashers to encode inputs as offsets within the range of
  // each.
  auto multiplier1 = tinyHasher->enableValueRange(1, 50);
  auto multiplier2 = smallHasher->enableValueRange(multiplier1, 50);
  auto multiplier3 = intHasher->enableValueRange(multiplier2, 50);
  // The total number of combinations is the product of the
  // ranges. Each range includes the end points and an extra value for
  // null, hence (max - min) + 2. E.g. the range of 1 .. 2 inclusive
  // plus null has three distinct values.
  EXPECT_EQ(
      (kTinyRange + 2) * (kSmallRange + 2) * (kIntRange + 2), multiplier3);

  // Make test data: every combination of the min, 0, max and null of each of
  // the 8, 16 and 32 bit types.
  const std::vector<Value> values = {
      Value::kNull, Value::kMin, Value::kZero, Value::kMax};
  std::vector<std::optional<int8_t>> tinyValues;
  std::vector<std::optional<int16_t>> smallValues;
  std::vector<std::optional<int32_t>> intValues;
  for (auto tinyId : values) {
    for (auto smallId : values) {
      for (auto intId : values) {
        tinyValues.push_back(specialValue<int8_t>(tinyId));
        smallValues.push_back(specialValue<int16_t>(smallId));
        intValues.push_back(specialValue<int32_t>(intId));
      }
    }
  }
  auto tinyData = makeNullableFlatVector(tinyValues);
  auto smallData = makeNullableFlatVector(smallValues);
  auto intData = makeNullableFlatVector(intValues);

  // Make normalized keys from the 8, 16 and 32 bit key parts.
  result.resize(tinyData->size());
  rows.resize(tinyData->size());

  tinyHasher->decode(*tinyData, rows);
  tinyHasher->computeValueIds(rows, result);

  smallHasher->decode(*smallData, rows);
  smallHasher->computeValueIds(rows, result);

  intHasher->decode(*intData, rows);
  intHasher->computeValueIds(rows, result);

  // Check that all the results are distinct.
  std::unordered_set<uint64_t> uniques;
  for (auto id : result) {
    uniques.insert(id);
  }
  EXPECT_EQ(tinyData->size(), uniques.size());
}

TEST_F(VectorHasherTest, hashCollision) {
  constexpr int kValue = 42;
  UniqueValue x(kValue);
  UniqueValue y(kValue | (1ull << 32));
  UniqueValueHasher h;
  EXPECT_NE(h(x), h(y));
}

TEST_F(VectorHasherTest, simdRange) {
  // Tests the SIMD path for integer value ranges. We make hashers based on a
  // sample, then introduce out of range values and check that unmappable rows
  // are detected and correct normalized keys are produced for the rows with
  // in-range values.
  constexpr int32_t kNumRows = 1001;
  auto smallValues =
      makeFlatVector<int16_t>(kNumRows, [](auto i) { return i; });
  auto intValues = makeFlatVector<int32_t>(kNumRows, [](auto i) { return i; });
  auto int64Values =
      makeFlatVector<int64_t>(kNumRows, [](auto i) { return i; });

  auto smallHasher = VectorHasher::create(SMALLINT(), 0);
  auto intHasher = VectorHasher::create(INTEGER(), 1);
  auto int64Hasher = VectorHasher::create(BIGINT(), 2);

  raw_vector<uint64_t> result(kNumRows);

  // Analyze the sample data.
  SelectivityVector rows(kNumRows);
  smallHasher->decode(*smallValues, rows);
  smallHasher->computeValueIds(rows, result);

  intHasher->decode(*intValues, rows);
  intHasher->computeValueIds(rows, result);

  int64Hasher->decode(*int64Values, rows);
  int64Hasher->computeValueIds(rows, result);

  // Set the VectorHashers to encode inputs as offsets within the range of
  // each.
  auto multiplier1 = smallHasher->enableValueRange(1, 0);
  auto multiplier2 = intHasher->enableValueRange(multiplier1, 0);
  auto multiplier3 = int64Hasher->enableValueRange(multiplier2, 0);
  // All have kNumRows distinct values.
  EXPECT_EQ((kNumRows + 1) * (kNumRows + 1) * (kNumRows + 1), multiplier3);

  for (auto i = 0; i < kNumRows; ++i) {
    // We add some unmappable values at fixed positions.
    if (i % 7 == 0) {
      smallValues->set(i, -10000);
    }
    if (i % 11 == 0) {
      intValues->set(i, -10000);
    }
    if (i % 13 == 0) {
      int64Values->set(i, 10000);
    }
  }
  // Make normalized keys.
  result.resize(kNumRows);
  rows.resize(kNumRows);

  VectorHasher::ScratchMemory scratch;
  smallHasher->lookupValueIds(*smallValues, rows, scratch, result);
  intHasher->lookupValueIds(*intValues, rows, scratch, result);
  int64Hasher->lookupValueIds(*int64Values, rows, scratch, result);

  for (auto i = 0; i < kNumRows; ++i) {
    if (i % 7 == 0 || i % 11 == 0 || i % 13 == 0) {
      EXPECT_FALSE(rows.isValid(i));
    } else {
      EXPECT_TRUE(rows.isValid(i));
      EXPECT_EQ(
          smallValues->valueAt(i) + 1 +
              ((intValues->valueAt(i) + 1) * multiplier1) +
              ((int64Values->valueAt(i) + 1) * multiplier2),
          result[i]);
    }
  }
}

TEST_F(VectorHasherTest, simdRangeAtEndOfMapping) {
  // Keys that wrap external memory may end right before an unmapped page. The
  // range lookup over them gives the same rows and ids as over the same keys
  // followed by a full batch of other keys, which only full batches look up.
  auto test = [&]<typename T>(const TypePtr& type) {
    for (const vector_size_t numRows : {1, 5, 8, 13, 17}) {
      for (const uint64_t multiplier : {1, 3}) {
        SCOPED_TRACE(
            fmt::format(
                "{} numRows {} multiplier {}",
                type->toString(),
                numRows,
                multiplier));
        // Keys in and out of the range [1, 8].
        std::vector<T> keys(numRows);
        for (auto i = 0; i < numRows; ++i) {
          keys[i] = i % 11;
        }
        common::testutil::PageBeforeGuard page;
        auto keysAtEnd = std::make_shared<FlatVector<T>>(
            pool(),
            type,
            nullptr,
            numRows,
            copyToEndOfPage(page, keys),
            std::vector<BufferPtr>{});
        auto longerKeys = keys;
        longerKeys.resize(numRows + xsimd::batch<T>::size, 1);
        auto regularKeys = makeFlatVector<T>(longerKeys);

        auto hasher = exec::VectorHasher::create(type, 0);
        auto sample = makeFlatVector<T>({1, 2, 3, 4, 5, 6, 7, 8});
        SelectivityVector sampleRows(sample->size());
        raw_vector<uint64_t> sampleIds(sample->size());
        hasher->decode(*sample, sampleRows);
        hasher->computeValueIds(sampleRows, sampleIds);
        hasher->enableValueRange(multiplier, 0);

        auto lookup = [&](const BaseVector& keyVector, SelectivityVector rows) {
          // Room for the last batch's ids past 'numRows'.
          raw_vector<uint64_t> ids(numRows + xsimd::batch<T>::size);
          std::fill(ids.begin(), ids.end(), 5);
          exec::VectorHasher::ScratchMemory scratch;
          hasher->lookupValueIds(keyVector, rows, scratch, ids);
          // 'ids' is unspecified at the rows that the lookup removes.
          std::vector<uint64_t> selectedIds;
          rows.applyToSelected(
              [&](auto row) { selectedIds.push_back(ids[row]); });
          return std::make_pair(rows, selectedIds);
        };
        // All rows, and every other row.
        for (const auto& rows :
             {SelectivityVector(numRows), makeOddRows(numRows)}) {
          EXPECT_EQ(lookup(*keysAtEnd, rows), lookup(*regularKeys, rows));
        }
      }
    }
  };

  test.template operator()<int64_t>(BIGINT());
  test.template operator()<int32_t>(INTEGER());
}

TEST_F(VectorHasherTest, lookupValueIdsDictionaryWithLargerBase) {
  auto base = makeNullableFlatVector<int32_t>({10, 11, 12, 13, 14, 15});

  auto hasher = VectorHasher::create(INTEGER(), 0);
  auto result = makeZeroHashes(8);
  SelectivityVector allRows(base->size());
  hasher->decode(*base, allRows);
  hasher->computeValueIds(allRows, result);

  auto probeBase =
      makeNullableFlatVector<int32_t>({15, 100, 11, 14, std::nullopt, 10});
  auto probe =
      wrapInDictionary(makeIndices({0, 1, 2, 3, 4, 5, 0, 2}), probeBase);

  SelectivityVector rows(8);
  rows.clearAll();
  rows.setValid(0, true);
  rows.setValid(1, true);
  rows.setValid(2, true);
  rows.setValid(4, true);
  rows.setValid(6, true);
  rows.updateBounds();
  result = makeZeroHashes(result.size());

  VectorHasher::ScratchMemory scratch;
  hasher->lookupValueIds(*probe, rows, scratch, result);

  EXPECT_TRUE(rows.isValid(0));
  EXPECT_FALSE(rows.isValid(1));
  EXPECT_TRUE(rows.isValid(2));
  EXPECT_TRUE(rows.isValid(4));
  EXPECT_TRUE(rows.isValid(6));
  EXPECT_EQ(rows.countSelected(), 4);

  EXPECT_EQ(result[0], 6);
  EXPECT_EQ(result[1], 0);
  EXPECT_EQ(result[2], 2);
  EXPECT_EQ(result[4], 0);
  EXPECT_EQ(result[6], 6);
}

TEST_F(VectorHasherTest, typeMismatch) {
  auto hasher = VectorHasher::create(BIGINT(), 0);

  auto data = makeFlatVector<std::string>({"a", "b", "c"});
  SelectivityVector rows(data->size());
  VELOX_ASSERT_THROW(
      hasher->decode(*data, rows), "Type mismatch: BIGINT vs. VARCHAR");
}

TEST_F(VectorHasherTest, customComparison) {
  // Tests that types that provide custom comparison are hashed using the custom
  // hash implementation they provide.

  testCustomComparison(
      makeFlatVector<int64_t>(
          {0, 1, 256, 257, 512, 513}, BIGINT_TYPE_WITH_CUSTOM_COMPARISON()),
      // Different values that are equal mod 256 should hash to the same value.
      makeFlatVector<int64_t>(
          {0, 1, 0, 1, 0, 1}, BIGINT_TYPE_WITH_CUSTOM_COMPARISON()));
}

TEST_F(VectorHasherTest, customComparisonArray) {
  // Tests that types that provide custom comparison are hashed using the custom
  // hash implementation they provide.

  testCustomComparison(
      makeNullableArrayVector<int64_t>(
          {{0, 1, 2},
           {256, 257, 258},
           {512, 513, 514},
           {3, 4, 5},
           {259, 260, 261},
           {515, 516, 517},
           {std::nullopt}},
          ARRAY(BIGINT_TYPE_WITH_CUSTOM_COMPARISON())),
      // Different values that are equal mod 256 should hash to the same value.
      makeNullableArrayVector<int64_t>(
          {{0, 1, 2},
           {0, 1, 2},
           {0, 1, 2},
           {3, 4, 5},
           {3, 4, 5},
           {3, 4, 5},
           {std::nullopt}},
          ARRAY(BIGINT_TYPE_WITH_CUSTOM_COMPARISON())));
}

TEST_F(VectorHasherTest, customComparisonMap) {
  // Tests that types that provide custom comparison are hashed using the custom
  // hash implementation they provide.

  testCustomComparison(
      makeNullableMapVector<int64_t, int64_t>(
          {std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {0, 10}, {1, 11}, {2, 12}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {256, 266}, {257, 267}, {258, 268}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {512, 522}, {513, 523}, {514, 524}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {3, 103}, {4, 104}, {5, 105}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {259, 359}, {260, 360}, {261, 361}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {515, 615}, {516, 616}, {517, 617}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {0, std::nullopt}}},
          MAP(BIGINT_TYPE_WITH_CUSTOM_COMPARISON(),
              BIGINT_TYPE_WITH_CUSTOM_COMPARISON())),
      // Different values that are equal mod 256 should hash to the same value.
      makeNullableMapVector<int64_t, int64_t>(
          {std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {0, 10}, {1, 11}, {2, 12}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {0, 10}, {1, 11}, {2, 12}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {0, 10}, {1, 11}, {2, 12}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {3, 103}, {4, 104}, {5, 105}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {3, 103}, {4, 104}, {5, 105}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {3, 103}, {4, 104}, {5, 105}},
           std::vector<std::pair<int64_t, std::optional<int64_t>>>{
               {0, std::nullopt}}},
          MAP(BIGINT_TYPE_WITH_CUSTOM_COMPARISON(),
              BIGINT_TYPE_WITH_CUSTOM_COMPARISON())));
}

TEST_F(VectorHasherTest, customComparisonRow) {
  // Tests that types that provide custom comparison are hashed using the custom
  // hash implementation they provide.

  testCustomComparison(
      makeNamedRowVector(
          "a",
          makeNullableFlatVector<int64_t>(
              {std::nullopt, 0, 1, 256, 257, 512, 513},
              BIGINT_TYPE_WITH_CUSTOM_COMPARISON())),
      // Different values that are equal mod 256 should hash to the same value.
      makeNamedRowVector(
          "a",
          makeNullableFlatVector<int64_t>(
              {std::nullopt, 0, 1, 0, 1, 0, 1},
              BIGINT_TYPE_WITH_CUSTOM_COMPARISON())));
}

TEST_F(VectorHasherTest, customComparisonValueIds) {
  // Test that VectorHasher created with custom comparison type
  // has value IDs disabled (distinctOverflow_ and rangeOverflow_ set).
  auto vectorHasher =
      VectorHasher::create(BIGINT_TYPE_WITH_CUSTOM_COMPARISON(), 1);

  // Test that types with custom comparison do not support value IDs.
  EXPECT_FALSE(vectorHasher->typeSupportsValueIds());

  // Verify that mayUseValueIds() returns false for custom comparison types.
  EXPECT_FALSE(vectorHasher->mayUseValueIds());
}

TEST_F(VectorHasherTest, stringFilter) {
  // Test that getFilter() returns a BytesValues filter for string types.
  auto vector = makeFlatVector<StringView>(
      {"apple", "banana", "cherry", "apple", "banana", "date"});

  auto hasher = VectorHasher::create(VARCHAR(), 0);
  SelectivityVector rows(vector->size());
  raw_vector<uint64_t> hashes(vector->size());

  // Analyze the sample data.
  hasher->decode(*vector, rows);
  hasher->computeValueIds(rows, hashes);

  // Test nullAllowed = false.
  auto filter = hasher->getFilter(false);
  ASSERT_NE(filter, nullptr);

  EXPECT_EQ(filter->kind(), common::FilterKind::kBytesValues);
  ASSERT_FALSE(filter->testNull());

  ASSERT_TRUE(filter->testBytes("apple", 5));
  ASSERT_TRUE(filter->testBytes("banana", 6));
  ASSERT_TRUE(filter->testBytes("cherry", 6));
  ASSERT_TRUE(filter->testBytes("date", 4));
  ASSERT_FALSE(filter->testBytes("elderberry", 10));
  ASSERT_FALSE(filter->testBytes("fig", 3));
  ASSERT_FALSE(filter->testBytes("grape", 5));

  // Test nullAllowed = true.
  auto filterWithNull = hasher->getFilter(true);
  ASSERT_NE(filterWithNull, nullptr);

  EXPECT_EQ(filterWithNull->kind(), common::FilterKind::kBytesValues);
  ASSERT_TRUE(filterWithNull->testNull());
  ASSERT_TRUE(filterWithNull->testBytes("apple", 5));
  ASSERT_FALSE(filterWithNull->testBytes("unknown", 7));
}

TEST_F(VectorHasherTest, stringFilterWithLongStrings) {
  // Test string filter with strings longer than 8 bytes (stored as pointers).
  // Keep strings in a vector to ensure they persist throughout the test.
  std::vector<std::string> strings = {
      "short",
      "this is a very very very very very long string",
      "this is a very long string",
      "short",
      "medium length",
  };

  auto vector = makeFlatVector<StringView>(
      strings.size(),
      [&strings](vector_size_t row) { return StringView(strings[row]); });

  auto hasher = VectorHasher::create(VARCHAR(), 0);
  SelectivityVector rows(vector->size());
  raw_vector<uint64_t> hashes(vector->size());

  // Analyze the data.
  hasher->decode(*vector, rows);
  hasher->computeValueIds(rows, hashes);

  // Get the filter.
  auto filter = hasher->getFilter(false);
  ASSERT_NE(filter, nullptr);

  EXPECT_EQ(filter->kind(), common::FilterKind::kBytesValues);

  // Test that both short and long strings are handled correctly.
  ASSERT_TRUE(filter->testBytes(strings[0].data(), strings[0].size()));
  ASSERT_TRUE(filter->testBytes(strings[1].data(), strings[1].size()));
  ASSERT_TRUE(filter->testBytes(strings[2].data(), strings[2].size()));
  ASSERT_TRUE(filter->testBytes(strings[4].data(), strings[4].size()));

  // Test rejection of non-existent strings.
  ASSERT_FALSE(filter->testBytes("not in the set", 14));
  ASSERT_FALSE(filter->testBytes("different", 9));

  hasher->resetStats();
  EXPECT_TRUE(hasher->empty());
  EXPECT_EQ(hasher->numUniqueValues(), 0);
}

TEST_F(VectorHasherTest, stringFilterDistinctOverflow) {
  // Test that getFilter() returns nullptr when distinctOverflow_ is true.
  auto hasher = VectorHasher::create(VARCHAR(), 0);

  constexpr uint32_t numRows = 10000;
  constexpr int numBatches = 15;

  SelectivityVector rows(numRows);
  raw_vector<uint64_t> hashes(numRows);

  // Process enough batches with distinct strings to trigger overflow.
  // kMaxDistinct is 100,000, so 15 batches * 10,000 = 150,000 distinct strings.
  for (int batch = 0; batch < numBatches; ++batch) {
    std::vector<std::string> strings;
    strings.resize(numRows);

    // Create distinct strings for each batch.
    for (auto i = 0; i < numRows; ++i) {
      strings[i] = fmt::format("batch_{}_string_{}", batch, i);
    }

    auto vector = makeFlatVector<StringView>(
        numRows,
        [&strings](vector_size_t row) { return StringView(strings[row]); });

    hasher->decode(*vector, rows);
    hasher->computeValueIds(rows, hashes);
  }

  // After overflow, getFilter should return nullptr.
  auto filter = hasher->getFilter(false);
  ASSERT_EQ(filter, nullptr);
}

DEBUG_ONLY_TEST_F(VectorHasherTest, customComparisonNoValueIds) {
  // Test that custom comparison types cannot use value IDs for optimization.
  auto data = makeRowVector({makeNullableFlatVector<int64_t>(
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, BIGINT_TYPE_WITH_CUSTOM_COMPARISON())});

  auto hasher = VectorHasher::create(BIGINT_TYPE_WITH_CUSTOM_COMPARISON(), 0);

  SelectivityVector allRows(data->size());
  auto result = makeZeroHashes(data->size());

  hasher->decode(*data->childAt(0), allRows);

  VELOX_ASSERT_THROW(
      hasher->computeValueIds(allRows, result), "Value IDs cannot be used");
  VectorHasher::ScratchMemory scratchMemory;
  VELOX_ASSERT_THROW(
      hasher->lookupValueIds(*data->childAt(0), allRows, scratchMemory, result),
      "Value IDs cannot be used");
  EXPECT_EQ(nullptr, hasher->getFilter(true));
  VELOX_ASSERT_THROW(
      hasher->enableValueRange(1, 50), "Value IDs cannot be used");
  VELOX_ASSERT_THROW(hasher->enableValueIds(1, 50), "Value IDs cannot be used");
}

DEBUG_ONLY_TEST_F(VectorHasherTest, computeValueIdsForRowsCustomComparison) {
  // Test that computeValueIdsForRows throws an exception for types with custom
  // comparison.
  auto hasher = VectorHasher::create(BIGINT_TYPE_WITH_CUSTOM_COMPARISON(), 0);

  constexpr int32_t kNumGroups = 5;
  constexpr int32_t kRowSize = 16;
  constexpr int32_t kValueOffset = 0;
  constexpr int32_t kNullByte = 8;
  constexpr uint8_t kNullMask = 1;

  // Allocate memory for row-wise data.
  std::vector<std::vector<char>> rowData(kNumGroups);
  std::vector<char*> groups(kNumGroups);

  for (int i = 0; i < kNumGroups; ++i) {
    rowData[i].resize(kRowSize, 0);
    groups[i] = rowData[i].data();

    // Set values for all rows (no nulls for simplicity).
    *reinterpret_cast<int64_t*>(groups[i] + kValueOffset) = i * 256;
  }

  auto result = makeZeroHashes(kNumGroups);

  // computeValueIdsForRows should throw an exception for types with custom
  // comparison.
  VELOX_ASSERT_THROW(
      hasher->computeValueIdsForRows(
          groups.data(),
          kNumGroups,
          kValueOffset,
          kNullByte,
          kNullMask,
          result),
      "Value IDs cannot be used");
}

} // namespace
} // namespace facebook::velox::exec
