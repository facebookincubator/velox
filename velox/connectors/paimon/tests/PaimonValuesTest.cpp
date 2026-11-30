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
#include "velox/connectors/paimon/aggregate/PaimonValues.h"

#include <fmt/format.h>
#include <folly/String.h>
#include <gtest/gtest.h>

#include <bit>
#include <limits>
#include <optional>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/type/DecimalUtil.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::connector::paimon::aggregate {
namespace {

using Ints = std::vector<std::optional<int32_t>>;

constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr auto kInfinity = std::numeric_limits<double>::infinity();

class PaimonValuesTest : public testing::Test, public test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Returns the integers of 'values', nullopt for a null.
  static Ints ints(const std::vector<ValueRef>& values) {
    Ints result;
    result.reserve(values.size());
    for (const auto& value : values) {
      result.push_back(
          value.isNull() ? std::nullopt
                         : std::optional(valueAt<int32_t>(value)));
    }
    return result;
  }

  // Returns the keys and the values of the map at row 'row' of 'maps'.
  static std::pair<Ints, Ints> entries(
      const BaseVector& maps,
      vector_size_t row) {
    std::vector<ValueRef> keys;
    std::vector<ValueRef> values;
    for (const auto& entry : mapEntries({&maps, row})) {
      keys.push_back(entry.key);
      values.push_back(entry.value);
    }
    return {ints(keys), ints(values)};
  }
};

TEST_F(PaimonValuesTest, valueRef) {
  const auto vector = makeNullableFlatVector<int32_t>({1, std::nullopt});
  // A null vector stands for a null value.
  EXPECT_TRUE(ValueRef{}.isNull());
  EXPECT_FALSE((ValueRef{vector.get(), 0}.isNull()));
  EXPECT_TRUE((ValueRef{vector.get(), 1}.isNull()));
  EXPECT_EQ(valueAt<int32_t>({vector.get(), 0}), 1);
  const auto dictionary = wrapInDictionary(makeIndices({1, 0}), vector);
  EXPECT_TRUE((ValueRef{dictionary.get(), 0}.isNull()));
  EXPECT_EQ(valueAt<int32_t>({dictionary.get(), 1}), 1);
  const auto constant = BaseVector::wrapInConstant(3, 0, vector);
  EXPECT_EQ(valueAt<int32_t>({constant.get(), 2}), 1);
}

// The functions that read arrays, maps and rows peel the dictionary and
// constant wrappers of the value they read.
TEST_F(PaimonValuesTest, arrayElements) {
  const auto arrays =
      makeArrayVectorFromJson<int32_t>({"[1, 2]", "[]", "[3, null, 4]"});
  EXPECT_EQ(ints(arrayElements({arrays.get(), 0})), (Ints{1, 2}));
  EXPECT_TRUE(arrayElements({arrays.get(), 1}).empty());
  EXPECT_EQ(ints(arrayElements({arrays.get(), 2})), (Ints{3, std::nullopt, 4}));
  const auto dictionary = wrapInDictionary(makeIndices({2, 0}), arrays);
  EXPECT_EQ(
      ints(arrayElements({dictionary.get(), 0})), (Ints{3, std::nullopt, 4}));
  EXPECT_EQ(ints(arrayElements({dictionary.get(), 1})), (Ints{1, 2}));
  const auto constant = BaseVector::wrapInConstant(5, 2, arrays);
  EXPECT_EQ(
      ints(arrayElements({constant.get(), 4})), (Ints{3, std::nullopt, 4}));
  const auto nested = wrapInDictionary(makeIndices({1}), dictionary);
  EXPECT_EQ(ints(arrayElements({nested.get(), 0})), (Ints{1, 2}));
  // Elements that are a dictionary.
  const auto encodedElements = makeArrayVector(
      {0, 2},
      wrapInDictionary(
          makeIndices({3, 2, 1, 0}),
          makeNullableFlatVector<int32_t>({5, std::nullopt, 7, 8})));
  EXPECT_EQ(ints(arrayElements({encodedElements.get(), 0})), (Ints{8, 7}));
  EXPECT_EQ(
      ints(arrayElements({encodedElements.get(), 1})), (Ints{std::nullopt, 5}));
}

TEST_F(PaimonValuesTest, mapEntries) {
  const auto maps = makeMapVector(
      {0, 2, 2},
      makeFlatVector<int32_t>({2, 1, 3}),
      makeNullableFlatVector<int32_t>({20, std::nullopt, 30}));
  // The entries keep their order.
  EXPECT_EQ(
      entries(*maps, 0), std::make_pair(Ints{2, 1}, Ints{20, std::nullopt}));
  EXPECT_EQ(entries(*maps, 1), std::make_pair(Ints{}, Ints{}));
  EXPECT_EQ(entries(*maps, 2), std::make_pair(Ints{3}, Ints{30}));
  const auto dictionary = wrapInDictionary(makeIndices({2, 0}), maps);
  EXPECT_EQ(entries(*dictionary, 0), std::make_pair(Ints{3}, Ints{30}));
  EXPECT_EQ(
      entries(*dictionary, 1),
      std::make_pair(Ints{2, 1}, Ints{20, std::nullopt}));
  const auto constant = BaseVector::wrapInConstant(2, 0, maps);
  EXPECT_EQ(
      entries(*constant, 1),
      std::make_pair(Ints{2, 1}, Ints{20, std::nullopt}));
}

TEST_F(PaimonValuesTest, rowFields) {
  const auto rows = makeRowVector(
      {makeNullableFlatVector<int32_t>({1, std::nullopt, 3}),
       makeFlatVector<int32_t>({10, 20, 30})});
  EXPECT_EQ(ints(rowFields({rows.get(), 1})), (Ints{std::nullopt, 20}));
  EXPECT_EQ(valueAt<int32_t>(rowField({rows.get(), 2}, 1)), 30);
  const auto dictionary = wrapInDictionary(makeIndices({2, 0}), rows);
  EXPECT_EQ(ints(rowFields({dictionary.get(), 0})), (Ints{3, 30}));
  EXPECT_EQ(valueAt<int32_t>(rowField({dictionary.get(), 1}, 0)), 1);
  const auto constant = BaseVector::wrapInConstant(4, 1, rows);
  EXPECT_TRUE(rowField({constant.get(), 3}, 0).isNull());
  EXPECT_EQ(valueAt<int32_t>(rowField({constant.get(), 3}, 1)), 20);
}

TEST_F(PaimonValuesTest, writeValues) {
  const auto source = makeNullableFlatVector<int64_t>({10, std::nullopt, 30});
  {
    auto target = BaseVector::create(BIGINT(), 3, pool());
    copyValue({source.get(), 2}, 0, *target);
    copyValue({source.get(), 1}, 1, *target);
    copyValue({}, 2, *target);
    test::assertEqualVectors(
        makeNullableFlatVector<int64_t>({30, std::nullopt, std::nullopt}),
        target);
  }
  {
    // The elements of a row go after those of the rows written before.
    auto output = BaseVector::create(ARRAY(BIGINT()), 2, pool());
    writeArray({{source.get(), 2}, {source.get(), 1}}, 1, *output);
    writeArray({{source.get(), 0}}, 0, *output);
    test::assertEqualVectors(
        makeArrayVectorFromJson<int64_t>({"[10]", "[30, null]"}), output);
    const auto* array = output->asChecked<ArrayVector>();
    EXPECT_EQ(array->offsetAt(1), 0);
    EXPECT_EQ(array->offsetAt(0), 2);
  }
  {
    auto output = BaseVector::create(MAP(BIGINT(), BIGINT()), 2, pool());
    writeMap(
        {{{source.get(), 2}, {source.get(), 1}},
         {{source.get(), 0}, {source.get(), 2}}},
        0,
        *output);
    writeMap({}, 1, *output);
    const auto* map = output->asChecked<MapVector>();
    test::assertEqualVectors(makeFlatVector<int64_t>({30, 10}), map->mapKeys());
    test::assertEqualVectors(
        makeNullableFlatVector<int64_t>({std::nullopt, 30}), map->mapValues());
    EXPECT_EQ(map->sizeAt(0), 2);
    EXPECT_FALSE(map->isNullAt(1));
    EXPECT_EQ(map->sizeAt(1), 0);
  }
}

// Expected values are Paimon Java 1.4.1's BinaryString.hashCode, which is
// MurmurHashUtils.hashBytes with seed 42, on JDK 8.
TEST_F(PaimonValuesTest, hashBytes) {
  struct TestParam {
    std::string bytes;
    int32_t expected;

    std::string debugString() const {
      return fmt::format("bytes {}", folly::hexlify(bytes));
    }
  };
  const std::vector<TestParam> testSettings{
      {"", 142'593'372},
      {"a", 1'485'273'170},
      {"ab", -97'053'317},
      {"abc", 1'322'437'556},
      {"abcd", -396'302'900},
      {"abcde", 814'637'928},
      {"a longer string", -1'936'811'547},
      {"\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80", -1'441'841'057},
      // Bytes from 0x80 hash sign-extended.
      {"\x80", 775'851'899},
      {"\xff\xfe", -552'689'488},
      {"\x01\x02\x03\x90\xa0", 27'507'454},
      {"\xff\xff\xff\xff\x80\x81\x82", 197'751'727},
      {"\x01\x02\x03\x04\x05\x06\x07\x08\x09", 224'742'260},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    EXPECT_EQ(hashBytes(testData.bytes), testData.expected);
  }
}

// Expected values are Java's hashCode of the values Paimon Java 1.4.1 reads:
// boxed primitives, BinaryString, Decimal and Timestamp, on JDK 8.
TEST_F(PaimonValuesTest, javaHashCode) {
  const auto hashOf = [](const VectorPtr& vector) {
    return javaHashCode(*vector->type(), {vector.get(), 0});
  };
  EXPECT_EQ(hashOf(makeFlatVector<bool>({true})), 1231);
  EXPECT_EQ(hashOf(makeFlatVector<bool>({false})), 1237);
  EXPECT_EQ(hashOf(makeFlatVector<int8_t>({-5})), -5);
  EXPECT_EQ(hashOf(makeFlatVector<int16_t>({-300})), -300);
  EXPECT_EQ(hashOf(makeFlatVector<int32_t>({-7})), -7);
  {
    struct TestParam {
      int64_t value;
      int32_t expected;

      std::string debugString() const {
        return fmt::format("value {}", value);
      }
    };
    const std::vector<TestParam> testSettings{
        {0, 0},
        {-1, 0},
        {int64_t{1} << 32, 1},
        {(int64_t{1} << 32) + 5, 4},
        {std::numeric_limits<int64_t>::min(),
         std::numeric_limits<int32_t>::min()},
        {std::numeric_limits<int64_t>::max(),
         std::numeric_limits<int32_t>::min()},
        {-123'456'789'012'345, -2'045'923'536},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      EXPECT_EQ(
          hashOf(makeFlatVector<int64_t>({testData.value})), testData.expected);
    }
  }
  {
    // Every NaN hashes as the canonical NaN.
    struct TestParam {
      uint32_t bits;
      int32_t expected;

      std::string debugString() const {
        return fmt::format("bits {:#x}", bits);
      }
    };
    const std::vector<TestParam> testSettings{
        {0x3fc00000, 1'069'547'520},
        {0xbfc00000, -1'077'936'128},
        {0x0, 0},
        {0x80000000, std::numeric_limits<int32_t>::min()},
        {0x7fc00000, 2'143'289'344},
        {0x7fc00001, 2'143'289'344},
        {0xffc00000, 2'143'289'344},
        {0x7f800000, 2'139'095'040},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      EXPECT_EQ(
          hashOf(makeFlatVector<float>({std::bit_cast<float>(testData.bits)})),
          testData.expected);
    }
  }
  {
    struct TestParam {
      uint64_t bits;
      int32_t expected;

      std::string debugString() const {
        return fmt::format("bits {:#x}", bits);
      }
    };
    const std::vector<TestParam> testSettings{
        {0x4004000000000000, 1'074'003'968},
        {0xc004000000000000, -1'073'479'680},
        {0x0, 0},
        {0x8000000000000000, std::numeric_limits<int32_t>::min()},
        {0x7ff8000000000000, 2'146'959'360},
        {0x7ff8000000000001, 2'146'959'360},
        {0xfff8000000000000, 2'146'959'360},
        {0xfff0000000000000, -1'048'576},
        {0x7e37e43c8800759c, -164'130'400},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      EXPECT_EQ(
          hashOf(
              makeFlatVector<double>({std::bit_cast<double>(testData.bits)})),
          testData.expected);
    }
  }
  {
    struct TestParam {
      std::string value;
      int32_t expected;

      std::string debugString() const {
        return fmt::format("value {}", folly::hexlify(value));
      }
    };
    const std::vector<TestParam> testSettings{
        {"", 142'593'372},
        {"s", -863'407'803},
        {"a longer string", -1'936'811'547},
        {"\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80", -1'441'841'057},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      EXPECT_EQ(
          hashOf(makeFlatVector<std::string>({testData.value})),
          testData.expected);
    }
  }
  {
    // Paimon Java's Timestamp has the epoch milliseconds and the nanoseconds
    // within the millisecond: Timestamp(-1, 999'999'999) is -1 millisecond and
    // 999'999 nanoseconds.
    struct TestParam {
      Timestamp value;
      int32_t expected;

      std::string debugString() const {
        return fmt::format("value {}", value.toString());
      }
    };
    const std::vector<TestParam> testSettings{
        {Timestamp(0, 0), 0},
        {Timestamp(0, 1'000'000), 31},
        {Timestamp(1'700'000'000, 123'456'789), 751'750'245},
        {Timestamp(-1, 999'999'999), 999'999},
        {Timestamp(-62'135'596'800, 0), 863'043'588},
        {Timestamp(253'402'300'799, 999'999'999), 1'909'962'167},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      EXPECT_EQ(
          hashOf(makeFlatVector<Timestamp>({testData.value})),
          testData.expected);
    }
  }
  {
    // Paimon Java's Decimal hashes as BigDecimal.
    struct TestParam {
      TypePtr type;
      int128_t unscaled;
      int32_t expected;

      std::string debugString() const {
        return fmt::format("type {}, unscaled {}", type->toString(), unscaled);
      }
    };
    const std::vector<TestParam> testSettings{
        {DECIMAL(10, 2), 150, 4'652},
        {DECIMAL(10, 2), -150, -4'648},
        {DECIMAL(10, 2), 0, 2},
        {DECIMAL(18, 0), 999'999'999'999'999'999, 1'571'411'412},
        {DECIMAL(20, 2),
         -static_cast<int128_t>(12'345'678'901'234'567'890ULL),
         1'584'216'584},
        {DECIMAL(38, 0), 0, 0},
        {DECIMAL(38, 5), DecimalUtil::kLongDecimalMax, -427'198'381},
        {DECIMAL(38, 38), DecimalUtil::kLongDecimalMin, 427'198'424},
        {DECIMAL(20, 3), static_cast<int128_t>(1) << 32, 964},
        {DECIMAL(20, 3), -(static_cast<int128_t>(1) << 32), -958},
        {DECIMAL(38, 1), static_cast<int128_t>(1) << 96, 923'522},
        {DECIMAL(20, 0), static_cast<int128_t>(1) << 64, 29'791},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      const VectorPtr vector = testData.type->isShortDecimal()
          ? VectorPtr(
                makeFlatVector<int64_t>(
                    {static_cast<int64_t>(testData.unscaled)}, testData.type))
          : VectorPtr(
                makeFlatVector<int128_t>({testData.unscaled}, testData.type));
      EXPECT_EQ(hashOf(vector), testData.expected);
    }
  }
}

// Java's equals of boxed floating-point values compares bits after making
// every NaN one value, so that NaN equals itself and -0.0 is not 0.0.
TEST_F(PaimonValuesTest, javaEquals) {
  const auto equal =
      [](const VectorPtr& vector, vector_size_t left, vector_size_t right) {
        return javaEquals(
            *vector->type(), {vector.get(), left}, {vector.get(), right});
      };
  const auto doubles = makeFlatVector<double>(
      {kNaN,
       std::bit_cast<double>(0x7ff8000000000001ULL),
       0.0,
       -0.0,
       1.5,
       1.5});
  EXPECT_TRUE(equal(doubles, 0, 1));
  EXPECT_FALSE(equal(doubles, 2, 3));
  EXPECT_TRUE(equal(doubles, 4, 5));
  EXPECT_FALSE(equal(doubles, 0, 4));
  const auto floats = makeFlatVector<float>(
      {std::numeric_limits<float>::quiet_NaN(),
       std::bit_cast<float>(0x7fc00001U),
       0.0f,
       -0.0f});
  EXPECT_TRUE(equal(floats, 0, 1));
  EXPECT_FALSE(equal(floats, 2, 3));
  // Other values are equal by value, in vectors of any encoding.
  const auto strings = makeFlatVector<std::string>({"a", "b", "a"});
  EXPECT_TRUE(equal(strings, 0, 2));
  EXPECT_FALSE(equal(strings, 0, 1));
  const auto dictionary = wrapInDictionary(makeIndices({1, 2}), strings);
  EXPECT_TRUE(
      javaEquals(*VARCHAR(), {strings.get(), 0}, {dictionary.get(), 1}));
  EXPECT_FALSE(
      javaEquals(*VARCHAR(), {strings.get(), 0}, {dictionary.get(), 0}));
  EXPECT_TRUE(equal(makeFlatVector<bool>({true, true}), 0, 1));
  EXPECT_FALSE(equal(makeFlatVector<int8_t>({1, -1}), 0, 1));
  EXPECT_TRUE(equal(makeFlatVector<int64_t>({5, 5}), 0, 1));
  EXPECT_TRUE(equal(makeFlatVector<int64_t>({150, 150}, DECIMAL(10, 2)), 0, 1));
  EXPECT_FALSE(
      equal(makeFlatVector<int128_t>({150, -150}, DECIMAL(20, 2)), 0, 1));
  EXPECT_FALSE(equal(
      makeFlatVector<Timestamp>({Timestamp(5, 1), Timestamp(5, 2)}), 0, 1));
}

// Paimon Java's generated RecordEqualiser compares primitives with ==, so that
// NaN is not equal to itself and -0.0 equals 0.0.
TEST_F(PaimonValuesTest, generatedEquals) {
  const auto equal =
      [](const VectorPtr& vector, vector_size_t left, vector_size_t right) {
        return generatedEquals(
            *vector->type(), {vector.get(), left}, {vector.get(), right});
      };
  const auto doubles = makeFlatVector<double>({kNaN, kNaN, 0.0, -0.0});
  EXPECT_FALSE(equal(doubles, 0, 1));
  EXPECT_TRUE(equal(doubles, 2, 3));
  const auto floats = makeFlatVector<float>(
      {std::numeric_limits<float>::quiet_NaN(), 0.0f, -0.0f});
  EXPECT_FALSE(equal(floats, 0, 0));
  EXPECT_TRUE(equal(floats, 1, 2));
  // Binaries by content.
  const auto binaries =
      makeFlatVector<std::string>({"ab", "ab", "abc"}, VARBINARY());
  EXPECT_TRUE(equal(binaries, 0, 1));
  EXPECT_FALSE(equal(binaries, 0, 2));
  // Arrays element by element, where a null element equals no element.
  const auto arrays = makeArrayVectorFromJson<int32_t>(
      {"[1, 2]", "[1, 2]", "[1, 2, 3]", "[1, null]", "[1, null]", "[]", "[]"});
  EXPECT_TRUE(equal(arrays, 0, 1));
  EXPECT_FALSE(equal(arrays, 0, 2));
  EXPECT_FALSE(equal(arrays, 3, 4));
  EXPECT_TRUE(equal(arrays, 5, 6));
  {
    // Maps as Java maps, with entries in any order, where a null value
    // equals no value.
    const auto maps = makeMapVector(
        {0, 2, 4, 6, 7, 8, 9, 9},
        makeFlatVector<int32_t>({1, 2, 2, 1, 1, 2, 1, 1, 1}),
        makeNullableFlatVector<int32_t>(
            {10, 20, 20, 10, 10, 21, 10, std::nullopt, std::nullopt}));
    EXPECT_TRUE(equal(maps, 0, 1));
    EXPECT_FALSE(equal(maps, 0, 2));
    EXPECT_FALSE(equal(maps, 0, 3));
    EXPECT_FALSE(equal(maps, 4, 5));
    EXPECT_TRUE(equal(maps, 6, 7));
  }
  {
    // Maps of keys that Java compares by identity are equal only when empty.
    const auto maps = makeMapVector(
        {0, 1, 2, 2},
        makeFlatVector<std::string>({"a", "a"}, VARBINARY()),
        makeFlatVector<int32_t>({1, 1}));
    EXPECT_FALSE(equal(maps, 0, 1));
    EXPECT_TRUE(equal(maps, 2, 3));
  }
  {
    // Java fails to hash keys that are rows or maps.
    const auto maps = makeMapVector(
        {0, 1},
        makeRowVector({makeFlatVector<int32_t>({1, 1})}),
        makeFlatVector<int32_t>({1, 1}));
    VELOX_ASSERT_USER_THROW(
        equal(maps, 0, 1),
        "Paimon aggregate functions cannot compare maps with keys of type "
        "ROW<c0:INTEGER>, as Paimon Java cannot");
  }
  {
    // Rows field by field, where two null fields are equal.
    const auto rows = makeRowVector(
        {makeNullableFlatVector<int32_t>({1, 1, 1, std::nullopt, std::nullopt}),
         makeFlatVector<std::string>({"a", "a", "b", "a", "a"})});
    const auto& rowType = rows->type()->asRow();
    EXPECT_TRUE(generatedRowEquals(rowType, {rows.get(), 0}, {rows.get(), 1}));
    EXPECT_FALSE(generatedRowEquals(rowType, {rows.get(), 0}, {rows.get(), 2}));
    EXPECT_TRUE(generatedRowEquals(rowType, {rows.get(), 3}, {rows.get(), 4}));
    EXPECT_FALSE(generatedRowEquals(rowType, {rows.get(), 0}, {rows.get(), 3}));
    EXPECT_TRUE(equal(rows, 3, 4));
    EXPECT_FALSE(equal(rows, 1, 2));
  }
}

// Expected signs are those of Paimon Java 1.4.1's InternalRowUtils.compare:
// Java's Double.compare and Float.compare, which order -0.0 before 0.0 and
// NaN after positive infinity, and BinaryString.compareTo, which compares
// unsigned bytes.
TEST_F(PaimonValuesTest, compareValues) {
  const auto compare =
      [](const VectorPtr& vector, vector_size_t left, vector_size_t right) {
        return aggregate::compareValues(*vector, left, *vector, right);
      };
  const auto doubles = makeFlatVector<double>(
      {-0.0,
       0.0,
       kNaN,
       kInfinity,
       std::bit_cast<double>(0x7ff8000000000001ULL),
       -kInfinity,
       -1e300});
  EXPECT_LT(compare(doubles, 0, 1), 0);
  EXPECT_GT(compare(doubles, 1, 0), 0);
  EXPECT_GT(compare(doubles, 2, 3), 0);
  EXPECT_EQ(compare(doubles, 2, 4), 0);
  EXPECT_LT(compare(doubles, 5, 6), 0);
  const auto floats = makeFlatVector<float>(
      {-0.0f,
       0.0f,
       std::numeric_limits<float>::quiet_NaN(),
       std::numeric_limits<float>::infinity()});
  EXPECT_LT(compare(floats, 0, 1), 0);
  EXPECT_GT(compare(floats, 2, 3), 0);
  EXPECT_LT(compare(makeFlatVector<int8_t>({-1, 1}), 0, 1), 0);
  EXPECT_GT(compare(makeFlatVector<int16_t>({300, -300}), 0, 1), 0);
  EXPECT_EQ(compare(makeFlatVector<int32_t>({7, 7}), 0, 1), 0);
  EXPECT_LT(
      compare(
          makeFlatVector<int64_t>(
              {std::numeric_limits<int64_t>::min(),
               std::numeric_limits<int64_t>::max()}),
          0,
          1),
      0);
  EXPECT_LT(
      compare(makeFlatVector<int64_t>({-150, 150}, DECIMAL(10, 2)), 0, 1), 0);
  EXPECT_GT(
      compare(
          makeFlatVector<int128_t>(
              {DecimalUtil::kLongDecimalMax, DecimalUtil::kLongDecimalMin},
              DECIMAL(38, 0)),
          0,
          1),
      0);
  EXPECT_LT(
      compare(
          makeFlatVector<Timestamp>(
              {Timestamp(-1, 999'999'999), Timestamp(0, 0)}),
          0,
          1),
      0);
  EXPECT_LT(
      compare(
          makeFlatVector<Timestamp>(
              {Timestamp(0, 5'000'001), Timestamp(0, 5'000'002)}),
          0,
          1),
      0);
  const auto strings = makeFlatVector<std::string>({"\xff", "a", "ab", ""});
  EXPECT_GT(compare(strings, 0, 1), 0);
  EXPECT_LT(compare(strings, 1, 2), 0);
  EXPECT_LT(compare(strings, 3, 1), 0);
  const auto binaries =
      makeFlatVector<std::string>({"\x80", "\x7f"}, VARBINARY());
  EXPECT_GT(compare(binaries, 0, 1), 0);
  // Values of different vectors and encodings.
  const auto dictionary = wrapInDictionary(makeIndices({2, 1}), strings);
  EXPECT_EQ(aggregate::compareValues(*strings, 2, *dictionary, 0), 0);
  EXPECT_GT(aggregate::compareValues(*strings, 0, *dictionary, 1), 0);
}

TEST_F(PaimonValuesTest, typeProperties) {
  // Paimon Java reads binaries as byte[] and arrays as ColumnarArray, which
  // compare by identity, and fails to hash the ColumnarRow and ColumnarMap
  // of rows and maps.
  struct TestParam {
    TypePtr type;
    bool comparesByIdentity;
    bool hashable;

    std::string debugString() const {
      return type->toString();
    }
  };
  const std::vector<TestParam> testSettings{
      {BOOLEAN(), false, true},
      {TINYINT(), false, true},
      {INTEGER(), false, true},
      {BIGINT(), false, true},
      {REAL(), false, true},
      {DOUBLE(), false, true},
      {DECIMAL(10, 2), false, true},
      {DECIMAL(20, 2), false, true},
      {VARCHAR(), false, true},
      {TIMESTAMP(), false, true},
      {VARBINARY(), true, true},
      {ARRAY(INTEGER()), true, true},
      {MAP(INTEGER(), INTEGER()), false, false},
      {ROW("a", INTEGER()), false, false},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    EXPECT_EQ(comparesByIdentity(*testData.type), testData.comparesByIdentity);
    EXPECT_EQ(isHashable(*testData.type), testData.hashable);
  }
}

} // namespace
} // namespace facebook::velox::connector::paimon::aggregate
