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
#include "velox/connectors/paimon/aggregate/JavaHashMap.h"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <optional>
#include <random>
#include <set>
#include <vector>

namespace facebook::velox::connector::paimon::aggregate {
namespace {

using Ids = std::vector<std::optional<int32_t>>;

// Keys of a JavaHashMap: ids with given hash codes, equal when their ids are
// and, if 'comparable', ordered by id as java.lang.Integer is. A missing id is
// a null key.
class JavaTestKeys : public JavaKeys {
 public:
  explicit JavaTestKeys(bool comparable) : comparable_(comparable) {}

  // Adds the key of 'id' with hash code 'hash' and returns its index.
  int32_t add(std::optional<int32_t> id, int32_t hash) {
    ids_.emplace_back(id);
    hashes_.emplace_back(hash);
    return lastKey();
  }

  int32_t lastKey() const {
    return static_cast<int32_t>(ids_.size()) - 1;
  }

  std::optional<int32_t> idOf(int32_t key) const {
    return ids_[key];
  }

  bool isNull(int32_t key) const override {
    return !ids_[key].has_value();
  }

  int32_t hashCode(int32_t key) const override {
    return hashes_[key];
  }

  bool equals(int32_t left, int32_t right) const override {
    return ids_[left] == ids_[right];
  }

  bool comparable() const override {
    return comparable_;
  }

  int32_t compareTo(int32_t left, int32_t right) const override {
    const auto leftId = *ids_[left];
    const auto rightId = *ids_[right];
    return leftId < rightId ? -1 : (leftId > rightId ? 1 : 0);
  }

 private:
  const bool comparable_;
  std::vector<std::optional<int32_t>> ids_;
  std::vector<int32_t> hashes_;
};

// A JavaHashMap of JavaTestKeys. Each call adds a key, as Java gets a new key
// object.
class JavaTestMap {
 public:
  explicit JavaTestMap(bool comparable) : keys_(comparable), map_(keys_) {}

  // HashMap.put. Returns whether 'id' is new.
  bool put(std::optional<int32_t> id, int32_t hash) {
    return map_.put(keys_.add(id, hash)).second;
  }

  // HashMap.put of the key object of the last call, which Java finds by
  // reference. Returns whether the key is new.
  bool putLastKey() {
    return map_.put(keys_.lastKey()).second;
  }

  // HashMap.computeIfAbsent. Returns whether 'id' is new.
  bool computeIfAbsent(std::optional<int32_t> id, int32_t hash) {
    return map_.computeIfAbsent(keys_.add(id, hash)).second;
  }

  bool containsKey(std::optional<int32_t> id, int32_t hash) {
    return map_.get(keys_.add(id, hash)) != JavaHashMap::kNoNode;
  }

  void remove(std::optional<int32_t> id, int32_t hash) {
    map_.remove(keys_.add(id, hash));
  }

  // Returns the ids in iteration order.
  Ids ids() const {
    const auto nodes = map_.nodes();
    Ids ids;
    ids.reserve(nodes.size());
    for (const auto node : nodes) {
      ids.emplace_back(keys_.idOf(map_.keyOf(node)));
    }
    return ids;
  }

  // Returns the ids in increasing order, a null first.
  Ids sortedIds() const {
    auto ids = this->ids();
    std::sort(ids.begin(), ids.end());
    return ids;
  }

 private:
  JavaTestKeys keys_;
  JavaHashMap map_;
};

// The Java HashMap of the collection functions keeps each bin as a list, which
// put() appends to, get() and remove() search, and a resize splits in order
// into a low and a high bin. Expected values are java.util.HashMap's of JDK 8.
TEST(JavaHashMapTest, lists) {
  JavaTestMap map(/*comparable=*/true);
  EXPECT_FALSE(map.containsKey(1, 16));
  map.remove(1, 16);
  // Hash codes 16 * id share bin 0 of the initial 16 bins.
  for (int32_t id = 1; id <= 4; ++id) {
    EXPECT_TRUE(map.put(id, 16 * id));
  }
  // Java finds the same key object by reference, and an equal one by equals.
  EXPECT_FALSE(map.putLastKey());
  EXPECT_FALSE(map.put(1, 16));
  EXPECT_EQ(Ids({1, 2, 3, 4}), map.ids());
  EXPECT_TRUE(map.containsKey(1, 16));
  EXPECT_TRUE(map.containsKey(3, 48));
  EXPECT_FALSE(map.containsKey(5, 80));
  EXPECT_FALSE(map.containsKey(6, 6));
  EXPECT_TRUE(map.put(7, 7));
  // 23 falls into the bin of 7.
  EXPECT_FALSE(map.containsKey(23, 23));
  map.remove(9, 9);
  map.remove(23, 23);
  map.remove(3, 48);
  map.remove(5, 80);
  map.remove(1, 16);
  EXPECT_EQ(Ids({2, 4, 7}), map.ids());
  // The 13th key doubles the table, which keeps 2 and 4 in bin 0 and moves 17
  // and 49 from bin 1 to bin 17.
  EXPECT_TRUE(map.put(17, 17));
  EXPECT_TRUE(map.put(49, 49));
  for (const auto hash : {2, 3, 4, 5, 6, 8, 9, 10}) {
    EXPECT_TRUE(map.put(100 + hash, hash));
  }
  EXPECT_EQ(
      Ids({2, 4, 102, 103, 104, 105, 106, 7, 108, 109, 110, 17, 49}),
      map.ids());
}

// computeIfAbsent() resizes before it inserts, and links a new key first in its
// bin. Expected values are java.util.HashMap's of JDK 8.
TEST(JavaHashMapTest, computeIfAbsent) {
  JavaTestMap map(/*comparable=*/true);
  for (int32_t id = 1; id <= 14; ++id) {
    EXPECT_TRUE(map.computeIfAbsent(id, id));
  }
  EXPECT_FALSE(map.computeIfAbsent(3, 3));
  // Hash codes 64 * x share bin 0, which turns into a tree.
  for (int32_t x = 1; x <= 12; ++x) {
    EXPECT_TRUE(map.computeIfAbsent(100 + x, 64 * x));
  }
  EXPECT_FALSE(map.computeIfAbsent(101, 64));
  EXPECT_FALSE(map.computeIfAbsent(105, 320));
  EXPECT_EQ(
      Ids({106, 109, 110, 111, 112, 108, 107, 105, 104, 103, 102, 101, 1,
           2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14}),
      map.ids());
}

// Removing a key of a tree bin unlinks it from the list of the bin, then
// rebalances the red-black tree and moves its root first in the list, until
// the tree is too small and the bin turns back into a list. Expected values
// are java.util.HashMap's of JDK 8.
TEST(JavaHashMapTest, treeRemoval) {
  constexpr int32_t kNumKeys{40};
  // Hash codes (id << 16) | id spread to id << 16, which share bin 0 and
  // order the tree by id.
  const auto hash = [](int32_t id) { return (id << 16) | id; };
  struct TestParam {
    // The keys go in in the order of id = i * insertStride % 40 + 1, and out in
    // the order of id = i * 11 % 40 + 1.
    int32_t insertStride;
    Ids expectedOrder;
    // First id after each removal but the last.
    std::vector<int32_t> expectedFirsts;

    std::string debugString() const {
      return fmt::format("insertStride {}", insertStride);
    }
  };
  const std::vector<TestParam> testSettings{
      {13,
       {14, 1,  3,  2,  5,  4,  7,  6,  9,  8,  27, 40, 13, 26,
        39, 12, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 38,
        37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 11, 10},
       {14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 28, 28,
        28, 28, 28, 28, 29, 29, 29, 29, 29, 29, 29, 29, 29,
        29, 29, 30, 15, 22, 26, 26, 26, 26, 30, 19, 19, 30}},
      {7,
       {22, 1,  2,  8,  15, 29, 36, 38, 37, 40, 39, 3,  5,  4,
        7,  6,  10, 11, 9,  12, 14, 13, 17, 18, 16, 19, 21, 20,
        24, 25, 23, 26, 28, 27, 31, 32, 30, 33, 35, 34},
       {22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22,
        22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22,
        22, 22, 22, 22, 22, 26, 26, 26, 26, 30, 19, 19, 30}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    JavaTestMap map(/*comparable=*/true);
    for (int32_t i = 0; i < kNumKeys; ++i) {
      const auto id = i * testData.insertStride % kNumKeys + 1;
      EXPECT_TRUE(map.put(id, hash(id)));
    }
    auto expected = testData.expectedOrder;
    ASSERT_EQ(expected, map.ids());
    for (int32_t i = 0; i < kNumKeys; ++i) {
      const auto id = i * 11 % kNumKeys + 1;
      map.remove(id, hash(id));
      EXPECT_FALSE(map.containsKey(id, hash(id)));
      // The order loses 'id', and the new root of the tree moves first.
      expected.erase(std::find(expected.begin(), expected.end(), id));
      if (i + 1 < kNumKeys) {
        const auto first = std::find(
            expected.begin(), expected.end(), testData.expectedFirsts[i]);
        ASSERT_NE(first, expected.end());
        std::rotate(expected.begin(), first, first + 1);
      }
      ASSERT_EQ(expected, map.ids());
      for (const auto& remaining : expected) {
        EXPECT_TRUE(map.containsKey(remaining, hash(*remaining)));
      }
    }
  }
}

// Keys of a tree bin with equal hash codes are ordered by compareTo if they are
// Comparable. Expected values are java.util.HashMap's of JDK 8.
TEST(JavaHashMapTest, equalHashes) {
  // Spreads to 1 << 16, which falls into bin 0.
  constexpr int32_t kHash{(1 << 16) | 1};
  JavaTestMap map(/*comparable=*/true);
  for (int32_t i = 0; i < 12; ++i) {
    EXPECT_TRUE(map.put(i * 5 % 12 + 1, kHash));
  }
  EXPECT_EQ(Ids({6, 1, 11, 4, 9, 2, 7, 8, 12, 5, 10, 3}), map.ids());
  EXPECT_TRUE(map.containsKey(7, kHash));
  EXPECT_FALSE(map.containsKey(13, kHash));
  EXPECT_FALSE(map.put(7, kHash));
  EXPECT_TRUE(map.computeIfAbsent(14, kHash));
  EXPECT_FALSE(map.computeIfAbsent(7, kHash));
  map.remove(4, kHash);
  map.remove(13, kHash);
  EXPECT_EQ(Ids({6, 1, 11, 9, 2, 7, 8, 12, 14, 5, 10, 3}), map.ids());
}

// A null key has hash code 0. In a tree bin, Java orders it before the other
// keys of hash code 0 by their identity hash codes, and a search that meets it
// tries both of its subtrees. Expected values are java.util.HashMap's of JDK 8.
TEST(JavaHashMapTest, nullKey) {
  // Hash codes (x << 16) | x spread to x << 16, which share bin 0 and are
  // negative from x = 0x8000.
  const auto hash = [](uint32_t x) {
    return static_cast<int32_t>((x << 16) | x);
  };
  {
    // The null key gets keys of negative hash codes on its left and keys of
    // hash code 0 on its right.
    JavaTestMap map(/*comparable=*/true);
    EXPECT_TRUE(map.put(std::nullopt, 0));
    for (int32_t i = 0; i < 4; ++i) {
      EXPECT_TRUE(map.put(50 + i, hash(0x8000 + i)));
      EXPECT_TRUE(map.put(21 + i, hash(1 + i)));
      EXPECT_TRUE(map.put(1 + i, 0));
    }
    EXPECT_TRUE(map.put(5, 0));
    EXPECT_EQ(
        Ids({std::nullopt, 50, 21, 1, 51, 22, 2, 52, 23, 24, 3, 4, 5, 53}),
        map.ids());
    EXPECT_TRUE(map.containsKey(3, 0));
    EXPECT_FALSE(map.containsKey(99, 0));
    EXPECT_TRUE(map.containsKey(std::nullopt, 0));
    EXPECT_TRUE(map.put(0, 0));
    EXPECT_EQ(
        Ids({std::nullopt, 50, 21, 1, 0, 51, 22, 2, 52, 23, 24, 3, 4, 5, 53}),
        map.ids());
    map.remove(std::nullopt, 0);
    EXPECT_EQ(
        Ids({0, 50, 21, 1, 51, 22, 2, 52, 23, 24, 3, 4, 5, 53}), map.ids());
  }
  {
    // The null key goes into a tree of other keys.
    JavaTestMap map(/*comparable=*/true);
    for (const int32_t x : {6, 3, 9, 1, 4, 7, 10, 2, 5, 8}) {
      EXPECT_TRUE(map.put(20 + x, hash(x)));
    }
    EXPECT_TRUE(map.put(1, 0));
    EXPECT_TRUE(map.put(std::nullopt, 0));
    EXPECT_EQ(
        Ids({26, 23, 29, 21, 24, 27, 30, 22, 25, 28, 1, std::nullopt}),
        map.ids());
    EXPECT_TRUE(map.containsKey(std::nullopt, 0));
    EXPECT_FALSE(map.containsKey(2, 0));
    EXPECT_TRUE(map.put(2, 0));
    EXPECT_EQ(
        Ids({26, 23, 29, 21, 24, 27, 30, 22, 25, 28, 1, 2, std::nullopt}),
        map.ids());
  }
}

// Java orders keys of equal hash codes that are not Comparable by their
// identity hash codes, so that their order is arbitrary, but finds each of
// them.
TEST(JavaHashMapTest, nonComparableKeys) {
  constexpr int32_t kHash{(1 << 16) | 1};
  JavaTestMap map(/*comparable=*/false);
  for (int32_t i = 0; i < 12; ++i) {
    EXPECT_TRUE(map.put(i * 5 % 12 + 1, kHash));
  }
  EXPECT_EQ(Ids({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}), map.sortedIds());
  EXPECT_TRUE(map.containsKey(7, kHash));
  EXPECT_FALSE(map.containsKey(13, kHash));
  EXPECT_FALSE(map.put(7, kHash));
  map.remove(4, kHash);
  map.remove(13, kHash);
  EXPECT_EQ(Ids({1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12}), map.sortedIds());
  for (const int32_t id : {1, 2, 3, 5, 6}) {
    map.remove(id, kHash);
  }
  EXPECT_EQ(Ids({7, 8, 9, 10, 11, 12}), map.sortedIds());
}

// When the table doubles, a tree bin splits in the order of its list into the
// bins of its low and high hash codes. A half of at most 6 keys turns into a
// list, and a larger half into a new tree, unless it has all the keys, which
// keep their tree. Expected values are java.util.HashMap's of JDK 8.
TEST(JavaHashMapTest, treeSplit) {
  JavaTestMap map(/*comparable=*/true);
  // Hash codes 64 * x + bin share the bin of the 64 bins, and split by the
  // parity of x when the table grows to 128 bins. Bin 0 has 7 low and 4 high
  // keys, bin 1 has 4 low and 7 high keys, bin 2 only high keys and bin 3
  // only low keys.
  const std::vector<std::vector<int32_t>> xs{
      {0, 2, 4, 6, 8, 10, 12, 1, 3, 5, 7},
      {0, 2, 4, 6, 1, 3, 5, 7, 9, 11, 13},
      {1, 3, 5, 7, 9, 11, 13, 15, 17},
      {0, 2, 4, 6, 8, 10, 12, 14, 16},
  };
  for (int32_t bin = 0; bin < 4; ++bin) {
    for (const auto x : xs[bin]) {
      EXPECT_TRUE(map.put(100 * (bin + 1) + x, 64 * x + bin));
    }
  }
  for (int32_t hash = 4; hash < 12; ++hash) {
    EXPECT_TRUE(map.put(500 + hash, hash));
  }
  EXPECT_EQ(
      Ids({106, 100, 102, 104, 108, 110, 112, 101, 103, 105, 107, 204,
           200, 202, 206, 201, 203, 205, 207, 209, 211, 213, 307, 301,
           303, 305, 309, 311, 313, 315, 317, 406, 400, 402, 404, 408,
           410, 412, 414, 416, 504, 505, 506, 507, 508, 509, 510, 511}),
      map.ids());
  // The 49th key doubles the table of 64 bins.
  EXPECT_TRUE(map.put(512, 12));
  EXPECT_EQ(
      Ids({102, 106, 100, 104, 108, 110, 112, 204, 200, 202, 206, 406, 400,
           402, 404, 408, 410, 412, 414, 416, 504, 505, 506, 507, 508, 509,
           510, 511, 512, 101, 103, 105, 107, 203, 201, 205, 207, 209, 211,
           213, 307, 301, 303, 305, 309, 311, 313, 315, 317}),
      map.ids());
}

// Random operations on keys whose hash codes share few bins keep the map a set
// of its keys through resizes, tree bins, tree splits, and removals that turn
// trees back into lists. The tests above check Java's order, and this one
// checks the keys against a std::set.
TEST(JavaHashMapTest, randomOperations) {
  struct TestParam {
    std::string hashName;
    // Hash code of the non-null key 'id'.
    int32_t (*hash)(int32_t id);
    bool comparable;
    uint32_t seed;

    std::string debugString() const {
      return fmt::format(
          "hash {}, comparable {}, seed {}", hashName, comparable, seed);
    }
  };
  // Spreads to id << 16, so that every key falls into bin 0 in id order.
  const auto bin0 = [](int32_t id) { return (id << 16) | id; };
  // Three hash codes in bin 0, so that keys of equal hash codes share trees.
  const auto equalHashes = [](int32_t id) {
    return ((id % 3) << 16) | (id % 3);
  };
  // Bin 0 of 64 bins, which splits by the bits of id as the table grows.
  const auto multiplesOf64 = [](int32_t id) { return 64 * id; };
  // java.lang.Integer.hashCode.
  const auto integer = [](int32_t id) { return id; };
  std::vector<TestParam> testSettings;
  for (const auto& [name, hash] :
       std::vector<std::pair<std::string, int32_t (*)(int32_t)>>{
           {"bin0", bin0},
           {"equalHashes", equalHashes},
           {"multiplesOf64", multiplesOf64},
           {"integer", integer}}) {
    for (const bool comparable : {true, false}) {
      for (const uint32_t seed : {1, 2, 3}) {
        testSettings.push_back({name, hash, comparable, seed});
      }
    }
  }
  constexpr int32_t kNumIds{300};
  constexpr int32_t kNumOperations{3'000};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    std::mt19937 random(testData.seed);
    std::uniform_int_distribution<int32_t> ids(-1, kNumIds - 1);
    std::uniform_int_distribution<int32_t> operations(0, 9);
    JavaTestMap map(testData.comparable);
    std::set<std::optional<int32_t>> expected;
    for (int32_t i = 0; i < kNumOperations; ++i) {
      const auto drawn = ids(random);
      // -1 stands for the null key, whose hash code is 0.
      const auto id = drawn < 0 ? std::nullopt : std::optional(drawn);
      const auto hash = id.has_value() ? testData.hash(*id) : 0;
      const auto operation = operations(random);
      if (operation < 4) {
        EXPECT_EQ(map.put(id, hash), !expected.contains(id));
        expected.insert(id);
      } else if (operation < 6) {
        EXPECT_EQ(map.computeIfAbsent(id, hash), !expected.contains(id));
        expected.insert(id);
      } else if (operation < 9) {
        map.remove(id, hash);
        expected.erase(id);
      } else {
        EXPECT_EQ(map.containsKey(id, hash), expected.contains(id));
      }
      if (i % 100 == 99) {
        ASSERT_EQ(Ids(expected.begin(), expected.end()), map.sortedIds());
      }
    }
    ASSERT_EQ(Ids(expected.begin(), expected.end()), map.sortedIds());
    for (const auto& id : expected) {
      EXPECT_TRUE(map.containsKey(id, id.has_value() ? testData.hash(*id) : 0));
    }
  }
}

} // namespace
} // namespace facebook::velox::connector::paimon::aggregate
