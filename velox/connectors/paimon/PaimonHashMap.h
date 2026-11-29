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
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace facebook::velox::connector::paimon {

/// Keeps keys in the order of java.util.HashMap of JDK 8 and later, to stay
/// compatible with Paimon Java. Paimon Java returns the elements and entries
/// that its collection functions collect in a HashMap or HashSet in this
/// order, as arrays and maps whose order Velox must match. The order depends
/// on Java's hash codes and on the history of the table: its resizes, the
/// order of the keys in each bin, and the trees of large bins. folly::F14 and
/// std::unordered_map hash and iterate differently.
///
/// The methods follow JDK's HashMap line by line, reduced to the order of its
/// keys, with nodes referred to by index. Java iterates the bins in order and
/// each bin in the order of its list, which a bin of many keys keeps beside
/// its red-black tree.
class PaimonHashMap {
 public:
  /// Keys of the map, which it refers to by index.
  class Keys {
   public:
    virtual ~Keys() = default;

    /// Whether key 'key' is null.
    virtual bool isNull(int32_t key) const = 0;

    /// Java's hashCode of the non-null key 'key'.
    virtual int32_t hashCode(int32_t key) const = 0;

    /// Java's equals of non-null keys.
    virtual bool equals(int32_t left, int32_t right) const = 0;

    /// Whether the class of the keys implements Comparable of itself, which
    /// makes HashMap order the non-null keys of a tree bin with compareTo.
    virtual bool comparable() const = 0;

    /// Java's compareTo of non-null keys.
    virtual int32_t compareTo(int32_t left, int32_t right) const = 0;
  };

  /// Index that stands for no node.
  static constexpr int32_t kNoNode{-1};

  explicit PaimonHashMap(const Keys& keys) : keys_(keys) {}

  /// HashMap.put. Returns the node of 'key' and whether 'key' is new.
  std::pair<int32_t, bool> put(int32_t key);

  /// HashMap.computeIfAbsent with a function that returns a value. Unlike
  /// put(), it resizes before it inserts, and links a new key first in its
  /// bin. Returns the node of 'key' and whether 'key' is new.
  std::pair<int32_t, bool> computeIfAbsent(int32_t key);

  /// HashMap.get: the node of 'key', or kNoNode.
  int32_t get(int32_t key) const;

  /// HashMap.remove.
  void remove(int32_t key);

  /// Returns the nodes in iteration order.
  std::vector<int32_t> nodes() const;

  /// Returns the key of node 'node'.
  int32_t keyOf(int32_t node) const;

 private:
  static constexpr int32_t kDefaultInitialCapacity{16};
  static constexpr int32_t kDefaultInitialThreshold{12};
  static constexpr int32_t kTreeifyThreshold{8};
  static constexpr int32_t kUntreeifyThreshold{6};
  static constexpr int32_t kMinTreeifyCapacity{64};

  struct Node {
    int32_t hash{0};
    int32_t key{0};
    int32_t next{kNoNode};
    // Whether the node is a TreeNode, whose links below Java uses while its
    // bin is a tree.
    bool tree{false};
    int32_t parent{kNoNode};
    int32_t left{kNoNode};
    int32_t right{kNoNode};
    int32_t prev{kNoNode};
    bool red{false};
  };

  // HashMap.hash.
  int32_t spread(int32_t key) const;

  // Java's (k = p.key) == key || (key != null && key.equals(k)), where only
  // nulls are the same reference.
  bool sameKey(int32_t stored, int32_t key) const;

  // Whether node 'node' holds 'key', of hash 'hash'.
  bool matches(int32_t node, int32_t hash, int32_t key) const;

  // HashMap.comparableClassFor(key) != null.
  bool comparableKey(int32_t key) const;

  // HashMap.compareComparables for a comparable key.
  int32_t compareComparables(int32_t key, int32_t other) const;

  // HashMap.tieBreakOrder. A null key comes first. Java orders two non-null
  // keys by their identity hash codes, which are arbitrary.
  int32_t tieBreakOrder(int32_t key, int32_t other) const;

  // HashMap.newNode: adds a node and returns its index.
  int32_t newNode(int32_t hash, int32_t key, int32_t next);

  // HashMap.resize.
  void resize();

  // HashMap.treeifyBin of the bin of 'hash'.
  void treeifyBin(int32_t hash);

  // TreeNode.root.
  int32_t root(int32_t node) const;

  // TreeNode.moveRootToFront.
  void moveRootToFront(std::vector<int32_t>& table, int32_t root);

  // TreeNode.find.
  int32_t find(int32_t start, int32_t hash, int32_t key) const;

  // TreeNode.getTreeNode on the first node of a tree bin.
  int32_t getTreeNode(int32_t first, int32_t hash, int32_t key) const;

  // TreeNode.treeify of the list from 'first'.
  void treeify(std::vector<int32_t>& table, int32_t first);

  // TreeNode.untreeify: the nodes become plain nodes in the same order.
  void untreeify(int32_t first);

  // TreeNode.putTreeVal on the first node of a tree bin. Returns the node of
  // an equal key, or kNoNode after it inserts 'key'.
  int32_t putTreeVal(int32_t first, int32_t hash, int32_t key);

  // TreeNode.removeTreeNode with 'movable' true.
  void removeTreeNode(int32_t node);

  // TreeNode.split of the tree bin from 'first' at index 'index' of the old
  // table into 'table', which has twice the capacity 'bit'.
  void
  split(std::vector<int32_t>& table, int32_t first, int32_t index, int32_t bit);

  // TreeNode.rotateLeft.
  int32_t rotateLeft(int32_t root, int32_t p);

  // TreeNode.rotateRight.
  int32_t rotateRight(int32_t root, int32_t p);

  // TreeNode.balanceInsertion.
  int32_t balanceInsertion(int32_t root, int32_t x);

  // TreeNode.balanceDeletion.
  int32_t balanceDeletion(int32_t root, int32_t x);

  // Keys the map refers to by index.
  const Keys& keys_;
  // Nodes of the map, by index.
  std::vector<Node> nodes_;
  // Bins of the table: the first node of each, or kNoNode.
  std::vector<int32_t> table_;
  // HashMap.size: the number of keys.
  int32_t size_{0};
  // HashMap.threshold: the size above which the table resizes.
  int32_t threshold_{0};
};

} // namespace facebook::velox::connector::paimon
