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
#include "velox/connectors/paimon/PaimonHashMap.h"

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::connector::paimon {

std::pair<int32_t, bool> PaimonHashMap::put(int32_t key) {
  const auto hash = spread(key);
  if (table_.empty()) {
    resize();
  }
  const auto index = (static_cast<int32_t>(table_.size()) - 1) & hash;
  auto p = table_[index];
  if (p == kNoNode) {
    table_[index] = newNode(hash, key, kNoNode);
  } else {
    int32_t e{kNoNode};
    if (matches(p, hash, key)) {
      e = p;
    } else if (nodes_[p].tree) {
      e = putTreeVal(p, hash, key);
    } else {
      for (int32_t binCount = 0;; ++binCount) {
        e = nodes_[p].next;
        if (e == kNoNode) {
          const auto node = newNode(hash, key, kNoNode);
          nodes_[p].next = node;
          if (binCount >= kTreeifyThreshold - 1) {
            treeifyBin(hash);
          }
          break;
        }
        if (matches(e, hash, key)) {
          break;
        }
        p = e;
      }
    }
    if (e != kNoNode) {
      return {e, false};
    }
  }
  const auto node = static_cast<int32_t>(nodes_.size()) - 1;
  if (++size_ > threshold_) {
    resize();
  }
  return {node, true};
}

std::pair<int32_t, bool> PaimonHashMap::computeIfAbsent(int32_t key) {
  const auto hash = spread(key);
  int32_t binCount{0};
  int32_t tree{kNoNode};
  int32_t old{kNoNode};
  if (size_ > threshold_ || table_.empty()) {
    resize();
  }
  const auto index = (static_cast<int32_t>(table_.size()) - 1) & hash;
  const auto first = table_[index];
  if (first != kNoNode) {
    if (nodes_[first].tree) {
      tree = first;
      old = getTreeNode(first, hash, key);
    } else {
      auto e = first;
      do {
        if (matches(e, hash, key)) {
          old = e;
          break;
        }
        ++binCount;
      } while ((e = nodes_[e].next) != kNoNode);
    }
    if (old != kNoNode) {
      return {old, false};
    }
  }
  if (tree != kNoNode) {
    putTreeVal(tree, hash, key);
  } else {
    table_[index] = newNode(hash, key, first);
    if (binCount >= kTreeifyThreshold - 1) {
      treeifyBin(hash);
    }
  }
  ++size_;
  return {static_cast<int32_t>(nodes_.size()) - 1, true};
}

int32_t PaimonHashMap::get(int32_t key) const {
  if (table_.empty()) {
    return kNoNode;
  }
  const auto hash = spread(key);
  const auto first = table_[(static_cast<int32_t>(table_.size()) - 1) & hash];
  if (first == kNoNode) {
    return kNoNode;
  }
  if (matches(first, hash, key)) {
    return first;
  }
  auto e = nodes_[first].next;
  if (e == kNoNode) {
    return kNoNode;
  }
  if (nodes_[first].tree) {
    return getTreeNode(first, hash, key);
  }
  do {
    if (matches(e, hash, key)) {
      return e;
    }
  } while ((e = nodes_[e].next) != kNoNode);
  return kNoNode;
}

void PaimonHashMap::remove(int32_t key) {
  if (table_.empty()) {
    return;
  }
  const auto hash = spread(key);
  const auto index = (static_cast<int32_t>(table_.size()) - 1) & hash;
  auto p = table_[index];
  if (p == kNoNode) {
    return;
  }
  int32_t node{kNoNode};
  if (matches(p, hash, key)) {
    node = p;
  } else if (auto e = nodes_[p].next; e != kNoNode) {
    if (nodes_[p].tree) {
      node = getTreeNode(p, hash, key);
    } else {
      do {
        if (matches(e, hash, key)) {
          node = e;
          break;
        }
        p = e;
      } while ((e = nodes_[e].next) != kNoNode);
    }
  }
  if (node == kNoNode) {
    return;
  }
  if (nodes_[node].tree) {
    removeTreeNode(node);
  } else if (node == p) {
    table_[index] = nodes_[node].next;
  } else {
    nodes_[p].next = nodes_[node].next;
  }
  --size_;
}

std::vector<int32_t> PaimonHashMap::nodes() const {
  std::vector<int32_t> nodes;
  nodes.reserve(size_);
  for (const auto first : table_) {
    for (auto e = first; e != kNoNode; e = nodes_[e].next) {
      nodes.push_back(e);
    }
  }
  return nodes;
}

int32_t PaimonHashMap::keyOf(int32_t node) const {
  return nodes_[node].key;
}

int32_t PaimonHashMap::spread(int32_t key) const {
  const auto hash =
      static_cast<uint32_t>(keys_.isNull(key) ? 0 : keys_.hashCode(key));
  return static_cast<int32_t>(hash ^ (hash >> 16));
}

bool PaimonHashMap::sameKey(int32_t stored, int32_t key) const {
  if (stored == key) {
    return true;
  }
  const bool keyNull = keys_.isNull(key);
  const bool storedNull = keys_.isNull(stored);
  if (keyNull || storedNull) {
    return keyNull && storedNull;
  }
  return keys_.equals(key, stored);
}

bool PaimonHashMap::matches(int32_t node, int32_t hash, int32_t key) const {
  return nodes_[node].hash == hash && sameKey(nodes_[node].key, key);
}

bool PaimonHashMap::comparableKey(int32_t key) const {
  return !keys_.isNull(key) && keys_.comparable();
}

int32_t PaimonHashMap::compareComparables(int32_t key, int32_t other) const {
  return keys_.isNull(other) ? 0 : keys_.compareTo(key, other);
}

int32_t PaimonHashMap::tieBreakOrder(int32_t key, int32_t other) const {
  if (keys_.isNull(key)) {
    return -1;
  }
  return keys_.isNull(other) ? 1 : -1;
}

int32_t PaimonHashMap::newNode(int32_t hash, int32_t key, int32_t next) {
  Node node;
  node.hash = hash;
  node.key = key;
  node.next = next;
  nodes_.push_back(node);
  return static_cast<int32_t>(nodes_.size()) - 1;
}

void PaimonHashMap::resize() {
  const auto oldCapacity = static_cast<int32_t>(table_.size());
  int32_t newCapacity;
  if (oldCapacity > 0) {
    VELOX_CHECK_LT(oldCapacity, 1 << 30);
    newCapacity = oldCapacity << 1;
    threshold_ <<= 1;
  } else {
    newCapacity = kDefaultInitialCapacity;
    threshold_ = kDefaultInitialThreshold;
  }
  std::vector<int32_t> table(newCapacity, kNoNode);
  for (int32_t j = 0; j < oldCapacity; ++j) {
    auto e = table_[j];
    if (e == kNoNode) {
      continue;
    }
    if (nodes_[e].next == kNoNode) {
      table[nodes_[e].hash & (newCapacity - 1)] = e;
    } else if (nodes_[e].tree) {
      split(table, e, j, oldCapacity);
    } else {
      // Keeps the order of the list.
      int32_t lowHead{kNoNode};
      int32_t lowTail{kNoNode};
      int32_t highHead{kNoNode};
      int32_t highTail{kNoNode};
      int32_t next;
      do {
        next = nodes_[e].next;
        if ((nodes_[e].hash & oldCapacity) == 0) {
          if (lowTail == kNoNode) {
            lowHead = e;
          } else {
            nodes_[lowTail].next = e;
          }
          lowTail = e;
        } else {
          if (highTail == kNoNode) {
            highHead = e;
          } else {
            nodes_[highTail].next = e;
          }
          highTail = e;
        }
      } while ((e = next) != kNoNode);
      if (lowTail != kNoNode) {
        nodes_[lowTail].next = kNoNode;
        table[j] = lowHead;
      }
      if (highTail != kNoNode) {
        nodes_[highTail].next = kNoNode;
        table[j + oldCapacity] = highHead;
      }
    }
  }
  table_ = std::move(table);
}

void PaimonHashMap::treeifyBin(int32_t hash) {
  const auto capacity = static_cast<int32_t>(table_.size());
  if (capacity < kMinTreeifyCapacity) {
    resize();
    return;
  }
  const auto first = table_[(capacity - 1) & hash];
  if (first == kNoNode) {
    return;
  }
  int32_t previous{kNoNode};
  for (auto e = first; e != kNoNode; e = nodes_[e].next) {
    nodes_[e].tree = true;
    nodes_[e].parent = kNoNode;
    nodes_[e].prev = previous;
    nodes_[e].red = false;
    previous = e;
  }
  treeify(table_, first);
}

int32_t PaimonHashMap::root(int32_t node) const {
  while (nodes_[node].parent != kNoNode) {
    node = nodes_[node].parent;
  }
  return node;
}

void PaimonHashMap::moveRootToFront(std::vector<int32_t>& table, int32_t root) {
  if (root == kNoNode || table.empty()) {
    return;
  }
  const auto index =
      (static_cast<int32_t>(table.size()) - 1) & nodes_[root].hash;
  const auto first = table[index];
  if (root == first) {
    return;
  }
  table[index] = root;
  const auto rootPrev = nodes_[root].prev;
  const auto rootNext = nodes_[root].next;
  if (rootNext != kNoNode) {
    nodes_[rootNext].prev = rootPrev;
  }
  if (rootPrev != kNoNode) {
    nodes_[rootPrev].next = rootNext;
  }
  if (first != kNoNode) {
    nodes_[first].prev = root;
  }
  nodes_[root].next = first;
  nodes_[root].prev = kNoNode;
}

int32_t PaimonHashMap::find(int32_t start, int32_t hash, int32_t key) const {
  auto p = start;
  do {
    const auto left = nodes_[p].left;
    const auto right = nodes_[p].right;
    const auto ph = nodes_[p].hash;
    int32_t dir;
    if (ph > hash) {
      p = left;
    } else if (ph < hash) {
      p = right;
    } else if (sameKey(nodes_[p].key, key)) {
      return p;
    } else if (left == kNoNode) {
      p = right;
    } else if (right == kNoNode) {
      p = left;
    } else if (
        comparableKey(key) &&
        (dir = compareComparables(key, nodes_[p].key)) != 0) {
      p = dir < 0 ? left : right;
    } else if (const auto q = find(right, hash, key); q != kNoNode) {
      return q;
    } else {
      p = left;
    }
  } while (p != kNoNode);
  return kNoNode;
}

int32_t PaimonHashMap::getTreeNode(int32_t first, int32_t hash, int32_t key)
    const {
  return find(nodes_[first].parent != kNoNode ? root(first) : first, hash, key);
}

void PaimonHashMap::treeify(std::vector<int32_t>& table, int32_t first) {
  int32_t root{kNoNode};
  for (auto x = first, next = kNoNode; x != kNoNode; x = next) {
    next = nodes_[x].next;
    nodes_[x].left = kNoNode;
    nodes_[x].right = kNoNode;
    if (root == kNoNode) {
      nodes_[x].parent = kNoNode;
      nodes_[x].red = false;
      root = x;
      continue;
    }
    const auto key = nodes_[x].key;
    const auto hash = nodes_[x].hash;
    for (auto p = root;;) {
      int32_t dir;
      const auto ph = nodes_[p].hash;
      if (ph > hash) {
        dir = -1;
      } else if (ph < hash) {
        dir = 1;
      } else if (
          !comparableKey(key) ||
          (dir = compareComparables(key, nodes_[p].key)) == 0) {
        dir = tieBreakOrder(key, nodes_[p].key);
      }
      const auto xp = p;
      p = dir <= 0 ? nodes_[xp].left : nodes_[xp].right;
      if (p == kNoNode) {
        nodes_[x].parent = xp;
        if (dir <= 0) {
          nodes_[xp].left = x;
        } else {
          nodes_[xp].right = x;
        }
        root = balanceInsertion(root, x);
        break;
      }
    }
  }
  moveRootToFront(table, root);
}

void PaimonHashMap::untreeify(int32_t first) {
  for (auto e = first; e != kNoNode; e = nodes_[e].next) {
    nodes_[e].tree = false;
  }
}

int32_t PaimonHashMap::putTreeVal(int32_t first, int32_t hash, int32_t key) {
  bool searched{false};
  const auto root = nodes_[first].parent != kNoNode ? this->root(first) : first;
  for (auto p = root;;) {
    int32_t dir;
    const auto ph = nodes_[p].hash;
    const auto pk = nodes_[p].key;
    if (ph > hash) {
      dir = -1;
    } else if (ph < hash) {
      dir = 1;
    } else if (sameKey(pk, key)) {
      return p;
    } else if (
        !comparableKey(key) || (dir = compareComparables(key, pk)) == 0) {
      if (!searched) {
        searched = true;
        for (const auto child : {nodes_[p].left, nodes_[p].right}) {
          if (child == kNoNode) {
            continue;
          }
          if (const auto q = find(child, hash, key); q != kNoNode) {
            return q;
          }
        }
      }
      dir = tieBreakOrder(key, pk);
    }
    const auto xp = p;
    p = dir <= 0 ? nodes_[xp].left : nodes_[xp].right;
    if (p == kNoNode) {
      const auto xpNext = nodes_[xp].next;
      const auto x = newNode(hash, key, xpNext);
      nodes_[x].tree = true;
      if (dir <= 0) {
        nodes_[xp].left = x;
      } else {
        nodes_[xp].right = x;
      }
      nodes_[xp].next = x;
      nodes_[x].parent = xp;
      nodes_[x].prev = xp;
      if (xpNext != kNoNode) {
        nodes_[xpNext].prev = x;
      }
      moveRootToFront(table_, balanceInsertion(root, x));
      return kNoNode;
    }
  }
}

void PaimonHashMap::removeTreeNode(int32_t node) {
  const auto index =
      (static_cast<int32_t>(table_.size()) - 1) & nodes_[node].hash;
  auto first = table_[index];
  auto root = first;
  const auto successor = nodes_[node].next;
  const auto predecessor = nodes_[node].prev;
  if (predecessor == kNoNode) {
    table_[index] = successor;
    first = successor;
  } else {
    nodes_[predecessor].next = successor;
  }
  if (successor != kNoNode) {
    nodes_[successor].prev = predecessor;
  }
  if (first == kNoNode) {
    return;
  }
  if (nodes_[root].parent != kNoNode) {
    root = this->root(root);
  }
  if (nodes_[root].right == kNoNode || nodes_[root].left == kNoNode ||
      nodes_[nodes_[root].left].left == kNoNode) {
    // The tree is too small.
    untreeify(first);
    table_[index] = first;
    return;
  }
  const auto p = node;
  const auto pl = nodes_[p].left;
  const auto pr = nodes_[p].right;
  int32_t replacement;
  if (pl != kNoNode && pr != kNoNode) {
    auto s = pr;
    while (nodes_[s].left != kNoNode) {
      s = nodes_[s].left;
    }
    std::swap(nodes_[s].red, nodes_[p].red);
    const auto sr = nodes_[s].right;
    const auto pp = nodes_[p].parent;
    if (s == pr) {
      // 'p' was the parent of 's'.
      nodes_[p].parent = s;
      nodes_[s].right = p;
    } else {
      const auto sp = nodes_[s].parent;
      nodes_[p].parent = sp;
      if (sp != kNoNode) {
        if (s == nodes_[sp].left) {
          nodes_[sp].left = p;
        } else {
          nodes_[sp].right = p;
        }
      }
      nodes_[s].right = pr;
      nodes_[pr].parent = s;
    }
    nodes_[p].left = kNoNode;
    nodes_[p].right = sr;
    if (sr != kNoNode) {
      nodes_[sr].parent = p;
    }
    nodes_[s].left = pl;
    nodes_[pl].parent = s;
    nodes_[s].parent = pp;
    if (pp == kNoNode) {
      root = s;
    } else if (p == nodes_[pp].left) {
      nodes_[pp].left = s;
    } else {
      nodes_[pp].right = s;
    }
    replacement = sr != kNoNode ? sr : p;
  } else if (pl != kNoNode) {
    replacement = pl;
  } else if (pr != kNoNode) {
    replacement = pr;
  } else {
    replacement = p;
  }
  if (replacement != p) {
    const auto pp = nodes_[p].parent;
    nodes_[replacement].parent = pp;
    if (pp == kNoNode) {
      root = replacement;
      nodes_[root].red = false;
    } else if (p == nodes_[pp].left) {
      nodes_[pp].left = replacement;
    } else {
      nodes_[pp].right = replacement;
    }
    nodes_[p].left = kNoNode;
    nodes_[p].right = kNoNode;
    nodes_[p].parent = kNoNode;
  }
  const auto newRoot =
      nodes_[p].red ? root : balanceDeletion(root, replacement);
  if (replacement == p) {
    // Detaches 'p'.
    const auto pp = nodes_[p].parent;
    nodes_[p].parent = kNoNode;
    if (pp != kNoNode) {
      if (p == nodes_[pp].left) {
        nodes_[pp].left = kNoNode;
      } else if (p == nodes_[pp].right) {
        nodes_[pp].right = kNoNode;
      }
    }
  }
  moveRootToFront(table_, newRoot);
}

void PaimonHashMap::split(
    std::vector<int32_t>& table,
    int32_t first,
    int32_t index,
    int32_t bit) {
  int32_t lowHead{kNoNode};
  int32_t lowTail{kNoNode};
  int32_t highHead{kNoNode};
  int32_t highTail{kNoNode};
  int32_t numLow{0};
  int32_t numHigh{0};
  for (auto e = first, next = kNoNode; e != kNoNode; e = next) {
    next = nodes_[e].next;
    nodes_[e].next = kNoNode;
    if ((nodes_[e].hash & bit) == 0) {
      nodes_[e].prev = lowTail;
      if (lowTail == kNoNode) {
        lowHead = e;
      } else {
        nodes_[lowTail].next = e;
      }
      lowTail = e;
      ++numLow;
    } else {
      nodes_[e].prev = highTail;
      if (highTail == kNoNode) {
        highHead = e;
      } else {
        nodes_[highTail].next = e;
      }
      highTail = e;
      ++numHigh;
    }
  }
  if (lowHead != kNoNode) {
    table[index] = lowHead;
    if (numLow <= kUntreeifyThreshold) {
      untreeify(lowHead);
    } else if (highHead != kNoNode) {
      treeify(table, lowHead);
    }
  }
  if (highHead != kNoNode) {
    table[index + bit] = highHead;
    if (numHigh <= kUntreeifyThreshold) {
      untreeify(highHead);
    } else if (lowHead != kNoNode) {
      treeify(table, highHead);
    }
  }
}

int32_t PaimonHashMap::rotateLeft(int32_t root, int32_t p) {
  int32_t r;
  if (p != kNoNode && (r = nodes_[p].right) != kNoNode) {
    const auto rl = nodes_[r].left;
    nodes_[p].right = rl;
    if (rl != kNoNode) {
      nodes_[rl].parent = p;
    }
    const auto pp = nodes_[p].parent;
    nodes_[r].parent = pp;
    if (pp == kNoNode) {
      root = r;
      nodes_[r].red = false;
    } else if (nodes_[pp].left == p) {
      nodes_[pp].left = r;
    } else {
      nodes_[pp].right = r;
    }
    nodes_[r].left = p;
    nodes_[p].parent = r;
  }
  return root;
}

int32_t PaimonHashMap::rotateRight(int32_t root, int32_t p) {
  int32_t l;
  if (p != kNoNode && (l = nodes_[p].left) != kNoNode) {
    const auto lr = nodes_[l].right;
    nodes_[p].left = lr;
    if (lr != kNoNode) {
      nodes_[lr].parent = p;
    }
    const auto pp = nodes_[p].parent;
    nodes_[l].parent = pp;
    if (pp == kNoNode) {
      root = l;
      nodes_[l].red = false;
    } else if (nodes_[pp].right == p) {
      nodes_[pp].right = l;
    } else {
      nodes_[pp].left = l;
    }
    nodes_[l].right = p;
    nodes_[p].parent = l;
  }
  return root;
}

int32_t PaimonHashMap::balanceInsertion(int32_t root, int32_t x) {
  nodes_[x].red = true;
  for (;;) {
    auto xp = nodes_[x].parent;
    if (xp == kNoNode) {
      nodes_[x].red = false;
      return x;
    }
    if (!nodes_[xp].red) {
      return root;
    }
    auto xpp = nodes_[xp].parent;
    if (xpp == kNoNode) {
      return root;
    }
    const auto xppl = nodes_[xpp].left;
    if (xp == xppl) {
      const auto xppr = nodes_[xpp].right;
      if (xppr != kNoNode && nodes_[xppr].red) {
        nodes_[xppr].red = false;
        nodes_[xp].red = false;
        nodes_[xpp].red = true;
        x = xpp;
      } else {
        if (x == nodes_[xp].right) {
          x = xp;
          root = rotateLeft(root, x);
          xp = nodes_[x].parent;
          xpp = xp == kNoNode ? kNoNode : nodes_[xp].parent;
        }
        if (xp != kNoNode) {
          nodes_[xp].red = false;
          if (xpp != kNoNode) {
            nodes_[xpp].red = true;
            root = rotateRight(root, xpp);
          }
        }
      }
    } else {
      if (xppl != kNoNode && nodes_[xppl].red) {
        nodes_[xppl].red = false;
        nodes_[xp].red = false;
        nodes_[xpp].red = true;
        x = xpp;
      } else {
        if (x == nodes_[xp].left) {
          x = xp;
          root = rotateRight(root, x);
          xp = nodes_[x].parent;
          xpp = xp == kNoNode ? kNoNode : nodes_[xp].parent;
        }
        if (xp != kNoNode) {
          nodes_[xp].red = false;
          if (xpp != kNoNode) {
            nodes_[xpp].red = true;
            root = rotateLeft(root, xpp);
          }
        }
      }
    }
  }
}

int32_t PaimonHashMap::balanceDeletion(int32_t root, int32_t x) {
  for (;;) {
    if (x == kNoNode || x == root) {
      return root;
    }
    auto xp = nodes_[x].parent;
    if (xp == kNoNode) {
      nodes_[x].red = false;
      return x;
    }
    if (nodes_[x].red) {
      nodes_[x].red = false;
      return root;
    }
    auto xpl = nodes_[xp].left;
    if (xpl == x) {
      auto xpr = nodes_[xp].right;
      if (xpr != kNoNode && nodes_[xpr].red) {
        nodes_[xpr].red = false;
        nodes_[xp].red = true;
        root = rotateLeft(root, xp);
        xp = nodes_[x].parent;
        xpr = xp == kNoNode ? kNoNode : nodes_[xp].right;
      }
      if (xpr == kNoNode) {
        x = xp;
        continue;
      }
      const auto sl = nodes_[xpr].left;
      auto sr = nodes_[xpr].right;
      if ((sr == kNoNode || !nodes_[sr].red) &&
          (sl == kNoNode || !nodes_[sl].red)) {
        nodes_[xpr].red = true;
        x = xp;
        continue;
      }
      if (sr == kNoNode || !nodes_[sr].red) {
        if (sl != kNoNode) {
          nodes_[sl].red = false;
        }
        nodes_[xpr].red = true;
        root = rotateRight(root, xpr);
        xp = nodes_[x].parent;
        xpr = xp == kNoNode ? kNoNode : nodes_[xp].right;
      }
      if (xpr != kNoNode) {
        nodes_[xpr].red = xp == kNoNode ? false : nodes_[xp].red;
        sr = nodes_[xpr].right;
        if (sr != kNoNode) {
          nodes_[sr].red = false;
        }
      }
      if (xp != kNoNode) {
        nodes_[xp].red = false;
        root = rotateLeft(root, xp);
      }
      x = root;
    } else {
      if (xpl != kNoNode && nodes_[xpl].red) {
        nodes_[xpl].red = false;
        nodes_[xp].red = true;
        root = rotateRight(root, xp);
        xp = nodes_[x].parent;
        xpl = xp == kNoNode ? kNoNode : nodes_[xp].left;
      }
      if (xpl == kNoNode) {
        x = xp;
        continue;
      }
      auto sl = nodes_[xpl].left;
      const auto sr = nodes_[xpl].right;
      if ((sl == kNoNode || !nodes_[sl].red) &&
          (sr == kNoNode || !nodes_[sr].red)) {
        nodes_[xpl].red = true;
        x = xp;
        continue;
      }
      if (sl == kNoNode || !nodes_[sl].red) {
        if (sr != kNoNode) {
          nodes_[sr].red = false;
        }
        nodes_[xpl].red = true;
        root = rotateLeft(root, xpl);
        xp = nodes_[x].parent;
        xpl = xp == kNoNode ? kNoNode : nodes_[xp].left;
      }
      if (xpl != kNoNode) {
        nodes_[xpl].red = xp == kNoNode ? false : nodes_[xp].red;
        sl = nodes_[xpl].left;
        if (sl != kNoNode) {
          nodes_[sl].red = false;
        }
      }
      if (xp != kNoNode) {
        nodes_[xp].red = false;
        root = rotateRight(root, xp);
      }
      x = root;
    }
  }
}

} // namespace facebook::velox::connector::paimon
