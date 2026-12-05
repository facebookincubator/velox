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

#include "velox/experimental/wave/dwio/ReaderTreeCache.h"

namespace facebook::velox::wave {

std::shared_ptr<const ReaderTree> ReaderTreeCache::tree(
    const std::string& key,
    const std::function<std::shared_ptr<const ReaderTree>()>& makeTree,
    bool& made) {
  made = false;
  {
    std::lock_guard<std::mutex> l(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      return it->second.tree;
    }
  }
  auto tree = makeTree();
  std::lock_guard<std::mutex> l(mutex_);
  auto [it, isNew] = entries_.try_emplace(key);
  if (isNew) {
    it->second.tree = std::move(tree);
    treeEntries_[it->second.tree.get()] = &it->second;
    made = true;
  }
  return it->second.tree;
}

std::shared_ptr<StripeBinding> ReaderTreeCache::takeBinding(
    const std::shared_ptr<const ReaderTree>& tree,
    bool& reused) {
  std::unique_ptr<StripeBinding> binding;
  {
    std::lock_guard<std::mutex> l(mutex_);
    auto it = treeEntries_.find(tree.get());
    VELOX_CHECK(it != treeEntries_.end(), "The tree is not in the cache");
    auto& entry = *it->second;
    ++entry.numInUse;
    entry.peakInUse = std::max(entry.peakInUse, entry.numInUse);
    if (!entry.freeBindings.empty()) {
      binding = std::move(entry.freeBindings.back());
      entry.freeBindings.pop_back();
    }
  }
  reused = binding != nullptr;
  if (!binding) {
    binding = std::make_unique<StripeBinding>(tree);
  }
  return std::shared_ptr<StripeBinding>(
      binding.release(), [weakThis = weak_from_this()](StripeBinding* binding) {
        if (auto self = weakThis.lock()) {
          self->returnBinding(binding);
        } else {
          delete binding;
        }
      });
}

void ReaderTreeCache::returnBinding(StripeBinding* binding) {
  std::unique_ptr<StripeBinding> owned(binding);
  // Drops the stripe and the device memory, which belongs to the driver that
  // used the binding.
  owned->clear();
  std::lock_guard<std::mutex> l(mutex_);
  auto it = treeEntries_.find(&owned->tree());
  VELOX_CHECK(it != treeEntries_.end());
  auto& entry = *it->second;
  --entry.numInUse;
  if (entry.numInUse + entry.freeBindings.size() < entry.peakInUse) {
    entry.freeBindings.push_back(std::move(owned));
  }
}

} // namespace facebook::velox::wave
