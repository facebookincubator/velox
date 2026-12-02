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

#include <folly/container/F14Map.h>

#include <functional>
#include <mutex>

#include "velox/experimental/wave/dwio/ColumnReader.h"

namespace facebook::velox::wave {

/// The reader trees and StripeBindings of the split readers of all drivers
/// of a scan in a task. Splits of files with the same key, e.g. the same
/// schema and streams, share a tree. A binding that nothing uses any more is
/// cleared and kept for a later stripe of any split and driver.
class ReaderTreeCache : public std::enable_shared_from_this<ReaderTreeCache> {
 public:
  /// Returns the tree for 'key'. The first call for 'key' makes it with
  /// 'makeTree'. Concurrent first calls may each make a tree, and all get the
  /// one that is added first. Sets 'made' to true if the tree is made by this
  /// call.
  std::shared_ptr<const ReaderTree> tree(
      const std::string& key,
      const std::function<std::shared_ptr<const ReaderTree>()>& makeTree,
      bool& made);

  /// Returns a binding of 'tree' that is not bound to a stripe. When its last
  /// owner drops it, it is cleared and kept for a later takeBinding(), as long
  /// as there are fewer kept and used bindings of 'tree' than the most that
  /// were used at the same time. Sets 'reused' to true if the binding was
  /// used before.
  std::shared_ptr<StripeBinding> takeBinding(
      const std::shared_ptr<const ReaderTree>& tree,
      bool& reused);

 private:
  struct Entry {
    std::shared_ptr<const ReaderTree> tree;
    std::vector<std::unique_ptr<StripeBinding>> freeBindings;
    int32_t numInUse{0};
    int32_t peakInUse{0};
  };

  // Called when the last owner of 'binding' drops it.
  void returnBinding(StripeBinding* binding);

  mutable std::mutex mutex_;
  folly::F14NodeMap<std::string, Entry> entries_;
  folly::F14FastMap<const ReaderTree*, Entry*> treeEntries_;
};

} // namespace facebook::velox::wave
