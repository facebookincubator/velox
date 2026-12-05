/*
 * Copyright (c) Meta Platforms, Inc. and its affiliates.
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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>

namespace facebook::velox::core {

/// Operations that walk an expression and handle a subexpression shared by
/// several parents only once.
///
/// An expression is a DAG, not a tree: a subexpression can be an input of
/// several parents. An expression with n nodes can then have exponentially
/// many paths, so a walk that recurses into every input costs time, and often
/// memory, exponential in the expression's depth. Every walk over a whole
/// expression goes through one of these operations, or keeps its own record of
/// the nodes it has visited.
///
/// The operations work for any node type whose inputs() returns its inputs as
/// shared pointers: core::ITypedExpr and exec::Expr.
///
/// Usage:
///
///   std::unordered_set<std::string> names;
///   ExprDag::forEachNode(exprs, [&](const ITypedExpr& node) {
///     if (node.isCallKind()) {
///       names.insert(node.asUnchecked<CallTypedExpr>()->name());
///     }
///   });
class ExprDag {
 public:
  /// Calls 'visit' once for every distinct node reachable from 'roots'
  /// through inputs(), in no particular order. A node shared by several
  /// parents or roots is visited once.
  template <typename NodePtr, typename Visit>
  static void forEachNode(const std::vector<NodePtr>& roots, Visit&& visit) {
    using Node = typename NodePtr::element_type;
    folly::F14FastSet<const Node*> visited;
    std::vector<const Node*> pending;
    pending.reserve(roots.size());
    for (const auto& root : roots) {
      pending.push_back(root.get());
    }
    while (!pending.empty()) {
      const Node* node = pending.back();
      pending.pop_back();
      if (!visited.insert(node).second) {
        continue;
      }
      visit(*node);
      for (const auto& input : node->inputs()) {
        pending.push_back(input.get());
      }
    }
  }

  /// Returns, for each node reachable from 'root' through inputs(), the number
  /// of parents that refer to it. 'root' counts as referred to once. A node
  /// with a count above one is shared.
  template <typename Node>
  static folly::F14FastMap<const Node*, uint32_t> countReferences(
      const Node& root) {
    folly::F14FastMap<const Node*, uint32_t> counts;
    std::vector<const Node*> pending{&root};
    while (!pending.empty()) {
      const Node* node = pending.back();
      pending.pop_back();
      auto [it, inserted] = counts.emplace(node, 1);
      if (!inserted) {
        ++it->second;
        continue;
      }
      for (const auto& input : node->inputs()) {
        pending.push_back(input.get());
      }
    }
    return counts;
  }

  /// Labels for the shared subexpressions of an expression: a node with
  /// inputs and more than one parent gets a label, 1, 2, ..., the first time
  /// it is written. Leaves are cheap to write again and stay unlabeled.
  ///
  /// Usage, writing each shared subexpression once:
  ///
  ///   ExprDag::Labels<ITypedExpr> labels;
  ///   labels.refCounts = ExprDag::countReferences(expr);
  ///   // For each node: if labels.find(node) has a label, write a reference
  ///   // to it. Otherwise write the node, then labels.assignIfShared(node).
  template <typename Node>
  struct Labels {
    /// The number of parents that refer to each node, from countReferences().
    folly::F14FastMap<const Node*, uint32_t> refCounts;

    /// The labels of the shared nodes written so far.
    folly::F14FastMap<const Node*, uint32_t> labels;

    uint32_t nextLabel{1};

    /// Returns the label of 'node' if it was written before.
    std::optional<uint32_t> find(const Node& node) const {
      if (auto it = labels.find(&node); it != labels.end()) {
        return it->second;
      }
      return std::nullopt;
    }

    /// Returns a new label for 'node' if it is shared and has inputs. Called
    /// once 'node' is written for the first time.
    std::optional<uint32_t> assignIfShared(const Node& node) {
      if (node.inputs().empty()) {
        return std::nullopt;
      }
      auto it = refCounts.find(&node);
      if (it == refCounts.end() || it->second <= 1) {
        return std::nullopt;
      }
      const uint32_t label = nextLabel++;
      labels.emplace(&node, label);
      return label;
    }
  };

  /// State for printing an expression with each shared subexpression written
  /// out once. The first time a shared subexpression is printed, it is
  /// followed by " as #N", and every later occurrence prints as "#N".
  ///
  /// Usage, from a node's sharing-aware print method:
  ///
  ///   ExprDag::ToStringContext<ITypedExpr> ctx;
  ///   ctx.refCounts = ExprDag::countReferences(expr);
  ///   ctx.append(expr, out, [&] { /* append expr, its inputs via ctx */ });
  template <typename Node>
  struct ToStringContext : Labels<Node> {
    /// Appends 'node' to 'out': "#N" for a shared node printed before, and
    /// otherwise the text 'appendNode' appends, labeled if 'node' is shared.
    template <typename AppendNode>
    void append(const Node& node, std::string& out, AppendNode&& appendNode) {
      if (const auto label = this->find(node)) {
        out += '#';
        out += std::to_string(*label);
        return;
      }

      appendNode();

      if (const auto label = this->assignIfShared(node)) {
        out += " as #";
        out += std::to_string(*label);
      }
    }
  };

  /// A recursive computation over an expression that computes a shared
  /// subexpression's result once, and every parent gets the same result.
  /// 'compute' receives a node and this memo, and calls the memo on whichever
  /// nodes it needs results for, such as the node's inputs. The memo returns
  /// the remembered result for a node it has seen and calls 'compute'
  /// otherwise.
  ///
  /// The memo identifies a node by its address, and keeps every node it has
  /// seen alive, so no other node can take that address while the memo
  /// exists.
  ///
  /// Usage, a transformation that keeps shared inputs shared:
  ///
  ///   using Memo = ExprDag::Memo<TypedExprPtr, TypedExprPtr>;
  ///   Memo rewrite([](const TypedExprPtr& node, Memo& memo) {
  ///     std::vector<TypedExprPtr> inputs;
  ///     for (const auto& input : node->inputs()) {
  ///       inputs.push_back(memo(input));
  ///     }
  ///     return node->withInputs(std::move(inputs));
  ///   });
  ///   auto result = rewrite(expr);
  template <typename NodePtr, typename Result>
  class Memo {
   public:
    using Compute = std::function<Result(const NodePtr& node, Memo& memo)>;

    explicit Memo(Compute compute) : compute_{std::move(compute)} {}

    Result operator()(const NodePtr& node) {
      if (auto it = results_.find(node.get()); it != results_.end()) {
        return it->second.second;
      }
      auto result = compute_(node, *this);
      results_.emplace(node.get(), std::make_pair(node, result));
      return result;
    }

   private:
    const Compute compute_;

    // The node and its result, by the node's address. Holding the node keeps
    // its address from being reused for another node.
    folly::F14FastMap<
        const typename NodePtr::element_type*,
        std::pair<NodePtr, Result>>
        results_;
  };
};

} // namespace facebook::velox::core
