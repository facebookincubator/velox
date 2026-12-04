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

#include <atomic>
#include "velox/core/ExprDag.h"

#include <folly/container/F14Map.h>

#include "velox/type/Type.h"

namespace facebook::velox::core {

enum class ExprKind : int32_t {
  kInput = 0,
  kFieldAccess = 1,
  kDereference = 2,
  kCall = 3,
  kCast = 5,
  kConstant = 6,
  kConcat = 7,
  kLambda = 8,
  kNullIf = 9,
};

VELOX_DECLARE_ENUM_NAME(ExprKind);

class ITypedExpr;
class ITypedExprVisitor;
class ITypedExprVisitorContext;

using TypedExprPtr = std::shared_ptr<const ITypedExpr>;

struct ITypedExprHasher {
  size_t operator()(const ITypedExpr* expr) const;
};

struct ITypedExprComparer {
  bool operator()(const ITypedExpr* lhs, const ITypedExpr* rhs) const;
};

/// State for printing an expression with each shared subexpression written
/// out once. See ExprDag::ToStringContext.
using ExprToStringContext = ExprDag::ToStringContext<ITypedExpr>;

/// Strongly-typed expression, e.g. literal, function call, etc.
class ITypedExpr : public ISerializable {
 public:
  ITypedExpr(ExprKind kind, TypePtr type)
      : kind_{kind}, type_{std::move(type)}, inputs_{} {}

  ITypedExpr(ExprKind kind, TypePtr type, std::vector<TypedExprPtr> inputs)
      : kind_{kind}, type_{std::move(type)}, inputs_{std::move(inputs)} {}

  // A copy keeps the stored hash, since it describes the same tree. Defined
  // explicitly because std::atomic is not copyable.
  ITypedExpr(const ITypedExpr& other)
      : ISerializable{other},
        kind_{other.kind_},
        type_{other.type_},
        inputs_{other.inputs_},
        hash_{other.hash_.load(std::memory_order_relaxed)} {}

  // The members are const, so a move would copy them. Subclasses' moves fall
  // back to their copy constructors.
  ITypedExpr(ITypedExpr&&) = delete;

  // Expressions are immutable.
  ITypedExpr& operator=(const ITypedExpr&) = delete;
  ITypedExpr& operator=(ITypedExpr&&) = delete;

  virtual ~ITypedExpr() = default;

  ExprKind kind() const {
    return kind_;
  }

  const TypePtr& type() const {
    return type_;
  }

  const std::vector<TypedExprPtr>& inputs() const {
    return inputs_;
  }

  bool isInputKind() const {
    return kind_ == ExprKind::kInput;
  }

  bool isFieldAccessKind() const {
    return kind_ == ExprKind::kFieldAccess;
  }

  bool isDereferenceKind() const {
    return kind_ == ExprKind::kDereference;
  }

  bool isCallKind() const {
    return kind_ == ExprKind::kCall;
  }

  bool isCastKind() const {
    return kind_ == ExprKind::kCast;
  }

  bool isConstantKind() const {
    return kind_ == ExprKind::kConstant;
  }

  bool isConcatKind() const {
    return kind_ == ExprKind::kConcat;
  }

  bool isLambdaKind() const {
    return kind_ == ExprKind::kLambda;
  }

  bool isNullIfKind() const {
    return kind_ == ExprKind::kNullIf;
  }

  template <typename T>
  const T* asUnchecked() const {
    return dynamic_cast<const T*>(this);
  }

  /// Returns a copy of this expression with input fields replaced according
  /// to specified 'mapping'. Fields specified in the 'mapping' are replaced
  /// by the corresponding expression in 'mapping'.
  /// Fields not present in 'mapping' are left unmodified.
  ///
  /// Used to bind inputs to lambda functions.
  virtual TypedExprPtr rewriteInputNames(
      const std::unordered_map<std::string, TypedExprPtr>& mapping) const = 0;

  /// Returns a copy of this expression with 'inputs' in place of inputs().
  /// 'inputs' must have as many expressions as inputs(), each of the type of
  /// the input it replaces. A lambda's body is not one of its inputs.
  TypedExprPtr withInputs(std::vector<TypedExprPtr> inputs) const;

  /// Part of the visitor pattern. Calls visitor.vist(*this, context) with the
  /// "right" type of the first argument.
  virtual void accept(
      const ITypedExprVisitor& visitor,
      ITypedExprVisitorContext& context) const = 0;

  virtual std::string toString() const = 0;

  /// Appends this expression to 'out', reusing 'ctx' so that a shared
  /// subexpression is printed once with an "as #N" label and every later
  /// occurrence is printed as just "#N". This prints an expression DAG in
  /// linear size, unlike toString() which expands it as a tree.
  void appendWithSharing(std::string& out, ExprToStringContext& ctx) const;

  /// Returns a hash value for this expression node only, not including inputs.
  /// Implementations must use a stable hash like folly::hasher to ensure
  /// stable hashing across processes and builds.
  virtual size_t localHash() const = 0;

  /// Returns a hash value for the entire expression tree rooted at this node.
  /// The hash is computed by combining localHash() with the type's hash and
  /// the hashes of all input expressions.
  ///
  /// STABILITY GUARANTEE: This hash is stable across different processes,
  /// builds, and machines.
  ///
  /// The hash is computed on first use and stored in the node, which relies on
  /// expressions being immutable. Each node is hashed once, so hashing every
  /// node of a tree costs time linear in its size.
  size_t hash() const {
    // Return the stored hash if a previous call computed it.
    if (const auto cached = hash_.load(std::memory_order_relaxed)) {
      return cached;
    }

    // Combine this node's hash with its inputs' stored hashes. An input row
    // equals any other input row, whatever its type, so its type stays out of
    // its hash.
    size_t hash = isInputKind() ? localHash()
                                : bits::hashMix(type_->hashKind(), localHash());
    for (const auto& input : inputs_) {
      hash = bits::hashMix(hash, input->hash());
    }

    // Store it. Zero marks a hash that is not computed yet, so a hash of zero
    // is stored as one. Threads racing here compute and store the same value.
    hash = hash == 0 ? 1 : hash;
    hash_.store(hash, std::memory_order_relaxed);
    return hash;
  }

  virtual bool operator==(const ITypedExpr& other) const = 0;

  static void registerSerDe();

 protected:
  // Implements withInputs(), which has checked that 'inputs' has as many
  // expressions as inputs().
  virtual TypedExprPtr withInputsImpl(
      std::vector<TypedExprPtr> inputs) const = 0;

  // Appends this node's own textual form to 'out', recursing into inputs via
  // appendWithSharing so that sharing is preserved. The default prints the node
  // via toString() and is used by leaves and by subclasses that do not opt into
  // sharing-aware printing.
  //
  // Invariant: a subclass that recurses into inputs must EITHER leave both this
  // and toString() at their defaults, OR override this AND make toString()
  // return toStringWithSharing() - the two go together. Overriding only
  // toString() to call toStringWithSharing() without also overriding this loops
  // forever (the default appendToString() calls toString() calls
  // toStringWithSharing() calls the default appendToString()).
  virtual void appendToString(std::string& out, ExprToStringContext& ctx) const;

  // Builds a fresh context and prints this expression sharing-aware. Recursive
  // subclasses call this from toString(); see the invariant on
  // appendToString().
  std::string toStringWithSharing() const;

  folly::dynamic serializeBase(std::string_view name) const;

  // Returns true if 'lhs' and 'rhs' are equal. Returns true right away for the
  // same node, so a subexpression shared by both sides is compared once, not
  // once per path to it.
  static bool equal(const TypedExprPtr& lhs, const TypedExprPtr& rhs);

  // Returns true if the inputs of this expression and 'other' are pairwise
  // equal, compared with equal().
  bool equalInputs(const ITypedExpr& other) const;

  std::vector<TypedExprPtr> rewriteInputsRecursive(
      const std::unordered_map<std::string, TypedExprPtr>& mapping) const {
    std::vector<TypedExprPtr> newInputs;
    newInputs.reserve(inputs().size());
    for (const auto& input : inputs()) {
      newInputs.emplace_back(input->rewriteInputNames(mapping));
    }
    return newInputs;
  }

 private:
  const ExprKind kind_;
  const TypePtr type_;
  const std::vector<TypedExprPtr> inputs_;
  // Hash of the tree rooted at this node, or 0 until hash() computes it.
  mutable std::atomic<size_t> hash_{0};
};

} // namespace facebook::velox::core
