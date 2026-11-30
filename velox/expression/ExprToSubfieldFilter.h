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

#include <span>

#include "velox/core/ExpressionEvaluator.h"
#include "velox/core/Expressions.h"
#include "velox/core/ITypedExpr.h"
#include "velox/type/Filter.h"
#include "velox/type/Subfield.h"

namespace facebook::velox::exec {

/// Language-specific translator of generic expressions into subfield filters.
/// Default language is Presto. A different language can be supported by
/// registering language-specific implementation using 'registerParser' API.
class ExprToSubfieldFilterParser {
 public:
  virtual ~ExprToSubfieldFilterParser() = default;

  /// Returns a parser provided to an earlier 'registerParser' call. Not thread
  /// safe.
  static const std::shared_ptr<ExprToSubfieldFilterParser>& getInstance() {
    VELOX_CHECK_NOT_NULL(parser_, "Parser is not registered");
    return parser_;
  }

  /// Registers a parser. Silently overwrites previously registered parser if
  /// any. Not thread safe.
  static void registerParser(
      std::shared_ptr<ExprToSubfieldFilterParser> parser) {
    VELOX_CHECK_NOT_NULL(parser);
    parser_ = std::move(parser);
  }

  /// Analyzes a leaf expression to determine if it can be expressed as a
  /// subfield filter. Supports Boolean field references in addition to the
  /// calls handled by leafCallToSubfieldFilter().
  std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
  leafToSubfieldFilter(
      const core::ITypedExpr& expr,
      core::ExpressionEvaluator* evaluator,
      bool negated = false);

  /// Given a boolean expression, breaks it up into conjuncts and sorts these
  /// into single-column comparisons with constants (filters), rand() <
  /// sampleRate, and the rest (return value).
  ///
  /// Multiple rand() < K conjuncts are combined into a single sampleRate by
  /// multiplying individual sample rates. rand() < 0.1 and rand() < 0.2
  /// produces sampleRate = 0.02.
  ///
  /// Multiple single-column comparisons with constants that reference the same
  /// column or subfield are combined into a single filter. Pre-existing entries
  /// in 'filters' are preserved and combined with the ones extracted from the
  /// 'expr'.
  ///
  /// NOT(x OR y) is converted to (NOT x) AND (NOT y).
  ///
  /// @param expr Boolean expression to break up.
  /// @param evaluator Expression evaluator to use.
  /// @param filters Mapping from a column or a subfield to comparison with
  /// constant.
  /// @param sampleRate Sample rate extracted from rand() < sampleRate
  /// conjuncts.
  /// @return Expression with filters and rand() < sampleRate conjuncts removed.
  ///
  /// Examples:
  ///   expr := a = 1 AND b > 0
  ///   filters := {a: eq(1), b: gt(0)}
  ///   sampleRate left unmodified
  ///   return value is nullptr
  ///
  ///   expr: not (a > 0 or b > 10)
  ///   filters := {a: le(0), b: le(10)}
  ///   sampleRate left unmodified
  ///   return value is nullptr
  ///
  ///   expr := a > 0 AND a < b AND rand() < 0.1
  ///   filters := {a: gt(0)}
  ///   sampleRate := 0.1
  ///   return value is a < b
  ///
  /// A null 'expr' returns nullptr. Uses the registered parser.
  static core::TypedExprPtr extractFilters(
      const core::TypedExprPtr& expr,
      core::ExpressionEvaluator* evaluator,
      common::SubfieldFilters& filters,
      double& sampleRate);

  /// Analyzes 'call' expression to determine if it can be expressed as a
  /// subfield filter. Returns the subfield and filter if so. Otherwise, returns
  /// std::nullopt. If 'negated' is true, considers the negation of 'call'
  /// expressions (not(call)). It is possible that 'call' expression can be
  /// represented as subfield filter, but its negation cannot.
  virtual std::optional<
      std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
  leafCallToSubfieldFilter(
      const core::CallTypedExpr& call,
      core::ExpressionEvaluator* evaluator,
      bool negated = false) = 0;

 protected:
  // Converts an expression into a subfield. Returns false if the expression
  // is not a valid field expression.
  static bool toSubfield(
      const core::ITypedExpr* field,
      common::Subfield& subfield);

  // Creates a non-equal subfield filter against the given constant.
  static std::unique_ptr<common::Filter> makeNotEqualFilter(
      const core::TypedExprPtr& valueExpr,
      core::ExpressionEvaluator* evaluator);

  // Creates an equal subfield filter against the given constant.
  static std::unique_ptr<common::Filter> makeEqualFilter(
      const core::TypedExprPtr& valueExpr,
      core::ExpressionEvaluator* evaluator);

  // Creates a greater-than subfield filter against the given constant.
  static std::unique_ptr<common::Filter> makeGreaterThanFilter(
      const core::TypedExprPtr& lowerExpr,
      core::ExpressionEvaluator* evaluator);

  // Creates a less-than subfield filter against the given constant.
  static std::unique_ptr<common::Filter> makeLessThanFilter(
      const core::TypedExprPtr& upperExpr,
      core::ExpressionEvaluator* evaluator);

  // Creates a less-than-or-equal subfield filter against the given constant.
  static std::unique_ptr<common::Filter> makeLessThanOrEqualFilter(
      const core::TypedExprPtr& upperExpr,
      core::ExpressionEvaluator* evaluator);

  // Creates a greater-than-or-equal subfield filter against the given constant.
  static std::unique_ptr<common::Filter> makeGreaterThanOrEqualFilter(
      const core::TypedExprPtr& lowerExpr,
      core::ExpressionEvaluator* evaluator);

  // Creates an in subfield filter against the given vector.
  static std::unique_ptr<common::Filter> makeInFilter(
      const core::TypedExprPtr& expr,
      core::ExpressionEvaluator* evaluator,
      bool negated);

  // Creates an in subfield filter from the varargs form
  // `in(col, a, b, c, ...)` where 'valueExprs' are the list elements (each a
  // constant of the column type). Counterpart to makeInFilter, which handles
  // the `in(col, <constant array>)` form. Returns nullptr if an element is not
  // constant-foldable. The caller guarantees the element type has a subfield
  // IN filter.
  static std::unique_ptr<common::Filter> makeVarargsInFilter(
      std::span<const core::TypedExprPtr> valueExprs,
      core::ExpressionEvaluator* evaluator,
      bool negated);

  // Creates a between subfield filter against the given lower and upper
  // bounds.
  static std::unique_ptr<common::Filter> makeBetweenFilter(
      const core::TypedExprPtr& lowerExpr,
      const core::TypedExprPtr& upperExpr,
      core::ExpressionEvaluator* evaluator,
      bool negated);

 private:
  // Singleton parser instance.
  static std::shared_ptr<ExprToSubfieldFilterParser> parser_;
};

// Parser for Presto expressions.
class PrestoExprToSubfieldFilterParser : public ExprToSubfieldFilterParser {
 public:
  std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
  leafCallToSubfieldFilter(
      const core::CallTypedExpr& call,
      core::ExpressionEvaluator* evaluator,
      bool negated = false) override;
};

} // namespace facebook::velox::exec
