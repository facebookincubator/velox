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

#include "velox/common/EnumDeclare.h"
#include "velox/core/ExpressionEvaluator.h"
#include "velox/core/Expressions.h"
#include "velox/core/ITypedExpr.h"
#include "velox/type/Filter.h"
#include "velox/type/Subfield.h"

namespace facebook::velox::exec {

/// Converts predicates of a Boolean expression into subfield filters. The
/// predicates recognized depend on the SQL dialect, which names functions
/// differently. The parser for the dialect in use must be registered with
/// registerParser().
class ExprToSubfieldFilterParser {
 public:
  virtual ~ExprToSubfieldFilterParser() = default;

  /// Returns the parser provided to the last 'registerParser' call. Not thread
  /// safe.
  static const std::shared_ptr<ExprToSubfieldFilterParser>& getInstance() {
    VELOX_CHECK_NOT_NULL(
        parser_, "No ExprToSubfieldFilterParser is registered.");
    return parser_;
  }

  /// Registers a parser. Silently overwrites previously registered parser if
  /// any. Not thread safe.
  static void registerParser(
      std::shared_ptr<ExprToSubfieldFilterParser> parser) {
    VELOX_CHECK_NOT_NULL(parser);
    parser_ = std::move(parser);
  }

  /// Returns true if 'call' is the logical negation of its single input.
  virtual bool isNegation(const core::CallTypedExpr& call) const = 0;

  /// Returns 'k' if 'call' is 'rand() < k', which keeps each row with
  /// probability 'k'. 'k' must be a constant; it is clamped to [0, 1].
  /// NULL keeps no rows, so it is 0. NaN is greater than any other value, so it
  /// is 1. Returns std::nullopt for any other call.
  virtual std::optional<double> sampleRate(
      const core::CallTypedExpr& call) const = 0;

  /// Returns the subfield and filter that accept the same rows as 'expr', or as
  /// NOT 'expr' if 'negated' is true. A row is accepted if the expression is
  /// TRUE: NULL and FALSE are rejected. Returns std::nullopt if 'expr' is not a
  /// predicate on a single column or subfield. It is possible that 'expr' can
  /// be represented as subfield filter, but its negation cannot.
  ///
  /// @param evaluator Evaluates the constant operands of a predicate, such as
  /// '21 * 2' in 'a = 21 * 2', to the values the filter compares with.
  virtual std::optional<
      std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
  toSubfieldFilter(
      const core::ITypedExpr& expr,
      core::ExpressionEvaluator* evaluator,
      bool negated) const = 0;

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
  /// @param evaluator Evaluates the constant operands of a predicate, such as
  /// '21 * 2' in 'a = 21 * 2', to the values the filter compares with.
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

 private:
  static std::shared_ptr<ExprToSubfieldFilterParser> parser_;
};

/// Converts the predicates SQL dialects have in common: comparisons of a column
/// or subfield with a constant, also through integral widening casts; between;
/// in, with the values as a constant array or as arguments; null checks; and
/// Boolean columns. Expects comparisons normalized with the constant on the
/// right. A dialect configures it with the names of its functions; it is not
/// registered by default.
class DefaultSubfieldFilterParser : public ExprToSubfieldFilterParser {
 public:
  /// Functions the parser recognizes, with the semantics it assumes. A dialect
  /// maps a function to a kind only if the function has these semantics.
  /// Comparisons, between and in take arguments of the same type and return
  /// NULL if an argument is NULL. For floating point types, they treat NaN as
  /// equal to NaN and greater than any other value.
  enum class FunctionKind {
    /// a = b.
    kEqual,
    /// a <> b.
    kNotEqual,
    /// a < b.
    kLessThan,
    /// a <= b.
    kLessThanOrEqual,
    /// a > b.
    kGreaterThan,
    /// a >= b.
    kGreaterThanOrEqual,
    /// a BETWEEN b AND c, which is b <= a AND a <= c.
    kBetween,
    /// a IN (b, c, ...), with the values as arguments or as a constant ARRAY.
    /// Returns NULL if no value matches and one of the values is NULL.
    kIn,
    /// a IS NULL. Never returns NULL.
    kIsNull,
    /// a IS NOT NULL. Never returns NULL.
    kIsNotNull,
    /// NOT a. Returns NULL if 'a' is NULL.
    kNot,
    /// rand() returns a DOUBLE in [0, 1) chosen uniformly at random, so
    /// rand() < NaN is always true. Calls with arguments are not interpreted.
    kRand,
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(FunctionKind);

  /// @param functions Maps a function name to the function it implements. The
  /// parser does not recognize functions absent from the map.
  explicit DefaultSubfieldFilterParser(
      folly::F14FastMap<std::string, FunctionKind> functions)
      : functions_{std::move(functions)} {}

  bool isNegation(const core::CallTypedExpr& call) const override;

  std::optional<double> sampleRate(
      const core::CallTypedExpr& call) const override;

  std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
  toSubfieldFilter(
      const core::ITypedExpr& expr,
      core::ExpressionEvaluator* evaluator,
      bool negated) const override;

 protected:
  // Converts a column or a field of a struct column into a subfield. Returns
  // std::nullopt if 'field' is neither.
  virtual std::optional<common::Subfield> toSubfield(
      const core::ITypedExpr& field) const;

 private:
  // Returns the subfield and filter that accept the same rows as 'call', or as
  // NOT 'call' if 'negated' is true. Returns std::nullopt if 'call' is not a
  // recognized predicate on a single column or subfield.
  std::optional<std::pair<common::Subfield, std::unique_ptr<common::Filter>>>
  callToSubfieldFilter(
      const core::CallTypedExpr& call,
      core::ExpressionEvaluator* evaluator,
      bool negated) const;

  // Returns the kind of function 'call' calls, or std::nullopt if the parser
  // does not recognize it.
  std::optional<FunctionKind> functionKind(
      const core::CallTypedExpr& call) const;

  // Returns true if 'expr' is a call to a function of 'kind'.
  bool is(const core::ITypedExpr& expr, FunctionKind kind) const;

  // Maps a function name to its kind. Names absent from the map are not
  // recognized.
  folly::F14FastMap<std::string, FunctionKind> functions_;
};

} // namespace facebook::velox::exec

VELOX_EMBEDDED_ENUM_FORMATTER(
    facebook::velox::exec::DefaultSubfieldFilterParser,
    FunctionKind);
