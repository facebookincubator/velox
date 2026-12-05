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

#include "velox/expression/CaseExprBase.h"
#include "velox/expression/FunctionCallToSpecialForm.h"

namespace facebook::velox::exec {

/// CASE expression:
///
/// case
///  when condition then result
///  [when ...]
///  [else result]
/// end
///
/// Evaluates each boolean condition from left to right until one is true and
/// returns the matching result. If no conditions are true, the result from the
/// ELSE clause is returned if it exists, otherwise null is returned.
///
/// IF expression can be represented as a CASE expression with a single
/// condition.
class SwitchExpr : public CaseExprBase {
 public:
  /// Inputs are concatenated conditions and results with an optional "else" at
  /// the end, e.g. {condition1, result1, condition2, result2,..else}
  SwitchExpr(
      TypePtr type,
      const std::vector<ExprPtr>& inputs,
      bool inputsSupportFlatNoNullsFastPath);

 private:
  void evalCondition(
      size_t index,
      const SelectivityVector& rows,
      const VectorPtr& subject,
      EvalCtx& context,
      VectorPtr& result) override;
};

class SwitchCallToSpecialForm : public FunctionCallToSpecialForm {
 public:
  /// Returns the type of the 2nd argument. Throws if types of even arguments
  /// (conditions) are not BOOLEAN or if types of odd arguments (then and else
  /// branches) don't match.
  TypePtr resolveType(const std::vector<TypePtr>& argTypes) override;

  /// Supports coercions for odd arguments (then and else branches).
  TypePtr resolveTypeWithCoercions(
      const std::vector<TypePtr>& argTypes,
      std::vector<TypePtr>& coercions,
      const TypeCoercer& coercer) override;

  ExprPtr constructSpecialForm(
      const TypePtr& type,
      std::vector<ExprPtr>&& compiledChildren,
      bool trackCpuUsage,
      const core::QueryConfig& config) override;

  VectorFunctionMetadata metadata() const override {
    return VectorFunctionMetadataBuilder().defaultNullBehavior(false).build();
  }

  /// A signature cannot repeat condition/value pairs.
  const std::vector<FunctionSignaturePtr>& signatures() const override {
    return noSignatures();
  }
};

class IfCallToSpecialForm : public SwitchCallToSpecialForm {
 public:
  /// Returns the type of the 2nd argument. Throws if number of arguments is not
  /// 3 or types, type of 1st argument (condition) is not BOOLEAN, or types of
  /// 2nd (then) and 3rd (else) arguments don't match.
  TypePtr resolveType(const std::vector<TypePtr>& argTypes) override;

  /// Supports coercions for 2nd and 3rd arguments (then and else branches).
  TypePtr resolveTypeWithCoercions(
      const std::vector<TypePtr>& argTypes,
      std::vector<TypePtr>& coercions,
      const TypeCoercer& coercer) override;

  /// Returns the signatures for a boolean condition, a 'then' value and an
  /// optional 'else' value of the same type.
  const std::vector<FunctionSignaturePtr>& signatures() const override;
};

} // namespace facebook::velox::exec
