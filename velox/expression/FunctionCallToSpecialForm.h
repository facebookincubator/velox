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

#include "velox/common/base/Exceptions.h"
#include "velox/expression/Expr.h"
#include "velox/expression/FunctionMetadata.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/type/Type.h"
#include "velox/type/TypeCoercer.h"

namespace facebook::velox::exec {
/// Compiles calls to a function name into a special form. The form resolves
/// the result type, builds the expression and, through metadata(), describes
/// the call to planners. Through signatures(), it lists the signatures it
/// accepts. Register one with registerFunctionCallToSpecialForm.
class FunctionCallToSpecialForm {
 public:
  virtual ~FunctionCallToSpecialForm() {}

  /// Returns the output Type of the SpecialForm given the input argument Types.
  /// Throws if the input Types do not match what's expected for the SpecialForm
  /// or if the SpecialForm cannot infer the return Type based on the input
  /// arguments, e.g. Try.
  virtual TypePtr resolveType(const std::vector<TypePtr>& argTypes) = 0;

  /// Like 'resolveType', but with support for applying type conversions if a
  /// special form signature doesn't match 'argTypes' exactly. Support varies
  /// from special form to special form. By default, no coersions are attempted.
  virtual TypePtr resolveTypeWithCoercions(
      const std::vector<TypePtr>& argTypes,
      [[maybe_unused]] std::vector<TypePtr>& coercions,
      [[maybe_unused]] const TypeCoercer& coercer) {
    coercions.clear();
    coercions.resize(argTypes.size());
    return resolveType(argTypes);
  }

  /// Given the output Type, the child expresssions, and whether or not to track
  /// CPU usage, returns the SpecialForm.
  virtual ExprPtr constructSpecialForm(
      const TypePtr& type,
      std::vector<ExprPtr>&& compiledChildren,
      bool trackCpuUsage,
      const core::QueryConfig& config) = 0;

  /// Returns the properties of a call to this form as a whole.
  /// velox::isDeterministic and velox::isDefaultNullBehavior report them for
  /// the form's name.
#ifdef VELOX_ENABLE_BACKWARD_COMPATIBILITY
  // Remove once Prestissimo's test AtTimezoneSpecialForm implements
  // metadata().
  virtual VectorFunctionMetadata metadata() const {
    VELOX_FAIL("Special form does not implement metadata()");
  }
#else
  virtual VectorFunctionMetadata metadata() const = 0;
#endif

  /// Returns the signatures this form accepts without coercions, with result
  /// types as this form resolves them. The list may be a subset of the calls
  /// the form accepts. It is empty when no finite list of signatures covers the
  /// calls, as for switch or cast. Valid for the lifetime of the form.
#ifdef VELOX_ENABLE_BACKWARD_COMPATIBILITY
  // Remove once Prestissimo's test AtTimezoneSpecialForm implements
  // signatures().
  virtual const std::vector<FunctionSignaturePtr>& signatures() const {
    VELOX_FAIL("Special form does not implement signatures()");
  }
#else
  virtual const std::vector<FunctionSignaturePtr>& signatures() const = 0;
#endif

 protected:
  // Returns an empty list, for signatures() of forms that no finite list of
  // signatures covers.
  static const std::vector<FunctionSignaturePtr>& noSignatures();
};

/// Returns the output Type of the SpecialForm associated with the functionName
/// given the input argument Types. If functionName is not the name of a known
/// SpecialForm, returns nullptr. Note that some SpecialForms may throw on
/// invalid arguments or if they don't support type resolution, e.g. Try.
TypePtr resolveTypeForSpecialForm(
    const std::string& functionName,
    const std::vector<TypePtr>& argTypes);

TypePtr resolveTypeForSpecialFormWithCoercions(
    const std::string& functionName,
    const std::vector<TypePtr>& argTypes,
    std::vector<TypePtr>& coercions,
    const TypeCoercer& coercer);

/// Returns the SpeicalForm associated with the functionName.  If functionName
/// is not the name of a known SpecialForm, returns nulltpr.
ExprPtr constructSpecialForm(
    const std::string& functionName,
    const TypePtr& type,
    std::vector<ExprPtr>&& compiledChildren,
    bool trackCpuUsage,
    const core::QueryConfig& config);

/// Returns true iff a FunctionCallToSpeicalForm object has been registered for
/// the given functionName.
bool isFunctionCallToSpecialFormRegistered(const std::string& functionName);
} // namespace facebook::velox::exec
