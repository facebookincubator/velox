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

#include <memory>
#include <optional>

#include "velox/expression/VectorFunction.h"
#include "velox/functions/Udf.h"

namespace facebook::velox::functions::sparksql {

/// Spark's least and greatest have two implementations, registered under the
/// same names. makeLeast and makeGreatest build vector functions for the
/// scalar types below. ComplexTypeLeastGreatestFunction is a simple function
/// for arrays, structs and the other orderable types, such as intervals. A
/// call resolves to the vector function when one of its signatures matches,
/// and to the simple function otherwise.
///
/// The vector functions support these types:
/// BOOLEAN
/// TINYINT
/// SMALLINT
/// INTEGER
/// BIGINT
/// REAL
/// DOUBLE
/// VARCHAR
/// VARBINARY
/// TIMESTAMP
/// TIMESTAMP_UTC
/// DATE
/// DECIMAL

/// Special cases:
/// NaN in Spark is handled differently from standard floating point semantics.
/// It is considered larger than any other numeric values. So Least/Greatest
/// functions implement this order:
/// -Inf < Inf < NaN

std::shared_ptr<exec::VectorFunction> makeLeast(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config);

std::vector<std::shared_ptr<exec::FunctionSignature>> leastSignatures();

std::shared_ptr<exec::VectorFunction> makeGreatest(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config);

std::vector<std::shared_ptr<exec::FunctionSignature>> greatestSignatures();

/// Least (or, without 'kLeast', greatest) of arrays, structs and the other
/// orderable types the vector functions don't take, by Spark's ordering:
/// element by element or field by field, a null element or field smaller than
/// any non-null one, and an array smaller than a longer one it is a prefix of.
/// Null arguments are skipped; the result is null when every argument is
/// null.
template <typename TExec, bool kLeast>
struct ComplexTypeLeastGreatestFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool callNullable(
      out_type<Orderable<T1>>& out,
      const arg_type<Orderable<T1>>* first,
      const arg_type<Orderable<T1>>* second,
      const arg_type<Variadic<Orderable<T1>>>* rest) {
    std::optional<exec::GenericView> best;
    const auto consider = [&](const exec::GenericView& value) {
      static constexpr CompareFlags kFlags = {
          .nullHandlingMode = CompareFlags::NullHandlingMode::kNullAsValue};
      if (best.has_value()) {
        const auto comparison = value.compare(*best, kFlags).value();
        if (kLeast ? comparison >= 0 : comparison <= 0) {
          return;
        }
      }
      best.emplace(value);
    };
    if (first != nullptr) {
      consider(*first);
    }
    if (second != nullptr) {
      consider(*second);
    }
    for (const auto& value : *rest) {
      if (value.has_value()) {
        consider(value.value());
      }
    }
    if (!best.has_value()) {
      return false;
    }
    out.copy_from(*best);
    return true;
  }
};

template <typename TExec>
using ComplexTypeLeastFunction = ComplexTypeLeastGreatestFunction<TExec, true>;

template <typename TExec>
using ComplexTypeGreatestFunction =
    ComplexTypeLeastGreatestFunction<TExec, false>;

} // namespace facebook::velox::functions::sparksql
