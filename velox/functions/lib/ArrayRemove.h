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

#include <optional>
#include <type_traits>
#include <vector>

#include "velox/common/base/CompareFlags.h"
#include "velox/expression/ComplexViewTypes.h"
#include "velox/functions/Macros.h"
#include "velox/type/FloatingPointUtil.h"

namespace facebook::velox::functions {

/// DEFINITION:
/// array_remove(array(E), element) -> array(E)
///
/// Removes all elements that equal 'element' from the array and keeps NULL
/// elements. If 'throwOnNestedNull' is true, throws when NULLs nested in
/// complex-type elements make a comparison indeterminate, e.g. comparing
/// ARRAY[1, NULL] with ARRAY[1, NULL]. Otherwise, compares nested NULLs as
/// values, i.e. NULL equals NULL.
template <typename T, bool throwOnNestedNull>
struct ArrayRemoveFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  // Fast path for primitives.
  template <typename Out, typename In, typename E>
  void call(Out& out, const In& inputArray, E element) {
    for (const auto& item : inputArray) {
      if (item.has_value()) {
        if constexpr (std::is_floating_point_v<E>) {
          if (!util::floating_point::NaNAwareEquals<E>{}(
                  element, item.value())) {
            out.push_back(item.value());
          }
        } else {
          if (element != item.value()) {
            out.push_back(item.value());
          }
        }
      } else {
        out.add_null();
      }
    }
  }

  // Generic implementation.
  void call(
      out_type<Array<Generic<T1>>>& out,
      const arg_type<Array<Generic<T1>>>& array,
      const arg_type<Generic<T1>>& element) {
    callGeneric(out, array, element);
  }

  // Generic implementation for registrations that require orderable elements.
  void call(
      out_type<Array<Orderable<T1>>>& out,
      const arg_type<Array<Orderable<T1>>>& array,
      const arg_type<Orderable<T1>>& element) {
    callGeneric(out, array, element);
  }

 private:
  template <typename Out, typename In>
  static void
  callGeneric(Out& out, const In& array, const exec::GenericView& element) {
    static constexpr CompareFlags kFlags = CompareFlags::equality(
        throwOnNestedNull ? CompareFlags::NullHandlingMode::kNullAsIndeterminate
                          : CompareFlags::NullHandlingMode::kNullAsValue);
    std::vector<std::optional<exec::GenericView>> toCopyItems;
    for (const auto& item : array) {
      if (!item.has_value()) {
        toCopyItems.push_back(std::nullopt);
        continue;
      }

      auto result = element.compare(item.value(), kFlags);
      VELOX_USER_CHECK(
          result.has_value(),
          "array_remove does not support arrays with elements that are null or contain null");
      if (result.value()) {
        toCopyItems.push_back(item.value());
      }
    }

    for (const auto& item : toCopyItems) {
      out.push_back(item);
    }
  }
};

/// Removes all strings that equal 'element' from the array without copying
/// the kept strings. Keeps NULL elements.
template <typename T>
struct ArrayRemoveFunctionString {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  static constexpr int32_t reuse_strings_from_arg = 0;

  // String version that avoids copy of strings.
  void call(
      out_type<Array<Varchar>>& out,
      const arg_type<Array<Varchar>>& inputArray,
      const arg_type<Varchar>& element) {
    for (const auto& item : inputArray) {
      if (item.has_value()) {
        auto result = element.compare(item.value());
        if (result) {
          out.add_item().setNoCopy(item.value());
        }
      } else {
        out.add_null();
      }
    }
  }
};

} // namespace facebook::velox::functions
