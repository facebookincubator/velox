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

#include "velox/functions/axiom/Register.h"

#include <algorithm>

#include "velox/common/base/CheckedArithmetic.h"
#include "velox/functions/Macros.h"
#include "velox/functions/Registerer.h"

namespace facebook::velox::functions::axiom {
namespace {

template <typename TExec>
struct BigintAddFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void call(int64_t& out, int64_t a, int64_t b) {
    out = checkedPlus(a, b);
  }
};

template <typename TExec>
struct ArrayAppendFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool callNullable(
      out_type<Array<Generic<T1>>>& out,
      const arg_type<Array<Generic<T1>>>* array,
      const arg_type<Generic<T1>>* element) {
    if (array == nullptr) {
      return false;
    }
    out.reserve(array->size() + 1);
    out.add_items(*array);
    element != nullptr ? out.push_back(*element) : out.add_null();
    return true;
  }
};

template <typename TExec>
struct ArrayPrependFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool callNullable(
      out_type<Array<Generic<T1>>>& out,
      const arg_type<Generic<T1>>* element,
      const arg_type<Array<Generic<T1>>>* array) {
    if (array == nullptr) {
      return false;
    }
    out.reserve(array->size() + 1);
    element != nullptr ? out.push_back(*element) : out.add_null();
    out.add_items(*array);
    return true;
  }
};

// True if 'entry' and 'element' are both NULL, or equal. NULL compares as a
// value, also in ROW fields and nested arrays.
template <typename TEntry, typename TElement>
bool equalNullAsValue(const TEntry& entry, const TElement* element) {
  if (!entry.has_value() || element == nullptr) {
    return !entry.has_value() && element == nullptr;
  }
  return entry.value().compare(
             *element,
             CompareFlags::equality(
                 CompareFlags::NullHandlingMode::kNullAsValue)) == 0;
}

// True if an entry of 'array' and 'element' are both NULL, or equal.
template <typename TArray, typename TElement>
bool containsNullAsValue(const TArray& array, const TElement* element) {
  return std::any_of(array.begin(), array.end(), [&](const auto& entry) {
    return equalNullAsValue(entry, element);
  });
}

template <typename TExec>
struct ArrayContainsFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool callNullable(
      bool& out,
      const arg_type<Array<Generic<T1>>>* array,
      const arg_type<Generic<T1>>* element) {
    if (array == nullptr) {
      return false;
    }
    out = containsNullAsValue(*array, element);
    return true;
  }
};

template <typename TExec>
struct ArraysOverlapFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool callNullable(
      bool& out,
      const arg_type<Array<Generic<T1>>>* left,
      const arg_type<Array<Generic<T1>>>* right) {
    if (left == nullptr || right == nullptr) {
      return false;
    }
    out = std::any_of(right->begin(), right->end(), [&](const auto& entry) {
      if (!entry.has_value()) {
        return containsNullAsValue(
            *left, static_cast<const arg_type<Generic<T1>>*>(nullptr));
      }
      const auto element = entry.value();
      return containsNullAsValue(*left, &element);
    });
    return true;
  }
};

} // namespace

void registerFunctions(std::string_view prefix) {
  const std::string name(prefix);
  registerFunction<BigintAddFunction, int64_t, int64_t, int64_t>(
      {name + "bigint_add"});
  registerFunction<
      ArrayAppendFunction,
      Array<Generic<T1>>,
      Array<Generic<T1>>,
      Generic<T1>>({name + "array_append"});
  registerFunction<
      ArrayPrependFunction,
      Array<Generic<T1>>,
      Generic<T1>,
      Array<Generic<T1>>>({name + "array_prepend"});
  registerFunction<
      ArrayContainsFunction,
      bool,
      Array<Generic<T1>>,
      Generic<T1>>({name + "array_contains"});
  registerFunction<
      ArraysOverlapFunction,
      bool,
      Array<Generic<T1>>,
      Array<Generic<T1>>>({name + "arrays_overlap"});
}

} // namespace facebook::velox::functions::axiom
