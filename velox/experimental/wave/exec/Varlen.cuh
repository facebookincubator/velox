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

#include "velox/experimental/wave/common/StringView.h"
#include "velox/experimental/wave/exec/ErrorCode.h"
#include "velox/experimental/wave/vector/Operand.h"

/// Device side representation of variable length values in generated
/// kernels: strings, arrays and maps as register values (views), loading and
/// storing them from/to Operands, and allocation of variable length results.
namespace facebook::velox::wave {

__device__ inline StringView makeStringView(const char* data, int32_t size) {
  StringView string;
  string.init(data, size);
  return string;
}

/// Returns the operand with the elements of 'row' of the array or map
/// operand 'op'.
__device__ inline const Operand* elementsOf(const Operand* op, int32_t row) {
  if (op->childOverride) {
    if (auto* override = op->childOverride[row]) {
      return override;
    }
  }
  return op->children;
}

template <typename T>
struct ValueAt {
  __device__ static T get(const Operand* op, int32_t row) {
    return reinterpret_cast<const T*>(op->base)[row];
  }
};

/// An array value in a register. The elements are 'size' consecutive values
/// of 'elements' starting at 'offset'.
template <typename T>
struct ArrayView {
  const Operand* elements;
  int32_t offset;
  int32_t size;

  __device__ T operator[](int32_t i) const {
    return ValueAt<T>::get(elements, offset + i);
  }

  __device__ bool isNullAt(int32_t i) const {
    return elements->nulls && elements->nulls[offset + i] == kNull;
  }
};

/// A map value in a register. 'keys' is followed by the values operand.
template <typename K, typename V>
struct MapView {
  const Operand* keys;
  int32_t offset;
  int32_t size;

  __device__ K keyAt(int32_t i) const {
    return ValueAt<K>::get(keys, offset + i);
  }

  __device__ V valueAt(int32_t i) const {
    return ValueAt<V>::get(keys + 1, offset + i);
  }

  __device__ bool isValueNullAt(int32_t i) const {
    return keys[1].nulls && keys[1].nulls[offset + i] == kNull;
  }
};

template <typename T>
struct ValueAt<ArrayView<T>> {
  __device__ static ArrayView<T> get(const Operand* op, int32_t row) {
    return ArrayView<T>{
        elementsOf(op, row),
        reinterpret_cast<const int32_t*>(op->base)[row],
        op->sizes[row]};
  }
};

template <typename K, typename V>
struct ValueAt<MapView<K, V>> {
  __device__ static MapView<K, V> get(const Operand* op, int32_t row) {
    return MapView<K, V>{
        elementsOf(op, row),
        reinterpret_cast<const int32_t*>(op->base)[row],
        op->sizes[row]};
  }
};

template <typename T>
struct StoreAt {
  __device__ static void put(Operand* op, int32_t row, const T& value) {
    reinterpret_cast<T*>(op->base)[row] = value;
  }
};

template <typename T>
struct StoreAt<ArrayView<T>> {
  __device__ static void
  put(Operand* op, int32_t row, const ArrayView<T>& value) {
    reinterpret_cast<int32_t*>(op->base)[row] = value.offset;
    op->sizes[row] = value.size;
    op->childOverride[row] = const_cast<Operand*>(value.elements);
  }
};

template <typename K, typename V>
struct StoreAt<MapView<K, V>> {
  __device__ static void
  put(Operand* op, int32_t row, const MapView<K, V>& value) {
    reinterpret_cast<int32_t*>(op->base)[row] = value.offset;
    op->sizes[row] = value.size;
    op->childOverride[row] = const_cast<Operand*>(value.keys);
  }
};

/// A struct value in a register: row 'row' of the field operands 'fields'.
/// 'Fields' are the device types of the fields.
template <typename... Fields>
struct RowView {
  const Operand* fields;
  int32_t row;
};

template <typename... Fields>
struct ValueAt<RowView<Fields...>> {
  __device__ static RowView<Fields...> get(const Operand* op, int32_t row) {
    return RowView<Fields...>{op->children, row};
  }
};

/// Copies the null flag and the value of row 'fromRow' of 'from' to row
/// 'toRow' of 'to'. Values below the copied level are referenced, not copied:
/// an array keeps pointing to the elements of 'from'.
template <typename T>
struct CopyValue {
  __device__ static void
  copy(const Operand* from, int32_t fromRow, Operand* to, int32_t toRow) {
    const bool isNull = from->nulls && from->nulls[fromRow] == kNull;
    if (to->nulls) {
      to->nulls[toRow] = isNull ? kNull : kNotNull;
    }
    if (!isNull) {
      StoreAt<T>::put(to, toRow, ValueAt<T>::get(from, fromRow));
    }
  }
};

// Copies fields 'I' and up of a struct.
template <int32_t I, typename... Fields>
struct CopyFields {
  __device__ static void
  copy(const Operand* /*from*/, int32_t, Operand* /*to*/, int32_t) {}
};

template <int32_t I, typename First, typename... Rest>
struct CopyFields<I, First, Rest...> {
  __device__ static void
  copy(const Operand* from, int32_t fromRow, Operand* to, int32_t toRow) {
    CopyValue<First>::copy(from + I, fromRow, to + I, toRow);
    CopyFields<I + 1, Rest...>::copy(from, fromRow, to, toRow);
  }
};

template <typename... Fields>
struct StoreAt<RowView<Fields...>> {
  __device__ static void
  put(Operand* op, int32_t row, const RowView<Fields...>& value) {
    CopyFields<0, Fields...>::copy(value.fields, value.row, op->children, row);
  }
};

/// Returns the index in 'op' of result row 'row', following the wrap of the
/// row's block, if any.
__device__ inline int32_t operandRow(const Operand* op, int32_t row) {
  if (op->indices) {
    if (auto* indices = op->indices[row / kBlockSize]) {
      return indices[row & (kBlockSize - 1)];
    }
    return row;
  }
  return row & op->indexMask;
}

/// Loads the value of 'opIdx' for result row 'row'. Used by kernels that do
/// not have one thread per row.
template <typename T>
__device__ inline T
loadRow(Operand** operands, OperandIndex opIdx, int32_t row) {
  auto* op = operands[opIdx];
  return ValueAt<T>::get(op, operandRow(op, row));
}

/// Returns true if 'opIdx' is null for result row 'row'. Used by kernels that
/// do not have one thread per row.
__device__ inline bool
loadRowNull(Operand** operands, OperandIndex opIdx, int32_t row) {
  auto* op = operands[opIdx];
  return op->nulls && op->nulls[operandRow(op, row)] == kNull;
}

/// Context passed to variable length functions that allocate or may give up
/// on a large input.
struct VarlenContext {
  // The result operand. Its 'varlen' has the allocator.
  Operand* result;
  // Row of the result.
  int32_t row;
  // Inputs with more elements (bytes for strings) are not processed by one
  // thread.
  int32_t maxElements;
  ErrorCode* laneStatus;
  // True if errors are deferred, see setError(). Errors of the parallel
  // kernel then mark the row kGiveUpError instead of failing the query.
  bool deferErrors{false};
  // Allocator for a call in a lambda body, see LambdaGen.cpp. 'result' is
  // then nullptr and a failed allocation only sets 'laneStatus'.
  VarlenAllocator* bodyAllocator{nullptr};

  __device__ VarlenAllocator* allocator() const {
    return bodyAllocator ? bodyAllocator : result->varlen;
  }
};

/// Returns the start of a range of 'units' units in the current installment
/// of 'allocator'. Returns -1 and records the need for more space if the range
/// does not fit.
__device__ inline int64_t varlenBump(
    VarlenAllocator* allocator,
    int32_t units) {
  const int64_t start =
      atomicAdd(&allocator->fill, static_cast<unsigned long long>(units));
  if (start + units > allocator->capacity) {
    atomicAdd(&allocator->unitsNeeded, static_cast<unsigned long long>(units));
    atomicAdd(&allocator->numNoSpace, 1);
    return -1;
  }
  return start;
}

/// Sets the lane off with a no-space retry state.
__device__ inline void varlenNoSpace(VarlenContext& context) {
  if (context.result) {
    context.result->varlen->rowState[context.row] =
        static_cast<uint8_t>(VarlenRowState::kNoSpace);
  }
  *context.laneStatus = ErrorCode::kInsufficientMemory;
}

/// Returns true and sets the lane off with a give up state if 'work' is too
/// much for one thread. 'work' is the number of elements times the cost of
/// an element, see ElementCost and DeepWork.
__device__ inline bool varlenGiveUp(VarlenContext& context, int64_t work) {
  if (work <= context.maxElements) {
    return false;
  }
  auto* allocator = context.result->varlen;
  allocator->rowState[context.row] =
      static_cast<uint8_t>(VarlenRowState::kGiveUp);
  auto idx = atomicAdd(&allocator->numGiveUp, 1);
  allocator->giveUpRows[idx] = context.row;
  allocator->giveUpWork[idx] =
      static_cast<int32_t>(work < 0x7fffffff ? work : 0x7fffffff);
  atomicAdd(&allocator->giveUpElements, static_cast<unsigned long long>(work));
  *context.laneStatus = ErrorCode::kInsufficientMemory;
  return true;
}

/// Returns the key of an error of 'row' with 'messageEnum'. Of many errors,
/// the one with the largest key is reported: the one of the lowest row.
inline __device__ unsigned long long errorKey(
    int32_t row,
    int32_t messageEnum) {
  return (static_cast<unsigned long long>(0x7fffffff - row) << 32) |
      static_cast<uint32_t>(messageEnum);
}

/// Raises the error 'messageEnum' from a parallel kernel for rows given up
/// on. The host throws it after the kernel. If errors are deferred, sets the
/// lane status to kError instead, the row is marked kGiveUpError and the
/// first message is kept in VarlenAllocator::deferredError.
__device__ inline void varlenError(
    VarlenContext& context,
    int32_t messageEnum) {
  if (context.deferErrors) {
    *context.laneStatus = ErrorCode::kError;
    atomicCAS(&context.result->varlen->deferredError, 0, messageEnum);
    return;
  }
  atomicMax(
      &context.result->varlen->giveUpError, errorKey(context.row, messageEnum));
}

/// Cost of moving one element of type T: 1 for a value or a reference to
/// nested data, the number of leaf fields for a struct, which is copied
/// field by field.
template <typename T>
struct ElementCost {
  static constexpr int64_t kValue = 1;
};

template <typename... Fields>
struct ElementCost<RowView<Fields...>> {
  static constexpr int64_t kValue = (ElementCost<Fields>::kValue + ... + 0);
};

/// Work of copying the elements of 'array'.
template <typename T>
__device__ inline int64_t copyWork(const ArrayView<T>& array) {
  return array.size * ElementCost<T>::kValue;
}

/// Work of visiting all nested values of 'array', e.g. for comparing its
/// elements. For arrays of arrays this adds the inner elements, counted from
/// the inner offsets if the inner arrays are stored in order.
template <typename T>
struct DeepWork {
  __device__ static int64_t of(const ArrayView<T>& array) {
    return copyWork(array);
  }
};

template <typename T>
struct DeepWork<ArrayView<T>> {
  __device__ static int64_t of(const ArrayView<ArrayView<T>>& array) {
    if (array.size == 0) {
      return 0;
    }
    const Operand* inner = array.elements;
    // Elements in other operands have no common offset range.
    constexpr int64_t kUnknownInnerSize = 4;
    if (inner->childOverride) {
      return array.size * (1 + kUnknownInnerSize * ElementCost<T>::kValue);
    }
    auto* offsets = reinterpret_cast<const int32_t*>(inner->base);
    const int32_t last = array.offset + array.size - 1;
    const int64_t span =
        offsets[last] + inner->sizes[last] - offsets[array.offset];
    return array.size + (span > 0 ? span : 0) * ElementCost<T>::kValue;
  }
};

/// Allocates 'n' elements for an array result. Returns false and sets the
/// lane for retry if there is no space.
template <typename T>
__device__ inline bool
allocateArray(VarlenContext& context, int32_t n, ArrayView<T>& result) {
  auto* allocator = context.allocator();
  auto start = varlenBump(allocator, n);
  if (start < 0) {
    varlenNoSpace(context);
    return false;
  }
  result.elements = allocator->installment;
  result.offset = static_cast<int32_t>(start);
  result.size = n;
  return true;
}

/// Allocates 'outer' elements from the allocator of 'context' and 'inner'
/// elements from the next level, for a result whose elements and elements of
/// elements are new. Both levels are bumped even if the first does not fit,
/// so that one retry grows both. Returns false and sets the lane for retry
/// if either does not fit. Space that fit is then counted as wasted.
__device__ inline bool allocateTwoLevels(
    VarlenContext& context,
    int64_t outer,
    int64_t inner,
    int64_t& outerStart,
    int64_t& innerStart) {
  auto* allocator = context.allocator();
  outerStart = varlenBump(allocator, static_cast<int32_t>(outer));
  innerStart = varlenBump(allocator->next, static_cast<int32_t>(inner));
  if (outerStart >= 0 && innerStart >= 0) {
    return true;
  }
  if (outerStart >= 0) {
    atomicAdd(&allocator->unitsWasted, static_cast<unsigned long long>(outer));
  }
  if (innerStart >= 0) {
    atomicAdd(
        &allocator->next->unitsWasted, static_cast<unsigned long long>(inner));
  }
  varlenNoSpace(context);
  return false;
}

/// Outcomes of comparing two values for equality. Indeterminate if a null in
/// a nested value decides, as in Velox with NullHandlingMode
/// kNullAsIndeterminate.
constexpr int8_t kNotEqual = 0;
constexpr int8_t kEqual = 1;
constexpr int8_t kIndeterminate = 2;

template <typename T>
struct ValueEquals {
  __device__ static int8_t equals(const T& left, const T& right) {
    return left == right ? kEqual : kNotEqual;
  }
};

// Compares two nested values that are not null: arrays elementwise, structs
// fieldwise. A definite difference decides before a null.
template <typename T>
struct ValueEquals<ArrayView<T>> {
  __device__ static int8_t equals(
      const ArrayView<T>& left,
      const ArrayView<T>& right) {
    if (left.size != right.size) {
      return kNotEqual;
    }
    bool indeterminate = false;
    for (int32_t i = 0; i < left.size; ++i) {
      if (left.isNullAt(i) || right.isNullAt(i)) {
        indeterminate = true;
        continue;
      }
      const auto result = ValueEquals<T>::equals(left[i], right[i]);
      if (result == kNotEqual) {
        return kNotEqual;
      }
      indeterminate |= result == kIndeterminate;
    }
    return indeterminate ? kIndeterminate : kEqual;
  }
};

// Maps are equal if they have the same keys with equal values, in any
// order. Keys are not null. A null value makes the comparison indeterminate.
template <typename K, typename V>
struct ValueEquals<MapView<K, V>> {
  __device__ static int8_t equals(
      const MapView<K, V>& left,
      const MapView<K, V>& right) {
    if (left.size != right.size) {
      return kNotEqual;
    }
    bool indeterminate = false;
    for (int32_t i = 0; i < left.size; ++i) {
      const K key = left.keyAt(i);
      int32_t match = -1;
      for (int32_t j = 0; j < right.size && match < 0; ++j) {
        if (ValueEquals<K>::equals(right.keyAt(j), key) == kEqual) {
          match = j;
        }
      }
      if (match < 0) {
        return kNotEqual;
      }
      if (left.isValueNullAt(i) || right.isValueNullAt(match)) {
        indeterminate = true;
        continue;
      }
      const auto result =
          ValueEquals<V>::equals(left.valueAt(i), right.valueAt(match));
      if (result == kNotEqual) {
        return kNotEqual;
      }
      indeterminate |= result == kIndeterminate;
    }
    return indeterminate ? kIndeterminate : kEqual;
  }
};

// Compares fields 'I' and up of two structs. Returns false on a definite
// difference, sets 'indeterminate' if a null decides.
template <int32_t I, typename... Fields>
struct FieldsEqual {
  __device__ static bool equals(
      const Operand* /*left*/,
      int32_t,
      const Operand* /*right*/,
      int32_t,
      bool& /*indeterminate*/) {
    return true;
  }
};

template <int32_t I, typename First, typename... Rest>
struct FieldsEqual<I, First, Rest...> {
  __device__ static bool equals(
      const Operand* left,
      int32_t leftRow,
      const Operand* right,
      int32_t rightRow,
      bool& indeterminate) {
    const Operand* leftField = left + I;
    const Operand* rightField = right + I;
    if ((leftField->nulls && leftField->nulls[leftRow] == kNull) ||
        (rightField->nulls && rightField->nulls[rightRow] == kNull)) {
      indeterminate = true;
    } else {
      const auto result = ValueEquals<First>::equals(
          ValueAt<First>::get(leftField, leftRow),
          ValueAt<First>::get(rightField, rightRow));
      if (result == kNotEqual) {
        return false;
      }
      indeterminate |= result == kIndeterminate;
    }
    return FieldsEqual<I + 1, Rest...>::equals(
        left, leftRow, right, rightRow, indeterminate);
  }
};

template <typename... Fields>
struct ValueEquals<RowView<Fields...>> {
  __device__ static int8_t equals(
      const RowView<Fields...>& left,
      const RowView<Fields...>& right) {
    bool indeterminate = false;
    if (!FieldsEqual<0, Fields...>::equals(
            left.fields, left.row, right.fields, right.row, indeterminate)) {
      return kNotEqual;
    }
    return indeterminate ? kIndeterminate : kEqual;
  }
};

/// Allocates 'size' bytes for a string result. Returns nullptr and sets the
/// lane for retry if there is no space.
__device__ inline char* allocateString(VarlenContext& context, int32_t size) {
  auto* allocator = context.allocator();
  auto start = varlenBump(allocator, size);
  if (start < 0) {
    varlenNoSpace(context);
    return nullptr;
  }
  return allocator->bytes + start;
}

} // namespace facebook::velox::wave
