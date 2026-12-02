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

#include "velox/experimental/wave/common/StringFunctions.h"
#include "velox/experimental/wave/exec/Varlen.cuh"

/// Device implementations of functions over strings, arrays and maps for
/// generated kernels. Each function is written once against a Group: the
/// threads that process one row together. A ThreadGroup is one lane, a
/// WarpGroup a warp and a BlockGroup a thread block. All threads of a group
/// call the function with the same arguments. Results are valid on all
/// threads unless stated otherwise.
namespace facebook::velox::wave {

/// One thread processes the row.
struct ThreadGroup {
  __device__ int32_t rank() const {
    return 0;
  }

  __device__ int32_t size() const {
    return 1;
  }

  __device__ void sync() const {}

  /// Combines 'value' over the ranks with 'combine'.
  template <typename T, typename Combine>
  __device__ T reduce(T value, Combine /*combine*/) const {
    return value;
  }

  template <typename T>
  __device__ T sum(T value) const {
    return value;
  }

  template <typename T>
  __device__ T max(T value) const {
    return value;
  }

  template <typename T>
  __device__ T min(T value) const {
    return value;
  }

  __device__ bool any(bool value) const {
    return value;
  }

  template <typename T>
  __device__ T broadcast(T value) const {
    return value;
  }

  /// Returns the sum of 'value' over the lower ranks and sets 'total' to the
  /// sum over all ranks.
  __device__ int32_t exclusiveSum(int32_t value, int32_t& total) const {
    total = value;
    return 0;
  }
};

/// The 32 threads of a warp process the row.
struct WarpGroup {
  __device__ int32_t rank() const {
    return threadIdx.x & 31;
  }

  __device__ int32_t size() const {
    return 32;
  }

  __device__ void sync() const {
    __syncwarp();
  }

  template <typename T, typename Combine>
  __device__ T reduce(T value, Combine combine) const {
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      value = combine(value, __shfl_xor_sync(0xffffffff, value, offset));
    }
    return value;
  }

  template <typename T>
  __device__ T sum(T value) const {
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      value += __shfl_xor_sync(0xffffffff, value, offset);
    }
    return value;
  }

  template <typename T>
  __device__ T max(T value) const {
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      T other = __shfl_xor_sync(0xffffffff, value, offset);
      value = other > value ? other : value;
    }
    return value;
  }

  template <typename T>
  __device__ T min(T value) const {
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      T other = __shfl_xor_sync(0xffffffff, value, offset);
      value = other < value ? other : value;
    }
    return value;
  }

  __device__ bool any(bool value) const {
    return __any_sync(0xffffffff, value);
  }

  /// Returns 'value' of rank 0.
  template <typename T>
  __device__ T broadcast(T value) const {
    return __shfl_sync(0xffffffff, value, 0);
  }

  __device__ int32_t exclusiveSum(int32_t value, int32_t& total) const {
    int32_t inclusive = value;
    for (int32_t offset = 1; offset < 32; offset *= 2) {
      const int32_t other = __shfl_up_sync(0xffffffff, inclusive, offset);
      if (rank() >= offset) {
        inclusive += other;
      }
    }
    total = __shfl_sync(0xffffffff, inclusive, 31);
    return inclusive - value;
  }
};

/// All threads of the thread block process the row. 'scratch' is shared
/// memory for one 8 byte value per warp.
struct BlockGroup {
  int64_t* scratch;

  __device__ int32_t rank() const {
    return threadIdx.x;
  }

  __device__ int32_t size() const {
    return blockDim.x;
  }

  __device__ void sync() const {
    __syncthreads();
  }

  template <typename T, typename Combine>
  __device__ T reduce(T value, Combine combine) const {
    WarpGroup warp;
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      value = combine(value, __shfl_xor_sync(0xffffffff, value, offset));
    }
    auto* values = reinterpret_cast<T*>(scratch);
    __syncthreads();
    if (warp.rank() == 0) {
      values[threadIdx.x / 32] = value;
    }
    __syncthreads();
    T result = values[0];
    for (int32_t i = 1; i < blockDim.x / 32; ++i) {
      result = combine(result, values[i]);
    }
    __syncthreads();
    return result;
  }

  template <typename T>
  __device__ T sum(T value) const {
    return reduce(value, [](T x, T y) { return x + y; });
  }

  template <typename T>
  __device__ T max(T value) const {
    return reduce(value, [](T x, T y) { return x > y ? x : y; });
  }

  template <typename T>
  __device__ T min(T value) const {
    return reduce(value, [](T x, T y) { return x < y ? x : y; });
  }

  __device__ bool any(bool value) const {
    return __syncthreads_or(value);
  }

  /// Returns 'value' of rank 0.
  template <typename T>
  __device__ T broadcast(T value) const {
    auto* values = reinterpret_cast<T*>(scratch);
    __syncthreads();
    if (threadIdx.x == 0) {
      values[0] = value;
    }
    __syncthreads();
    T result = values[0];
    __syncthreads();
    return result;
  }

  __device__ int32_t exclusiveSum(int32_t value, int32_t& total) const {
    WarpGroup warp;
    int32_t warpTotal;
    const int32_t inWarp = warp.exclusiveSum(value, warpTotal);
    auto* totals = reinterpret_cast<int32_t*>(scratch);
    __syncthreads();
    if (warp.rank() == 0) {
      totals[threadIdx.x / 32] = warpTotal;
    }
    __syncthreads();
    int32_t before = 0;
    total = 0;
    for (int32_t i = 0; i < blockDim.x / 32; ++i) {
      if (i < threadIdx.x / 32) {
        before += totals[i];
      }
      total += totals[i];
    }
    __syncthreads();
    return before + inWarp;
  }
};

/// Sum of the non-null elements. 0 for an empty array.
template <typename R, typename Group, typename T>
__device__ R arraySum(const Group& group, const ArrayView<T>& array) {
  R sum = 0;
  for (int32_t i = group.rank(); i < array.size; i += group.size()) {
    if (!array.isNullAt(i)) {
      sum += array[i];
    }
  }
  return group.sum(sum);
}

/// Sets 'result' to the sum of the non-null elements of an integer array.
/// Returns true if the sum overflows. One thread adds in order and fails if
/// a partial sum overflows, as Velox. A group of threads fails if the sum of
/// a thread or the total overflows, so it may accept a sum that overflows in
/// between and comes back in range.
template <typename R, typename Group, typename T>
__device__ bool
arraySumOverflows(const Group& group, const ArrayView<T>& array, R& result) {
  R sum = 0;
  bool overflow = false;
  double approximate = 0;
  for (int32_t i = group.rank(); i < array.size; i += group.size()) {
    if (!array.isNullAt(i)) {
      overflow |= addOverflows<R>(sum, array[i], sum);
      approximate += array[i];
    }
  }
  overflow = group.any(overflow);
  result = group.sum(sum);
  if (group.size() > 1) {
    const double total = group.sum(approximate);
    overflow |=
        total >= 9.223372036854775807e18 || total < -9.223372036854775808e18;
  }
  return overflow;
}

/// Returns false (null) if 'value' is not found and the array has a null
/// element. Sets 'result' to true if found. Sets 'error' if a null inside a
/// nested element makes a comparison indeterminate before a match, like
/// Velox, which throws then.
template <typename Group, typename T>
__device__ bool arrayContains(
    const Group& group,
    const ArrayView<T>& array,
    const T& value,
    bool& result,
    bool& error) {
  constexpr int32_t kNone = 0x7fffffff;
  int32_t found = kNone;
  int32_t indeterminate = kNone;
  bool hasNull = false;
  for (int32_t i = group.rank(); i < array.size; i += group.size()) {
    if (array.isNullAt(i)) {
      hasNull = true;
      continue;
    }
    const auto equals = ValueEquals<T>::equals(array[i], value);
    if (equals == kEqual && found == kNone) {
      found = i;
    } else if (equals == kIndeterminate && indeterminate == kNone) {
      indeterminate = i;
    }
  }
  found = group.min(found);
  indeterminate = group.min(indeterminate);
  hasNull = group.any(hasNull);
  error = indeterminate < found;
  result = found != kNone;
  return result || !hasNull;
}

template <typename T>
__device__ inline bool lessThan(const T& left, const T& right) {
  return left < right;
}

template <>
__device__ inline bool lessThan(
    const StringView& left,
    const StringView& right) {
  return stringCompare(left.data(), left.size(), right.data(), right.size()) <
      0;
}

// NaN is greater than all other values, as in Velox.
template <>
__device__ inline bool lessThan(const float& left, const float& right) {
  return !isnan(left) && (isnan(right) || left < right);
}

template <>
__device__ inline bool lessThan(const double& left, const double& right) {
  return !isnan(left) && (isnan(right) || left < right);
}

template <typename T>
__device__ inline bool greaterThan(const T& left, const T& right) {
  return lessThan(right, left);
}

/// Max or min element. Returns false (null) for an empty array or one with a
/// null element. The ranks reduce the index of the best element, so that T
/// may be a string.
template <bool kMax, typename Group, typename T>
__device__ bool
arrayMaxMin(const Group& group, const ArrayView<T>& array, T& result) {
  auto better = [&](int32_t left, int32_t right) {
    if (left < 0) {
      return right;
    }
    if (right < 0) {
      return left;
    }
    const bool rightWins = kMax ? greaterThan(array[right], array[left])
                                : lessThan(array[right], array[left]);
    return rightWins ? right : left;
  };
  bool hasNull = false;
  int32_t best = -1;
  for (int32_t i = group.rank(); i < array.size; i += group.size()) {
    if (array.isNullAt(i)) {
      hasNull = true;
      continue;
    }
    best = better(best, i);
  }
  hasNull = group.any(hasNull);
  best = group.reduce(best, better);
  if (best >= 0) {
    result = array[best];
  }
  return array.size > 0 && !hasNull;
}

/// Element 'index' (1-based, negative counts from the end). Returns false
/// (null) if out of range or the element is null. Sets 'outOfRange' if out of
/// range.
template <typename T>
__device__ bool elementAt(
    const ArrayView<T>& array,
    int64_t index,
    T& result,
    bool& outOfRange) {
  outOfRange = false;
  if (index < 0) {
    index = array.size + index;
  } else {
    --index;
  }
  if (index < 0 || index >= array.size) {
    outOfRange = true;
    return false;
  }
  if (array.isNullAt(index)) {
    return false;
  }
  result = array[index];
  return true;
}

/// Value for 'key'. Returns false (null) if the key is not found or the value
/// is null.
template <typename Group, typename K, typename V>
__device__ bool
mapElementAt(const Group& group, const MapView<K, V>& map, K key, V& result) {
  int32_t found = -1;
  for (int32_t i = group.rank(); i < map.size; i += group.size()) {
    if (map.keyAt(i) == key) {
      found = i;
    }
  }
  found = group.max(found);
  if (found < 0 || map.isValueNullAt(found)) {
    return false;
  }
  result = map.valueAt(found);
  return true;
}

/// Returns the byte offset of code point 'index' (0-based) of the UTF-8
/// string 'data' of 'size' bytes, or 'size' if past the end.
__device__ inline int32_t
utf8Offset(const char* data, int32_t size, int64_t index) {
  int64_t numChars = 0;
  for (int32_t i = 0; i < size; ++i) {
    if ((data[i] & 0xc0) != 0x80) {
      if (numChars == index) {
        return i;
      }
      ++numChars;
    }
  }
  return size;
}

__device__ inline int64_t utf8Length(const char* data, int32_t size) {
  int64_t numChars = 0;
  for (int32_t i = 0; i < size; ++i) {
    numChars += (data[i] & 0xc0) != 0x80;
  }
  return numChars;
}

/// Presto substr: 'start' is 1-based in code points, negative counts from the
/// end. The result references the bytes of 'string'.
__device__ inline StringView
substrView(const StringView& string, int64_t start, int64_t length) {
  const char* data = string.data();
  const int32_t size = string.size();
  if (start == 0 || length <= 0) {
    return makeStringView(data, 0);
  }
  const int64_t numChars = utf8Length(data, size);
  if (start < 0) {
    start = numChars + start + 1;
  }
  if (start <= 0 || start > numChars) {
    return makeStringView(data, 0);
  }
  const int64_t last =
      length > numChars - start + 1 ? numChars : start - 1 + length;
  const int32_t begin = utf8Offset(data, size, start - 1);
  const int32_t end = utf8Offset(data, size, last);
  return makeStringView(data + begin, end - begin);
}

__device__ inline bool isAsciiWhitespace(char c) {
  return c == ' ' || (c >= '\t' && c <= '\r');
}

/// Removes leading and/or trailing ASCII whitespace. The result references
/// the bytes of 'string'.
template <bool kLeft, bool kRight>
__device__ inline StringView trimView(const StringView& string) {
  const char* data = string.data();
  int32_t begin = 0;
  int32_t end = string.size();
  if (kLeft) {
    while (begin < end && isAsciiWhitespace(data[begin])) {
      ++begin;
    }
  }
  if (kRight) {
    while (end > begin && isAsciiWhitespace(data[end - 1])) {
      --end;
    }
  }
  return makeStringView(data + begin, end - begin);
}

/// Presto slice: 'start' is 1-based, negative counts from the end. The result
/// references the elements of 'array'. Returns false and sets 'error' to 1
/// for start 0 and 2 for a negative length.
template <typename T>
__device__ inline bool sliceView(
    const ArrayView<T>& array,
    int64_t start,
    int64_t length,
    ArrayView<T>& result,
    int32_t& error) {
  if (start == 0) {
    error = 1;
    return false;
  }
  if (length < 0) {
    error = 2;
    return false;
  }
  result.elements = array.elements;
  result.offset = array.offset;
  result.size = 0;
  if (start < 0) {
    start = array.size + start + 1;
    if (start <= 0) {
      return true;
    }
  }
  if (start > array.size) {
    return true;
  }
  result.offset = array.offset + start - 1;
  result.size =
      length > array.size - start + 1 ? array.size - start + 1 : length;
  return true;
}

/// Returns the start of 'size' units for the row of 'context', -1 on all
/// ranks if there is no space. Rank 0 allocates.
template <typename Group>
__device__ int64_t
bumpGroup(const Group& group, VarlenContext& context, int32_t size) {
  int64_t start = 0;
  if (group.rank() == 0) {
    start = varlenBump(context.allocator(), size);
    if (start < 0) {
      varlenNoSpace(context);
    }
  }
  return group.broadcast(start);
}

/// Allocates 'size' elements for an array result of the row of 'context'.
/// Returns false on all ranks if there is no space.
template <typename Group, typename T>
__device__ bool allocateArrayGroup(
    const Group& group,
    VarlenContext& context,
    int32_t size,
    ArrayView<T>& result) {
  const int64_t start = bumpGroup(group, context, size);
  if (start < 0) {
    return false;
  }
  result.elements = context.allocator()->installment;
  result.offset = static_cast<int32_t>(start);
  result.size = size;
  return true;
}

/// Allocates 'size' entries for a map result of the row of 'context'.
/// Returns false on all ranks if there is no space.
template <typename Group, typename K, typename V>
__device__ bool allocateMapGroup(
    const Group& group,
    VarlenContext& context,
    int32_t size,
    MapView<K, V>& result) {
  const int64_t start = bumpGroup(group, context, size);
  if (start < 0) {
    return false;
  }
  result.keys = context.allocator()->installment;
  result.offset = static_cast<int32_t>(start);
  result.size = size;
  return true;
}

template <typename T>
__device__ inline void copyElement(
    const ArrayView<T>& from,
    int32_t fromIndex,
    const ArrayView<T>& to,
    int32_t toIndex) {
  CopyValue<T>::copy(
      from.elements,
      from.offset + fromIndex,
      const_cast<Operand*>(to.elements),
      to.offset + toIndex);
}

/// Concatenation of 'numParts' arrays. Returns false if there is no space.
template <typename Group, typename T>
__device__ bool arrayConcat(
    const Group& group,
    VarlenContext& context,
    const ArrayView<T>* parts,
    int32_t numParts,
    ArrayView<T>& result) {
  int32_t size = 0;
  for (int32_t part = 0; part < numParts; ++part) {
    size += parts[part].size;
  }
  if (!allocateArrayGroup(group, context, size, result)) {
    return false;
  }
  int32_t offset = 0;
  for (int32_t part = 0; part < numParts; ++part) {
    for (int32_t i = group.rank(); i < parts[part].size; i += group.size()) {
      copyElement(parts[part], i, result, offset + i);
    }
    offset += parts[part].size;
  }
  return true;
}

/// The elements of 'array' in reverse order. Returns false if there is no
/// space.
template <typename Group, typename T>
__device__ bool arrayReverse(
    const Group& group,
    VarlenContext& context,
    const ArrayView<T>& array,
    ArrayView<T>& result) {
  if (!allocateArrayGroup(group, context, array.size, result)) {
    return false;
  }
  for (int32_t i = group.rank(); i < array.size; i += group.size()) {
    copyElement(array, i, result, array.size - 1 - i);
  }
  return true;
}

// Copies the key of entry 'keyIndex' of 'keys' and the value of entry
// 'valueIndex' of 'values' to entry 'toIndex' of 'to'.
template <typename K, typename V>
__device__ inline void copyEntry(
    const MapView<K, V>& keys,
    int32_t keyIndex,
    const MapView<K, V>& values,
    int32_t valueIndex,
    const MapView<K, V>& to,
    int32_t toIndex) {
  auto* toKeys = const_cast<Operand*>(to.keys);
  CopyValue<K>::copy(
      keys.keys, keys.offset + keyIndex, toKeys, to.offset + toIndex);
  CopyValue<V>::copy(
      values.keys + 1,
      values.offset + valueIndex,
      toKeys + 1,
      to.offset + toIndex);
}

/// Index of the entry of 'map' with the key 'key', -1 if none. Map keys are
/// not null.
template <typename K, typename V>
__device__ int32_t mapKeyIndex(const MapView<K, V>& map, const K& key) {
  for (int32_t i = 0; i < map.size; ++i) {
    if (ValueEquals<K>::equals(map.keyAt(i), key) == kEqual) {
      return i;
    }
  }
  return -1;
}

/// The keys of 'left' and then the keys of 'right' that are not in 'left',
/// each with its value in 'right' if it has one, else in 'left', as
/// map_concat() in Velox. Returns false if there is no space.
template <typename Group, typename K, typename V>
__device__ bool mapConcat(
    const Group& group,
    VarlenContext& context,
    const MapView<K, V>& left,
    const MapView<K, V>& right,
    MapView<K, V>& result) {
  int32_t numNew = 0;
  for (int32_t i = group.rank(); i < right.size; i += group.size()) {
    numNew += mapKeyIndex(left, right.keyAt(i)) < 0;
  }
  numNew = group.sum(numNew);
  if (!allocateMapGroup(group, context, left.size + numNew, result)) {
    return false;
  }
  for (int32_t i = group.rank(); i < left.size; i += group.size()) {
    const int32_t inRight = mapKeyIndex(right, left.keyAt(i));
    if (inRight >= 0) {
      copyEntry(left, i, right, inRight, result, i);
    } else {
      copyEntry(left, i, left, i, result, i);
    }
  }
  int32_t position = left.size;
  for (int32_t start = 0; start < right.size; start += group.size()) {
    const int32_t i = start + group.rank();
    const bool isNew = i < right.size && mapKeyIndex(left, right.keyAt(i)) < 0;
    int32_t numInChunk;
    const int32_t offset = group.exclusiveSum(isNew ? 1 : 0, numInChunk);
    if (isNew) {
      copyEntry(right, i, right, i, result, position + offset);
    }
    position += numInChunk;
  }
  return true;
}

/// Work of map_concat(): comparing each key of 'left' with the keys of
/// 'right' and copying the entries.
template <typename K, typename V>
__device__ int64_t
mapConcatWork(const MapView<K, V>& left, const MapView<K, V>& right) {
  return static_cast<int64_t>(left.size) * right.size +
      static_cast<int64_t>(left.size + right.size) *
      (ElementCost<K>::kValue + ElementCost<V>::kValue);
}

/// Errors of map(), see mapFromArrays().
constexpr int32_t kMapSizeMismatch = 1;
constexpr int32_t kMapNullKey = 2;
constexpr int32_t kMapDuplicateKey = 3;

/// Work of map() of arrays of 'size' keys: comparing each pair of keys for
/// duplicates and for the sort order, and copying the entries.
__device__ inline int64_t mapFromArraysWork(int32_t size) {
  return static_cast<int64_t>(size) * size * 3 / 2 + 2 * size;
}

/// The map of 'keys' to 'values', sorted by key. Returns false and sets 'error'
/// to one of the errors above if the sizes differ, a key is null or a key
/// repeats, as map() in Velox. Returns false with 'error' 0 if there is no
/// space.
template <typename Group, typename K, typename V>
__device__ bool mapFromArrays(
    const Group& group,
    VarlenContext& context,
    const ArrayView<K>& keys,
    const ArrayView<V>& values,
    MapView<K, V>& result,
    int32_t& error) {
  error = 0;
  if (keys.size != values.size) {
    error = kMapSizeMismatch;
    return false;
  }
  bool nullKey = false;
  for (int32_t i = group.rank(); i < keys.size; i += group.size()) {
    nullKey |= keys.isNullAt(i);
  }
  if (group.any(nullKey)) {
    error = kMapNullKey;
    return false;
  }
  bool duplicate = false;
  for (int32_t i = group.rank(); i < keys.size; i += group.size()) {
    const K key = keys[i];
    for (int32_t j = 0; j < i && !duplicate; ++j) {
      duplicate = ValueEquals<K>::equals(keys[j], key) == kEqual;
    }
  }
  if (group.any(duplicate)) {
    error = kMapDuplicateKey;
    return false;
  }
  if (!allocateMapGroup(group, context, keys.size, result)) {
    return false;
  }
  // Velox sorts the entries by key. The keys are distinct, so the position of
  // a key is the number of smaller keys.
  auto* toKeys = const_cast<Operand*>(result.keys);
  for (int32_t i = group.rank(); i < keys.size; i += group.size()) {
    const K key = keys[i];
    int32_t position = 0;
    for (int32_t j = 0; j < keys.size; ++j) {
      position += lessThan(keys[j], key);
    }
    CopyValue<K>::copy(
        keys.elements, keys.offset + i, toKeys, result.offset + position);
    CopyValue<V>::copy(
        values.elements,
        values.offset + i,
        toKeys + 1,
        result.offset + position);
  }
  return true;
}

constexpr int32_t kMaxCombinationSize = 5;
constexpr int64_t kMaxCombinations = 100'000;

/// Errors of combinations(), see arrayCombinations().
constexpr int32_t kCombinationSizeNegative = 1;
constexpr int32_t kCombinationSizeTooLarge = 2;
constexpr int32_t kTooManyCombinations = 3;

/// Number of combinations of 'k' of 'n' elements, as in Velox: the
/// computation stops once over kMaxCombinations.
__device__ inline int64_t combinationCount(int64_t n, int64_t k) {
  int64_t count = 1;
  for (int64_t i = 1; i <= k && count <= kMaxCombinations; ++i, --n) {
    count = count * n / i;
  }
  return count;
}

/// Binomial coefficient for m <= kMaxCombinationSize.
__device__ inline int64_t binomial(int64_t c, int32_t m) {
  if (c < m) {
    return 0;
  }
  int64_t result = 1;
  for (int32_t i = 1; i <= m; ++i) {
    result = result * (c - m + i) / i;
  }
  return result;
}

/// Sets 'combination' to the indices of the combination of 'k' of 'n'
/// elements at 'rank' in the order of nextCombination(): colex order, where
/// the rank of c0 < ... < ck-1 is the sum of binomial(ci, i + 1).
__device__ inline void
unrankCombination(int64_t rank, int32_t k, int32_t n, int32_t* combination) {
  int32_t c = n - 1;
  for (int32_t i = k - 1; i >= 0; --i) {
    while (binomial(c, i + 1) > rank) {
      --c;
    }
    combination[i] = c;
    rank -= binomial(c, i + 1);
    --c;
  }
}

/// Advances 'combination' to the next one in colex order, as Velox does.
/// Returns false after the last.
__device__ inline bool
nextCombination(int32_t* combination, int32_t k, int32_t n) {
  for (int32_t i = 0; i < k - 1; ++i) {
    if (combination[i] + 1 < combination[i + 1]) {
      ++combination[i];
      for (int32_t j = 0; j < i; ++j) {
        combination[j] = j;
      }
      return true;
    }
  }
  if (k > 0 && combination[k - 1] + 1 < n) {
    ++combination[k - 1];
    for (int32_t j = 0; j < k - 1; ++j) {
      combination[j] = j;
    }
    return true;
  }
  return false;
}

/// Work of combinations(array, k): the elements copied plus one per inner
/// array. 0 for arguments that are an error or give an empty result.
template <typename T>
__device__ inline int64_t combinationsWork(
    const ArrayView<T>& array,
    int32_t k) {
  if (k < 0 || k > kMaxCombinationSize || k > array.size) {
    return 0;
  }
  const auto count = combinationCount(array.size, k);
  if (count > kMaxCombinations) {
    return 0;
  }
  return count * (1 + k * ElementCost<T>::kValue);
}

/// Presto combinations(): all combinations of 'k' elements of 'array' in
/// colex order of their indices. The inner arrays and their elements are new
/// and are allocated at levels 0 and 1. Returns false if there is no space or
/// on error. Sets 'error' to one of the errors above or 0.
template <typename Group, typename T>
__device__ bool arrayCombinations(
    const Group& group,
    VarlenContext& context,
    const ArrayView<T>& array,
    int32_t k,
    ArrayView<ArrayView<T>>& result,
    int32_t& error) {
  auto* allocator = context.allocator();
  result = ArrayView<ArrayView<T>>{allocator->installment, 0, 0};
  error = 0;
  if (k < 0) {
    error = kCombinationSizeNegative;
    return false;
  }
  if (k > kMaxCombinationSize) {
    error = kCombinationSizeTooLarge;
    return false;
  }
  if (k > array.size) {
    return true;
  }
  const int64_t count = combinationCount(array.size, k);
  if (count > kMaxCombinations) {
    error = kTooManyCombinations;
    return false;
  }
  int64_t outerStart = 0;
  int64_t innerStart = 0;
  int64_t fits = 1;
  if (group.rank() == 0) {
    fits = allocateTwoLevels(context, count, count * k, outerStart, innerStart);
  }
  fits = group.broadcast(fits);
  outerStart = group.broadcast(outerStart);
  innerStart = group.broadcast(innerStart);
  if (!fits) {
    return false;
  }
  Operand* outer = allocator->installment;
  Operand* inner = allocator->next->installment;
  result = ArrayView<ArrayView<T>>{
      outer, static_cast<int32_t>(outerStart), static_cast<int32_t>(count)};
  // Each thread of the group makes a range of consecutive combinations.
  const int64_t perRank = (count + group.size() - 1) / group.size();
  const int64_t first = group.rank() * perRank;
  const int64_t end = first + perRank < count ? first + perRank : count;
  if (first < end) {
    int32_t combination[kMaxCombinationSize];
    unrankCombination(first, k, array.size, combination);
    for (int64_t j = first; j < end; ++j) {
      const auto base = static_cast<int32_t>(innerStart + j * k);
      for (int32_t i = 0; i < k; ++i) {
        CopyValue<T>::copy(
            array.elements, array.offset + combination[i], inner, base + i);
      }
      const auto row = static_cast<int32_t>(outerStart + j);
      if (outer->nulls) {
        outer->nulls[row] = kNotNull;
      }
      StoreAt<ArrayView<T>>::put(outer, row, ArrayView<T>{inner, base, k});
      nextCombination(combination, k, array.size);
    }
  }
  group.sync();
  return true;
}

/// Concatenation of 'numParts' strings. Results of up to 12 bytes are inline
/// and allocate nothing. Returns an empty string and sets the lane for retry
/// if there is no space.
__device__ inline StringView concatStrings(
    VarlenContext& context,
    const StringView* parts,
    int32_t numParts) {
  int32_t size = 0;
  for (int32_t i = 0; i < numParts; ++i) {
    size += parts[i].size();
  }
  char inlined[StringView::kInlineSize];
  char* out = inlined;
  if (size > StringView::kInlineSize) {
    out = allocateString(context, size);
    if (!out) {
      return makeStringView(inlined, 0);
    }
  }
  int32_t fill = 0;
  for (int32_t i = 0; i < numParts; ++i) {
    memcpy(out + fill, parts[i].data(), parts[i].size());
    fill += parts[i].size();
  }
  return makeStringView(out, size);
}

/// The code points of 'string' in reverse order.
__device__ inline StringView reverseString(
    VarlenContext& context,
    const StringView& string) {
  const int32_t size = string.size();
  const char* data = string.data();
  char inlined[StringView::kInlineSize];
  char* out = inlined;
  if (size > StringView::kInlineSize) {
    out = allocateString(context, size);
    if (!out) {
      return makeStringView(inlined, 0);
    }
  }
  int32_t i = 0;
  while (i < size) {
    int32_t charSize = 1;
    while (i + charSize < size && (data[i + charSize] & 0xc0) == 0x80) {
      ++charSize;
    }
    memcpy(out + size - i - charSize, data + i, charSize);
    i += charSize;
  }
  return makeStringView(out, size);
}

/// Outcomes of a lambda for one element, see LambdaGen.cpp. kLambdaNoSpace
/// is a failed allocation in the body. The function then fails with
/// kLambdaNoSpaceError and the row is retried after adding space.
constexpr int8_t kLambdaNotNull = 0;
constexpr int8_t kLambdaNull = 1;
constexpr int8_t kLambdaError = 2;
constexpr int8_t kLambdaNoSpace = 3;

/// 'error' of a function with a lambda whose body did not get space.
constexpr int32_t kLambdaNoSpaceError = -1;

/// Reports 'error' of a function with a lambda in a parallel kernel for rows
/// given up on.
__device__ inline void lambdaGroupError(VarlenContext& context, int32_t error) {
  if (error == kLambdaNoSpaceError) {
    varlenNoSpace(context);
  } else {
    varlenError(context, error);
  }
}

/// Reports 'error' of a function with a lambda on one thread. The status
/// arguments are as for setError(). Generated kernels include WaveCore.cuh
/// first.
__device__ inline void lambdaError(
    VarlenContext& context,
    WaveShared* shared,
    ErrorCode& laneStatus,
    int32_t* errorSink,
    int32_t error) {
  if (error == kLambdaNoSpaceError) {
    varlenNoSpace(context);
  } else {
    setError(shared, laneStatus, errorSink, error);
  }
}

/// The allocator of call site 'site' of a lambda body, counted from 'first'.
/// See VarlenAllocator::body.
__device__ inline VarlenAllocator* bodyAllocator(
    VarlenAllocator* first,
    int32_t site) {
  for (int32_t i = 0; i < site; ++i) {
    first = first->body;
  }
  return first;
}

/// Key of an error of element 'index' with message 'error'. The smallest key
/// is of the lowest element.
__device__ inline int64_t elementErrorKey(int32_t index, int32_t error) {
  return (static_cast<int64_t>(index) << 32) | static_cast<uint32_t>(error);
}

constexpr int64_t kNoElementError = 0x7fffffffffffffffLL;

/// 'f' applied to each element of 'array'. Returns false and sets 'error' to
/// the message of the lowest element with an error, or returns false with
/// 'error' 0 if there is no space.
template <typename Group, typename F, typename T, typename U>
__device__ bool arrayTransform(
    const Group& group,
    VarlenContext& context,
    const F& f,
    const ArrayView<T>& array,
    ArrayView<U>& result,
    int32_t& error) {
  error = 0;
  if (!allocateArrayGroup(group, context, array.size, result)) {
    return false;
  }
  auto* elements = const_cast<Operand*>(result.elements);
  int64_t firstError = kNoElementError;
  bool noSpace = false;
  for (int32_t i = group.rank(); i < array.size; i += group.size()) {
    U value;
    int32_t elementError = 0;
    const auto outcome = f(array[i], array.isNullAt(i), value, elementError);
    if (outcome == kLambdaNoSpace) {
      noSpace = true;
      break;
    }
    if (outcome == kLambdaError) {
      firstError = elementErrorKey(i, elementError);
      // Later elements of the rank have higher indices.
      break;
    }
    const auto row = result.offset + i;
    if (outcome == kLambdaNull) {
      elements->nulls[row] = kNull;
    } else {
      elements->nulls[row] = kNotNull;
      StoreAt<U>::put(elements, row, value);
    }
  }
  if (group.any(noSpace)) {
    error = kLambdaNoSpaceError;
    return false;
  }
  firstError = group.min(firstError);
  if (firstError != kNoElementError) {
    error = static_cast<int32_t>(firstError & 0xffffffff);
    return false;
  }
  return true;
}

/// The elements of 'array' for which 'f' is true, in order. Returns false as
/// arrayTransform().
template <typename Group, typename F, typename T>
__device__ bool arrayFilter(
    const Group& group,
    VarlenContext& context,
    const F& f,
    const ArrayView<T>& array,
    ArrayView<T>& result,
    int32_t& error) {
  error = 0;
  // Space for all elements. The ones not kept are wasted.
  if (!allocateArrayGroup(group, context, array.size, result)) {
    return false;
  }
  int64_t firstError = kNoElementError;
  bool noSpace = false;
  int32_t numKept = 0;
  // All ranks take part in each round for the positions of the kept
  // elements.
  for (int32_t base = 0; base < array.size; base += group.size()) {
    const int32_t i = base + group.rank();
    bool keep = false;
    if (i < array.size && firstError == kNoElementError && !noSpace) {
      bool flag;
      int32_t elementError = 0;
      const auto outcome = f(array[i], array.isNullAt(i), flag, elementError);
      if (outcome == kLambdaNoSpace) {
        noSpace = true;
      } else if (outcome == kLambdaError) {
        firstError = elementErrorKey(i, elementError);
      }
      keep = outcome == kLambdaNotNull && flag;
    }
    int32_t total;
    const auto position = group.exclusiveSum(keep ? 1 : 0, total);
    if (keep) {
      copyElement(array, i, result, numKept + position);
    }
    numKept += total;
  }
  if (group.any(noSpace)) {
    error = kLambdaNoSpaceError;
    return false;
  }
  firstError = group.min(firstError);
  if (firstError != kNoElementError) {
    error = static_cast<int32_t>(firstError & 0xffffffff);
    return false;
  }
  result.size = numKept;
  return true;
}

/// any_match (kInitial false, kDecider true), all_match (true, false) and
/// none_match (true, true): an element for which 'f' is kDecider makes the
/// result !kInitial, also if other elements have errors. Else an error makes
/// the result an error with the message of the highest element with one, as
/// Velox, and returns false with 'error' set. Else a null makes the result
/// null and returns false.
template <bool kInitial, bool kDecider, typename Group, typename F, typename T>
__device__ bool arrayMatch(
    const Group& group,
    const F& f,
    const ArrayView<T>& array,
    bool& result,
    int32_t& error) {
  error = 0;
  bool decided = false;
  bool hasNull = false;
  bool noSpace = false;
  int64_t lastError = -1;
  for (int32_t i = group.rank(); i < array.size; i += group.size()) {
    bool flag;
    int32_t elementError = 0;
    const auto outcome = f(array[i], array.isNullAt(i), flag, elementError);
    if (outcome == kLambdaNoSpace) {
      // An element that decides still decides.
      noSpace = true;
    } else if (outcome == kLambdaError) {
      lastError = elementErrorKey(i, elementError);
    } else if (outcome == kLambdaNull) {
      hasNull = true;
    } else if (flag == kDecider) {
      decided = true;
      break;
    }
  }
  if (group.any(decided)) {
    result = !kInitial;
    return true;
  }
  if (group.any(noSpace)) {
    error = kLambdaNoSpaceError;
    return false;
  }
  lastError = group.max(lastError);
  if (lastError >= 0) {
    error = static_cast<int32_t>(lastError & 0xffffffff);
    return false;
  }
  if (group.any(hasNull)) {
    return false;
  }
  result = kInitial;
  return true;
}

/// Returns the index of the first element of 'array' for which 'f' is true,
/// -1 if none. Returns -1 and sets 'error' to the message of an error in an
/// element before the first match, as Velox.
template <typename Group, typename F, typename T>
__device__ int32_t arrayFindFirst(
    const Group& group,
    const F& f,
    const ArrayView<T>& array,
    int32_t& error) {
  error = 0;
  int64_t firstMatch = kNoElementError;
  int64_t firstError = kNoElementError;
  int64_t firstNoSpace = kNoElementError;
  // Later elements of a rank have higher indices, so a rank stops at its
  // first match, error or failed allocation.
  for (int32_t i = group.rank(); i < array.size; i += group.size()) {
    bool flag;
    int32_t elementError = 0;
    const auto outcome = f(array[i], array.isNullAt(i), flag, elementError);
    if (outcome == kLambdaNoSpace) {
      firstNoSpace = elementErrorKey(i, 0);
      break;
    }
    if (outcome == kLambdaError) {
      firstError = elementErrorKey(i, elementError);
      break;
    }
    if (outcome == kLambdaNotNull && flag) {
      firstMatch = elementErrorKey(i, 0);
      break;
    }
  }
  firstMatch = group.min(firstMatch);
  firstError = group.min(firstError);
  firstNoSpace = group.min(firstNoSpace);
  if (firstNoSpace < firstMatch && firstNoSpace < firstError) {
    error = kLambdaNoSpaceError;
    return -1;
  }
  if (firstError < firstMatch) {
    error = static_cast<int32_t>(firstError & 0xffffffff);
    return -1;
  }
  return firstMatch == kNoElementError ? -1
                                       : static_cast<int32_t>(firstMatch >> 32);
}

/// Folds the elements of 'array' into 'state' with 'f' and applies 'g' to the
/// final state, as reduce() in Velox. A null state is passed on to 'f' and
/// 'g'. Returns false for a null result. Returns false and sets 'error' if
/// 'f' or 'g' has an error.
template <typename F, typename G, typename T, typename S, typename R>
__device__ bool arrayReduce(
    const F& f,
    const G& g,
    const ArrayView<T>& array,
    S state,
    bool stateNull,
    R& result,
    int32_t& error) {
  error = 0;
  for (int32_t i = 0; i < array.size; ++i) {
    S next;
    const auto outcome =
        f(state, stateNull, array[i], array.isNullAt(i), next, error);
    if (outcome == kLambdaNoSpace) {
      error = kLambdaNoSpaceError;
      return false;
    }
    if (outcome == kLambdaError) {
      return false;
    }
    stateNull = outcome == kLambdaNull;
    state = next;
  }
  const auto outcome = g(state, stateNull, result, error);
  if (outcome == kLambdaNoSpace) {
    error = kLambdaNoSpaceError;
    return false;
  }
  return outcome == kLambdaNotNull;
}

/// 'f' applied to the key and value of each entry of 'map': the keys of 'map'
/// with new values. Returns false as arrayTransform().
template <typename Group, typename F, typename K, typename V, typename V2>
__device__ bool mapTransformValues(
    const Group& group,
    VarlenContext& context,
    const F& f,
    const MapView<K, V>& map,
    MapView<K, V2>& result,
    int32_t& error) {
  error = 0;
  if (!allocateMapGroup(group, context, map.size, result)) {
    return false;
  }
  auto* toKeys = const_cast<Operand*>(result.keys);
  int64_t firstError = kNoElementError;
  bool noSpace = false;
  for (int32_t i = group.rank(); i < map.size; i += group.size()) {
    V2 value;
    int32_t elementError = 0;
    const auto outcome =
        f(map.keyAt(i),
          false,
          map.valueAt(i),
          map.isValueNullAt(i),
          value,
          elementError);
    if (outcome == kLambdaNoSpace) {
      noSpace = true;
      break;
    }
    if (outcome == kLambdaError) {
      firstError = elementErrorKey(i, elementError);
      break;
    }
    const auto row = result.offset + i;
    CopyValue<K>::copy(map.keys, map.offset + i, toKeys, row);
    if (outcome == kLambdaNull) {
      toKeys[1].nulls[row] = kNull;
    } else {
      toKeys[1].nulls[row] = kNotNull;
      StoreAt<V2>::put(toKeys + 1, row, value);
    }
  }
  if (group.any(noSpace)) {
    error = kLambdaNoSpaceError;
    return false;
  }
  firstError = group.min(firstError);
  if (firstError != kNoElementError) {
    error = static_cast<int32_t>(firstError & 0xffffffff);
    return false;
  }
  return true;
}

/// Work of transform_keys(): the lambda and comparing each pair of new keys.
template <typename K, typename V>
__device__ int64_t
mapTransformKeysWork(const MapView<K, V>& map, int64_t lambdaCost) {
  return map.size * lambdaCost + static_cast<int64_t>(map.size) * map.size / 2;
}

/// 'f' applied to the key and value of each entry of 'map': new keys with
/// the values of 'map'. Returns false as arrayTransform(). After errors of
/// 'f', a null key is the error 'nullKeyError' and a repeated key
/// 'duplicateKeyError', as Velox.
template <typename Group, typename F, typename K, typename V, typename K2>
__device__ bool mapTransformKeys(
    const Group& group,
    VarlenContext& context,
    const F& f,
    const MapView<K, V>& map,
    MapView<K2, V>& result,
    int32_t nullKeyError,
    int32_t duplicateKeyError,
    int32_t& error) {
  error = 0;
  if (!allocateMapGroup(group, context, map.size, result)) {
    return false;
  }
  auto* toKeys = const_cast<Operand*>(result.keys);
  int64_t firstError = kNoElementError;
  bool nullKey = false;
  bool noSpace = false;
  for (int32_t i = group.rank(); i < map.size; i += group.size()) {
    K2 key;
    int32_t elementError = 0;
    const auto outcome =
        f(map.keyAt(i),
          false,
          map.valueAt(i),
          map.isValueNullAt(i),
          key,
          elementError);
    if (outcome == kLambdaNoSpace) {
      noSpace = true;
      break;
    }
    if (outcome == kLambdaError) {
      firstError = elementErrorKey(i, elementError);
      break;
    }
    nullKey |= outcome == kLambdaNull;
    const auto row = result.offset + i;
    toKeys->nulls[row] = kNotNull;
    StoreAt<K2>::put(toKeys, row, key);
    CopyValue<V>::copy(map.keys + 1, map.offset + i, toKeys + 1, row);
  }
  if (group.any(noSpace)) {
    error = kLambdaNoSpaceError;
    return false;
  }
  firstError = group.min(firstError);
  if (firstError != kNoElementError) {
    error = static_cast<int32_t>(firstError & 0xffffffff);
    return false;
  }
  if (group.any(nullKey)) {
    error = nullKeyError;
    return false;
  }
  group.sync();
  bool duplicate = false;
  for (int32_t i = group.rank(); i < map.size; i += group.size()) {
    const K2 key = result.keyAt(i);
    for (int32_t j = 0; j < i && !duplicate; ++j) {
      duplicate = ValueEquals<K2>::equals(result.keyAt(j), key) == kEqual;
    }
  }
  if (group.any(duplicate)) {
    error = duplicateKeyError;
    return false;
  }
  return true;
}

/// The entries of 'map' for which 'f' is true, in order. Returns false as
/// arrayTransform().
template <typename Group, typename F, typename K, typename V>
__device__ bool mapFilter(
    const Group& group,
    VarlenContext& context,
    const F& f,
    const MapView<K, V>& map,
    MapView<K, V>& result,
    int32_t& error) {
  error = 0;
  if (!allocateMapGroup(group, context, map.size, result)) {
    return false;
  }
  int64_t firstError = kNoElementError;
  bool noSpace = false;
  int32_t numKept = 0;
  for (int32_t base = 0; base < map.size; base += group.size()) {
    const int32_t i = base + group.rank();
    bool keep = false;
    if (i < map.size && firstError == kNoElementError && !noSpace) {
      bool flag;
      int32_t elementError = 0;
      const auto outcome =
          f(map.keyAt(i),
            false,
            map.valueAt(i),
            map.isValueNullAt(i),
            flag,
            elementError);
      if (outcome == kLambdaNoSpace) {
        noSpace = true;
      } else if (outcome == kLambdaError) {
        firstError = elementErrorKey(i, elementError);
      }
      keep = outcome == kLambdaNotNull && flag;
    }
    int32_t total;
    const auto position = group.exclusiveSum(keep ? 1 : 0, total);
    if (keep) {
      copyEntry(map, i, map, i, result, numKept + position);
    }
    numKept += total;
  }
  if (group.any(noSpace)) {
    error = kLambdaNoSpaceError;
    return false;
  }
  firstError = group.min(firstError);
  if (firstError != kNoElementError) {
    error = static_cast<int32_t>(firstError & 0xffffffff);
    return false;
  }
  result.size = numKept;
  return true;
}

/// 'f' applied to the elements of 'left' and 'right' at each position. The
/// shorter array is padded with nulls. Returns false as arrayTransform().
template <typename Group, typename F, typename T, typename U, typename R>
__device__ bool arrayZipWith(
    const Group& group,
    VarlenContext& context,
    const F& f,
    const ArrayView<T>& left,
    const ArrayView<U>& right,
    ArrayView<R>& result,
    int32_t& error) {
  error = 0;
  const int32_t size = left.size > right.size ? left.size : right.size;
  if (!allocateArrayGroup(group, context, size, result)) {
    return false;
  }
  auto* elements = const_cast<Operand*>(result.elements);
  int64_t firstError = kNoElementError;
  bool noSpace = false;
  for (int32_t i = group.rank(); i < size; i += group.size()) {
    T x{};
    U y{};
    const bool xNull = i >= left.size || left.isNullAt(i);
    const bool yNull = i >= right.size || right.isNullAt(i);
    if (i < left.size) {
      x = left[i];
    }
    if (i < right.size) {
      y = right[i];
    }
    R value;
    int32_t elementError = 0;
    const auto outcome = f(x, xNull, y, yNull, value, elementError);
    if (outcome == kLambdaNoSpace) {
      noSpace = true;
      break;
    }
    if (outcome == kLambdaError) {
      firstError = elementErrorKey(i, elementError);
      break;
    }
    const auto row = result.offset + i;
    if (outcome == kLambdaNull) {
      elements->nulls[row] = kNull;
    } else {
      elements->nulls[row] = kNotNull;
      StoreAt<R>::put(elements, row, value);
    }
  }
  if (group.any(noSpace)) {
    error = kLambdaNoSpaceError;
    return false;
  }
  firstError = group.min(firstError);
  if (firstError != kNoElementError) {
    error = static_cast<int32_t>(firstError & 0xffffffff);
    return false;
  }
  return true;
}

} // namespace facebook::velox::wave
