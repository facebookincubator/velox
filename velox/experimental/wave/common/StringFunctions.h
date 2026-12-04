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

/// Inlinable string functions for host and device. A string is either a
/// StringView, as in expressions, or a pointer and a size, as in
/// std::string_view and in a scan that reads strings from encoded data.
/// Included by run-time generated kernels, so no host-only includes outside of
/// !__CUDACC_RTC__.

#ifndef __CUDACC_RTC__
#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#endif

#include "velox/experimental/wave/common/Hash.h"
#include "velox/experimental/wave/common/IntSet.h"
#include "velox/experimental/wave/common/StringView.h"

namespace facebook::velox::wave {

/// Compares 'size' bytes as unsigned. Returns < 0, 0 or > 0 like memcmp.
WAVE_DEVICE_HOST inline int32_t
compareBytes(const char* left, const char* right, int32_t size) {
  for (int32_t i = 0; i < size; ++i) {
    const int32_t difference =
        static_cast<int32_t>(static_cast<unsigned char>(left[i])) -
        static_cast<unsigned char>(right[i]);
    if (difference != 0) {
      return difference;
    }
  }
  return 0;
}

/// Compares two strings as unsigned bytes and then by size, like
/// std::string_view::compare(). Returns < 0, 0 or > 0.
WAVE_DEVICE_HOST inline int32_t stringCompare(
    const char* left,
    int32_t leftSize,
    const char* right,
    int32_t rightSize) {
  const int32_t numCommon = leftSize < rightSize ? leftSize : rightSize;
  const int32_t result = compareBytes(left, right, numCommon);
  return result != 0 ? result : leftSize - rightSize;
}

/// Compares 'left' with the string of 'right' and 'rightSize'. The prefix in
/// 'left' decides most comparisons without reading the bytes of a non-inline
/// 'left'.
WAVE_DEVICE_HOST inline int32_t
stringCompare(const StringView& left, const char* right, int32_t rightSize) {
  const int32_t leftSize = static_cast<int32_t>(left.size());
  int32_t numPrefix = leftSize < rightSize ? leftSize : rightSize;
  if (numPrefix > StringView::kPrefixSize) {
    numPrefix = StringView::kPrefixSize;
  }
  const int32_t result = compareBytes(left.prefix(), right, numPrefix);
  if (result != 0) {
    return result;
  }
  return stringCompare(
      left.data() + numPrefix,
      leftSize - numPrefix,
      right + numPrefix,
      rightSize - numPrefix);
}

WAVE_DEVICE_HOST inline int32_t stringCompare(
    const StringView& left,
    const StringView& right) {
  return stringCompare(left, right.data(), static_cast<int32_t>(right.size()));
}

/// Returns true if 'left' and the string of 'right' and 'rightSize' are equal.
WAVE_DEVICE_HOST inline bool
stringEquals(const StringView& left, const char* right, int32_t rightSize) {
  if (static_cast<int32_t>(left.size()) != rightSize) {
    return false;
  }
  const int32_t numPrefix =
      rightSize < StringView::kPrefixSize ? rightSize : StringView::kPrefixSize;
  return compareBytes(left.prefix(), right, numPrefix) == 0 &&
      compareBytes(
          left.data() + numPrefix, right + numPrefix, rightSize - numPrefix) ==
      0;
}

WAVE_DEVICE_HOST inline bool stringEquals(
    const StringView& left,
    const StringView& right) {
  return left == right;
}

/// Returns the hash of a string. Equal strings have equal hashes on host and
/// device whether they are StringViews or pointers and sizes.
WAVE_DEVICE_HOST inline uint32_t stringHash(const char* data, int32_t size) {
  return Murmur3::hashBytes(data, size, 0);
}

WAVE_DEVICE_HOST inline uint32_t stringHash(const StringView& value) {
  return stringHash(value.data(), static_cast<int32_t>(value.size()));
}

/// Hash set of strings for membership tests. A table of 'tableSize'
/// StringViews has a flag in element 0 whose size is non-zero if the empty
/// string is in the set, followed by a power of 2 of slots. A slot of size 0
/// is empty. A collision goes to the next slot. The bytes of non-inline
/// strings follow the table and the pointer of a non-inline StringView is the
/// offset of its bytes from the start of the table, so that the table can be
/// copied to device as is. An array of strings made by makeStringArray() has
/// the same representation without the flag and the hashing.

/// Returns the number of StringViews of a table for 'numValues' distinct
/// values.
WAVE_DEVICE_HOST inline int32_t stringSetSize(int32_t numValues) {
  return intHashSetSize(numValues);
}

/// Returns the bytes of 'entry', an element of 'table'.
WAVE_DEVICE_HOST inline const char* stringSetData(
    const StringView* table,
    const StringView& entry) {
  return entry.isInline() ? entry.prefix()
                          : reinterpret_cast<const char*>(table) +
          reinterpret_cast<uint64_t>(entry.pointer());
}

/// Returns true if the string of 'data' and 'size' is in 'table'.
WAVE_DEVICE_HOST inline bool stringSetContains(
    const StringView* table,
    int32_t tableSize,
    const char* data,
    int32_t size) {
  if (size == 0) {
    return table[0].size() != 0;
  }
  const auto mask = static_cast<uint32_t>(tableSize - 2);
  uint32_t slot = stringHash(data, size) & mask;
  for (int32_t i = 0; i < tableSize - 1; ++i) {
    const StringView& entry = table[slot + 1];
    if (entry.size() == 0) {
      return false;
    }
    if (static_cast<int32_t>(entry.size()) == size &&
        compareBytes(stringSetData(table, entry), data, size) == 0) {
      return true;
    }
    slot = (slot + 1) & mask;
  }
  return false;
}

WAVE_DEVICE_HOST inline bool stringSetContains(
    const StringView* table,
    int32_t tableSize,
    const StringView& value) {
  return stringSetContains(
      table, tableSize, value.data(), static_cast<int32_t>(value.size()));
}

#ifndef __CUDACC_RTC__
inline int32_t stringCompare(const StringView& left, std::string_view right) {
  return stringCompare(left, right.data(), static_cast<int32_t>(right.size()));
}

inline bool stringEquals(const StringView& left, std::string_view right) {
  return stringEquals(left, right.data(), static_cast<int32_t>(right.size()));
}

inline bool stringSetContains(
    const StringView* table,
    int32_t tableSize,
    std::string_view value) {
  return stringSetContains(
      table, tableSize, value.data(), static_cast<int32_t>(value.size()));
}

/// Returns the bytes of a string set of 'values' with stringSetSize(n)
/// StringViews, where n is the number of distinct values. The size is a
/// multiple of 8.
std::string makeStringSet(const std::vector<std::string_view>& values);

/// Returns the bytes of 'values.size()' StringViews of 'values' with
/// non-inline bytes and offsets as in a string set. The size is a multiple of
/// 8.
std::string makeStringArray(const std::vector<std::string_view>& values);
#endif

} // namespace facebook::velox::wave
