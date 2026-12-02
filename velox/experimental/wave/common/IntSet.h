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

/// Sets of integers for membership tests on host and device. Included by
/// run-time generated kernels, so no host-only includes outside of the
/// !__CUDACC_RTC__ section.

#include "velox/experimental/wave/common/CompilerDefines.h"

#ifndef __CUDACC_RTC__
#include <cstdint>
#endif

namespace facebook::velox::wave {

/// Open addressing hash set of integers, as made by the isin() of torchwave.
/// A table of 'tableSize' elements of T has a flag in element 0 that is
/// non-zero if 0 is in the set, followed by a power of 2 of slots. A slot of 0
/// is empty. A collision goes to the next slot. The table is zeroed before
/// the first insert.
constexpr int64_t kIntHashSetEmpty = 0;

WAVE_DEVICE_HOST inline uint32_t intHashSetHash(int64_t value) {
  auto v = static_cast<uint64_t>(value);
  v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
  v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
  return static_cast<uint32_t>(v ^ (v >> 31));
}

/// Returns the number of elements of a table for up to 'numValues' distinct
/// values: the flag and a power of 2 of at least twice 'numValues' slots.
WAVE_DEVICE_HOST inline int32_t intHashSetSize(int32_t numValues) {
  int32_t numSlots = 2;
  while (numSlots < 2 * numValues) {
    numSlots *= 2;
  }
  return numSlots + 1;
}

/// Adds 'value' to 'table'. Not for concurrent inserts.
template <typename T>
WAVE_DEVICE_HOST inline void
intHashSetInsert(T* table, int32_t tableSize, T value) {
  if (value == static_cast<T>(kIntHashSetEmpty)) {
    table[0] = 1;
    return;
  }
  const auto mask = static_cast<uint32_t>(tableSize - 2);
  uint32_t slot = intHashSetHash(value) & mask;
  for (int32_t i = 0; i < tableSize - 1; ++i) {
    if (table[slot + 1] == static_cast<T>(kIntHashSetEmpty)) {
      table[slot + 1] = value;
      return;
    }
    if (table[slot + 1] == value) {
      return;
    }
    slot = (slot + 1) & mask;
  }
}

/// Returns true if 'value' is in 'table'.
template <typename T>
WAVE_DEVICE_HOST inline bool
intHashSetContains(const T* table, int32_t tableSize, T value) {
  if (value == static_cast<T>(kIntHashSetEmpty)) {
    return table[0] != 0;
  }
  const auto mask = static_cast<uint32_t>(tableSize - 2);
  uint32_t slot = intHashSetHash(value) & mask;
  for (int32_t i = 0; i < tableSize - 1; ++i) {
    const T entry = table[slot + 1];
    if (entry == value) {
      return true;
    }
    if (entry == static_cast<T>(kIntHashSetEmpty)) {
      return false;
    }
    slot = (slot + 1) & mask;
  }
  return false;
}

#ifdef __CUDACC__
__device__ inline int32_t
intHashSetCas(int32_t* address, int32_t compare, int32_t value) {
  return atomicCAS(address, compare, value);
}

__device__ inline int64_t
intHashSetCas(int64_t* address, int64_t compare, int64_t value) {
  return static_cast<int64_t>(atomicCAS(
      reinterpret_cast<unsigned long long*>(address),
      static_cast<unsigned long long>(compare),
      static_cast<unsigned long long>(value)));
}

/// Adds 'value' to 'table'. Threads may insert concurrently. T is int32_t or
/// int64_t.
template <typename T>
__device__ inline void
intHashSetInsertAtomic(T* table, int32_t tableSize, T value) {
  if (value == static_cast<T>(kIntHashSetEmpty)) {
    table[0] = 1;
    return;
  }
  const auto mask = static_cast<uint32_t>(tableSize - 2);
  uint32_t slot = intHashSetHash(value) & mask;
  for (int32_t i = 0; i < tableSize - 1; ++i) {
    const T old = intHashSetCas(
        &table[slot + 1], static_cast<T>(kIntHashSetEmpty), value);
    if (old == static_cast<T>(kIntHashSetEmpty) || old == value) {
      return;
    }
    slot = (slot + 1) & mask;
  }
}
#endif

/// Set of integers in [min, min + range] as a bitmap of range + 1 bits in
/// 64 bit words. Bit i is set if min + i is in the set.

/// Returns the number of words of a bitmap for 'range'.
WAVE_DEVICE_HOST inline int64_t intBitmapSetWords(uint64_t range) {
  return static_cast<int64_t>(range / 64 + 1);
}

/// Adds 'value', which is in [min, min + range], to 'bits'.
WAVE_DEVICE_HOST inline void
intBitmapSetInsert(uint64_t* bits, int64_t min, int64_t value) {
  const uint64_t offset =
      static_cast<uint64_t>(value) - static_cast<uint64_t>(min);
  bits[offset / 64] |= 1ULL << (offset & 63);
}

/// Returns true if 'value' is in the set of 'bits', 'min' and 'range'.
WAVE_DEVICE_HOST inline bool intBitmapSetContains(
    const uint64_t* bits,
    int64_t min,
    uint64_t range,
    int64_t value) {
  // Values below 'min' wrap around to above 'range'.
  const uint64_t offset =
      static_cast<uint64_t>(value) - static_cast<uint64_t>(min);
  return offset <= range && ((bits[offset / 64] >> (offset & 63)) & 1) != 0;
}

} // namespace facebook::velox::wave
