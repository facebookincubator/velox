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

/// Device side access to Nimble encoding trees. Each encoding is an accessor
/// type with
///   template <typename R> static R get(context, node, row)
/// that returns the value of 'row' of the encoding at node 'node' as R. A
/// chunk's tree is the nested accessor type, e.g.
/// NDict<NFbw<uint32_t>, NFbw<uint64_t>>. Nulls and filters of the top of a
/// tree go through NTop. Must only include headers that are registered for
/// NVRTC (see jit/make_headers.sh).

#include "velox/experimental/wave/dwio/decode/ColumnOps.cuh"

namespace facebook::velox::wave::detail {

/// Nimble EncodingType values.
struct NimbleEncoding {
  static constexpr uint8_t kTrivial = 0;
  static constexpr uint8_t kRle = 1;
  static constexpr uint8_t kDictionary = 2;
  static constexpr uint8_t kFixedBitWidth = 3;
  static constexpr uint8_t kNullable = 5;
  static constexpr uint8_t kSparseBool = 6;
  static constexpr uint8_t kVarint = 7;
  static constexpr uint8_t kDelta = 8;
  static constexpr uint8_t kConstant = 9;
  static constexpr uint8_t kMainlyConstant = 10;
  static constexpr uint8_t kSimdForBitpack = 14;
  static constexpr uint8_t kBlockBitPacking = 15;
  static constexpr uint8_t kDeltaBlock = 21;
  static constexpr uint8_t kBlockBitPackingV2 = 28;
};

/// Nimble DataType values.
struct NimbleDataType {
  static constexpr uint8_t kInt8 = 1;
  static constexpr uint8_t kUint8 = 2;
  static constexpr uint8_t kInt16 = 3;
  static constexpr uint8_t kUint16 = 4;
  static constexpr uint8_t kInt32 = 5;
  static constexpr uint8_t kUint32 = 6;
  static constexpr uint8_t kInt64 = 7;
  static constexpr uint8_t kUint64 = 8;
  static constexpr uint8_t kFloat = 9;
  static constexpr uint8_t kDouble = 10;
  static constexpr uint8_t kString = 12;
};

struct NimbleContext {
  const NimbleNode* nodes;
  const char* base;
  const char* aux;
};

/// Trivial and FixedBitWidth: 'bitWidth' bit values plus a baseline. T is the
/// physical type, uint32_t or uint64_t. Trivial has the full width and a 0
/// baseline.
template <typename T>
struct NFbw {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    const auto& n = c.nodes[node];
    return static_cast<R>(
        loadBits<T>(c.base + n.dataOffset, row, n.bitWidth, n.value));
  }
};

/// Reads the varint at 'data'. The low 7 bits of each byte come first and the
/// high bit is set on all but the last byte.
template <typename T>
__device__ T readVarint(const char* data) {
  T result = 0;
  for (int32_t shift = 0;; shift += 7) {
    const auto byte = static_cast<uint8_t>(*data++);
    result |= static_cast<T>(byte & 0x7f) << shift;
    if ((byte & 0x80) == 0) {
      return result;
    }
  }
}

/// Varint: varints plus a baseline. The aux data made by the prepare op has
/// the byte offset of each value.
template <typename T>
struct NVarint {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    const auto& n = c.nodes[node];
    auto* offsets = reinterpret_cast<const int32_t*>(c.aux + n.aux);
    return static_cast<R>(
        readVarint<T>(c.base + n.dataOffset + offsets[row]) +
        static_cast<T>(n.value));
  }
};

/// Returns value 'row' of a SimdForBitpack node. The values are groups of 32
/// at 'bitWidth' bits back to back, and the first group of a sliced stream
/// has fewer rows at the start of its 32 slots.
template <typename T>
__device__ T
simdForValue(const NimbleContext& c, const NimbleNode& n, int32_t row) {
  if (n.bitWidth == 0) {
    return static_cast<T>(n.value);
  }
  const int32_t slot = row < n.extra ? row : row + 32 - n.extra;
  return loadBits<T>(c.base + n.dataOffset, slot, n.bitWidth, n.value);
}

/// SimdForBitpack: residuals from a baseline in groups of 32.
template <typename T>
struct NSimdFor {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    return static_cast<R>(simdForValue<T>(c, c.nodes[node], row));
  }
};

/// Returns value 'row' of a Trivial, FixedBitWidth, Constant, Varint,
/// SimdForBitpack, Delta or DeltaBlock node of unsigned values of up to 64
/// bits. The values of Delta and DeltaBlock are made by their prepare op.
inline __device__ uint64_t
nimbleLeaf(const NimbleContext& c, int32_t node, int32_t row) {
  const auto& n = c.nodes[node];
  switch (n.encoding) {
    case NimbleEncoding::kConstant:
      return n.value;
    case NimbleEncoding::kDelta:
    case NimbleEncoding::kDeltaBlock:
      return reinterpret_cast<const uint64_t*>(c.aux + n.aux)[row];
    case NimbleEncoding::kVarint: {
      auto* offsets = reinterpret_cast<const int32_t*>(c.aux + n.aux);
      return readVarint<uint64_t>(c.base + n.dataOffset + offsets[row]) +
          n.value;
    }
    case NimbleEncoding::kSimdForBitpack:
      return simdForValue<uint64_t>(c, n, row);
    default:
      return loadBits<uint64_t>(
          c.base + n.dataOffset, row, n.bitWidth, n.value);
  }
}

/// Returns value 'row' of a BlockBitPacking node. Each block has a baseline,
/// a bit width and the offset of its values in the payload. A bit width of 0
/// is a block of the baseline and 255 a block of raw values. Only the first
/// block may have fewer rows than the others.
template <typename T>
__device__ T
blockBitsValue(const NimbleContext& c, const NimbleNode& n, int32_t row) {
  const auto blockSize = static_cast<int32_t>(n.value & 0xffffffff);
  const auto firstBlockRows = static_cast<int32_t>(n.value >> 32);
  int32_t block = 0;
  int32_t rowInBlock = row;
  if (row >= firstBlockRows) {
    block = 1 + (row - firstBlockRows) / blockSize;
    rowInBlock = (row - firstBlockRows) % blockSize;
  }
  const auto bitWidth =
      static_cast<int32_t>(nimbleLeaf(c, n.children[1], block));
  const auto baseline = nimbleLeaf(c, n.children[0], block);
  if (bitWidth == 0) {
    return static_cast<T>(baseline);
  }
  const char* data = c.base + n.dataOffset + nimbleLeaf(c, n.extra, block);
  if (bitWidth == 255) {
    return loadBits<T>(data, rowInBlock, n.bitWidth);
  }
  return loadBits<T>(data, rowInBlock, bitWidth, baseline);
}

/// BlockBitPacking: blocks of residuals from a baseline of the block.
template <typename T>
struct NBlockBits {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    return static_cast<R>(blockBitsValue<T>(c, c.nodes[node], row));
  }
};

struct NConstant {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t) {
    return static_cast<R>(c.nodes[node].value);
  }
};

template <typename Indices, typename Alphabet>
struct NDict {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    const auto& n = c.nodes[node];
    auto index = Indices::template get<uint32_t>(c, n.children[1], row);
    return Alphabet::template get<R>(c, n.children[0], index);
  }
};

/// Returns the run of 'row' of RLE node 'n' by binary search in the run ends
/// made by the prepare op.
inline __device__ int32_t
rleRun(const NimbleContext& c, const NimbleNode& n, int32_t row) {
  auto* ends = reinterpret_cast<const int32_t*>(c.aux + n.aux);
  int32_t low = 0;
  int32_t high = c.nodes[n.children[0]].numRows - 1;
  while (low < high) {
    const int32_t middle = (low + high) / 2;
    if (ends[middle] < row) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

/// Returns the bitmap of the runs of RLE node 'n' that pass the filter. It
/// follows the run ends in the aux data if 'n' has kRunFilter.
inline __device__ const uint32_t* rleRunFilterBits(
    const NimbleContext& c,
    const NimbleNode& n) {
  const int32_t numRuns = c.nodes[n.children[0]].numRows;
  return reinterpret_cast<const uint32_t*>(
      c.aux + n.aux +
      roundUp(numRuns * static_cast<int32_t>(sizeof(int32_t)), 8));
}

/// Values of runs. The run of a row is found by binary search in the run
/// ends made by the prepare op.
template <typename Values>
struct NRle {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    const auto& n = c.nodes[node];
    return Values::template get<R>(c, n.children[1], rleRun(c, n, row));
  }
};

/// Delta and DeltaBlock. The prepare op writes the value of each row to the
/// aux data as 64 bits. A value of fewer bits is the low bits.
struct NDelta {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    return static_cast<R>(
        reinterpret_cast<const uint64_t*>(c.aux + c.nodes[node].aux)[row]);
  }
};

/// The common value or the next of the other values. The aux bitmap has the
/// rows with other values.
template <typename Others>
struct NMainlyConstant {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    const auto& n = c.nodes[node];
    RankBitmap others(c.aux + n.aux, n.numRows);
    if (!others.isSet(row)) {
      return static_cast<R>(n.value);
    }
    return Others::template get<R>(c, n.children[1], others.rank(row));
  }
};

/// Non-null values and nulls. The aux bitmap has the non-null rows.
template <typename Values>
struct NNullable {};

/// Trivial strings: the bytes of all strings and an encoding of their lengths.
/// The aux data is the offset of each string and the end of the last one.
/// Values are StringViews.
struct NString {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    const auto& n = c.nodes[node];
    auto* offsets = reinterpret_cast<const int32_t*>(c.aux + n.aux);
    const int32_t begin = offsets[row];
    return static_cast<R>(makeStringView(
        c.base + n.dataOffset + begin, offsets[row + 1] - begin));
  }
};

/// A constant string. 'value' is its size and 'dataOffset' its position.
struct NConstantString {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t) {
    const auto& n = c.nodes[node];
    return static_cast<R>(
        makeStringView(c.base + n.dataOffset, static_cast<int32_t>(n.value)));
  }
};

/// MainlyConstant of strings. The common string is like NConstantString.
template <typename Others>
struct NMainlyConstantString {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    const auto& n = c.nodes[node];
    RankBitmap others(c.aux + n.aux, n.numRows);
    if (!others.isSet(row)) {
      return static_cast<R>(
          makeStringView(c.base + n.dataOffset, static_cast<int32_t>(n.value)));
    }
    return Others::template get<R>(c, n.children[1], others.rank(row));
  }
};

/// Reads the top of a chunk's tree, with nulls and filters. 'read' returns
/// false for a null. 'readFiltered' returns true if the row passes the filter
/// and sets 'nonNull'.
template <typename Accessor>
struct NTop {
  template <typename R>
  static __device__ bool
  read(const NimbleContext& c, int32_t node, int32_t row, R& value) {
    value = Accessor::template get<R>(c, node, row);
    return true;
  }

  template <typename R, WaveFilterKind kFilterKind>
  static __device__ bool readFiltered(
      const NimbleContext& c,
      int32_t node,
      int32_t row,
      const GpuDecode* op,
      R& value,
      bool& nonNull) {
    value = Accessor::template get<R>(c, node, row);
    nonNull = true;
    return ColumnFilter<R, kFilterKind>::test(op, value);
  }
};

template <typename Values>
struct NTop<NNullable<Values>> {
  template <typename R>
  static __device__ bool
  read(const NimbleContext& c, int32_t node, int32_t row, R& value) {
    const auto& n = c.nodes[node];
    RankBitmap nonNulls(c.aux + n.aux, n.numRows);
    if (!nonNulls.isSet(row)) {
      return false;
    }
    return NTop<Values>::template read<R>(
        c, n.children[0], nonNulls.rank(row), value);
  }

  template <typename R, WaveFilterKind kFilterKind>
  static __device__ bool readFiltered(
      const NimbleContext& c,
      int32_t node,
      int32_t row,
      const GpuDecode* op,
      R& value,
      bool& nonNull) {
    const auto& n = c.nodes[node];
    RankBitmap nonNulls(c.aux + n.aux, n.numRows);
    if (!nonNulls.isSet(row)) {
      nonNull = false;
      return op->nullsAllowed;
    }
    return NTop<Values>::template readFiltered<R, kFilterKind>(
        c, n.children[0], nonNulls.rank(row), op, value, nonNull);
  }
};

/// Tests the filter on the alphabet bitmap made by the prepare op and reads
/// the value only for passing rows.
template <typename Indices, typename Alphabet>
struct NTop<NDict<Indices, Alphabet>> {
  template <typename R>
  static __device__ bool
  read(const NimbleContext& c, int32_t node, int32_t row, R& value) {
    value = NDict<Indices, Alphabet>::template get<R>(c, node, row);
    return true;
  }

  template <typename R, WaveFilterKind kFilterKind>
  static __device__ bool readFiltered(
      const NimbleContext& c,
      int32_t node,
      int32_t row,
      const GpuDecode* op,
      R& value,
      bool& nonNull) {
    const auto& n = c.nodes[node];
    nonNull = true;
    if (n.aux < 0) {
      value = NDict<Indices, Alphabet>::template get<R>(c, node, row);
      return ColumnFilter<R, kFilterKind>::test(op, value);
    }
    auto index = Indices::template get<uint32_t>(c, n.children[1], row);
    auto* passing = reinterpret_cast<const uint64_t*>(c.aux + n.aux);
    if (((passing[index >> 6] >> (index & 63)) & 1) == 0) {
      return false;
    }
    value = Alphabet::template get<R>(c, n.children[0], index);
    return true;
  }
};

template <typename R, WaveFilterKind kFilterKind>
__device__ bool
testWithVerdict(const NimbleNode& n, const GpuDecode* op, R value) {
  if (n.flags & NimbleNodeFlags::kHasVerdict) {
    return (n.flags & NimbleNodeFlags::kPasses) != 0;
  }
  return ColumnFilter<R, kFilterKind>::test(op, value);
}

template <>
struct NTop<NConstant> {
  template <typename R>
  static __device__ bool
  read(const NimbleContext& c, int32_t node, int32_t row, R& value) {
    value = NConstant::template get<R>(c, node, row);
    return true;
  }

  template <typename R, WaveFilterKind kFilterKind>
  static __device__ bool readFiltered(
      const NimbleContext& c,
      int32_t node,
      int32_t row,
      const GpuDecode* op,
      R& value,
      bool& nonNull) {
    nonNull = true;
    value = NConstant::template get<R>(c, node, row);
    return testWithVerdict<R, kFilterKind>(c.nodes[node], op, value);
  }
};

template <typename Others>
struct NTop<NMainlyConstant<Others>> {
  template <typename R>
  static __device__ bool
  read(const NimbleContext& c, int32_t node, int32_t row, R& value) {
    value = NMainlyConstant<Others>::template get<R>(c, node, row);
    return true;
  }

  template <typename R, WaveFilterKind kFilterKind>
  static __device__ bool readFiltered(
      const NimbleContext& c,
      int32_t node,
      int32_t row,
      const GpuDecode* op,
      R& value,
      bool& nonNull) {
    const auto& n = c.nodes[node];
    nonNull = true;
    RankBitmap others(c.aux + n.aux, n.numRows);
    if (!others.isSet(row)) {
      value = static_cast<R>(n.value);
      return testWithVerdict<R, kFilterKind>(n, op, value);
    }
    value = Others::template get<R>(c, n.children[1], others.rank(row));
    return ColumnFilter<R, kFilterKind>::test(op, value);
  }
};

/// Tests the filter on the bit of the run of the row if the prepare op tested
/// the values of the runs, and reads the value only for passing rows.
template <typename Values>
struct NTop<NRle<Values>> {
  template <typename R>
  static __device__ bool
  read(const NimbleContext& c, int32_t node, int32_t row, R& value) {
    value = NRle<Values>::template get<R>(c, node, row);
    return true;
  }

  template <typename R, WaveFilterKind kFilterKind>
  static __device__ bool readFiltered(
      const NimbleContext& c,
      int32_t node,
      int32_t row,
      const GpuDecode* op,
      R& value,
      bool& nonNull) {
    const auto& n = c.nodes[node];
    nonNull = true;
    if ((n.flags & NimbleNodeFlags::kRunFilter) == 0) {
      value = NRle<Values>::template get<R>(c, node, row);
      return ColumnFilter<R, kFilterKind>::test(op, value);
    }
    const int32_t run = rleRun(c, n, row);
    if (((rleRunFilterBits(c, n)[run >> 5] >> (run & 31)) & 1) == 0) {
      return false;
    }
    value = Values::template get<R>(c, n.children[1], run);
    return true;
  }
};

/// Reads the top of the tree of accessor 'shape' of Accessors.
template <typename R, typename First, typename... Rest>
__device__ bool nimbleRead(
    int32_t shape,
    const NimbleContext& c,
    int32_t node,
    int32_t row,
    R& value) {
  if constexpr (sizeof...(Rest) == 0) {
    return NTop<First>::template read<R>(c, node, row, value);
  } else {
    if (shape == 0) {
      return NTop<First>::template read<R>(c, node, row, value);
    }
    return nimbleRead<R, Rest...>(shape - 1, c, node, row, value);
  }
}

template <
    typename R,
    WaveFilterKind kFilterKind,
    typename First,
    typename... Rest>
__device__ bool nimbleReadFiltered(
    int32_t shape,
    const NimbleContext& c,
    int32_t node,
    int32_t row,
    const GpuDecode* op,
    R& value,
    bool& nonNull) {
  if constexpr (sizeof...(Rest) == 0) {
    return NTop<First>::template readFiltered<R, kFilterKind>(
        c, node, row, op, value, nonNull);
  } else {
    if (shape == 0) {
      return NTop<First>::template readFiltered<R, kFilterKind>(
          c, node, row, op, value, nonNull);
    }
    return nimbleReadFiltered<R, kFilterKind, Rest...>(
        shape - 1, c, node, row, op, value, nonNull);
  }
}

/// The format type of decodeColumn() for Nimble encoding trees.
struct NimbleFormat {
  static __device__ NimbleContext context(const GpuDecode* op) {
    const auto& nimble = op->data.nimble;
    return {nimble.nodes, nimble.column.base, nimble.column.aux};
  }

  template <typename R, typename... Accessors>
  static __device__ bool read(
      int32_t shape,
      const NimbleContext& c,
      int32_t node,
      int32_t row,
      R& value) {
    return nimbleRead<R, Accessors...>(shape, c, node, row, value);
  }

  template <typename R, WaveFilterKind kFilterKind, typename... Accessors>
  static __device__ bool readFiltered(
      int32_t shape,
      const NimbleContext& c,
      int32_t node,
      int32_t row,
      const GpuDecode* op,
      R& value,
      bool& nonNull) {
    return nimbleReadFiltered<R, kFilterKind, Accessors...>(
        shape, c, node, row, op, value, nonNull);
  }
};
/// Returns value 'row' of a node of unsigned values of up to 64 bits with an
/// encoding of nimbleLeaf() or BlockBitPacking. Used by prepare ops, where
/// the encoding of a child is not a template parameter.
inline __device__ uint64_t
nimbleScalar(const NimbleContext& c, int32_t node, int32_t row) {
  const auto& n = c.nodes[node];
  if (n.encoding == NimbleEncoding::kBlockBitPacking ||
      n.encoding == NimbleEncoding::kBlockBitPackingV2) {
    return blockBitsValue<uint64_t>(c, n, row);
  }
  return nimbleLeaf(c, node, row);
}

/// Reads integers with nimbleScalar(). The accessor of the children of bool
/// encodings whose encoding is not a template parameter.
struct NScalar {
  template <typename R>
  static __device__ R get(const NimbleContext& c, int32_t node, int32_t row) {
    return static_cast<R>(nimbleScalar(c, node, row));
  }
};

/// Bool encodings of nulls and isCommon flags. setBits() sets bits [first,
/// first + numRows) of 'bits' for the rows whose value is 'polarity'.
struct NBoolTrivial {
  template <int32_t kBlockSize>
  static __device__ void setBits(
      const NimbleContext& c,
      int32_t node,
      int32_t first,
      int32_t numRows,
      bool polarity,
      uint64_t* bits,
      int32_t* /*temp*/) {
    const auto& n = c.nodes[node];
    setBitsFrom<kBlockSize>(bits, first, numRows, [&](int32_t row) {
      auto value = loadBits64(c.base + n.dataOffset, row, 64);
      return polarity ? value : ~value;
    });
  }
};

struct NBoolConstant {
  template <int32_t kBlockSize>
  static __device__ void setBits(
      const NimbleContext& c,
      int32_t node,
      int32_t first,
      int32_t numRows,
      bool polarity,
      uint64_t* bits,
      int32_t* /*temp*/) {
    const uint64_t value = (c.nodes[node].value != 0) == polarity ? ~0ULL : 0;
    setBitsFrom<kBlockSize>(
        bits, first, numRows, [&](int32_t) { return value; });
  }
};

/// The rows at 'Positions' have 'value', the others the opposite.
template <typename Positions>
struct NSparseBool {
  template <int32_t kBlockSize>
  static __device__ void setBits(
      const NimbleContext& c,
      int32_t node,
      int32_t first,
      int32_t numRows,
      bool polarity,
      uint64_t* bits,
      int32_t* /*temp*/) {
    const auto& n = c.nodes[node];
    const bool sparse = n.value != 0;
    const uint64_t others = sparse == polarity ? 0 : ~0ULL;
    setBitsFrom<kBlockSize>(
        bits, first, numRows, [&](int32_t) { return others; });
    __syncthreads();
    const int32_t numPositions = c.nodes[n.children[0]].numRows;
    for (auto i = threadIdx.x; i < numPositions; i += kBlockSize) {
      const auto position =
          Positions::template get<int32_t>(c, n.children[0], i);
      if (position < numRows) {
        setBitRange(
            bits, first + position, first + position + 1, sparse == polarity);
      }
    }
  }
};

/// Runs of 'Lengths' alternate, starting with the initial value in 'value'.
template <typename Lengths>
struct NBoolRle {
  template <int32_t kBlockSize>
  static __device__ void setBits(
      const NimbleContext& c,
      int32_t node,
      int32_t first,
      int32_t /*numRows*/,
      bool polarity,
      uint64_t* bits,
      int32_t* temp) {
    const auto& n = c.nodes[node];
    __shared__ int32_t total;
    const int32_t numRuns = c.nodes[n.children[0]].numRows;
    const bool initial = n.value != 0;
    int32_t start = 0;
    for (int32_t firstRun = 0; firstRun < numRuns; firstRun += kBlockSize) {
      const auto runIdx = firstRun + threadIdx.x;
      const int32_t length = runIdx < numRuns
          ? Lengths::template get<int32_t>(c, n.children[0], runIdx)
          : 0;
      const int32_t offset =
          start + exclusiveSum<int32_t, kBlockSize>(length, &total, temp);
      if (runIdx < numRuns) {
        const bool value = (initial != ((runIdx & 1) != 0)) == polarity;
        setBitRange(bits, first + offset, first + offset + length, value);
      }
      start += total;
      __syncthreads();
    }
  }
};

/// Like Bools::setBits() for a bool node whose encoding is known only at run
/// time.
template <int32_t kBlockSize>
__device__ void nimbleBoolBits(
    const NimbleContext& c,
    int32_t node,
    int32_t first,
    int32_t numRows,
    bool polarity,
    uint64_t* bits,
    int32_t* temp) {
  switch (c.nodes[node].encoding) {
    case NimbleEncoding::kTrivial:
      NBoolTrivial::setBits<kBlockSize>(
          c, node, first, numRows, polarity, bits, temp);
      break;
    case NimbleEncoding::kConstant:
      NBoolConstant::setBits<kBlockSize>(
          c, node, first, numRows, polarity, bits, temp);
      break;
    case NimbleEncoding::kSparseBool:
      NSparseBool<NScalar>::setBits<kBlockSize>(
          c, node, first, numRows, polarity, bits, temp);
      break;
    case NimbleEncoding::kRle:
      NBoolRle<NScalar>::setBits<kBlockSize>(
          c, node, first, numRows, polarity, bits, temp);
      break;
  }
}

// Prepare ops. Each makes the aux data of one node, or of a stream of
// lengths or struct nulls, in one TB. The encodings of the children are
// template parameters. A prepare op of a node runs after the prepare ops of
// the nodes below it. See DecodeSignature::call().

inline __device__ NimbleContext prepareContext(const GpuDecode* op) {
  const auto& nimble = op->data.nimble;
  return {nimble.nodes, nimble.column.base, nimble.column.aux};
}

/// Makes the element starts and null flags of the rows of the lengths stream
/// of an array or map in 'offsets': the exclusive sum of the lengths of the
/// stream rows before each row, then the end of the last row, then a null
/// flag per row. 'Accessors' are the shapes of the chunks.
template <int32_t kBlockSize, typename... Accessors>
__device__ void prepareLengths(GpuDecode* op) {
  const auto& nimble = op->data.nimble;
  const auto c = prepareContext(op);
  auto* offsets = nimble.column.offsets;
  auto* nulls =
      reinterpret_cast<uint8_t*>(offsets + nimble.column.streamRows + 1);
  __shared__ int32_t total;
  int32_t start = 0;
  for (auto i = 0; i < nimble.column.numChunks; ++i) {
    const auto& chunk = nimble.column.chunks[i];
    const int32_t numRows = c.nodes[chunk.root].numRows;
    for (int32_t first = 0; first < numRows; first += kBlockSize) {
      const auto row = first + threadIdx.x;
      uint32_t length = 0;
      bool nonNull = false;
      if (row < numRows) {
        nonNull = nimbleRead<uint32_t, Accessors...>(
            chunk.shape, c, chunk.root, row, length);
        nulls[chunk.firstRow + row] = nonNull ? kNotNull : kNull;
      }
      const int32_t offset =
          start +
          exclusiveSum<int32_t, kBlockSize>(
              nonNull ? static_cast<int32_t>(length) : 0, &total, op->temp);
      if (row < numRows) {
        offsets[chunk.firstRow + row] = offset;
      }
      start += total;
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) {
    offsets[nimble.column.streamRows] = start;
  }
  __syncthreads();
}

/// Makes the element starts, ends and null flags of the rows of the offsets
/// stream of an array with offsets in 'offsets'. The value of a row is the
/// index of its distinct array, whose element starts are in 'arrayStarts'.
/// Rows with the same index share elements, so each row has its own end. See
/// lengthsEndsOffset(). An index past the distinct arrays makes an empty
/// array instead of reading out of bounds.
template <int32_t kBlockSize, typename... Accessors>
__device__ void prepareArrayOffsets(GpuDecode* op) {
  const auto& nimble = op->data.nimble;
  const auto c = prepareContext(op);
  const int32_t streamRows = nimble.column.streamRows;
  auto* starts = nimble.column.offsets;
  auto* nulls = reinterpret_cast<uint8_t*>(starts + streamRows + 1);
  auto* ends = reinterpret_cast<int32_t*>(
      reinterpret_cast<char*>(starts) + lengthsEndsOffset(streamRows));
  for (auto i = 0; i < nimble.column.numChunks; ++i) {
    const auto& chunk = nimble.column.chunks[i];
    const int32_t numRows = c.nodes[chunk.root].numRows;
    for (auto row = threadIdx.x; row < numRows; row += kBlockSize) {
      uint32_t index = 0;
      const bool nonNull = nimbleRead<uint32_t, Accessors...>(
          chunk.shape, c, chunk.root, row, index);
      int32_t start = 0;
      int32_t end = 0;
      if (nonNull && index < nimble.numArrays) {
        start = nimble.arrayStarts[index];
        end = nimble.arrayStarts[index + 1];
      }
      starts[chunk.firstRow + row] = start;
      ends[chunk.firstRow + row] = end;
      nulls[chunk.firstRow + row] = nonNull ? kNotNull : kNull;
    }
  }
  if (threadIdx.x == 0) {
    starts[streamRows] = 0;
  }
  __syncthreads();
}

/// Makes the rank bitmap of the non-null rows of a struct from the bool
/// encodings of its chunks. The bitmap is at the start of the aux data.
template <int32_t kBlockSize>
__device__ void prepareStructNulls(GpuDecode* op) {
  const auto& nimble = op->data.nimble;
  const auto c = prepareContext(op);
  const auto& last = nimble.column.chunks[nimble.column.numChunks - 1];
  const int32_t numRows = last.firstRow + c.nodes[last.root].numRows;
  auto* bits = reinterpret_cast<uint64_t*>(
      nimble.column.aux + RankBitmap::countBytes(numRows));
  for (auto i = 0; i < nimble.column.numChunks; ++i) {
    const auto& chunk = nimble.column.chunks[i];
    nimbleBoolBits<kBlockSize>(
        c,
        chunk.root,
        chunk.firstRow,
        c.nodes[chunk.root].numRows,
        true,
        bits,
        op->temp);
    __syncthreads();
  }
  rankCounts<kBlockSize>(
      numRows, bits, reinterpret_cast<int32_t*>(nimble.column.aux), op->temp);
  __syncthreads();
}

/// Makes the offset of each string of a Trivial string node and the end of
/// the last from the lengths in child 0.
template <int32_t kBlockSize, typename Lengths>
__device__ void prepareStringOffsets(GpuDecode* op) {
  const auto c = prepareContext(op);
  const auto& n = c.nodes[op->data.nimble.node];
  auto* offsets =
      reinterpret_cast<int32_t*>(op->data.nimble.column.aux + n.aux);
  __shared__ int32_t total;
  int32_t start = 0;
  for (int32_t first = 0; first < n.numRows; first += kBlockSize) {
    const auto row = first + threadIdx.x;
    const int32_t length = row < n.numRows
        ? Lengths::template get<int32_t>(c, n.children[0], row)
        : 0;
    const int32_t offset =
        start + exclusiveSum<int32_t, kBlockSize>(length, &total, op->temp);
    if (row <= n.numRows) {
      offsets[row] = offset;
    }
    start += total;
    __syncthreads();
  }
  if (n.numRows % kBlockSize == 0 && threadIdx.x == 0) {
    offsets[n.numRows] = start;
  }
  __syncthreads();
}

/// Makes the rank bitmap of the non-null rows of a Nullable node if
/// 'kNullable', else of the rows with other values of a MainlyConstant node.
/// 'Bools' is the encoding of the nulls or isCommon flags.
template <int32_t kBlockSize, bool kNullable, typename Bools>
__device__ void prepareRankBitmap(GpuDecode* op) {
  const auto c = prepareContext(op);
  const auto& n = c.nodes[op->data.nimble.node];
  char* aux = op->data.nimble.column.aux + n.aux;
  auto* counts = reinterpret_cast<int32_t*>(aux);
  auto* bits =
      reinterpret_cast<uint64_t*>(aux + RankBitmap::countBytes(n.numRows));
  Bools::template setBits<kBlockSize>(
      c,
      n.children[kNullable ? 1 : 0],
      0,
      n.numRows,
      kNullable,
      bits,
      op->temp);
  __syncthreads();
  rankCounts<kBlockSize>(n.numRows, bits, counts, op->temp);
  __syncthreads();
}

/// Writes the last row of each run of RLE node 'n' to its aux data from the
/// run lengths in child 0.
template <int32_t kBlockSize, typename Lengths>
__device__ void
makeRunEnds(GpuDecode* op, const NimbleContext& c, const NimbleNode& n) {
  auto* ends = reinterpret_cast<int32_t*>(op->data.nimble.column.aux + n.aux);
  __shared__ int32_t total;
  const int32_t numRuns = c.nodes[n.children[0]].numRows;
  int32_t start = 0;
  for (int32_t first = 0; first < numRuns; first += kBlockSize) {
    const auto runIdx = first + threadIdx.x;
    const int32_t length = runIdx < numRuns
        ? Lengths::template get<int32_t>(c, n.children[0], runIdx)
        : 0;
    const int32_t end =
        start + inclusiveSum<int32_t, kBlockSize>(length, &total, op->temp);
    if (runIdx < numRuns) {
      ends[runIdx] = end - 1;
    }
    start += total;
    __syncthreads();
  }
  __syncthreads();
}

/// Makes the last row of each run of an RLE node from the run lengths in
/// child 0.
template <int32_t kBlockSize, typename Lengths>
__device__ void prepareRunEnds(GpuDecode* op) {
  const auto c = prepareContext(op);
  makeRunEnds<kBlockSize, Lengths>(op, c, c.nodes[op->data.nimble.node]);
}

/// Returns true if 'value' passes the filter of 'op'. A number is tested as
/// 'Tested': a float or double as its bits, an integer as its signed or
/// unsigned value.
template <typename Tested, WaveFilterKind kFilterKind, typename T>
__device__ bool testPrepared(const GpuDecode* op, T value) {
  return testFilter<Tested, kFilterKind>(op, static_cast<Tested>(value));
}

template <typename Tested, WaveFilterKind kFilterKind>
__device__ bool testPrepared(const GpuDecode* op, StringView value) {
  return ColumnFilter<StringView, kFilterKind>::test(op, value);
}

/// Like prepareRunEnds() and tests the filter of 'op' on the value of each
/// run. Writes a bit per run that passes after the run ends. The values are
/// of T, read with 'Values', and are tested as 'Tested'. See kRunFilter.
template <
    int32_t kBlockSize,
    WaveFilterKind kFilterKind,
    typename T,
    typename Tested,
    typename Lengths,
    typename Values>
__device__ void prepareRunFilter(GpuDecode* op) {
  const auto c = prepareContext(op);
  const auto& n = c.nodes[op->data.nimble.node];
  makeRunEnds<kBlockSize, Lengths>(op, c, n);
  const int32_t numRuns = c.nodes[n.children[0]].numRows;
  auto* passing = const_cast<uint32_t*>(rleRunFilterBits(c, n));
  for (int32_t first = 0; first < numRuns; first += kBlockSize) {
    const auto run = first + threadIdx.x;
    bool pass = false;
    if (run < numRuns) {
      pass = testPrepared<Tested, kFilterKind>(
          op, Values::template get<T>(c, n.children[1], run));
    }
    const uint32_t ballot = __ballot_sync(0xffffffff, pass);
    if ((threadIdx.x & 31) == 0) {
      passing[run / 32] = ballot;
    }
  }
  __syncthreads();
}

/// Writes the values of 'numRows' rows that are runs of deltas to 'values'.
/// Row 'row' starts a run if 'isStart(row)'. The first row starts a run. The
/// value of the row that starts run k is 'base(k)'. The value of another row
/// is the value of the row before it plus 'delta(row, k)', where k is the
/// number of runs that start at or before 'row'. Sums wrap. 'runBases' gets
/// a number per run.
template <
    int32_t kBlockSize,
    typename IsStart,
    typename DeltaAt,
    typename BaseAt>
__device__ void materializeDeltas(
    int32_t numRows,
    uint64_t* values,
    uint64_t* runBases,
    int32_t* temp,
    IsStart isStart,
    DeltaAt delta,
    BaseAt base) {
  __shared__ int32_t totalStarts;
  __shared__ uint64_t totalDelta;
  int32_t startsBefore = 0;
  uint64_t sumBefore = 0;
  for (int32_t first = 0; first < numRows; first += kBlockSize) {
    const auto row = first + threadIdx.x;
    const bool valid = row < numRows;
    const bool start = valid && isStart(row);
    const int32_t numStarts = startsBefore +
        inclusiveSum<int32_t, kBlockSize>(start, &totalStarts, temp);
    const uint64_t rowDelta = valid && !start ? delta(row, numStarts) : 0;
    const uint64_t sum =
        sumBefore +
        inclusiveSum<uint64_t, kBlockSize>(
            rowDelta, &totalDelta, reinterpret_cast<uint64_t*>(temp));
    // The value of a row is the base of its run plus the deltas since the
    // start of the run. runBases[k - 1] is the base of run k less the sum of
    // the deltas up to its start.
    if (start) {
      runBases[numStarts - 1] = base(numStarts - 1) - sum;
    }
    __syncthreads();
    if (valid) {
      values[row] = runBases[numStarts - 1] + sum;
    }
    startsBefore += totalStarts;
    sumBefore += totalDelta;
    __syncthreads();
  }
}

/// Writes the value of each row of a Delta node to its aux data. A row is a
/// restatement or the value of the row before it plus a delta. Children 0
/// and 1 are the deltas and the restatements and 'extra' is the
/// is-restatement flags. The aux data is the values, then a number per
/// restatement, then a bitmap of the restatements.
template <
    int32_t kBlockSize,
    typename Deltas,
    typename Restatements,
    typename Bools>
__device__ void prepareDelta(GpuDecode* op) {
  const auto c = prepareContext(op);
  const auto& n = c.nodes[op->data.nimble.node];
  auto* values =
      reinterpret_cast<uint64_t*>(op->data.nimble.column.aux + n.aux);
  auto* runBases = values + n.numRows;
  auto* isRestatement = runBases + c.nodes[n.children[1]].numRows;
  Bools::template setBits<kBlockSize>(
      c, n.extra, 0, n.numRows, true, isRestatement, op->temp);
  __syncthreads();
  materializeDeltas<kBlockSize>(
      n.numRows,
      values,
      runBases,
      op->temp,
      [&](int32_t row) {
        return ((isRestatement[row >> 6] >> (row & 63)) & 1) != 0;
      },
      [&](int32_t row, int32_t numStarts) {
        // There is a delta for each row that is not a restatement.
        return Deltas::template get<uint64_t>(
            c, n.children[0], row - numStarts);
      },
      [&](int32_t run) {
        return Restatements::template get<uint64_t>(c, n.children[1], run);
      });
  __syncthreads();
}

/// Writes the value of each row of a DeltaBlock node to its aux data. Each
/// block of 'value' rows starts with the base of the block and the other
/// rows add a delta of the block's bit width to the row before them. The
/// aux data is the values, then a number per block.
template <int32_t kBlockSize>
__device__ void prepareDeltaBlock(GpuDecode* op) {
  const auto c = prepareContext(op);
  const auto& n = c.nodes[op->data.nimble.node];
  auto* values =
      reinterpret_cast<uint64_t*>(op->data.nimble.column.aux + n.aux);
  const auto blockSize = static_cast<int32_t>(n.value);
  // The base value, payload offset and bit width of each block.
  const auto* blocks = reinterpret_cast<const uint64_t*>(c.base + n.dataOffset);
  materializeDeltas<kBlockSize>(
      n.numRows,
      values,
      values + n.numRows,
      op->temp,
      [&](int32_t row) { return row % blockSize == 0; },
      [&](int32_t row, int32_t numStarts) {
        const auto* block = blocks + 3 * (numStarts - 1);
        const auto bitWidth = static_cast<uint32_t>(block[2]);
        if (bitWidth == 0) {
          return uint64_t{0};
        }
        return static_cast<uint64_t>(loadBits<uint64_t>(
            c.base + block[1], row % blockSize - 1, bitWidth));
      },
      [&](int32_t block) { return blocks[3 * block]; });
  __syncthreads();
}

/// Makes the byte offset of each value of a Varint node. The offset of a value
/// is one past the last byte of the value before it. A last byte has the high
/// bit clear.
template <int32_t kBlockSize>
__device__ void prepareVarintOffsets(GpuDecode* op) {
  const auto c = prepareContext(op);
  const auto& n = c.nodes[op->data.nimble.node];
  auto* offsets =
      reinterpret_cast<int32_t*>(op->data.nimble.column.aux + n.aux);
  auto* bytes = reinterpret_cast<const uint8_t*>(c.base + n.dataOffset);
  __shared__ int32_t total;
  if (threadIdx.x == 0) {
    offsets[0] = 0;
  }
  int32_t numValues = 0;
  for (int32_t first = 0; first < n.extra; first += kBlockSize) {
    const auto position = first + threadIdx.x;
    const bool isLast = position < n.extra && (bytes[position] & 0x80) == 0;
    const int32_t index =
        numValues + exclusiveSum<int32_t, kBlockSize>(isLast, &total, op->temp);
    if (isLast && index + 1 < n.numRows) {
      offsets[index + 1] = position + 1;
    }
    numValues += total;
    __syncthreads();
  }
  __syncthreads();
}

/// Sets a bit for each entry of the alphabet of a Dictionary node that passes
/// the filter of 'op'. The alphabet has values of T read with 'Alphabet'. A
/// value is tested as 'Tested': floats and doubles as their bits, integers as
/// their signed or unsigned value.
template <
    int32_t kBlockSize,
    WaveFilterKind kFilterKind,
    typename T,
    typename Tested,
    typename Alphabet>
__device__ void prepareAlphabet(GpuDecode* op) {
  const auto c = prepareContext(op);
  const auto& n = c.nodes[op->data.nimble.node];
  const int32_t numValues = c.nodes[n.children[0]].numRows;
  auto* passing =
      reinterpret_cast<uint32_t*>(op->data.nimble.column.aux + n.aux);
  for (int32_t first = 0; first < numValues; first += kBlockSize) {
    const auto i = first + threadIdx.x;
    bool pass = false;
    if (i < numValues) {
      pass = testPrepared<Tested, kFilterKind>(
          op, Alphabet::template get<T>(c, n.children[0], i));
    }
    const uint32_t ballot = __ballot_sync(0xffffffff, pass);
    if ((threadIdx.x & 31) == 0) {
      passing[i / 32] = ballot;
    }
  }
  __syncthreads();
}

} // namespace facebook::velox::wave::detail
