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

#include <stdint.h>

/// Types for device side access to device vectors. Separate header
/// independent of Velox headers, included for both host and device
/// side files.
namespace facebook::velox::wave {

/// Copy of TypeKind in velox/type/Type.h. Type.h is incompatible with Cuda
/// headers, therefore duplicated here.
enum class WaveTypeKind : int8_t {

  BOOLEAN = 0,
  TINYINT = 1,
  SMALLINT = 2,
  INTEGER = 3,
  BIGINT = 4,
  REAL = 5,
  DOUBLE = 6,
  VARCHAR = 7,
  VARBINARY = 8,
  TIMESTAMP = 9,
  HUGEINT = 10,
  // Enum values for ComplexTypes start after 30 to leave
  // some values space to accommodate adding new scalar/native
  // types above.
  ARRAY = 30,
  MAP = 31,
  ROW = 32,
  UNKNOWN = 33,
  FUNCTION = 34,
  OPAQUE = 35,
  INVALID = 36
};

template <typename T>
struct WaveTypeTrait {};

template <>
struct WaveTypeTrait<int32_t> {
  static constexpr WaveTypeKind typeKind = WaveTypeKind::INTEGER;
};

template <>
struct WaveTypeTrait<uint32_t> {
  static constexpr WaveTypeKind typeKind = WaveTypeKind::INTEGER;
};

template <>
struct WaveTypeTrait<int64_t> {
  static constexpr WaveTypeKind typeKind = WaveTypeKind::BIGINT;
};
template <>
struct WaveTypeTrait<uint64_t> {
  static constexpr WaveTypeKind typeKind = WaveTypeKind::BIGINT;
};

// Normal thread block size for Wave kernels
constexpr int32_t kBlockSize = 256;
using OperandId = int32_t;

constexpr OperandId kNoOperand = ~0;

using OperandIndex = uint16_t;
constexpr OperandIndex kEmpty = ~0;

// operand indices above this are offsets into TB shared memory arrays.
constexpr OperandIndex kMinSharedMemIndex = 0x8000;

// Number of nullable locals in shared memory. Each has kBlockSize null bytes at
// the start of the TB shared memory. 0 means no nulls. 1 means first kBlockSize
// bytes are nulls, 2 means second kBlockSize  bytes are null flags etc.
constexpr uint16_t kSharedNullMask = 3;

/// Start of the parameter array in the TB shared memory. 13 bits. Shift 1 left
/// to get offset.
constexpr uint16_t kSharedOperandMask = 0x7ffc;

/// Describes an operand for a Wave kernel instruction. The same
/// insttruction is interpreted by multiple thread blocks in the
/// kernel invocation. When accessing an operand, we have the base
/// index of the thread block. This is blockIdx.x * blockDim.x if all
/// thread blocks run the same instructions. When the blocks run
/// different instruction streams, the base is (blockIdx.x - <index of
/// first block with this instruction stream>) * blockDim.x. We also have a
/// shared memory pointer to thread block shared memory. Some operands may come
/// from thread block shared memory.

constexpr uint8_t kNull = 0;
constexpr uint8_t kNotNull = 255;

/// Indicates a null value introduced by wrap in 'indices'.
constexpr int32_t kNullIndex = -1;

struct VarlenAllocator;

struct Operand {
  static constexpr int32_t kPointersInOperand = 8;

  int32_t indexMask;

  int32_t size;

  // Array of flat base values. Cast to pod type or StringView.
  void* base;

  // Array of null indicators. No nulls if nullptr.  A 1 means not-null, for
  // consistency with Velox.
  uint8_t* nulls;

  // If non-nullptr, provides index into 'base. Subscripted with the
  // blockIdx - idx of first bllock wit this instruction
  // stream. Different thread blocks may or may not have indices for
  // a given operand.
  int32_t** indices;

  // For ARRAY and MAP: the number of elements of each row. 'base' has the
  // offset of the first element of each row.
  int32_t* sizes;

  // For ARRAY and MAP, optional. If non-nullptr and childOverride[row] is
  // non-nullptr, the elements of 'row' are in childOverride[row] instead of
  // 'children'. For a map, childOverride[row] is the keys operand followed
  // by the values operand. Used for results allocated in several
  // installments and for results that reference the elements of an input.
  Operand** childOverride;

  // For ARRAY, MAP and ROW: the element operand, the key and value operands
  // or the field operands. Children are never wrapped.
  Operand* children;

  // Allocation and retry state of a variable length result. nullptr if the
  // operand is not the result of an allocating function.
  VarlenAllocator* varlen;
};

/// Work of one thread block of a parallel kernel for rows that a variable
/// length function gave up on.
struct VarlenDispatch {
  // Index of the first row in VarlenParallelParams::rows.
  int32_t first;
  // Number of rows. 1 for a block per row, up to kBlockSize / 32 for a warp
  // per row.
  int32_t count;
  // 0 for a warp per row, 1 for a block per row.
  int32_t blockPerRow;
  int32_t pad;
};

/// Parameters of a parallel kernel for rows given up on.
struct VarlenParallelParams {
  // The operands of the Program whose kernel gave up.
  Operand** operands;
  // Result rows to compute.
  const int32_t* rows;
  // One entry per thread block.
  const VarlenDispatch* dispatch;
};

/// Per row state of a variable length result in VarlenAllocator::rowState.
enum class VarlenRowState : uint8_t {
  // Not computed in this batch.
  kNone = 0,
  // Result written.
  kDone = 1,
  // Allocation failed. The row is retried after adding space.
  kNoSpace = 2,
  // Input too large for one thread. The row is computed by a parallel
  // kernel.
  kGiveUp = 3,
  // Result written by the parallel kernel for a row that gave up. The rest
  // of the row's kernel box still has to run.
  kGiveUpDone = 4,
  // The parallel kernel raised a deferred error for the row, inside TRY or a
  // null propagating expression. The row's kernel box runs again and makes
  // the TRY null or defers the error.
  kGiveUpError = 5,
};

/// Allocation state for the results of a variable length function. Lives in
/// unified memory owned by the result WaveVector. Allocation is in units of
/// elements for arrays and maps and bytes for strings.
struct VarlenAllocator {
  // Element operand(s) of the current installment for array/map results. For
  // a map, the keys operand followed by the values operand.
  Operand* installment;
  // Start of the current installment for string results.
  char* bytes;
  int64_t capacity;
  unsigned long long fill;
  // Units requested by rows that did not fit.
  unsigned long long unitsNeeded;
  // Work of the rows that gave up.
  unsigned long long giveUpElements;
  // Units that fit but are unused because another level of the row did not
  // fit.
  unsigned long long unitsWasted;
  int32_t numNoSpace;
  int32_t numGiveUp;
  // Rows that gave up, 'numGiveUp' first entries are valid. Capacity is the
  // vector size.
  int32_t* giveUpRows;
  // Work of each row in 'giveUpRows': elements times the cost of an element.
  int32_t* giveUpWork;
  // VarlenRowState per row.
  uint8_t* rowState;
  // Allocator of the elements of the elements, e.g. of the inner arrays of
  // an array of arrays that allocates both levels. nullptr if none.
  VarlenAllocator* next;
  // Error raised by a parallel kernel for rows given up on, see errorKey().
  // 0 if none.
  unsigned long long giveUpError;
  // Message code of the first deferred error of a parallel kernel, for rows
  // marked kGiveUpError. 0 if none.
  int32_t deferredError;
  // For level 0 of a result, the allocator of the first call site that
  // allocates in a lambda body. For the first level of a call site, the one
  // of the next call site. nullptr if none. See LambdaGen.cpp.
  VarlenAllocator* body;
};

/// Per-lane error code.
enum class ErrorCode : uint8_t {
  // All operations completed.
  kOk = 0,

  // Set on entry when continuing, e.g. produce more data from hash probe.
  kContinue,

  // all codes from here onwards mean the lane is off
  // Catchall for runtime errors.
  kError,

  kInsufficientMemory,

  kInactive,

};

/// Thread block status with count of active lanes and a per lane
/// error code and continue points for operators that can produce more
/// data.
struct BlockStatus {
  int32_t numRows{0};
  ErrorCode errors[kBlockSize];
};

/// User error status returned from kernels. Errors are ordered by
/// errorKey() in WaveCore.cuh, which puts the lowest row first, so that the
/// reported error does not depend on the timing of threads.
struct KernelError {
  static constexpr uintptr_t kNoParam = 0;
  static constexpr uintptr_t kStringParam = 1UL << 60;
  static constexpr uintptr_t kInt64Param = 2UL << 60;

  /// Host addressable constant string with error message. nullptr if
  /// no error message. The 4 high bits of the pointer indicate if the
  /// message is compleemented by 'number' (kInt64Param) or
  /// 'ptr'kStringParam) (k. If kNoParam the string is the only error
  /// info.
  /// Error of the lowest row with an error, see errorKey(). 0 if none.
  unsigned long long errorKey{0};
  int64_t extra;
};

/// Describes the location of an instruction's return state in the
/// BlockStatus area. The return states are allocated right above
/// the BlockStatus array. First are grid level statuses for instructions that
/// return a status. After this are block level statuses.

struct InstructionStatus {
  // Offset of containing instruction's grid state from the end of BlockStatus
  // array.
  uint16_t gridState{0};
  // Total size of gridStates. Block level states start after the last grid
  // state.
  uint16_t gridStateSize{0};
  // Start of per-block status. gridStateSize + numBlocks *
  // blockState' is the  offset of the first per block status from the end of
  // BlockStatus array.
  uint16_t blockState{0};
};

/// Returns the number of active rows in 'status' for 'numBlocks'.
#ifndef __CUDACC_RTC__
int32_t statusNumRows(const BlockStatus* status, int32_t numBlocks);
#endif

} // namespace facebook::velox::wave
