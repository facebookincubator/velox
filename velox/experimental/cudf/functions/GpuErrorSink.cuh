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

#include <cstdint>

/// Where a failed VELOX_CHECK in a device-compiled Velox function body records
/// its row. A check site sits several frames below the kernel and is passed
/// nothing, so it can reach only its thread index and memory it can name
/// without a pointer. It finds the launch's per-row buffer through the block's
/// shared memory, which is per launch and per block, so concurrent launches on
/// different streams cannot collide as they would through one __device__
/// pointer per translation unit.
namespace facebook::velox::cudf_velox::gpu_sfi {

/// The class of error a declined row hit. The host re-evaluates the row through
/// Velox for the message, so this carries only what decides policy: whether a
/// TRY may turn the row into a null, which EvalCtx::setStatus allows for user
/// errors and not for runtime errors.
enum class GpuErrorKind : uint8_t {
  kNone = 0,
  /// VELOX_USER_CHECK*, VELOX_USER_FAIL, VELOX_ARITHMETIC_ERROR and
  /// VELOX_SCHEMA_MISMATCH_ERROR: a VeloxUserError, which a TRY may swallow.
  kUserError = 1,
  /// VELOX_CHECK*, VELOX_FAIL, VELOX_UNREACHABLE, VELOX_NYI, VELOX_UNSUPPORTED
  /// and the uncatchable forms: a VeloxRuntimeError, which fails the query even
  /// under a TRY.
  kRuntimeError = 2,
};

/// This block's slice of the launch's per-row error buffer, where a failed
/// check records the row it ends, or null when the launch does not collect.
/// Set by gpuEnterBlock().
__device__ inline uint8_t*& gpuBlockDeclinedRows() {
  __shared__ uint8_t* blockDeclinedRows;
  return blockDeclinedRows;
}

/// Publishes `blockDeclinedRows`, whose element threadIdx.x records the row
/// this thread evaluates, or null. A kernel that runs a Velox body calls it
/// from every thread of the block before any thread runs one, because it
/// synchronizes the block; the adapter does.
__device__ inline void gpuEnterBlock(uint8_t* blockDeclinedRows) {
  if (threadIdx.x == 0) {
    gpuBlockDeclinedRows() = blockDeclinedRows;
  }
  __syncthreads();
}

/// Thrown in host code by a failed check, so that initialize() stops there as
/// at the real macro's throw. The caller of initialize() catches it.
struct GpuHostFailureStop {
  /// The class of the check that failed.
  GpuErrorKind kind;
};

/// Records a failed check, VELOX_CHECK, VELOX_USER_FAIL, VELOX_UNREACHABLE and
/// every other form, and ends this thread, as the real macro's throw ends the
/// row's evaluation on the CPU. Running on would let the body use the data the
/// check rejected, and a body may end a value-returning path in a failure. The
/// row is declined with `kind`, and its value and validity are not written. A
/// kernel must therefore not run a warp- or block-wide operation after calling
/// into a body. In host code it throws GpuHostFailureStop.
[[noreturn]] __host__ __device__ inline void gpuRaiseAndStop(
    GpuErrorKind kind) {
#ifdef __CUDA_ARCH__
  if (auto* const rows = gpuBlockDeclinedRows(); rows != nullptr) {
    rows[threadIdx.x] = static_cast<uint8_t>(kind);
  }
  // exit ends this thread alone; __trap() would fail the whole launch and the
  // launches after it. The clobber keeps the record above ahead of the exit,
  // which __builtin_unreachable() alone would let nvcc drop.
  asm volatile("exit;" ::: "memory");
  __builtin_unreachable();
#else
  throw GpuHostFailureStop{kind};
#endif
}

} // namespace facebook::velox::cudf_velox::gpu_sfi
