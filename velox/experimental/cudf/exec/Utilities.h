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

#include "velox/experimental/cudf/vector/CudfVector.h"

#include <cudf/table/table.hpp>

#include <cuda/stream>

#include <memory>
#include <span>

namespace facebook::velox::cudf_velox {

// Concatenate a vector of cuDF tables into a single table
[[nodiscard]] std::unique_ptr<cudf::table> concatenateTables(
    std::vector<std::unique_ptr<cudf::table>> tables,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/**
 * @brief Concatenates multiple CudfVectors into a single cudf::table.
 *
 * This function concatenates a vector of CudfVectors into a single cudf::table.
 * It handles stream synchronization by joining all input streams on the
 * provided output stream before concatenation. After concatenation, input
 * streams wait for the output stream to ensure safe deallocation.
 *
 * The input tables are consumed and deallocated when the function returns.
 * If the input vector is empty, returns an empty table matching tableType.
 *
 * @param tables Input vector of CudfVectors to concatenate. Taken by value so
 * that the caller's vector is left empty and the inputs are released when this
 * function returns.
 * @param tableType Velox type representation for creating empty tables when
 * needed
 * @param stream CUDA stream for concatenation and memory management
 * @param mr Memory resource for output allocation
 * @return Single concatenated table
 */
[[nodiscard]] std::unique_ptr<cudf::table> getConcatenatedTable(
    std::vector<CudfVectorPtr> tables,
    const TypePtr& tableType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Concatenates 'tableViews' on 'stream'. 'inputStreams' are the streams
/// that the buffers of the views are released on. They are made to wait for
/// the copy, and a concatenation that fails waits for 'stream' before it
/// throws, so the caller can release the buffers as soon as this returns or
/// throws.
[[nodiscard]] std::unique_ptr<cudf::table> concatenateViews(
    const std::vector<cudf::table_view>& tableViews,
    const std::vector<cuda::stream_ref>& inputStreams,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/**
 * @brief Concatenates multiple CUDF tables with automatic batching based on
 * size limits.
 *
 * This function concatenates a vector of CUDF tables while respecting size
 * limits imposed by cudf::size_type i.e. 32-bit signed integer. Unlike
 * getConcatenatedTable that returns a single concatenated table, this batched
 * version splits the concatenation into multiple output tables when the total
 * number of rows would exceeds ~2.1 billion, the maximum value representable by
 * cudf::size_type
 *
 * The function is stream-safe and handles proper stream synchronization. All
 * input streams from individual tables are collected and joined on the provided
 * output stream. Tables that may have been created on different CUDA streams
 * are also properly synchronized. The input tables are consumed and deallocated
 * after synchronization.
 *
 * Input ownership is released one output batch at a time after stream-safe
 * deallocation ordering has been established. This avoids retaining the full
 * input set while all output batches are materialized.
 *
 * @param tables Input vector of CUDF tables to concatenate (consumed during
 * operation)
 * @param tableType Velox type representation for creating empty tables when
 * needed
 * @param stream CUDA stream for asynchronous operations and memory management
 * @return Vector of concatenated tables (multiple if input exceeded size
 * limits)
 */
[[nodiscard]] std::vector<std::unique_ptr<cudf::table>>
getConcatenatedTableBatched(
    std::vector<CudfVectorPtr> tables,
    const TypePtr& tableType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/**
 * @brief Concatenates multiple CudfVectors into CudfVector output batches.
 *
 * This wraps getConcatenatedTableBatched for column-bearing tables and
 * preserves logical row counts from CudfVector::size() for zero-column tables,
 * whose cuDF table views cannot represent the row count.
 */
[[nodiscard]] std::vector<CudfVectorPtr> getConcatenatedCudfVectorsBatched(
    memory::MemoryPool* pool,
    std::vector<CudfVectorPtr>&& vectors,
    const TypePtr& tableType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/**
 * @brief Wrapper for CUDA events used for stream synchronization.
 *
 * CudaEvent provides a safe, move-only wrapper around cudaEvent_t that
 * automatically manages the event lifecycle.
 *
 * @note This class is non-copyable but move-constructible, ensuring exclusive
 * ownership of the underlying CUDA event.
 *
 * Example usage:
 * @code
 *   // Create an event
 *   CudaEvent event;
 *
 *   // Record the event on stream1 after some work
 *   // ... launch kernels on stream1 ...
 *   event.recordFrom(stream1);
 *
 *   // Make stream2 wait for the event before proceeding
 *   event.waitOn(stream2);
 *   // ... launch kernels on stream2 (will wait for stream1 to reach event) ...
 * @endcode
 */
class CudaEvent {
 public:
  /**
   * @brief Constructs a CUDA event with the specified flags.
   *
   * @param flags Optional flags for event creation (default: 0).
   *              Common flags include:
   *              - cudaEventDefault: Default event creation flag
   *              - cudaEventBlockingSync: Use blocking synchronization
   *              - cudaEventDisableTiming: Event will not record timing data
   *              - cudaEventInterprocess: Event may be used for interprocess
   *
   * @throws May throw if CUDA event creation fails
   */
  explicit CudaEvent(unsigned int flags = 0);

  ~CudaEvent();

  CudaEvent(const CudaEvent&) = delete;

  CudaEvent& operator=(const CudaEvent&) = delete;

  CudaEvent(CudaEvent&& other) noexcept;

  /**
   * @brief Records this event in the specified CUDA stream.
   *
   * The event will be recorded after all previously issued operations in the
   * stream have completed. This does not block the host thread or the stream.
   *
   * @param stream The CUDA stream in which to record the event
   * @return Reference to this CudaEvent for method chaining
   */
  const CudaEvent& recordFrom(cuda::stream_ref stream) const;

  /**
   * @brief Makes the specified stream wait until this event has been recorded.
   *
   * All future operations in the specified stream will wait until this event
   * has been recorded (i.e., all operations before the recordFrom() call have
   * completed). This enables synchronization between different CUDA streams
   * without blocking the host thread.
   *
   * @param stream The CUDA stream that should wait for this event
   * @return Reference to this CudaEvent for method chaining
   */
  const CudaEvent& waitOn(cuda::stream_ref stream) const;

  /**
   * @brief Blocks the host thread until the most recent recordFrom() has
   * completed.
   *
   * Returns immediately if the event has never been recorded.
   *
   * @return Reference to this CudaEvent for method chaining
   */
  const CudaEvent& synchronize() const;

 private:
  cudaEvent_t event_{};
};

/**
 * @brief Makes all target streams wait for a source stream's pending work.
 *
 * Records an event on @p stream, then makes each stream in @p streams wait
 * for that event. This is useful when multiple streams hold resources that
 * must not be freed until work on @p stream has completed.
 *
 * @param event   A reusable CudaEvent (avoids per-call creation overhead)
 * @param streams The streams that should wait
 * @param stream  The stream whose pending work must complete first
 */
void streamsWaitForStream(
    CudaEvent& event,
    std::span<const cuda::stream_ref> streams,
    cuda::stream_ref stream);

/// Creates an all-null cuDF column of \p numRows for the given Velox \p type.
/// Supports cuDF-compatible scalar types and nested Velox ARRAY and ROW types.
/// Throws for unsupported types.
std::unique_ptr<cudf::column> makeAllNullColumn(
    const TypePtr& type,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Extract the base function name from a possibly-prefixed name.
/// Handles both Presto-style "presto.default.lag" and simple "lag".
std::string getBaseFunctionName(const std::string& fullName);

/// Also strip any registered function name prefix (e.g. "spark_" for Spark).
std::string stripFunctionPrefix(
    const std::string& name,
    const std::string& prefix);

} // namespace facebook::velox::cudf_velox
