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

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <folly/Executor.h>
#include <chrono>
#include <cuda/stream>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>
#include "velox/common/memory/MemoryPool.h"
#include "velox/core/QueryCtx.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/cudf/vector/CudfVector.h"
#include "velox/experimental/ucx-exchange/UcxExchangeQueue.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestData.h"

#include <cudf/binaryop.hpp>
#include <cudf/strings/strings_column_view.hpp>

namespace facebook::velox::ucx_exchange {

class Communicator;

static const uint64_t FOUR_GBYTES = 4294967296;

/*const std::vector<std::string> kTestColumnNames = {"c0", "c1","c2"};
const std::vector<TypePtr> kTestColumnTypes = {INTEGER(), DOUBLE(),VARCHAR()};
const facebook::velox::RowTypePtr kTestRowType =
    ROW(kTestColumnNames, kTestColumnTypes);*/

/// Waits up to 'timeout' until every function posted to the executor of the
/// tasks that these helpers create has run and been destroyed. Returns true if
/// they have. A finished output posts Task::setAllOutputConsumed() there, and
/// the posted function holds the task, whose plan's vectors come from the
/// test's memory pool: a test waits for it before it destroys the pool.
bool waitForTestExecutor(std::chrono::milliseconds timeout);

/// @brief Helper function to create a source Task for testing purposes.
/// Creates a simple task associated with a plan fragment that consists of a
/// single value node. The output type is the given row type. Memory pool is
/// only needed to initialize a value node in the plan fragment.
///
/// @param taskId The unique identifier for the task
/// @param pool Shared pointer to the memory pool to use by the value source
/// node.
/// @param rowType The row type to use for the task
/// @return Shared pointer to the created Task
std::shared_ptr<facebook::velox::exec::Task> createSourceTask(
    std::string_view taskId,
    std::shared_ptr<facebook::velox::memory::MemoryPool> pool,
    facebook::velox::RowTypePtr rowType,
    uint64_t kMaxOutputBufferSize = FOUR_GBYTES);

/// @brief Helper function to create a sink task for testing.
/// Creates a simple task associated with a plan fragment that consists fo a
/// single exchange node. The input type is the given row type.
/// @param taskId The unique identifier for the task
/// @param rowType The row type to use for the task
/// @param partitionId The partition that this task is retrieving from upstream
/// task(s).
/// @param exchangeNodeId Reference parameter that returns the id of the
/// exchange node in this task's plan fragment.
/// @return Shared pointer to the created Task
std::shared_ptr<facebook::velox::exec::Task> createExchangeTask(
    std::string_view taskId,
    facebook::velox::RowTypePtr rowType,
    int partitionId,
    core::PlanNodeId& exchangeNodeId);

/// @brief Helper function to create a source task with PartitionedOutput for
/// testing. Creates a task with a plan fragment: Values -> PartitionedOutput.
/// This is used by SourceDriverMock to drive real UcxPartitionedOutput
/// operators.
/// @param taskId The unique identifier for the task
/// @param pool Shared pointer to the memory pool
/// @param rowType The row type to use for the task
/// @param numPartitions The number of output partitions
/// @param partitionKeys The keys to use for hash partitioning (empty for
/// round-robin)
/// @param kMaxOutputBufferSize Maximum output buffer size
/// @return Shared pointer to the created Task
/// @param replicateNullsAndAny Whether rows with a null partition key, plus one
/// arbitrary row, must reach every destination
std::shared_ptr<facebook::velox::exec::Task> createPartitionedOutputTask(
    std::string_view taskId,
    std::shared_ptr<facebook::velox::memory::MemoryPool> pool,
    facebook::velox::RowTypePtr rowType,
    int numPartitions,
    const std::vector<std::string>& partitionKeys = {},
    uint64_t kMaxOutputBufferSize = FOUR_GBYTES,
    const std::unordered_map<std::string, std::string>& extraConfig = {},
    bool replicateNullsAndAny = false);

/// Returns a producer task whose plan ends in a UCX PartitionedOutputNode with
/// one partition. The task is not started: a test initializes its output with
/// UcxOutputQueueManager::initializeTask(), drives the output queue directly,
/// and removes the task from the manager at the end. 'pool' holds the plan's
/// Values data and must outlive the task. The task's executor, which runs the
/// task's failure, lives as long as the test binary.
std::shared_ptr<exec::Task> makeProducerTask(
    const std::string& taskId,
    memory::MemoryPool* pool);

/// Same as above, but the task's executor is 'executor', which must outlive
/// the task.
std::shared_ptr<exec::Task> makeProducerTaskWithExecutor(
    const std::string& taskId,
    memory::MemoryPool* pool,
    folly::Executor* executor);

/// @brief Helper function to create a CudfVector for testing.
/// Uses makeTable when tableGenerator is null, or tableGenerator->makeTable()
/// when provided.
/// @param pool The memory pool to use for the CudfVector
/// @param numRows Number of rows to create
/// @param rowType The row type for the vector
/// @param tableGenerator Optional table generator to create the table data
/// @param stream The CUDA stream to use
/// @return Shared pointer to the created CudfVector
std::shared_ptr<facebook::velox::cudf_velox::CudfVector> makeCudfVector(
    facebook::velox::memory::MemoryPool* pool,
    size_t numRows,
    facebook::velox::RowTypePtr rowType,
    std::shared_ptr<BaseTableGenerator> tableGenerator,
    cuda::stream_ref stream);

/// Helper function to create cudf::table for testing.
/// Creates a table with columns based on the given rowType.
///
/// @param numRows Number of rows to create in the table
/// @param rowType The row type specifying the columns
/// @param stream The CUDA stream to use
/// @return Unique pointer to the created table
///
std::unique_ptr<cudf::table> makeTable(
    std::size_t numRows,
    facebook::velox::RowTypePtr rowType,
    cuda::stream_ref stream);

/// Packs a 'numRows'-row table of UcxTestData::kTestRowType, as a producer
/// would enqueue it.
std::unique_ptr<cudf::packed_columns> makePackedColumns(vector_size_t numRows);

/// Adds a source to 'queue' under the queue's lock and returns its ID.
UcxExchangeQueue::SourceId addSource(UcxExchangeQueue& queue);

/// Dequeues one table from 'queue' for consumer 0, with the queue's lock held.
/// Sets 'atEnd' if the consumer has reached the end.
PackedTableWithStreamPtr dequeue(UcxExchangeQueue& queue, bool& atEnd);

/// Registers the Presto vector serde and its named serde, unless they are
/// registered: a serialized-page transport needs them, and PlanBuilder needs a
/// registered serde name on an exchange node, which the UCX transport ignores.
void registerSerdes();

/// Posts an empty action to the loop of 'communicator' and returns how long it
/// took to run, or nullopt if it did not run within 'timeout'.
std::optional<std::chrono::milliseconds> postedActionLatency(
    Communicator& communicator,
    std::chrono::milliseconds timeout);

/// Returns whether 'text' consists of whole UTF-8 characters.
bool isWholeUtf8(std::string_view text);

/// Runs 'first' and 'second' on two threads that start together, and returns
/// once both have finished.
void runConcurrently(
    const std::function<void()>& first,
    const std::function<void()>& second);

/// @brief testing utility for dumping the contents of a string column.
/// @param str_column_view The string column view to be dumped.
/// @param stream The cuda stream.
std::vector<std::string> getStringCol(
    const cudf::strings_column_view& str_column_view,
    cudf::size_type max_rows,
    cuda::stream_ref stream);

/// @brief Helper function to create a strings column from a vector of host
/// strings.
/// @param host_strings The vector of strings to use for creating the column.
/// @return A unique pointer to the created strings column.
std::unique_ptr<cudf::column> make_strings_column_from_host(
    const std::vector<std::string>& host_strings);

/// @brief Template function for retrieving the contents of a fixed-size column.
/// @param column_view The column view to be dumped.
/// @param max_rows The maximum number of rows to be retrieved.
/// @param stream The cude stream.

template <typename T>
std::vector<T> getColVector(
    const cudf::column_view& column_view,
    cudf::size_type max_rows,
    cuda::stream_ref stream) {
  max_rows = column_view.size() < max_rows ? column_view.size() : max_rows;
  const T* ptr_data = column_view.template data<T>();
  auto host_vec = cudf::detail::make_host_vector_async(
      cudf::device_span<T const>(ptr_data, max_rows), stream);
  std::vector<T> vec(max_rows);
  std::copy(host_vec.begin(), host_vec.end(), vec.begin());
  return vec;
}

} // namespace facebook::velox::ucx_exchange
