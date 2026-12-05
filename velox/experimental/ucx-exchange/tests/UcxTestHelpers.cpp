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
#include "velox/experimental/ucx-exchange/tests/UcxTestHelpers.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <folly/ScopeGuard.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/synchronization/Baton.h>
#include <rmm/device_buffer.hpp>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>

#include "velox/experimental/ucx-exchange/Communicator.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/vector/VectorStream.h"

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::core;

namespace facebook::velox::ucx_exchange {

namespace {
// Runs each added function on a thread pool and counts the functions that
// have not yet run and been destroyed, so that a test can wait for them.
class TestExecutor : public folly::Executor {
 public:
  void add(folly::Func function) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++numPending_;
    }
    try {
      threads_.add([this, function = std::move(function)]() mutable {
        SCOPE_EXIT {
          // Destroys what the function holds before it counts as done.
          function = nullptr;
          functionDone();
        };
        function();
      });
    } catch (...) {
      functionDone();
      throw;
    }
  }

  bool waitUntilIdle(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return idle_.wait_for(lock, timeout, [this] { return numPending_ == 0; });
  }

 private:
  void functionDone() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (--numPending_ == 0) {
      idle_.notify_all();
    }
  }

  folly::CPUThreadPoolExecutor threads_{std::thread::hardware_concurrency()};
  std::mutex mutex_;
  std::condition_variable idle_;
  int64_t numPending_{0};
};

// Drives every producer task that the helpers below create. QueryCtx keeps a
// raw pointer to its executor, so one executor lives as long as the test
// binary and no task holds a dangling one.
TestExecutor* testExecutor() {
  static auto* executor = new TestExecutor();
  return executor;
}
} // namespace

bool waitForTestExecutor(std::chrono::milliseconds timeout) {
  return testExecutor()->waitUntilIdle(timeout);
}

std::shared_ptr<Task> createSourceTask(
    std::string_view taskId,
    std::shared_ptr<memory::MemoryPool> pool,
    RowTypePtr rowType,
    uint64_t kMaxOutputBufferSize) {
  VLOG(3) << "Testing SourceTask";
  const size_t vectorSize = 10;

  auto typeParams = rowType->parameters();
  std::vector<VectorPtr> vecPtrs;
  for (auto& typeParam : typeParams) {
    vecPtrs.emplace_back(
        BaseVector::create(typeParam.type, vectorSize, pool.get()));
  }

  // Wrap the vector (column) in a RowVector.
  auto rowVector = std::make_shared<RowVector>(
      pool.get(), // pool where allocations will be made.
      rowType, // input row type.
      BufferPtr(nullptr), // no nulls on this example.
      vectorSize, // length of the vectors.
      vecPtrs); // the input vector data.

  auto planFragment =
      exec::test::PlanBuilder().values({rowVector}).planFragment();

  std::unordered_map<std::string, std::string> configSettings{
      {velox::core::QueryConfig::kMaxOutputBufferSize,
       std::to_string(kMaxOutputBufferSize)}};

  auto queryCtx = core::QueryCtx::create(
      testExecutor(), core::QueryConfig(std::move(configSettings)));

  auto task = Task::create(
      std::string{taskId},
      std::move(planFragment),
      0, // partition number, irrelevant here; will be set by the test.
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);

  return task;
}

std::shared_ptr<facebook::velox::exec::Task> createExchangeTask(
    std::string_view taskId,
    facebook::velox::RowTypePtr rowType,
    int partitionId,
    core::PlanNodeId& exchangeNodeId) {
  auto planFragment =
      exec::test::PlanBuilder()
          .exchange(
              rowType, VectorSerde::kindName(VectorSerde::Kind::kCompactRow))
          .capturePlanNodeId(exchangeNodeId)
          .planFragment();

  std::unordered_map<std::string, std::string> configSettings;
  auto queryCtx = core::QueryCtx::create(
      nullptr, core::QueryConfig(std::move(configSettings)));

  auto task = Task::create(
      std::string{taskId},
      std::move(planFragment),
      partitionId,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);
  return task;
}

std::shared_ptr<Task> createPartitionedOutputTask(
    std::string_view taskId,
    std::shared_ptr<memory::MemoryPool> pool,
    RowTypePtr rowType,
    int numPartitions,
    const std::vector<std::string>& partitionKeys,
    uint64_t kMaxOutputBufferSize,
    const std::unordered_map<std::string, std::string>& extraConfig,
    bool replicateNullsAndAny) {
  VLOG(3) << "Creating PartitionedOutput task with " << numPartitions
          << " partitions";

  const size_t vectorSize = 10;

  // Create a dummy row vector for the Values node (required by PlanBuilder)
  auto typeParams = rowType->parameters();
  std::vector<VectorPtr> vecPtrs;
  for (auto& typeParam : typeParams) {
    vecPtrs.emplace_back(
        BaseVector::create(typeParam.type, vectorSize, pool.get()));
  }

  auto rowVector = std::make_shared<RowVector>(
      pool.get(), rowType, BufferPtr(nullptr), vectorSize, vecPtrs);

  // Build the plan: Values -> PartitionedOutput
  auto planFragment =
      exec::test::PlanBuilder()
          .values({rowVector})
          .partitionedOutput(partitionKeys, numPartitions, replicateNullsAndAny)
          .planFragment();

  std::unordered_map<std::string, std::string> configSettings{
      {velox::core::QueryConfig::kMaxOutputBufferSize,
       std::to_string(kMaxOutputBufferSize)}};
  configSettings.insert(extraConfig.begin(), extraConfig.end());

  auto queryCtx = core::QueryCtx::create(
      testExecutor(), core::QueryConfig(std::move(configSettings)));

  auto task = Task::create(
      std::string{taskId},
      std::move(planFragment),
      0, // partition number
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);

  return task;
}

std::shared_ptr<Task> makeProducerTask(
    const std::string& taskId,
    memory::MemoryPool* pool) {
  return makeProducerTaskWithExecutor(taskId, pool, testExecutor());
}

std::shared_ptr<Task> makeProducerTaskWithExecutor(
    const std::string& taskId,
    memory::MemoryPool* pool,
    folly::Executor* executor) {
  const auto& rowType = UcxTestData::kTestRowType;
  std::vector<VectorPtr> columns;
  for (const auto& type : rowType->children()) {
    columns.emplace_back(BaseVector::create(type, 1, pool));
  }
  auto values = std::make_shared<RowVector>(
      pool, rowType, BufferPtr(nullptr), 1, std::move(columns));

  auto planFragment = exec::test::PlanBuilder()
                          .values({values})
                          .partitionedOutput(
                              {},
                              1,
                              /*replicateNullsAndAny=*/false,
                              /*outputLayout=*/{},
                              "Presto",
                              std::string{core::TransportKind::kUcx})
                          .planFragment();

  // The task is never started, but a failure posts setError() to the executor.
  auto queryCtx = core::QueryCtx::create(
      executor,
      core::QueryConfig(std::unordered_map<std::string, std::string>{}));
  return Task::create(
      taskId,
      std::move(planFragment),
      0,
      std::move(queryCtx),
      Task::ExecutionMode::kParallel);
}

std::shared_ptr<cudf_velox::CudfVector> makeCudfVector(
    memory::MemoryPool* pool,
    size_t numRows,
    RowTypePtr rowType,
    std::shared_ptr<BaseTableGenerator> tableGenerator,
    cuda::stream_ref stream) {
  // Create table using either makeTable or tableGenerator->makeTable()
  std::unique_ptr<cudf::table> table;
  if (tableGenerator == nullptr) {
    table = makeTable(numRows, rowType, stream);
  } else {
    table = tableGenerator->makeTable(stream);
  }

  // Sync the stream before creating CudfVector
  stream.sync();

  // Create and return CudfVector
  return std::make_shared<cudf_velox::CudfVector>(
      pool,
      rowType,
      static_cast<vector_size_t>(numRows),
      std::move(table),
      stream);
}

template <typename T>
std::unique_ptr<cudf::column> make_numeric_column_from_vector(
    const std::vector<T>& host_values,
    cuda::stream_ref stream = cudf::get_default_stream(),
    rmm::device_async_resource_ref mr =
        cudf::get_current_device_resource_ref()) {
  size_t num_rows = host_values.size();

  // Allocate a device buffer of the correct size
  rmm::device_buffer data(num_rows * sizeof(T), stream, mr);

  // Copy host -> device
  cudaMemcpyAsync(
      data.data(),
      host_values.data(),
      num_rows * sizeof(T),
      cudaMemcpyHostToDevice,
      stream.get());

  // Build the cudf::column from the device buffer
  return std::make_unique<cudf::column>(
      cudf::data_type{cudf::type_to_id<T>()}, // e.g. cudf::type_id::FLOAT64
      num_rows,
      std::move(data),
      cudf::create_null_mask(
          0,
          cudf::mask_state::UNALLOCATED,
          stream,
          cudf::memory_resources{mr, mr}), // no null mask
      0); // no nulls
}

// Creates device buffer with concatenated string bytes from host vector
rmm::device_buffer make_chars_buffer_from_host(
    const std::vector<std::string>& host_strings,
    cuda::stream_ref stream = cudf::get_default_stream(),
    rmm::device_async_resource_ref mr =
        cudf::get_current_device_resource_ref()) {
  // Compute total bytes needed
  size_t total_bytes = 0;
  for (auto const& s : host_strings)
    total_bytes += s.size();

  // Allocate device buffer of appropriate size
  rmm::device_buffer chars_buffer(total_bytes, stream, mr);

  // Copy host string data into one contiguous host buffer first
  std::vector<char> host_concat;
  host_concat.reserve(total_bytes);
  for (auto const& s : host_strings)
    host_concat.insert(host_concat.end(), s.begin(), s.end());

  // Copy host -> device
  cudaMemcpyAsync(
      chars_buffer.data(),
      host_concat.data(),
      total_bytes,
      cudaMemcpyHostToDevice,
      stream.get());

  return chars_buffer;
}

std::unique_ptr<cudf::column> make_strings_column_from_host(
    const std::vector<std::string>& host_strings) {
  auto num_rows = host_strings.size();

  // --- Create offsets array ---
  std::vector<int32_t> h_offsets(num_rows + 1);
  h_offsets[0] = 0;
  for (size_t i = 0; i < num_rows; ++i)
    h_offsets[i + 1] =
        h_offsets[i] + static_cast<int32_t>(host_strings[i].size());

  // Copy offsets to device
  auto offsets_col = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32},
      num_rows + 1,
      cudf::mask_state::UNALLOCATED);

  cudaMemcpy(
      offsets_col->mutable_view().data<int32_t>(),
      h_offsets.data(),
      sizeof(int32_t) * (num_rows + 1),
      cudaMemcpyHostToDevice);

  // --- Create chars buffer ---
  auto chars_buffer = make_chars_buffer_from_host(host_strings);

  // --- Build strings column ---
  return cudf::make_strings_column(
      num_rows,
      std::move(offsets_col),
      std::move(chars_buffer),
      0, // null_count
      cudf::create_null_mask(
          0,
          cudf::mask_state::UNALLOCATED,
          cudf::get_default_stream(),
          cudf::memory_resources{
              cudf::get_current_device_resource_ref(),
              cudf::get_current_device_resource_ref()})); // null mask
}

std::unique_ptr<cudf::table> makeTable(
    std::size_t numRows,
    facebook::velox::RowTypePtr rowType,
    cuda::stream_ref stream) {
  // Create table with default values
  std::vector<std::unique_ptr<cudf::column>> columns;

  for (size_t i = 0; i < rowType->size(); ++i) {
    const std::string& name = rowType->nameOf(i);
    const auto& type = rowType->childAt(i);

    cudf::type_id cudfType;
    std::unique_ptr<cudf::column> col;

    switch (type->kind()) {
      case TypeKind::INTEGER: {
        cudfType = cudf::type_id::INT32;
        std::vector<uint32_t> values(numRows);
        col = make_numeric_column_from_vector(values);
        break;
      }
      case TypeKind::DOUBLE: {
        cudfType = cudf::type_id::FLOAT64;
        std::vector<float> values(numRows);
        col = make_numeric_column_from_vector(values);

        break;
      }
      case TypeKind::VARCHAR: {
        std::vector<std::string> myStrings(numRows);
        col = make_strings_column_from_host(myStrings);
        break;
      }
      default:
        VLOG(0) << "Unhandled type " << type->kind();
        break;
    }

    columns.push_back(std::move(col));
  }

  return std::make_unique<cudf::table>(std::move(columns));
}

std::vector<std::string> getStringCol(
    const cudf::strings_column_view& str_column_view,
    cudf::size_type max_rows,
    cuda::stream_ref stream) {
  max_rows =
      str_column_view.size() < max_rows ? str_column_view.size() : max_rows;
  auto offset_view = str_column_view.offsets();
  const cudf::size_type* ptr_offsets_data =
      offset_view.template data<cudf::size_type>();
  auto const h_offsets = cudf::detail::make_host_vector_async(
      cudf::device_span<cudf::size_type const>(ptr_offsets_data, max_rows + 1),
      stream);
  const cudf::size_type* host_offsets = h_offsets.data();

  auto const total_num_bytes = std::distance(
      str_column_view.chars_begin(stream), str_column_view.chars_end(stream));
  char const* ptr_all_bytes = str_column_view.chars_begin(stream);
  // copy the bytes to host
  auto const h_bytes = cudf::detail::make_host_vector_async(
      cudf::device_span<char const>(ptr_all_bytes, total_num_bytes), stream);
  const char* str_ptr = h_bytes.data();

  std::vector<std::string> str_vec;
  for (cudf::size_type i = 0; i < max_rows; ++i) {
    std::string str(str_ptr + host_offsets[i], str_ptr + host_offsets[i + 1]);
    str_vec.push_back(str);
  }
  return str_vec; // rely on the compiler's Return-Value-Optimization to avoid a
                  // vector copy.
}

std::unique_ptr<cudf::packed_columns> makePackedColumns(vector_size_t numRows) {
  auto stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
  auto table = makeTable(numRows, UcxTestData::kTestRowType, stream);
  auto packed =
      std::make_unique<cudf::packed_columns>(cudf::pack(table->view(), stream));
  stream.sync();
  return packed;
}

UcxExchangeQueue::SourceId addSource(UcxExchangeQueue& queue) {
  std::lock_guard<std::mutex> l(queue.mutex());
  return queue.addSourceLocked();
}

PackedTableWithStreamPtr dequeue(UcxExchangeQueue& queue, bool& atEnd) {
  std::lock_guard<std::mutex> l(queue.mutex());
  ContinueFuture future = ContinueFuture::makeEmpty();
  ContinuePromise stalePromise = ContinuePromise::makeEmpty();
  return queue.dequeueLocked(0, &atEnd, &future, &stalePromise);
}

void runConcurrently(
    const std::function<void()>& first,
    const std::function<void()>& second) {
  folly::Baton<> startFirst;
  folly::Baton<> startSecond;
  std::thread firstThread([&] {
    startFirst.wait();
    first();
  });
  std::thread secondThread([&] {
    startSecond.wait();
    second();
  });
  startFirst.post();
  startSecond.post();
  firstThread.join();
  secondThread.join();
}

void registerSerdes() {
  if (!isRegisteredVectorSerde()) {
    serializer::presto::PrestoVectorSerde::registerVectorSerde();
  }
  if (!isRegisteredNamedVectorSerde(
          VectorSerde::kindName(VectorSerde::Kind::kPresto))) {
    serializer::presto::PrestoVectorSerde::registerNamedVectorSerde();
  }
}

std::optional<std::chrono::milliseconds> postedActionLatency(
    Communicator& communicator,
    std::chrono::milliseconds timeout) {
  auto ran = std::make_shared<std::promise<void>>();
  auto future = ran->get_future();
  const auto start = std::chrono::steady_clock::now();
  communicator.postToLoop([ran]() { ran->set_value(); });
  if (future.wait_for(timeout) != std::future_status::ready) {
    return std::nullopt;
  }
  return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - start);
}

bool isWholeUtf8(std::string_view text) {
  size_t i = 0;
  while (i < text.size()) {
    const auto lead = static_cast<unsigned char>(text[i]);
    const size_t length = lead < 0x80 ? 1
        : (lead >> 5) == 0x06         ? 2
        : (lead >> 4) == 0x0E         ? 3
        : (lead >> 3) == 0x1E         ? 4
                                      : 0;
    if (length == 0 || i + length > text.size()) {
      return false;
    }
    for (size_t j = 1; j < length; ++j) {
      if ((static_cast<unsigned char>(text[i + j]) & 0xC0) != 0x80) {
        return false;
      }
    }
    i += length;
  }
  return true;
}

} // namespace facebook::velox::ucx_exchange
