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

#include <cudf/types.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

namespace facebook::velox::cudf_velox {

struct CudfConfig {
  /// Keys used by the initialize() method.
  static constexpr const char* kCudfEnabled{"cudf.enabled"};
  static constexpr const char* kCudfDebugEnabled{"cudf.debug_enabled"};
  static constexpr const char* kCudfMemoryResource{"cudf.memory_resource"};
  static constexpr const char* kCudfMemoryPercent{"cudf.memory_percent"};
  static constexpr const char* kCudfFunctionNamePrefix{
      "cudf.function_name_prefix"};
  static constexpr const char* kCudfAstExpressionEnabled{
      "cudf.ast_expression_enabled"};
  static constexpr const char* kCudfAstExpressionPriority{
      "cudf.ast_expression_priority"};
  static constexpr const char* kCudfJitExpressionEnabled{
      "cudf.jit_expression_enabled"};
  static constexpr const char* kCudfJitExpressionPriority{
      "cudf.jit_expression_priority"};
  static constexpr const char* kCudfOutputMr{"cudf.output_mr"};
  static constexpr const char* kCudfAllowCpuFallback{"cudf.allow_cpu_fallback"};
  static constexpr const char* kCudfLogFallback{"cudf.log_fallback"};
  static constexpr const char* kCudfBatchSizeMinThreshold{
      "cudf.batch_size_min_threshold"};
  static constexpr const char* kCudfBatchSizeMinBytes{
      "cudf.batch_size_min_bytes"};
  static constexpr const char* kCudfBatchSizeMaxThreshold{
      "cudf.batch_size_max_threshold"};
  static constexpr const char* kCudfConcatOptimizationEnabled{
      "cudf.concat_optimization_enabled"};
  static constexpr const char* kCudfStreamingGroupbyEnabled{
      "cudf.streaming_groupby_enabled"};
  static constexpr const char* kCudfStreamingGroupbyCapacityMultiplier{
      "cudf.streaming_groupby_capacity_multiplier"};
  static constexpr const char* kCudfStreamingGroupbyMaxPartitionKeys{
      "cudf.streaming_groupby_max_partition_keys"};
  static constexpr const char* kCudfGroupbyMaxPartitionRows{
      "cudf.groupby_max_partition_rows"};
  static constexpr const char* kCudfGroupbyMaxPartitionBytes{
      "cudf.groupby_max_partition_bytes"};
  static constexpr const char* kCudfTimestampUnit{"cudf.timestamp_unit"};
  static constexpr const char* kUcxExchange{"cudf.exchange"};
  static constexpr const char* kUcxxErrorHandling{"ucxx.error_handling"};
  static constexpr const char* kUcxIntraNodeExchange{
      "cudf.intra_node_exchange"};
  static constexpr const char* kUcxxBlockingProgress{"ucxx.blocking_progress"};
  static constexpr const char* kUcxExchangeLogLevel{"cudf.exchange_log_level"};
  static constexpr const char* kUcxPartitionedOutputBatchRows{
      "cudf.partitioned_output_batch_rows"};
  /// Query session configs for the cuDF Operators.
  static constexpr const char* kCudfTopNBatchSize{"cudf.topk_batch_size"};

  /// Singleton CudfConfig instance.
  /// Clients must set the configs below before invoking registerCudf().
  static CudfConfig& getInstance();

  /// Initialize from a map with the above keys.
  void initialize(std::unordered_map<std::string, std::string>&&);

  /// Enable cuDF by default. A query overrides it with the kCudfEnabled key,
  /// which it has to set in both the QueryConfig and the connector session
  /// properties of every catalog it reads; see 'cudf.enabled' in
  /// docs/configs.rst for why, and for what setting only one of them does.
  bool enabled{true};

  /// Enable debug printing.
  bool debugEnabled{false};

  /// Allow fallback to CPU operators if GPU operator replacement fails. Applies
  /// only to a query with cuDF enabled; one that turned it off runs on the CPU.
  bool allowCpuFallback{true};

  /// Enable GPU exchange operators (UcxExchange / UcxPartitionedOutput). This
  /// is a capability, not a request: it is read once at registerCudf() to
  /// decide whether the UCX transports are registered in this process at all.
  /// Which transport a given edge uses is named per node in the plan, so
  /// different edges of one plan may differ. Naming a transport nothing
  /// registered -- kUcx while this is false, or on a worker built without the
  /// UCX exchange -- is a user error from exec::Task, never a silent fallback.
  bool exchange{false};

  /// Whether to enable error handling in UCXX endpoints.
  bool ucxxErrorHandling{true};

  /// Whether intra-node exchange optimization is enabled.
  bool intraNodeExchange{false};

  /// Whether the UCX worker is set up for UCXX blocking progress mode: the
  /// wakeup feature on the context plus an epoll file descriptor on the worker,
  /// which is also what lets enqueueing work signal it. False creates a
  /// tag/active-message-only worker that the progress loop polls.
  ///
  /// Requesting a feature the fabric cannot provide removes that transport from
  /// UCX's selection instead of failing, so setting this on a fabric without
  /// wakeup support silently costs RDMA. Tested with this and
  /// kUcxxErrorHandling both true on InfiniBand / A100, and both false on AWS
  /// SRD, which supports neither and otherwise stops using RDMA.
  bool ucxxBlockingProgress{true};

  /// VLOG level for ucx-exchange source files.
  int32_t exchangeLogLevel{0};

  /// Minimum number of rows to accumulate in UCX partitioned output before
  /// flushing. Small inputs are buffered and concatenated when this threshold
  /// is reached, avoiding pathologically small exchange chunks. Set to 0 to
  /// disable accumulation.
  int64_t partitionedOutputBatchRows{10'000};

  /// Memory resource for cuDF.
  /// Possible values are (cuda, pool, async, arena, managed, managed_pool).
  std::string memoryResource{"async"};

  /// The initial percent of GPU memory to allocate for pool or arena memory
  /// resources.
  int32_t memoryPercent{50};

  /// Memory resource for output vectors. When set to a value different from
  /// memoryResource, a separate MR is created for output allocations.
  /// When empty, the main memoryResource is used.
  std::string outputMemoryResource;

  /// Register all the functions with the functionNamePrefix.
  std::string functionNamePrefix;

  /// Enable AST in expression evaluation.
  bool astExpressionEnabled{true};

  /// Enable JIT in expression evaluation.
  bool jitExpressionEnabled{true};

  /// Priority of AST expression. Expression with higher priority is chosen for
  /// a given root expression.
  /// Example:
  /// Priority of expression that uses individual cuDF functions is 50.
  /// If AST priority is 100 then for a velox expression node that is supported
  /// by both, AST will be chosen as replacement for cudf execution, if AST
  /// priority is 25 then standalone cudf function is chosen.
  int astExpressionPriority{100};

  /// Priority of JIT expression.
  int jitExpressionPriority{101};

  /// Whether to log a reason for falling back to Velox CPU execution.
  bool logFallback{true};

  /// Whether to insert CudfBatchConcat operators before supported Cudf
  /// operators.
  /// This can improve performance by reducing the number of cuda kernel
  /// launches on addInput of certain operators. Inputs are collected until
  /// batchSizeMinBytes is reached, or batchSizeMinThreshold otherwise.
  /// batchSizeMaxThreshold limits the rows in a concatenated batch.
  bool concatOptimizationEnabled{false};

  /// Use libcudf's persistent streaming_groupby for eligible final grouped
  /// aggregations. This is opt-in while it supports only a subset of the
  /// aggregation combinations supported by the regular cuDF groupby path.
  bool streamingGroupbyEnabled{false};

  /// Multiplier used to derive streaming_groupby's initial logical capacity
  /// from the first batch and to grow capacity when it is exhausted.
  double streamingGroupbyCapacityMultiplier{2.0};

  /// Most distinct keys that one streaming_groupby table holds before it is
  /// split into tables for parts of its keys, chosen by a hash of the keys. A
  /// final aggregation starts with one table. Splitting keeps the steps in
  /// which the state grows small. Once there is more than one table, every
  /// batch is hash partitioned once, and every table adds a fixed cost per
  /// batch, so keep the number of tables in the tens. When not set, a table is
  /// split only when it reaches the most keys that libcudf can hold in one.
  std::optional<int32_t> streamingGroupbyMaxPartitionKeys;

  /// Most rows in one table of the state that a grouped aggregation buffers
  /// on the regular groupby path, and that a distinct buffers: a table of
  /// merged groups, or a table of keys. A final or single step splits a hash
  /// partition that would hold more rows into partitions for parts of its
  /// keys, chosen by a hash of the keys. A partial or intermediate step sends
  /// its table downstream.
  ///
  /// The limit is compared with the rows of the table plus the rows of the
  /// batch that is added to it, before the two are merged. A final step and a
  /// distinct add a batch as it arrives, so a limit near the size of a batch
  /// splits or sends on a table that holds few groups. Once the state of a
  /// final or single step has split, every batch is hash partitioned once.
  ///
  /// When not set, the limit is the most rows that one cuDF table holds. The
  /// streaming path has its own limit, streamingGroupbyMaxPartitionKeys. An
  /// aggregation that takes all of its input at once, because it has
  /// companion aggregates or an aggregate whose state grows with every input
  /// row, has no row limit.
  std::optional<int32_t> groupbyMaxPartitionRows;

  /// Target size in bytes of one hash partition of the state that a final or
  /// single grouped aggregation buffers: one table of merged groups on the
  /// regular groupby path, one streaming_groupby table on the streaming path,
  /// one table of keys for a distinct.
  /// A partition that would grow beyond it is split into partitions for parts
  /// of its keys, chosen by a hash of the keys.
  ///
  /// This is a target, not a bound. Sizes are estimates, a partition that
  /// cannot be split any further keeps growing, and merging a batch into a
  /// partition or growing a streaming_groupby table briefly needs two to three
  /// times the partition. On the streaming path every table adds a fixed cost
  /// per batch, so keep the number of tables in the tens. When not set, only
  /// the row and key limits split a partition.
  std::optional<uint64_t> groupbyMaxPartitionBytes;

  /// Minimum rows to accumulate before GPU-side concatenation (default 100k).
  /// Applies when batchSizeMinBytes is unset, and always to zero-column
  /// vectors, which have no GPU buffers to measure.
  int32_t batchSizeMinThreshold{100000};

  /// Estimated GPU bytes (CudfVector::estimateFlatSize()) to accumulate before
  /// concatenation. Overrides batchSizeMinThreshold when set.
  ///
  /// This is a flush threshold, not a bound: inputs are buffered whole, so the
  /// buffer can exceed it by up to one input. Peak GPU usage is about twice the
  /// buffered bytes while cudf::concatenate builds the output, plus any
  /// batchSizeMaxThreshold splits not yet drained downstream.
  ///
  /// With string columns, keep this well under 2 GiB unless
  /// LIBCUDF_LARGE_STRINGS_ENABLED is set; cuDF rejects strings columns whose
  /// character data overflows 32-bit offsets.
  std::optional<uint64_t> batchSizeMinBytes;

  /// Maximum rows allowed in a concatenated batch (user configurable).
  /// When not set, cuDF's own `size_type::max()` is used.
  std::optional<int32_t> batchSizeMaxThreshold;
  // Query config key for the TopN batch size in the cuDF TopN operator.
  int32_t topNBatchSize{5};

  /// Timestamp unit for cuDF timestamp types.
  /// Can be configured via kCudfTimestampUnit with string values:
  /// "s" (seconds), "ms" (milliseconds), "us" (microseconds), "ns"
  /// (nanoseconds).
  cudf::type_id timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
};

} // namespace facebook::velox::cudf_velox
