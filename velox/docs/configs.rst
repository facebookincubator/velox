========================
Configuration properties
========================

Generic Configuration
---------------------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - preferred_output_batch_bytes
     - integer
     - 10MB
     - Preferred size of batches in bytes to be returned by operators from Operator::getOutput. It is used when an
       estimate of average row size is known. Otherwise preferred_output_batch_rows is used.
   * - preferred_output_batch_rows
     - integer
     - 1024
     - Preferred number of rows to be returned by operators from Operator::getOutput. It is used when an estimate of
       average row size is not known. When the estimate of average row size is known, preferred_output_batch_bytes is used.
       Must be at least 1.
   * - max_output_batch_rows
     - integer
     - 10000
     - Max number of rows that could be return by operators from Operator::getOutput. It is used when an estimate of
       average row size is known and preferred_output_batch_bytes is used to compute the number of output rows.
       Must be at least 1.
   * - merge_join_output_batch_start_size
     - integer
     - 0
     - Initial output batch size in rows for MergeJoin operator. When non-zero, the batch size starts at this value
       and is dynamically adjusted based on the average row size of previous output batches. When zero (default),
       dynamic adjustment is disabled and the batch size is fixed at preferred_output_batch_rows.
   * - merge_join_stream_left_side
     - bool
     - true
     - Stream the left side of an inner or left MergeJoin instead of buffering the whole equal-key group. When a key
       is skewed the group can span many input batches and all of them are held until the group is done. With this
       set, such joins drop the left batches whose rows have been emitted and resume the group from the batches read
       next, bounding left-side retention to two batches. Only applies to inner and left joins without a filter;
       every other join type revisits the left group, so the config is inert there. Set to false to restore
       buffering of the whole group.
   * - max_elements_size_in_repeat_and_sequence
     - integer
     - 10000
     - Max number of elements that can be set in `repeat` and `sequence` functions.
   * - table_scan_getoutput_time_limit_ms
     - integer
     - 5000
     - TableScan operator will exit getOutput() method after this many milliseconds even if it has no data to return yet. Zero means 'no time limit'.
   * - abandon_partial_topn_row_number_min_rows
     - integer
     - 100,000
     - Number of input rows to receive before starting to check whether to abandon partial TopNRowNumber.
   * - abandon_partial_topn_row_number_min_pct
     - integer
     - 80
     - Abandons partial TopNRowNumber if number of output rows equals or exceeds this percentage of the number of input rows.
   * - abandon_dedup_hashmap_min_rows
     - integer
     - 100,000
     - Number of input rows to receive before starting to check whether to abandon building a HashTable without
       duplicates in HashBuild for left semi/anti join.
   * - abandon_dedup_hashmap_min_pct
     - integer
     - 0
     - Abandons building a HashTable without duplicates in HashBuild for left semi/anti join if the percentage of
       distinct keys in the HashTable exceeds this threshold. Zero means 'disable this optimization'.
       Does not apply to counting joins (kCountingAnti, kCountingLeftSemiFilter) which always require deduplication.
   * - session_timezone
     - string
     -
     - User provided session timezone. Stores a string with the actual timezone name, e.g: "America/Los_Angeles".
   * - adjust_timestamp_to_session_timezone
     - bool
     - false
     - If true, timezone-less timestamp conversions (e.g. string to timestamp, when the string does not specify a timezone)
       will be adjusted to the user provided `session_timezone` (if any). For instance: if this option is true and user
       supplied "America/Los_Angeles", then "1970-01-01" will be converted to -28800 instead of 0. Similarly, timestamp
       to date conversions will adhere to user 'session_timezone', e.g: Timestamp(0) to Date will be -1 (number of days
       since epoch) for "America/Los_Angeles".
   * - ignore_time_zone_label
     - bool
     - false
     - Selects whether to ignore a TIMESTAMP WITH TIME ZONE value's stored time zone label. If true, values render the
       UTC instant in the session time zone, so values that compare equal produce equal results. If false, each value
       renders using its stored time zone label. Covers field extraction (except ``timezone_hour`` and
       ``timezone_minute``, which report
       the offset stored in the value), formatting, date arithmetic, and ``CAST`` to ``VARCHAR``, ``DATE``, ``TIME``
       and ``TIMESTAMP``. Of the interval operators only ``INTERVAL YEAR TO MONTH`` is affected; ``INTERVAL DAY TO
       SECOND`` operates on milliseconds and never consults a time zone. For ``CAST`` to ``TIMESTAMP``,
       ``adjust_timestamp_to_session_timezone=true`` returns the UTC instant. When that property is false, this
       property selects the session or stored time zone.
   * - track_operator_cpu_usage
     - bool
     - true
     - Whether to track CPU usage for stages of individual operators. Can be expensive when processing small batches,
       e.g. < 10K rows.
   * - operator_batch_size_stats_enabled
     - bool
     - true
     - If true, the driver will collect the operator's input/output batch size through vector flat size estimation, otherwise not.
       We might turn this off in use cases which have very wide column width and batch size estimation has non-trivial cpu cost.
   * - hash_adaptivity_enabled
     - bool
     - true
     - If false, the 'group by' code is forced to use generic hash mode hashtable.
   * - adaptive_filter_reordering_enabled
     - bool
     - true
     - If true, the conjunction expression can reorder inputs based on the time taken to calculate them.
   * - parallel_join_build_rows_enabled
     - bool
     - false
     - If true, the hash probe drivers can output build\-side rows in parallel for full and right joins (only when spilling is not
       enabled by hash probe). If false, only the last prober is allowed to output build\-side rows.
   * - max_local_exchange_buffer_size
     - integer
     - 32MB
     - Used for backpressure to block local exchange producers when the local exchange buffer reaches or exceeds this size.
   * - max_local_exchange_partition_count
     - integer
     - 2^32 - 1
     - Limits the number of partitions created by a local exchange. Partitioning data too granularly can lead to poor performance.
       This setting allows increasing the task concurrency for all pipelines except the ones that require a local partitioning.
       Affects the number of drivers for pipelines containing LocalPartitionNode and cannot exceed the maximum number of
       pipeline drivers configured for the task. Must be at least 1.
   * - exchange.max_buffer_size
     - integer
     - 32MB
     - Size of buffer in the exchange client that holds data fetched from other nodes before it is processed.
       A larger buffer can increase network throughput for larger clusters and thus decrease query processing time
       at the expense of reducing the amount of memory available for other usage.
   * - min_exchange_output_batch_bytes
     - integer
     - 2MB
     - The minimum number of bytes to accumulate in the ExchangeQueue before unblocking a consumer. This is used to avoid
       creating tiny batches which may have a negative impact on performance when the cost of creating vectors is high
       (for example, when there are many columns). To avoid latency degradation, the exchange client unblocks a consumer
       when 1% of the data size observed so far is accumulated.
   * - exchange_output_batch_rows
     - integer
     - 0
     - The number of rows the Exchange operator fills each output batch to. When positive, it replaces the target the
       operator derives from preferred_output_batch_bytes and an estimate of the row size. A batch holds only pages
       taken from the exchange queue together, at most preferred_output_batch_bytes, so it can have fewer rows. A Presto
       page is never split, so a batch can exceed this by part of a page. 0 keeps the derived target.
   * - merge_exchange.max_buffer_size
     - integer
     - 128MB
     - The aggregate buffer size (in bytes) across all exchange clients generated by the merge exchange operator,
       responsible for storing data retrieved from various nodes prior to processing. It is divided
       equally among all clients and has an upper and lower limit of 32MB and 1MB, respectively, per
       client. Enforced approximately, not strictly. A larger size can increase network throughput
       for larger clusters and thus decrease query processing time at the expense of reducing the
       amount of memory available for other usage.
   * - skip_request_data_size_with_single_source_enabled
     - bool
     - false
     -  If true, skip request data size if there is only single source.
        This is used to optimize the Presto-on-Spark use case where each exchange client
        has only one shuffle partition source.
   * - local_merge_source_queue_size
     - integer
     - 2
     - Maximum number of vectors buffered in each local merge source before blocking to wait for consumers.
       Must be at least 1.
   * - max_page_partitioning_buffer_size
     - integer
     - 32MB
     - The maximum size in bytes for the task's buffered output when output is partitioned using hash of partitioning keys. See PartitionedOutputNode::Kind::kPartitioned.
       The producer Drivers are blocked when the buffered size exceeds this.
       The Drivers are resumed when the buffered size goes below OutputBufferManager::kContinuePct (90)% of this.
   * - partitioned_output_eager_flush
     - bool
     - false
     - If true, the PartitionedOutput operator will flush rows eagerly, without waiting until buffers reach certain size. Default is false.
   * - max_output_buffer_size
     - integer
     - 32MB
     - The maximum size in bytes for the task's buffered output.
       The producer Drivers are blocked when the buffered size exceeds this.
       The Drivers are resumed when the buffered size goes below OutputBufferManager::kContinuePct (90)% of this.
   * - min_table_rows_for_parallel_join_build
     - integer
     - 1000
     - The minimum number of table rows that can trigger the parallel hash join table build.
   * - hash_probe_dynamic_filter_pushdown_enabled
     - bool
     - true
     - Whether hash probe can generate any dynamic filter (including Bloom filter) and push down to upstream operators.
   * - hash_probe_string_dynamic_filter_pushdown_enabled
     - bool
     - false
     - Whether hash probe can generate dynamic filter for string types and push down to upstream operators.
   * - hash_probe_bloom_filter_pushdown_max_size
     - integer
     - 0
     - Maximum size in bytes of the Bloom filter that a hash join build
       pushes down to the probe-side scan. 0 disables Bloom filters. A
       build uses a Bloom filter when its keys have too many distinct
       values for an exact filter. The filter takes about 1.2 bytes per
       build-side row, so 16 MB covers builds of up to about 14 million
       rows. Larger builds produce no Bloom filter. The scan tests every
       row against the filter, so the filter should fit in the L3 cache
       with room to spare. Half the L3 size works well, for example
       16 MB on hosts with a 32 MB L3.
   * - bypass_hash_probe_bloom_filter_min_rows
     - integer
     - 0
     - The number of probe rows used to decide whether to bypass the build-side
       Bloom filter for left joins and non-null-aware left semi-project and left
       anti joins. When set to 0, local Bloom filter probing is disabled.
   * - bypass_hash_probe_bloom_filter_min_pct
     - integer
     - 85
     - Bypass the build-side Bloom filter if its acceptance percentage meets
       or exceeds this value. When set to 0, the Bloom filter is bypassed
       without sampling.
   * - debug.validate_output_from_operators
     - bool
     - false
     - If set to true, then during execution of tasks, the output vectors of every operator are validated for consistency.
       This is an expensive check so should only be used for debugging. It can help debug issues where malformed vector
       cause failures or crashes by helping identify which operator is generating them.
   * - enable_expression_evaluation_cache
     - bool
     - true
     - Whether to enable caches in expression evaluation. If set to true, optimizations including vector pools and
       evalWithMemo are enabled.
   * - max_shared_subexpr_results_cached
     - integer
     - 10
     - For a given shared subexpression, the maximum distinct sets of inputs we cache results for. Lambdas can call
       the same expression with different inputs many times, causing the results we cache to explode in size. Putting
       a limit contains the memory usage.
   * - driver_cpu_time_slice_limit_ms
     - integer
     - 0
     - If it is not zero, specifies the time limit that a driver can continuously
       run on a thread before yield. If it is zero, then it no limit.
   * - window_num_sub_partitions
     - integer
     - 1
     - Window operator can be configured to sub-divide window partitions on each thread of execution into groups of
       sub partitions for sequential processing. This setting specifies how many sub-partitions to create for each
       thread. Use 1 to disable sub partitioning.
   * - prefixsort_normalized_key_max_bytes
     - integer
     - 128
     - Maximum number of bytes to use for the normalized key in prefix-sort. Use 0 to disable prefix-sort.
   * - prefixsort_min_rows
     - integer
     - 128
     - Minimum number of rows to use prefix-sort. The default value has been derived using micro-benchmarking.
   * - prefixsort_max_string_prefix_length
     - integer
     - 16
     - Byte length of the string prefix stored in the prefix-sort buffer. This doesn't include the null byte.
   * - shuffle_compression_codec
     - string
     - none
     - Specifies the compression algorithm type to compress the shuffle data to
       trade CPU for network IO efficiency. The supported compression codecs
       are: zlib, snappy, lzo, zstd, lz4 and gzip. none means no compression.
   * - throw_exception_on_duplicate_map_keys
     - bool
     - false
     - By default, if a key is found in multiple given maps, that key's value in the resulting map comes from the last one of those maps.
       If true, throws exception when duplicate keys are found. This configuration is needed by Spark functions `CreateMap`, `MapFromArrays`, `MapFromEntries`, `StringToMap`, `MapConcat`, `TransformKeys`.
   * - generate_constant_maps_as_flat_maps
     - bool
     - false
     - If true, map functions that support it build a flat map when every key is constant. Today only Spark `CreateMap` supports it.
   * - python_call_max_pending_batches
     - integer
     - 2
     - The max number of input batches a Python call operator sends to its Python worker ahead of their
       results, so the worker computes one batch while the next is sent. Must be at least 1.
   * - index_lookup_join_max_prefetch_batches
     - integer
     - 0
     - Specifies the max number of input batches to prefetch to do index lookup ahead. If it is zero,
       then process one input batch at a time.
   * - index_lookup_join_split_output
     - bool
     - true
     - If this is true, then the index join operator might split output for each input batch based
       on the output batch size control. Otherwise, it tries to produce a single output for each input
       batch.
   * - unnest_split_output_batch
     - bool
     - true
     - If this is true, then the unnest operator might split output for each input batch based on the
       output batch size control. Otherwise, it produces a single output for each input batch.
   * - max_num_splits_listened_to
     - integer
     - 0
     - Specifies The max number of input splits to listen to by SplitListener per table scan node per
       worker. It's up to the SplitListener implementation to respect this config.
   * - operator_track_expression_stats
     - bool
     - false
     - If this is true, then operators that evaluate expressions will track stats for expressions that
       are not special forms and return them as part of their operator stats. Tracking these stats can
       be expensive (especially if operator stats are retrieved frequently) and this allows the user to
       explicitly enable it.
   * - rpc.congestion.min_window
     - integer
     - 1
     - Floor the RPC flow\-control congestion window may shrink to under overload in the RPC operator.
       Default 1, which never fully stalls dispatch. The controller clamps this to the range
       [1, maxWindow].
   * - rpc.congestion.batch_start_window
     - integer
     - 0
     - Initial per\-driver BATCH RPC congestion window. 0 keeps the built\-in default of 2.
       Positive values are clamped to [minWindow, maxWindow]. PER_ROW always starts at its ceiling.
       Size at or below the backend's measured concurrency knee: starting above it seeds the
       unloaded\-RTT baseline with queueing delay, leaving only explicit overload errors to shrink
       the window.
   * - rpc.congestion.step_coef
     - double
     - 1.0
     - Multiplier on the RPC congestion window's sqrt(window) additive\-increase headroom. Default 1.0
       is the plain sqrt headroom; lower values converge tighter at small windows. The controller
       clamps this to be non\-negative.
   * - rpc.congestion.async_growth_max_window
     - integer
     - 0
     - Cap for per\-driver BATCH window growth on clean completions that carry no usable latency
       sample. 0 (default) disables recovery growth: overload may shrink the window, and clean
       completions do not grow it back toward the start. Positive values let the window discover
       capacity additively up to the cap. A positive value below the effective BATCH start window
       is raised to that start. The congestion max window remains the overall ceiling.


Expression Evaluation Configuration
-----------------------------------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - expression.eval_simplified
     - boolean
     - false
     - Whether to use the simplified expression evaluation path.
   * - expression.eval_flat_no_nulls
     - boolean
     - true
     - Whether to enable the FlatNoNulls fast path for expression evaluation. When enabled, expressions skip null
       checking and vector decoding when all inputs are flat-encoded with no nulls. Set to false to disable this
       optimization.
   * - expression.track_cpu_usage
     - boolean
     - false
     - Whether to track CPU usage for individual expressions (supported by call and cast expressions). Can be expensive
       when processing small batches, e.g. < 10K rows.
   * - expression.track_cpu_usage_for_functions
     - string
     - ""
     - Comma-separated list of function names to selectively track CPU usage for. Only applicable when
       ``expression.track_cpu_usage`` is set to false. Function names are case-insensitive and will be normalized
       to lowercase. This allows fine-grained control over CPU tracking overhead when only specific functions need to
       be monitored.
   * - expression.adaptive_cpu_sampling
     - boolean
     - false
     - Enables adaptive per-function CPU usage sampling. Each function is calibrated over 6 batches (1 warmup + 5
       calibration) to measure the overhead of CPU tracking (clock_gettime) relative to the function's execution time.
       The timer overhead is measured once per ExprSet and shared across all functions. Functions where tracking overhead
       is acceptable are always tracked; functions where overhead exceeds ``expression.adaptive_cpu_sampling_max_overhead_pct``
       are sampled at a rate proportional to their overhead. Sampled timing stats are extrapolated to approximate
       full-population values.
   * - expression.adaptive_cpu_sampling_max_overhead_pct
     - float
     - 1.0
     - Maximum acceptable CPU tracking overhead percentage per function, used with ``expression.adaptive_cpu_sampling``.
       Functions whose tracking overhead exceeds this threshold are sampled at a rate of
       ceil(overhead_pct / max_overhead_pct). For example, with max_overhead=1.0, a function with 70% tracking overhead
       is sampled every 70th batch, bounding its effective overhead to ~1%. Must be greater than 0.
   * - legacy_cast
     - bool
     - false
     - Enables legacy CAST semantics if set to true. CAST(timestamp AS varchar) uses 'T' as separator between date and
       time (instead of a space), and the year part is not padded.
   * - cast_match_struct_by_name
     - bool
     - false
     - This flag makes the Row conversion to by applied in a way that the casting row field are matched by name instead of position.
   * - cast_string_to_floating_point_lenient_inf_nan
     - bool
     - false
     - If true, casting a VARCHAR to REAL or DOUBLE with Presto semantics also accepts the C-style spellings of the
       special floating-point values: ``inf``, ``infinity`` and ``nan`` in any letter case, with an optional leading
       sign. By default only the Presto spellings ``Infinity`` and ``NaN`` are accepted, in exactly that letter case.
       This deviates from Presto; enable it to cast data whose writer printed the values the way glibc, Python and
       numpy do. Spark CAST and casts from JSON are not affected.
   * - expression.max_array_size_in_reduce
     - integer
     - 100000
     - ``Reduce`` function will throw an error if encountered an array of size greater than this.
   * - expression.max_compiled_regexes
     - integer
     - 100
     - Controls maximum number of compiled regular expression patterns per batch.
   * - expression.min_rows_for_peeling
     - integer
     - 0
     - Minimum number of selected rows for expression evaluation to peel dictionary encodings off its inputs. Below it,
       a function whose only non-constant input is a dictionary gets that input flattened instead, unless its rows are
       large enough that copying them costs more than peeling.
   * - debug_disable_expression_with_peeling
     - bool
     - false
     - Disable optimization in expression evaluation to peel common dictionary layer from inputs. Should only be used for debugging.
   * - debug_disable_common_sub_expressions
     - bool
     - false
     - Disable optimization in expression evaluation to re-use cached results for common sub-expressions. Should only be used for debugging.
   * - debug_disable_expression_with_memoization
     - bool
     - false
     - Disable optimization in expression evaluation to re-use cached results between subsequent input batches that are dictionary encoded and have the same alphabet(underlying flat vector). Should only be used for debugging.
   * - debug_disable_expression_with_lazy_inputs
     - bool
     - false
     - Disable optimization in expression evaluation to delay loading of lazy inputs unless required. Should only be used for debugging.
   * - debug_lambda_function_evaluation_batch_size
     - integer
     - 10000
     - Some lambda functions over arrays and maps are evaluated in batches of the underlying elements that comprise the arrays/maps. This is done to make the batch size managable as array vectors can have thousands of elements each and hit scaling limits as implementations typically expect BaseVectors to a couple of thousand entries. This lets up tune those batch sizes. Setting this to zero is setting unlimited batch size.
   * - debug_bing_tile_children_max_zoom_shift
     - integer
     - 5
     - The UDF `bing_tile_children` generates the children of a Bing tile based on a specified target zoom level. The number of children produced is determined by the difference between the target zoom level and the zoom level of the input tile. This configuration limits the number of children by capping the maximum zoom level difference, with a default value set to 5. This cap is necessary to prevent excessively large array outputs, which can exceed the size limits of the elements vector in the Velox array vector.


Memory Management
-----------------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - max_partial_aggregation_memory
     - integer
     - 16MB
     - Maximum amount of memory in bytes for partial aggregation results. Increasing this value can result in less
       network transfer and lower CPU utilization by allowing more groups to be kept locally before being flushed,
       at the cost of additional memory usage.
   * - max_extended_partial_aggregation_memory
     - integer
     - 16MB
     - Maximum amount of memory in bytes for partial aggregation results if cardinality reduction is below
       `partial_aggregation_reduction_ratio_threshold`. Every time partial aggregate results size reaches
       `max_partial_aggregation_memory` bytes, the results are flushed. If cardinality reduction is below
       `partial_aggregation_reduction_ratio_threshold`,
       i.e. `number of result rows / number of input rows > partial_aggregation_reduction_ratio_threshold`,
       memory limit for partial aggregation is automatically doubled up to `max_extended_partial_aggregation_memory`.
       This adaptation is disabled by default, since the value of `max_extended_partial_aggregation_memory` equals the
       value of `max_partial_aggregation_memory`. Specify higher value for `max_extended_partial_aggregation_memory` to enable.
   * - query_memory_reclaimer_priority
     - integer
     - 2147483647
     - Priority of the query in the memory pool reclaimer. Lower value means higher priority. This is used in
       global arbitration victim selection.

Spilling
--------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - spill_enabled
     - boolean
     - false
     - Spill memory to disk to avoid exceeding memory limits for the query.
   * - aggregation_spill_enabled
     - boolean
     - true
     - When `spill_enabled` is true, determines whether HashAggregation operator can spill to disk under memory pressure.
   * - join_spill_enabled
     - boolean
     - true
     - When `spill_enabled` is true, determines whether HashBuild and HashProbe operators can spill to disk under memory pressure.
   * - local_merge_spill_enabled
     - boolean
     - false
     - When `spill_enabled` is true, determines whether LocalMerge operators can spill to disk to cap memory usage.
   * - local_merge_max_num_merge_sources
     - integer
     - 2^32 - 1
     - When `local_merge_spill_enabled` is true, the maximum number of sources a LocalMerge operator merges at a time.
       Must be at least 1.
   * - mixed_grouped_mode_hash_join_spill_enabled
     - boolean
     - false
     - When both `spill_enabled` and `join_spill_enabled` are true, determines if HashProbe and HashBuild are able to spill under mixed grouped execution mode.
   * - order_by_spill_enabled
     - boolean
     - true
     - When `spill_enabled` is true, determines whether OrderBy operator can spill to disk under memory pressure.
   * - window_spill_enabled
     - boolean
     - true
     - When `spill_enabled` is true, determines whether Window operator can spill to disk under memory pressure.
   * - window_spill_min_read_batch_rows
     - integer
     - 1000
     - When processing spilled window data, read batches of whole partitions having at least that many rows. Set to 1 to
       read one whole partition at a time. Each driver processing the Window operator will process that much data at
       once.
   * - row_number_spill_enabled
     - boolean
     - true
     - When `spill_enabled` is true, determines whether RowNumber operator can spill to disk under memory pressure.
   * - topn_row_number_spill_enabled
     - boolean
     - true
     - When `spill_enabled` is true, determines whether TopNRowNumber operator can spill to disk under memory pressure.
   * - mark_distinct_spill_enabled
     - boolean
     - false
     - When `spill_enabled` is true, determines whether MarkDistinct operator can spill to disk under memory pressure.
   * - writer_spill_enabled
     - boolean
     - true
     - When `writer_spill_enabled` is true, determines whether TableWriter operator can flush the buffered data to disk
       under memory pressure.
   * - aggregation_spill_memory_threshold
     - integer
     - 0
     - Maximum amount of memory in bytes that a final aggregation can use before spilling. 0 means unlimited.
   * - join_spill_memory_threshold
     - integer
     - 0
     - Maximum amount of memory in bytes that a hash join build side can use before spilling. 0 means unlimited.
   * - order_by_spill_memory_threshold
     - integer
     - 0
     - Maximum amount of memory in bytes that an order by can use before spilling. 0 means unlimited.
   * - writer_flush_threshold_bytes
     - integer
     - 96MB
     - Minimum memory footprint size required to reclaim memory from a file writer by flushing its buffered data to disk.
   * - min_spillable_reservation_pct
     - integer
     - 5
     - The minimal available spillable memory reservation in percentage of the current memory usage. Suppose the current
       memory usage size of M, available memory reservation size of N and min reservation percentage of P,
       if M * P / 100 > N, then spiller operator needs to grow the memory reservation with percentage of
       'spillable_reservation_growth_pct' (see below). This ensures we have sufficient amount of memory reservation to
       process the large input outlier.
   * - spillable_reservation_growth_pct
     - integer
     - 10
     - The spillable memory reservation growth percentage of the current memory usage. Suppose a growth percentage of N
       and the current memory usage size of M, the next memory reservation size will be M * (1 + N / 100). After growing
       the memory reservation K times, the memory reservation size will be M * (1 + N / 100) ^ K. Hence the memory
       reservation grows along a series of powers of (1 + N / 100). If the memory reservation fails, it starts spilling.
   * - max_spill_level
     - integer
     - 1
     - The maximum allowed spilling level with zero being the initial spilling level. Applies to hash join build
       spilling which might use recursive spilling when the build table is very large. -1 means unlimited.
       In this case an extremely large query might run out of spilling partition bits. The max spill level
       can be used to prevent a query from using too much io and cpu resources.
   * - max_spill_run_rows
     - integer
     - 12582912
     - The max number of rows to fill and spill for each spill run. This is used to cap the memory used for spilling.
       If it is zero, then there is no limit and spilling might run out of memory. Based on offline test results, the
       default value is set to 12 million rows which uses ``~128MB`` memory when to fill a spill run.
       Relation between spill rows and memory usage are as follows:
       12 million rows: ``128 MB``, 30 million rows: ``256 MB``, 60 million rows: ``512 MB``
   * - max_spill_file_size
     - integer
     - 0
     - The maximum allowed spill file size. Zero means unlimited.
   * - max_spill_bytes
     - integer
     - 107374182400
     - The max spill bytes limit set for each query. This is used to cap the storage used for spilling.
       If it is zero, then there is no limit and spilling might exhaust the storage or takes too long to run.
       The default value is set to 100 GB.
   * - spill_write_buffer_size
     - integer
     - 4MB
     - The maximum size in bytes to buffer the serialized spill data before write to disk for IO efficiency.
       If set to zero, buffering is disabled.
   * - spill_read_buffer_size
     - integer
     - 1MB
     - The buffer size in bytes to read from one spilled file. If the underlying filesystem supports async
       read, we do read-ahead with double buffering, which doubles the buffer used to read from each spill file.
   * - min_spill_run_size
     - integer
     - 256MB
     - The minimum spill run size (bytes) limit used to select partitions for spilling. The spiller tries to spill a
       previously spilled partitions if its data size exceeds this limit, otherwise it spills the partition with most data.
       If the limit is zero, then the spiller always spills a previously spilled partition if it has any data. This is
       to avoid spill from a partition with a small amount of data which might result in generating too many small
       spilled files.
   * - spill_compression_codec
     - string
     - none
     - Specifies the compression algorithm type to compress the spilled data before write to disk to trade CPU for IO
       efficiency. The supported compression codecs are: zlib, snappy, lzo, zstd, lz4 and gzip.
       none means no compression.
   * - spill_num_max_merge_files
     - integer
     - 0
     - The max number of files to merge at a time when merging sorted files into a single ordered stream. 0 means unlimited.
       This is used to reduce memory pressure by capping the number of open files when merging spilled sorted files to
       avoid using too much memory and causing OOM. Note that this is only applicable for ordered spill.
   * - spill_prefixsort_enabled
     - bool
     - false
     - Enable the prefix sort or fallback to timsort in spill. The prefix sort is faster than std::sort but requires the
       memory to build normalized prefix keys, which might have potential risk of running out of server memory.
   * - spiller_start_partition_bit
     - integer
     - 29
     - The start partition bit which is used with `spiller_num_partition_bits` together to calculate the spilling partition number.
   * - spiller_num_partition_bits
     - integer
     - 3
     - The number of bits (N) used to calculate the spilling partition number for hash join and RowNumber: 2 ^ N. At the moment the maximum
       value is 3, meaning we only support up to 8-way spill partitioning.
   * - testing.spill_pct
     - integer
     - 0
     - Percentage of aggregation or join input batches that will be forced to spill for testing. 0 means no extra spilling.

Aggregation
-----------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - abandon_partial_aggregation_min_rows
     - integer
     - 100,000
     - Number of input rows to receive before starting to check whether to abandon partial aggregation.
   * - abandon_partial_aggregation_min_pct
     - integer
     - 80
     - Abandons partial aggregation if number of groups equals or exceeds this percentage of the number of input rows.
   * - aggregation_compaction_bytes_threshold
     - integer
     - 0
     - Memory threshold in bytes for triggering string compaction during global
       aggregation. When total string storage exceeds this limit with high unused
       memory ratio, compaction is triggered to reclaim dead strings. Disabled by
       default (0). Currently only applies to approx_most_frequent aggregate with
       StringView type during global aggregation.
   * - aggregation_compaction_unused_memory_ratio
     - double
     - 0.25
     - Ratio of unused (evicted) bytes to total bytes that triggers compaction.
       The value is in the range of [0, 1). Currently only applies to approx_most_frequent
       aggregate with StringView type during global aggregation. May be extended
       to other aggregation types on-demand.
   * - aggregation_memory_compaction_reclaim_enabled
     - bool
     - false
     - If true, enables lightweight memory compaction before spilling during
       memory reclaim in aggregation. When enabled, the aggregation operator
       will try to compact aggregate function state (e.g., free dead strings)
       before resorting to spilling.
   * - streaming_aggregation_min_output_batch_rows
     - integer
     - 0
     - In streaming aggregation, wait until we have enough number of output rows
       to produce a batch of size specified by this. If set to 0, then
       Operator::outputBatchRows will be used as the min output batch rows.
   * - vector_index_train_threads
     - integer
     - 1
     - Number of threads :func:`vector_index_train` trains a codec on, for both
       OpenMP and MKL. Positive. Training runs on its driver's thread with the
       default; more threads compete with the other drivers on the host.

Table Scan
------------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - max_split_preload_per_driver
     - integer
     - 2
     - Maximum number of splits to preload per driver. Set to 0 to disable preloading.
   * - table_scan_scaled_processing_enabled
     - bool
     - false
     - If true, enables the scaled table scan processing. For each table scan
       plan node, a scan controller is used to control the number of running scan
       threads based on the query memory usage. It keeps increasing the number of
       running threads until the query memory usage exceeds the threshold defined
       by 'table_scan_scale_up_memory_usage_ratio'.
   * - table_scan_scale_up_memory_usage_ratio
     - double
     - 0.5
     - The query memory usage ratio used by scan controller to decide if it can
       increase the number of running scan threads. When the query memory usage
       is below this ratio, the scan controller scale up the scan processing by
       increasing the number of running scan threads, and stop once exceeds this
       ratio. The value is in the range of [0, 1]. This only applies if
       'table_scan_scaled_processing_enabled' is true.
   * - table_scan_output_batch_rows_override
     - integer
     - 0
     - If non-zero, overrides the number of rows in each output batch produced
       by the TableScan operator, bypassing the dynamic batch size calculation.
       This is useful for correctness testing where a fixed batch size is needed
       to produce deterministic results. Zero means 'no override'.

Table Writer
------------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - task_writer_count
     - integer
     - 4
     - The number of parallel table writer threads per task. Must be at least 1.
   * - task_partitioned_writer_count
     - integer
     - task_writer_count
     - The number of parallel table writer threads per task for partitioned
       table writes. If not set, use 'task_writer_count' as default. Must be at least 1.
   * - scaled_writer_rebalance_max_memory_usage_ratio
     - double
     - 0.7
     - The max ratio of a query used memory to its max capacity, and the scale
       writer exchange stops scaling writer processing if the query's current
       memory usage exceeds this ratio. The value is in the range of (0, 1].
   * - scaled_writer_max_partitions_per_writer
     - integer
     - 128
     - The max number of logical table partitions that can be assigned to a
       single table writer thread. The logical table partition is used by local
       exchange writer for writer scaling, and multiple physical table
       partitions can be mapped to the same logical table partition based on the
       hash value of calculated partitioned ids.
   * - scaled_writer_min_partition_processed_bytes_rebalance_threshold
     - integer
     - 128MB
     - Minimum amount of data processed by a logical table partition to trigger
       writer scaling if it is detected as overloaded by scale wrirer exchange.
   * - scaled_writer_min_processed_bytes_rebalance_threshold
     - integer
     - 256MB
     - Minimum amount of data processed by all the logical table partitions to
       trigger skewed partition rebalancing by scale writer exchange.

Connector Config
----------------
Connector config is initialized on velox runtime startup and is shared among queries as the default config across all connectors.
Each query can override the config by setting corresponding query session properties such as in Prestissimo.

.. list-table::
   :widths: 20 20 10 10 70
   :header-rows: 1

   * - Configuration Property Name
     - Session Property Name
     - Type
     - Default Value
     - Description
   * - user
     -
     - string
     - ""
     - The user of the query. Used for storage logging.
   * - source
     -
     - string
     - ""
     - The source of the query. Used for storage access and logging.
   * - schema
     -
     - string
     - ""
     - The schema of the query. Used for storage logging.

Hive Connector
--------------
Hive connector configuration is loaded when Velox starts and provides the
default behavior for queries that use that connector instance.

Some of these defaults can be overridden for a single query by setting a
session property in the engine, such as Prestissimo. A connector configuration
key and a session property name are different things:

* The connector configuration key is the name you put in the connector
  configuration file, for example ``hive.max-partitions-per-writers``.
* The session property name is the per-query override exposed by the engine, for
  example ``max_partitions_per_writers``.
* Connector configuration keys use ``-`` between words, while session
  property names usually use ``_`` between words.

If a session override is available, the description includes ``Session:
<name>``. That override applies only to the current query; it does not change
the connector's configured default.

Hive connector properties include table scan behavior, file I/O, metadata and
index caching, file handle caching, table writes, and file-format-specific
reader and writer behavior. In the common table below, property names are shown
without the ``hive.`` prefix; for example, ``max-partitions-per-writers`` is
configured as ``hive.max-partitions-per-writers``. In the ORC, Parquet, and
Nimble tables, the listed value is usually appended to the prefix shown in the
section title. When an option uses a legacy ``orc.`` or ``nimble.`` key
instead, the description calls that out explicitly.

Properties of type ``capacity`` accept human-readable size strings such as ``512kB``, ``128MB``, ``1GB``, etc.
Properties of type ``integer`` with byte-valued defaults (shown as ``256KB``, ``8MB``, etc. for readability)
must be specified as raw byte counts.

Common Options
^^^^^^^^^^^^^^

.. raw:: html

   <style>
   table.hive-config-table {
     width: 100%;
   }
   table.hive-config-table td:first-child .docutils.literal,
   table.hive-config-table td:first-child .docutils.literal > .pre,
   table.hive-config-table td:last-child .docutils.literal,
   table.hive-config-table td:last-child .docutils.literal > .pre {
     overflow-wrap: anywhere;
     white-space: normal;
     word-break: break-word;
   }
   </style>

.. list-table::
   :class: hive-config-table
   :widths: 56 10 10 44
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - ``max-partitions-per-writers``
     - integer
     - 128
     - Maximum number of (bucketed) partitions per a single table writer instance. Session: ``max_partitions_per_writers``.
   * - ``max-bucket-count``
     - integer
     - 100000
     - Maximum number of buckets that a table writer is allowed to write to. Session: ``max_bucket_count``.
   * - ``insert-existing-partitions-behavior``
     - string
     - ERROR
     - **Allowed values:** ``OVERWRITE``, ``ERROR``. The behavior on insert existing partitions. This property only derives
       the update mode field of the table writer operator output. ``OVERWRITE``
       sets the update mode to indicate overwriting a partition if exists. ``ERROR`` sets the update mode to indicate
       error throwing if writing to an existing partition. Session: ``insert_existing_partitions_behavior``.
   * - ``immutable-partitions``
     - bool
     - false
     - If true, disallow appending data to an existing unpartitioned table. Velox currently does not support appending
       to existing partitions.
   * - ``file-column-names-read-as-lower-case``
     - bool
     - false
     - True if reading the source file column names as lower case, and planner should guarantee
       the input column name and filter is also lower case to achive case-insensitive read. Session: ``file_column_names_read_as_lower_case``.
   * - ``partition_path_as_lower_case``
     - bool
     - true
     - If true, the partition directory will be converted to lowercase when executing a table write operation. Session: ``partition_path_as_lower_case``.
   * - ``allow-null-partition-keys``
     - bool
     - true
     - Determines whether null values for partition keys are allowed or not. If not, fails with "Partition key must
       not be null" error message when writing data with null partition key.
       Null check for partitioning key should be used only when partitions are generated dynamically during query execution.
       For queries that write to fixed partitions, this check should happen much earlier before the Velox execution even starts.
       Session: ``allow_null_partition_keys``.
   * - ``ignore_missing_files``
     - bool
     - false
     - If true, splits that refer to missing files don't generate errors and are processed as empty splits. Session: ``ignore_missing_files``.
   * - ``max-coalesced-bytes``
     - integer
     - 128MB
     - Maximum size in bytes to coalesce requests to be fetched in a single request. Session: ``max-coalesced-bytes``.
   * - ``max-coalesced-distance``
     - capacity
     - 512KB
     - Maximum distance in capacity units between chunks to be fetched that may be coalesced into a single request.
   * - ``prefetch-rowgroups``
     - integer
     - 1
     - Number of row groups to prefetch.
   * - ``parallel-unit-load-count``
     - integer
     - 0
     - Number of units, such as stripes, to load in parallel. 0 disables parallel unit loading. Session: ``parallel_unit_load_count``.
   * - ``load-quantum``
     - integer
     - 8MB
     - Define the size of each coalesce load request. E.g. in Parquet scan, if it's bigger than rowgroup size then the whole row group can be fetched together. Otherwise, the row group will be fetched column chunk by column chunk. Session: ``load-quantum``.
   * - ``num_cached_file_handles``
     - integer
     - 20000
     - Maximum number of entries in the file handle cache. The value must be non-negative. Zero value
       indicates infinite cache capacity.
   * - ``file-handle-cache-enabled``
     - bool
     - true
     - Enables caching of file handles if true. Disables caching if false. File handle cache should be
       disabled if files are not immutable, i.e. file content may change while file path stays the same.
   * - ``file-handle-expiration-duration-ms``
     - integer
     - 0
     - Expiration time in milliseconds for file handle cache entries. 0 disables time-based expiration.
   * - ``write-file-create-config``
     - string
     - ""
     - Free-form configuration passed to the underlying file system when creating write files. Key
       ``hive.write_file_create_config`` is also accepted.
   * - ``sort-writer-max-output-rows``
     - integer
     - 1024
     - Maximum number of rows for sort writer in one batch of output. This is to limit the memory usage of sort writer.
       Session: ``sort_writer_max_output_rows``.
   * - ``sort-writer-max-output-bytes``
     - capacity
     - 10MB
     - Maximum bytes for sort writer in one batch of output. This is to limit the memory usage of sort writer.
       Session: ``sort_writer_max_output_bytes``.
   * - ``sort-writer-finish-time-slice-limit-ms``
     - integer
     - 5000
     - Time slice limit in milliseconds for sort writer finish. 0 means no limit. Session: ``sort_writer_finish_time_slice_limit_ms``.
   * - ``sort-writer-num-unique-key-columns``
     - integer
     - 0
     - Number of leading sort columns that identify a row in a sorted bucketed write. The sort writer keeps the first row
       of each run of equal values in these columns within a bucket file and drops the rest. Zero keeps every row.
       The write fails if this is above zero and the write is not bucketed, or if it is above the number of sort columns.
       Session: ``sort_writer_num_unique_key_columns``.
   * - ``file-preload-threshold``
     - integer
     - 8MB
     - Usually Velox fetches the meta data firstly then fetch the rest of file. But if the file is very small, Velox can fetch the whole file directly to avoid multiple IO requests.
       The parameter controls the threshold when whole file is fetched.
   * - ``stats-based-filter-reorder-disabled``
     - bool
     - false
     - If true, disable the stats based filter reordering during the read processing, and the
       filter execution order is totally determined by the filter type. Otherwise, the file
       reader will dynamically adjust the filter execution order based on the past filter
       execution stats. Session: ``stats_based_filter_reorder_disabled``.
   * - ``selective-nimble-reader-enabled``
     - bool
     - true
     - Enable selective Nimble reader. Session: ``selective_nimble_reader_enabled``.
   * - ``nimble-lazy-file-stats``
     - bool
     - false
     - Decode Nimble file column statistics on first use, and only those a read needs, instead of all
       of them when the file is opened. Do not prepend ``hive.``. Session: ``nimble_lazy_file_stats``.
   * - ``index-enabled``
     - bool
     - false
     - Use the cluster index for filter-based row pruning. Session: ``index_enabled``.
   * - ``reader.timestamp-unit``
     - integer
     - 3
     - Unit for reading timestamps from files. Supported values are ``3`` for milliseconds,
       ``6`` for microseconds, and ``9`` for nanoseconds. Key
       ``hive.reader.timestamp-unit`` is also accepted. Session: ``reader.timestamp_unit``.
   * - ``reader.timestamp-partition-value-as-local-time``
     - bool
     - true
     - Reads TIMESTAMP partition value as local time if true. Otherwise, reads
       as UTC. This setting does not apply to TIMESTAMP_UTC partition values,
       which are always read as UTC. Session: ``reader.timestamp_partition_value_as_local_time``.
   * - ``preserve-flat-maps-in-memory``
     - bool
     - false
     - Whether to preserve flat maps in memory as FlatMapVectors instead of converting them to MapVectors. This is only applied during data reading inside the DWRF and Nimble readers, not during downstream processing like expression evaluation etc.
       Session: ``preserve_flat_maps_in_memory``.
   * - ``max-rows-per-index-request``
     - integer
     - 0
     - Maximum number of output rows to return per index lookup request. The limit is applied to the actual output rows
       after filtering. 0 means no limit (default). Session: ``max_rows_per_index_request``.
   * - ``cache-metadata``
     - bool
     - false
     - Whether to cache file metadata (footer, stripes, index) in the process-wide AsyncDataCache. When enabled,
       the first reader performs a speculative tail read and populates the cache; subsequent readers on the same file
       serve metadata from cache with zero file IO. Currently only supported by Nimble format. Session: ``cache_metadata``.
   * - ``pin-metadata``
     - bool
     - false
     - Whether to pin parsed metadata objects (e.g., StripeGroup, IndexGroup) in the reader's metadata cache with
       strong references so they are never evicted. This avoids re-reading and re-parsing metadata on every stripe
       access when weak-pointer cache entries would otherwise expire. Can be used independently of
       cache-metadata. Currently only supported by Nimble format. Session: ``pin_metadata``.
   * - ``cache-index``
     - bool
     - false
     - Whether to cache index data (e.g., cluster index key stream) in the async data cache.
       Currently only supported by Nimble format. Session: ``cache_index``.
   * - ``pin-index``
     - bool
     - false
     - Whether to pin parsed index objects (e.g., HashIndex, SortedIndex) in the reader's index cache with
       strong references so they are never evicted. Can be used independently of
       cache-index. Currently only supported by Nimble format. Session: ``pin_index``.
   * - ``reader.collect-column-cpu-metrics``
     - bool
     - false
     - If true, enables collection of per-column timing statistics during file reading. This includes
       decompression and decode CPU time metrics for each column, reported as runtime metrics in the format
       ``column_<nodeId>.<type>.decompressCPUTimeNanos`` and ``column_<nodeId>.<type>.decodeCPUTimeNanos``.
       Useful for performance analysis and identifying slow columns. Session: ``reader.collect_column_cpu_metrics``.
   * - ``use-column-names``
     - bool
     - false
     - Map table fields to file fields using names instead of indices. This is
       a connector/session-level default column matching policy and applies
       uniformly to all file formats read by the connector, for example ORC,
       DWRF, and Parquet. Split-specific column mapping mode, when present,
       takes precedence over this setting. The connector property is scoped by
       connector ID, for example ``hive.use-column-names`` or ``iceberg.use-column-names``.
       Session: ``use_column_names``.

ORC Options (prefix ``hive.orc.``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: hive-config-table
   :widths: 56 10 10 44
   :header-rows: 1

   * - Property Suffix
     - Type
     - Default Value
     - Description
   * - ``footer-speculative-io-size``
     - integer
     - 256KB
     - Speculative tail-read size in bytes when opening ORC files. Controls how many bytes are read from the end
       of the file to load the footer and nearby metadata in a single IO operation.
       Set to 0 for adaptive mode. Configure as ``orc.footer-speculative-io-size``; do not prepend ``hive.``.
       Session: ``orc_footer_speculative_io_size``.
   * - ``writer.stripe-max-size``
     - string
     - 64M
     - Maximum stripe size in orc writer. Session: ``orc_optimized_writer_max_stripe_size``.
   * - ``writer.dictionary-max-memory``
     - string
     - 16M
     - Maximum dictionary memory that can be used in orc writer. Session: ``orc_optimized_writer_max_dictionary_memory``.
   * - ``writer.integer-dictionary-encoding-enabled``
     - bool
     - true
     - Whether or not dictionary encoding of integer types should be used by the ORC writer.
       Session: ``orc_optimized_writer_integer_dictionary_encoding_enabled``.
   * - ``writer.string-dictionary-encoding-enabled``
     - bool
     - true
     - Whether or not dictionary encoding of string types should be used by the ORC writer.
       Session: ``orc_optimized_writer_string_dictionary_encoding_enabled``.
   * - ``writer.linear-stripe-size-heuristics``
     - bool
     - true
     - Enables historical based stripe size estimation after compression. Session: ``orc_writer_linear_stripe_size_heuristics``.
   * - ``writer.max-target-file-size``
     - capacity
     - 0B
     - Maximum target file size for ORC writers. When a file exceeds this size during writing, the writer
       closes the current file and starts writing to a new file. Accepts human-readable values like
       "1GB". Zero means no limit (default). File rotation is not supported for bucketed tables or
       sorted writes. Session: ``orc_writer_max_target_file_size``.
   * - ``writer.min-compression-size``
     - integer
     - 1024
     - Minimal number of items in an encoded stream. Session: ``orc_writer_min_compression_size``.
   * - ``writer.compression-level``
     - tinyint
     - 3 for ZSTD and 4 for ZLIB
     - The compression level to use with ZLIB and ZSTD. Session: ``orc_optimized_writer_compression_level``.

Parquet Options (prefix ``hive.parquet.``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: hive-config-table
   :widths: 56 10 10 44
   :header-rows: 1

   * - Property Suffix
     - Type
     - Default Value
     - Description
   * - ``footer-speculative-io-size``
     - integer
     - 256KB
     - Speculative tail-read size in bytes when opening Parquet files. Controls how many bytes are read from the end
       of the file to load the footer and nearby metadata in a single IO operation.
       Set to 0 for adaptive mode. Session: ``parquet_footer_speculative_io_size``.
   * - ``allow-int32-narrowing``
     - bool
     - false
     - Allow reading INT32 Parquet columns as a narrower integer type. Session: ``parquet_allow_int32_narrowing``.
   * - ``null-struct-if-all-fields-missing``
     - bool
     - false
     - When name-based mapping is enabled and all requested fields of a struct
       are missing in a Parquet file, return a NULL struct instead of preserving
       the parent struct nullness and returning a non-null struct with all-null
       children. Session: ``parquet_null_struct_if_all_fields_missing``.
   * - ``footer-memory-tracking-threshold``
     - integer
     - disabled (max uint64)
     - Serialized footer byte size above which the Parquet reader engages
       memory tracking for the deserialized footer. Disabled by default
       because the tracking path adds per-file CPU (walking the inline
       struct tree to estimate heap usage) and the estimate is approximate;
       enable it on workloads where large Parquet footers (millions of
       columns or row groups) can dominate worker memory and cause silent
       OOMs.

       The threshold is compared against the serialized footer length
       reported in the file trailer. The reported reservation is the
       estimated heap footprint of the deserialized footer, which can be
       several times the serialized length (in observed cases ~7-8x for
       wide schemas). Pick the threshold based on the serialized size you
       are willing to silently absorb; e.g. setting it to 16MB will start
       tracking once the deserialized estimate is likely to exceed ~100MB.

       Tracking is approximate: the estimate walks the thrift struct tree
       at file-open time and is never re-measured against the allocator.
       It cannot prevent the initial deserialization allocation — that
       memory is already on the heap — but it makes the footprint visible
       to the pool so the next allocation check fails fast instead of
       silently over-consuming. The reservation shrinks as row groups are
       skipped by filterRowGroups and is released in full when the reader
       is destroyed. When tracking engages, the estimate is also surfaced
       per scan via the runtime stat ``parquet.footerEstimatedBytes`` so
       operators can compare it against actual pool usage. Session: ``parquet_footer_memory_tracking_threshold``.
   * - ``writer.max-target-file-size``
     - capacity
     - 0B
     - Maximum target file size for Parquet writers. When a file exceeds this size during writing, the writer
       closes the current file and starts writing to a new file. Accepts human-readable values like
       "1GB". Zero means no limit (default). File rotation is not supported for bucketed tables or
       sorted writes.

       Session: ``parquet_writer_max_target_file_size``.

       Row-group sizing is independent of this setting. The soft byte target is configured by
       ``writer.row-group-size``, and the row count by ``writer.row-group-rows``. When
       ``writer.max-target-file-size`` is set, the writer may flush the current row group early so
       the accumulated file size is visible and rotation can occur.
   * - ``writer.enable-dictionary``
     - bool
     - true
     - Whether to enable dictionary encoding when writing into Parquet through the Arrow bridge.
       Session: ``hive.parquet.writer.enable_dictionary``.
   * - ``writer.dictionary-page-size-limit``
     - string
     - 1MB
     - Dictionary Page size used when writing into Parquet through Arrow bridge. This setting is applicable only when dictionary encoding is enabled.
       Session: ``hive.parquet.writer.dictionary_page_size_limit``.
   * - ``writer.timestamp-unit``
     - tinyint
     - 9
     - Timestamp unit used when writing timestamps into Parquet through Arrow bridge.
       Valid values are 3 (millisecond), 6 (microsecond), and 9 (nanosecond).
       Session: ``hive.parquet.writer.timestamp_unit``.
   * - ``writer.datapage-version``
     - string
     - V1
     - Data Page version used when writing into Parquet through Arrow bridge.
       Valid values are "V1" and "V2". Session: ``hive.parquet.writer.datapage_version``.
   * - ``writer.page-size``
     - string
     - 1MB
     - Data Page size used when writing into Parquet through Arrow bridge. Session: ``hive.parquet.writer.page_size``.
   * - ``writer.batch-size``
     - integer
     - 1024
     - Batch size used when writing into Parquet through Arrow bridge. Session: ``hive.parquet.writer.batch_size``.
   * - ``writer.row-group-size``
     - string
     - 128MB
     - Soft target for the serialized row group size. The estimate includes compressed bytes for
       encoded pages and estimated bytes for data that has not yet been serialized into pages, so a
       row group may slightly exceed the target. Session: ``parquet_writer_row_group_size``.
   * - ``writer.row-group-rows``
     - integer
     - 1048576
     - Maximum number of rows in a row group. Session: ``parquet_writer_row_group_rows``.
   * - ``writer.created-by``
     - string
     - parquet-cpp-velox version 0.0.0
     - Created-by value used when writing to Parquet.
   * - ``writer.enable-store-decimal-as-integer``
     - bool
     - true
     - Whether to store DECIMAL values using integer physical types (INT32/INT64) when precision allows.
       When false, all DECIMAL values are stored as FIXED_LEN_BYTE_ARRAY regardless of precision.
       Session: ``hive.parquet.writer.enable_store_decimal_as_integer``.
   * - ``writer.enable-page-index``
     - bool
     - true
     - Whether to write the Parquet page index (column index and offset index) when writing into
       Parquet through the Arrow bridge. When enabled, per-page statistics are stored in the page
       index instead of the data page headers, letting readers skip pages that cannot match a filter.
       Session: ``hive.parquet.writer.enable_page_index``.
   * - ``writer.size-statistics-level``
     - string
     - PAGE_AND_COLUMN_CHUNK
     - Controls Parquet size statistics written by the Arrow bridge. ``NONE`` disables size
       statistics; ``COLUMN_CHUNK`` writes only column-chunk statistics; and
       ``PAGE_AND_COLUMN_CHUNK`` writes both column-chunk and page-level statistics. Page-level
       statistics require ``writer.enable-page-index`` to be enabled.
       Session: ``hive.parquet.writer.size_statistics_level``.

Nimble Options (prefix ``hive.nimble.``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: hive-config-table
   :widths: 56 10 10 44
   :header-rows: 1

   * - Property Suffix
     - Type
     - Default Value
     - Description
   * - ``footer-speculative-io-size``
     - integer
     - 8MB
     - Speculative tail-read size in bytes when opening Nimble files. Controls how many bytes are read from the end
       of the file to load the footer and nearby metadata in a single IO operation.
       Set to 0 for adaptive mode. Configure as ``nimble.footer-speculative-io-size``; do not prepend ``hive.``.
       Session: ``nimble_footer_speculative_io_size``.
   * - ``lazy-column-io``
     - boolean
     - false
     - Lazy IO for Nimble projected columns without pushdown filters, remaining filters, or transforms.
       Lazy IO columns are loaded through a separate buffered input other than the one used by early
       materialization during the scan. If all rows from a stripe have been filtered out, lazy IO will
       not be triggered. NOTE: lazy IO applies the same restriction as lazy materialization which doesn't
       allow lazy IO across stripes. Configure as ``nimble.lazy-column-io``; do not prepend ``hive.``.
       Session: ``nimble_lazy_column_io``.
   * - ``preserve-dictionary-encoding``
     - bool
     - false
     - Preserve dictionary encoding for Nimble string column reads. Configure as ``nimble.preserve-dictionary-encoding``; do not prepend ``hive.``. Session: ``nimble_preserve_dictionary_encoding``.
   * - ``writer.max-target-file-size``
     - capacity
     - 0B
     - Maximum target file size for Nimble writers. When a file exceeds this size during writing, the writer
       closes the current file and starts writing to a new file. Accepts human-readable values like
       "1GB". Zero means no limit (default). File rotation is not supported for bucketed tables or
       sorted writes. Session: ``nimble_writer_max_target_file_size``.

``Amazon S3 Configuration``
^^^^^^^^^^^^^^^^^^^^^^^^^^^
The S3 configuration keys below use the ``s3.`` prefix and are shared by all
connectors that read from or write to S3, such as Hive, Iceberg, and Paimon.
The legacy ``hive.s3.`` prefix is still accepted as a deprecated fallback; a
key set with the ``s3.`` prefix takes precedence over the same key set with the
``hive.s3.`` prefix. New configurations should use the ``s3.`` prefix.

.. list-table::
   :widths: 30 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - ``s3.use-instance-credentials``
     - bool
     - false
     - Use the EC2 metadata service to retrieve API credentials. This works with IAM roles in EC2.
   * - ``s3.aws-access-key``
     - string
     -
     - Default AWS access key to use.
   * - ``s3.aws-secret-key``
     - string
     -
     - Default AWS secret key to use.
   * - ``s3.endpoint``
     - string
     -
     - The S3 storage endpoint server. This can be used to connect to an S3-compatible storage system instead of AWS.
   * - ``s3.endpoint.region``
     - string
     - us-east-1
     - The S3 storage endpoint server region. Default is set by the AWS SDK. If not configured, region will be attempted
       to be parsed from the ``s3.endpoint`` value.
   * - ``s3.path-style-access``
     - bool
     - false
     - Use path-style access for all requests to the S3-compatible storage. This is for S3-compatible storage that
       doesn't support virtual-hosted-style access.
   * - ``s3.ssl.enabled``
     - bool
     - true
     - Use HTTPS to communicate with the S3 API.
   * - ``s3.log-level``
     - string
     - FATAL
     - **Allowed values:** "OFF", "FATAL", "ERROR", "WARN", "INFO", "DEBUG", "TRACE".
       Granularity of logging generated by the AWS C++ SDK library.
   * - ``s3.log-location``
     - string
     - ""
     - Specifies the path where the log files are created. Generated log files start with "aws_sdk\_" and use the default AWS S3 logger. Example: setting "/tmp" results in files "/tmp/aws_sdk_*".
   * - ``s3.payload-signing-policy``
     - string
     - Never
     - **Allowed values:** "Always", "RequestDependent", "Never".
       When set to "Always", the payload checksum is included in the signature calculation.
       When set to "RequestDependent", the payload checksum is included based on the value returned by "AmazonWebServiceRequest::SignBody()".
   * - ``s3.iam-role``
     - string
     -
     - IAM role to assume.
   * - ``s3.iam-role-session-name``
     - string
     - velox-session
     - Session name associated with the IAM role.
   * - ``s3.use-proxy-from-env``
     - bool
     - false
     - Utilize the configuration of the environment variables http_proxy, https_proxy, and no_proxy for use with the S3 API.
   * - ``s3.use-fips``
     - bool
     -
     - Use AWS FIPS endpoints. When unset, the ``AWS_USE_FIPS_ENDPOINT`` environment variable decides. Cannot be combined
       with ``s3.endpoint``. See `FIPS Endpoints`_.
   * - ``s3.connect-timeout``
     - string
     -
     - Socket connect timeout.
   * - ``s3.socket-timeout``
     - string
     -
     - Socket read timeout.
   * - ``s3.max-connections``
     - integer
     -
     - Maximum concurrent TCP connections for a single http client.
   * - ``s3.max-attempts``
     - integer
     -
     - Maximum attempts for connections to a single http client, work together with retry-mode. By default, it's 3 for standard/adaptive mode
       and 10 for legacy mode.
   * - ``s3.retry-mode``
     - string
     -
     - **Allowed values:** "standard", "adaptive", "legacy". By default it's empty, S3 client will be created with RetryStrategy.
       Legacy mode only enables throttled retry for transient errors.
       Standard mode is built on top of legacy mode and has throttled retry enabled for throttling errors apart from transient errors.
       Adaptive retry mode dynamically limits the rate of AWS requests to maximize success rate.
   * - ``s3.aws-credentials-provider``
     - string
     -
     - A custom credential provider, if specified, will be used to create the client in favor of other authentication mechanisms.
       The provider must be registered using "registerAWSCredentialsProvider" before it can be used.
   * - ``s3.aws-imds-enabled``
     - bool
     - true
     - AWS Instance Metadata Service (IMDS) is an AWS EC2 instance component used by applications to securely access metadata.
       We must disable it on other instances to avoid high first-time read latency from S3 compatible object storages.
   * - ``s3.min-part-size``
     - string
     - 10MB
     - Minimum multi-part upload part size. The smallest allowed value is 5MB. The largest allowed value is 5GB.
       If a file is less than this size, the file is sent as a single put request.
       Otherwise, the file is split into multiple equal sized chunks of this part size excluding the last chunk.
       The `AWS specification <https://docs.aws.amazon.com/AmazonS3/latest/userguide/qfacts.html> `_ limits the part size between 5MB and 5GB.
       Some S3 backend providers enforce these limits strictly.

Bucket Level Configuration
""""""""""""""""""""""""""
All ``s3.*`` config except ``s3.log-level`` can be set on a per-bucket basis.
The bucket-specific option is set by replacing the ``s3.`` prefix on a config
with ``s3.bucket.BUCKETNAME.``, where BUCKETNAME is the name of the bucket. For
example, the endpoint for a bucket named "velox" can be specified by the config
``s3.bucket.velox.endpoint``. When connecting to a bucket, all options
explicitly set will override the base ``s3.`` values. The deprecated
``hive.s3.`` prefix follows the same rules (for example
``hive.s3.bucket.velox.endpoint``).
These semantics are similar to the `Apache Hadoop-Aws module <https://hadoop.apache.org/docs/current/hadoop-aws/tools/hadoop-aws/index.html>`_.

FIPS Endpoints
""""""""""""""
``s3.use-fips`` sets ``useFIPS`` on the AWS SDK client, which then resolves the
AWS FIPS endpoint for the region. It also applies to the STS calls of
``s3.iam-role``. When unset, the environment variable ``AWS_USE_FIPS_ENDPOINT``
decides. The AWS SDK rejects FIPS combined with ``s3.endpoint``, so requests
fail with "A custom endpoint cannot be combined with FIPS". Set
``s3.use-fips=false`` for buckets with a custom endpoint, including an explicit
AWS FIPS endpoint. Web identity credentials also need ``AWS_ENDPOINT_URL_STS``
set to the STS FIPS host name, such as ``sts-fips.us-east-1.amazonaws.com``.
The CRT uses the value as the host, so a URL with a scheme fails to resolve.

``Google Cloud Storage Configuration``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. list-table::
   :widths: 30 10 10 60
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - gcs.endpoint
     - string
     -
     - The GCS storage URI.
   * - gcs.json-key-file-path
     - string
     -
     - The GCS service account configuration JSON key file.
   * - gcs.max-retry-count
     - integer
     -
     - The GCS maximum retry counter of transient errors.
   * - gcs.max-retry-time
     - string
     -
     - The GCS maximum time allowed to retry transient errors.
   * - gcs.auth.access-token-provider
     - string
     -
     - A custom OAuth credential provider, if specified, will be used to create the client in favor of other
       authentication mechanisms.
       The provider must be registered using "registerGcsOAuthCredentialsProvider" before it can be used.

``Azure Blob Storage Configuration``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. list-table::
   :widths: 30 10 10 60
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - fs.azure.account.auth.type.<storage-account>.dfs.core.windows.net
     - string
     -
     - Specifies the authentication mechanism to use for Azure storage accounts.
       **Allowed values:** "SharedKey", "OAuth", "SAS".
       "SharedKey": Uses the storage account name and key for authentication.
       "OAuth": Utilizes OAuth tokens for secure authentication.
       "SAS": Employs Shared Access Signatures for granular access control.
       To create Azure clients with the configured authentication type, the caller must
       register the corresponding Azure client provider from the configuration by calling
       `registerAzureClientProvider`.
   * - fs.azure.account.key.<storage-account>.dfs.core.windows.net
     - string
     -
     - The credentials to access the specific Azure Blob Storage account, replace <storage-account> with the name of your Azure Storage account.
       This property aligns with how Spark configures Azure account key credentials for accessing Azure storage, by setting this property multiple
       times with different storage account names, you can access multiple Azure storage accounts.
   * - fs.azure.sas.fixed.token.<storage-account>.dfs.core.windows.net
     - string
     -
     - Specifies a fixed SAS (Shared Access Signature) token for accessing Azure storage.
       This token provides scoped and time-limited access to specific resources.
       Use this property when a pre-generated SAS token is used for authentication.
   * - fs.azure.account.oauth2.client.id.<storage-account>.dfs.core.windows.net
     - string
     -
     - Specifies the client ID of the Azure AD application used for OAuth 2.0 authentication.
       This client ID is required when using OAuth as the authentication type.
   * - fs.azure.account.oauth2.client.secret.<storage-account>.dfs.core.windows.net
     - string
     -
     - Specifies the client secret of the Azure AD application used for OAuth 2.0 authentication.
       This secret is required in conjunction with the client ID to authenticate the application.
   * - fs.azure.account.oauth2.client.endpoint.<storage-account>.dfs.core.windows.net
     - string
     -
     - Specifies the OAuth 2.0 token endpoint URL for the Azure AD application.
       This endpoint is used to acquire access tokens for authenticating with Azure storage.
       The URL follows the format: `https://login.microsoftonline.com/<tenant-id>/oauth2/token`.
   * - fs.azure.sas.token.renew.period.for.streams
     - string
     - 120
     - Specifies the period in seconds to re-use SAS tokens until the expiry is within this number of seconds.
       This configuration is used together with `registerSasTokenProvider` for dynamic SAS token renewal.
       When a SAS token is close to expiry, it will be renewed by getting a new token from the provider.

Presto-specific Configuration
-----------------------------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - presto.array_agg.ignore_nulls
     - bool
     - false
     - If true, ``array_agg`` function ignores null inputs.

Spark-specific Configuration
----------------------------
.. list-table::
   :widths: 20 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - spark.ansi_enabled
     - bool
     - false
     - If true, Spark function's behavior is ANSI-compliant, e.g. throws runtime exception instead
       of returning null on invalid inputs. It affects only functions explicitly marked as "ANSI compliant".
       Note: This feature is still under development to achieve full ANSI compliance. Users can
       refer to the Spark function documentation to verify the current support status of a specific
       function.
   * - spark.bloom_filter.expected_num_items
     - integer
     - 1000000
     - The default number of expected items for the bloom filter in :spark:func:`bloom_filter_agg` function.
   * - spark.bloom_filter.max_num_items
     - integer
     - 4000000
     - The maximum number of items for the bloom filter in :spark:func:`bloom_filter_agg` function.
   * - spark.bloom_filter.num_bits
     - integer
     - 8388608
     - The default number of bits to use for the bloom filter in :spark:func:`bloom_filter_agg` function.
   * - spark.bloom_filter.max_num_bits
     - integer
     - 67108864
     - The maximum number of bits to use for the bloom filter in :spark:func:`bloom_filter_agg` function.
   * - spark.partition_id
     - integer
     -
     - The current task's Spark partition ID. It's set by the query engine (Spark) prior to task execution.
   * - spark.legacy_coding_error_action
     - bool
     - false
     - If true, the Spark ``encode`` function replaces unmappable characters instead of reporting an error.
       Corresponds to Spark 4.0's ``spark.sql.legacy.codingErrorAction``.
       Set to true to match Spark 3.x's replacement behavior for the supported charsets.
       This setting does not enable additional JDK charset names or aliases.
   * - spark.legacy_java_charsets
     - bool
     - false
     - If true, the Spark :spark:func:`encode` function accepts JDK 17-verified aliases for its standard charsets and its documented single-byte charset subset.
       Corresponds to Spark's ``spark.sql.legacy.javaCharsets`` setting.
       Spark accepts any JDK charset with that setting enabled; Velox raises an error for names outside its documented subset.
       Dotless i (U+0131) and long s (U+017F) variants are rejected even where JDK 17 accepts them.
   * - spark.legacy_date_formatter
     - bool
     - false
     - If true, `Simple Date Format <https://docs.oracle.com/javase/8/docs/api/java/text/SimpleDateFormat.html>`_ is used for time formatting and parsing. Joda date formatter is used by default.
       Joda date formatter performs strict checking of its input and uses different pattern string.
       For example, the 2015-07-22 10:00:00 timestamp cannot be parsed if pattern is yyyy-MM-dd because the parser does not consume whole input.
       Another example is that the 'W' pattern, which means week in month, is not supported. For more differences, see :issue:`10354`.
   * - spark.legacy_statistical_aggregate
     - bool
     - false
     - If true, Spark statistical aggregation functions including skewness, kurtosis, stddev, stddev_samp, variance,
       var_samp, covar_samp and corr will return NaN instead of NULL when dividing by zero during expression evaluation.
   * - spark.json_ignore_null_fields
     - bool
     - true
     - If true, ignore null fields when generating JSON string. If false, null fields are included with a null value.
   * - spark.collect_list.ignore_nulls
     - bool
     - true
     - If true, Spark ``collect_list`` aggregate function ignores nulls in the input.
   * - spark.decimal_to_float_high_precision_cast_enabled
     - bool
     - false
     - If true, casts from ``DECIMAL`` to ``REAL``/``DOUBLE`` use a high-precision conversion
       (via an intermediate string) for values that cannot be represented exactly by floating
       point arithmetic, aligning the result with Spark. Disabled by default due to the
       significant performance regression; users sensitive to precision loss can enable it.

Tracing
--------
.. list-table::
   :widths: 30 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - query_trace_enabled
     - bool
     - false
     - If true, enable query tracing.
   * - query_trace_dir
     - string
     -
     - The root directory to store the tracing data and metadata for a query.
   * - query_trace_node_id
     - string
     -
     - The plan node id whose input data will be trace. If it is empty, then we only trace the
       query metadata which includes the query plan and configs etc.
   * - query_trace_task_reg_exp
     - string
     -
     - The regexp of traced task id. We only enable trace on a task if its id matches.
   * - query_trace_max_bytes
     - integer
     - 0
     - The max trace bytes limit. Tracing is disabled if zero.
   * - query_trace_dry_run
     - boolean
     - false
     - If true, we only collect the input trace for a given operator but without the actual
       execution. This is used for crash debugging.

Cudf-specific Configuration (Experimental)
------------------------------------------
These configurations are available when `compiled with cuDF <https://github.com/facebookincubator/velox/blob/main/velox/experimental/cudf/README.md#getting-started-with-velox-cudf>`_.
Note: These configurations are experimental and subject to change.

.. list-table::
   :widths: 30 10 10 70
   :header-rows: 1

   * - Property Name
     - Type
     - Default Value
     - Description
   * - cudf.enabled
     - bool
     - true
     - If true, enable cuDF. By default, it is enabled if compiled with cuDF.
       A query may override it, and then has to set it in two places:

       * the query config, which the cuDF driver adapter reads, and
       * the connector session properties of each catalog the query reads,
         which is where the cuDF connectors read it. A catalog without an
         entry falls back to this process-wide value. This copy is needed
         only until connectors can read the query config; a catalog without
         an entry will then follow the query.

       If the two resolve to different values for a catalog:

       * Query config false, catalog true: the query fails with a user error
         naming the catalog, since the cuDF connectors would hand GPU vectors
         to CPU operators. A scan the connector reads on the CPU anyway, for
         an unsupported type or filter, still runs.
       * Query config true, catalog false: the query runs on the GPU but reads
         that catalog's tables on the CPU.
   * - cudf.memory_resource
     - string
     - async
     - The memory resource to use for cuDF. Possible values are (cuda, pool, async, arena, managed, managed_pool, prefetch_managed, prefetch_managed_pool).
       The prefetch options enable automatic prefetching for better GPU memory performance: prefetch_managed uses CUDA unified memory with prefetching,
       prefetch_managed_pool uses a pooled version of CUDA unified memory with prefetching.
   * - cudf.memory_percent
     - integer
     - 50
     - The initial percent of GPU memory to allocate for pool or arena memory resources.
   * - cudf.function_name_prefix
     - string
     - ""
     - The prefix to use for the function names in cuDF.
   * - cudf.ast_expression_enabled
     - bool
     - true
     - If true, enable using cuDF AST-based expression evaluation when supported.
   * - cudf.ast_expression_priority
     - integer
     - 100
     - Priority of cuDF AST expressions. Higher value wins when multiple cuDF execution options are available for the same Velox expression. Standalone cuDF functions have priority 50. If enabled, with a default priority of 100, AST will be chosen as replacement for cudf execution.
   * - cudf.allow_cpu_fallback
     - bool
     - true
     - If true, allow falling back to Velox CPU execution when an operation is not supported in cuDF execution. If false, an error will be thrown if an operation is not supported in cuDF execution.
       Applies only while cuDF is enabled: a query with ``cudf.enabled`` set to false runs on the CPU whatever this value is.
   * - cudf.debug_enabled
     - bool
     - false
     - If true, enable debug printing.
   * - cudf.log_fallback
     - bool
     - true
     - If true, log a reason for falling back to Velox CPU execution, when an operation is not supported in cuDF execution.
   * - cudf.function_engine
     - string
     - presto
     - Register the function for a specific engine. The optional values are presto or spark.
   * - cudf.timestamp_unit
     - string
     - us
     - Process-wide cuDF TIMESTAMP unit used by every cuDF TIMESTAMP producer (Parquet data reads, Iceberg equality-delete keys, Hive partition and Iceberg injected constants, Velox-to-cuDF conversion, literal scalars, and GPU function and aggregate outputs). Valid values are ``"s"`` (seconds), ``"ms"`` (milliseconds), ``"us"`` (microseconds, default), and ``"ns"`` (nanoseconds).

       GPU scans apply the CPU reader precision configured by ``reader.timestamp-unit`` / session ``reader.timestamp_unit`` (default milliseconds) to physical file columns while storing values in ``cudf.timestamp_unit``; partition and Iceberg injected constants are not floored.

       Statically detectable sources of unrepresentable TIMESTAMP values (reader precision finer than ``cudf.timestamp_unit``, unrepresentable constants or Values nodes, sub-microsecond range filter bounds other than strict ``>``/``<`` on microsecond-aligned bounds when not ``"ns"``, or Arrow stream TIMESTAMP sources) fall back to CPU execution at plan time when ``cudf.allow_cpu_fallback`` is true and fail otherwise. Value-dependent unrepresentable inputs that reach GPU conversion or scalar creation at runtime fail with a user error naming ``cudf.timestamp_unit`` instead of silently flooring or wrapping.

       TIMESTAMP range filters pushed into a Parquet scan compare values at each column's file unit when the file has no INT96 columns. If a file has any INT96 column, read or not, libcudf decodes and compares all timestamp columns in that file at microseconds and drops sub-microsecond digits unless ``cudf.timestamp_unit`` is ``"ns"``.

       As an interim guard until libcudf reports Parquet timestamp upscale overflow, a GPU Parquet data scan fails with a user error (no CPU fallback) when an INT64 TIMESTAMP column would be scaled up to a finer ``cudf.timestamp_unit`` and a read row group's footer min/max statistics fall outside the unit's range; known gaps of this interim check are INT96 columns, column chunks without min/max statistics, and Iceberg equality-delete files.

Cudf Hive Connector Configuration (Experimental)
------------------------------------------------
These configurations apply to the cuDF Hive connector (Parquet reader/writer via cuDF).
Connector config is initialized on velox runtime startup and is shared among queries as the default config.
Each query can override the config by setting the corresponding session property.
Reader options map to `libcudf parquet_reader_options <https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1parquet__reader__options>`_ (used with the chunked reader when applicable).

.. list-table::
   :widths: 20 20 10 10 70
   :header-rows: 1

   * - Configuration Property Name
     - Session Property Name
     - Type
     - Default Value
     - Description
   * - cudf.enabled (see Cudf-specific Configuration)
     - cudf.enabled
     - bool
     - the process-wide cudf.enabled
     - Whether the cuDF connectors read this catalog on the GPU. A query that overrides ``cudf.enabled`` has to set this session property to the same value as its query config; see ``cudf.enabled`` above.
   * - cudf.hive.use-buffered-input
     - cudf.hive.use_buffered_input
     - bool
     - true
     - Whether to use BufferedInput for CudfHiveDataSource (can use AsyncDataCache when HiveConfig file handle cache is enabled).
   * - cudf.hive.preload-column-chunks
     - cudf.hive.preload_column_chunks
     - bool
     - false
     - Whether background split preparation starts fetching the first column-chunk pass. Active splits always start fetching when activated. Enabling this can overlap I/O with the previous split, but retains one pass of device buffers per preloaded split.
   * - cudf.hive.serialize-io-requests
     - cudf.hive.serialize_io_requests
     - bool
     - false
     - Whether to serialize I/O submission batches to prevent requests from concurrent splits from interleaving.
   * - parquet.reader.use-pandas-metadata
     - parquet.reader.use_pandas_metadata
     - bool
     - true
     - Enable or disable use of pandas metadata while reading. Maps to ``enable_use_pandas_metadata`` in `libcudf parquet_reader_options <https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1parquet__reader__options>`_.
   * - parquet.reader.use-arrow-schema
     - parquet.reader.use_arrow_schema
     - bool
     - true
     - Enable or disable use of Arrow schema while reading. Maps to ``enable_use_arrow_schema`` in `libcudf parquet_reader_options <https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1parquet__reader__options>`_.
   * - parquet.reader.allow-mismatched-parquet-schemas
     - parquet.reader.allow_mismatched_parquet_schemas
     - bool
     - false
     - Enable or disable reading matching projected and filter columns from mismatched Parquet sources. Maps to ``enable_allow_mismatched_pq_schemas`` in `libcudf parquet_reader_options <https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1parquet__reader__options>`_.
   * - parquet.reader.chunk-read-limit
     - parquet.reader.chunk_read_limit
     - integer
     - 0
     - Limit on total number of bytes to be returned per read (per table chunk); 0 means no limit. Maps to ``chunk_read_limit`` in ``setup_chunking_for_all_columns`` of `libcudf hybrid_scan_multifile <https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1parquet_1_1experimental_1_1hybrid__scan__multifile>`_.
   * - parquet.reader.pass-read-limit
     - parquet.reader.pass_read_limit
     - integer
     - 0
     - Limit on the amount of memory (bytes) used for reading and decompressing data; 0 means no limit. This is a hint, not an absolute limit—if a single row group cannot fit within the limit, it will still be loaded. When ``cudf.hive.preload-column-chunks`` is enabled, the first column chunk pass is fetched for up to ``max_split_preload_per_driver`` additional splits per driver. Budget this limit against the number of passes held at once rather than against a single pass. Maps to ``pass_read_limit`` in ``construct_row_group_passes`` and ``setup_chunking_for_all_columns`` of `libcudf hybrid_scan_multifile <https://docs.rapids.ai/api/libcudf/stable/classcudf_1_1io_1_1parquet_1_1experimental_1_1hybrid__scan__multifile>`_.
   * - parquet.reader.convert-strings-to-categories
     - parquet.reader.convert_strings_to_categories
     - bool
     - false
     - Whether to store string data as categorical type.
   * - parquet.writer.write-timestamps-as-utc
     - parquet.writer.write_timestamps_as_utc
     - bool
     - true
     - Whether to write timestamps as UTC.
   * - sort-writer_finish_time_slice_limit_ms
     - sort_writer_finish_time_slice_limit_ms
     - integer
     - 5000
     - Sort writer exits finish() after this many milliseconds even if work is not complete; 0 means no time limit.
   * - parquet.writer.write-arrow-schema
     - parquet.writer.write_arrow_schema
     - bool
     - false
     - Whether to write ARROW schema.
   * - parquet.writer.write-v2-page-headers
     - parquet.writer.write_v2_page_headers
     - bool
     - false
     - Whether to write V2 page headers.
