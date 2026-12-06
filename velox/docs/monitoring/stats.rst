=============
Runtime Stats
=============

Runtime stats are used to collect the per-query velox runtime events for
offline query analysis purpose. The collected stats can provide insights into
the operator level query execution internals, such as how much time a query
operator spent in disk spilling. The collected stats are organized in a
free-form key-value for easy extension. The key is the event name and the
value is defined as RuntimeCounter which is used to store and aggregate a
particular event occurrences during the operator execution. RuntimeCounter has
three types: kNone used to record event count, kNanos used to record event time
in nanoseconds and kBytes used to record memory or storage size in bytes. It
records the count of events, and the min/max/sum of the event values. The stats
are stored in OperatorStats structure. The query system can aggregate the
operator level stats collected from each driver by pipeline and task for
analysis.

Memory Arbitration
------------------
These stats are reported by all operators.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - memoryReclaimCount
     -
     - The number of times that the memory arbitration to reclaim memory from
       an spillable operator.
       This stats only applies for spillable operators.
   * - memoryReclaimWallNanos
     - nanos
     - The memory reclaim execution time of an operator during the memory
       arbitration. It collects time spent on disk spilling or file write.
       This stats only applies for spillable operators.
   * - reclaimedMemoryBytes
     - bytes
     - The reclaimed memory bytes of an operator during the memory arbitration.
       This stats only applies for spillable operators.
   * - globalArbitrationCount
     -
     - The number of times a request for more memory hit the arbitrator's
       capacity limit and initiated a global arbitration attempt where
       memory is reclaimed from viable candidates chosen among all running
       queries based on a criterion.
   * - localArbitrationCount
     -
     - The number of times a request for more memory hit the query memory
       limit and initiated a local arbitration attempt where memory is
       reclaimed from the requestor itself.
   * - localArbitrationQueueWallNanos
     -
     - The time of an operator waiting in local arbitration queue.
   * - localArbitrationLockWaitWallNanos
     -
     - The time of an operator waiting to acquire the local arbitration lock.
   * - globalArbitrationLockWaitWallNanos
     -
     - The time of an operator waiting to acquire the global arbitration lock.

HashBuild, HashAggregation
--------------------------
These stats are reported only by HashBuild and HashAggregation operators.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - hashtable.capacity
     -
     - Number of slots across all buckets in the hash table.
   * - hashtable.numRehashes
     -
     - Number of rehash() calls.
   * - hashtable.numDistinct
     -
     - Number of distinct keys in the hash table.
   * - hashtable.numTombstones
     -
     - Number of tombstone slots in the hash table.
   * - hashtable.buildWallNanos
     - nanos
     - Time spent on building the hash table from rows collected by all the
       hash build operators. This stat is only reported by the HashBuild operator.

TableScan
---------
These stats are reported only by TableScan operator

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - numRunningScanThreads
     -
     - The number of running table scan drivers.
   * - fileFormat.<format>
     -
     - The number of splits read for each file format (e.g. fileFormat.dwrf,
       fileFormat.parquet, fileFormat.nimble). Reported per format encountered
       during the query.
   * - icebergDeletedRows
     -
     - The number of rows by Iceberg position deletes,
       deletion vectors, or equality deletes. Overlapping deletes count each row
       once. Rows skipped before delete evaluation, including equality-delete
       rows rejected by pushed-down filters, are not counted. On GPU, all
       deletes count only rows surviving filters pushed into the data-file
       reader.

TableWriter
-----------
These stats are reported only by TableWriter operator

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - earlyFlushedRawBytes
     - bytes
     - Number of bytes pre-maturely flushed from file writers because of memory reclaiming.
   * - rebalanceTriggers
     -
     - The number of times that we triggers the rebalance of table partitions
       for a non-bucketed partition table.
   * - scaledPartitions
     -
     - The number of times that we scale a partition processing for a
       non-bucketed partition table.
   * - scaledWriters
     -
     - The number of times that we scale writers for a non-partitioned table.
   * - runningWallNanos
     - nanos
     - The running wall time of a writer operator since its creation.
   * - numWrittenFiles
     -
     - TThe number of files written by a writer operator
   * - writeIOWallNanos
     - nanos
     - The file write IO walltime.
   * - writeRecodeWallNanos
     - nanos
     - The walltime spend on file write data recoding.
   * - writeCompressionWallNanos
     - nanos
     - The walltime spent on file write data compression.
   * - sortWriterDedupedRows
     -
     - The number of duplicate rows dropped by the sort writer. Reported only
       when the session property ``sort_writer_num_unique_key_columns`` is
       above zero.
   * - sortWriterDedupeNanos
     - nanos
     - The walltime spent by the sort writer on dropping duplicate rows.
       Reported only when ``sort_writer_num_unique_key_columns`` is above zero.

Nimble Writer
~~~~~~~~~~~~~
These stats are reported by TableWriter when writing Nimble files. Encoding
CPU time is summed across encoding worker threads and can exceed the
corresponding wall time when parallel encoding is enabled.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - nimble.writtenBytes
     - bytes
     - Total number of bytes written to the Nimble file.
   * - nimble.inputBytes
     - bytes
     - Uncompressed size of the input written to the Nimble file.
   * - nimble.writeCpuNanos
     - nanos
     - CPU time spent writing encoded stripes through the tablet writer.
   * - nimble.writeWallNanos
     - nanos
     - Wall time spent writing encoded stripes through the tablet writer.
   * - nimble.ingestionCpuNanos
     - nanos
     - CPU time spent ingesting input vectors into field-writer buffers.
   * - nimble.ingestionWallNanos
     - nanos
     - Wall time spent ingesting input vectors into field-writer buffers.
   * - nimble.encodingCpuNanos
     - nanos
     - CPU time spent encoding and compressing streams, summed across all
       encoding worker threads.
   * - nimble.encodingWallNanos
     - nanos
     - Wall time spent encoding and compressing streams.
   * - nimble.encodingSelectionCpuNanos
     - nanos
     - CPU time spent selecting encodings. This is a subset of
       ``nimble.encodingCpuNanos``.
   * - nimble.rowsPerStripe
     -
     - Distribution of row counts per stripe. The metric count is the number
       of stripes written.
   * - nimble.chunkSizeBytes
     - bytes
     - Distribution of encoded chunk sizes.
   * - nimble.duplicateStreamCount
     -
     - Number of streams deduplicated by the tablet writer.
   * - nimble.duplicateStreamBytes
     - bytes
     - Number of encoded bytes deduplicated by the tablet writer.

LookupIndexJoin
---------------
These stats are reported only by IndexLookupJoin operator

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - connectorIndexReadCpuNanos
     - nanos
     - CPU time spent reading index data from the index reader (e.g. stripe I/O, decoding).
   * - connectorIndexReadWallNanos
     - nanos
     - Wall time spent reading index data from the index reader (e.g. stripe I/O, decoding).
   * - connectorIndexSetupCpuNanos
     - nanos
     - CPU time spent initializing the index lookup (startLookup).
   * - connectorIndexSetupWallNanos
     - nanos
     - Wall time spent initializing the index lookup (startLookup).
   * - connectorlookupWallNanos
     - nanos
     - End-to-end wall time for the index connector lookup (sum of setup, read, output, and filter).
   * - connectorlookupWaitWallNanos
     - nanos
     - The walltime in nanoseconds that the index connector wait for the lookup from
       remote storage.
   * - connectorPostFilterCpuNanos
     - nanos
     - CPU time spent evaluating the remaining filter on index lookup results.
   * - connectorPostFilterWallNanos
     - nanos
     - Wall time spent evaluating the remaining filter on index lookup results.
   * - connectorResultPrepareCpuNanos
     - nanos
     - CPU time spent projecting output columns from index reader results.
   * - clientlookupWaitWallNanos
     - nanos
     - The walltime in nanoseconds that the storage client wait for the lookup from remote storage.
   * - clientNumStorageRequests
     - nanos
     - The number of split requests sent to remote storage for a client lookup request.
   * - clientRequestProcessCpuNanos
     - nanos
     - The cpu time in nanoseconds that the storage client process request for remote
       storage lookup such as encoding the lookup input data into remotr storage request.
   * - clientResultProcessCpuNanos
     - nanos
     - The cpu time in nanoseconds that the storage client process response from remote
       storage lookup such as decoding the response data into velox vectors.
   * - clientLookupResultRawSize
     - bytes
     - The byte size of the raw result received from the remote storage lookup.
   * - clientLookupResultSize
     - bytes
     - The byte size of the result data in velox vectors that are decoded from the raw data
       received from the remote storage lookup.
   * - clientNumLazyDecodedResultBatches
     -
     - The number of lazy decoded result batches returned from the storage client.
   * - numIndexSplits
     -
     - The number of index splits provided for index lookup.

Merge
-----
These stats are reported only by Merge operator

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - streamingSourceReadWallNanos
     - nanos
     - The number of a spillable operators that don't support spill because of
       spill limitation. For instance, a window operator do not support spill
       if there is no partitioning.
   * - spilledSourceReadWallNanos
     - nanos
     - The running wall time of the merge operator reading from the spilled source to
       produce the final output. This only applies when spilling is enabled for local
       merge.

PythonCall
----------
These stats are reported only by PythonCall operator.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - pythonNumFunctions
     -
     - The number of distinct Python functions the worker runs. Each driver's worker reports it, so
       the max, not the sum, is the node's count.
   * - pythonUnpickleWallNanos
     - nanos
     - The time the worker took to unpickle the functions and the modules they import.
   * - pythonFunctionWallNanos
     - nanos
     - The time the worker spent in the functions, per batch.
   * - pythonWorkerCpuNanos
     - nanos
     - The CPU time of the worker process, user and system.
   * - pythonWorkerPeakMemoryBytes
     - bytes
     - The peak resident memory of the worker process.

Spilling
--------
These stats are reported by operators that support spilling.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - spillNotSupported
     - nanos
     - The number of a spillable operators that don't support spill because of
       spill limitation. For instance, a window operator do not support spill
       if there is no partitioning.
   * - spillFillWallNanos
     - nanos
     - The time spent on filling rows for spilling.
   * - spillSortWallNanos
     - nanos
     - The time spent on sorting rows for spilling.
   * - spillExtractVectorWallNanos
     - nanos
     - The time spent on extracting Vector from RowContainer for spilling.
   * - spillSerializationWallNanos
     - nanos
     - The time spent on serializing rows for spilling.
   * - spillFlushWallNanos
     - nanos
     - The time spent on copy out serialized rows for disk write. If compression
       is enabled, this includes the compression time.
   * - spillWrites
     -
     - The number of spill writer flushes, equivalent to number of write calls to
       underlying filesystem.
   * - spillWriteWallNanos
     - nanos
     - The time spent on writing spilled rows to disk.
   * - spillRuns
     -
     - The number of times that spilling runs on an operator.
   * - exceededMaxSpillLevel
     -
     - The number of times that an operator exceeds the max spill limit.
   * - spillReadBytes
     - bytes
     - The number of bytes read from spilled files.
   * - spillReads
     -
     - The number of spill reader reads, equivalent to the number of read calls to the underlying filesystem.
   * - spillReadWallNanos
     - nanos
     - The time spent on read data from spilled files.
   * - spillDeserializationWallNanos
     - nanos
     - The time spent on deserializing rows read from spilled files.

Shuffle
--------
These stats are reported by shuffle operators.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - shuffleSerdeKind
     -
     - Indicates the vector serde kind used by an operator for shuffle with 0
       for Presto, 1 for CompactRow, 2 for UnsafeRow. It is reported by Exchange,
       MergeExchange and PartitionedOutput operators for now.
   * - shuffleCompressionKind
     -
     - Indicates the compression kind used by an operator for shuffle. The
       reported value is set to the corresponding CompressionKind enum with 0
       (CompressionKind_NONE) as no compression.

PrefixSort
----------
These stats are reported by prefix sort.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - numPrefixSortKeys
     -
     - The number of columns sorted using prefix sort.

IterativeVectorSerializer
-------------------------
These stats are reported by IterativeVectorSerializer.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - compressionInputBytes
     -
     - The number of bytes before compression.
   * - compressedBytes
     -
     - The number of bytes after compression.
   * - compressionSkippedBytes
     -
     - The number of bytes that skip in-efficient compression.

Connector
---------
These stats are reported only by connector data or index sources.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - ioWaitWallNanos
     - nanos
     - Total time spent by query processing threads waiting for I/O operations
       to complete. This includes waiting for synchronously issued I/O or for
       in-progress read-ahead operations to finish.
   * - storageReadWallNanos
     - nanos
     - Time spent waiting for direct remote storage reads (e.g., S3, HDFS).
       This is a component of ioWaitWallNanos.
   * - ssdCacheReadWallNanos
     - nanos
     - Time spent waiting for SSD cache reads. This is a component of
       ioWaitWallNanos.
   * - cacheWaitWallNanos
     - nanos
     - Time spent waiting for cache entries that are being loaded by another
       thread (EXCLUSIVE state). This is a component of ioWaitWallNanos.
   * - coalescedSsdLoadWallNanos
     - nanos
     - Time spent waiting for coalesced loads from SSD cache. This occurs when
       multiple requests are combined into a single SSD read operation.
       This is a component of ioWaitWallNanos.
   * - coalescedStorageLoadWallNanos
     - nanos
     - Time spent waiting for coalesced loads from remote storage. This occurs
       when multiple requests are combined into a single remote storage read.
       This is a component of ioWaitWallNanos.
   * - totalRemainingFilterWallNanos
     - nanos
     - The total walltime in nanoseconds that the data or index connector do the remaining filtering.
   * - totalRemainingFilterCpuNanos
     - nanos
     - The total CPU time in nanoseconds that the data or index connector do the remaining filtering.
   * - numIndexReaderOutputRows
     -
     - The total number of output rows returned across all next() calls from the
       index reader. This is the final row count after cluster index bounds
       and ScanSpec filter pushdown.
   * - numIndexFilterConversions
     -
     - The number of index columns that were converted from ScanSpec filters to
       index bounds for index-based filtering (e.g., cluster index pruning in
       Nimble). A value greater than zero indicates filters were successfully
       converted to leverage file index structures for row pruning.
   * - numIndexLookupReadSegments
     -
     - The total number of read segments across all stripes during index lookup.
       A read segment is a contiguous row range within a stripe that needs to be
       read. When filters are present, overlapping request ranges are split at
       boundaries to enable per-request output tracking. Without filters,
       overlapping ranges are merged to minimize I/O.
   * - numIndexLookupRequests
     -
     - The number of index lookup requests submitted in startLookup(). Each
       request corresponds to one set of index bounds and may match rows across
       multiple stripes.
   * - numIndexLookupStripes
     -
     - The total number of stripes that need to be read for all index lookup
       requests. Within a single startLookup() call, a stripe shared by
       multiple requests is counted once; across different startLookup() calls,
       the same stripe is counted separately for each call.
   * - numIndexMatchedRows
     -
     - The total number of rows matched by the cluster index across all stripes.
       These are the rows identified as matching the lookup bounds within each
       stripe, before any ScanSpec filter pushdown. Comparing with actual output
       rows shows filter selectivity.
   * - numIndexScannedRows
     -
     - The total number of rows in all loaded stripes during index lookup.
       Measures the full stripe row count regardless of how many rows are
       actually needed. Comparing with numIndexMatchedRows shows cluster index
       selectivity within stripes.
   * - numStripeLoads
     -
     - The number of times a stripe has been loaded during index lookup. This
       metric helps track the I/O efficiency of index-based reads, where lower
       values indicate better stripe reuse across lookups.
   * - numIndexDistinctStripesLoaded
     -
     - The number of distinct stripes loaded across the lifetime of the index
       reader. Comparing with numStripeLoads (which counts every load call)
       reveals redundant loads of the same stripe.
   * - numReusedFlatMapKeyNodes
     -
     - The number of FlatMap key readers that a stripe reused from an earlier
       stripe instead of building new ones (Nimble). The index reader keeps the
       readers of each FlatMap key it read, and rebinds them to the next stripe
       that has the key. Reported only when greater than zero.
   * - indexStripeLoadWallNanos
     - nanos
     - Wall time spent loading stripes (or equivalent format-specific load
       unit) during index lookup, summed across all stripe loads.
   * - indexStripeLoadCpuNanos
     - nanos
     - CPU time spent loading stripes during index lookup. May undercount on
       async/prefetch paths.
   * - indexDataDecodeWallNanos
     - nanos
     - Wall time spent decoding column data from loaded stripes during index
       lookup, summed across all read segments.
   * - indexDataDecodeCpuNanos
     - nanos
     - CPU time spent decoding column data from loaded stripes during index
       lookup. Same prefetch undercounting caveat as indexStripeLoadCpuNanos.

FileBasedDataSource
-------------------
These stats are reported by the file-based connector data source (Hive connector).
Data stream IO stats use the stat names directly (e.g., ``storageReadBytes``).
Metadata IO stats (footer, stripe groups, index) use a ``metadata.`` prefix
(e.g., ``metadata.storageReadBytes``, ``metadata.ramReadBytes``). Reader
format-specific stats are prefixed with the file format name
(e.g., ``dwrf.flattenStringDictionaryValues``). Column statistics are also
reported per column using ``column_<nodeId>`` and the column type. For example,
``parquet.pageLoadTimeNanos`` aggregates all Parquet columns, while
``parquet.column_2.BIGINT.pageLoadTimeNanos`` identifies one column.

.. list-table::
   :widths: 50 25 50
   :header-rows: 1

   * - Stats
     - Unit
     - Description
   * - skippedSplits
     -
     - The number of splits skipped based on file statistics.
   * - processedSplits
     -
     - The number of splits processed.
   * - skippedSplitBytes
     - bytes
     - The total bytes in splits skipped based on file statistics.
   * - skippedStrides
     -
     - The number of strides (row groups) skipped based on statistics.
   * - processedStrides
     -
     - The number of strides (row groups) processed.
   * - footerBufferOverread
     - bytes
     - The number of extra bytes read beyond the footer size due to buffer
       over-reading.
   * - numStripes
     -
     - The number of stripes read from the file.
   * - numPrefetch
     -
     - The number of prefetch operations issued.
   * - prefetchBytes
     - bytes
     - The total bytes prefetched, including min and max per prefetch operation.
   * - totalScanTime
     - nanos
     - The total wall time spent scanning the file.
   * - overreadBytes
     - bytes
     - The total raw bytes over-read during I/O operations.
   * - storageReadBytes
     - bytes
     - The total bytes read from remote storage, including min and max per read
       operation.
   * - numLocalRead
     -
     - The number of reads served from the local SSD cache.
   * - localReadBytes
     - bytes
     - The total bytes read from the local SSD cache, including min and max per
       read operation.
   * - numRamRead
     -
     - The number of reads served from the in-memory (RAM) cache.
   * - ramReadBytes
     - bytes
     - The total bytes read from the in-memory (RAM) cache, including min and
       max per read operation.
   * - readGapBytes
     - bytes
     - The total gap bytes between consecutive read regions before I/O
       coalescing. Measures data locality on disk — smaller gaps indicate
       co-accessed columns are physically adjacent in the file. Includes
       min and max per gap.
   * - parquet.footerEstimatedBytes
     - bytes
     - The estimated memory used by the deserialized Parquet footer when
       footer memory tracking is enabled.
   * - | dwrf.flattenStringDictionaryValues
       | dwrf.column_<nodeId>.<type>.flattenStringDictionaryValues
     -
     - The number of rows returned by the DWRF string dictionary reader that
       were flattened instead of keeping dictionary encoding. Reported across
       all columns and by column.
   * - | parquet.pageLoadTimeNanos
       | parquet.column_<nodeId>.<type>.pageLoadTimeNanos
     - nanos
     - The time spent loading Parquet pages. Reported across all columns and
       by column.
   * - | <format>.decompressCPUTimeNanos
       | <format>.column_<nodeId>.<type>.decompressCPUTimeNanos
     - nanos
     - The CPU time spent decompressing column data. Reported across all
       columns and by column.
   * - | <format>.decodeCPUTimeNanos
       | <format>.column_<nodeId>.<type>.decodeCPUTimeNanos
     - nanos
     - The CPU time spent decoding column data. Reported across all columns,
       and by column.
