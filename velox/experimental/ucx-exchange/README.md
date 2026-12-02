# UCX Exchange

The UCX Exchange is a replacement for the inter-worker velox exchange that happens between tasks ending in a partitioned output operator and tasks having an exchange operator as source node. In Velox, this exchange is partially implemented; both the exchange server and the actual exchange source object implementations are outside the scope of Velox.

The velox UCX exchange implements all the necessary components to efficiently transfer cudf-vectors between tasks. At the core is a UCXX based transfer that directly copies the raw vector data from GPU memory to GPU memory.

## Prerequisites

The UCX exchange needs a system UCX built with CUDA support. On CentOS, `VELOX_ENABLE_CUDF=ON scripts/setup-centos-adapters.sh` installs UCX after CUDA, together with the other adapter dependencies. To install only CUDA and UCX, run `scripts/setup-centos-adapters.sh install_cuda install_ucx`.

## CMake Configuration

When building for the first time, this error occurs:

```
CMake Error at _build/release/_deps/geos-src/CMakeLists.txt:396 (add_custom_target):
  add_custom_target cannot create target "uninstall" because another target
  with the same name already exists.  The existing target is a custom target
  created in source directory
  "/gpfs/zc2/u/dnb/rapidsai-velox/_build/release/_deps/zstd-src/build/cmake/lib".
  See documentation for policy CMP0002 for more details.
```

Edit the file _build/release/_deps/geos-src/CMakeLists.txt, line 396 and change the target name from `uninstall` to `uninstall_geos`.

```
CUDA_ARCHITECTURES="80" EXTRA_CMAKE_FLAGS="-DVELOX_ENABLE_ARROW=ON -DVELOX_ENABLE_PARQUET=ON -DVELOX_ENABLE_BENCHMARKS=OFF -DVELOX_ENABLE_BENCHMARKS_BASIC=OFF" make cudf
```

In order to build the UCX exchange tests, add `-DVELOX_BUILD_TESTING=ON` to EXTRA_CMAKE_FLAGS above. To build only the exchange and exchange tests, run:
`cmake --build _build/release -j --target=ucx_exchange_test`.

Then for example to run tests:
`_build/release/velox/experimental/ucx-exchange/tests/ucx_exchange_test`


To build the UCXX tests:

```
cmake --build _build/release -j --target=exchange_client_tst
cmake --build _build/release -j --target=exchange_srv_tst

_build/release/velox/experimental/ucx-exchange/tests/exchange_srv_tst -logtostdout -v=3 -port <PORT>
_build/release/velox/experimental/ucx-exchange/tests/exchange_client_tst -logtostdout -v=3 -port <PORT>
```


```
To build the velox test:

cmake --build _build/release -j --target=1brc_server
cmake --build _build/release -j --target=1brc_client



CUDA_VISIBLE_DEVICES=4  UCX_TLS=^ib _build/release/velox/experimental/ucx-exchange/tests/1brc_server -inputfile /gpfs/zc2/zoltan/1brc/measurements.parquet  -logtostdout -v=3 -velox_cudf_enabled=true -velox_cudf_table_scan=true -velox_cudf_debug=true  -velox_cudf_memory_resource=pool -port <PORT> -cuda_device=0 cudfChunkSizeGB=1

CUDA_VISIBLE_DEVICES=5 UCX_LOG_LEVEL=error UCX_TCP_KEEPINTVL=1ms UCX_KEEPALIVE_INTERVAL=1ms  UCX_TLS=^ib _build/release/velox/experimental/ucx-exchange/tests/1brc_client -logtostdout -v=3 -velox_cudf_enabled=true -velox_cudf_table_scan=true -velox_cudf_debug=true  -velox_cudf_memory_resource=pool -port <PORT> -cuda_device=0

```

There's a common target called `exchange_tests` that builds all of the above:
```
cmake --build _build/release -j --target=exchange_tests
```

## Protocol version

The workers of a UCX exchange speak a versioned wire protocol. The handshake that a consumer sends carries the version, and the producer's response carries it back. `kProtocolVersion` in `UcxExchangeProtocol.h` is 1. Code before protocol version 1 sent no version and counts as version 0.

All workers of a cluster must run the same version. Peers of different versions do not exchange data and do not try to understand each other. During a rolling upgrade, every query that spans two versions fails gracefully, until all workers run the same one.

A mismatch fails the query with one of these errors:

- The consumer reports `UCX exchange peers must run the same protocol version: this worker runs <version>, producer worker <host>:<port> runs <version>`.
- The producer logs `UCX exchange peers must run the same protocol version: this worker runs <version>, consumer worker <ip> runs <version>`. With a consumer of another version from 1 on, it reads only the version and the channel ID at the start of the handshake, so it cannot name the task and leaves it running; the consumer's error fails the query. With a version 0 consumer, whose handshake it can read, it also fails its task with the error, if the task has initialized its output.

A version 0 peer knows no versions, so it cannot report a mismatch. Version 1 sends its handshake under a new active-message ID, which a version 0 worker does not know. With a version 0 producer and a version 1 consumer, the producer's worker drops the handshake and never answers. The consumer fails its query after `cudf.exchange_handshake_timeout_ms` (30 seconds by default) with `No handshake response from producer within <N> ms, host <host>:<port>, task <task>/<destination>: the producer may be unreachable, may have dropped the handshake, or may run an older UCX exchange protocol version`. The version 0 producer notices nothing: its task stays running until the coordinator aborts it. With a version 1 producer and a version 0 consumer, the handshake arrives under the old ID, whose handler only rejects: the producer sends its 16-byte response on the tag that version 0 expects. The consumer's 8-byte receive then fails with a message truncation error, which fails its query without the version text. The version 1 producer logs the version text, and fails its task with it only if the task is initialized on that worker.

A handshake of the producer's version whose size does not match that version is malformed, and so is one for a destination above 2147483647, the largest destination a producer has. The producer's worker rejects it at once from its version and channel ID, logs it and leaves the task running, since it cannot name the task reliably. The consumer reports `Producer rejected the handshake as malformed, host <host>:<port>, task <task>/<destination>: this worker sent a handshake of <size> bytes of protocol version <version>`. A handshake too short to hold the version and the channel ID is logged and dropped.

## Closing a channel

A consumer closes a channel early when it needs no more data, as after a `LIMIT`. Its source sends a close message to the producer's worker at once, also during the handshake. The close releases the producer's destination, so that the producer task can finish.

The producer acknowledges the close. Its server lets the sends it already posted complete, since UCX cannot cancel a send. It then sends an end message on the channel's next metadata tag, and closes. A handshake can arrive after the close. The producer's worker then creates a server and sends the handshake response right after. The server sends the end message in its first step.

After the close, the source drains the channel. It receives what the producer sent, in sequence order, and drops it. It drops a chunk's data with a receive of 0 bytes. UCX completes that receive without moving the data, with `UCS_ERR_MESSAGE_TRUNCATED`, and completes the producer's rendezvous send, which frees its GPU buffer. The drain ends when the end message arrives, the endpoint closes, or `cudf.exchange_handshake_timeout_ms` passes from the start of the drain. It also ends when the handshake cannot be sent, the producer rejects the handshake, or a message cannot be received or decoded. The source then cleans up. The consumer does not wait for the drain: its close returns at once.

A source closed before it sent its handshake sends only the close. A source that ended before its close does not drain. With `cudf.intra_node_exchange` on, a channel within one worker sends no end message after a close. Its source drains at most the handshake response: a source closed during the handshake ends its drain once the response says that the channel is within one worker.

## Code Formatting

We use the same code formating as velox.
The pre-commit hook needs to be activate once. Then formatting happens on every commit. These are the steps:

 -   Install the Python pre-commit package locally: pip install pre-commit
 -   Change to the velox directory where the velox repository is checked out, e.g. cd ~/velox
 -   Install the pre-commit hook in that directory: ~/.local/bin/pre-commit install
    Optionally, run the pre-commit hook "offline" to format some files, e.g.: ~/.local/bin/pre-commit run --files ./velox/experimental/ucx-exchange/*

When a file is ready to commit, the pre-commit hook runs and stops the commit whenever it has re-formatted the file, then the file can be re-viewed or directly added again and committed.
