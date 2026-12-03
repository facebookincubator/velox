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

#include <cudf/io/datasource.hpp>

#include <memory>
#include <string_view>

namespace facebook::velox {
namespace cache {
class AsyncDataCache;
}
namespace io {
class IoStatistics;
}
class IoStats;
} // namespace facebook::velox

namespace facebook::velox::cudf_velox::connector::hive {

/// Names of the runtime counters that the async data cache wrapper adds to the
/// split's IoStats.
/// Bytes served from async data cache entries that were already filled.
inline constexpr std::string_view kCudfKvikioCacheHitBytes{
    "cudfKvikioCacheHitBytes"};
/// Bytes read through KvikIO to fill new async data cache entries.
inline constexpr std::string_view kCudfKvikioCacheMissBytes{
    "cudfKvikioCacheMissBytes"};
/// Bytes read from the SSD cache to fill new async data cache entries.
inline constexpr std::string_view kCudfKvikioCacheSsdBytes{
    "cudfKvikioCacheSsdBytes"};
/// Bytes read through KvikIO without the async data cache.
inline constexpr std::string_view kCudfKvikioCacheBypassBytes{
    "cudfKvikioCacheBypassBytes"};
/// Number of hits on an entry shorter than the rest of the requested range.
inline constexpr std::string_view kCudfKvikioCacheReusedPrefixes{
    "cudfKvikioCacheReusedPrefixes"};
/// Bytes served by the hits that kCudfKvikioCacheReusedPrefixes counts.
inline constexpr std::string_view kCudfKvikioCacheReusedPrefixBytes{
    "cudfKvikioCacheReusedPrefixBytes"};

/// Returns 'kvikioSource' wrapped so that its reads go through the async data
/// cache, or 'kvikioSource' itself when the async data cache is null or the
/// split is not cacheable. The async data cache is meant mainly for remote
/// files. Local files are supported as well. Presto marks splits cacheable only
/// under soft or hard affinity scheduling (Hive config
/// hive.node-selection-strategy, session property node_selection_strategy).
/// With Presto's default NO_PREFERENCE, the async data cache is therefore never
/// used.
std::unique_ptr<cudf::io::datasource> maybeCacheKvikioDataSource(
    std::unique_ptr<cudf::io::datasource> kvikioSource,
    std::string_view path,
    cache::AsyncDataCache* cache,
    bool cacheable,
    std::shared_ptr<IoStats> ioStats,
    std::shared_ptr<io::IoStatistics> ioStatistics);

/// Frees the pinned host buffers that the async data cache wrapper uses to copy
/// to the GPU, after their last copies finish. Call it while CUDA is still
/// usable, e.g. from unregisterCudf(). Copies that run later make new buffers.
void freeCachingDataSourceBuffers();

} // namespace facebook::velox::cudf_velox::connector::hive
