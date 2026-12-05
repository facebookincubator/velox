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

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace facebook::velox::config {

class ConfigBase;

} // namespace facebook::velox::config

namespace facebook::velox::filesystems {

class AzureClientProvider;
class AbfsPath;

/// Returns the filesystem cache key for a configuration and file path.
using AbfsCacheKeyFn = std::function<
    std::string(std::shared_ptr<const config::ConfigBase>, std::string_view)>;

/// Maximum number of filesystem instances kept by a cache that uses a custom
/// key.
inline constexpr std::size_t kAbfsCustomFileSystemCacheCapacity = 128;

using AzureClientProviderFactory =
    std::function<std::unique_ptr<AzureClientProvider>(
        const std::string& account)>;

/// Register the ABFS filesystem.
/// Registration must happen during initialization. The first registration wins.
void registerAbfsFileSystem();

/// Register ABFS with a caller-defined filesystem cache identity. The callback
/// receives the configuration and path for both reads and writes. Equal keys
/// must identify interchangeable configurations, including credentials. Use an
/// opaque identity rather than embedding secrets in the key.
/// The callback must be deterministic and safe for concurrent calls.
/// The custom cache retains at most kAbfsCustomFileSystemCacheCapacity
/// instances in least-recently-used order. Eviction does not invalidate active
/// references. As with the default registration, the first registration wins;
/// a callback passed after the filesystem is registered is ignored with a
/// warning.
void registerAbfsFileSystem(AbfsCacheKeyFn cacheKeyFunction);

/// Register the AzureClientProvider implementation in `AzureClientProviders`
/// based on the configuration.
void registerAzureClientProvider(const config::ConfigBase& config);

/// Registers a factory for creating AzureClientProvider instances.
/// Any existing factory registered for the specified account will be
/// overwritten by recalling this method with the same account name.
void registerAzureClientProviderFactory(
    const std::string& account,
    const AzureClientProviderFactory& factory);

} // namespace facebook::velox::filesystems
