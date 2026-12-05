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

#include <functional>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <unordered_map>

#include "folly/Conv.h"
#include "velox/common/EnumDeclare.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/config/IConfig.h"

namespace facebook::velox::config {

enum class CapacityUnit {
  BYTE,
  KILOBYTE,
  MEGABYTE,
  GIGABYTE,
  TERABYTE,
  PETABYTE
};

VELOX_DECLARE_ENUM_NAME(CapacityUnit);

/// Converts a capacity string to the specified unit, returning a user error
/// status for malformed input, unknown units, or an out-of-range result.
Expected<uint64_t> toCapacity(const std::string& from, CapacityUnit to);

std::chrono::duration<double> toDuration(const std::string& str);

/// The concrete config class should inherit the config base and define all the
/// entries.
class ConfigBase : public IConfig {
 public:
  template <typename T>
  struct Entry {
    Entry(
        const std::string& _key,
        const T& _val,
        std::function<std::string(const T&)> _toStr =
            [](const T& val) { return folly::to<std::string>(val); },
        std::function<T(const std::string&, const std::string&)> _toT =
            [](const std::string& k, const std::string& v) {
              auto converted = folly::tryTo<T>(v);
              VELOX_CHECK(
                  converted.hasValue(),
                  fmt::format(
                      "Invalid configuration for key '{}'. Value '{}' cannot be converted to type {}.",
                      k,
                      v,
                      folly::demangle(typeid(T))));
              return converted.value();
            })
        : key{_key}, defaultVal{_val}, toStr{_toStr}, toT{_toT} {}

    const std::string key;
    const T defaultVal;
    const std::function<std::string(const T&)> toStr;
    const std::function<T(const std::string&, const std::string&)> toT;
  };

  ConfigBase(
      std::unordered_map<std::string, std::string>&& configs,
      bool _mutable = false)
      : configs_(std::move(configs)), mutable_(_mutable) {}

  virtual ~ConfigBase() {}

  template <typename T>
  ConfigBase& set(const Entry<T>& entry, const T& val) {
    VELOX_CHECK(mutable_, "Cannot set in immutable config");
    std::unique_lock<std::shared_mutex> l(mutex_);
    configs_[entry.key] = entry.toStr(val);
    return *this;
  }

  ConfigBase& set(const std::string& key, const std::string& val);

  template <typename T>
  ConfigBase& unset(const Entry<T>& entry) {
    VELOX_CHECK(mutable_, "Cannot unset in immutable config");
    std::unique_lock<std::shared_mutex> l(mutex_);
    configs_.erase(entry.key);
    return *this;
  }

  ConfigBase& reset();

  template <typename T>
  T get(const Entry<T>& entry) const {
    std::shared_lock<std::shared_mutex> l(mutex_);
    auto iter = configs_.find(entry.key);
    return iter != configs_.end() ? entry.toT(entry.key, iter->second)
                                  : entry.defaultVal;
  }

  using IConfig::get;

  bool valueExists(const std::string& key) const;

  const std::unordered_map<std::string, std::string>& rawConfigs() const;

  std::unordered_map<std::string, std::string> rawConfigsCopy() const final;

  /// Returns configs whose keys start with 'prefix'. The prefix is stripped
  /// from keys in the returned map.
  std::unordered_map<std::string, std::string> rawConfigsWithPrefix(
      std::string_view prefix) const;

  /// Converts a session key to a config key by replacing '_' with '-'.
  static std::string toConfigKey(std::string_view sessionKey);

  /// Converts a config key to a session key by replacing '-' with '_'.
  static std::string toSessionKey(std::string_view configKey);

  /// Returns the value for 'key' if present; otherwise checks 'fallback'.
  /// Fallback key is derived from 'key' by replacing '_' with '-'.
  /// Applies the converter to the selected value through IConfig::get.
  template <typename T>
  std::optional<T> getWithFallback(
      std::string_view key,
      const ConfigBase& fallback,
      const std::function<Expected<T>(std::string, std::string)>& toT =
          DefaultConverter<T>{}) const {
    if (auto value = get<T>(std::string(key), toT)) {
      return value;
    }
    return fallback.get<T>(toConfigKey(key), toT);
  }

  /// Deprecated: Do not use in new code.
  /// Legacy helper for key pairs that don't follow the standard
  /// session-key('_') <-> config-key('-') naming convention.
  /// Prefer getWithFallback(key, fallback) instead.
  /// Applies the converter to the selected value through IConfig::get.
  template <typename T>
  std::optional<T> getLegacyWithFallback(
      std::string_view key,
      const ConfigBase& fallback,
      std::string_view fallbackKey,
      const std::function<Expected<T>(std::string, std::string)>& toT =
          DefaultConverter<T>{}) const {
    if (auto value = get<T>(std::string(key), toT)) {
      return value;
    }
    return fallback.get<T>(std::string(fallbackKey), toT);
  }

 protected:
  mutable std::shared_mutex mutex_;
  std::unordered_map<std::string, std::string> configs_;

 private:
  std::optional<std::string> access(const std::string& key) const final;

  const bool mutable_;
};

} // namespace facebook::velox::config
