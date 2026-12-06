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

#include <folly/Conv.h>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/Status.h"

namespace facebook::velox::config {

namespace detail {

[[noreturn]] inline void failInvalidConfigValue(
    std::string_view key,
    std::string_view value,
    std::string_view reason) {
  VELOX_USER_FAIL("Invalid value for config {}: {} - {}", key, value, reason);
}

} // namespace detail

/// IConfig - Read-only config interface
/// for accessing key-value parameters.
/// Supports value retrieval by key and
/// duplication of the raw configuration data.
/// Can be used by velox::QueryConfig to access
/// externally managed system configuration.
/// Converters return a value or an error status. Invalid values are reported
/// with the key, supplied value, and conversion reason.
class IConfig {
 public:
  template <typename T>
  std::optional<T> get(
      const std::string& key,
      const std::function<Expected<T>(std::string, std::string)>& toT =
          DefaultConverter<T>{}) const {
    if (auto value = access(key)) {
      auto result = toT(key, *value);
      if (result.hasError()) {
        detail::failInvalidConfigValue(key, *value, result.error().message());
      }
      return std::move(result).value();
    }
    return std::nullopt;
  }

  template <typename T>
  T get(
      const std::string& key,
      const T& defaultValue,
      const std::function<Expected<T>(std::string, std::string)>& toT =
          DefaultConverter<T>{}) const {
    return get<T>(key, toT).value_or(defaultValue);
  }

  virtual std::unordered_map<std::string, std::string> rawConfigsCopy()
      const = 0;

  virtual ~IConfig() = default;

 protected:
  template <typename T>
  struct DefaultConverter {
    Expected<T> operator()(const std::string&, const std::string& value) const {
      using folly::makeConversionError;
      auto result = folly::tryTo<T>(value);
      if (result.hasError()) {
        return folly::makeUnexpected(
            Status::UserError(
                "{}", makeConversionError(result.error(), value).what()));
      }
      return std::move(result).value();
    }
  };

 private:
  virtual std::optional<std::string> access(const std::string& key) const = 0;
};

} // namespace facebook::velox::config
