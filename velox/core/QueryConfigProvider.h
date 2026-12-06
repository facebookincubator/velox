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

#include <unordered_map>
#include <unordered_set>
#include "velox/common/config/ConfigProvider.h"

namespace facebook::velox::core {

/// Exposes all QueryConfig properties as ConfigProperty entries.
/// Optionally initialized with config-file values that override code
/// defaults in ConfigProperty::defaultValue. The overrides map uses
/// session property names (snake_case), matching QueryConfig keys.
///
/// Properties named in 'fixedProperties' are marked ConfigProperty::fixed,
/// such as one that must match how functions were registered:
///
///   QueryConfigProvider provider(
///       /*configOverrides=*/{{QueryConfig::kIgnoreTimeZoneLabel, "true"}},
///       /*fixedProperties=*/{QueryConfig::kIgnoreTimeZoneLabel});
class QueryConfigProvider : public config::ConfigProvider {
 public:
  QueryConfigProvider() = default;

  /// A fixed property takes its value from 'configOverrides', or the code
  /// default when it has no override. Throws if a fixed property is not a
  /// QueryConfig property.
  QueryConfigProvider(
      std::unordered_map<std::string, std::string> configOverrides,
      std::unordered_set<std::string> fixedProperties);

  std::vector<config::ConfigProperty> properties() const override;

  std::string normalize(std::string_view name, std::string_view value)
      const override;

 private:
  std::unordered_map<std::string, std::string> configOverrides_;
  std::unordered_set<std::string> fixedProperties_;
};

} // namespace facebook::velox::core
