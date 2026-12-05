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

#include "velox/core/QueryConfigProvider.h"
#include <gtest/gtest.h>
#include <algorithm>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/QueryConfig.h"

using namespace facebook::velox::config;
using namespace facebook::velox::core;

namespace {

// Returns the property named 'name'. Fails if there is none.
const ConfigProperty& getProperty(
    const std::vector<ConfigProperty>& properties,
    std::string_view name) {
  const auto it = std::ranges::find(properties, name, &ConfigProperty::name);
  VELOX_CHECK(it != properties.end(), "Property not found: {}", name);
  return *it;
}

} // namespace

class QueryConfigProviderTest : public ::testing::Test {
 protected:
  QueryConfigProvider provider_;
};

TEST_F(QueryConfigProviderTest, propertiesNotEmpty) {
  auto props = provider_.properties();
  EXPECT_GT(props.size(), 130);
}

TEST_F(QueryConfigProviderTest, allNamesNonEmpty) {
  for (const auto& prop : provider_.properties()) {
    EXPECT_FALSE(prop.name.empty()) << "Found property with empty name";
    EXPECT_FALSE(prop.description.empty())
        << "Property " << prop.name << " has empty description";
  }
}

TEST_F(QueryConfigProviderTest, noDuplicateNames) {
  auto props = provider_.properties();
  std::set<std::string> names;
  for (const auto& prop : props) {
    EXPECT_TRUE(names.insert(prop.name).second)
        << "Duplicate property name: " << prop.name;
  }
}

TEST_F(QueryConfigProviderTest, knownProperties) {
  const auto props = provider_.properties();

  // Check a boolean property.
  const auto& spillEnabled = getProperty(props, QueryConfig::kSpillEnabled);
  EXPECT_EQ(spillEnabled.type, ConfigPropertyType::kBoolean);
  EXPECT_EQ(spillEnabled.defaultValue, "false");

  // Check a string property.
  const auto& sessionTz = getProperty(props, QueryConfig::kSessionTimezone);
  EXPECT_EQ(sessionTz.type, ConfigPropertyType::kString);
  EXPECT_EQ(sessionTz.defaultValue, "");

  // Check an integer property (macro-registered).
  const auto& startTime = getProperty(props, QueryConfig::kSessionStartTime);
  EXPECT_EQ(startTime.type, ConfigPropertyType::kInteger);
  EXPECT_EQ(startTime.defaultValue, "0");

  // Check a double property (macro-registered).
  const auto& cpuOverhead =
      getProperty(props, QueryConfig::kExprAdaptiveCpuSamplingMaxOverheadPct);
  EXPECT_EQ(cpuOverhead.type, ConfigPropertyType::kDouble);
  EXPECT_EQ(cpuOverhead.defaultValue, "1");

  const auto& rpcRateLimiterMinLimit =
      getProperty(props, QueryConfig::kRpcRateLimiterMinLimit);
  EXPECT_EQ(rpcRateLimiterMinLimit.type, ConfigPropertyType::kInteger);
  EXPECT_EQ(rpcRateLimiterMinLimit.defaultValue, "50");

  const auto& rpcRateLimiterMaxLimit =
      getProperty(props, QueryConfig::kRpcRateLimiterMaxLimit);
  EXPECT_EQ(rpcRateLimiterMaxLimit.type, ConfigPropertyType::kInteger);
  EXPECT_EQ(rpcRateLimiterMaxLimit.defaultValue, "200");

  const auto& rpcRateLimiterTightenLimit =
      getProperty(props, QueryConfig::kRpcRateLimiterTightenLimit);
  EXPECT_EQ(rpcRateLimiterTightenLimit.type, ConfigPropertyType::kBoolean);
  EXPECT_EQ(rpcRateLimiterTightenLimit.defaultValue, "false");

  const auto& rpcRateLimiterHardLimit =
      getProperty(props, QueryConfig::kRpcRateLimiterHardLimit);
  EXPECT_EQ(rpcRateLimiterHardLimit.type, ConfigPropertyType::kInteger);
  EXPECT_EQ(rpcRateLimiterHardLimit.defaultValue, "-1");
}

TEST_F(QueryConfigProviderTest, overridesApplied) {
  const QueryConfigProvider provider(
      /*configOverrides=*/
      {
          {QueryConfig::kSpillEnabled, "true"},
          {QueryConfig::kSessionTimezone, "UTC"},
      },
      /*fixedProperties=*/{});
  const auto props = provider.properties();

  // Overridden properties reflect config-file values.
  EXPECT_EQ(
      getProperty(props, QueryConfig::kSpillEnabled).defaultValue, "true");
  EXPECT_EQ(
      getProperty(props, QueryConfig::kSessionTimezone).defaultValue, "UTC");

  // Non-overridden properties retain code defaults.
  EXPECT_EQ(
      getProperty(props, QueryConfig::kSessionStartTime).defaultValue, "0");
}

TEST_F(QueryConfigProviderTest, fixedProperties) {
  // A fixed property takes its value from the config overrides, and it is the
  // only fixed property.
  {
    const QueryConfigProvider provider(
        /*configOverrides=*/{{QueryConfig::kIgnoreTimeZoneLabel, "true"}},
        /*fixedProperties=*/{QueryConfig::kIgnoreTimeZoneLabel});
    const auto props = provider.properties();

    const auto& property =
        getProperty(props, QueryConfig::kIgnoreTimeZoneLabel);
    EXPECT_EQ(property.defaultValue, "true");
    EXPECT_TRUE(property.fixed);
    EXPECT_EQ(std::ranges::count_if(props, &ConfigProperty::fixed), 1);
  }

  // A fixed property without a config override keeps the code default.
  {
    const QueryConfigProvider provider(
        /*configOverrides=*/{},
        /*fixedProperties=*/{QueryConfig::kIgnoreTimeZoneLabel});
    const auto props = provider.properties();

    const auto& property =
        getProperty(props, QueryConfig::kIgnoreTimeZoneLabel);
    EXPECT_EQ(property.defaultValue, "false");
    EXPECT_TRUE(property.fixed);
  }
}

TEST_F(QueryConfigProviderTest, unknownFixedProperty) {
  VELOX_ASSERT_RUNTIME_THROW(
      QueryConfigProvider(
          /*configOverrides=*/{}, /*fixedProperties=*/{"unknown"}),
      "Unknown fixed query config property: unknown");
}

TEST_F(QueryConfigProviderTest, normalizePassthrough) {
  EXPECT_EQ(provider_.normalize("spill_enabled", "true"), "true");
  EXPECT_EQ(provider_.normalize("session_timezone", "UTC"), "UTC");
}

TEST_F(QueryConfigProviderTest, configPropertyTypeNames) {
  EXPECT_EQ(
      ConfigPropertyTypeName::toName(ConfigPropertyType::kBoolean), "BOOLEAN");
  EXPECT_EQ(
      ConfigPropertyTypeName::toName(ConfigPropertyType::kInteger), "INTEGER");
  EXPECT_EQ(
      ConfigPropertyTypeName::toName(ConfigPropertyType::kDouble), "DOUBLE");
  EXPECT_EQ(
      ConfigPropertyTypeName::toName(ConfigPropertyType::kString), "STRING");

  EXPECT_EQ(
      ConfigPropertyTypeName::toConfigPropertyType("BOOLEAN"),
      ConfigPropertyType::kBoolean);
  EXPECT_EQ(
      ConfigPropertyTypeName::toConfigPropertyType("INTEGER"),
      ConfigPropertyType::kInteger);
}
