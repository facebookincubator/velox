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

#include "velox/experimental/cudf/CudfConfig.h"

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

#include <gtest/gtest.h>

namespace facebook::velox::cudf_velox::test {

TEST(ConfigTest, batchConcatThresholdDefaults) {
  CudfConfig config;
  EXPECT_EQ(config.batchSizeMinThreshold, 100'000);
  EXPECT_FALSE(config.batchSizeMinBytes);
}

TEST(ConfigTest, cudfConfig) {
  std::unordered_map<std::string, std::string> options = {
      {CudfConfig::kCudfEnabled, "false"},
      {CudfConfig::kCudfDebugEnabled, "true"},
      {CudfConfig::kCudfMemoryResource, "arena"},
      {CudfConfig::kCudfMemoryPercent, "25"},
      {CudfConfig::kCudfFunctionNamePrefix, "presto"},
      {CudfConfig::kCudfStreamingGroupbyEnabled, "true"},
      {CudfConfig::kCudfStreamingGroupbyCapacityMultiplier, "3.5"},
      {CudfConfig::kCudfStreamingGroupbyMaxPartitionKeys, "1000000"},
      {CudfConfig::kCudfGroupbyMaxPartitionRows, "2000000"},
      {CudfConfig::kCudfGroupbyMaxPartitionBytes, "4294967296"},
      {CudfConfig::kCudfAllowCpuFallback, "false"},
      {CudfConfig::kCudfBatchSizeMinThreshold, "123456"},
      {CudfConfig::kCudfBatchSizeMinBytes, "2147483648"}};

  CudfConfig config;
  ASSERT_FALSE(config.streamingGroupbyEnabled);
  ASSERT_EQ(config.streamingGroupbyCapacityMultiplier, 2.0);
  ASSERT_FALSE(config.streamingGroupbyMaxPartitionKeys);
  ASSERT_FALSE(config.groupbyMaxPartitionRows);
  ASSERT_FALSE(config.groupbyMaxPartitionBytes);
  config.initialize(std::move(options));
  ASSERT_EQ(config.enabled, false);
  ASSERT_EQ(config.debugEnabled, true);
  ASSERT_EQ(config.memoryResource, "arena");
  ASSERT_EQ(config.memoryPercent, 25);
  ASSERT_EQ(config.functionNamePrefix, "presto");
  ASSERT_EQ(config.streamingGroupbyEnabled, true);
  ASSERT_EQ(config.streamingGroupbyCapacityMultiplier, 3.5);
  ASSERT_EQ(config.streamingGroupbyMaxPartitionKeys.value(), 1'000'000);
  ASSERT_EQ(config.groupbyMaxPartitionRows.value(), 2'000'000);
  ASSERT_EQ(config.groupbyMaxPartitionBytes.value(), 4'294'967'296);
  ASSERT_EQ(config.allowCpuFallback, false);
  ASSERT_EQ(config.batchSizeMinThreshold, 123'456);
  ASSERT_EQ(config.batchSizeMinBytes.value(), 2'147'483'648);
}

TEST(ConfigTest, rejectsNonPositiveGroupbyPartitionLimits) {
  auto initialize = [](const char* key, const char* value) {
    CudfConfig config;
    config.initialize({{key, value}});
  };

  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfStreamingGroupbyMaxPartitionKeys, "0"),
      "cuDF streaming groupby partition key limit must be a positive "
      "integer: 0");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfStreamingGroupbyMaxPartitionKeys, "many"),
      "cuDF streaming groupby partition key limit must be a positive "
      "integer: many");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfGroupbyMaxPartitionRows, "0"),
      "cuDF groupby partition row limit must be a positive integer: 0");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfGroupbyMaxPartitionRows, "3000000000"),
      "cuDF groupby partition row limit must be a positive integer: "
      "3000000000");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfGroupbyMaxPartitionBytes, "0"),
      "cuDF groupby partition byte target must be a positive integer: 0");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfGroupbyMaxPartitionBytes, "-1"),
      "cuDF groupby partition byte target must be a positive integer: -1");
}

TEST(ConfigTest, rejectsNonPositiveBatchConcatTargets) {
  auto initialize = [](const char* key, const char* value) {
    CudfConfig config;
    config.initialize({{key, value}});
  };

  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinThreshold, "0"),
      "cuDF BatchConcat minimum row target must be positive");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinThreshold, "-5"),
      "cuDF BatchConcat minimum row target must be positive");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinBytes, "0"),
      "cuDF BatchConcat minimum byte target must be a positive integer: 0");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinBytes, "-1"),
      "cuDF BatchConcat minimum byte target must be a positive integer: -1");
}

} // namespace facebook::velox::cudf_velox::test
