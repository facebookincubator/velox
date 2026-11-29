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

#include "velox/connectors/common/FileConfig.h"
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/config/Config.h"

using namespace facebook::velox;
using namespace facebook::velox::connector;

TEST(FileConfigTest, defaultConfig) {
  FileConfig config(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>()),
      "hive.");
  const auto emptySession = std::make_unique<config::ConfigBase>(
      std::unordered_map<std::string, std::string>());

  EXPECT_FALSE(config.isFileColumnNamesReadAsLowerCase(emptySession.get()));
  EXPECT_FALSE(config.ignoreMissingFiles(emptySession.get()));
  EXPECT_EQ(config.maxCoalescedBytes(emptySession.get()), 128 << 20);
  EXPECT_EQ(config.maxCoalescedDistanceBytes(emptySession.get()), 512 << 10);
  EXPECT_EQ(config.prefetchRowGroups(), 1);
  EXPECT_EQ(config.parallelUnitLoadCount(emptySession.get()), 0);
  EXPECT_EQ(config.loadQuantum(emptySession.get()), 8 << 20);
  EXPECT_EQ(config.filePreloadThreshold(), 8UL << 20);
  EXPECT_EQ(config.readTimestampUnit(emptySession.get()), 3);
  EXPECT_TRUE(
      config.readTimestampPartitionValueAsLocalTime(emptySession.get()));
  EXPECT_FALSE(config.readStatsBasedFilterReorderDisabled(emptySession.get()));
  EXPECT_FALSE(config.preserveFlatMapsInMemory(emptySession.get()));
  EXPECT_FALSE(config.indexEnabled(emptySession.get()));
  EXPECT_FALSE(config.readerCollectColumnCpuMetrics(emptySession.get()));
  EXPECT_FALSE(config.cacheMetadata(emptySession.get()));
  EXPECT_FALSE(config.pinMetadata(emptySession.get()));
  EXPECT_FALSE(config.cacheIndex(emptySession.get()));
  EXPECT_FALSE(config.pinIndex(emptySession.get()));
  EXPECT_FALSE(config.useColumnNames(emptySession.get()));
  EXPECT_EQ(
      config.nimbleFooterSpeculativeIoSize(emptySession.get()), 8UL << 20);
  EXPECT_FALSE(config.nimbleFsstDecodeRepeatedPayloads(emptySession.get()));
  EXPECT_FALSE(config.nimblePreserveDictionaryEncoding(emptySession.get()));
  EXPECT_FALSE(config.nimbleDictionaryAwareReads(emptySession.get()));
  EXPECT_FALSE(config.nimbleScanFastPath(emptySession.get()));
  EXPECT_FALSE(config.nimbleIndexLookupEncodingView(emptySession.get()));
  EXPECT_FALSE(config.nimbleLazyColumnIo(emptySession.get()));
  EXPECT_FALSE(config.nimbleLazyFileStats(emptySession.get()));
}

TEST(FileConfigTest, overrideConfig) {
  std::unordered_map<std::string, std::string> configFromFile = {
      {FileConfig::kFileColumnNamesReadAsLowerCase, "true"},
      {FileConfig::kMaxCoalescedBytes, "100"},
      {FileConfig::kMaxCoalescedDistance, "100kB"},
      {FileConfig::kPrefetchRowGroups, "4"},
      {FileConfig::kLoadQuantum, std::to_string(4 << 20)},
      {FileConfig::kFilePreloadThreshold, std::to_string(16UL << 20)},
      {FileConfig::kReadStatsBasedFilterReorderDisabled, "true"},
      {FileConfig::kPreserveFlatMapsInMemory, "true"},
      {FileConfig::kIndexEnabled, "true"},
      {FileConfig::kReaderCollectColumnCpuMetrics, "true"},
      {FileConfig::kCacheMetadata, "true"},
      {FileConfig::kPinMetadata, "true"},
      {FileConfig::kCacheIndex, "true"},
      {FileConfig::kPinIndex, "true"},
      {"hive.use-column-names", "true"},
      {FileConfig::kNimbleFooterSpeculativeIoSize, std::to_string(4UL << 20)},
      {FileConfig::kNimbleFsstDecodeRepeatedPayloads, "true"},
      {FileConfig::kNimblePreserveDictionaryEncoding, "true"},
      {FileConfig::kNimbleDictionaryAwareReads, "true"},
      {FileConfig::kNimbleScanFastPath, "true"},
      {FileConfig::kNimbleIndexLookupEncodingView, "true"},
      {FileConfig::kNimbleLazyColumnIo, "true"},
      {FileConfig::kNimbleLazyFileStats, "true"},
  };
  FileConfig config(
      std::make_shared<config::ConfigBase>(std::move(configFromFile)), "hive.");
  const auto emptySession = std::make_unique<config::ConfigBase>(
      std::unordered_map<std::string, std::string>());

  EXPECT_TRUE(config.isFileColumnNamesReadAsLowerCase(emptySession.get()));
  EXPECT_EQ(config.maxCoalescedBytes(emptySession.get()), 100);
  EXPECT_EQ(config.maxCoalescedDistanceBytes(emptySession.get()), 100 << 10);
  EXPECT_EQ(config.prefetchRowGroups(), 4);
  EXPECT_EQ(config.loadQuantum(emptySession.get()), 4 << 20);
  EXPECT_EQ(config.filePreloadThreshold(), 16UL << 20);
  EXPECT_TRUE(config.readStatsBasedFilterReorderDisabled(emptySession.get()));
  EXPECT_TRUE(config.preserveFlatMapsInMemory(emptySession.get()));
  EXPECT_TRUE(config.indexEnabled(emptySession.get()));
  EXPECT_TRUE(config.readerCollectColumnCpuMetrics(emptySession.get()));
  EXPECT_TRUE(config.cacheMetadata(emptySession.get()));
  EXPECT_TRUE(config.pinMetadata(emptySession.get()));
  EXPECT_TRUE(config.cacheIndex(emptySession.get()));
  EXPECT_TRUE(config.pinIndex(emptySession.get()));
  EXPECT_TRUE(config.useColumnNames(emptySession.get()));
  EXPECT_EQ(
      config.nimbleFooterSpeculativeIoSize(emptySession.get()), 4UL << 20);
  EXPECT_TRUE(config.nimbleFsstDecodeRepeatedPayloads(emptySession.get()));
  EXPECT_TRUE(config.nimblePreserveDictionaryEncoding(emptySession.get()));
  EXPECT_TRUE(config.nimbleDictionaryAwareReads(emptySession.get()));
  EXPECT_TRUE(config.nimbleScanFastPath(emptySession.get()));
  EXPECT_TRUE(config.nimbleIndexLookupEncodingView(emptySession.get()));
  EXPECT_TRUE(config.nimbleLazyColumnIo(emptySession.get()));
  EXPECT_TRUE(config.nimbleLazyFileStats(emptySession.get()));
}

TEST(FileConfigTest, connectorScopedReaderOptions) {
  const auto emptySession = std::make_unique<config::ConfigBase>(
      std::unordered_map<std::string, std::string>());
  FileConfig config(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{
              {"iceberg.use-column-names", "true"},
          }),
      "iceberg.");

  EXPECT_TRUE(config.useColumnNames(emptySession.get()));
}

TEST(FileConfigTest, overrideSession) {
  FileConfig config(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>()),
      "hive.");
  std::unordered_map<std::string, std::string> sessionOverride = {
      {FileConfig::kFileColumnNamesReadAsLowerCaseSession, "true"},
      {FileConfig::kIgnoreMissingFilesSession, "true"},
      {FileConfig::kMaxCoalescedDistanceSession, "3MB"},
      {FileConfig::kLoadQuantumSession, std::to_string(4 << 20)},
      {FileConfig::kReadStatsBasedFilterReorderDisabledSession, "true"},
      {FileConfig::kPreserveFlatMapsInMemorySession, "true"},
      {FileConfig::kIndexEnabledSession, "true"},
      {FileConfig::kReaderCollectColumnCpuMetricsSession, "true"},
      {FileConfig::kCacheMetadataSession, "true"},
      {FileConfig::kPinMetadataSession, "true"},
      {FileConfig::kCacheIndexSession, "true"},
      {FileConfig::kPinIndexSession, "true"},
      {FileConfig::kUseColumnNamesSession, "true"},
      {FileConfig::kNimbleFooterSpeculativeIoSizeSession,
       std::to_string(2UL << 20)},
      {FileConfig::kNimbleFsstDecodeRepeatedPayloadsSession, "true"},
      {FileConfig::kNimblePreserveDictionaryEncodingSession, "true"},
      {FileConfig::kNimbleDictionaryAwareReadsSession, "true"},
      {FileConfig::kNimbleScanFastPathSession, "true"},
      {FileConfig::kNimbleIndexLookupEncodingViewSession, "true"},
      {FileConfig::kNimbleLazyColumnIoSession, "true"},
      {FileConfig::kNimbleLazyFileStatsSession, "true"},
  };
  const auto session =
      std::make_unique<config::ConfigBase>(std::move(sessionOverride));

  EXPECT_TRUE(config.isFileColumnNamesReadAsLowerCase(session.get()));
  EXPECT_TRUE(config.ignoreMissingFiles(session.get()));
  EXPECT_EQ(config.maxCoalescedDistanceBytes(session.get()), 3 << 20);
  EXPECT_EQ(config.loadQuantum(session.get()), 4 << 20);
  EXPECT_TRUE(config.readStatsBasedFilterReorderDisabled(session.get()));
  EXPECT_TRUE(config.preserveFlatMapsInMemory(session.get()));
  EXPECT_TRUE(config.indexEnabled(session.get()));
  EXPECT_TRUE(config.readerCollectColumnCpuMetrics(session.get()));
  EXPECT_TRUE(config.cacheMetadata(session.get()));
  EXPECT_TRUE(config.pinMetadata(session.get()));
  EXPECT_TRUE(config.cacheIndex(session.get()));
  EXPECT_TRUE(config.pinIndex(session.get()));
  EXPECT_TRUE(config.useColumnNames(session.get()));
  EXPECT_EQ(config.nimbleFooterSpeculativeIoSize(session.get()), 2UL << 20);
  EXPECT_TRUE(config.nimbleFsstDecodeRepeatedPayloads(session.get()));
  EXPECT_TRUE(config.nimblePreserveDictionaryEncoding(session.get()));
  EXPECT_TRUE(config.nimbleDictionaryAwareReads(session.get()));
  EXPECT_TRUE(config.nimbleScanFastPath(session.get()));
  EXPECT_TRUE(config.nimbleIndexLookupEncodingView(session.get()));
  EXPECT_TRUE(config.nimbleLazyColumnIo(session.get()));
  EXPECT_TRUE(config.nimbleLazyFileStats(session.get()));
}

TEST(FileConfigTest, nimbleFsstDecodeRepeatedPayloadsSessionOverridesCatalog) {
  const auto verifyOverride = [](bool catalogValue, bool sessionValue) {
    FileConfig config(
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{
                {FileConfig::kNimbleFsstDecodeRepeatedPayloads,
                 catalogValue ? "true" : "false"}}),
        "hive.");
    const auto session = std::make_unique<config::ConfigBase>(
        std::unordered_map<std::string, std::string>{
            {FileConfig::kNimbleFsstDecodeRepeatedPayloadsSession,
             sessionValue ? "true" : "false"}});

    EXPECT_EQ(
        config.nimbleFsstDecodeRepeatedPayloads(session.get()), sessionValue);
  };

  verifyOverride(/*catalogValue=*/true, /*sessionValue=*/false);
  verifyOverride(/*catalogValue=*/false, /*sessionValue=*/true);
}

TEST(FileConfigTest, nimbleScanFastPathSessionOverridesCatalog) {
  const auto verifyOverride = [](bool catalogValue, bool sessionValue) {
    FileConfig config(
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{
                {FileConfig::kNimbleScanFastPath,
                 catalogValue ? "true" : "false"}}),
        "hive.");
    const auto session = std::make_unique<config::ConfigBase>(
        std::unordered_map<std::string, std::string>{
            {FileConfig::kNimbleScanFastPathSession,
             sessionValue ? "true" : "false"}});

    EXPECT_EQ(config.nimbleScanFastPath(session.get()), sessionValue);
  };

  verifyOverride(/*catalogValue=*/true, /*sessionValue=*/false);
  verifyOverride(/*catalogValue=*/false, /*sessionValue=*/true);
}

TEST(FileConfigTest, nimbleDictionaryAwareReadsSessionOverridesCatalog) {
  const auto verifyOverride = [](bool catalogValue, bool sessionValue) {
    FileConfig config(
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{
                {FileConfig::kNimbleDictionaryAwareReads,
                 catalogValue ? "true" : "false"}}),
        "hive.");
    const auto session = std::make_unique<config::ConfigBase>(
        std::unordered_map<std::string, std::string>{
            {FileConfig::kNimbleDictionaryAwareReadsSession,
             sessionValue ? "true" : "false"}});

    EXPECT_EQ(config.nimbleDictionaryAwareReads(session.get()), sessionValue);
  };

  verifyOverride(/*catalogValue=*/true, /*sessionValue=*/false);
  verifyOverride(/*catalogValue=*/false, /*sessionValue=*/true);
}

TEST(FileConfigTest, nimbleLazyFileStatsSessionOverridesCatalog) {
  const auto verifyOverride = [](bool catalogValue, bool sessionValue) {
    FileConfig config(
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{
                {FileConfig::kNimbleLazyFileStats,
                 catalogValue ? "true" : "false"}}),
        "hive.");
    const auto session = std::make_unique<config::ConfigBase>(
        std::unordered_map<std::string, std::string>{
            {FileConfig::kNimbleLazyFileStatsSession,
             sessionValue ? "true" : "false"}});

    EXPECT_EQ(config.nimbleLazyFileStats(session.get()), sessionValue);
  };

  verifyOverride(/*catalogValue=*/true, /*sessionValue=*/false);
  verifyOverride(/*catalogValue=*/false, /*sessionValue=*/true);
}

TEST(FileConfigTest, nullConfig) {
  VELOX_ASSERT_THROW(
      FileConfig(nullptr, "hive."),
      "Config is null for FileConfig initialization");
}

TEST(FileConfigTest, invalidTimestampUnit) {
  FileConfig config(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>()),
      "hive.");
  std::unordered_map<std::string, std::string> sessionOverride = {
      {FileConfig::kReadTimestampUnitSession, "5"},
  };
  const auto session =
      std::make_unique<config::ConfigBase>(std::move(sessionOverride));
  VELOX_ASSERT_THROW(
      config.readTimestampUnit(session.get()), "Invalid timestamp unit.");
}
