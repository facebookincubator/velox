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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <future>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/config/Config.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/connectors/hive/storage_adapters/abfs/AbfsPath.h"
#include "velox/connectors/hive/storage_adapters/abfs/AzureBlobClient.h"
#include "velox/connectors/hive/storage_adapters/abfs/AzureClientProvider.h"
#include "velox/connectors/hive/storage_adapters/abfs/RegisterAbfsFileSystem.h"
#include "velox/connectors/hive/storage_adapters/abfs/tests/MockDataLakeFileClient.h"
#include "velox/dwio/common/FileSink.h"

using namespace facebook::velox;
using namespace facebook::velox::filesystems;

namespace {

constexpr std::string_view kTokenKey =
    "fs.azure.sas.fixed.token.cache-test.dfs.core.windows.net";

struct TokenState {
  std::vector<std::string> reads;
  std::vector<std::string> writes;
  std::shared_ptr<common::testutil::TempDirectoryPath> directory =
      common::testutil::TempDirectoryPath::create();
};

class CacheTestBlobClient : public AzureBlobClient {
 public:
  Azure::Response<Azure::Storage::Blobs::Models::BlobProperties> getProperties()
      override {
    VELOX_FAIL("The cache test supplies the file size");
  }

  Azure::Response<Azure::Storage::Blobs::Models::DownloadBlobResult> download(
      const Azure::Storage::Blobs::DownloadBlobOptions&) override {
    VELOX_FAIL("The cache test does not download content");
  }

  std::string getUrl() override {
    return "https://cache-test.blob.core.windows.net/container/file";
  }
};

class CacheTestClientProvider : public AzureClientProvider {
 public:
  explicit CacheTestClientProvider(std::shared_ptr<TokenState> state)
      : state_(std::move(state)) {}

  std::unique_ptr<AzureBlobClient> getReadFileClient(
      const std::shared_ptr<AbfsPath>&,
      const config::ConfigBase& config) override {
    state_->reads.push_back(
        config.get<std::string>(std::string{kTokenKey}).value());
    return std::make_unique<CacheTestBlobClient>();
  }

  std::unique_ptr<AzureDataLakeFileClient> getWriteFileClient(
      const std::shared_ptr<AbfsPath>&,
      const config::ConfigBase& config) override {
    state_->writes.push_back(
        config.get<std::string>(std::string{kTokenKey}).value());
    return std::make_unique<MockDataLakeFileClient>(
        state_->directory->getPath() + "/" +
        std::to_string(state_->writes.size()));
  }

 private:
  std::shared_ptr<TokenState> state_;
};

} // namespace

class AbfsFileSystemCacheTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    registerAbfsFileSystem([](auto config, std::string_view path) {
      auto scope =
          config->template get<std::string>("test.cache.scope").value();
      VELOX_USER_CHECK_NE(scope, "error", "Invalid test cache scope");
      return AbfsPath(path).accountNameWithSuffix() + ":" + scope;
    });
  }

  std::shared_ptr<const config::ConfigBase> createConfig(
      const std::string& scope,
      const std::string& token) {
    return std::make_shared<const config::ConfigBase>(
        std::unordered_map<std::string, std::string>{
            {"test.cache.scope", scope},
            {"fs.azure.account.auth.type.cache-test.dfs.core.windows.net",
             "SAS"},
            {std::string{kTokenKey}, token}});
  }

  std::string scope(const std::string& suffix) {
    return std::string{
               testing::UnitTest::GetInstance()->current_test_info()->name()} +
        ":" + suffix;
  }

  const std::string path_ =
      "abfss://container@cache-test.dfs.core.windows.net/file";
};

TEST_F(AbfsFileSystemCacheTest, credentialScopesForReadsAndWrites) {
  auto state = std::make_shared<TokenState>();
  registerAzureClientProviderFactory("cache-test", [state](const std::string&) {
    return std::make_unique<CacheTestClientProvider>(state);
  });
  auto first = createConfig(scope("first"), "token-a");
  auto second = createConfig(scope("second"), "token-b");
  std::vector<std::shared_ptr<FileSystem>> instances;
  FileOptions options;
  options.fileSize = 4;
  for (const auto& config : {first, second, first}) {
    auto filesystem = getFileSystem(path_, config);
    EXPECT_EQ(filesystem->openFileForRead(path_, options)->size(), 4);
    dwio::common::FileSink::Options sinkOptions{.connectorProperties = config};
    auto sink = dwio::common::FileSink::create(path_, sinkOptions);
    sink->close();
    instances.push_back(std::move(filesystem));
  }
  EXPECT_NE(instances[0], instances[1]);
  EXPECT_EQ(instances[0], instances[2]);
  EXPECT_THAT(
      state->reads, testing::ElementsAre("token-a", "token-b", "token-a"));
  EXPECT_THAT(
      state->writes, testing::ElementsAre("token-a", "token-b", "token-a"));
}

TEST_F(AbfsFileSystemCacheTest, reuseAcrossFilePathsAndDistinctAccounts) {
  auto config = createConfig(scope("same"), "token-a");
  auto first = getFileSystem(path_, config);
  EXPECT_EQ(first, getFileSystem(path_ + "-other", config));
  EXPECT_NE(
      first,
      getFileSystem(
          "abfss://container@another.dfs.core.windows.net/file", config));
  // Later registrations, with or without a callback, keep the first callback.
  registerAbfsFileSystem();
  registerAbfsFileSystem(
      [](auto, std::string_view) { return std::string{"ignored"}; });
  EXPECT_EQ(first, getFileSystem(path_, config));
  EXPECT_NE(
      first, getFileSystem(path_, createConfig(scope("other"), "token-b")));
}

TEST_F(AbfsFileSystemCacheTest, boundedCacheAndActiveReferences) {
  auto oldestConfig = createConfig(scope("oldest"), "token-oldest");
  auto oldest = getFileSystem(path_, oldestConfig);
  auto hotConfig = createConfig(scope("hot"), "token-hot");
  auto hot = getFileSystem(path_, hotConfig);
  std::weak_ptr<FileSystem> evicted;
  for (std::size_t index = 0; index <= kAbfsCustomFileSystemCacheCapacity;
       ++index) {
    auto config = createConfig(scope(std::to_string(index)), "token-rotated");
    auto filesystem = getFileSystem(path_, config);
    if (index == 0) {
      evicted = filesystem;
    }
    EXPECT_EQ(hot, getFileSystem(path_, hotConfig));
  }
  EXPECT_TRUE(evicted.expired());
  EXPECT_EQ(oldest->name(), "ABFS");
  EXPECT_NE(oldest, getFileSystem(path_, oldestConfig));
}

TEST_F(AbfsFileSystemCacheTest, concurrentLookupsShareOneInstance) {
  auto config = createConfig(scope("concurrent"), "token-a");
  std::vector<std::future<std::shared_ptr<FileSystem>>> lookups;
  for (int index = 0; index < 8; ++index) {
    lookups.push_back(std::async(std::launch::async, [this, config]() {
      return getFileSystem(path_, config);
    }));
  }
  auto expected = lookups.front().get();
  for (std::size_t index = 1; index < lookups.size(); ++index) {
    EXPECT_EQ(expected, lookups[index].get());
  }
}

TEST_F(AbfsFileSystemCacheTest, callbackErrorsDoNotChangeCachedInstances) {
  auto config = createConfig(scope("valid"), "token-a");
  auto expected = getFileSystem(path_, config);
  VELOX_ASSERT_THROW(
      getFileSystem(path_, createConfig("error", "token-b")),
      "Invalid test cache scope");
  EXPECT_EQ(expected, getFileSystem(path_, config));
}

TEST_F(AbfsFileSystemCacheTest, nullConfiguration) {
  VELOX_ASSERT_THROW(
      getFileSystem(path_, nullptr),
      "ABFS filesystem configuration must not be null.");
}
