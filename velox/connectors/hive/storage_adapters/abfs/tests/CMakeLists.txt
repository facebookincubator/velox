# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

add_executable(
  velox_abfs_test
  AbfsFileSystemTest.cpp
  DynamicSasTokenClientProviderTest.cpp
  AzuriteServer.cpp
  MockDataLakeFileClient.cpp
)
velox_add_test_headers(velox_abfs_test AzuriteServer.h MockDataLakeFileClient.h)

add_test(velox_abfs_test velox_abfs_test)
target_link_libraries(
  velox_abfs_test
  PRIVATE
    velox_abfs
    velox_exec_test_lib
    velox_hive_storage_adapters_server_startup
    GTest::gtest
    GTest::gtest_main
)

target_compile_options(velox_abfs_test PRIVATE -Wno-deprecated-declarations)

# Custom registration uses a separate process from the default-cache tests.
add_executable(velox_abfs_cache_test AbfsFileSystemCacheTest.cpp MockDataLakeFileClient.cpp)
add_test(velox_abfs_cache_test velox_abfs_cache_test)
target_link_libraries(
  velox_abfs_cache_test
  PRIVATE velox_abfs velox_exec_test_lib GTest::gmock GTest::gtest GTest::gtest_main
)
target_compile_options(velox_abfs_cache_test PRIVATE -Wno-deprecated-declarations)

add_executable(
  velox_abfs_registration_test
  AbfsFileSystemRegistrationTest.cpp
  AbfsUtilTest.cpp
  AzureClientProvidersTest.cpp
  AzureClientProviderFactoriesTest.cpp
)

add_test(velox_abfs_registration_test velox_abfs_registration_test)
target_link_libraries(
  velox_abfs_registration_test
  PRIVATE velox_abfs velox_exec_test_lib GTest::gtest GTest::gtest_main
)

target_compile_options(velox_abfs_registration_test PRIVATE -Wno-deprecated-declarations)
