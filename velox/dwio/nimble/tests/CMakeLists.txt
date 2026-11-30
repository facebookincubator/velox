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
# Copyright (c) Meta Platforms, Inc. and affiliates.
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
add_library(nimble_velox_schema_utils SchemaUtils.cpp SchemaUtils.h)
target_link_libraries(
  nimble_velox_schema_utils
  nimble_velox_schema_fb
  nimble_velox_schema_builder
  nimble_velox_schema_reader
  gtest
  gtest_main
)

add_library(nimble_writer_test_utils WriterTestUtils.cpp WriterTestUtils.h)
target_link_libraries(
  nimble_writer_test_utils
  nimble_batch_reader
  nimble_velox_schema_reader
  nimble_common
  nimble_encodings_tests_utils
  velox_type
  velox_vector
  velox_vector_fuzzer
  gtest
  gtest_main
)

add_library(
  nimble_shared_dictionary_test_utils
  SharedDictionaryTestUtils.cpp
  SharedDictionaryTestUtils.h
)
target_link_libraries(
  nimble_shared_dictionary_test_utils
  nimble_common
  nimble_encodings
  nimble_velox_shared_dictionary_config
  nimble_writer
  velox_file
  velox_memory
  velox_vector
  velox_vector_test_lib
)

add_library(nimble_hybrid_flat_map_groupings HybridFlatMapGroupings.cpp HybridFlatMapGroupings.h)
target_link_libraries(nimble_hybrid_flat_map_groupings nimble_velox_hybrid_flat_map)

add_executable(
  nimble_velox_tests
  BufferGrowthPolicyTest.cpp
  BufferPolicyTest.cpp
  ChunkedStreamTest.cpp
  DecodedVectorManagerTest.cpp
  FieldIdResolverTest.cpp
  EncodingLayoutTreeTest.cpp
  FieldReaderTest.cpp
  LayoutPlannerTest.cpp
  OrderedRangesTest.cpp
  RawSizeContextTest.cpp
  RawSizeTest.cpp
  RowRangeTest.cpp
  SchemaTest.cpp
  SchemaUtilsTest.cpp
  SharedDictionaryConfigTest.cpp
  SharedDictionaryE2ETest.cpp
  SharedDictionaryWriterTest.cpp
  StreamChunkerTest.cpp
  StreamDataTest.cpp
  StreamLabelsTest.cpp
  TypeTest.cpp
  BatchReaderTest.cpp
  WriterTest.cpp
  FieldWriterStatsTest.cpp
  TestUtils.h
)
# BatchReaderTest accounts for almost all of this binary's runtime: its cases are
# parameterized over sixteen combinations, and the whole suite runs well past
# ctest's default fifteen hundred second limit as a single test. Register it as
# four gtest shards instead so ctest schedules them concurrently, and give each
# shard a limit with room to spare for a loaded runner.
set(NIMBLE_VELOX_TEST_SHARDS 4)
math(EXPR NIMBLE_VELOX_TEST_LAST_SHARD "${NIMBLE_VELOX_TEST_SHARDS} - 1")
foreach(shard RANGE ${NIMBLE_VELOX_TEST_LAST_SHARD})
  add_test(NAME nimble_velox_tests_shard${shard} COMMAND nimble_velox_tests)
  set_tests_properties(
    nimble_velox_tests_shard${shard}
    PROPERTIES
      ENVIRONMENT "GTEST_TOTAL_SHARDS=${NIMBLE_VELOX_TEST_SHARDS};GTEST_SHARD_INDEX=${shard}"
      TIMEOUT 2400
  )
endforeach()

target_link_libraries(
  nimble_velox_tests
  nimble_velox_common
  nimble_velox_schema_utils
  nimble_hybrid_flat_map_groupings
  nimble_shared_dictionary_test_utils
  nimble_writer_test_utils
  nimble_batch_reader
  nimble_velox_field_reader
  nimble_velox_schema_builder
  nimble_serializer
  nimble_deserializer
  nimble_velox_reader_factory
  nimble_velox_shared_dictionary_config
  nimble_writer
  nimble_velox_layout_planner
  nimble_velox_stats_fb
  nimble_common_file_writer
  nimble_common
  nimble_encodings
  nimble_encodings_tests_utils
  nimble_random_encoding_selection_policy
  nimble_index_test_utils
  velox_key_encoder
  velox_vector
  velox_vector_fuzzer
  velox_vector_test_lib
  gmock
  gtest
  gtest_main
  Folly::folly
  raw_size_utils
  nimble_column_stats_utils
)

add_library(
  nimble_options_off_fixtures
  OptionsOffFixtures.cpp
  OptionsOffFixtures.h
  OptionsOffForms.cpp
  OptionsOffForms.h
  OptionsOffGolden.h
)
target_link_libraries(
  nimble_options_off_fixtures
  nimble_common
  nimble_encodings
  nimble_velox_shared_dictionary_config
  nimble_writer
  velox_file
  velox_memory
  velox_vector
  velox_vector_test_lib
)

add_executable(nimble_options_off_tests OptionsOffGoldenTest.cpp)
add_test(nimble_options_off_tests nimble_options_off_tests)

target_link_libraries(
  nimble_options_off_tests
  nimble_options_off_fixtures
  nimble_batch_reader
  nimble_writer
  nimble_common
  velox_vector_test_lib
  gmock
  gtest
  gtest_main
  Folly::folly
)

add_executable(nimble_writer_chunking_fuzz_tests WriterChunkingFuzzTest.cpp)
add_test(nimble_writer_chunking_fuzz_tests nimble_writer_chunking_fuzz_tests)

target_link_libraries(
  nimble_writer_chunking_fuzz_tests
  nimble_writer_test_utils
  nimble_batch_reader
  nimble_writer
  nimble_common
  velox_memory
  velox_vector
  velox_vector_fuzzer
  gtest
  gtest_main
  Folly::folly
)

add_executable(nimble_writer_fuzz_tests WriterFuzzTest.cpp)
add_test(nimble_writer_fuzz_tests nimble_writer_fuzz_tests)

target_link_libraries(
  nimble_writer_fuzz_tests
  nimble_writer_test_utils
  nimble_batch_reader
  nimble_writer
  nimble_velox_schema_reader
  nimble_common
  nimble_encodings_tests_utils
  velox_vector
  velox_vector_fuzzer
  gtest
  gtest_main
  Folly::folly
)

add_executable(raw_size_benchmark RawSizeBenchmark.cpp)

target_link_libraries(raw_size_benchmark raw_size_utils Folly::folly Folly::follybenchmark)

add_executable(sliding_window_array_read_benchmark SlidingWindowArrayReadBenchmark.cpp)

target_link_libraries(
  sliding_window_array_read_benchmark
  nimble_batch_reader
  nimble_velox_selective
  nimble_writer
  velox_file
  velox_memory
  velox_vector
  Folly::folly
  Folly::follybenchmark
)
