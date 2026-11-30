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
add_executable(
  nimble_velox_selective_tests
  ChunkedDecoderTest.cpp
  ColumnReaderTest.cpp
  # This requires VELOX_BUILD_TEST_UTILS=ON but it also requires
  # VELOX_ENABLE_EXEC=ON. VELOX_ENABLE_EXEC is OFF by
  # VELOX_BUILD_MINIMAL_WITH_DWIO=ON.
  #
  # E2EFilterTest.cpp
  # E2EIndexTest.cpp
  FlatMapColumnReaderTest.cpp
  FlatMapKeyNodeTest.cpp
  FloatingPointColumnReaderTest.cpp
  HybridFlatMapColumnReaderTest.cpp
  NimbleDataTest.cpp
  NullColumnReaderTest.cpp
  ReadWithVisitorTest.cpp
  ScalarColumnReaderTest.cpp
  SelectiveNimbleReaderTest.cpp
  StringColumnReaderTest.cpp
  TimestampColumnReaderTest.cpp
  VariableLengthColumnReaderTest.cpp
)
add_test(nimble_velox_selective_tests nimble_velox_selective_tests)

target_link_libraries(
  nimble_velox_selective_tests
  nimble_velox_selective
  nimble_common_file_writer
  nimble_encoding_layout_test_helper
  nimble_encodings_tests_utils
  nimble_hybrid_flat_map_group
  nimble_index_test_base
  nimble_shared_dictionary_test_utils
  velox_vector_test_lib
  velox_vector_fuzzer
  # See also the above VELOX_BUILD_TEST_UTILS=ON comment.
  #
  # velox_dwio_common_test_utils
  gmock
  gtest
  gtest_main
  Folly::folly
)

# Query tests use the execution engine, which minimal DWIO builds disable.
if(VELOX_ENABLE_EXEC AND VELOX_BUILD_TEST_UTILS)
  add_executable(nimble_fsst_query_test FsstQueryTest.cpp ../../../../exec/tests/Main.cpp)
  target_link_libraries(
    nimble_fsst_query_test
    nimble_velox_selective
    nimble_common_file_writer
    nimble_velox_chunked_stream
    nimble_velox_schema_serialization
    nimble_encodings
    nimble_tablet_reader
    nimble_writer
    velox_exec_test_lib
    velox_hive_connector
    velox_vector_test_lib
    gtest
    gtest_main
  )
  add_test(nimble_fsst_query_test nimble_fsst_query_test)
endif()
