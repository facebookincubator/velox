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

if(NOT VELOX_DISABLE_GOOGLETEST)
  add_executable(velox_paimon_column_handle_test PaimonColumnHandleTest.cpp)
  add_test(velox_paimon_column_handle_test velox_paimon_column_handle_test)
  target_link_libraries(
    velox_paimon_column_handle_test
    velox_paimon_column_handle
    velox_hive_connector
    GTest::gtest
    GTest::gtest_main
  )

  add_executable(velox_paimon_merge_engine_test PaimonMergeEngineTest.cpp)
  add_test(velox_paimon_merge_engine_test velox_paimon_merge_engine_test)
  target_link_libraries(
    velox_paimon_merge_engine_test
    velox_paimon_table_handle
    GTest::gtest
    GTest::gtest_main
    fmt::fmt
  )

  add_executable(velox_paimon_table_handle_test PaimonTableHandleTest.cpp)
  add_test(velox_paimon_table_handle_test velox_paimon_table_handle_test)
  target_link_libraries(
    velox_paimon_table_handle_test
    velox_paimon_table_handle
    velox_paimon_column_handle
    velox_hive_connector
    GTest::gtest
    GTest::gtest_main
  )

  add_executable(
    velox_paimon_merge_function_test
    AggregatorErrorsTest.cpp
    PaimonFieldAggregatorTest.cpp
    PaimonHashMapTest.cpp
    PaimonHllSketchTest.cpp
    PaimonMergeFunctionTest.cpp
    PaimonRoaringBitmapTest.cpp
    PaimonThetaSketchTest.cpp
    PaimonValuesTest.cpp
  )
  add_test(velox_paimon_merge_function_test velox_paimon_merge_function_test)
  target_link_libraries(
    velox_paimon_merge_function_test
    velox_paimon_merge_function
    velox_vector_test_lib
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
  )

  add_executable(velox_paimon_merge_stream_test PaimonMergeStreamTest.cpp)
  add_test(velox_paimon_merge_stream_test velox_paimon_merge_stream_test)
  target_link_libraries(
    velox_paimon_merge_stream_test
    velox_paimon_connector
    velox_hive_connector
    velox_hive_iceberg_splitreader
    velox_exec_test_lib
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
  )

  add_executable(velox_paimon_connector_test PaimonConnectorTest.cpp)
  add_test(velox_paimon_connector_test velox_paimon_connector_test)
  target_link_libraries(
    velox_paimon_connector_test
    velox_paimon_connector
    velox_hive_connector
    velox_hive_iceberg_splitreader
    velox_exec_test_lib
    velox_dwio_orc_reader
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
  )

  if(VELOX_ENABLE_PARQUET)
    target_compile_definitions(velox_paimon_connector_test PRIVATE VELOX_ENABLE_PARQUET)
    target_link_libraries(
      velox_paimon_connector_test
      velox_dwio_parquet_reader
      velox_dwio_parquet_writer
    )
  endif()

  if(VELOX_ENABLE_NIMBLE)
    target_include_directories(
      velox_paimon_connector_test
      BEFORE
      PRIVATE "${PROJECT_SOURCE_DIR}/velox/external/fsst"
    )
    target_compile_definitions(
      velox_paimon_connector_test
      PRIVATE VELOX_ENABLE_NIMBLE DISABLE_META_INTERNAL_COMPRESSOR=1
    )
    if(NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS)
      target_compile_definitions(
        velox_paimon_connector_test
        PRIVATE NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS
      )
    endif()
    target_link_libraries(velox_paimon_connector_test nimble_writer nimble_velox_selective)
  endif()

  # The golden tables are Nimble files.
  if(VELOX_ENABLE_NIMBLE)
    add_executable(velox_paimon_golden_table_test PaimonGoldenTableTest.cpp)
    add_test(
      NAME velox_paimon_golden_table_test
      COMMAND velox_paimon_golden_table_test
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_include_directories(
      velox_paimon_golden_table_test
      BEFORE
      PRIVATE "${PROJECT_SOURCE_DIR}/velox/external/fsst"
    )
    target_compile_definitions(
      velox_paimon_golden_table_test
      PRIVATE DISABLE_META_INTERNAL_COMPRESSOR=1
    )
    if(NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS)
      target_compile_definitions(
        velox_paimon_golden_table_test
        PRIVATE NIMBLE_ENABLE_EXPERIMENTAL_ENCODINGS
      )
    endif()
    target_link_libraries(
      velox_paimon_golden_table_test
      velox_paimon_connector
      velox_hive_connector
      velox_exec_test_lib
      nimble_velox_selective
      velox_type_fbhive
      velox_encode
      GTest::gtest
      GTest::gtest_main
    )
  endif()

  add_executable(velox_paimon_split_test PaimonConnectorSplitTest.cpp)
  add_test(velox_paimon_split_test velox_paimon_split_test)

  target_link_libraries(
    velox_paimon_split_test
    velox_paimon_split
    velox_dwio_common
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
  )

  add_executable(velox_paimon_data_file_meta_test PaimonDataFileMetaTest.cpp)
  add_test(velox_paimon_data_file_meta_test velox_paimon_data_file_meta_test)

  target_link_libraries(
    velox_paimon_data_file_meta_test
    velox_paimon_split
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
  )

  add_executable(velox_paimon_deletion_file_test PaimonDeletionFileTest.cpp)
  add_test(velox_paimon_deletion_file_test velox_paimon_deletion_file_test)

  target_link_libraries(
    velox_paimon_deletion_file_test
    velox_paimon_split
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
  )

  add_executable(velox_paimon_deletion_vector_reader_test PaimonDeletionVectorReaderTest.cpp)
  add_test(velox_paimon_deletion_vector_reader_test velox_paimon_deletion_vector_reader_test)

  target_link_libraries(
    velox_paimon_deletion_vector_reader_test
    velox_paimon_connector
    velox_hive_connector
    velox_hive_iceberg_splitreader
    velox_test_util
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
  )

  add_executable(velox_paimon_row_kind_test PaimonRowKindTest.cpp)
  add_test(velox_paimon_row_kind_test velox_paimon_row_kind_test)

  target_link_libraries(
    velox_paimon_row_kind_test
    velox_paimon_split
    GTest::gtest
    GTest::gtest_main
    fmt::fmt
  )
endif()
