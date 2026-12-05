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

add_library(velox_local_exchange_source LocalExchangeSource.cpp)
velox_add_test_headers(velox_local_exchange_source LocalExchangeSource.h)
target_link_libraries(velox_local_exchange_source velox_exec velox_test_util fmt::fmt)

add_library(
  velox_exec_test_lib
  AggregationResolver.cpp
  AssertQueryBuilder.cpp
  ArbitratorTestUtil.cpp
  DuckDbQueryRunner.cpp
  FilterToExpression.cpp
  HiveConnectorTestBase.cpp
  IndexLookupJoinTestBase.cpp
  LocalFixedPoint.cpp
  OperatorTestBase.cpp
  PlanBuilder.cpp
  QueryAssertions.cpp
  SumNonPODAggregate.cpp
  TableWriterTestBase.cpp
  TaskMonitor.cpp
  TestIndexStorageConnector.cpp
  TpchQueryBuilder.cpp
  TpcdsQueryBuilder.cpp
  VeloxPlanLoader.cpp
  VectorTestUtil.cpp
  Ports.cpp
  SerializedPageUtil.cpp
)
velox_add_test_headers(
  velox_exec_test_lib
  AggregationResolver.h
  ArbitratorTestUtil.h
  AssertQueryBuilder.h
  BackpressureTestNode.h
  DuckDbQueryRunner.h
  ExpressionBuilder.h
  FilterToExpression.h
  HashJoinTestBase.h
  HiveConnectorTestBase.h
  IndexLookupJoinTestBase.h
  LocalFixedPoint.h
  MergeTestBase.h
  OperatorTestBase.h
  PlanBuilder.h
  Ports.h
  QueryAssertions.h
  RowContainerTestBase.h
  SerializedPageUtil.h
  SumNonPODAggregate.h
  TableWriterTestBase.h
  TaskMonitor.h
  TestIndexStorageConnector.h
  TpchQueryBuilder.h
  TpcdsQueryBuilder.h
  VectorTestUtil.h
  VeloxPlanLoader.h
)

target_link_libraries(
  velox_exec_test_lib
  velox_parse_utils
  velox_local_exchange_source
  velox_vector_test_lib
  velox_vector_fuzzer
  velox_cursor
  velox_core
  velox_exception
  velox_expression
  velox_async_rpc_function_registry
  velox_parse_parser
  velox_duckdb_conversion
  velox_dwio_common
  velox_dwio_dwrf_reader
  velox_dwio_dwrf_writer
  velox_dwio_text_reader_register
  velox_dwio_common_test_utils
  velox_file_test_utils
  velox_type_fbhive
  velox_hive_connector
  velox_tpch_connector
  velox_tpcds_connector
  velox_presto_serializer
  velox_functions_prestosql
  velox_aggregates
)

velox_add_library(velox_temp_path INTERFACE HEADERS TempDirectoryPath.h TempFilePath.h)
