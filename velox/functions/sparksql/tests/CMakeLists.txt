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
  velox_functions_spark_test
  ArithmeticTest.cpp
  ArrayAppendTest.cpp
  ArrayConcatTest.cpp
  ArrayContainsTest.cpp
  ArrayFlattenTest.cpp
  ArrayGetTest.cpp
  ArrayInsertTest.cpp
  ArrayMaxTest.cpp
  ArrayMinTest.cpp
  ArrayPrependTest.cpp
  ArrayRemoveTest.cpp
  ArraySortTest.cpp
  ArrayShuffleTest.cpp
  ArrayUnionTest.cpp
  ArraysOverlapTest.cpp
  ArgTypesGeneratorTest.cpp
  AssertNotNullTest.cpp
  AtLeastNNonNullsTest.cpp
  Base64Test.cpp
  BitwiseTest.cpp
  CanonicalFloatingPoint.cpp
  CharTypeWriteSideCheckTest.cpp
  ComparisonsTest.cpp
  ConcatWsTest.cpp
  ConvertTimezoneTest.cpp
  DateTimeFunctionsTest.cpp
  DecimalArithmeticTest.cpp
  DecimalCompareTest.cpp
  DecimalCeilFloorTest.cpp
  DecimalRoundTest.cpp
  DecimalUtilTest.cpp
  ElementAtTest.cpp
  EncodeTest.cpp
  FactorialTest.cpp
  FilterTest.cpp
  FormatNumberTest.cpp
  FormatStringTest.cpp
  FromJsonTest.cpp
  FromToJsonRoundTripTest.cpp
  GetArrayStructFieldsTest.cpp
  GetJsonObjectTest.cpp
  GetStructFieldTest.cpp
  HashTest.cpp
  InitcapTest.cpp
  InTest.cpp
  IntervalArithmeticTest.cpp
  JavaFloatingPointTest.cpp
  JsonArrayLengthTest.cpp
  JsonObjectKeysTest.cpp
  LastWinTest.cpp
  LeastGreatestTest.cpp
  LuhnCheckTest.cpp
  Main.cpp
  MakeDecimalTest.cpp
  MakeTimestampTest.cpp
  MapConcatTest.cpp
  MapFromArraysTest.cpp
  MapFromEntriesTest.cpp
  MapTest.cpp
  MaskTest.cpp
  MightContainTest.cpp
  MonotonicallyIncreasingIdTest.cpp
  RaiseErrorTest.cpp
  RandStrTest.cpp
  RandTest.cpp
  RandnTest.cpp
  ReadSidePaddingFunctionTest.cpp
  RegexFunctionsTest.cpp
  RoundTest.cpp
  SequenceTest.cpp
  SliceTest.cpp
  SizeTest.cpp
  SortArrayTest.cpp
  SparkCastExprTest.cpp
  XORShiftRandomTest.cpp
  SparkPartitionIdTest.cpp
  SparkQueryConfigTest.cpp
  SplitTest.cpp
  StringTest.cpp
  StringToMapTest.cpp
  SubfieldFilterParserTest.cpp
  ToJsonTest.cpp
  ToPrettyStringTest.cpp
  TransformKeysTest.cpp
  TransformTest.cpp
  TransformValuesTest.cpp
  UnBase64Test.cpp
  UnscaledValueFunctionTest.cpp
  UpperLowerTest.cpp
  UuidTest.cpp
  VarcharTypeWriteSideCheckTest.cpp
  XxHash64Test.cpp
)
velox_add_test_headers(velox_functions_spark_test CanonicalFloatingPoint.h JsonTestUtil.h)

add_test(velox_functions_spark_test velox_functions_spark_test)

target_link_libraries(
  velox_functions_spark_test
  velox_functions_spark
  velox_functions_test_lib
  velox_exec_test_lib
  velox_expression_fuzzer_test_utility
  velox_expression_fuzzer
  fmt::fmt
  GTest::gtest
  GTest::gmock
)

add_executable(velox_spark_function_registry_test RegisterTest.cpp)

add_test(velox_spark_function_registry_test velox_spark_function_registry_test)

target_link_libraries(
  velox_spark_function_registry_test
  velox_expression
  velox_functions_spark
  GTest::gtest
  GTest::gtest_main
)

velox_add_library(velox_array_sort_test_lib INTERFACE HEADERS ArraySortTestData.h)

velox_add_library(velox_spark_function_base INTERFACE HEADERS SparkFunctionBaseTest.h)
