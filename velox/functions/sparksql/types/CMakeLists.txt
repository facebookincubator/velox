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

velox_add_library(velox_spark_types CalendarInterval.cpp HEADERS CalendarInterval.h)

velox_link_libraries(velox_spark_types velox_type fmt::fmt Folly::folly)

velox_add_library(velox_spark_type_registration CalendarIntervalRegistration.cpp)
velox_link_libraries(
  velox_spark_type_registration
  velox_spark_types
  velox_expression
  velox_row_fast
)

velox_add_library(velox_spark_arrow_types CalendarIntervalArrow.cpp)
velox_link_libraries(velox_spark_arrow_types velox_spark_types velox_arrow_bridge)

if(VELOX_BUILD_TESTING)
  add_subdirectory(tests)
endif()
