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
#include "velox/connectors/paimon/aggregate/AggregatorErrors.h"

#include "velox/common/base/Exceptions.h"
#include "velox/connectors/paimon/PaimonTableHandle.h"

namespace facebook::velox::connector::paimon::aggregate {

void failRetract(const std::string& function, const std::string& column) {
  VELOX_USER_FAIL(
      "Paimon aggregate function {} cannot retract a row unless '{}' is true",
      function,
      PaimonTableOptions::fieldIgnoreRetract(column));
}

void checkType(
    bool supported,
    const std::string& function,
    const std::string& column,
    const TypePtr& type) {
  VELOX_USER_CHECK(
      supported,
      "Paimon aggregate function {} does not support the type of column {}: "
      "{}",
      function,
      column,
      type->toString());
}

} // namespace facebook::velox::connector::paimon::aggregate
