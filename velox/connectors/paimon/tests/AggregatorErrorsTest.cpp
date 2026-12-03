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

#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::connector::paimon::aggregate {
namespace {

TEST(AggregatorErrorsTest, failRetract) {
  VELOX_ASSERT_USER_THROW(
      failRetract("listagg", "tags"),
      "Paimon aggregate function listagg cannot retract a row unless "
      "'fields.tags.ignore-retract' is true");
}

TEST(AggregatorErrorsTest, checkType) {
  checkType(/*supported=*/true, "sum", "price", BIGINT());
  VELOX_ASSERT_USER_THROW(
      checkType(/*supported=*/false, "sum", "price", ARRAY(BIGINT())),
      "Paimon aggregate function sum does not support the type of column "
      "price: ARRAY<BIGINT>");
}

} // namespace
} // namespace facebook::velox::connector::paimon::aggregate
