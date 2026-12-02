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
#include "velox/functions/sparksql/types/CalendarInterval.h"

#include <folly/ScopeGuard.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/row/UnsafeRowFast.h"
#include "velox/vector/arrow/Abi.h"
#include "velox/vector/arrow/Bridge.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox {
namespace {

class CalendarIntervalRegistrationTest : public testing::Test,
                                         public test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
};

TEST_F(CalendarIntervalRegistrationTest, unsafeRowRequiresCodec) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(1, 2, 1'000'000).pack()}, CALENDAR_INTERVAL());
  auto input = makeRowVector({values});
  VELOX_ASSERT_THROW(
      row::UnsafeRowFast::fixedRowSize(asRowType(input->type())),
      "No UnsafeRow codec registered for INTERVAL");
  VELOX_ASSERT_THROW(
      row::UnsafeRowFast{input}, "No UnsafeRow codec registered for INTERVAL");
  VELOX_ASSERT_THROW(
      (row::UnsafeRowFast{makeRowVector({makeArrayVector({0}, values)})}),
      "No UnsafeRow codec registered for INTERVAL");
  std::vector<char> bytes(32, 0);
  std::vector<char*> rows{bytes.data()};
  VELOX_ASSERT_THROW(
      row::UnsafeRowFast::deserialize(rows, asRowType(input->type()), pool()),
      "No UnsafeRow codec registered for INTERVAL");
}

TEST_F(CalendarIntervalRegistrationTest, arrowRequiresMapping) {
  auto input = makeFlatVector<int128_t>(
      {CalendarInterval(1, 2, 1'000'000).pack()}, CALENDAR_INTERVAL());
  auto noValues = std::make_shared<FlatVector<int128_t>>(
      pool(),
      CALENDAR_INTERVAL(),
      allocateNulls(1, pool(), bits::kNull),
      1,
      nullptr,
      std::vector<BufferPtr>{});
  ASSERT_EQ(noValues->values(), nullptr);
  ArrowSchema schema{};
  VELOX_ASSERT_THROW(
      exportToArrow(input, schema), "No Arrow mapping registered for INTERVAL");
  if (schema.release) {
    schema.release(&schema);
  }
  for (const bool decimalWidth : {false, true}) {
    ArrowOptions options;
    options.useDecimalTypeWidth = decimalWidth;
    for (const auto& values : {input, noValues}) {
      ArrowArray data{};
      VELOX_ASSERT_THROW(
          exportToArrow(values, data, pool(), options),
          "No Arrow mapping registered for INTERVAL");
      if (data.release) {
        data.release(&data);
      }
    }
  }
}

TEST_F(CalendarIntervalRegistrationTest, rejectsConflictingTypeFactory) {
  class ConflictingFactory final : public CustomTypeFactory {
   public:
    TypePtr getType(
        const std::vector<TypeParameter>& /*parameters*/) const override {
      return BIGINT();
    }

    exec::CastOperatorPtr getCastOperator() const override {
      return nullptr;
    }

    AbstractInputGeneratorPtr getInputGenerator(
        const InputGeneratorConfig& /*config*/) const override {
      return nullptr;
    }
  };
  ASSERT_TRUE(
      registerCustomType("interval", std::make_unique<ConflictingFactory>()));
  SCOPE_EXIT {
    unregisterCustomType("INTERVAL");
  };
  VELOX_ASSERT_THROW(
      registerCalendarIntervalType(),
      "INTERVAL is already registered by a different custom type factory");
  EXPECT_EQ(getCustomType("INTERVAL", {}), BIGINT());
  EXPECT_EQ(getCustomTypeCastOperator("INTERVAL"), nullptr);
  VELOX_ASSERT_THROW(
      row::UnsafeRowFast::fixedRowSize(ROW({CALENDAR_INTERVAL()})),
      "No UnsafeRow codec registered for INTERVAL");
}

} // namespace
} // namespace facebook::velox
