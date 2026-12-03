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
#include "velox/functions/sparksql/MakeInterval.h"

#include <folly/ScopeGuard.h>
#include <array>
#include <future>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/expression/CastExpr.h"
#include "velox/expression/ConstantExpr.h"
#include "velox/expression/Expr.h"
#include "velox/expression/SpecialFormRegistry.h"
#include "velox/expression/VectorReaders.h"
#include "velox/row/UnsafeRowFast.h"
#include "velox/vector/arrow/Abi.h"
#include "velox/vector/arrow/Bridge.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox {
namespace {

class CalendarIntervalInteropTest : public testing::Test,
                                    public test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    registerCalendarIntervalType();
    registerCalendarIntervalArrow();
  }

  void testUnsafeRow(const RowVectorPtr& input) {
    row::UnsafeRowFast serializer(input);
    std::vector<std::vector<char>> storage(input->size());
    std::vector<char*> rows;
    for (vector_size_t i = 0; i < input->size(); ++i) {
      storage[i].resize(serializer.rowSize(i), 0);
      EXPECT_EQ(serializer.serialize(i, storage[i].data()), storage[i].size());
      rows.push_back(storage[i].data());
    }
    test::assertEqualVectors(
        input,
        row::UnsafeRowFast::deserialize(
            rows, asRowType(input->type()), pool()));
  }

  void testArrow(const VectorPtr& input, const ArrowOptions& options = {}) {
    ArrowSchema schema{};
    ArrowArray data{};
    exportToArrow(input, schema, options);
    exportToArrow(input, data, pool(), options);
    auto output = importFromArrowAsOwner(schema, data, pool());
    test::assertEqualVectors(input, output);
  }

  void replaceArrowIntervalBuffers(
      const ArrowSchema& schema,
      ArrowArray& data,
      const void** buffers) {
    if (schema.dictionary) {
      replaceArrowIntervalBuffers(
          *schema.dictionary, *data.dictionary, buffers);
    } else if (std::string_view(schema.format) == "tin") {
      data.buffers = buffers;
      data.null_count = 0;
    } else {
      for (int64_t i = 0; i < data.n_children; ++i) {
        replaceArrowIntervalBuffers(
            *schema.children[i], *data.children[i], buffers);
      }
    }
  }
};

TEST_F(CalendarIntervalInteropTest, concurrentTypeRegistration) {
  ASSERT_TRUE(unregisterCustomType("INTERVAL"));
  std::promise<void> start;
  const auto ready = start.get_future().share();
  std::array<std::future<void>, 8> registrations;
  for (auto& registration : registrations) {
    registration = std::async(std::launch::async, [ready] {
      ready.wait();
      registerCalendarIntervalType();
    });
  }
  start.set_value();
  for (auto& registration : registrations) {
    EXPECT_NO_THROW(registration.get());
  }
  EXPECT_EQ(getCustomType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_NE(getCustomTypeCastOperator("INTERVAL"), nullptr);
}

TEST_F(CalendarIntervalInteropTest, formattingThroughBaseType) {
  const auto value = CalendarInterval(14, -5, 3'723'000'001).pack();
  const std::string sparkExpected =
      "1 years 2 months -5 days 1 hours 2 minutes 3.000001 seconds";
  const std::string nativeExpected = "68677228223314148792312266766";
  TypePtr type = CALENDAR_INTERVAL();
  EXPECT_EQ(type->valueToString<int128_t>(value), nativeExpected);
  EXPECT_EQ(Variant(value).toString(type), nativeExpected);
  EXPECT_EQ(Variant(value).toJson(*type), nativeExpected);
  EXPECT_EQ(Variant(value).toJsonUnsafe(type), nativeExpected);
  auto flat = makeFlatVector<int128_t>({value}, type);
  EXPECT_EQ(flat->toString(0), nativeExpected);
  auto constant = BaseVector::wrapInConstant(3, 0, flat);
  EXPECT_EQ(constant->toString(1), nativeExpected);
  EXPECT_EQ(
      exec::ConstantExpr(constant).toSql(),
      "'" + nativeExpected + "'::INTERVAL");
  EXPECT_EQ(HUGEINT()->valueToString<int128_t>(123), "123");
  EXPECT_EQ(DECIMAL(18, 2)->valueToString<int128_t>(123), "1.23");
  EXPECT_EQ(DECIMAL(20, 2)->valueToString<int128_t>(123), "1.23");
  EXPECT_EQ(Variant(int128_t{123}).toString(HUGEINT()), "123");
  EXPECT_EQ(Variant(int128_t{123}).toJson(*DECIMAL(20, 2)), "1.23");
  EXPECT_EQ(CalendarInterval::unpack(value).toString(), sparkExpected);
}

TEST_F(CalendarIntervalInteropTest, customCast) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 0).pack(),
       CalendarInterval(14, 5, 3'723'000'000).pack(),
       CalendarInterval(-14, 0, -1'500'000).pack()},
      CALENDAR_INTERVAL());
  core::ExecCtx execCtx(pool(), nullptr);
  exec::EvalCtx context(&execCtx);
  SelectivityVector rows(values->size());
  VectorPtr result;
  auto cast = getCustomTypeCastOperator("INTERVAL");
  ASSERT_NE(cast, nullptr);
  cast->castFrom(*values, context, rows, VARCHAR(), result);
  test::assertEqualVectors(
      makeFlatVector<std::string>({
          "0 seconds",
          "1 years 2 months 5 days 1 hours 2 minutes 3 seconds",
          "-1 years -2 months -1.5 seconds",
      }),
      result);
  VELOX_ASSERT_THROW(
      cast->castFrom(*values, context, rows, BIGINT(), result),
      "Cast from INTERVAL to BIGINT is not supported");
  VELOX_ASSERT_THROW(
      cast->castTo(*result, context, rows, CALENDAR_INTERVAL(), result),
      "to INTERVAL is not supported");
}

TEST_F(CalendarIntervalInteropTest, nativeConstantSqlFormatting) {
  const auto toSql = [](const VectorPtr& vector) {
    return exec::ConstantExpr(BaseVector::wrapInConstant(1, 0, vector)).toSql();
  };
  EXPECT_EQ(toSql(makeFlatVector<int8_t>({23})), "'23'::TINYINT");
  EXPECT_EQ(toSql(makeFlatVector<int16_t>({23})), "'23'::SMALLINT");
  EXPECT_EQ(toSql(makeFlatVector<int64_t>({23})), "'23'::BIGINT");
  EXPECT_EQ(
      toSql(makeFlatVector<int64_t>({123}, DECIMAL(18, 2))),
      "'1.23'::DECIMAL(18, 2)");
  EXPECT_EQ(toSql(makeFlatVector<int128_t>({23})), "'23'::HUGEINT");
  EXPECT_EQ(
      toSql(makeFlatVector<int128_t>({123}, DECIMAL(38, 2))),
      "'1.23'::DECIMAL(38, 2)");
}

TEST_F(CalendarIntervalInteropTest, registeredCast) {
  exec::registerFunctionCallToSpecialForm(
      "cast", std::make_unique<exec::CastCallToSpecialForm>());
  auto values = makeNullableFlatVector<int128_t>(
      {CalendarInterval(14, -5, 3'000'001).pack(), std::nullopt},
      CALENDAR_INTERVAL());
  const auto evaluateCast = [&](const VectorPtr& column, const TypePtr& type) {
    auto input = makeRowVector({"c0"}, {column});
    auto field =
        std::make_shared<core::FieldAccessTypedExpr>(column->type(), "c0");
    auto cast = std::make_shared<core::CastTypedExpr>(type, field, false);
    auto queryCtx = core::QueryCtx::Builder().build();
    core::ExecCtx execCtx(pool(), queryCtx.get());
    exec::ExprSet expressions({cast}, &execCtx);
    exec::EvalCtx context(&execCtx, &expressions, input.get());
    std::vector<VectorPtr> results(1);
    expressions.eval(SelectivityVector(input->size()), context, results);
    return results[0];
  };
  const auto expected = makeNullableFlatVector<std::string>(
      {"1 years 2 months -5 days 3.000001 seconds", std::nullopt});
  test::assertEqualVectors(expected, evaluateCast(values, VARCHAR()));
  auto indices = makeIndices({1, 0, 1, 0});
  auto dictionary = BaseVector::wrapInDictionary(nullptr, indices, 4, values);
  test::assertEqualVectors(
      BaseVector::wrapInDictionary(nullptr, indices, 4, expected),
      evaluateCast(dictionary, VARCHAR()));
  VELOX_ASSERT_THROW(
      evaluateCast(dictionary, BIGINT()), "Cannot cast INTERVAL to BIGINT");
}

TEST_F(CalendarIntervalInteropTest, unsafeRowNestedValues) {
  auto values = makeNullableFlatVector<int128_t>(
      {CalendarInterval(14, 5, 5'400'000'000).pack(),
       CalendarInterval(0, 0, 0).pack(),
       std::nullopt,
       CalendarInterval(-3, -10, -7'200'000'000).pack(),
       CalendarInterval(
           std::numeric_limits<int32_t>::min(),
           std::numeric_limits<int32_t>::max(),
           std::numeric_limits<int64_t>::min())
           .pack()},
      CALENDAR_INTERVAL());
  auto arrays = makeArrayVector({0, 2, 2, 3, 4}, values, {1});
  auto maps = makeMapVector(
      {0, 2, 2, 3, 4}, makeFlatVector<int32_t>({1, 2, 3, 4, 5}), values, {1});
  auto structs = makeRowVector({values});
  structs->setNull(2, true);
  auto nested = makeArrayVector({0, 2, 2, 3, 4}, structs);
  auto decimals = makeNullableFlatVector<int128_t>(
      {123, -456, std::nullopt, 0, DecimalUtil::kLongDecimalMin},
      DECIMAL(38, 0));
  auto decimalArrays = makeArrayVector({0, 2, 2, 3, 4}, decimals);
  testUnsafeRow(makeRowVector({values, arrays, maps, nested, decimalArrays}));
  testUnsafeRow(makeRowVector({
      BaseVector::wrapInDictionary(
          nullptr, makeIndices(5, [](auto i) { return 4 - i; }), 5, values),
  }));
}

TEST_F(CalendarIntervalInteropTest, unsafeRowWireLayout) {
  auto input = makeRowVector({
      makeFlatVector<int128_t>(
          {CalendarInterval(-3, 5, -7'200'000'000).pack()},
          CALENDAR_INTERVAL()),
  });
  row::UnsafeRowFast serializer(input);
  EXPECT_FALSE(row::UnsafeRowFast::fixedRowSize(asRowType(input->type())));
  std::vector<char> bytes(serializer.rowSize(0), 0);
  ASSERT_EQ(serializer.serialize(0, bytes.data()), 32);
  uint64_t sizeAndOffset;
  memcpy(&sizeAndOffset, bytes.data() + 8, 8);
  EXPECT_EQ(sizeAndOffset, (uint64_t{16} << 32) | 16);
  int32_t months;
  int32_t days;
  int64_t micros;
  memcpy(&months, bytes.data() + 16, 4);
  memcpy(&days, bytes.data() + 20, 4);
  memcpy(&micros, bytes.data() + 24, 8);
  EXPECT_EQ(months, -3);
  EXPECT_EQ(days, 5);
  EXPECT_EQ(micros, -7'200'000'000);
}

TEST_F(CalendarIntervalInteropTest, arrowRoundTrip) {
  auto values = makeNullableFlatVector<int128_t>(
      {CalendarInterval(0, 0, 0).pack(),
       CalendarInterval(14, 30, 3'600'000'000).pack(),
       std::nullopt,
       CalendarInterval(-3, -10, -7'200'000'000).pack(),
       CalendarInterval(1, 2, std::numeric_limits<int64_t>::max() / 1'000)
           .pack(),
       CalendarInterval(-1, -2, std::numeric_limits<int64_t>::min() / 1'000)
           .pack()},
      CALENDAR_INTERVAL());
  for (const bool decimalWidth : {false, true}) {
    ArrowOptions options;
    options.useDecimalTypeWidth = decimalWidth;
    testArrow(values, options);
    testArrow(BaseVector::wrapInConstant(5, 1, values), options);
    testArrow(
        BaseVector::wrapInDictionary(
            nullptr, makeIndices(6, [](auto i) { return 5 - i; }), 6, values),
        options);
  }
  auto arrays = std::make_shared<ArrayVector>(
      pool(),
      ARRAY(CALENDAR_INTERVAL()),
      nullptr,
      2,
      makeIndices({0, 4}),
      makeIndices({2, 2}),
      values);
  testArrow(arrays);
}

TEST_F(CalendarIntervalInteropTest, arrowWireLayout) {
  auto input = makeFlatVector<int128_t>(
      {CalendarInterval(-3, 5, -7'201).pack()}, CALENDAR_INTERVAL());
  ArrowSchema schema{};
  ArrowArray data{};
  exportToArrow(input, schema);
  exportToArrow(input, data, pool());
  SCOPE_EXIT {
    schema.release(&schema);
    data.release(&data);
  };
  ASSERT_STREQ(schema.format, "tin");
  ASSERT_EQ(data.n_buffers, 2);
  int32_t months;
  int32_t days;
  int64_t nanos;
  const auto* raw = static_cast<const char*>(data.buffers[1]);
  memcpy(&months, raw, sizeof(months));
  memcpy(&days, raw + 4, sizeof(days));
  memcpy(&nanos, raw + 8, sizeof(nanos));
  EXPECT_EQ(months, -3);
  EXPECT_EQ(days, 5);
  EXPECT_EQ(nanos, -7'201'000);

  std::array<char, 16> external{};
  months = -7;
  days = 11;
  nanos = -9'123'000;
  memcpy(external.data(), &months, sizeof(months));
  memcpy(external.data() + 4, &days, sizeof(days));
  memcpy(external.data() + 8, &nanos, sizeof(nanos));
  const void* buffers[]{nullptr, external.data()};
  ArrowArray externalData{};
  externalData.length = 1;
  externalData.n_buffers = 2;
  externalData.buffers = buffers;
  externalData.release = [](ArrowArray*) {};
  const auto output = importFromArrowAsViewer(schema, externalData, pool());
  const auto interval = CalendarInterval::unpack(
      output->as<SimpleVector<int128_t>>()->valueAt(0));
  EXPECT_EQ(interval.months, -7);
  EXPECT_EQ(interval.days, 11);
  EXPECT_EQ(interval.microseconds, -9'123);
}

TEST_F(CalendarIntervalInteropTest, arrowRejectsLossyConversions) {
  for (const auto micros :
       {std::numeric_limits<int64_t>::max() / 1'000 + 1,
        std::numeric_limits<int64_t>::min() / 1'000 - 1}) {
    auto input = makeFlatVector<int128_t>(
        {CalendarInterval(1, 2, micros).pack()}, CALENDAR_INTERVAL());
    ArrowArray data{};
    VELOX_ASSERT_THROW(
        exportToArrow(input, data, pool()), "overflow Arrow nanoseconds");
    if (data.release) {
      data.release(&data);
    }
  }
  ArrowSchema schema{};
  schema.format = "tin";
  schema.release = [](ArrowSchema*) {};
  for (const int64_t nanos : {1, -1, 999, -999, 1'001, -1'001}) {
    auto value = CalendarInterval(1, 2, nanos).pack();
    const void* buffers[] = {nullptr, &value};
    ArrowArray data{};
    data.release = [](ArrowArray*) {};
    data.n_buffers = 2;
    data.buffers = buffers;
    data.length = 1;
    VELOX_ASSERT_THROW(
        importFromArrowAsViewer(schema, data, pool()),
        "lose CalendarInterval microsecond precision");
  }
  ArrowArray oversized{};
  oversized.release = [](ArrowArray*) {};
  oversized.length =
      static_cast<int64_t>(std::numeric_limits<vector_size_t>::max()) + 1;
  VELOX_ASSERT_THROW(
      importFromArrowAsViewer(schema, oversized, pool()),
      "Arrow array length exceeds the Velox vector size limit");
}

TEST_F(CalendarIntervalInteropTest, arrowSkipsNullPayloads) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(1, 2, 1'000'000).pack(),
       CalendarInterval(3, 4, std::numeric_limits<int64_t>::max()).pack(),
       CalendarInterval(5, 6, 3'000'000).pack()},
      CALENDAR_INTERVAL());
  auto parent = makeRowVector({values});
  parent->setNull(1, true);
  testArrow(parent);

  auto input = CalendarInterval(0, 0, 1).pack();
  const uint64_t nulls = 0;
  const void* buffers[] = {&nulls, &input};
  ArrowSchema schema{};
  schema.format = "tin";
  schema.release = [](ArrowSchema*) {};
  ArrowArray data{};
  data.release = [](ArrowArray*) {};
  data.n_buffers = 2;
  data.buffers = buffers;
  data.length = 1;
  data.null_count = 1;
  EXPECT_TRUE(importFromArrowAsViewer(schema, data, pool())->isNullAt(0));
}

TEST_F(CalendarIntervalInteropTest, arrowSkipsUnreachableExports) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 1).pack(),
       CalendarInterval(0, 0, std::numeric_limits<int64_t>::max()).pack(),
       CalendarInterval(0, 0, 2).pack()},
      CALENDAR_INTERVAL());
  auto dictionary =
      BaseVector::wrapInDictionary(nullptr, makeIndices({0, 1, 2}), 3, values);
  auto arrays = std::make_shared<ArrayVector>(
      pool(),
      ARRAY(CALENDAR_INTERVAL()),
      nullptr,
      2,
      makeIndices({0, 2}),
      makeIndices({1, 1}),
      dictionary);
  for (const bool flatten : {false, true}) {
    ArrowOptions options;
    options.flattenDictionary = flatten;
    options.flattenConstant = flatten;
    testArrow(arrays, options);
    auto parent = makeRowVector({BaseVector::wrapInConstant(3, 1, values)});
    for (vector_size_t i = 0; i < parent->size(); ++i) {
      parent->setNull(i, true);
    }
    testArrow(parent, options);
    parent->setNull(0, false);
    ArrowArray data{};
    VELOX_ASSERT_THROW(
        exportToArrow(parent, data, pool(), options),
        "overflow Arrow nanoseconds");
    if (data.release) {
      data.release(&data);
    }
  }
  testArrow(BaseVector::createNullConstant(CALENDAR_INTERVAL(), 3, pool()));
  testArrow(
      std::make_shared<FlatVector<int128_t>>(
          pool(),
          CALENDAR_INTERVAL(),
          allocateNulls(3, pool(), bits::kNull),
          3,
          nullptr,
          std::vector<BufferPtr>{}));

  auto selectedConstant = std::make_shared<ArrayVector>(
      pool(),
      ARRAY(CALENDAR_INTERVAL()),
      nullptr,
      2,
      makeIndices({0, 2}),
      makeIndices({1, 1}),
      BaseVector::wrapInConstant(3, 0, values));
  testArrow(selectedConstant);
  ArrowArray selected{};
  exportToArrow(selectedConstant, selected, pool());
  SCOPE_EXIT {
    selected.release(&selected);
  };
  ASSERT_EQ(selected.children[0]->n_children, 2);
  EXPECT_EQ(
      static_cast<const int32_t*>(
          selected.children[0]->children[0]->buffers[1])[0],
      2);

  auto empty = BaseVector::wrapInConstant(0, 1, values);
  ArrowArray data{};
  exportToArrow(empty, data, pool());
  SCOPE_EXIT {
    data.release(&data);
  };
  ASSERT_EQ(data.n_children, 2);
  EXPECT_EQ(data.children[0]->length, 0);
  EXPECT_EQ(data.children[1]->length, 0);
}

TEST_F(CalendarIntervalInteropTest, arrowImportSkipsMaskedChildren) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 1).pack(),
       CalendarInterval(0, 0, 2).pack(),
       CalendarInterval(0, 0, 3).pack()},
      CALENDAR_INTERVAL());
  const std::array<int128_t, 3> nanos{
      CalendarInterval(0, 0, 1).pack(),
      CalendarInterval(0, 0, 1).pack(),
      CalendarInterval(0, 0, 1).pack()};
  const void* intervalBuffers[]{nullptr, nanos.data()};
  for (const auto& child : std::vector<VectorPtr>{
           values,
           BaseVector::wrapInDictionary(
               nullptr, makeIndices({0, 1, 2}), 3, values),
           BaseVector::wrapInConstant(3, 0, values),
           makeArrayVector({0, 1, 2}, values),
           makeMapVector({0, 1, 2}, makeFlatVector<int32_t>({1, 2, 3}), values),
           makeRowVector({values}),
       }) {
    SCOPED_TRACE(child->toString());
    ArrowSchema childSchema{};
    ArrowArray childData{};
    exportToArrow(child, childSchema);
    exportToArrow(child, childData, pool());
    SCOPE_EXIT {
      if (childSchema.release) {
        childSchema.release(&childSchema);
      }
      if (childData.release) {
        childData.release(&childData);
      }
    };
    replaceArrowIntervalBuffers(childSchema, childData, intervalBuffers);

    ArrowSchema* schemas[]{&childSchema};
    ArrowSchema schema{};
    schema.format = "+s";
    schema.n_children = 1;
    schema.children = schemas;
    schema.release = [](ArrowSchema*) {};
    const uint64_t parentNulls = 0;
    const void* parentBuffers[]{&parentNulls};
    ArrowArray* children[]{&childData};
    ArrowArray data{};
    data.length = child->size();
    data.null_count = data.length;
    data.n_buffers = 1;
    data.buffers = parentBuffers;
    data.n_children = 1;
    data.children = children;
    data.release = [](ArrowArray*) {};
    auto output = importFromArrowAsViewer(schema, data, pool());
    EXPECT_EQ(output->getNullCount(), output->size());
    data.null_count = 0;
    VELOX_ASSERT_THROW(
        importFromArrowAsViewer(schema, data, pool()),
        "lose CalendarInterval microsecond precision");
    data.null_count = data.length;
    output = importFromArrowAsOwner(schema, data, pool());
    EXPECT_EQ(output->getNullCount(), output->size());
  }
}

TEST_F(CalendarIntervalInteropTest, arrowMaskedComplexConstantEncodings) {
  for (const auto& values : std::vector<VectorPtr>{
           makeFlatVector<int128_t>(
               {CalendarInterval(1, 2, std::numeric_limits<int64_t>::max())
                    .pack()},
               CALENDAR_INTERVAL()),
           makeFlatVector<int32_t>({123}),
       }) {
    auto encoded =
        BaseVector::wrapInDictionary(nullptr, makeIndices({0}), 1, values);
    auto arrays = makeArrayVector({0}, encoded);
    for (const vector_size_t size : {0, 2}) {
      auto constant = BaseVector::wrapInConstant(size, 0, arrays);
      auto parent = makeRowVector({constant});
      for (vector_size_t i = 0; i < size; ++i) {
        parent->setNull(i, true);
      }
      ArrowSchema schema{};
      ArrowArray data{};
      exportToArrow(parent, schema);
      exportToArrow(parent, data, pool());
      SCOPE_EXIT {
        if (schema.release) {
          schema.release(&schema);
        }
        if (data.release) {
          data.release(&data);
        }
      };
      const auto* listSchema = schema.children[0]->children[1];
      const auto* listData = data.children[0]->children[1];
      ASSERT_NE(listSchema->children[0]->dictionary, nullptr);
      ASSERT_NE(listData->children[0]->dictionary, nullptr);
      test::assertEqualVectors(
          parent, importFromArrowAsOwner(schema, data, pool()));
    }
  }
}

TEST_F(CalendarIntervalInteropTest, arrowImportSkipsUnusedDictionaryValues) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 1).pack(),
       CalendarInterval(0, 0, 2).pack(),
       CalendarInterval(0, 0, 3).pack()},
      CALENDAR_INTERVAL());
  auto input =
      BaseVector::wrapInDictionary(nullptr, makeIndices({0, 2}), 2, values);
  ArrowSchema schema{};
  ArrowArray data{};
  exportToArrow(input, schema);
  exportToArrow(input, data, pool());
  SCOPE_EXIT {
    if (schema.release) {
      schema.release(&schema);
    }
    if (data.release) {
      data.release(&data);
    }
  };
  const std::array<int128_t, 3> nanos{
      CalendarInterval(0, 0, 1'000).pack(),
      CalendarInterval(0, 0, 1).pack(),
      CalendarInterval(0, 0, 3'000).pack()};
  const void* buffers[]{nullptr, nanos.data()};
  replaceArrowIntervalBuffers(schema, data, buffers);
  test::assertEqualVectors(
      input, importFromArrowAsViewer(schema, data, pool()));
}

TEST_F(CalendarIntervalInteropTest, arrowImportsClippedRuns) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 1).pack()}, CALENDAR_INTERVAL());
  ArrowSchema schema{};
  ArrowArray data{};
  exportToArrow(BaseVector::wrapInConstant(3, 0, values), schema);
  exportToArrow(BaseVector::wrapInConstant(3, 0, values), data, pool());
  SCOPE_EXIT {
    if (schema.release) {
      schema.release(&schema);
    }
    if (data.release) {
      data.release(&data);
    }
  };
  const std::array<int32_t, 2> ends{1, 5};
  const void* runBuffers[]{nullptr, ends.data()};
  data.children[0]->length = 2;
  data.children[0]->buffers = runBuffers;
  const std::array<int128_t, 2> nanos{
      CalendarInterval(0, 0, 1'000).pack(),
      CalendarInterval(0, 0, 2'000).pack()};
  const void* valueBuffers[]{nullptr, nanos.data()};
  data.children[1]->length = 2;
  data.children[1]->buffers = valueBuffers;
  auto expected = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 1).pack(),
       CalendarInterval(0, 0, 2).pack(),
       CalendarInterval(0, 0, 2).pack()},
      CALENDAR_INTERVAL());
  test::assertEqualVectors(
      expected, importFromArrowAsViewer(schema, data, pool()));
  test::assertEqualVectors(
      expected, importFromArrowAsOwner(schema, data, pool()));
}

TEST_F(CalendarIntervalInteropTest, arrowRejectsInvalidMappings) {
  class TestSerde final : public ArrowHugeintSerde {
   public:
    TestSerde(TypePtr type, std::string_view format)
        : type_(std::move(type)), format_(format) {}

    TypePtr type() const override {
      return type_;
    }

    std::string_view format() const override {
      return format_;
    }

    int128_t toArrow(int128_t value) const override {
      return value;
    }

    int128_t fromArrow(int128_t value) const override {
      return value;
    }

   private:
    TypePtr type_;
    std::string_view format_;
  };
  for (const auto* format : {"l", "tiD", "d:38,0", ""}) {
    VELOX_ASSERT_THROW(
        registerArrowHugeintSerde(
            std::make_shared<TestSerde>(CALENDAR_INTERVAL(), format)),
        "Only the 16-byte Arrow MonthDayNano format is supported");
  }
  VELOX_ASSERT_THROW(
      registerArrowHugeintSerde(std::make_shared<TestSerde>(nullptr, "tin")),
      "Custom Arrow HUGEINT type must not be null");
  for (const auto& type : std::vector<TypePtr>{HUGEINT(), DECIMAL(38, 0)}) {
    VELOX_ASSERT_THROW(
        registerArrowHugeintSerde(std::make_shared<TestSerde>(type, "tin")),
        "");
  }
  registerCalendarIntervalArrow();
  testArrow(
      makeFlatVector<int128_t>(
          {CalendarInterval(1, 2, 3).pack()}, CALENDAR_INTERVAL()));
}

TEST_F(CalendarIntervalInteropTest, arrowRejectsSlicedRunEnds) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 5).pack()}, CALENDAR_INTERVAL());
  auto input = makeRowVector({BaseVector::wrapInConstant(2, 0, values)});
  input->setNull(0, true);
  ArrowSchema schema{};
  ArrowArray data{};
  exportToArrow(input, schema);
  exportToArrow(input, data, pool());
  SCOPE_EXIT {
    if (schema.release) {
      schema.release(&schema);
    }
    if (data.release) {
      data.release(&data);
    }
  };
  const std::array<int32_t, 2> ends{1, 2};
  const void* buffers[]{nullptr, ends.data()};
  auto* runs = data.children[0]->children[0];
  runs->offset = 1;
  runs->buffers = buffers;
  VELOX_ASSERT_THROW(
      importFromArrowAsViewer(schema, data, pool()),
      "Offsets are not supported during arrow conversion yet");
  VELOX_ASSERT_THROW(
      importFromArrowAsOwner(schema, data, pool()),
      "Offsets are not supported during arrow conversion yet");
}

TEST_F(CalendarIntervalInteropTest, makeIntervalAnsiConfiguration) {
  using functions::sparksql::MakeIntervalFunction;
  using functions::sparksql::SparkQueryConfig;
  for (const bool ansi : {false, true}) {
    MakeIntervalFunction<exec::VectorExec> function;
    core::QueryConfig config({
        {SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
         ansi ? "true" : "false"},
    });
    function.initialize({}, config);
    int128_t result;
    EXPECT_TRUE(function.call(result));
    EXPECT_EQ(result, CalendarInterval().pack());
    EXPECT_TRUE(function.call(result, 1, 2, 3, 4, 5, 6, int64_t{7'890'000}));
    EXPECT_EQ(result, CalendarInterval(14, 25, 18'367'890'000).pack());
    if (ansi) {
      VELOX_ASSERT_THROW(
          function.call(result, std::numeric_limits<int32_t>::max()),
          "Integer overflow in make_interval");
    } else {
      EXPECT_FALSE(function.call(result, std::numeric_limits<int32_t>::max()));
    }
  }
}
} // namespace
} // namespace facebook::velox
