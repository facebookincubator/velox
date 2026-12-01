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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/connectors/hive/iceberg/CudfIcebergFilterTransform.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/common/tests/utils/BatchMaker.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/type/Filter.h"
#include "velox/type/Subfield.h"
#include "velox/type/tests/SubfieldFiltersBuilder.h"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>

#include <array>
#include <limits>

using namespace facebook::velox;
using namespace facebook::velox::cudf_velox;
using namespace facebook::velox::exec::test;

namespace {

class SubfieldFilterAstTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    facebook::velox::filesystems::registerLocalFileSystem();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    OperatorTestBase::TearDown();
  }

  // Generate a single test vector
  RowVectorPtr makeTestVector(const RowTypePtr& rowType, int32_t rows = 100) {
    return std::dynamic_pointer_cast<RowVector>(
        facebook::velox::test::BatchMaker::createBatch(rowType, rows, *pool_));
  }

  // Execute filter comparison between Velox and cuDF using a pre-created AST.
  // 'tree' and 'scalars' must out-live the computation because they own the
  // expression nodes and literal scalars referenced by 'expr'.
  void testFilterExecution(
      const RowTypePtr& rowType,
      const std::string& columnName,
      const common::Filter& filter,
      const RowVectorPtr& vector,
      const cudf::ast::expression& expr,
      const SubfieldFilterDecimalTypes* decimalTypes = nullptr) {
    auto stream = cudf::get_default_stream();
    auto mr = cudf::get_current_device_resource_ref();

    {
      auto cudfTable = cudf_velox::with_arrow::toCudfTable(
          vector, pool_.get(), stream, cudf::get_current_device_resource_ref());
      ASSERT_NE(cudfTable, nullptr);

      if (decimalTypes != nullptr) {
        auto columns = cudfTable->release();
        for (const auto& [name, decimalType] : *decimalTypes) {
          const auto index = rowType->getChildIdx(name);
          const cudf::data_type storageType{decimalType.type};
          columns[index] = cudf::cast(
              columns[index]->view(),
              cudf::is_fixed_point(storageType)
                  ? cudf::data_type{decimalType.type, -decimalType.scale}
                  : storageType,
              stream,
              mr);
        }
        cudfTable = std::make_unique<cudf::table>(std::move(columns));
      }

      auto cudfResult =
          cudf::compute_column(cudfTable->view(), expr, stream, mr);

      ASSERT_NE(cudfResult, nullptr);
      EXPECT_EQ(cudfResult->type().id(), cudf::type_id::BOOL8);
      EXPECT_EQ(cudfResult->size(), vector->size())
          << "Result size mismatch for column: " << columnName;

      // Convert cuDF bool result back to Velox to compare element-wise.
      auto resultTable = std::make_unique<cudf::table>(
          std::vector<std::unique_ptr<cudf::column>>{});
      std::vector<std::unique_ptr<cudf::column>> cols;
      cols.emplace_back(
          std::move(const_cast<std::unique_ptr<cudf::column>&>(cudfResult)));
      resultTable = std::make_unique<cudf::table>(std::move(cols));

      auto veloxBoolRow = cudf_velox::with_arrow::toVeloxColumn(
          resultTable->view(),
          pool_.get(),
          "cmp_",
          stream,
          cudf::get_current_device_resource_ref());
      auto boolVector = veloxBoolRow->childAt(0)->asFlatVector<bool>();
      boolVector->loadedVector();

      // Compare with Velox filter evaluation.
      auto inputFieldIdx = rowType->getChildIdx(columnName);
      auto fieldVec = vector->childAt(inputFieldIdx);

      for (int i = 0; i < vector->size(); ++i) {
        if (fieldVec->isNullAt(i)) {
          EXPECT_EQ(
              filter.testNull(),
              !boolVector->isNullAt(i) && boolVector->valueAt(i))
              << "Null mismatch at row " << i;
          continue;
        }

        bool veloxExpected = false;
        switch (fieldVec->typeKind()) {
          case TypeKind::BIGINT: {
            auto v = fieldVec->asFlatVector<int64_t>()->valueAt(i);
            veloxExpected = filter.testInt64(v);
            break;
          }
          case TypeKind::INTEGER: {
            auto v = fieldVec->asFlatVector<int32_t>()->valueAt(i);
            veloxExpected = filter.testInt64(static_cast<int64_t>(v));
            break;
          }
          case TypeKind::SMALLINT: {
            auto v = fieldVec->asFlatVector<int16_t>()->valueAt(i);
            veloxExpected = filter.testInt64(static_cast<int64_t>(v));
            break;
          }
          case TypeKind::TINYINT: {
            auto v = fieldVec->asFlatVector<int8_t>()->valueAt(i);
            veloxExpected = filter.testInt64(static_cast<int64_t>(v));
            break;
          }
          case TypeKind::DOUBLE: {
            auto v = fieldVec->asFlatVector<double>()->valueAt(i);
            veloxExpected = filter.testDouble(v);
            break;
          }
          case TypeKind::REAL: {
            auto v = fieldVec->asFlatVector<float>()->valueAt(i);
            veloxExpected = filter.testFloat(v);
            break;
          }
          case TypeKind::BOOLEAN: {
            auto v = fieldVec->asFlatVector<bool>()->valueAt(i);
            veloxExpected = filter.testBool(v);
            break;
          }
          case TypeKind::HUGEINT: {
            auto v = fieldVec->asFlatVector<int128_t>()->valueAt(i);
            veloxExpected = filter.testInt128(v);
            break;
          }
          case TypeKind::VARCHAR: {
            auto sv = fieldVec->asFlatVector<StringView>()->valueAt(i);
            veloxExpected = filter.testBytes(sv.data(), sv.size());
            break;
          }
          case TypeKind::TIMESTAMP: {
            auto v = fieldVec->asFlatVector<Timestamp>()->valueAt(i);
            veloxExpected = filter.testTimestamp(v);
            break;
          }
          default:
            veloxExpected = true;
        }
        bool cudfGot = !boolVector->isNullAt(i) && boolVector->valueAt(i);
        EXPECT_EQ(veloxExpected, cudfGot)
            << "Mismatch at row " << i << " for " << columnName;
      }
    }
  }

  void assertPhysicalFilter(
      const RowVectorPtr& vector,
      const common::Filter& filter,
      cudf::type_id physicalType,
      std::optional<int32_t> fileScale = std::nullopt) {
    SCOPED_TRACE(filter.toString());
    const auto& rowType = vector->rowType();
    const auto& name = rowType->nameOf(0);
    const common::Subfield subfield(name);
    const auto [_, logicalScale] =
        getDecimalPrecisionScale(*rowType->childAt(0));
    const auto physicalScale = fileScale.value_or(logicalScale);
    const SubfieldFilterDecimalTypes decimalTypes{
        {name, {physicalType, physicalScale}}};
    cudf::ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;
    const auto& expr = createAstFromSubfieldFilter(
        subfield,
        filter,
        tree,
        scalars,
        rowType,
        {.decimalTypes = &decimalTypes});
    for (const auto& scalar : scalars) {
      EXPECT_EQ(scalar->type().id(), physicalType);
      if (cudf::is_fixed_point(cudf::data_type{physicalType})) {
        EXPECT_EQ(scalar->type().scale(), numeric::scale_type{-physicalScale});
      }
    }
    testFilterExecution(rowType, name, filter, vector, expr, &decimalTypes);
  }

  void assertFilterMatchesVelox(
      const RowVectorPtr& vector,
      const common::Filter& filter) {
    SCOPED_TRACE(filter.toString());
    const auto& rowType = vector->rowType();
    const auto& name = rowType->nameOf(0);
    cudf::ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;
    const common::Subfield subfield(name);
    const auto& expr =
        createAstFromSubfieldFilter(subfield, filter, tree, scalars, rowType);
    testFilterExecution(rowType, name, filter, vector, expr);
  }

  // Checks that 'filter' on c0 read as timestamp 'unit' converts to a
  // predicate applying 'valueOp', under the null check of a null-allowing
  // filter, with 'numScalars' literals, and matches Filter::testTimestamp().
  void assertTimestampFilterShape(
      const common::Filter& filter,
      cudf::type_id unit,
      cudf::ast::ast_operator valueOp,
      std::optional<size_t> numScalars) {
    using Op = cudf::ast::ast_operator;
    SCOPED_TRACE(
        fmt::format("{} as {}", filter.toString(), static_cast<int32_t>(unit)));
    auto& config = CudfConfig::getInstance();
    const auto originalUnit = config.timestampUnit;
    SCOPE_EXIT {
      config.timestampUnit = originalUnit;
    };
    // The column is built in, and holds whole ticks of, 'unit'.
    config.timestampUnit = unit;
    const auto rowType = ROW({"c0"}, {TIMESTAMP()});
    const auto vector = makeRowVector(
        {"c0"},
        {makeNullableFlatVector<Timestamp>(
            {Timestamp(-2, 0),
             Timestamp(-1, 0),
             Timestamp(0, 0),
             Timestamp(1, 0),
             Timestamp(2, 0),
             Timestamp(
                 -1,
                 unit == cudf::type_id::TIMESTAMP_NANOSECONDS ? 1 : 1'000'000),
             std::nullopt})});
    const common::Subfield subfield("c0");
    cudf::ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;
    const auto& expr = createAstFromSubfieldFilter(
        subfield, filter, tree, scalars, rowType, {.timestampType = unit});
    const auto* root = dynamic_cast<const cudf::ast::operation*>(&expr);
    ASSERT_NE(root, nullptr);
    if (filter.testNull()) {
      ASSERT_EQ(root->get_operator(), Op::NULL_LOGICAL_OR);
      root = dynamic_cast<const cudf::ast::operation*>(
          &root->get_operands()[1].get());
      ASSERT_NE(root, nullptr);
    }
    EXPECT_EQ(root->get_operator(), valueOp);
    if (valueOp == Op::NOT) {
      const auto* operand = dynamic_cast<const cudf::ast::operation*>(
          &root->get_operands()[0].get());
      ASSERT_NE(operand, nullptr);
      EXPECT_EQ(operand->get_operator(), Op::IS_NULL);
    }
    if (numScalars) {
      EXPECT_EQ(scalars.size(), *numScalars);
    }
    testFilterExecution(rowType, "c0", filter, vector, expr);
  }
};

// Basic AST generation tests
TEST_F(SubfieldFilterAstTest, int32RangeInclusive) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, INTEGER()}});
  auto filter =
      std::make_unique<common::BigintRange>(10, 20, /*nullAllowed*/ false);

  // AST validation
  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
  ASSERT_GT(tree.size(), 0UL) << "No expressions created for test";
  EXPECT_LE(scalars.size(), 2UL) << "Too many scalars for range filter";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, nullAllowed) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, BIGINT()}});
  auto vector = makeRowVector(
      {columnName},
      {makeNullableFlatVector<int64_t>({std::nullopt, 10, 15, 20, 30})});

  std::vector<std::unique_ptr<common::Filter>> filters;
  filters.push_back(
      std::make_unique<common::BigintRange>(10, 20, /*nullAllowed*/ true));
  filters.push_back(
      common::createBigintValues(
          std::vector<int64_t>{10, 20}, /*nullAllowed*/ true));
  filters.push_back(
      std::make_unique<common::NegatedBigintRange>(
          10, 20, /*nullAllowed*/ true));

  std::vector<std::unique_ptr<common::BigintRange>> ranges;
  ranges.push_back(
      std::make_unique<common::BigintRange>(10, 12, /*nullAllowed*/ false));
  ranges.push_back(
      std::make_unique<common::BigintRange>(18, 20, /*nullAllowed*/ false));
  filters.push_back(
      std::make_unique<common::BigintMultiRange>(
          std::move(ranges), /*nullAllowed*/ true));

  for (const auto& filter : filters) {
    common::Subfield subfield(columnName);
    cudf::ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;
    const auto& expr =
        createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
    testFilterExecution(rowType, columnName, *filter, vector, expr);
  }
}

TEST_F(SubfieldFilterAstTest, nonDecimalFiltersPreserveNulls) {
  auto integers = makeRowVector(
      {makeNullableFlatVector<int32_t>({std::nullopt, -1, 0, 1})});
  auto booleans = makeRowVector(
      {makeNullableFlatVector<bool>({std::nullopt, true, false})});
  auto strings = makeRowVector(
      {makeNullableFlatVector<std::string>({std::nullopt, "a", "b", "c"})});
  auto doubles =
      makeRowVector({makeNullableFlatVector<double>({std::nullopt, -1, 0, 1})});
  for (const bool nullAllowed : {false, true}) {
    assertFilterMatchesVelox(integers, common::BigintRange(0, 1, nullAllowed));
    assertFilterMatchesVelox(booleans, common::BoolValue(true, nullAllowed));
    assertFilterMatchesVelox(
        strings, common::BytesValues({"a", "c"}, nullAllowed));
    assertFilterMatchesVelox(
        strings, common::NegatedBytesValues({"a", "c"}, nullAllowed));
    assertFilterMatchesVelox(
        strings,
        common::BytesRange("b", false, false, "c", false, false, nullAllowed));
    std::vector<std::unique_ptr<common::Filter>> ranges;
    ranges.push_back(
        std::make_unique<common::DoubleRange>(
            -1, false, false, -1, false, false, !nullAllowed));
    ranges.push_back(
        std::make_unique<common::DoubleRange>(
            1, false, false, 1, false, false, !nullAllowed));
    assertFilterMatchesVelox(
        doubles, common::MultiRange(std::move(ranges), nullAllowed));
  }
  assertFilterMatchesVelox(integers, common::IsNull());
  assertFilterMatchesVelox(integers, common::IsNotNull());
}

TEST_F(SubfieldFilterAstTest, doubleRange) {
  const std::string columnName = "c1";
  auto rowType = ROW({{columnName, DOUBLE()}});
  auto filter = std::make_unique<common::DoubleRange>(
      0.1, false, false, 10.5, false, false, /*nullAllowed*/ false);

  // AST validation
  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
  ASSERT_GT(tree.size(), 0UL) << "No expressions created for test";
  EXPECT_LE(scalars.size(), 2UL) << "Too many scalars for float range";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, stringInList) {
  const std::string columnName = "c2";
  auto rowType = ROW({{columnName, VARCHAR()}});
  // Manually construct a VARCHAR column so IN-list values are guaranteed.
  auto strings = makeFlatVector<std::string>(std::vector<std::string>{
      "alpha", "zeta", "beta", "omega", "alpha", "beta"});
  auto vec = makeRowVector({columnName}, {strings});
  std::vector<std::string> stringVals = {"alpha", "beta"};
  auto filter =
      std::make_unique<common::BytesValues>(stringVals, /*nullAllowed*/ false);

  // AST validation
  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
  ASSERT_GT(tree.size(), 0UL) << "No expressions created for test";
  EXPECT_EQ(scalars.size(), stringVals.size())
      << "Scalar count mismatch for string IN list";

  // Execution validation
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, stringNotInList) {
  const std::string columnName = "c2";
  auto rowType = ROW({{columnName, VARCHAR()}});
  // Manually construct a VARCHAR column and a NOT IN list.
  auto strings = makeFlatVector<std::string>(std::vector<std::string>{
      "alpha", "beta", "gamma", "delta", "alpha", "epsilon"});
  auto vec = makeRowVector({columnName}, {strings});
  std::vector<std::string> stringVals = {"alpha", "beta"};
  auto filter = std::make_unique<common::NegatedBytesValues>(
      stringVals, /*nullAllowed*/ false);

  // AST validation
  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
  ASSERT_GT(tree.size(), 0UL) << "No expressions created for test";
  EXPECT_EQ(scalars.size(), stringVals.size())
      << "Scalar count mismatch for string NOT IN list";

  // Execution validation
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, stringRange) {
  const std::string columnName = "c2";
  auto rowType = ROW({{columnName, VARCHAR()}});
  auto filter = std::make_unique<common::BytesRange>(
      "apple",
      /*lowerUnbounded*/ false,
      /*lowerExclusive*/ false,
      "orange",
      /*upperUnbounded*/ false,
      /*upperExclusive*/ false,
      /*nullAllowed*/ false);

  // AST validation
  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
  ASSERT_GT(tree.size(), 0UL) << "No expressions created for test";
  EXPECT_LE(scalars.size(), 2UL) << "Too many scalars for string range";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Single value string range test
TEST_F(SubfieldFilterAstTest, stringRangeSingleValue) {
  const std::string columnName = "c2";
  auto rowType = ROW({{columnName, VARCHAR()}});

  // Define a single-value range where lower == upper.
  auto filter = std::make_unique<common::BytesRange>(
      "banana",
      /*lowerUnbounded*/ false,
      /*lowerExclusive*/ false,
      "banana",
      /*upperUnbounded*/ false,
      /*upperExclusive*/ false,
      /*nullAllowed*/ false);

  // AST validation
  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  // Single value range should create exactly one scalar for equality
  EXPECT_EQ(scalars.size(), 1UL)
      << "Single value range should create 1 scalar for equality";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, boolValue) {
  const std::string columnName = "flag";
  auto rowType = ROW({{columnName, BOOLEAN()}});
  auto filter =
      std::make_unique<common::BoolValue>(true, /*nullAllowed*/ false);

  // AST validation
  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
  ASSERT_GT(tree.size(), 0UL) << "No expressions created for test";
  EXPECT_LE(scalars.size(), 1UL) << "Too many scalars for bool value";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Single value range tests
TEST_F(SubfieldFilterAstTest, bigintRangeSingleValue) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, BIGINT()}});
  auto filter =
      std::make_unique<common::BigintRange>(42, 42, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  // Single value range should create 1 scalar for equality comparison (c0 = 42)
  EXPECT_EQ(scalars.size(), 1UL)
      << "Single value range should create 1 scalar for equality";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, int32SingleValue) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, INTEGER()}}); // 32-bit int
  auto filter =
      std::make_unique<common::BigintRange>(100, 100, /*nullAllowed*/ false);

  common::Subfield subfield("c0");
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  EXPECT_EQ(scalars.size(), 1UL)
      << "Single value on int32 should create 1 scalar for equality";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Single value that is outside the column's type range.
// For an INT32 column, pick a 64-bit value greater than INT32_MAX.
TEST_F(SubfieldFilterAstTest, int32SingleValueOutOfRange) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, INTEGER()}}); // 32-bit int column

  // Value well above INT32_MAX.
  int64_t outOfRangeValue =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1000;

  auto filter = std::make_unique<common::BigintRange>(
      outOfRangeValue, outOfRangeValue, /*nullAllowed*/ false);

  // Build AST once.
  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL)
      << "No expressions created for out-of-range single value test";
  EXPECT_EQ(scalars.size(), 0UL)
      << "Single value on int32 should create no scalars for out-of-range";

  // Execution validation – compare Velox filter vs cuDF AST results.
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Single value at the exact type boundary (INT32_MAX on INTEGER column).
// The value is representable so the filter should match.
TEST_F(SubfieldFilterAstTest, int32SingleValueAtMax) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, INTEGER()}});
  const int64_t value = std::numeric_limits<int32_t>::max();
  auto filter = std::make_unique<common::BigintRange>(
      value, value, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  EXPECT_EQ(scalars.size(), 1UL)
      << "Single value at INT32_MAX should create 1 scalar for equality";

  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Single value at the exact type boundary (INT32_MIN on INTEGER column).
TEST_F(SubfieldFilterAstTest, int32SingleValueAtMin) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, INTEGER()}});
  const int64_t value = std::numeric_limits<int32_t>::min();
  auto filter = std::make_unique<common::BigintRange>(
      value, value, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  EXPECT_EQ(scalars.size(), 1UL)
      << "Single value at INT32_MIN should create 1 scalar for equality";

  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Single value at TINYINT boundary (127 on TINYINT column).
TEST_F(SubfieldFilterAstTest, tinyIntSingleValueAtMax) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, TINYINT()}});
  const int64_t value = std::numeric_limits<int8_t>::max();
  auto filter = std::make_unique<common::BigintRange>(
      value, value, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  EXPECT_EQ(scalars.size(), 1UL)
      << "Single value at INT8_MAX should create 1 scalar for equality";

  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Type boundary tests
TEST_F(SubfieldFilterAstTest, integerOverflowBounds) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, INTEGER()}}); // 32-bit int
  auto filter = std::make_unique<common::BigintRange>(
      std::numeric_limits<int64_t>::min(),
      std::numeric_limits<int64_t>::max(),
      /*nullAllowed*/ false);

  common::Subfield subfield("c0");
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  // Should have created no scalars since both bounds are beyond int32 range
  EXPECT_EQ(scalars.size(), 0UL)
      << "Should skip both bounds for full-range int32 filter";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, partialBoundsOutsideTypeRange) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, INTEGER()}}); // 32-bit int
  auto filter = std::make_unique<common::BigintRange>(
      std::numeric_limits<int64_t>::min(), 1000, /*nullAllowed*/ false);

  common::Subfield subfield("c0");
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  // Should create 1 scalar (upper bound), lower bound should be skipped
  EXPECT_EQ(scalars.size(), 1UL)
      << "Should create only upper bound scalar when lower is out of range";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, smallIntTypeBounds) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, SMALLINT()}}); // 16-bit int
  auto filter = std::make_unique<common::BigintRange>(
      -100000, 100000, /*nullAllowed*/ false);

  common::Subfield subfield("c0");
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  // Should skip both bounds since they exceed int16 range (-32768 to 32767)
  EXPECT_EQ(scalars.size(), 0UL)
      << "Should skip both bounds for range exceeding int16 limits";

  // Execution validation
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, detectsDecimalFilters) {
  const auto rowType = ROW({{"integer", BIGINT()}, {"decimal", DECIMAL(7, 2)}});
  auto filters =
      common::test::SubfieldFiltersBuilder()
          .add("integer", std::make_unique<common::BigintRange>(0, 1, false))
          .build();
  EXPECT_FALSE(hasDecimalSubfieldFilter(filters, rowType));

  filters =
      common::test::SubfieldFiltersBuilder()
          .add("integer", std::make_unique<common::BigintRange>(0, 1, false))
          .add("decimal", std::make_unique<common::BigintRange>(0, 100, false))
          .build();
  EXPECT_TRUE(hasDecimalSubfieldFilter(filters, rowType));
}

TEST_F(SubfieldFilterAstTest, detectsTimestampFilters) {
  const auto rowType = ROW({{"integer", BIGINT()}, {"timestamp", TIMESTAMP()}});
  auto filters =
      common::test::SubfieldFiltersBuilder()
          .add("integer", std::make_unique<common::BigintRange>(0, 1, false))
          .add("timestamp", std::make_unique<common::IsNotNull>())
          .build();
  EXPECT_FALSE(hasTimestampSubfieldFilter(filters, rowType));

  filters = common::test::SubfieldFiltersBuilder()
                .add("timestamp", common::Filter::greaterThan(Timestamp(0, 0)))
                .build();
  EXPECT_TRUE(hasTimestampSubfieldFilter(filters, rowType));

  std::vector<std::unique_ptr<common::Filter>> ranges;
  ranges.push_back(common::Filter::lessThan(Timestamp(0, 0)));
  ranges.push_back(common::Filter::greaterThan(Timestamp(0, 0)));
  filters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "timestamp",
              std::make_unique<common::MultiRange>(std::move(ranges), false))
          .build();
  EXPECT_TRUE(hasTimestampSubfieldFilter(filters, rowType));
}

TEST_F(SubfieldFilterAstTest, physicalPushdownAndLogicalDeferredDecimals) {
  namespace iceberg = cudf_velox::connector::hive::iceberg;
  using Op = cudf::ast::ast_operator;
  const auto rowType = ROW({{"injected", BOOLEAN()}, {"price", DECIMAL(7, 2)}});
  const common::Subfield subfield("price");
  const common::BigintRange negative(-500, -500, false);
  const common::BigintRange positive(100, 100, false);
  const SubfieldFilterDecimalTypes decimalTypes{
      {"price", {cudf::type_id::DECIMAL32, 2}}};
  cudf::ast::tree physicalTree;
  cudf::ast::tree logicalTree;
  std::vector<std::unique_ptr<cudf::scalar>> physicalScalars;
  std::vector<std::unique_ptr<cudf::scalar>> logicalScalars;
  auto build = [&](cudf::ast::tree& tree,
                   std::vector<std::unique_ptr<cudf::scalar>>& scalars,
                   const SubfieldFilterDecimalTypes* types)
      -> const cudf::ast::expression& {
    const auto& injected = tree.push(cudf::ast::column_reference{0});
    const auto& lhs = createAstFromSubfieldFilter(
        subfield, negative, tree, scalars, rowType, {.decimalTypes = types});
    const auto& rhs = createAstFromSubfieldFilter(
        subfield, positive, tree, scalars, rowType, {.decimalTypes = types});
    const auto& conjunction =
        tree.push(cudf::ast::operation{Op::NULL_LOGICAL_AND, injected, lhs});
    return tree.push(
        cudf::ast::operation{Op::NULL_LOGICAL_OR, conjunction, rhs});
  };
  // An undecided injected predicate relaxes pushdown to price IN (-500, 100).
  // The full predicate must still run at logical width on the assembled table.
  const auto& physical = build(physicalTree, physicalScalars, &decimalTypes);
  const auto& logical = build(logicalTree, logicalScalars, nullptr);
  const std::array<cudf::size_type, 1> injectedIndices{0};
  const std::array folds{iceberg::ConstantFilterFold::kUnknown};
  auto pushed = iceberg::transformFilterForInjectedColumns(
      physical, injectedIndices, folds);
  auto deferred = iceberg::transformFilterForInjectedColumns(
      logical, injectedIndices, folds);
  ASSERT_NE(pushed.pushedExpr, nullptr);
  ASSERT_NE(deferred.deferredExpr, nullptr);
  EXPECT_TRUE(pushed.requiresSplitSpecificDecimalTypes);
  const auto fileRows = makeNamedRowVector(
      "price",
      makeNullableFlatVector<int64_t>(
          {-500, 100, 200, std::nullopt}, DECIMAL(7, 2)));
  const auto accepted = common::createBigintValues({-500, 100}, false);
  testFilterExecution(
      fileRows->rowType(),
      "price",
      *accepted,
      fileRows,
      *pushed.pushedExpr,
      &decimalTypes);

  const auto assembled = makeRowVector(
      {"injected", "price"},
      {makeFlatVector<bool>({false, false, false, false}),
       fileRows->childAt(0)});
  // With the injected predicate false, only price = 100 survives.
  testFilterExecution(
      rowType, "price", positive, assembled, *deferred.deferredExpr);
}

TEST_F(SubfieldFilterAstTest, decimalFileScale) {
  const auto vector = makeRowVector({makeFlatVector<int64_t>(
      {-12400, -12300, 12300, 12400, 3000000000}, DECIMAL(12, 4))});
  auto check = [&](const common::Filter& filter) {
    assertPhysicalFilter(vector, filter, cudf::type_id::DECIMAL32, 2);
  };

  check(common::BigintRange(3000000000, 3000000000, false));
  check(common::BigintRange(12300, 12300, false));
  check(common::BigintRange(12345, 12345, false));
  check(common::BigintRange(12345, 3000000000, false));
  check(common::BigintRange(-12345, 12345, false));
  check(common::BigintRange(-3000000000, -12345, false));
  check(common::NegatedBigintRange(-12345, 12345, false));
  check(
      common::BigintValuesUsingHashTable(12300, 12345, {12300, 12345}, false));
}

TEST_F(SubfieldFilterAstTest, decimalFileScaleExpansion) {
  const auto vector = makeRowVector(
      {makeFlatVector<int64_t>({-30000000, 123, 30000000}, DECIMAL(9, 2))});
  auto check = [&](const common::Filter& filter) {
    assertPhysicalFilter(vector, filter, cudf::type_id::DECIMAL64, 4);
  };

  check(common::BigintRange(30000000, 30000000, false));
  check(common::BigintRange(-30000000, 30000000, false));
  check(
      common::BigintValuesUsingHashTable(
          123, 30000000, {123, 30000000}, false));

  const auto decimal32Vector =
      makeRowVector({makeFlatVector<int64_t>({-123, 0, 123}, DECIMAL(9, 2))});
  assertPhysicalFilter(
      decimal32Vector,
      common::BigintRange(30000000, 30000000, false),
      cudf::type_id::DECIMAL32,
      4);
}

TEST_F(SubfieldFilterAstTest, decimalRawIntegerStorage) {
  const auto vector = makeRowVector({makeFlatVector<int64_t>(
      {-30000, -20000, -10000, 0, 10000, 20000, 30000}, DECIMAL(10, 4))});
  auto check = [&](const common::Filter& filter, cudf::type_id type) {
    assertPhysicalFilter(vector, filter, type, 0);
  };

  for (const auto type : {cudf::type_id::INT32, cudf::type_id::INT64}) {
    check(common::BigintRange(10000, 10000, false), type);
    check(common::BigintRange(12500, 12500, false), type);
    check(common::BigintRange(-12500, 12500, false), type);
    check(common::NegatedBigintRange(-12500, 12500, false), type);
    check(
        common::BigintValuesUsingHashTable(10000, 12500, {10000, 12500}, false),
        type);
  }

  const auto decimal32Vector =
      makeRowVector({makeFlatVector<int64_t>({-1, 0, 1}, DECIMAL(10, 0))});
  assertPhysicalFilter(
      decimal32Vector,
      common::BigintRange(3000000000, 3000000000, false),
      cudf::type_id::INT32,
      0);

  const auto narrowVector =
      makeRowVector({makeFlatVector<int64_t>({-100, 0, 100}, DECIMAL(10, 0))});
  for (const auto type :
       {cudf::type_id::INT8,
        cudf::type_id::INT16,
        cudf::type_id::UINT8,
        cudf::type_id::UINT16,
        cudf::type_id::UINT32,
        cudf::type_id::UINT64}) {
    const auto value =
        type == cudf::type_id::INT8 || type == cudf::type_id::INT16 ? -100
                                                                    : 100;
    assertPhysicalFilter(
        narrowVector, common::BigintRange(value, value, false), type, 0);
  }
}

TEST_F(SubfieldFilterAstTest, decimalPhysicalWidths) {
  const auto vector = makeRowVector({makeNullableFlatVector<int64_t>(
      {std::nullopt, -500, 0, 100, 200}, DECIMAL(7, 2))});
  const common::BigintRange filter(-500, 100, true);
  for (const auto physicalType :
       {cudf::type_id::DECIMAL32,
        cudf::type_id::DECIMAL64,
        cudf::type_id::DECIMAL128}) {
    assertPhysicalFilter(vector, filter, physicalType);
  }
  const common::Subfield subfield("c0");
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto rowType = vector->rowType();
  const auto& expr =
      createAstFromSubfieldFilter(subfield, filter, tree, scalars, rowType);
  for (const auto& scalar : scalars) {
    EXPECT_EQ(scalar->type().id(), cudf::type_id::DECIMAL64);
  }
  testFilterExecution(rowType, "c0", filter, vector, expr);
}

TEST_F(SubfieldFilterAstTest, decimal128RescaledLiteralsPreservePrecision) {
  constexpr int64_t kValue = 100'000'000'000'000'000;
  const auto vector = makeRowVector(
      {makeFlatVector<int64_t>({kValue, kValue + 1}, DECIMAL(18, 0))});
  auto check = [&](const common::Filter& filter) {
    assertPhysicalFilter(
        vector, filter, cudf::type_id::DECIMAL128, /*fileScale=*/2);
  };

  check(common::BigintRange(kValue, kValue, false));
  check(
      common::BigintValuesUsingHashTable(
          kValue, kValue + 1, {kValue, kValue + 1}, false));
  check(
      common::BigintValuesUsingBitmask(
          kValue, kValue + 1, {kValue, kValue + 1}, false));
}

TEST_F(SubfieldFilterAstTest, decimal32FiltersPreserveNulls) {
  auto vector = makeRowVector({makeNullableFlatVector<int64_t>(
      {std::nullopt, -500, 0, 100, 200}, DECIMAL(12, 2))});
  const int64_t aboveInt32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
  const int64_t belowInt32 =
      static_cast<int64_t>(std::numeric_limits<int32_t>::min()) - 1;

  for (const bool nullAllowed : {false, true}) {
    auto check = [&](const common::Filter& filter) {
      assertPhysicalFilter(vector, filter, cudf::type_id::DECIMAL32);
    };
    check(common::BigintRange(-500, -500, nullAllowed));
    check(common::BigintRange(-500, 100, nullAllowed));
    check(common::BigintRange(belowInt32, aboveInt32, nullAllowed));
    check(common::BigintRange(belowInt32, 100, nullAllowed));
    check(common::BigintRange(-500, aboveInt32, nullAllowed));
    check(common::BigintRange(aboveInt32, aboveInt32, nullAllowed));
    check(common::BigintRange(aboveInt32, aboveInt32 + 2, nullAllowed));
    check(common::BigintRange(belowInt32 - 2, belowInt32, nullAllowed));
    check(
        common::BigintValuesUsingBitmask(
            aboveInt32,
            aboveInt32 + 2,
            {aboveInt32, aboveInt32 + 2},
            nullAllowed));
    check(
        common::BigintValuesUsingHashTable(
            belowInt32, aboveInt32, {belowInt32, aboveInt32}, nullAllowed));
    check(
        common::BigintValuesUsingHashTable(
            -500, aboveInt32, {-500, aboveInt32}, nullAllowed));
    check(common::NegatedBigintRange(-500, 100, nullAllowed));
    check(common::NegatedBigintRange(aboveInt32, aboveInt32 + 2, nullAllowed));

    // The parent, rather than its component ranges, controls null acceptance.
    std::vector<std::unique_ptr<common::BigintRange>> ranges;
    ranges.push_back(
        std::make_unique<common::BigintRange>(-500, -100, !nullAllowed));
    ranges.push_back(
        std::make_unique<common::BigintRange>(100, 200, !nullAllowed));
    check(common::BigintMultiRange(std::move(ranges), nullAllowed));
  }
}

TEST_F(SubfieldFilterAstTest, longDecimalFiltersPreserveNulls) {
  auto vector = makeRowVector({makeNullableFlatVector<int128_t>(
      {std::nullopt, -500, 0, 100, 200}, DECIMAL(20, 0))});
  const auto aboveInt64 =
      static_cast<int128_t>(std::numeric_limits<int64_t>::max()) + 1;
  for (const bool nullAllowed : {false, true}) {
    auto check = [&](const common::Filter& filter) {
      assertPhysicalFilter(vector, filter, cudf::type_id::DECIMAL64);
    };
    check(common::HugeintRange(-500, 100, nullAllowed));
    check(common::HugeintRange(-500, aboveInt64, nullAllowed));
    check(common::HugeintRange(-aboveInt64 - 1, 100, nullAllowed));
    check(common::HugeintRange(aboveInt64, aboveInt64 + 2, nullAllowed));
    check(
        common::HugeintValuesUsingHashTable(
            aboveInt64,
            aboveInt64 + 2,
            {aboveInt64, aboveInt64 + 2},
            nullAllowed));
    check(
        common::HugeintValuesUsingHashTable(
            -500, aboveInt64, {-500, aboveInt64}, nullAllowed));
  }
}

TEST_F(SubfieldFilterAstTest, decimalRange) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, DECIMAL(20, 2)}});
  // Range [1.23, 4.56] encoded as unscaled integer values.
  auto filter = std::make_unique<common::HugeintRange>(
      int128_t{123}, int128_t{456}, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, decimalInList) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, DECIMAL(20, 2)}});
  // Values [1.23, 4.56] encoded as unscaled integer values.
  std::vector<int128_t> values = {int128_t{123}, int128_t{456}};
  auto filter = common::createHugeintValues(values, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);
  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, emptyInListHandling) {
  auto rowType = ROW({{"c0", BIGINT()}});
  std::vector<int64_t> emptyVals = {};

  // Empty IN list should throw or handle gracefully
  // Note: This test checks that we handle the edge case appropriately
  EXPECT_THROW(
      {
        auto filter = std::make_unique<common::BigintValuesUsingBitmask>(
            0, 1, emptyVals, /*nullAllowed*/ false);
        common::Subfield subfield("c0");
        cudf::ast::tree tree;
        std::vector<std::unique_ptr<cudf::scalar>> scalars;
        createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
      },
      VeloxException);
}

TEST_F(SubfieldFilterAstTest, multipleSubfieldFilters) {
  // Schema with multiple columns to filter on.
  auto rowType = ROW({
      {"c0", INTEGER()},
      {"c1", DOUBLE()},
      {"c2", VARCHAR()},
      {"flag", BOOLEAN()},
  });

  // Build multiple filters across columns.
  common::SubfieldFilters filters;
  filters.emplace(
      common::Subfield("c0"),
      std::make_shared<common::BigintRange>(10, 20, /*nullAllowed*/ false));
  filters.emplace(
      common::Subfield("c1"),
      std::make_shared<common::DoubleRange>(
          0.1, false, false, 10.5, false, false, /*nullAllowed*/ false));
  filters.emplace(
      common::Subfield("c2"),
      std::make_shared<common::NegatedBytesValues>(
          std::vector<std::string>{"apple", "cherry"},
          /*nullAllowed*/ false));
  filters.emplace(
      common::Subfield("flag"),
      std::make_shared<common::BoolValue>(true, /*nullAllowed*/ false));

  // Build AST for combined filters.
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  auto const& combinedExpr =
      createAstFromSubfieldFilters(filters, tree, scalars, rowType);
  ASSERT_GT(tree.size(), 0UL) << "No expressions created for combined filters";
  // Expect number of scalars to equal the sum of scalars used by each filter.
  EXPECT_GE(scalars.size(), 1UL);

  // Create input vector and evaluate using cuDF.
  auto vec = makeTestVector(rowType, 200);
  auto stream = cudf::get_default_stream();
  auto mr = cudf::get_current_device_resource_ref();

  auto cudfTable = cudf_velox::with_arrow::toCudfTable(
      vec, pool_.get(), stream, cudf::get_current_device_resource_ref());
  ASSERT_NE(cudfTable, nullptr);
  auto cudfResult =
      cudf::compute_column(cudfTable->view(), combinedExpr, stream, mr);
  ASSERT_NE(cudfResult, nullptr);
  EXPECT_EQ(cudfResult->type().id(), cudf::type_id::BOOL8);
  EXPECT_EQ(cudfResult->size(), vec->size());

  // Convert cuDF result back to Velox bool vector.
  auto resultTable = std::make_unique<cudf::table>(
      std::vector<std::unique_ptr<cudf::column>>{});
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.emplace_back(
      std::move(const_cast<std::unique_ptr<cudf::column>&>(cudfResult)));
  resultTable = std::make_unique<cudf::table>(std::move(cols));
  auto veloxBoolRow = cudf_velox::with_arrow::toVeloxColumn(
      resultTable->view(),
      pool_.get(),
      "cmp_",
      stream,
      cudf::get_current_device_resource_ref());
  auto boolVector = veloxBoolRow->childAt(0)->asFlatVector<bool>();
  boolVector->loadedVector();

  // Validate row-wise: AND of each filter's predicate; skip rows with any
  // nulls.
  auto c0Vec = vec->childAt(rowType->getChildIdx("c0"));
  auto c1Vec = vec->childAt(rowType->getChildIdx("c1"));
  auto c2Vec = vec->childAt(rowType->getChildIdx("c2"));
  auto flagVec = vec->childAt(rowType->getChildIdx("flag"));

  auto& f0 = *filters.at(common::Subfield("c0"));
  auto& f1 = *filters.at(common::Subfield("c1"));
  auto& f2 = *filters.at(common::Subfield("c2"));
  auto& f3 = *filters.at(common::Subfield("flag"));

  for (int i = 0; i < vec->size(); ++i) {
    if (c0Vec->isNullAt(i) || c1Vec->isNullAt(i) || c2Vec->isNullAt(i) ||
        flagVec->isNullAt(i)) {
      continue;
    }

    bool e0 = f0.testInt64(
        static_cast<int64_t>(c0Vec->asFlatVector<int32_t>()->valueAt(i)));
    bool e1 = f1.testDouble(c1Vec->asFlatVector<double>()->valueAt(i));
    auto sv = c2Vec->asFlatVector<StringView>()->valueAt(i);
    bool e2 = f2.testBytes(sv.data(), sv.size());
    bool e3 = f3.testBool(flagVec->asFlatVector<bool>()->valueAt(i));
    bool expected = e0 && e1 && e2 && e3;

    bool got = boolVector->valueAt(i);
    EXPECT_EQ(expected, got) << "Mismatch at row " << i;
  }
}

struct IntInListCase {
  TypeKind kind;
  std::vector<int64_t> values;
  const char* name;
};

class IntInListParamTest : public SubfieldFilterAstTest,
                           public ::testing::WithParamInterface<IntInListCase> {
};

static bool isRepresentableForKind(int64_t v, TypeKind kind) {
  switch (kind) {
    case TypeKind::TINYINT:
      return v >= std::numeric_limits<int8_t>::min() &&
          v <= std::numeric_limits<int8_t>::max();
    case TypeKind::SMALLINT:
      return v >= std::numeric_limits<int16_t>::min() &&
          v <= std::numeric_limits<int16_t>::max();
    case TypeKind::INTEGER:
      return v >= std::numeric_limits<int32_t>::min() &&
          v <= std::numeric_limits<int32_t>::max();
    case TypeKind::BIGINT:
      return true;
    default:
      return false;
  }
}

static TypePtr buildTypeForKind(TypeKind kind) {
  switch (kind) {
    case TypeKind::TINYINT:
      return TINYINT();
    case TypeKind::SMALLINT:
      return SMALLINT();
    case TypeKind::INTEGER:
      return INTEGER();
    case TypeKind::BIGINT:
      return BIGINT();
    default:
      VELOX_FAIL("Unsupported kind for IntInListParamTest");
  }
}

TEST_P(IntInListParamTest, inListParam) {
  const auto& p = GetParam();
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, buildTypeForKind(p.kind)}});

  int64_t min = *std::min_element(p.values.begin(), p.values.end());
  int64_t max = *std::max_element(p.values.begin(), p.values.end());
  auto filter = std::make_unique<common::BigintValuesUsingBitmask>(
      min, max, p.values, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);
  ASSERT_GT(tree.size(), 0UL);

  size_t expectedScalars = 0;
  for (auto v : p.values) {
    if (isRepresentableForKind(v, p.kind)) {
      expectedScalars++;
    }
  }
  EXPECT_EQ(scalars.size(), expectedScalars)
      << "Scalar count mismatch for IN list with kind " << p.kind;

  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

INSTANTIATE_TEST_SUITE_P(
    IntegerInList,
    IntInListParamTest,
    ::testing::Values(
        IntInListCase{TypeKind::BIGINT, {1, 2, 5, 7}, "BigintBasic"},
        IntInListCase{TypeKind::INTEGER, {1, 2, 5, 7}, "Int32Basic"},
        IntInListCase{TypeKind::SMALLINT, {-10, 0, 32767}, "SmallIntBasic"},
        IntInListCase{TypeKind::TINYINT, {-128, 0, 127}, "TinyIntBasic"},
        IntInListCase{
            TypeKind::INTEGER,
            {static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
             static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1},
            "Int32MixedOutOfRange"},
        IntInListCase{
            TypeKind::SMALLINT,
            {static_cast<int64_t>(std::numeric_limits<int16_t>::max()) + 1000,
             static_cast<int64_t>(std::numeric_limits<int16_t>::min()) - 1000},
            "SmallIntAllOutOfRange"},
        IntInListCase{
            TypeKind::TINYINT,
            {1000, -1000},
            "TinyIntAllOutOfRange"}),
    [](const ::testing::TestParamInfo<IntInListCase>& info) {
      return std::string(info.param.name);
    });

struct BigintMultiRangeCase {
  TypeKind kind;
  std::vector<std::pair<int64_t, int64_t>> ranges;
  const char* name;
};

class BigintMultiRangeParamTest
    : public SubfieldFilterAstTest,
      public ::testing::WithParamInterface<BigintMultiRangeCase> {};

TEST_P(BigintMultiRangeParamTest, bigintMultiRange) {
  const auto& p = GetParam();
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, buildTypeForKind(p.kind)}});

  std::vector<std::unique_ptr<common::BigintRange>> ranges;
  for (const auto& [lower, upper] : p.ranges) {
    ranges.push_back(
        std::make_unique<common::BigintRange>(
            lower, upper, /*nullAllowed*/ false));
  }
  auto filter = std::make_unique<common::BigintMultiRange>(
      std::move(ranges), /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  ASSERT_GT(tree.size(), 0UL);
  // Each range needs 2 scalars (lower and upper bound).
  EXPECT_EQ(scalars.size(), p.ranges.size() * 2);

  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

INSTANTIATE_TEST_SUITE_P(
    BigintMultiRange,
    BigintMultiRangeParamTest,
    ::testing::Values(
        BigintMultiRangeCase{TypeKind::BIGINT, {{1, 5}, {10, 20}}, "Bigint"},
        BigintMultiRangeCase{TypeKind::INTEGER, {{5, 15}, {20, 30}}, "Integer"},
        BigintMultiRangeCase{
            TypeKind::SMALLINT,
            {{1, 100}, {200, 300}},
            "SmallInt"},
        BigintMultiRangeCase{
            TypeKind::TINYINT,
            {{-100, -50}, {10, 50}},
            "TinyInt"},
        BigintMultiRangeCase{
            TypeKind::BIGINT,
            {{1, 10}, {20, 30}, {50, 60}},
            "ThreeRanges"}),
    [](const ::testing::TestParamInfo<BigintMultiRangeCase>& info) {
      return std::string(info.param.name);
    });

// MultiRange tests (FilterKind::kMultiRange)
// MultiRange wraps arbitrary sub-filters with OR semantics. Common use case:
// not-equal predicates represented as (< X) OR (> X).
TEST_F(SubfieldFilterAstTest, multiRangeParentNullPolicy) {
  const std::string columnName = "c0";
  const auto rowType = ROW(columnName, DOUBLE());
  auto vector = makeRowVector(
      {columnName},
      {makeNullableFlatVector<double>(
          {std::nullopt,
           -1,
           0,
           1,
           2,
           std::numeric_limits<double>::quiet_NaN()})});
  const common::Subfield subfield(columnName);
  auto check = [&](const common::Filter& filter, size_t expectedIsNullCount) {
    SCOPED_TRACE(filter.toString());
    cudf::ast::tree tree;
    std::vector<std::unique_ptr<cudf::scalar>> scalars;
    const auto& expr =
        createAstFromSubfieldFilter(subfield, filter, tree, scalars, rowType);
    size_t isNullCount = 0;
    for (size_t i = 0; i < tree.size(); ++i) {
      const auto* operation =
          dynamic_cast<const cudf::ast::operation*>(&tree[i]);
      isNullCount += operation != nullptr &&
          operation->get_operator() == cudf::ast::ast_operator::IS_NULL;
    }
    EXPECT_EQ(isNullCount, expectedIsNullCount);
    testFilterExecution(rowType, columnName, filter, vector, expr);
  };

  check(common::IsNull(), 1);
  check(common::IsNotNull(), 1);
  for (const bool nullAllowed : {false, true}) {
    for (const bool childNullAllowed : {false, true}) {
      std::vector<std::unique_ptr<common::Filter>> filters;
      filters.push_back(std::make_unique<common::IsNull>());
      filters.push_back(
          std::make_unique<common::DoubleRange>(
              0, false, false, 1, false, false, childNullAllowed));
      common::MultiRange filter(std::move(filters), nullAllowed);
      check(filter, nullAllowed);

      std::vector<std::unique_ptr<common::Filter>> outerFilters;
      outerFilters.push_back(filter.clone());
      outerFilters.push_back(
          std::make_unique<common::DoubleRange>(
              2, false, false, 3, false, false, childNullAllowed));
      check(
          common::MultiRange(std::move(outerFilters), !nullAllowed),
          !nullAllowed);
    }

    {
      std::vector<std::unique_ptr<common::Filter>> filters;
      filters.push_back(std::make_unique<common::IsNull>());
      filters.push_back(std::make_unique<common::IsNull>());
      check(
          common::MultiRange(std::move(filters), nullAllowed),
          nullAllowed ? 2 : 1);
    }
    {
      std::vector<std::unique_ptr<common::Filter>> filters;
      filters.push_back(std::make_unique<common::IsNull>());
      filters.push_back(std::make_unique<common::IsNotNull>());
      check(
          common::MultiRange(std::move(filters), nullAllowed),
          nullAllowed ? 2 : 1);
    }
    {
      std::vector<std::unique_ptr<common::Filter>> filters;
      filters.push_back(std::make_unique<common::IsNotNull>());
      check(
          common::MultiRange(std::move(filters), nullAllowed),
          nullAllowed ? 2 : 1);
    }
  }
}

TEST_F(SubfieldFilterAstTest, multiRangeDoubleNotEqual) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, DOUBLE()}});

  // Create "!= 5.0" which is represented as (< 5.0) OR (> 5.0)
  std::vector<std::unique_ptr<common::Filter>> filters;
  // Range: (-inf, 5.0) exclusive
  filters.push_back(
      std::make_unique<common::DoubleRange>(
          std::numeric_limits<double>::lowest(),
          /*lowerUnbounded*/ true,
          /*lowerExclusive*/ false,
          5.0,
          /*upperUnbounded*/ false,
          /*upperExclusive*/ true,
          /*nullAllowed*/ false));
  // Range: (5.0, +inf) exclusive
  filters.push_back(
      std::make_unique<common::DoubleRange>(
          5.0,
          /*lowerUnbounded*/ false,
          /*lowerExclusive*/ true,
          std::numeric_limits<double>::max(),
          /*upperUnbounded*/ true,
          /*upperExclusive*/ false,
          /*nullAllowed*/ false));
  auto filter = std::make_unique<common::MultiRange>(
      std::move(filters), /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  ASSERT_GT(tree.size(), 0UL) << "No expressions created for MultiRange";
  const auto* root = dynamic_cast<const cudf::ast::operation*>(&expr);
  ASSERT_NE(root, nullptr);
  EXPECT_EQ(root->get_operator(), cudf::ast::ast_operator::NULL_LOGICAL_OR);
  // Each range has one bounded side, so 2 scalars total
  EXPECT_EQ(scalars.size(), 2UL)
      << "Expected 2 scalars for double != filter (< 5.0 OR > 5.0)";

  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, multiRangeBytesNotEqual) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, VARCHAR()}});

  // Create "!= 'hello'" which is represented as (< 'hello') OR (> 'hello')
  std::vector<std::unique_ptr<common::Filter>> filters;
  // Range: (-inf, 'hello') exclusive
  filters.push_back(
      std::make_unique<common::BytesRange>(
          "",
          /*lowerUnbounded*/ true,
          /*lowerExclusive*/ false,
          "hello",
          /*upperUnbounded*/ false,
          /*upperExclusive*/ true,
          /*nullAllowed*/ false));
  // Range: ('hello', +inf) exclusive
  filters.push_back(
      std::make_unique<common::BytesRange>(
          "hello",
          /*lowerUnbounded*/ false,
          /*lowerExclusive*/ true,
          "",
          /*upperUnbounded*/ true,
          /*upperExclusive*/ false,
          /*nullAllowed*/ false));
  auto filter = std::make_unique<common::MultiRange>(
      std::move(filters), /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  ASSERT_GT(tree.size(), 0UL) << "No expressions created for BytesRange";
  EXPECT_EQ(scalars.size(), 2UL)
      << "Expected 2 scalars for bytes != filter (< 'hello' OR > 'hello')";

  // Create test data with known values
  auto strings = makeFlatVector<std::string>(std::vector<std::string>{
      "alpha", "hello", "world", "hello", "zebra", "apple"});
  auto vec = makeRowVector({columnName}, {strings});
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, multiRangeSingleFilter) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, DOUBLE()}});

  // Single filter in MultiRange: just (> 10.0)
  std::vector<std::unique_ptr<common::Filter>> filters;
  filters.push_back(
      std::make_unique<common::DoubleRange>(
          10.0,
          /*lowerUnbounded*/ false,
          /*lowerExclusive*/ true,
          std::numeric_limits<double>::max(),
          /*upperUnbounded*/ true,
          /*upperExclusive*/ false,
          /*nullAllowed*/ false));
  auto filter = std::make_unique<common::MultiRange>(
      std::move(filters), /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  ASSERT_GT(tree.size(), 0UL)
      << "No expressions created for single-filter case";
  EXPECT_EQ(scalars.size(), 1UL)
      << "Expected 1 scalar for single bounded range";

  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, multiRangeMixedFilters) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, REAL()}});

  // Multiple float ranges: [0.0, 1.0] OR [5.0, 10.0] OR [20.0, 30.0]
  std::vector<std::unique_ptr<common::Filter>> filters;
  filters.push_back(
      std::make_unique<common::FloatRange>(
          0.0f,
          /*lowerUnbounded*/ false,
          /*lowerExclusive*/ false,
          1.0f,
          /*upperUnbounded*/ false,
          /*upperExclusive*/ false,
          /*nullAllowed*/ false));
  filters.push_back(
      std::make_unique<common::FloatRange>(
          5.0f,
          /*lowerUnbounded*/ false,
          /*lowerExclusive*/ false,
          10.0f,
          /*upperUnbounded*/ false,
          /*upperExclusive*/ false,
          /*nullAllowed*/ false));
  filters.push_back(
      std::make_unique<common::FloatRange>(
          20.0f,
          /*lowerUnbounded*/ false,
          /*lowerExclusive*/ false,
          30.0f,
          /*upperUnbounded*/ false,
          /*upperExclusive*/ false,
          /*nullAllowed*/ false));
  auto filter = std::make_unique<common::MultiRange>(
      std::move(filters), /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  ASSERT_GT(tree.size(), 0UL) << "No expressions created for mixed filters";
  // Each bounded range has 2 scalars, so 6 total
  EXPECT_EQ(scalars.size(), 6UL)
      << "Expected 6 scalars for three bounded float ranges";

  auto vec = makeTestVector(rowType, 100);
  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, emptyMultiRangeThrows) {
  auto rowType = ROW({{"c0", DOUBLE()}});

  // MultiRange with empty filter list should throw, and the GPU scan check
  // should reject it.
  auto filter = std::make_unique<common::MultiRange>(
      std::vector<std::unique_ptr<common::Filter>>{}, /*nullAllowed*/ false);

  common::Subfield subfield("c0");
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  EXPECT_FALSE(canCreateAstFromSubfieldFilter(subfield, *filter));
  EXPECT_THROW(
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType),
      VeloxException);

  std::vector<std::unique_ptr<common::Filter>> children;
  children.push_back(std::move(filter));
  children.push_back(std::make_unique<common::IsNull>());
  common::MultiRange nested(std::move(children), /*nullAllowed=*/true);
  EXPECT_FALSE(canCreateAstFromSubfieldFilter(subfield, nested));
  EXPECT_THROW(
      createAstFromSubfieldFilter(subfield, nested, tree, scalars, rowType),
      VeloxException);
}

// The GPU scan check and the conversion agree on what converts.
TEST_F(SubfieldFilterAstTest, unsupportedFilterThrows) {
  auto rowType = ROW({{"c0", BIGINT()}, {"s", ROW("a", BIGINT())}});
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  {
    // The cuDF AST has no negated list of values.
    auto filter = common::createNegatedBigintValues({1, 3}, false);
    common::Subfield subfield("c0");
    EXPECT_FALSE(canCreateAstFromSubfieldFilter(subfield, *filter));
    VELOX_ASSERT_THROW(
        createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType),
        "Subfield filter not yet supported for cuDF AST conversion");
  }
  {
    // The conversion reads top-level columns only.
    common::BigintRange filter(1, 1, false);
    common::Subfield subfield("s.a");
    EXPECT_FALSE(canCreateAstFromSubfieldFilter(subfield, filter));
    VELOX_ASSERT_THROW(
        createAstFromSubfieldFilter(subfield, filter, tree, scalars, rowType),
        "Subfield filter not yet supported for cuDF AST conversion");
  }
}

// --- kNegatedBigintRange tests ---

// The rejected-range behavior is identical across integer column types, so it
// is parametrized over the C++ column type. The reject range [10, 20] and the
// sample values all fit int8_t, so every instantiation shares the same data.
template <typename T>
class NegatedBigintRangeTypedTest : public SubfieldFilterAstTest {};

using NegatedBigintRangeTypes =
    ::testing::Types<int8_t, int16_t, int32_t, int64_t>;
TYPED_TEST_SUITE(NegatedBigintRangeTypedTest, NegatedBigintRangeTypes);

TYPED_TEST(NegatedBigintRangeTypedTest, rejectsRange) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, CppToType<TypeParam>::create()}});

  // Reject values in [10, 20].
  auto filter = std::make_unique<common::NegatedBigintRange>(
      10, 20, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);

  auto values =
      this->template makeFlatVector<TypeParam>({-1, 0, 9, 10, 15, 20, 21, 100});
  auto vec = this->makeRowVector({columnName}, {values});

  this->testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, negatedBigintRangeSingleValue) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, BIGINT()}});

  // Reject only the value 42.
  auto filter = std::make_unique<common::NegatedBigintRange>(
      42, 42, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);

  auto values = makeFlatVector<int64_t>({0, 41, 42, 43, 100});
  auto vec = makeRowVector({columnName}, {values});

  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

TEST_F(SubfieldFilterAstTest, negatedBigintRangeAtBounds) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, INTEGER()}});

  // Reject all negative values and zero: [INT32_MIN, 0].
  auto filter = std::make_unique<common::NegatedBigintRange>(
      std::numeric_limits<int32_t>::min(), 0, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);

  auto values = makeFlatVector<int32_t>(
      {std::numeric_limits<int32_t>::min(),
       -1,
       0,
       1,
       100,
       std::numeric_limits<int32_t>::max()});
  auto vec = makeRowVector({columnName}, {values});

  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Null column values must be excluded and non-null rows must still match the
// CPU filter, including through the negating NOT(...) wrapper.
TEST_F(SubfieldFilterAstTest, negatedBigintRangeWithNulls) {
  const std::string columnName = "c0";
  auto rowType = ROW({{columnName, BIGINT()}});

  // Reject values in [10, 20].
  auto filter = std::make_unique<common::NegatedBigintRange>(
      10, 20, /*nullAllowed*/ false);

  common::Subfield subfield(columnName);
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;

  const auto& expr =
      createAstFromSubfieldFilter(subfield, *filter, tree, scalars, rowType);

  EXPECT_GT(tree.size(), 0UL);

  auto values = makeNullableFlatVector<int64_t>(
      {-1, std::nullopt, 9, 10, 15, std::nullopt, 21, 100});
  auto vec = makeRowVector({columnName}, {values});

  testFilterExecution(rowType, columnName, *filter, vec, expr);
}

// Builds 'c0 <> excluded' with the ranges reversed and nested with IsNull: only
// the outer null policy is authoritative, regardless of children or order.
std::unique_ptr<common::Filter> timestampNotEqual(
    Timestamp excluded,
    bool nullAllowed) {
  std::vector<std::unique_ptr<common::Filter>> ranges;
  ranges.push_back(common::Filter::greaterThan(excluded, !nullAllowed));
  ranges.push_back(common::Filter::lessThan(excluded, !nullAllowed));
  std::vector<std::unique_ptr<common::Filter>> outer;
  outer.push_back(
      std::make_unique<common::MultiRange>(std::move(ranges), !nullAllowed));
  outer.push_back(std::make_unique<common::IsNull>());
  return std::make_unique<common::MultiRange>(std::move(outer), nullAllowed);
}

TEST_F(SubfieldFilterAstTest, timestampNotEqualOfTick) {
  for (const bool nullAllowed : {false, true}) {
    for (const auto unit :
         {cudf::type_id::TIMESTAMP_MILLISECONDS,
          cudf::type_id::TIMESTAMP_NANOSECONDS}) {
      for (const auto excluded : {Timestamp(1, 0), Timestamp(-1, 0)}) {
        assertTimestampFilterShape(
            *timestampNotEqual(excluded, nullAllowed),
            unit,
            cudf::ast::ast_operator::NOT_EQUAL,
            1);
      }
    }
    assertTimestampFilterShape(
        *timestampNotEqual(Timestamp(-1, 1), nullAllowed),
        cudf::type_id::TIMESTAMP_NANOSECONDS,
        cudf::ast::ast_operator::NOT_EQUAL,
        1);
  }
}

// No column value equals a timestamp between ticks, so only nulls fail.
TEST_F(SubfieldFilterAstTest, timestampNotEqualBetweenTicks) {
  for (const bool nullAllowed : {false, true}) {
    assertTimestampFilterShape(
        *timestampNotEqual(Timestamp(-1, 1), nullAllowed),
        cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::ast::ast_operator::NOT,
        0);
  }
}

// No column value equals a timestamp beyond the unit's range either.
TEST_F(SubfieldFilterAstTest, timestampNotEqualBeyondUnitRange) {
  for (const auto excluded :
       {Timestamp(Timestamp::kMinSeconds, 1),
        Timestamp(Timestamp::kMaxSeconds, Timestamp::kMaxNanos - 1)}) {
    for (const bool nullAllowed : {false, true}) {
      assertTimestampFilterShape(
          *timestampNotEqual(excluded, nullAllowed),
          cudf::type_id::TIMESTAMP_NANOSECONDS,
          cudf::ast::ast_operator::NOT,
          0);
    }
  }
}

// At Velox's endpoints only one range survives, which is not a <> predicate.
TEST_F(SubfieldFilterAstTest, timestampMultiRangeAtEndpoint) {
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    for (const bool nullAllowed : {false, true}) {
      std::vector<std::unique_ptr<common::Filter>> lower;
      lower.push_back(common::Filter::greaterThan(Timestamp::min()));
      assertTimestampFilterShape(
          common::MultiRange(std::move(lower), nullAllowed),
          unit,
          cudf::ast::ast_operator::EQUAL,
          0);
      std::vector<std::unique_ptr<common::Filter>> upper;
      upper.push_back(common::Filter::lessThan(Timestamp::max()));
      assertTimestampFilterShape(
          common::MultiRange(std::move(upper), nullAllowed),
          unit,
          cudf::ast::ast_operator::EQUAL,
          0);
    }
  }
}

// A wider hole or a bounded outside range is not a <> predicate.
TEST_F(SubfieldFilterAstTest, timestampMultiRangeWithWiderHole) {
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    for (const bool nullAllowed : {false, true}) {
      std::vector<std::unique_ptr<common::Filter>> unbounded;
      unbounded.push_back(common::Filter::lessThan(Timestamp(-1, 0)));
      unbounded.push_back(common::Filter::greaterThan(Timestamp(0, 0)));
      assertTimestampFilterShape(
          common::MultiRange(std::move(unbounded), nullAllowed),
          unit,
          cudf::ast::ast_operator::NULL_LOGICAL_OR,
          std::nullopt);
      std::vector<std::unique_ptr<common::Filter>> bounded;
      bounded.push_back(
          common::Filter::between(
              Timestamp(-2, 0), Timestamp(-1, 999'999'999)));
      bounded.push_back(common::Filter::greaterThan(Timestamp(0, 0)));
      assertTimestampFilterShape(
          common::MultiRange(std::move(bounded), nullAllowed),
          unit,
          cudf::ast::ast_operator::NULL_LOGICAL_OR,
          std::nullopt);
    }
  }
}

// The bounds become literals of the column's timestamp unit, rounded inward to
// whole ticks so that the +/-1ns encoding of exclusive bounds stays exact.
// Bounds beyond the unit's range must not throw.
TEST_F(SubfieldFilterAstTest, timestampRange) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  const auto rowType = ROW({"c0"}, {TIMESTAMP()});
  const common::Subfield subfield("c0");
  const Timestamp bound(-1, 0);
  const Timestamp maxSeconds(Timestamp::kMaxSeconds, 0);
  const Timestamp minSeconds(Timestamp::kMinSeconds, 0);

  for (const auto& [unit, nanosPerTick] :
       {std::pair{cudf::type_id::TIMESTAMP_SECONDS, 1'000'000'000},
        std::pair{cudf::type_id::TIMESTAMP_MILLISECONDS, 1'000'000},
        std::pair{cudf::type_id::TIMESTAMP_MICROSECONDS, 1'000},
        std::pair{cudf::type_id::TIMESTAMP_NANOSECONDS, 1}}) {
    SCOPED_TRACE(static_cast<int32_t>(unit));
    // The column is built in, and holds whole ticks of, 'unit'.
    config.timestampUnit = unit;
    const auto ticksFromBound = [&](int64_t ticks) {
      return Timestamp::fromNanos(bound.toNanos() + ticks * nanosPerTick);
    };
    const auto vector = makeRowVector(
        {"c0"},
        {makeNullableFlatVector<Timestamp>(
            {ticksFromBound(-2),
             ticksFromBound(-1),
             bound,
             std::nullopt,
             ticksFromBound(1),
             ticksFromBound(2)})});

    std::vector<std::unique_ptr<common::Filter>> filters;
    filters.push_back(common::Filter::greaterThan(bound));
    filters.push_back(common::Filter::greaterThanOrEqual(bound));
    filters.push_back(common::Filter::lessThan(bound, /*nullAllowed=*/true));
    filters.push_back(common::Filter::lessThanOrEqual(bound));
    filters.push_back(
        common::Filter::between(ticksFromBound(-1), ticksFromBound(1)));
    filters.push_back(common::Filter::equal(bound));
    // Between ticks for coarser units; representable for nanoseconds.
    filters.push_back(common::Filter::equal(Timestamp(bound.getSeconds(), 1)));
    filters.push_back(
        common::Filter::greaterThan(Timestamp(bound.getSeconds(), 1)));
    filters.push_back(
        common::Filter::lessThan(Timestamp(bound.getSeconds(), 1)));
    // Bounds beyond the range of some units.
    filters.push_back(common::Filter::between(minSeconds, maxSeconds));
    filters.push_back(
        common::Filter::greaterThan(maxSeconds, /*nullAllowed=*/true));
    filters.push_back(common::Filter::lessThanOrEqual(minSeconds));
    filters.push_back(common::Filter::between(minSeconds, bound));
    std::vector<std::unique_ptr<common::Filter>> notEqual;
    notEqual.push_back(common::Filter::lessThan(bound));
    notEqual.push_back(common::Filter::greaterThan(bound));
    filters.push_back(
        std::make_unique<common::MultiRange>(std::move(notEqual), true));

    for (const auto& filter : filters) {
      SCOPED_TRACE(filter->toString());
      cudf::ast::tree tree;
      std::vector<std::unique_ptr<cudf::scalar>> scalars;
      const auto& expr = createAstFromSubfieldFilter(
          subfield, *filter, tree, scalars, rowType, {.timestampType = unit});
      for (const auto& scalar : scalars) {
        EXPECT_EQ(scalar->type().id(), unit);
      }
      testFilterExecution(rowType, "c0", *filter, vector, expr);
    }
  }

  // Without the reader's timestamp type there is no unit for the bounds.
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  EXPECT_THROW(
      createAstFromSubfieldFilter(
          subfield, *common::Filter::equal(bound), tree, scalars, rowType),
      VeloxException);
}

} // namespace
