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
#include "velox/experimental/cudf/expression/AstExpressionUtils.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/expression/JitExpression.h"

namespace facebook::velox::cudf_velox {

JitExpression::JitExpression(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config)
    : expr_{expr, inputRowSchema, pool, config} {}

void JitExpression::close() {
  expr_.close();
}

ColumnOrView JitExpression::eval(
    std::vector<cudf::column_view> inputColumnViews,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    bool finalize,
    gpu_sfi::GpuSfiErrors* errors) {
  auto precomputedColumns = precomputeSubexpressions(
      inputColumnViews,
      expr_.precomputeInstructions_,
      expr_.scalars_,
      expr_.inputRowSchema_,
      stream,
      errors);

  // Make table_view from input columns and precomputed columns
  std::vector<cudf::column_view> allColumnViews(inputColumnViews);
  allColumnViews.reserve(inputColumnViews.size() + precomputedColumns.size());
  for (auto& precomputedCol : precomputedColumns) {
    allColumnViews.push_back(asView(precomputedCol));
  }

  cudf::table_view astInputTableView(allColumnViews);

  auto result = [&]() -> ColumnOrView {
    if (auto colRefPtr = dynamic_cast<cudf::ast::column_reference const*>(
            &expr_.cudfTree_.back())) {
      auto columnIndex = colRefPtr->get_column_index();
      if (columnIndex < inputColumnViews.size()) {
        return inputColumnViews[columnIndex];
      } else {
        // Referencing a precomputed column return as it is (view or owned)
        return std::move(
            precomputedColumns[columnIndex - inputColumnViews.size()]);
      }
    } else {
      return cudf::compute_column_jit(
          astInputTableView,
          expr_.cudfTree_.back(),
          /*fragments=*/{},
          stream,
          withTempMr(mr));
    }
  }();
  if (finalize) {
    const auto requestedType =
        cudf_velox::veloxToCudfDataType(expr_.expr_->type());
    auto resultView = asView(result);
    if (resultView.type() != requestedType) {
      result = cudf::cast(resultView, requestedType, stream, withTempMr(mr));
    }
  }
  return result;
}

bool JitExpression::canEvaluate(const core::TypedExprPtr& expr) {
  return ASTExpression::canEvaluate(expr);
}

void registerJitEvaluator(int priority) {
  registerCudfExpressionEvaluator(
      kJitEvaluatorName,
      priority,
      [](const core::TypedExprPtr& expr, const core::QueryConfig&) {
        return JitExpression::canEvaluate(expr);
      },
      [](const core::TypedExprPtr& expr,
         const RowTypePtr& row,
         memory::MemoryPool* pool,
         const core::QueryConfig& config) {
        return std::make_shared<JitExpression>(expr, row, pool, config);
      },
      /*honorsSessionTimeZone=*/false,
      /*overwrite=*/false);
}

} // namespace facebook::velox::cudf_velox
