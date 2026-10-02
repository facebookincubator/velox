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

// Host side of the GPU simple-function evaluator. Compiled against real Velox
// with no shadow include path; it reaches device code only through GpuLaunchFn.

#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/functions/GpuFunctionLookup.h"
#include "velox/experimental/cudf/functions/GpuSfiExpression.h"

#include "velox/expression/SignatureBinder.h"
#include "velox/type/TypeCoercer.h"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>

namespace facebook::velox::cudf_velox {
namespace {

using gpu_sfi::GpuArgView;
using gpu_sfi::GpuFunctionInstance;
using gpu_sfi::GpuFunctionInstanceSpec;
using gpu_sfi::GpuLaunchFn;

// A constant is a one-row column read at element 0, which cannot represent a
// null literal, so a call with one is declined.
bool hasNullLiteralArgument(const core::TypedExprPtr& expr) {
  for (const auto& input : expr->inputs()) {
    if (input->isConstantKind() &&
        input->asUnchecked<core::ConstantTypedExpr>()->isNull()) {
      return true;
    }
  }
  return false;
}

// True when `entry`'s kernel was compiled for exactly these physical types. A
// variadic tail repeats its element kind.
bool physicalTypesMatch(
    const gpu_sfi::GpuFunctionEntry& entry,
    const std::vector<TypePtr>& argumentTypes,
    const TypePtr& returnType) {
  if (entry.returnKind != returnType->kind()) {
    return false;
  }
  if (entry.argumentKinds.empty()) {
    return argumentTypes.empty();
  }
  const auto fixed = entry.signature->variableArity()
      ? entry.argumentKinds.size() - 1
      : entry.argumentKinds.size();
  if (entry.signature->variableArity() ? argumentTypes.size() < fixed
                                       : argumentTypes.size() != fixed) {
    return false;
  }
  for (std::size_t i = 0; i < argumentTypes.size(); ++i) {
    const auto expected =
        i < fixed ? entry.argumentKinds[i] : entry.argumentKinds.back();
    if (argumentTypes[i]->kind() != expected) {
      return false;
    }
  }
  return true;
}

const gpu_sfi::GpuFunctionEntry* resolve(const core::TypedExprPtr& expr) {
  if (expr->kind() != core::ExprKind::kCall) {
    return nullptr;
  }
  // Declined here so a lower-priority evaluator can take the node; create()
  // throwing would abort the operator.
  if (hasNullLiteralArgument(expr)) {
    return nullptr;
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();

  const auto& registry = gpu_sfi::gpuFunctionRegistry();
  auto entries = registry.find(name);
  if (entries == registry.end()) {
    return nullptr;
  }

  std::vector<TypePtr> argumentTypes;
  argumentTypes.reserve(expr->inputs().size());
  for (const auto& input : expr->inputs()) {
    argumentTypes.push_back(input->type());
  }

  // Resolves overloads with exec::SignatureBinder, as SimpleFunctionRegistry
  // does. No coercions: widening an argument could make the GPU result differ
  // from the CPU one.
  for (const auto& entry : entries->second) {
    exec::SignatureBinder binder(
        *entry.signature, argumentTypes, TypeCoercer::defaults());
    if (!binder.tryBind()) {
      continue;
    }
    // Binding proves the arguments fit; the return type still has to be the one
    // the plan expects, since a bound generic could resolve to something else.
    const auto returnType = binder.tryResolveReturnType();
    if (returnType == nullptr || !returnType->equivalent(*expr->type())) {
      continue;
    }
    // A decimal signature cannot tell a short-decimal kernel from a long one.
    if (physicalTypesMatch(entry, argumentTypes, returnType)) {
      return &entry;
    }
  }
  return nullptr;
}

// Forms the descriptor the kernel reads an argument through.
GpuArgView toArgView(const cudf::column_view& column, bool isConstant) {
  return GpuArgView{
      static_cast<const void*>(column.head<uint8_t>()),
      column.null_mask(),
      column.offset(),
      isConstant};
}

// A function's instance and the class of the error its initialize() raised.
struct InitializedInstance {
  std::vector<std::byte> bytes;
  gpu_sfi::ErrorClass initializeError{gpu_sfi::ErrorClass::kNone};
};

// Runs the function's initialize() once, at compile time, with this call
// site's argument types, as SimpleFunctionAdapter does in its constructor. As
// there, a runtime error fails the call here, and any other error is kept to be
// raised on every row the function applies to.
InitializedInstance makeInstance(
    const GpuFunctionInstanceSpec& spec,
    const core::TypedExprPtr& expr,
    const core::QueryConfig& config) {
  if (spec.initialize == nullptr) {
    // No initialize(): the kernel default-constructs the instance.
    return {};
  }

  std::vector<TypePtr> inputTypes;
  inputTypes.reserve(expr->inputs().size());
  for (const auto& input : expr->inputs()) {
    inputTypes.push_back(input->type());
  }

  // A byte vector cannot hold overaligned state.
  VELOX_CHECK_LE(
      spec.alignment,
      static_cast<int32_t>(alignof(std::max_align_t)),
      "GPU function instance for {} needs {}-byte alignment, which exceeds "
      "what a std::vector<std::byte> guarantees",
      expr->toString(),
      spec.alignment);

  InitializedInstance instance{std::vector<std::byte>(spec.size)};
  try {
    instance.initializeError = static_cast<gpu_sfi::ErrorClass>(
        spec.initialize(instance.bytes.data(), inputTypes, config));
  } catch (const VeloxRuntimeError&) {
    throw;
  } catch (const std::exception&) {
    // Thrown by a callee compiled outside the shadow, with the real checks.
    instance.initializeError = gpu_sfi::ErrorClass::kUserError;
  }
  // A check behind the shadow records its class rather than throwing, so the
  // runtime error is raised here, without the message Velox's check carries.
  if (instance.initializeError == gpu_sfi::ErrorClass::kRuntimeError) {
    VELOX_FAIL(
        "GPU simple function failed a runtime check in initialize(): {}",
        expr->toString());
  }
  return instance;
}

} // namespace

GpuSfiExpression::GpuSfiExpression(
    GpuLaunchFn launch,
    std::vector<std::byte> instance,
    gpu_sfi::ErrorClass initializeError,
    std::string expression,
    cudf::data_type outputType,
    std::vector<Argument> arguments,
    std::vector<std::unique_ptr<cudf::column>> constants,
    std::vector<std::shared_ptr<CudfExpression>> subexpressions)
    : launch_(launch),
      instance_(std::move(instance)),
      initializeError_(initializeError),
      expression_(std::move(expression)),
      outputType_(outputType),
      arguments_(std::move(arguments)),
      constants_(std::move(constants)),
      subexpressions_(std::move(subexpressions)) {}

bool GpuSfiExpression::canEvaluate(const core::TypedExprPtr& expr) {
  return resolve(expr) != nullptr;
}

std::shared_ptr<CudfExpression> GpuSfiExpression::create(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config) {
  const auto* resolved = resolve(expr);
  VELOX_CHECK_NOT_NULL(
      resolved, "No GPU simple function for {}", expr->toString());

  std::vector<Argument> arguments;
  std::vector<std::unique_ptr<cudf::column>> constants;
  std::vector<std::shared_ptr<CudfExpression>> subexpressions;
  arguments.reserve(expr->inputs().size());

  // No operator stream exists at compile time. This also binds the calling
  // thread to cuDF's device, which a fresh driver thread is not yet.
  const auto stream = getDefaultStreamForCurrentThread();
  const auto mr = get_output_mr();

  for (const auto& input : expr->inputs()) {
    if (input->isConstantKind()) {
      // One row is enough: the kernel reads element 0 for a constant.
      auto scalar =
          makeScalarFromConstantExpr(input, pool, std::nullopt, stream);
      // canEvaluate() declines null literals.
      VELOX_CHECK(
          scalar->is_valid(stream),
          "Null literal argument to {} reached create(); canEvaluate() should "
          "have declined it",
          expr->toString());
      constants.push_back(
          cudf::make_column_from_scalar(*scalar, 1, stream, withTempMr(mr)));
      arguments.push_back(
          Argument{
              Argument::Source::kConstant,
              static_cast<int32_t>(constants.size() - 1)});
      continue;
    }

    if (auto field =
            std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(input);
        field != nullptr && field->isInputColumn()) {
      arguments.push_back(
          Argument{
              Argument::Source::kInputColumn,
              static_cast<int32_t>(
                  inputRowSchema->getChildIdx(field->name()))});
      continue;
    }

    // Delegates any child this evaluator does not handle itself.
    subexpressions.push_back(
        createCudfExpression(input, inputRowSchema, pool, config));
    arguments.push_back(
        Argument{
            Argument::Source::kSubexpression,
            static_cast<int32_t>(subexpressions.size() - 1)});
  }
  // eval() reads the constants on the operator's stream, which nothing orders
  // after this one.
  stream.sync();

  auto instance = makeInstance(resolved->instanceSpec, expr, config);
  return std::make_shared<GpuSfiExpression>(
      resolved->launch,
      std::move(instance.bytes),
      instance.initializeError,
      expr->toString(),
      veloxToCudfDataType(expr->type()),
      std::move(arguments),
      std::move(constants),
      std::move(subexpressions));
}

ColumnOrView GpuSfiExpression::eval(
    std::vector<cudf::column_view> inputColumnViews,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    bool /*finalize*/,
    gpu_sfi::GpuSfiErrors* errors) {
  // Results of delegated children have to outlive the launch. The kernel
  // reads each one as the type the plan gives it, so a child has to finalize
  // its result rather than return a working type such as length()'s INT32.
  std::vector<ColumnOrView> subexpressionResults;
  subexpressionResults.reserve(subexpressions_.size());
  for (const auto& subexpression : subexpressions_) {
    subexpressionResults.push_back(subexpression->eval(
        inputColumnViews, stream, mr, /*finalize=*/true, errors));
  }

  std::vector<GpuArgView> argViews;
  argViews.reserve(arguments_.size());
  cudf::size_type numRows = 0;

  for (const auto& argument : arguments_) {
    switch (argument.source) {
      case Argument::Source::kInputColumn: {
        const auto& column = inputColumnViews.at(argument.index);
        numRows = std::max(numRows, column.size());
        argViews.push_back(toArgView(column, /*isConstant=*/false));
        break;
      }
      case Argument::Source::kSubexpression: {
        auto column = asView(subexpressionResults.at(argument.index));
        numRows = std::max(numRows, column.size());
        argViews.push_back(toArgView(column, /*isConstant=*/false));
        break;
      }
      case Argument::Source::kConstant:
        argViews.push_back(toArgView(
            constants_.at(argument.index)->view(), /*isConstant=*/true));
        break;
    }
  }

  // An all-constant call still needs a row count; fall back to the table's.
  if (numRows == 0 && !inputColumnViews.empty()) {
    numRows = inputColumnViews.front().size();
  }

  const GpuFunctionInstance instance{
      instance_.empty() ? nullptr : instance_.data(),
      static_cast<int32_t>(instance_.size()),
      static_cast<uint8_t>(initializeError_)};
  if (errors == nullptr) {
    // A failed initialize() leaves no value to keep for the rows it declines,
    // and without a collector no owner can raise Velox's error for them.
    if (initializeError_ != gpu_sfi::ErrorClass::kNone && numRows > 0) {
      VELOX_USER_FAIL(
          "GPU simple function failed a check in initialize(), and its caller "
          "cannot re-evaluate the rows on the CPU to raise the error: {}",
          expression_);
    }
    // No owner can act on a declined row, so the launch does not collect. A
    // row whose body failed a check still has no value, and is null.
    return launch_(
        argViews,
        instance,
        numRows,
        outputType_,
        /*declinedRows=*/nullptr,
        stream,
        mr);
  }

  // Every launch in this evaluation records into the owner's buffer, which the
  // owner reads once; reading a device scalar here would synchronize the
  // stream.
  auto* const declinedRows = errors->declinedRows(numRows);
  return launch_(
      argViews, instance, numRows, outputType_, declinedRows, stream, mr);
}

void GpuSfiExpression::close() {
  for (const auto& subexpression : subexpressions_) {
    subexpression->close();
  }
  subexpressions_.clear();
}

void registerGpuSfiEvaluator(int priority) {
  registerCudfExpressionEvaluator(
      kGpuSfiEvaluatorName,
      priority,
      [](const core::TypedExprPtr& expr, const core::QueryConfig& /*config*/) {
        return GpuSfiExpression::canEvaluate(expr);
      },
      [](const core::TypedExprPtr& expr,
         const RowTypePtr& row,
         memory::MemoryPool* pool,
         const core::QueryConfig& config) {
        return GpuSfiExpression::create(expr, row, pool, config);
      },
      /*overwrite=*/false);
}

} // namespace facebook::velox::cudf_velox
