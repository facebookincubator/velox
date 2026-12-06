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

#include "velox/experimental/cudf/exec/AggregationRegistry.h"
#include "velox/experimental/cudf/exec/PrestoAggregateFunctions.h"
#include "velox/experimental/cudf/exec/ThetaSketchDevice.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/expression/FunctionSignature.h"

namespace facebook::velox::cudf_velox {
namespace {

bool isThetaSketchRawInputSupported(const std::vector<TypePtr>& rawInputTypes) {
  if (rawInputTypes.size() != 1) {
    return false;
  }
  // The CPU function has no signature for VARBINARY or for a logical type
  // other than DATE and DECIMAL, though cuDF holds them as types it supports.
  const auto& type = rawInputTypes[0];
  if (type->isVarbinary() ||
      !(type->isDate() || type->isDecimal() || isPlainType(type))) {
    return false;
  }
  return isTypeSupportedByCudf(type) &&
      detail::isThetaSketchInputSupported(veloxToCudfDataType(type).id());
}

bool isSumDataSizeForStatsRawInputSupported(
    const std::vector<TypePtr>& rawInputTypes) {
  return rawInputTypes.size() == 1 &&
      (rawInputTypes[0]->isVarchar() || rawInputTypes[0]->isVarbinary());
}

} // namespace

void registerPrestoAggregateFunctions(const std::string& prefix) {
  using exec::FunctionSignatureBuilder;

  unregisterAggregateFunctions();
  registerCommonAggregationFunctions(getGroupbyAggregationRegistry(), prefix);
  registerCommonAggregationFunctions(getReduceAggregationRegistry(), prefix);
  registerGroupbyOnlyAggregationFunctions(
      getGroupbyAggregationRegistry(), prefix);
  registerReduceOnlyAggregationFunctions(
      getReduceAggregationRegistry(), prefix);

  // Presto (default): SUM(REAL) -> REAL, AVG(REAL) -> REAL.
  appendGroupbyAggregationFunctionForStep(
      prefix + "sum",
      core::AggregationNode::Step::kSingle,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("real")
          .build());
  appendReduceAggregationFunctionForStep(
      prefix + "sum",
      core::AggregationNode::Step::kSingle,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("real")
          .build());
  appendGroupbyAggregationFunctionForStep(
      prefix + "sum",
      core::AggregationNode::Step::kPartial,
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("real")
          .build());
  appendReduceAggregationFunctionForStep(
      prefix + "sum",
      core::AggregationNode::Step::kPartial,
      FunctionSignatureBuilder()
          .returnType("double")
          .argumentType("real")
          .build());
  appendGroupbyAggregationFunctionForStep(
      prefix + "sum",
      core::AggregationNode::Step::kFinal,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("double")
          .build());
  appendReduceAggregationFunctionForStep(
      prefix + "sum",
      core::AggregationNode::Step::kFinal,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("double")
          .build());
  appendGroupbyAggregationFunctionForStep(
      prefix + "sum",
      core::AggregationNode::Step::kIntermediate,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("double")
          .build());
  appendReduceAggregationFunctionForStep(
      prefix + "sum",
      core::AggregationNode::Step::kIntermediate,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("double")
          .build());

  appendGroupbyAggregationFunctionForStep(
      prefix + "avg",
      core::AggregationNode::Step::kSingle,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("real")
          .build());
  appendReduceAggregationFunctionForStep(
      prefix + "avg",
      core::AggregationNode::Step::kSingle,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("real")
          .build());
  appendGroupbyAggregationFunctionForStep(
      prefix + "avg",
      core::AggregationNode::Step::kFinal,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("row(double,bigint)")
          .build());
  appendReduceAggregationFunctionForStep(
      prefix + "avg",
      core::AggregationNode::Step::kFinal,
      FunctionSignatureBuilder()
          .returnType("real")
          .argumentType("row(double,bigint)")
          .build());

  // sketch_theta and sum_data_size_for_stats are global only. Their raw-input
  // steps bind any type, which their raw input type check narrows, and their
  // merge steps bind their intermediate type. Both honor a FILTER mask: their
  // masked rows are null-injected, and nulls are neither sketched nor counted.
  auto registerReduceOnly = [&](const std::string& name,
                                const std::string& intermediateType,
                                RawInputTypeCheck rawInputTypeCheck) {
    for (auto step :
         {core::AggregationNode::Step::kSingle,
          core::AggregationNode::Step::kPartial}) {
      appendReduceAggregationFunctionForStep(
          prefix + name,
          step,
          FunctionSignatureBuilder()
              .typeVariable("T")
              .returnType(intermediateType)
              .argumentType("T")
              .build());
    }
    for (auto step :
         {core::AggregationNode::Step::kIntermediate,
          core::AggregationNode::Step::kFinal}) {
      appendReduceAggregationFunctionForStep(
          prefix + name,
          step,
          FunctionSignatureBuilder()
              .returnType(intermediateType)
              .argumentType(intermediateType)
              .build());
    }
    maskSupportedAggregations(getReduceAggregationRegistry())
        .insert(prefix + name);
    rawInputTypeChecks(getReduceAggregationRegistry())[prefix + name] =
        std::move(rawInputTypeCheck);
  };
  // Every step returns the serialized sketch the CPU function returns.
  registerReduceOnly(
      "sketch_theta", "varbinary", isThetaSketchRawInputSupported);
  // The merge steps sum the sizes of the partial results.
  registerReduceOnly(
      "sum_data_size_for_stats",
      "bigint",
      isSumDataSizeForStatsRawInputSupported);

  // array_agg takes any element type the GPU operators convert; the result
  // type check of the registry validation keeps the other types on the CPU.
  // The function is grouped only: CudfReduce has no aggregator for it, so the
  // global form stays on the CPU.
  auto registerArrayAgg = [&](core::AggregationNode::Step step,
                              const std::string& argumentType) {
    appendGroupbyAggregationFunctionForStep(
        prefix + "array_agg",
        step,
        FunctionSignatureBuilder()
            .typeVariable("T")
            .returnType("array(T)")
            .argumentType(argumentType)
            .build());
  };
  registerArrayAgg(core::AggregationNode::Step::kSingle, "T");
  registerArrayAgg(core::AggregationNode::Step::kPartial, "T");
  registerArrayAgg(core::AggregationNode::Step::kFinal, "array(T)");
  registerArrayAgg(core::AggregationNode::Step::kIntermediate, "array(T)");
  // array_agg honors a FILTER mask on the grouped path, its only one.
  maskSupportedAggregations(getGroupbyAggregationRegistry())
      .insert(prefix + "array_agg");
}

} // namespace facebook::velox::cudf_velox
