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

#include "velox/expression/FunctionSignature.h"

namespace facebook::velox::cudf_velox {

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

  // sketch_theta is global only. Every step returns the compact image the CPU
  // function returns. The raw input type is not limited here:
  // canReduceBeEvaluatedByCudf checks it for every step.
  for (auto step :
       {core::AggregationNode::Step::kSingle,
        core::AggregationNode::Step::kPartial}) {
    appendReduceAggregationFunctionForStep(
        prefix + "sketch_theta",
        step,
        FunctionSignatureBuilder()
            .typeVariable("T")
            .returnType("varbinary")
            .argumentType("T")
            .build());
  }
  for (auto step :
       {core::AggregationNode::Step::kIntermediate,
        core::AggregationNode::Step::kFinal}) {
    appendReduceAggregationFunctionForStep(
        prefix + "sketch_theta",
        step,
        FunctionSignatureBuilder()
            .returnType("varbinary")
            .argumentType("varbinary")
            .build());
  }
  // sketch_theta honors a FILTER mask: its masked rows are null-injected and
  // nulls are not sketched.
  maskSupportedAggregations(getReduceAggregationRegistry())
      .insert(prefix + "sketch_theta");

  // sum_data_size_for_stats is global only. Its raw input type is checked like
  // that of sketch_theta, and its other steps sum the partial sizes.
  for (auto step :
       {core::AggregationNode::Step::kSingle,
        core::AggregationNode::Step::kPartial}) {
    appendReduceAggregationFunctionForStep(
        prefix + "sum_data_size_for_stats",
        step,
        FunctionSignatureBuilder()
            .typeVariable("T")
            .returnType("bigint")
            .argumentType("T")
            .build());
  }
  for (auto step :
       {core::AggregationNode::Step::kIntermediate,
        core::AggregationNode::Step::kFinal}) {
    appendReduceAggregationFunctionForStep(
        prefix + "sum_data_size_for_stats",
        step,
        FunctionSignatureBuilder()
            .returnType("bigint")
            .argumentType("bigint")
            .build());
  }
  // Its masked rows are null-injected, and nulls have no size.
  maskSupportedAggregations(getReduceAggregationRegistry())
      .insert(prefix + "sum_data_size_for_stats");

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
