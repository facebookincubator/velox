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
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CudfAggregation.h"
#include "velox/experimental/cudf/exec/CudfReduce.h"
#include "velox/experimental/cudf/exec/DecimalAggregationHostOps.h"
#include "velox/experimental/cudf/exec/DecimalAggregationState.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ThetaSketchDevice.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/exec/Aggregate.h"
#include "velox/exec/AggregateFunctionRegistry.h"
#include "velox/exec/Task.h"
#include "velox/expression/Expr.h"
#include "velox/type/Type.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>

namespace {

using namespace facebook::velox;
using facebook::velox::cudf_velox::CountInputKind;
using facebook::velox::cudf_velox::finalizeDecimalAverage;
using facebook::velox::cudf_velox::get_output_mr;
using facebook::velox::cudf_velox::get_temp_mr;
using facebook::velox::cudf_velox::ReduceAggregator;
using facebook::velox::cudf_velox::ResolvedAggregateInfo;
using facebook::velox::cudf_velox::serializeDecimalPartialOrIntermediateState;
using facebook::velox::cudf_velox::tempMrs;
using facebook::velox::cudf_velox::validateIntermediateColumnType;
using facebook::velox::cudf_velox::withTempMr;

#define DEFINE_SIMPLE_REDUCE_AGGREGATOR(Name, name)                            \
  struct Reduce##Name##Aggregator : ReduceAggregator {                         \
    Reduce##Name##Aggregator(                                                  \
        core::AggregationNode::Step step,                                      \
        uint32_t inputIndex,                                                   \
        VectorPtr constant,                                                    \
        const TypePtr& resultType,                                             \
        std::optional<uint32_t> maskIndex)                                     \
        : ReduceAggregator(                                                    \
              step,                                                            \
              inputIndex,                                                      \
              constant,                                                        \
              resultType,                                                      \
              maskIndex) {}                                                    \
                                                                               \
    std::unique_ptr<cudf::column> doReduce(                                    \
        cudf::table_view const& input,                                         \
        TypePtr const& outputType,                                             \
        vector_size_t /* inputRowCount */,                                     \
        cuda::stream_ref stream,                                               \
        rmm::device_async_resource_ref mr) override {                          \
      auto const aggRequest =                                                  \
          cudf::make_##name##_aggregation<cudf::reduce_aggregation>();         \
      auto const cudfOutputType = cudf_velox::veloxToCudfDataType(outputType); \
      /* Mask only applies at raw input, where maskIndex is set; the           \
         injected column owns the lifetime through cudf::reduce. cudf          \
         reduce(SUM/MIN/MAX) over an all-null group yields a null              \
         scalar -> NULL, matching Velox all-excluded semantics. */             \
      auto const injected = cudf_velox::materializeMaskedColumn(               \
          input, inputIndex, maskIndex, stream, get_temp_mr());                \
      auto const reduceInput =                                                 \
          injected ? injected->view() : input.column(inputIndex);              \
      auto const resultScalar = cudf::reduce(                                  \
          reduceInput, *aggRequest, cudfOutputType, stream, tempMrs());        \
      return cudf::make_column_from_scalar(                                    \
          *resultScalar, 1, stream, withTempMr(mr));                           \
    }                                                                          \
  };

DEFINE_SIMPLE_REDUCE_AGGREGATOR(Sum, sum)
DEFINE_SIMPLE_REDUCE_AGGREGATOR(Min, min)
DEFINE_SIMPLE_REDUCE_AGGREGATOR(Max, max)

struct ReduceCountAggregator : ReduceAggregator {
  ReduceCountAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      CountInputKind inputKind,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : ReduceAggregator(step, inputIndex, nullptr, resultType, maskIndex),
        inputKind_(inputKind) {}

  std::unique_ptr<cudf::column> doReduce(
      cudf::table_view const& input,
      TypePtr const& outputType,
      vector_size_t inputRowCount,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    if (exec::isRawInput(step)) {
      int64_t count;
      switch (inputKind_) {
        case CountInputKind::kNullConstant:
          // count(<null constant>) is 0 regardless of any mask.
          count = 0;
          break;
        case CountInputKind::kCountAll:
          if (maskIndex.has_value()) {
            // count(*) FILTER(WHERE m): mask-true rows = total minus the
            // false/null rows that bools_to_mask reports as the null count.
            auto const maskCol = input.column(*maskIndex);
            auto const nullCount =
                cudf::bools_to_mask(maskCol, stream, tempMrs()).second;
            count = maskCol.size() - nullCount;
          } else {
            count = input.num_columns() > 0 ? input.num_rows() : inputRowCount;
          }
          break;
        case CountInputKind::kColumn: {
          VELOX_CHECK_GT(
              input.num_columns(),
              0,
              "count(column) requires at least one input column");
          // count(col) FILTER(WHERE m): null-inject col so validity =
          // m && valid(col), then count valid entries. Without a mask, count
          // the input column's valid entries directly.
          auto const injected = cudf_velox::materializeMaskedColumn(
              input, inputIndex, maskIndex, stream, get_temp_mr());
          auto const countCol =
              injected ? injected->view() : input.column(inputIndex);
          count = countCol.size() - countCol.null_count();
          break;
        }
        default:
          VELOX_UNREACHABLE();
      }

      auto resultScalar =
          cudf::numeric_scalar<int64_t>(count, true, stream, tempMrs());

      return cudf::make_column_from_scalar(
          resultScalar, 1, stream, withTempMr(mr));
    } else {
      // For non-raw input (intermediate/final), use sum aggregation
      auto const aggRequest =
          cudf::make_sum_aggregation<cudf::reduce_aggregation>();
      auto const cudfOutputType = cudf::data_type(cudf::type_id::INT64);
      auto const resultScalar = cudf::reduce(
          input.column(inputIndex),
          *aggRequest,
          cudfOutputType,
          stream,
          tempMrs());
      resultScalar->set_valid_async(true, stream);
      return cudf::make_column_from_scalar(
          *resultScalar, 1, stream, withTempMr(mr));
    }
  }

 private:
  CountInputKind inputKind_;
};

// Adds up the sums and the counts of avg states and returns the sum and count
// totals. Shared by the intermediate and final reduce steps.
std::pair<std::unique_ptr<cudf::scalar>, std::unique_ptr<cudf::scalar>>
mergeMeanStates(cudf::column_view const& states, cuda::stream_ref stream) {
  auto const sumAgg = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
  auto const sumCol = states.child(0);
  auto const countCol = states.child(1);
  auto sumTotal =
      cudf::reduce(sumCol, *sumAgg, sumCol.type(), stream, tempMrs());
  auto countTotal =
      cudf::reduce(countCol, *sumAgg, countCol.type(), stream, tempMrs());
  return {std::move(sumTotal), std::move(countTotal)};
}

// Builds avg's one-row ROW(sum, count) state from one-row sum and count
// columns. Shared by the partial and intermediate reduce steps.
std::unique_ptr<cudf::column> makeMeanState(
    std::unique_ptr<cudf::column> sum,
    std::unique_ptr<cudf::column> count,
    bool isNull,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto children = std::vector<std::unique_ptr<cudf::column>>();
  children.push_back(std::move(sum));
  children.push_back(std::move(count));
  return cudf::make_structs_column(
      /*num_rows=*/1,
      std::move(children),
      /*null_count=*/isNull ? 1 : 0,
      cudf::create_null_mask(
          /*size=*/1,
          isNull ? cudf::mask_state::ALL_NULL : cudf::mask_state::UNALLOCATED,
          stream,
          withTempMr(mr)),
      stream,
      withTempMr(mr));
}

struct ReduceMeanAggregator : ReduceAggregator {
  ReduceMeanAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : ReduceAggregator(step, inputIndex, constant, resultType, maskIndex) {}

  std::unique_ptr<cudf::column> doReduce(
      cudf::table_view const& input,
      TypePtr const& outputType,
      vector_size_t /* inputRowCount */,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    // Null-inject masked rows so the mean, the sum and the valid-row count
    // skip them.
    auto const injected = cudf_velox::materializeMaskedColumn(
        input, inputIndex, maskIndex, stream, get_temp_mr());
    cudf::column_view const inputColumn =
        injected ? injected->view() : input.column(inputIndex);
    switch (step) {
      case core::AggregationNode::Step::kSingle: {
        auto const aggRequest =
            cudf::make_mean_aggregation<cudf::reduce_aggregation>();
        auto const cudfOutputType = cudf_velox::veloxToCudfDataType(outputType);
        auto const resultScalar = cudf::reduce(
            inputColumn, *aggRequest, cudfOutputType, stream, tempMrs());
        return cudf::make_column_from_scalar(
            *resultScalar, 1, stream, withTempMr(mr));
      }
      case core::AggregationNode::Step::kPartial: {
        VELOX_CHECK(outputType->isRow());
        auto const& rowType = outputType->asRow();
        auto const sumType = rowType.childAt(0);
        auto const countType = rowType.childAt(1);
        auto const cudfSumType = cudf_velox::veloxToCudfDataType(sumType);
        auto const cudfCountType = cudf_velox::veloxToCudfDataType(countType);

        // sum
        auto const aggRequest =
            cudf::make_sum_aggregation<cudf::reduce_aggregation>();
        auto const sumResultScalar = cudf::reduce(
            inputColumn, *aggRequest, cudfSumType, stream, tempMrs());
        auto sumCol = cudf::make_column_from_scalar(
            *sumResultScalar, 1, stream, withTempMr(mr));

        // libcudf doesn't have a count agg for reduce. What we want is to
        // count the number of valid rows.
        auto const numValidRows = inputColumn.size() - inputColumn.null_count();
        auto countCol = cudf::make_column_from_scalar(
            cudf::numeric_scalar<int64_t>(
                numValidRows,
                /*is_valid=*/true,
                stream,
                tempMrs()),
            /*size=*/1,
            stream,
            withTempMr(mr));

        // A state with no valid row is a NULL row, as the CPU partial emits
        // it; makeSumCountState in CudfGroupby.cpp applies the same rule per
        // group.
        return makeMeanState(
            std::move(sumCol),
            std::move(countCol),
            /*isNull=*/numValidRows == 0,
            stream,
            mr);
      }
      case core::AggregationNode::Step::kIntermediate: {
        // Returns the merged state instead of dividing. GPU is required to
        // match CPU results. The CPU returns a NULL state when no rows were
        // counted.
        auto [sumTotal, countTotal] =
            mergeMeanStates(input.column(inputIndex), stream);
        auto const& count =
            static_cast<cudf::numeric_scalar<int64_t> const&>(*countTotal);
        auto const hasCountedRows =
            count.is_valid(stream) && count.value(stream) > 0;

        return makeMeanState(
            cudf::make_column_from_scalar(*sumTotal, 1, stream, withTempMr(mr)),
            cudf::make_column_from_scalar(
                *countTotal, 1, stream, withTempMr(mr)),
            /*isNull=*/!hasCountedRows,
            stream,
            mr);
      }
      case core::AggregationNode::Step::kFinal: {
        auto [sumTotal, countTotal] =
            mergeMeanStates(input.column(inputIndex), stream);
        auto const sumResultCol =
            cudf::make_column_from_scalar(*sumTotal, 1, stream, withTempMr(mr));

        // divide the sums by the counts
        auto const cudfOutputType = cudf_velox::veloxToCudfDataType(outputType);
        return cudf::binary_operation(
            *sumResultCol,
            *countTotal,
            cudf::binary_operator::DIV,
            cudfOutputType,
            stream,
            withTempMr(mr));
      }
      default:
        VELOX_NYI("Unsupported aggregation step for mean");
    }
  }
};

// Materializes reduced sum/count scalars into 1-row columns.
cudf_velox::DecimalSumStateColumns makeSumCountColumns(
    cudf::scalar const& sumScalar,
    cudf::scalar const& countScalar,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  cudf_velox::DecimalSumStateColumns cols;
  cols.sum =
      cudf::make_column_from_scalar(sumScalar, 1, stream, withTempMr(mr));
  cols.count =
      cudf::make_column_from_scalar(countScalar, 1, stream, withTempMr(mr));
  return cols;
}

cudf_velox::DecimalSumStateColumns reduceRawDecimalSumCount(
    cudf::column_view inputCol,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (inputCol.type().id() == cudf::type_id::DECIMAL64) {
    return cudf_velox::reduceDecimal64SumCount(
        inputCol, numeric::scale_type{inputCol.type().scale()}, stream, mr);
  }
  auto const sumAgg = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
  auto sumScalar =
      cudf::reduce(inputCol, *sumAgg, inputCol.type(), stream, tempMrs());
  auto countAgg = cudf::make_count_aggregation<cudf::reduce_aggregation>(
      cudf::null_policy::EXCLUDE);
  auto countScalar = cudf::reduce(
      inputCol,
      *countAgg,
      cudf::data_type{cudf::type_id::INT64},
      stream,
      tempMrs());
  return makeSumCountColumns(*sumScalar, *countScalar, stream, mr);
}

std::unique_ptr<cudf::column> partialDecimalSumCountToSerializedString(
    cudf::column_view inputCol,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto cols = reduceRawDecimalSumCount(inputCol, stream, mr);
  return serializeDecimalPartialOrIntermediateState(
      std::move(cols.sum), std::move(cols.count), stream, mr);
}

// Decodes serialized decimal SUM state, sums the per-row partial sums and
// counts, and returns them as 1-row columns. Shared by the intermediate and
// final reduce steps before re-serializing or finalizing. The merged columns
// are consumed by the caller and never leave the operator, so they come from
// the temporary memory resource.
cudf_velox::DecimalSumStateColumns mergeSerializedDecimalSumState(
    cudf::column_view inputCol,
    int32_t scale,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto const sumAgg = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
  auto sumAndCount = cudf_velox::deserializeDecimalSumState(
      inputCol, scale, stream, get_temp_mr());
  auto sumScalar = cudf::reduce(
      sumAndCount.sum->view(),
      *sumAgg,
      sumAndCount.sum->view().type(),
      stream,
      withTempMr(mr));
  auto countScalar = cudf::reduce(
      sumAndCount.count->view(),
      *sumAgg,
      cudf::data_type{cudf::type_id::INT64},
      stream,
      withTempMr(mr));
  return makeSumCountColumns(*sumScalar, *countScalar, stream, mr);
}

std::unique_ptr<cudf::column> intermediateDecimalMergeSerializedString(
    cudf::column_view inputCol,
    int32_t scale,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto merged = mergeSerializedDecimalSumState(inputCol, scale, stream, mr);
  return serializeDecimalPartialOrIntermediateState(
      std::move(merged.sum), std::move(merged.count), stream, mr);
}

std::unique_ptr<cudf::column> finalDecimalAvgFromSerializedString(
    cudf::column_view inputCol,
    int32_t scale,
    TypePtr const& resultType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto merged = mergeSerializedDecimalSumState(inputCol, scale, stream, mr);
  return finalizeDecimalAverage(
      std::move(merged.sum), std::move(merged.count), resultType, stream, mr);
}

std::unique_ptr<cudf::column> singleDecimalAvgFromRawColumn(
    cudf::column_view inputCol,
    TypePtr const& resultType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto cols = reduceRawDecimalSumCount(inputCol, stream, mr);
  return finalizeDecimalAverage(
      std::move(cols.sum), std::move(cols.count), resultType, stream, mr);
}

std::unique_ptr<cudf::column> singleOrRawDecimalSumWithCast(
    cudf::column_view inputCol,
    TypePtr const& outputType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto const cudfOutType = cudf_velox::veloxToCudfDataType(outputType);
  if (inputCol.type().id() == cudf::type_id::DECIMAL64 &&
      cudfOutType.id() == cudf::type_id::DECIMAL128) {
    return cudf_velox::reduceDecimal64SumCount(
               inputCol, numeric::scale_type{cudfOutType.scale()}, stream, mr)
        .sum;
  }
  std::unique_ptr<cudf::column> castedInput;
  if (outputType->isDecimal() && inputCol.type() != cudfOutType) {
    castedInput = cudf::cast(inputCol, cudfOutType, stream, tempMrs());
    inputCol = castedInput->view();
  }
  auto const sumAgg = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
  auto const resultScalar =
      cudf::reduce(inputCol, *sumAgg, cudfOutType, stream, tempMrs());
  return cudf::make_column_from_scalar(
      *resultScalar, 1, stream, withTempMr(mr));
}

std::unique_ptr<cudf::column> reduceIntermediateDecimalFromSerializedColumn(
    cudf::column_view inputCol,
    TypePtr const& outputType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  validateIntermediateColumnType(inputCol);
  // outputType here could be DECIMAL or VARBINARY
  auto scale = outputType->isDecimal()
      ? getDecimalPrecisionScale(*outputType).second
      : 0;
  return intermediateDecimalMergeSerializedString(inputCol, scale, stream, mr);
}

std::unique_ptr<cudf::column> reduceFinalDecimalSumFromSerializedColumn(
    cudf::column_view inputCol,
    TypePtr const& outputType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  validateIntermediateColumnType(inputCol);
  auto scale = getDecimalPrecisionScale(*outputType).second;
  auto sumAndCount = cudf_velox::deserializeDecimalSumState(
      inputCol, scale, stream, get_temp_mr());
  return singleOrRawDecimalSumWithCast(
      sumAndCount.sum->view(), outputType, stream, mr);
}

std::unique_ptr<cudf::column> reduceFinalDecimalAvgFromSerializedColumn(
    cudf::column_view inputCol,
    TypePtr const& outputType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  validateIntermediateColumnType(inputCol);
  auto scale = getDecimalPrecisionScale(*outputType).second;
  return finalDecimalAvgFromSerializedString(
      inputCol, scale, outputType, stream, mr);
}

// Decimal SUM and AVG use dedicated aggregators rather than cudf::reduce's
// built-in sum/mean: partial/intermediate state is VARBINARY-encoded sum+count
// (see DecimalAggregationState), and the final divide needs decimal half-up
// rounding.
struct ReduceDecimalSumAggregator : ReduceAggregator {
  ReduceDecimalSumAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : ReduceAggregator(step, inputIndex, constant, resultType, maskIndex) {}

  std::unique_ptr<cudf::column> doReduce(
      cudf::table_view const& input,
      TypePtr const& outputType,
      vector_size_t /* inputRowCount */,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    // Mask applies only at raw-input steps (kSingle/kPartial), where maskIndex
    // is set. Null-inject masked rows so cuDF's null-excluding sum and count
    // honor the mask; the injected column owns the lifetime through doReduce.
    auto const injected = cudf_velox::materializeMaskedColumn(
        input, inputIndex, maskIndex, stream, get_temp_mr());
    cudf::column_view inputCol =
        injected ? injected->view() : input.column(inputIndex);
    switch (step) {
      case core::AggregationNode::Step::kSingle:
        return singleOrRawDecimalSumWithCast(inputCol, outputType, stream, mr);
      case core::AggregationNode::Step::kPartial:
        return partialDecimalSumCountToSerializedString(inputCol, stream, mr);
      case core::AggregationNode::Step::kIntermediate:
        return reduceIntermediateDecimalFromSerializedColumn(
            inputCol, outputType, stream, mr);
      case core::AggregationNode::Step::kFinal:
        return reduceFinalDecimalSumFromSerializedColumn(
            inputCol, outputType, stream, mr);
      default:
        VELOX_NYI("Unsupported aggregation step for decimal sum reduce");
    }
  }
};

struct ReduceDecimalAvgAggregator : ReduceAggregator {
  ReduceDecimalAvgAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : ReduceAggregator(step, inputIndex, constant, resultType, maskIndex) {}

  std::unique_ptr<cudf::column> doReduce(
      cudf::table_view const& input,
      TypePtr const& outputType,
      vector_size_t /* inputRowCount */,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    // The sum and count behind the average must skip masked rows.
    auto const injected = cudf_velox::materializeMaskedColumn(
        input, inputIndex, maskIndex, stream, get_temp_mr());
    cudf::column_view const inputColumn =
        injected ? injected->view() : input.column(inputIndex);
    switch (step) {
      case core::AggregationNode::Step::kSingle:
        return singleDecimalAvgFromRawColumn(
            inputColumn, resultType, stream, mr);
      case core::AggregationNode::Step::kPartial:
        return partialDecimalSumCountToSerializedString(
            inputColumn, stream, mr);
      case core::AggregationNode::Step::kIntermediate:
        return reduceIntermediateDecimalFromSerializedColumn(
            inputColumn, outputType, stream, mr);
      case core::AggregationNode::Step::kFinal:
        VELOX_CHECK(
            *outputType == *resultType, "outputType/resultType mismatch");
        return reduceFinalDecimalAvgFromSerializedColumn(
            inputColumn, outputType, stream, mr);
      default:
        VELOX_NYI("Unsupported aggregation step for decimal avg reduce");
    }
  }
};

// Materializes a sketch's estimate as a one-row BIGINT column.
std::unique_ptr<cudf::column> makeEstimateColumn(
    const cudf::approx_distinct_count& sketch,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto const estimate = sketch.estimate(stream);
  return cudf::make_column_from_scalar(
      cudf::numeric_scalar<int64_t>(
          static_cast<int64_t>(estimate),
          /*is_valid=*/true,
          stream,
          tempMrs()),
      /*size=*/1,
      stream,
      withTempMr(mr));
}

struct ApproxDistinctAggregator : ReduceAggregator {
  static constexpr cudf::null_policy kNullPolicy = cudf::null_policy::EXCLUDE;
  static constexpr cudf::nan_policy kNanPolicy = cudf::nan_policy::NAN_IS_VALID;

  ApproxDistinctAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex,
      std::int32_t precision = 11) // Default 11 matches Velox's 2.3% standard
                                   // error (2^11 = 2048 buckets)
      : ReduceAggregator{step, inputIndex, constant, resultType, maskIndex},
        precision_{precision} {
    VELOX_CHECK(
        constant == nullptr,
        "ApproxDistinctAggregator does not support constant input");
  }

  std::unique_ptr<cudf::column> doReduce(
      cudf::table_view const& input,
      TypePtr const& outputType,
      vector_size_t /* inputRowCount */,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    if (exec::isRawInput(step)) {
      return doRawReduce(input, stream, mr);
    } else if (step == core::AggregationNode::Step::kIntermediate) {
      return doIntermediateReduce(input, stream, mr);
    } else {
      return doFinalReduce(input, stream, mr);
    }
  }

 private:
  std::unique_ptr<cudf::column> makeSketchColumn(
      cuda::std::span<cuda::std::byte const> sketch_bytes,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    auto sketch_size = static_cast<cudf::size_type>(sketch_bytes.size());

    cudf::size_type offsets[2] = {0, sketch_size};
    rmm::device_buffer offsets_device{2 * sizeof(cudf::size_type), stream, mr};
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        offsets_device.data(),
        offsets,
        2 * sizeof(cudf::size_type),
        cudaMemcpyHostToDevice,
        stream.get()));

    rmm::device_buffer chars_buffer{sketch_bytes.size(), stream, mr};
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        chars_buffer.data(),
        sketch_bytes.data(),
        sketch_bytes.size(),
        cudaMemcpyDeviceToDevice,
        stream.get()));

    // Sync stream before stack-allocated offsets goes out of scope
    stream.sync();

    auto offsets_column = std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::INT32},
        2,
        std::move(offsets_device),
        cudf::create_null_mask(
            0, cudf::mask_state::UNALLOCATED, stream, withTempMr(mr)),
        0);

    return cudf::make_strings_column(
        1,
        std::move(offsets_column),
        std::move(chars_buffer),
        0,
        cudf::create_null_mask(
            0, cudf::mask_state::UNALLOCATED, stream, withTempMr(mr)));
  }

  template <typename Func>
  auto mergeSketchesAndApply(
      cudf::column_view const& sketch_column,
      Func&& func,
      cuda::stream_ref stream) {
    auto strings_col = cudf::strings_column_view(sketch_column);
    auto offsets_col = strings_col.offsets();
    auto chars_ptr = strings_col.chars_begin(stream);

    auto num_offsets = sketch_column.size() + 1;
    std::vector<cudf::size_type> host_offsets(num_offsets);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        host_offsets.data(),
        offsets_col.begin<cudf::size_type>(),
        num_offsets * sizeof(cudf::size_type),
        cudaMemcpyDeviceToHost,
        stream.get()));
    stream.sync(); // Need host_offsets before proceeding

    cudf::size_type first_offset = host_offsets[0];
    cudf::size_type first_size = host_offsets[1] - first_offset;

    // Copy to mutable aligned buffer - cudf::approx_distinct_count requires
    // non-const span and proper alignment for int32 registers
    rmm::device_buffer aligned_sketch{
        static_cast<std::size_t>(first_size), stream};
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        aligned_sketch.data(),
        chars_ptr + first_offset,
        static_cast<std::size_t>(first_size),
        cudaMemcpyDeviceToDevice,
        stream.get()));

    cudf::approx_distinct_count merged_sketch(
        cuda::std::span<cuda::std::byte>(
            static_cast<cuda::std::byte*>(aligned_sketch.data()), first_size),
        precision_,
        kNullPolicy,
        kNanPolicy);

    for (cudf::size_type i = 1; i < sketch_column.size(); ++i) {
      cudf::size_type start_offset = host_offsets[i];
      cudf::size_type end_offset = host_offsets[i + 1];
      cudf::size_type size = end_offset - start_offset;

      if (size > 0) {
        rmm::device_buffer temp_sketch{static_cast<std::size_t>(size), stream};
        CUDF_CUDA_TRY(cudaMemcpyAsync(
            temp_sketch.data(),
            chars_ptr + start_offset,
            size,
            cudaMemcpyDeviceToDevice,
            stream.get()));

        merged_sketch.merge(
            cuda::std::span<cuda::std::byte>(
                static_cast<cuda::std::byte*>(temp_sketch.data()), size),
            stream);
      }
    }

    return func(merged_sketch);
  }

  // Sketches the raw input. A single step returns the estimate at once; a
  // partial step ships the sketch.
  std::unique_ptr<cudf::column> doRawReduce(
      cudf::table_view const& input,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    // Null-inject masked rows so the sketch skips them. 'inputTable' views
    // 'injected'.
    auto const injected = cudf_velox::materializeMaskedColumn(
        input, inputIndex, maskIndex, stream, get_temp_mr());
    auto const inputTable = cudf::table_view(
        {injected ? injected->view() : input.column(inputIndex)});

    cudf::approx_distinct_count sketch{
        inputTable, precision_, kNullPolicy, kNanPolicy, stream, get_temp_mr()};

    if (step == core::AggregationNode::Step::kSingle) {
      return makeEstimateColumn(sketch, stream, mr);
    }
    return makeSketchColumn(sketch.sketch(), stream, mr);
  }

  std::unique_ptr<cudf::column> doIntermediateReduce(
      cudf::table_view const& input,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    auto sketch_column = input.column(inputIndex);

    if (sketch_column.size() == 0) {
      return makeSketchColumn({}, stream, mr);
    }

    return mergeSketchesAndApply(
        sketch_column,
        [this, stream, mr](cudf::approx_distinct_count& sketch) {
          return makeSketchColumn(sketch.sketch(), stream, mr);
        },
        stream);
  }

  std::unique_ptr<cudf::column> doFinalReduce(
      cudf::table_view const& input,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    auto sketch_column = input.column(inputIndex);

    if (sketch_column.size() == 0) {
      return cudf::make_column_from_scalar(
          cudf::numeric_scalar<int64_t>(0, true, stream, tempMrs()),
          1,
          stream,
          withTempMr(mr));
    }

    return mergeSketchesAndApply(
        sketch_column,
        [stream, mr](cudf::approx_distinct_count& sketch) {
          return makeEstimateColumn(sketch, stream, mr);
        },
        stream);
  }

  std::int32_t precision_;
};

// Returns the compact image of a Theta sketch, the bytes the CPU sketch_theta
// returns as both its intermediate and its final result. A raw-input step
// sketches the non-null input rows; the other steps merge the images in the
// non-null input rows.
struct ThetaSketchAggregator : ReduceAggregator {
  ThetaSketchAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : ReduceAggregator{step, inputIndex, constant, resultType, maskIndex} {
    VELOX_CHECK(
        constant == nullptr,
        "ThetaSketchAggregator does not support constant input");
  }

  std::unique_ptr<cudf::column> doReduce(
      cudf::table_view const& input,
      TypePtr const& /* outputType */,
      vector_size_t /* inputRowCount */,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    // The mask is set at raw input only. Masked rows become null.
    auto const injected = cudf_velox::materializeMaskedColumn(
        input, inputIndex, maskIndex, stream, get_temp_mr());
    auto column = injected ? injected->view() : input.column(inputIndex);
    std::unique_ptr<cudf::table> nonNull;
    if (column.has_nulls()) {
      nonNull = cudf::drop_nulls(
          cudf::table_view({column}), {0}, stream, tempMrs());
      column = nonNull->view().column(0);
    }

    auto const image = exec::isRawInput(step)
        ? cudf_velox::detail::thetaSketchCompactImage(
              column, stream, get_temp_mr())
        : cudf_velox::detail::mergeThetaSketchCompactImages(
              column, stream, get_temp_mr());
    cudf::string_scalar const sketch{
        std::string_view{
            reinterpret_cast<char const*>(image.data()), image.size()},
        /*is_valid=*/true,
        stream,
        tempMrs()};
    return cudf::make_column_from_scalar(sketch, 1, stream, withTempMr(mr));
  }
};

// Returns the sum of the Presto serialized sizes of the non-null raw input
// rows, as the CPU sum_data_size_for_stats does: for a string, its byte length
// plus a 4-byte length field. NULL if there is no such row. The other steps sum
// these sizes.
struct SumDataSizeForStatsAggregator : ReduceAggregator {
  SumDataSizeForStatsAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : ReduceAggregator{step, inputIndex, constant, resultType, maskIndex} {
    VELOX_CHECK(
        constant == nullptr,
        "SumDataSizeForStatsAggregator does not support constant input");
    VELOX_CHECK(
        exec::isRawInput(step),
        "SumDataSizeForStatsAggregator supports raw input steps only");
  }

  std::unique_ptr<cudf::column> doReduce(
      cudf::table_view const& input,
      TypePtr const& /* outputType */,
      vector_size_t /* inputRowCount */,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    // Masked rows become null.
    auto const injected = cudf_velox::materializeMaskedColumn(
        input, inputIndex, maskIndex, stream, get_temp_mr());
    auto const column = injected ? injected->view() : input.column(inputIndex);

    int64_t const validRows = column.size() - column.null_count();
    int64_t size = 0;
    if (validRows > 0) {
      auto const lengths = cudf::strings::count_bytes(
          cudf::strings_column_view(column), stream, tempMrs());
      auto const bytes = cudf::reduce(
          lengths->view(),
          *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
          cudf::data_type{cudf::type_id::INT64},
          stream,
          tempMrs());
      size =
          static_cast<cudf::numeric_scalar<int64_t> const&>(*bytes).value(
              stream) +
          sizeof(int32_t) * validRows;
    }
    return cudf::make_column_from_scalar(
        cudf::numeric_scalar<int64_t>(size, validRows > 0, stream, tempMrs()),
        1,
        stream,
        withTempMr(mr));
  }
};

bool isSumDataSizeForStatsRawInputSupported(
    const std::vector<TypePtr>& rawInputTypes) {
  return rawInputTypes.size() == 1 &&
      (rawInputTypes[0]->isVarchar() || rawInputTypes[0]->isVarbinary());
}

bool isThetaSketchRawInputSupported(
    const std::vector<TypePtr>& rawInputTypes) {
  if (rawInputTypes.size() != 1 ||
      !cudf_velox::isTypeSupportedByCudf(rawInputTypes[0])) {
    return false;
  }
  // The CPU function has no signature for VARBINARY or for a logical type
  // other than DATE and DECIMAL, though cuDF holds them as types it supports.
  const auto& type = rawInputTypes[0];
  if (type->isVarbinary() ||
      !(type->isDate() || type->isDecimal() ||
        *type == *createScalarType(type->kind()))) {
    return false;
  }
  return cudf_velox::detail::isThetaSketchInputSupported(
      cudf_velox::veloxToCudfDataType(type).id());
}

std::unique_ptr<ReduceAggregator> createReduceAggregator(
    const ResolvedAggregateInfo& p) {
  auto const& kind = p.kind;
  auto prefix = cudf_velox::CudfConfig::getInstance().functionNamePrefix;
  // Checked before sum, whose name is a prefix of this one.
  if (kind.rfind(prefix + "sum_data_size_for_stats", 0) == 0) {
    if (exec::isRawInput(p.companionStep)) {
      return std::make_unique<SumDataSizeForStatsAggregator>(
          p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
    }
    return std::make_unique<ReduceSumAggregator>(
        p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
  } else if (kind.rfind(prefix + "sum", 0) == 0) {
    if (p.isDecimalAggregate) {
      return std::make_unique<ReduceDecimalSumAggregator>(
          p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
    }
    return std::make_unique<ReduceSumAggregator>(
        p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
  } else if (kind.rfind(prefix + "count", 0) == 0) {
    VELOX_CHECK(p.countInputKind.has_value());
    return std::make_unique<ReduceCountAggregator>(
        p.companionStep,
        p.inputIndex,
        *p.countInputKind,
        p.resultType,
        p.maskIndex);
  } else if (kind.rfind(prefix + "min", 0) == 0) {
    return std::make_unique<ReduceMinAggregator>(
        p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
  } else if (kind.rfind(prefix + "max", 0) == 0) {
    return std::make_unique<ReduceMaxAggregator>(
        p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
  } else if (kind.rfind(prefix + "avg", 0) == 0) {
    if (p.isDecimalAggregate) {
      return std::make_unique<ReduceDecimalAvgAggregator>(
          p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
    }
    return std::make_unique<ReduceMeanAggregator>(
        p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
  } else if (kind.rfind(prefix + "approx_distinct", 0) == 0) {
    return std::make_unique<ApproxDistinctAggregator>(
        p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
  } else if (kind.rfind(prefix + "sketch_theta", 0) == 0) {
    return std::make_unique<ThetaSketchAggregator>(
        p.companionStep, p.inputIndex, p.constant, p.resultType, p.maskIndex);
  } else {
    VELOX_NYI("Reduce aggregation not yet supported, kind: {}", kind);
  }
}

} // namespace

namespace facebook::velox::cudf_velox {

std::vector<std::unique_ptr<ReduceAggregator>> toReduceAggregators(
    core::AggregationNode const& aggregationNode,
    core::AggregationNode::Step step,
    TypePtr const& outputType,
    std::vector<VectorPtr> const& constants,
    std::vector<std::optional<uint32_t>> const& maskChannels) {
  auto params = resolveAggregateInfos(
      aggregationNode, step, outputType, constants, maskChannels);

  std::vector<std::unique_ptr<ReduceAggregator>> aggregators;
  aggregators.reserve(params.size());
  for (const auto& p : params) {
    aggregators.push_back(createReduceAggregator(p));
  }
  return aggregators;
}

bool canReduceAggregationBeEvaluatedByCudf(
    const core::CallTypedExpr& call,
    core::AggregationNode::Step step,
    const std::vector<TypePtr>& rawInputTypes,
    core::QueryCtx* queryCtx) {
  return canAggregationBeEvaluatedByRegistry(
      getReduceAggregationRegistry(), call, step, rawInputTypes, queryCtx);
}

bool canReduceBeEvaluatedByCudf(
    const core::AggregationNode& aggregationNode,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  const core::PlanNode* sourceNode = aggregationNode.sources().empty()
      ? nullptr
      : aggregationNode.sources()[0].get();

  // Get the aggregation step from the node
  auto step = aggregationNode.step();

  // Check supported aggregation functions using reduce registry
  for (const auto& aggregate : aggregationNode.aggregates()) {
    // Use step-aware validation that handles partial/final/intermediate steps
    if (!canReduceAggregationBeEvaluatedByCudf(
            *aggregate.call, step, aggregate.rawInputTypes, queryCtx)) {
      return false;
    }

    // `distinct` aggregations are not supported, in testing fails with "De-dup
    // before aggregation is not yet supported"
    if (aggregate.distinct) {
      return false;
    }

    if (!sortingKeysSupportedByCudf(aggregate)) {
      return false;
    }

    if (!maskSupportedByCudf(aggregate, step, getReduceAggregationRegistry())) {
      return false;
    }

    if (isCountFunctionName(aggregate.call->name())) {
      continue;
    }

    // These functions are checked on their raw input type at every step, so
    // that all steps of one aggregation run on the same side.
    const auto name = getOriginalName(aggregate.call->name());
    const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
    if (name == prefix + "sketch_theta" &&
        !isThetaSketchRawInputSupported(aggregate.rawInputTypes)) {
      return false;
    }
    if (name == prefix + "sum_data_size_for_stats" &&
        !isSumDataSizeForStatsRawInputSupported(aggregate.rawInputTypes)) {
      return false;
    }

    // Check input expressions can be evaluated by cuDF, expand the input first.
    for (const auto& input : aggregate.call->inputs()) {
      auto expandedInput = expandFieldReference(input, sourceNode);
      if (!canExprRunOnGpu(expandedInput, queryCtx, pool)) {
        return false;
      }
    }
  }

  return true;
}

CudfReduce::CudfReduce(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<core::AggregationNode const> const& aggregationNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          aggregationNode->outputType(),
          aggregationNode->id(),
          std::string{"CudfReduce"} +
              std::string{
                  core::AggregationNode::toName(aggregationNode->step())},
          nvtx3::rgb{34, 139, 34}, // Forest Green
          NvtxMethodFlag::kAddInput | NvtxMethodFlag::kGetOutput,
          std::nullopt,
          aggregationNode),
      aggregationNode_(aggregationNode),
      isPartialOutput_(
          exec::isPartialOutput(aggregationNode->step()) &&
          !hasFinalAggs(aggregationNode->aggregates())) {}

void CudfReduce::initialize() {
  Operator::initialize();

  inputType_ = aggregationNode_->sources()[0]->outputType();

  numAggregates_ = aggregationNode_->aggregates().size();
  const auto inputRowSchema = asRowType(inputType_);
  std::vector<column_index_t> emptyKeys;
  auto aggregationInput = buildAggregationInputChannels(
      *aggregationNode_, *operatorCtx_, inputRowSchema, emptyKeys);
  aggregationInputChannels_ = std::move(aggregationInput.channels);
  aggregators_ = toReduceAggregators(
      *aggregationNode_,
      aggregationNode_->step(),
      outputType_,
      aggregationInput.constants,
      aggregationInput.maskChannels);

  aggregationNode_.reset();
}

void CudfReduce::doAddInput(RowVectorPtr input) {
  if (input->size() == 0) {
    return;
  }
  numInputRows_ += input->size();

  auto cudfInput = std::dynamic_pointer_cast<cudf_velox::CudfVector>(input);
  VELOX_CHECK_NOT_NULL(cudfInput);

  inputs_.push_back(std::move(cudfInput));
}

CudfVectorPtr CudfReduce::doGlobalAggregation(
    cudf::table_view tableView,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  std::vector<std::unique_ptr<cudf::column>> resultColumns;
  resultColumns.reserve(aggregators_.size());
  for (auto i = 0; i < aggregators_.size(); i++) {
    resultColumns.push_back(
        aggregators_[i]->doReduce(
            tableView, outputType_->childAt(i), numInputRows_, stream, mr));
  }

  return std::make_shared<cudf_velox::CudfVector>(
      pool(),
      outputType_,
      1,
      std::make_unique<cudf::table>(std::move(resultColumns)),
      stream);
}

RowVectorPtr CudfReduce::doGetOutput() {
  if (finished_) {
    return nullptr;
  }

  if (!isPartialOutput_ && !noMoreInput_) {
    // Final aggregation has to wait for all batches to arrive so we cannot
    // return any results here.
    return nullptr;
  }

  if (inputs_.empty() && !noMoreInput_) {
    return nullptr;
  }

  auto stream = cudfGlobalStreamPool().get_stream();

  auto tbl = getConcatenatedTable(
      std::move(inputs_), inputType_, stream, get_temp_mr());

  // Release input data after synchronizing.
  stream.sync();
  inputs_.clear();

  if (noMoreInput_) {
    finished_ = true;
  }

  VELOX_CHECK_NOT_NULL(tbl);

  auto tableView = tbl->view().num_columns() == 0
      ? tbl->view()
      : tbl->view().select(
            aggregationInputChannels_.begin(), aggregationInputChannels_.end());
  auto output = doGlobalAggregation(tableView, stream, get_output_mr());
  if (isPartialOutput_ && !noMoreInput_) {
    numInputRows_ = 0;
  }
  return output;
}

void CudfReduce::doNoMoreInput() {
  Operator::noMoreInput();
  if (isPartialOutput_ && inputs_.empty()) {
    finished_ = true;
  }
}

void CudfReduce::doClose() {
  inputs_.clear();
  Operator::close();
}

bool CudfReduce::isFinished() {
  return finished_;
}

} // namespace facebook::velox::cudf_velox
