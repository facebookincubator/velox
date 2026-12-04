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
#include "velox/experimental/cudf/exec/CudfGroupby.h"
#include "velox/experimental/cudf/exec/DecimalAggregationHostOps.h"
#include "velox/experimental/cudf/exec/DecimalAggregationState.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/common/testutil/TestValue.h"
#include "velox/exec/Aggregate.h"
#include "velox/exec/AggregateFunctionRegistry.h"
#include "velox/exec/HashAggregation.h"
#include "velox/exec/HashAggregationStatNames.h"
#include "velox/exec/Task.h"
#include "velox/expression/Expr.h"
#include "velox/functions/prestosql/PrestoQueryConfig.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/std/numeric>

#include <folly/ScopeGuard.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace {

using namespace facebook::velox;
using cudf_velox::castDecimal64InputToDecimal128;
using cudf_velox::CountInputKind;
using cudf_velox::finalizeDecimalAverage;
using cudf_velox::get_output_mr;
using cudf_velox::get_temp_mr;
using cudf_velox::GroupbyAggregator;
using cudf_velox::ResolvedAggregateInfo;
using cudf_velox::serializeDecimalPartialOrIntermediateState;
using cudf_velox::StreamingGroupbyAggregator;
using cudf_velox::tempMrs;
using cudf_velox::validateIntermediateColumnType;
using cudf_velox::withTempMr;

size_t streamingGroupbySafeCapacity() {
  // libcudf encodes an in-flight row as max_distinct_keys + row_index in a
  // signed cudf::size_type. Keeping both operands at or below half of the
  // maximum also bounds the physical cuco table used by streaming_groupby.
  return static_cast<size_t>(std::numeric_limits<cudf::size_type>::max()) / 2;
}

size_t scaleStreamingGroupbyCapacity(
    size_t capacity,
    double multiplier,
    size_t safeCapacity) {
  const auto scaledCapacity = static_cast<long double>(capacity) * multiplier;
  if (scaledCapacity >= safeCapacity) {
    return safeCapacity;
  }
  return std::max<size_t>(static_cast<size_t>(std::ceil(scaledCapacity)), 1);
}

std::unique_ptr<cudf::column> castStreamingOutput(
    std::unique_ptr<cudf::column> column,
    const TypePtr& type,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const auto outputType = cudf_velox::veloxToCudfDataType(type);
  if (column->type() != outputType) {
    column = cudf::cast(*column, outputType, stream, withTempMr(mr));
  }
  return column;
}

template <auto MakeAggregation>
struct SimpleStreamingGroupbyAggregator final : StreamingGroupbyAggregator {
  SimpleStreamingGroupbyAggregator(
      column_index_t inputIndex,
      TypePtr resultType)
      : StreamingGroupbyAggregator(inputIndex, std::move(resultType)) {}

  void prepareInput(
      cudf::table_view input,
      std::vector<cudf::column_view>& preparedColumns,
      cuda::stream_ref /*stream*/) override {
    preparedInputIndex_ = prepareColumn(input, preparedColumns);
  }

  void addStreamingRequest(
      std::vector<cudf::groupby::streaming_aggregation_request>& requests)
      override {
    VELOX_CHECK(preparedInputIndex_.has_value());
    resultIndex_ = requests.size();
    requests.push_back(
        cudf::groupby::streaming_aggregation_request{
            static_cast<cudf::size_type>(*preparedInputIndex_),
            MakeAggregation()});
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    return castStreamingOutput(
        std::move(results[resultIndex_].results[0]), resultType, stream, mr);
  }

 private:
  std::optional<column_index_t> preparedInputIndex_;
  size_t resultIndex_{0};
};

using StreamingGroupbySumAggregator = SimpleStreamingGroupbyAggregator<
    &cudf::make_sum_aggregation<cudf::groupby_aggregation>>;
using StreamingGroupbyMinAggregator = SimpleStreamingGroupbyAggregator<
    &cudf::make_min_aggregation<cudf::groupby_aggregation>>;
using StreamingGroupbyMaxAggregator = SimpleStreamingGroupbyAggregator<
    &cudf::make_max_aggregation<cudf::groupby_aggregation>>;
// A final count consumes partial counts, so its streaming request is SUM.
using StreamingGroupbyCountAggregator = SimpleStreamingGroupbyAggregator<
    &cudf::make_sum_aggregation<cudf::groupby_aggregation>>;

struct StreamingGroupbyDecimalAggregator final : StreamingGroupbyAggregator {
  StreamingGroupbyDecimalAggregator(
      column_index_t inputIndex,
      TypePtr resultType,
      bool average)
      : StreamingGroupbyAggregator(inputIndex, std::move(resultType)),
        average_(average) {}

  void prepareInput(
      cudf::table_view input,
      std::vector<cudf::column_view>& preparedColumns,
      cuda::stream_ref stream) override {
    const auto scale = getDecimalPrecisionScale(*resultType).second;
    auto decoded = cudf_velox::deserializeDecimalSumState(
        input.column(inputIndex), scale, stream, get_temp_mr());
    decodedSum_ = std::move(decoded.sum);
    preparedInputIndex_ = preparedColumns.size();
    preparedColumns.push_back(decodedSum_->view());
    if (average_) {
      decodedCount_ = std::move(decoded.count);
      preparedColumns.push_back(decodedCount_->view());
    }
  }

  void releaseInput() override {
    decodedSum_.reset();
    decodedCount_.reset();
  }

  void addStreamingRequest(
      std::vector<cudf::groupby::streaming_aggregation_request>& requests)
      override {
    VELOX_CHECK(preparedInputIndex_.has_value());
    resultIndex_ = requests.size();
    requests.push_back(
        cudf::groupby::streaming_aggregation_request{
            static_cast<cudf::size_type>(*preparedInputIndex_),
            cudf::make_sum_aggregation<cudf::groupby_aggregation>()});
    if (average_) {
      requests.push_back(
          cudf::groupby::streaming_aggregation_request{
              static_cast<cudf::size_type>(*preparedInputIndex_ + 1),
              cudf::make_sum_aggregation<cudf::groupby_aggregation>()});
    }
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    auto sum = std::move(results[resultIndex_].results[0]);
    if (average_) {
      return finalizeDecimalAverage(
          std::move(sum),
          std::move(results[resultIndex_ + 1].results[0]),
          resultType,
          stream,
          mr);
    }
    return castStreamingOutput(std::move(sum), resultType, stream, mr);
  }

 private:
  const bool average_;
  std::optional<column_index_t> preparedInputIndex_;
  size_t resultIndex_{0};
  std::unique_ptr<cudf::column> decodedSum_;
  std::unique_ptr<cudf::column> decodedCount_;
};

struct StreamingGroupbyAverageAggregator final : StreamingGroupbyAggregator {
  StreamingGroupbyAverageAggregator(
      column_index_t inputIndex,
      TypePtr resultType)
      : StreamingGroupbyAggregator(inputIndex, std::move(resultType)) {}

  void prepareInput(
      cudf::table_view input,
      std::vector<cudf::column_view>& preparedColumns,
      cuda::stream_ref /*stream*/) override {
    sumInputIndex_ = prepareColumn(input, preparedColumns, 0);
    countInputIndex_ = prepareColumn(input, preparedColumns, 1);
  }

  void addStreamingRequest(
      std::vector<cudf::groupby::streaming_aggregation_request>& requests)
      override {
    VELOX_CHECK(sumInputIndex_.has_value());
    VELOX_CHECK(countInputIndex_.has_value());
    sumResultIndex_ = requests.size();
    requests.push_back(
        cudf::groupby::streaming_aggregation_request{
            static_cast<cudf::size_type>(*sumInputIndex_),
            cudf::make_sum_aggregation<cudf::groupby_aggregation>(),
        });
    countResultIndex_ = requests.size();
    requests.push_back(
        cudf::groupby::streaming_aggregation_request{
            static_cast<cudf::size_type>(*countInputIndex_),
            cudf::make_sum_aggregation<cudf::groupby_aggregation>(),
        });
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    auto sum = std::move(results[sumResultIndex_].results[0]);
    auto count = std::move(results[countResultIndex_].results[0]);
    auto average = cudf::binary_operation(
        *sum,
        *count,
        cudf::binary_operator::DIV,
        cudf_velox::veloxToCudfDataType(resultType),
        stream,
        withTempMr(mr));

    // Preserve valid NaN inputs while making AVG of an all-null group NULL.
    cudf::numeric_scalar<int64_t> zero(0, true, stream, tempMrs());
    auto hasValues = cudf::binary_operation(
        *count,
        zero,
        cudf::binary_operator::GREATER,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        tempMrs());
    auto [validity, nullCount] =
        cudf::bools_to_mask(*hasValues, stream, tempMrs());
    average->set_null_mask(std::move(*validity), nullCount);
    return average;
  }

 private:
  std::optional<column_index_t> sumInputIndex_;
  std::optional<column_index_t> countInputIndex_;
  size_t sumResultIndex_{0};
  size_t countResultIndex_{0};
};

template <auto MakeAggregation>
struct SimpleGroupbyAggregator final : GroupbyAggregator {
  SimpleGroupbyAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : GroupbyAggregator(
            step,
            inputIndex,
            std::move(constant),
            resultType,
            maskIndex) {}

  void addGroupbyRequest(
      cudf::table_view const& tbl,
      std::vector<cudf::groupby::aggregation_request>& requests,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    VELOX_CHECK(
        constant == nullptr,
        "Simple groupby aggregator does not yet support constant input");
    auto& request = requests.emplace_back();
    outputIndex_ = requests.size() - 1;
    request.values = materializeMaskedInput(tbl, inputIndex, stream, mr);
    request.aggregations.push_back(MakeAggregation());
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    return castResult(std::move(results[outputIndex_].results[0]), stream, mr);
  }

  std::unique_ptr<cudf::column> finalize(
      std::unique_ptr<cudf::column> state,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    VELOX_CHECK_EQ(step, core::AggregationNode::Step::kFinal);
    return castResult(std::move(state), stream, mr);
  }

 private:
  std::unique_ptr<cudf::column> castResult(
      std::unique_ptr<cudf::column> column,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    const auto cudfType = cudf_velox::veloxToCudfDataType(resultType);
    if (column->type() != cudfType) {
      column = cudf::cast(*column, cudfType, stream, withTempMr(mr));
    }
    return column;
  }

  uint32_t outputIndex_{0};
};

using GroupbySumAggregator = SimpleGroupbyAggregator<
    &cudf::make_sum_aggregation<cudf::groupby_aggregation>>;
using GroupbyMinAggregator = SimpleGroupbyAggregator<
    &cudf::make_min_aggregation<cudf::groupby_aggregation>>;
using GroupbyMaxAggregator = SimpleGroupbyAggregator<
    &cudf::make_max_aggregation<cudf::groupby_aggregation>>;

// Decimal SUM and AVG aggregators are separate implementations, as they need to
// handle the VARBINARY encoded intermediate state for streaming aggregation.
// Due to the packing and unpacking of that intermediate state, and the special
// handling required for the decimal divide, we cannot just use the existing
// cudf::make_mean_aggregation class. Also, unlike other aggregators, these
// classes hold state (the decoded intermediate sum and count columns and
// associated indices) in order to guarantee a lifetime constraint between
// aggregation steps.

void addDecimalSumCountRequestsAfterDecode(
    cudf::column_view encodedColumn,
    int32_t scale,
    std::vector<cudf::groupby::aggregation_request>& requests,
    cuda::stream_ref stream,
    uint32_t& sumIdx,
    uint32_t& countIdx,
    std::unique_ptr<cudf::column>& decodedSum,
    std::unique_ptr<cudf::column>& decodedCount) {
  auto sumAndCount = cudf_velox::deserializeDecimalSumState(
      encodedColumn, scale, stream, get_temp_mr());
  decodedSum.swap(sumAndCount.sum);
  decodedCount.swap(sumAndCount.count);

  sumIdx = requests.size();
  auto& sumRequest = requests.emplace_back();
  sumRequest.values = decodedSum->view();
  sumRequest.aggregations.push_back(
      cudf::make_sum_aggregation<cudf::groupby_aggregation>());

  countIdx = requests.size();
  auto& countRequest = requests.emplace_back();
  countRequest.values = decodedCount->view();
  countRequest.aggregations.push_back(
      cudf::make_sum_aggregation<cudf::groupby_aggregation>());
}

// Decodes serialized state and adds sum + count groupby requests, used by the
// intermediate step (both SUM and AVG) and the final AVG step. resultType is
// DECIMAL for final AVG and DECIMAL or VARBINARY for intermediate; VARBINARY
// carries no scale, so decode at scale 0.
void addDecimalDecodedSumCountRequests(
    cudf::table_view const& tbl,
    uint32_t inputIndex,
    const TypePtr& resultType,
    std::vector<cudf::groupby::aggregation_request>& requests,
    cuda::stream_ref stream,
    uint32_t& sumIdx,
    uint32_t& countIdx,
    std::unique_ptr<cudf::column>& decodedSum,
    std::unique_ptr<cudf::column>& decodedCount) {
  validateIntermediateColumnType(tbl.column(inputIndex));
  auto scale = resultType->isDecimal()
      ? getDecimalPrecisionScale(*resultType).second
      : 0;
  addDecimalSumCountRequestsAfterDecode(
      tbl.column(inputIndex),
      scale,
      requests,
      stream,
      sumIdx,
      countIdx,
      decodedSum,
      decodedCount);
}

void addDecimalFinalSumOnlyRequest(
    cudf::table_view const& tbl,
    uint32_t inputIndex,
    const TypePtr& resultType,
    std::vector<cudf::groupby::aggregation_request>& requests,
    cuda::stream_ref stream,
    uint32_t& sumIdx,
    std::unique_ptr<cudf::column>& decodedSum) {
  validateIntermediateColumnType(tbl.column(inputIndex));
  auto scale = getDecimalPrecisionScale(*resultType).second;
  auto& request = requests.emplace_back();
  sumIdx = requests.size() - 1;
  auto sumAndCount = cudf_velox::deserializeDecimalSumState(
      tbl.column(inputIndex), scale, stream, get_temp_mr());
  decodedSum.swap(sumAndCount.sum);
  request.values = decodedSum->view();
  request.aggregations.push_back(
      cudf::make_sum_aggregation<cudf::groupby_aggregation>());
}

void addDecimalRawPartialSingleSumRequest(
    cudf::column_view input,
    std::vector<cudf::groupby::aggregation_request>& requests,
    bool includeCountAggregation,
    cuda::stream_ref stream,
    uint32_t& sumIdx,
    std::unique_ptr<cudf::column>& castedInput) {
  auto inputView = castDecimal64InputToDecimal128(input, castedInput, stream);
  auto& request = requests.emplace_back();
  sumIdx = requests.size() - 1;
  request.values = inputView;
  request.aggregations.push_back(
      cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  if (includeCountAggregation) {
    request.aggregations.push_back(
        cudf::make_count_aggregation<cudf::groupby_aggregation>(
            cudf::null_policy::EXCLUDE));
  }
}

struct GroupbyDecimalSumAggregator : GroupbyAggregator {
  GroupbyDecimalSumAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : GroupbyAggregator(step, inputIndex, constant, resultType, maskIndex) {}

  void addGroupbyRequest(
      cudf::table_view const& tbl,
      std::vector<cudf::groupby::aggregation_request>& requests,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    if (step == core::AggregationNode::Step::kIntermediate) {
      addDecimalDecodedSumCountRequests(
          tbl,
          inputIndex,
          resultType,
          requests,
          stream,
          sumIdx_,
          countIdx_,
          decodedSum_,
          decodedCount_);
    } else if (step == core::AggregationNode::Step::kFinal) {
      addDecimalFinalSumOnlyRequest(
          tbl, inputIndex, resultType, requests, stream, sumIdx_, decodedSum_);
    } else {
      // Raw input (kPartial/kSingle): null-inject masked rows so cuDF's
      // null-excluding sum (and the partial count) honor the mask.
      // materializeMaskedInput returns the plain column when this aggregate has
      // no mask.
      addDecimalRawPartialSingleSumRequest(
          materializeMaskedInput(tbl, inputIndex, stream, mr),
          requests,
          step == core::AggregationNode::Step::kPartial,
          stream,
          sumIdx_,
          castedInput_);
    }
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    auto col = std::move(results[sumIdx_].results[0]);
    if (step == core::AggregationNode::Step::kPartial) {
      auto count = std::move(results[sumIdx_].results[1]);
      return serializeDecimalPartialOrIntermediateState(
          std::move(col), std::move(count), stream, mr);
    }
    if (step == core::AggregationNode::Step::kIntermediate) {
      auto count = std::move(results[countIdx_].results[0]);
      return serializeDecimalPartialOrIntermediateState(
          std::move(col), std::move(count), stream, mr);
    }
    auto const cudfResType = cudf_velox::veloxToCudfDataType(resultType);
    if (col->type() != cudfResType) {
      col = cudf::cast(*col, cudfResType, stream, withTempMr(mr));
    }
    return col;
  }

  std::unique_ptr<cudf::column> finalize(
      std::unique_ptr<cudf::column> state,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    VELOX_CHECK_EQ(step, core::AggregationNode::Step::kFinal);
    const auto scale = getDecimalPrecisionScale(*resultType).second;
    auto decoded = cudf_velox::deserializeDecimalSumState(
        state->view(), scale, stream, mr);
    const auto outputType = cudf_velox::veloxToCudfDataType(resultType);
    if (decoded.sum->type() != outputType) {
      return cudf::cast(*decoded.sum, outputType, stream, withTempMr(mr));
    }
    return std::move(decoded.sum);
  }

  void releaseInput() override {
    GroupbyAggregator::releaseInput();
    castedInput_.reset();
    decodedSum_.reset();
    decodedCount_.reset();
  }

 private:
  uint32_t sumIdx_{0};
  uint32_t countIdx_{0};
  std::unique_ptr<cudf::column> decodedSum_;
  std::unique_ptr<cudf::column> decodedCount_;
  // Holds the DECIMAL64->DECIMAL128 cast of raw input (kPartial/kSingle), kept
  // alive while the groupby request references its view.
  std::unique_ptr<cudf::column> castedInput_;
};

struct GroupbyDecimalAvgAggregator : GroupbyAggregator {
  GroupbyDecimalAvgAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : GroupbyAggregator(step, inputIndex, constant, resultType, maskIndex) {}

  void addGroupbyRequest(
      cudf::table_view const& tbl,
      std::vector<cudf::groupby::aggregation_request>& requests,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    if (step == core::AggregationNode::Step::kIntermediate ||
        step == core::AggregationNode::Step::kFinal) {
      addDecimalDecodedSumCountRequests(
          tbl,
          inputIndex,
          resultType,
          requests,
          stream,
          sumIdx_,
          countIdx_,
          decodedSum_,
          decodedCount_);
    } else {
      // The sum and count behind the average must skip masked rows.
      addDecimalRawPartialSingleSumRequest(
          materializeMaskedInput(tbl, inputIndex, stream, mr),
          requests,
          step == core::AggregationNode::Step::kPartial ||
              step == core::AggregationNode::Step::kSingle,
          stream,
          sumIdx_,
          castedInput_);
    }
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    auto col = std::move(results[sumIdx_].results[0]);
    if (step == core::AggregationNode::Step::kSingle) {
      auto count = std::move(results[sumIdx_].results[1]);
      return finalizeDecimalAverage(
          std::move(col), std::move(count), resultType, stream, mr);
    }
    if (step == core::AggregationNode::Step::kPartial) {
      auto count = std::move(results[sumIdx_].results[1]);
      return serializeDecimalPartialOrIntermediateState(
          std::move(col), std::move(count), stream, mr);
    }
    if (step == core::AggregationNode::Step::kIntermediate) {
      auto count = std::move(results[countIdx_].results[0]);
      return serializeDecimalPartialOrIntermediateState(
          std::move(col), std::move(count), stream, mr);
    }
    if (step == core::AggregationNode::Step::kFinal) {
      auto count = std::move(results[countIdx_].results[0]);
      return finalizeDecimalAverage(
          std::move(col), std::move(count), resultType, stream, mr);
    }
    // All four aggregation steps are handled above.
    VELOX_UNREACHABLE();
  }

  std::unique_ptr<cudf::column> finalize(
      std::unique_ptr<cudf::column> state,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    VELOX_CHECK_EQ(step, core::AggregationNode::Step::kFinal);
    const auto scale = getDecimalPrecisionScale(*resultType).second;
    auto decoded = cudf_velox::deserializeDecimalSumState(
        state->view(), scale, stream, get_temp_mr());
    return finalizeDecimalAverage(
        std::move(decoded.sum),
        std::move(decoded.count),
        resultType,
        stream,
        mr);
  }

  void releaseInput() override {
    GroupbyAggregator::releaseInput();
    castedInput_.reset();
    decodedSum_.reset();
    decodedCount_.reset();
  }

 private:
  uint32_t sumIdx_{0};
  uint32_t countIdx_{0};
  std::unique_ptr<cudf::column> decodedSum_;
  std::unique_ptr<cudf::column> decodedCount_;
  // Holds the DECIMAL64->DECIMAL128 cast of raw input (kPartial/kSingle), kept
  // alive while the groupby request references its view.
  std::unique_ptr<cudf::column> castedInput_;
};

struct GroupbyCountAggregator : GroupbyAggregator {
  GroupbyCountAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      CountInputKind inputKind,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : GroupbyAggregator(step, inputIndex, nullptr, resultType, maskIndex),
        inputKind_(inputKind) {}

  void addGroupbyRequest(
      cudf::table_view const& tbl,
      std::vector<cudf::groupby::aggregation_request>& requests,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    // kCountAll and kNullConstant both submit a count-all-rows request;
    // kNullConstant overrides the result with zeros in makeOutputColumn.
    const bool countAll = (inputKind_ != CountInputKind::kColumn);
    auto& request = requests.emplace_back();
    outputIndex_ = requests.size() - 1;
    if (exec::isRawInput(step) && maskIndex.has_value()) {
      if (countAll) {
        // count(*)/count(const) FILTER(WHERE m): count mask-true rows via a
        // validity-only column + COUNT_VALID.
        maskedCount_ = cudf_velox::maskToValidityColumn(
            tbl.column(*maskIndex), stream, mr);
        request.values = maskedCount_->view();
      } else {
        // count(col) FILTER(WHERE m): null-inject col so validity = m &&
        // valid(col).
        request.values = materializeMaskedInput(tbl, inputIndex, stream, mr);
      }
      request.aggregations.push_back(
          cudf::make_count_aggregation<cudf::groupby_aggregation>(
              cudf::null_policy::EXCLUDE));
    } else if (exec::isRawInput(step)) {
      // For raw input, count(*) can use any column (column 0) since we just
      // need a row count.
      request.values = countAll ? tbl.column(0) : tbl.column(inputIndex);
      request.aggregations.push_back(
          cudf::make_count_aggregation<cudf::groupby_aggregation>(
              countAll ? cudf::null_policy::INCLUDE
                       : cudf::null_policy::EXCLUDE));
    } else {
      // For non-raw input (intermediate/final in streaming), the input is
      // partial results; sum the partial counts.
      request.values = tbl.column(inputIndex);
      request.aggregations.push_back(
          cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    }
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    return makeCountResult(
        std::move(results[outputIndex_].results[0]), stream, mr);
  }

  std::unique_ptr<cudf::column> finalize(
      std::unique_ptr<cudf::column> state,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    VELOX_CHECK_EQ(step, core::AggregationNode::Step::kFinal);
    return makeCountResult(std::move(state), stream, mr);
  }

 private:
  std::unique_ptr<cudf::column> makeCountResult(
      std::unique_ptr<cudf::column> col,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    if (inputKind_ == CountInputKind::kNullConstant) {
      auto zero = cudf::numeric_scalar<int64_t>(0, true, stream, tempMrs());
      col = cudf::make_column_from_scalar(
          zero, col->size(), stream, withTempMr(mr));
    }
    // cudf produces int32 for count but velox expects int64.
    const auto cudfOutputType = cudf_velox::veloxToCudfDataType(resultType);
    if (col->type() != cudfOutputType) {
      col = cudf::cast(*col, cudfOutputType, stream, withTempMr(mr));
    }
    return col;
  }

  void releaseInput() override {
    GroupbyAggregator::releaseInput();
    maskedCount_.reset();
  }

 private:
  CountInputKind inputKind_;
  uint32_t outputIndex_;
  // Transient validity column for masked count(*)/count(const), valid until the
  // next addGroupbyRequest on this aggregator.
  std::unique_ptr<cudf::column> maskedCount_;
};

// Builds avg's ROW(sum, count) state. A row whose count is zero, an all-null
// or all-masked group, is NULL, as the CPU partial emits it: a CPU final takes
// a non-null row for a live accumulator and would divide zero by zero.
std::unique_ptr<cudf::column> makeSumCountState(
    std::unique_ptr<cudf::column> sum,
    std::unique_ptr<cudf::column> count,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto const size = count->size();
  cudf::numeric_scalar<int64_t> zero(
      0,
      /*is_valid=*/true,
      stream,
      tempMrs());
  auto hasRows = cudf::binary_operation(
      *count,
      zero,
      cudf::binary_operator::GREATER,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      tempMrs());
  auto [mask, numNulls] = cudf::bools_to_mask(*hasRows, stream, withTempMr(mr));
  auto nullMask = numNulls > 0
      ? std::move(*mask)
      : cudf::create_null_mask(
            0, cudf::mask_state::UNALLOCATED, stream, withTempMr(mr));

  std::vector<std::unique_ptr<cudf::column>> children;
  children.push_back(std::move(sum));
  children.push_back(std::move(count));
  return std::make_unique<cudf::column>(
      cudf::data_type(cudf::type_id::STRUCT),
      size,
      rmm::device_buffer{},
      std::move(nullMask),
      numNulls,
      std::move(children));
}

struct GroupbyMeanAggregator : GroupbyAggregator {
  GroupbyMeanAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : GroupbyAggregator(step, inputIndex, constant, resultType, maskIndex) {}

  void addGroupbyRequest(
      cudf::table_view const& tbl,
      std::vector<cudf::groupby::aggregation_request>& requests,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    // Null-inject masked rows at the raw-input steps so cuDF's null-excluding
    // mean, sum and count skip them.
    switch (step) {
      case core::AggregationNode::Step::kSingle: {
        auto& request = requests.emplace_back();
        meanIdx_ = requests.size() - 1;
        request.values = materializeMaskedInput(tbl, inputIndex, stream, mr);
        request.aggregations.push_back(
            cudf::make_mean_aggregation<cudf::groupby_aggregation>());
        break;
      }
      case core::AggregationNode::Step::kPartial: {
        auto& request = requests.emplace_back();
        sumIdx_ = requests.size() - 1;
        request.values = materializeMaskedInput(tbl, inputIndex, stream, mr);
        request.aggregations.push_back(
            cudf::make_sum_aggregation<cudf::groupby_aggregation>());
        request.aggregations.push_back(
            cudf::make_count_aggregation<cudf::groupby_aggregation>(
                cudf::null_policy::EXCLUDE));
        break;
      }
      case core::AggregationNode::Step::kIntermediate:
      case core::AggregationNode::Step::kFinal: {
        // In intermediate and final aggregation, the previously computed sum
        // and count are in the child columns of the input column. The input
        // can be a slice of a larger table, as a partition of the buffered
        // state is, and child() ignores the slice.
        const cudf::structs_column_view state{tbl.column(inputIndex)};
        auto& request = requests.emplace_back();
        sumIdx_ = requests.size() - 1;
        request.values = state.get_sliced_child(0, stream);
        request.aggregations.push_back(
            cudf::make_sum_aggregation<cudf::groupby_aggregation>());

        auto& request2 = requests.emplace_back();
        countIdx_ = requests.size() - 1;
        request2.values = state.get_sliced_child(1, stream);
        // The counts are already computed in partial aggregation, so we just
        // need to sum them up again.
        request2.aggregations.push_back(
            cudf::make_sum_aggregation<cudf::groupby_aggregation>());
        break;
      }
      default:
        VELOX_NYI("Unsupported aggregation step for mean");
    }
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    const auto& outputType = asRowType(resultType);
    switch (step) {
      case core::AggregationNode::Step::kSingle: {
        // cuDF computes the mean in double; avg over REAL is declared REAL.
        auto mean = std::move(results[meanIdx_].results[0]);
        const auto cudfType = cudf_velox::veloxToCudfDataType(resultType);
        if (mean->type() != cudfType) {
          mean = cudf::cast(*mean, cudfType, stream, withTempMr(mr));
        }
        return mean;
      }
      case core::AggregationNode::Step::kPartial: {
        auto sum = std::move(results[sumIdx_].results[0]);
        auto count = std::move(results[sumIdx_].results[1]);

        auto const cudfSumType =
            cudf_velox::veloxToCudfDataType(outputType->childAt(0));
        auto const cudfCountType =
            cudf_velox::veloxToCudfDataType(outputType->childAt(1));
        if (sum->type() != cudf::data_type(cudfSumType)) {
          sum = cudf::cast(
              *sum, cudf::data_type(cudfSumType), stream, withTempMr(mr));
        }
        if (count->type() != cudf::data_type(cudfCountType)) {
          count = cudf::cast(
              *count, cudf::data_type(cudfCountType), stream, withTempMr(mr));
        }

        return makeSumCountState(std::move(sum), std::move(count), stream, mr);
      }
      case core::AggregationNode::Step::kIntermediate: {
        // The difference between intermediate and partial is in where the
        // sum and count are coming from. In partial, since the input column is
        // the same, the sum and count are in the same agg result. In
        // intermediate, the input columns are different (it's the child
        // columns of the input column) and so the sum and count are in
        // different agg results.
        auto sum = std::move(results[sumIdx_].results[0]);
        auto count = std::move(results[countIdx_].results[0]);

        auto const cudfSumType =
            cudf_velox::veloxToCudfDataType(outputType->childAt(0));
        auto const cudfCountType =
            cudf_velox::veloxToCudfDataType(outputType->childAt(1));
        if (sum->type() != cudf::data_type(cudfSumType)) {
          sum = cudf::cast(
              *sum, cudf::data_type(cudfSumType), stream, withTempMr(mr));
        }
        if (count->type() != cudf::data_type(cudfCountType)) {
          count = cudf::cast(
              *count, cudf::data_type(cudfCountType), stream, withTempMr(mr));
        }

        return makeSumCountState(std::move(sum), std::move(count), stream, mr);
      }
      case core::AggregationNode::Step::kFinal:
        return finalizeSumCount(
            std::move(results[sumIdx_].results[0]),
            std::move(results[countIdx_].results[0]),
            stream,
            mr);
      default:
        VELOX_NYI("Unsupported aggregation step for mean");
    }
  }

  std::unique_ptr<cudf::column> finalize(
      std::unique_ptr<cudf::column> state,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    VELOX_CHECK_EQ(step, core::AggregationNode::Step::kFinal);
    VELOX_CHECK(state->type().id() == cudf::type_id::STRUCT);
    auto contents = state->release();
    VELOX_CHECK_EQ(contents.children.size(), 2);
    return finalizeSumCount(
        std::move(contents.children[0]),
        std::move(contents.children[1]),
        stream,
        mr);
  }

 private:
  std::unique_ptr<cudf::column> finalizeSumCount(
      std::unique_ptr<cudf::column> sum,
      std::unique_ptr<cudf::column> count,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    auto avg = cudf::binary_operation(
        *sum,
        *count,
        cudf::binary_operator::DIV,
        cudf_velox::veloxToCudfDataType(resultType),
        stream,
        withTempMr(mr));
    // Null out groups where count == 0 (empty groups).
    // SQL semantics require avg of an empty group to be NULL, but
    // cudf's 0/0 division produces NaN.  We mask on count rather
    // than using column_nans_to_nulls so that legitimate NaN
    // results (from NaN inputs) are preserved.
    cudf::numeric_scalar<int64_t> zero(0, true, stream, tempMrs());
    auto validMask = cudf::binary_operation(
        *count,
        zero,
        cudf::binary_operator::GREATER,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        tempMrs());
    auto [mask, nullCount] = cudf::bools_to_mask(*validMask, stream, tempMrs());
    avg->set_null_mask(std::move(*mask), nullCount);
    return avg;
  }

  // These indices are used to track where the desired result columns
  // (mean/<sum, count>) are in the output of cudf::groupby::aggregate().
  uint32_t meanIdx_;
  uint32_t sumIdx_;
  uint32_t countIdx_;
};

struct GroupbyStddevSampAggregator : GroupbyAggregator {
  GroupbyStddevSampAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex)
      : GroupbyAggregator(step, inputIndex, constant, resultType, maskIndex) {}

  void addGroupbyRequest(
      cudf::table_view const& tbl,
      std::vector<cudf::groupby::aggregation_request>& requests,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    auto& request = requests.emplace_back();
    outputIdx_ = requests.size() - 1;
    // Null-inject masked rows at the raw-input steps so cuDF's null-excluding
    // std, count, mean and M2 skip them; the merge steps carry no mask.
    request.values = materializeMaskedInput(tbl, inputIndex, stream, mr);

    switch (step) {
      case core::AggregationNode::Step::kSingle:
        // Use cuDF's built-in std aggregation with ddof=1 (sample stddev)
        request.aggregations.push_back(
            cudf::make_std_aggregation<cudf::groupby_aggregation>(1));
        break;
      case core::AggregationNode::Step::kPartial:
        // Compute count, mean, m2 from raw values
        request.aggregations.push_back(
            cudf::make_count_aggregation<cudf::groupby_aggregation>(
                cudf::null_policy::EXCLUDE));
        request.aggregations.push_back(
            cudf::make_mean_aggregation<cudf::groupby_aggregation>());
        request.aggregations.push_back(
            cudf::make_m2_aggregation<cudf::groupby_aggregation>());
        break;
      case core::AggregationNode::Step::kIntermediate:
      case core::AggregationNode::Step::kFinal:
        // Input is struct(count, mean, m2) - use MERGE_M2 to merge
        request.aggregations.push_back(
            cudf::make_merge_m2_aggregation<cudf::groupby_aggregation>());
        break;
      default:
        VELOX_NYI("Unsupported aggregation step for stddev_samp");
    }
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    switch (step) {
      case core::AggregationNode::Step::kSingle:
        return std::move(results[outputIdx_].results[0]);
      case core::AggregationNode::Step::kPartial: {
        auto count = std::move(results[outputIdx_].results[0]);
        auto mean = std::move(results[outputIdx_].results[1]);
        auto m2 = std::move(results[outputIdx_].results[2]);
        return makeM2StructColumn(
            std::move(count), std::move(mean), std::move(m2), stream, mr);
      }
      case core::AggregationNode::Step::kIntermediate: {
        auto merged = std::move(results[outputIdx_].results[0]);

        // Check if types already match expected output - avoid copies if so
        const auto& outputType = asRowType(resultType);
        auto const cudfCountType =
            cudf_velox::veloxToCudfDataType(outputType->childAt(0));
        auto const cudfMeanType =
            cudf_velox::veloxToCudfDataType(outputType->childAt(1));
        auto const cudfM2Type =
            cudf_velox::veloxToCudfDataType(outputType->childAt(2));

        auto mergedView = merged->view();
        bool typesMatch = mergedView.child(0).type() == cudfCountType &&
            mergedView.child(1).type() == cudfMeanType &&
            mergedView.child(2).type() == cudfM2Type;

        if (typesMatch) {
          // Types match - return merged directly to avoid device copies
          return merged;
        }

        // Types don't match - need to copy and cast (use output_mr since
        // these become part of the output)
        auto count = std::make_unique<cudf::column>(
            mergedView.child(0), stream, withTempMr(mr));
        auto mean = std::make_unique<cudf::column>(
            mergedView.child(1), stream, withTempMr(mr));
        auto m2 = std::make_unique<cudf::column>(
            mergedView.child(2), stream, withTempMr(mr));
        return makeM2StructColumn(
            std::move(count), std::move(mean), std::move(m2), stream, mr);
      }
      case core::AggregationNode::Step::kFinal:
        return finalizeM2State(
            std::move(results[outputIdx_].results[0]), stream, mr);
      default:
        VELOX_NYI("Unsupported aggregation step for stddev_samp");
    }
  }

  std::unique_ptr<cudf::column> finalize(
      std::unique_ptr<cudf::column> state,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    VELOX_CHECK_EQ(step, core::AggregationNode::Step::kFinal);
    return finalizeM2State(std::move(state), stream, mr);
  }

 private:
  std::unique_ptr<cudf::column> finalizeM2State(
      std::unique_ptr<cudf::column> state,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    // State is struct(count, mean, m2). Compute sqrt(m2 / (count - 1)),
    // with NULL where count < 2.
    auto stateView = state->view();
    auto countView = stateView.child(0);
    auto m2View = stateView.child(2);
    // count - 1 (binary_operation handles type promotion)
    cudf::numeric_scalar<double> one(1.0, true, stream, tempMrs());
    auto countMinus1 = cudf::binary_operation(
        countView,
        one,
        cudf::binary_operator::SUB,
        cudf::data_type{cudf::type_id::FLOAT64},
        stream,
        tempMrs());
    // m2 / (count - 1)
    auto variance = cudf::binary_operation(
        m2View,
        *countMinus1,
        cudf::binary_operator::DIV,
        cudf::data_type{cudf::type_id::FLOAT64},
        stream,
        tempMrs());
    // sqrt(variance)
    auto stddev = cudf::unary_operation(
        *variance, cudf::unary_operator::SQRT, stream, tempMrs());
    // count >= 2
    cudf::numeric_scalar<int64_t> two(2, true, stream, tempMrs());
    auto validMask = cudf::binary_operation(
        countView,
        two,
        cudf::binary_operator::GREATER_EQUAL,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        tempMrs());
    // Apply mask: where count < 2, result is NULL
    cudf::numeric_scalar<double> nullDouble(0.0, false, stream, tempMrs());
    return cudf::copy_if_else(
        *stddev, nullDouble, *validMask, stream, withTempMr(mr));
  }

  // Build a struct column with (count, mean, m2), casting to expected types.
  std::unique_ptr<cudf::column> makeM2StructColumn(
      std::unique_ptr<cudf::column> count,
      std::unique_ptr<cudf::column> mean,
      std::unique_ptr<cudf::column> m2,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    const auto& outputType = asRowType(resultType);
    auto const cudfCountType =
        cudf_velox::veloxToCudfDataType(outputType->childAt(0));
    auto const cudfMeanType =
        cudf_velox::veloxToCudfDataType(outputType->childAt(1));
    auto const cudfM2Type =
        cudf_velox::veloxToCudfDataType(outputType->childAt(2));
    if (count->type() != cudfCountType) {
      count = cudf::cast(*count, cudfCountType, stream, withTempMr(mr));
    }
    if (mean->type() != cudfMeanType) {
      mean = cudf::cast(*mean, cudfMeanType, stream, withTempMr(mr));
    }
    if (m2->type() != cudfM2Type) {
      m2 = cudf::cast(*m2, cudfM2Type, stream, withTempMr(mr));
    }

    auto const size = count->size();
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(std::move(count));
    children.push_back(std::move(mean));
    children.push_back(std::move(m2));

    return std::make_unique<cudf::column>(
        cudf::data_type(cudf::type_id::STRUCT),
        size,
        rmm::device_buffer{},
        cudf::create_null_mask(
            0, cudf::mask_state::UNALLOCATED, stream, withTempMr(mr)),
        0,
        std::move(children));
  }

  uint32_t outputIdx_;
};

// Sets the rows of 'lists' that hold no element to NULL.
std::unique_ptr<cudf::column> nullifyEmptyLists(
    std::unique_ptr<cudf::column> lists,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto sizes = cudf::lists::count_elements(
      cudf::lists_column_view{lists->view()}, stream, tempMrs());
  cudf::numeric_scalar<cudf::size_type> zero(
      0,
      /*is_valid=*/true,
      stream,
      tempMrs());
  auto nonEmpty = cudf::binary_operation(
      *sizes,
      zero,
      cudf::binary_operator::GREATER,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      tempMrs());
  auto [mask, numNulls] =
      cudf::bools_to_mask(*nonEmpty, stream, withTempMr(mr));
  if (numNulls > 0) {
    lists->set_null_mask(std::move(*mask), numNulls);
  }
  return lists;
}

// Collects each group's values into one list for Presto's array_agg, nulls
// included unless the session sets presto.array_agg.ignore_nulls, and merges
// the lists of partial results. The rows a FILTER mask excludes are left out.
// A group without elements yields NULL at every step, as the CPU function
// does.
struct GroupbyArrayAggAggregator final : GroupbyAggregator {
  GroupbyArrayAggAggregator(
      core::AggregationNode::Step step,
      uint32_t inputIndex,
      VectorPtr constant,
      const TypePtr& resultType,
      std::optional<uint32_t> maskIndex,
      bool ignoreNulls)
      : GroupbyAggregator(
            step,
            inputIndex,
            std::move(constant),
            resultType,
            maskIndex),
        ignoreNulls_(ignoreNulls) {}

  void addGroupbyRequest(
      cudf::table_view const& table,
      std::vector<cudf::groupby::aggregation_request>& requests,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    VELOX_CHECK_NULL(constant, "array_agg does not support constant input");
    auto& request = requests.emplace_back();
    outputIndex_ = requests.size() - 1;
    if (exec::isRawInput(step)) {
      // Masked rows are made null, on the values when nulls are dropped and on
      // a one-field struct around them otherwise, so EXCLUDE leaves them out.
      request.values = nullMaskedRows(table, stream);
      request.aggregations.push_back(
          cudf::make_collect_list_aggregation<cudf::groupby_aggregation>(
              ignoreNulls_ || maskIndex.has_value()
                  ? cudf::null_policy::EXCLUDE
                  : cudf::null_policy::INCLUDE));
      return;
    }
    request.values = mergeInput(table.column(inputIndex), stream, mr);
    request.aggregations.push_back(
        cudf::make_merge_lists_aggregation<cudf::groupby_aggregation>());
  }

  std::unique_ptr<cudf::column> makeOutputColumn(
      std::vector<cudf::groupby::aggregation_result>& results,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) override {
    auto lists = std::move(results[outputIndex_].results[0]);
    if (maskIndex.has_value() && !ignoreNulls_) {
      // Unwraps the one-field struct of nullMaskedRows().
      const auto numGroups = lists->size();
      auto contents = lists->release();
      auto fields =
          contents.children[cudf::lists_column_view::child_column_index]
              ->release()
              .children;
      lists = cudf::make_lists_column(
          numGroups,
          std::move(
              contents.children[cudf::lists_column_view::offsets_column_index]),
          std::move(fields[0]),
          0,
          std::move(*contents.null_mask));
    }
    // A raw-input step leaves a group without elements only when it drops
    // nulls or masked rows; a merge step whenever the group had NULL and empty
    // lists alone.
    if (ignoreNulls_ || maskIndex.has_value() || !exec::isRawInput(step)) {
      return nullifyEmptyLists(std::move(lists), stream, mr);
    }
    return lists;
  }

  std::unique_ptr<cudf::column> finalize(
      std::unique_ptr<cudf::column> /*state*/,
      cuda::stream_ref /*stream*/,
      rmm::device_async_resource_ref /*mr*/) override {
    // Only incremental aggregation finalizes a buffered state, and a node
    // with this aggregator never aggregates incrementally.
    VELOX_UNREACHABLE("array_agg is not aggregated incrementally");
  }

  bool stateGrowsWithInput() const override {
    return true;
  }

  void releaseInput() override {
    GroupbyAggregator::releaseInput();
    purgedInput_.reset();
    maskedRowNulls_.reset();
  }

 private:
  // Returns the input column with its masked-out rows made null, on a
  // one-field struct around the input when nulls are kept and on the input
  // itself otherwise. Only a new null mask is built, which works for every
  // element type, and the view keeps the input's data and children.
  cudf::column_view nullMaskedRows(
      cudf::table_view const& table,
      cuda::stream_ref stream) {
    const auto input = table.column(inputIndex);
    if (!maskIndex.has_value()) {
      return input;
    }
    // The new null mask starts at row 0, as the data of a CudfVector column
    // does.
    VELOX_CHECK_EQ(input.offset(), 0, "array_agg input has a row offset");
    auto [rowMask, nullCount] =
        cudf::bools_to_mask(table.column(*maskIndex), stream, tempMrs());
    maskedRowNulls_ = std::move(rowMask);
    if (!ignoreNulls_) {
      // The child keeps its null values, so EXCLUDE drops the masked rows
      // alone.
      return cudf::column_view(
          cudf::data_type{cudf::type_id::STRUCT},
          input.size(),
          nullptr,
          reinterpret_cast<const cudf::bitmask_type*>(maskedRowNulls_->data()),
          nullCount,
          0,
          {input});
    }
    if (input.nullable()) {
      const std::vector<const cudf::bitmask_type*> masks{
          reinterpret_cast<const cudf::bitmask_type*>(maskedRowNulls_->data()),
          input.null_mask()};
      const std::vector<cudf::size_type> beginBits{0, 0};
      auto [combined, combinedNullCount] =
          cudf::bitmask_and(masks, beginBits, input.size(), stream, tempMrs());
      maskedRowNulls_ =
          std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(
              std::move(combined));
      nullCount = combinedNullCount;
    }
    return cudf::column_view(
        input.type(),
        input.size(),
        input.head<void>(),
        reinterpret_cast<const cudf::bitmask_type*>(maskedRowNulls_->data()),
        nullCount,
        0,
        std::vector<cudf::column_view>(input.child_begin(), input.child_end()));
  }

  // Returns 'lists' as a column view without a null mask, which cuDF requires
  // of a merge_lists input. A NULL row becomes an empty list; its elements are
  // dropped first when it still spans some.
  cudf::column_view mergeInput(
      cudf::column_view const& lists,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    if (!lists.nullable()) {
      return lists;
    }
    auto view = lists;
    if (lists.has_nulls() && cudf::has_nonempty_nulls(lists, stream)) {
      purgedInput_ = cudf::purge_nonempty_nulls(lists, stream, withTempMr(mr));
      view = purgedInput_->view();
    }
    return cudf::column_view(
        view.type(),
        view.size(),
        /*data=*/nullptr,
        /*null_mask=*/nullptr,
        /*null_count=*/0,
        view.offset(),
        {view.child(0), view.child(1)});
  }

  // Drops null values at the raw-input steps, per
  // presto.array_agg.ignore_nulls.
  const bool ignoreNulls_;
  // Index of this aggregate's request in the groupby results.
  uint32_t outputIndex_{0};
  // Keeps a merge input whose NULL rows were emptied alive until
  // releaseInput().
  std::unique_ptr<cudf::column> purgedInput_;
  // Keeps the null mask of nullMaskedRows() alive until releaseInput().
  std::unique_ptr<cuda::device_buffer<cudf::bitmask_type>> maskedRowNulls_;
};

std::unique_ptr<GroupbyAggregator> createGroupbyAggregator(
    const ResolvedAggregateInfo& aggregate,
    const core::QueryConfig& queryConfig) {
  auto const& kind = aggregate.kind;
  auto prefix = cudf_velox::CudfConfig::getInstance().functionNamePrefix;
  if (kind.rfind(prefix + "sum", 0) == 0) {
    if (aggregate.isDecimalAggregate) {
      return std::make_unique<GroupbyDecimalSumAggregator>(
          aggregate.companionStep,
          aggregate.inputIndex,
          aggregate.constant,
          aggregate.resultType,
          aggregate.maskIndex);
    }
    return std::make_unique<GroupbySumAggregator>(
        aggregate.companionStep,
        aggregate.inputIndex,
        aggregate.constant,
        aggregate.resultType,
        aggregate.maskIndex);
  } else if (kind.rfind(prefix + "count", 0) == 0) {
    VELOX_CHECK(aggregate.countInputKind.has_value());
    return std::make_unique<GroupbyCountAggregator>(
        aggregate.companionStep,
        aggregate.inputIndex,
        *aggregate.countInputKind,
        aggregate.resultType,
        aggregate.maskIndex);
  } else if (kind.rfind(prefix + "min", 0) == 0) {
    return std::make_unique<GroupbyMinAggregator>(
        aggregate.companionStep,
        aggregate.inputIndex,
        aggregate.constant,
        aggregate.resultType,
        aggregate.maskIndex);
  } else if (kind.rfind(prefix + "max", 0) == 0) {
    return std::make_unique<GroupbyMaxAggregator>(
        aggregate.companionStep,
        aggregate.inputIndex,
        aggregate.constant,
        aggregate.resultType,
        aggregate.maskIndex);
  } else if (kind.rfind(prefix + "avg", 0) == 0) {
    if (aggregate.isDecimalAggregate) {
      return std::make_unique<GroupbyDecimalAvgAggregator>(
          aggregate.companionStep,
          aggregate.inputIndex,
          aggregate.constant,
          aggregate.resultType,
          aggregate.maskIndex);
    }
    return std::make_unique<GroupbyMeanAggregator>(
        aggregate.companionStep,
        aggregate.inputIndex,
        aggregate.constant,
        aggregate.resultType,
        aggregate.maskIndex);
  } else if (kind.rfind(prefix + "array_agg", 0) == 0) {
    return std::make_unique<GroupbyArrayAggAggregator>(
        aggregate.companionStep,
        aggregate.inputIndex,
        aggregate.constant,
        aggregate.resultType,
        aggregate.maskIndex,
        functions::prestosql::PrestoQueryConfig{queryConfig}
            .arrayAggIgnoreNulls());
  } else if (kind.rfind(prefix + "stddev_samp", 0) == 0) {
    return std::make_unique<GroupbyStddevSampAggregator>(
        aggregate.companionStep,
        aggregate.inputIndex,
        aggregate.constant,
        aggregate.resultType,
        aggregate.maskIndex);
  } else if (kind.rfind(prefix + "stddev", 0) == 0) {
    // stddev is an alias for stddev_samp
    return std::make_unique<GroupbyStddevSampAggregator>(
        aggregate.companionStep,
        aggregate.inputIndex,
        aggregate.constant,
        aggregate.resultType,
        aggregate.maskIndex);
  } else {
    VELOX_NYI("Aggregation not yet supported, kind: {}", kind);
  }
}

std::unique_ptr<StreamingGroupbyAggregator> createStreamingGroupbyAggregator(
    const ResolvedAggregateInfo& aggregate,
    column_index_t inputIndex,
    const TypePtr& inputType,
    const TypePtr& resultType) {
  if (aggregate.constant != nullptr || aggregate.maskIndex.has_value()) {
    return nullptr;
  }

  const auto prefix = cudf_velox::CudfConfig::getInstance().functionNamePrefix;
  if (aggregate.isDecimalAggregate) {
    const bool average = aggregate.kind == prefix + "avg";
    if (aggregate.kind != prefix + "sum" && !average) {
      return nullptr;
    }
    const auto scale = getDecimalPrecisionScale(*resultType).second;
    if (!cudf::groupby::is_streaming_groupby_supported(
            cudf::data_type{cudf::type_id::DECIMAL128, -scale},
            cudf::aggregation::SUM) ||
        (average &&
         !cudf::groupby::is_streaming_groupby_supported(
             cudf::data_type{cudf::type_id::INT64}, cudf::aggregation::SUM))) {
      return nullptr;
    }
    return std::make_unique<StreamingGroupbyDecimalAggregator>(
        inputIndex, resultType, average);
  }
  if (aggregate.kind == prefix + "sum") {
    if (!cudf::groupby::is_streaming_groupby_supported(
            cudf_velox::veloxToCudfDataType(inputType),
            cudf::aggregation::SUM)) {
      return nullptr;
    }
    return std::make_unique<StreamingGroupbySumAggregator>(
        inputIndex, resultType);
  }
  if (aggregate.kind == prefix + "min") {
    if (!cudf::groupby::is_streaming_groupby_supported(
            cudf_velox::veloxToCudfDataType(inputType),
            cudf::aggregation::MIN)) {
      return nullptr;
    }
    return std::make_unique<StreamingGroupbyMinAggregator>(
        inputIndex, resultType);
  }
  if (aggregate.kind == prefix + "max") {
    if (!cudf::groupby::is_streaming_groupby_supported(
            cudf_velox::veloxToCudfDataType(inputType),
            cudf::aggregation::MAX)) {
      return nullptr;
    }
    return std::make_unique<StreamingGroupbyMaxAggregator>(
        inputIndex, resultType);
  }
  if (aggregate.kind == prefix + "count") {
    if (!cudf::groupby::is_streaming_groupby_supported(
            cudf_velox::veloxToCudfDataType(inputType),
            cudf::aggregation::SUM)) {
      return nullptr;
    }
    return std::make_unique<StreamingGroupbyCountAggregator>(
        inputIndex, resultType);
  }
  if (aggregate.kind == prefix + "avg") {
    if (inputType->kind() != TypeKind::ROW) {
      return nullptr;
    }
    const auto inputRowType = asRowType(inputType);
    if (inputRowType->size() != 2 ||
        !cudf::groupby::is_streaming_groupby_supported(
            cudf_velox::veloxToCudfDataType(inputRowType->childAt(0)),
            cudf::aggregation::SUM) ||
        !cudf::groupby::is_streaming_groupby_supported(
            cudf_velox::veloxToCudfDataType(inputRowType->childAt(1)),
            cudf::aggregation::SUM)) {
      return nullptr;
    }
    return std::make_unique<StreamingGroupbyAverageAggregator>(
        inputIndex, resultType);
  }
  return nullptr;
}

} // namespace

namespace facebook::velox::cudf_velox {

column_index_t StreamingGroupbyAggregator::prepareColumn(
    cudf::table_view input,
    std::vector<cudf::column_view>& preparedColumns,
    std::optional<column_index_t> childIndex) const {
  VELOX_CHECK_LT(inputIndex, input.num_columns());
  auto column = input.column(inputIndex);
  if (childIndex.has_value()) {
    VELOX_CHECK_LT(*childIndex, column.num_children());
    column = column.child(*childIndex);
  }
  VELOX_CHECK_EQ(column.size(), input.num_rows());
  preparedColumns.push_back(column);
  return static_cast<column_index_t>(preparedColumns.size() - 1);
}

cudf::column_view GroupbyAggregator::materializeMaskedInput(
    cudf::table_view const& tbl,
    uint32_t valueIdx,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (!maskIndex.has_value()) {
    return tbl.column(valueIdx);
  }
  VELOX_CHECK(exec::isRawInput(step), "mask only valid at raw-input steps");
  maskedValues_ = materializeMaskedColumn(tbl, valueIdx, maskIndex, stream, mr);
  return maskedValues_->view();
}

namespace {

// One leaf of the buffered aggregation state. Holds exactly one merged
// kIntermediate state per grouping key.
struct GroupbyLeafState final : public BufferedState {
  explicit GroupbyLeafState(InputChunk chunk) : chunk(std::move(chunk)) {}

  InputChunk chunk;
};

} // namespace

class CudfGroupby::GroupbyBufferedStateOps final : public BufferedStateOps {
 public:
  explicit GroupbyBufferedStateOps(CudfGroupby& owner) : owner_(owner) {
    keyIndices_.reserve(owner_.groupingKeyOutputChannels_.size());
    for (auto keyIndex : owner_.groupingKeyOutputChannels_) {
      keyIndices_.push_back(static_cast<cudf::size_type>(keyIndex));
    }
  }

  InputChunk prepareInput(CudfVectorPtr rawInput) override {
    auto stream = rawInput->stream();
    auto permutedInputView = rawInput->getTableView().select(
        owner_.aggregationInputChannels_.begin(),
        owner_.aggregationInputChannels_.end());

    if (owner_.isPartialOutput_) {
      // Handles both kPartial and kIntermediate aggregation steps.
      auto compacted = owner_.doGroupByAggregation(
          permutedInputView,
          owner_.groupingKeyOutputChannels_,
          owner_.aggregators_,
          owner_.bufferedResultType_,
          stream,
          get_output_mr());
      return compacted
          ? makeOwnedChunk(std::move(compacted), owner_.bufferedResultType_)
          : InputChunk{};
    }

    if (isFinalStep()) {
      // Here we can avoid one initial compaction because the input and buffered
      // result type are the same but possibly permuted. The chunk is merged
      // into its leaf by one concatenate and re-aggregation, or compacted in
      // createLeaf() when it starts a leaf.
      //
      // Note: When the input batch has low cardinality, this can result in an
      // InputChunk that doesn't split easily when needed in
      // PartitionedBufferedState::splitLeafAndAddInput. But that's okay because
      // it's rare that we get low cardinality data that is not sufficiently
      // compacted in the partial aggregation step that always precedes a final
      // aggregation operator. Avoiding an additional groupby here is more
      // important for performance reasons

      // TODO (dm): Investigate introspecting the batch data with lightweight
      // functions like HLL to see if we can made a dynamic runtime decision on
      // pre-compacting the input.
      return makeBorrowedChunk(
          std::move(rawInput), owner_.bufferedResultType_, permutedInputView);
    }

    // kSingle step.
    auto compacted = owner_.doGroupByAggregation(
        permutedInputView,
        owner_.groupingKeyOutputChannels_,
        owner_.partialAggregators_,
        owner_.bufferedResultType_,
        stream,
        get_output_mr());
    return compacted
        ? makeOwnedChunk(std::move(compacted), owner_.bufferedResultType_)
        : InputChunk{};
  }

  size_t estimatedMergedRowUpperBound(
      const BufferedState& leaf,
      const InputChunk& input) const override {
    return asLeafState(leaf).chunk.size() + input.size();
  }

  uint64_t estimatedMergedBytesUpperBound(
      const BufferedState& leaf,
      const InputChunk& input) const override {
    return asLeafState(leaf).chunk.flatSize + input.flatSize;
  }

  std::unique_ptr<BufferedState> createLeaf(InputChunk input) override {
    if (isFinalStep()) {
      // A final step's input is not compacted in prepareInput(), and a leaf
      // must hold one merged state per key so that finalizeLeaf() does not
      // have to regroup.
      auto compacted = owner_.doGroupByAggregation(
          input.view,
          owner_.groupingKeyOutputChannels_,
          owner_.intermediateAggregators_,
          owner_.bufferedResultType_,
          input.stream,
          get_output_mr());
      if (!compacted) {
        return nullptr;
      }
      input = makeOwnedChunk(std::move(compacted), owner_.bufferedResultType_);
    }
    return std::make_unique<GroupbyLeafState>(std::move(input));
  }

  void addInputToLeaf(BufferedState& leaf, InputChunk input) override {
    auto& groupbyLeaf = asLeafState(leaf);
    groupbyLeaf.chunk =
        mergeChunks(std::move(groupbyLeaf.chunk), std::move(input));
  }

  size_t releaseMostlyUnusedTables(BufferedState& leaf) override {
    auto& chunk = asLeafState(leaf).chunk;
    if (!chunk.onMostlyUnusedTable()) {
      return 0;
    }
    const auto numRows = chunk.size();
    std::vector<InputChunk> slice;
    slice.push_back(std::move(chunk));
    chunk = copyChunks(std::move(slice));
    return numRows;
  }

  size_t leafRowCount(const BufferedState& leaf) const override {
    return asLeafState(leaf).chunk.size();
  }

  uint64_t leafFlatSize(const BufferedState& leaf) const override {
    return asLeafState(leaf).chunk.flatSize;
  }

  std::vector<InputChunk> routeInput(
      const InputChunk& input,
      const HashRouting& routing) override {
    return routeChunkByHash(input, routing, get_output_mr());
  }

  std::vector<std::unique_ptr<BufferedState>> repartitionLeaf(
      std::unique_ptr<BufferedState> leaf,
      const HashRouting& routing) override {
    auto partitions = routeInput(asLeafState(*leaf).chunk, routing);
    // The partitions are a copy of the leaf's rows.
    leaf.reset();

    std::vector<std::unique_ptr<BufferedState>> leaves(routing.numTargets());
    for (int32_t i = 0; i < routing.numTargets(); ++i) {
      if (!partitions[i].empty()) {
        leaves[i] =
            std::make_unique<GroupbyLeafState>(std::move(partitions[i]));
      }
    }
    return leaves;
  }

  CudfVectorPtr finalizeLeaf(std::unique_ptr<BufferedState> leaf) override {
    auto chunk = std::move(asLeafState(*leaf).chunk);
    leaf.reset();
    // A leaf that is a slice of a table it shares with the other partitions of
    // a split is copied out, so that the columns can be released one by one.
    auto state = releaseChunk(std::move(chunk));

    if (owner_.isPartialOutput_) {
      return state;
    }
    auto& finalAggregators =
        owner_.isSingleStep_ ? owner_.finalAggregators_ : owner_.aggregators_;
    return owner_.finalizeGroupedStates(std::move(state), finalAggregators);
  }

  const std::vector<cudf::size_type>& keyIndices() const override {
    return keyIndices_;
  }

 private:
  CudfGroupby& owner_;
  std::vector<cudf::size_type> keyIndices_;

  bool isFinalStep() const {
    return !owner_.isPartialOutput_ && !owner_.isSingleStep_;
  }

  GroupbyLeafState& asLeafState(BufferedState& leaf) const {
    return static_cast<GroupbyLeafState&>(leaf);
  }

  const GroupbyLeafState& asLeafState(const BufferedState& leaf) const {
    return static_cast<const GroupbyLeafState&>(leaf);
  }

  // Merges the incoming chunk 'right' into the leaf chunk 'left' with one
  // concatenate and re-aggregation.
  InputChunk mergeChunks(InputChunk left, InputChunk right) const {
    VELOX_CHECK(!left.empty());
    VELOX_CHECK(!right.empty());

    if (isFinalStep()) {
      common::testutil::TestValue::adjust(
          "CudfGroupby::computeFinalGroupbyIncrementally::beforeConcatenate",
          &left.owner);
    }
    auto stream = left.stream;
    std::unique_ptr<cudf::table> concatenatedTable;
    {
      std::vector<cudf::table_view> views{left.view, right.view};
      std::vector<cuda::stream_ref> inputStreams{left.stream, right.stream};
      concatenatedTable =
          concatenateViews(views, inputStreams, stream, get_temp_mr());
    }
    // The concatenation owns a replacement for both chunks. Release them
    // before the re-aggregation allocates its working and output buffers, so
    // the copied-from state is not part of the peak. concatenateViews() made
    // the chunks' streams wait for the concatenation, so the frees cannot race
    // the copy.
    left = InputChunk{};
    right = InputChunk{};
    if (isFinalStep()) {
      common::testutil::TestValue::adjust(
          "CudfGroupby::computeFinalGroupbyIncrementally::beforeAggregate",
          &left.owner);
    }

    auto merged = owner_.doGroupByAggregation(
        concatenatedTable->view(),
        owner_.groupingKeyOutputChannels_,
        owner_.intermediateAggregators_,
        owner_.bufferedResultType_,
        stream,
        get_output_mr());
    return merged
        ? makeOwnedChunk(std::move(merged), owner_.bufferedResultType_)
        : InputChunk{};
  }
};

namespace {

// One leaf of the buffered state of a streaming final aggregation: one libcudf
// streaming_groupby table.
struct StreamingGroupbyLeafState final : public BufferedState {
  std::unique_ptr<cudf::groupby::streaming_groupby> groupby;
  // max_distinct_keys of 'groupby'.
  size_t capacity{0};
  // Flat size and rows of the chunks that were aggregated into 'groupby'.
  uint64_t inputBytes{0};
  size_t inputRows{0};
};

} // namespace

// Keeps the buffered state of a streaming final aggregation in
// streaming_groupby tables. A chunk is a prepared input: the grouping keys,
// then the columns that the streaming requests read.
class CudfGroupby::StreamingGroupbyBufferedStateOps final
    : public BufferedStateOps {
 public:
  StreamingGroupbyBufferedStateOps(
      CudfGroupby& owner,
      size_t maxKeysPerLeaf,
      uint64_t maxBytesPerLeaf)
      : owner_(owner),
        maxKeysPerLeaf_(maxKeysPerLeaf),
        maxBytesPerLeaf_(maxBytesPerLeaf) {
    // makeStreamingGroupbyInputView() puts the keys first.
    keyIndices_.resize(owner_.groupingKeyInputChannels_.size());
    std::iota(keyIndices_.begin(), keyIndices_.end(), 0);
  }

  InputChunk prepareInput(CudfVectorPtr rawInput) override {
    const auto stream = stateStream();
    const auto view =
        owner_.makeStreamingGroupbyInputView(rawInput->getTableView(), stream);
    if (preparedTypes_.empty()) {
      setPreparedTypes(view);
    }
    const auto flatSize = rawInput->estimateFlatSize();
    return InputChunk{
        rawInput->pool(),
        nullptr,
        view,
        stream,
        std::move(rawInput),
        nullptr,
        flatSize};
  }

  size_t estimatedMergedRowUpperBound(
      const BufferedState& leaf,
      const InputChunk& input) const override {
    return leafRowCount(leaf) + input.size();
  }

  uint64_t estimatedMergedBytesUpperBound(
      const BufferedState& leaf,
      const InputChunk& input) const override {
    const auto& state = asLeafState(leaf);
    // A table that takes the input needs room for every input row, as if
    // none of them had a key that it already holds.
    const auto numKeys = leafRowCount(leaf) + input.size();
    return tableBytes(std::max(state.capacity, numKeys)) +
        keyBytes(
               numKeys,
               state.inputBytes + input.flatSize,
               state.inputRows + input.size());
  }

  std::optional<LeafSizeBound> newLeafSizeUpperBound(
      const InputChunk& input) const override {
    // createLeaf() allocates a table with room for every input row before
    // it has seen their keys.
    return LeafSizeBound{
        input.size(),
        tableBytes(input.size()) +
            keyBytes(input.size(), input.flatSize, input.size())};
  }

  std::unique_ptr<BufferedState> createLeaf(InputChunk input) override {
    auto leaf = std::make_unique<StreamingGroupbyLeafState>();
    leaf->inputBytes = input.flatSize;
    leaf->inputRows = input.size();
    // max_distinct_keys is a logical capacity. libcudf's 0.5 cuco load factor
    // allocates roughly two physical hash slots per logical key. The
    // configured multiplier controls both this initial logical headroom and
    // subsequent geometric growth, within the byte limit.
    leaf->capacity = limitCapacityByBytes(
        limitHeadroomByKeys(
            scaleStreamingGroupbyCapacity(
                input.size(),
                capacityMultiplier(),
                streamingGroupbySafeCapacity()),
            input.size()),
        input.size(),
        *leaf);
    leaf->groupby = owner_.createStreamingGroupby(leaf->capacity);
    leaf->groupby->aggregate(input.view, input.stream);
    return leaf;
  }

  void addInputToLeaf(BufferedState& leaf, InputChunk input) override {
    auto& state = asLeafState(leaf);
    const auto requiredCapacity = leafRowCount(leaf) + input.size();
    state.inputBytes += input.flatSize;
    state.inputRows += input.size();
    if (requiredCapacity <= state.capacity) {
      state.groupby->aggregate(input.view, input.stream);
      return;
    }

    const auto safeCapacity = streamingGroupbySafeCapacity();
    VELOX_CHECK_LE(requiredCapacity, safeCapacity);
    const auto geometricCapacity = scaleStreamingGroupbyCapacity(
        state.capacity, capacityMultiplier(), safeCapacity);
    // Growing geometrically must not be what takes the table past the byte
    // limit.
    const auto newCapacity = limitCapacityByBytes(
        limitHeadroomByKeys(
            std::min(
                std::max(requiredCapacity, geometricCapacity), safeCapacity),
            requiredCapacity),
        requiredCapacity,
        state);

    // Overflow invalidates streaming_groupby. Grow transactionally before
    // insertion, aggregate the new batch into the replacement, then merge the
    // old valid state. The conservative distinct+rows bound guarantees that
    // neither operation can overflow the replacement.
    auto replacement = owner_.createStreamingGroupby(newCapacity);
    replacement->aggregate(input.view, input.stream);
    replacement->merge(*state.groupby, input.stream);
    // streaming_groupby's destructor has no stream parameter. Ensure the
    // merge has finished reading the old persistent state before dropping it.
    input.stream.sync();
    state.groupby = std::move(replacement);
    state.capacity = newCapacity;

    owner_.stats_.wlock()->addRuntimeStat(
        std::string{kStreamingGroupbyRebuildsStat}, RuntimeCounter(1));
  }

  size_t leafRowCount(const BufferedState& leaf) const override {
    return static_cast<size_t>(asLeafState(leaf).groupby->distinct_keys());
  }

  uint64_t leafFlatSize(const BufferedState& leaf) const override {
    const auto& state = asLeafState(leaf);
    return tableBytes(state.capacity) +
        keyBytes(leafRowCount(leaf), state.inputBytes, state.inputRows);
  }

  std::vector<InputChunk> routeInput(
      const InputChunk& input,
      const HashRouting& routing) override {
    return routeChunkByHash(input, routing, get_temp_mr());
  }

  std::vector<std::unique_ptr<BufferedState>> repartitionLeaf(
      std::unique_ptr<BufferedState> leaf,
      const HashRouting& routing) override {
    std::vector<std::unique_ptr<BufferedState>> children(routing.numTargets());

    auto [groupKeys, results] =
        finalizeAndRelease(std::move(leaf), get_temp_mr());
    if (!groupKeys) {
      return children;
    }

    // Every streaming request merges states, so the groups of a table can be
    // added to another table like an input batch. They have the layout of a
    // prepared input: the keys, then one state column per request.
    auto columns = groupKeys->release();
    for (auto& result : results) {
      VELOX_CHECK_EQ(result.results.size(), 1);
      columns.push_back(std::move(result.results[0]));
    }
    VELOX_CHECK_EQ(columns.size(), preparedTypes_.size());
    for (size_t i = 0; i < columns.size(); ++i) {
      VELOX_CHECK(
          columns[i]->type() == preparedTypes_[i],
          "State column {} of a streaming groupby table differs in type from "
          "the input column it is aggregated from",
          i);
    }
    // Only this chunk holds the table, so nothing counts its rows in use.
    auto table = std::make_shared<SharedTable>(
        std::make_unique<cudf::table>(std::move(columns)), nullptr);
    const auto flatSize = table->table().alloc_size();
    InputChunk state{
        owner_.pool(),
        nullptr,
        table->table().view(),
        stateStream(),
        nullptr,
        std::move(table),
        flatSize};

    auto parts = routeInput(state, routing);
    // The parts are a copy of the groups.
    state = InputChunk{};
    for (size_t i = 0; i < parts.size(); ++i) {
      if (!parts[i].empty()) {
        children[i] = createLeaf(std::move(parts[i]));
      }
    }

    owner_.stats_.wlock()->addRuntimeStat(
        std::string{kStreamingGroupbySplitsStat}, RuntimeCounter(1));
    return children;
  }

  CudfVectorPtr finalizeLeaf(std::unique_ptr<BufferedState> leaf) override {
    auto [groupKeys, results] =
        finalizeAndRelease(std::move(leaf), get_output_mr());
    if (!groupKeys) {
      return nullptr;
    }

    const auto stream = stateStream();
    auto outputColumns = groupKeys->release();
    outputColumns.reserve(
        outputColumns.size() + owner_.streamingGroupbyAggregators_.size());
    for (const auto& aggregator : owner_.streamingGroupbyAggregators_) {
      outputColumns.push_back(
          aggregator->makeOutputColumn(results, stream, get_output_mr()));
    }

    auto resultTable = std::make_unique<cudf::table>(std::move(outputColumns));
    const auto numRows = resultTable->num_rows();
    return std::make_shared<cudf_velox::CudfVector>(
        owner_.pool(),
        owner_.outputType_,
        numRows,
        std::move(resultTable),
        stream);
  }

  const std::vector<cudf::size_type>& keyIndices() const override {
    return keyIndices_;
  }

 private:
  using FinalizedTable = std::pair<
      std::unique_ptr<cudf::table>,
      std::vector<cudf::groupby::aggregation_result>>;

  CudfGroupby& owner_;
  // The keys that a table may hold before it is split, unless it is down to a
  // single hash bucket.
  const size_t maxKeysPerLeaf_;
  const uint64_t maxBytesPerLeaf_;
  std::vector<cudf::size_type> keyIndices_;
  // Column types of a prepared input.
  std::vector<cudf::data_type> preparedTypes_;
  // Bits that libcudf allocates for every key of a table's capacity: two hash
  // slots at its 0.5 load factor, the location of the key, and a value and a
  // validity bit for every request.
  uint64_t capacityBits_{0};
  // Bits of one stored key, when every key column has a fixed width.
  std::optional<uint64_t> fixedKeyBits_;

  void setPreparedTypes(cudf::table_view prepared) {
    preparedTypes_.reserve(prepared.num_columns());
    capacityBits_ = 4 * sizeof(cudf::size_type) * 8;
    uint64_t keyBits = 0;
    bool fixedWidthKeys = true;
    for (cudf::size_type i = 0; i < prepared.num_columns(); ++i) {
      const auto type = prepared.column(i).type();
      preparedTypes_.push_back(type);
      const auto valueBits =
          cudf::is_fixed_width(type) ? cudf::size_of(type) * 8 + 1 : 0;
      if (i < keyIndices_.size()) {
        keyBits += valueBits;
        fixedWidthKeys &= cudf::is_fixed_width(type);
      } else {
        capacityBits_ += valueBits;
      }
    }
    if (fixedWidthKeys) {
      fixedKeyBits_ = keyBits;
    }
  }

  // Size of the structures of a table that are allocated for its capacity.
  uint64_t tableBytes(size_t capacity) const {
    return capacity * capacityBits_ / 8;
  }

  // Size of 'numKeys' stored keys. For keys of variable width this is an
  // estimate from the average size of the 'inputRows' rows that came in, which
  // counts their values too.
  uint64_t keyBytes(size_t numKeys, uint64_t inputBytes, size_t inputRows)
      const {
    if (fixedKeyBits_.has_value()) {
      return numKeys * *fixedKeyBits_ / 8;
    }
    return inputRows == 0
        ? 0
        : static_cast<uint64_t>(
              static_cast<double>(inputBytes) / inputRows * numKeys);
  }

  // Returns 'capacity' lowered to the keys that a table may hold before it is
  // split. Only a table that cannot be split uses room for more keys than
  // that. A table that already needs more is one, and keeps 'capacity', so
  // that it does not grow with every batch.
  size_t limitHeadroomByKeys(size_t capacity, size_t numKeys) const {
    return numKeys > maxKeysPerLeaf_ ? capacity
                                     : std::min(capacity, maxKeysPerLeaf_);
  }

  // Returns 'capacity' lowered to what keeps a table of 'numKeys' keys within
  // the byte limit, but not below 'numKeys'.
  size_t limitCapacityByBytes(
      size_t capacity,
      size_t numKeys,
      const StreamingGroupbyLeafState& leaf) const {
    if (maxBytesPerLeaf_ == PartitionedBufferedState::kNoByteLimit) {
      return capacity;
    }
    const auto keys = keyBytes(numKeys, leaf.inputBytes, leaf.inputRows);
    const auto tableBudget =
        maxBytesPerLeaf_ > keys ? maxBytesPerLeaf_ - keys : 0;
    const auto maxCapacity = static_cast<size_t>(
        static_cast<double>(tableBudget) * 8 / capacityBits_);
    return std::max(numKeys, std::min(capacity, maxCapacity));
  }

  StreamingGroupbyLeafState& asLeafState(BufferedState& leaf) const {
    return static_cast<StreamingGroupbyLeafState&>(leaf);
  }

  const StreamingGroupbyLeafState& asLeafState(
      const BufferedState& leaf) const {
    return static_cast<const StreamingGroupbyLeafState&>(leaf);
  }

  // All tables are updated on the stream of the first input batch.
  cuda::stream_ref stateStream() const {
    VELOX_CHECK(owner_.streamingGroupbyStream_.has_value());
    return *owner_.streamingGroupbyStream_;
  }

  double capacityMultiplier() const {
    return CudfConfig::getInstance().streamingGroupbyCapacityMultiplier;
  }

  // Releases the table of 'leaf' and returns its keys and results, allocated
  // from 'mr'. Returns no keys for a table without groups, as one that only
  // saw rows with null keys while those are ignored.
  FinalizedTable finalizeAndRelease(
      std::unique_ptr<BufferedState> leaf,
      rmm::device_async_resource_ref mr) {
    auto& state = asLeafState(*leaf);
    const auto stream = stateStream();
    if (state.groupby->distinct_keys() == 0) {
      // streaming_groupby's destructor has no stream parameter. Wait for the
      // aggregations that still read the table.
      stream.sync();
      return {};
    }
    // Releases the lookup structures before it allocates the output, and
    // orders the release of the rest after the output on 'stream'.
    return std::move(*state.groupby)
        .finalize_and_release(stream, withTempMr(mr));
  }
};

std::vector<std::unique_ptr<GroupbyAggregator>> toGroupbyAggregators(
    core::AggregationNode const& aggregationNode,
    core::AggregationNode::Step step,
    TypePtr const& outputType,
    std::vector<VectorPtr> const& constants,
    std::vector<std::optional<uint32_t>> const& maskChannels,
    const core::QueryConfig& queryConfig) {
  auto params = resolveAggregateInfos(
      aggregationNode, step, outputType, constants, maskChannels);

  std::vector<std::unique_ptr<GroupbyAggregator>> aggregators;
  aggregators.reserve(params.size());
  for (const auto& aggregate : params) {
    aggregators.push_back(createGroupbyAggregator(aggregate, queryConfig));
  }
  return aggregators;
}

std::optional<std::vector<std::unique_ptr<StreamingGroupbyAggregator>>>
toStreamingGroupbyAggregators(
    const core::AggregationNode& aggregationNode,
    const RowTypePtr& inputType,
    const std::vector<column_index_t>& aggregationInputChannels,
    const TypePtr& outputType,
    const std::vector<VectorPtr>& constants,
    const std::vector<std::optional<uint32_t>>& maskChannels) {
  const auto params = resolveAggregateInfos(
      aggregationNode,
      aggregationNode.step(),
      outputType,
      constants,
      maskChannels);
  const auto numKeys = aggregationNode.groupingKeys().size();

  std::vector<std::unique_ptr<StreamingGroupbyAggregator>> aggregators;
  aggregators.reserve(params.size());
  for (size_t i = 0; i < params.size(); ++i) {
    const auto inputIndex = aggregationInputChannels.at(params[i].inputIndex);
    auto aggregator = createStreamingGroupbyAggregator(
        params[i],
        inputIndex,
        inputType->childAt(inputIndex),
        outputType->childAt(numKeys + i));
    if (!aggregator) {
      return std::nullopt;
    }
    aggregators.push_back(std::move(aggregator));
  }
  return aggregators;
}

bool canGroupbyAggregationBeEvaluatedByCudf(
    const core::CallTypedExpr& call,
    core::AggregationNode::Step step,
    const std::vector<TypePtr>& rawInputTypes,
    core::QueryCtx* queryCtx) {
  return canAggregationBeEvaluatedByRegistry(
      getGroupbyAggregationRegistry(), call, step, rawInputTypes, queryCtx);
}

bool canGroupbyBeEvaluatedByCudf(
    const core::AggregationNode& aggregationNode,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  // Get the aggregation step from the node
  auto step = aggregationNode.step();

  // Check supported aggregation functions using step-aware aggregation registry
  for (const auto& aggregate : aggregationNode.aggregates()) {
    // Use step-aware validation that handles partial/final/intermediate steps
    if (!canGroupbyAggregationBeEvaluatedByCudf(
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

    if (!maskSupportedByCudf(
            aggregate, step, getGroupbyAggregationRegistry())) {
      return false;
    }

    if (isCountFunctionName(aggregate.call->name())) {
      continue;
    }

    // An input is a column of the source or a constant. The aggregation does
    // not evaluate the expression that a Project below it computes the column
    // with.
    for (const auto& input : aggregate.call->inputs()) {
      if (!canExprRunOnGpu(input, queryCtx, pool)) {
        return false;
      }
    }
  }

  return true;
}

CudfGroupby::CudfGroupby(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<core::AggregationNode const> const& aggregationNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          aggregationNode->outputType(),
          aggregationNode->id(),
          std::string{"CudfGroupby"} +
              std::string{
                  core::AggregationNode::toName(aggregationNode->step())},
          nvtx3::rgb{34, 139, 34}, // Forest Green
          NvtxMethodFlag::kAddInput | NvtxMethodFlag::kGetOutput,
          std::nullopt,
          aggregationNode),
      aggregationNode_(aggregationNode),
      isPartialOutput_(
          exec::isPartialOutput(aggregationNode->step()) &&
          !hasFinalAggs(aggregationNode->aggregates())),
      isSingleStep_(
          aggregationNode->step() == core::AggregationNode::Step::kSingle),
      maxPartialAggregationMemoryUsage_(
          driverCtx->queryConfig().maxPartialAggregationMemoryUsage()) {}

bool CudfGroupby::initializeStreamingGroupby(
    const RowTypePtr& inputRowSchema,
    const std::vector<VectorPtr>& constants,
    const std::vector<std::optional<uint32_t>>& maskChannels) {
  const auto& config = CudfConfig::getInstance();
  if (!config.streamingGroupbyEnabled || !incrementalAggregationEnabled_ ||
      aggregationNode_->step() != core::AggregationNode::Step::kFinal ||
      aggregationNode_->groupingKeys().empty() ||
      aggregationNode_->aggregates().empty()) {
    return false;
  }

  // libcudf's streaming_groupby does not accept an MR for persistent state and
  // allocates it from the current device resource. Preserve the existing
  // groupby contract when output allocations use a distinct resource by
  // falling back until libcudf exposes a persistent-state MR parameter.
  if (!config.outputMemoryResource.empty() &&
      config.outputMemoryResource != config.memoryResource) {
    return false;
  }

  auto aggregators = toStreamingGroupbyAggregators(
      *aggregationNode_,
      inputRowSchema,
      aggregationInputChannels_,
      outputType_,
      constants,
      maskChannels);
  if (!aggregators.has_value()) {
    return false;
  }

  streamingGroupbyAggregators_ = std::move(*aggregators);
  return true;
}

cudf::table_view CudfGroupby::makeStreamingGroupbyInputView(
    cudf::table_view input,
    cuda::stream_ref stream) {
  std::vector<cudf::column_view> columns;
  columns.reserve(
      groupingKeyOutputChannels_.size() +
      streamingGroupbyAggregators_.size() * 2);

  // Keys are deliberately the first columns in the prepared table. Therefore
  // streaming_groupby's key indices are the identity range regardless of the
  // output-channel permutation used by the regular groupby path.
  for (const auto inputIndex : groupingKeyInputChannels_) {
    VELOX_CHECK_LT(inputIndex, input.num_columns());
    columns.push_back(input.column(inputIndex));
  }
  for (auto& aggregator : streamingGroupbyAggregators_) {
    aggregator->prepareInput(input, columns, stream);
  }
  return cudf::table_view{columns};
}

std::unique_ptr<cudf::groupby::streaming_groupby>
CudfGroupby::createStreamingGroupby(size_t capacity) {
  VELOX_CHECK_GT(capacity, 0);
  VELOX_CHECK_LE(capacity, streamingGroupbySafeCapacity());

  std::vector<cudf::size_type> keyIndices;
  keyIndices.reserve(groupingKeyInputChannels_.size());
  for (cudf::size_type i = 0; i < groupingKeyInputChannels_.size(); ++i) {
    keyIndices.push_back(i);
  }

  std::vector<cudf::groupby::streaming_aggregation_request> requests;
  requests.reserve(streamingGroupbyAggregators_.size() * 2);
  for (const auto& aggregator : streamingGroupbyAggregators_) {
    aggregator->addStreamingRequest(requests);
  }
  // A table is split by adding its groups to other tables like an input
  // batch. That needs the results to have the layout of the input: the keys,
  // then one column per request.
  for (size_t i = 0; i < requests.size(); ++i) {
    VELOX_CHECK_EQ(requests[i].column_index, keyIndices.size() + i);
  }

  return std::make_unique<cudf::groupby::streaming_groupby>(
      keyIndices,
      requests,
      static_cast<cudf::size_type>(capacity),
      ignoreNullKeys_ ? cudf::null_policy::EXCLUDE : cudf::null_policy::INCLUDE,
      get_temp_mr());
}

void CudfGroupby::computeFinalGroupbyStreaming(CudfVectorPtr input) {
  const auto inputRows = static_cast<size_t>(input->size());
  const auto safeCapacity = streamingGroupbySafeCapacity();
  const auto capacityMultiplier =
      CudfConfig::getInstance().streamingGroupbyCapacityMultiplier;
  VELOX_USER_CHECK(
      std::isfinite(capacityMultiplier) && capacityMultiplier > 1.0,
      "streaming_groupby capacity multiplier must be finite and greater than "
      "one. Multiplier: {}",
      capacityMultiplier);

  // If the first batch cannot satisfy libcudf's signed size_type encoding
  // bound, use the existing groupby path before creating any persistent state.
  if (!streamingGroupbyUsed_ && inputRows > safeCapacity) {
    streamingGroupbyEnabled_ = false;
    streamingBufferedState_.reset();
    computeFinalGroupbyIncrementally(std::move(input));
    return;
  }
  VELOX_USER_CHECK_LE(
      inputRows,
      safeCapacity,
      "streaming_groupby cannot safely hold the input batch. Reduce the "
      "upstream GPU batch size. Batch rows: {}",
      inputRows);

  const auto inputStream = input->stream();
  if (!streamingGroupbyStream_.has_value()) {
    streamingGroupbyStream_ = inputStream;
  }
  const auto stateStream = *streamingGroupbyStream_;
  const bool needsStreamJoin = stateStream.get() != inputStream.get();
  if (needsStreamJoin) {
    if (!streamingGroupbyEvent_) {
      streamingGroupbyEvent_ =
          std::make_unique<CudaEvent>(cudaEventDisableTiming);
    }
    streamingGroupbyEvent_->recordFrom(inputStream).waitOn(stateStream);
  }

  auto orderInputDeallocation = [&]() {
    if (needsStreamJoin) {
      streamingGroupbyEvent_->recordFrom(stateStream).waitOn(inputStream);
    }
  };

  auto releaseInputs = [&]() {
    for (auto& aggregator : streamingGroupbyAggregators_) {
      aggregator->releaseInput();
    }
  };
  try {
    // The state prepares the batch, takes it to the tables of its keys and
    // aggregates it there. A table that would pass its key limit is split
    // first. 'input' stays referenced here so that it is released after its
    // deallocation has been ordered below.
    streamingBufferedState_->addInput(input);
    if (!streamingGroupbyUsed_) {
      streamingGroupbyUsed_ = true;
      auto lockedStats = stats_.wlock();
      lockedStats->addRuntimeStat(
          std::string{kStreamingGroupbyUsedStat}, RuntimeCounter(1));
    }
  } catch (...) {
    releaseInputs();
    orderInputDeallocation();
    throw;
  }
  releaseInputs();
  orderInputDeallocation();
}

CudfVectorPtr CudfGroupby::finalizeStreamingGroupby() {
  if (!streamingBufferedState_) {
    return nullptr;
  }

  // One table per call.
  recordStatePartitions(*streamingBufferedState_);
  auto result = streamingBufferedState_->drainNextOutput();
  if (!result) {
    streamingBufferedState_.reset();
    streamingGroupbyStream_.reset();
    streamingGroupbyEvent_.reset();
  }
  return result;
}

void CudfGroupby::initialize() {
  Operator::initialize();

  inputType_ = aggregationNode_->sources()[0]->outputType();
  ignoreNullKeys_ = aggregationNode_->ignoreNullKeys();
  setupGroupingKeyChannelProjections(
      *aggregationNode_, groupingKeyInputChannels_, groupingKeyOutputChannels_);

  // Velox CPU does optimizations related to pre-grouped keys. This can be
  // done in cudf by passing sort information to cudf::groupby() constructor.
  // We're postponing this for now.

  numAggregates_ = aggregationNode_->aggregates().size();
  const auto inputRowSchema = asRowType(inputType_);
  auto aggregationInput = buildAggregationInputChannels(
      *aggregationNode_,
      *operatorCtx_,
      inputRowSchema,
      groupingKeyInputChannels_);
  aggregationInputChannels_ = std::move(aggregationInput.channels);
  const auto& queryConfig = operatorCtx_->driverCtx()->queryConfig();
  aggregators_ = toGroupbyAggregators(
      *aggregationNode_,
      aggregationNode_->step(),
      outputType_,
      aggregationInput.constants,
      aggregationInput.maskChannels,
      queryConfig);
  // Incremental aggregation re-aggregates the buffered state with every batch,
  // copying it to concatenate and again to merge: cheap while it holds one
  // value per group, quadratic in the number of batches when it holds every
  // input row. A node with such an aggregate takes the non-incremental path
  // instead, as one with companion aggregates does: a partial step aggregates
  // the batches pending at each getOutput() and a final or single step all of
  // its input at once.
  incrementalAggregationEnabled_ =
      !hasCompanionAggregates(aggregationNode_->aggregates()) &&
      std::none_of(
          aggregators_.begin(), aggregators_.end(), [](const auto& aggregator) {
            return aggregator->stateGrowsWithInput();
          });

  // Make aggregators for intermediate step when streaming is enabled.
  if (incrementalAggregationEnabled_) {
    const bool isFinalOrSingle =
        aggregationNode_->step() == core::AggregationNode::Step::kFinal ||
        aggregationNode_->step() == core::AggregationNode::Step::kSingle;
    bufferedResultType_ = isFinalOrSingle
        ? getBufferedResultType(*aggregationNode_)
        : outputType_;

    std::vector<VectorPtr> nullConstants(numAggregates_);
    // Non-raw steps carry no masks; pass an empty maskChannels so maskIndex
    // stays nullopt there.
    intermediateAggregators_ = toGroupbyAggregators(
        *aggregationNode_,
        core::AggregationNode::Step::kIntermediate,
        bufferedResultType_,
        nullConstants,
        {},
        queryConfig);

    if (isSingleStep_) {
      // The kSingle streaming partial path runs for a kSingle masked query, so
      // it must carry the raw-input mask channels.
      partialAggregators_ = toGroupbyAggregators(
          *aggregationNode_,
          core::AggregationNode::Step::kPartial,
          bufferedResultType_,
          aggregationInput.constants,
          aggregationInput.maskChannels,
          queryConfig);
      finalAggregators_ = toGroupbyAggregators(
          *aggregationNode_,
          core::AggregationNode::Step::kFinal,
          outputType_,
          nullConstants,
          {},
          queryConfig);
    }

    auto const& cudfConfig = CudfConfig::getInstance();
    const auto maxBufferedRows = cudfConfig.batchSizeMaxThreshold.value_or(
        std::numeric_limits<int32_t>::max());
    VELOX_CHECK_GT(maxBufferedRows, 0);
    if (isFinalOrSingle) {
      PartitionedBufferedState::Options options;
      options.hashSeed = PartitionedBufferedState::hashSeedFor(planNodeId());
      options.maxRowsPerLeaf = maxBufferedRows;
      options.maxBytesPerLeaf = cudfConfig.groupbyMaxPartitionBytes.value_or(
          PartitionedBufferedState::kNoByteLimit);
      partitionedBufferedState_ = std::make_unique<PartitionedBufferedState>(
          std::make_unique<GroupbyBufferedStateOps>(*this), options);
    } else if (isPartialOutput_) {
      flushableBufferedState_ = std::make_unique<FlushableBufferedState>(
          std::make_unique<GroupbyBufferedStateOps>(*this),
          maxBufferedRows,
          maxPartialAggregationMemoryUsage_);
    }
  }

  streamingGroupbyEnabled_ = initializeStreamingGroupby(
      inputRowSchema,
      aggregationInput.constants,
      aggregationInput.maskChannels);
  if (streamingGroupbyEnabled_) {
    // A table can hold libcudf's safe capacity at most. Splitting it earlier
    // keeps the steps in which the state grows small.
    const auto safeCapacity = streamingGroupbySafeCapacity();
    const auto maxPartitionKeys =
        CudfConfig::getInstance().streamingGroupbyMaxPartitionKeys;
    PartitionedBufferedState::Options options;
    options.hashSeed = PartitionedBufferedState::hashSeedFor(planNodeId());
    options.maxRowsPerLeaf = maxPartitionKeys.has_value()
        ? std::min<size_t>(*maxPartitionKeys, safeCapacity)
        : safeCapacity;
    options.hardMaxRowsPerLeaf = safeCapacity;
    options.maxBytesPerLeaf =
        CudfConfig::getInstance().groupbyMaxPartitionBytes.value_or(
            PartitionedBufferedState::kNoByteLimit);
    streamingBufferedState_ = std::make_unique<PartitionedBufferedState>(
        std::make_unique<StreamingGroupbyBufferedStateOps>(
            *this, options.maxRowsPerLeaf, options.maxBytesPerLeaf),
        options);
  }

  // Check that aggregate result type match the output type.
  // TODO: This is output schema validation. In velox CPU, it's done using
  // output types reported by aggregation functions. We can't do that in cudf
  // groupby.

  // TODO: Set identity projections used by HashProbe to pushdown dynamic
  // filters to table scan.

  // TODO: Add support for grouping sets and group ids.

  aggregationNode_.reset();
}

void CudfGroupby::computePartialGroupbyIncrementally(CudfVectorPtr tbl) {
  flushableBufferedState_->addInput(std::move(tbl));
}

void CudfGroupby::computeFinalGroupbyIncrementally(CudfVectorPtr tbl) {
  partitionedBufferedState_->addInput(std::move(tbl));
}

void CudfGroupby::computeSingleGroupbyIncrementally(CudfVectorPtr tbl) {
  partitionedBufferedState_->addInput(std::move(tbl));
}

void CudfGroupby::doAddInput(RowVectorPtr input) {
  if (input->size() == 0) {
    return;
  }
  numInputRows_ += input->size();

  auto cudfInput = std::dynamic_pointer_cast<cudf_velox::CudfVector>(input);
  VELOX_CHECK_NOT_NULL(cudfInput);

  if (streamingGroupbyEnabled_) {
    computeFinalGroupbyStreaming(std::move(cudfInput));
    return;
  }

  if (incrementalAggregationEnabled_) {
    if (isPartialOutput_) {
      computePartialGroupbyIncrementally(cudfInput);
      return;
    } else if (isSingleStep_) {
      computeSingleGroupbyIncrementally(cudfInput);
      return;
    } else {
      computeFinalGroupbyIncrementally(cudfInput);
      return;
    }
  }

  // Handle non-streaming cases.
  inputs_.push_back(std::move(cudfInput));
}

CudfVectorPtr CudfGroupby::doGroupByAggregation(
    cudf::table_view tableView,
    std::vector<column_index_t> const& groupByKeys,
    std::vector<std::unique_ptr<GroupbyAggregator>>& aggregators,
    TypePtr const& outputType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto groupbyKeyView =
      tableView.select(groupByKeys.begin(), groupByKeys.end());

  // TODO: All other args to groupby are related to sort groupby. We don't
  // support optimizations related to it yet.
  cudf::groupby::groupby groupByOwner(
      groupbyKeyView,
      ignoreNullKeys_ ? cudf::null_policy::EXCLUDE
                      : cudf::null_policy::INCLUDE);

  auto releaseInputs = [&]() {
    for (auto& aggregator : aggregators) {
      aggregator->releaseInput();
    }
  };
  auto releaseInputsGuard = folly::makeGuard(releaseInputs);
  std::vector<cudf::groupby::aggregation_request> requests;
  for (auto& aggregator : aggregators) {
    aggregator->addGroupbyRequest(tableView, requests, stream, get_temp_mr());
  }

  auto [groupKeys, results] =
      groupByOwner.aggregate(requests, stream, withTempMr(mr));
  requests.clear();
  releaseInputs();
  releaseInputsGuard.dismiss();
  // flatten the results
  std::vector<std::unique_ptr<cudf::column>> resultColumns;

  // first fill the grouping keys
  auto groupKeysColumns = groupKeys->release();
  resultColumns.insert(
      resultColumns.begin(),
      std::make_move_iterator(groupKeysColumns.begin()),
      std::make_move_iterator(groupKeysColumns.end()));

  // then fill the aggregation results
  for (auto& aggregator : aggregators) {
    resultColumns.push_back(aggregator->makeOutputColumn(results, stream, mr));
  }

  // make a cudf table out of columns
  auto resultTable = std::make_unique<cudf::table>(std::move(resultColumns));

  auto numRows = resultTable->num_rows();

  // velox expects nullptr instead of a table with 0 rows
  if (numRows == 0) {
    return nullptr;
  }

  return std::make_shared<cudf_velox::CudfVector>(
      pool(), outputType, numRows, std::move(resultTable), stream);
}

CudfVectorPtr CudfGroupby::finalizeGroupedStates(
    CudfVectorPtr state,
    std::vector<std::unique_ptr<GroupbyAggregator>>& aggregators) {
  const auto stream = state->stream();
  const auto numRows = state->size();
  auto columns = state->release()->release();
  const auto numKeys = groupingKeyOutputChannels_.size();
  VELOX_CHECK_EQ(columns.size(), numKeys + aggregators.size());

  // Incremental aggregation has already merged all states for each key.
  // Keep the key columns and replace only the aggregate state columns.
  for (size_t i = 0; i < aggregators.size(); ++i) {
    columns[numKeys + i] = aggregators[i]->finalize(
        std::move(columns[numKeys + i]), stream, get_output_mr());
  }
  return std::make_shared<CudfVector>(
      pool(),
      outputType_,
      numRows,
      std::make_unique<cudf::table>(std::move(columns)),
      stream);
}

void CudfGroupby::recordStatePartitions(const PartitionedBufferedState& state) {
  if (statePartitionsRecorded_) {
    return;
  }
  statePartitionsRecorded_ = true;
  auto lockedStats = stats_.wlock();
  lockedStats->addRuntimeStat(
      std::string{kGroupbyStatePartitionsStat},
      RuntimeCounter(static_cast<int64_t>(state.numLeaves())));
  if (state.numCopiedOutRows() > 0) {
    lockedStats->addRuntimeStat(
        std::string{kGroupbyStateCopiedOutRowsStat},
        RuntimeCounter(static_cast<int64_t>(state.numCopiedOutRows())));
  }
}

void CudfGroupby::recordPartialFlushStats(const CudfVector& output) {
  const auto numOutputRows = output.size();
  const double aggregationPct =
      numOutputRows == 0 ? 0 : (numOutputRows * 1.0) / numInputRows_ * 100;
  {
    auto lockedStats = stats_.wlock();
    lockedStats->addRuntimeStat(
        std::string(exec::HashAggregationStatNames::kFlushRowCount),
        RuntimeCounter(numOutputRows));
    lockedStats->addRuntimeStat(
        std::string(exec::HashAggregationStatNames::kFlushTimes),
        RuntimeCounter(1));
    lockedStats->addRuntimeStat(
        std::string(exec::HashAggregationStatNames::kPartialAggregationPct),
        RuntimeCounter(aggregationPct));
  }

  numInputRows_ = 0;
}

RowVectorPtr CudfGroupby::doGetOutput() {
  // Handle partial streaming groupby.
  if (isPartialOutput_ && incrementalAggregationEnabled_) {
    if (!flushableBufferedState_) {
      return nullptr;
    }

    if (auto output = flushableBufferedState_->getOutput(noMoreInput_)) {
      recordPartialFlushStats(*output);
      return output;
    }

    if (noMoreInput_) {
      finished_ = true;
    }
    return nullptr;
  }

  if (finished_) {
    return nullptr;
  }

  if (!isPartialOutput_ && !noMoreInput_) {
    // Final aggregation has to wait for all batches to arrive so we cannot
    // return any results here.
    return nullptr;
  }

  if (streamingGroupbyEnabled_) {
    auto result = finalizeStreamingGroupby();
    if (!result) {
      finished_ = true;
    }
    return result;
  }

  // Streaming finalization: single step uses finalAggregators_ to convert
  // intermediate results to final output; final step uses aggregators_.
  // At this point isPartialOutput_ is false (handled above) and noMoreInput_
  // is true (guarded by the check above).
  if (incrementalAggregationEnabled_) {
    if (partitionedBufferedState_) {
      recordStatePartitions(*partitionedBufferedState_);
    }
    auto result = partitionedBufferedState_
        ? partitionedBufferedState_->drainNextOutput()
        : nullptr;
    if (!result) {
      finished_ = true;
    }
    return result;
  }

  if (inputs_.empty() && !noMoreInput_) {
    return nullptr;
  }

  auto stream = cudfGlobalStreamPool().get_stream();

  auto tbl = getConcatenatedTable(
      std::exchange(inputs_, {}), inputType_, stream, get_temp_mr());

  // Release input data after synchronizing.
  stream.sync();
  inputs_.clear();

  if (noMoreInput_) {
    finished_ = true;
  }

  VELOX_CHECK_NOT_NULL(tbl);

  auto permutedInputView = tbl->view().select(
      aggregationInputChannels_.begin(), aggregationInputChannels_.end());
  return doGroupByAggregation(
      permutedInputView,
      groupingKeyOutputChannels_,
      aggregators_,
      outputType_,
      stream,
      get_output_mr());
}

void CudfGroupby::doNoMoreInput() {
  Operator::noMoreInput();
  if (isPartialOutput_ && !incrementalAggregationEnabled_ && inputs_.empty()) {
    finished_ = true;
  }
}

void CudfGroupby::doClose() {
  if (streamingBufferedState_ && streamingGroupbyStream_.has_value()) {
    // Match rebuild and finalization: wait before dropping persistent state
    // that an asynchronous aggregate or merge may still reference.
    streamingGroupbyStream_->sync();
  }
  // The buffered state refers to the aggregators, so drop it first.
  streamingBufferedState_.reset();
  streamingGroupbyEvent_.reset();
  streamingGroupbyStream_.reset();
  streamingGroupbyAggregators_.clear();
  inputs_.clear();
  // The buffered state refers to the aggregators, so drop it first.
  flushableBufferedState_.reset();
  partitionedBufferedState_.reset();
  aggregators_.clear();
  intermediateAggregators_.clear();
  partialAggregators_.clear();
  finalAggregators_.clear();
  Operator::close();
}

bool CudfGroupby::isFinished() {
  return finished_;
}

} // namespace facebook::velox::cudf_velox
