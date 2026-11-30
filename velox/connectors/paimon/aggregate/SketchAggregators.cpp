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
#include "velox/connectors/paimon/aggregate/SketchAggregators.h"

#include <optional>
#include <string_view>

#include "velox/common/base/Exceptions.h"
#include "velox/connectors/paimon/PaimonHllSketch.h"
#include "velox/connectors/paimon/PaimonThetaSketch.h"
#include "velox/connectors/paimon/aggregate/AggregatorErrors.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/SimpleVector.h"

namespace facebook::velox::connector::paimon::aggregate {
namespace {

// FieldHllSketchAgg and FieldThetaSketchAgg: union the Apache DataSketches
// sketches of a column, HLL sketches as HllSketchUtil.union does and theta
// sketches as ThetaSketch.union does. A null sketch keeps the other as it is.
class SketchAggregator final : public PaimonFieldAggregator {
 public:
  // Returns the union of an accumulator and an input sketch.
  using Merge = std::string (*)(std::string_view, std::string_view);

  SketchAggregator(std::string function, std::string column, Merge merge)
      : function_(std::move(function)),
        column_(std::move(column)),
        merge_(merge) {}

  void reset() override {
    value_.reset();
  }

  void add(const BaseVector& input, vector_size_t row) override {
    value_ = merge(std::move(value_), read(input, row));
  }

  void addReversed(const BaseVector& input, vector_size_t row) override {
    value_ = merge(read(input, row), std::move(value_));
  }

  void retract(const BaseVector& /*input*/, vector_size_t /*row*/) override {
    failRetract(function_, column_);
  }

  void set(const BaseVector& input, vector_size_t row) override {
    value_ = read(input, row);
  }

  void write(vector_size_t row, BaseVector& output) const override {
    auto* flatOutput = output.asChecked<FlatVector<StringView>>();
    if (!value_.has_value()) {
      flatOutput->setNull(row, true);
      return;
    }
    flatOutput->set(row, StringView(*value_));
  }

 private:
  static std::optional<std::string> read(
      const BaseVector& input,
      vector_size_t row) {
    if (input.isNullAt(row)) {
      return std::nullopt;
    }
    return std::string(
        input.asUnchecked<SimpleVector<StringView>>()->valueAt(row));
  }

  // FieldHllSketchAgg.agg and FieldThetaSketchAgg.agg.
  std::optional<std::string> merge(
      std::optional<std::string> accumulator,
      std::optional<std::string> input) const {
    if (!accumulator.has_value() || !input.has_value()) {
      return accumulator.has_value() ? std::move(accumulator)
                                     : std::move(input);
    }
    return merge_(*accumulator, *input);
  }

  const std::string function_;
  const std::string column_;
  const Merge merge_;
  std::optional<std::string> value_;
};

} // namespace

std::unique_ptr<PaimonFieldAggregator> createSketchAggregator(
    const std::string& function,
    const std::string& column,
    const TypePtr& type) {
  VELOX_USER_CHECK(
      function == PaimonAggregateFunction::kHllSketch ||
          function == PaimonAggregateFunction::kThetaSketch,
      "Unknown Paimon aggregate function: {}",
      function);
  // Java also rejects BINARY, which Velox types cannot tell apart from
  // VARBINARY.
  checkType(type->kind() == TypeKind::VARBINARY, function, column, type);
  return std::make_unique<SketchAggregator>(
      function,
      column,
      function == PaimonAggregateFunction::kHllSketch
          ? &PaimonHllSketch::merge
          : &PaimonThetaSketch::merge);
}

} // namespace facebook::velox::connector::paimon::aggregate
