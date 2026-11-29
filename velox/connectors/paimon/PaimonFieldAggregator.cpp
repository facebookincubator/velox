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
#include "velox/connectors/paimon/PaimonFieldAggregator.h"

#include "velox/connectors/paimon/aggregate/BitmapAggregators.h"
#include "velox/connectors/paimon/aggregate/CollectionAggregators.h"
#include "velox/connectors/paimon/aggregate/PickAggregators.h"
#include "velox/connectors/paimon/aggregate/ValueAggregators.h"

namespace facebook::velox::connector::paimon {
namespace {

// FieldIgnoreRetractAgg: keeps the accumulator on retracts.
class IgnoreRetractAggregator final : public PaimonFieldAggregator {
 public:
  explicit IgnoreRetractAggregator(
      std::unique_ptr<PaimonFieldAggregator> aggregator)
      : aggregator_(std::move(aggregator)) {}

  void reset() override {
    aggregator_->reset();
  }

  void add(const BaseVector& input, vector_size_t row) override {
    aggregator_->add(input, row);
  }

  void addReversed(const BaseVector& input, vector_size_t row) override {
    aggregator_->addReversed(input, row);
  }

  void retract(const BaseVector& /*input*/, vector_size_t /*row*/) override {}

  void set(const BaseVector& input, vector_size_t row) override {
    aggregator_->set(input, row);
  }

  void write(vector_size_t row, BaseVector& output) const override {
    aggregator_->write(row, output);
  }

 private:
  const std::unique_ptr<PaimonFieldAggregator> aggregator_;
};

// Creates the aggregator of 'aggregation' without the ignore-retract wrapper.
std::unique_ptr<PaimonFieldAggregator> createAggregator(
    const PaimonTableHandle::MergeOptions::FieldAggregation& aggregation,
    const std::string& column,
    const TypePtr& type) {
  const auto& function = aggregation.function;
  if (auto aggregator =
          aggregate::createPickAggregator(function, column, type)) {
    return aggregator;
  }
  if (auto aggregator =
          aggregate::createValueAggregator(function, column, type)) {
    return aggregator;
  }
  if (auto aggregator =
          aggregate::createCollectionAggregator(aggregation, column, type)) {
    return aggregator;
  }
  if (auto aggregator =
          aggregate::createBitmapAggregator(function, column, type)) {
    return aggregator;
  }
  for (const auto* name :
       {PaimonAggregateFunction::kHllSketch,
        PaimonAggregateFunction::kThetaSketch}) {
    if (function == name) {
      VELOX_NYI(
          "Paimon merge-on-read does not support the aggregate function: {}",
          function);
    }
  }
  VELOX_USER_FAIL("Unknown Paimon aggregate function: {}", function);
}

} // namespace

// static
std::unique_ptr<PaimonFieldAggregator> PaimonFieldAggregator::create(
    const PaimonTableHandle::MergeOptions::FieldAggregation& aggregation,
    const std::string& column,
    const TypePtr& type) {
  auto aggregator = createAggregator(aggregation, column, type);
  if (aggregation.ignoreRetract) {
    return std::make_unique<IgnoreRetractAggregator>(std::move(aggregator));
  }
  return aggregator;
}

} // namespace facebook::velox::connector::paimon
