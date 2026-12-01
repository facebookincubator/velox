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
#include "velox/connectors/paimon/aggregate/BitmapAggregators.h"

#include <optional>

#include "velox/connectors/paimon/PaimonRoaringBitmap.h"
#include "velox/connectors/paimon/aggregate/AggregatorErrors.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/SimpleVector.h"

namespace facebook::velox::connector::paimon::aggregate {
namespace {

// FieldRoaringBitmap32Agg and FieldRoaringBitmap64Agg: OR the bitmaps of a
// column, in the portable Roaring format for rbm32 and in Java's
// Roaring64Bitmap serialization for rbm64. A null bitmap keeps the other as it
// is. Otherwise Java deserializes both, ORs the input into the accumulator and
// serializes the result after runOptimize, which PaimonRoaringBitmap replays.
class RoaringBitmapAggregator final : public PaimonFieldAggregator {
 public:
  RoaringBitmapAggregator(std::string function, std::string column)
      : function_(std::move(function)),
        column_(std::move(column)),
        type_(
            function_ == PaimonAggregateFunction::kRoaringBitmap64
                ? PaimonRoaringBitmap::Type::k64Bit
                : PaimonRoaringBitmap::Type::k32Bit) {}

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

  // FieldRoaringBitmap32Agg.agg and FieldRoaringBitmap64Agg.agg.
  std::optional<std::string> merge(
      std::optional<std::string> accumulator,
      std::optional<std::string> input) const {
    if (!accumulator.has_value() || !input.has_value()) {
      return accumulator.has_value() ? std::move(accumulator)
                                     : std::move(input);
    }
    auto bitmap = PaimonRoaringBitmap::deserialize(type_, *accumulator);
    bitmap->orWith(*PaimonRoaringBitmap::deserialize(type_, *input));
    bitmap->optimize();
    return bitmap->serialize();
  }

  const std::string function_;
  const std::string column_;
  const PaimonRoaringBitmap::Type type_;
  std::optional<std::string> value_;
};

} // namespace

std::unique_ptr<PaimonFieldAggregator> createBitmapAggregator(
    const std::string& function,
    const std::string& column,
    const TypePtr& type) {
  // Java also rejects BINARY, which Velox types cannot tell apart from
  // VARBINARY.
  if (function == PaimonAggregateFunction::kRoaringBitmap32 ||
      function == PaimonAggregateFunction::kRoaringBitmap64) {
    checkType(type->kind() == TypeKind::VARBINARY, function, column, type);
    return std::make_unique<RoaringBitmapAggregator>(function, column);
  }
  return nullptr;
}

} // namespace facebook::velox::connector::paimon::aggregate
