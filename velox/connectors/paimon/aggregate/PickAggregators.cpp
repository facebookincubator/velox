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
#include "velox/connectors/paimon/aggregate/PickAggregators.h"

#include "velox/connectors/paimon/aggregate/AggregatorErrors.h"
#include "velox/connectors/paimon/aggregate/PaimonValues.h"

namespace facebook::velox::connector::paimon::aggregate {
namespace {

// Base of the functions that pick an input value. Keeps a pointer to the input
// vector and the index of the value instead of copying the value.
class PickAggregator : public PaimonFieldAggregator {
 public:
  PickAggregator(std::string function, std::string column)
      : function_(std::move(function)), column_(std::move(column)) {}

  void reset() override {
    clear();
  }

  void retract(const BaseVector& /*input*/, vector_size_t /*row*/) override {
    failRetract(function_, column_);
  }

  void set(const BaseVector& input, vector_size_t row) override {
    pick(input, row);
  }

  void write(vector_size_t row, BaseVector& output) const override {
    // The accumulator is null when the function:
    // - took no value of the key, e.g. 'min' when every value is null;
    // - took a null value, e.g. 'last_value' when the last value is null;
    // - had its value cleared by a retract, e.g. 'last_value'.
    if (vector_ == nullptr) {
      output.setNull(row, true);
      return;
    }
    output.copy(vector_, row, row_, 1);
  }

 protected:
  // Vector of the accumulator, or nullptr if the accumulator is null.
  const BaseVector* accumulatorVector() const {
    return vector_;
  }

  vector_size_t accumulatorRow() const {
    return row_;
  }

  // Makes row 'row' of 'input' the accumulator. A null value clears it.
  void pick(const BaseVector& input, vector_size_t row) {
    if (input.isNullAt(row)) {
      clear();
      return;
    }
    vector_ = &input;
    row_ = row;
  }

  void clear() {
    vector_ = nullptr;
  }

  // Paimon name of the function, for error messages.
  const std::string function_;
  // Name of the column the aggregator merges, for error messages. A retract
  // that the function cannot undo names the 'fields.<column>.ignore-retract'
  // option of the column.
  const std::string column_;

 private:
  const BaseVector* vector_{nullptr};
  vector_size_t row_{0};
};

// FieldPrimaryKeyAgg, the function of the primary key columns: takes the last
// value as 'last_value' does, but a retract takes its value too instead of
// clearing it. All rows of a key hold the same primary key values, so the
// merged row keeps them whatever the row kinds are.
class PrimaryKeyAggregator final : public PickAggregator {
 public:
  using PickAggregator::PickAggregator;

  void add(const BaseVector& input, vector_size_t row) override {
    pick(input, row);
  }

  // The newer value wins, so an older value changes nothing.
  void addReversed(const BaseVector& /*input*/, vector_size_t /*row*/)
      override {}

  void retract(const BaseVector& input, vector_size_t row) override {
    pick(input, row);
  }
};

// FieldLastValueAgg: takes every value, and a retract clears it.
class LastValueAggregator final : public PickAggregator {
 public:
  using PickAggregator::PickAggregator;

  void add(const BaseVector& input, vector_size_t row) override {
    pick(input, row);
  }

  // The newer value wins, so an older value changes nothing.
  void addReversed(const BaseVector& /*input*/, vector_size_t /*row*/)
      override {}

  void retract(const BaseVector& /*input*/, vector_size_t /*row*/) override {
    clear();
  }
};

// FieldLastNonNullValueAgg: takes every non-null value, and retracting one
// clears it.
class LastNonNullValueAggregator final : public PickAggregator {
 public:
  using PickAggregator::PickAggregator;

  void add(const BaseVector& input, vector_size_t row) override {
    if (!input.isNullAt(row)) {
      pick(input, row);
    }
  }

  // The newer non-null value wins, so an older value only replaces a null
  // accumulator.
  void addReversed(const BaseVector& input, vector_size_t row) override {
    if (accumulatorVector() == nullptr) {
      pick(input, row);
    }
  }

  void retract(const BaseVector& input, vector_size_t row) override {
    if (!input.isNullAt(row)) {
      clear();
    }
  }
};

// FieldFirstValueAgg and FieldFirstNonNullValueAgg: take the first value, or
// the first non-null value, of a key.
class FirstValueAggregator final : public PickAggregator {
 public:
  FirstValueAggregator(std::string function, std::string column, bool nonNull)
      : PickAggregator(std::move(function), std::move(column)),
        nonNull_(nonNull) {}

  void reset() override {
    PickAggregator::reset();
    initialized_ = false;
  }

  void add(const BaseVector& input, vector_size_t row) override {
    if (initialized_ || (nonNull_ && input.isNullAt(row))) {
      return;
    }
    initialized_ = true;
    pick(input, row);
  }

  // The older value comes first, so it replaces the accumulator, even with a
  // null, as in Paimon Java. A function that has taken no value yet takes the
  // accumulator as its first value instead, unless 'first_non_null_value' has
  // a null accumulator.
  void addReversed(const BaseVector& input, vector_size_t row) override {
    if (!initialized_ && (!nonNull_ || accumulatorVector() != nullptr)) {
      initialized_ = true;
      return;
    }
    pick(input, row);
  }

 private:
  const bool nonNull_;
  // Paimon Java's FieldFirstValueAgg.initialized: whether add() or
  // addReversed() took the first value of the key. set() replaces the
  // accumulator but leaves this unchanged, as Java's initRow does, so after a
  // set() the next add() still takes its value if none was taken.
  bool initialized_{false};
};

// FieldMinAgg and FieldMaxAgg. On ties, min takes the input and max keeps the
// accumulator.
class MinMaxAggregator final : public PickAggregator {
 public:
  MinMaxAggregator(std::string function, std::string column, bool min)
      : PickAggregator(std::move(function), std::move(column)), min_(min) {}

  void add(const BaseVector& input, vector_size_t row) override {
    if (input.isNullAt(row)) {
      return;
    }
    if (accumulatorVector() == nullptr) {
      pick(input, row);
      return;
    }
    const auto result =
        compareValues(*accumulatorVector(), accumulatorRow(), input, row);
    if (min_ ? result >= 0 : result < 0) {
      pick(input, row);
    }
  }

  // Takes the value add() would take, but with the older value first: on
  // ties, min keeps the accumulator and max takes the input.
  void addReversed(const BaseVector& input, vector_size_t row) override {
    if (input.isNullAt(row)) {
      return;
    }
    if (accumulatorVector() == nullptr) {
      pick(input, row);
      return;
    }
    const auto result =
        compareValues(input, row, *accumulatorVector(), accumulatorRow());
    if (min_ ? result < 0 : result >= 0) {
      pick(input, row);
    }
  }

 private:
  const bool min_;
};

// Returns true for the types Paimon Java's min and max compare.
bool isComparable(const Type& type) {
  switch (type.kind()) {
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::HUGEINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::TIMESTAMP:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return true;
    case TypeKind::BOOLEAN:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
    case TypeKind::UNKNOWN:
    case TypeKind::FUNCTION:
    case TypeKind::OPAQUE:
    case TypeKind::INVALID:
      return false;
    default:
      VELOX_FAIL("Unknown TypeKind: {}", static_cast<int>(type.kind()));
  }
}

} // namespace

std::unique_ptr<PaimonFieldAggregator> createPickAggregator(
    const std::string& function,
    const std::string& column,
    const TypePtr& type) {
  if (function == PaimonAggregateFunction::kPrimaryKey) {
    return std::make_unique<PrimaryKeyAggregator>(function, column);
  }
  if (function == PaimonAggregateFunction::kLastValue) {
    return std::make_unique<LastValueAggregator>(function, column);
  }
  if (function == PaimonAggregateFunction::kLastNonNullValue) {
    return std::make_unique<LastNonNullValueAggregator>(function, column);
  }
  if (function == PaimonAggregateFunction::kFirstValue) {
    return std::make_unique<FirstValueAggregator>(
        function, column, /*nonNull=*/false);
  }
  // kFirstNotNullValue is the legacy name of kFirstNonNullValue.
  if (function == PaimonAggregateFunction::kFirstNonNullValue ||
      function == PaimonAggregateFunction::kFirstNotNullValue) {
    return std::make_unique<FirstValueAggregator>(
        function, column, /*nonNull=*/true);
  }
  if (function == PaimonAggregateFunction::kMin ||
      function == PaimonAggregateFunction::kMax) {
    checkType(isComparable(*type), function, column, type);
    return std::make_unique<MinMaxAggregator>(
        function,
        column,
        /*min=*/function == PaimonAggregateFunction::kMin);
  }
  return nullptr;
}

} // namespace facebook::velox::connector::paimon::aggregate
