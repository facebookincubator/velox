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
#pragma once

#include "velox/connectors/paimon/PaimonTableHandle.h"
#include "velox/vector/BaseVector.h"

namespace facebook::velox::connector::paimon {

/// Merges one column over the rows of a key, as Paimon Java's FieldAggregator
/// subclasses do. Each column has its own aggregator, and its methods take the
/// vector of that column, not the rows of the table: 'input' holds the values
/// of the column, and 'row' is the index of one value in it. The accumulator is
/// null when a key starts. Functions keep references to the input values they
/// take instead of copying them, so input vectors must stay alive until
/// write().
class PaimonFieldAggregator {
 public:
  /// Creates the aggregator of 'aggregation' for column 'column' of type
  /// 'type'. Its 'ignoreRetract' makes DELETE and UPDATE_BEFORE rows keep the
  /// accumulator. Throws a user error for an unknown function, a type the
  /// function does not take or an option it rejects.
  static std::unique_ptr<PaimonFieldAggregator> create(
      const PaimonTableHandle::MergeOptions::FieldAggregation& aggregation,
      const std::string& column,
      const TypePtr& type);

  virtual ~PaimonFieldAggregator() = default;

  /// Clears the accumulator and the state of the function for the next key.
  virtual void reset() = 0;

  /// Merges the value at 'row' of 'input' into the accumulator.
  virtual void add(const BaseVector& input, vector_size_t row) = 0;

  /// Merges the value at 'row' of 'input' into the accumulator as if it had
  /// come before the values the accumulator merged, as Paimon Java's
  /// FieldAggregator.aggReversed does.
  ///
  /// The aggregated columns of a sequence group of a partial-update table need
  /// it: the group orders the rows of a key by its sequence fields, so a row
  /// can arrive after a newer one. For example, with
  /// 'fields.s.sequence-group' = 'total,latest', 'sum' for 'total' and
  /// 'last_non_null_value' for 'latest', the rows (s, total, latest) =
  /// (2, 5, 200) and then (1, 7, 100) merge into (2, 12, 200). The second row
  /// comes first in the order of 's', so 'sum' adds 7 as add() does, while
  /// 'last_non_null_value' keeps 200, the value of the newer row.
  ///
  /// add() need not have run before. A set() from a DELETE row, or a retract
  /// that updates the sequence fields of the group, can come first, so the
  /// accumulator may be null.
  virtual void addReversed(const BaseVector& input, vector_size_t row) = 0;

  /// Retracts the value at 'row' of 'input', which comes from a DELETE or
  /// UPDATE_BEFORE row, from the accumulator. In a changelog, a retraction
  /// withdraws a row that an earlier change added. For example, when an order
  /// of 10 becomes 7, the changelog has an UPDATE_BEFORE row of 10 and an
  /// UPDATE_AFTER row of 7, and 'sum' goes from 10 to 0 to 7. Functions that
  /// cannot undo a row, such as 'max', fail unless the column ignores
  /// retractions.
  virtual void retract(const BaseVector& input, vector_size_t row) = 0;

  /// Replaces the accumulator with the value at 'row' of 'input' and keeps the
  /// state of the function, as Paimon Java does when a DELETE row replaces the
  /// merged row of its key.
  virtual void set(const BaseVector& input, vector_size_t row) = 0;

  /// Writes the accumulator at 'row' of 'output', a flat vector of the column.
  virtual void write(vector_size_t row, BaseVector& output) const = 0;
};

} // namespace facebook::velox::connector::paimon
