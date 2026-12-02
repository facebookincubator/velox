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

#include <optional>

#include "velox/connectors/paimon/PaimonFieldAggregator.h"
#include "velox/connectors/paimon/PaimonMergeFunction.h"

namespace facebook::velox::connector::paimon {

/// Merge function of the partial-update merge engine, Paimon Java's
/// PartialUpdateMergeFunction. Without sequence groups, each column takes its
/// last non-null value. The columns of a sequence group take the values of the
/// rows whose sequence fields of the group are not smaller than those of the
/// merged row, nulls included, and skip rows whose sequence fields of the group
/// are all null. Aggregated columns of a group merge older rows in reverse.
/// DELETE and UPDATE_BEFORE rows fail unless 'ignore-delete' skips them,
/// 'partial-update.remove-record-on-delete' makes DELETE rows replace the
/// merged row, or the table has sequence groups, whose columns they clear or
/// retract. The first row of a key sets the merged row even if it is skipped,
/// and a key without an INSERT or UPDATE_AFTER row returns a DELETE.
///
/// For example, with 'fields.s.sequence-group' = 'a', the rows (id, s, a, c) =
/// (1, 2, 20, 7), (1, 1, 10, null) and (1, null, 99, 8) merge into
/// (1, 2, 20, 8):
/// - The second row is older than the first in the group of 's', so 'a' keeps
///   20.
/// - The third row has no 's', so it leaves the group as it is.
/// - 'c' is in no group, so it takes its last non-null value, 8.
///
/// Paimon Java also rejects nulls in NOT NULL columns, which Velox types cannot
/// tell apart.
class PaimonPartialUpdateMergeFunction final : public PaimonMergeFunction {
 public:
  /// A merged column.
  struct Field {
    /// Channel of the column in the rows the function merges.
    column_index_t channel;

    /// Index of the sequence group of the column among the groups of the merge
    /// function, if the column is in one.
    std::optional<size_t> group;

    /// Whether the column is a sequence field of its group.
    bool sequenceField;

    /// Whether a DELETE row that sets this sequence field replaces the merged
    /// row, from 'partial-update.remove-record-on-sequence-group'.
    bool removeRecordOnDelete;

    /// Aggregate function of the column, or nullptr if the column takes values.
    std::unique_ptr<PaimonFieldAggregator> aggregator;
  };

  /// Creates the merge function for the columns of 'type' at 'channels' of a
  /// partial-update table with 'options'. The columns must include those
  /// extraColumns() adds.
  static std::unique_ptr<PaimonMergeFunction> create(
      const RowTypePtr& type,
      const std::vector<column_index_t>& channels,
      const PaimonTableHandle::MergeOptions& options);

  /// Returns PaimonMergeFunction::extraColumns() of a partial-update table: the
  /// sequence fields besides 'columns' of the sequence groups of 'columns'.
  static std::vector<std::string> extraColumns(
      const PaimonTableHandle::MergeOptions& options,
      const std::vector<std::string>& columns);

  /// 'groupSequenceFields' holds the indices in 'fields' of the sequence fields
  /// of each group. 'hasSequenceGroups' tells whether the table has sequence
  /// groups, even if no merged column is in one.
  PaimonPartialUpdateMergeFunction(
      std::vector<Field> fields,
      std::vector<std::vector<size_t>> groupSequenceFields,
      bool hasSequenceGroups,
      bool ignoreDelete,
      bool removeRecordOnDelete);

  void reset() override;

  void add(const RowVector& input, vector_size_t row, PaimonRowKind kind)
      override;

  PaimonRowKind resultKind() const override {
    return deleted_ || !inserted_ ? PaimonRowKind::kDelete
                                  : PaimonRowKind::kInsert;
  }

  void write(vector_size_t row, RowVector& output) const override;

 private:
  // Value of a column without an aggregate function: an input value, or null.
  struct Value {
    const BaseVector* vector{nullptr};
    vector_size_t row{0};
  };

  // Merges a DELETE or UPDATE_BEFORE row of kind 'kind'. The first row of a key
  // sets the merged row even if it is skipped, as Paimon Java's initRow does.
  // Then 'ignore-delete' skips the row, a table with sequence groups retracts
  // them, and with 'partial-update.remove-record-on-delete' a DELETE row
  // replaces the merged row while an UPDATE_BEFORE row is skipped. Else the row
  // fails.
  void retract(const RowVector& input, vector_size_t row, PaimonRowKind kind);

  // Sets column 'field' of the merged row to row 'row' of 'input', even to a
  // null. Keeps the state of an aggregate function.
  void set(size_t field, const RowVector& input, vector_size_t row);

  // Sets every column of the merged row to row 'row' of 'input', as Paimon
  // Java's initRow does.
  void setRow(const RowVector& input, vector_size_t row);

  // Paimon Java's updateNonNullFields.
  void updateNonNullFields(const RowVector& input, vector_size_t row);

  // Merges an INSERT or UPDATE_AFTER row into a table with sequence groups, as
  // Paimon Java's updateWithSequenceGroup does. Columns of no group take
  // non-null values or aggregate. Each group whose sequence fields the row
  // sets compares them with those of the merged row:
  // - If the row is older, only the aggregated columns of the group take it,
  //   in reverse.
  // - Else the sequence fields of the group take the values of the row
  //   together, and the other columns take theirs even if null, or aggregate.
  void updateWithSequenceGroups(const RowVector& input, vector_size_t row);

  // Merges a DELETE or UPDATE_BEFORE row into a table with sequence groups, as
  // Paimon Java's retractWithSequenceGroup does. Columns of no group keep
  // their values. In each group whose sequence fields the row sets, the
  // aggregated columns retract the row. If the row is not older than the
  // merged row in the group:
  // - The other columns of the group become null.
  // - The sequence fields of the group take the values of the row, unless
  //   one of them is in 'partial-update.remove-record-on-sequence-group' and
  //   the row is a DELETE, which then replaces the merged row.
  void retractWithSequenceGroups(
      const RowVector& input,
      vector_size_t row,
      PaimonRowKind kind);

  // Returns true if the sequence fields of group 'group' are all null in row
  // 'row' of 'input'.
  bool isEmptyGroup(size_t group, const RowVector& input, vector_size_t row)
      const;

  // Compares the sequence fields of group 'group' in row 'row' of 'input' with
  // those of the merged row, in order with nulls first, as Paimon Java's
  // UserDefinedSeqComparator does. Returns a negative value if the row is
  // older than the merged row in the group, 0 if its sequence fields are the
  // same, and a positive value if it is newer.
  int32_t compareSequence(
      size_t group,
      const RowVector& input,
      vector_size_t row) const;

  // Merged columns, in the order of the channels create() takes.
  const std::vector<Field> fields_;
  // Indices in 'fields_' of the sequence fields of each group of the merged
  // columns.
  const std::vector<std::vector<size_t>> groupSequenceFields_;
  // Whether the table has sequence groups, even if no merged column is in one.
  // DELETE and UPDATE_BEFORE rows then retract the groups instead of failing.
  const bool hasSequenceGroups_;
  // 'ignore-delete': whether DELETE and UPDATE_BEFORE rows are skipped, after
  // the first row of a key sets the merged row.
  const bool ignoreDelete_;
  // 'partial-update.remove-record-on-delete': whether a DELETE row replaces
  // the merged row of a table without sequence groups.
  const bool removeRecordOnDelete_;

  // Merged values of the columns without aggregate functions.
  std::vector<Value> values_;
  // Whether a retract set the sequence fields of each group.
  std::vector<bool> updatedGroups_;
  // Whether the last row was a DELETE that replaced the merged row, Paimon
  // Java's currentDeleteRow.
  bool deleted_{false};
  // Whether the key has an INSERT or UPDATE_AFTER row, Paimon Java's
  // meetInsert.
  bool inserted_{false};
  // Whether a row set the merged row, Paimon Java's notNullColumnFilled.
  bool initialized_{false};
};

} // namespace facebook::velox::connector::paimon
