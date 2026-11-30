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
#include "velox/connectors/paimon/PaimonPartialUpdateMergeFunction.h"

#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>
#include <algorithm>

namespace facebook::velox::connector::paimon {

// static
std::unique_ptr<PaimonMergeFunction> PaimonPartialUpdateMergeFunction::create(
    const RowTypePtr& type,
    const std::vector<column_index_t>& channels,
    const PaimonTableHandle::MergeOptions& options) {
  // Index in options.sequenceGroups of the group of each column.
  folly::F14FastMap<std::string, size_t> columnGroups;
  folly::F14FastSet<std::string> sequenceFields;
  for (size_t group = 0; group < options.sequenceGroups.size(); ++group) {
    for (const auto& name : options.sequenceGroups[group].sequenceFields) {
      columnGroups.emplace(name, group);
      sequenceFields.insert(name);
    }
    for (const auto& name : options.sequenceGroups[group].fields) {
      columnGroups.emplace(name, group);
    }
  }
  const auto& removeRecordFields =
      options.partialUpdateRemoveRecordOnSequenceGroup;

  std::vector<Field> fields;
  fields.reserve(channels.size());
  // Index in 'fields' of each column.
  folly::F14FastMap<std::string, size_t> fieldIndices;
  // Index in 'groupSequenceFields' of the groups of the merged columns, by
  // their index in options.sequenceGroups.
  folly::F14FastMap<size_t, size_t> groupIndices;
  for (const auto channel : channels) {
    const auto& name = type->nameOf(channel);
    Field field{
        .channel = channel,
        .group = std::nullopt,
        .sequenceField = sequenceFields.count(name) > 0,
        .removeRecordOnDelete =
            std::find(
                removeRecordFields.begin(), removeRecordFields.end(), name) !=
            removeRecordFields.end(),
        .aggregator = nullptr,
    };
    if (auto it = columnGroups.find(name); it != columnGroups.end()) {
      field.group =
          groupIndices.emplace(it->second, groupIndices.size()).first->second;
    }
    if (auto it = options.fieldAggregations.find(name);
        it != options.fieldAggregations.end()) {
      field.aggregator = createFieldAggregator(
          options, it->second, name, type->childAt(channel));
    }
    fieldIndices.emplace(name, fields.size());
    fields.push_back(std::move(field));
  }

  std::vector<std::vector<size_t>> groupSequenceFields(groupIndices.size());
  for (const auto& [optionsGroup, group] : groupIndices) {
    for (const auto& name :
         options.sequenceGroups[optionsGroup].sequenceFields) {
      const auto it = fieldIndices.find(name);
      VELOX_CHECK(
          it != fieldIndices.end(),
          "Paimon partial-update merge must read the sequence field: {}",
          name);
      groupSequenceFields[group].push_back(it->second);
    }
  }
  return std::make_unique<PaimonPartialUpdateMergeFunction>(
      std::move(fields),
      std::move(groupSequenceFields),
      !options.sequenceGroups.empty(),
      options.ignoreDelete,
      options.partialUpdateRemoveRecordOnDelete);
}

// static
std::vector<std::string> PaimonPartialUpdateMergeFunction::extraColumns(
    const PaimonTableHandle::MergeOptions& options,
    const std::vector<std::string>& columns) {
  using SequenceGroup = PaimonTableHandle::MergeOptions::SequenceGroup;
  folly::F14FastMap<std::string, const SequenceGroup*> columnGroups;
  for (const auto& group : options.sequenceGroups) {
    for (const auto& name : group.sequenceFields) {
      columnGroups.emplace(name, &group);
    }
    for (const auto& name : group.fields) {
      columnGroups.emplace(name, &group);
    }
  }
  folly::F14FastSet<std::string> readColumns(columns.begin(), columns.end());
  std::vector<std::string> extra;
  for (const auto& column : columns) {
    const auto it = columnGroups.find(column);
    if (it == columnGroups.end()) {
      continue;
    }
    for (const auto& name : it->second->sequenceFields) {
      if (readColumns.insert(name).second) {
        extra.push_back(name);
      }
    }
  }
  return extra;
}

PaimonPartialUpdateMergeFunction::PaimonPartialUpdateMergeFunction(
    std::vector<Field> fields,
    std::vector<std::vector<size_t>> groupSequenceFields,
    bool hasSequenceGroups,
    bool ignoreDelete,
    bool removeRecordOnDelete)
    : fields_(std::move(fields)),
      groupSequenceFields_(std::move(groupSequenceFields)),
      hasSequenceGroups_(hasSequenceGroups),
      ignoreDelete_(ignoreDelete),
      removeRecordOnDelete_(removeRecordOnDelete),
      values_(fields_.size()),
      updatedGroups_(groupSequenceFields_.size()) {}

void PaimonPartialUpdateMergeFunction::reset() {
  for (const auto& field : fields_) {
    if (field.aggregator != nullptr) {
      field.aggregator->reset();
    }
  }
  std::fill(values_.begin(), values_.end(), Value{});
  deleted_ = false;
  inserted_ = false;
  initialized_ = false;
}

void PaimonPartialUpdateMergeFunction::add(
    const RowVector& input,
    vector_size_t row,
    PaimonRowKind kind) {
  deleted_ = false;
  if (isRetract(kind)) {
    retract(input, row, kind);
    return;
  }
  if (groupSequenceFields_.empty()) {
    updateNonNullFields(input, row);
  } else {
    updateWithSequenceGroups(input, row);
  }
  inserted_ = true;
  initialized_ = true;
}

void PaimonPartialUpdateMergeFunction::write(
    vector_size_t row,
    RowVector& output) const {
  for (size_t i = 0; i < fields_.size(); ++i) {
    auto& column = *output.childAt(fields_[i].channel);
    if (fields_[i].aggregator != nullptr) {
      fields_[i].aggregator->write(row, column);
      continue;
    }
    const auto& value = values_[i];
    if (value.vector == nullptr) {
      column.setNull(row, true);
    } else {
      column.copy(value.vector, row, value.row, 1);
    }
  }
}

void PaimonPartialUpdateMergeFunction::retract(
    const RowVector& input,
    vector_size_t row,
    PaimonRowKind kind) {
  if (!initialized_) {
    setRow(input, row);
    initialized_ = true;
  }
  if (ignoreDelete_) {
    return;
  }
  if (hasSequenceGroups_) {
    retractWithSequenceGroups(input, row, kind);
    return;
  }
  if (removeRecordOnDelete_) {
    if (kind == PaimonRowKind::kDelete) {
      deleted_ = true;
      setRow(input, row);
    }
    return;
  }
  VELOX_USER_FAIL(
      "Paimon partial-update table cannot merge a DELETE or UPDATE_BEFORE "
      "row unless '{}' or '{}' is true or the table has sequence groups",
      PaimonTableOptions::kIgnoreDelete,
      PaimonTableOptions::kPartialUpdateRemoveRecordOnDelete);
}

void PaimonPartialUpdateMergeFunction::set(
    size_t field,
    const RowVector& input,
    vector_size_t row) {
  const auto& column = *input.childAt(fields_[field].channel);
  if (fields_[field].aggregator != nullptr) {
    fields_[field].aggregator->set(column, row);
    return;
  }
  values_[field] = column.isNullAt(row) ? Value{} : Value{&column, row};
}

void PaimonPartialUpdateMergeFunction::setRow(
    const RowVector& input,
    vector_size_t row) {
  for (size_t field = 0; field < fields_.size(); ++field) {
    set(field, input, row);
  }
}

void PaimonPartialUpdateMergeFunction::updateNonNullFields(
    const RowVector& input,
    vector_size_t row) {
  for (size_t field = 0; field < fields_.size(); ++field) {
    if (!input.childAt(fields_[field].channel)->isNullAt(row)) {
      set(field, input, row);
    }
  }
}

void PaimonPartialUpdateMergeFunction::updateWithSequenceGroups(
    const RowVector& input,
    vector_size_t row) {
  for (size_t i = 0; i < fields_.size(); ++i) {
    const auto& field = fields_[i];
    const auto& column = *input.childAt(field.channel);
    if (!field.group.has_value()) {
      if (field.aggregator != nullptr) {
        field.aggregator->add(column, row);
      } else if (!column.isNullAt(row)) {
        set(i, input, row);
      }
      continue;
    }
    const auto group = *field.group;
    if (isEmptyGroup(group, input, row)) {
      continue;
    }
    // A row older than the merged row in this group, such as a row a writer
    // wrote late, must not overwrite the newer values. An aggregated column
    // still takes it, as if it had come before the rows already merged.
    if (compareSequence(group, input, row) < 0) {
      if (field.aggregator != nullptr) {
        field.aggregator->addReversed(column, row);
      }
      continue;
    }
    if (field.sequenceField) {
      for (const auto sequenceField : groupSequenceFields_[group]) {
        set(sequenceField, input, row);
      }
    } else if (field.aggregator != nullptr) {
      field.aggregator->add(column, row);
    } else {
      set(i, input, row);
    }
  }
}

void PaimonPartialUpdateMergeFunction::retractWithSequenceGroups(
    const RowVector& input,
    vector_size_t row,
    PaimonRowKind kind) {
  std::fill(updatedGroups_.begin(), updatedGroups_.end(), false);
  for (size_t i = 0; i < fields_.size(); ++i) {
    const auto& field = fields_[i];
    if (!field.group.has_value()) {
      continue;
    }
    const auto group = *field.group;
    if (isEmptyGroup(group, input, row)) {
      continue;
    }
    const auto& column = *input.childAt(field.channel);
    // A retract older than the merged row in this group leaves the newer
    // values. It still retracts the aggregated columns, which took every row.
    if (compareSequence(group, input, row) < 0) {
      if (field.aggregator != nullptr) {
        field.aggregator->retract(column, row);
      }
      continue;
    }
    if (!field.sequenceField) {
      if (field.aggregator != nullptr) {
        field.aggregator->retract(column, row);
      } else {
        values_[i] = Value{};
      }
      continue;
    }
    if (updatedGroups_[group]) {
      continue;
    }
    for (const auto sequenceField : groupSequenceFields_[group]) {
      if (kind == PaimonRowKind::kDelete &&
          fields_[sequenceField].removeRecordOnDelete) {
        deleted_ = true;
        setRow(input, row);
        return;
      }
      set(sequenceField, input, row);
    }
    updatedGroups_[group] = true;
  }
}

bool PaimonPartialUpdateMergeFunction::isEmptyGroup(
    size_t group,
    const RowVector& input,
    vector_size_t row) const {
  const auto& sequenceFields = groupSequenceFields_[group];
  return std::all_of(
      sequenceFields.begin(), sequenceFields.end(), [&](auto field) {
        return input.childAt(fields_[field].channel)->isNullAt(row);
      });
}

int32_t PaimonPartialUpdateMergeFunction::compareSequence(
    size_t group,
    const RowVector& input,
    vector_size_t row) const {
  for (const auto field : groupSequenceFields_[group]) {
    const auto& column = *input.childAt(fields_[field].channel);
    const auto& value = values_[field];
    const bool inputNull = column.isNullAt(row);
    const bool valueNull = value.vector == nullptr;
    if (inputNull || valueNull) {
      if (inputNull != valueNull) {
        return inputNull ? -1 : 1;
      }
      continue;
    }
    const auto result =
        column.compare(value.vector, row, value.row, CompareFlags{}).value();
    if (result != 0) {
      return result;
    }
  }
  return 0;
}

} // namespace facebook::velox::connector::paimon
