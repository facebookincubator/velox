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
#include "velox/connectors/paimon/PaimonTableHandle.h"

#include <fmt/ranges.h>
#include <folly/String.h>
#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <unordered_set>

namespace facebook::velox::connector::paimon {
namespace {

// Paimon writes partition columns into data files at their table positions, so
// every table column is stored. Readers that bind file columns by position
// need the partition columns in place; partition values still come from the
// split.
RowTypePtr storedDataColumns(
    const RowTypePtr& rowType,
    const std::vector<std::string>& partitionKeys) {
  VELOX_USER_CHECK_NOT_NULL(rowType, "Missing Paimon table row type");
  std::unordered_set<column_index_t> partitions;
  for (const auto& name : partitionKeys) {
    const auto index = rowType->getChildIdxIfExists(name);
    VELOX_USER_CHECK(
        index.has_value(), "Unknown Paimon partition column '{}'", name);
    VELOX_USER_CHECK(
        partitions.insert(*index).second,
        "Duplicate Paimon partition column '{}'",
        name);
  }
  return rowType;
}

// Checks the primary keys and returns those that are not partition columns, as
// Paimon Java's TableSchema.trimmedPrimaryKeys does.
std::vector<std::string> checkPrimaryKeys(
    PaimonTableType tableType,
    const RowTypePtr& rowType,
    const std::vector<std::string>& primaryKeys,
    const std::vector<std::string>& partitionKeys) {
  if (primaryKeys.empty()) {
    return {};
  }
  VELOX_USER_CHECK_EQ(
      tableType,
      PaimonTableType::kPrimaryKey,
      "Paimon append-only table cannot have primary keys");
  std::unordered_set<std::string> keys;
  std::vector<std::string> nonPartitionKeys;
  for (const auto& key : primaryKeys) {
    VELOX_USER_CHECK(
        rowType->containsChild(key), "Unknown Paimon primary key: {}", key);
    VELOX_USER_CHECK(
        keys.insert(key).second, "Duplicate Paimon primary key: {}", key);
    if (std::find(partitionKeys.begin(), partitionKeys.end(), key) ==
        partitionKeys.end()) {
      nonPartitionKeys.push_back(key);
    }
  }
  VELOX_USER_CHECK(
      !nonPartitionKeys.empty(),
      "Paimon primary keys must not all be partition columns: [{}]",
      fmt::join(primaryKeys, ", "));
  return nonPartitionKeys;
}

// Parses 'value' of the boolean table option 'key', in any capitalization.
bool parseBooleanOption(std::string_view key, std::string_view value) {
  std::string lower{value};
  folly::toLowerAscii(lower);
  if (lower == "true") {
    return true;
  }
  VELOX_USER_CHECK_EQ(
      lower, "false", "Paimon table option must be true or false: {}", key);
  return false;
}

// Returns 'value' of the 'changelog-producer' table option in lower case, after
// checking that it is a PaimonChangelogProducer value in any capitalization.
std::string parseChangelogProducer(std::string_view value) {
  std::string lower{value};
  folly::toLowerAscii(lower);
  VELOX_USER_CHECK(
      lower == PaimonChangelogProducer::kNone ||
          lower == PaimonChangelogProducer::kInput ||
          lower == PaimonChangelogProducer::kFullCompaction ||
          lower == PaimonChangelogProducer::kLookup,
      "Unknown Paimon changelog-producer: {}",
      value);
  return lower;
}

// Parses an int option as Java's Integer.parseInt does: an optional sign, then
// decimal digits.
int32_t parseIntegerOption(std::string_view key, std::string_view value) {
  auto digits = value;
  const bool negative = digits.starts_with('-');
  if (negative || digits.starts_with('+')) {
    digits.remove_prefix(1);
  }
  const bool isNumber = !digits.empty() &&
      std::all_of(digits.begin(), digits.end(), [](char digit) {
        return digit >= '0' && digit <= '9';
      });
  VELOX_USER_CHECK(isNumber, "Paimon table option must be an integer: {}", key);
  int64_t magnitude{0};
  for (const char digit : digits) {
    magnitude = magnitude * 10 + (digit - '0');
    // 2^31 is the magnitude of the smallest int.
    VELOX_USER_CHECK_LE(
        magnitude,
        int64_t{1} << 31,
        "Paimon table option must be an integer: {}",
        key);
  }
  const auto result = negative ? -magnitude : magnitude;
  VELOX_USER_CHECK_LE(
      result,
      std::numeric_limits<int32_t>::max(),
      "Paimon table option must be an integer: {}",
      key);
  return static_cast<int32_t>(result);
}

bool contains(const std::vector<std::string>& names, const std::string& name) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

// Splits a list option as Java's String.split(",") does: drops trailing empty
// fields, and returns a value without commas whole.
std::vector<std::string> splitList(std::string_view value) {
  if (value.find(',') == std::string_view::npos) {
    return {std::string(value)};
  }
  std::vector<std::string_view> pieces;
  folly::split(',', value, pieces);
  // Not folly::split's 'ignoreEmpty', which also drops empty fields in the
  // middle. Java keeps those, so 'a,,b' fails as an unknown column.
  while (!pieces.empty() && pieces.back().empty()) {
    pieces.pop_back();
  }
  return {pieces.begin(), pieces.end()};
}

using FieldAggregation = PaimonTableHandle::MergeOptions::FieldAggregation;
using SequenceGroup = PaimonTableHandle::MergeOptions::SequenceGroup;

// Returns the 'fields.<column>.aggregate-function' option, or else the
// 'fields.default-aggregate-function' option, if either is set.
std::optional<std::string> aggregateFunctionOption(
    const std::string& column,
    const std::unordered_map<std::string, std::string>& options) {
  if (auto it =
          options.find(PaimonTableOptions::fieldAggregateFunction(column));
      it != options.end()) {
    return it->second;
  }
  if (auto it =
          options.find(PaimonTableOptions::kFieldsDefaultAggregateFunction);
      it != options.end()) {
    return it->second;
  }
  return std::nullopt;
}

// Returns the aggregation of 'column' by 'function' with the
// 'fields.<column>.*' options, which Paimon Java reads only for the functions
// that take them.
FieldAggregation makeFieldAggregation(
    std::string function,
    const std::string& column,
    const std::unordered_map<std::string, std::string>& options) {
  FieldAggregation aggregation;
  aggregation.function = std::move(function);
  if (auto it = options.find(PaimonTableOptions::fieldIgnoreRetract(column));
      it != options.end()) {
    aggregation.ignoreRetract = parseBooleanOption(it->first, it->second);
  }
  const auto& name = aggregation.function;
  if (name == PaimonAggregateFunction::kCollect ||
      name == PaimonAggregateFunction::kListAgg) {
    if (auto it = options.find(PaimonTableOptions::fieldDistinct(column));
        it != options.end()) {
      aggregation.distinct = parseBooleanOption(it->first, it->second);
    }
  }
  if (name == PaimonAggregateFunction::kListAgg) {
    if (auto it =
            options.find(PaimonTableOptions::fieldListAggDelimiter(column));
        it != options.end()) {
      aggregation.listAggDelimiter = it->second;
    }
  }
  if (name == PaimonAggregateFunction::kNestedUpdate ||
      name == PaimonAggregateFunction::kNestedPartialUpdate) {
    if (auto it = options.find(PaimonTableOptions::fieldNestedKey(column));
        it != options.end()) {
      for (const auto& field : splitList(it->second)) {
        aggregation.nestedKey.emplace_back(folly::trimWhitespace(field));
      }
    }
  }
  if (name == PaimonAggregateFunction::kNestedUpdate) {
    if (auto it = options.find(PaimonTableOptions::fieldCountLimit(column));
        it != options.end()) {
      aggregation.countLimit = parseIntegerOption(it->first, it->second);
    }
  }
  if (name == PaimonAggregateFunction::kMergeMapWithKeyTime) {
    if (auto it = options.find(PaimonTableOptions::fieldTsField(column));
        it != options.end()) {
      aggregation.tsField = it->second;
    }
  }
  return aggregation;
}

// Resolves the aggregate function of every column of an aggregation table as
// Paimon Java's AggregateMergeFunction.getAggFuncName does.
std::unordered_map<std::string, FieldAggregation> parseFieldAggregations(
    const RowTypePtr& rowType,
    const std::vector<std::string>& primaryKeys,
    const std::vector<std::string>& sequenceFields,
    const std::unordered_map<std::string, std::string>& options) {
  std::unordered_map<std::string, FieldAggregation> fieldAggregations;
  for (const auto& name : rowType->names()) {
    std::string function;
    if (contains(sequenceFields, name)) {
      function = PaimonAggregateFunction::kLastValue;
    } else if (contains(primaryKeys, name)) {
      function = PaimonAggregateFunction::kPrimaryKey;
    } else {
      function = aggregateFunctionOption(name, options)
                     .value_or(PaimonAggregateFunction::kLastNonNullValue);
    }
    fieldAggregations.emplace(
        name, makeFieldAggregation(std::move(function), name, options));
  }
  return fieldAggregations;
}

// Parses the 'fields.<sequence fields>.sequence-group' options of a
// partial-update table as Paimon Java's PartialUpdateMergeFunction.Factory
// does. Java takes the options in hash order, which decides the group of a
// column in more than one group, so such a column fails here.
std::vector<SequenceGroup> parseSequenceGroups(
    const RowTypePtr& rowType,
    const std::unordered_map<std::string, std::string>& options) {
  constexpr std::string_view kPrefix{"fields."};
  constexpr std::string_view kSuffix{".sequence-group"};
  std::vector<std::string> keys;
  for (const auto& [key, _] : options) {
    if (key.size() > kPrefix.size() + kSuffix.size() &&
        key.starts_with(kPrefix) && key.ends_with(kSuffix)) {
      keys.push_back(key);
    }
  }
  std::sort(keys.begin(), keys.end());
  const auto checkColumn = [&](const std::string& name) {
    VELOX_USER_CHECK(
        rowType->containsChild(name),
        "Unknown Paimon sequence group column: {}",
        name);
  };
  std::vector<SequenceGroup> groups;
  // Index in 'groups' of the group of each column.
  folly::F14FastMap<std::string, size_t> columnGroups;
  for (const auto& key : keys) {
    const auto index = groups.size();
    SequenceGroup group;
    group.sequenceFields = splitList(
        std::string_view(key).substr(
            kPrefix.size(), key.size() - kPrefix.size() - kSuffix.size()));
    // Only a key of commas, such as 'fields.,.sequence-group', has none. Such a
    // group would compare no rows and never update its columns.
    VELOX_USER_CHECK(
        !group.sequenceFields.empty(),
        "Paimon sequence group must have a sequence field: {}",
        key);
    for (const auto& name : group.sequenceFields) {
      checkColumn(name);
    }
    for (auto& name : splitList(options.at(key))) {
      checkColumn(name);
      // A sequence field that its own group lists stays a sequence field, as
      // in Paimon Java.
      if (contains(group.sequenceFields, name)) {
        continue;
      }
      VELOX_USER_CHECK(
          columnGroups.emplace(name, index).second,
          "Paimon sequence groups define a column more than once: {}",
          name);
      group.fields.push_back(std::move(name));
    }
    for (const auto& name : group.sequenceFields) {
      const auto [it, inserted] = columnGroups.emplace(name, index);
      if (!inserted) {
        VELOX_USER_CHECK_EQ(
            it->second,
            index,
            "Paimon sequence groups define a column more than once: {}",
            name);
      }
    }
    groups.push_back(std::move(group));
  }
  return groups;
}

// Resolves the aggregate functions of a partial-update table as Paimon Java's
// PartialUpdateMergeFunction.getAggFuncName does.
std::unordered_map<std::string, FieldAggregation>
parsePartialUpdateAggregations(
    const RowTypePtr& rowType,
    const std::vector<std::string>& primaryKeys,
    const std::vector<SequenceGroup>& sequenceGroups,
    const std::unordered_map<std::string, std::string>& options) {
  folly::F14FastSet<std::string> sequenceFields;
  folly::F14FastSet<std::string> groupColumns;
  for (const auto& group : sequenceGroups) {
    sequenceFields.insert(
        group.sequenceFields.begin(), group.sequenceFields.end());
    groupColumns.insert(group.fields.begin(), group.fields.end());
  }
  std::unordered_map<std::string, FieldAggregation> fieldAggregations;
  for (const auto& name : rowType->names()) {
    if (sequenceFields.count(name) > 0) {
      continue;
    }
    std::string function;
    if (contains(primaryKeys, name)) {
      function = PaimonAggregateFunction::kPrimaryKey;
    } else {
      auto option = aggregateFunctionOption(name, options);
      if (!option.has_value()) {
        continue;
      }
      if (groupColumns.count(name) == 0) {
        VELOX_USER_CHECK_EQ(
            *option,
            PaimonAggregateFunction::kLastNonNullValue,
            "Paimon partial-update column takes an aggregate function "
            "outside of a sequence group: {}",
            name);
      }
      function = std::move(*option);
    }
    fieldAggregations.emplace(
        name, makeFieldAggregation(std::move(function), name, options));
  }
  return fieldAggregations;
}

// Parses the options of a partial-update table into 'mergeOptions' and checks
// them as Paimon Java's PartialUpdateMergeFunction.Factory does.
void parsePartialUpdateOptions(
    const RowTypePtr& rowType,
    const std::vector<std::string>& primaryKeys,
    const std::unordered_map<std::string, std::string>& options,
    PaimonTableHandle::MergeOptions& mergeOptions) {
  if (auto it =
          options.find(PaimonTableOptions::kPartialUpdateRemoveRecordOnDelete);
      it != options.end()) {
    mergeOptions.partialUpdateRemoveRecordOnDelete =
        parseBooleanOption(it->first, it->second);
  }
  mergeOptions.sequenceGroups = parseSequenceGroups(rowType, options);
  mergeOptions.fieldAggregations = parsePartialUpdateAggregations(
      rowType, primaryKeys, mergeOptions.sequenceGroups, options);

  const auto removeRecordIt = options.find(
      PaimonTableOptions::kPartialUpdateRemoveRecordOnSequenceGroup);
  if (mergeOptions.partialUpdateRemoveRecordOnDelete) {
    VELOX_USER_CHECK(
        !mergeOptions.ignoreDelete,
        "Paimon table options '{}' and '{}' cannot both be true",
        PaimonTableOptions::kIgnoreDelete,
        PaimonTableOptions::kPartialUpdateRemoveRecordOnDelete);
  }
  if (removeRecordIt != options.end()) {
    VELOX_USER_CHECK(
        !mergeOptions.ignoreDelete,
        "Paimon table option '{}' cannot be set when '{}' is true",
        PaimonTableOptions::kPartialUpdateRemoveRecordOnSequenceGroup,
        PaimonTableOptions::kIgnoreDelete);
  }
  if (mergeOptions.partialUpdateRemoveRecordOnDelete) {
    VELOX_USER_CHECK(
        mergeOptions.sequenceGroups.empty(),
        "Paimon table option '{}' cannot be true for a table with sequence "
        "groups",
        PaimonTableOptions::kPartialUpdateRemoveRecordOnDelete);
  }
  if (removeRecordIt == options.end()) {
    return;
  }
  for (auto& name : splitList(removeRecordIt->second)) {
    const bool sequenceField = std::any_of(
        mergeOptions.sequenceGroups.begin(),
        mergeOptions.sequenceGroups.end(),
        [&](const auto& group) {
          return contains(group.sequenceFields, name);
        });
    VELOX_USER_CHECK(
        sequenceField,
        "Paimon table option '{}' names a column that is not a sequence "
        "field: {}",
        PaimonTableOptions::kPartialUpdateRemoveRecordOnSequenceGroup,
        name);
    mergeOptions.partialUpdateRemoveRecordOnSequenceGroup.push_back(
        std::move(name));
  }
}

// Parses the merge-on-read options of a primary-key table as Paimon Java's
// CoreOptions does, and checks them as its SchemaValidation does.
PaimonTableHandle::MergeOptions parseMergeOptions(
    PaimonTableType tableType,
    const RowTypePtr& rowType,
    const std::vector<std::string>& primaryKeys,
    const std::unordered_map<std::string, std::string>& options) {
  PaimonTableHandle::MergeOptions mergeOptions;
  if (tableType != PaimonTableType::kPrimaryKey) {
    return mergeOptions;
  }
  if (auto it = options.find(PaimonTableOptions::kMergeEngine);
      it != options.end()) {
    mergeOptions.mergeEngine = paimonMergeEngineFromString(it->second);
  }
  for (const auto* key :
       {PaimonTableOptions::kIgnoreDelete,
        PaimonTableOptions::kFirstRowIgnoreDelete,
        PaimonTableOptions::kDeduplicateIgnoreDelete,
        PaimonTableOptions::kPartialUpdateIgnoreDelete}) {
    if (auto it = options.find(key); it != options.end()) {
      mergeOptions.ignoreDelete = parseBooleanOption(key, it->second);
      break;
    }
  }
  if (auto it = options.find(PaimonTableOptions::kSequenceField);
      it != options.end()) {
    // Java's String.split drops trailing empty fields before each field is
    // trimmed.
    std::vector<std::string_view> fields;
    folly::split(',', it->second, fields);
    while (!fields.empty() && fields.back().empty()) {
      fields.pop_back();
    }
    std::unordered_set<std::string> names;
    for (auto field : fields) {
      std::string name(folly::trimWhitespace(field));
      VELOX_USER_CHECK(
          rowType->containsChild(name),
          "Unknown Paimon sequence field: {}",
          name);
      VELOX_USER_CHECK(
          names.insert(name).second,
          "Duplicate Paimon sequence field: {}",
          name);
      mergeOptions.sequenceFields.push_back(std::move(name));
    }
  }
  if (auto it = options.find(PaimonTableOptions::kSequenceFieldSortOrder);
      it != options.end()) {
    std::string order{it->second};
    folly::toLowerAscii(order);
    VELOX_USER_CHECK(
        order == "ascending" || order == "descending",
        "Unknown Paimon sequence.field.sort-order: {}",
        it->second);
    mergeOptions.sequenceFieldsAscending = order == "ascending";
  }
  if (auto it = options.find(PaimonTableOptions::kSequenceSnapshotOrdering);
      it != options.end()) {
    mergeOptions.sequenceSnapshotOrdering =
        parseBooleanOption(it->first, it->second);
  }
  VELOX_USER_CHECK(
      mergeOptions.sequenceFields.empty() ||
          mergeOptions.mergeEngine != PaimonMergeEngine::kFirstRow,
      "Paimon first-row merge engine does not support sequence.field");

  // Paimon Java's CoreOptions.lookupStrategy().
  mergeOptions.needLookup =
      mergeOptions.mergeEngine == PaimonMergeEngine::kFirstRow;
  if (auto it = options.find(PaimonTableOptions::kChangelogProducer);
      it != options.end()) {
    mergeOptions.needLookup |=
        parseChangelogProducer(it->second) == PaimonChangelogProducer::kLookup;
  }
  for (const auto* key :
       {PaimonTableOptions::kDeletionVectorsEnabled,
        PaimonTableOptions::kForceLookup}) {
    if (auto it = options.find(key); it != options.end()) {
      mergeOptions.needLookup |= parseBooleanOption(key, it->second);
    }
  }

  if (mergeOptions.mergeEngine == PaimonMergeEngine::kAggregation ||
      mergeOptions.mergeEngine == PaimonMergeEngine::kPartialUpdate) {
    if (auto it =
            options.find(PaimonTableOptions::kAggregationRemoveRecordOnDelete);
        it != options.end()) {
      mergeOptions.aggregationRemoveRecordOnDelete =
          parseBooleanOption(it->first, it->second);
    }
  }
  if (mergeOptions.mergeEngine == PaimonMergeEngine::kAggregation) {
    mergeOptions.fieldAggregations = parseFieldAggregations(
        rowType, primaryKeys, mergeOptions.sequenceFields, options);
  }
  if (mergeOptions.mergeEngine == PaimonMergeEngine::kPartialUpdate) {
    parsePartialUpdateOptions(rowType, primaryKeys, options, mergeOptions);
  }
  return mergeOptions;
}

} // namespace

// static
std::string PaimonTableOptions::fieldAggregateFunction(
    std::string_view column) {
  return fmt::format("fields.{}.aggregate-function", column);
}

// static
std::string PaimonTableOptions::fieldIgnoreRetract(std::string_view column) {
  return fmt::format("fields.{}.ignore-retract", column);
}

// static
std::string PaimonTableOptions::fieldDistinct(std::string_view column) {
  return fmt::format("fields.{}.distinct", column);
}

// static
std::string PaimonTableOptions::fieldListAggDelimiter(std::string_view column) {
  return fmt::format("fields.{}.list-agg-delimiter", column);
}

// static
std::string PaimonTableOptions::fieldNestedKey(std::string_view column) {
  return fmt::format("fields.{}.nested-key", column);
}

// static
std::string PaimonTableOptions::fieldCountLimit(std::string_view column) {
  return fmt::format("fields.{}.count-limit", column);
}

// static
std::string PaimonTableOptions::fieldTsField(std::string_view column) {
  return fmt::format("fields.{}.ts-field", column);
}

PaimonTableHandle::PaimonTableHandle(
    std::string connectorId,
    std::string tableName,
    int64_t schemaId,
    RowTypePtr rowType,
    std::vector<int32_t> fieldIds,
    PaimonTableType tableType,
    std::vector<std::string> partitionKeys,
    std::unordered_map<std::string, std::string> options,
    common::SubfieldFilters subfieldFilters,
    core::TypedExprPtr remainingFilter,
    std::vector<connector::FileColumnHandlePtr> filterColumnHandles,
    double sampleRate,
    std::string dbName,
    std::vector<std::string> primaryKeys)
    : connector::FileTableHandle(
          std::move(connectorId),
          std::move(tableName),
          std::move(subfieldFilters),
          std::move(remainingFilter),
          storedDataColumns(rowType, partitionKeys),
          /*tableParameters=*/{},
          sampleRate,
          std::move(dbName)),
      schemaId_(schemaId),
      rowType_(std::move(rowType)),
      fieldIds_(std::move(fieldIds)),
      tableType_(tableType),
      partitionKeys_(std::move(partitionKeys)),
      options_(std::move(options)),
      filterColumnHandles_(std::move(filterColumnHandles)),
      primaryKeys_(std::move(primaryKeys)),
      nonPartitionPrimaryKeys_(
          checkPrimaryKeys(tableType_, rowType_, primaryKeys_, partitionKeys_)),
      mergeOptions_(
          parseMergeOptions(tableType_, rowType_, primaryKeys_, options_)) {
  VELOX_USER_CHECK_GE(schemaId_, 0, "Paimon schema ID must be nonnegative");
  VELOX_USER_CHECK_EQ(
      fieldIds_.size(),
      rowType_->size(),
      "Paimon field IDs must be aligned to table columns");
  std::unordered_set<int32_t> ids;
  for (auto id : fieldIds_) {
    VELOX_USER_CHECK_GE(id, 0, "Paimon field ID must be nonnegative");
    VELOX_USER_CHECK(ids.insert(id).second, "Duplicate Paimon field ID {}", id);
  }
  VELOX_USER_CHECK(
      std::isfinite(sampleRate) && sampleRate > 0 && sampleRate <= 1,
      "Paimon sample rate must be finite and in (0, 1]");
}

std::string PaimonTableHandle::toString() const {
  return fmt::format(
      "PaimonTableHandle[table {}, schemaId {}, tableType {}, dataColumns {}, "
      "sampleRate {}]",
      tableName(),
      schemaId_,
      tableType_,
      dataColumns()->toString(),
      sampleRate());
}

folly::dynamic PaimonTableHandle::serialize() const {
  for (const auto& [subfield, filter] : subfieldFilters()) {
    VELOX_USER_CHECK_NOT_NULL(
        filter,
        "Null filter for subfield '{}' in table '{}'",
        subfield.toString(),
        tableName());
  }
  for (size_t i = 0; i < filterColumnHandles_.size(); ++i) {
    VELOX_USER_CHECK_NOT_NULL(
        filterColumnHandles_[i],
        "Null filter column handle at index {} in table '{}'",
        i,
        tableName());
  }

  folly::dynamic obj = serializeFileFields("PaimonTableHandle");
  obj["version"] = kSerdeVersion;
  obj["schemaId"] = schemaId_;
  obj["rowType"] = rowType_->serialize();
  obj["fieldIds"] = ISerializable::serialize(fieldIds_);
  obj["tableType"] = paimonTableTypeString(tableType_);
  obj["partitionKeys"] = ISerializable::serialize(partitionKeys_);
  obj["options"] = folly::dynamic::object;
  for (const auto& [key, value] : options_) {
    obj["options"][key] = value;
  }
  if (!primaryKeys_.empty()) {
    obj["primaryKeys"] = ISerializable::serialize(primaryKeys_);
  }
  return obj;
}

ConnectorTableHandlePtr PaimonTableHandle::create(
    const folly::dynamic& obj,
    void* context) {
  VELOX_USER_CHECK(
      obj.at("version").isInt() && obj.at("version").asInt() == kSerdeVersion,
      "Unsupported Paimon table handle wire version");

  std::string connectorId;
  std::string tableName;
  std::string dbName;
  double sampleRate{1.0};
  core::TypedExprPtr remainingFilter;
  common::SubfieldFilters filters;
  std::vector<connector::FileColumnHandlePtr> filterColumns;
  VELOX_USER_CHECK(
      obj["subfieldFilters"].isArray(), "Expected Paimon filter array");
  if (auto it = obj.find("filterColumnHandles"); it != obj.items().end()) {
    VELOX_USER_CHECK(
        it->second.isArray(), "Expected Paimon filter column handle array");
  }
  deserializeFileFields(
      obj,
      context,
      connectorId,
      tableName,
      filters,
      remainingFilter,
      filterColumns,
      sampleRate,
      dbName);
  VELOX_USER_CHECK_EQ(
      filters.size(),
      obj["subfieldFilters"].size(),
      "Duplicate Paimon subfield filter");
  if (auto it = obj.find("remainingFilter");
      it != obj.items().end() && !it->second.isNull()) {
    VELOX_USER_CHECK_NOT_NULL(
        remainingFilter, "Invalid Paimon remaining filter");
  }

  std::unordered_map<std::string, std::string> options;
  for (const auto& [key, value] : obj.at("options").items()) {
    options.emplace(key.asString(), value.asString());
  }
  std::vector<std::string> primaryKeys;
  if (auto it = obj.find("primaryKeys"); it != obj.items().end()) {
    primaryKeys =
        ISerializable::deserialize<std::vector<std::string>>(it->second);
  }

  return std::make_shared<PaimonTableHandle>(
      std::move(connectorId),
      std::move(tableName),
      ISerializable::deserialize<int64_t>(obj.at("schemaId")),
      ISerializable::deserialize<RowType>(obj.at("rowType"), context),
      ISerializable::deserialize<std::vector<int32_t>>(obj.at("fieldIds")),
      paimonTableTypeFromString(obj.at("tableType").asString()),
      ISerializable::deserialize<std::vector<std::string>>(
          obj.at("partitionKeys")),
      std::move(options),
      std::move(filters),
      std::move(remainingFilter),
      std::move(filterColumns),
      sampleRate,
      std::move(dbName),
      std::move(primaryKeys));
}

void PaimonTableHandle::registerSerDe() {
  DeserializationWithContextRegistryForSharedPtr().Register(
      "PaimonTableHandle", create);
}

} // namespace facebook::velox::connector::paimon
