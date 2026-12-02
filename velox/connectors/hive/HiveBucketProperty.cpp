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
#include "velox/connectors/hive/HiveBucketProperty.h"

#include <sstream>

#include "velox/common/EnumDefine.h"

namespace facebook::velox::connector::hive {

HiveSortingColumn::HiveSortingColumn(
    const std::string& sortColumn,
    const core::SortOrder& sortOrder)
    : sortColumn_(sortColumn), sortOrder_(sortOrder) {
  VELOX_USER_CHECK(!sortColumn_.empty(), "hive sort column must be set");

  if ((sortOrder_.isAscending() && !sortOrder_.isNullsFirst()) ||
      (!sortOrder_.isAscending() && sortOrder_.isNullsFirst())) [[unlikely]] {
    VELOX_USER_FAIL("Bad hive sort order: {}", toString());
  }
}

folly::dynamic HiveSortingColumn::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = "HiveSortingColumn";
  obj["columnName"] = sortColumn_;
  obj["sortOrder"] = sortOrder_.serialize();
  return obj;
}

std::shared_ptr<HiveSortingColumn> HiveSortingColumn::deserialize(
    const folly::dynamic& obj,
    void* context) {
  const std::string columnName = obj["columnName"].asString();
  const auto sortOrder = core::SortOrder::deserialize(obj["sortOrder"]);
  return std::make_shared<HiveSortingColumn>(columnName, sortOrder);
}

std::string HiveSortingColumn::toString() const {
  return fmt::format(
      "[COLUMN[{}] ORDER[{}]]", sortColumn_, sortOrder_.toString());
}

void HiveSortingColumn::registerSerDe() {
  auto& registry = DeserializationWithContextRegistryForSharedPtr();
  registry.Register("HiveSortingColumn", HiveSortingColumn::deserialize);
}

HiveBucketProperty::HiveBucketProperty(
    Kind kind,
    int32_t bucketCount,
    const std::vector<std::string>& bucketedBy,
    const std::vector<TypePtr>& bucketedTypes,
    const std::vector<HiveSortingColumnPtr>& sortedBy,
    uint32_t numUniqueKeyColumns)
    : kind_(kind),
      bucketCount_(bucketCount),
      bucketedBy_(bucketedBy),
      bucketedTypes_(bucketedTypes),
      sortedBy_(sortedBy),
      numUniqueKeyColumns_(numUniqueKeyColumns) {
  VELOX_USER_CHECK_GT(bucketCount_, 0, "Hive bucket count can't be zero");
  VELOX_USER_CHECK(!bucketedBy_.empty(), "Hive bucket columns must be set");
  VELOX_USER_CHECK_EQ(
      bucketedBy_.size(),
      bucketedTypes_.size(),
      "The number of hive bucket columns and types do not match {}",
      toString());
  VELOX_USER_CHECK_LE(
      numUniqueKeyColumns_,
      sortedBy_.size(),
      "The number of unique key columns is above the number of sort columns {}",
      toString());
}

namespace {
const auto& kindNames() {
  static const folly::F14FastMap<HiveBucketProperty::Kind, std::string_view>
      kNames = {
          {HiveBucketProperty::Kind::kHiveCompatible, "HIVE_COMPATIBLE"},
          {HiveBucketProperty::Kind::kPrestoNative, "PRESTO_NATIVE"},
      };
  return kNames;
}
} // namespace

VELOX_DEFINE_EMBEDDED_ENUM_NAME(HiveBucketProperty, Kind, kindNames)

folly::dynamic HiveBucketProperty::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = "HiveBucketProperty";
  obj["kind"] = static_cast<int64_t>(kind_);
  obj["bucketCount"] = bucketCount_;
  obj["bucketedBy"] = ISerializable::serialize(bucketedBy_);
  obj["bucketedTypes"] = ISerializable::serialize(bucketedTypes_);
  obj["sortedBy"] = ISerializable::serialize(sortedBy_);
  obj["numUniqueKeyColumns"] = static_cast<int64_t>(numUniqueKeyColumns_);
  return obj;
}

std::shared_ptr<HiveBucketProperty> HiveBucketProperty::deserialize(
    const folly::dynamic& obj,
    void* context) {
  const Kind kind = static_cast<Kind>(obj["kind"].asInt());
  const int32_t bucketCount = obj["bucketCount"].asInt();
  const auto bucketedBy =
      ISerializable::deserialize<std::vector<std::string>>(obj["bucketedBy"]);
  const auto bucketedTypes = ISerializable::deserialize<std::vector<Type>>(
      obj["bucketedTypes"], context);
  const auto sortedBy =
      ISerializable::deserialize<std::vector<HiveSortingColumn>>(
          obj["sortedBy"], context);
  // Absent in plans serialized before numUniqueKeyColumns existed.
  const auto numUniqueKeyColumns =
      static_cast<uint32_t>(obj.getDefault("numUniqueKeyColumns", 0).asInt());
  return std::make_shared<HiveBucketProperty>(
      kind,
      bucketCount,
      bucketedBy,
      bucketedTypes,
      sortedBy,
      numUniqueKeyColumns);
}

void HiveBucketProperty::registerSerDe() {
  auto& registry = DeserializationWithContextRegistryForSharedPtr();
  registry.Register("HiveBucketProperty", HiveBucketProperty::deserialize);
}

std::string HiveBucketProperty::toString() const {
  std::stringstream out;
  out << "\nHiveBucketProperty[<" << toName(kind_) << " " << bucketCount_
      << ">\n";
  out << "\tBucket Columns:\n";
  for (const auto& column : bucketedBy_) {
    out << "\t\t" << column << "\n";
  }
  out << "\tBucket Types:\n";
  for (const auto& type : bucketedTypes_) {
    out << "\t\t" << type->toString() << "\n";
  }
  if (!sortedBy_.empty()) {
    out << "\tSortedBy Columns:\n";
    for (const auto& sortColumn : sortedBy_) {
      out << "\t\t" << sortColumn->toString() << "\n";
    }
  }
  if (numUniqueKeyColumns_ > 0) {
    out << "\tUnique Key Columns: " << numUniqueKeyColumns_ << "\n";
  }
  out << "]\n";
  return out.str();
}

} // namespace facebook::velox::connector::hive
