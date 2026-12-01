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
#include "velox/connectors/paimon/PaimonColumnHandle.h"

#include <fmt/ranges.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <limits>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/core/Expressions.h"

namespace facebook::velox::connector::paimon {
namespace {

using hive::HiveColumnHandle;
using hive::HiveColumnHandlePtr;
using hive::HiveTableHandle;

class PaimonTableHandleTest : public testing::Test {
 protected:
  void SetUp() override {
    Type::registerSerDe();
    common::Filter::registerSerDe();
    core::ITypedExpr::registerSerDe();
    PaimonColumnHandle::registerSerDe();
    PaimonTableHandle::registerSerDe();
  }

  static RowTypePtr rowType() {
    return ROW({{"id", BIGINT()}, {"p", VARCHAR()}, {"value", BIGINT()}});
  }

  static std::shared_ptr<PaimonTableHandle> table(
      PaimonTableType type = PaimonTableType::kAppendOnly) {
    return std::make_shared<PaimonTableHandle>(
        "test-paimon",
        "orders",
        int64_t{1} << 40,
        rowType(),
        std::vector<int32_t>{7, 8, 20},
        type,
        std::vector<std::string>{"p"});
  }
};

TEST_F(PaimonTableHandleTest, tableDefinition) {
  const connector::FileTableHandlePtr handle = table();
  EXPECT_EQ(handle->connectorId(), "test-paimon");
  EXPECT_EQ(handle->name(), "orders");
  EXPECT_EQ(handle->dbName(), "");
  EXPECT_EQ(*handle->dataColumns(), *rowType());
  EXPECT_TRUE(handle->tableParameters().empty());
  EXPECT_TRUE(handle->filterColumnHandles().empty());
  EXPECT_TRUE(handle->subfieldFilters().empty());
  EXPECT_EQ(handle->remainingFilter(), nullptr);
  EXPECT_EQ(handle->sampleRate(), 1);
  EXPECT_FALSE(handle->supportsIndexLookup());
  const auto* paimon = handle->as<PaimonTableHandle>();
  ASSERT_NE(paimon, nullptr);
  EXPECT_EQ(paimon->schemaId(), int64_t{1} << 40);
  EXPECT_EQ(*paimon->rowType(), *rowType());
  EXPECT_EQ(paimon->fieldIds(), (std::vector<int32_t>{7, 8, 20}));
  EXPECT_EQ(paimon->partitionKeys(), (std::vector<std::string>{"p"}));
  EXPECT_EQ(paimon->tableType(), PaimonTableType::kAppendOnly);
  EXPECT_EQ(
      table(PaimonTableType::kPrimaryKey)->tableType(),
      PaimonTableType::kPrimaryKey);
  EXPECT_EQ(
      handle->toString(),
      "PaimonTableHandle[table orders, schemaId 1099511627776, tableType "
      "APPEND_ONLY, dataColumns ROW<id:BIGINT,p:VARCHAR,value:BIGINT>, "
      "sampleRate 1]");

  const PaimonTableHandle onlyPartition(
      "test-paimon",
      "t",
      0,
      ROW({{"p", BIGINT()}}),
      {0},
      PaimonTableType::kAppendOnly,
      {"p"});
  EXPECT_EQ(onlyPartition.dataColumns()->size(), 1);
  const auto emptyType = ROW({});
  const PaimonTableHandle empty(
      "test-paimon", "t", 0, emptyType, {}, PaimonTableType::kAppendOnly);
  EXPECT_EQ(empty.dataColumns(), emptyType);
}

TEST_F(PaimonTableHandleTest, roundTrip) {
  common::SubfieldFilters filters;
  filters.emplace(
      common::Subfield("id"),
      std::make_unique<common::BigintRange>(1, 9, false));
  const auto remaining =
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), Variant(true));
  const auto filterColumn = std::make_shared<PaimonColumnHandle>(
      "value", 20, connector::FileColumnHandle::ColumnType::kRegular, BIGINT());
  const std::unordered_map<std::string, std::string> options{
      {"deletion-vectors.enabled", "false"},
      {"data-evolution.enabled", "false"},
      {"data-file.thin-mode", "false"},
      {"row-tracking.enabled", "false"},
      {"bucket", "8"},
      {"skip.header.line.count", "1"}};
  const PaimonTableHandle original(
      "test-paimon",
      "orders",
      int64_t{1} << 40,
      rowType(),
      {7, 8, 20},
      PaimonTableType::kAppendOnly,
      {"p"},
      options,
      std::move(filters),
      remaining,
      {filterColumn},
      0.5,
      "analytics");
  const connector::FileTableHandle& fileHandle = original;
  EXPECT_EQ(fileHandle.name(), "orders");
  EXPECT_EQ(fileHandle.tableName(), "orders");
  EXPECT_EQ(fileHandle.dbName(), "analytics");
  EXPECT_EQ(fileHandle.sampleRate(), 0.5);
  EXPECT_EQ(fileHandle.remainingFilter(), remaining);
  EXPECT_TRUE(fileHandle.tableParameters().empty());
  EXPECT_EQ(*fileHandle.dataColumns(), *rowType());
  ASSERT_EQ(fileHandle.filterColumnHandles().size(), 1);
  EXPECT_EQ(fileHandle.filterColumnHandles()[0], filterColumn);
  EXPECT_EQ(
      fileHandle.subfieldFilters().at(common::Subfield("id"))->serialize(),
      common::BigintRange(1, 9, false).serialize());
  const auto obj = original.serialize();
  const auto copy = ISerializable::deserialize<PaimonTableHandle>(obj);
  ASSERT_NE(copy, nullptr);
  EXPECT_EQ(copy->serialize(), obj);
  EXPECT_EQ(copy->schemaId(), original.schemaId());
  EXPECT_EQ(*copy->rowType(), *original.rowType());
  EXPECT_EQ(copy->fieldIds(), original.fieldIds());
  EXPECT_EQ(copy->partitionKeys(), original.partitionKeys());
  EXPECT_EQ(copy->tableType(), original.tableType());
  EXPECT_EQ(copy->options(), options);
  EXPECT_TRUE(copy->tableParameters().empty());
  EXPECT_EQ(copy->remainingFilter()->toString(), remaining->toString());
  ASSERT_EQ(copy->filterColumnHandles().size(), 1);
  EXPECT_EQ(
      copy->filterColumnHandles()[0]->toString(), filterColumn->toString());
  EXPECT_EQ(copy->dbName(), "analytics");
  EXPECT_EQ(copy->sampleRate(), 0.5);
  EXPECT_FALSE(obj.count("dataColumns"));
  EXPECT_FALSE(obj.count("tableParameters"));
  EXPECT_FALSE(obj.count("schema"));
  EXPECT_FALSE(obj.count("readProfile"));
  EXPECT_FALSE(obj.count("queryOptions"));
}

TEST_F(PaimonTableHandleTest, defaultValues) {
  const folly::dynamic requiredFields = folly::dynamic::object(
      "name", "PaimonTableHandle")("version", 1)("connectorId", "test-paimon")(
      "tableName", "orders")("schemaId", int64_t{1} << 40)(
      "rowType", rowType()->serialize())(
      "fieldIds", folly::dynamic::array(7, 8, 20))("tableType", "APPEND_ONLY")(
      "partitionKeys", folly::dynamic::array("p"))(
      "options", folly::dynamic::object)(
      "subfieldFilters", folly::dynamic::array);
  for (bool explicitDefaults : {false, true}) {
    auto obj = requiredFields;
    if (explicitDefaults) {
      obj["remainingFilter"] = nullptr;
      obj["sampleRate"] = 1.0;
      obj["dbName"] = "";
      obj["filterColumnHandles"] = folly::dynamic::array;
    }
    const auto copy = ISerializable::deserialize<PaimonTableHandle>(obj);
    EXPECT_EQ(copy->remainingFilter(), nullptr);
    EXPECT_EQ(copy->sampleRate(), 1.0);
    EXPECT_TRUE(copy->dbName().empty());
    EXPECT_TRUE(copy->filterColumnHandles().empty());
    EXPECT_EQ(copy->serialize(), requiredFields);
  }
}

TEST_F(PaimonTableHandleTest, commonFieldsMatchHive) {
  HiveColumnHandle::registerSerDe();
  HiveTableHandle::registerSerDe();
  const auto hiveColumn = std::make_shared<HiveColumnHandle>(
      "value",
      connector::FileColumnHandle::ColumnType::kRegular,
      BIGINT(),
      BIGINT());
  const auto paimonColumn = std::make_shared<PaimonColumnHandle>(
      "value", 20, connector::FileColumnHandle::ColumnType::kRegular, BIGINT());

  for (bool withFilters : {false, true}) {
    SCOPED_TRACE(withFilters);
    const auto makeFilters = [&]() {
      common::SubfieldFilters filters;
      if (withFilters) {
        filters.emplace(
            common::Subfield("id"), std::make_unique<common::IsNotNull>());
      }
      return filters;
    };
    const core::TypedExprPtr remaining = withFilters
        ? std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), Variant(true))
        : nullptr;
    const double sampleRate = withFilters ? 0.5 : 1.0;
    const std::string dbName = withFilters ? "analytics" : "";
    const HiveTableHandle hive(
        "test-connector",
        "orders",
        makeFilters(),
        remaining,
        rowType(),
        {},
        {},
        withFilters ? std::vector<HiveColumnHandlePtr>{hiveColumn}
                    : std::vector<HiveColumnHandlePtr>{},
        sampleRate,
        dbName);
    const PaimonTableHandle paimon(
        "test-connector",
        "orders",
        0,
        rowType(),
        {7, 8, 20},
        PaimonTableType::kAppendOnly,
        {},
        {},
        makeFilters(),
        remaining,
        withFilters ? std::vector<connector::FileColumnHandlePtr>{paimonColumn}
                    : std::vector<connector::FileColumnHandlePtr>{},
        sampleRate,
        dbName);
    const auto hiveObj = hive.serialize();
    const auto paimonObj = paimon.serialize();
    for (const auto* field :
         {"connectorId",
          "tableName",
          "subfieldFilters",
          "remainingFilter",
          "sampleRate",
          "dbName"}) {
      ASSERT_EQ(hiveObj.count(field), paimonObj.count(field)) << field;
      if (hiveObj.count(field)) {
        EXPECT_EQ(hiveObj[field], paimonObj[field]) << field;
      }
    }
    EXPECT_EQ(hiveObj.count("filterColumnHandles"), withFilters);
    EXPECT_EQ(paimonObj.count("filterColumnHandles"), withFilters);
    if (withFilters) {
      EXPECT_EQ(
          hiveObj["filterColumnHandles"],
          folly::dynamic::array(hiveColumn->serialize()));
      EXPECT_EQ(
          paimonObj["filterColumnHandles"],
          folly::dynamic::array(paimonColumn->serialize()));
    }
    const auto hiveCopy = ISerializable::deserialize<HiveTableHandle>(hiveObj);
    const auto paimonCopy =
        ISerializable::deserialize<PaimonTableHandle>(paimonObj);
    EXPECT_EQ(hiveCopy->serialize(), hiveObj);
    EXPECT_EQ(paimonCopy->serialize(), paimonObj);
    if (withFilters) {
      ASSERT_EQ(hiveCopy->hiveFilterColumnHandles().size(), 1);
      EXPECT_EQ(
          hiveCopy->hiveFilterColumnHandles()[0]->serialize(),
          hiveColumn->serialize());
      ASSERT_EQ(paimonCopy->filterColumnHandles().size(), 1);
      EXPECT_NE(
          std::dynamic_pointer_cast<const PaimonColumnHandle>(
              paimonCopy->filterColumnHandles()[0]),
          nullptr);
    }
  }
}

TEST_F(PaimonTableHandleTest, subfieldStringSerde) {
  const auto nestedType = ROW({{"a", BIGINT()}});
  common::SubfieldFilters filters;
  filters.emplace(
      common::Subfield("r.a"), std::make_unique<common::IsNotNull>());
  std::vector<common::Subfield> requiredSubfields;
  requiredSubfields.emplace_back("r.a");
  const auto filterColumn = std::make_shared<PaimonColumnHandle>(
      "r",
      7,
      connector::FileColumnHandle::ColumnType::kRegular,
      nestedType,
      std::move(requiredSubfields));
  const PaimonTableHandle original(
      "test-paimon",
      "orders",
      0,
      ROW({{"r", nestedType}}),
      {7},
      PaimonTableType::kAppendOnly,
      {},
      {},
      std::move(filters),
      nullptr,
      {filterColumn});
  const auto obj = original.serialize();
  EXPECT_EQ(obj["subfieldFilters"][0]["subfield"].asString(), "r.a");
  EXPECT_EQ(
      obj["filterColumnHandles"][0]["requiredSubfields"],
      folly::dynamic::array("r.a"));
  const auto copy = ISerializable::deserialize<PaimonTableHandle>(obj);
  ASSERT_EQ(copy->subfieldFilters().size(), 1);
  const auto& path = copy->subfieldFilters().begin()->first;
  EXPECT_EQ(path, common::Subfield("r.a"));
  EXPECT_EQ(
      copy->subfieldFilters().begin()->second->serialize(),
      original.subfieldFilters().begin()->second->serialize());
  ASSERT_EQ(copy->filterColumnHandles().size(), 1);
  EXPECT_EQ(
      copy->filterColumnHandles()[0]->requiredSubfields(),
      filterColumn->requiredSubfields());
}

TEST_F(PaimonTableHandleTest, invalidDefinition) {
  const auto make = [](RowTypePtr type,
                       std::vector<int32_t> ids,
                       std::vector<std::string> partitions = {},
                       int64_t schemaId = 0,
                       double sampleRate = 1.0) {
    return PaimonTableHandle(
        "test-paimon",
        "orders",
        schemaId,
        std::move(type),
        std::move(ids),
        PaimonTableType::kAppendOnly,
        std::move(partitions),
        {},
        {},
        nullptr,
        {},
        sampleRate);
  };
  VELOX_ASSERT_USER_THROW(make(nullptr, {}), "Missing Paimon table row type");
  VELOX_ASSERT_USER_THROW(
      make(rowType(), {7, 8}),
      "Paimon field IDs must be aligned to table columns");
  VELOX_ASSERT_USER_THROW(
      make(rowType(), {7, -1, 20}), "Paimon field ID must be nonnegative");
  VELOX_ASSERT_USER_THROW(
      make(rowType(), {7, 7, 20}), "Duplicate Paimon field ID");
  VELOX_ASSERT_USER_THROW(
      make(rowType(), {7, 8, 20}, {"missing"}),
      "Unknown Paimon partition column 'missing'");
  VELOX_ASSERT_USER_THROW(
      make(rowType(), {7, 8, 20}, {"p", "p"}),
      "Duplicate Paimon partition column 'p'");
  VELOX_ASSERT_USER_THROW(
      make(rowType(), {7, 8, 20}, {}, -1),
      "Paimon schema ID must be nonnegative");
  for (double rate :
       {0.0,
        -1.0,
        1.1,
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()}) {
    VELOX_ASSERT_USER_THROW(
        make(rowType(), {7, 8, 20}, {}, 0, rate),
        "Paimon sample rate must be finite and in (0, 1]");
  }
}

TEST_F(PaimonTableHandleTest, primaryKeys) {
  const auto make = [](PaimonTableType type,
                       std::vector<std::string> primaryKeys) {
    return PaimonTableHandle(
        "test-paimon",
        "orders",
        0,
        rowType(),
        {7, 8, 20},
        type,
        {"p"},
        /*options=*/{},
        /*subfieldFilters=*/{},
        /*remainingFilter=*/nullptr,
        /*filterColumnHandles=*/{},
        /*sampleRate=*/1.0,
        /*dbName=*/"",
        std::move(primaryKeys));
  };
  const auto handle = make(PaimonTableType::kPrimaryKey, {"p", "id"});
  EXPECT_EQ(handle.primaryKeys(), (std::vector<std::string>{"p", "id"}));
  EXPECT_EQ(handle.nonPartitionPrimaryKeys(), (std::vector<std::string>{"id"}));
  const auto obj = handle.serialize();
  EXPECT_EQ(obj.at("primaryKeys"), folly::dynamic::array("p", "id"));
  const auto copy = ISerializable::deserialize<PaimonTableHandle>(obj);
  EXPECT_EQ(copy->primaryKeys(), handle.primaryKeys());
  EXPECT_EQ(copy->nonPartitionPrimaryKeys(), handle.nonPartitionPrimaryKeys());
  EXPECT_EQ(copy->serialize(), obj);

  // A table without primary keys leaves them off the wire.
  const auto noKeys = table(PaimonTableType::kPrimaryKey);
  EXPECT_TRUE(noKeys->nonPartitionPrimaryKeys().empty());
  EXPECT_FALSE(noKeys->serialize().count("primaryKeys"));

  VELOX_ASSERT_USER_THROW(
      make(PaimonTableType::kAppendOnly, {"id"}),
      "Paimon append-only table cannot have primary keys");
  VELOX_ASSERT_USER_THROW(
      make(PaimonTableType::kPrimaryKey, {"missing"}),
      "Unknown Paimon primary key: missing");
  VELOX_ASSERT_USER_THROW(
      make(PaimonTableType::kPrimaryKey, {"id", "id"}),
      "Duplicate Paimon primary key: id");
  VELOX_ASSERT_USER_THROW(
      make(PaimonTableType::kPrimaryKey, {"p"}),
      "Paimon primary keys must not all be partition columns: [p]");
}

TEST_F(PaimonTableHandleTest, mergeOptions) {
  const auto make = [](std::unordered_map<std::string, std::string> options,
                       PaimonTableType type = PaimonTableType::kPrimaryKey) {
    return PaimonTableHandle(
        "test-paimon",
        "orders",
        0,
        rowType(),
        {7, 8, 20},
        type,
        {"p"},
        std::move(options));
  };
  {
    const auto options = make({}).mergeOptions();
    EXPECT_EQ(options.mergeEngine, PaimonMergeEngine::kDeduplicate);
    EXPECT_FALSE(options.ignoreDelete);
    EXPECT_TRUE(options.sequenceFields.empty());
    EXPECT_TRUE(options.sequenceFieldsAscending);
    EXPECT_FALSE(options.sequenceSnapshotOrdering);
  }
  EXPECT_TRUE(make({{"sequence.snapshot-ordering", "TRUE"}})
                  .mergeOptions()
                  .sequenceSnapshotOrdering);
  VELOX_ASSERT_USER_THROW(
      make({{"sequence.snapshot-ordering", "1"}}),
      "Paimon table option must be true or false: sequence.snapshot-ordering");
  // Append-only tables do not merge, so they ignore merge options.
  EXPECT_EQ(
      make({{"merge-engine", "unknown"}}, PaimonTableType::kAppendOnly)
          .mergeOptions()
          .mergeEngine,
      PaimonMergeEngine::kDeduplicate);
  EXPECT_EQ(
      make({{"merge-engine", "First-Row"}}).mergeOptions().mergeEngine,
      PaimonMergeEngine::kFirstRow);
  VELOX_ASSERT_USER_THROW(
      make({{"merge-engine", "first_row"}}),
      "Unknown Paimon merge engine: first_row");

  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    bool ignoreDelete;

    std::string debugString() const {
      std::vector<std::string> entries;
      entries.reserve(options.size());
      for (const auto& [key, value] : options) {
        entries.push_back(fmt::format("{}={}", key, value));
      }
      std::sort(entries.begin(), entries.end());
      return fmt::format(
          "options [{}], ignoreDelete {}",
          fmt::join(entries, ", "),
          ignoreDelete);
    }
  };
  // 'ignore-delete' wins over its fallbacks, which apply in this order.
  const std::vector<TestParam> testSettings{
      {{{"ignore-delete", "TRUE"}}, true},
      {{{"first-row.ignore-delete", "true"}}, true},
      {{{"deduplicate.ignore-delete", "true"}}, true},
      {{{"partial-update.ignore-delete", "true"}}, true},
      {{{"ignore-delete", "false"}, {"deduplicate.ignore-delete", "true"}},
       false},
      {{{"first-row.ignore-delete", "false"},
        {"deduplicate.ignore-delete", "true"}},
       false},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    EXPECT_EQ(
        make(testData.options).mergeOptions().ignoreDelete,
        testData.ignoreDelete);
  }
  VELOX_ASSERT_USER_THROW(
      make({{"ignore-delete", "yes"}}),
      "Paimon table option must be true or false: ignore-delete");

  // Like Paimon Java, drops trailing empty fields before trimming fields.
  const auto options = make({{"sequence.field", " value , id,,"},
                             {"sequence.field.sort-order", "DESCENDING"}})
                           .mergeOptions();
  EXPECT_EQ(options.sequenceFields, (std::vector<std::string>{"value", "id"}));
  EXPECT_FALSE(options.sequenceFieldsAscending);
  VELOX_ASSERT_USER_THROW(
      make({{"sequence.field", "missing"}}),
      "Unknown Paimon sequence field: missing");
  VELOX_ASSERT_USER_THROW(
      make({{"sequence.field", "value,,id"}}),
      "Unknown Paimon sequence field: ");
  VELOX_ASSERT_USER_THROW(
      make({{"sequence.field", "value,value"}}),
      "Duplicate Paimon sequence field: value");
  VELOX_ASSERT_USER_THROW(
      make({{"sequence.field.sort-order", "desc"}}),
      "Unknown Paimon sequence.field.sort-order: desc");
  VELOX_ASSERT_USER_THROW(
      make({{"merge-engine", "first-row"}, {"sequence.field", "value"}}),
      "Paimon first-row merge engine does not support sequence.field");

  // Merge options derive from the table options, so they survive a round
  // trip.
  const auto handle = make(
      {{"merge-engine", "Deduplicate"},
       {"deduplicate.ignore-delete", "true"},
       {"sequence.field", "value"},
       {"sequence.field.sort-order", "descending"},
       {"sequence.snapshot-ordering", "true"}});
  const auto copy =
      ISerializable::deserialize<PaimonTableHandle>(handle.serialize());
  const auto& copyOptions = copy->mergeOptions();
  EXPECT_EQ(copyOptions.mergeEngine, PaimonMergeEngine::kDeduplicate);
  EXPECT_TRUE(copyOptions.ignoreDelete);
  EXPECT_EQ(copyOptions.sequenceFields, std::vector<std::string>{"value"});
  EXPECT_FALSE(copyOptions.sequenceFieldsAscending);
  EXPECT_TRUE(copyOptions.sequenceSnapshotOrdering);
}

TEST_F(PaimonTableHandleTest, needLookup) {
  const auto make = [](std::unordered_map<std::string, std::string> options) {
    return PaimonTableHandle(
        "test-paimon",
        "orders",
        0,
        rowType(),
        {7, 8, 20},
        PaimonTableType::kPrimaryKey,
        {"p"},
        std::move(options));
  };
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    bool needLookup;

    std::string debugString() const {
      std::vector<std::string> entries;
      entries.reserve(options.size());
      for (const auto& [key, value] : options) {
        entries.push_back(fmt::format("{}={}", key, value));
      }
      std::sort(entries.begin(), entries.end());
      return fmt::format(
          "options [{}], needLookup {}", fmt::join(entries, ", "), needLookup);
    }
  };
  const std::vector<TestParam> testSettings{
      {{}, false},
      {{{"changelog-producer", "lookup"}}, true},
      {{{"changelog-producer", "LOOKUP"}}, true},
      {{{"changelog-producer", "none"}}, false},
      {{{"changelog-producer", "input"}}, false},
      {{{"changelog-producer", "full-compaction"}}, false},
      {{{"deletion-vectors.enabled", "true"}}, true},
      {{{"deletion-vectors.enabled", "false"}}, false},
      {{{"force-lookup", "True"}}, true},
      {{{"merge-engine", "first-row"}}, true},
      {{{"merge-engine", "partial-update"}}, false},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    EXPECT_EQ(
        make(testData.options).mergeOptions().needLookup, testData.needLookup);
  }
  VELOX_ASSERT_USER_THROW(
      make({{"changelog-producer", "full_compaction"}}),
      "Unknown Paimon changelog-producer: full_compaction");
  VELOX_ASSERT_USER_THROW(
      make({{"force-lookup", "1"}}),
      "Paimon table option must be true or false: force-lookup");
  VELOX_ASSERT_USER_THROW(
      make({{"deletion-vectors.enabled", "yes"}}),
      "Paimon table option must be true or false: deletion-vectors.enabled");
}

TEST_F(PaimonTableHandleTest, fieldAggregations) {
  const auto make = [](std::unordered_map<std::string, std::string> options) {
    return PaimonTableHandle(
        "test-paimon",
        "orders",
        0,
        rowType(),
        {7, 8, 20},
        PaimonTableType::kPrimaryKey,
        {"p"},
        std::move(options),
        /*subfieldFilters=*/{},
        /*remainingFilter=*/nullptr,
        /*filterColumnHandles=*/{},
        /*sampleRate=*/1.0,
        /*dbName=*/"",
        /*primaryKeys=*/{"id", "p"});
  };
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    std::string valueFunction;
    bool valueIgnoreRetract;
    bool removeRecordOnDelete;

    std::string debugString() const {
      std::vector<std::string> entries;
      entries.reserve(options.size());
      for (const auto& [key, value] : options) {
        entries.push_back(fmt::format("{}={}", key, value));
      }
      std::sort(entries.begin(), entries.end());
      return fmt::format(
          "options [{}], valueFunction {}, valueIgnoreRetract {}, "
          "removeRecordOnDelete {}",
          fmt::join(entries, ", "),
          valueFunction,
          valueIgnoreRetract,
          removeRecordOnDelete);
    }
  };
  // Primary keys always take 'primary-key', and sequence fields 'last_value'.
  const std::vector<TestParam> testSettings{
      {{}, "last_non_null_value", false, false},
      {{{"fields.default-aggregate-function", "sum"}}, "sum", false, false},
      {{{"fields.default-aggregate-function", "sum"},
        {"fields.value.aggregate-function", "max"}},
       "max",
       false,
       false},
      {{{"fields.value.aggregate-function", "sum"},
        {"sequence.field", "value"}},
       "last_value",
       false,
       false},
      {{{"fields.id.aggregate-function", "sum"},
        {"fields.p.aggregate-function", "sum"}},
       "last_non_null_value",
       false,
       false},
      {{{"fields.value.aggregate-function", "sum"},
        {"fields.value.ignore-retract", "TRUE"}},
       "sum",
       true,
       false},
      {{{"aggregation.remove-record-on-delete", "true"}},
       "last_non_null_value",
       false,
       true},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto options = testData.options;
    options.emplace("merge-engine", "aggregation");
    const auto handle = make(std::move(options));
    const auto& mergeOptions = handle.mergeOptions();
    const auto& aggregations = mergeOptions.fieldAggregations;
    ASSERT_EQ(aggregations.size(), 3);
    EXPECT_EQ(aggregations.at("id").function, "primary-key");
    EXPECT_FALSE(aggregations.at("id").ignoreRetract);
    EXPECT_EQ(aggregations.at("p").function, "primary-key");
    EXPECT_EQ(aggregations.at("value").function, testData.valueFunction);
    EXPECT_EQ(
        aggregations.at("value").ignoreRetract, testData.valueIgnoreRetract);
    EXPECT_EQ(
        mergeOptions.aggregationRemoveRecordOnDelete,
        testData.removeRecordOnDelete);
  }

  // Other merge engines aggregate no column.
  EXPECT_TRUE(make({{"fields.value.aggregate-function", "sum"}})
                  .mergeOptions()
                  .fieldAggregations.empty());
  VELOX_ASSERT_USER_THROW(
      make(
          {{"merge-engine", "aggregation"},
           {"fields.value.ignore-retract", "yes"}}),
      "Paimon table option must be true or false: fields.value.ignore-retract");
  VELOX_ASSERT_USER_THROW(
      make(
          {{"merge-engine", "aggregation"},
           {"aggregation.remove-record-on-delete", "1"}}),
      "Paimon table option must be true or false: "
      "aggregation.remove-record-on-delete");
}

// The 'fields.<column>.*' options of aggregate functions, which Paimon Java's
// CoreOptions reads only for the functions that take them.
TEST_F(PaimonTableHandleTest, fieldAggregationOptions) {
  const auto make = [](std::unordered_map<std::string, std::string> options) {
    options.emplace("merge-engine", "aggregation");
    return PaimonTableHandle(
        "test-paimon",
        "orders",
        0,
        ROW({{"id", BIGINT()}, {"a", VARCHAR()}, {"b", VARCHAR()}}),
        {1, 2, 3},
        PaimonTableType::kPrimaryKey,
        /*partitionKeys=*/{},
        std::move(options),
        /*subfieldFilters=*/{},
        /*remainingFilter=*/nullptr,
        /*filterColumnHandles=*/{},
        /*sampleRate=*/1.0,
        /*dbName=*/"",
        /*primaryKeys=*/{"id"});
  };
  {
    const auto handle = make({
        {"fields.a.aggregate-function", "listagg"},
        {"fields.a.distinct", "TRUE"},
        {"fields.a.list-agg-delimiter", ";"},
        {"fields.b.aggregate-function", "collect"},
        {"fields.b.distinct", "true"},
        {"fields.b.list-agg-delimiter", ";"},
    });
    const auto& aggregations = handle.mergeOptions().fieldAggregations;
    EXPECT_TRUE(aggregations.at("a").distinct);
    EXPECT_EQ(aggregations.at("a").listAggDelimiter, ";");
    EXPECT_TRUE(aggregations.at("b").distinct);
    EXPECT_EQ(aggregations.at("b").listAggDelimiter, ",");
    EXPECT_FALSE(aggregations.at("id").distinct);
  }
  {
    // An empty delimiter stays empty.
    const auto handle = make({
        {"fields.a.aggregate-function", "listagg"},
        {"fields.a.list-agg-delimiter", ""},
    });
    EXPECT_EQ(
        handle.mergeOptions().fieldAggregations.at("a").listAggDelimiter, "");
  }
  {
    // Like Java's String.split, the nested key drops trailing empty fields,
    // and Java trims the field names.
    const auto handle = make({
        {"fields.a.aggregate-function", "nested_update"},
        {"fields.a.nested-key", " k1 , k2,,"},
        {"fields.a.count-limit", "+10"},
        {"fields.a.distinct", "yes"},
        {"fields.b.aggregate-function", "merge_map_with_keytime"},
        {"fields.b.ts-field", "updated"},
        {"fields.b.nested-key", "k"},
        {"fields.b.count-limit", "x"},
    });
    const auto& aggregations = handle.mergeOptions().fieldAggregations;
    EXPECT_EQ(
        aggregations.at("a").nestedKey, (std::vector<std::string>{"k1", "k2"}));
    EXPECT_EQ(aggregations.at("a").countLimit, 10);
    EXPECT_FALSE(aggregations.at("a").distinct);
    EXPECT_FALSE(aggregations.at("a").tsField.has_value());
    EXPECT_EQ(aggregations.at("b").tsField, "updated");
    EXPECT_TRUE(aggregations.at("b").nestedKey.empty());
    EXPECT_EQ(
        aggregations.at("b").countLimit, std::numeric_limits<int32_t>::max());
  }
  {
    // Only nested_update takes a count limit, which is the largest int by
    // default.
    const auto handle = make({
        {"fields.a.aggregate-function", "nested_partial_update"},
        {"fields.a.nested-key", "k"},
        {"fields.a.count-limit", "x"},
        {"fields.b.aggregate-function", "nested_update"},
    });
    const auto& aggregations = handle.mergeOptions().fieldAggregations;
    EXPECT_EQ(aggregations.at("a").nestedKey, (std::vector<std::string>{"k"}));
    EXPECT_EQ(
        aggregations.at("a").countLimit, std::numeric_limits<int32_t>::max());
    EXPECT_EQ(
        aggregations.at("b").countLimit, std::numeric_limits<int32_t>::max());
  }
  VELOX_ASSERT_USER_THROW(
      make(
          {{"fields.a.aggregate-function", "collect"},
           {"fields.a.distinct", "yes"}}),
      "Paimon table option must be true or false: fields.a.distinct");

  // Java's Integer.parseInt parses the count limit. The magnitude of a number
  // out of range fails once it passes 2^31, the magnitude of the smallest int.
  struct TestParam {
    std::string countLimit;
    std::optional<int32_t> expected;
    // Prefix of the error of a number out of range.
    std::string errorPrefix;

    std::string debugString() const {
      return fmt::format("countLimit '{}'", countLimit);
    }
  };
  const std::vector<TestParam> testSettings{
      {"10", 10, ""},
      {"-1", -1, ""},
      {"007", 7, ""},
      {"2147483647", std::numeric_limits<int32_t>::max(), ""},
      {"-2147483648", std::numeric_limits<int32_t>::min(), ""},
      {"2147483648", std::nullopt, "(2147483648 vs. 2147483647) "},
      {"-2147483649", std::nullopt, "(2147483649 vs. 2147483648) "},
      {"99999999999999999999", std::nullopt, "(9999999999 vs. 2147483648) "},
      {"", std::nullopt, ""},
      {"-", std::nullopt, ""},
      {"1.5", std::nullopt, ""},
      {"1x", std::nullopt, ""},
      {" 1", std::nullopt, ""},
      {"1 ", std::nullopt, ""},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto makeHandle = [&]() {
      return make(
          {{"fields.a.aggregate-function", "nested_update"},
           {"fields.a.count-limit", testData.countLimit}});
    };
    if (!testData.expected.has_value()) {
      VELOX_ASSERT_USER_THROW(
          makeHandle(),
          testData.errorPrefix +
              "Paimon table option must be an integer: fields.a.count-limit");
      continue;
    }
    EXPECT_EQ(
        makeHandle().mergeOptions().fieldAggregations.at("a").countLimit,
        *testData.expected);
  }
}

TEST_F(PaimonTableHandleTest, fieldOptionNames) {
  EXPECT_EQ(
      PaimonTableOptions::fieldAggregateFunction("a"),
      "fields.a.aggregate-function");
  EXPECT_EQ(
      PaimonTableOptions::fieldIgnoreRetract("a"), "fields.a.ignore-retract");
  EXPECT_EQ(PaimonTableOptions::fieldDistinct("a"), "fields.a.distinct");
  EXPECT_EQ(
      PaimonTableOptions::fieldListAggDelimiter("a"),
      "fields.a.list-agg-delimiter");
  EXPECT_EQ(PaimonTableOptions::fieldNestedKey("a"), "fields.a.nested-key");
  EXPECT_EQ(PaimonTableOptions::fieldCountLimit("a"), "fields.a.count-limit");
  EXPECT_EQ(PaimonTableOptions::fieldTsField("a"), "fields.a.ts-field");
  // Java keeps the column name as is, dots included.
  EXPECT_EQ(PaimonTableOptions::fieldDistinct("s.x"), "fields.s.x.distinct");
}

// Partial-update options as Paimon Java's PartialUpdateMergeFunction.Factory
// parses and checks them.
TEST_F(PaimonTableHandleTest, partialUpdateOptions) {
  const auto make = [](std::unordered_map<std::string, std::string> options) {
    options.emplace("merge-engine", "partial-update");
    return PaimonTableHandle(
        "test-paimon",
        "orders",
        0,
        ROW(
            {{"id", BIGINT()},
             {"a", BIGINT()},
             {"b", BIGINT()},
             {"c", BIGINT()},
             {"s", BIGINT()},
             {"t", BIGINT()}}),
        {1, 2, 3, 4, 5, 6},
        PaimonTableType::kPrimaryKey,
        /*partitionKeys=*/{},
        std::move(options),
        /*subfieldFilters=*/{},
        /*remainingFilter=*/nullptr,
        /*filterColumnHandles=*/{},
        /*sampleRate=*/1.0,
        /*dbName=*/"",
        /*primaryKeys=*/{"id"});
  };
  {
    // Groups follow their option keys, and like Java's String.split, list
    // options drop trailing empty fields. Primary keys take 'primary-key', and
    // other columns only the functions they name.
    const auto handle = make({
        {"fields.t.sequence-group", "c"},
        {"fields.s.sequence-group", "a,b,,"},
        {"fields.a.aggregate-function", "sum"},
        {"fields.a.ignore-retract", "true"},
        {"partial-update.remove-record-on-sequence-group", "t"},
    });
    const auto& options = handle.mergeOptions();
    ASSERT_EQ(options.sequenceGroups.size(), 2);
    EXPECT_EQ(
        options.sequenceGroups[0].sequenceFields,
        (std::vector<std::string>{"s"}));
    EXPECT_EQ(
        options.sequenceGroups[0].fields, (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(
        options.sequenceGroups[1].sequenceFields,
        (std::vector<std::string>{"t"}));
    EXPECT_EQ(
        options.sequenceGroups[1].fields, (std::vector<std::string>{"c"}));
    ASSERT_EQ(options.fieldAggregations.size(), 2);
    EXPECT_EQ(options.fieldAggregations.at("id").function, "primary-key");
    EXPECT_EQ(options.fieldAggregations.at("a").function, "sum");
    EXPECT_TRUE(options.fieldAggregations.at("a").ignoreRetract);
    EXPECT_FALSE(options.partialUpdateRemoveRecordOnDelete);
    EXPECT_EQ(
        options.partialUpdateRemoveRecordOnSequenceGroup,
        (std::vector<std::string>{"t"}));
  }
  {
    // The default function applies to the columns of groups. A group with
    // several sequence fields lists them in order.
    const auto handle = make({
        {"fields.t,s.sequence-group", "a,b,c"},
        {"fields.default-aggregate-function", "max"},
        {"fields.c.aggregate-function", "last_value"},
    });
    const auto& options = handle.mergeOptions();
    ASSERT_EQ(options.sequenceGroups.size(), 1);
    EXPECT_EQ(
        options.sequenceGroups[0].sequenceFields,
        (std::vector<std::string>{"t", "s"}));
    ASSERT_EQ(options.fieldAggregations.size(), 4);
    EXPECT_EQ(options.fieldAggregations.at("a").function, "max");
    EXPECT_EQ(options.fieldAggregations.at("b").function, "max");
    EXPECT_EQ(options.fieldAggregations.at("c").function, "last_value");
  }
  {
    // As in Java, a group that lists its own sequence field keeps it a
    // sequence field, and a list of only commas has no columns.
    const auto handle = make({
        {"fields.s.sequence-group", "s,a"},
        {"fields.t.sequence-group", ","},
    });
    const auto& options = handle.mergeOptions();
    ASSERT_EQ(options.sequenceGroups.size(), 2);
    EXPECT_EQ(
        options.sequenceGroups[0].sequenceFields,
        (std::vector<std::string>{"s"}));
    EXPECT_EQ(
        options.sequenceGroups[0].fields, (std::vector<std::string>{"a"}));
    EXPECT_EQ(
        options.sequenceGroups[1].sequenceFields,
        (std::vector<std::string>{"t"}));
    EXPECT_TRUE(options.sequenceGroups[1].fields.empty());
  }
  {
    // Columns outside of groups take only 'last_non_null_value'.
    const auto handle = make({
        {"fields.c.aggregate-function", "last_non_null_value"},
        {"partial-update.remove-record-on-delete", "true"},
    });
    const auto& options = handle.mergeOptions();
    EXPECT_TRUE(options.sequenceGroups.empty());
    EXPECT_EQ(
        options.fieldAggregations.at("c").function, "last_non_null_value");
    EXPECT_TRUE(options.partialUpdateRemoveRecordOnDelete);
  }
  // Aggregate functions of partial-update tables check this option too.
  EXPECT_TRUE(make({{"aggregation.remove-record-on-delete", "true"}})
                  .mergeOptions()
                  .aggregationRemoveRecordOnDelete);
  // Other merge engines have no sequence group.
  EXPECT_TRUE(PaimonTableHandle(
                  "test-paimon",
                  "orders",
                  0,
                  rowType(),
                  {7, 8, 20},
                  PaimonTableType::kPrimaryKey,
                  {"p"},
                  {{"fields.id.sequence-group", "value"}})
                  .mergeOptions()
                  .sequenceGroups.empty());

  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    std::string error;

    std::string debugString() const {
      std::vector<std::string> entries;
      entries.reserve(options.size());
      for (const auto& [key, value] : options) {
        entries.push_back(fmt::format("{}={}", key, value));
      }
      std::sort(entries.begin(), entries.end());
      return fmt::format("options [{}]", fmt::join(entries, ", "));
    }
  };
  const std::vector<TestParam> testSettings{
      {{{"fields.s.sequence-group", "a,x"}},
       "Unknown Paimon sequence group column: x"},
      {{{"fields.x.sequence-group", "a"}},
       "Unknown Paimon sequence group column: x"},
      {{{"fields.s.sequence-group", "a, b"}},
       "Unknown Paimon sequence group column:  b"},
      {{{"fields.,.sequence-group", "a"}},
       "Paimon sequence group must have a sequence field: "
       "fields.,.sequence-group"},
      {{{"fields.s.sequence-group", "a,a"}},
       "Paimon sequence groups define a column more than once: a"},
      {{{"fields.s.sequence-group", "a"}, {"fields.t.sequence-group", "a"}},
       "Paimon sequence groups define a column more than once: a"},
      {{{"fields.s.sequence-group", "a"}, {"fields.a.sequence-group", "b"}},
       "Paimon sequence groups define a column more than once: a"},
      {{{"fields.s,t.sequence-group", "a"}, {"fields.t.sequence-group", "b"}},
       "Paimon sequence groups define a column more than once: t"},
      {{{"fields.b.aggregate-function", "sum"}},
       "Paimon partial-update column takes an aggregate function outside of "
       "a sequence group: b"},
      {{{"fields.s.sequence-group", "a,b"},
        {"fields.default-aggregate-function", "sum"}},
       "Paimon partial-update column takes an aggregate function outside of "
       "a sequence group: c"},
      {{{"partial-update.remove-record-on-delete", "true"},
        {"ignore-delete", "true"}},
       "Paimon table options 'ignore-delete' and "
       "'partial-update.remove-record-on-delete' cannot both be true"},
      {{{"fields.s.sequence-group", "a"},
        {"partial-update.remove-record-on-sequence-group", "s"},
        {"partial-update.ignore-delete", "true"}},
       "Paimon table option 'partial-update.remove-record-on-sequence-group' "
       "cannot be set when 'ignore-delete' is true"},
      {{{"fields.s.sequence-group", "a"},
        {"partial-update.remove-record-on-delete", "true"}},
       "Paimon table option 'partial-update.remove-record-on-delete' cannot "
       "be true for a table with sequence groups"},
      {{{"fields.s.sequence-group", "a"},
        {"partial-update.remove-record-on-sequence-group", "s,a"}},
       "Paimon table option 'partial-update.remove-record-on-sequence-group' "
       "names a column that is not a sequence field: a"},
      {{{"partial-update.remove-record-on-delete", "yes"}},
       "Paimon table option must be true or false: "
       "partial-update.remove-record-on-delete"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    VELOX_ASSERT_USER_THROW(make(testData.options), testData.error);
  }
}

TEST_F(PaimonTableHandleTest, malformedWire) {
  const auto good = table()->serialize();
  auto obj = good;
  obj["version"] = 2;
  VELOX_ASSERT_USER_THROW(
      PaimonTableHandle::create(obj, nullptr),
      "Unsupported Paimon table handle wire version");
  obj = good;
  obj["fieldIds"][0] = int64_t{1} << 40;
  EXPECT_THROW(PaimonTableHandle::create(obj, nullptr), VeloxUserError);
  obj = good;
  obj["fieldIds"][1] = 7;
  VELOX_ASSERT_USER_THROW(
      PaimonTableHandle::create(obj, nullptr), "Duplicate Paimon field ID");
  obj = good;
  obj["rowType"] = nullptr;
  EXPECT_THROW(PaimonTableHandle::create(obj, nullptr), VeloxUserError);

  obj = good;
  obj["remainingFilter"] = rowType()->serialize();
  VELOX_ASSERT_USER_THROW(
      PaimonTableHandle::create(obj, nullptr),
      "Invalid Paimon remaining filter");

  obj = good;
  obj["subfieldFilters"].push_back(
      folly::dynamic::object("subfield", "id")(
          "filter", rowType()->serialize()));
  VELOX_ASSERT_USER_THROW(
      PaimonTableHandle::create(obj, nullptr), "Missing subfield filter");

  obj = good;
  const folly::dynamic entry = folly::dynamic::object("subfield", "id")(
      "filter", common::IsNotNull().serialize());
  obj["subfieldFilters"] = folly::dynamic::array(entry, entry);
  VELOX_ASSERT_USER_THROW(
      PaimonTableHandle::create(obj, nullptr),
      "Duplicate Paimon subfield filter");
}

TEST_F(PaimonTableHandleTest, serializeNullSubfieldFilter) {
  common::SubfieldFilters filters;
  filters.emplace(common::Subfield("r.a"), nullptr);
  const PaimonTableHandle handle(
      "test-paimon",
      "orders",
      0,
      ROW({{"r", ROW({{"a", BIGINT()}})}}),
      {7},
      PaimonTableType::kAppendOnly,
      {},
      {},
      std::move(filters));
  VELOX_ASSERT_USER_THROW(
      handle.serialize(), "Null filter for subfield 'r.a' in table 'orders'");
}

TEST_F(PaimonTableHandleTest, serializeNullFilterColumnHandle) {
  const auto column = std::make_shared<PaimonColumnHandle>(
      "id", 7, connector::FileColumnHandle::ColumnType::kRegular, BIGINT());
  const PaimonTableHandle handle(
      "test-paimon",
      "orders",
      0,
      rowType(),
      {7, 8, 20},
      PaimonTableType::kAppendOnly,
      {"p"},
      {},
      {},
      nullptr,
      {column, nullptr});
  VELOX_ASSERT_USER_THROW(
      handle.serialize(),
      "Null filter column handle at index 1 in table 'orders'");
}

TEST_F(PaimonTableHandleTest, localCallbackIsNotWireState) {
  const auto column = std::make_shared<PaimonColumnHandle>(
      "id",
      7,
      connector::FileColumnHandle::ColumnType::kRegular,
      BIGINT(),
      std::vector<common::Subfield>{},
      std::vector<connector::NamedExtraction>{},
      /*partitionDateValueDaysSinceEpoch=*/false,
      [](VectorPtr&) {});
  const PaimonTableHandle handle(
      "test-paimon",
      "orders",
      0,
      rowType(),
      {7, 8, 20},
      PaimonTableType::kAppendOnly,
      {"p"},
      {},
      {},
      nullptr,
      {column});
  EXPECT_TRUE(handle.filterColumnHandles()[0]->postProcessor());
  VELOX_ASSERT_USER_THROW(
      handle.serialize(), "Paimon column callbacks cannot be serialized");
}

} // namespace
} // namespace facebook::velox::connector::paimon
