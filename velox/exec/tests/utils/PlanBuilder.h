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

#include <velox/core/Expressions.h>
#include <velox/core/ITypedExpr.h>
#include <velox/core/PlanFragment.h>
#include <velox/core/PlanNode.h>
#include "velox/connectors/hive/HiveDataSink.h"
#include "velox/core/FixedPointPlanNodes.h"
#include "velox/parse/ExpressionsParser.h"
#include "velox/parse/IExpr.h"
#include "velox/parse/PlanNodeIdGenerator.h"

namespace facebook::velox::tpch {
enum class Table : uint8_t;
}

namespace facebook::velox::tpcds {
enum class Table : uint8_t;
}

namespace facebook::velox::exec::test {

struct AggregationConfig {
  std::vector<std::string> groupingKeys;
  std::vector<std::string> aggregates;
};

struct PushdownConfig {
  common::SubfieldFilters subfieldFiltersMap;
  std::string remainingFilter;
  // Aggregation pushdown configuration
  std::optional<AggregationConfig> aggregationConfig;
};

/// A builder class with fluent API for building query plans. Plans are built
/// bottom up starting with the source node (table scan or similar). Expressions
/// and orders can be specified using SQL. See filter, project and orderBy
/// methods for details.
///
/// For example, to build a query plan for a leaf fragment of a simple query
///     SELECT a, sum(b) FROM t GROUP BY 1
///
///     auto plan = PlanBuilder()
///         .tableScan(ROW({"a", "b"}, {INTEGER(), DOUBLE()}))
///         .partialAggregation({"a"}, {"sum(b)"})
///         .planNode();
///
/// Here, we use default PlanNodeIdGenerator that starts from zero, hence, table
/// scan node ID will be "0". You'll need to use this ID when adding splits.
///
/// A join query plan would be a bit more complex:
///     SELECT t.a, u.b FROM t, u WHERE t.key = u.key
///
///     auto planNodeIdGenerator = std::make_shared<PlanNodeIdGenerator>();
///     core::PlanNodeId tScanId; // ID of the table scan node for 't'.
///     core::PlanNodeId uScanId; // ID of the table scan node for 'u'.
///     auto plan = PlanBuilder(planNodeIdGenerator)
///         .tableScan(ROW({"key", "a"}, {INTEGER(), BIGINT()}))
///         .capturePlanNodeId(tScanId)
///         .hashJoin(
///             {"key"},
///             {"key"},
///             PlanBuilder(planNodeIdGenerator)
///                 .tableScan(ROW({"key", "b"}, {INTEGER(), DOUBLE()})))
///                 .capturePlanNodeId(uScanId)
///                 .planNode(),
///             "", // no extra join filter
///             {"a", "b"})
///         .planNode();
///
/// We use two builders, one for the right-side and another for the left-side
/// of the join. To ensure plan node IDs are unique in the final plan, we use
/// the same instance of PlanNodeIdGenerator with both builders. We also use
/// capturePlanNodeId method to capture the IDs of the table scan nodes for
/// 't' and 'u'. We need these to add splits.
class PlanBuilder {
 public:
  /// Constructor taking an instance of PlanNodeIdGenerator and a memory pool.
  ///
  /// The memory pool is used when parsing expressions containing complex-type
  /// literals, e.g. arrays, maps or structs. The memory pool can be empty if
  /// such expressions are not used in the plan.
  ///
  /// When creating tree-shaped plans, e.g. join queries, use the same instance
  /// of PlanNodeIdGenerator for all builders to ensure unique plan node IDs
  /// across the plan.
  explicit PlanBuilder(
      std::shared_ptr<core::PlanNodeIdGenerator> planNodeIdGenerator,
      memory::MemoryPool* pool = nullptr)
      : planNodeIdGenerator_{std::move(planNodeIdGenerator)}, pool_{pool} {}

  /// Constructor with no required parameters suitable for creating
  /// straight-line (e.g. no joins) query plans.
  explicit PlanBuilder(memory::MemoryPool* pool = nullptr)
      : PlanBuilder(std::make_shared<core::PlanNodeIdGenerator>(), pool) {}

  /// Constructor that allows an initial plane node to be specified for testing
  /// this is useful when testing additional connectors that do not rely on the
  /// table scan node supported below.
  PlanBuilder(
      core::PlanNodePtr initialPlanNode,
      std::shared_ptr<core::PlanNodeIdGenerator> planNodeIdGenerator,
      memory::MemoryPool* pool = nullptr)
      : planNode_(std::move(initialPlanNode)),
        planNodeIdGenerator_{std::move(planNodeIdGenerator)},
        pool_{pool} {}

  virtual ~PlanBuilder() = default;

  /// Returns an empty PlanBuilder that shares this builder's
  /// PlanNodeIdGenerator, memory pool, constant bindings and parse options, to
  /// build another input of the same plan, e.g. a join's build side.
  PlanBuilder newPlan() const;

  static constexpr const std::string_view kHiveDefaultConnectorId{"test-hive"};
  static constexpr const std::string_view kTpchDefaultConnectorId{"test-tpch"};
  static constexpr const std::string_view kTpcdsDefaultConnectorId{
      "test-tpcds"};
  static constexpr const std::string_view kIcebergDefaultConnectorId{
      "test-iceberg"};

  ///
  /// TableScan
  ///

  /// Add a TableScanNode to scan a Hive table.
  ///
  /// @param outputType List of column names and types to read from the table.
  /// @param subfieldFilters A list of SQL expressions for the range filters to
  /// apply to individual columns. Supported filters are: column <= value,
  /// column < value, column >= value, column > value, column = value, column IN
  /// (v1, v2,.. vN), column < v1 OR column >= v2.
  /// @param remainingFilter SQL expression for the additional conjunct. May
  /// include multiple columns and SQL functions. The remainingFilter is AND'ed
  /// with all the subfieldFilters.
  /// @param dataColumns can be different from 'outputType' for the purposes
  /// of testing queries using missing columns. It is used, if specified, for
  /// parseExpr call and as 'dataColumns' for the TableHandle. You supply more
  /// types (for all columns) in this argument as opposed to 'outputType', where
  /// you define the output types only. See 'missingColumns' test in
  /// 'TableScanTest'.
  /// @param assignments Optional ColumnHandles.
  PlanBuilder& tableScan(
      const RowTypePtr& outputType,
      const std::vector<std::string>& subfieldFilters = {},
      const std::string& remainingFilter = "",
      const RowTypePtr& dataColumns = nullptr,
      const connector::ColumnHandleMap& assignments = {});

  /// Add a TableScanNode to scan a Hive table.
  ///
  /// @param tableName The name of the table to scan.
  /// @param outputType List of column names and types to read from the table.
  /// @param columnAliases Optional aliases for the column names. The key is the
  /// alias (name in 'outputType'), value is the name in the files.
  /// @param subfieldFilters A list of SQL expressions for the range filters to
  /// apply to individual columns. Should use column name aliases, not column
  /// names in the files. Supported filters are: column <= value, column <
  /// value, column >= value, column > value, column = value, column IN (v1,
  /// v2,.. vN), column < v1 OR column >= v2.
  /// @param remainingFilter SQL expression for the additional conjunct. May
  /// include multiple columns and SQL functions. Should use column name
  /// aliases, not column names in the files. The remainingFilter is AND'ed
  /// with all the subfieldFilters.
  /// @param dataColumns can be different from 'outputType' for the purposes
  /// of testing queries using missing columns. It is used, if specified, for
  /// parseExpr call and as 'dataColumns' for the TableHandle. You supply more
  /// types (for all columns) in this argument as opposed to 'outputType', where
  /// you define the output types only. See 'missingColumns' test in
  /// 'TableScanTest'.
  PlanBuilder& tableScan(
      const std::string& tableName,
      const RowTypePtr& outputType,
      const std::unordered_map<std::string, std::string>& columnAliases = {},
      const std::vector<std::string>& subfieldFilters = {},
      const std::string& remainingFilter = "",
      const RowTypePtr& dataColumns = nullptr,
      const connector::ColumnHandleMap& assignments = {});

  /// Add a TableScanNode to scan a Hive table with direct SubfieldFilters.
  ///
  /// @param outputType List of column names and types to read from the table.
  /// @param PushdownConfig Contains pushdown configs for the table scan.
  /// @param dataColumns Optional data columns that may differ from outputType.
  /// @param assignments Optional ColumnHandles.

  PlanBuilder& tableScanWithPushDown(
      const RowTypePtr& outputType,
      const PushdownConfig& pushdownConfig,
      const RowTypePtr& dataColumns = nullptr,
      const connector::ColumnHandleMap& assignments = {});

  /// Add a TableScanNode to scan a TPC-H table.
  ///
  /// @param tpchTableHandle The handle that specifies the target TPC-H table
  /// and scale factor.
  /// @param columnNames The columns to be returned from that table.
  /// @param scaleFactor The TPC-H scale factor.
  /// @param connectorId The TPC-H connector id.
  /// @param filter Optional SQL expression to filter the data at the connector
  /// level.
  PlanBuilder& tpchTableScan(
      tpch::Table table,
      std::vector<std::string> columnNames,
      double scaleFactor = 1,
      std::string_view connectorId = kTpchDefaultConnectorId,
      const std::string& filter = "");

  /// Add a TableScanNode to scan a TPC-DS table.
  ///
  /// @param tpcdsTableHandle The handle that specifies the target TPC-DS table
  /// and scale factor.
  /// @param columnNames The columns to be returned from that table.
  /// @param scaleFactor The TPC-DS scale factor.
  /// @param connectorId The TPC-DS connector id.
  PlanBuilder& tpcdsTableScan(
      tpcds::Table table,
      std::vector<std::string> columnNames,
      double scaleFactor = 0.01,
      std::string_view connectorId = kTpcdsDefaultConnectorId);

  /// Helper class to build a custom TableScanNode.
  /// Uses a planBuilder instance to get the next plan id, memory pool, and
  /// parse options.
  ///
  /// Uses the hive connector by default. Specify outputType, tableHandle, and
  /// assignments for other connectors. If these three are specified, all other
  /// builder arguments will be ignored.
  ///
  /// To produce scan nodes backed by a different connector, subclass
  /// TableScanBuilder and override the two factory methods:
  ///   - buildConnectorColumnHandle() — returns the ColumnHandle for each
  ///   output
  ///     column when no explicit assignments are provided.
  ///   - buildConnectorTableHandle() — returns the ConnectorTableHandle after
  ///     all filter parsing and alias resolution has been performed by build().
  /// All shared logic in build() (filter parsing, alias resolution,
  /// filtersAsNode handling) is inherited without duplication.
  class TableScanBuilder {
   public:
    TableScanBuilder(PlanBuilder& builder) : planBuilder_(builder) {}

    virtual ~TableScanBuilder() = default;

    /// @param tableName The name of the table to scan.
    TableScanBuilder& tableName(std::string tableName) {
      tableName_ = std::move(tableName);
      return *this;
    }

    /// if 'idGenerator' is non-nullptr, produces filters that would be pushed
    /// down into the scan as a separate FilterNode instead. 'idGenerator'
    /// produces the id for the filterNode.
    TableScanBuilder& filtersAsNode(
        std::shared_ptr<core::PlanNodeIdGenerator> idGenerator) {
      filtersAsNode_ = idGenerator != nullptr;
      planNodeIdGenerator_ = idGenerator;
      return *this;
    }

    /// @param connectorId The id of the connector to scan.
    TableScanBuilder& connectorId(std::string connectorId) {
      connectorId_ = std::move(connectorId);
      return *this;
    }

    /// @param outputType List of column names and types to read from the table.
    /// This property is required.
    TableScanBuilder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    /// @param subfieldFilters A list of SQL expressions to apply to individual
    /// columns. These are range filters that can be efficiently applied as data
    /// is read/decoded. Supported filters are:
    ///
    /// >  column <= value
    /// >  column < value
    /// >  column >= value
    /// >  column > value
    /// >  column = value
    /// >  column IN (v1, v2,.. vN)
    /// >  column < v1
    /// >  column >= v2
    TableScanBuilder& subfieldFilters(std::vector<std::string> subfieldFilters);

    // @param subfieldFiltersMap A map of Subfield to Filters.
    TableScanBuilder& subfieldFiltersMap(
        const common::SubfieldFilters& filtersMap);

    /// @param subfieldFilter A single SQL expression to be applied to an
    /// individual column.
    TableScanBuilder& subfieldFilter(std::string subfieldFilter) {
      return subfieldFilters({std::move(subfieldFilter)});
    }

    /// @param remainingFilter SQL expression for the additional conjunct. May
    /// include multiple columns and SQL functions. The remainingFilter is
    /// AND'ed with all the subfieldFilters.
    TableScanBuilder& remainingFilter(std::string remainingFilter);

    TableScanBuilder& sampleRate(double sampleRate);

    /// @param dataColumns can be different from 'outputType' for the purposes
    /// of testing queries using missing columns. It is used, if specified, for
    /// parseExpr call and as 'dataColumns' for the TableHandle. You supply more
    /// types (for all columns) in this argument as opposed to 'outputType',
    /// where you define the output types only. See 'missingColumns' test in
    /// 'TableScanTest'.
    TableScanBuilder& dataColumns(RowTypePtr dataColumns) {
      dataColumns_ = std::move(dataColumns);
      return *this;
    }

    /// @param columnAliases Optional aliases for the column names. The key is
    /// the alias (name in 'outputType'), value is the name in the files.
    TableScanBuilder& columnAliases(
        std::unordered_map<std::string, std::string> columnAliases) {
      columnAliases_ = std::move(columnAliases);
      return *this;
    }

    /// @param tableHandle Optional tableHandle. Other builder arguments such as
    /// the `subfieldFilters` and `remainingFilter` will be ignored.
    TableScanBuilder& tableHandle(
        connector::ConnectorTableHandlePtr tableHandle) {
      tableHandle_ = std::move(tableHandle);
      return *this;
    }

    TableScanBuilder& filterColumnHandles(
        std::vector<connector::hive::HiveColumnHandlePtr> filterColumnHandles) {
      filterColumnHandles_ = std::move(filterColumnHandles);
      return *this;
    }

    /// @param assignments Optional ColumnHandles.
    /// outputType names should match the keys in the 'assignments' map. The
    /// 'assignments' map may contain more columns than 'outputType' if some
    /// columns are only used by pushed-down filters.
    TableScanBuilder& assignments(connector::ColumnHandleMap assignments) {
      assignments_ = std::move(assignments);
      return *this;
    }

    /// @param indexColumns Names of columns that form the index key for the
    /// table. When set, enables index-based lookups.
    TableScanBuilder& indexColumns(std::vector<std::string> indexColumns) {
      indexColumns_ = std::move(indexColumns);
      return *this;
    }

    /// @param dataColumnFieldIds Iceberg field IDs aligned positionally to
    /// dataColumns(). An empty vector means field IDs are unavailable. When
    /// set, these are forwarded into the HiveTableHandle so Iceberg readers
    /// can resolve columns by Iceberg field ID rather than by ordinal position.
    TableScanBuilder& dataColumnFieldIds(
        std::vector<int32_t> dataColumnFieldIds) {
      dataColumnFieldIds_ = std::move(dataColumnFieldIds);
      return *this;
    }

    /// Stop the TableScanBuilder.
    PlanBuilder& endTableScan() {
      planBuilder_.planNode_ = build(planBuilder_.nextPlanNodeId());
      return planBuilder_;
    }

   protected:
    /// Read-only accessors for subclasses that override the connector
    /// factory methods below.
    const std::string& tableName() const {
      return tableName_;
    }

    const std::string& connectorId() const {
      return connectorId_;
    }

    double sampleRate() const {
      return sampleRate_;
    }

    const RowTypePtr& dataColumns() const {
      return dataColumns_;
    }

    const std::vector<std::string>& indexColumns() const {
      return indexColumns_;
    }

    const std::vector<int32_t>& dataColumnFieldIds() const {
      return dataColumnFieldIds_;
    }

    const std::vector<connector::hive::HiveColumnHandlePtr>&
    filterColumnHandles() const {
      return filterColumnHandles_;
    }

    const connector::ColumnHandleMap& assignments() const {
      return assignments_;
    }

   private:
    /// Build the plan node TableScanNode.
    core::PlanNodePtr build(core::PlanNodeId id);

    /// Factory called by build() to create the connector table handle from
    /// already-parsed filter state.
    virtual connector::ConnectorTableHandlePtr buildConnectorTableHandle(
        common::SubfieldFilters subfieldFilters,
        const core::TypedExprPtr& remainingFilter);

    /// Factory called by build() to create a column handle for one output
    /// column when no explicit assignments were provided.
    virtual connector::ColumnHandlePtr buildConnectorColumnHandle(
        const std::string& name,
        const TypePtr& type,
        uint32_t outputIndex);

    PlanBuilder& planBuilder_;
    std::string tableName_{"hive_table"};
    std::string connectorId_{kHiveDefaultConnectorId};
    RowTypePtr outputType_;
    core::ExprPtr remainingFilter_;
    double sampleRate_{1.0};
    RowTypePtr dataColumns_;
    std::vector<std::string> indexColumns_;
    std::vector<int32_t> dataColumnFieldIds_;
    std::vector<connector::hive::HiveColumnHandlePtr> filterColumnHandles_;
    std::unordered_map<std::string, std::string> columnAliases_;
    connector::ConnectorTableHandlePtr tableHandle_;
    connector::ColumnHandleMap assignments_;

    // produce filters as a FilterNode instead of pushdown.
    bool filtersAsNode_{false};

    // Generates the id of a FilterNode if 'filtersAsNode_'.
    std::shared_ptr<core::PlanNodeIdGenerator> planNodeIdGenerator_;

    // SubfieldFilters object containing filters to apply.
    common::SubfieldFilters subfieldFiltersMap_;
  };

  /// Start a TableScanBuilder using the specified connector.
  virtual TableScanBuilder& startTableScan(
      std::string connectorId = std::string(kHiveDefaultConnectorId)) {
    tableScanBuilder_.reset(new TableScanBuilder(*this));
    tableScanBuilder_->connectorId(std::move(connectorId));
    return *tableScanBuilder_;
  }

  /// Helper class to build a custom IndexLookupJoinNode.
  class IndexLookupJoinBuilder {
   public:
    explicit IndexLookupJoinBuilder(PlanBuilder& builder)
        : planBuilder_(builder) {}

    /// @param leftKeys Join keys from the table scan side, the preceding plan
    /// node. Cannot be empty.
    IndexLookupJoinBuilder& leftKeys(std::vector<std::string> leftKeys) {
      leftKeys_ = std::move(leftKeys);
      return *this;
    }

    /// @param rightKeys Join keys from the index lookup side, the plan node
    /// specified in 'right' parameter. The number and types of left and right
    /// keys must be the same.
    IndexLookupJoinBuilder& rightKeys(std::vector<std::string> rightKeys) {
      rightKeys_ = std::move(rightKeys);
      return *this;
    }

    /// @param indexSource The right input source with index lookup support.
    IndexLookupJoinBuilder& indexSource(
        const core::TableScanNodePtr& indexSource) {
      indexSource_ = indexSource;
      return *this;
    }

    IndexLookupJoinBuilder& joinConditions(
        std::vector<std::string> joinConditions) {
      joinConditions_ = std::move(joinConditions);
      return *this;
    }

    IndexLookupJoinBuilder& hasMarker(bool hasMarker) {
      hasMarker_ = hasMarker;
      return *this;
    }

    IndexLookupJoinBuilder& outputLayout(
        std::vector<std::string> outputLayout) {
      outputLayout_ = std::move(outputLayout);
      return *this;
    }

    /// @param filter SQL expression for the additional join filter. Can
    /// use columns from both probe and build sides of the join.
    IndexLookupJoinBuilder& filter(std::string filter) {
      filter_ = std::move(filter);
      return *this;
    }

    /// @param joinType Type of the join supported: inner, left.
    IndexLookupJoinBuilder& joinType(core::JoinType joinType) {
      joinType_ = joinType;
      return *this;
    }

    IndexLookupJoinBuilder& splitOutput(std::optional<bool> splitOutput) {
      splitOutput_ = splitOutput;
      return *this;
    }

    /// @param forwardedProbeColumns Probe-side column names the operator
    /// should include in the connector's lookup input even when no join key
    /// or join condition references them. See IndexLookupJoinNode for the
    /// full contract.
    IndexLookupJoinBuilder& forwardedProbeColumns(
        std::vector<std::string> forwardedProbeColumns) {
      forwardedProbeColumns_ = std::move(forwardedProbeColumns);
      return *this;
    }

    /// Stop the IndexLookupJoinBuilder.
    PlanBuilder& endIndexLookupJoin() {
      planBuilder_.planNode_ = build(planBuilder_.nextPlanNodeId());
      return planBuilder_;
    }

   private:
    /// Build the plan node IndexLookupJoinNode.
    core::PlanNodePtr build(const core::PlanNodeId& id);

    PlanBuilder& planBuilder_;
    std::vector<std::string> leftKeys_;
    std::vector<std::string> rightKeys_;
    core::TableScanNodePtr indexSource_;
    std::vector<std::string> joinConditions_;
    std::string filter_;
    bool hasMarker_{false};
    std::vector<std::string> outputLayout_;
    core::JoinType joinType_{core::JoinType::kInner};
    std::optional<bool> splitOutput_;
    std::vector<std::string> forwardedProbeColumns_;
  };

  /// Start an IndexLookupJoinBuilder.
  IndexLookupJoinBuilder& startIndexLookupJoin() {
    indexLookupJoinBuilder_.reset(new IndexLookupJoinBuilder(*this));
    return *indexLookupJoinBuilder_;
  }

  ///
  /// TableWriter
  ///

  /// Helper class to build a custom TableWriteNode.
  /// Uses a planBuilder instance to get the next plan id, memory pool, and
  /// upstream node (the node that will produce the data).
  ///
  /// Uses the Hive connector by default.
  class TableWriterBuilder {
   public:
    explicit TableWriterBuilder(PlanBuilder& builder) : planBuilder_(builder) {}

    /// @param targetColumns The target table's columns, in the order they are
    /// written to the output file. It may reference a subset or change the
    /// order of columns from the input (upstream operator output).
    TableWriterBuilder& targetColumns(RowTypePtr targetColumns) {
      targetColumns_ = std::move(targetColumns);
      return *this;
    }

    /// @param outputDirectoryPath Path in which output files will be created.
    TableWriterBuilder& outputDirectoryPath(std::string outputDirectoryPath) {
      outputDirectoryPath_ = std::move(outputDirectoryPath);
      return *this;
    }

    /// @param outputFileName File name of the output (optional). If specified
    /// (non-empty), use it instead of generating the file name in Velox. Should
    /// only be specified in non-bucketing write.
    TableWriterBuilder& outputFileName(std::string outputFileName) {
      outputFileName_ = std::move(outputFileName);
      return *this;
    }

    /// @param connectorId The id of the connector to write to.
    TableWriterBuilder& connectorId(std::string_view connectorId) {
      connectorId_ = connectorId;
      return *this;
    }

    /// @param insertHandle Connector-specific write request (optional). Other
    /// builder arguments describing it, such as `outputDirectoryPath`,
    /// `fileFormat` and so on, will be ignored.
    TableWriterBuilder& insertHandle(
        connector::ConnectorInsertTableHandlePtr insertHandle) {
      insertHandle_ = std::move(insertHandle);
      return *this;
    }

    /// @param partitionBy Specifies the partition key columns.
    TableWriterBuilder& partitionBy(std::vector<std::string> partitionBy) {
      partitionBy_ = std::move(partitionBy);
      return *this;
    }

    /// @param bucketCount Specifies the bucket count.
    TableWriterBuilder& bucketCount(int32_t count) {
      bucketCount_ = count;
      return *this;
    }

    /// @param bucketedBy Specifies the bucket by columns.
    TableWriterBuilder& bucketedBy(std::vector<std::string> bucketedBy) {
      bucketedBy_ = std::move(bucketedBy);
      return *this;
    }

    /// @param aggregates Aggregations for column statistics collection during
    /// write.
    TableWriterBuilder& aggregates(std::vector<std::string> aggregates) {
      aggregates_ = std::move(aggregates);
      return *this;
    }

    /// @param sortBy Specifies the sort by columns.
    TableWriterBuilder& sortBy(
        std::vector<connector::hive::HiveSortingColumnPtr> sortBy) {
      sortBy_ = std::move(sortBy);
      return *this;
    }

    /// @param serdeParameters Additional parameters passed to the writer.
    TableWriterBuilder& serdeParameters(
        std::unordered_map<std::string, std::string> serdeParameters) {
      serdeParameters_ = std::move(serdeParameters);
      return *this;
    }

    /// @param storageParameters Physical storage properties of the written
    /// objects, as opposed to the byte layout inside them. Consumed by the
    /// file sink rather than the format writer.
    TableWriterBuilder& storageParameters(
        std::unordered_map<std::string, std::string> storageParameters) {
      storageParameters_ = std::move(storageParameters);
      return *this;
    }

    /// @param fileFormat File format to use for the written data.
    TableWriterBuilder& fileFormat(dwio::common::FileFormat fileFormat) {
      fileFormat_ = fileFormat;
      return *this;
    }

    /// @param compressionKind Compression scheme to use for writing the
    /// output data files.
    TableWriterBuilder& compressionKind(
        common::CompressionKind compressionKind) {
      compressionKind_ = compressionKind;
      return *this;
    }

    /// @param writeEmptyFile When set the Task will always output a file, even
    /// if it's empty.
    TableWriterBuilder& writeEmptyFile(bool writeEmptyFile) {
      writeEmptyFile_ = writeEmptyFile;
      return *this;
    }

    /// Specifies commitStrategy for writing to the connector.
    /// @param commitStrategy The commit strategy to use for the table write
    /// operation.
    TableWriterBuilder& commitStrategy(
        connector::CommitStrategy commitStrategy) {
      commitStrategy_ = commitStrategy;
      return *this;
    }

    /// @param notNullColumns Target columns that must not contain nulls.
    TableWriterBuilder& notNullColumns(
        folly::F14FastSet<std::string> notNullColumns) {
      notNullColumns_ = std::move(notNullColumns);
      return *this;
    }

    /// Stop the TableWriterBuilder.
    PlanBuilder& endTableWriter() {
      planBuilder_.planNode_ = build(planBuilder_.nextPlanNodeId());
      return planBuilder_;
    }

   private:
    /// Build the plan node TableWriteNode.
    core::PlanNodePtr build(core::PlanNodeId id);

    PlanBuilder& planBuilder_;
    RowTypePtr targetColumns_;
    std::string outputDirectoryPath_;
    std::string outputFileName_;
    std::string connectorId_{kHiveDefaultConnectorId};
    connector::ConnectorInsertTableHandlePtr insertHandle_;

    std::vector<std::string> partitionBy_;
    int32_t bucketCount_{0};
    std::vector<std::string> bucketedBy_;
    std::vector<std::string> aggregates_;
    std::vector<connector::hive::HiveSortingColumnPtr> sortBy_;

    std::unordered_map<std::string, std::string> serdeParameters_;
    std::unordered_map<std::string, std::string> storageParameters_;

    dwio::common::FileFormat fileFormat_{dwio::common::FileFormat::DWRF};
    common::CompressionKind compressionKind_{common::CompressionKind_NONE};

    bool writeEmptyFile_{false};
    connector::CommitStrategy commitStrategy_{
        connector::CommitStrategy::kNoCommit};
    folly::F14FastSet<std::string> notNullColumns_;
  };

  /// Start a TableWriterBuilder.
  TableWriterBuilder& startTableWriter() {
    tableWriterBuilder_.reset(new TableWriterBuilder(*this));
    return *tableWriterBuilder_;
  }

  /// Add a ValuesNode using specified data.
  ///
  /// @param values The data to use.
  /// @param parallelizable If true, ValuesNode can run multi-threaded, in which
  /// case it will produce duplicate data from each thread, e.g. each thread
  /// will return all the data in 'values'. Useful for testing.
  /// @param repeatTimes The number of times data is produced as input. If
  /// greater than one, each RowVector will produce data as input `repeatTimes`.
  /// For example, in case `values` has 3 vectors {v1, v2, v3} and repeatTimes
  /// is 2, the input produced will be {v1, v2, v3, v1, v2, v3}. Useful for
  /// testing.
  PlanBuilder& values(
      const std::vector<RowVectorPtr>& values,
      bool parallelizable = false,
      size_t repeatTimes = 1);

  /// Convenience overload that wraps a single RowVectorPtr in a vector.
  PlanBuilder& values(const RowVectorPtr& value) {
    return values(std::vector<RowVectorPtr>{value});
  }

  PlanBuilder& filtersAsNode(bool filtersAsNode) {
    filtersAsNode_ = filtersAsNode;
    return *this;
  }

  /// Adds a QueryReplayNode for query tracing.
  ///
  /// @param traceNodeDir The trace directory for a given plan node.
  /// @param pipelineId The pipeline id for the traced operator instantiated
  /// from the given plan node.
  /// @param driverIds The target driver ID list for replay. The replaying
  /// operator uses its driver instance id as the list index to get the traced
  /// driver id for replay.
  /// @param outputType The type of the tracing data.
  PlanBuilder& traceScan(
      const std::string& traceNodeDir,
      uint32_t pipelineId,
      std::vector<uint32_t> driverIds,
      const RowTypePtr& outputType);

  /// Add an ExchangeNode.
  ///
  /// Use capturePlanNodeId method to capture the node ID needed for adding
  /// splits.
  ///
  /// @param outputType The type of the data coming in and out of the exchange.
  /// @param serdeKind The kind of seralized data format.
  /// @param transportKind The transport the data is received over; see
  /// core::TransportKind.
  PlanBuilder& exchange(
      const RowTypePtr& outputType,
      std::string serdeKind,
      std::string transportKind = std::string{core::TransportKind::kInMemory});

  /// Add a MergeExchangeNode using specified ORDER BY clauses.
  ///
  /// For example,
  ///
  ///     .mergeExchange(outputRowType, {"a", "b DESC", "c ASC NULLS FIRST"})
  ///
  /// By default, uses ASC NULLS LAST sort order, e.g. column "a" above will use
  /// ASC NULLS LAST and column "b" will use DESC NULLS LAST.
  PlanBuilder& mergeExchange(
      const RowTypePtr& outputType,
      const std::vector<std::string>& keys,
      std::string serdeKind,
      std::string transportKind = std::string{core::TransportKind::kInMemory});

  /// Add a ProjectNode using specified SQL expressions.
  ///
  /// For example,
  ///
  ///     .project({"a + b", "c * 3"})
  ///
  /// The names of the projections can be specified using SQL statement AS:
  ///
  ///     .project({"a + b AS sum_ab", "c * 3 AS triple_c"})
  ///
  /// If AS statement is not used, the names of the projections will be
  /// generated as p0, p1, p2, etc. Names of columns projected as is will be
  /// preserved.
  ///
  /// For example,
  ///
  ///     project({"a + b AS sum_ab", "c", "d * 7")
  ///
  /// will produce projected columns named sum_ab, c and p2.
  PlanBuilder& project(const std::vector<std::string>& projections);

  /// Add a ParallelProjectNode using groups of independent SQL expressions.
  ///
  /// @param projectionGroups One or more groups of expressions that depend on
  /// disjunct sets of inputs.
  /// @param noLoadColumn Optional columns to pass through as is without
  /// loading. These columns must be distinct from the set of columns used in
  /// 'projectionGroups'.
  PlanBuilder& parallelProject(
      const std::vector<std::vector<std::string>>& projectionGroups,
      const std::vector<std::string>& noLoadColumns = {});

  /// Add a LazyDereferenceNode to the plan.
  /// @param projections Same format as in `project`, but can only contain
  /// field/subfield accesses.
  PlanBuilder& lazyDereference(const std::vector<std::string>& projections);

  /// Add a ProjectNode to keep all existing columns and append more columns
  /// using specified expressions.
  /// @param newColumns A list of one or more expressions to use for computing
  /// additional columns.
  PlanBuilder& appendColumns(const std::vector<std::string>& newColumns);

  /// Variation of project that takes untyped expressions.  Used for access
  /// deeply nested types, in which case Duck DB often fails to parse or infer
  /// the type.
  PlanBuilder& projectExpressions(
      const std::vector<core::ExprPtr>& projections);

  PlanBuilder& projectExpressions(
      const std::vector<core::TypedExprPtr>& projections);

  /// Similar to project() except 'optionalProjections' could be empty and the
  /// function will skip creating a ProjectNode in that case.
  PlanBuilder& optionalProject(
      const std::vector<std::string>& optionalProjections);

  /// Add a FilterNode using specified SQL expression.
  ///
  /// @param filter SQL expression of type boolean.
  PlanBuilder& filter(const std::string& filterExpr);

  /// Same as above, but takes an untyped expression.
  PlanBuilder& filter(const core::ExprPtr& filterExpr);

  /// Similar to filter() except 'optionalFilter' could be empty and the
  /// function will skip creating a FilterNode in that case.
  PlanBuilder& optionalFilter(const std::string& optionalFilter);

  /// Adds a TableWriteNode to write all input columns into an un-partitioned
  /// un-bucketed Hive table without compression.
  ///
  /// @param outputDirectoryPath Path to a directory to write data to.
  /// @param fileFormat File format to use for the written data.
  /// @param aggregates Aggregations for column statistics collection during
  /// write, supported aggregation types vary for different column types.
  /// @param outputFileName Optional file name of the output. If specified
  /// (non-empty), use it instead of generating the file name in Velox. Should
  /// only be specified in non-bucketing write.
  /// For example:
  /// Boolean: count, countIf.
  /// NumericType/Date/Timestamp: min, max, approx_distinct, count.
  /// Varchar: count, approx_distinct, sum_data_size_for_stats,
  /// max_data_size_for_stats.
  PlanBuilder& tableWrite(
      const std::string& outputDirectoryPath,
      const dwio::common::FileFormat fileFormat =
          dwio::common::FileFormat::DWRF,
      const std::vector<std::string>& aggregates = {},
      const std::string& outputFileName = "");

  /// Adds a TableWriteNode to write all input columns into a partitioned Hive
  /// table without compression.
  ///
  /// @param outputDirectoryPath Path to a directory to write data to.
  /// @param partitionBy Specifies the partition key columns.
  /// @param fileFormat File format to use for the written data.
  /// @param aggregates Aggregations for column statistics collection during
  /// write.
  PlanBuilder& tableWrite(
      const std::string& outputDirectoryPath,
      const std::vector<std::string>& partitionBy,
      const dwio::common::FileFormat fileFormat =
          dwio::common::FileFormat::DWRF,
      const std::vector<std::string>& aggregates = {});

  /// Adds a TableWriteNode to write all input columns into a non-sorted
  /// bucketed Hive table without compression.
  ///
  /// @param outputDirectoryPath Path to a directory to write data to.
  /// @param partitionBy Specifies the partition key columns.
  /// @param bucketCount Specifies the bucket count.
  /// @param bucketedBy Specifies the bucket by columns.
  /// @param fileFormat File format to use for the written data.
  /// @param aggregates Aggregations for column statistics collection during
  /// write.
  PlanBuilder& tableWrite(
      const std::string& outputDirectoryPath,
      const std::vector<std::string>& partitionBy,
      int32_t bucketCount,
      const std::vector<std::string>& bucketedBy,
      const dwio::common::FileFormat fileFormat =
          dwio::common::FileFormat::DWRF,
      const std::vector<std::string>& aggregates = {});

  /// Adds a TableWriteNode to write all input columns into a sorted bucket Hive
  /// table without compression.
  ///
  /// @param outputDirectoryPath Path to a directory to write data to.
  /// @param partitionBy Specifies the partition key columns.
  /// @param bucketCount Specifies the bucket count.
  /// @param bucketedBy Specifies the bucket by columns.
  /// @param sortBy Specifies the sort by columns.
  /// @param fileFormat File format to use for the written data.
  /// @param aggregates Aggregations for column statistics collection during
  /// write.
  /// @param connectorId Name used to register the connector.
  /// @param serdeParameters Additional parameters passed to the writer.
  /// @param outputFileName Optional file name of the output. If specified
  /// (non-empty), use it instead of generating the file name in Velox. Should
  /// only be specified in non-bucketing write.
  /// @param compressionKind Compression scheme to use for writing the
  /// output data files.
  /// @param schema Output schema to be passed to the writer. By default use the
  /// output of the previous operator.
  /// @param writeEmptyFile When this option is set the HiveDataSink will always
  /// create a file even if there is no data.
  /// @param commitStrategy The commit strategy to use for the table write
  /// operation, default is kNoCommit.
  /// @param insertTableHandle Connector-specific write request. If not
  /// specified, tableWrite will build a HiveInsertTableHandle with
  /// columnHandles, bucketProperty and locationHandle.
  /// @param storageParameters Physical storage properties of the written
  /// objects, as opposed to the byte layout inside them. Consumed by the file
  /// sink rather than the format writer.
  PlanBuilder& tableWrite(
      const std::string& outputDirectoryPath,
      const std::vector<std::string>& partitionBy,
      int32_t bucketCount,
      const std::vector<std::string>& bucketedBy,
      const std::vector<connector::hive::HiveSortingColumnPtr>& sortBy,
      const dwio::common::FileFormat fileFormat =
          dwio::common::FileFormat::DWRF,
      const std::vector<std::string>& aggregates = {},
      const std::string_view& connectorId = kHiveDefaultConnectorId,
      const std::unordered_map<std::string, std::string>& serdeParameters = {},
      const std::string& outputFileName = "",
      const common::CompressionKind = common::CompressionKind_NONE,
      const RowTypePtr& schema = nullptr,
      const bool writeEmptyFile = false,
      const connector::CommitStrategy commitStrategy =
          connector::CommitStrategy::kNoCommit,
      connector::ConnectorInsertTableHandlePtr insertTableHandle = nullptr,
      const std::unordered_map<std::string, std::string>& storageParameters =
          {});

  /// Add a TableWriteMergeNode. Derives the ColumnStatsSpec from the
  /// TableWriteNode in the plan tree and applies the given step.
  /// Finds the TableWriteNode through LocalPartitionNode if present.
  /// @param step Must be kIntermediate or kFinal. Defaults to kIntermediate.
  PlanBuilder& tableWriteMerge(
      core::AggregationNode::Step step =
          core::AggregationNode::Step::kIntermediate);

  /// Add a TableWriteMergeNode with an explicit ColumnStatsSpec. Use for
  /// coordinator-side merge where the TableWriteNode is in a different
  /// fragment (e.g. after an Exchange).
  PlanBuilder& tableWriteMerge(core::ColumnStatsSpec columnStatsSpec);

  /// Add an AggregationNode representing partial aggregation with the
  /// specified grouping keys, aggregates and optional masks.
  ///
  /// Aggregates are specified as function calls over unmodified input
  /// columns, e.g. sum(a), avg(b), min(c). SQL statement AS can be used to
  /// specify names for the aggregation result columns. In the absence of AS
  /// statement, result columns are named a0, a1, a2, etc.
  ///
  /// For example,
  ///
  ///     partialAggregation({}, {"min(a) AS min_a", "max(b)"})
  ///
  /// will produce output columns min_a and a1, while
  ///
  ///     partialAggregation({"k1", "k2"}, {"min(a) AS min_a", "max(b)"})
  ///
  /// will produce output columns k1, k2, min_a and a1, assuming the names
  /// of the first two input columns are k1 and k2.
  PlanBuilder& partialAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks = {}) {
    return aggregation(
        groupingKeys,
        {},
        aggregates,
        masks,
        core::AggregationNode::Step::kPartial,
        false);
  }

  /// Add final aggregation plan node to match the current partial aggregation
  /// node. Should be called directly after partialAggregation() method or
  /// directly after intermediateAggregation() that follows
  /// partialAggregation(). Can be called also if there is a local exchange
  /// after partial or intermediate aggregation.
  PlanBuilder& finalAggregation();

  /// Adds a final aggregation that merges the partial rows of 'observe', as
  /// its onObserved callback receives them, into the aggregates' final values.
  PlanBuilder& finalAggregation(const core::ObserveNode& observe);

  /// Add final aggregation plan node using specified grouping keys, aggregate
  /// expressions and their types.
  ///
  /// @param rawInputTypes Raw input types for the aggregate functions.
  PlanBuilder& finalAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::vector<TypePtr>>& rawInputTypes) {
    return aggregation(
        groupingKeys,
        {},
        aggregates,
        {},
        core::AggregationNode::Step::kFinal,
        false,
        rawInputTypes);
  }

  /// Add intermediate aggregation plan node to match the current partial
  /// aggregation node. Should be called directly after partialAggregation()
  /// method. Can be called also if there is a local exchange after partial
  /// aggregation.
  PlanBuilder& intermediateAggregation();

  /// Add intermediate aggregation plan node using specified grouping keys,
  /// aggregate expressions and their types.
  PlanBuilder& intermediateAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates) {
    return aggregation(
        groupingKeys,
        {},
        aggregates,
        {},
        core::AggregationNode::Step::kIntermediate,
        false);
  }

  /// Add a single aggregation plan node using specified grouping keys and
  /// aggregate expressions. See 'partialAggregation' method for the supported
  /// types of aggregate expressions.
  PlanBuilder& singleAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks = {}) {
    return aggregation(
        groupingKeys,
        {},
        aggregates,
        masks,
        core::AggregationNode::Step::kSingle,
        false);
  }

  /// Add an AggregationNode using specified grouping keys,
  /// aggregate expressions and masks. See 'partialAggregation' method for the
  /// supported types of aggregate expressions.
  ///
  /// @param groupingKeys A list of grouping keys. Can be empty for global
  /// aggregations.
  /// @param aggregates A list of aggregate expressions. Must contain at least
  /// one expression.
  /// @param masks An optional list of boolean input columns to use as masks for
  /// the aggregates. Can be empty or have fewer elements than 'aggregates' or
  /// have some elements being empty strings. Non-empty elements must refer to a
  /// boolean input column, which will be used to mask a corresponding
  /// aggregate, e.g. aggregate will skip rows where 'mask' column is false.
  /// @param step Aggregation step: partial, final, intermediate or single.
  /// @param ignoreNullKeys Boolean indicating whether to skip input rows where
  /// one of the grouping keys is null.
  PlanBuilder& aggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks,
      core::AggregationNode::Step step,
      bool ignoreNullKeys) {
    return aggregation(
        groupingKeys, {}, aggregates, masks, step, ignoreNullKeys);
  }

  /// Same as above, but also allows to specify a subset of grouping keys on
  /// which the input is pre-grouped or clustered. Pre-grouped keys enable
  /// streaming or partially streaming aggregation algorithms which use less
  /// memory and CPU then hash aggregation. The caller is responsible
  /// that input data is indeed clustered on the specified keys. If that's not
  /// the case, the query may return incorrect results.
  PlanBuilder& aggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& preGroupedKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks,
      core::AggregationNode::Step step,
      bool ignoreNullKeys,
      std::optional<bool> mayRetainInput = std::nullopt) {
    return aggregation(
        groupingKeys,
        preGroupedKeys,
        aggregates,
        masks,
        step,
        ignoreNullKeys,
        {},
        mayRetainInput);
  }

  /// A convenience method to create partial aggregation plan node for the case
  /// where input is clustered on all grouping keys.
  PlanBuilder& partialStreamingAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks = {}) {
    return streamingAggregation(
        groupingKeys,
        aggregates,
        masks,
        core::AggregationNode::Step::kPartial,
        false);
  }

  /// A convenience method to create final aggregation plan node for the case
  /// where input is clustered on all grouping keys.
  PlanBuilder& finalStreamingAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates) {
    return streamingAggregation(
        groupingKeys,
        aggregates,
        {},
        core::AggregationNode::Step::kFinal,
        false);
  }

  /// Add an AggregationNode assuming input is clustered on all grouping keys.
  PlanBuilder& streamingAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks,
      core::AggregationNode::Step step,
      bool ignoreNullKeys,
      bool noGroupsSpanBatches = false,
      std::optional<bool> mayRetainInput = std::nullopt);

  /// Add a GroupIdNode using the specified grouping keys, grouping sets,
  /// aggregation inputs and a groupId column name.
  /// The grouping keys can specify aliases if an input column is mapped
  /// to an output column with a different name.
  /// e.g. Grouping keys {"k1", "k1 as k2"} means there are 2 grouping keys:
  /// the input column k1 and output column k2 which is an alias of column k1.
  /// Grouping sets using above grouping keys use the output column aliases.
  /// e.g. Grouping sets in the above case could be {{"k1"}, {"k2"}, {}}
  /// The GroupIdNode output columns have grouping keys in the order specified
  /// in groupingKeys variable.
  PlanBuilder& groupId(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::vector<std::string>>& groupingSets,
      const std::vector<std::string>& aggregationInputs,
      std::string groupIdName = "group_id");

  /// Add an ExpandNode using specified projections. See comments for
  /// ExpandNode class for description of this plan node.
  ///
  /// @param projections A list of projection expressions. Each expression is
  /// either a column name, null or non-null constant.
  ///
  /// For example,
  ///
  ///     .expand(
  ///            {{"k1", "null:: bigint k2", "a", "b", "0 as gid"}, //
  ///            Column name will be extracted from the first projection. If the
  ///            column is null, it is also necessary to specify the column
  ///            type.
  ///             {"k1", "null", "a", "b", "1"},
  ///             {"null", "null", "a", "b", "2"}})
  ///
  ///
  PlanBuilder& expand(const std::vector<std::vector<std::string>>& projections);

  /// Add a LocalMergeNode using specified ORDER BY clauses.
  ///
  /// For example,
  ///
  ///     .localMerge({"a", "b DESC", "c ASC NULLS FIRST"})
  ///
  /// By default, uses ASC NULLS LAST sort order, e.g. column "a" above will use
  /// ASC NULLS LAST and column "b" will use DESC NULLS LAST.
  PlanBuilder& localMerge(
      const std::vector<std::string>& keys,
      std::vector<core::PlanNodePtr> sources);

  /// A convenience method to add a LocalMergeNode with a single source (the
  /// current plan node).
  PlanBuilder& localMerge(const std::vector<std::string>& keys);

  /// Adds a MixedUnionNode that combines the rows of 'sources', which must have
  /// the same output type. Must be the first call.
  PlanBuilder& mixedUnion(std::vector<core::PlanNodePtr> sources);

  /// Adds an OrderByNode using specified ORDER BY clauses.
  ///
  /// For example,
  ///
  ///     .orderBy({"a", "b DESC", "c ASC NULLS FIRST"})
  ///
  /// By default, uses ASC NULLS LAST sort order, e.g. column "a" above will use
  /// ASC NULLS LAST and column "b" will use DESC NULLS LAST.
  PlanBuilder& orderBy(const std::vector<std::string>& keys, bool isPartial);

  /// Add a TopNNode using specified N and ORDER BY clauses.
  ///
  /// For example,
  ///
  ///     .topN({"a", "b DESC", "c ASC NULLS FIRST"}, 10, true)
  ///
  /// By default, uses ASC NULLS LAST sort order, e.g. column "a" above will use
  /// ASC NULLS LAST and column "b" will use DESC NULLS LAST.
  PlanBuilder&
  topN(const std::vector<std::string>& keys, int64_t count, bool isPartial);

  /// Add a LimitNode.
  ///
  /// @param offset Offset, i.e. number of rows of input to skip.
  /// @param count Maximum number of rows to produce after skipping 'offset'
  /// rows.
  /// @param isPartial Boolean indicating whether the limit node is partial or
  /// final. Partial limit can run multi-threaded. Final limit must run
  /// single-threaded.
  PlanBuilder& limit(int64_t offset, int64_t count, bool isPartial);

  /// Add a FixedPointNode as the root of the plan (a leaf in pipeline terms --
  /// its iteration plans run as sub-tasks, not as pipeline sources).  Must be
  /// the first node (no input).
  ///
  /// @param stateDeclarations Persistent state entries surviving across
  /// iterations.
  /// @param plans Per-iteration plans, a chain joined by shuffle (see
  /// core::FixedPointNode).
  /// @param convergenceConfig Convergence checking + iteration bound.
  /// @param outputStateEntry The mutable vector state entry whose final
  /// contents are emitted and into which each iteration's last plan output is
  /// written.
  /// @param outputOnWorkerZero Whether only worker 0 emits the output (see
  /// core::FixedPointNode::outputOnWorkerZero).
  PlanBuilder& fixedPoint(
      std::vector<core::StateDeclarationPtr> stateDeclarations,
      std::vector<core::PlanNodePtr> plans,
      core::ConvergenceConfig convergenceConfig,
      std::string outputStateEntry,
      bool outputOnWorkerZero = false);

  /// Add a FixedPointNode whose body is 'body' (see
  /// core::FixedPointNode::body()).  Otherwise as above.
  PlanBuilder& fixedPoint(
      std::vector<core::StateDeclarationPtr> stateDeclarations,
      core::MultiStagePlan body,
      core::ConvergenceConfig convergenceConfig,
      std::string outputStateEntry,
      bool outputOnWorkerZero = false);

  /// Add a FixedPointNode with a single per-iteration body plan (the common
  /// case: no in-iteration shuffle).  `outputStateEntry` defaults to the last
  /// declared VectorState when omitted.
  PlanBuilder& fixedPoint(
      std::vector<core::StateDeclarationPtr> stateDeclarations,
      const PlanBuilder& body,
      core::ConvergenceConfig convergenceConfig,
      std::optional<std::string> outputStateEntry = std::nullopt);

  /// Convenience overload for a single state declaration and a single body
  /// plan.
  PlanBuilder& fixedPoint(
      core::StateDeclarationPtr stateDeclaration,
      const PlanBuilder& body,
      core::ConvergenceConfig convergenceConfig,
      std::optional<std::string> outputStateEntry = std::nullopt);

  /// Add a StateSourceNode as the source node, reading the named vector state
  /// entry of the enclosing fixed point.  `delta` selects an append entry's
  /// latest delta (the in-loop frontier) over its full accumulation; immaterial
  /// for a replace entry.  Must be the first node (no input).
  PlanBuilder& stateSource(
      const std::string& stateName,
      const RowTypePtr& outputType,
      bool delta = true);

  /// Add a StateHashJoinNode probing the named HashTable state entry of the
  /// enclosing fixed point with the current plan as the probe input.
  PlanBuilder& stateHashJoin(
      const std::string& stateName,
      std::vector<std::string> probeKeys,
      const RowTypePtr& outputType);

  /// Add an EnforceSingleRowNode to ensure input has at most one row at
  /// runtime.
  PlanBuilder& enforceSingleRow();

  /// Add an AssignUniqueIdNode to add a column with query-scoped unique value
  /// per row.
  ///
  /// @param idName The name of output column that contains the unique ID.
  /// Column type is assumed as BIGINT.
  PlanBuilder& assignUniqueId(const std::string& idName = "unique");

  /// Add an RPCNode that calls a registered AsyncRPCFunction and appends its
  /// result to the input columns, e.g. rpc("demo_rpc(prompt) as result").
  ///
  /// @param call SQL call of the RPC function. An optional alias names the
  /// result column, which defaults to '__rpc_result'. The result type is
  /// resolved from the signatures the function is registered with.
  /// @param streamingMode Whether the function is called per row or per batch.
  /// @param dispatchBatchSize See core::RPCNode.
  /// @param executionPhase See core::RPCNode.
  PlanBuilder& rpc(
      std::string_view call,
      velox::rpc::RPCStreamingMode streamingMode =
          velox::rpc::RPCStreamingMode::kPerRow,
      int32_t dispatchBatchSize = 0,
      std::string executionPhase = "INLINE");

  /// A Python function pythonCall() can call: its pickled code, result type,
  /// and whether it is deterministic.
  struct PythonFunction {
    std::string pickledFunction;
    TypePtr resultType;
    bool deterministic{false};
  };

  /// Sets the Python environment pythonCall() runs functions in.
  ///
  /// @param environmentUri See core::PythonCallNode.
  /// @param pythonVersion See core::PythonCallNode.
  PlanBuilder& setPythonEnvironment(
      std::string environmentUri,
      std::string pythonVersion);

  /// Add a PythonCallNode that evaluates Python functions on the input and
  /// appends their results to the input columns, in the environment
  /// setPythonEnvironment() set, e.g.
  ///
  ///   setPythonEnvironment("file:///usr/bin/python3", "3.12")
  ///       .pythonCall(
  ///           {{"len", {pickledLen, BIGINT()}}, {"str", {pickledStr,
  ///           VARCHAR()}}},
  ///           {"len(c0) AS n", "try(len(str(c1))) AS m"});
  ///
  /// @param registry The functions the calls can name, by name. Only the
  /// functions the calls use go into the node.
  /// @param calls SQL calls of functions in 'registry', each optionally
  /// wrapped in try(). An alias names a call's result column, which defaults
  /// to p<i> for the i-th call, as in project(). Arguments are input columns,
  /// constants, or calls of other functions in 'registry'.
  PlanBuilder& pythonCall(
      const folly::F14FastMap<std::string, PythonFunction>& registry,
      const std::vector<std::string>& calls);

  /// Same as above, but drops input columns that are no longer needed once
  /// the calls are evaluated, such as columns only the calls read. For
  /// pythonCall(..., {"len(c0) AS n"}, {"n", "c1"}), the output is n and c1,
  /// without c0.
  ///
  /// @param outputColumns The columns to output, in order: the calls' result
  /// columns and the input columns to keep.
  PlanBuilder& pythonCall(
      const folly::F14FastMap<std::string, PythonFunction>& registry,
      const std::vector<std::string>& calls,
      const std::vector<std::string>& outputColumns);

  /// Add a PartitionedOutputNode to hash-partition the input on the specified
  /// keys using exec::HashPartitionFunction.
  ///
  /// @param keys Partitioning keys. May be empty, in which case all input will
  /// be places in a single partition.
  /// @param numPartitions Number of partitions. Must be greater than or equal
  /// to 1. Keys must not be empty if greater than 1.
  /// @param replicateNullsAndAny Boolean indicating whether to replicate one
  /// arbitrary entry and all entries with null keys to all partitions. Used to
  /// implement proper ANTI join semantics in a distributed execution
  /// environment.
  /// @param outputLayout Optional output layout in case it is different then
  /// the input. Output columns may appear in different order from the input,
  /// some input columns may be missing in the output, some columns may be
  /// duplicated in the output.
  PlanBuilder& partitionedOutput(
      const std::vector<std::string>& keys,
      int numPartitions,
      bool replicateNullsAndAny,
      const std::vector<std::string>& outputLayout = {},
      std::string serdeKind = "Presto",
      std::string transportKind = std::string{core::TransportKind::kInMemory});

  /// Same as above, but assumes 'replicateNullsAndAny' is false.
  PlanBuilder& partitionedOutput(
      const std::vector<std::string>& keys,
      int numPartitions,
      const std::vector<std::string>& outputLayout = {},
      std::string serdeKind = "Presto",
      std::string transportKind = std::string{core::TransportKind::kInMemory});

  /// Same as above, but allows to provide custom partition function.
  PlanBuilder& partitionedOutput(
      const std::vector<std::string>& keys,
      int numPartitions,
      bool replicateNullsAndAny,
      core::PartitionFunctionSpecPtr partitionFunctionSpec,
      const std::vector<std::string>& outputLayout = {},
      std::string serdeKind = "Presto",
      std::string transportKind = std::string{core::TransportKind::kInMemory});

  /// Adds a PartitionedOutputNode to broadcast the input data.
  ///
  /// @param outputLayout Optional output layout in case it is different then
  /// the input. Output columns may appear in different order from the input,
  /// some input columns may be missing in the output, some columns may be
  /// duplicated in the output.
  PlanBuilder& partitionedOutputBroadcast(
      const std::vector<std::string>& outputLayout = {},
      std::string serdeKind = "Presto",
      std::string transportKind = std::string{core::TransportKind::kInMemory});

  /// Adds a PartitionedOutputNode to put data into arbitrary buffer.
  PlanBuilder& partitionedOutputArbitrary(
      const std::vector<std::string>& outputLayout = {},
      std::string serdeKind = "Presto",
      std::string transportKind = std::string{core::TransportKind::kInMemory});

  /// Adds a LocalPartitionNode to hash-partition the input on the specified
  /// keys using exec::HashPartitionFunction. Number of partitions is determined
  /// at runtime based on parallelism of the downstream pipeline.
  ///
  /// @param keys Partitioning keys. May be empty, in which case all input will
  /// be places in a single partition.
  /// @param sources One or more plan nodes that produce input data.
  PlanBuilder& localPartition(
      const std::vector<std::string>& keys,
      const std::vector<core::PlanNodePtr>& sources);

  /// A convenience method to add a LocalPartitionNode with a single source (the
  /// current plan node).
  PlanBuilder& localPartition(const std::vector<std::string>& keys);

  /// Add a LocalPartitionNode with gather type (N-to-1, empty partition keys).
  PlanBuilder& localGather();

  /// A convenience method to add a LocalPartitionNode with hive partition
  /// function.
  PlanBuilder& localPartition(
      int numBuckets,
      const std::vector<column_index_t>& channels,
      const std::vector<VectorPtr>& constValues);

  /// A convenience method to add a LocalPartitionNode with a single source (the
  /// current plan node) and hive bucket property.
  PlanBuilder& localPartitionByBucket(
      const std::shared_ptr<connector::hive::HiveBucketProperty>&
          bucketProperty);

  /// Add a LocalPartitionNode to partition the input using batch-level
  /// round-robin. Number of partitions is determined at runtime based on
  /// parallelism of the downstream pipeline.
  ///
  /// @param sources One or more plan nodes that produce input data.
  PlanBuilder& localPartitionRoundRobin(
      const std::vector<core::PlanNodePtr>& sources);

  /// A convenience method to add a LocalPartitionNode with a single source (the
  /// current plan node).
  PlanBuilder& localPartitionRoundRobin();

  /// A convenience method to add a LocalPartitionNode for scale writer with
  /// hash partitioning.
  PlanBuilder& scaleWriterlocalPartition(const std::vector<std::string>& keys);

  /// A convenience method to add a LocalPartitionNode for scale writer with
  /// round-robin partitioning.
  PlanBuilder& scaleWriterlocalPartitionRoundRobin();

  /// Add a LocalPartitionNode to partition the input using row-wise
  /// round-robin. Number of partitions is determined at runtime based on
  /// parallelism of the downstream pipeline.
  PlanBuilder& localPartitionRoundRobinRow();

  /// Add a HashJoinNode to join two inputs using one or more join keys and an
  /// optional filter.
  ///
  /// @param leftKeys Join keys from the probe side, the preceding plan node.
  /// Cannot be empty.
  /// @param rightKeys Join keys from the build side, the plan node specified in
  /// 'build' parameter. The number and types of left and right keys must be the
  /// same.
  /// @param build Plan node for the build side. Typically, to reduce memory
  /// usage, the smaller input is placed on the build-side.
  /// @param filter Optional SQL expression for the additional join filter. Can
  /// use columns from both probe and build sides of the join.
  /// @param outputLayout Output layout consisting of columns from probe and
  /// build sides.
  /// @param joinType Type of the join: inner, left, right, full, semi, or anti.
  /// @param nullAware Applies to semi and anti joins. Indicates whether the
  /// join follows IN (null-aware) or EXISTS (regular) semantic.
  PlanBuilder& hashJoin(
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const core::PlanNodePtr& build,
      const std::string& filter,
      const std::vector<std::string>& outputLayout,
      core::JoinType joinType = core::JoinType::kInner,
      bool nullAware = false,
      bool nullAsValue = false);

  /// Same as above, with the join keys and the filter given as one SQL
  /// condition.
  ///
  /// @param condition Conjuncts joined by AND. Each conjunct that equates a
  /// probe column with a build column, in either order, is a join key. The
  /// others form the filter. Needs at least one join key. For example,
  /// "t0 = u0 AND t1 = u1 AND t2 < u2" joins on (t0, t1) = (u0, u1) and
  /// filters on t2 < u2.
  PlanBuilder& hashJoin(
      const std::string& condition,
      const core::PlanNodePtr& build,
      const std::vector<std::string>& outputLayout,
      core::JoinType joinType = core::JoinType::kInner,
      bool nullAware = false,
      bool nullAsValue = false);

  /// Add a MergeJoinNode to join two inputs using one or more join keys and an
  /// optional filter. The caller is responsible to ensure that inputs are
  /// sorted in ascending order on the join keys. If that's not the case, the
  /// query may produce incorrect results.
  ///
  /// See hashJoin method for the description of the parameters.
  PlanBuilder& mergeJoin(
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const core::PlanNodePtr& build,
      const std::string& filter,
      const std::vector<std::string>& outputLayout,
      core::JoinType joinType = core::JoinType::kInner);

  /// Add a NestedLoopJoinNode to join two inputs using filter as join
  /// condition to perform equal/non-equal join. Only supports inner/outer
  /// joins.
  ///
  /// @param right Right-side input. Typically, to reduce memory usage, the
  /// smaller input is placed on the right-side.
  /// @param joinCondition SQL expression as the join condition. Can
  /// use columns from both probe and build sides of the join.
  /// @param outputLayout Output layout consisting of columns from probe and
  /// build sides.
  /// @param joinType Type of the join: inner, left, right, full.
  PlanBuilder& nestedLoopJoin(
      const core::PlanNodePtr& right,
      const std::string& joinCondition,
      const std::vector<std::string>& outputLayout,
      core::JoinType joinType = core::JoinType::kInner);

  /// Add a NestedLoopJoinNode to produce a cross product of the inputs. First
  /// input comes from the preceding plan node. Second input is specified in
  /// 'right' parameter.
  ///
  /// @param right Right-side input. Typically, to reduce memory usage, the
  /// smaller input is placed on the right-side.
  /// @param outputLayout Output layout consisting of columns from left and
  /// right sides.
  PlanBuilder& nestedLoopJoin(
      const core::PlanNodePtr& right,
      const std::vector<std::string>& outputLayout,
      core::JoinType joinType = core::JoinType::kInner);

  /// Add a SpatialJoinNode to join two inputs using spatial join condition.
  ///
  /// @param right Right-side input. Typically, to reduce memory usage, the
  /// smaller input is placed on the right-side.
  /// @param joinCondition SQL expression as the spatial join condition. Can
  /// use columns from both probe and build sides of the join.
  /// @param outputLayout Output layout consisting of columns from probe and
  /// build sides.
  /// @param joinType Type of the join: inner (only one supported for now
  PlanBuilder& spatialJoin(
      const core::PlanNodePtr& right,
      const std::string& joinCondition,
      const std::string& probeGeometry,
      const std::string& buildGeometry,
      const std::optional<std::string>& radius,
      const std::vector<std::string>& outputLayout,
      core::JoinType joinType = core::JoinType::kInner);

  /// Adds a VectorSearchJoinNode to join the rows of the preceding plan node
  /// with the rows of 'right' (see core::VectorSearchJoinNode). The side whose
  /// columns include 'index' has the index rows, the other the query rows.
  ///
  /// @param leftKeys Join keys from the probe side. May be empty.
  /// @param rightKeys Join keys from the build side, 'right', as many as
  /// 'leftKeys'.
  /// @param embedding Column of the query rows with the query embedding.
  /// @param index Column of the index rows with the packed local index.
  /// @param k The number of entries to find in each matching index.
  /// @param outputLayout The output columns, in order: left and right
  /// columns, and the columns named by 'id' and 'score'.
  /// @param id Name of the output column with the id of each embedding found.
  /// @param score Name of the output column with the score of each embedding
  /// found.
  /// @param joinType kInner or kLeft.
  /// @param searchOptions Settings that override the ones recorded in the
  /// indexes.
  /// @param metric The metric the indexes were built for.
  /// @param format The format of the indexes: its name in the query's
  /// common::vectorindex::LocalVectorIndexFormats registry.
  PlanBuilder& vectorSearchJoin(
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const core::PlanNodePtr& right,
      const std::string& embedding,
      const std::string& index,
      int64_t k,
      const std::vector<std::string>& outputLayout,
      const std::optional<std::string>& id,
      const std::optional<std::string>& score = std::nullopt,
      core::JoinType joinType = core::JoinType::kInner,
      std::vector<std::pair<std::string, std::string>> searchOptions = {},
      common::vectorindex::VectorIndexMetric metric =
          common::vectorindex::VectorIndexMetric::kCosine,
      std::string format = "faiss");

  static core::IndexLookupConditionPtr parseIndexJoinCondition(
      const std::string& joinCondition,
      const RowTypePtr& rowType,
      memory::MemoryPool* pool);

  /// Add an IndexLoopJoinNode to join two inputs using one or more join keys
  /// plus optional join conditions. First input comes from the preceding plan
  /// node. Second input is specified in 'right' parameter and must be a
  /// table source with the connector table handle with index lookup support.
  ///
  /// @param leftKeys Join keys from the probe side, the preceding plan node.
  /// Cannot be empty.
  /// @param rightKeys Join keys from the index lookup side, the plan node
  /// specified in 'right' parameter. The number and types of left and right
  /// keys must be the same.
  /// @param right The right input source with index lookup support.
  /// @param joinConditions SQL expressions as the join conditions. Each join
  /// condition must use columns from both sides. For the right side, it can
  /// only use one index column. Currently we support "in" and "between" join
  /// conditions:
  /// "in" condition is written as SQL expression as "contains(a, b)" where "b"
  /// is the index column from right side and "a" is the condition column from
  /// left side. "b" has type T and "a" has type ARRAT(T).
  /// "between" condition is written as SQL expression as "a between b and c"
  /// where "a" is the index column from right side and "b", "c" are either
  /// condition column from left side or a constant but at least one of them
  /// must not be constant. They all have the same type.
  /// @param filter SQL expression for the additional join filter to apply on
  /// join results. This supports filters that can't be converted into join
  /// conditions or lookup conditions. Can be an empty string if no additional
  /// filter is needed.
  /// @param hasMarker if true, 'outputLayout' should include a boolean
  /// column at the end to indicate if a join output row has a match or not.
  /// This only applies for left join.
  /// @param outputLayout Output layout consisting of columns from probe and
  /// build sides.
  /// @param joinType Type of the join supported: inner, left.
  PlanBuilder& indexLookupJoin(
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const core::TableScanNodePtr& right,
      const std::vector<std::string>& joinConditions,
      const std::string& filter,
      bool hasMarker,
      const std::vector<std::string>& outputLayout,
      core::JoinType joinType = core::JoinType::kInner);

  /// Add an UnnestNode to unnest one or more columns of type array or map.
  ///
  /// The output will contain 'replicatedColumns' followed by unnested columns,
  /// followed by an optional ordinality column.
  ///
  /// Array columns are unnested into a single column whose name is generated by
  /// appending '_e' suffix to the array column name.
  ///
  /// Map columns are unnested into two columns whoes names are generated by
  /// appending '_k' and '_v' suffixes to the map column name.
  ///
  /// @param replicateColumns A subset of input columns to include in the output
  /// unmodified.
  /// @param unnestColumns A subset of input columns to unnest. These columns
  /// must be of type array or map.
  /// @param ordinalColumn An optional name for the 'ordinal' column to produce.
  /// This column contains the index of the element of the unnested array or
  /// map. If not specified, the output will not contain this column.
  /// @param markerName An optional name for the marker column to produce.
  /// This column contains a boolean indicating whether the output row has
  /// non-empty unnested value. If not specified, the output will not contain
  /// this column and the unnest operator also skips producing output rows
  /// with empty unnest value.
  PlanBuilder& unnest(
      const std::vector<std::string>& replicateColumns,
      const std::vector<std::string>& unnestColumns,
      const std::optional<std::string>& ordinalColumn = std::nullopt,
      const std::optional<std::string>& markerName = std::nullopt);

  /// Same as above, but with caller-provided unnest output names: one per array
  /// column, two per map column (key then value), in the same order as
  /// 'unnestColumns'. A std::nullopt name prunes that output column.
  PlanBuilder& unnest(
      const std::vector<std::string>& replicateColumns,
      const std::vector<std::string>& unnestColumns,
      const std::vector<std::optional<std::string>>& unnestNames,
      const std::optional<std::string>& ordinalColumn = std::nullopt,
      const std::optional<std::string>& markerName = std::nullopt);

  /// Add a WindowNode to compute one or more windowFunctions.
  /// @param windowFunctions A list of one or more window function SQL like
  /// strings to be computed by this windowNode.
  /// A window function SQL string looks like :
  /// "name(parameters) OVER (PARTITION BY partition_keys ORDER BY
  /// sorting_keys [ROWS|RANGE BETWEEN [UNBOUNDED PRECEDING | x PRECEDING |
  /// CURRENT ROW] AND [UNBOUNDED FOLLOWING | x FOLLOWING | CURRENT ROW]] AS
  /// columnName"
  /// The PARTITION BY and ORDER BY clauses are optional. An empty PARTITION
  /// list means all the table rows are in a single partition.
  /// An empty ORDER BY list means the window functions will be computed over
  /// all the rows in the partition in a random order. Also, the default frame
  /// if unspecified is RANGE OVER UNBOUNDED PRECEDING AND CURRENT ROW.
  /// Some examples of window function strings are as follows:
  /// "first_value(c) over (partition by a order by b) as d"
  /// "first_value(c) over (partition by a) as d"
  /// "first_value(c) over ()"
  /// "row_number() over (order by b) as a"
  /// "row_number() over (partition by a order by b
  ///  rows between a + 10 preceding and 10 following)"
  PlanBuilder& window(const std::vector<std::string>& windowFunctions);

  /// Adds WindowNode to compute window functions over pre-sorted inputs.
  /// All functions must use same partition by and sorting keys and input must
  /// be already sorted on these.
  PlanBuilder& streamingWindow(const std::vector<std::string>& windowFunctions);

  /// Add a RowNumberNode to compute single row_number window function with an
  /// optional limit and no sorting.
  PlanBuilder& rowNumber(
      const std::vector<std::string>& partitionKeys,
      std::optional<int32_t> limit = std::nullopt,
      bool generateRowNumber = true);

  /// Add a TopNRowNumberNode to compute row_number
  /// function with a limit applied to sorted partitions.
  PlanBuilder& topNRowNumber(
      const std::vector<std::string>& partitionKeys,
      const std::vector<std::string>& sortingKeys,
      int32_t limit,
      bool generateRowNumber);

  /// Add a partial TopNRowNumberNode for row_number. Same as 'topNRowNumber',
  /// but does not generate the row number and may skip the limit, leaving it
  /// to a later final step.
  PlanBuilder& topNRowNumberPartial(
      const std::vector<std::string>& partitionKeys,
      const std::vector<std::string>& sortingKeys,
      int32_t limit);

  /// Add a TopNRowNumberNode to compute row_number, rank or dense_rank window
  /// function with a limit applied to sorted partitions.
  PlanBuilder& topNRank(
      std::string_view function,
      const std::vector<std::string>& partitionKeys,
      const std::vector<std::string>& sortingKeys,
      int32_t limit,
      bool generateRowNumber);

  /// Add a partial TopNRowNumberNode for row_number, rank or dense_rank. Same
  /// as 'topNRank', but does not generate the rank and may skip the limit,
  /// leaving it to a later final step.
  PlanBuilder& topNRankPartial(
      std::string_view function,
      const std::vector<std::string>& partitionKeys,
      const std::vector<std::string>& sortingKeys,
      int32_t limit);

  /// Add a MarkDistinctNode to compute aggregate mask channel
  /// @param markerName Name of output mask channel
  /// @param distinctKeys List of columns to be marked distinct.
  PlanBuilder& markDistinct(
      std::string markerName,
      const std::vector<std::string>& distinctKeys);

  /// Add a multi-mask MarkDistinctNode. Produces maskNames.size() + 1 marker
  /// columns: one no-mask marker, followed by one marker for each mask.
  /// @param markerNames Names of output boolean marker columns. Must have
  ///   exactly maskNames.size() + 1 entries.
  /// @param distinctKeys List of columns to check for distinct values.
  /// @param maskNames Column names of the input boolean mask columns.
  PlanBuilder& markDistinct(
      std::vector<std::string> markerNames,
      const std::vector<std::string>& distinctKeys,
      const std::vector<std::string>& maskNames);

  /// Add an EnforceDistinctNode to ensure input has unique values for the
  /// specified keys at runtime. Throws with the specified error message if
  /// duplicates are found.
  /// @param distinctKeys List of columns that must have unique values.
  /// @param errorMessage Error message to include in the exception when
  /// duplicates are found.
  /// @param preGroupedKeys Optional subset of distinctKeys that input is
  /// already clustered on. When equal to distinctKeys, uses streaming
  /// enforcement.
  PlanBuilder& enforceDistinct(
      const std::vector<std::string>& distinctKeys,
      std::string errorMessage,
      const std::vector<std::string>& preGroupedKeys = {});

  /// Add an EnforceDistinctNode to ensure pre-grouped input has unique
  /// values for the specified keys. Equivalent to calling enforceDistinct with
  /// preGroupedKeys equal to distinctKeys, which uses the streaming
  /// implementation.
  /// @param distinctKeys List of columns that must have unique values. Input
  /// must be clustered on these keys.
  /// @param errorMessage Error message to include in the exception when
  /// duplicates are found.
  PlanBuilder& streamingEnforceDistinct(
      const std::vector<std::string>& distinctKeys,
      std::string errorMessage);

  /// Add a MarkSortedNode to mark rows indicating sortedness.
  /// @param markerKey Name of output marker column (boolean).
  /// @param sortingKeys List of columns used for sorting.
  /// @param sortingOrders Sort orders for each sorting key.
  PlanBuilder& markSorted(
      const std::string& markerKey,
      const std::vector<std::string>& sortingKeys,
      const std::vector<core::SortOrder>& sortingOrders);

  /// Adds an ObserveNode that computes 'aggregates' over its input for the
  /// task's onObserved callback, e.g. {"count(a)", "max(b)"}, and passes
  /// 'outputColumns' through, by default all input columns. Aggregate inputs
  /// must be input columns or constants, e.g. {"count(a) FILTER (WHERE m)"}.
  PlanBuilder& observe(
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& outputColumns = {});

  /// Stores the latest plan node ID into the specified variable. Useful for
  /// capturing IDs of the leaf plan nodes (table scans, exchanges, etc.) to use
  /// when adding splits at runtime.
  PlanBuilder& capturePlanNodeId(core::PlanNodeId& id) {
    VELOX_CHECK_NOT_NULL(planNode_);
    id = planNode_->id();
    return *this;
  }

  /// Captures the id for the latest TableScanNode. this is useful when using
  /// filtersAsNode(), where a table scan can have a filter over it.
  PlanBuilder& captureScanNodeId(core::PlanNodeId& id) {
    auto node = planNode_;
    for (;;) {
      VELOX_CHECK_NOT_NULL(node);
      if (dynamic_cast<const core::TableScanNode*>(node.get())) {
        id = node->id();
        return *this;
      }
      node = node->sources()[0];
    }
  }

  /// Stores the latest plan node into the specified variable. Useful for
  /// capturing intermediate plan nodes without interrupting the build flow.
  template <typename T = core::PlanNode>
  PlanBuilder& capturePlanNode(std::shared_ptr<const T>& planNode) {
    VELOX_CHECK_NOT_NULL(planNode_);
    planNode = std::dynamic_pointer_cast<const T>(planNode_);
    VELOX_CHECK_NOT_NULL(planNode);
    return *this;
  }

  /// Return the latest plan node, e.g. the root node of the plan
  /// tree. The DistributedPlanBuilder override additionally moves stage
  /// information to a parent PlanBuilder.
  const core::PlanNodePtr& planNode() const {
    return planNode_;
  }

  /// Return tha latest plan node wrapped in core::PlanFragment struct.
  core::PlanFragment planFragment() const {
    return core::PlanFragment{planNode_};
  }

  /// Add a user-defined PlanNode as the root of the plan. 'func' takes
  /// the current root of the plan and returns the new root.
  PlanBuilder& addNode(
      std::function<core::PlanNodePtr(std::string nodeId, core::PlanNodePtr)>
          func) {
    planNode_ = func(nextPlanNodeId(), planNode_);
    return *this;
  }

  /// Set parsing options
  PlanBuilder& setParseOptions(const parse::ParseOptions& options) {
    options_ = options;
    return *this;
  }

  /// Supplies typed literals when parsing aggregate and projection expressions.
  /// __complex_constant(name) references the first value of the named column.
  PlanBuilder& setComplexConstants(RowVectorPtr complexConstants);

  /// In a DistributedPlanBuilder, introduces a shuffle boundary. The plan so
  /// far is shuffled and subsequent nodes consume the shuffle. Arguments are as
  /// in partitionedOutput().
  virtual PlanBuilder& shufflePartitioned(
      const std::vector<std::string>& keys,
      int numPartitions,
      bool replicateNullsAndAny,
      const std::vector<std::string>& outputLayout = {}) {
    VELOX_UNSUPPORTED("Needs DistributedPlanBuilder");
  }

  /// In a DistributedPlanBuilder, returns an Exchange on top of the plan built
  /// so far and couples it to the current stage in the enclosing builder.
  /// Arguments are as in shuffle().
  virtual core::PlanNodePtr shufflePartitionedResult(
      const std::vector<std::string>& keys,
      int numPartitions,
      bool replicateNullsAndAny,
      const std::vector<std::string>& outputLayout = {}) {
    VELOX_UNSUPPORTED("Needs DistributedPlanBuilder");
  }

  /// In a DistributedPlanBuilder, returns an Exchange on top of the plan built
  /// so far that ends with a broadcast PartitionedOutput node, and couples the
  /// Exchange to the current stage in the enclosing builder.
  virtual core::PlanNodePtr shuffleBroadcastResult() {
    VELOX_UNSUPPORTED("Needs DistributedPlanBuilder");
  }

 protected:
  // Users who create custom operators might want to extend the PlanBuilder to
  // customize extended plan builders. Those functions are needed in such
  // extensions.
  core::PlanNodeId nextPlanNodeId();

  std::shared_ptr<const core::ITypedExpr> inferTypes(
      const core::ExprPtr& untypedExpr);

  std::shared_ptr<core::PlanNodeIdGenerator> planNodeIdGenerator() const {
    return planNodeIdGenerator_;
  }

  memory::MemoryPool* pool() const {
    return pool_;
  }

 private:
  // Adds a HashJoinNode. 'filter' is typed against the probe columns followed
  // by the build columns, or null.
  PlanBuilder& addHashJoin(
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const core::PlanNodePtr& build,
      const core::TypedExprPtr& filter,
      const std::vector<std::string>& outputLayout,
      core::JoinType joinType,
      bool nullAware,
      bool nullAsValue);

  // Adds a TopNRowNumberNode with the given rank column and partial flag.
  PlanBuilder& addTopNRowNumber(
      std::string_view function,
      const std::vector<std::string>& partitionKeys,
      const std::vector<std::string>& sortingKeys,
      int32_t limit,
      const std::optional<std::string>& rowNumberColumnName,
      bool partial);

  std::shared_ptr<const core::FieldAccessTypedExpr> field(column_index_t index);

  std::vector<std::shared_ptr<const core::FieldAccessTypedExpr>> fields(
      const std::vector<column_index_t>& indices);

  std::shared_ptr<const core::FieldAccessTypedExpr> field(
      const std::string& name);

  std::vector<core::TypedExprPtr> exprs(
      const std::vector<std::string>& expressions,
      const RowTypePtr& inputType);

  std::vector<std::shared_ptr<const core::FieldAccessTypedExpr>> fields(
      const std::vector<std::string>& names);

  static std::vector<std::shared_ptr<const core::FieldAccessTypedExpr>> fields(
      const RowTypePtr& inputType,
      const std::vector<std::string>& names);

  static std::vector<std::shared_ptr<const core::FieldAccessTypedExpr>> fields(
      const RowTypePtr& inputType,
      const std::vector<column_index_t>& indices);

  static std::shared_ptr<const core::FieldAccessTypedExpr> field(
      const RowTypePtr& inputType,
      column_index_t index);

  static std::shared_ptr<const core::FieldAccessTypedExpr> field(
      const RowTypePtr& inputType,
      const std::string& name);

  std::vector<core::AggregationNode::Aggregate>
  createIntermediateOrFinalAggregates(
      core::AggregationNode::Step step,
      const std::vector<core::AggregationNode::Aggregate>& partialAggregates,
      size_t numGroupingKeys);

  core::PlanNodePtr createIntermediateOrFinalAggregation(
      core::AggregationNode::Step step,
      const core::AggregationNode* partialAggNode);

  struct AggregatesAndNames {
    std::vector<core::AggregationNode::Aggregate> aggregates;
    std::vector<std::string> names;
  };

  AggregatesAndNames createAggregateExpressionsAndNames(
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks,
      core::AggregationNode::Step step,
      const std::vector<std::vector<TypePtr>>& rawInputTypes = {});

  PlanBuilder& aggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& preGroupedKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks,
      core::AggregationNode::Step step,
      bool ignoreNullKeys,
      const std::vector<std::vector<TypePtr>>& rawInputTypes,
      std::optional<bool> mayRetainInput = std::nullopt);

  /// Create WindowNode based on whether input is sorted and then compute the
  /// window functions.
  PlanBuilder& window(
      const std::vector<std::string>& windowFunctions,
      bool inputSorted);

 protected:
  core::PlanNodePtr planNode_;
  parse::ParseOptions options_;
  // The Python environment URI and version pythonCall() uses.
  std::string pythonEnvironmentUri_;
  std::string pythonVersion_;
  std::shared_ptr<TableScanBuilder> tableScanBuilder_;
  std::shared_ptr<IndexLookupJoinBuilder> indexLookupJoinBuilder_;
  std::shared_ptr<TableWriterBuilder> tableWriterBuilder_;

 private:
  std::shared_ptr<core::PlanNodeIdGenerator> planNodeIdGenerator_;
  memory::MemoryPool* pool_;
  // Stores values referenced by __complex_constant expressions.
  RowVectorPtr complexConstants_;
  bool filtersAsNode_{false};
};
} // namespace facebook::velox::exec::test
