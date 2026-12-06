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

#include <fmt/format.h>
#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>

#include <utility>

#include "velox/common/EnumDeclare.h"
#include "velox/common/rpc/RPCTypes.h"
#include "velox/common/vectorindex/VectorIndexMetric.h"
#include "velox/connectors/Connector.h"
#include "velox/core/Expressions.h"
#include "velox/core/QueryConfig.h"
#include "velox/vector/VectorStream.h"

struct ArrowArrayStream;

namespace facebook::velox::core {

class PlanNodeVisitor;
class FixedPointNode;
class StateSourceNode;
class StateHashJoinNode;
class PlanNodeVisitorContext;

using PlanNodeId = std::string;

/// Well-known transport identifiers for exchange between workers. A
/// PartitionedOutputNode names the transport type it uses for sending. An
/// ExchangeNode the transport type that it uses for receiving.
/// BufferManager, ExchangeClient, PartitionedOutput operator and Exchange
/// operator are transport dependent. They are instantiated at runtime, using
/// the transport types from the plan nodes.
/// Both ends of an exchange edge must name the same transport. Only the
/// coordinator building the plan sees both fragments, it is responsible for
/// generating consistent plan fragments across tasks and workers.
/// In-memory buffering is the default. Other applications may define additional
/// identifiers without modifying this header.
struct TransportKind {
  /// In-memory output buffering (the default). How the buffered bytes are
  /// delivered is decided by the layer above -- read locally, fetched over
  /// HTTP, or written to a shuffle service.
  static constexpr std::string_view kInMemory{"in-memory"};
  /// Materialized output buffering backed by an application-provided durable
  /// exchange implementation.
  static constexpr std::string_view kMaterialized{"materialized"};
  /// UCX-based RDMA exchange for high-bandwidth GPU transfers between workers.
  static constexpr std::string_view kUcx{"UCX"};
  /// Deprecated source-compat alias for kInMemory; prefer kInMemory.
  static constexpr std::string_view kHttp{kInMemory};
};

/// Generic representation of InsertTable
struct InsertTableHandle {
 public:
  /// @param notNullColumns Throws a user error if any name is empty.
  InsertTableHandle(
      const std::string& connectorId,
      const connector::ConnectorInsertTableHandlePtr&
          connectorInsertTableHandle,
      folly::F14FastSet<std::string> notNullColumns);

  const std::string& connectorId() const {
    return connectorId_;
  }

  const connector::ConnectorInsertTableHandlePtr& connectorInsertTableHandle()
      const {
    return connectorInsertTableHandle_;
  }

  /// Target columns that must not contain nulls. Empty if unconstrained.
  const folly::F14FastSet<std::string>& notNullColumns() const {
    return notNullColumns_;
  }

 private:
  // Connector ID
  const std::string connectorId_;

  // Write request to a DataSink of that connector type
  const connector::ConnectorInsertTableHandlePtr connectorInsertTableHandle_;

  const folly::F14FastSet<std::string> notNullColumns_;
};

class SortOrder {
 public:
  SortOrder(bool ascending, bool nullsFirst)
      : ascending_(ascending), nullsFirst_(nullsFirst) {}

  bool isAscending() const {
    return ascending_;
  }

  bool isNullsFirst() const {
    return nullsFirst_;
  }

  bool operator==(const SortOrder& other) const = default;

  std::string toString() const {
    return fmt::format(
        "{} NULLS {}",
        (ascending_ ? "ASC" : "DESC"),
        (nullsFirst_ ? "FIRST" : "LAST"));
  }

  folly::dynamic serialize() const;

  static SortOrder deserialize(const folly::dynamic& obj);

 private:
  bool ascending_;
  bool nullsFirst_;
};

FOLLY_ALWAYS_INLINE std::ostream& operator<<(
    std::ostream& os,
    const SortOrder& order) {
  os << order.toString();
  return os;
}

extern const SortOrder kAscNullsFirst;
extern const SortOrder kAscNullsLast;
extern const SortOrder kDescNullsFirst;
extern const SortOrder kDescNullsLast;

struct PlanSummaryOptions {
  /// Options that apply specifically to PROJECT nodes.
  struct ProjectOptions {
    /// For a given PROJECT node, maximum number of non-identity and
    /// non-constant projection expressions to include in the summary. By
    /// default, no expression is included.
    size_t maxProjections = 0;

    /// For a given PROJECT node, maximum number of dereference (access of a
    /// struct field) expressions to include in the summary. By default, no
    /// expression is included.
    size_t maxDereferences = 0;

    /// For a given PROJECT node, maximum number of constant expressions to
    /// include in the summary. By default, no expression is included.
    size_t maxConstants = 0;
  };

  ProjectOptions project = {};

  /// For a given node, maximum number of output fields to include in the
  /// summary. Each field has a name and a type. The amount of type information
  /// is controlled by 'maxChildTypes' option. Use 0 to include only the number
  /// of output fields.
  size_t maxOutputFields = 5;

  /// For a given output type, maximum number of child types to include in the
  /// summary. By default, only top-level type is included: BIGINT, ARRAY, MAP,
  /// ROW. Set to 2 to include types of array elements, map keys and values as
  /// well as up to 2 fields of a struct: ARRAY(REAL), MAP(INTEGER, ARRAY),
  /// ROW(VARCHAR, ARRAY,...).
  size_t maxChildTypes = 0;

  /// Controls the maximum length of a string that is included in the plan
  /// summary.
  size_t maxLength = 50;

  /// Options that apply specifically to AGGREGATION nodes.
  struct AggregateOptions {
    /// For a given AGGREGATION node, maximum number of aggregate expressions
    /// to include in the summary. By default, no aggregate expression is
    /// included.
    size_t maxAggregations = 0;
  };

  AggregateOptions aggregate = {};
};

class PlanNode;
using PlanNodePtr = std::shared_ptr<const PlanNode>;

class PlanNode : public ISerializable {
 public:
  explicit PlanNode(PlanNodeId id) : id_{std::move(id)} {}

  virtual ~PlanNode() {}

  const PlanNodeId& id() const {
    return id_;
  }

  folly::dynamic serialize() const override;

  static void registerSerDe();

  virtual const RowTypePtr& outputType() const = 0;

  virtual const std::vector<PlanNodePtr>& sources() const = 0;

  /// Accepts a visitor to visit this plan node.
  /// Implementations of this class should implement it as
  ///   visitor.visit(*this, context);
  /// This has to be done in the descendant class in order to call the right
  /// overload of visit.
  /// We provide a default implementation in PlanNode so that custom extensions
  /// can either choose to implement it themselves or fall into the general
  /// bucket of PlanNodes which they will end up in anyway for PlanNodeVisitors
  /// that do not explicitly implement support for that PlanNode extension.
  virtual void accept(
      const PlanNodeVisitor& visitor,
      PlanNodeVisitorContext& context) const;

  /// Returns true if this is a leaf plan node and corresponding operator
  /// requires an ExchangeClient to retrieve data. For instance, TableScanNode
  /// is a leaf node that doesn't require an ExchangeClient. But ExchangeNode is
  /// a leaf node that requires an ExchangeClient. Except for MergeExchangeNode,
  /// the task forwards the node's splits, which must be RemoteConnectorSplits,
  /// to the client.
  virtual bool requiresExchangeClient() const {
    return false;
  }

  /// Returns true if this is a leaf plan node and corresponding operator
  /// requires splits to make progress. ValueNode is a leaf node that doesn't
  /// require splits, but TableScanNode and ExchangeNode are leaf nodes that
  /// require splits.
  virtual bool requiresSplits() const {
    return false;
  }

  /// Returns true if this plan node operator is spillable and 'queryConfig' has
  /// enabled it.
  virtual bool canSpill(const QueryConfig& queryConfig) const {
    return false;
  }

  /// Returns true if this plan node requires single-threaded execution
  /// (maxDrivers = 1). For example, ValuesNode, final OrderByNode, final
  /// LimitNode, MergeExchangeNode, LocalMergeNode, and
  /// LocalPartitionNode(Gather) all require single-threaded execution.
  virtual bool requiresSingleThread() const {
    return false;
  }

  /// Returns true if this plan node operator supports task barrier processing.
  /// To support barrier processing, the operator must be able to drain its
  /// buffered output when it receives the drain signal at split boundary. Not
  /// all plan nodes support barrier processing. For example, Hash Join doesn't.
  virtual bool supportsBarrier() const {
    return false;
  }

  /// Classifies how an operator contributes to this plan node's input and
  /// output totals when the node maps to multiple operators:
  /// kBoth - counts for both input and output (default).
  /// kInput - counts for the node's input only.
  /// kOutput - counts for the node's output only.
  enum class Boundary { kBoth, kInput, kOutput };

  /// Returns a set of leaf plan node IDs.
  std::unordered_set<core::PlanNodeId> leafPlanNodeIds() const;

  /// Lambda to add context for a given plan node. Receives plan node ID,
  /// indentation and std::ostream where to append the context. Start each line
  /// of context with 'indentation' and end with a new-line character.
  using AddContextFunc = std::function<void(
      const PlanNodeId& planNodeId,
      const std::string& indentation,
      std::ostream& stream)>;

  /// Returns human-friendly representation of the plan. By default, returns the
  /// plan node name. Includes plan node details such as join keys and aggregate
  /// function names if 'detailed' is true. Returns the whole sub-tree if
  /// 'recursive' is true. Includes additional context for each plan node if
  /// 'addContext' is not null.
  ///
  /// @param addContext Optional lambda to add context for a given plan node.
  std::string toString(
      bool detailed = false,
      bool recursive = false,
      const AddContextFunc& addContext = nullptr) const {
    std::stringstream stream;
    toString(stream, detailed, recursive, 0, addContext);
    return stream.str();
  }

  /// @param addContext Optional lambda to add context for a given plan node.
  std::string toSummaryString(
      PlanSummaryOptions options = {},
      const AddContextFunc& addContext = nullptr) const {
    std::stringstream stream;
    toSummaryString(options, stream, 0, addContext);
    return stream.str();
  }

  std::string toSkeletonString() const {
    std::stringstream stream;
    toSkeletonString(stream, 0);
    return stream.str();
  }

  /// The name of the plan node, used in toString.
  virtual std::string_view name() const = 0;

  template <typename T>
  bool is() const {
    return dynamic_cast<const T*>(this) != nullptr;
  }

  template <typename T>
  const T* as() const {
    return dynamic_cast<const T*>(this);
  }

  /// Recursively checks the node tree for a first node that satisfy a given
  /// condition. Returns pointer to the node if found, nullptr if not.
  static const PlanNode* findFirstNode(
      const PlanNode* root,
      const std::function<bool(const PlanNode* node)>& predicate);

  /// Returns the first node of type T in the tree under 'root', or nullptr.
  template <typename T>
  static const T* findFirstNode(const PlanNode* root) {
    const PlanNode* node = findFirstNode(
        root, [](const PlanNode* candidate) { return candidate->is<T>(); });
    return node == nullptr ? nullptr : node->as<T>();
  }

  /// @return PlanNode with matching ID or nullptr if not found.
  static const PlanNode* findNodeById(
      const PlanNode* root,
      const PlanNodeId& id) {
    return findFirstNode(
        root, [&](const auto* node) { return node->id() == id; });
  }

 protected:
  // A plan the node runs itself, besides its sources, with a label that names
  // its role, such as "Body" for a fixed point's body.
  struct LabeledNestedPlan {
    std::string label;
    PlanNodePtr plan;
  };

  // The plans the node runs itself, which toString() prints after the sources,
  // each under its label. Empty for most nodes.
  virtual std::vector<LabeledNestedPlan> labeledNestedPlans() const {
    return {};
  }

 private:
  // The details of the plan node in textual format.
  virtual void addDetails(std::stringstream& stream) const = 0;

  // Format when detailed and recursive are enabled is:
  //  -> name[details]
  //      -> child1Name [details]
  //         ...
  //      -> child2Name [details]
  //         ...
  void toString(
      std::stringstream& stream,
      bool detailed,
      bool recursive,
      size_t indentationSize,
      const AddContextFunc& addContext) const;

  // The default implementation calls 'addDetails' and truncates the result.
  virtual void addSummaryDetails(
      const std::string& indentation,
      const PlanSummaryOptions& options,
      std::stringstream& stream) const;

  void toSummaryString(
      const PlanSummaryOptions& options,
      std::stringstream& stream,
      size_t indentationSize,
      const AddContextFunc& addContext) const;

  // Even shorter summary of the plan. Hides all Project nodes. Shows only
  // number of output columns, but no names or types. Doesn't show any details
  // of the nodes, except for table scan.
  void toSkeletonString(std::stringstream& stream, size_t indentationSize)
      const;

  const PlanNodeId id_;
};

class ValuesNode : public PlanNode {
 public:
  ValuesNode(
      const PlanNodeId& id,
      std::vector<RowVectorPtr> values,
      bool parallelizable = kDefaultParallelizable,
      size_t repeatTimes = kDefaultRepeatTimes)
      : PlanNode(id),
        values_(std::move(values)),
        outputType_(values_.empty() ? ROW({}) : values_[0]->rowType()),
        parallelizable_(parallelizable),
        repeatTimes_(repeatTimes) {}

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const ValuesNode& other) {
      id_ = other.id();
      values_ = other.values();
      parallelizable_ = other.testingIsParallelizable();
      repeatTimes_ = other.repeatTimes();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& values(std::vector<RowVectorPtr> values) {
      values_ = std::move(values);
      return *this;
    }

    Builder& testingParallelizable(const bool parallelizable) {
      parallelizable_ = parallelizable;
      return *this;
    }

    Builder& repeatTimes(const size_t repeatTimes) {
      repeatTimes_ = repeatTimes;
      return *this;
    }

    std::shared_ptr<ValuesNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "ValuesNode id is not set");
      VELOX_USER_CHECK(values_.has_value(), "ValuesNode values is not set");

      return std::make_shared<ValuesNode>(
          id_.value(), values_.value(), parallelizable_, repeatTimes_);
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<RowVectorPtr>> values_;
    bool parallelizable_ = kDefaultParallelizable;
    size_t repeatTimes_ = kDefaultRepeatTimes;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override;

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  bool requiresSingleThread() const override {
    return !parallelizable_;
  }

  const std::vector<RowVectorPtr>& values() const {
    return values_;
  }

  // For testing only.
  bool testingIsParallelizable() const {
    return parallelizable_;
  }

  // Controls how many times each input buffer will be produced as input.
  // For example, if `values_` contains 3 rowVectors {v1, v2, v3}
  // and repeatTimes = 2, the following input will be produced:
  //   v1, v2, v3, v1, v2, v3
  size_t repeatTimes() const {
    return repeatTimes_;
  }

  std::string_view name() const override {
    return "Values";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  static constexpr bool kDefaultParallelizable = false;
  static constexpr size_t kDefaultRepeatTimes = 1;

  void addDetails(std::stringstream& stream) const override;

  const std::vector<RowVectorPtr> values_;
  const RowTypePtr outputType_;
  const bool parallelizable_;
  const size_t repeatTimes_;
};

using ValuesNodePtr = std::shared_ptr<const ValuesNode>;

class ArrowStreamNode : public PlanNode {
 public:
  ArrowStreamNode(
      const PlanNodeId& id,
      RowTypePtr outputType,
      std::shared_ptr<ArrowArrayStream> arrowStream)
      : PlanNode(id),
        outputType_(std::move(outputType)),
        arrowStream_(std::move(arrowStream)) {
    VELOX_USER_CHECK_NOT_NULL(arrowStream_);
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const ArrowStreamNode& other) {
      id_ = other.id();
      outputType_ = other.outputType();
      arrowStream_ = other.arrowStream();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    Builder& arrowStream(std::shared_ptr<ArrowArrayStream> arrowStream) {
      arrowStream_ = std::move(arrowStream);
      return *this;
    }

    std::shared_ptr<ArrowStreamNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "ArrowStreamNode id is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "ArrowStreamNode outputType is not set");
      VELOX_USER_CHECK(
          arrowStream_.has_value(), "ArrowStreamNode arrowStream is not set");

      return std::make_shared<ArrowStreamNode>(
          id_.value(), outputType_.value(), arrowStream_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<RowTypePtr> outputType_;
    std::optional<std::shared_ptr<ArrowArrayStream>> arrowStream_;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override;

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  bool requiresSingleThread() const override {
    return true;
  }

  const std::shared_ptr<ArrowArrayStream>& arrowStream() const {
    return arrowStream_;
  }

  std::string_view name() const override {
    return "ArrowStream";
  }

  folly::dynamic serialize() const override {
    VELOX_UNSUPPORTED("ArrowStream plan node is not serializable");
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  const RowTypePtr outputType_;
  std::shared_ptr<ArrowArrayStream> arrowStream_;
};

using ArrowStreamNodePtr = std::shared_ptr<const ArrowStreamNode>;

class TraceScanNode final : public PlanNode {
 public:
  TraceScanNode(
      const PlanNodeId& id,
      const std::string& traceDir,
      uint32_t pipelineId,
      std::vector<uint32_t> driverIds,
      const RowTypePtr& outputType)
      : PlanNode(id),
        traceDir_(traceDir),
        pipelineId_(pipelineId),
        driverIds_(std::move(driverIds)),
        outputType_(outputType) {}

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const TraceScanNode& other) {
      id_ = other.id();
      traceDir_ = other.traceDir();
      pipelineId_ = other.pipelineId();
      driverIds_ = other.driverIds();
      outputType_ = other.outputType();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& traceDir(const std::string& traceDir) {
      traceDir_ = traceDir;
      return *this;
    }

    Builder& pipelineId(const uint32_t pipelineId) {
      pipelineId_ = pipelineId;
      return *this;
    }

    Builder& driverIds(std::vector<uint32_t> driverIds) {
      driverIds_ = std::move(driverIds);
      return *this;
    }

    Builder& outputType(const RowTypePtr& outputType) {
      outputType_ = outputType;
      return *this;
    }

    std::shared_ptr<TraceScanNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "TraceScanNode id is not set");
      VELOX_USER_CHECK(
          traceDir_.has_value(), "TraceScanNode traceDir is not set");
      VELOX_USER_CHECK(
          pipelineId_.has_value(), "TraceScanNode pipelineId is not set");
      VELOX_USER_CHECK(
          driverIds_.has_value(), "TraceScanNode driverIds is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "TraceScanNode outputType is not set");

      return std::make_shared<TraceScanNode>(
          id_.value(),
          traceDir_.value(),
          pipelineId_.value(),
          driverIds_.value(),
          outputType_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::string> traceDir_;
    std::optional<uint32_t> pipelineId_;
    std::optional<std::vector<uint32_t>> driverIds_;
    std::optional<RowTypePtr> outputType_;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override;

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  std::string_view name() const override {
    return "QueryReplayScan";
  }

  folly::dynamic serialize() const override {
    VELOX_UNSUPPORTED("TraceScanNode is not serializable");
    return nullptr;
  }

  std::string traceDir() const;

  uint32_t pipelineId() const {
    return pipelineId_;
  }

  std::vector<uint32_t> driverIds() const {
    return driverIds_;
  }

 private:
  void addDetails(std::stringstream& stream) const override;

  // Directory of traced data, which is $traceRoot/$taskId/$nodeId.
  const std::string traceDir_;
  const uint32_t pipelineId_;
  const std::vector<uint32_t> driverIds_;
  const RowTypePtr outputType_;
};

using TraceScanNodePtr = std::shared_ptr<const TraceScanNode>;

class FilterNode : public PlanNode {
 public:
  FilterNode(const PlanNodeId& id, TypedExprPtr filter, PlanNodePtr source)
      : PlanNode(id), sources_{std::move(source)}, filter_(std::move(filter)) {
    VELOX_USER_CHECK(
        filter_->type()->isBoolean(),
        "Filter expression must be of type BOOLEAN. Got {}.",
        filter_->type()->toString());
  }

  bool supportsBarrier() const override {
    return true;
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const FilterNode& other) {
      id_ = other.id();
      filter_ = other.filter();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& filter(TypedExprPtr filter) {
      filter_ = std::move(filter);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<FilterNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "FilterNode id is not set");
      VELOX_USER_CHECK(filter_.has_value(), "FilterNode filter is not set");
      VELOX_USER_CHECK(source_.has_value(), "FilterNode source is not set");

      return std::make_shared<FilterNode>(
          id_.value(), filter_.value(), source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<TypedExprPtr> filter_;
    std::optional<PlanNodePtr> source_;
  };

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const TypedExprPtr& filter() const {
    return filter_;
  }

  std::string_view name() const override {
    return "Filter";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override {
    stream << "expression: " << filter_->toString();
  }

  void addSummaryDetails(
      const std::string& indentation,
      const PlanSummaryOptions& options,
      std::stringstream& stream) const override;

  const std::vector<PlanNodePtr> sources_;
  const TypedExprPtr filter_;
};

using FilterNodePtr = std::shared_ptr<const FilterNode>;

class AbstractProjectNode : public PlanNode {
 public:
  AbstractProjectNode(
      const PlanNodeId& id,
      std::vector<std::string>&& names,
      std::vector<TypedExprPtr>&& projections,
      PlanNodePtr source)
      : PlanNode(id),
        sources_{source},
        names_(std::move(names)),
        projections_(std::move(projections)),
        outputType_(makeOutputType(names_, projections_)) {}

  AbstractProjectNode(
      const PlanNodeId& id,
      const std::vector<std::string>& names,
      const std::vector<TypedExprPtr>& projections,
      PlanNodePtr source)
      : PlanNode(id),
        sources_{source},
        names_(names),
        projections_(projections),
        outputType_(makeOutputType(names_, projections_)) {}

  template <typename DerivedPlanNode, typename DerivedBuilder>
  class Builder {
   public:
    Builder() = default;

    explicit Builder(const DerivedPlanNode& other) {
      id_ = other.id();
      names_ = other.names();
      projections_ = other.projections();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    virtual ~Builder() = default;

    DerivedBuilder& id(PlanNodeId id) {
      id_ = std::move(id);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& names(std::vector<std::string> names) {
      names_ = std::move(names);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& projections(std::vector<TypedExprPtr> projections) {
      projections_ = std::move(projections);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return static_cast<DerivedBuilder&>(*this);
    }

   protected:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<std::string>> names_;
    std::optional<std::vector<TypedExprPtr>> projections_;
    std::optional<PlanNodePtr> source_;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  const std::vector<std::string>& names() const {
    return names_;
  }

  const std::vector<TypedExprPtr>& projections() const {
    return projections_;
  }

  // This function is virtual to allow customized projections to inherit from
  // this class without re-implementing the other functions.
  virtual std::string_view name() const override {
    return "Project";
  }

 protected:
  void addDetails(std::stringstream& stream) const override;

  /// Append a summary of the plan node to 'stream'. Make sure to append full
  /// lines that start with 'identation' and end with std::endl. It is append
  /// one or multiple lines or not append anything. Make sure to truncate any
  /// output that can be arbitrary long. The default implementation appends
  /// truncated output of 'addDetails'.
  void addSummaryDetails(
      const std::string& indentation,
      const PlanSummaryOptions& options,
      std::stringstream& stream) const override;

  static RowTypePtr makeOutputType(
      const std::vector<std::string>& names,
      const std::vector<TypedExprPtr>& projections);

  const std::vector<PlanNodePtr> sources_;
  const std::vector<std::string> names_;
  const std::vector<TypedExprPtr> projections_;
  const RowTypePtr outputType_;
};

class ProjectNode : public AbstractProjectNode {
 public:
  ProjectNode(
      const PlanNodeId& id,
      std::vector<std::string>&& names,
      std::vector<TypedExprPtr>&& projections,
      PlanNodePtr source)
      : AbstractProjectNode(
            id,
            std::move(names),
            std::move(projections),
            source) {}

  ProjectNode(
      const PlanNodeId& id,
      const std::vector<std::string>& names,
      const std::vector<TypedExprPtr>& projections,
      PlanNodePtr source)
      : AbstractProjectNode(id, names, projections, source) {}

  bool supportsBarrier() const override {
    return true;
  }

  class Builder : public AbstractProjectNode::Builder<ProjectNode, Builder> {
   public:
    Builder() : AbstractProjectNode::Builder<ProjectNode, Builder>() {}

    explicit Builder(const ProjectNode& other)
        : AbstractProjectNode::Builder<ProjectNode, Builder>(other) {}

    std::shared_ptr<ProjectNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "ProjectNode id is not set");
      VELOX_USER_CHECK(names_.has_value(), "ProjectNode names is not set");
      VELOX_USER_CHECK(
          projections_.has_value(), "ProjectNode projections is not set");
      VELOX_USER_CHECK(source_.has_value(), "ProjectNode source is not set");

      return std::make_shared<ProjectNode>(
          id_.value(), names_.value(), projections_.value(), source_.value());
    }
  };

  folly::dynamic serialize() const override;

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);
};

using ProjectNodePtr = std::shared_ptr<const ProjectNode>;

/// Variant of ProjectNode that computes projections in
/// parallel. The exprs are given in groups, so that all exprs in
/// one group run together and all groups run in parallel. If lazies
/// are loaded, each lazy must be loaded by exactly one group. If
/// there are identity projections in the groups, possible lazies
/// are loaded as part of processing the group. One can additionally
/// specify 'noLoadIdentities' which are identity projected through
/// without loading. This last set must be disjoint from all columns
/// accessed by the exprs. The output type has 'names' first and
/// then 'noLoadIdentities'. The ith name corresponds to the ith
/// expr when exprs is flattened. Inherits core::ProjectNode in order to reuse
/// the summary functions.
class ParallelProjectNode : public core::AbstractProjectNode {
 public:
  ParallelProjectNode(
      const core::PlanNodeId& id,
      std::vector<std::string> names,
      std::vector<std::vector<core::TypedExprPtr>> exprGroups,
      std::vector<std::string> noLoadIdentities,
      core::PlanNodePtr input);

  std::string_view name() const override {
    return "ParallelProject";
  }

  const std::vector<std::string>& exprNames() const {
    return exprNames_;
  }

  const std::vector<std::vector<core::TypedExprPtr>>& exprGroups() const {
    return exprGroups_;
  }

  const std::vector<std::string> noLoadIdentities() const {
    return noLoadIdentities_;
  }

  folly::dynamic serialize() const override;

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<std::string> exprNames_;
  const std::vector<std::vector<core::TypedExprPtr>> exprGroups_;
  const std::vector<std::string> noLoadIdentities_;
};

/// Variant of project node that contains only field accesses and dereferences,
/// and does not materialize the input columns.  Used to split subfields of
/// struct columns for later parallel processing.
class LazyDereferenceNode : public core::ProjectNode {
 public:
  LazyDereferenceNode(
      const PlanNodeId& id,
      std::vector<std::string> names,
      std::vector<TypedExprPtr> projections,
      PlanNodePtr source)
      : ProjectNode(
            id,
            std::move(names),
            std::move(projections),
            std::move(source)) {}

  std::string_view name() const override {
    return "LazyDereference";
  }

  static PlanNodePtr create(const folly::dynamic& obj, void* context);
};

using ParallelProjectNodePtr = std::shared_ptr<const ParallelProjectNode>;

class TableScanNode : public PlanNode {
 public:
  TableScanNode(
      const PlanNodeId& id,
      RowTypePtr outputType,
      const connector::ConnectorTableHandlePtr& tableHandle,
      const connector::ColumnHandleMap& assignments)
      : PlanNode(id),
        outputType_(std::move(outputType)),
        tableHandle_(tableHandle),
        assignments_(assignments) {}

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const TableScanNode& other) {
      id_ = other.id();
      outputType_ = other.outputType();
      tableHandle_ = other.tableHandle();
      assignments_ = other.assignments();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    Builder& tableHandle(connector::ConnectorTableHandlePtr tableHandle) {
      tableHandle_ = std::move(tableHandle);
      return *this;
    }

    Builder& assignments(connector::ColumnHandleMap assignments) {
      assignments_ = std::move(assignments);
      return *this;
    }

    std::shared_ptr<TableScanNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "TableScanNode id is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "TableScanNode outputType is not set");
      VELOX_USER_CHECK(
          tableHandle_.has_value(), "TableScanNode tableHandle is not set");
      VELOX_USER_CHECK(
          assignments_.has_value(), "TableScanNode assignments is not set");

      return std::make_shared<TableScanNode>(
          id_.value(),
          outputType_.value(),
          tableHandle_.value(),
          assignments_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<RowTypePtr> outputType_;
    std::optional<connector::ConnectorTableHandlePtr> tableHandle_;
    std::optional<connector::ColumnHandleMap> assignments_;
  };

  bool supportsBarrier() const override {
    return true;
  }

  const std::vector<PlanNodePtr>& sources() const override;

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  bool requiresSplits() const override {
    return true;
  }

  const connector::ConnectorTableHandlePtr& tableHandle() const {
    return tableHandle_;
  }

  const connector::ColumnHandleMap& assignments() const {
    return assignments_;
  }

  std::string_view name() const override {
    return "TableScan";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  void addSummaryDetails(
      const std::string& indentation,
      const PlanSummaryOptions& options,
      std::stringstream& stream) const override;

  const RowTypePtr outputType_;
  const connector::ConnectorTableHandlePtr tableHandle_;
  const connector::ColumnHandleMap assignments_;
};

using TableScanNodePtr = std::shared_ptr<const TableScanNode>;

class AggregationNode : public PlanNode {
 public:
  enum class Step {
    // raw input in - partial result out
    kPartial,
    // partial result in - final result out
    kFinal,
    // partial result in - partial result out
    kIntermediate,
    // raw input in - final result out
    kSingle
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(Step);

  /// Aggregate function call.
  struct Aggregate {
    /// Function name and input column names.
    CallTypedExprPtr call;

    /// Raw input types used to properly identify aggregate function. These
    /// might be different from the input types specified in 'call' when
    /// aggregation step is kIntermediate or kFinal.
    std::vector<TypePtr> rawInputTypes;

    /// Optional name of input column to use as a mask. Column type must be
    /// BOOLEAN.
    FieldAccessTypedExprPtr mask{};

    /// Optional list of input columns to sort by before applying aggregate
    /// function.
    std::vector<FieldAccessTypedExprPtr> sortingKeys{};

    /// A list of sorting orders that goes together with 'sortingKeys'.
    std::vector<SortOrder> sortingOrders{};

    /// Boolean indicating whether inputs must be de-duplicated before
    /// aggregating.
    bool distinct{false};

    folly::dynamic serialize() const;

    static Aggregate deserialize(const folly::dynamic& obj, void* context);
  };

  AggregationNode(
      const PlanNodeId& id,
      Step step,
      const std::vector<FieldAccessTypedExprPtr>& groupingKeys,
      const std::vector<FieldAccessTypedExprPtr>& preGroupedKeys,
      const std::vector<std::string>& aggregateNames,
      const std::vector<Aggregate>& aggregates,
      bool ignoreNullKeys,
      bool noGroupsSpanBatches,
      std::optional<bool> mayRetainInput,
      PlanNodePtr source);

  AggregationNode(
      const PlanNodeId& id,
      Step step,
      const std::vector<FieldAccessTypedExprPtr>& groupingKeys,
      const std::vector<FieldAccessTypedExprPtr>& preGroupedKeys,
      const std::vector<std::string>& aggregateNames,
      const std::vector<Aggregate>& aggregates,
      bool ignoreNullKeys,
      bool noGroupsSpanBatches,
      PlanNodePtr source)
      : AggregationNode(
            id,
            step,
            groupingKeys,
            preGroupedKeys,
            aggregateNames,
            aggregates,
            ignoreNullKeys,
            noGroupsSpanBatches,
            /*mayRetainInput=*/std::nullopt,
            source) {}

  /// @param globalGroupingSets Group IDs of the global grouping sets produced
  /// by the preceding GroupId node
  /// @param groupId Group ID key produced by the preceding GroupId node. Must
  /// be set if globalGroupingSets is not empty. Must not be set otherwise. Must
  /// be one of the groupingKeys.

  /// GlobalGroupingSets and groupId trigger special handling when the input
  /// data set is empty (no rows). In that case, aggregation generates a single
  /// row with the default global aggregate value per global grouping set.
  AggregationNode(
      const PlanNodeId& id,
      Step step,
      const std::vector<FieldAccessTypedExprPtr>& groupingKeys,
      const std::vector<FieldAccessTypedExprPtr>& preGroupedKeys,
      const std::vector<std::string>& aggregateNames,
      const std::vector<Aggregate>& aggregates,
      const std::vector<vector_size_t>& globalGroupingSets,
      const std::optional<FieldAccessTypedExprPtr>& groupId,
      bool ignoreNullKeys,
      bool noGroupsSpanBatches,
      std::optional<bool> mayRetainInput,
      PlanNodePtr source);

  AggregationNode(
      const PlanNodeId& id,
      Step step,
      const std::vector<FieldAccessTypedExprPtr>& groupingKeys,
      const std::vector<FieldAccessTypedExprPtr>& preGroupedKeys,
      const std::vector<std::string>& aggregateNames,
      const std::vector<Aggregate>& aggregates,
      const std::vector<vector_size_t>& globalGroupingSets,
      const std::optional<FieldAccessTypedExprPtr>& groupId,
      bool ignoreNullKeys,
      bool noGroupsSpanBatches,
      PlanNodePtr source)
      : AggregationNode(
            id,
            step,
            groupingKeys,
            preGroupedKeys,
            aggregateNames,
            aggregates,
            globalGroupingSets,
            groupId,
            ignoreNullKeys,
            noGroupsSpanBatches,
            /*mayRetainInput=*/std::nullopt,
            source) {}

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const AggregationNode& other) {
      id_ = other.id();
      step_ = other.step();
      groupingKeys_ = other.groupingKeys();
      preGroupedKeys_ = other.preGroupedKeys();
      aggregateNames_ = other.aggregateNames();
      aggregates_ = other.aggregates();
      globalGroupingSets_ = other.globalGroupingSets();
      groupId_ = other.groupId();
      ignoreNullKeys_ = other.ignoreNullKeys();
      noGroupsSpanBatches_ = other.noGroupsSpanBatches();
      mayRetainInput_ = other.mayRetainInput();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& step(Step step) {
      step_ = step;
      return *this;
    }

    Builder& groupingKeys(std::vector<FieldAccessTypedExprPtr> groupingKeys) {
      groupingKeys_ = std::move(groupingKeys);
      return *this;
    }

    Builder& preGroupedKeys(
        std::vector<FieldAccessTypedExprPtr> preGroupedKeys) {
      preGroupedKeys_ = std::move(preGroupedKeys);
      return *this;
    }

    Builder& aggregateNames(std::vector<std::string> aggregateNames) {
      aggregateNames_ = std::move(aggregateNames);
      return *this;
    }

    Builder& aggregates(std::vector<Aggregate> aggregates) {
      aggregates_ = std::move(aggregates);
      return *this;
    }

    Builder& globalGroupingSets(std::vector<vector_size_t> globalGroupingSets) {
      globalGroupingSets_ = std::move(globalGroupingSets);
      return *this;
    }

    Builder& groupId(std::optional<FieldAccessTypedExprPtr> groupId) {
      groupId_ = std::move(groupId);
      return *this;
    }

    Builder& ignoreNullKeys(bool ignoreNullKeys) {
      ignoreNullKeys_ = ignoreNullKeys;
      return *this;
    }

    Builder& noGroupsSpanBatches(bool noGroupsSpanBatches) {
      noGroupsSpanBatches_ = noGroupsSpanBatches;
      return *this;
    }

    Builder& mayRetainInput(std::optional<bool> mayRetainInput) {
      mayRetainInput_ = mayRetainInput;
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<AggregationNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "AggregationNode id is not set");
      VELOX_USER_CHECK(step_.has_value(), "AggregationNode step is not set");
      VELOX_USER_CHECK(
          groupingKeys_.has_value(), "AggregationNode groupingKeys is not set");
      VELOX_USER_CHECK(
          preGroupedKeys_.has_value(),
          "AggregationNode preGroupedKeys is not set");
      VELOX_USER_CHECK(
          aggregateNames_.has_value(),
          "AggregationNode aggregateNames is not set");
      VELOX_USER_CHECK(
          aggregates_.has_value(), "AggregationNode aggregates is not set");
      VELOX_USER_CHECK(
          ignoreNullKeys_.has_value(),
          "AggregationNode ignoreNullKeys is not set");
      VELOX_USER_CHECK(
          source_.has_value(), "AggregationNode source is not set");

      return std::make_shared<AggregationNode>(
          id_.value(),
          step_.value(),
          groupingKeys_.value(),
          preGroupedKeys_.value(),
          aggregateNames_.value(),
          aggregates_.value(),
          globalGroupingSets_,
          groupId_,
          ignoreNullKeys_.value(),
          noGroupsSpanBatches_,
          mayRetainInput_,
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<Step> step_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> groupingKeys_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> preGroupedKeys_;
    std::optional<std::vector<std::string>> aggregateNames_;
    std::optional<std::vector<Aggregate>> aggregates_;
    std::vector<vector_size_t> globalGroupingSets_ = kDefaultGlobalGroupingSets;
    std::optional<FieldAccessTypedExprPtr> groupId_ = kDefaultGroupId;
    std::optional<bool> ignoreNullKeys_;
    bool noGroupsSpanBatches_{false};
    std::optional<bool> mayRetainInput_;
    std::optional<PlanNodePtr> source_;
  };

  bool supportsBarrier() const override {
    return true;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  Step step() const {
    return step_;
  }

  const std::vector<FieldAccessTypedExprPtr>& groupingKeys() const {
    return groupingKeys_;
  }

  const std::vector<FieldAccessTypedExprPtr>& preGroupedKeys() const {
    return preGroupedKeys_;
  }

  bool isPreGrouped() const {
    return !preGroupedKeys_.empty() &&
        std::equal(
            preGroupedKeys_.cbegin(),
            preGroupedKeys_.cend(),
            groupingKeys_.cbegin(),
            groupingKeys_.cend(),
            [](const FieldAccessTypedExprPtr& x,
               const FieldAccessTypedExprPtr& y) -> bool {
              return (*x == *y);
            });
  }

  const std::vector<std::string>& aggregateNames() const {
    return aggregateNames_;
  }

  const std::vector<Aggregate>& aggregates() const {
    return aggregates_;
  }

  bool ignoreNullKeys() const {
    return ignoreNullKeys_;
  }

  const std::vector<vector_size_t>& globalGroupingSets() const {
    return globalGroupingSets_;
  }

  const std::optional<FieldAccessTypedExprPtr>& groupId() const {
    return groupId_;
  }

  /// When true, indicates that for streaming aggregation, no sort group spans
  /// across input batches. Each input batch contains complete data for its
  /// groups - no group will appear in any subsequent input batch. This allows
  /// the streaming aggregation operator to immediately produce the aggregation
  /// result for all the groups in each input batch.
  bool noGroupsSpanBatches() const {
    return noGroupsSpanBatches_;
  }

  /// Whether an accumulator is allowed to hold a reference to the input vector
  /// instead of copying the value out of it. If not set, defaults to
  /// noGroupsSpanBatches(). This only lifts the operator-level restriction; an
  /// individual aggregate still opts out when it is sorted or distinct, when
  /// the step is not raw input, or when the function does not support clustered
  /// input.
  ///
  /// Under noGroupsSpanBatches() the reference is dropped as soon as the
  /// group's output is produced, which bounds the retention. Setting this to
  /// true without it means a group pins the whole base vector of every batch
  /// that fed it until extractValues() runs, and nothing bounds that:
  /// RowContainer::estimateRowSize() does not measure those bytes, so the
  /// operator's byte-based output trigger never fires on them. Set it only
  /// after measuring the retained footprint for the specific plan and input
  /// shape. It trades memory for CPU and does not affect results.
  const std::optional<bool>& mayRetainInput() const {
    return mayRetainInput_;
  }

  std::string_view name() const override {
    return "Aggregation";
  }

  bool canSpill(const QueryConfig& queryConfig) const override;

  bool isFinal() const {
    return step_ == Step::kFinal;
  }

  bool isSingle() const {
    return step_ == Step::kSingle;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  static const std::vector<vector_size_t> kDefaultGlobalGroupingSets;
  static const std::optional<FieldAccessTypedExprPtr> kDefaultGroupId;

  void addDetails(std::stringstream& stream) const override;

  void addSummaryDetails(
      const std::string& indentation,
      const PlanSummaryOptions& options,
      std::stringstream& stream) const override;

  const Step step_;
  const std::vector<FieldAccessTypedExprPtr> groupingKeys_;
  const std::vector<FieldAccessTypedExprPtr> preGroupedKeys_;
  const std::vector<std::string> aggregateNames_;
  const std::vector<Aggregate> aggregates_;
  const bool ignoreNullKeys_;

  const std::optional<FieldAccessTypedExprPtr> groupId_;
  const std::vector<vector_size_t> globalGroupingSets_;

  // When true, indicates that for streaming aggregation, no sort group spans
  // across input batches. Each input batch contains complete data for its
  // groups - no group will appear in any subsequent input batch. This allows
  // the streaming aggregation operator to immediately produce the aggregation
  // result for all the groups in each input batch.
  const bool noGroupsSpanBatches_;

  // Whether accumulators may retain a reference to the input vector. Unset
  // means follow noGroupsSpanBatches_. See mayRetainInput().
  const std::optional<bool> mayRetainInput_;

  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

using AggregationNodePtr = std::shared_ptr<const AggregationNode>;

inline std::ostream& operator<<(
    std::ostream& out,
    const AggregationNode::Step& step) {
  return out << AggregationNode::toName(step);
}

/// Specify the column stats collection by aggregation. This is used by table
/// writer plan nodes.
struct ColumnStatsSpec : public ISerializable {
  /// Grouping keys of the aggregation. It is set to partitioning keys for the
  /// partitioned table. It is empty for unpartitioned table.
  std::vector<FieldAccessTypedExprPtr> groupingKeys;

  /// Step of the aggregation. Specifies the stage of multi-step aggregation
  /// processing for column statistics collection:
  /// - kSingle: used by TableWrite to complete aggregation in one step when no
  ///   multi-stage processing needed.
  /// - kPartial: used by TableWrite for the first stage of multi-step
  ///   aggregation, produces intermediate results that need further processing
  ///   (used in distributed scenarios)
  /// - kIntermediate: used by TableWriteMerge in middle stage that processes
  ///   partial results and produces more refined intermediate results for
  ///   further aggregation
  /// - kFinal: used by TableWriteMerge Final stage that processes intermediate
  ///   results to produce the complete aggregated statistics.
  AggregationNode::Step aggregationStep{AggregationNode::Step::kSingle};

  /// Names of the aggregations.
  std::vector<std::string> aggregateNames;

  /// Aggregations.
  std::vector<AggregationNode::Aggregate> aggregates;

  ColumnStatsSpec(
      std::vector<FieldAccessTypedExprPtr> _groupingKeys,
      AggregationNode::Step _aggregationStep,
      std::vector<std::string> _aggregateNames,
      std::vector<AggregationNode::Aggregate> _aggregates)
      : groupingKeys(std::move(_groupingKeys)),
        aggregationStep(_aggregationStep),
        aggregateNames(std::move(_aggregateNames)),
        aggregates(std::move(_aggregates)) {
    VELOX_CHECK(!aggregates.empty());
    VELOX_CHECK_EQ(aggregates.size(), aggregateNames.size());
  }

  /// Returns the output row type that will be produced by this column stats
  /// spec. The output type is determined by the grouping keys and aggregate
  /// functions specified in the object.
  RowTypePtr outputType() const;

  folly::dynamic serialize() const override;

  static ColumnStatsSpec create(const folly::dynamic& obj, void* context);
};

/// Writes input rows to a table via a connector-specific DataSink and
/// optionally collects per-column statistics (count, min, max,
/// approx_distinct) using an embedded ColumnStatsCollector.
///
/// Two output modes depending on outputType:
///
/// 1. Single-column BIGINT (Spark/Gluten): output is a single row count.
///    No stats, no fragments, no commit context. Used when columnStatsSpec
///    is not set.
///
/// 2. Multiplexed format (Prestissimo, see TableWriteTraits):
///   Channel 0 (rows):      row count or NULL
///   Channel 1 (fragments): file fragment data or NULL
///   Channel 2 (context):   commit context JSON (always present)
///   Channel 3+ (stats):    aggregated statistics columns (if configured)
///
///   Each operator instance (one per driver) produces three kinds of rows:
///     - Statistics rows: rows=NULL, fragments=NULL, stats populated.
///       One row per partition (or one row for unpartitioned tables).
///     - Fragment rows:   rows=NULL, fragments=non-NULL, stats=NULL.
///       One row per output file.
///     - Summary row:     rows=totalCount, fragments=NULL, stats=NULL.
///       One per driver, emitted last.
///
///   The context column (channel 2) is a JSON object. See
///   TableWriteTraits for field names (taskId, lifespan,
///   pageSinkCommitStrategy, lastPage). All rows carry context; the
///   summary row has lastPage=true.
///
///   When columnStatsSpec is set, the aggregation step controls output types:
///     - kSingle:  produces final statistics values (single-driver, no merge).
///     - kPartial: produces intermediate aggregation state (requires a
///                 downstream TableWriteMergeNode to finalize).
///
/// Typical plan topologies (data flows left to right):
///
///   Single-node, single-driver:
///     Input → TableWrite(kSingle)
///
///   Single-node, multi-driver:
///     Input → TableWrite(kPartial) → LocalGather → TableWriteMerge(kFinal)
///
///   Multi-node, multi-driver:
///     Worker:      Input → TableWrite(kPartial) → LocalGather
///                    → TableWriteMerge(kIntermediate) → PartitionedOutput
///     Coordinator: Exchange → TableWriteMerge(kFinal)
///     In Prestissimo, the coordinator uses Presto's Java
///     TableFinishOperator instead of TableWriteMerge.
class TableWriteNode : public PlanNode {
 public:
  /// @param id Plan node ID.
  /// @param columns Subset of source output columns to write, potentially
  /// reordered. The names in this type must match columns in the source
  /// output (used to build the input-to-output column mapping).
  /// @param columnNames Target table column names for the written data.
  /// Aligned 1:1 with 'columns'. May differ from 'columns' names when the
  /// query renames columns (e.g. source has "expr_0" but table column is
  /// "key"). The DataSink receives data using these names.
  /// @param columnStatsSpec Optional specification for column statistics
  /// collection. When set, the operator collects per-column aggregates
  /// (count, min, max, approx_distinct) alongside the write. Restrictions:
  ///   - aggregation step must be kSingle or kPartial.
  ///   - grouping keys must be a subset of 'columns' (partition columns).
  ///   - grouping keys must not contain duplicates.
  /// @param insertTableHandle Connector-specific handle identifying the
  /// target table and write operation. Its notNullColumns() must be a subset
  /// of 'columnNames'.
  /// @param hasPartitioningScheme Whether a partitioning scheme is configured
  /// for shuffles. Controls which query config determines the number of
  /// writer operator instances: 'task_partitioned_writer_count' if true,
  /// 'task_writer_count' if false.
  /// @param outputType Output row type. For Prestissimo, must match
  /// TableWriteTraits::outputType(columnStatsSpec). For Spark/Gluten, a
  /// single-column BIGINT type with no columnStatsSpec.
  /// @param commitStrategy Commit strategy for the write operation.
  /// @param source Input plan node providing rows to write.
  TableWriteNode(
      const PlanNodeId& id,
      const RowTypePtr& columns,
      const std::vector<std::string>& columnNames,
      std::optional<ColumnStatsSpec> columnStatsSpec,
      std::shared_ptr<const InsertTableHandle> insertTableHandle,
      bool hasPartitioningScheme,
      RowTypePtr outputType,
      connector::CommitStrategy commitStrategy,
      const PlanNodePtr& source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const TableWriteNode& other) {
      id_ = other.id();
      columns_ = other.columns();
      columnNames_ = other.columnNames();
      columnStatsSpec_ = other.columnStatsSpec();
      insertTableHandle_ = other.insertTableHandle();
      hasPartitioningScheme_ = other.hasPartitioningScheme();
      outputType_ = other.outputType();
      commitStrategy_ = other.commitStrategy();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& columns(RowTypePtr columns) {
      columns_ = std::move(columns);
      return *this;
    }

    Builder& columnNames(std::vector<std::string> columnNames) {
      columnNames_ = std::move(columnNames);
      return *this;
    }

    Builder& columnStatsSpec(std::optional<ColumnStatsSpec> columnStatsSpec) {
      columnStatsSpec_ = std::move(columnStatsSpec);
      return *this;
    }

    Builder& insertTableHandle(
        std::shared_ptr<InsertTableHandle> insertTableHandle) {
      insertTableHandle_ = std::move(insertTableHandle);
      return *this;
    }

    Builder& hasPartitioningScheme(bool hasPartitioningScheme) {
      hasPartitioningScheme_ = hasPartitioningScheme;
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    Builder& commitStrategy(connector::CommitStrategy commitStrategy) {
      commitStrategy_ = commitStrategy;
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<TableWriteNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "TableWriteNode id is not set");
      VELOX_USER_CHECK(
          columns_.has_value(), "TableWriteNode columns is not set");
      VELOX_USER_CHECK(
          columnNames_.has_value(), "TableWriteNode columnNames is not set");
      VELOX_USER_CHECK(
          insertTableHandle_.has_value(),
          "TableWriteNode insertTableHandle is not set");
      VELOX_USER_CHECK(
          hasPartitioningScheme_.has_value(),
          "TableWriteNode hasPartitioningScheme is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "TableWriteNode outputType is not set");
      VELOX_USER_CHECK(
          commitStrategy_.has_value(),
          "TableWriteNode commitStrategy is not set");
      VELOX_USER_CHECK(source_.has_value(), "TableWriteNode source is not set");

      return std::make_shared<TableWriteNode>(
          id_.value(),
          columns_.value(),
          columnNames_.value(),
          columnStatsSpec_,
          insertTableHandle_.value(),
          hasPartitioningScheme_.value(),
          outputType_.value(),
          commitStrategy_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<RowTypePtr> columns_;
    std::optional<std::vector<std::string>> columnNames_;
    std::optional<ColumnStatsSpec> columnStatsSpec_;
    std::optional<std::shared_ptr<const InsertTableHandle>> insertTableHandle_;
    std::optional<bool> hasPartitioningScheme_;
    std::optional<RowTypePtr> outputType_;
    std::optional<connector::CommitStrategy> commitStrategy_;
    std::optional<PlanNodePtr> source_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  /// The subset of columns in the output of the source node, potentially in
  /// different order, to write to the table.
  const RowTypePtr& columns() const {
    return columns_;
  }

  /// Column names to use when writing the table. This vector is aligned
  /// with 'columns' vector.
  const std::vector<std::string>& columnNames() const {
    return columnNames_;
  }

  const std::shared_ptr<const InsertTableHandle>& insertTableHandle() const {
    return insertTableHandle_;
  }

  /// Indicates if this table write plan node has specified partitioning
  /// scheme for remote and local shuffles. If true, the task creates a
  /// number of table write operators based on the query config
  /// 'task_partitioned_writer_count', otherwise based on 'task_writer_count'.
  bool hasPartitioningScheme() const {
    return hasPartitioningScheme_;
  }

  connector::CommitStrategy commitStrategy() const {
    return commitStrategy_;
  }

  bool hasColumnStatsSpec() const {
    return columnStatsSpec_.has_value();
  }

  const std::optional<ColumnStatsSpec>& columnStatsSpec() const {
    return columnStatsSpec_;
  }

  bool requiresSingleThread() const override {
    return !insertTableHandle_->connectorInsertTableHandle()
                ->supportsMultiThreading();
  }

  bool canSpill(const QueryConfig& queryConfig) const override {
    return queryConfig.writerSpillEnabled();
  }

  std::string_view name() const override {
    return "TableWrite";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr columns_;
  const std::vector<std::string> columnNames_;
  const std::optional<ColumnStatsSpec> columnStatsSpec_;
  const std::shared_ptr<const InsertTableHandle> insertTableHandle_;
  const bool hasPartitioningScheme_;
  const RowTypePtr outputType_;
  const connector::CommitStrategy commitStrategy_;
};

using TableWriteNodePtr = std::shared_ptr<const TableWriteNode>;

/// Merges output from multiple TableWrite operators. Collects fragments,
/// accumulates row counts, and aggregates column statistics using an
/// embedded ColumnStatsCollector.
///
/// Input rows are classified per-row using TableWriteTraits::isStatisticsRow
/// (see TableWriteTraits). Input batches may contain a mix of statistics and
/// data rows (e.g. when receiving batched output from an exchange):
///   - Statistics rows (rows=NULL, fragments=NULL): routed to the stats
///     collector for aggregation.
///   - Data rows (rows or fragments non-NULL): row counts are accumulated,
///     fragments are buffered, and commit context is validated for
///     consistency (all inputs must share the same commit strategy;
///     taskId may differ in cross-worker merge).
///
/// Output follows the same three-phase protocol as TableWriteNode:
///   1. Fragment rows (emitted first, to free memory).
///   2. Aggregated statistics rows from the stats collector.
///   3. Summary row with total row count and lastPage=true.
///
/// The aggregation step in ColumnStatsSpec must be kIntermediate or kFinal:
///   - kIntermediate: reads partial state, produces partial state (for
///     further merging downstream).
///   - kFinal: reads partial state, produces final scalar values.
///
/// Supports both single-task multi-driver merge (via LocalGather) and
/// cross-task merge (via Exchange from multiple workers).
class TableWriteMergeNode : public PlanNode {
 public:
  /// @param id Plan node ID.
  /// @param columnStatsSpec Optional specification for column statistics
  /// aggregation. Restrictions:
  ///   - aggregation step must be kIntermediate or kFinal.
  ///   - grouping keys must be present in source output type.
  ///   - grouping keys must not contain duplicates.
  /// @param outputType Output row type. Column names may differ from
  /// TableWriteTraits defaults (e.g. Prestissimo appends node ID suffixes).
  /// Types must match TableWriteTraits::outputType(columnStatsSpec).
  /// @param source Input plan node, typically a LocalGather over
  /// TableWriteNode(s).
  TableWriteMergeNode(
      const PlanNodeId& id,
      RowTypePtr outputType,
      std::optional<ColumnStatsSpec> columnStatsSpec,
      PlanNodePtr source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const TableWriteMergeNode& other) {
      id_ = other.id();
      outputType_ = other.outputType();
      columnStatsSpec_ = other.columnStatsSpec();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    Builder& columnStatsSpec(std::optional<ColumnStatsSpec> columnStatsSpec) {
      columnStatsSpec_ = std::move(columnStatsSpec);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<TableWriteMergeNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "TableWriteMergeNode id is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "TableWriteMergeNode outputType is not set");
      VELOX_USER_CHECK(
          source_.has_value(), "TableWriteMergeNode source is not set");

      return std::make_shared<TableWriteMergeNode>(
          id_.value(), outputType_.value(), columnStatsSpec_, source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<RowTypePtr> outputType_;
    std::optional<ColumnStatsSpec> columnStatsSpec_;
    std::optional<PlanNodePtr> source_;
  };

  /// Returns true of this table write merge plan node has configured column
  /// statistics collection.
  bool hasColumnStatsSpec() const {
    return columnStatsSpec_.has_value();
  }

  /// Optional spec for column statistics collection.
  const std::optional<ColumnStatsSpec>& columnStatsSpec() const {
    return columnStatsSpec_;
  }

  bool requiresSingleThread() const override {
    return true;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  std::string_view name() const override {
    return "TableWriteMerge";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::optional<ColumnStatsSpec> columnStatsSpec_;
  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

using TableWriteMergeNodePtr = std::shared_ptr<const TableWriteMergeNode>;

/// For each input row, generates N rows with M columns according to
/// specified 'projections'. 'projections' is an N x M matrix of expressions:
/// a vector of N rows each having M columns. Each expression is either a
/// column reference or a constant. Both null and non-null constants are
/// allowed. 'names' is a list of M new column names. The semantic of this
/// operator matches Spark.
class ExpandNode : public PlanNode {
 public:
  ExpandNode(
      PlanNodeId id,
      std::vector<std::vector<TypedExprPtr>> projections,
      std::vector<std::string> names,
      PlanNodePtr source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const ExpandNode& other) {
      id_ = other.id();
      projections_ = other.projections();
      names_ = other.names();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& projections(std::vector<std::vector<TypedExprPtr>> projections) {
      projections_ = std::move(projections);
      return *this;
    }

    Builder& names(std::vector<std::string> names) {
      names_ = std::move(names);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<ExpandNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "ExpandNode id is not set");
      VELOX_USER_CHECK(
          projections_.has_value(), "ExpandNode projections is not set");
      VELOX_USER_CHECK(names_.has_value(), "ExpandNode names is not set");
      VELOX_USER_CHECK(source_.has_value(), "ExpandNode source is not set");

      return std::make_shared<ExpandNode>(
          id_.value(), projections_.value(), names_.value(), source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<std::vector<TypedExprPtr>>> projections_;
    std::optional<std::vector<std::string>> names_;
    std::optional<PlanNodePtr> source_;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const RowTypePtr& inputType() const {
    return sources_[0]->outputType();
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const std::vector<std::vector<TypedExprPtr>>& projections() const {
    return projections_;
  }

  const std::vector<std::string>& names() const {
    return outputType_->names();
  }

  std::string_view name() const override {
    return "Expand";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr outputType_;
  const std::vector<std::vector<TypedExprPtr>> projections_;
};

using ExpandNodePtr = std::shared_ptr<const ExpandNode>;

/// Plan node used to implement aggregations over grouping sets. Duplicates
/// the aggregation input for each set of grouping keys. The output contains
/// one column for each grouping key, followed by aggregation inputs, followed
/// by a column containing grouping set ID. For a given grouping set, a subset
/// of the grouping key columns present in the set are populated with values.
/// The rest of the grouping key columns are filled in with nulls.
class GroupIdNode : public PlanNode {
 public:
  struct GroupingKeyInfo {
    // The name to use in the output.
    std::string output;
    // The input field.
    FieldAccessTypedExprPtr input;

    folly::dynamic serialize() const;
  };

  /// @param id Plan node ID.
  /// @param groupingSets A list of grouping key sets. Grouping keys within
  /// the set must be unique, but grouping keys across sets may repeat. Note:
  /// groupingSets are specified using output column names.
  /// @param groupingKeyInfos The names and order of the grouping keys in the
  /// output.
  /// @param aggregationInputs Columns that contain inputs to the aggregate
  /// functions.
  /// @param groupIdName Name of the column that will contain the grouping set
  /// ID (a zero based integer).
  /// @param source Input plan node.
  GroupIdNode(
      PlanNodeId id,
      std::vector<std::vector<std::string>> groupingSets,
      std::vector<GroupingKeyInfo> groupingKeyInfos,
      std::vector<FieldAccessTypedExprPtr> aggregationInputs,
      std::string groupIdName,
      PlanNodePtr source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const GroupIdNode& other) {
      id_ = other.id();
      groupingSets_ = other.groupingSets();
      groupingKeyInfos_ = other.groupingKeyInfos();
      aggregationInputs_ = other.aggregationInputs();
      groupIdName_ = other.groupIdName();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& groupingSets(std::vector<std::vector<std::string>> groupingSets) {
      groupingSets_ = std::move(groupingSets);
      return *this;
    }

    Builder& groupingKeyInfos(std::vector<GroupingKeyInfo> groupingKeyInfos) {
      groupingKeyInfos_ = std::move(groupingKeyInfos);
      return *this;
    }

    Builder& aggregationInputs(
        std::vector<FieldAccessTypedExprPtr> aggregationInputs) {
      aggregationInputs_ = std::move(aggregationInputs);
      return *this;
    }

    Builder& groupIdName(std::string groupIdName) {
      groupIdName_ = std::move(groupIdName);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<GroupIdNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "GroupIdNode id is not set");
      VELOX_USER_CHECK(
          groupingSets_.has_value(), "GroupIdNode groupingSets is not set");
      VELOX_USER_CHECK(
          groupingKeyInfos_.has_value(),
          "GroupIdNode groupingKeyInfos is not set");
      VELOX_USER_CHECK(
          aggregationInputs_.has_value(),
          "GroupIdNode aggregationInputs is not set");
      VELOX_USER_CHECK(
          groupIdName_.has_value(), "GroupIdNode groupIdName is not set");
      VELOX_USER_CHECK(source_.has_value(), "GroupIdNode source is not set");

      return std::make_shared<GroupIdNode>(
          id_.value(),
          groupingSets_.value(),
          groupingKeyInfos_.value(),
          aggregationInputs_.value(),
          groupIdName_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<std::vector<std::string>>> groupingSets_;
    std::optional<std::vector<GroupingKeyInfo>> groupingKeyInfos_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> aggregationInputs_;
    std::optional<std::string> groupIdName_;
    std::optional<PlanNodePtr> source_;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const std::vector<std::vector<std::string>>& groupingSets() const {
    return groupingSets_;
  }

  const std::vector<GroupingKeyInfo>& groupingKeyInfos() const {
    return groupingKeyInfos_;
  }

  const std::vector<FieldAccessTypedExprPtr>& aggregationInputs() const {
    return aggregationInputs_;
  }

  const std::string& groupIdName() const {
    return groupIdName_;
  }

  int32_t numGroupingKeys() const {
    return outputType_->size() - aggregationInputs_.size() - 1;
  }

  std::string_view name() const override {
    return "GroupId";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr outputType_;

  // Specifies groupingSets with output column names.
  // This allows for the case when a single input column could map
  // to multiple output columns which are used in separate grouping sets.
  const std::vector<std::vector<std::string>> groupingSets_;

  const std::vector<GroupingKeyInfo> groupingKeyInfos_;
  const std::vector<FieldAccessTypedExprPtr> aggregationInputs_;
  const std::string groupIdName_;
};

using GroupIdNodePtr = std::shared_ptr<const GroupIdNode>;

class ExchangeNode : public PlanNode {
 public:
  ExchangeNode(
      const PlanNodeId& id,
      RowTypePtr type,
      std::string serdeKind,
      std::string transportKind)
      : PlanNode(id),
        outputType_(std::move(type)),
        serdeKind_(std::move(serdeKind)),
        transportKind_(std::move(transportKind)) {}

  /// Backward-compatible constructor without an explicit transport; defaults
  /// to the in-memory transport. Prefer the constructor with an explicit
  /// transport. This default does not extend to Builder: Builder::build()
  /// requires transportKind to be set explicitly, the same as it requires id,
  /// outputType and serdeKind.
  ExchangeNode(const PlanNodeId& id, RowTypePtr type, std::string serdeKind)
      : ExchangeNode(
            id,
            std::move(type),
            std::move(serdeKind),
            std::string{TransportKind::kInMemory}) {}

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const ExchangeNode& other) {
      id_ = other.id();
      outputType_ = other.outputType();
      serdeKind_ = other.serdeKind();
      transportKind_ = other.transportKind();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    Builder& serdeKind(std::string serdeKind) {
      serdeKind_ = std::move(serdeKind);
      return *this;
    }

    Builder& transportKind(std::string transportKind) {
      transportKind_ = std::move(transportKind);
      return *this;
    }

    std::shared_ptr<ExchangeNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "ExchangeNode id is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "ExchangeNode outputType is not set");
      VELOX_USER_CHECK(
          serdeKind_.has_value(), "ExchangeNode serdeKind is not set");
      VELOX_USER_CHECK(
          transportKind_.has_value(), "ExchangeNode transportKind is not set");

      return std::make_shared<ExchangeNode>(
          id_.value(),
          outputType_.value(),
          serdeKind_.value(),
          transportKind_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<RowTypePtr> outputType_;
    std::optional<std::string> serdeKind_;
    std::optional<std::string> transportKind_;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override;

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  bool requiresExchangeClient() const override {
    return true;
  }

  bool requiresSplits() const override {
    return true;
  }

  std::string_view name() const override {
    return "Exchange";
  }

  const std::string& serdeKind() const {
    return serdeKind_;
  }

  /// Transport this node's input is received over; see TransportKind. The
  /// runtime resolves the matching exchange client and exchange operator from
  /// ExchangeTransportRegistry.
  const std::string& transportKind() const {
    return transportKind_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const RowTypePtr outputType_;
  const std::string serdeKind_;
  const std::string transportKind_;
};

using ExchangeNodePtr = std::shared_ptr<const ExchangeNode>;

class MergeExchangeNode : public ExchangeNode {
 public:
  MergeExchangeNode(
      const PlanNodeId& id,
      const RowTypePtr& type,
      const std::vector<FieldAccessTypedExprPtr>& sortingKeys,
      const std::vector<SortOrder>& sortingOrders,
      std::string serdeKind,
      std::string transportKind);

  /// Backward-compatible constructor without an explicit transport; defaults
  /// to the in-memory transport. Prefer the constructor above. This default
  /// does not extend to Builder: Builder::build() requires transportKind to
  /// be set explicitly, the same as it requires id, outputType and
  /// serdeKind.
  MergeExchangeNode(
      const PlanNodeId& id,
      const RowTypePtr& type,
      const std::vector<FieldAccessTypedExprPtr>& sortingKeys,
      const std::vector<SortOrder>& sortingOrders,
      std::string serdeKind)
      : MergeExchangeNode(
            id,
            type,
            sortingKeys,
            sortingOrders,
            std::move(serdeKind),
            std::string{TransportKind::kInMemory}) {}

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const MergeExchangeNode& other) {
      id_ = other.id();
      outputType_ = other.outputType();
      sortingKeys_ = other.sortingKeys();
      sortingOrders_ = other.sortingOrders();
      serdeKind_ = other.serdeKind();
      transportKind_ = other.transportKind();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    Builder& sortingKeys(std::vector<FieldAccessTypedExprPtr> sortingKeys) {
      sortingKeys_ = std::move(sortingKeys);
      return *this;
    }

    Builder& sortingOrders(std::vector<SortOrder> sortingOrders) {
      sortingOrders_ = std::move(sortingOrders);
      return *this;
    }

    Builder& serdeKind(std::string serdeKind) {
      serdeKind_ = std::move(serdeKind);
      return *this;
    }

    Builder& transportKind(std::string transportKind) {
      transportKind_ = std::move(transportKind);
      return *this;
    }

    std::shared_ptr<MergeExchangeNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "MergeExchangeNode id is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "MergeExchangeNode outputType is not set");
      VELOX_USER_CHECK(
          sortingKeys_.has_value(), "MergeExchangeNode sortingKeys is not set");
      VELOX_USER_CHECK(
          sortingOrders_.has_value(),
          "MergeExchangeNode sortingOrders is not set");
      VELOX_USER_CHECK(
          serdeKind_.has_value(), "MergeExchangeNode serdeKind is not set");
      VELOX_USER_CHECK(
          transportKind_.has_value(),
          "MergeExchangeNode transportKind is not set");

      return std::make_shared<MergeExchangeNode>(
          id_.value(),
          outputType_.value(),
          sortingKeys_.value(),
          sortingOrders_.value(),
          serdeKind_.value(),
          transportKind_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<RowTypePtr> outputType_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> sortingKeys_;
    std::optional<std::vector<SortOrder>> sortingOrders_;
    std::optional<std::string> serdeKind_;
    std::optional<std::string> transportKind_;
  };

  const std::vector<FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  bool requiresSingleThread() const override {
    return true;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  std::string_view name() const override {
    return "MergeExchange";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<SortOrder> sortingOrders_;
};

using MergeExchangeNodePtr = std::shared_ptr<const MergeExchangeNode>;

class LocalMergeNode : public PlanNode {
 public:
  LocalMergeNode(
      const PlanNodeId& id,
      std::vector<FieldAccessTypedExprPtr> sortingKeys,
      std::vector<SortOrder> sortingOrders,
      std::vector<PlanNodePtr> sources)
      : PlanNode(id),
        sources_{std::move(sources)},
        sortingKeys_{std::move(sortingKeys)},
        sortingOrders_{std::move(sortingOrders)} {}

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const LocalMergeNode& other) {
      id_ = other.id();
      sortingKeys_ = other.sortingKeys();
      sortingOrders_ = other.sortingOrders();
      sources_ = other.sources();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& sortingKeys(std::vector<FieldAccessTypedExprPtr> sortingKeys) {
      sortingKeys_ = std::move(sortingKeys);
      return *this;
    }

    Builder& sortingOrders(std::vector<SortOrder> sortingOrders) {
      sortingOrders_ = std::move(sortingOrders);
      return *this;
    }

    Builder& sources(std::vector<PlanNodePtr> sources) {
      sources_ = std::move(sources);
      return *this;
    }

    std::shared_ptr<LocalMergeNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "LocalMergeNode id is not set");
      VELOX_USER_CHECK(
          sortingKeys_.has_value(), "LocalMergeNode sortingKeys is not set");
      VELOX_USER_CHECK(
          sortingOrders_.has_value(),
          "LocalMergeNode sortingOrders is not set");
      VELOX_USER_CHECK(
          sources_.has_value(), "LocalMergeNode sources is not set");

      return std::make_shared<LocalMergeNode>(
          id_.value(),
          sortingKeys_.value(),
          sortingOrders_.value(),
          sources_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> sortingKeys_;
    std::optional<std::vector<SortOrder>> sortingOrders_;
    std::optional<std::vector<PlanNodePtr>> sources_;
  };

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  bool requiresSingleThread() const override {
    return true;
  }

  const std::vector<FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  bool canSpill(const QueryConfig& queryConfig) const override {
    return !sortingKeys_.empty() && queryConfig.localMergeSpillEnabled();
  }

  const std::vector<SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  std::string_view name() const override {
    return "LocalMerge";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<PlanNodePtr> sources_;
  const std::vector<FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<SortOrder> sortingOrders_;
};

using LocalMergeNodePtr = std::shared_ptr<const LocalMergeNode>;

/// Calculates partition number for each row of the specified vector.
class PartitionFunction {
 public:
  virtual ~PartitionFunction() = default;

  /// @param input RowVector to split into partitions.
  /// @param [out] partitions Computed partition numbers for each row in
  /// 'input'.
  /// @return Returns partition number in case all rows of 'input' are
  /// assigned to the same partition. In this case 'partitions' vector is left
  /// unchanged. Used to optimize round-robin partitioning in local exchange.
  virtual std::optional<uint32_t> partition(
      const RowVector& input,
      std::vector<uint32_t>& partitions) = 0;
};

/// Factory class for creating PartitionFunction instances.
class PartitionFunctionSpec : public ISerializable {
 public:
  /// If 'localExchange' is true, the partition function is used for local
  /// exchange within a velox task.
  virtual std::unique_ptr<PartitionFunction> create(
      int numPartitions,
      bool localExchange = false) const = 0;

  virtual ~PartitionFunctionSpec() = default;

  virtual std::string toString() const = 0;
};

using PartitionFunctionSpecPtr = std::shared_ptr<const PartitionFunctionSpec>;

class GatherPartitionFunctionSpec : public PartitionFunctionSpec {
 public:
  std::unique_ptr<PartitionFunction> create(
      int /*numPartitions*/,
      bool /*localExchange*/) const override {
    VELOX_UNREACHABLE();
  }

  std::string toString() const override {
    return "gather";
  }

  folly::dynamic serialize() const override {
    folly::dynamic obj = folly::dynamic::object;
    obj["name"] = "GatherPartitionFunctionSpec";
    return obj;
  }

  static PartitionFunctionSpecPtr deserialize(
      const folly::dynamic& /* obj */,
      void* /* context */) {
    return std::make_shared<GatherPartitionFunctionSpec>();
  }
};

/// Partitions data using specified partition function. The number of
/// partitions is determined by the parallelism of the upstream pipeline. Can
/// be used to gather data from multiple sources.
class LocalPartitionNode : public PlanNode {
 public:
  enum class Type {
    // N-to-1 exchange.
    kGather,
    // N-to-M shuffle.
    kRepartition,
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(Type);

  /// If 'scaleWriter' is true, the local partition is used to scale the table
  /// writer prcessing.
  LocalPartitionNode(
      const PlanNodeId& id,
      Type type,
      bool scaleWriter,
      PartitionFunctionSpecPtr partitionFunctionSpec,
      std::vector<PlanNodePtr> sources)
      : PlanNode(id),
        type_{type},
        scaleWriter_(scaleWriter),
        sources_{std::move(sources)},
        partitionFunctionSpec_{std::move(partitionFunctionSpec)} {
    VELOX_USER_CHECK_GT(
        sources_.size(),
        0,
        "Local repartitioning node requires at least one source");

    VELOX_USER_CHECK_NOT_NULL(partitionFunctionSpec_);

    for (size_t i = 1; i < sources_.size(); ++i) {
      VELOX_USER_CHECK(
          *sources_[i]->outputType() == *sources_[0]->outputType(),
          "All sources of the LocalPartitionedNode must have the same output type: {} vs. {}.",
          sources_[i]->outputType()->toString(),
          sources_[0]->outputType()->toString());
    }
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const LocalPartitionNode& other) {
      id_ = other.id();
      type_ = other.type();
      scaleWriter_ = other.scaleWriter();
      partitionFunctionSpec_ = other.partitionFunctionSpec_;
      sources_ = other.sources();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& type(LocalPartitionNode::Type type) {
      type_ = type;
      return *this;
    }

    Builder& scaleWriter(bool scaleWriter) {
      scaleWriter_ = scaleWriter;
      return *this;
    }

    Builder& partitionFunctionSpec(PartitionFunctionSpecPtr spec) {
      partitionFunctionSpec_ = std::move(spec);
      return *this;
    }

    Builder& sources(std::vector<PlanNodePtr> sources) {
      sources_ = std::move(sources);
      return *this;
    }

    std::shared_ptr<LocalPartitionNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "LocalPartitionNode id is not set");
      VELOX_USER_CHECK(type_.has_value(), "LocalPartitionNode type is not set");
      VELOX_USER_CHECK(
          scaleWriter_.has_value(),
          "LocalPartitionNode scaleWriter is not set");
      VELOX_USER_CHECK(
          partitionFunctionSpec_.has_value(),
          "LocalPartitionNode partitionFunctionSpec is not set");
      VELOX_USER_CHECK(
          sources_.has_value(), "LocalPartitionNode sources is not set");

      return std::make_shared<LocalPartitionNode>(
          id_.value(),
          type_.value(),
          scaleWriter_.value(),
          partitionFunctionSpec_.value(),
          sources_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<LocalPartitionNode::Type> type_;
    std::optional<bool> scaleWriter_;
    std::optional<PartitionFunctionSpecPtr> partitionFunctionSpec_;
    std::optional<std::vector<PlanNodePtr>> sources_;
  };

  static std::shared_ptr<LocalPartitionNode> gather(
      const PlanNodeId& id,
      std::vector<PlanNodePtr> sources) {
    return std::make_shared<LocalPartitionNode>(
        id,
        Type::kGather,
        /*scaleWriter=*/false,
        std::make_shared<GatherPartitionFunctionSpec>(),
        std::move(sources));
  }

  /// Returns true if this is for table writer scaling.
  bool scaleWriter() const {
    return scaleWriter_;
  }

  bool requiresSingleThread() const override {
    return type_ == Type::kGather;
  }

  bool supportsBarrier() const override {
    return !scaleWriter_;
  }

  Type type() const {
    return type_;
  }

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const PartitionFunctionSpec& partitionFunctionSpec() const {
    return *partitionFunctionSpec_;
  }

  std::string_view name() const override {
    return "LocalPartition";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const Type type_;
  const bool scaleWriter_;
  const std::vector<PlanNodePtr> sources_;
  const PartitionFunctionSpecPtr partitionFunctionSpec_;
};

using LocalPartitionNodePtr = std::shared_ptr<const LocalPartitionNode>;

class PartitionedOutputNode : public PlanNode {
 public:
  enum class Kind {
    kPartitioned,
    kBroadcast,
    kArbitrary,
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(Kind)

  PartitionedOutputNode(
      const PlanNodeId& id,
      Kind kind,
      const std::vector<TypedExprPtr>& keys,
      int numPartitions,
      bool replicateNullsAndAny,
      PartitionFunctionSpecPtr partitionFunctionSpec,
      RowTypePtr outputType,
      std::string serdeKind,
      std::string transportKind,
      std::string transportOptions,
      PlanNodePtr source);

  PartitionedOutputNode(
      const PlanNodeId& id,
      Kind kind,
      const std::vector<TypedExprPtr>& keys,
      int numPartitions,
      bool replicateNullsAndAny,
      PartitionFunctionSpecPtr partitionFunctionSpec,
      RowTypePtr outputType,
      std::string serdeKind,
      std::string transportKind,
      PlanNodePtr source)
      : PartitionedOutputNode(
            id,
            kind,
            keys,
            numPartitions,
            replicateNullsAndAny,
            std::move(partitionFunctionSpec),
            std::move(outputType),
            std::move(serdeKind),
            std::move(transportKind),
            {},
            std::move(source)) {}

  // Backward-compatible ctor without an explicit transport; defaults to the
  // in-memory transport. Prefer the ctor above.
  PartitionedOutputNode(
      const PlanNodeId& id,
      Kind kind,
      const std::vector<TypedExprPtr>& keys,
      int numPartitions,
      bool replicateNullsAndAny,
      PartitionFunctionSpecPtr partitionFunctionSpec,
      RowTypePtr outputType,
      std::string serdeKind,
      PlanNodePtr source)
      : PartitionedOutputNode(
            id,
            kind,
            keys,
            numPartitions,
            replicateNullsAndAny,
            std::move(partitionFunctionSpec),
            std::move(outputType),
            std::move(serdeKind),
            std::string{TransportKind::kInMemory},
            std::move(source)) {}

  static std::shared_ptr<PartitionedOutputNode> broadcast(
      const PlanNodeId& id,
      int numPartitions,
      RowTypePtr outputType,
      std::string serdeKind,
      std::string transportKind,
      PlanNodePtr source);

  static std::shared_ptr<PartitionedOutputNode> arbitrary(
      const PlanNodeId& id,
      RowTypePtr outputType,
      std::string serdeKind,
      std::string transportKind,
      PlanNodePtr source);

  static std::shared_ptr<PartitionedOutputNode> single(
      const PlanNodeId& id,
      RowTypePtr outputType,
      std::string serdeKind,
      std::string transportKind,
      PlanNodePtr source);

  // Backward-compatible factory overloads without an explicit transport;
  // default to the in-memory transport. Prefer the overloads above.
  static std::shared_ptr<PartitionedOutputNode> broadcast(
      const PlanNodeId& id,
      int numPartitions,
      RowTypePtr outputType,
      std::string serdeKind,
      PlanNodePtr source) {
    return broadcast(
        id,
        numPartitions,
        std::move(outputType),
        std::move(serdeKind),
        std::string{TransportKind::kInMemory},
        std::move(source));
  }

  static std::shared_ptr<PartitionedOutputNode> arbitrary(
      const PlanNodeId& id,
      RowTypePtr outputType,
      std::string serdeKind,
      PlanNodePtr source) {
    return arbitrary(
        id,
        std::move(outputType),
        std::move(serdeKind),
        std::string{TransportKind::kInMemory},
        std::move(source));
  }

  static std::shared_ptr<PartitionedOutputNode> single(
      const PlanNodeId& id,
      RowTypePtr outputType,
      std::string serdeKind,
      PlanNodePtr source) {
    return single(
        id,
        std::move(outputType),
        std::move(serdeKind),
        std::string{TransportKind::kInMemory},
        std::move(source));
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const PartitionedOutputNode& other) {
      id_ = other.id();
      kind_ = other.kind();
      keys_ = other.keys();
      numPartitions_ = other.numPartitions();
      replicateNullsAndAny_ = other.isReplicateNullsAndAny();
      partitionFunctionSpec_ = other.partitionFunctionSpecPtr();
      outputType_ = other.outputType();
      serdeKind_ = other.serdeKind();
      transportKind_ = other.transportKind();
      transportOptions_ = other.transportOptions();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& kind(PartitionedOutputNode::Kind kind) {
      kind_ = kind;
      return *this;
    }

    Builder& keys(std::vector<TypedExprPtr> keys) {
      keys_ = std::move(keys);
      return *this;
    }

    Builder& numPartitions(int numPartitions) {
      numPartitions_ = numPartitions;
      return *this;
    }

    Builder& replicateNullsAndAny(bool replicate) {
      replicateNullsAndAny_ = replicate;
      return *this;
    }

    Builder& partitionFunctionSpec(PartitionFunctionSpecPtr spec) {
      partitionFunctionSpec_ = std::move(spec);
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    Builder& serdeKind(std::string serdeKind) {
      serdeKind_ = std::move(serdeKind);
      return *this;
    }

    Builder& transportKind(std::string transportKind) {
      transportKind_ = std::move(transportKind);
      return *this;
    }

    Builder& transportOptions(std::string transportOptions) {
      transportOptions_ = std::move(transportOptions);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<PartitionedOutputNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "PartitionedOutputNode id is not set");
      VELOX_USER_CHECK(
          kind_.has_value(), "PartitionedOutputNode kind is not set");
      VELOX_USER_CHECK(
          keys_.has_value(), "PartitionedOutputNode keys is not set");
      VELOX_USER_CHECK(
          numPartitions_.has_value(),
          "PartitionedOutputNode numPartitions is not set");
      VELOX_USER_CHECK(
          replicateNullsAndAny_.has_value(),
          "PartitionedOutputNode replicateNullsAndAny is not set");
      VELOX_USER_CHECK(
          partitionFunctionSpec_.has_value(),
          "PartitionedOutputNode partitionFunctionSpec is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(),
          "PartitionedOutputNode outputType is not set");
      VELOX_USER_CHECK(
          serdeKind_.has_value(), "PartitionedOutputNode serdeKind is not set");
      VELOX_USER_CHECK(
          transportKind_.has_value(),
          "PartitionedOutputNode transportKind is not set");
      VELOX_USER_CHECK(
          source_.has_value(), "PartitionedOutputNode source is not set");

      return std::make_shared<PartitionedOutputNode>(
          id_.value(),
          kind_.value(),
          keys_.value(),
          numPartitions_.value(),
          replicateNullsAndAny_.value(),
          partitionFunctionSpec_.value(),
          outputType_.value(),
          serdeKind_.value(),
          transportKind_.value(),
          transportOptions_.value_or(std::string{}),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<PartitionedOutputNode::Kind> kind_;
    std::optional<std::vector<TypedExprPtr>> keys_;
    std::optional<int> numPartitions_;
    std::optional<bool> replicateNullsAndAny_;
    std::optional<PartitionFunctionSpecPtr> partitionFunctionSpec_;
    std::optional<RowTypePtr> outputType_;
    std::optional<std::string> serdeKind_;
    std::optional<std::string> transportKind_;
    std::optional<std::string> transportOptions_;
    std::optional<PlanNodePtr> source_;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& inputType() const {
    return sources_[0]->outputType();
  }

  const std::vector<TypedExprPtr>& keys() const {
    return keys_;
  }

  int numPartitions() const {
    return numPartitions_;
  }

  bool isPartitioned() const {
    return kind_ == Kind::kPartitioned;
  }

  bool isBroadcast() const {
    return kind_ == Kind::kBroadcast;
  }

  bool isArbitrary() const {
    return kind_ == Kind::kArbitrary;
  }

  Kind kind() const {
    return kind_;
  }

  const std::string& serdeKind() const {
    return serdeKind_;
  }

  /// Transport this node's output is sent over; see TransportKind.
  const std::string& transportKind() const {
    return transportKind_;
  }

  /// Opaque configuration interpreted by the selected output transport.
  const std::string& transportOptions() const {
    return transportOptions_;
  }

  /// Returns true if an arbitrary row and all rows with null keys must be
  /// replicated to all destinations. This is used to ensure correct results
  /// for anti-join which requires all nodes to know whether combined build
  /// side is empty and whether it has any entry with null join key.
  bool isReplicateNullsAndAny() const {
    return replicateNullsAndAny_;
  }

  const PartitionFunctionSpecPtr& partitionFunctionSpecPtr() const {
    return partitionFunctionSpec_;
  }

  const PartitionFunctionSpec& partitionFunctionSpec() const {
    VELOX_CHECK_NOT_NULL(partitionFunctionSpec_);
    return *partitionFunctionSpec_;
  }

  std::string_view name() const override {
    return "PartitionedOutput";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const Kind kind_;
  const std::vector<PlanNodePtr> sources_;
  const std::vector<TypedExprPtr> keys_;
  const int numPartitions_;
  const bool replicateNullsAndAny_;
  const PartitionFunctionSpecPtr partitionFunctionSpec_;
  const std::string serdeKind_;
  const std::string transportKind_;
  const std::string transportOptions_;
  const RowTypePtr outputType_;
};

using PartitionedOutputNodePtr = std::shared_ptr<const PartitionedOutputNode>;

FOLLY_ALWAYS_INLINE std::ostream& operator<<(
    std::ostream& out,
    const PartitionedOutputNode::Kind kind) {
  out << PartitionedOutputNode::toName(kind);
  return out;
}

enum class JoinType {
  // For each row on the left, find all matching rows on the right and return
  // all combinations.
  kInner = 0,

  // For each row on the left, find all matching rows on the right and return
  // all combinations. In addition, return all rows from the left that have no
  // match on the right with right-side columns filled with nulls.
  kLeft = 1,

  // Opposite of kLeft. For each row on the right, find all matching rows on
  // the left and return all combinations. In addition, return all rows from the
  // right that have no match on the left with left-side columns filled with
  // nulls.
  kRight = 2,

  // A "union" of kLeft and kRight. For each row on the left, find all
  // matching rows on the right and return all combinations. In addition, return
  // all rows from the left that have no match on the right with right-side
  // columns filled with nulls. Also, return all rows from the right that have
  // no match on the left with left-side columns filled with nulls.
  kFull = 3,

  // Return a subset of rows from the left side which have a match on the
  // right side. For this join type, cardinality of the output is less than or
  // equal to the cardinality of the left side.
  kLeftSemiFilter = 4,

  // Multiset version of kLeftSemiFilter. The build side deduplicates keys and
  // stores a per-key count. On probe, each match decrements the count; the
  // probe row is emitted only while the count is greater than zero. Implements
  // INTERSECT ALL semantics.
  kCountingLeftSemiFilter = 5,

  // Return each row from the left side with a boolean flag indicating whether
  // there exists a match on the right side. For this join type, cardinality
  // of the output equals the cardinality of the left side.
  //
  // The handling of the rows with nulls in the join key depends on the
  // 'nullAware' boolean specified separately.
  //
  // Null-aware join follows IN semantic. Regular join follows EXISTS semantic.
  kLeftSemiProject = 6,

  // Opposite of kLeftSemiFilter. Return a subset of rows from the right side
  // which have a match on the left side. For this join type, cardinality of
  // the output is less than or equal to the cardinality of the right side.
  kRightSemiFilter = 7,

  // Opposite of kLeftSemiProject. Return each row from the right side with a
  // boolean flag indicating whether there exists a match on the left side.
  // For this join type, cardinality of the output equals the cardinality of the
  // right side.
  //
  // The handling of the rows with nulls in the join key depends on the
  // 'nullAware' boolean specified separately.
  //
  // Null-aware join follows IN semantic. Regular join follows EXISTS semantic.
  kRightSemiProject = 8,

  // Return each row from the left side which has no match on the right side.
  // The handling of the rows with nulls in the join key depends on the
  // 'nullAware' boolean specified separately.
  //
  // Null-aware join follows NOT IN semantic:
  // (1) return empty result if the right side contains a record with a null in
  // the join key;
  // (2) return left-side row with null in the join key only when the right side
  // is empty.
  //
  // Regular anti join follows NOT EXISTS semantic:
  // (1) ignore right-side rows with nulls in the join keys;
  // (2) unconditionally return left side rows with nulls in the join keys.
  kAnti = 9,

  // Multiset version of kAnti. The build side deduplicates keys and stores a
  // per-key count. On probe, each match decrements the count; the probe row is
  // emitted only when the count reaches zero or no match is found. Implements
  // EXCEPT ALL semantics.
  kCountingAnti = 10,

  // Opposite of kAnti. Return each row from the right side that has no
  // left-side match. Output includes only right-side columns. Only regular anti
  // join (NOT EXISTS) is supported; null-aware (NOT IN) is rejected because it
  // would require materializing the entire probe side.
  kRightAnti = 11,

  kNumJoinTypes = 12,
};

VELOX_DECLARE_ENUM_NAME(JoinType);

inline bool isInnerJoin(JoinType joinType) {
  return joinType == JoinType::kInner;
}

inline bool isLeftJoin(JoinType joinType) {
  return joinType == JoinType::kLeft;
}

inline bool isRightJoin(JoinType joinType) {
  return joinType == JoinType::kRight;
}

inline bool isFullJoin(JoinType joinType) {
  return joinType == JoinType::kFull;
}

inline bool isLeftSemiFilterJoin(JoinType joinType) {
  return joinType == JoinType::kLeftSemiFilter;
}

inline bool isLeftSemiProjectJoin(JoinType joinType) {
  return joinType == JoinType::kLeftSemiProject;
}

inline bool isRightSemiFilterJoin(JoinType joinType) {
  return joinType == JoinType::kRightSemiFilter;
}

inline bool isRightSemiProjectJoin(JoinType joinType) {
  return joinType == JoinType::kRightSemiProject;
}

inline bool isAntiJoin(JoinType joinType) {
  return joinType == JoinType::kAnti;
}

inline bool isRightAntiJoin(JoinType joinType) {
  return joinType == JoinType::kRightAnti;
}

inline bool isCountingAntiJoin(JoinType joinType) {
  return joinType == JoinType::kCountingAnti;
}

inline bool isCountingLeftSemiFilterJoin(JoinType joinType) {
  return joinType == JoinType::kCountingLeftSemiFilter;
}

inline bool isCountingJoin(JoinType joinType) {
  return isCountingAntiJoin(joinType) || isCountingLeftSemiFilterJoin(joinType);
}

/// Returns true if the join type is "probe-only", meaning the output includes
/// only columns from the probe side (plus possibly a mark column).
inline bool isProbeOnlyJoin(JoinType joinType) {
  return joinType == JoinType::kLeftSemiFilter ||
      joinType == JoinType::kLeftSemiProject || joinType == JoinType::kAnti ||
      isCountingJoin(joinType);
}

/// Returns true if a join of 'joinType' emits its output in the order of the
/// probe (left) rows within each driver: the output of a probe row comes
/// before the output of the next one. Holds for joins that emit no unmatched
/// build rows. A hash join that spills does not keep this order; see
/// https://github.com/facebookincubator/velox/issues/20613.
inline bool isPreservingProbeOrder(JoinType joinType) {
  return joinType == JoinType::kInner || joinType == JoinType::kLeft ||
      isProbeOnlyJoin(joinType);
}

inline bool isNullAwareSupported(JoinType joinType) {
  return joinType == JoinType::kAnti ||
      joinType == JoinType::kLeftSemiProject ||
      joinType == JoinType::kRightSemiProject;
}

/// Abstract class representing inner/outer/semi/anti joins. Used as a base
/// class for specific join implementations, e.g. hash and merge joins.
class AbstractJoinNode : public PlanNode {
 public:
  AbstractJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      const std::vector<FieldAccessTypedExprPtr>& leftKeys,
      const std::vector<FieldAccessTypedExprPtr>& rightKeys,
      TypedExprPtr filter,
      PlanNodePtr left,
      PlanNodePtr right,
      RowTypePtr outputType);

  template <typename DerivedPlanNode, typename DerivedBuilder>
  class Builder {
   public:
    Builder() = default;

    explicit Builder(const AbstractJoinNode& other) {
      id_ = other.id();
      joinType_ = other.joinType();
      leftKeys_ = other.leftKeys();
      rightKeys_ = other.rightKeys();
      filter_ = other.filter();
      VELOX_CHECK_EQ(other.sources().size(), 2);
      left_ = other.sources()[0];
      right_ = other.sources()[1];
      outputType_ = other.outputType();
    }

    virtual ~Builder() = default;

    DerivedBuilder& id(PlanNodeId id) {
      id_ = std::move(id);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& joinType(JoinType joinType) {
      joinType_ = joinType;
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& leftKeys(std::vector<FieldAccessTypedExprPtr> leftKeys) {
      leftKeys_ = std::move(leftKeys);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& rightKeys(std::vector<FieldAccessTypedExprPtr> rightKeys) {
      rightKeys_ = std::move(rightKeys);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& filter(TypedExprPtr filter) {
      filter_ = std::move(filter);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& left(PlanNodePtr left) {
      left_ = std::move(left);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& right(PlanNodePtr right) {
      right_ = std::move(right);
      return static_cast<DerivedBuilder&>(*this);
    }

    DerivedBuilder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return static_cast<DerivedBuilder&>(*this);
    }

   protected:
    std::optional<PlanNodeId> id_;
    std::optional<JoinType> joinType_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> leftKeys_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> rightKeys_;
    std::optional<TypedExprPtr> filter_;
    std::optional<PlanNodePtr> left_;
    std::optional<PlanNodePtr> right_;
    std::optional<RowTypePtr> outputType_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  JoinType joinType() const {
    return joinType_;
  }

  bool isInnerJoin() const {
    return joinType_ == JoinType::kInner;
  }

  bool isLeftJoin() const {
    return joinType_ == JoinType::kLeft;
  }

  bool isRightJoin() const {
    return joinType_ == JoinType::kRight;
  }

  bool isFullJoin() const {
    return joinType_ == JoinType::kFull;
  }

  bool isLeftSemiFilterJoin() const {
    return joinType_ == JoinType::kLeftSemiFilter;
  }

  bool isLeftSemiProjectJoin() const {
    return joinType_ == JoinType::kLeftSemiProject;
  }

  bool isRightSemiFilterJoin() const {
    return joinType_ == JoinType::kRightSemiFilter;
  }

  bool isRightSemiProjectJoin() const {
    return joinType_ == JoinType::kRightSemiProject;
  }

  bool isAntiJoin() const {
    return joinType_ == JoinType::kAnti;
  }

  bool isRightAntiJoin() const {
    return joinType_ == JoinType::kRightAnti;
  }

  bool isCountingAntiJoin() const {
    return joinType_ == JoinType::kCountingAnti;
  }

  bool isCountingLeftSemiFilterJoin() const {
    return joinType_ == JoinType::kCountingLeftSemiFilter;
  }

  bool isCountingJoin() const {
    return core::isCountingJoin(joinType_);
  }

  const std::vector<FieldAccessTypedExprPtr>& leftKeys() const {
    return leftKeys_;
  }

  const std::vector<FieldAccessTypedExprPtr>& rightKeys() const {
    return rightKeys_;
  }

  const TypedExprPtr& filter() const {
    return filter_;
  }

 protected:
  void validate() const;
  void addDetails(std::stringstream& stream) const override;

  folly::dynamic serializeBase() const;

  const JoinType joinType_;
  const std::vector<FieldAccessTypedExprPtr> leftKeys_;
  const std::vector<FieldAccessTypedExprPtr> rightKeys_;
  // Optional join filter, nullptr if absent. This is applied to
  // join hits and if this is false, the hit turns into a miss, which
  // has a special meaning for outer joins. For inner joins, this is
  // equivalent to a Filter above the join.
  const TypedExprPtr filter_;
  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

/// Represents inner/outer/semi/anti hash joins. Translates to an
/// exec::HashBuild and exec::HashProbe. A separate pipeline is produced for
/// the build side when generating exec::Operators.
///
/// 'nullAware' boolean applies to semi and anti joins. When true, the join
/// semantic is IN / NOT IN. When false, the join semantic is EXISTS / NOT
/// EXISTS.
class HashJoinNode : public AbstractJoinNode {
 public:
  /// @param nullAware Applies to semi and anti joins only. When true, the
  /// join semantic is IN / NOT IN (three-valued NULL logic). When false, the
  /// join semantic is EXISTS / NOT EXISTS.
  /// @param nullAsValue When true, join keys use IS NOT DISTINCT FROM
  /// semantics where NULL equals NULL. Used to implement SQL set operations
  /// (EXCEPT, INTERSECT). Mutually exclusive with nullAware.
  HashJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      bool nullAware,
      const std::vector<FieldAccessTypedExprPtr>& leftKeys,
      const std::vector<FieldAccessTypedExprPtr>& rightKeys,
      TypedExprPtr filter,
      PlanNodePtr left,
      PlanNodePtr right,
      RowTypePtr outputType,
      bool useHashTableCache = false,
      bool nullAsValue = false,
      std::optional<std::string> cacheKey = std::nullopt)
      : AbstractJoinNode(
            id,
            joinType,
            leftKeys,
            rightKeys,
            std::move(filter),
            std::move(left),
            std::move(right),
            std::move(outputType)),
        nullAware_{nullAware},
        nullAsValue_{nullAsValue},
        useHashTableCache_{useHashTableCache},
        cacheKey_{std::move(cacheKey)} {
    validate();

    VELOX_USER_CHECK(
        !nullAware || !nullAsValue,
        "nullAware and nullAsValue are mutually exclusive");
    VELOX_USER_CHECK(
        !cacheKey_.has_value() || useHashTableCache_,
        "cacheKey can only be set when useHashTableCache is enabled");
    VELOX_USER_CHECK(
        !cacheKey_.has_value() || !cacheKey_->empty(),
        "cacheKey must be non-empty if set");

    if (isCountingJoin()) {
      VELOX_USER_CHECK(
          !nullAware, "Counting joins do not support null-aware flag");
      VELOX_USER_CHECK(!filter_, "Counting joins do not support extra filter");
    }

    if (nullAware) {
      VELOX_USER_CHECK(
          isNullAwareSupported(joinType),
          "Null-aware flag is supported only for semi project and anti joins");
      VELOX_USER_CHECK_EQ(
          1, leftKeys_.size(), "Null-aware joins allow only one join key");

      if (filter_) {
        VELOX_USER_CHECK(
            !isRightSemiProjectJoin(),
            "Null-aware right semi project join doesn't support extra filter");
      }
    }
  }

  class Builder : public AbstractJoinNode::Builder<HashJoinNode, Builder> {
   public:
    Builder() = default;

    explicit Builder(const HashJoinNode& other)
        : AbstractJoinNode::Builder<HashJoinNode, Builder>(other) {
      nullAware_ = other.isNullAware();
      nullAsValue_ = other.isNullAsValue();
      useHashTableCache_ = other.useHashTableCache();
      cacheKey_ = other.cacheKey();
    }

    Builder& nullAware(bool value) {
      nullAware_ = value;
      return *this;
    }

    Builder& nullAsValue(bool value) {
      nullAsValue_ = value;
      return *this;
    }

    Builder& useHashTableCache(bool value) {
      useHashTableCache_ = value;
      return *this;
    }

    Builder& cacheKey(std::optional<std::string> value) {
      cacheKey_ = std::move(value);
      return *this;
    }

    std::shared_ptr<HashJoinNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "HashJoinNode id is not set");
      VELOX_USER_CHECK(
          joinType_.has_value(), "HashJoinNode joinType is not set");
      VELOX_USER_CHECK(
          leftKeys_.has_value(), "HashJoinNode leftKeys is not set");
      VELOX_USER_CHECK(
          rightKeys_.has_value(), "HashJoinNode rightKeys is not set");
      VELOX_USER_CHECK(
          left_.has_value(), "HashJoinNode left source is not set");
      VELOX_USER_CHECK(
          right_.has_value(), "HashJoinNode right source is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "HashJoinNode outputType is not set");
      VELOX_USER_CHECK(
          nullAware_.has_value(), "HashJoinNode nullAware flag is not set");

      return std::make_shared<HashJoinNode>(
          id_.value(),
          joinType_.value(),
          nullAware_.value(),
          leftKeys_.value(),
          rightKeys_.value(),
          filter_.value_or(nullptr),
          left_.value(),
          right_.value(),
          outputType_.value(),
          useHashTableCache_.value_or(false),
          nullAsValue_.value_or(false),
          cacheKey_);
    }

   private:
    std::optional<bool> nullAware_;
    std::optional<bool> nullAsValue_;
    std::optional<bool> useHashTableCache_;
    std::optional<std::string> cacheKey_;
  };

  std::string_view name() const override {
    return "HashJoin";
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  bool canSpill(const QueryConfig& queryConfig) const override {
    // NOTE: as for now, we don't allow spilling for null-aware anti-join with
    // filter set. It requires to cross join the null-key probe rows with all
    // the build-side rows for filter evaluation which is not supported under
    // spilling.
    return !(isAntiJoin() && nullAware_ && filter() != nullptr) &&
        queryConfig.joinSpillEnabled();
  }

  bool requiresSingleThread() const override {
    return isRightSemiProjectJoin() && nullAware_;
  }

  bool isNullAware() const {
    return nullAware_;
  }

  /// Returns true when join keys use IS NOT DISTINCT FROM semantics where
  /// NULL equals NULL. Used to implement SQL set operations (EXCEPT,
  /// INTERSECT).
  bool isNullAsValue() const {
    return nullAsValue_;
  }

  /// Returns whether hash table caching is enabled for broadcast joins.
  /// Only used by Presto-on-Spark.
  bool useHashTableCache() const {
    return useHashTableCache_;
  }

  const std::optional<std::string>& cacheKey() const {
    return cacheKey_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const bool nullAware_;
  const bool nullAsValue_;
  const bool useHashTableCache_;
  const std::optional<std::string> cacheKey_;
};

using HashJoinNodePtr = std::shared_ptr<const HashJoinNode>;

/// Represents inner/outer/semi/anti merge joins. Translates to an
/// exec::MergeJoin operator. Assumes that both left and right input data is
/// sorted on the join keys. A separate pipeline that puts its output into
/// exec::MergeJoinSource is produced for the right side when generating
/// exec::Operators.
class MergeJoinNode : public AbstractJoinNode {
 public:
  MergeJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      const std::vector<FieldAccessTypedExprPtr>& leftKeys,
      const std::vector<FieldAccessTypedExprPtr>& rightKeys,
      TypedExprPtr filter,
      PlanNodePtr left,
      PlanNodePtr right,
      RowTypePtr outputType);

  class Builder : public AbstractJoinNode::Builder<MergeJoinNode, Builder> {
   public:
    Builder() = default;

    explicit Builder(const MergeJoinNode& other)
        : AbstractJoinNode::Builder<MergeJoinNode, Builder>(other) {}

    std::shared_ptr<MergeJoinNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "MergeJoinNode id is not set");
      VELOX_USER_CHECK(
          joinType_.has_value(), "MergeJoinNode joinType is not set");
      VELOX_USER_CHECK(
          leftKeys_.has_value(), "MergeJoinNode leftKeys is not set");
      VELOX_USER_CHECK(
          rightKeys_.has_value(), "MergeJoinNode rightKeys is not set");
      VELOX_USER_CHECK(
          left_.has_value(), "MergeJoinNode left source is not set");
      VELOX_USER_CHECK(
          right_.has_value(), "MergeJoinNode right source is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "MergeJoinNode outputType is not set");

      return std::make_shared<MergeJoinNode>(
          id_.value(),
          joinType_.value(),
          leftKeys_.value(),
          rightKeys_.value(),
          filter_.value_or(nullptr),
          left_.value(),
          right_.value(),
          outputType_.value());
    }
  };

  bool requiresSingleThread() const override {
    return true;
  }

  std::string_view name() const override {
    return "MergeJoin";
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  folly::dynamic serialize() const override;

  bool supportsBarrier() const override {
    return true;
  }

  /// Returns true if the merge join supports this join type, otherwise false.
  static bool isSupported(JoinType joinType);

  static PlanNodePtr create(const folly::dynamic& obj, void* context);
};

using MergeJoinNodePtr = std::shared_ptr<const MergeJoinNode>;

struct IndexLookupCondition : public ISerializable {
  /// References to an index table column.
  FieldAccessTypedExprPtr key;

  explicit IndexLookupCondition(FieldAccessTypedExprPtr _key)
      : key(std::move(_key)) {
    VELOX_CHECK_NOT_NULL(key);
  }

  /// Indicates if this object represents a filter condition or not. A filter
  /// condition only involves one table index column plus constant values. A
  /// join condition involves one table index column plus at least one probe
  /// input column.
  virtual bool isFilter() const = 0;

  folly::dynamic serialize() const override;

  virtual std::string toString() const = 0;
};

using IndexLookupConditionPtr = std::shared_ptr<IndexLookupCondition>;

/// Represents IN-LIST index lookup condition: contains('list', 'key'). 'list'
/// can be either a probe input column or a constant list with type of
/// ARRAY(typeof('key')).
struct InIndexLookupCondition : public IndexLookupCondition {
  /// References to either a probe input column or a constant list.
  TypedExprPtr list;

  InIndexLookupCondition(FieldAccessTypedExprPtr _key, TypedExprPtr _list)
      : IndexLookupCondition(std::move(_key)), list(std::move(_list)) {
    validate();
  }

  bool isFilter() const override;

  folly::dynamic serialize() const override;

  std::string toString() const override;

  static IndexLookupConditionPtr create(
      const folly::dynamic& obj,
      void* context);

 private:
  void validate() const;
};

using InIndexLookupConditionPtr = std::shared_ptr<InIndexLookupCondition>;

/// Represents BETWEEN index lookup condition: 'key' between 'lower' and
/// 'upper'. 'lower' and 'upper' have the same type of 'key'.
struct BetweenIndexLookupCondition : public IndexLookupCondition {
  /// The between bound either reference to a probe input column or a constant
  /// value.
  ///
  /// NOTE: the bounds are inclusive.
  TypedExprPtr lower;
  TypedExprPtr upper;

  BetweenIndexLookupCondition(
      FieldAccessTypedExprPtr _key,
      TypedExprPtr _lower,
      TypedExprPtr _upper)
      : IndexLookupCondition(std::move(_key)),
        lower(std::move(_lower)),
        upper(std::move(_upper)) {
    validate();
  }

  bool isFilter() const override;

  folly::dynamic serialize() const override;

  std::string toString() const override;

  static IndexLookupConditionPtr create(
      const folly::dynamic& obj,
      void* context);

 private:
  void validate() const;
};

using BetweenIndexLookupConditionPtr =
    std::shared_ptr<BetweenIndexLookupCondition>;

/// Represents EQUAL index lookup condition: 'key' = 'value'. 'value' can be
/// either a constant value or a field access expression (probe side column)
/// with the same type as 'key'.
struct EqualIndexLookupCondition : public IndexLookupCondition {
  /// The value to compare against.
  TypedExprPtr value;

  EqualIndexLookupCondition(FieldAccessTypedExprPtr _key, TypedExprPtr _value)
      : IndexLookupCondition(std::move(_key)), value(std::move(_value)) {
    validate();
  }

  bool isFilter() const override;

  folly::dynamic serialize() const override;

  std::string toString() const override;

  static IndexLookupConditionPtr create(
      const folly::dynamic& obj,
      void* context);

 private:
  void validate() const;
};

using EqualIndexLookupConditionPtr = std::shared_ptr<EqualIndexLookupCondition>;

/// Represents index lookup join. Translates to an exec::IndexLookupJoin
/// operator. Assumes the right input is a table scan source node that provides
/// indexed table lookup for the left input with the specified join keys and
/// conditions. The join keys must be a prefix of the index columns of the
/// lookup table. Each join condition must use columns from both sides. For the
/// right side, it can only use one index column. Each index column can either
/// be a join key or a join condition once. The table scan node of the right
/// input is translated to a connector::IndexSource within
/// exec::IndexLookupJoin. Only INNER and LEFT joins are supported.
///
/// Take the following query for example, 't' is left table, 'u' is the right
/// table with indexed columns. 'sid' is the join keys. 'u.event_type in
/// t.event_list' is the join condition.
///
/// SELECT t.sid, t.day_ts, u.event_type
/// FROM t LEFT JOIN u
/// ON t.sid = u.sid
///  AND contains(t.event_list, u.event_type)
///  AND t.ds BETWEEN '2024-01-01' AND '2024-01-07'
///
/// Here,
/// - 'joinType' is JoinType::kLeft
/// - 'left' describes scan of t with a filter on 'ds':t.ds BETWEEN '2024-01-01'
///    AND '2024-01-07'
/// - 'right' describes indexed table 'u' with index keys sid, event_type(and
///    maybe some more)
/// - 'leftKeys' is a list of one key 't.sid'
/// - 'rightKeys' is a list of one key 'u.sid'
/// - 'joinConditions' specifies one condition: contains(t.event_list,
///   u.event_type)
/// - 'outputType' contains 3 columns : t.sid, t.day_ts, u.event_type
///
class IndexLookupJoinNode : public AbstractJoinNode {
 public:
  /// @param joinType Specifies the lookup join type. Only INNER and LEFT joins
  /// are supported.
  /// @param leftKeys Left side join keys used for index lookup.
  /// @param rightKeys Right side join keys that form the index prefix.
  /// @param joinConditions Additional conditions for index lookup that can't
  /// be converted into simple equality join conditions. These conditions use
  /// columns from both left and right  and exactly one index column from
  /// the right side.sides
  /// @param filter Additional filter to apply on join results. This supports
  /// filters that can't be converted into join conditions.
  /// @param hasMarker if true, the output type includes a boolean
  /// column at the end to indicate if a join output row has a match or not.
  /// This only applies for left join.
  /// @param forwardedProbeColumns Probe-side columns that the operator must
  /// include in the connector's lookup input vector even when no join key or
  /// join condition references them. Connectors that need per-row probe
  /// values (e.g. cumulative-weight caps fetched per probe) use this to
  /// declare which columns they expect to find in the request input. Defaults
  /// to empty, in which case behavior is unchanged. A forwarded column may
  /// not overlap with any column already referenced by leftKeys or by a join
  /// condition.
  IndexLookupJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      const std::vector<FieldAccessTypedExprPtr>& leftKeys,
      const std::vector<FieldAccessTypedExprPtr>& rightKeys,
      const std::vector<IndexLookupConditionPtr>& joinConditions,
      TypedExprPtr filter,
      bool hasMarker,
      PlanNodePtr left,
      TableScanNodePtr right,
      RowTypePtr outputType,
      std::optional<bool> splitOutput = std::nullopt,
      std::vector<FieldAccessTypedExprPtr> forwardedProbeColumns = {});

  /// @param splitOutput Optional flag to control whether the operator should
  /// split output batches if they are too large. If true, output is split into
  /// batches according to Operator's outputBatchRows logic. If false, output is
  /// not split and output batches match input batches 1:1. If not set, defaults
  /// to the value of the index_lookup_join_split_output config in the
  /// QueryConfig.
  IndexLookupJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      const std::vector<FieldAccessTypedExprPtr>& leftKeys,
      const std::vector<FieldAccessTypedExprPtr>& rightKeys,
      const std::vector<IndexLookupConditionPtr>& joinConditions,
      TypedExprPtr filter,
      bool hasMarker,
      std::optional<bool> splitOutput,
      PlanNodePtr left,
      TableScanNodePtr right,
      RowTypePtr outputType,
      std::vector<FieldAccessTypedExprPtr> forwardedProbeColumns = {});

  class Builder
      : public AbstractJoinNode::Builder<IndexLookupJoinNode, Builder> {
   public:
    Builder() = default;

    explicit Builder(const IndexLookupJoinNode& other)
        : AbstractJoinNode::Builder<IndexLookupJoinNode, Builder>(other) {
      joinConditions_ = other.joinConditions();
      filter_ = other.filter();
      hasMarker_ = other.hasMarker();
      splitOutput_ = other.splitOutput();
      forwardedProbeColumns_ = other.forwardedProbeColumns();
    }

    /// Set lookup conditions for index lookup that can't be converted into
    /// simple equality join conditions.
    Builder& joinConditions(
        std::vector<IndexLookupConditionPtr> joinConditions) {
      joinConditions_ = std::move(joinConditions);
      return *this;
    }

    /// Set additional filter to apply on join results.
    Builder& filter(TypedExprPtr filter) {
      filter_ = std::move(filter);
      return *this;
    }

    /// Set whether to include a marker column for left joins.
    Builder& hasMarker(bool hasMarker) {
      hasMarker_ = hasMarker;
      return *this;
    }

    /// Set whether to split large output into multiple batches, std::nullopt
    /// means respect index_lookup_join_split_output in the QueryConfig.
    Builder& splitOutput(std::optional<bool> splitOutput) {
      splitOutput_ = splitOutput;
      return *this;
    }

    /// Set probe-side columns that should be forwarded to the connector's
    /// lookup input even though no join key or join condition references
    /// them. See the IndexLookupJoinNode constructor for the contract.
    Builder& forwardedProbeColumns(
        std::vector<FieldAccessTypedExprPtr> forwardedProbeColumns) {
      forwardedProbeColumns_ = std::move(forwardedProbeColumns);
      return *this;
    }

    std::shared_ptr<IndexLookupJoinNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "IndexLookupJoinNode id is not set");
      VELOX_USER_CHECK(
          joinType_.has_value(), "IndexLookupJoinNode joinType is not set");
      VELOX_USER_CHECK(
          leftKeys_.has_value(), "IndexLookupJoinNode leftKeys is not set");
      VELOX_USER_CHECK(
          rightKeys_.has_value(), "IndexLookupJoinNode rightKeys is not set");
      VELOX_USER_CHECK(
          left_.has_value(), "IndexLookupJoinNode left source is not set");
      VELOX_USER_CHECK(
          right_.has_value(), "IndexLookupJoinNode right source is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "IndexLookupJoinNode outputType is not set");

      return std::make_shared<IndexLookupJoinNode>(
          id_.value(),
          joinType_.value(),
          leftKeys_.value(),
          rightKeys_.value(),
          joinConditions_,
          filter_.value_or(nullptr),
          hasMarker_,
          splitOutput_,
          left_.value(),
          std::dynamic_pointer_cast<const TableScanNode>(right_.value()),
          outputType_.value(),
          forwardedProbeColumns_);
    }

   private:
    std::vector<IndexLookupConditionPtr> joinConditions_;
    bool hasMarker_{false};
    std::optional<bool> splitOutput_;
    std::vector<FieldAccessTypedExprPtr> forwardedProbeColumns_;
  };

  bool supportsBarrier() const override {
    return true;
  }

  const TableScanNodePtr& lookupSource() const {
    return lookupSourceNode_;
  }

  /// Returns true if the lookup source requires splits for index lookup.
  /// This delegates to the table handle's needsIndexSplit() method.
  bool needsIndexSplit() const;

  /// Returns the join conditions for index lookup that can't be converted into
  /// simple equality join conditions.
  const std::vector<IndexLookupConditionPtr>& joinConditions() const {
    return joinConditions_;
  }

  /// Probe-side columns the operator forwards into the connector's lookup
  /// input vector beyond what leftKeys and joinConditions reference. Connectors
  /// that need per-row probe values (e.g. cumulative-weight caps) declare
  /// them here. Empty by default.
  const std::vector<FieldAccessTypedExprPtr>& forwardedProbeColumns() const {
    return forwardedProbeColumns_;
  }

  std::string_view name() const override {
    return "IndexLookupJoin";
  }

  /// Returns whether this node includes a marker column for left joins.
  bool hasMarker() const {
    return hasMarker_;
  }

  const std::optional<bool>& splitOutput() const {
    return splitOutput_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

  /// Returns true if the lookup join supports this join type, otherwise false.
  static bool isSupported(JoinType joinType);

 private:
  void addDetails(std::stringstream& stream) const override;

  /// The table scan node that provides the lookup source for index operations.
  const TableScanNodePtr lookupSourceNode_;

  /// Join conditions that can't be converted into simple equality join
  /// conditions. These conditions involve columns from both left and right
  /// sides and exactly one index column from the right side.
  const std::vector<IndexLookupConditionPtr> joinConditions_;

  /// Whether to include a marker column for left joins to indicate matches.
  const bool hasMarker_;

  /// Optional flag to control whether to split output batches. When set,
  /// overrides the index_lookup_join_split_output QueryConfig.
  const std::optional<bool> splitOutput_;

  /// Probe-side columns to forward to the connector's lookup input even if
  /// they are not referenced by leftKeys or joinConditions. Validated in the
  /// constructor to be present in the probe input type and to not overlap
  /// with leftKeys or joinCondition-referenced columns.
  const std::vector<FieldAccessTypedExprPtr> forwardedProbeColumns_;
};

using IndexLookupJoinNodePtr = std::shared_ptr<const IndexLookupJoinNode>;

/// Returns true if 'planNode' is index lookup join node.
bool isIndexLookupJoin(const core::PlanNode* planNode);

/// Represents inner/outer nested loop joins. Translates to an
/// exec::NestedLoopJoinProbe and exec::NestedLoopJoinBuild. A separate
/// pipeline is produced for the build side when generating exec::Operators.
///
/// Nested loop join (NLJ) supports both equal and non-equal joins.
/// Expressions specified in joinCondition are evaluated on every combination
/// of left/right tuple, to emit result. Results follow the order of the probe
/// rows for the join types isPreservingProbeOrder() accepts, for each thread of
/// execution.
///
/// To create Cartesian product of the left/right's output, use the
/// constructor without `joinType` and `joinCondition` parameter.
class NestedLoopJoinNode : public PlanNode {
 public:
  NestedLoopJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      TypedExprPtr joinCondition,
      PlanNodePtr left,
      PlanNodePtr right,
      RowTypePtr outputType);

  NestedLoopJoinNode(
      const PlanNodeId& id,
      PlanNodePtr left,
      PlanNodePtr right,
      RowTypePtr outputType);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const NestedLoopJoinNode& other) {
      id_ = other.id();
      joinType_ = other.joinType();
      joinCondition_ = other.joinCondition();
      VELOX_CHECK_EQ(other.sources().size(), 2);
      left_ = other.sources()[0];
      right_ = other.sources()[1];
      outputType_ = other.outputType();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& joinType(JoinType joinType) {
      joinType_ = joinType;
      return *this;
    }

    Builder& joinCondition(TypedExprPtr joinCondition) {
      joinCondition_ = std::move(joinCondition);
      return *this;
    }

    Builder& left(PlanNodePtr left) {
      left_ = std::move(left);
      return *this;
    }

    Builder& right(PlanNodePtr right) {
      right_ = std::move(right);
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    std::shared_ptr<NestedLoopJoinNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "NestedLoopJoinNode id is not set");
      VELOX_USER_CHECK(
          left_.has_value(), "NestedLoopJoinNode left source is not set");
      VELOX_USER_CHECK(
          right_.has_value(), "NestedLoopJoinNode right source is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "NestedLoopJoinNode outputType is not set");

      return std::make_shared<NestedLoopJoinNode>(
          id_.value(),
          joinType_,
          joinCondition_,
          left_.value(),
          right_.value(),
          outputType_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    JoinType joinType_ = kDefaultJoinType;
    TypedExprPtr joinCondition_ = kDefaultJoinCondition;
    std::optional<PlanNodePtr> left_;
    std::optional<PlanNodePtr> right_;
    std::optional<RowTypePtr> outputType_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  std::string_view name() const override {
    return "NestedLoopJoin";
  }

  const TypedExprPtr& joinCondition() const {
    return joinCondition_;
  }

  JoinType joinType() const {
    return joinType_;
  }

  folly::dynamic serialize() const override;

  /// If nested loop join supports this join type.
  static bool isSupported(JoinType joinType);

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  static const JoinType kDefaultJoinType;
  static const TypedExprPtr kDefaultJoinCondition;

  void addDetails(std::stringstream& stream) const override;

  const JoinType joinType_;
  const TypedExprPtr joinCondition_;
  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

using NestedLoopJoinNodePtr = std::shared_ptr<const NestedLoopJoinNode>;

// Represents the 'SortBy' node in the plan.
class OrderByNode : public PlanNode {
 public:
  OrderByNode(
      const PlanNodeId& id,
      const std::vector<FieldAccessTypedExprPtr>& sortingKeys,
      const std::vector<SortOrder>& sortingOrders,
      bool isPartial,
      const PlanNodePtr& source)
      : PlanNode(id),
        sortingKeys_(sortingKeys),
        sortingOrders_(sortingOrders),
        isPartial_(isPartial),
        sources_{source} {
    VELOX_USER_CHECK(!sortingKeys.empty(), "OrderBy must specify sorting keys");
    VELOX_USER_CHECK_EQ(
        sortingKeys.size(),
        sortingOrders.size(),
        "Number of sorting keys and sorting orders in OrderBy must be the same");
    // Reject duplicate sorting keys.
    std::unordered_set<std::string> uniqueKeys;
    for (const auto& sortKey : sortingKeys) {
      VELOX_USER_CHECK_NOT_NULL(sortKey, "Sorting key cannot be null");
      VELOX_USER_CHECK(
          uniqueKeys.insert(sortKey->name()).second,
          "Duplicate sorting keys are not allowed: {}",
          sortKey->name());
    }
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const OrderByNode& other) {
      id_ = other.id();
      sortingKeys_ = other.sortingKeys();
      sortingOrders_ = other.sortingOrders();
      isPartial_ = other.isPartial();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& sortingKeys(std::vector<FieldAccessTypedExprPtr> sortingKeys) {
      sortingKeys_ = std::move(sortingKeys);
      return *this;
    }

    Builder& sortingOrders(std::vector<SortOrder> sortingOrders) {
      sortingOrders_ = std::move(sortingOrders);
      return *this;
    }

    Builder& isPartial(bool isPartial) {
      isPartial_ = isPartial;
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<OrderByNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "OrderByNode id is not set");
      VELOX_USER_CHECK(
          sortingKeys_.has_value(), "OrderByNode sortingKeys is not set");
      VELOX_USER_CHECK(
          sortingOrders_.has_value(), "OrderByNode sortingOrders is not set");
      VELOX_USER_CHECK(
          isPartial_.has_value(), "OrderByNode isPartial is not set");
      VELOX_USER_CHECK(source_.has_value(), "OrderByNode source is not set");

      return std::make_shared<OrderByNode>(
          id_.value(),
          sortingKeys_.value(),
          sortingOrders_.value(),
          isPartial_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> sortingKeys_;
    std::optional<std::vector<SortOrder>> sortingOrders_;
    std::optional<bool> isPartial_;
    std::optional<PlanNodePtr> source_;
  };

  const std::vector<FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  bool canSpill(const QueryConfig& queryConfig) const override {
    return queryConfig.orderBySpillEnabled();
  }

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  // True if this node only sorts a portion of the final result. If it is
  // true, a local merge or merge exchange is required to merge the sorted
  // runs.
  bool isPartial() const {
    return isPartial_;
  }

  std::string_view name() const override {
    return "OrderBy";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<SortOrder> sortingOrders_;
  const bool isPartial_;
  const std::vector<PlanNodePtr> sources_;
};

using OrderByNodePtr = std::shared_ptr<const OrderByNode>;

/// Represents a spatial join between two geometries. Translates to an
/// exec::SpatialJoinProbe and exec::SpatialJoinBuild. A separate
/// pipeline is produced for the build side when generating exec::Operators.
///
/// Spatial join supports "local" spatial predicates, i.e. predicates that
/// require defined proximity.  Examples include ST_Intersects or any of
/// the DE-9IM predicates except for ST_Disjoint.  It also supports
/// `ST_Distance(g1, g2) <= d`.
///
/// The local join index is a collection of bounding boxes for a quick
/// check (either "no" or "maybe"), and the actual predicate must be
/// checked for each candidate.
///
/// Currently only INNER joins are supported, but LEFT joins are planned.
class SpatialJoinNode : public PlanNode {
 public:
  SpatialJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      TypedExprPtr joinCondition,
      FieldAccessTypedExprPtr probeGeometry,
      FieldAccessTypedExprPtr buildGeometry,
      std::optional<FieldAccessTypedExprPtr> radius,
      PlanNodePtr left,
      PlanNodePtr right,
      RowTypePtr outputType);

  SpatialJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      TypedExprPtr joinCondition,
      PlanNodePtr left,
      PlanNodePtr right,
      RowTypePtr outputType);

  PlanNodePtr leftNode() const {
    return sources()[0];
  }

  PlanNodePtr rightNode() const {
    return sources()[1];
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const SpatialJoinNode& other) {
      id_ = other.id();
      joinType_ = other.joinType();
      joinCondition_ = other.joinCondition();
      probeGeometry_ = other.probeGeometry();
      buildGeometry_ = other.buildGeometry();
      radius_ = other.radius();
      VELOX_CHECK_EQ(other.sources().size(), 2);
      left_ = other.sources()[0];
      right_ = other.sources()[1];
      outputType_ = other.outputType();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& joinType(JoinType joinType) {
      joinType_ = joinType;
      return *this;
    }

    Builder& joinCondition(TypedExprPtr joinCondition) {
      joinCondition_ = std::move(joinCondition);
      return *this;
    }

    Builder& probeGeometry(FieldAccessTypedExprPtr probeGeometry) {
      probeGeometry_ = std::move(probeGeometry);
      return *this;
    }

    Builder& buildGeometry(FieldAccessTypedExprPtr buildGeometry) {
      buildGeometry_ = std::move(buildGeometry);
      return *this;
    }

    Builder& radius(FieldAccessTypedExprPtr radius) {
      radius_ = std::move(radius);
      return *this;
    }

    Builder& left(PlanNodePtr left) {
      left_ = std::move(left);
      return *this;
    }

    Builder& right(PlanNodePtr right) {
      right_ = std::move(right);
      return *this;
    }

    Builder& outputType(RowTypePtr outputType) {
      outputType_ = std::move(outputType);
      return *this;
    }

    std::shared_ptr<SpatialJoinNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "SpatialJoinNode id is not set");
      VELOX_USER_CHECK(
          left_.has_value(), "SpatialJoinNode left source is not set");
      VELOX_USER_CHECK(
          right_.has_value(), "SpatialJoinNode right source is not set");
      VELOX_USER_CHECK(
          outputType_.has_value(), "SpatialJoinNode outputType is not set");
      VELOX_USER_CHECK(
          probeGeometry_.has_value(),
          "SpatialJoinNode probe geometry is not set");
      VELOX_USER_CHECK(
          buildGeometry_.has_value(),
          "SpatialJoinNode build geometry is not set");

      VELOX_USER_CHECK(
          (probeGeometry_.has_value() && buildGeometry_.has_value()) ||
              (!probeGeometry_.has_value() && !buildGeometry_.has_value()),
          "Either probe and build geometry must both be set, or neither");

      if (probeGeometry_.has_value() && buildGeometry_.has_value()) {
        return std::make_shared<SpatialJoinNode>(
            id_.value(),
            joinType_,
            joinCondition_,
            probeGeometry_.value(),
            buildGeometry_.value(),
            radius_,
            left_.value(),
            right_.value(),
            outputType_.value());
      }

      return std::make_shared<SpatialJoinNode>(
          id_.value(),
          joinType_,
          joinCondition_,
          probeGeometry_.value(),
          buildGeometry_.value(),
          radius_,
          left_.value(),
          right_.value(),
          outputType_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    JoinType joinType_ = kDefaultJoinType;
    TypedExprPtr joinCondition_;
    std::optional<FieldAccessTypedExprPtr> probeGeometry_;
    std::optional<FieldAccessTypedExprPtr> buildGeometry_;
    std::optional<FieldAccessTypedExprPtr> radius_;
    std::optional<PlanNodePtr> left_;
    std::optional<PlanNodePtr> right_;
    std::optional<RowTypePtr> outputType_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  std::string_view name() const override {
    return "SpatialJoin";
  }

  const TypedExprPtr& joinCondition() const {
    return joinCondition_;
  }

  const FieldAccessTypedExprPtr& probeGeometry() const {
    return probeGeometry_;
  }

  const FieldAccessTypedExprPtr& buildGeometry() const {
    return buildGeometry_;
  }

  const std::optional<FieldAccessTypedExprPtr>& radius() const {
    return radius_;
  }

  JoinType joinType() const {
    return joinType_;
  }

  folly::dynamic serialize() const override;

  /// If spatial join supports this join type.
  static bool isSupported(JoinType joinType);

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  constexpr static JoinType kDefaultJoinType = JoinType::kInner;

  void addDetails(std::stringstream& stream) const override;

  const JoinType joinType_;
  const TypedExprPtr joinCondition_;
  const FieldAccessTypedExprPtr probeGeometry_;
  const FieldAccessTypedExprPtr buildGeometry_;
  const std::optional<FieldAccessTypedExprPtr> radius_;
  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

using SpatialJoinNodePtr = std::shared_ptr<const SpatialJoinNode>;

/// Joins rows with query embeddings to the entries of vector indexes nearest to
/// them. Translates to an exec::BaseVectorSearchJoinProbe and an
/// exec::BaseVectorSearchJoinBuild, which Velox builds only with
/// VELOX_ENABLE_FAISS. A separate pipeline is produced for the build side when
/// generating exec::Operators.
///
/// One side has the index rows, the other the query rows; 'indexSide' says
/// which. Each index row holds a packed local vector index over embeddings with
/// ids (see common::vectorindex::LocalVectorIndex). A vector index's codec is a
/// local index over its centroids, with cluster ids as ids. Each query row has
/// an embedding. The join runs in two steps:
///
/// 1. The equality conditions on 'leftKeys' and 'rightKeys' match each query
///    row to index rows, as in a hash join. With no keys, every query row
///    matches every index row.
/// 2. Within each match, the query row's embedding, normalized for the metric,
///    is searched in the index row's index for its 'k' nearest embeddings. A
///    query row matching several index rows gets up to 'k' from each.
///
/// Each embedding found gives an output row of the query row's and the index
/// row's columns, the embedding's id and its score: the similarity the metric
/// defines, where larger is nearer. Rows with a null key, query rows with a
/// null embedding and index rows with a null index match nothing. An outer
/// join, left with the query rows on the left or right with the query rows on
/// the right, outputs a query row that finds no embeddings once, with nulls
/// for the index row's columns, the id and the score. A join may not preserve
/// the index rows.
/// All query embeddings must have the same length and all indexes the same
/// dimension, equal to it, and no embedding may have a null element; a
/// violation is a user error. Every query row is checked, whether it matches
/// an index row or not. An index row that matches no query row may not be
/// read.
///
/// The build side, the right, is held in memory and the probe side, the left,
/// streams. With the index rows on the build side, each probe batch of query
/// rows is searched in the indexes it matches. With the index rows on the
/// probe side, each streaming index is searched with the query rows it
/// matches, and an index row is decoded once per probe batch.
///
/// Unlike the joins isPreservingProbeOrder() accepts, the join does not
/// preserve the order of the probe rows within an input batch: it outputs the
/// results of one local index at a time.
class VectorSearchJoinNode : public PlanNode {
 public:
  /// The side of the join with the index rows: the probe side, the left, or
  /// the build side, the right.
  enum class IndexSide { kProbe, kBuild };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(IndexSide);

  /// @param indexSide The side with the index rows. The other side has the
  /// query rows.
  /// @param embedding Column of the query side, of type ARRAY(REAL), with the
  /// query embedding.
  /// @param index Column of the index side, of type VARBINARY, with the packed
  /// local index. It may not appear in the output.
  /// @param format The format of the local indexes: its name in the query's
  /// common::vectorindex::LocalVectorIndexFormats registry.
  /// @param metric The metric the indexes were built for.
  /// @param k The number of embeddings to find in each matching index, at
  /// least 1. At most the size of the index are found.
  /// @param searchOptions Search settings that override the ones recorded in
  /// the indexes. Their keys and values are the format's.
  /// @param idName Name of the output column with the id of each embedding
  /// found, of type BIGINT. Not set if the output does not include it.
  /// @param scoreName Name of the output column with the score of each
  /// embedding found, of type REAL. Not set if the output does not include it.
  /// @param outputType Left and right columns, and the id and score columns,
  /// in any order.
  VectorSearchJoinNode(
      const PlanNodeId& id,
      JoinType joinType,
      std::vector<FieldAccessTypedExprPtr> leftKeys,
      std::vector<FieldAccessTypedExprPtr> rightKeys,
      IndexSide indexSide,
      FieldAccessTypedExprPtr embedding,
      FieldAccessTypedExprPtr index,
      std::string format,
      common::vectorindex::VectorIndexMetric metric,
      int64_t k,
      std::vector<std::pair<std::string, std::string>> searchOptions,
      std::optional<std::string> idName,
      std::optional<std::string> scoreName,
      PlanNodePtr left,
      PlanNodePtr right,
      RowTypePtr outputType);

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  std::string_view name() const override {
    return "VectorSearchJoin";
  }

  JoinType joinType() const {
    return joinType_;
  }

  const std::vector<FieldAccessTypedExprPtr>& leftKeys() const {
    return leftKeys_;
  }

  const std::vector<FieldAccessTypedExprPtr>& rightKeys() const {
    return rightKeys_;
  }

  IndexSide indexSide() const {
    return indexSide_;
  }

  bool isIndexOnBuild() const {
    return indexSide_ == IndexSide::kBuild;
  }

  const RowTypePtr& probeType() const {
    return sources_[0]->outputType();
  }

  const RowTypePtr& buildType() const {
    return sources_[1]->outputType();
  }

  /// The query embedding column: a column of the side opposite the index.
  const FieldAccessTypedExprPtr& embedding() const {
    return embedding_;
  }

  /// The packed local index column: a column of the side indexSide() names.
  const FieldAccessTypedExprPtr& index() const {
    return index_;
  }

  const std::string& format() const {
    return format_;
  }

  common::vectorindex::VectorIndexMetric metric() const {
    return metric_;
  }

  int64_t k() const {
    return k_;
  }

  const std::vector<std::pair<std::string, std::string>>& searchOptions()
      const {
    return searchOptions_;
  }

  const std::optional<std::string>& idName() const {
    return idName_;
  }

  const std::optional<std::string>& scoreName() const {
    return scoreName_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const JoinType joinType_;
  const std::vector<FieldAccessTypedExprPtr> leftKeys_;
  const std::vector<FieldAccessTypedExprPtr> rightKeys_;
  const IndexSide indexSide_;
  const FieldAccessTypedExprPtr embedding_;
  const FieldAccessTypedExprPtr index_;
  const std::string format_;
  const common::vectorindex::VectorIndexMetric metric_;
  const int64_t k_;
  const std::vector<std::pair<std::string, std::string>> searchOptions_;
  const std::optional<std::string> idName_;
  const std::optional<std::string> scoreName_;
  const std::vector<PlanNodePtr> sources_;
  const RowTypePtr outputType_;
};

using VectorSearchJoinNodePtr = std::shared_ptr<const VectorSearchJoinNode>;

class TopNNode : public PlanNode {
 public:
  TopNNode(
      const PlanNodeId& id,
      const std::vector<FieldAccessTypedExprPtr>& sortingKeys,
      const std::vector<SortOrder>& sortingOrders,
      int64_t count,
      bool isPartial,
      const PlanNodePtr& source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const TopNNode& other) {
      id_ = other.id();
      sortingKeys_ = other.sortingKeys();
      sortingOrders_ = other.sortingOrders();
      count_ = other.count();
      isPartial_ = other.isPartial();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& sortingKeys(std::vector<FieldAccessTypedExprPtr> sortingKeys) {
      sortingKeys_ = std::move(sortingKeys);
      return *this;
    }

    Builder& sortingOrders(std::vector<SortOrder> sortingOrders) {
      sortingOrders_ = std::move(sortingOrders);
      return *this;
    }

    Builder& count(int64_t count) {
      count_ = count;
      return *this;
    }

    Builder& isPartial(bool isPartial) {
      isPartial_ = isPartial;
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<TopNNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "TopNNode id is not set");
      VELOX_USER_CHECK(
          sortingKeys_.has_value(), "TopNNode sortingKeys is not set");
      VELOX_USER_CHECK(
          sortingOrders_.has_value(), "TopNNode sortingOrders is not set");
      VELOX_USER_CHECK(count_.has_value(), "TopNNode count is not set");
      VELOX_USER_CHECK(isPartial_.has_value(), "TopNNode isPartial is not set");
      VELOX_USER_CHECK(source_.has_value(), "TopNNode source is not set");

      return std::make_shared<TopNNode>(
          id_.value(),
          sortingKeys_.value(),
          sortingOrders_.value(),
          count_.value(),
          isPartial_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> sortingKeys_;
    std::optional<std::vector<SortOrder>> sortingOrders_;
    std::optional<int64_t> count_;
    std::optional<bool> isPartial_;
    std::optional<PlanNodePtr> source_;
  };

  const std::vector<FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  int64_t count() const {
    return count_;
  }

  bool isPartial() const {
    return isPartial_;
  }

  std::string_view name() const override {
    return "TopN";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<SortOrder> sortingOrders_;
  const int64_t count_;
  const bool isPartial_;
  const std::vector<PlanNodePtr> sources_;
};

using TopNNodePtr = std::shared_ptr<const TopNNode>;

class LimitNode : public PlanNode {
 public:
  // @param isPartial Boolean indicating whether Limit node generates partial
  // results on local workers or finalizes the partial results from `PARTIAL`
  // nodes.
  LimitNode(
      const PlanNodeId& id,
      int64_t offset,
      int64_t count,
      bool isPartial,
      const PlanNodePtr& source)
      : PlanNode(id),
        offset_(offset),
        count_(count),
        isPartial_(isPartial),
        sources_{source} {
    VELOX_CHECK_GT(
        count,
        0,
        "Limit must specify greater than zero number of rows to keep");
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const LimitNode& other) {
      id_ = other.id();
      offset_ = other.offset();
      count_ = other.count();
      isPartial_ = other.isPartial();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& offset(int64_t offset) {
      offset_ = offset;
      return *this;
    }

    Builder& count(int64_t count) {
      count_ = count;
      return *this;
    }

    Builder& isPartial(bool isPartial) {
      isPartial_ = isPartial;
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<LimitNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "LimitNode id is not set");
      VELOX_USER_CHECK(offset_.has_value(), "LimitNode offset is not set");
      VELOX_USER_CHECK(count_.has_value(), "LimitNode count is not set");
      VELOX_USER_CHECK(
          isPartial_.has_value(), "LimitNode isPartial is not set");
      VELOX_USER_CHECK(source_.has_value(), "LimitNode source is not set");

      return std::make_shared<LimitNode>(
          id_.value(),
          offset_.value(),
          count_.value(),
          isPartial_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<int64_t> offset_;
    std::optional<int64_t> count_;
    std::optional<bool> isPartial_;
    std::optional<PlanNodePtr> source_;
  };

  bool supportsBarrier() const override {
    return true;
  }

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  int64_t offset() const {
    return offset_;
  }

  int64_t count() const {
    return count_;
  }

  bool requiresSingleThread() const override {
    return !isPartial_;
  }

  bool isPartial() const {
    return isPartial_;
  }

  std::string_view name() const override {
    return "Limit";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const int64_t offset_;
  const int64_t count_;
  const bool isPartial_;
  const std::vector<PlanNodePtr> sources_;
};

using LimitNodePtr = std::shared_ptr<const LimitNode>;

/// Expands arrays and maps into separate columns. Arrays are expanded into a
/// single column, and maps are expanded into two columns (key, value). Can be
/// used to expand multiple columns. In this case will produce as many rows as
/// the highest cardinality array or map (the other columns are padded with
/// nulls). Optionally can produce an ordinality column that specifies the row
/// number starting with 1.
class UnnestNode : public PlanNode {
 public:
  /// @param replicateVariables Inputs that are projected as is
  /// @param unnestVariables Inputs that are unnested. Must be of type ARRAY
  /// or MAP.
  /// @param unnestNames Names to use for unnested outputs: one name for each
  /// array (element); two names for each map (key and value). The output
  /// names must appear in the same order as unnestVariables. A std::nullopt
  /// entry prunes the corresponding output column (not emitted, not
  /// materialized).
  /// @param ordinalityName Optional name for the ordinality columns. If not
  /// present, ordinality column is not produced.
  /// @param markerName Optional name for column which indicates whether an
  /// output row has non-empty unnested value. If not present, marker column is
  /// not provided and the unnest operator also skips producing output rows
  /// with empty unnest value.
  /// @param splitOutput Optional flag to control whether it should output 1
  /// batch for each input batch, or split output batches if they are too large.
  /// If true, output is split into batches according to Operator's
  /// outputBatchRows logic. If false, output is not split and output batches
  /// match input batches 1:1. If not set, defaults to the value of the
  /// unnest_split_output config in the QueryConfig.
  UnnestNode(
      const PlanNodeId& id,
      std::vector<FieldAccessTypedExprPtr> replicateVariables,
      std::vector<FieldAccessTypedExprPtr> unnestVariables,
      std::vector<std::optional<std::string>> unnestNames,
      std::optional<std::string> ordinalityName,
      std::optional<std::string> markerName,
      const PlanNodePtr& source);

  UnnestNode(
      const PlanNodeId& id,
      std::vector<FieldAccessTypedExprPtr> replicateVariables,
      std::vector<FieldAccessTypedExprPtr> unnestVariables,
      std::vector<std::optional<std::string>> unnestNames,
      std::optional<std::string> ordinalityName,
      std::optional<std::string> markerName,
      std::optional<bool> splitOutput,
      const PlanNodePtr& source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const UnnestNode& other) {
      id_ = other.id();
      replicateVariables_ = other.replicateVariables();
      unnestVariables_ = other.unnestVariables();
      unnestNames_ = other.unnestNames_;
      ordinalityName_ = other.ordinalityName_;
      markerName_ = other.markerName_;
      splitOutput_ = other.splitOutput_;
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& replicateVariables(
        std::vector<FieldAccessTypedExprPtr> replicateVariables) {
      replicateVariables_ = std::move(replicateVariables);
      return *this;
    }

    Builder& unnestVariables(
        std::vector<FieldAccessTypedExprPtr> unnestVariables) {
      unnestVariables_ = std::move(unnestVariables);
      return *this;
    }

    Builder& unnestNames(std::vector<std::optional<std::string>> unnestNames) {
      unnestNames_ = std::move(unnestNames);
      return *this;
    }

    Builder& ordinalityName(std::optional<std::string> ordinalityName) {
      ordinalityName_ = std::move(ordinalityName);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    Builder& markerName(std::optional<std::string> markerName) {
      markerName_ = std::move(markerName);
      return *this;
    }

    Builder& splitOutput(std::optional<bool> splitOutput) {
      splitOutput_ = splitOutput;
      return *this;
    }

    std::shared_ptr<UnnestNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "UnnestNode id is not set");
      VELOX_USER_CHECK(
          replicateVariables_.has_value(),
          "UnnestNode replicateVariables is not set");
      VELOX_USER_CHECK(
          unnestVariables_.has_value(),
          "UnnestNode unnestVariables is not set");
      VELOX_USER_CHECK(
          unnestNames_.has_value(), "UnnestNode unnestNames is not set");
      VELOX_USER_CHECK(source_.has_value(), "UnnestNode source is not set");

      return std::make_shared<UnnestNode>(
          id_.value(),
          replicateVariables_.value(),
          unnestVariables_.value(),
          unnestNames_.value(),
          ordinalityName_,
          markerName_,
          splitOutput_,
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> replicateVariables_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> unnestVariables_;
    std::optional<std::vector<std::optional<std::string>>> unnestNames_;
    std::optional<std::string> ordinalityName_;
    std::optional<std::string> markerName_;
    std::optional<PlanNodePtr> source_;
    std::optional<bool> splitOutput_;
  };

  bool supportsBarrier() const override {
    return true;
  }

  /// The order of columns in the output is: replicated columns (in the order
  /// specified), unnested columns (in the order specified, for maps: key
  /// comes before value), optional ordinality column.
  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const std::vector<FieldAccessTypedExprPtr>& replicateVariables() const {
    return replicateVariables_;
  }

  const std::vector<FieldAccessTypedExprPtr>& unnestVariables() const {
    return unnestVariables_;
  }

  const std::vector<std::optional<std::string>>& unnestNames() const {
    return unnestNames_;
  }

  const std::optional<std::string>& ordinalityName() const {
    return ordinalityName_;
  }

  bool hasOrdinality() const {
    return ordinalityName_.has_value();
  }

  const std::optional<std::string>& markerName() const {
    return markerName_;
  }

  bool hasMarker() const {
    return markerName_.has_value();
  }

  const std::optional<bool>& splitOutput() const {
    return splitOutput_;
  }

  std::string_view name() const override {
    return "Unnest";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<FieldAccessTypedExprPtr> replicateVariables_;
  const std::vector<FieldAccessTypedExprPtr> unnestVariables_;
  const std::vector<std::optional<std::string>> unnestNames_;
  const std::optional<std::string> ordinalityName_;
  const std::optional<std::string> markerName_;
  const std::optional<bool> splitOutput_;
  const std::vector<PlanNodePtr> sources_;
  RowTypePtr outputType_;
};

using UnnestNodePtr = std::shared_ptr<const UnnestNode>;

/// Checks that input contains at most one row. Return that row as is. If
/// input is empty, returns a single row with all values set to null. If input
/// contains more than one row raises an exception.
///
/// This plan node is used in query plans that use non-correlated sub-queries.
class EnforceSingleRowNode : public PlanNode {
 public:
  EnforceSingleRowNode(const PlanNodeId& id, PlanNodePtr source)
      : PlanNode(id), sources_{std::move(source)} {}

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const EnforceSingleRowNode& other) {
      id_ = other.id();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<EnforceSingleRowNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "EnforceSingleRowNode id is not set");
      VELOX_USER_CHECK(
          source_.has_value(), "EnforceSingleRowNode source is not set");

      return std::make_shared<EnforceSingleRowNode>(
          id_.value(), source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<PlanNodePtr> source_;
  };

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  /// Validates that input produces exactly one row, so the pipeline must
  /// observe all rows sequentially on a single driver. Multiple drivers
  /// would each independently produce a row (or NULL on empty input),
  /// breaking the single-row contract.
  bool requiresSingleThread() const override {
    return true;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  std::string_view name() const override {
    return "EnforceSingleRow";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<PlanNodePtr> sources_;
};

using EnforceSingleRowNodePtr = std::shared_ptr<const EnforceSingleRowNode>;

/// Adds a new column named `idName` at the end of the input columns
/// with unique int64_t value per input row.
///
/// 64-bit unique id is built in following way:
///  - high 24 bits - task unique id
///  - low 40 bits - operator counter value
///
/// The task unique id ensures the generated id is unique across all the tasks
/// executing the same query stage in a distributed query. It is supplied by the
/// executing Task via PlanFragment::taskUniqueId.
class AssignUniqueIdNode : public PlanNode {
 public:
  AssignUniqueIdNode(
      const PlanNodeId& id,
      const std::string& idName,
      PlanNodePtr source);

  bool supportsBarrier() const override {
    return true;
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const AssignUniqueIdNode& other) {
      id_ = other.id();
      idName_ = other.outputType()->names().back();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& idName(std::string idName) {
      idName_ = std::move(idName);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<AssignUniqueIdNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "AssignUniqueIdNode id not set");
      VELOX_USER_CHECK(
          idName_.has_value(), "AssignUniqueIdNode idName not set");
      VELOX_USER_CHECK(
          source_.has_value(), "AssignUniqueIdNode source is not set");

      return std::make_shared<AssignUniqueIdNode>(
          id_.value(), idName_.value(), source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::string> idName_;
    std::optional<PlanNodePtr> source_;
  };

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  std::string_view name() const override {
    return "AssignUniqueId";
  }

  int32_t taskUniqueId() const {
    return taskUniqueId_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  // Builds the output row type: the source columns followed by the BIGINT id
  // column named 'idName'.
  static RowTypePtr makeOutputType(
      const PlanNodePtr& source,
      const std::string& idName);

  void addDetails(std::stringstream& stream) const override;

  const int32_t taskUniqueId_;
  const std::vector<PlanNodePtr> sources_;
  RowTypePtr outputType_;
};

using AssignUniqueIdNodePtr = std::shared_ptr<const AssignUniqueIdNode>;

/// PlanNode used for evaluating Sql window functions.
/// All window functions evaluated in the operator have the same
/// window spec (partition keys + order columns).
/// If no partition keys are specified, then all input rows
/// are considered to be in a single partition.
/// If no order by columns are specified, then the input rows order
/// is non-deterministic.
/// Each window function also has a frame which specifies the sliding
/// window over which it is computed. The frame
/// could be RANGE (based on peers which are all rows with the same
/// ORDER BY value) or ROWS (position based).
/// The frame bound types are CURRENT_ROW, (expression or UNBOUNDED)
/// ROWS_PRECEDING and (expression or UNBOUNDED) ROWS_FOLLOWING.
/// The WindowNode has one passthrough output column for each input
/// column followed by the results of the window functions.
class WindowNode : public PlanNode {
 public:
  enum class WindowType { kRange, kRows };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(WindowType)

  enum class BoundType {
    kUnboundedPreceding,
    kPreceding,
    kCurrentRow,
    kFollowing,
    kUnboundedFollowing
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(BoundType)

  /// Window frames can be ROW or RANGE type.
  /// Frame bounds can be CURRENT ROW, UNBOUNDED PRECEDING(FOLLOWING)
  /// and k PRECEDING(FOLLOWING). K could be a constant or column.
  ///
  /// k has to be of integer or bigint type.
  struct Frame {
    WindowType type;
    BoundType startType;
    TypedExprPtr startValue;
    BoundType endType;
    TypedExprPtr endValue;

    folly::dynamic serialize() const;

    static Frame deserialize(const folly::dynamic& obj);
  };

  struct Function {
    CallTypedExprPtr functionCall;
    Frame frame;
    bool ignoreNulls;

    folly::dynamic serialize() const;

    static Function deserialize(const folly::dynamic& obj);
  };

  /// @param windowColumnNames specifies the output column
  /// names for each window function column. So
  /// windowColumnNames.length() = windowFunctions.length().
  WindowNode(
      PlanNodeId id,
      std::vector<FieldAccessTypedExprPtr> partitionKeys,
      std::vector<FieldAccessTypedExprPtr> sortingKeys,
      std::vector<SortOrder> sortingOrders,
      std::vector<std::string> windowColumnNames,
      std::vector<Function> windowFunctions,
      bool inputsSorted,
      PlanNodePtr source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const WindowNode& other) {
      id_ = other.id();
      partitionKeys_ = other.partitionKeys();
      sortingKeys_ = other.sortingKeys();
      sortingOrders_ = other.sortingOrders();
      windowColumnNames_ = other.windowColumnNames_;
      windowFunctions_ = other.windowFunctions();
      inputsSorted_ = other.inputsSorted();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& partitionKeys(std::vector<FieldAccessTypedExprPtr> partitionKeys) {
      partitionKeys_ = std::move(partitionKeys);
      return *this;
    }

    Builder& sortingKeys(std::vector<FieldAccessTypedExprPtr> sortingKeys) {
      sortingKeys_ = std::move(sortingKeys);
      return *this;
    }

    Builder& sortingOrders(std::vector<SortOrder> sortingOrders) {
      sortingOrders_ = std::move(sortingOrders);
      return *this;
    }

    Builder& windowColumnNames(std::vector<std::string> windowColumNames) {
      windowColumnNames_ = std::move(windowColumNames);
      return *this;
    }

    Builder& windowFunctions(
        std::vector<WindowNode::Function> windowFunctions) {
      windowFunctions_ = std::move(windowFunctions);
      return *this;
    }

    Builder& inputsSorted(bool inputsSorted) {
      inputsSorted_ = inputsSorted;
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<WindowNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "WindowNode id is not set");
      VELOX_USER_CHECK(
          partitionKeys_.has_value(), "WindowNode partitionKeys is not set");
      VELOX_USER_CHECK(
          sortingKeys_.has_value(), "WindowNode sortingKeys is not set");
      VELOX_USER_CHECK(
          sortingOrders_.has_value(), "WindowNode sortingOrders is not set");
      VELOX_USER_CHECK(
          windowColumnNames_.has_value(),
          "WindowNode windowColumnNames is not set");
      VELOX_USER_CHECK(
          windowFunctions_.has_value(),
          "WindowNode windowFunctions is not set");
      VELOX_USER_CHECK(
          inputsSorted_.has_value(), "WindowNode inputsSorted is not set");
      VELOX_USER_CHECK(source_.has_value(), "WindowNode source is not set");

      return std::make_shared<WindowNode>(
          id_.value(),
          partitionKeys_.value(),
          sortingKeys_.value(),
          sortingOrders_.value(),
          windowColumnNames_.value(),
          windowFunctions_.value(),
          inputsSorted_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> partitionKeys_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> sortingKeys_;
    std::optional<std::vector<SortOrder>> sortingOrders_;
    std::optional<std::vector<std::string>> windowColumnNames_;
    std::optional<std::vector<WindowNode::Function>> windowFunctions_;
    std::optional<bool> inputsSorted_;
    std::optional<PlanNodePtr> source_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  /// The outputType is the concatenation of the input columns
  /// with the output columns of each window function.
  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  bool canSpill(const QueryConfig& queryConfig) const override {
    // No partitioning keys means the whole input is one big partition. In
    // this case, spilling is not helpful because we need to have a full
    // partition in memory to produce results.
    return !partitionKeys_.empty() && !inputsSorted_ &&
        queryConfig.windowSpillEnabled();
  }

  const RowTypePtr& inputType() const {
    return sources_[0]->outputType();
  }

  const std::vector<FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  const std::vector<FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  const std::vector<Function>& windowFunctions() const {
    return windowFunctions_;
  }

  bool inputsSorted() const {
    return inputsSorted_;
  }

  std::string_view name() const override {
    return "Window";
  }

  const std::vector<std::string>& windowColumnNames() const {
    return windowColumnNames_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<FieldAccessTypedExprPtr> partitionKeys_;

  const std::vector<FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<SortOrder> sortingOrders_;

  const std::vector<std::string> windowColumnNames_;
  const std::vector<Function> windowFunctions_;

  const bool inputsSorted_;

  const std::vector<PlanNodePtr> sources_;

  const RowTypePtr outputType_;
};

using WindowNodePtr = std::shared_ptr<const WindowNode>;

/// Optimized version of a WindowNode for a single row_number function with an
/// optional limit and no sorting.
/// The output of this node contains all input columns followed by an optional
/// 'rowNumberColumnName' BIGINT column.
class RowNumberNode : public PlanNode {
 public:
  /// @param partitionKeys Partitioning keys. May be empty.
  /// @param rowNumberColumnName Optional name of the column containing row
  /// numbers. If not specified, the output doesn't include 'row number'
  /// column. This is used when computing partial results.
  /// @param limit Optional per-partition limit. If specified, the number of
  /// rows produced by this node will not exceed this value for any given
  /// partition. Extra rows will be dropped.
  RowNumberNode(
      PlanNodeId id,
      std::vector<FieldAccessTypedExprPtr> partitionKeys,
      const std::optional<std::string>& rowNumberColumnName,
      std::optional<int32_t> limit,
      PlanNodePtr source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const RowNumberNode& other) {
      id_ = other.id();
      partitionKeys_ = other.partitionKeys();
      rowNumberColumnName_ = other.generateRowNumber()
          ? std::make_optional(other.outputType()->names().back())
          : std::nullopt;
      limit_ = other.limit();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& partitionKeys(std::vector<FieldAccessTypedExprPtr> partitionKeys) {
      partitionKeys_ = std::move(partitionKeys);
      return *this;
    }

    Builder& rowNumberColumnName(
        std::optional<std::string> rowNumberColumnName) {
      rowNumberColumnName_ = std::move(rowNumberColumnName);
      return *this;
    }

    Builder& limit(std::optional<int32_t> limit) {
      limit_ = limit;
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<RowNumberNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "RowNumberNode id is not set");
      VELOX_USER_CHECK(
          partitionKeys_.has_value(), "RowNumberNode partitionKeys is not set");
      VELOX_USER_CHECK(
          rowNumberColumnName_.has_value(),
          "RowNumberNode rowNumberColumnName is not set");
      VELOX_USER_CHECK(limit_.has_value(), "RowNumberNode limit is not set");
      VELOX_USER_CHECK(source_.has_value(), "RowNumberNode source is not set");

      return std::make_shared<RowNumberNode>(
          id_.value(),
          partitionKeys_.value(),
          rowNumberColumnName_.value(),
          limit_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> partitionKeys_;
    std::optional<std::optional<std::string>> rowNumberColumnName_;
    std::optional<std::optional<int32_t>> limit_;
    std::optional<PlanNodePtr> source_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  bool canSpill(const QueryConfig& queryConfig) const override {
    return !partitionKeys_.empty() && queryConfig.rowNumberSpillEnabled();
  }

  const std::vector<FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  std::optional<int32_t> limit() const {
    return limit_;
  }

  bool generateRowNumber() const {
    return outputType_->size() > sources_[0]->outputType()->size();
  }

  std::string_view name() const override {
    return "RowNumber";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<FieldAccessTypedExprPtr> partitionKeys_;

  const std::optional<int32_t> limit_;

  const std::vector<PlanNodePtr> sources_;

  const RowTypePtr outputType_;
};

using RowNumberNodePtr = std::shared_ptr<const RowNumberNode>;

/// Marks unique rows based on a set of distinct keys. Always produces
/// masks.size() + 1 boolean marker columns:
///
/// markers[0]: no-mask marker — true for the first occurrence of each distinct
/// key combination, regardless of any mask.
///
/// markers[i+1]: per-mask marker — true for the first occurrence of each
/// distinct key combination where masks[i] is true.
///
/// When masks is empty (single-marker mode), only the no-mask marker is
/// produced.
class MarkDistinctNode : public PlanNode {
 public:
  /// Constructs a single-marker MarkDistinct node.
  /// @param markerName Name of the output boolean marker column.
  /// @param distinctKeys Columns to check for distinct values.
  MarkDistinctNode(
      PlanNodeId id,
      std::string markerName,
      std::vector<FieldAccessTypedExprPtr> distinctKeys,
      PlanNodePtr source);

  /// Constructs a MarkDistinct node that produces one no-mask marker followed
  /// by one marker per mask column.
  /// @param markerNames Names of output boolean marker columns. Must have
  ///   exactly masks.size() + 1 entries.
  /// @param distinctKeys Columns to check for distinct values.
  /// @param masks Boolean input columns used as masks. Can be empty.
  MarkDistinctNode(
      PlanNodeId id,
      std::vector<std::string> markerNames,
      std::vector<FieldAccessTypedExprPtr> distinctKeys,
      std::vector<FieldAccessTypedExprPtr> masks,
      PlanNodePtr source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const MarkDistinctNode& other) {
      id_ = other.id();
      markerNames_ = other.markerNames();
      masks_ = other.masks();
      distinctKeys_ = other.distinctKeys();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& markerNames(std::vector<std::string> markerNames) {
      markerNames_ = std::move(markerNames);
      return *this;
    }

    Builder& masks(std::vector<FieldAccessTypedExprPtr> masks) {
      masks_ = std::move(masks);
      return *this;
    }

    Builder& distinctKeys(std::vector<FieldAccessTypedExprPtr> distinctKeys) {
      distinctKeys_ = std::move(distinctKeys);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<MarkDistinctNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "MarkDistinctNode id is not set");
      VELOX_USER_CHECK(
          markerNames_.has_value(), "MarkDistinctNode markerNames is not set");
      VELOX_USER_CHECK(
          distinctKeys_.has_value(),
          "MarkDistinctNode distinctKeys is not set");
      VELOX_USER_CHECK(
          source_.has_value(), "MarkDistinctNode source is not set");

      return std::make_shared<MarkDistinctNode>(
          id_.value(),
          markerNames_.value(),
          distinctKeys_.value(),
          masks_.value_or(std::vector<FieldAccessTypedExprPtr>{}),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<std::string>> markerNames_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> masks_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> distinctKeys_;
    std::optional<PlanNodePtr> source_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  /// The outputType is the concatenation of the input columns and mask
  /// column.
  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  std::string_view name() const override {
    return "MarkDistinct";
  }

  bool canSpill(const QueryConfig& queryConfig) const override {
    return queryConfig.markDistinctSpillEnabled();
  }

  /// Returns the no-mask marker name (markerNames[0]). Retained for callers
  /// not yet migrated to markerNames(); to be removed in a follow-up.
  [[deprecated("Use markerNames()[0]")]] const std::string& markerName() const {
    return markerNames_[0];
  }

  /// Returns all marker names: [0] is the no-mask marker, [1..N] correspond
  /// to masks[0..N-1]. The constructor invariant markerNames_.size() ==
  /// masks_.size() + 1 guarantees this is always non-empty.
  const std::vector<std::string>& markerNames() const {
    return markerNames_;
  }

  /// Returns mask column references. Empty for single-marker mode.
  const std::vector<FieldAccessTypedExprPtr>& masks() const {
    return masks_;
  }

  const std::vector<FieldAccessTypedExprPtr>& distinctKeys() const {
    return distinctKeys_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  // markerNames_[0] is the no-mask marker; markerNames_[i+1] corresponds to
  // masks_[i]. Always has masks_.size() + 1 entries.
  const std::vector<std::string> markerNames_;

  // Mask channel references. Empty in single-marker mode.
  const std::vector<FieldAccessTypedExprPtr> masks_;

  const std::vector<FieldAccessTypedExprPtr> distinctKeys_;

  const std::vector<PlanNodePtr> sources_;

  const RowTypePtr outputType_;
};

using MarkDistinctNodePtr = std::shared_ptr<const MarkDistinctNode>;

/// Checks that input rows have unique values in the specified key columns.
/// Passes through all input rows unchanged. Raises an exception if duplicate
/// key values are detected.
///
/// Used to validate uniqueness constraints, such as ensuring a scalar subquery
/// returns at most one row per group.
///
class EnforceDistinctNode : public PlanNode {
 public:
  /// @param distinctKeys Columns that must have unique values.
  /// @param preGroupedKeys Subset of distinctKeys that input is already
  /// clustered on. When preGroupedKeys equals distinctKeys, a streaming
  /// implementation is used that compares consecutive rows instead of using a
  /// hash table.
  /// @param errorMessage Custom error message to show when duplicates are
  /// found.
  EnforceDistinctNode(
      PlanNodeId id,
      std::vector<FieldAccessTypedExprPtr> distinctKeys,
      std::vector<FieldAccessTypedExprPtr> preGroupedKeys,
      std::string errorMessage,
      PlanNodePtr source);

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }

  std::string_view name() const override {
    return "EnforceDistinct";
  }

  const std::vector<FieldAccessTypedExprPtr>& distinctKeys() const {
    return distinctKeys_;
  }

  const std::vector<FieldAccessTypedExprPtr>& preGroupedKeys() const {
    return preGroupedKeys_;
  }

  /// Returns true if all distinct keys are pre-grouped, meaning input is
  /// clustered on distinct keys and streaming enforcement can be used.
  bool isPreGrouped() const {
    return preGroupedKeys_.size() == distinctKeys_.size();
  }

  const std::string& errorMessage() const {
    return errorMessage_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<FieldAccessTypedExprPtr> distinctKeys_;
  const std::vector<FieldAccessTypedExprPtr> preGroupedKeys_;
  const std::string errorMessage_;
  const std::vector<PlanNodePtr> sources_;
};

using EnforceDistinctNodePtr = std::shared_ptr<const EnforceDistinctNode>;

/// The MarkSorted operator marks rows where the sort key changes.
/// The result is put in a new markerName column alongside the original input.
/// The first row is always marked true. Subsequent rows are marked true if
/// they compare as sorted relative to the previous row based on sortingKeys
/// and sortingOrders.
/// @param markerName Name of the output marker channel.
/// @param sortingKeys Keys to check for sorted order.
/// @param sortingOrders Sort orders (ascending/descending, nulls first/last).
class MarkSortedNode : public PlanNode {
 public:
  MarkSortedNode(
      PlanNodeId id,
      std::string markerName,
      std::vector<FieldAccessTypedExprPtr> sortingKeys,
      std::vector<SortOrder> sortingOrders,
      PlanNodePtr source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const MarkSortedNode& other) {
      id_ = other.id();
      markerName_ = other.markerName();
      sortingKeys_ = other.sortingKeys();
      sortingOrders_ = other.sortingOrders();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& markerName(std::string markerName) {
      markerName_ = std::move(markerName);
      return *this;
    }

    Builder& sortingKeys(std::vector<FieldAccessTypedExprPtr> sortingKeys) {
      sortingKeys_ = std::move(sortingKeys);
      return *this;
    }

    Builder& sortingOrders(std::vector<SortOrder> sortingOrders) {
      sortingOrders_ = std::move(sortingOrders);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<MarkSortedNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "MarkSortedNode id is not set");
      VELOX_USER_CHECK(
          markerName_.has_value(), "MarkSortedNode markerName is not set");
      VELOX_USER_CHECK(
          sortingKeys_.has_value(), "MarkSortedNode sortingKeys is not set");
      VELOX_USER_CHECK(
          sortingOrders_.has_value(),
          "MarkSortedNode sortingOrders is not set");
      VELOX_USER_CHECK(source_.has_value(), "MarkSortedNode source is not set");

      return std::make_shared<MarkSortedNode>(
          id_.value(),
          markerName_.value(),
          sortingKeys_.value(),
          sortingOrders_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::string> markerName_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> sortingKeys_;
    std::optional<std::vector<SortOrder>> sortingOrders_;
    std::optional<PlanNodePtr> source_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  /// The outputType is the concatenation of the input columns and marker
  /// column.
  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  std::string_view name() const override {
    return "MarkSorted";
  }

  const std::string& markerName() const {
    return markerName_;
  }

  const std::vector<FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::string markerName_;

  const std::vector<FieldAccessTypedExprPtr> sortingKeys_;

  const std::vector<SortOrder> sortingOrders_;

  const std::vector<PlanNodePtr> sources_;

  const RowTypePtr outputType_;
};

using MarkSortedNodePtr = std::shared_ptr<const MarkSortedNode>;

/// Passes input columns through and computes global aggregates over its input
/// on the side, for the task's caller. Each operator instance computes the
/// aggregates' partial (intermediate) state over the rows it sees and hands
/// that one row to the task's onObserved callback, keyed by this node's id. The
/// caller merges the partial rows of all drivers and tasks with a final
/// aggregation.
///
/// Aggregate inputs and masks are input columns, and inputs may also be
/// constants; the aggregates take no DISTINCT or ordering. Each aggregate's
/// call type is its intermediate type, as for a partial AggregationNode.
class ObserveNode : public PlanNode {
 public:
  /// @param outputType The input columns the node passes through, a subset of
  /// its input in any order. Columns only the aggregates read can be left out.
  ObserveNode(
      PlanNodeId id,
      std::vector<std::string> aggregateNames,
      std::vector<AggregationNode::Aggregate> aggregates,
      RowTypePtr outputType,
      PlanNodePtr source);

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  std::string_view name() const override {
    return "Observe";
  }

  const std::vector<std::string>& aggregateNames() const {
    return aggregateNames_;
  }

  const std::vector<AggregationNode::Aggregate>& aggregates() const {
    return aggregates_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::vector<std::string> aggregateNames_;

  const std::vector<AggregationNode::Aggregate> aggregates_;

  const RowTypePtr outputType_;

  const std::vector<PlanNodePtr> sources_;
};

using ObserveNodePtr = std::shared_ptr<const ObserveNode>;

/// Optimized version of a WindowNode for a single row_number, rank or
/// dense_rank function with a limit over sorted partitions. The output of this
/// node contains all input columns followed by an optional
/// 'rowNumberColumnName' BIGINT column, with rows within each partition emitted
/// in ascending order of sorting keys (matching WindowNode).
/// TODO: This node will be renamed to TopNRank or TopNRowNode once all the
/// support for handling rank and dense_rank is committed to Velox.
class TopNRowNumberNode : public PlanNode {
 public:
  enum class RankFunction {
    kRowNumber,
    kRank,
    kDenseRank,
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(RankFunction);

  /// @param rankFunction RanksFunction (row_number, rank, dense_rank) for TopN.
  /// @param partitionKeys Partitioning keys. May be empty.
  /// @param sortingKeys Sorting keys. May not be empty and may not intersect
  /// with 'partitionKeys'.
  /// @param sortingOrders Sorting orders, one per sorting key.
  /// @param rowNumberColumnName Optional name of the column containing row
  /// numbers or rank or dense_rank. If not specified, the output doesn't
  /// include that column.
  /// @param limit Per-partition limit. Unless 'partial', the number of rows
  /// produced by this node will not exceed this value for any given partition.
  /// Extra rows will be dropped.
  /// @param partial True for a step that runs on part of each partition's rows
  /// before a final step that sees them all. A partial step may stop
  /// filtering and pass its input through, leaving the limit to the final
  /// step, so it must not have 'rowNumberColumnName'. Any other step applies
  /// the limit exactly.
  TopNRowNumberNode(
      PlanNodeId id,
      RankFunction function,
      std::vector<FieldAccessTypedExprPtr> partitionKeys,
      std::vector<FieldAccessTypedExprPtr> sortingKeys,
      std::vector<SortOrder> sortingOrders,
      const std::optional<std::string>& rowNumberColumnName,
      int32_t limit,
      bool partial,
      PlanNodePtr source);

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const TopNRowNumberNode& other) {
      id_ = other.id();
      partitionKeys_ = other.partitionKeys();
      sortingKeys_ = other.sortingKeys();
      sortingOrders_ = other.sortingOrders();
      rowNumberColumnName_ = other.generateRowNumber()
          ? std::make_optional(other.outputType()->names().back())
          : std::nullopt;
      limit_ = other.limit();
      isPartial_ = other.isPartial();
      VELOX_CHECK_EQ(other.sources().size(), 1);
      source_ = other.sources()[0];
      function_ = other.rankFunction();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& function(RankFunction function) {
      function_ = function;
      return *this;
    }

    Builder& partitionKeys(std::vector<FieldAccessTypedExprPtr> partitionKeys) {
      partitionKeys_ = std::move(partitionKeys);
      return *this;
    }

    Builder& sortingKeys(std::vector<FieldAccessTypedExprPtr> sortingKeys) {
      sortingKeys_ = std::move(sortingKeys);
      return *this;
    }

    Builder& sortingOrders(std::vector<SortOrder> sortingOrders) {
      sortingOrders_ = std::move(sortingOrders);
      return *this;
    }

    Builder& rowNumberColumnName(
        std::optional<std::string> rowNumberColumNName) {
      rowNumberColumnName_ = std::move(rowNumberColumNName);
      return *this;
    }

    Builder& limit(int32_t limit) {
      limit_ = limit;
      return *this;
    }

    Builder& isPartial(bool isPartial) {
      isPartial_ = isPartial;
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      source_ = std::move(source);
      return *this;
    }

    std::shared_ptr<TopNRowNumberNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "TopNRowNumberNode id is not set");
      VELOX_USER_CHECK(
          partitionKeys_.has_value(),
          "TopNRowNumberNode partitionKeys is not set");
      VELOX_USER_CHECK(
          sortingKeys_.has_value(), "TopNRowNumberNode sortingKeys is not set");
      VELOX_USER_CHECK(
          sortingOrders_.has_value(),
          "TopNRowNumberNode sortingOrders is not set");
      VELOX_USER_CHECK(
          rowNumberColumnName_.has_value(),
          "TopNRowNumberNode rowNumberColumnName is not set");
      VELOX_USER_CHECK(
          limit_.has_value(), "TopNRowNumberNode limit is not set");
      VELOX_USER_CHECK(
          isPartial_.has_value(), "TopNRowNumberNode isPartial is not set");
      VELOX_USER_CHECK(
          source_.has_value(), "TopNRowNumberNode source is not set");

      return std::make_shared<TopNRowNumberNode>(
          id_.value(),
          function_.has_value() ? function_.value() : RankFunction::kRowNumber,
          partitionKeys_.value(),
          sortingKeys_.value(),
          sortingOrders_.value(),
          rowNumberColumnName_.value(),
          limit_.value(),
          isPartial_.value(),
          source_.value());
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<RankFunction> function_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> partitionKeys_;
    std::optional<std::vector<FieldAccessTypedExprPtr>> sortingKeys_;
    std::optional<std::vector<SortOrder>> sortingOrders_;
    std::optional<std::optional<std::string>> rowNumberColumnName_;
    std::optional<int32_t> limit_;
    std::optional<bool> isPartial_;
    std::optional<PlanNodePtr> source_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  bool canSpill(const QueryConfig& queryConfig) const override {
    return !partitionKeys_.empty() && queryConfig.topNRowNumberSpillEnabled();
  }

  const RowTypePtr& inputType() const {
    return sources_[0]->outputType();
  }

  const std::vector<FieldAccessTypedExprPtr>& partitionKeys() const {
    return partitionKeys_;
  }

  const std::vector<FieldAccessTypedExprPtr>& sortingKeys() const {
    return sortingKeys_;
  }

  const std::vector<SortOrder>& sortingOrders() const {
    return sortingOrders_;
  }

  int32_t limit() const {
    return limit_;
  }

  RankFunction rankFunction() const {
    return function_;
  }

  bool generateRowNumber() const {
    return outputType_->size() > sources_[0]->outputType()->size();
  }

  bool isPartial() const {
    return partial_;
  }

  std::string_view name() const override {
    return "TopNRowNumber";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const RankFunction function_;

  const std::vector<FieldAccessTypedExprPtr> partitionKeys_;

  const std::vector<FieldAccessTypedExprPtr> sortingKeys_;
  const std::vector<SortOrder> sortingOrders_;

  const int32_t limit_;

  const bool partial_;

  const std::vector<PlanNodePtr> sources_;

  const RowTypePtr outputType_;
};

using TopNRowNumberNodePtr = std::shared_ptr<const TopNRowNumberNode>;

/// Union operator that combines data from multiple inputs.
/// Supports both serial mode (process inputs one at a time) and
/// mixed mode (process inputs simultaneously and combine results).
class MixedUnionNode : public PlanNode {
 public:
  MixedUnionNode(const PlanNodeId& id, std::vector<PlanNodePtr> sources)
      : MixedUnionNode(id, std::move(sources), {}) {}

  MixedUnionNode(
      const PlanNodeId& id,
      std::vector<PlanNodePtr> sources,
      std::vector<int64_t> batchSizesPerSource)
      : PlanNode(id),
        sources_(std::move(sources)),
        batchSizesPerSource_(std::move(batchSizesPerSource)) {
    VELOX_USER_CHECK(
        !sources_.empty(), "Union node must have at least one source");

    // All sources must have the same output type
    outputType_ = sources_[0]->outputType();
    for (size_t i = 1; i < sources_.size(); ++i) {
      VELOX_USER_CHECK(
          outputType_->equivalent(*sources_[i]->outputType()),
          "All Union sources must have the same output type. "
          "Source 0 type: {}, Source {} type: {}",
          outputType_->toString(),
          i,
          sources_[i]->outputType()->toString());
    }
  }

  class Builder {
   public:
    Builder() = default;

    explicit Builder(const MixedUnionNode& other) {
      id_ = other.id();
      sources_ = other.sources();
      batchSizesPerSource_ = other.batchSizesPerSource();
    }

    Builder& id(PlanNodeId id) {
      id_ = std::move(id);
      return *this;
    }

    Builder& sources(std::vector<PlanNodePtr> sources) {
      sources_ = std::move(sources);
      return *this;
    }

    Builder& source(PlanNodePtr source) {
      if (!sources_.has_value()) {
        sources_ = std::vector<PlanNodePtr>{};
      }
      sources_->push_back(std::move(source));
      return *this;
    }

    Builder& batchSizesPerSource(std::vector<int64_t> batchSizes) {
      batchSizesPerSource_ = std::move(batchSizes);
      return *this;
    }

    Builder& batchSizeForSource(int32_t sourceIndex, int64_t batchSize) {
      if (!batchSizesPerSource_.has_value()) {
        batchSizesPerSource_ = std::vector<int64_t>{};
      }
      if (sourceIndex >= batchSizesPerSource_->size()) {
        batchSizesPerSource_->resize(sourceIndex + 1, 0);
      }
      (*batchSizesPerSource_)[sourceIndex] = batchSize;
      return *this;
    }

    std::shared_ptr<MixedUnionNode> build() const {
      VELOX_USER_CHECK(id_.has_value(), "MixedUnionNode id is not set");
      VELOX_USER_CHECK(
          sources_.has_value() && !sources_->empty(),
          "MixedUnionNode sources is not set or empty");

      return std::make_shared<MixedUnionNode>(
          id_.value(),
          sources_.value(),
          batchSizesPerSource_.value_or(std::vector<int64_t>{}));
    }

   private:
    std::optional<PlanNodeId> id_;
    std::optional<std::vector<PlanNodePtr>> sources_;
    std::optional<std::vector<int64_t>> batchSizesPerSource_;
  };

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  /// Returns the batch sizes per source index.
  /// This controls how many rows are taken from each source when mixing.
  const std::vector<int64_t>& batchSizesPerSource() const {
    return batchSizesPerSource_;
  }

  /// Get batch size for a specific source index (returns 0 if not set).
  int64_t getBatchSizeForSource(int32_t sourceIndex) const {
    if (sourceIndex < 0 || sourceIndex >= batchSizesPerSource_.size()) {
      return 0;
    }
    return batchSizesPerSource_[sourceIndex];
  }

  bool requiresSingleThread() const override {
    return true;
  }

  void accept(const PlanNodeVisitor& visitor, PlanNodeVisitorContext& context)
      const override;

  std::string_view name() const override {
    return "MixedUnion";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

  bool supportsBarrier() const override {
    return true;
  }

 private:
  void addDetails(std::stringstream& /* stream */) const override {}
  const std::vector<PlanNodePtr> sources_;
  RowTypePtr outputType_;
  std::vector<int64_t> batchSizesPerSource_;
};

using MixedUnionNodePtr = std::shared_ptr<const MixedUnionNode>;

class PlanNodeVisitorContext {
 public:
  virtual ~PlanNodeVisitorContext() = default;
};

class PlanNodeVisitor {
 public:
  virtual ~PlanNodeVisitor() = default;

  virtual void visit(const AggregationNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const ArrowStreamNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const AssignUniqueIdNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(
      const EnforceSingleRowNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const ExchangeNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const ExpandNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const FilterNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const GroupIdNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const HashJoinNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const IndexLookupJoinNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const LimitNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const LocalMergeNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const LocalPartitionNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const MarkDistinctNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const EnforceDistinctNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const MarkSortedNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const ObserveNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const MergeExchangeNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const MergeJoinNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const NestedLoopJoinNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const SpatialJoinNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const VectorSearchJoinNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const OrderByNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const PartitionedOutputNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const ProjectNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const ParallelProjectNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const RowNumberNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const TableScanNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const TableWriteNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(
      const TableWriteMergeNode& node,
      PlanNodeVisitorContext& ctx) const = 0;

  virtual void visit(const TopNNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const TopNRowNumberNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const TraceScanNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const UnnestNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const ValuesNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const WindowNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const MixedUnionNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const FixedPointNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const StateSourceNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  virtual void visit(const StateHashJoinNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

  /// Used to visit custom PlanNodes that extend the set provided by Velox.
  virtual void visit(const PlanNode& node, PlanNodeVisitorContext& ctx)
      const = 0;

 protected:
  void visitSources(const PlanNode& node, PlanNodeVisitorContext& ctx) const {
    for (auto& source : node.sources()) {
      source->accept(*this, ctx);
    }
  }
};

/// Plan node for async RPC execution (e.g., LLM inference, embeddings).
///
/// Stores the RPC call (function name, result type, and argument expressions)
/// and streaming mode. Each call argument is either a FieldAccessTypedExpr (an
/// input column read from the source) or a ConstantTypedExpr (a literal). A
/// ProjectNode inserted before this node by the plan rewriter computes any
/// non-constant argument columns; the RPCNode does NOT evaluate argument
/// expressions itself.
///
/// Architecture:
///   SQL: SELECT rpc_function(col1, 'model_name') FROM table
///            |
///            v (Plan Rewriter)
///     ProjectNode (__rpc_arg_0 = col1)
///           |
///        RPCNode (call = rpc_function(
///                     FieldAccess(__rpc_arg_0), Constant('model_name')))
///           |
///       source[0]
///           |
///       TableScan
class RPCNode : public PlanNode {
 public:
  /// @param id Unique identifier for this plan node.
  /// @param source Data source (the only source).
  /// @param call The RPC call. Its name() is the registered AsyncRPCFunction,
  ///        its type() is the Velox type of the RPC result column, and its
  ///        inputs() are the call arguments in order. Each argument is either a
  ///        FieldAccessTypedExpr (an input column read from the source at
  ///        runtime) or a ConstantTypedExpr (a literal materialized by the
  ///        operator). Their types are passed to
  ///        AsyncRPCFunction::initialize().
  /// @param outputColumn Name of the output column for RPC responses.
  /// @param outputType Explicit output type. Must contain outputColumn
  ///        and any passthrough source columns needed by downstream.
  ///        Specified explicitly (like AbstractJoinNode) to support column
  ///        pruning.
  /// @param streamingMode The streaming mode for RPC execution.
  /// @param dispatchBatchSize For BATCH mode pipelining: fire callBatch()
  ///        every N rows during addInput() instead of collecting all rows.
  /// @param executionPhase Backend lifecycle phase. SUBMIT, POLL and COLLECT
  ///        require BATCH dispatch; INLINE executes the original RPC call.
  RPCNode(
      const PlanNodeId& id,
      PlanNodePtr source,
      core::CallTypedExprPtr call,
      std::string outputColumn,
      RowTypePtr outputType,
      rpc::RPCStreamingMode streamingMode = rpc::RPCStreamingMode::kPerRow,
      int32_t dispatchBatchSize = 0,
      std::string executionPhase = "INLINE");

  const PlanNodePtr& source() const {
    return sources_[0];
  }

  /// The RPC call: function name, result type, and argument expressions.
  const core::CallTypedExprPtr& call() const {
    return call_;
  }

  const std::string& functionName() const {
    return call_->name();
  }

  const TypePtr& rpcResultType() const {
    return call_->type();
  }

  const std::string& outputColumn() const {
    return outputColumn_;
  }

  rpc::RPCStreamingMode streamingMode() const {
    return streamingMode_;
  }

  int32_t dispatchBatchSize() const {
    return dispatchBatchSize_;
  }

  const std::string& executionPhase() const {
    return executionPhase_;
  }

  /// Returns the operator name used in phase reporting and plan serialization.
  std::string_view name() const override;

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  std::vector<PlanNodePtr> sources_;
  core::CallTypedExprPtr call_;
  std::string outputColumn_;
  RowTypePtr outputType_;
  rpc::RPCStreamingMode streamingMode_;
  int32_t dispatchBatchSize_{0};
  // Preserves the lifecycle phase across plan serialization.
  std::string executionPhase_;
};

using RPCNodePtr = std::shared_ptr<RPCNode>;

/// Evaluates Python functions, such as Python UDFs, on its input. The calls
/// run in a Python worker process, one per driver, started in the node's
/// Python environment; each output row carries the call results next to the
/// input columns it passes through. velox/exec/python/README.md defines how
/// Velox values map to Python values.
///
/// Each call is a CallTypedExpr that names a function in 'functions', which
/// holds the function's own name, its pickled code, and whether it is
/// deterministic. A call
/// under TRY is wrapped in a 'try' CallTypedExpr: a row whose call fails gets
/// NULL instead of failing the query. A call's arguments are columns of the
/// source, constants, or other Python calls: for f(g(c0), c1), the call is
/// CallTypedExpr f whose inputs are CallTypedExpr g, itself reading
/// FieldAccessTypedExpr c0, and FieldAccessTypedExpr c1, and 'functions' holds
/// f and g. The nested call g runs in the same worker, its results reach f
/// without a round trip through Velox, and it produces no column.
///
/// Equal calls run once: calls of the same functions on the same arguments, at
/// any depth, when every function among them is deterministic. Each call that
/// involves a nondeterministic function runs on its own, as with other
/// nondeterministic expressions.
///
/// Invariants:
/// - at least one call;
/// - 'try' wraps a whole call, never an argument;
/// - each input of a call, at any depth, is a FieldAccessTypedExpr of a
///   source column, a ConstantTypedExpr, or a CallTypedExpr of a Python call;
/// - every call, at any depth, names a function in 'functions', and every
///   function is called; calls of one function have one result type;
/// - every function has a name and pickled code, and none is keyed 'try';
/// - names are unique and differ from the source's column names;
/// - the output type has each call's column and any source columns needed
///   above, so that columns only the calls read can be pruned.
class PythonCallNode : public PlanNode {
 public:
  /// A Python function the calls name.
  struct Function {
    /// The function's own name, used in error messages. Not necessarily unique
    /// in the node: calls refer to the function by its key in 'functions'.
    std::string name;

    /// A pickle of a callable, or of a tuple whose first item is the callable,
    /// as cloudpickle writes.
    std::string pickledFunction;

    /// Whether the function returns the same result for the same arguments.
    bool deterministic{false};

    bool operator==(const Function& other) const = default;
  };

  /// @param environmentUri URI of the Python environment workers run in, such
  /// as file://<interpreter path>. Resolved by the environment resolver
  /// registered for its scheme.
  /// @param pythonVersion The Python major.minor version the functions were
  /// pickled with, such as 3.12. The environment's interpreter must run the
  /// same version.
  /// @param functions The functions the calls run, each under a key unique in
  /// the node, which the calls use as their name. A function's own name can't
  /// serve as the key: two functions can share one, as Python lambdas, all
  /// named <lambda>, do; and calls of one key must have one result type, so a
  /// function called for two result types needs two keys.
  /// @param names Names of the calls' output columns, one per call.
  /// @param calls The calls: Python calls, each possibly wrapped in 'try'.
  /// @param outputType Each call's column, and the source columns passed
  /// through, in any order.
  PythonCallNode(
      const PlanNodeId& id,
      std::string environmentUri,
      std::string pythonVersion,
      folly::F14FastMap<std::string, Function> functions,
      std::vector<std::string> names,
      std::vector<CallTypedExprPtr> calls,
      RowTypePtr outputType,
      PlanNodePtr source);

  const PlanNodePtr& source() const {
    return sources_[0];
  }

  const std::string& environmentUri() const {
    return environmentUri_;
  }

  const std::string& pythonVersion() const {
    return pythonVersion_;
  }

  /// Each function, by the name calls use.
  const folly::F14FastMap<std::string, Function>& functions() const {
    return functions_;
  }

  const std::vector<std::string>& names() const {
    return names_;
  }

  const std::vector<CallTypedExprPtr>& calls() const {
    return calls_;
  }

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<PlanNodePtr>& sources() const override {
    return sources_;
  }

  std::string_view name() const override {
    return "PythonCall";
  }

  folly::dynamic serialize() const override;

  static PlanNodePtr create(const folly::dynamic& obj, void* context);

 private:
  void addDetails(std::stringstream& stream) const override;

  const std::string environmentUri_;
  const std::string pythonVersion_;
  const folly::F14FastMap<std::string, Function> functions_;
  const std::vector<std::string> names_;
  const std::vector<CallTypedExprPtr> calls_;
  const RowTypePtr outputType_;
  const std::vector<PlanNodePtr> sources_;
};

using PythonCallNodePtr = std::shared_ptr<const PythonCallNode>;

} // namespace facebook::velox::core

VELOX_EMBEDDED_ENUM_FORMATTER(facebook::velox::core::AggregationNode, Step);
VELOX_EMBEDDED_ENUM_FORMATTER(facebook::velox::core::LocalPartitionNode, Type);
VELOX_EMBEDDED_ENUM_FORMATTER(
    facebook::velox::core::PartitionedOutputNode,
    Kind);
VELOX_ENUM_FORMATTER(facebook::velox::core::JoinType);
VELOX_EMBEDDED_ENUM_FORMATTER(
    facebook::velox::core::VectorSearchJoinNode,
    IndexSide);
VELOX_EMBEDDED_ENUM_FORMATTER(facebook::velox::core::WindowNode, WindowType);
VELOX_EMBEDDED_ENUM_FORMATTER(facebook::velox::core::WindowNode, BoundType);
VELOX_EMBEDDED_ENUM_FORMATTER(
    facebook::velox::core::TopNRowNumberNode,
    RankFunction);
