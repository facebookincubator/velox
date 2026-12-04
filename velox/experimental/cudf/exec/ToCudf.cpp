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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/TimestampUtils.h"
#include "velox/experimental/cudf/connectors/hive/iceberg/CudfIcebergConnector.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfHashJoin.h"
#include "velox/experimental/cudf/exec/CudfNestedLoopJoin.h"
#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/exec/GpuCapabilities.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/OperatorAdapters.h"
#include "velox/experimental/cudf/exec/PrestoAggregateFunctions.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/Validation.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/JitExpression.h"
#ifdef VELOX_ENABLE_UCX_EXCHANGE
#include "velox/experimental/ucx-exchange/UcxExchangeRegistration.h"
#endif

#include "folly/Conv.h"
#include "velox/common/base/Exceptions.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/common/FileConnector.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/TableScan.h"
#include "velox/exec/Task.h"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda.h>

static const std::string kCudfAdapterName = "cuDF";

namespace facebook::velox::cudf_velox {

namespace {

template <class... Deriveds, class Base>
bool isAnyOf(const Base* p) {
  return ((dynamic_cast<const Deriveds*>(p) != nullptr) || ...);
}

// Plan-time task-level check (P2): returns a reason to keep all non-TableScan
// operators in this task on the CPU if the plan fragment contains any
// statically detectable source of TIMESTAMP values not representable in
// cudf.timestamp_unit (S1-S4).
std::optional<std::string> findTaskTimestampFallbackReason(
    const core::PlanNodePtr& root,
    core::QueryCtx* queryCtx,
    cudf::type_id unit) {
  if (!root) {
    return std::nullopt;
  }
  static const auto kEmptyConfig = std::make_shared<const config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});

  auto checkNode = [&](auto&& self,
                       const core::PlanNodePtr& node) -> std::optional<std::string> {
    if (!node) {
      return std::nullopt;
    }

    // S1: TableScanNode reading/filtering TIMESTAMP when reader precision is
    // finer than cudf.timestamp_unit. For Iceberg, conservatively check
    // dataColumns() because split-time equality-delete files can key on
    // unprojected columns.
    if (const auto* scan = dynamic_cast<const core::TableScanNode*>(node.get())) {
      if (queryCtx != nullptr) {
        const auto& connectorId = scan->tableHandle()->connectorId();
        const auto connector =
            velox::connector::ConnectorRegistry::tryGet(*queryCtx, connectorId);
        if (dynamic_cast<const velox::connector::FileConnector*>(
                connector.get()) != nullptr) {
          const auto hiveHandle = std::dynamic_pointer_cast<
              const velox::connector::hive::HiveTableHandle>(
              scan->tableHandle());
          const bool isIceberg =
              dynamic_cast<
                  const connector::hive::iceberg::CudfIcebergConnector*>(
                  connector.get()) != nullptr;
          const bool scanUsesTimestamp =
              typeContainsTimestamp(scan->outputType()) ||
              (hiveHandle &&
               (exprContainsTimestamp(hiveHandle->remainingFilter()) ||
                subfieldFiltersReferenceTimestamp(
                    hiveHandle->subfieldFilters(), hiveHandle->dataColumns()) ||
                (isIceberg &&
                 typeContainsTimestamp(hiveHandle->dataColumns()))));
          if (scanUsesTimestamp) {
            const auto connectorCfg = connector->connectorConfig();
            const velox::connector::hive::HiveConfig hiveConfig(
                connectorCfg ? connectorCfg : kEmptyConfig);
            const auto* sessionProps =
                queryCtx->connectorSessionProperties(connectorId);
            const auto readerPrecision = hiveConfig.readTimestampUnit(
                sessionProps ? sessionProps : kEmptyConfig.get());
            if (isReaderTimestampPrecisionFinerThanUnit(
                    readerPrecision, unit)) {
              return fmt::format(
                  "TableScan {} reads TIMESTAMP with reader.timestamp_unit={} "
                  "finer than cudf.timestamp_unit={}",
                  scan->id(),
                  readerPrecision,
                  timestampUnitName(unit));
            }
          }
        }
      }
    }

    // S2: ValuesNode holding an unrepresentable TIMESTAMP value.
    if (const auto* values = dynamic_cast<const core::ValuesNode*>(node.get())) {
      for (const auto& vec : values->values()) {
        if (vec) {
          if (const auto bad = findFirstUnrepresentableTimestamp(*vec, unit)) {
            return fmt::format(
                "ValuesNode {} contains TIMESTAMP ({}) not representable in "
                "cudf.timestamp_unit={}",
                values->id(),
                *bad,
                timestampUnitName(unit));
          }
        }
      }
    }

    // S3: Unrepresentable TIMESTAMP constants in value-emitting expressions:
    // Project/ParallelProject, Expand, Aggregation inputs, Window inputs.
    if (const auto* project =
            dynamic_cast<const core::AbstractProjectNode*>(node.get())) {
      for (const auto& expr : project->projections()) {
        if (const auto bad = findUnrepresentableTimestampConstant(expr, unit)) {
          return fmt::format(
              "Project {} has TIMESTAMP constant ({}) not representable in "
              "cudf.timestamp_unit={}",
              project->id(),
              *bad,
              timestampUnitName(unit));
        }
      }
    } else if (
        const auto* expand = dynamic_cast<const core::ExpandNode*>(node.get())) {
      for (const auto& row : expand->projections()) {
        for (const auto& expr : row) {
          if (const auto bad =
                  findUnrepresentableTimestampConstant(expr, unit)) {
            return fmt::format(
                "Expand {} has TIMESTAMP constant ({}) not representable in "
                "cudf.timestamp_unit={}",
                expand->id(),
                *bad,
                timestampUnitName(unit));
          }
        }
      }
    } else if (
        const auto* agg =
            dynamic_cast<const core::AggregationNode*>(node.get())) {
      for (const auto& aggregate : agg->aggregates()) {
        if (aggregate.call) {
          for (const auto& arg : aggregate.call->inputs()) {
            if (const auto bad =
                    findUnrepresentableTimestampConstant(arg, unit)) {
              return fmt::format(
                  "Aggregation {} has TIMESTAMP constant ({}) not representable "
                  "in cudf.timestamp_unit={}",
                  agg->id(),
                  *bad,
                  timestampUnitName(unit));
            }
          }
        }
      }
    } else if (
        const auto* window = dynamic_cast<const core::WindowNode*>(node.get())) {
      for (const auto& wf : window->windowFunctions()) {
        if (wf.functionCall) {
          for (const auto& arg : wf.functionCall->inputs()) {
            if (const auto bad =
                    findUnrepresentableTimestampConstant(arg, unit)) {
              return fmt::format(
                  "Window {} has TIMESTAMP constant ({}) not representable in "
                  "cudf.timestamp_unit={}",
                  window->id(),
                  *bad,
                  timestampUnitName(unit));
            }
          }
        }
      }
    }

    // S4: ArrowStreamNode with TIMESTAMP output.
    if (const auto* arrowStream =
            dynamic_cast<const core::ArrowStreamNode*>(node.get())) {
      if (typeContainsTimestamp(arrowStream->outputType())) {
        return fmt::format(
            "ArrowStreamNode {} produces TIMESTAMP output which may contain "
            "values not representable in cudf.timestamp_unit={}",
            arrowStream->id(),
            timestampUnitName(unit));
      }
    }

    for (const auto& source : node->sources()) {
      if (auto reason = self(self, source)) {
        return reason;
      }
    }
    return std::nullopt;
  };

  return checkNode(checkNode, root);
}

} // namespace

core::PlanNodePtr CompileState::getPlanNode(const core::PlanNodeId& id) const {
  auto& nodes = driverFactory_.planNodes;
  auto it = std::find_if(nodes.cbegin(), nodes.cend(), [&id](const auto& node) {
    return node->id() == id;
  });
  if (it != nodes.end()) {
    return *it;
  }
  VELOX_CHECK(driverFactory_.consumerNode->id() == id);
  return driverFactory_.consumerNode;
}

core::PlanNodePtr CompileState::resolveOperatorPlanNode(
    const exec::Operator* op) const {
  const auto& id = op->planNodeId();
  if (!id.empty() && id != "N/A") {
    return getPlanNode(id);
  }
  return driverFactory_.consumerNode;
}

bool CompileState::compile(bool allowCpuFallback) {
  auto operators = driver_.operators();

  // Cache debug flag to avoid repeated getInstance() calls
  const bool debugEnabled = CudfConfig::getInstance().debugEnabled;

  // Cache "before" operator descriptions so we can print before/after together.
  std::vector<std::pair<int32_t, std::string>> beforeOperators;
  if (debugEnabled) {
    for (const auto& op : operators) {
      beforeOperators.emplace_back(op->operatorId(), op->toString());
    }
  }

  bool replacementsMade = false;
  auto ctx = driver_.driverCtx();

  // Plan-time task-level check (P2): if the task contains a statically known
  // source of unrepresentable TIMESTAMPs, keep every non-TableScan operator on
  // CPU (GPU TableScans still get CudfToVelox).
  std::optional<std::string> taskTimestampFallbackReason;
  if (ctx && ctx->task) {
    taskTimestampFallbackReason = findTaskTimestampFallbackReason(
        ctx->task->planFragment().planNode,
        ctx->task->queryCtx().get(),
        CudfConfig::getInstance().timestampUnit);
    if (taskTimestampFallbackReason.has_value()) {
      LOG_FALLBACK(
          "Task-level CPU fallback: {}", *taskTimestampFallbackReason);
      VELOX_CHECK(
          allowCpuFallback,
          "Replacement with cuDF operator failed: {}",
          *taskTimestampFallbackReason);
    }
  }

  // Use adapter registry for GPU Operator Replacement
  auto& registry = OperatorAdapterRegistry::getInstance();

  // Cached operator properties including adapter pointer.
  struct OperatorProperties : OperatorAdapter::Properties {
    const OperatorAdapter* adapter = nullptr;
    core::PlanNodePtr planNode;
    // Whether the previous operator's output, which is this operator's input,
    // converts to cuDF. False when that operator has no plan node. Unused for
    // the first operator.
    bool inputTypesConvertible = true;
    bool outputTypesConvertible = true;
    core::TypedExprPtr customComparisonKey;

    bool eligible() const {
      return outputTypesConvertible && !customComparisonKey;
    }
    bool eligibleToRunOnGpu() const {
      return canRunOnGPU && eligible();
    }
    bool eligibleToAcceptGpuInput() const {
      return acceptsGpuInput && eligible();
    }
    bool eligibleToProduceGpuOutput() const {
      return producesGpuOutput && eligible();
    }
  };

  auto getOperatorProperties =
      [&registry, this, ctx](const exec::Operator* op) {
        OperatorProperties props;
        auto adapter = registry.findAdapter(op);
        props.adapter = adapter;
        props.planNode = resolveOperatorPlanNode(op);
        if (adapter && props.planNode) {
          static_cast<OperatorAdapter::Properties&>(props) =
              adapter->properties(op, props.planNode, ctx);
          props.customComparisonKey = adapter->findCustomComparisonKey(
              props.planNode, ctx->task->queryCtx().get(), op->pool());
        }
        if (isAnyOf<CudfOperator>(op)) {
          // CudfOperator is always fully GPU compatible
          // (runs on GPU, accepts GPU input, produces GPU output).
          props.canRunOnGPU = true;
          props.acceptsGpuInput = true;
          props.producesGpuOutput = true;
        }
        props.outputTypesConvertible = !props.planNode ||
            isTypeSupportedByCudf(props.planNode->outputType());
        return props;
      };

  // caching operator properties
  std::vector<OperatorProperties> opProps(operators.size());
  std::transform(
      operators.begin(),
      operators.end(),
      opProps.begin(),
      getOperatorProperties);
  if (taskTimestampFallbackReason.has_value()) {
    for (size_t i = 0; i < operators.size(); ++i) {
      if (!operators[i]->is<exec::TableScan>()) {
        opProps[i].canRunOnGPU = false;
        opProps[i].acceptsGpuInput = false;
        opProps[i].producesGpuOutput = false;
      }
    }
  }
  for (size_t i = 1; i < opProps.size(); ++i) {
    opProps[i].inputTypesConvertible =
        opProps[i - 1].planNode && opProps[i - 1].outputTypesConvertible;
  }

  int32_t operatorsOffset = 0;
  // When an operator's input types are unsupported by cuDF, all subsequent
  // operators in the pipeline must also stay on CPU.
  // TODO: This is conservative — once set, it never resets, so a later
  // operator whose inputs drop the unsupported column will still stay on CPU.
  // Resuming GPU once types are supported again requires coordinated backend
  // selection across joins and local exchanges.
  bool skipGpuReplacement = false;
  // Why skipGpuReplacement was set, reported for each operator it keeps on CPU.
  std::string skipGpuReason;
  for (int32_t operatorIndex = 0; operatorIndex < operators.size();
       ++operatorIndex) {
    std::vector<std::unique_ptr<exec::Operator>> replaceOp;

    exec::Operator* oper = operators[operatorIndex];
    auto replacingOperatorIndex = operatorIndex + operatorsOffset;
    VELOX_CHECK(oper);
    const auto& thisOpProps =
        opProps[operatorIndex]; // cached operator properties

    const bool previousOperatorIsNotGpu = operatorIndex > 0 and
        !opProps[operatorIndex - 1].eligibleToProduceGpuOutput();
    const bool nextOperatorIsNotGpu = (operatorIndex < operators.size() - 1) and
        !opProps[operatorIndex + 1].eligibleToAcceptGpuInput();
    const bool isLastOperatorOfTask =
        driverFactory_.outputDriver and operatorIndex == operators.size() - 1;

    auto id = oper->operatorId();

    const auto& planNode = thisOpProps.planNode;

    bool inputTypesSkippedGpu = false;
    if (!skipGpuReplacement and previousOperatorIsNotGpu and
        thisOpProps.eligibleToAcceptGpuInput() and planNode) {
      // Check that the previous operator's output types can be converted to
      // cuDF.  If not, skip both the CudfFromVelox insertion and the current
      // operator's GPU replacement so the whole pipeline stays on CPU.
      const auto& prevPlanNode = opProps[operatorIndex - 1].planNode;
      if (thisOpProps.inputTypesConvertible) {
        // CudfFromVelox converts the batches of the CPU operator before
        // 'oper', so it takes that operator's output type. That operator may
        // already have been replaced, so its plan node comes from 'opProps',
        // which was filled before any replacement.
        //
        // 'planNode' cannot provide the type: its output type is what 'oper'
        // produces, and its first source is not always the input of 'oper'.
        // For HashBuild, 'planNode' is the HashJoinNode, whose output type is
        // the join result and whose first source is the probe side. The
        // build-side batches come from the second source.
        replaceOp.push_back(
            std::make_unique<CudfFromVelox>(
                id,
                prevPlanNode->outputType(),
                ctx,
                planNode->id() + "-from-velox"));
      } else {
        skipGpuReplacement = true;
        inputTypesSkippedGpu = true;
        skipGpuReason = prevPlanNode
            ? "input types are not convertible to cuDF"
            : "the operator before it has no plan node";
      }
    }
    if (not replaceOp.empty()) {
      // from-velox only, because need to inserted before current operator.
      operatorsOffset += replaceOp.size();
      [[maybe_unused]] auto replaced = driverFactory_.replaceOperators(
          driver_,
          replacingOperatorIndex,
          replacingOperatorIndex,
          std::move(replaceOp));
      replacingOperatorIndex = operatorIndex + operatorsOffset;
      replaceOp.clear();
      replacementsMade = true;
    }

    // Use adapter registry to handle operator replacement
    auto keepOperator = 1; // Default: keep original
    const auto& adapter = thisOpProps.adapter;
    bool isPureCpuOperator = true;

    if (adapter) {
      keepOperator = adapter->keepOperator();
      const bool canUseGpuPath =
          planNode && thisOpProps.eligibleToRunOnGpu() && !skipGpuReplacement;
      if (canUseGpuPath) {
        // canRunOnGPU() controls whether createReplacements() is called;
        // keepOperator() determines whether returned operators replace or
        // follow the original.
        auto replacements =
            adapter->createReplacements(oper, planNode, ctx, id);
        // A replacing adapter must produce an operator. Check before appending
        // an output conversion, which could make the result appear non-empty.
        VELOX_CHECK(
            keepOperator != 0 || !replacements.empty(),
            "Adapter replaced an operator with nothing: {}",
            adapter->name());
        for (auto& r : replacements) {
          replaceOp.push_back(std::move(r));
        }
      }

      if (keepOperator == 0) {
        // Only a declined GPU path requires CPU fallback.
        isPureCpuOperator = !canUseGpuPath;
      } else {
        // A kept operator is valid with or without appended operators.
        isPureCpuOperator = false;
      }
    } else {
      // special case for CudfOperator
      if (isAnyOf<CudfOperator>(oper)) {
        isPureCpuOperator = false;
      } else {
        // CPU operator without adapter
        isPureCpuOperator = true;
      }
    }

    if (thisOpProps.eligibleToProduceGpuOutput() and !skipGpuReplacement and
        (nextOperatorIsNotGpu or isLastOperatorOfTask) and planNode) {
      replaceOp.push_back(
          std::make_unique<CudfToVelox>(
              id, planNode->outputType(), ctx, planNode->id() + "-to-velox"));
    }

    if (debugEnabled) {
      LOG(INFO) << "Operator: ID " << oper->operatorId() << ": "
                << oper->toString() << ", keepOperator = " << keepOperator
                << ", isPureCpuOperator = " << isPureCpuOperator
                << ", replaceOp.size() = " << replaceOp.size()
                << ", previousOperatorIsNotGpu = " << previousOperatorIsNotGpu
                << ", nextOperatorIsNotGpu = " << nextOperatorIsNotGpu
                << ", isLastOperatorOfTask = " << isLastOperatorOfTask
                << ", canRunOnGPU[" << operatorIndex
                << "] = " << thisOpProps.canRunOnGPU << ", acceptsGpuInput["
                << operatorIndex << "] = " << thisOpProps.acceptsGpuInput
                << ", producesGpuOutput[" << operatorIndex
                << "] = " << thisOpProps.producesGpuOutput
                << ", inputTypesConvertible = "
                << thisOpProps.inputTypesConvertible
                << ", outputTypesConvertible = "
                << thisOpProps.outputTypesConvertible
                << ", customComparisonKey = "
                << bool(thisOpProps.customComparisonKey)
                << ", planNode = " << bool(planNode);
    }
    std::string reason;
    if (isPureCpuOperator) {
      if (taskTimestampFallbackReason.has_value()) {
        reason = *taskTimestampFallbackReason;
      } else if (!adapter) {
        reason = "no cuDF adapter";
      } else if (!planNode) {
        reason = "the operator has no plan node";
      } else if (inputTypesSkippedGpu) {
        reason = skipGpuReason;
      } else if (thisOpProps.customComparisonKey) {
        // Checked before the output types, which a key column passed through
        // to the output also makes unconvertible.
        reason = fmt::format(
            "keys need custom comparison: {} of type {}",
            thisOpProps.customComparisonKey->toString(),
            thisOpProps.customComparisonKey->type()->toString());
      } else if (!thisOpProps.outputTypesConvertible) {
        reason = "output types are not convertible to cuDF";
      } else if (!thisOpProps.canRunOnGPU) {
        reason = fmt::format("declined by adapter {}", adapter->name());
      } else {
        reason = "an earlier operator stayed on CPU: " + skipGpuReason;
      }

      LOG(WARNING) << "Replacement with cuDF operator failed. "
                   << (allowCpuFallback ? "Falling back to CPU execution"
                                        : "No fallback allowed");
      LOG(WARNING) << "Replacement Failed Operator: " << oper->toString();
      LOG(WARNING) << "Replacement Failed PlanNode: "
                   << (planNode ? planNode->toString(true, false) : "null");
      LOG(WARNING) << "Replacement Failed Reason: " << reason;
    }
    if (!allowCpuFallback) {
      if (oper->is<exec::TableScan>() && !thisOpProps.canRunOnGPU && planNode) {
        if (const auto tableScanNode =
                std::dynamic_pointer_cast<const core::TableScanNode>(
                    planNode)) {
          if (const auto tsReason =
                  tableScanTimestampFallbackReason(oper, *tableScanNode)) {
            VELOX_CHECK(
                false, "Replacement with cuDF operator failed: {}", *tsReason);
          }
        }
      }
      // condition is if GPU replacement success or if CPU operators itself is
      // GPU compatible. or if specific CPU operator is allowed even when
      // fallback is disabled.
      VELOX_CHECK(
          !isPureCpuOperator,
          "Replacement with cuDF operator failed: {}",
          reason);
    }

    if (not replaceOp.empty()) {
      // ReplaceOp, to-velox.
      operatorsOffset += replaceOp.size() - 1 + keepOperator;
      [[maybe_unused]] auto replaced = driverFactory_.replaceOperators(
          driver_,
          replacingOperatorIndex + keepOperator,
          replacingOperatorIndex + 1,
          std::move(replaceOp));
      replacementsMade = true;
    }
  }

  if (debugEnabled) {
    // Print before/after together for easy comparison.
    LOG(INFO) << "Operators " << "before adapting for cuDF"
              << ": count [" << beforeOperators.size() << "]";
    for (const auto& [id, desc] : beforeOperators) {
      LOG(INFO) << "  Operator: ID " << id << ": " << desc;
    }
    LOG(INFO) << "allowCpuFallback = " << allowCpuFallback;

    operators = driver_.operators();
    LOG(INFO) << "Operators " << "after adapting for cuDF"
              << ": count [" << operators.size() << "]";
    for (const auto& op : operators) {
      LOG(INFO) << "  Operator: ID " << op->operatorId() << ": "
                << op->toString();
    }
  }

  return replacementsMade;
}

namespace {

// Fails the query if a connector would hand one of the TableScans of 'state'
// a GPU data source. The driver adapter leaves a query that turned cuDF off on
// CPU operators, which cannot consume the vectors such a data source produces.
// A connector reads 'cudf.enabled' from its catalog's session properties, not
// from the query config, so this happens when the engine did not copy the
// query's value there.
//
// Asks the connector's whole decision, not 'cudf.enabled' alone: a scan the
// connector turns down for an unsupported type or filter reads on the CPU
// already, and the query runs.
void checkTableScansReadOnCpu(const CompileState& state) {
  for (const auto* op : state.driver_.operators()) {
    if (!op->is<exec::TableScan>()) {
      continue;
    }
    const auto tableScanNode =
        std::dynamic_pointer_cast<const core::TableScanNode>(
            state.getPlanNode(op->planNodeId()));
    VELOX_CHECK_NOT_NULL(tableScanNode);
    VELOX_USER_CHECK(
        tableScanCannotReadReason(op, *tableScanNode).has_value(),
        "cudf.enabled must be false in the connector session properties of "
        "each catalog a query reads when cuDF is disabled for the query: {}",
        tableScanNode->tableHandle()->connectorId());
  }
}

} // namespace

struct CudfDriverAdapter {
  // Call operator needed by DriverAdapter
  bool operator()(const exec::DriverFactory& factory, exec::Driver& driver) {
    const auto& queryConfig = driver.driverCtx()->queryConfig();
    auto state = CompileState(factory, driver);
    // Checked on its own: kCudfAllowCpuFallback is a policy for a query that
    // uses cuDF, deciding what happens when a conversion fails. It does not
    // apply to a query that turned cuDF off.
    if (!queryConfig.get<bool>(
            CudfConfig::kCudfEnabled, CudfConfig::getInstance().enabled)) {
      checkTableScansReadOnCpu(state);
      return false;
    }
    const auto allowCpuFallback = queryConfig.get<bool>(
        CudfConfig::kCudfAllowCpuFallback,
        CudfConfig::getInstance().allowCpuFallback);
    return state.compile(allowCpuFallback);
  }
};

static bool isCudfRegistered = false;

bool cudfIsRegistered() {
  return isCudfRegistered;
}

void registerCudf() {
  if (cudfIsRegistered()) {
    return;
  }

  // Register operator adapters
  registerAllOperatorAdapters();

  auto prefix = CudfConfig::getInstance().functionNamePrefix;
  registerBuiltinFunctions(prefix);
  registerPrestoAggregateFunctions(prefix);

  CUDF_FUNC_RANGE();
  cudaFree(nullptr); // Initialize CUDA context at startup

  // Record this context's device so worker threads can bind it later (see
  // ensureCudaContextForThread()).
  int contextDevice = -1;
  cudaGetDevice(&contextDevice);
  VELOX_CHECK_GE(contextDevice, 0, "Failed to get current CUDA device ordinal");
  setCudfContextDevice(contextDevice);

  // Read the device before anything derives a default from it. The context
  // exists by this point, and every memory-related default below is a size that
  // only means something relative to the device it will live on.
  initializeGpuCapabilities(contextDevice);

  const std::string mrMode = CudfConfig::getInstance().memoryResource;
  auto base = cudf_velox::createMemoryResource(
      mrMode, CudfConfig::getInstance().memoryPercent);
  // Wrap the device resource in a statistics adaptor so that
  // cudfAllocatedBytes() can report live device memory.
  statsMr_.emplace(std::move(base));
  mr_ = statsMr_.value();
  cudf::set_current_device_resource(mr_.value());

  const auto& outputMrMode = CudfConfig::getInstance().outputMemoryResource;
  if (!outputMrMode.empty() && outputMrMode != mrMode) {
    outputStatsMr_.emplace(
        cudf_velox::createMemoryResource(
            outputMrMode, CudfConfig::getInstance().memoryPercent));
    output_mr_ = outputStatsMr_.value();
  } else {
    output_mr_ = mr_;
  }

  exec::Operator::registerOperator(
      std::make_unique<CudfHashJoinBridgeTranslator>());
  exec::Operator::registerOperator(
      std::make_unique<CudfNestedLoopJoinBridgeTranslator>());
  CudfDriverAdapter cda;
  exec::DriverAdapter cudfAdapter{kCudfAdapterName, {}, cda};
  exec::DriverFactory::registerAdapter(cudfAdapter);

  if (CudfConfig::getInstance().astExpressionEnabled) {
    registerAstEvaluator(CudfConfig::getInstance().astExpressionPriority);
  }

  if (CudfConfig::getInstance().jitExpressionEnabled) {
    registerJitEvaluator(CudfConfig::getInstance().jitExpressionPriority);
  }

#ifdef VELOX_ENABLE_UCX_EXCHANGE
  // Registered last, after the memory resources and driver adapter it relies
  // on, so a registerCudf() that fails part way leaves no kUcx behind.
  if (CudfConfig::getInstance().exchange) {
    ucx_exchange::registerUcxTransports();
  }
#endif

  isCudfRegistered = true;
}

void unregisterCudf() {
#ifdef VELOX_ENABLE_UCX_EXCHANGE
  // Unconditionally unregister the UCX transports, whether or not
  // CudfConfig::exchange was set when registerCudf() ran.
  ucx_exchange::unregisterUcxTransports();
#endif
  // Reset the any_resource copies before the adaptors they were copied from,
  // so that the wrapped upstream resources are released here.
  output_mr_.reset();
  mr_.reset();
  outputStatsMr_.reset();
  statsMr_.reset();
  // Undo registerCudf()'s operator adapter registration.
  OperatorAdapterRegistry::getInstance().clear();
  exec::DriverFactory::adapters.erase(
      std::remove_if(
          exec::DriverFactory::adapters.begin(),
          exec::DriverFactory::adapters.end(),
          [](const exec::DriverAdapter& adapter) {
            return adapter.label == kCudfAdapterName;
          }),
      exec::DriverFactory::adapters.end());

  isCudfRegistered = false;
}

CudfConfig& CudfConfig::getInstance() {
  static CudfConfig instance;
  return instance;
}

void CudfConfig::initialize(
    std::unordered_map<std::string, std::string>&& config) {
  if (config.find(kCudfEnabled) != config.end()) {
    enabled = folly::to<bool>(config[kCudfEnabled]);
  }
  if (config.find(kCudfDebugEnabled) != config.end()) {
    debugEnabled = folly::to<bool>(config[kCudfDebugEnabled]);
  }
  if (config.find(kCudfMemoryResource) != config.end()) {
    memoryResource = config[kCudfMemoryResource];
  }
  if (config.find(kCudfMemoryPercent) != config.end()) {
    memoryPercent = folly::to<int32_t>(config[kCudfMemoryPercent]);
  }
  if (config.find(kCudfOutputMr) != config.end()) {
    outputMemoryResource = config[kCudfOutputMr];
  }
  if (config.find(kCudfBatchSizeMinThreshold) != config.end()) {
    const auto targetRows =
        folly::to<int32_t>(config[kCudfBatchSizeMinThreshold]);
    VELOX_USER_CHECK_GT(
        targetRows, 0, "cuDF BatchConcat minimum row target must be positive");
    batchSizeMinThreshold = targetRows;
  }
  if (config.find(kCudfBatchSizeMinBytes) != config.end()) {
    // tryTo so that a negative or malformed value is a user error, not a
    // folly::ConversionError.
    const auto& value = config[kCudfBatchSizeMinBytes];
    const auto targetBytes = folly::tryTo<uint64_t>(value);
    VELOX_USER_CHECK(
        targetBytes.hasValue() && targetBytes.value() > 0,
        "cuDF BatchConcat minimum byte target must be a positive integer: {}",
        value);
    batchSizeMinBytes = targetBytes.value();
  }
  if (config.find(kCudfBatchSizeMaxThreshold) != config.end()) {
    batchSizeMaxThreshold =
        folly::to<int32_t>(config[kCudfBatchSizeMaxThreshold]);
  }
  if (config.find(kCudfConcatOptimizationEnabled) != config.end()) {
    concatOptimizationEnabled =
        folly::to<bool>(config[kCudfConcatOptimizationEnabled]);
  }
  if (config.find(kCudfStreamingGroupbyEnabled) != config.end()) {
    streamingGroupbyEnabled =
        folly::to<bool>(config[kCudfStreamingGroupbyEnabled]);
  }
  if (config.find(kCudfStreamingGroupbyCapacityMultiplier) != config.end()) {
    streamingGroupbyCapacityMultiplier =
        folly::to<double>(config[kCudfStreamingGroupbyCapacityMultiplier]);
  }
  if (config.find(kCudfFunctionNamePrefix) != config.end()) {
    functionNamePrefix = config[kCudfFunctionNamePrefix];
  }
  if (config.find(kCudfAstExpressionEnabled) != config.end()) {
    astExpressionEnabled = folly::to<bool>(config[kCudfAstExpressionEnabled]);
  }
  if (config.find(kCudfJitExpressionEnabled) != config.end()) {
    jitExpressionEnabled = folly::to<bool>(config[kCudfJitExpressionEnabled]);
  }
  if (config.find(kCudfAstExpressionPriority) != config.end()) {
    astExpressionPriority =
        folly::to<int32_t>(config[kCudfAstExpressionPriority]);
  }
  if (config.find(kCudfAllowCpuFallback) != config.end()) {
    allowCpuFallback = folly::to<bool>(config[kCudfAllowCpuFallback]);
  }
  if (config.find(kUcxExchange) != config.end()) {
    exchange = folly::to<bool>(config[kUcxExchange]);
  }
  if (config.find(kUcxxErrorHandling) != config.end()) {
    ucxxErrorHandling = folly::to<bool>(config[kUcxxErrorHandling]);
  }
  if (config.find(kUcxIntraNodeExchange) != config.end()) {
    intraNodeExchange = folly::to<bool>(config[kUcxIntraNodeExchange]);
  }
  if (config.find(kUcxxBlockingProgress) != config.end()) {
    ucxxBlockingProgress = folly::to<bool>(config[kUcxxBlockingProgress]);
  }
  if (config.find(kUcxExchangeLogLevel) != config.end()) {
    exchangeLogLevel = folly::to<int32_t>(config[kUcxExchangeLogLevel]);
  }
  if (config.find(kUcxPartitionedOutputBatchRows) != config.end()) {
    partitionedOutputBatchRows =
        folly::to<int64_t>(config[kUcxPartitionedOutputBatchRows]);
  }
  if (config.find(kCudfLogFallback) != config.end()) {
    logFallback = folly::to<bool>(config[kCudfLogFallback]);
  }
  if (config.find(kCudfTopNBatchSize) != config.end()) {
    topNBatchSize = folly::to<int32_t>(config[kCudfTopNBatchSize]);
  }
  if (config.find(kCudfTimestampUnit) != config.end()) {
    const auto& unit = config[kCudfTimestampUnit];
    if (unit == "s") {
      timestampUnit = cudf::type_id::TIMESTAMP_SECONDS;
    } else if (unit == "ms") {
      timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
    } else if (unit == "us") {
      timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
    } else if (unit == "ns") {
      timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
    } else {
      VELOX_FAIL(
          "Invalid timestamp unit: {}. Valid values are: s, ms, us, ns", unit);
    }
  }
}

} // namespace facebook::velox::cudf_velox
