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
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfHashJoin.h"
#include "velox/experimental/cudf/exec/CudfLocalMerge.h"
#include "velox/experimental/cudf/exec/CudfLocalPartition.h"
#include "velox/experimental/cudf/exec/CudfNestedLoopJoin.h"
#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/exec/CudfPlanNodeDefinitions.h"
#include "velox/experimental/cudf/exec/CudfPlanNodeTranslator.h"
#include "velox/experimental/cudf/exec/CudfPlanNodes.h"
#include "velox/experimental/cudf/exec/GpuCapabilities.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/OperatorAdapters.h"
#include "velox/experimental/cudf/exec/PrestoAggregateFunctions.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/JitExpression.h"
#ifdef VELOX_ENABLE_UCX_EXCHANGE
#include "velox/experimental/ucx-exchange/UcxExchangeRegistration.h"
#endif

#include "folly/Conv.h"
#include "velox/common/base/Exceptions.h"
#include "velox/exec/LocalPartition.h"
#include "velox/exec/Merge.h"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda.h>

static const std::string kCudfAdapterName = "cuDF";
static const std::string kCudfLocalBoundaryAdapterName = "cuDF-LocalBoundary";

namespace facebook::velox::cudf_velox {

namespace {

template <class... Deriveds, class Base>
bool isAnyOf(const Base* p) {
  return ((dynamic_cast<const Deriveds*>(p) != nullptr) || ...);
}

// Returns the plan node of 'factory' with 'id': one of the nodes of its
// pipeline or its consumer node. Returns nullptr if there is none.
core::PlanNodePtr findPlanNode(
    const exec::DriverFactory& factory,
    const core::PlanNodeId& id) {
  for (const auto& node : factory.planNodes) {
    if (node->id() == id) {
      return node;
    }
  }
  return factory.consumerNode && factory.consumerNode->id() == id
      ? factory.consumerNode
      : nullptr;
}

} // namespace

core::PlanNodePtr CompileState::getPlanNode(const core::PlanNodeId& id) const {
  auto node = findPlanNode(driverFactory_, id);
  VELOX_CHECK_NOT_NULL(node);
  return node;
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

  // Use adapter registry for GPU Operator Replacement
  auto& registry = OperatorAdapterRegistry::getInstance();

  // Cached operator properties including adapter pointer.
  struct OperatorProperties : OperatorAdapter::Properties {
    const OperatorAdapter* adapter = nullptr;
    core::PlanNodePtr planNode;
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
        }
        if (isAnyOf<CudfOperator>(op)) {
          // CudfOperator is always fully GPU compatible
          // (runs on GPU, accepts GPU input, produces GPU output).
          props.canRunOnGPU = true;
          props.acceptsGpuInput = true;
          props.producesGpuOutput = true;
        }
        // Reject operators whose output types cannot be represented in cuDF.
        if (props.planNode &&
            !isTypeSupportedByCudf(props.planNode->outputType())) {
          props.canRunOnGPU = false;
          props.acceptsGpuInput = false;
          props.producesGpuOutput = false;
        }
        return props;
      };

  // caching operator properties
  std::vector<OperatorProperties> opProps(operators.size());
  std::transform(
      operators.begin(),
      operators.end(),
      opProps.begin(),
      getOperatorProperties);

  int32_t operatorsOffset = 0;
  // When an operator's input types are unsupported by cuDF, all subsequent
  // operators in the pipeline must also stay on CPU.
  // TODO: This is conservative — once set, it never resets, so a later
  // operator whose inputs drop the unsupported column will still stay on CPU.
  // Resuming GPU once types are supported again requires coordinated backend
  // selection across joins and local exchanges.
  bool skipGpuReplacement = false;
  for (int32_t operatorIndex = 0; operatorIndex < operators.size();
       ++operatorIndex) {
    std::vector<std::unique_ptr<exec::Operator>> replaceOp;

    exec::Operator* oper = operators[operatorIndex];
    auto replacingOperatorIndex = operatorIndex + operatorsOffset;
    VELOX_CHECK(oper);
    const auto& thisOpProps =
        opProps[operatorIndex]; // cached operator properties

    const bool previousOperatorIsNotGpu =
        operatorIndex > 0 and !opProps[operatorIndex - 1].producesGpuOutput;
    const bool nextOperatorIsNotGpu = (operatorIndex < operators.size() - 1) and
        !opProps[operatorIndex + 1].acceptsGpuInput;
    const bool isLastOperatorOfTask =
        driverFactory_.outputDriver and operatorIndex == operators.size() - 1;

    auto id = oper->operatorId();

    const auto& planNode = thisOpProps.planNode;

    if (!skipGpuReplacement and previousOperatorIsNotGpu and
        thisOpProps.acceptsGpuInput and planNode) {
      // Check that the previous operator's output types can be converted to
      // cuDF.  If not, skip both the CudfFromVelox insertion and the current
      // operator's GPU replacement so the whole pipeline stays on CPU.
      const auto& prevPlanNode = opProps[operatorIndex - 1].planNode;
      if (prevPlanNode && isTypeSupportedByCudf(prevPlanNode->outputType())) {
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
          planNode && thisOpProps.canRunOnGPU && !skipGpuReplacement;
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

    if (thisOpProps.producesGpuOutput and !skipGpuReplacement and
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
                << ", planNode = " << bool(planNode);
    }
    if (isPureCpuOperator) {
      LOG(WARNING) << "Replacement with cuDF operator failed. "
                   << (allowCpuFallback ? "Falling back to CPU execution"
                                        : "No fallback allowed");
      LOG(WARNING) << "Replacement Failed Operator: " << oper->toString();
      LOG(WARNING) << "Replacement Failed PlanNode: "
                   << (planNode ? planNode->toString(true, false) : "null");
    }
    if (!allowCpuFallback) {
      // condition is if GPU replacement success or if CPU operators itself is
      // GPU compatible. or if specific CPU operator is allowed even when
      // fallback is disabled.
      VELOX_CHECK(!isPureCpuOperator, "Replacement with cuDF operator failed");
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

struct CudfDriverAdapter {
  // Call operator needed by DriverAdapter
  bool operator()(const exec::DriverFactory& factory, exec::Driver& driver) {
    const auto& queryConfig = driver.driverCtx()->queryConfig();
    const auto allowCpuFallback = queryConfig.get<bool>(
        CudfConfig::kCudfAllowCpuFallback,
        CudfConfig::getInstance().allowCpuFallback);
    if (!queryConfig.get<bool>(
            CudfConfig::kCudfEnabled, CudfConfig::getInstance().enabled) &&
        allowCpuFallback) {
      return false;
    }
    auto state = CompileState(factory, driver);
    return state.compile(allowCpuFallback);
  }
};

// Mechanical construction for the two local-boundary nodes still selected
// by core's built-in factories. Placement is already explicit in the plan.
struct CudfLocalBoundaryAdapter {
  bool operator()(const exec::DriverFactory& factory, exec::Driver& driver)
      const {
    const auto operators = driver.operators();
    for (int32_t i = 0; i < operators.size(); ++i) {
      const auto* op = operators[i];
      if (!op->is<exec::LocalPartition>() && !op->is<exec::LocalMerge>()) {
        continue;
      }
      const auto node = findPlanNode(factory, op->planNodeId());
      if (node == nullptr) {
        continue;
      }
      std::unique_ptr<exec::Operator> replacement;
      if (auto partition =
              cudf_velox::detail::asExactly<CudfLocalPartitionNode>(node);
          partition && op->is<exec::LocalPartition>()) {
        replacement = std::make_unique<CudfLocalPartition>(
            op->operatorId(), driver.driverCtx(), partition);
      } else if (auto merge =
                     cudf_velox::detail::asExactly<CudfLocalMergeNode>(node);
                 merge && op->is<exec::LocalMerge>()) {
        replacement = std::make_unique<CudfLocalMerge>(
            op->operatorId(), driver.driverCtx(), merge);
      }
      if (replacement) {
        std::vector<std::unique_ptr<exec::Operator>> replacements;
        replacements.push_back(std::move(replacement));
        factory.replaceOperators(driver, i, i + 1, std::move(replacements));
      }
    }
    return false;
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

  // The physical-plan path does not depend on the legacy operator-adapter
  // registry. Keep it entirely out of that path so missing plan-node coverage
  // cannot be hidden by post-planning replacement.
  if (CudfConfig::getInstance().enableDriverAdapter) {
    registerAllOperatorAdapters();
  }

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

  exec::Operator::registerOperator(std::make_unique<CudfPlanNodeTranslator>());

  exec::Operator::registerOperator(
      std::make_unique<CudfNestedLoopJoinBridgeTranslator>());
  CudfDriverAdapter cda;
  if (CudfConfig::getInstance().enableDriverAdapter) {
    exec::DriverAdapter cudfAdapter{
        kCudfAdapterName,
        [](const core::PlanFragment& fragment) {
          const auto* physical = core::PlanNode::findFirstNode(
              fragment.planNode.get(), [](const core::PlanNode* node) {
                return dynamic_cast<const CudfPlanNode*>(node) ||
                    dynamic_cast<const CudfLocalPartitionNode*>(node) ||
                    dynamic_cast<const CudfLocalMergeNode*>(node);
              });
          VELOX_USER_CHECK(
              physical == nullptr,
              "Disable cudf.driver_adapter_enabled before executing physical cuDF plans");
        },
        cda};
    exec::DriverFactory::registerAdapter(cudfAdapter);
  }
  if (!CudfConfig::getInstance().enableDriverAdapter) {
    // These explicit nodes require mechanical replacement until LocalPlanner
    // exposes custom local-boundary construction. This is not optional: the
    // built-in operators cannot consume CudfVectors.
    exec::DriverAdapter cudfLocalBoundaryAdapter{
        kCudfLocalBoundaryAdapterName, {}, CudfLocalBoundaryAdapter()};
    exec::DriverFactory::registerAdapter(cudfLocalBoundaryAdapter);
  }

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
            return adapter.label == kCudfAdapterName ||
                adapter.label == kCudfLocalBoundaryAdapterName;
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
  if (config.find(kCudfDriverAdapterEnabled) != config.end()) {
    enableDriverAdapter = folly::to<bool>(config[kCudfDriverAdapterEnabled]);
  }
  if (config.find(kCudfMaxDrivers) != config.end()) {
    maxDrivers = folly::to<int32_t>(config[kCudfMaxDrivers]);
    VELOX_USER_CHECK_GT(*maxDrivers, 0, "{} must be positive", kCudfMaxDrivers);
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
