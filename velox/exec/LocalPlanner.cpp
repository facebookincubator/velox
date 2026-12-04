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
#include "velox/exec/LocalPlanner.h"

#include <folly/Conv.h>

#include "velox/core/PlanFragment.h"
#include "velox/exec/ArrowStream.h"
#include "velox/exec/AssignUniqueId.h"
#include "velox/exec/CallbackSink.h"
#include "velox/exec/EnforceDistinct.h"
#include "velox/exec/EnforceSingleRow.h"
#include "velox/exec/Exchange.h"
#include "velox/exec/ExchangeTransportRegistry.h"
#include "velox/exec/Expand.h"
#include "velox/exec/FilterProject.h"
#include "velox/exec/FixedPointOperators.h"
#include "velox/exec/GroupId.h"
#include "velox/exec/HashAggregation.h"
#include "velox/exec/HashBuild.h"
#include "velox/exec/HashProbe.h"
#include "velox/exec/IndexLookupJoin.h"
#include "velox/exec/Limit.h"
#include "velox/exec/MarkDistinct.h"
#include "velox/exec/MarkSorted.h"
#include "velox/exec/Merge.h"
#include "velox/exec/MergeJoin.h"
#include "velox/exec/MixedUnion.h"
#include "velox/exec/NestedLoopJoinBuild.h"
#include "velox/exec/NestedLoopJoinProbe.h"
#include "velox/exec/Observe.h"
#include "velox/exec/OperatorTraceScan.h"
#include "velox/exec/OrderBy.h"
#include "velox/exec/ParallelProject.h"
#include "velox/exec/PartitionedOutput.h"
#ifdef VELOX_ENABLE_PYTHON_CALL
#include "velox/exec/PythonCall.h"
#endif
#include "velox/exec/RoundRobinPartitionFunction.h"
#include "velox/exec/RowNumber.h"
#include "velox/exec/ScaleWriterLocalPartition.h"
#include "velox/exec/SpatialJoinBuild.h"
#include "velox/exec/SpatialJoinProbe.h"
#include "velox/exec/StreamingAggregation.h"
#include "velox/exec/StreamingEnforceDistinct.h"
#include "velox/exec/TableScan.h"
#include "velox/exec/TableWriteMerge.h"
#include "velox/exec/TableWriter.h"
#include "velox/exec/Task.h"
#include "velox/exec/TopN.h"
#include "velox/exec/TopNRowNumber.h"
#include "velox/exec/Unnest.h"
#include "velox/exec/Values.h"
#ifdef VELOX_ENABLE_FAISS
#include "velox/exec/VectorSearchJoinBuild.h"
#include "velox/exec/VectorSearchJoinProbe.h"
#endif
#include "velox/exec/Window.h"

namespace facebook::velox::exec {

namespace {

#ifndef VELOX_ENABLE_FAISS
constexpr std::string_view kVectorSearchUnsupported{
    "Vector search join requires Velox built with VELOX_ENABLE_FAISS"};
#endif

// If the upstream is partial limit, downstream is final limit and we want to
// flush as soon as we can to reach the limit and do as little work as possible.
bool eagerFlush(const core::PlanNode& node) {
  if (auto* limit = dynamic_cast<const core::LimitNode*>(&node)) {
    return limit->isPartial() && limit->offset() + limit->count() < 10'000;
  }
  if (node.sources().empty()) {
    return false;
  }
  // Follow the first source, which is driving the output.
  return eagerFlush(*node.sources()[0]);
}

// Collects plan node IDs whose join bridges this factory must create.
// In mixed execution mode some joins span ungrouped (build) and grouped (probe)
// pipelines.  The bridges for those joins must be created by the ungrouped
// factory and skipped by grouped factories.  'mixedNodeIds' identifies those
// cross-mode joins; 'match' selects plan nodes that use the bridge type.
template <typename MatchFn>
std::vector<core::PlanNodeId> collectJoinBridgeNodeIds(
    const std::vector<core::PlanNodePtr>& planNodes,
    bool groupedExecution,
    const folly::F14FastSet<core::PlanNodeId>& mixedNodeIds,
    const MatchFn& match) {
  std::vector<core::PlanNodeId> planNodeIds;
  if (!groupedExecution && !mixedNodeIds.empty()) {
    planNodeIds.insert(
        planNodeIds.end(), mixedNodeIds.begin(), mixedNodeIds.end());
  }
  for (const auto& planNode : planNodes) {
    if (match(planNode)) {
      if (!groupedExecution || !mixedNodeIds.contains(planNode->id())) {
        planNodeIds.emplace_back(planNode->id());
      }
    }
  }
  return planNodeIds;
}

} // namespace

namespace detail {

/// Returns true if source nodes must run in a separate pipeline.
bool mustStartNewPipeline(const core::PlanNodePtr& planNode, int sourceId) {
  if (auto localMerge =
          std::dynamic_pointer_cast<const core::LocalMergeNode>(planNode)) {
    // LocalMerge's source runs on its own pipeline.
    return true;
  }

  if (std::dynamic_pointer_cast<const core::MixedUnionNode>(planNode)) {
    // MixedUnion's sources run on their own pipelines.
    return true;
  }

  if (std::dynamic_pointer_cast<const core::LocalPartitionNode>(planNode)) {
    return true;
  }

  // Non-first sources always run in their own pipeline.
  return sourceId != 0;
}

// Creates the customized local partition operator for table writer scaling.
std::unique_ptr<Operator> createScaleWriterLocalPartition(
    const std::shared_ptr<const core::LocalPartitionNode>& localPartitionNode,
    int32_t operatorId,
    DriverCtx* ctx) {
  if (dynamic_cast<const RoundRobinPartitionFunctionSpec*>(
          &localPartitionNode->partitionFunctionSpec())) {
    return std::make_unique<ScaleWriterLocalPartition>(
        operatorId, ctx, localPartitionNode);
  }

  return std::make_unique<ScaleWriterPartitioningLocalPartition>(
      operatorId, ctx, localPartitionNode);
}

// Builds the supplier for a pipeline's final output sink: a CallbackSink that
// hands each output batch to 'consumerSupplier's consumer. Returns nullptr when
// there is no consumer (the pipeline output is delivered elsewhere).
OperatorSupplier makeOutputSinkSupplier(ConsumerSupplier consumerSupplier) {
  if (consumerSupplier) {
    return [consumerSupplier = std::move(consumerSupplier)](
               int32_t operatorId, DriverCtx* ctx) {
      return std::make_unique<CallbackSink>(
          operatorId,
          ctx,
          consumerSupplier(),
          /*startedCb=*/nullptr,
          /*planNodeId=*/"N/A");
    };
  }
  return nullptr;
}

// Builds the supplier for the sink that feeds a local-merge source, shared by
// LocalMerge and MixedUnion. The sink registers a source under 'planNodeId',
// enqueues each input batch into it, and carries 'planNodeId' so its stats
// aggregate into that node (and tracing can associate it). 'supportsDrain'
// selects the drain-aware enqueue (MixedUnion) over the drain-unsupported one
// (LocalMerge).
OperatorSupplier makeMergeSinkSupplier(
    const core::PlanNodePtr& planNode,
    bool supportsDrain) {
  auto planNodeId = planNode->id();
  auto outputType = planNode->outputType();
  return [planNodeId = std::move(planNodeId),
          outputType = std::move(outputType),
          supportsDrain](int32_t operatorId, DriverCtx* ctx) {
    auto mergeSource = ctx->task->addLocalMergeSource(
        ctx->splitGroupId,
        planNodeId,
        outputType,
        ctx->queryConfig().localMergeSourceQueueSize());

    Consumer consumerCb;
    if (supportsDrain) {
      consumerCb =
          [mergeSource](
              RowVectorPtr input, bool drained, ContinueFuture* future) {
            return mergeSource->enqueue(std::move(input), future, drained);
          };
    } else {
      consumerCb =
          [mergeSource](
              RowVectorPtr input, bool drained, ContinueFuture* future) {
            VELOX_CHECK(!drained);
            return mergeSource->enqueue(std::move(input), future);
          };
    }

    auto startCb = [mergeSource](ContinueFuture* future) {
      return mergeSource->started(future);
    };

    return std::make_unique<CallbackSink>(
        operatorId,
        ctx,
        std::move(consumerCb),
        std::move(startCb),
        planNodeId,
        core::PlanNode::Boundary::kInput);
  };
}

OperatorSupplier makeOperatorSupplier(const core::PlanNodePtr& planNode) {
  if (auto localMerge =
          std::dynamic_pointer_cast<const core::LocalMergeNode>(planNode)) {
    return makeMergeSinkSupplier(localMerge, /*supportsDrain=*/false);
  }

  if (auto mixedUnion =
          std::dynamic_pointer_cast<const core::MixedUnionNode>(planNode)) {
    return makeMergeSinkSupplier(mixedUnion, /*supportsDrain=*/true);
  }

  if (auto localPartitionNode =
          std::dynamic_pointer_cast<const core::LocalPartitionNode>(planNode)) {
    if (localPartitionNode->scaleWriter()) {
      return [localPartitionNode](int32_t operatorId, DriverCtx* ctx) {
        return createScaleWriterLocalPartition(
            localPartitionNode, operatorId, ctx);
      };
    }
    bool useEagerFlush = eagerFlush(*planNode);
    return [localPartitionNode, useEagerFlush](
               int32_t operatorId, DriverCtx* ctx) {
      return std::make_unique<LocalPartition>(
          operatorId, ctx, localPartitionNode, useEagerFlush);
    };
  }

  if (auto join =
          std::dynamic_pointer_cast<const core::HashJoinNode>(planNode)) {
    return [join](int32_t operatorId, DriverCtx* ctx) {
      if (ctx->task->hasMixedExecutionGroupJoin(join.get()) &&
          needRightSideJoin(join->joinType())) {
        VELOX_UNSUPPORTED(
            "Hash join currently does not support mixed grouped execution for join "
            "type {}",
            core::JoinTypeName::toName(join->joinType()));
      }
      return std::make_unique<HashBuild>(operatorId, ctx, join);
    };
  }

  if (auto join =
          std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(planNode)) {
    return [join](int32_t operatorId, DriverCtx* ctx) {
      return std::make_unique<NestedLoopJoinBuild>(operatorId, ctx, join);
    };
  }

  if (auto join =
          std::dynamic_pointer_cast<const core::SpatialJoinNode>(planNode)) {
    return [join](int32_t operatorId, DriverCtx* ctx) {
      return std::make_unique<SpatialJoinBuild>(operatorId, ctx, join);
    };
  }

  if (auto join = std::dynamic_pointer_cast<const core::VectorSearchJoinNode>(
          planNode)) {
#ifdef VELOX_ENABLE_FAISS
    return [join](int32_t operatorId, DriverCtx* ctx) {
      return BaseVectorSearchJoinBuild::create(operatorId, ctx, join);
    };
#else
    VELOX_UNSUPPORTED(kVectorSearchUnsupported);
#endif
  }

  if (auto join =
          std::dynamic_pointer_cast<const core::MergeJoinNode>(planNode)) {
    auto planNodeId = planNode->id();
    return [planNodeId](int32_t operatorId, DriverCtx* ctx) {
      auto source =
          ctx->task->getMergeJoinSource(ctx->splitGroupId, planNodeId);
      auto consumer =
          [source](RowVectorPtr input, bool drained, ContinueFuture* future) {
            if (drained) {
              VELOX_CHECK_NULL(input);
              source->drain();
              return BlockingReason::kNotBlocked;
            } else {
              VELOX_CHECK(!drained);
              return source->enqueue(std::move(input), future);
            }
          };
      // The sink feeding this MergeJoin's right source is part of the MergeJoin
      // node; give it the node id so its stats aggregate into that node and
      // tracing can associate it.
      return std::make_unique<CallbackSink>(
          operatorId,
          ctx,
          consumer,
          /*startedCb=*/nullptr,
          planNodeId,
          core::PlanNode::Boundary::kInput);
    };
  }

  return Operator::operatorSupplierFromPlanNode(planNode);
}

void plan(
    const core::PlanNodePtr& planNode,
    std::vector<core::PlanNodePtr>* currentPlanNodes,
    const core::PlanNodePtr& consumerNode,
    OperatorSupplier operatorSupplier,
    std::vector<std::unique_ptr<DriverFactory>>* driverFactories) {
  if (!currentPlanNodes) {
    auto driverFactory = std::make_unique<DriverFactory>();
    currentPlanNodes = &driverFactory->planNodes;
    driverFactory->operatorSupplier = std::move(operatorSupplier);
    driverFactory->consumerNode = consumerNode;
    driverFactories->push_back(std::move(driverFactory));
  }

  const auto& sources = planNode->sources();
  if (sources.empty()) {
    driverFactories->back()->inputDriver = true;
  } else {
    const auto numSourcesToPlan =
        isIndexLookupJoin(planNode.get()) ? 1 : sources.size();
    for (int32_t i = 0; i < numSourcesToPlan; ++i) {
      plan(
          sources[i],
          mustStartNewPipeline(planNode, i) ? nullptr : currentPlanNodes,
          planNode,
          makeOperatorSupplier(planNode),
          driverFactories);
    }
  }

  currentPlanNodes->push_back(planNode);
}

// Sometimes consumer limits the number of drivers its producer can run.
uint32_t maxDriversForConsumer(const core::PlanNodePtr& node) {
  if (std::dynamic_pointer_cast<const core::MergeJoinNode>(node)) {
    // MergeJoinNode must run single-threaded.
    return 1;
  }
  return std::numeric_limits<uint32_t>::max();
}

uint32_t maxDrivers(
    const DriverFactory& driverFactory,
    const core::QueryConfig& queryConfig) {
  uint32_t count = maxDriversForConsumer(driverFactory.consumerNode);
  if (count == 1) {
    return count;
  }
  for (auto& node : driverFactory.planNodes) {
    if (node->requiresSingleThread()) {
      return 1;
    }

    if (auto localExchange =
            std::dynamic_pointer_cast<const core::LocalPartitionNode>(node)) {
      // Repartition limits parallelism to the partition count.
      if (localExchange->type() ==
          core::LocalPartitionNode::Type::kRepartition) {
        count = std::min(queryConfig.maxLocalExchangePartitionCount(), count);
      }
    } else if (
        auto tableWrite =
            std::dynamic_pointer_cast<const core::TableWriteNode>(node)) {
      if (tableWrite->hasPartitioningScheme()) {
        return queryConfig.taskPartitionedWriterCount();
      } else {
        return queryConfig.taskWriterCount();
      }
    } else {
      auto result = Operator::maxDrivers(node);
      if (result) {
        VELOX_CHECK_GT(
            *result,
            0,
            "maxDrivers must be greater than 0. Plan node: {}",
            node->toString());
        if (*result == 1) {
          return 1;
        }
        count = std::min(*result, count);
      }
    }
  }
  return count;
}
} // namespace detail

// static
void LocalPlanner::plan(
    const core::PlanFragment& planFragment,
    ConsumerSupplier consumerSupplier,
    std::vector<std::unique_ptr<DriverFactory>>* driverFactories,
    const core::QueryConfig& queryConfig,
    uint32_t maxDrivers) {
  for (auto& adapter : DriverFactory::adapters) {
    if (adapter.inspect) {
      adapter.inspect(planFragment);
    }
  }
  detail::plan(
      planFragment.planNode,
      nullptr,
      nullptr,
      detail::makeOutputSinkSupplier(std::move(consumerSupplier)),
      driverFactories);

  (*driverFactories)[0]->outputDriver = true;

  if (planFragment.isGroupedExecution()) {
    determineGroupedExecutionPipelines(planFragment, *driverFactories);
    markMixedJoinBridges(*driverFactories);
  }

  // Determine number of drivers for each pipeline.
  for (auto& factory : *driverFactories) {
    factory->maxDrivers = detail::maxDrivers(*factory, queryConfig);
    factory->numDrivers = std::min(factory->maxDrivers, maxDrivers);

    // Pipelines running grouped/bucketed execution would have separate groups
    // of drivers dealing with separate split groups (one driver can access
    // splits from only one designated split group), hence we will have total
    // number of drivers multiplied by the number of split groups.
    if (factory->groupedExecution) {
      factory->numTotalDrivers =
          factory->numDrivers * planFragment.numSplitGroups;
    } else {
      factory->numTotalDrivers = factory->numDrivers;
    }
  }
}

// static
void LocalPlanner::determineGroupedExecutionPipelines(
    const core::PlanFragment& planFragment,
    std::vector<std::unique_ptr<DriverFactory>>& driverFactories) {
  // We run backwards - from leaf pipelines to the root pipeline.
  for (auto it = driverFactories.rbegin(); it != driverFactories.rend(); ++it) {
    auto& factory = *it;

    // See if pipelines have leaf nodes that use grouped execution strategy.
    if (planFragment.leafNodeRunsGroupedExecution(factory->leafNodeId())) {
      factory->groupedExecution = true;
    }

    // If a pipeline's leaf node is Local Partition, which has all sources
    // belonging to pipelines that run Grouped Execution, then our pipeline
    // should run Grouped Execution as well.
    if (auto localPartitionNode =
            std::dynamic_pointer_cast<const core::LocalPartitionNode>(
                factory->planNodes.front())) {
      size_t numGroupedExecutionSources{0};
      for (const auto& sourceNode : localPartitionNode->sources()) {
        for (auto& anotherFactory : driverFactories) {
          if (sourceNode == anotherFactory->planNodes.back() &&
              anotherFactory->groupedExecution) {
            ++numGroupedExecutionSources;
            break;
          }
        }
      }
      if (numGroupedExecutionSources > 0 &&
          numGroupedExecutionSources == localPartitionNode->sources().size()) {
        factory->groupedExecution = true;
      }
    }
  }
}

// static
void LocalPlanner::markMixedJoinBridges(
    std::vector<std::unique_ptr<DriverFactory>>& driverFactories) {
  for (auto& factory : driverFactories) {
    // We are interested in grouped execution pipelines only.
    if (!factory->groupedExecution) {
      continue;
    }

    // If the build side of a join node belongs to an ungrouped factory, mark
    // both factories so the bridge is created in the ungrouped pipeline and
    // skipped in the grouped pipeline.
    auto markIfMixed = [&](const core::PlanNodePtr& planNode,
                           auto DriverFactory::* memberSet) {
      auto& buildSourceNode = planNode->sources()[1];
      for (auto& factoryOther : driverFactories) {
        if (!factoryOther->groupedExecution &&
            buildSourceNode->id() == factoryOther->outputNodeId()) {
          (factoryOther.get()->*memberSet).emplace(planNode->id());
          (factory.get()->*memberSet).emplace(planNode->id());
          break;
        }
      }
    };

    for (const auto& planNode : factory->planNodes) {
      if (std::dynamic_pointer_cast<const core::HashJoinNode>(planNode)) {
        markIfMixed(
            planNode, &DriverFactory::mixedExecutionModeHashJoinNodeIds);
      } else if (std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(
                     planNode)) {
        markIfMixed(
            planNode, &DriverFactory::mixedExecutionModeNestedLoopJoinNodeIds);
      } else if (std::dynamic_pointer_cast<const core::VectorSearchJoinNode>(
                     planNode)) {
        markIfMixed(
            planNode,
            &DriverFactory::mixedExecutionModeVectorSearchJoinNodeIds);
      } else if (std::dynamic_pointer_cast<const core::SpatialJoinNode>(
                     planNode)) {
        VELOX_FAIL("Spatial joins do not support grouped execution.");
      } else if (
          planNode->sources().size() > 1 &&
          Operator::joinBridgeFromPlanNode(planNode)) {
        markIfMixed(
            planNode, &DriverFactory::mixedExecutionModeCustomJoinNodeIds);
      }
    }
  }
}

std::shared_ptr<Driver> DriverFactory::createDriver(
    std::unique_ptr<DriverCtx> ctx,
    std::shared_ptr<ExchangeClient> exchangeClient,
    std::shared_ptr<ExchangeTransportEntry> exchangeTransportEntry,
    const PartitionedOutputFactory& outputOperatorFactory,
    std::shared_ptr<PipelinePushdownFilters> filters,
    std::function<int(int pipelineId)> numDrivers) {
  auto driver = std::shared_ptr<Driver>(new Driver());
  ctx->driver = driver.get();
  std::vector<std::unique_ptr<Operator>> operators;
  operators.reserve(planNodes.size());

  for (int32_t i = 0; i < planNodes.size(); ++i) {
    // Id of the Operator being made. This is not the same as 'i'
    // because some PlanNodes may get fused.
    const auto id = folly::to<int32_t>(operators.size());
    auto planNode = planNodes[i];
    if (auto filterNode =
            std::dynamic_pointer_cast<const core::FilterNode>(planNode)) {
      if (i < planNodes.size() - 1) {
        auto next = planNodes[i + 1];
        if (auto projectNode =
                std::dynamic_pointer_cast<const core::ProjectNode>(next)) {
          operators.push_back(
              std::make_unique<FilterProject>(
                  id, ctx.get(), filterNode, projectNode));
          i++;
          continue;
        }
      }
      operators.push_back(
          std::make_unique<FilterProject>(id, ctx.get(), filterNode, nullptr));
    } else if (
        auto projectNode =
            std::dynamic_pointer_cast<const core::ProjectNode>(planNode)) {
      operators.push_back(
          std::make_unique<FilterProject>(id, ctx.get(), nullptr, projectNode));
    } else if (
        auto projectNode =
            std::dynamic_pointer_cast<const core::ParallelProjectNode>(
                planNode)) {
      operators.push_back(
          std::make_unique<ParallelProject>(id, ctx.get(), projectNode));
    } else if (
        auto valuesNode =
            std::dynamic_pointer_cast<const core::ValuesNode>(planNode)) {
      operators.push_back(std::make_unique<Values>(id, ctx.get(), valuesNode));
    } else if (
        auto arrowStreamNode =
            std::dynamic_pointer_cast<const core::ArrowStreamNode>(planNode)) {
      operators.push_back(
          std::make_unique<ArrowStream>(id, ctx.get(), arrowStreamNode));
    } else if (
        auto tableScanNode =
            std::dynamic_pointer_cast<const core::TableScanNode>(planNode)) {
      operators.push_back(
          std::make_unique<TableScan>(id, ctx.get(), tableScanNode));
    } else if (
        auto tableWriteNode =
            std::dynamic_pointer_cast<const core::TableWriteNode>(planNode)) {
      operators.push_back(
          std::make_unique<TableWriter>(id, ctx.get(), tableWriteNode));
    } else if (
        auto tableWriteMergeNode =
            std::dynamic_pointer_cast<const core::TableWriteMergeNode>(
                planNode)) {
      operators.push_back(
          std::make_unique<TableWriteMerge>(
              id, ctx.get(), tableWriteMergeNode));
    } else if (
        auto mergeExchangeNode =
            std::dynamic_pointer_cast<const core::MergeExchangeNode>(
                planNode)) {
      // Task validated merge support when it resolved the entry.
      VELOX_CHECK_NOT_NULL(
          exchangeTransportEntry,
          "No exchange transport entry was resolved for transport '{}'",
          mergeExchangeNode->transportKind());
      VELOX_CHECK(
          exchangeTransportEntry->makeMergeExchangeOperator != nullptr,
          "Exchange transport does not support merge exchange: {}",
          mergeExchangeNode->transportKind());
      auto mergeExchange = exchangeTransportEntry->makeMergeExchangeOperator(
          id, ctx.get(), mergeExchangeNode, exchangeClient);
      VELOX_CHECK_NOT_NULL(
          mergeExchange,
          "Exchange transport built no operator for plan node: {}",
          planNode->id());
      operators.push_back(std::move(mergeExchange));
    } else if (
        auto exchangeNode =
            std::dynamic_pointer_cast<const core::ExchangeNode>(planNode)) {
      // NOTE: the exchange client can only be used by one operator in a driver.
      VELOX_CHECK_NOT_NULL(exchangeClient);
      VELOX_CHECK_NOT_NULL(
          exchangeTransportEntry,
          "No exchange transport entry was resolved for transport '{}'",
          exchangeNode->transportKind());
      auto exchange = exchangeTransportEntry->makeExchangeOperator(
          id, ctx.get(), exchangeNode, std::move(exchangeClient));
      VELOX_CHECK_NOT_NULL(
          exchange,
          "Exchange transport built no operator for plan node: {}",
          planNode->id());
      operators.push_back(std::move(exchange));
    } else if (
        auto partitionedOutputNode =
            std::dynamic_pointer_cast<const core::PartitionedOutputNode>(
                planNode)) {
      operators.push_back(outputOperatorFactory(
          id, ctx.get(), partitionedOutputNode, eagerFlush(*planNode)));
    } else if (
        auto joinNode =
            std::dynamic_pointer_cast<const core::HashJoinNode>(planNode)) {
      operators.push_back(std::make_unique<HashProbe>(id, ctx.get(), joinNode));
    } else if (
        auto joinNode =
            std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(
                planNode)) {
      operators.push_back(
          std::make_unique<NestedLoopJoinProbe>(id, ctx.get(), joinNode));
    } else if (
        auto spatialJoinNode =
            std::dynamic_pointer_cast<const core::SpatialJoinNode>(planNode)) {
      operators.push_back(
          std::make_unique<SpatialJoinProbe>(id, ctx.get(), spatialJoinNode));
    } else if (
        auto vectorSearchJoinNode =
            std::dynamic_pointer_cast<const core::VectorSearchJoinNode>(
                planNode)) {
#ifdef VELOX_ENABLE_FAISS
      operators.push_back(
          BaseVectorSearchJoinProbe::create(
              id, ctx.get(), vectorSearchJoinNode));
#else
      VELOX_UNSUPPORTED(kVectorSearchUnsupported);
#endif
    } else if (
        auto joinNode =
            std::dynamic_pointer_cast<const core::IndexLookupJoinNode>(
                planNode)) {
      operators.push_back(
          std::make_unique<IndexLookupJoin>(id, ctx.get(), joinNode));
    } else if (
        auto pythonCallNode =
            std::dynamic_pointer_cast<const core::PythonCallNode>(planNode)) {
#ifdef VELOX_ENABLE_PYTHON_CALL
      operators.push_back(
          std::make_unique<PythonCall>(id, ctx.get(), pythonCallNode));
#else
      VELOX_UNSUPPORTED(
          "Python calls require Velox built with VELOX_ENABLE_PYTHON_CALL");
#endif
    } else if (
        auto aggregationNode =
            std::dynamic_pointer_cast<const core::AggregationNode>(planNode)) {
      // Streaming aggregation does not emit the default rows of global
      // grouping sets over empty input.
      if (aggregationNode->isPreGrouped() &&
          aggregationNode->globalGroupingSets().empty()) {
        operators.push_back(
            std::make_unique<StreamingAggregation>(
                id, ctx.get(), aggregationNode));
      } else {
        operators.push_back(
            std::make_unique<HashAggregation>(id, ctx.get(), aggregationNode));
      }
    } else if (
        auto expandNode =
            std::dynamic_pointer_cast<const core::ExpandNode>(planNode)) {
      operators.push_back(std::make_unique<Expand>(id, ctx.get(), expandNode));
    } else if (
        auto groupIdNode =
            std::dynamic_pointer_cast<const core::GroupIdNode>(planNode)) {
      operators.push_back(
          std::make_unique<GroupId>(id, ctx.get(), groupIdNode));
    } else if (
        auto topNNode =
            std::dynamic_pointer_cast<const core::TopNNode>(planNode)) {
      operators.push_back(std::make_unique<TopN>(id, ctx.get(), topNNode));
    } else if (
        auto limitNode =
            std::dynamic_pointer_cast<const core::LimitNode>(planNode)) {
      operators.push_back(std::make_unique<Limit>(id, ctx.get(), limitNode));
    } else if (
        auto orderByNode =
            std::dynamic_pointer_cast<const core::OrderByNode>(planNode)) {
      operators.push_back(
          std::make_unique<OrderBy>(id, ctx.get(), orderByNode));
    } else if (
        auto windowNode =
            std::dynamic_pointer_cast<const core::WindowNode>(planNode)) {
      operators.push_back(std::make_unique<Window>(id, ctx.get(), windowNode));
    } else if (
        auto rowNumberNode =
            std::dynamic_pointer_cast<const core::RowNumberNode>(planNode)) {
      operators.push_back(
          std::make_unique<RowNumber>(id, ctx.get(), rowNumberNode));
    } else if (
        auto topNRowNumberNode =
            std::dynamic_pointer_cast<const core::TopNRowNumberNode>(
                planNode)) {
      operators.push_back(
          std::make_unique<TopNRowNumber>(id, ctx.get(), topNRowNumberNode));
    } else if (
        auto markDistinctNode =
            std::dynamic_pointer_cast<const core::MarkDistinctNode>(planNode)) {
      operators.push_back(
          std::make_unique<MarkDistinct>(id, ctx.get(), markDistinctNode));
    } else if (
        auto enforceDistinctNode =
            std::dynamic_pointer_cast<const core::EnforceDistinctNode>(
                planNode)) {
      if (enforceDistinctNode->isPreGrouped()) {
        operators.push_back(
            std::make_unique<StreamingEnforceDistinct>(
                id, ctx.get(), enforceDistinctNode));
      } else {
        operators.push_back(
            std::make_unique<EnforceDistinct>(
                id, ctx.get(), enforceDistinctNode));
      }
    } else if (
        auto markSortedNode =
            std::dynamic_pointer_cast<const core::MarkSortedNode>(planNode)) {
      operators.push_back(
          std::make_unique<MarkSorted>(id, ctx.get(), markSortedNode));
    } else if (
        auto observeNode =
            std::dynamic_pointer_cast<const core::ObserveNode>(planNode)) {
      operators.push_back(
          std::make_unique<Observe>(id, ctx.get(), observeNode));
    } else if (
        auto localMerge =
            std::dynamic_pointer_cast<const core::LocalMergeNode>(planNode)) {
      auto localMergeOp =
          std::make_unique<LocalMerge>(id, ctx.get(), localMerge);
      operators.push_back(std::move(localMergeOp));
    } else if (
        auto mixedUnion =
            std::dynamic_pointer_cast<const core::MixedUnionNode>(planNode)) {
      auto mixedUnionOp =
          std::make_unique<MixedUnion>(id, ctx.get(), mixedUnion);
      operators.push_back(std::move(mixedUnionOp));
    } else if (
        auto mergeJoin =
            std::dynamic_pointer_cast<const core::MergeJoinNode>(planNode)) {
      auto mergeJoinOp = std::make_unique<MergeJoin>(id, ctx.get(), mergeJoin);
      ctx->task->createMergeJoinSource(ctx->splitGroupId, mergeJoin->id());
      operators.push_back(std::move(mergeJoinOp));
    } else if (
        auto localPartitionNode =
            std::dynamic_pointer_cast<const core::LocalPartitionNode>(
                planNode)) {
      operators.push_back(
          std::make_unique<LocalExchange>(
              id,
              ctx.get(),
              localPartitionNode->outputType(),
              localPartitionNode->id(),
              ctx->partitionId));
    } else if (
        auto unnest =
            std::dynamic_pointer_cast<const core::UnnestNode>(planNode)) {
      operators.push_back(std::make_unique<Unnest>(id, ctx.get(), unnest));
    } else if (
        auto enforceSingleRow =
            std::dynamic_pointer_cast<const core::EnforceSingleRowNode>(
                planNode)) {
      operators.push_back(
          std::make_unique<EnforceSingleRow>(id, ctx.get(), enforceSingleRow));
    } else if (
        auto assignUniqueIdNode =
            std::dynamic_pointer_cast<const core::AssignUniqueIdNode>(
                planNode)) {
      operators.push_back(
          std::make_unique<AssignUniqueId>(
              id,
              ctx.get(),
              assignUniqueIdNode,
              ctx->task->planFragment().taskUniqueId.value_or(
                  assignUniqueIdNode->taskUniqueId()),
              ctx->task->uniqueRowIdPool()));
    } else if (
        auto fixedPoint =
            std::dynamic_pointer_cast<const core::FixedPointNode>(planNode)) {
      operators.push_back(
          FixedPointOperators::create(id, ctx.get(), fixedPoint));
    } else if (
        auto stateSource =
            std::dynamic_pointer_cast<const core::StateSourceNode>(planNode)) {
      operators.push_back(
          FixedPointOperators::create(id, ctx.get(), stateSource));
    } else if (
        auto stateHashJoin =
            std::dynamic_pointer_cast<const core::StateHashJoinNode>(
                planNode)) {
      operators.push_back(
          FixedPointOperators::create(id, ctx.get(), stateHashJoin));
    } else if (
        const auto traceScanNode =
            std::dynamic_pointer_cast<const core::TraceScanNode>(planNode)) {
      operators.push_back(
          std::make_unique<trace::OperatorTraceScan>(
              id, ctx.get(), traceScanNode));
    } else {
      std::unique_ptr<Operator> extended;
      if (planNode->requiresExchangeClient()) {
        // NOTE: the exchange client can only be used by one operator in a
        // driver.
        VELOX_CHECK_NOT_NULL(exchangeClient);
        // PlanNodeTranslator takes an InMemoryExchangeClient, and Task always
        // uses the built-in transport for custom nodes.
        auto inMemoryExchangeClient =
            std::dynamic_pointer_cast<InMemoryExchangeClient>(exchangeClient);
        VELOX_CHECK_NOT_NULL(
            inMemoryExchangeClient,
            "Plan node requires an in-memory exchange client: {}",
            planNode->toString());
        extended = Operator::fromPlanNode(
            ctx.get(), id, planNode, std::move(inMemoryExchangeClient));
      } else {
        extended = Operator::fromPlanNode(ctx.get(), id, planNode);
      }
      VELOX_CHECK(extended, "Unsupported plan node: {}", planNode->toString());
      operators.push_back(std::move(extended));
    }
  }
  if (operatorSupplier) {
    operators.push_back(operatorSupplier(operators.size(), ctx.get()));
  }

  if (filters->empty()) {
    filters->resize(operators.size());
  } else {
    VELOX_CHECK_EQ(filters->size(), operators.size());
  }
  driver->init(std::move(ctx), std::move(operators));
  for (auto& adapter : adapters) {
    if (adapter.adapt(*this, *driver)) {
      break;
    }
  }
  driver->isAdaptable_ = false;
  driver->pushdownFilters_ = std::move(filters);
  return driver;
}

std::vector<std::unique_ptr<Operator>> DriverFactory::replaceOperators(
    Driver& driver,
    int32_t begin,
    int32_t end,
    std::vector<std::unique_ptr<Operator>> replaceWith) const {
  VELOX_CHECK(driver.isAdaptable_);
  std::vector<std::unique_ptr<exec::Operator>> replaced;
  for (auto i = begin; i < end; ++i) {
    replaced.push_back(std::move(driver.operators_[i]));
  }

  driver.operators_.erase(
      driver.operators_.cbegin() + begin, driver.operators_.cbegin() + end);

  // Insert the replacement at the place of the erase. Do manually because
  // insert() is not good with unique pointers.
  driver.operators_.resize(driver.operators_.size() + replaceWith.size());
  for (int32_t i = driver.operators_.size() - 1;
       i >= begin + replaceWith.size();
       --i) {
    driver.operators_[i] = std::move(driver.operators_[i - replaceWith.size()]);
  }
  for (auto i = 0; i < replaceWith.size(); ++i) {
    driver.operators_[i + begin] = std::move(replaceWith[i]);
  }

  // Set the ids to be consecutive.
  for (auto i = 0; i < driver.operators_.size(); ++i) {
    driver.operators_[i]->setOperatorIdFromAdapter(i);
  }
  return replaced;
}

std::vector<core::PlanNodeId> DriverFactory::needsHashJoinBridges() const {
  return collectJoinBridgeNodeIds(
      planNodes,
      groupedExecution,
      mixedExecutionModeHashJoinNodeIds,
      [](const core::PlanNodePtr& node) {
        return std::dynamic_pointer_cast<const core::HashJoinNode>(node) !=
            nullptr;
      });
}

std::vector<core::PlanNodeId> DriverFactory::needsNestedLoopJoinBridges()
    const {
  return collectJoinBridgeNodeIds(
      planNodes,
      groupedExecution,
      mixedExecutionModeNestedLoopJoinNodeIds,
      [](const core::PlanNodePtr& node) {
        return std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(
                   node) != nullptr;
      });
}

std::vector<core::PlanNodeId> DriverFactory::needsVectorSearchJoinBridges()
    const {
  return collectJoinBridgeNodeIds(
      planNodes,
      groupedExecution,
      mixedExecutionModeVectorSearchJoinNodeIds,
      [](const core::PlanNodePtr& node) {
        return std::dynamic_pointer_cast<const core::VectorSearchJoinNode>(
                   node) != nullptr;
      });
}

std::vector<core::PlanNodeId> DriverFactory::needsSpatialJoinBridges() const {
  std::vector<core::PlanNodeId> planNodeIds;
  for (const auto& planNode : planNodes) {
    if (auto joinNode =
            std::dynamic_pointer_cast<const core::SpatialJoinNode>(planNode)) {
      // Grouped execution pipelines should not create cross-mode bridges.
      planNodeIds.emplace_back(joinNode->id());
    }
  }

  return planNodeIds;
}

std::vector<core::PlanNodeId> DriverFactory::needsIndexLookupJoinBridges()
    const {
  std::vector<core::PlanNodeId> planNodeIds;
  for (const auto& planNode : planNodes) {
    if (auto joinNode =
            std::dynamic_pointer_cast<const core::IndexLookupJoinNode>(
                planNode)) {
      if (joinNode->needsIndexSplit()) {
        planNodeIds.emplace_back(joinNode->id());
      }
    }
  }
  return planNodeIds;
}

std::vector<core::PlanNodeId> DriverFactory::needsCustomJoinBridges() const {
  // Include all mixed-mode join IDs.  Driver adapters can replace built-in
  // operators with ones that use custom bridges (e.g. cuDF replaces HashProbe
  // with an operator that calls getCustomJoinBridge instead of
  // getHashJoinBridge), so the plan node is still a HashJoinNode but the
  // bridge lookup goes through customBridges.
  folly::F14FastSet<core::PlanNodeId> mixedNodeIds;
  mixedNodeIds.insert(
      mixedExecutionModeHashJoinNodeIds.begin(),
      mixedExecutionModeHashJoinNodeIds.end());
  mixedNodeIds.insert(
      mixedExecutionModeNestedLoopJoinNodeIds.begin(),
      mixedExecutionModeNestedLoopJoinNodeIds.end());
  mixedNodeIds.insert(
      mixedExecutionModeCustomJoinNodeIds.begin(),
      mixedExecutionModeCustomJoinNodeIds.end());
  return collectJoinBridgeNodeIds(
      planNodes,
      groupedExecution,
      mixedNodeIds,
      [](const core::PlanNodePtr& node) {
        return Operator::joinBridgeFromPlanNode(node) != nullptr;
      });
}

// static
void DriverFactory::registerAdapter(DriverAdapter adapter) {
  adapters.push_back(std::move(adapter));
}

// static
std::vector<DriverAdapter> DriverFactory::adapters;

} // namespace facebook::velox::exec
