# Explicit cuDF physical plans

The physical-plan path selects GPU implementations before Velox builds drivers.
It is opt-in while engines migrate from the general cuDF driver adapter.
All code in this layer lives under `experimental/cudf`; no Velox core hook is
required.

## Entry points

Register cuDF with `CudfConfig::enableDriverAdapter = false` before constructing
tasks. For configuration-file users, set `cudf.driver_adapter_enabled=false`.
The general adapter and physical planning are mutually exclusive:
`CudfPlanRewriter::rewrite` fails with a user error if cuDF is not registered
or if the driver adapter is enabled.

Engines with ordinary Velox plans can use the compatibility rewriter:

```cpp
CudfPlanRewriter::Config config;
config.queryCtx = queryCtx; // The actual context used by the task.
config.allowCpuFallback = false; // Optional. Defaults to true.
auto physicalPlan = CudfPlanRewriter::rewrite(cpuPlan, config);
```

Engines that construct complete physical plans directly do not need the
rewriter. They can call `validateCudfPlan(plan, *queryCtx)` before creating the
task. This checks representation boundaries, source arity, node IDs, conversion
types, and terminal output. It also asks each cuDF plan node whether it can run
with the session settings of that QueryCtx: the expressions of a filter or
projection, the filter of a join, and the functions of an aggregation. For
example, cuDF cannot run a cast from VARCHAR under `legacy_cast`. Pass the
QueryCtx that the task runs with, because a plan that is valid for one session
can give wrong results under another. The operators do not repeat this check,
so an engine that builds its own plan has to call it. It does not validate the
state layout of an aggregation.

The rewriter preserves supported GPU execution for aggregation, filter/project,
hash and nested-loop joins, sorting, limits, top-N, top-N row number, window,
grouping sets, distinct markers, unique IDs, single-row enforcement, and local
boundaries. GPU scans are recognized through the connector and its cuDF data
source, which turns down table handles it cannot read; exchanges are
recognized through their explicit transport. Unsupported ordinary operators
remain CPU operators when `Config::allowCpuFallback` is true, and the rewriter
logs the reason for each one. When it is false, the rewrite fails on the first
such operator. That includes a leaf: a table scan that cuDF cannot read, an
exchange whose transport is not UCX, or an Arrow stream. Values is the one
leaf that may stay on the CPU either way, because it hands over vectors the
plan already holds. The general driver adapter differs for a table scan: it
keeps a scan that cuDF cannot read on the CPU without failing. A plan that is
invalid, such as a local merge with fewer sorting orders than sorting keys,
fails the rewrite with either setting: that is an error in the plan, not an
operator that cuDF does not support. The
caller sets this field, for example from its own session
property; the rewriter does not read `cudf.allow_cpu_fallback`, which only the
general driver adapter uses.

The rewriter and the general driver adapter both ask the definition of each
node for its placement rules (see Built-in nodes). They differ for column
types that cuDF cannot represent. The rewriter looks at the input and output
types of the node. The driver adapter, for a join, a local partition and a
local merge, looks at every node below it: each of those runs as two
operators in two pipelines, which the driver adapter converts separately, and
both have to make the same choice. A scan has no cuDF plan node, so its rule
is `isGpuTableScan()` in `GpuPlacement.h`. The
lookup side of an index lookup join is the exception: the join reads the table
handle of that scan and gets no vectors from it, so the rewriter leaves the
scan as it is and `validateCudfPlan` asks for no conversion above it. A
Filter followed by a Project is decided as one
unit, because LocalPlanner fuses the two into one FilterProject operator. Core
plan nodes that stay on the CPU are rebuilt with their rewritten sources.

## Driver counts

`cudf.max_drivers` (`CudfConfig::maxDrivers`) limits the drivers of a pipeline
that contains a cuDF plan node. Pipelines without one keep the task's driver
count. When it is unset, both use the task's count. A pipeline with a table
writer is the exception: LocalPlanner gives it the writer count of the task
and does not ask for this limit. Nodes that must run
single-threaded keep doing so: `CudfLocalMergeNode` and `CudfLocalPartitionNode`
inherit `requiresSingleThread()` from their core base classes, and the other
cuDF plan nodes override it the same way as their core counterparts. The limit
applies only to physical plans, because the general driver adapter runs after
LocalPlanner has fixed the driver counts.

## Built-in nodes

`CudfPlanNodeDefinitions.cpp` has one definition for each built-in node. A
definition says up to three things about its node:

- `unsupportedReason`: why a given core plan node cannot become the cuDF plan
  node, if it cannot.
- `lower`: how to build the cuDF plan node from the core plan node and its
  sources, which the caller has already rewritten.
- The operator that runs the cuDF plan node, or `createOperator` when
  creating it takes more than the node.

Whether cuDF can run a node is decided by the cuDF plan node, at two points:

- The constructor throws for what cuDF cannot run in any session, such as an
  unsupported join type or window function. Where the plan rewriter needs the
  reason without an exception, the rule is also a static `unsupportedReason()`
  of the node class.
- `unsupportedReasonForSession(queryCtx)` returns why the node cannot run with
  the session settings of a `QueryCtx`, such as an expression that cuDF
  evaluates differently under `legacy_cast`.

The plan rewriter and the cuDF driver adapter build the cuDF plan node and ask
it. `validateCudfPlan` asks the cuDF plan nodes of the plan it is given. The
cuDF operators do not decide again: what remains
in them are internal checks and limits that depend on the data. The definition
keeps only what the cuDF plan node cannot know, because lowering does not carry
it over, such as the masks of a MarkDistinct or the `nullAsValue` flag of a
hash join.

The rewriter and the cuDF driver adapter start from a core plan node and use
the first two. `CudfPlanNodeTranslator` starts from a cuDF plan node and uses
the third, so a plan that an engine builds from cuDF plan nodes never needs a
core plan node. A definition has only the parts that apply to its node:

- `CudfFromVeloxNode`, `CudfToVeloxNode` and `CudfBatchConcatNode` have no core
  plan node, so their definitions only create operators.
- A join becomes a probe operator, a build operator and a bridge, which the
  join bridge translators create. LocalPlanner creates the operator of a local
  exchange itself, and `CudfLocalBoundaryAdapter` replaces it. The definitions
  of these nodes do not create operators.

The list at the end of `CudfPlanNodeDefinitions.cpp` names every definition and
the parts it has. The rewriter, the conversion functions of the cuDF driver
adapter and the translator all read that list to build cuDF plan nodes and
their operators. The driver adapter still has one adapter class for each core
operator it replaces. The rewriter still names the nodes that have no cuDF
plan node: scans, exchanges and partitioned output. Two more cases stay in the
rewriter because they involve more than one node:
a Project over a Filter becomes one `CudfFilterProjectNode`, and a merge
exchange over UCX becomes an exchange under a `CudfOrderByNode`. The rewriter
also decides where a `CudfBatchConcatNode` goes; the list marks the nodes that
get one.

## Application-owned nodes

The engine selects the implementation of its custom node. This library does
not register automatic GPU replacement rules for application nodes.

Implement `CudfPlanNode`, or register a named `CudfPlanNodeDescriptor` for a
class owned by another library. Its contract declares:

- One input requirement per source: Velox, cuDF, or either representation.
- A fixed output representation, an `outputSource` whose representation is
  preserved, or neither for a terminal sink.
- A rebuilding method that installs new sources while preserving the operation,
  node ID, dynamic type, and output schema.

For example, a two-input implementation taking a device input and a host input,
and producing device vectors, declares:

```cpp
return CudfPlanNodeTraits{
    {InputRepresentation::kCudf, InputRepresentation::kVelox},
    VectorRepresentation::kCudf,
    {}};
```

A representation-preserving unary implementation declares:

```cpp
return CudfPlanNodeTraits{{InputRepresentation::kEither}, {}, 0};
```

The compatibility rewriter uses these contracts to insert `CudfFromVeloxNode`
and `CudfToVeloxNode` on individual edges. An unknown CPU node whose sources
change needs a rebuilding descriptor; the rewriter fails instead of retaining
stale sources. Operator construction stays in the application's ordinary
`Operator::PlanNodeTranslator`.

A class that derives from a core plan node, such as `core::FilterNode`, always
runs as the core CPU operator: LocalPlanner matches the core type before it
asks a `PlanNodeTranslator`. A descriptor for such a class must declare Velox
inputs and a Velox output. To run an operation on cuDF, derive the node class
from `core::PlanNode` directly.

A class that derives from a built-in cuDF plan node, such as `CudfLimitNode`,
does not get the built-in operator: the built-in translators take only the
exact built-in classes, because a subclass may add behaviour that their
operators do not have. Register a `PlanNodeTranslator` for such a class.

Register descriptors before planning. Duplicate registration names fail;
intrinsic node contracts take precedence, followed by registered descriptors
in registration order. Unregister by name for targeted test cleanup.

## Aggregation types

`CudfAggregationNode` is constructed from its source, output schema, aggregation
step, grouping keys, aggregate descriptions, and execution settings. It neither
accepts nor retains a CPU aggregation node.

The node does not carry the type of an aggregate's state. The cuDF aggregation
operators take it from the aggregate function, which declares a state type for
its raw input types, as the CPU operators do. A plan that needs a different
state has to name an aggregate function that declares it, and the cuDF
operators have to implement that function.

## Temporary local boundaries and transports

Core LocalPlanner still owns local-exchange queues and pipeline splitting.
`CudfLocalPartitionNode` and `CudfLocalMergeNode` preserve that infrastructure.
A mandatory narrow adapter constructs their GPU operators after driver creation.
It performs no capability checks or CPU/GPU selection. The general
operator-adapter registry is not used by this path.

HTTP exchange consumes and produces host vectors. UCX exchange consumes and
produces cuDF vectors; the rewriter inserts the appropriate conversions.
Coordinator-facing Presto output remains HTTP. A UCX merge input is represented
as an ordinary UCX exchange followed by an explicit GPU sort, with the original
exchange ID retained for split delivery.

Filter/project fusion is performed by constructing one `CudfFilterProjectNode`
during rewriting. This does not introduce a general multi-node LocalPlanner
fusion hook.

## Current scope

This is an in-process physical-plan API and migration path. Coordinator wire
formats, complete physical-node serialization/trace replay, new compact
aggregation encodings, and removal of the remaining local-boundary adapter are
separate follow-ups. Existing legacy execution stays the default until an
engine explicitly opts in.

Tests should pass the intended plan explicitly, for example
`AssertQueryBuilder(rewriteToCudfPlan(plan, queryCtx)).queryCtx(queryCtx)`
using the test helper, or
`AssertQueryBuilder(physicalPlan)`. AssertQueryBuilder itself does not translate
plans.
