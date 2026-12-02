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

#include "velox/exec/FilterProject.h"
#include "velox/exec/HashBuild.h"
#include "velox/exec/HashProbe.h"
#include "velox/experimental/wave/exec/Project.h"
#include "velox/experimental/wave/exec/TableScan.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/Values.h"
#include "velox/expression/CoalesceExpr.h"
#include "velox/expression/ConstantExpr.h"
#include "velox/expression/FieldReference.h"
#include "velox/expression/LambdaExpr.h"
#include "velox/expression/ScopedVarSetter.h"
#include "velox/expression/TryExpr.h"

DEFINE_int32(ld_cost, 10, "Cost of load from memory");
DEFINE_int32(st_cost, 40, "Cost of store to memory");
DEFINE_int32(
    wave_kernel_break_cost,
    30,
    "Fixed cost per row of a kernel break: launch, sync and status traffic");
DEFINE_int32(
    wave_max_parallel_boxes,
    8,
    "Maximum number of parallel kernel boxes for independent expressions");
DEFINE_int32(
    wave_parallel_min_cost,
    40,
    "Minimum cost per row of independent expressions to consider running "
    "them in parallel kernel boxes");
DEFINE_int32(
    wave_assumed_array_size,
    8,
    "Assumed number of elements of an array or map for costing");
DEFINE_int32(
    wave_assumed_string_bytes,
    24,
    "Assumed number of bytes of a string for costing");

namespace facebook::velox::wave {

using common::Subfield;
using exec::Expr;

std::string CodePosition::toString() const {
  if (empty()) {
    return "empty";
  }
  return fmt::format("<K:{}, S:{}, B:{}>", kernelSeq, step, branchIdx);
}

std::string OperandFlags::toString() const {
  return fmt::format(
      "{{flags: def={} first={} last={} wrap={} store={}}}",
      definedIn.toString(),
      firstUse.toString(),
      lastUse.toString(),
      wrappedAt,
      needStore);
}

void TableScanStep::visitResults(
    std::function<void(AbstractOperand*)> visitor) const {
  for (auto& out : results) {
    visitor(out);
  }
}

void ValuesStep::visitResults(
    std::function<void(AbstractOperand*)> visitor) const {
  for (auto& out : results) {
    visitor(out);
  }
}

void Compute::visitReferences(
    std::function<void(AbstractOperand*)> visitor) const {
  for (auto& in : operand->inputs) {
    visitor(in);
  }
}

void Compute::visitResults(
    std::function<void(AbstractOperand*)> visitor) const {
  visitor(operand);
}

void AggregateProbe::visitReferences(
    std::function<void(AbstractOperand*)> visitor) const {
  for (auto& key : keys) {
    visitor(key);
  }
}

void AggregateUpdate::visitReferences(
    std::function<void(AbstractOperand*)> visitor) const {
  for (auto& arg : args) {
    visitor(arg);
  }
  if (condition) {
    visitor(condition);
  }
}

void ReadAggregation::visitResults(
    std::function<void(AbstractOperand*)> visitor) const {
  for (auto& key : keys) {
    visitor(key);
  }
  for (auto& func : funcs) {
    visitor(func->result);
  }
}

AbstractOperand* markUse(AbstractOperand* op) {
  ++op->numUses;
  return op;
}

AbstractOperand* Scope::findValue(const Value& value) {
  auto it = operandMap.find(value);
  if (it == operandMap.end()) {
    if (parent) {
      return parent->findValue(value);
    }
    return nullptr;
  }
  return it->second;
}

std::string Scope::toString() const {
  std::stringstream out;
  for (auto& pair : operandMap) {
    out << pair.first.toString() << " = " << pair.second->toString() << "\n";
  }
  return out.str();
}

AbstractOperand* CompileState::fieldToOperand(Subfield& field, Scope* scope) {
  VELOX_CHECK(!namesResolved_);
  auto* op = scope->findValue(Value(&field));
  if (op) {
    return markUse(op);
  }

  auto* name = &field.baseName();
  VELOX_CHECK_EQ(topScopes_.size(), renames_.size());
  for (int32_t i = renames_.size() - 1; i >= 0; --i) {
    auto* op = topScopes_[i].findValue(Value(&field));
    if (op) {
      return markUse(op);
    }
    auto it = renames_[i].find(*name);
    if (it == renames_[i].end()) {
      VELOX_FAIL("Can't resolve {}", *name);
    }
    name = &it->second;
    auto* temp = toSubfield(*name);
    auto* def = topScopes_[i].findValue(Value(temp));
    if (def) {
      return markUse(def);
    }
  }
  VELOX_FAIL("Unresolved {}", *name);
}

AbstractOperand* CompileState::fieldToOperand(
    const core::FieldAccessTypedExpr& field,
    Scope* scope) {
  Subfield* subfield = toSubfield(field.name());
  return fieldToOperand(*subfield, scope);
}

std::vector<AbstractOperand*> CompileState::rowTypeToOperands(
    const RowTypePtr& rowType,
    DefinesMap* defines) {
  std::vector<AbstractOperand*> ops;
  for (auto i = 0; i < rowType->size(); ++i) {
    auto* field = toSubfield(rowType->nameOf(i));
    ops.push_back(fieldToOperand(*field, &topScope_));
    if (defines != nullptr) {
      (*defines)[Value(field)] = ops.back();
    }
  }
  return ops;
}

namespace {
bool mayRaise(const AbstractOperand* op);
} // namespace

AbstractOperand* CompileState::keepErrors(AbstractOperand* op) {
  auto* kept = newOperand(op->type, "r");
  kept->expr = op->expr;
  kept->isDeferError = true;
  kept->cost = 1;
  kept->costWithChildren = op->costWithChildren + 1;
  kept->inputs = {op};
  return kept;
}

AbstractOperand* CompileState::conditionalOperand(
    const Expr& expr,
    ConditionalKind kind,
    Scope* scope) {
  const bool isSwitch = kind == ConditionalKind::kSwitch;
  const bool isConjunct =
      kind == ConditionalKind::kAnd || kind == ConditionalKind::kOr;
  auto& inputs = expr.inputs();
  std::vector<AbstractOperand*> opInputs;
  int32_t cost = 1;
  Scope clauseScope(scope);
  for (auto i = 0; i < inputs.size(); ++i) {
    if (!isSwitch || i % 2 == 0) {
      clauseScope.operandMap.clear();
    }
    auto* input = exprToOperand(*inputs[i], &clauseScope);
    cost += input->costWithChildren;
    if (isConjunct && mayRaise(input)) {
      // The error is kept until a later input decides the row.
      input = keepErrors(input);
    }
    opInputs.push_back(input);
  }
  // The operands of the inputs that come from the enclosing scopes are shared
  // with other expressions.
  folly::F14FastSet<AbstractOperand*> outer;
  for (auto* enclosing = scope; enclosing; enclosing = enclosing->parent) {
    for (auto& [value, op] : enclosing->operandMap) {
      outer.insert(op);
    }
  }
  folly::F14FastSet<AbstractOperand*> visited;
  std::vector<AbstractOperand*> sharedOps;
  std::function<void(AbstractOperand*)> findShared = [&](AbstractOperand* op) {
    if (op->constant || !visited.insert(op).second) {
      return;
    }
    if (outer.contains(op)) {
      sharedOps.push_back(op);
      return;
    }
    for (auto* input : op->inputs) {
      findShared(input);
    }
  };
  for (auto* input : opInputs) {
    findShared(input);
  }
  auto result = newOperand(expr.type(), "r");
  result->expr = &expr;
  result->conditional = kind;
  result->conditionalShared = std::move(sharedOps);
  result->cost = 1;
  result->costWithChildren = cost;
  result->inputs = std::move(opInputs);
  scope->operandMap[toValue(expr)] = result;
  return result;
}

void newKernel(PipelineCandidate& candidate);

namespace {
std::atomic<int64_t> parallelLevelCounter{0};

const FunctionMetadata* exprMetadata(const Expr& expr) {
  std::vector<TypePtr> types;
  for (auto& input : expr.inputs()) {
    types.push_back(input->type());
  }
  return waveRegistry().tryMetadata(FunctionKey(expr.name(), types));
}

int32_t assumedElements(const Type& type) {
  switch (type.kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return FLAGS_wave_assumed_string_bytes;
    case TypeKind::ARRAY:
    case TypeKind::MAP:
      return FLAGS_wave_assumed_array_size;
    default:
      return 0;
  }
}
} // namespace

int64_t numParallelKernelLevels() {
  return parallelLevelCounter;
}

bool functionRetriable(const Expr& expr) {
  auto* metadata = exprMetadata(expr);
  return metadata && (metadata->allocates || metadata->mayGiveUp);
}

// True if 'expr', a part of a lambda body, calls a function that allocates,
// also in a nested lambda.
bool bodyAllocates(const Expr& expr) {
  if (auto* lambda = dynamic_cast<const exec::LambdaExpr*>(&expr)) {
    return bodyAllocates(*lambda->body());
  }
  if (!expr.isSpecialForm()) {
    auto* metadata = exprMetadata(expr);
    if (metadata && metadata->allocates) {
      return true;
    }
  }
  for (auto& input : expr.inputs()) {
    if (bodyAllocates(*input)) {
      return true;
    }
  }
  return false;
}

int32_t functionCost(const Expr& expr) {
  auto* metadata = exprMetadata(expr);
  if (!metadata) {
    return 1;
  }
  int32_t cost = metadata->cost;
  for (auto& input : expr.inputs()) {
    cost += metadata->costPerElement * assumedElements(*input->type());
  }
  return cost;
}

namespace {
// Returns the subfield step of 'expr' if it is a struct field access or an
// element_at of a map with a constant key, e.g. ".a" or "[12]", and sets
// 'input' to the accessed expression. Returns nullopt otherwise.
std::optional<std::string> subfieldStep(const Expr& expr, const Expr*& input) {
  if (auto* reference = dynamic_cast<const exec::FieldReference*>(&expr)) {
    if (reference->inputs().size() != 1) {
      return std::nullopt;
    }
    input = reference->inputs()[0].get();
    return "." + reference->name();
  }
  if (expr.name() != "element_at" || expr.inputs().size() != 2 ||
      !expr.inputs()[0]->type()->isMap()) {
    return std::nullopt;
  }
  auto* key = dynamic_cast<const exec::ConstantExpr*>(expr.inputs()[1].get());
  if (!key || key->value()->isNullAt(0)) {
    return std::nullopt;
  }
  input = expr.inputs()[0].get();
  const auto& value = key->value();
  switch (value->typeKind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::INTEGER:
      return fmt::format(
          "[{}]", value->as<SimpleVector<int32_t>>()->valueAt(0));
    case TypeKind::BIGINT:
      return fmt::format(
          "[{}]", value->as<SimpleVector<int64_t>>()->valueAt(0));
    default:
      return std::nullopt;
  }
}
} // namespace

AbstractOperand* FOLLY_NULLABLE
CompileState::dereferenceOperand(const Expr& expr, Scope* scope) {
  std::vector<std::string> steps;
  const Expr* current = &expr;
  for (;;) {
    const Expr* input = nullptr;
    auto step = subfieldStep(*current, input);
    if (!step.has_value()) {
      break;
    }
    steps.push_back(std::move(*step));
    VELOX_CHECK_NOT_NULL(input);
    current = input;
  }
  auto* base = dynamic_cast<const exec::FieldReference*>(current);
  if (steps.empty() || !base || !base->inputs().empty()) {
    return nullptr;
  }
  auto* baseOperand = exprToOperand(*current, scope);
  VELOX_CHECK_NOT_NULL(baseOperand);
  auto& segment = segments_[baseOperand->definingSegment];
  if (segment.boundary != BoundaryType::kSource || segment.steps.empty() ||
      segment.steps[0]->kind() != StepKind::kTableScan) {
    return nullptr;
  }
  auto path = baseOperand->label;
  for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
    path += *it;
  }
  auto* subfield = toSubfield(path);
  auto& scan = segment.steps[0]->as<TableScanStep>();
  auto it = scan.defines.find(Value(subfield));
  if (it != scan.defines.end()) {
    return markUse(it->second);
  }
  auto* op = newOperand(expr.type(), path);
  op->definingSegment = baseOperand->definingSegment;
  op->sourceNullable = true;
  op->needsStore = true;
  scan.defines[Value(subfield)] = op;
  scan.results.push_back(op);
  segment.topLevelDefined.push_back(op);
  return markUse(op);
}

namespace {
// True if computing 'op' may raise an error that TRY would catch.
bool mayRaise(const AbstractOperand* op) {
  if (op->constant || op->expr == nullptr) {
    return false;
  }
  if (op->isTry) {
    return false;
  }
  if (op->isDeferError) {
    return true;
  }
  if (auto* metadata = exprMetadata(*op->expr);
      metadata != nullptr && metadata->maySetStatus) {
    return true;
  }
  for (auto* input : op->inputs) {
    if (mayRaise(input)) {
      return true;
    }
  }
  return false;
}
} // namespace

AbstractOperand* CompileState::exprToOperand(const Expr& expr, Scope* scope) {
  auto value = toValue(expr);
  auto op = scope->findValue(value);
  if (op) {
    return op;
  }
  if (auto* field = dynamic_cast<const exec::FieldReference*>(&expr);
      field && !field->inputs().empty()) {
    auto* result = dereferenceOperand(expr, scope);
    VELOX_CHECK_NOT_NULL(
        result,
        "Only struct fields of scan columns are supported: {}",
        expr.toString());
    return result;
  }
  if (auto* result = dereferenceOperand(expr, scope)) {
    // A map element with a constant key read from a scan column.
    return result;
  }
  if (auto* field = dynamic_cast<const exec::FieldReference*>(&expr)) {
    auto subfield = toSubfield(field->name());
    auto result = fieldToOperand(*subfield, scope);
    if (result) {
      return result;
    }
    VELOX_FAIL("Should have been defined");
  } else if (auto* constant = dynamic_cast<const exec::ConstantExpr*>(&expr)) {
    auto op = newOperand(constant->value()->type(), constant->toString());
    op->constant = constant->value();
    if (constant->value()->isNullAt(0)) {
      op->literalNull = true;
    } else {
      op->notNull = true;
    }
    return op;
  } else if (auto special = dynamic_cast<const exec::SpecialForm*>(&expr)) {
    if (dynamic_cast<const exec::SwitchExpr*>(special)) {
      return conditionalOperand(expr, ConditionalKind::kSwitch, scope);
    }
    if (expr.isAnd() || expr.isOr()) {
      return conditionalOperand(
          expr,
          expr.isAnd() ? ConditionalKind::kAnd : ConditionalKind::kOr,
          scope);
    }
    if (dynamic_cast<const exec::CoalesceExpr*>(special)) {
      return conditionalOperand(expr, ConditionalKind::kCoalesce, scope);
    }
    if (dynamic_cast<const exec::TryExpr*>(special)) {
      return tryOperand(expr, scope);
    }
    VELOX_UNSUPPORTED("No special forms: {}", expr.toString(1));
  }
  std::vector<AbstractOperand*> inputs;
  std::vector<LambdaArg> lambdas;
  int32_t totalCost = 0;
  for (auto i = 0; i < expr.inputs().size(); ++i) {
    auto& in = expr.inputs()[i];
    if (auto* lambda = dynamic_cast<const exec::LambdaExpr*>(in.get())) {
      lambdas.push_back({lambda, i, 0, 0});
      totalCost += lambdaCost(*lambda) * FLAGS_wave_assumed_array_size;
      continue;
    }
    inputs.push_back(exprToOperand(*in, scope));

    totalCost += inputs.back()->costWithChildren;
  }
  const auto numArgs = inputs.size();
  for (auto& lambda : lambdas) {
    lambda.firstCapture = static_cast<int32_t>(inputs.size());
    for (auto& capture : lambda.lambda->captures()) {
      inputs.push_back(exprToOperand(*capture, scope));
    }
    lambda.numCaptures =
        static_cast<int32_t>(inputs.size()) - lambda.firstCapture;
  }
  {
    // A null literal argument makes the result null without running the
    // function or computing the other arguments. Null checks look only at
    // computed operands, not at literals. This holds for all Wave functions,
    // also for the ones with lambdas that Velox does not mark default null,
    // except for their nullable arguments.
    auto* metadata = exprMetadata(expr);
    for (auto i = 0; i < numArgs; ++i) {
      auto* input = inputs[i];
      if (input->literalNull &&
          !(metadata && isNullableArgument(*metadata, lambdas, i))) {
        auto* result = newOperand(expr.type(), "null");
        result->constant = BaseVector::createNullConstant(
            expr.type(), 1, input->constant->pool());
        result->literalNull = true;
        scope->operandMap[value] = result;
        return result;
      }
    }
  }
  auto result = newOperand(expr.type(), "r");
  result->retriable = functionRetriable(expr);
  if (auto* metadata = exprMetadata(expr)) {
    result->varlenAllocates = metadata->allocates;
    result->varlenMayGiveUp = metadata->mayGiveUp;
    result->varlenUnitsPerRow = metadata->unitsPerRow;
    result->varlenLevels = metadata->allocationLevels;
  }
  for (auto& lambda : lambdas) {
    if (bodyAllocates(*lambda.lambda->body())) {
      result->lambdaAllocates = true;
      result->retriable = true;
      result->varlenAllocates = true;
    }
  }
  result->expr = &expr;
  result->cost = functionCost(expr);
  result->costWithChildren = totalCost + result->cost;
  if (!expr.propagatesNulls() &&
      expr.vectorFunctionMetadata().defaultNullBehavior && numArgs > 1) {
    // A null argument with no error cancels an error in another argument of
    // a function with default null behavior, as in Velox. The arguments are
    // computed before the null check of the call, see
    // placeCheckingArguments(), so their errors are kept until it.
    // An argument used more than once, also by other calls, gets one
    // wrapper, which has its error.
    for (auto i = 0; i < numArgs; ++i) {
      if (!mayRaise(inputs[i])) {
        continue;
      }
      if (auto it = argumentWrappers_.find(inputs[i]);
          it != argumentWrappers_.end()) {
        inputs[i] = it->second;
        continue;
      }
      auto* deferred = newOperand(inputs[i]->type, "r");
      deferred->expr = inputs[i]->expr;
      deferred->isDeferError = true;
      deferred->cost = 1;
      deferred->costWithChildren = inputs[i]->costWithChildren + 1;
      deferred->inputs = {inputs[i]};
      argumentWrappers_[inputs[i]] = deferred;
      inputs[i] = deferred;
    }
  }
  result->inputs = std::move(inputs);
  result->lambdas = std::move(lambdas);
  scope->operandMap[value] = result;
  return result;
}

AbstractOperand* CompileState::tryOperand(const Expr& tryExpr, Scope* scope) {
  VELOX_CHECK_EQ(tryExpr.inputs().size(), 1);
  // Subexpressions under TRY are not shared with the outside, where an error
  // must fail the query.
  Scope tryScope(scope);
  auto* input = exprToOperand(*tryExpr.inputs()[0], &tryScope);
  if (!mayRaise(input)) {
    return input;
  }
  auto* result = newOperand(tryExpr.type(), "r");
  result->expr = &tryExpr;
  result->isTry = true;
  result->cost = 1;
  result->costWithChildren = input->costWithChildren + 1;
  result->inputs = {input};
  scope->operandMap[toValue(tryExpr)] = result;
  return result;
}

namespace {
// Adds 1 to 'numTrees' for each computed operand in the tree of 'op', counting
// each operand once per tree.
void countTrees(
    AbstractOperand* op,
    folly::F14FastSet<AbstractOperand*>& visited,
    folly::F14FastMap<AbstractOperand*, int32_t>& numTrees) {
  if (op->constant || op->inputs.empty() || !visited.insert(op).second) {
    return;
  }
  ++numTrees[op];
  for (auto* input : op->inputs) {
    countTrees(input, visited, numTrees);
  }
}

// Replaces the inputs of the operands in the tree of 'op' that have an
// operand in 'replacements'.
void replaceInputs(
    AbstractOperand* op,
    const folly::F14FastMap<AbstractOperand*, AbstractOperand*>& replacements,
    folly::F14FastSet<AbstractOperand*>& visited) {
  if (op->constant || !visited.insert(op).second) {
    return;
  }
  for (auto& input : op->inputs) {
    replaceInputs(input, replacements, visited);
    // The wrapper of a shared operand keeps the operand as input.
    if (auto it = replacements.find(input);
        it != replacements.end() && it->second != op) {
      input = it->second;
    }
  }
}
} // namespace

void CompileState::shareSubexpressions(std::vector<AbstractOperand*>& exprs) {
  folly::F14FastMap<AbstractOperand*, int32_t> numTrees;
  for (auto* expr : exprs) {
    folly::F14FastSet<AbstractOperand*> visited;
    countTrees(expr, visited, numTrees);
  }
  std::vector<AbstractOperand*> shared;
  for (auto& [op, count] : numTrees) {
    if (count > 1) {
      shared.push_back(op);
    }
  }
  if (shared.empty()) {
    return;
  }
  // An input is created before the operands that use it.
  std::sort(shared.begin(), shared.end(), [](auto* left, auto* right) {
    return left->id < right->id;
  });
  folly::F14FastMap<AbstractOperand*, AbstractOperand*> replacements;
  auto& segment = segments_.back();
  for (auto* op : shared) {
    const bool isResult =
        std::find(exprs.begin(), exprs.end(), op) != exprs.end();
    // A result fails the query on error in any row.
    if (isResult || !mayRaise(op)) {
      segment.shared.push_back(op);
      continue;
    }
    auto* result = newOperand(op->type, "r");
    result->expr = op->expr;
    result->isDeferError = true;
    result->cost = 1;
    result->costWithChildren = op->costWithChildren + 1;
    result->inputs = {op};
    replacements[op] = result;
    segment.shared.push_back(result);
  }
  folly::F14FastSet<AbstractOperand*> visited;
  for (auto* expr : exprs) {
    replaceInputs(expr, replacements, visited);
  }
  for (auto& [value, op] : topScope_.operandMap) {
    if (auto it = replacements.find(op); it != replacements.end()) {
      op = it->second;
    }
  }
}

Segment& CompileState::addSegment(
    BoundaryType boundary,
    const core::PlanNode* node,
    RowTypePtr outputType) {
  segments_.emplace_back();
  auto& last = segments_.back();
  last.ordinal = segments_.size() - 1;
  last.boundary = boundary;
  last.planNode = node;
  if (outputType && boundary == BoundaryType::kSource) {
    int32_t size = outputType->size();
    for (auto i = 0; i < size; ++i) {
      auto* subfield = toSubfield(outputType->nameOf(i));
      Value value(subfield);
      auto* op = newOperand(outputType->childAt(i), outputType->nameOf(i));
      op->definingSegment = last.ordinal;
      op->sourceNullable = boundary == BoundaryType::kSource;
      op->needsStore = boundary == BoundaryType::kSource;
      topScope_.operandMap[value] = op;
      last.topLevelDefined.push_back(op);
    }
  }
  last.outputType = outputType;
  return last;
}

void CompileState::tryFilter(const Expr& expr, const RowTypePtr& outputType) {
  auto& last = addSegment(BoundaryType::kExpr, nullptr, nullptr);
  last.topLevelDefined.push_back(exprToOperand(expr, &topScope_));
}

std::vector<AbstractOperand*> CompileState::tryExprSet(
    const exec::ExprSet& exprSet,
    int32_t begin,
    int32_t end,
    const std::vector<IdentityProjection>* resultProjections,
    const RowTypePtr& outputType) {
  auto& exprs = exprSet.exprs();
  std::vector<AbstractOperand*> result;
  std::vector<Subfield*> resultSubfield;
  for (auto i = begin; i < end; ++i) {
    result.push_back(exprToOperand(*exprs[i], &topScope_));
    int32_t outputIdx = -1;
    for (auto& projection : *resultProjections) {
      if (projection.inputChannel == i) {
        outputIdx = projection.outputChannel;
        break;
      }
    }
    VELOX_CHECK_NE(-1, outputIdx);
    auto* subfield = toSubfield(outputType->nameOf(outputIdx));
    resultSubfield.push_back(subfield);
  }
  shareSubexpressions(result);
  for (auto i = 0; i < result.size(); ++i) {
    topScope_.operandMap[Value(resultSubfield[i])] = result[i];
    segments_.back().projectedName.push_back(resultSubfield[i]);
    segments_.back().topLevelDefined.push_back(result[i]);
  }
  return result;
}

std::unordered_map<std::string, std::string> makeRenames(
    const std::vector<IdentityProjection>& identities,
    const RowTypePtr inputType,
    const RowTypePtr& outputType) {
  std::unordered_map<std::string, std::string> map;
  for (auto p : identities) {
    map[outputType->nameOf(p.outputChannel)] =
        inputType->nameOf(p.inputChannel);
  }
  return map;
}

void CompileState::tryFilterProject(
    exec::Operator* op,
    RowTypePtr& outputType,
    int32_t& nodeIndex) {
  auto inputType = outputType;
  auto* filterProject = op->as<exec::FilterProject>();
  VELOX_CHECK_NOT_NULL(filterProject);
  outputType = driverFactory_.planNodes[nodeIndex]->outputType();
  auto data = filterProject->exprsAndProjection();
  auto& identityProjections = filterProject->identityProjections();
  int32_t firstProjection = 0;
  if (data.hasFilter) {
    tryFilter(*data.exprs->exprs()[0], outputType);
    auto filterOp = segments_.back().topLevelDefined[0];
    addSegment(BoundaryType::kFilter, nullptr, outputType);
    auto filterStep = makeStep<Filter>();
    filterStep->flag = filterOp;
    filterStep->nthWrap = wrapId_++;
    filterStep->indices = newOperand(INTEGER(), "indices");
    filterStep->indices->notNull = true;

    segments_.back().steps.push_back(filterStep);
    // If no projections, filter only. Done. Else take the output type
    // from the project node that follows and place the exprs.
    if (data.resultProjections->empty()) {
      return;
    }
    firstProjection = 1;
    ++nodeIndex;
    outputType = driverFactory_.planNodes[nodeIndex]->outputType();
    segments_.back().outputType = outputType;
  } else {
    addSegment(BoundaryType::kExpr, nullptr, nullptr);
  }

  auto operands = tryExprSet(
      *data.exprs,
      firstProjection,
      data.exprs->exprs().size(),
      data.resultProjections,
      outputType);
  renames_.push_back(makeRenames(identityProjections, inputType, outputType));
  topScopes_.push_back(std::move(topScope_));
}

bool CompileState::tryPlanOperator(
    exec::Operator* op,
    int32_t& nodeIndex,
    RowTypePtr& outputType) {
  auto& name = op->operatorType();
  if (name == "Values" || name == "TableScan") {
    auto node = driverFactory_.planNodes[nodeIndex];
    outputType = driverFactory_.planNodes[nodeIndex]->outputType();
    addSegment(BoundaryType::kSource, node.get(), outputType);
    if (name == "TableScan") {
      auto step = makeStep<TableScanStep>();
      step->node = dynamic_cast<const core::TableScanNode*>(node.get());
      step->results = rowTypeToOperands(node->outputType(), &step->defines);
      segments_.back().steps.push_back(step);
    } else {
      auto step = makeStep<ValuesStep>();
      step->node = dynamic_cast<const core::ValuesNode*>(node.get());
      step->results = rowTypeToOperands(node->outputType());
      segments_.back().steps.push_back(step);
    }
  } else if (name == "FilterProject") {
    tryFilterProject(op, outputType, nodeIndex);
  } else if (name == "HashBuild") {
    auto* node = inputPlanNode<core::HashJoinNode>(nodeIndex);
    VELOX_CHECK_NOT_NULL(node);
    addSegment(BoundaryType::kHashBuild, node, node->outputType());
    auto step = makeStep<JoinBuild>();
    auto* state = newState(StateKind::kHashBuild, node->id(), "");
    step->state = state;
    step->id = atoi(node->id().c_str());
    auto* build = op->as<exec::HashBuild>();
    VELOX_CHECK_NOT_NULL(build);
    step->joinBridge = build->joinBridge();
    auto& keys = node->rightKeys();
    for (auto i = 0; i < keys.size(); ++i) {
      step->keys.push_back(
          fieldToOperand(*toSubfield(keys[i]->name()), &topScope_));
    }
    auto& rightType = node->sources()[1]->outputType();
    for (auto i : build->dependentChannels()) {
      auto& name = rightType->nameOf(i);
      step->dependent.push_back(fieldToOperand(*toSubfield(name), &topScope_));
    }
    step->joinType = node->joinType();
    step->continueLabel_ = ++nextContinueLabel_;
    segments_.back().steps.push_back(step);
    // A join build has no output columns.
    segments_.back().outputType = ROW({}, {});
  } else if (name == "HashProbe") {
    auto* probe = op->as<exec::HashProbe>();
    VELOX_CHECK_NOT_NULL(probe);
    auto* node = dynamic_cast<const core::HashJoinNode*>(
        driverFactory_.planNodes[nodeIndex].get());
    VELOX_CHECK_NOT_NULL(node);
    addSegment(BoundaryType::kJoin, node, node->outputType());
    auto step = makeStep<JoinProbe>();
    auto* state = newState(StateKind::kHashBuild, node->id(), "");
    step->hits = newOperand(BIGINT(), "hits");
    auto& keys = node->leftKeys();
    for (auto& key : keys) {
      step->keys.push_back(
          fieldToOperand(*toSubfield(key->name()), &topScope_));
    }
    step->state = state;
    step->id = atoi(node->id().c_str());
    segments_.back().steps.push_back(step);
    step->joinType = node->joinType();
    auto expand = makeStep<JoinExpand>();
    step->expand = expand;
    expand->nthWrap = wrapId_++;
    expand->state = step->state;
    expand->joinBridge = probe->joinBridge();
    expand->planNodeId = node->id();
    expand->id = step->id;
    expand->tableType = exec::HashProbe::makeTableType(
        node->sources()[1]->outputType().get(), node->rightKeys());
    for (auto& projection : probe->tableOutputProjections()) {
      auto& name = expand->tableType->nameOf(projection.inputChannel);
      expand->tableChannels.push_back(projection.inputChannel);
      auto* op =
          newOperand(expand->tableType->childAt(projection.inputChannel), name);
      expand->dependent.push_back(op);
      auto* subfield = toSubfield(name);
      Value value(subfield);
      topScope_.operandMap[value] = op;
    }
    expand->numKeys = step->keys.size();
    expand->nullableKeys = false;
    expand->continueLabel_ = ++nextContinueLabel_;
    auto* filter = probe->filterExprSet();
    if (filter) {
      expand->filter = exprToOperand(*filter->exprs()[0], &topScope_);
    }
    expand->hits = step->hits;
    expand->indices = newOperand(INTEGER(), "join_rows");
    expand->indices->notNull = true;
  } else if (name == "Aggregation") {
    auto* node = dynamic_cast<const core::AggregationNode*>(
        driverFactory_.planNodes[nodeIndex].get());
    VELOX_CHECK_NOT_NULL(node);
    addSegment(BoundaryType::kAggregation, node, nullptr);
    auto step = makeStep<AggregateProbe>();
    auto* state = newState(StateKind::kGroupBy, node->id(), "");
    auto aggregationStep = node->step();
    step->state = state;
    step->id = ++aggCounter_;
    step->rows = newOperand(BIGINT(), "rows");
    step->continueLabelN = ++nextContinueLabel_;
    std::vector<AbstractOperand*> aggResults;
    for (auto& key : node->groupingKeys()) {
      step->keys.push_back(fieldToOperand(*key, &topScope_));
    }
    std::vector<const AggregateUpdate*> allUpdates;
    auto& output = node->outputType();
    for (auto i = 0; i < node->aggregates().size(); ++i) {
      auto& agg = node->aggregates()[i];
      std::vector<AbstractOperand*> args;
      for (auto& expr : agg.call->inputs()) {
        if (auto fieldAccess =
                std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(
                    expr)) {
          args.push_back(fieldToOperand(*fieldAccess, &topScope_));
        } else if (
            auto literal =
                std::dynamic_pointer_cast<const core::ConstantTypedExpr>(
                    expr)) {
          auto expr = std::make_shared<exec::ConstantExpr>(
              literal->toConstantVector(pool_));
          args.push_back(exprToOperand(*expr, &topScope_));
        } else {
          VELOX_FAIL("Bad arg to aggregation");
        }
      }
      auto* func = makeStep<AggregateUpdate>();
      func->step = aggregationStep;
      func->name = agg.call->name();
      func->accumulatorIdx = i;
      func->rows = step->rows;
      func->signature = agg.rawInputTypes;
      func->generator = aggregateRegistry().getGenerator(*func);
      func->args = std::move(args);
      allUpdates.push_back(func);
    }
    step->updates = allUpdates;
    segments_.back().steps.push_back(step);
    outputType = node->outputType();
    addSegment(BoundaryType::kSource, node, outputType);
    auto read = makeStep<ReadAggregation>();
    read->probe = step;
    read->state = state;
    read->continueLabelN = ++nextContinueLabel_;

    for (auto i = 0; i < node->groupingKeys().size(); ++i) {
      read->keys.push_back(
          fieldToOperand(*toSubfield(outputType->nameOf(i)), &topScope_));
    }
    read->funcs = std::move(allUpdates);
    for (auto i = 0; i < read->funcs.size(); ++i) {
      const_cast<AggregateUpdate*>(read->funcs[i])->result = fieldToOperand(
          *toSubfield(output->nameOf(i + read->keys.size())), &topScope_);
    }
    segments_.back().steps.push_back(read);
  } else {
    return false;
  }
  return true;
}

bool CompileState::makeSegments(int32_t& operatorIndex) {
  auto operators = driver_.operators();
  int32_t nodeIndex = 0;
  RowTypePtr outputType;
  RowTypePtr inputType;
  for (; operatorIndex < operators.size(); ++operatorIndex) {
    if (!tryPlanOperator(operators[operatorIndex], nodeIndex, outputType)) {
      break;
    }
    if (startNodeId_.empty()) {
      startNodeId_ = operators[operatorIndex]->planNodeId();
    }
    ++nodeIndex;
  }
  if (!segments_.back().outputType) {
    segments_.back().outputType = outputType;
  }
  for (auto i = 0; i < outputType->size(); ++i) {
    auto* result =
        fieldToOperand(*toSubfield(outputType->nameOf(i)), &topScope_);
    // Returned to host, must be in memory.
    result->needsStore = true;
  }
  return true;
}

int32_t countLoads(PipelineCandidate& candidate, AbstractOperand* op) {
  int32_t count = 0;
  auto& f = candidate.flags(op);
  if (f.needStore) {
    return 1;
  }
  for (auto* in : op->inputs) {
    count += countLoads(candidate, in);
  }
  return count;
}

bool isInlinable(PipelineCandidate& candidate, AbstractOperand* op) {
  auto& flags = candidate.flags(op);
  if (flags.needStore) {
    return true;
  }
  int32_t numLoads = countLoads(candidate, op);
  if (op->numUses < 2) {
    return true;
  }
  return numLoads * op->numUses < 5;
}

void recordReference(PipelineCandidate& candidate, AbstractOperand* op) {
  auto& flags = candidate.flags(op);
  if (flags.firstUse.empty()) {
    flags.firstUse = CodePosition(
        candidate.steps.size() - 1,
        candidate.boxIdx,
        candidate.currentBox->steps.size());
  }
  if (flags.wrappedAt == AbstractOperand::kNoWrap) {
    bool first = true;
    for (auto seq = flags.definedIn.kernelSeq; seq < candidate.steps.size();
         ++seq) {
      auto branch = first ? flags.definedIn.branchIdx : 0;
      auto* box = &candidate.steps[seq][branch];
      if (!first) {
        flags.needStore = true;
        if (candidate.steps[seq].size() > 1) {
          // if multiple parallel kernel boxes, no cardinality change.
          continue;
        }
      }
      for (auto i = first ? flags.definedIn.step + 1 : 0; i < box->steps.size();
           ++i) {
        auto nthWrap = box->steps[i]->isWrap();
        if (nthWrap != AbstractOperand::kNoWrap) {
          op->wrappedAt = nthWrap;
          flags.wrappedAt = nthWrap;
          break;
        }
      }
      first = false;
    }
  }
  flags.lastUse = CodePosition(
      candidate.steps.size() - 1,
      candidate.boxIdx,
      candidate.currentBox->steps.size());
}

void distinctLeavesInner(
    PipelineCandidate& candidate,
    AbstractOperand* op,
    folly::F14FastSet<AbstractOperand*>& ops) {
  if (op->constant) {
    return;
  }
  if (ops.count(op)) {
    return;
  }
  if (op->inputs.empty()) {
    ops.insert(op);
    return;
  }
  auto flags = candidate.flags(op);
  if (!flags.definedIn.empty()) {
    // If a subexpr is already placed, use the nullness of that instead of the
    // nullness of its leaves.
    ops.insert(op);
    return;
  }
  for (auto& input : op->inputs) {
    distinctLeavesInner(candidate, input, ops);
  }
}

std::vector<AbstractOperand*> distinctLeaves(
    PipelineCandidate& candidate,
    AbstractOperand* op) {
  std::vector<AbstractOperand*> result;
  folly::F14FastSet<AbstractOperand*> ops;
  distinctLeavesInner(candidate, op, ops);
  for (auto& op : ops) {
    result.push_back(op);
  }
  return result;
}

NullCheck* CompileState::addNullCheck(
    PipelineCandidate& candidate,
    AbstractOperand* op) {
  auto* check = makeStep<NullCheck>();
  check->operands = distinctLeaves(candidate, op);
  check->label = ++labelCounter_;
  check->result = op;
  return check;
}
bool shouldDelay(const AbstractOperand* op, const OperandFlags& flags) {
  auto* expr = op->expr;
  if (!expr) {
    return false;
  }
  if (functionRetriable(*expr)) {
    return false;
  }
  auto& fields = expr->distinctFields();
  int32_t expensive = flags.inInlineGroupBy ? 5 : 20;
  if (op->costWithChildren >= expensive) {
    return false;
  }
  if (op->numUses > 1 && fields.size() > 1) {
    return false;
  }
  return true;
}

namespace {
bool isExpressionStep(const KernelStep* step) {
  auto kind = step->kind();
  return kind == StepKind::kOperand || kind == StepKind::kNullCheck ||
      kind == StepKind::kEndNullCheck || kind == StepKind::kTryBegin ||
      kind == StepKind::kSwitch;
}

bool boxIsPure(const KernelBox& box) {
  for (auto* step : box.steps) {
    if (!isExpressionStep(step)) {
      return false;
    }
  }
  return true;
}

bool boxHasRetriable(const KernelBox& box) {
  for (auto* step : box.steps) {
    if (step->kind() == StepKind::kOperand &&
        step->as<Compute>().operand->retriable) {
      return true;
    }
  }
  return false;
}

// True if 'op' or an unplaced operand under it is a retriable call.
bool containsRetriable(PipelineCandidate& candidate, AbstractOperand* op) {
  if (op->constant || !candidate.flags(op).definedIn.empty()) {
    return false;
  }
  if (op->retriable) {
    return true;
  }
  for (auto* input : op->inputs) {
    if (containsRetriable(candidate, input)) {
      return true;
    }
  }
  return false;
}
} // namespace

void CompileState::endRetriableBox(PipelineCandidate& candidate) {
  if (boxHasRetriable(*candidate.currentBox)) {
    newKernel(candidate);
  }
}

void CompileState::placeRetriable(
    PipelineCandidate& candidate,
    const std::vector<AbstractOperand*>& ops) {
  for (auto* op : ops) {
    if (containsRetriable(candidate, op)) {
      placeExpr(candidate, op, false);
    }
  }
}

void CompileState::placeExpr(
    PipelineCandidate& candidate,
    AbstractOperand* op,
    bool mayDelay) {
  if (op->constant) {
    return;
  }
  auto& flags = candidate.flags(op);
  if (!flags.definedIn.empty()) {
    recordReference(candidate, op);
  } else {
    if (mayDelay && shouldDelay(op, flags)) {
      return;
    }
    // A kernel with a retriable call is relaunched for the retried rows. Only
    // expressions may be in the box so that running it again is idempotent.
    if (placeDepth_ == 0 && containsRetriable(candidate, op) &&
        !boxIsPure(*candidate.currentBox)) {
      newKernel(candidate);
    }
    ScopedVarSetter depth(&placeDepth_, placeDepth_ + 1);
    if (op->isTry || op->isDeferError) {
      placeTry(candidate, op);
      return;
    }
    if (op->conditional != ConditionalKind::kNone) {
      placeConditional(candidate, op);
      return;
    }
    bool checkNulls = !insideNullPropagating_ && op->expr->propagatesNulls();
    if (!insideNullPropagating_ && !checkNulls) {
      placeCheckingArguments(candidate, op);
      return;
    }
    if (checkNulls) {
      placeTriesUnder(candidate, op);
    }
    ScopedVarSetter s(&insideNullPropagating_, true, checkNulls);
    NullCheck* check;
    if (checkNulls) {
      check = addNullCheck(candidate, op);
      candidate.currentBox->steps.push_back(check);
    }
    for (auto* in : op->inputs) {
      placeExpr(candidate, in, false);
    }
    flags.definedIn = CodePosition(
        candidate.steps.size() - 1,
        candidate.boxIdx,
        candidate.currentBox->steps.size());
    auto inst = makeStep<Compute>();
    inst->operand = op;
    candidate.currentBox->steps.push_back(inst);
    if (op->retriable) {
      // Rows done before a retry load the result. A parallel kernel for rows
      // given up on reads the inputs from memory.
      flags.needStore = true;
      if (op->varlenMayGiveUp) {
        for (auto* input : op->inputs) {
          if (!input->constant) {
            candidate.flags(input).needStore = true;
          }
        }
      }
    }
    if (checkNulls) {
      auto end = makeStep<EndNullCheck>();
      check->endIdx = static_cast<int32_t>(candidate.currentBox->steps.size());
      end->result = op;
      end->label = check->label;
      candidate.currentBox->steps.push_back(end);
    }
  }
}

void CompileState::placeCheckingArguments(
    PipelineCandidate& candidate,
    AbstractOperand* op) {
  for (auto* input : op->inputs) {
    placeExpr(candidate, input, false);
  }
  // The function is null for a null argument. Captures of lambdas are not
  // arguments: the lambda sees their nulls.
  const auto numArgs = op->lambdas.empty()
      ? op->inputs.size()
      : static_cast<size_t>(op->lambdas[0].firstCapture);
  auto* metadata = exprMetadata(*op->expr);
  // The check also makes the call read its arguments from registers.
  auto* check = makeStep<NullCheck>();
  check->label = ++labelCounter_;
  check->result = op;
  const bool keepErrors =
      !op->expr->vectorFunctionMetadata().defaultNullBehavior;
  candidate.currentBox->steps.push_back(check);
  for (auto i = 0; i < numArgs; ++i) {
    auto* input = op->inputs[i];
    if (keepErrors && !input->constant) {
      check->keptErrors.push_back(input);
    }
    if (input->constant || input->notNull ||
        (metadata && isNullableArgument(*metadata, op->lambdas, i))) {
      continue;
    }
    check->operands.push_back(input);
  }
  auto& flags = candidate.flags(op);
  flags.definedIn = CodePosition(
      candidate.steps.size() - 1,
      candidate.boxIdx,
      candidate.currentBox->steps.size());
  auto inst = makeStep<Compute>();
  inst->operand = op;
  candidate.currentBox->steps.push_back(inst);
  if (op->retriable) {
    flags.needStore = true;
    if (op->varlenMayGiveUp) {
      for (auto* input : op->inputs) {
        if (!input->constant) {
          candidate.flags(input).needStore = true;
        }
      }
    }
  }
  auto end = makeStep<EndNullCheck>();
  check->endIdx = static_cast<int32_t>(candidate.currentBox->steps.size());
  end->result = op;
  end->label = check->label;
  end->keepArgumentErrors = !check->keptErrors.empty();
  candidate.currentBox->steps.push_back(end);
}

void CompileState::placeTry(PipelineCandidate& candidate, AbstractOperand* op) {
  ScopedVarSetter nulls(&insideNullPropagating_, false);
  auto* begin = makeStep<TryBegin>();
  begin->label = ++labelCounter_;
  begin->deferError = op->isDeferError;
  begin->result = op;
  candidate.currentBox->steps.push_back(begin);
  VELOX_CHECK(!op->inputs.empty());
  placeExpr(candidate, op->inputs[0], false);
  candidate.flags(op).definedIn = CodePosition(
      candidate.steps.size() - 1,
      candidate.boxIdx,
      candidate.currentBox->steps.size());
  auto* compute = makeStep<Compute>();
  compute->operand = op;
  candidate.currentBox->steps.push_back(compute);
}

void CompileState::placeConditional(
    PipelineCandidate& candidate,
    AbstractOperand* op) {
  ScopedVarSetter nulls(&insideNullPropagating_, false);
  // An operand shared with other expressions is computed for all rows, before
  // the branches.
  for (auto* shared : op->conditionalShared) {
    placeExpr(candidate, shared, false);
  }
  const auto label = ++labelCounter_;
  auto addStep = [&](SwitchStep::Part part,
                     int32_t clause,
                     AbstractOperand* operand,
                     bool isElse) {
    auto* step = makeStep<SwitchStep>();
    step->part = part;
    step->label = label;
    step->clause = clause;
    step->operand = operand;
    step->isElse = isElse;
    step->result = op;
    candidate.currentBox->steps.push_back(step);
  };
  addStep(SwitchStep::Part::kBegin, 0, nullptr, false);
  const auto numInputs = static_cast<int32_t>(op->inputs.size());
  if (op->conditional != ConditionalKind::kSwitch) {
    for (auto i = 0; i < numInputs; ++i) {
      placeExpr(candidate, op->inputs[i], false);
      addStep(SwitchStep::Part::kInput, i, op->inputs[i], i == numInputs - 1);
    }
  }
  for (auto i = 0;
       op->conditional == ConditionalKind::kSwitch && i + 1 < numInputs;
       i += 2) {
    placeExpr(candidate, op->inputs[i], false);
    addStep(SwitchStep::Part::kCondition, i / 2, op->inputs[i], false);
    placeExpr(candidate, op->inputs[i + 1], false);
    addStep(SwitchStep::Part::kValue, i / 2, op->inputs[i + 1], false);
  }
  if (op->conditional == ConditionalKind::kSwitch) {
    AbstractOperand* elseValue = nullptr;
    if (numInputs % 2 == 1) {
      elseValue = op->inputs.back();
      placeExpr(candidate, elseValue, false);
    }
    addStep(SwitchStep::Part::kValue, numInputs / 2, elseValue, true);
  }
  candidate.flags(op).definedIn = CodePosition(
      candidate.steps.size() - 1,
      candidate.boxIdx,
      candidate.currentBox->steps.size());
  auto* compute = makeStep<Compute>();
  compute->operand = op;
  candidate.currentBox->steps.push_back(compute);
}

void CompileState::placeTriesUnder(
    PipelineCandidate& candidate,
    AbstractOperand* op) {
  for (auto* input : op->inputs) {
    if (input->constant || !candidate.flags(input).definedIn.empty()) {
      continue;
    }
    if (input->isTry || input->isDeferError ||
        input->conditional != ConditionalKind::kNone) {
      placeExpr(candidate, input, false);
    } else {
      placeTriesUnder(candidate, input);
    }
  }
}

namespace {
// Adds 1 to 'numUsers' for each computed, unplaced operand in the tree of
// 'op', counting each operand once per tree.
void countUsers(
    PipelineCandidate& candidate,
    AbstractOperand* op,
    folly::F14FastSet<AbstractOperand*>& visited,
    folly::F14FastMap<AbstractOperand*, int32_t>& numUsers) {
  if (op->constant || op->inputs.empty() ||
      !candidate.flags(op).definedIn.empty() || !visited.insert(op).second) {
    return;
  }
  ++numUsers[op];
  for (auto* input : op->inputs) {
    countUsers(candidate, input, visited, numUsers);
  }
}

// Returns the cost of the computed, unplaced operands in the tree of 'op' that
// are not shared with other trees.
int64_t unsharedCost(
    PipelineCandidate& candidate,
    AbstractOperand* op,
    const folly::F14FastMap<AbstractOperand*, int32_t>& numUsers) {
  if (op->constant || op->inputs.empty() ||
      !candidate.flags(op).definedIn.empty()) {
    return 0;
  }
  auto it = numUsers.find(op);
  if (it != numUsers.end() && it->second > 1) {
    return 0;
  }
  int64_t cost = op->cost;
  for (auto* input : op->inputs) {
    cost += unsharedCost(candidate, input, numUsers);
  }
  return cost;
}

// Splits 'costs' into at most 'n' runs of consecutive items with about equal
// total cost. Returns the index of the first item of each run.
std::vector<int32_t> partitionByCost(
    const std::vector<int64_t>& costs,
    int32_t n) {
  int64_t total = 0;
  for (auto cost : costs) {
    total += cost;
  }
  std::vector<int32_t> starts = {0};
  int64_t sum = 0;
  for (auto i = 0; i < costs.size(); ++i) {
    if (starts.size() < n && i > starts.back() &&
        sum >= total * static_cast<int64_t>(starts.size()) / n) {
      starts.push_back(i);
    }
    sum += costs[i];
  }
  return starts;
}
} // namespace

std::vector<AbstractOperand*> CompileState::placeParallel(
    PipelineCandidate& candidate,
    const std::vector<AbstractOperand*>& ops,
    bool mayDelay) {
  std::vector<AbstractOperand*> exprs;
  for (auto* op : ops) {
    if (op->constant || op->inputs.empty() ||
        !candidate.flags(op).definedIn.empty() ||
        (mayDelay && shouldDelay(op, candidate.flags(op))) ||
        std::find(exprs.begin(), exprs.end(), op) != exprs.end()) {
      continue;
    }
    exprs.push_back(op);
  }
  if (exprs.size() < 2) {
    return {};
  }
  folly::F14FastMap<AbstractOperand*, int32_t> numUsers;
  for (auto* op : exprs) {
    folly::F14FastSet<AbstractOperand*> visited;
    countUsers(candidate, op, visited, numUsers);
  }
  // Operands in more than one tree are computed before the parallel boxes.
  // This includes an expression that is an input of another.
  std::vector<AbstractOperand*> shared;
  for (auto& [op, count] : numUsers) {
    if (count > 1) {
      shared.push_back(op);
    }
  }
  std::vector<AbstractOperand*> independent;
  std::vector<int64_t> costs;
  int64_t total = 0;
  for (auto* op : exprs) {
    if (numUsers[op] > 1) {
      continue;
    }
    independent.push_back(op);
    costs.push_back(unsharedCost(candidate, op, numUsers));
    total += costs.back();
  }
  if (independent.size() < 2 || total < FLAGS_wave_parallel_min_cost) {
    return {};
  }
  // Splitting in n boxes saves (n - 1) / n of the cost and costs a kernel
  // break, storing results that would otherwise stay in registers and
  // reloading the inputs in each box.
  int32_t bestN = 1;
  int64_t bestGain = 0;
  const int32_t maxN = std::min(
      static_cast<int32_t>(independent.size()), FLAGS_wave_max_parallel_boxes);
  for (auto n = 2; n <= maxN; ++n) {
    int64_t extra = FLAGS_wave_kernel_break_cost +
        (mayDelay ? FLAGS_st_cost * static_cast<int64_t>(independent.size())
                  : 0) +
        FLAGS_ld_cost * (n - 1);
    int64_t gain = total - total / n - extra;
    if (gain > bestGain) {
      bestGain = gain;
      bestN = n;
    }
  }
  if (bestN < 2) {
    return {};
  }
  // Deterministic order for the shared operands.
  std::sort(shared.begin(), shared.end(), [](auto* left, auto* right) {
    return left->id < right->id;
  });
  for (auto* op : shared) {
    placeExpr(candidate, op, false);
  }
  if (!candidate.currentBox->steps.empty()) {
    newKernel(candidate);
  }
  auto starts = partitionByCost(costs, bestN);
  VELOX_CHECK(!candidate.steps.empty());
  auto& level = candidate.steps.back();
  level.resize(starts.size());
  for (auto box = 0; box < starts.size(); ++box) {
    candidate.boxIdx = box;
    candidate.currentBox = &level[box];
    auto end = box + 1 < starts.size() ? starts[box + 1] : independent.size();
    for (auto i = starts[box]; i < end; ++i) {
      placeExpr(candidate, independent[i], false);
    }
  }
  ++parallelLevelCounter;
  newKernel(candidate);
  return independent;
}

void CompileState::placeExprs(
    PipelineCandidate& candidate,
    const std::vector<AbstractOperand*>& ops,
    bool mayDelay) {
  auto placed = placeParallel(candidate, ops, mayDelay);
  for (auto* op : ops) {
    if (std::find(placed.begin(), placed.end(), op) == placed.end()) {
      placeExpr(candidate, op, mayDelay);
    }
  }
}

void CompileState::markOutputStored(
    PipelineCandidate& candidate,
    Segment& segment) {
  auto& defined = segment.topLevelDefined;
  for (auto i = 0; i < defined.size(); ++i) {
    auto* op = defined[i];
    candidate.flags(op).needStore = true;
  }
}

void newKernel(PipelineCandidate& candidate) {
  candidate.steps.emplace_back();
  candidate.steps.back().emplace_back();
  candidate.currentBox = &candidate.steps.back()[0];
  candidate.boxIdx = 0;
}

bool isSink(const PipelineCandidate& candidate) {
  auto& level = candidate.steps.back();
  bool result;
  for (auto i = 0; i < level.size(); ++i) {
    auto& box = level[i];
    bool sink = !box.steps.empty() && box.steps.back()->isSink();
    if (i == 0) {
      result = sink;
    } else {
      VELOX_CHECK_EQ(
          result, sink, "All levels must be either sink or not sink");
    }
  }
  return result;
}

void CompileState::recordCandidate(
    PipelineCandidate& candidate,
    int32_t lastSegmentIdx) {
  auto& segment = segments_[lastSegmentIdx];
  candidate.outputType = segment.outputType;
  // Mark store needed for output operands if the segment does not end with a
  // sink.
  if (!isSink(candidate)) {
    for (auto i = 0; i < segment.topLevelDefined.size(); ++i) {
      auto* op = segment.topLevelDefined[i];
      auto& flags = candidate.flags(op);
      flags.needStore = true;
    }
  }
  candidates_.push_back(std::move(candidate));
}

void CompileState::placeAggregation(
    PipelineCandidate& candidate,
    Segment& segment) {
  // Sets the inlined updates to be all updates. An alternative is to spread the
  // updates into the next kernel with different accumulators done on different
  // TBs.
  for (auto& step : segment.steps) {
    if (step->kind() == StepKind::kAggregateProbe) {
      auto& probe = step->as<AggregateProbe>();
      probe.allUpdatesInlined = true;
      for (auto& key : probe.keys) {
        placeExpr(candidate, key, false);
      }
      candidate.currentBox->steps.push_back(&probe);
      auto firstUpdateIdx = candidate.currentBox->steps.size();
      for (auto& update : probe.updates) {
        if (update->condition) {
          placeExpr(candidate, update->condition, false);
        }
        for (auto& arg : update->args) {
          placeExpr(candidate, arg, false);
        }
        candidate.currentBox->steps.push_back(
            const_cast<AggregateUpdate*>(update));
      }
      // Move the kernel steps for updates into 'inlinedUpdates' of the probe.
      probe.inlinedUpdates.insert(
          probe.inlinedUpdates.end(),
          candidate.currentBox->steps.begin() + firstUpdateIdx,
          candidate.currentBox->steps.end());
      candidate.currentBox->steps.resize(firstUpdateIdx);
      break;
    }
  }
}
bool CompileState::hasSink(int32_t idx) {
  for (auto i = idx; i < segments_.size(); ++i) {
    auto bound = segments_[i].boundary;
    if (bound == BoundaryType::kAggregation) {
      return true;
    }
  }
  return false;
}

void CompileState::planSegment(
    PipelineCandidate& candidate,
    float inputBatch,
    int32_t segmentIdx) {
  auto& segment = segments_[segmentIdx];
  switch (segment.boundary) {
    case BoundaryType::kSource: {
      if (candidate.steps.size() > 1 || !candidate.currentBox->steps.empty()) {
        // A pipeline barrier.
        recordCandidate(candidate, segmentIdx - 1);
        return;
      }
      bool needNewKernel = false;
      auto* node = segment.planNode;
      if (dynamic_cast<const core::TableScanNode*>(node)) {
        candidate.currentBox->steps.push_back(segment.steps[0]);
        needNewKernel = true;
      } else if (dynamic_cast<const core::ValuesNode*>(node)) {
        candidate.currentBox->steps.push_back(segment.steps[0]);
        needNewKernel = true;
      } else if (dynamic_cast<const core::AggregationNode*>(node)) {
        auto* step = segment.steps[0];
        candidate.currentBox->steps.push_back(step);
      }
      VELOX_CHECK_LE(1, candidate.currentBox->steps.size());
      auto pos = CodePosition(0, 0, candidate.currentBox->steps.size() - 1);
      for (auto* op : segment.topLevelDefined) {
        auto& flags = candidate.flags(op);
        flags.definedIn = pos;
      }

      markOutputStored(candidate, segment);
      // If the source should be a standalone kernel, like Values or
      // TableScan and there is more to plan, add a kernel boundary.
      if (needNewKernel && segmentIdx < segments_.size() - 1) {
        newKernel(candidate);
      }
      break;
    }
    case BoundaryType::kExpr: {
      for (auto* op : segment.shared) {
        placeExpr(candidate, op, false);
      }
      placeExprs(candidate, segment.topLevelDefined, hasSink(segmentIdx));
      break;
    }
    case BoundaryType::kFilter: {
      auto& filter = segment.steps[0]->as<Filter>();
      placeRetriable(candidate, {filter.flag});
      endRetriableBox(candidate);
      placeExpr(candidate, filter.flag, false);
      candidate.currentBox->steps.push_back(&filter);
      placeExprs(candidate, segment.topLevelDefined, hasSink(segmentIdx));
      break;
    }
    case BoundaryType::kHashBuild: {
      auto& build = segment.steps[0]->as<JoinBuild>();
      placeRetriable(candidate, build.keys);
      placeRetriable(candidate, build.dependent);
      endRetriableBox(candidate);
      for (auto* op : build.keys) {
        placeExpr(candidate, op, true);
      }
      for (auto* op : build.dependent) {
        placeExpr(candidate, op, true);
      }
      candidate.currentBox->steps.push_back(&build);
      break;
    }
    case BoundaryType::kJoin: {
      auto& probe = segment.steps[0]->as<JoinProbe>();
      placeRetriable(candidate, probe.keys);
      endRetriableBox(candidate);
      for (auto& key : probe.keys) {
        placeExpr(candidate, key, true);
      }
      candidate.currentBox->steps.push_back(&probe);
      auto& expand = *probe.expand;
      if (expand.filter) {
        placeExpr(candidate, expand.filter, false);
      }
      candidate.currentBox->steps.push_back(&expand);

      break;
    }
    case BoundaryType::kAggregation: {
      // If there are many parallel column groups, bring them to one.
      if (candidate.steps.back().size() > 1) {
        newKernel(candidate);
      }
      // Retriable calls in keys and arguments go in a kernel before the
      // probe.
      for (auto* step : segment.steps) {
        if (step->kind() == StepKind::kAggregateProbe) {
          auto& probe = step->as<AggregateProbe>();
          placeRetriable(candidate, probe.keys);
          for (auto* update : probe.updates) {
            placeRetriable(candidate, update->args);
          }
        }
      }
      endRetriableBox(candidate);
      // Append the aggregate probe and updates. May inline all or have a
      // wider kernel for updates if many updates and few top level rows.
      placeAggregation(candidate, segment);
      break;
    }
    default:
      VELOX_NYI();
  }
  if (segmentIdx == segments_.size() - 1) {
    recordCandidate(candidate, segmentIdx);
    return;
  }

  planSegment(candidate, inputBatch, segmentIdx + 1);
}

void CompileState::pickBest() {
  // There is only one candidate. Pick that.
  int32_t selectedIdx = 0;
  selectedPipelines_.push_back(std::move(candidates_[selectedIdx]));
  candidates_.clear();
}

void PipelineCandidate::markParams(
    KernelBox& box,
    int32_t kernelSeq,
    int32_t branchIdx,
    std::vector<LevelParams>& params) {
  for (auto stepIdx = 0; stepIdx < box.steps.size(); ++stepIdx) {
    auto referenceVisitor = [&](AbstractOperand* op) {
      if (op->constant) {
        return;
      }
      auto& flags = this->flags(op);
      if (flags.definedIn.kernelSeq < kernelSeq) {
        levelParams[kernelSeq].input.add(op->id);
      }
    };
    auto resultVisitor = [&](AbstractOperand* op) {
      auto& flags = this->flags(op);
      if (flags.definedIn.empty()) {
        flags.definedIn = CodePosition(kernelSeq, branchIdx, stepIdx);
      }
      // If used later or used in wrap (filter indices) the op goes to output.
      if (flags.lastUse.kernelSeq > kernelSeq ||
          box.steps[stepIdx]->kind() == StepKind::kFilter) {
        levelParams[kernelSeq].output.add(op->id);
      } else {
        levelParams[kernelSeq].local.add(op->id);
      }
    };
    auto step = box.steps[stepIdx];
    step->visitReferences(referenceVisitor);
    step->visitResults(resultVisitor);
    if (auto* info = step->wrapInfo()) {
      // There can be an operand that is wrapped here butr not otherwise refd in
      // this kernel box.
      auto handleWrapOnly = [&](AbstractOperand* op) {
        auto flags = this->flags(op);
        if (flags.definedIn.kernelSeq < kernelSeq) {
          levelParams[kernelSeq].input.add(op->id);
        }
      };

      if (info->wrappedHere) {
        handleWrapOnly(info->wrappedHere);
      }
      for (auto& rewrap : info->rewrapped) {
        handleWrapOnly(rewrap);
      }
      // Mark the extra storage for wrap rewind state as output params.
      for (auto i = 0; i < info->wrapIndices.size(); ++i) {
        levelParams[kernelSeq].output.add(info->wrapIndices[i]->id);
        levelParams[kernelSeq].output.add(info->wrapBackup[i]->id);
      }
    }
    if (step->kind() == StepKind::kAggregateProbe) {
      auto probe = step->as<AggregateProbe>();
      for (auto j = 0; j < probe.inlinedUpdates.size(); ++j) {
        probe.inlinedUpdates[j]->visitReferences(referenceVisitor);
        probe.inlinedUpdates[j]->visitResults(resultVisitor);
      }
    }
    box.steps[stepIdx]->visitStates([&](AbstractState* state) {
      levelParams[kernelSeq].states.add(state->id);
    });
  }
}

void PipelineCandidate::makeOperandSets(int32_t pipelineSeq) {
  levelParams.resize(steps.size());
  for (auto kernelSeq = 0; kernelSeq < steps.size(); ++kernelSeq) {
    for (auto i = 0; i < steps[kernelSeq].size(); ++i) {
      markParams(steps[kernelSeq][i], kernelSeq, i, levelParams);
    }
  }
}

void CompileState::markHostOutput() {
  VELOX_CHECK_NOT_NULL(resultOrder_);
  auto& candidate = selectedPipelines_.back();
  CodePosition afterEnd(candidate.steps.size());
  for (auto i = 0; i < resultOrder_->size(); ++i) {
    auto* op = operandById((*resultOrder_)[i]);
    recordReference(candidate, op);
    auto& flags = candidate.flags(op);
    flags.lastUse = afterEnd;
    flags.needStore = true;
  }
}

void CompileState::planPipelines() {
  int32_t startIdx = 0;
  for (;;) {
    PipelineCandidate candidate;
    newKernel(candidate);
    planSegment(candidate, 100000, startIdx);
    pickBest();
    bool found = false;
    for (auto i = startIdx + 1; i < segments_.size(); ++i) {
      if (segments_[i].boundary == BoundaryType::kSource) {
        startIdx = i;
        found = true;
        break;
      }
    }
    if (!found) {
      break;
    }
  }
  for (pipelineIdx_ = 0; pipelineIdx_ < selectedPipelines_.size();
       ++pipelineIdx_) {
    // Mark the operands to return to host as referenced in a fictitious step
    // after the last. This makes them outputs of the producing level/operator.
    if (pipelineIdx_ == selectedPipelines_.size() - 1) {
      markHostOutput();
    }
    markWraps(pipelineIdx_);
    selectedPipelines_[pipelineIdx_].makeOperandSets(pipelineIdx_);
  }
}

// True if 'wrapped' has an element that is wrapped at 'wrappedAt'.
bool containsWrappedAt(
    PipelineCandidate& pipeline,
    const std::vector<AbstractOperand*>& wrapped,
    int32_t wrappedAt) {
  for (auto& op : wrapped) {
    if (pipeline.flags(op).wrappedAt == wrappedAt) {
      return true;
    }
  }
  return false;
}

void CompileState::markWraps(int32_t pipelineIdx) {
  auto& pipeline = selectedPipelines_[pipelineIdx];
  // Mark wraps that need to be rewindable. A continuable wrap or a wrap with a
  // continuable instruction in front needs to be rewindable.
  for (int32_t kernelSeq = pipeline.steps.size() - 1; kernelSeq >= 0;
       --kernelSeq) {
    auto& boxes = pipeline.steps[kernelSeq];
    if (boxes.size() > 1) {
      // If many parallel sequences: Will introduce no wraps but may
      // have continues. See if any is continuable.
      for (auto j = 0; j < boxes.size(); ++j) {
        for (auto& step : boxes[j].steps) {
          if (step->continueLabel().has_value()) {
            break;
          }
        }
      }
    } else {
      int32_t wrapStep = -1;
      bool hasWrap = false;
      auto& box = boxes[0];
      for (int32_t stepIdx = box.steps.size() - 1; stepIdx >= 0; --stepIdx) {
        auto* step = box.steps[stepIdx];
        if (step->isWrap() != AbstractOperand::kNoWrap) {
          hasWrap = true;
          wrapStep = stepIdx;
        }
        if (step->continueLabel().has_value()) {
          if (hasWrap) {
            pipeline.steps[kernelSeq][0]
                .steps[wrapStep]
                ->wrapInfo()
                ->needRewind = true;
            hasWrap = false;
          }
        }
      }
    }
  }

  // Fill in WrapInfos.
  for (int32_t kernelSeq = 0; kernelSeq < pipeline.steps.size(); ++kernelSeq) {
    auto& boxes = pipeline.steps[kernelSeq];
    if (boxes.size() > 1) {
      // No wraps in a multibox piece.
      continue;
    }
    auto& box = boxes[0];
    for (auto stepIdx = 0; stepIdx < box.steps.size(); ++stepIdx) {
      auto* step = box.steps[stepIdx];
      if (auto* wrap = step->wrapInfo()) {
        for (auto id = 0; id < pipeline.operandFlags.size(); ++id) {
          auto& flags = pipeline.operandFlags[id];
          if (flags.definedIn.empty()) {
            continue;
          }
          if (flags.wrappedAt == step->isWrap()) {
            if (wrap->wrappedHere == nullptr) {
              wrap->wrappedHere = operands_[id].get();
            }
            continue;
          }
          CodePosition wrapPosition(kernelSeq, 0, stepIdx);
          if (!flags.lastUse.empty() && !flags.definedIn.empty() &&
              wrapPosition.isBefore(flags.lastUse) &&
              flags.definedIn.isBefore(wrapPosition)) {
            auto wrappedAt = flags.wrappedAt;
            if (!containsWrappedAt(pipeline, wrap->rewrapped, wrappedAt)) {
              wrap->rewrapped.push_back(operands_[id].get());
              if (wrap->needRewind) {
                wrap->wrapBackup.push_back(newOperand(
                    BIGINT(), fmt::format("wback_{}_{}", wrappedAt, id)));
                wrap->wrapBackup.back()->elementPerTB = true;
                wrap->wrapIndices.push_back(newOperand(
                    INTEGER(), fmt::format("wback_{}_{}", wrappedAt, id)));
              }
            }
          }
        }
      }
    }
  }
}

RowTypePtr CompileState::makeOperators(
    int32_t& operatorIndex,
    std::vector<OperandId>& resultOrder) {
  makeSegments(operatorIndex);
  auto outputType = segments_.back().outputType;
  for (auto i = 0; i < outputType->size(); ++i) {
    auto op = fieldToOperand(*toSubfield(outputType->nameOf(i)), &topScope_);
    resultOrder.push_back(op->id);
  }
  resultOrder_ = &resultOrder;
  namesResolved_ = true;
  planPipelines();
  generatePrograms();
  resultOrder_ = nullptr;
  return outputType;
}

std::string CompileState::segmentString() const {
  std::stringstream out;
  for (auto i = 0; i < segments_.size(); ++i) {
    out << segments_[i].toString() << std::endl;
  }
  return out.str();
}

std::string Segment::toString() const {
  std::stringstream out;
  out << fmt::format("Segment {}: ", static_cast<int32_t>(boundary))
      << std::endl;
  for (auto i = 0; i < steps.size(); ++i) {
    out << i << ": " << steps[i]->toString() << std::endl;
  }
  out << std::endl << "Results:" << std::endl;
  for (auto i = 0; i < topLevelDefined.size(); ++i) {
    out << fmt::format(
               "{}: {} as {}",
               i,
               topLevelDefined[i]->toString(),
               projectedName.size() > i ? projectedName[i]->toString() : "-")
        << std::endl;
  }
  return out.str();
}

std::string PipelineCandidate::toString() const {
  std::stringstream out;
  for (auto kernelSeq = 0; kernelSeq < steps.size(); ++kernelSeq) {
    out << fmt::format(
               "Kernel {} branches={}:", kernelSeq, steps[kernelSeq].size())
        << std::endl;
    out << "  Input=" << levelParams[kernelSeq].input.toString() << std::endl
        << "  Local=" << levelParams[kernelSeq].local.toString() << std::endl
        << "  Output=" << levelParams[kernelSeq].output.toString() << std::endl;
    for (auto branchIdx = 0; branchIdx < steps[kernelSeq].size(); ++branchIdx) {
      auto& box = steps[kernelSeq][branchIdx];
      for (auto stepIdx = 0; stepIdx < box.steps.size(); ++stepIdx) {
        out << fmt::format("  {}: {}", stepIdx, box.steps[stepIdx]->toString())
            << std::endl;
      }
    }
  }
  return out.str();
}

} // namespace facebook::velox::wave
