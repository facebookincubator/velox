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

#include "velox/exec/Operator.h"
#include "velox/experimental/wave/exec/WaveDriver.h"
#include "velox/experimental/wave/exec/WaveOperator.h"
#include "velox/experimental/wave/exec/WaveRegistry.h"
#include "velox/expression/Expr.h"
#include "velox/expression/SwitchExpr.h"

namespace facebook::velox::wave {

using SubfieldMap =
    folly::F14FastMap<std::string, std::unique_ptr<common::Subfield>>;

/// Branch targets when generating device code.
struct Branches {
  int32_t trueLabel;
  int32_t falseLabel;
  int32_t errorLabel;
  int32_t nullLabel;
  int32_t nextLabel;
};

struct Scope {
  Scope() = default;
  Scope(Scope* parent) : parent(parent) {}

  AbstractOperand* findValue(const Value& value);

  DefinesMap operandMap;
  Scope* parent{nullptr};

  std::string toString() const;
};

enum class StepKind : int8_t {
  kOperand,
  kNullCheck,
  kEndNullCheck,
  kTryBegin,
  kSwitch,
  kValues,
  kTableScan,
  kFilter,
  kAggregateProbe,
  kAggregateUpdate,
  kReadAggregation,
  kJoinBuild,
  kJoinProbe,
  kJoinExpand
};

class CompileState;

/// Describes the wrapped parameters in a filter, join or other wrap.
struct WrapInfo {
  /// true if a restart point followed by another wrap follows. If true, the
  /// wrap made here must be rewindable. The rewind sets 'firstWrapped' to have
  /// no wrap and 'rewrapped' to  backup.
  bool needRewind{false};

  // Representative of the operands that get their first wrap here.
  AbstractOperand* wrappedHere{nullptr};

  /// One Representatives of operands that are wrapped upstream and re-wrapped
  /// here.
  std::vector<AbstractOperand*> rewrapped;

  /// Vector with one pointer for each block to back up wraps before rewrap. 1:1
  /// to 'rewrapped'.
  std::vector<AbstractOperand*> wrapBackup;

  ///  Wrap indices to compose from existing wrap and wrap introduced here. 1:1
  ///  to 'rewrapped'.
  std::vector<AbstractOperand*> wrapIndices;
};

struct KernelStep {
  virtual ~KernelStep() = default;
  virtual StepKind kind() const = 0;

  virtual int32_t isWrap() const {
    return AbstractOperand::kNoWrap;
  }

  virtual WrapInfo* wrapInfo() {
    return nullptr;
  }

  virtual bool isSink() const {
    return false;
  }

  /// Returns the instruction index to use wen continuing from this. nullopt if
  /// 'this' is not a continuable point.
  virtual std::optional<int32_t> continueLabel() const {
    return std::nullopt;
  }

  virtual bool autoContinueLabel() const {
    return true;
  }

  /// Returns code to execute before jumping to continueLabel() when continuing
  /// from this step.
  virtual std::string preContinueCode(CompileState& state) {
    return "";
  }

  virtual bool preservesRegisters() const {
    return isWrap() == AbstractOperand::kNoWrap;
  }

  /// Returns true if contains a __syncthreads() so all lanes, including
  /// inactive must hit.
  virtual bool isBarrier() const {
    return false;
  }

  virtual std::string toString() const {
    return fmt::format("step {}\n", static_cast<int32_t>(kind()));
  }

  /// Returns the dynamic shared memory needed by 'this'.
  virtual int32_t sharedMemorySize() const {
    return sizeof(WaveShared);
  }

  ///  Generates the code. If 'this' is a barrier, places 'syncLabel' to the
  ///  right place for skipping this, e.g. before any __syncthreads() or
  ///  similar.
  virtual void generateMain(CompileState& state, int32_t syncLabel) {
    VELOX_NYI();
  }

  virtual void generateContinue(CompileState& state) {};

  virtual void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const {};

  virtual void visitResults(
      std::function<void(AbstractOperand*)> visitor) const {};

  virtual void visitStates(std::function<void(AbstractState*)> visitor) const {
  };

  bool references(AbstractOperand* op);

  /// Adds the AbstractInstruction to the current Program to interpret return
  /// state and hold OperatorStates. Only steps with retry or operator state add
  /// an instruction.
  virtual std::unique_ptr<AbstractInstruction> addInstruction(
      CompileState& state) {
    return nullptr;
  }

  template <typename T>
  T& as() {
    return *reinterpret_cast<T*>(this);
  }

  template <typename T>
  const T& as() const {
    return *reinterpret_cast<const T*>(this);
  }
};

struct ValuesStep : public KernelStep {
  StepKind kind() const override {
    return StepKind::kValues;
  }

  void visitResults(
      std::function<void(AbstractOperand*)> visitor) const override;

  const core::ValuesNode* node;
  std::vector<AbstractOperand*> results;
};

struct TableScanStep : public KernelStep {
  StepKind kind() const override {
    return StepKind::kTableScan;
  }

  void visitResults(
      std::function<void(AbstractOperand*)> visitor) const override;

  const core::TableScanNode* node;
  std::vector<AbstractOperand*> results;
  DefinesMap defines;
};

struct NullCheck : public KernelStep {
  StepKind kind() const override {
    return StepKind::kNullCheck;
  }

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override;

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::string toString() const override;

  std::vector<AbstractOperand*> operands;
  AbstractOperand* result;
  int32_t label;
  int32_t endIdx{-1};

  // Arguments whose kept errors stand even if another argument is null, as
  // for a function that Velox does not mark default null, e.g. reduce().
  std::vector<AbstractOperand*> keptErrors;
};

struct EndNullCheck : public KernelStep {
  StepKind kind() const override {
    return StepKind::kEndNullCheck;
  }

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::string toString() const override {
    return "end null check";
  }

  AbstractOperand* result;
  int32_t label;

  // True if the NullCheck has 'keptErrors'.
  bool keepArgumentErrors{false};
};

/// Starts the code of the expression under a TRY. The Compute of the TRY
/// result ends it: an error in between jumps to the end and makes the result
/// null.
struct TryBegin : public KernelStep {
  StepKind kind() const override {
    return StepKind::kTryBegin;
  }

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::string toString() const override {
    return deferError ? "deferError" : "try";
  }

  int32_t label{0};

  // True if this begins a shared subexpression whose errors are kept in
  // 'result', see AbstractOperand::isDeferError.
  bool deferError{false};
  AbstractOperand* result{nullptr};
};

/// A part of the code of a conditional, see AbstractOperand::conditional. The
/// Compute of the result ends the conditional.
struct SwitchStep : public KernelStep {
  enum class Part {
    // Starts the conditional.
    kBegin,
    // Skips to the next clause if 'operand', the condition of clause
    // 'clause', is null or false.
    kCondition,
    // Sets the result to 'operand', or to null if 'operand' is nullptr, and
    // skips to the end. Then starts the next clause unless 'isElse'.
    kValue,
    // Decides the result of and, or or coalesce from 'operand', the input
    // 'clause', and skips to the end if decided. 'isElse' is set for the
    // last input.
    kInput,
  };

  StepKind kind() const override {
    return StepKind::kSwitch;
  }

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override {
    if (operand) {
      visitor(operand);
    }
  }

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::string toString() const override {
    return "switch";
  }

  // Generates a kInput step.
  void generateInput(CompileState& state);

  Part part{Part::kBegin};
  int32_t label{0};
  int32_t clause{0};
  bool isElse{false};
  AbstractOperand* result{nullptr};
  AbstractOperand* operand{nullptr};
};

struct Compute : public KernelStep {
  StepKind kind() const override {
    return StepKind::kOperand;
  }

  std::optional<int32_t> continueLabel() const override {
    return operand->retriable && continueInstruction
        ? std::optional<int32_t>(continueInstruction->continueIdx())
        : std::nullopt;
  }

  std::string preContinueCode(CompileState& state) override;

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override;

  void visitResults(
      std::function<void(AbstractOperand*)> visitor) const override;

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::unique_ptr<AbstractInstruction> addInstruction(
      CompileState& state) override;

  std::string toString() const override;

  // Adds the parallel kernel for rows given up on to the module. If
  // 'deferErrors' is true, errors mark the row instead of failing the query.
  void generateParallel(
      CompileState& state,
      const FunctionMetadata& metadata,
      bool deferErrors);

  AbstractOperand* operand;
  AbstractInstruction* continueInstruction{nullptr};
};

struct Filter : public KernelStep {
  StepKind kind() const override {
    return StepKind::kFilter;
  }

  int32_t isWrap() const override {
    return nthWrap;
  }

  WrapInfo* wrapInfo() override {
    return &wrapInfo_;
  }

  bool isBarrier() const override {
    return true;
  }

  int32_t sharedMemorySize() const override {
    return sizeof(WaveShared) + (kBlockSize / 32) * sizeof(int32_t);
  }

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override {
    visitor(flag);
  }

  void visitResults(
      std::function<void(AbstractOperand*)> visitor) const override {
    visitor(indices);
  }

  void generateMain(CompileState& state, int32_t syncLabel) override;

  AbstractOperand* flag;
  AbstractOperand* indices;
  int32_t nthWrap{-1};

  WrapInfo wrapInfo_;
};

struct AggregateUpdate;
struct AggregateProbe;

/// Functions for generating different pieces of code for aggregates. Retrieved
/// from registry based on function name and signature. The functions receive
/// all details in 'update'.
class AggregateGenerator {
 public:
  AggregateGenerator(bool needSync) : updateNeedsSync_(needSync) {}

  virtual ~AggregateGenerator() = default;

  /// Adds includes that may be needed by 'probe' or 'update'. May be called
  /// several times and should add the uncludes only once.
  virtual void generateInclude(
      CompileState& state,
      const AggregateProbe& probe,
      const AggregateUpdate& update) const {}

  /// Adds inline definitions that may be needed by 'probe' or 'update'. May be
  /// called several times and should add the includes only once.
  virtual void generateInline(
      CompileState& state,
      const AggregateProbe& probe,
      const AggregateUpdate& update) const {}

  /// Generates a declaration for the accumulator as part of a row.
  virtual std::string generateAccumulator(
      CompileState& state,
      const AggregateProbe& probe,
      const AggregateUpdate& update) const = 0;

  virtual std::pair<int32_t, int32_t> accumulatorSizeAndAlign(
      const AggregateUpdate& update) const = 0;

  /// Generates an init of an accumulator.
  virtual std::string generateInit(
      CompileState& state,
      const AggregateUpdate& update) const = 0;

  /// True if there is an atomic operation for updating the accumulator, e.g.
  /// sum, min, max, count.
  virtual bool hasAtomic() const = 0;

  /// Emits code to load arguments of an aggregate into registers.
  virtual void loadArgs(
      CompileState& state,
      const AggregateProbe& probe,
      const AggregateUpdate& update) const;

  /// Emits the code to update the accumulator. 'peer' in the scope is the lane
  /// from which to load the operands with shfl_sync. 'row' is the row to
  /// update. loadArgs() must have been called to ensure the args are in
  /// registers.
  virtual void makeDeduppedUpdate(
      CompileState& state,
      const AggregateProbe& probe,
      const AggregateUpdate& update) const = 0;

  virtual void makeNonGroupedUpdate(
      CompileState& state,
      const AggregateProbe& probe,
      const AggregateUpdate& update) const = 0;

  /// Generates an update.
  virtual std::string generateUpdate(
      CompileState& state,
      const AggregateProbe& probe,
      const AggregateUpdate& update) const = 0;

  virtual std::string generateExtract(
      CompileState& state,
      const AggregateProbe& probe,
      const AggregateUpdate& update) const = 0;

  // True if  caller must ensure exclusive access to the row.
  bool updateNeedsSync() const {
    return updateNeedsSync_;
  }

 private:
  const bool updateNeedsSync_;
};

///
class AggregateRegistry {
 public:
  const AggregateGenerator* getGenerator(const AggregateUpdate& update);

  bool registerGenerator(
      std::string aggregateName,
      std::unique_ptr<AggregateGenerator> generator);

 private:
  std::unordered_map<std::string, std::unique_ptr<AggregateGenerator>>
      generators_;
};

struct AggregateUpdate : public KernelStep {
  StepKind kind() const override {
    return StepKind::kAggregateUpdate;
  }

  bool isSink() const override {
    return true;
  }

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override;

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::string toString() const override;

  std::string name;
  core::AggregationNode::Step step;
  /// The original argument types. Identifies the aggregate.
  std::vector<TypePtr> signature;

  // Class for generating code for the aggregate of 'name' and 'signature'.
  const AggregateGenerator* generator{nullptr};

  AbstractOperand* rows;
  int32_t accumulatorIdx;
  // The arguments of the function. Types may differ from 'signature' for steps
  // that take accumulators.
  std::vector<AbstractOperand*> args;
  AbstractOperand* condition{nullptr};
  bool distinct{false};
  std::vector<AbstractOperand*> sort;
  AbstractOperand* pushdownColumn;
  std::optional<int32_t> restartNumber;
  AbstractOperand* result;
};

struct AggregateProbe : public KernelStep {
  StepKind kind() const override {
    return StepKind::kAggregateProbe;
  }

  std::optional<int32_t> continueLabel() const override {
    return continueLabelN;
  }

  bool isBarrier() const override {
    return true;
  }

  bool isSink() const override {
    // If all accumulator updates are inline, this is a sink and produces no
    // output.
    return !updates.empty() && allUpdatesInlined;
  }

  int32_t sharedMemorySize() const override {
    // If no grouping, we have one word plus one byte of shared memory
    // per warp and a pad of 4 to align at 8. This is after the
    // regular WaveShared struct.
    // A sum of BIGINT that checks for overflow has two words per warp.
    int32_t reduceSpace =
        keys.empty() ? 4 + (kBlockSize / 32) * (1 + 2 * sizeof(int64_t)) : 0;
    return sizeof(WaveShared) + reduceSpace;
  }

  void generateMain(CompileState& state, int32_t syncLabel) override;

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override;

  std::string preContinueCode(CompileState& state) override;

  void visitResults(
      std::function<void(AbstractOperand*)> visitor) const override {
    // If not all updates are inlined, this produces 'rows' as an output for the
    // accumulator updates in the next kernel.
    if (!allUpdatesInlined) {
      visitor(rows);
    }
  }

  void visitStates(std::function<void(AbstractState*)> visitor) const override {
    visitor(state);
  }

  std::unique_ptr<AbstractInstruction> addInstruction(
      CompileState& state) override;

  std::string toString() const override;

  AbstractState* state;
  std::vector<AbstractOperand*> keys;

  /// Operand for accessing the row with accumulators in an update.
  AbstractOperand* rows;

  /// All accumulator updates. Needed to generate the definition for the group
  /// row.
  std::vector<const AggregateUpdate*> updates;

  /// Accumulator updates and related small expressions that are inlined inside
  /// the probe code. Updates can also be in a separate, wider kernel that runs
  /// different accumulators in a different TB.
  std::vector<const KernelStep*> inlinedUpdates;

  /// True  if all updates are inlined inside the probe code, so no other kernel
  /// touches the accumulators.
  bool allUpdatesInlined{false};

  // The instruction, used for generating the read of the aggregate state.
  AbstractAggregation* abstractAggregation{nullptr};

  /// Serial number. Differentiates between aggs in the same kernel, e.g. read
  /// one and update another.
  int32_t id{0};

  int32_t continueLabelN{-1};
};

struct ReadAggregation : public KernelStep {
  StepKind kind() const override {
    return StepKind::kReadAggregation;
  }

  std::optional<int32_t> continueLabel() const override {
    return continueLabelN;
  }

  std::string preContinueCode(CompileState& state) override;

  void visitResults(
      std::function<void(AbstractOperand*)> visitor) const override;

  void visitStates(std::function<void(AbstractState*)> visitor) const override {
    visitor(state);
  }

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::unique_ptr<AbstractInstruction> addInstruction(
      CompileState& state) override;

  core::AggregationNode::Step step;
  AbstractState* state;
  std::vector<AbstractOperand*> keys;
  std::vector<const AggregateUpdate*> funcs;

  // Reference to the aggregate info for generating the AbstractReadAggregation.
  const AggregateProbe* probe;
  int32_t continueLabelN;
};

struct JoinBuild : public KernelStep {
  StepKind kind() const override {
    return StepKind::kJoinBuild;
  }

  bool isBarrier() const override {
    return true;
  }

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override;

  void visitStates(std::function<void(AbstractState*)> visitor) const override {
    visitor(state);
  }

  std::unique_ptr<AbstractInstruction> addInstruction(
      CompileState& state) override;

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::string preContinueCode(CompileState& state) override;

  std::optional<int32_t> continueLabel() const override {
    return continueLabel_;
  }

  std::string toString() const override;

  AbstractState* state;
  std::vector<AbstractOperand*> keys;
  std::vector<AbstractOperand*> dependent;
  core::JoinType joinType;
  int32_t id{-1};
  int32_t continueLabel_;
  std::shared_ptr<exec::HashJoinBridge> joinBridge;
  AbstractHashBuild* abstractHashBuild{nullptr};
};

struct JoinExpand;

struct JoinProbe : public KernelStep {
  StepKind kind() const override {
    return StepKind::kJoinProbe;
  }

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override;

  void visitResults(
      std::function<void(AbstractOperand*)> visitor) const override;

  void visitStates(std::function<void(AbstractState*)> visitor) const override {
    visitor(state);
  }

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::string toString() const override;

  AbstractState* state;
  std::vector<AbstractOperand*> keys;
  std::vector<AbstractOperand*> filterDependent;
  AbstractOperand* hits;
  core::JoinType joinType;
  JoinExpand* expand;
  int32_t id{-1};
};

struct JoinExpand : public KernelStep {
  StepKind kind() const override {
    return StepKind::kJoinExpand;
  }

  int32_t isWrap() const override {
    return nthWrap;
  }

  WrapInfo* wrapInfo() override {
    return &wrapInfo_;
  }

  std::optional<int32_t> continueLabel() const override {
    return continueLabel_;
  }

  bool autoContinueLabel() const override {
    return false;
  }

  bool isBarrier() const override {
    return true;
  }

  int32_t sharedMemorySize() const override {
    return sizeof(WaveShared) + sizeof(JoinShared);
  }

  void visitReferences(
      std::function<void(AbstractOperand*)> visitor) const override;

  void visitResults(
      std::function<void(AbstractOperand*)> visitor) const override;

  std::unique_ptr<AbstractInstruction> addInstruction(
      CompileState& state) override;

  void generateMain(CompileState& state, int32_t syncLabel) override;

  std::string preContinueCode(CompileState& state) override;

  std::string toString() const override;

  AbstractState* state;
  AbstractOperand* hits;
  AbstractOperand* indices;
  std::vector<int32_t> tableChannels;
  std::vector<AbstractOperand*> dependent;
  int32_t numKeys;
  bool nullableKeys;
  AbstractOperand* filter{nullptr};
  int32_t nthWrap{-1};
  WrapInfo wrapInfo_;
  int32_t continueLabel_{-1};
  int32_t id{-1};
  std::string planNodeId;
  RowTypePtr tableType;
  std::shared_ptr<exec::HashJoinBridge> joinBridge;
};

struct KernelBox {
  std::string toString() const;

  std::vector<KernelStep*> steps;

  // Number of consecutive wraps (filter, join, unnest...).
  int32_t numWraps{0};

  std::vector<std::unique_ptr<AbstractInstruction>> instructions;

  // Only set for the first box in if the kernle has more boxes.
  std::unordered_map<int32_t, int32_t> kernelEntryPoints_;

  // Continue label shared by the retriable calls of the level. Only set for
  // the first box. -1 if none.
  int32_t varlenLabel{-1};
};

// Position of a definition or use of data in a pipeline grid.
struct CodePosition {
  static constexpr uint16_t kNone = ~0;

  CodePosition() = default;
  CodePosition(uint16_t s) : kernelSeq(s) {}
  CodePosition(uint16_t s, uint16_t step) : kernelSeq(s), step(step) {}
  CodePosition(uint16_t s, uint16_t branchIdx, uint16_t step)
      : kernelSeq(s), branchIdx(branchIdx), step(step) {}

  bool empty() const {
    return kernelSeq == kNone;
  }

  bool isBefore(const CodePosition& other) {
    if (kernelSeq == other.kernelSeq && branchIdx != other.branchIdx) {
      VELOX_FAIL(
          "Bad comparison of CodePosition in between parallel  kernel boxes");
    }
    return kernelSeq < other.kernelSeq ||
        (kernelSeq == other.kernelSeq && step < other.step);
  }

  bool operator==(const CodePosition& other) const {
    return kernelSeq == other.kernelSeq && branchIdx == other.branchIdx &&
        step == other.step;
  }

  std::string toString() const;

  // Index of kernelBox in PipelineCandidate.
  uint16_t kernelSeq{kNone};

  // If many kernelBoxes each with an independent program overlap, index of the
  // program.
  uint16_t branchIdx{kNone};

  // Position of program in KernelBox.
  uint16_t step{kNone};
};

struct OperandFlags {
  CodePosition definedIn;
  CodePosition firstUse;
  CodePosition lastUse;
  int32_t wrappedAt{AbstractOperand::kNoWrap};
  bool needStore{false};
  // True if operand is input to an aggregate function in a group
  // by. Should delay only if cost is trivial so no extra time holding
  // a lock on the group.
  bool inInlineGroupBy{false};

  std::string toString() const;
};

/// Contains input/local/output param sets for each level of a
/// PipelineCandidate.
struct LevelParams {
  OperandSet input;
  OperandSet local;
  OperandSet output;
  OperandSet states;
};

struct PipelineCandidate {
  OperandFlags& flags(const AbstractOperand* op) {
    if (op->id >= operandFlags.size()) {
      operandFlags.resize(op->id + 10);
    }
    return operandFlags[op->id];
  }

  void makeOperandSets(int32_t kernelSeq);

  void markParams(
      KernelBox& box,
      int32_t kernelSeq,
      int32_t branchIdx,
      std::vector<LevelParams>& params);

  /// marks 'op' as producing the output operands of steps from 'begin' to
  /// 'end'.
  void setOutputIds(
      CompileState* state,
      WaveOperator* op,
      int32_t begin,
      int32_t end);

  std::string toString() const;

  KernelBox* boxOf(CodePosition pos) {
    return &steps[pos.kernelSeq][pos.branchIdx];
  }

  std::vector<OperandFlags> operandFlags;
  std::vector<std::vector<KernelBox>> steps;

  /// Params for each vector of KernelBox.
  std::vector<LevelParams> levelParams;
  KernelBox* currentBox{nullptr};
  int32_t boxIdx{0};

  RowTypePtr outputType;
};

/// Describes the operation at the start of a segment.
enum class BoundaryType {
  // Table scan, values, exchange
  kSource,
  // Expressions. May or may not produce named projected columns. May be
  // generated at place of use or generated in place and written to memory.
  kExpr,
  // Filter in join or standalone
  kFilter,
  // hash join build
  kHashBuild,
  // n:Guaranteed 1 join, e.g, semi/antijoin.
  kReducingJoin,
  // Join that can produce multiple hits
  kJoin,

  kAggregation
};

/// Describes the space between cardinality changes in an operator pipeline.
struct Segment {
  BoundaryType boundary;

  int32_t ordinal;

  const core::PlanNode* planNode{nullptr};

  // Operands defined here. These can be referenced by subsequent segments.
  // Local intermediates like ones created inside conditionals or lambdas are
  // not included. If this is a filter, this is the bool filter  value.
  std::vector<AbstractOperand*> topLevelDefined;

  // If this projects out columns, these are the column names, 1:1 to
  // topLevelDefined.
  std::vector<common::Subfield*> projectedName;

  // intermediates that are unconditionally computed and could be referenced
  // from subsequent places for optimization, e.g. dedupping. Does not include
  // intermediates inside conditional branches.
  std::vector<AbstractOperand*> definedIntermediate;

  // Subexpressions shared by many of 'topLevelDefined', in the order of
  // computing them before the expressions that use them.
  std::vector<AbstractOperand*> shared;

  // Aggregation, read aggregation, join, ... References planned operands via
  // AbstractOperand.
  std::vector<KernelStep*> steps;

  // Cardinality change. 0.5 means that half the input passes.
  float fanout{1};

  // Projected top level columns if this is not a sink.
  RowTypePtr outputType;

  std::string toString() const;
};

class CompileState {
 public:
  CompileState(const exec::DriverFactory& driverFactory, exec::Driver& driver);

  exec::Driver& driver() {
    return driver_;
  }

  // Replaces sequences of Operators in the Driver given at construction with
  // Wave equivalents. Returns true if the Driver was changed.
  bool compile();

  common::Subfield* toSubfield(const exec::Expr& expr);

  common::Subfield* toSubfield(const std::string& name);

  AbstractOperand* newOperand(AbstractOperand& other);

  AbstractOperand* newOperand(
      const TypePtr& type,
      const std::string& label = "");

  Program* newProgram();

  Value toValue(const exec::Expr& expr);

  Value toValue(const core::FieldAccessTypedExpr& field);

  AbstractOperand* addIdentityProjections(AbstractOperand* source);
  AbstractOperand* findCurrentValue(Value value);

  AbstractOperand* findCurrentValue(
      const std::shared_ptr<const core::FieldAccessTypedExpr>& field) {
    Value value = toValue(*field);
    return findCurrentValue(value);
  }

  AbstractOperand* addExpr(const exec::Expr& expr);

  void addInstruction(
      std::unique_ptr<AbstractInstruction> instruction,
      AbstractOperand* result,
      const std::vector<Program*>& inputs);

  std::vector<AbstractOperand*>
  addExprSet(const exec::ExprSet& set, int32_t begin, int32_t end);
  std::vector<std::vector<ProgramPtr>> makeLevels(int32_t startIndex);

  GpuArena* arena() const {
    return arena_.get();
  }

  int numOperators() const {
    return operators_.size();
  }

  std::stringstream& generated() {
    return generated_;
  }

  PipelineCandidate& candidate() {
    return *currentCandidate_;
  }

  CodePosition currentPosition() {
    return CodePosition(kernelSeq_, branchIdx_, stepIdx_);
  }

  int32_t declareVariable(const AbstractOperand& op);

  void declareNamed(const std::string& line);

  void declareNamed(
      const std::string& type,
      const std::string& name,
      const std::string& debugInit);

  int32_t ordinal(const AbstractOperand& op);

  int32_t stateOrdinal(const AbstractState& state);

  OperandFlags& flags(const AbstractOperand& op) const {
    return currentCandidate_->flags(&op);
  }

  bool hasMoreReferences(AbstractOperand* op, int32_t pc);

  void generateOperand(const AbstractOperand& op);

  /// Makes the source text for kernels for the level of 'pipelineIdx',
  /// 'kernelSeq'.
  ProgramKey
  makeLevelText(int32_t pipelineIdx, int32_t kernelSeq, KernelSpec& spec);

  std::string generateIsTrue(const AbstractOperand& op);

  int32_t nextWrapId();

  // Generates an array of operands to wrap. Returns the number of distinct
  // wraps. 'id' is a sequence number from nextWrapId().
  int32_t wrapLiteral(const WrapInfo& info, int32_t id);

  void
  generateWrap(WrapInfo& wrap, int32_t nthWrap, const AbstractOperand* indices);

  void setInsideNullPropagating(bool flag) {
    insideNullPropagating_ = flag;
  }

  Scope* topScope() {
    return &topScope_;
  }

  AbstractOperand* fieldToOperand(common::Subfield& field, Scope* scope);

  FunctionMetadata functionReferenced(const AbstractOperand* op);

  FunctionMetadata functionReferenced(
      const std::string& name,
      const std::vector<TypePtr>& types,
      const TypePtr& resultType);

  std::string segmentString() const;

  /// The nthWrap of the last wrap generated into kernel code when emitting the
  /// code. Protected by 'mutex_'
  int32_t& lastPlacedWrap() {
    return lastPlacedWrap_;
  }

  /// Returns true if an access to an Operand wrapped at 'nthWrap' needs to
  /// check for wrap. Used during emitting code.
  bool mayWrap(int32_t nthWrap) {
    return nthWrap != AbstractOperand::kNoWrap && nthWrap <= lastPlacedWrap_;
  }

  /// Marks that register contents have to be reloaded, e.g. after
  /// cardinality change. Used during emitting code.
  void clearInRegister();

  std::stringstream& inlines() {
    return inlines_;
  }

  void ensureOperand(AbstractOperand* op);

  std::string isNull(const AbstractOperand* op);

  std::string operandValue(const AbstractOperand* op);

  int32_t nextSerial() {
    return nthContinuable_++;
  }

  void addInclude(const std::string& path);

  AbstractOperand* operandById(int32_t id) {
    return operands_[id].get();
  }

  void addEntryPoint(int32_t serial, int32_t entryPointIdx) {
    serialToEntryPointIdx_[serial] = entryPointIdx;
  }

  void addEntryPoint(const std::string& name) {
    kernelEntryPoints_.push_back(name);
  }

  int32_t nextSyncLabel() const {
    return nextSyncLabel_;
  }

  std::string literalText(const AbstractOperand& op);

  /// Emits loads of the captures of the lambdas of 'op' and of its nullable
  /// arguments that are not in registers, with their nulls, for the call of
  /// 'op' only.
  void loadNullableInputs(
      const AbstractOperand& op,
      const FunctionMetadata& metadata);

  /// Returns the text of the value of 'op' followed by its null flag, from
  /// registers, or from memory at row 'row' if 'row' is not empty.
  std::string valueAndNull(const AbstractOperand& op, const std::string& row);

  /// Returns the text of an instance of the functor of 'lambda', an argument
  /// of 'op', e.g. "Lambda3{r5, isRegisterNull(nulls0, 5)}". The captures
  /// come from registers, or from memory at row 'row' if 'row' is not
  /// empty. Defines the functor in the module on first use.
  std::string lambdaInstance(
      const AbstractOperand& op,
      const LambdaArg& lambda,
      const std::string& row = "");

  /// Returns the name of the functor type of 'lambda', defining it in the
  /// module on first use. See LambdaGen.cpp.
  std::string lambdaFunctor(const exec::LambdaExpr& lambda);

  /// The calls that allocate in the body of the functor 'functor', including
  /// nested lambdas, in the order of their allocators.
  const std::vector<LambdaAllocation>& functorAllocations(
      const std::string& functor) const;

  /// Sets AbstractOperand::lambdaAllocations of 'op' from its lambdas.
  void setLambdaAllocations(AbstractOperand& op);

  /// The box being generated.
  const KernelBox& currentBox() const {
    return *currentBox_;
  }

  /// Code run for 'box' when continuing a level with retriable calls.
  std::string varlenPreContinueCode(const KernelBox& box);

  int32_t nextContinueLabel() {
    return ++nextContinueLabel_;
  }

  /// Adds the text of a parallel kernel to the module being generated,
  /// preceded by 'definition' of the function it calls unless already added.
  /// Returns the index of its entry point.
  int32_t addParallelKernel(
      const std::string& definition,
      const std::string& text,
      const std::string& name);

  void newSyncLabel() {
    ++nextSyncLabel_;
  }

  /// Label to jump to on an error inside the innermost TRY of the code being
  /// generated, nullopt outside of TRY.
  /// Label of the end of the null check around the code being generated,
  /// nullopt outside of a null check. A function inside that returns null
  /// jumps there, which skips the rest of the arguments, as in Velox.
  std::optional<int32_t> nullCheckLabel() const {
    return nullCheckLabel_;
  }

  /// Starts or ends a null check. Clears the state of deferred errors.
  void setNullCheckLabel(std::optional<int32_t> label) {
    nullCheckLabel_ = label;
    regionDefersErrors_ = false;
    poisoned_.clear();
  }

  /// Returns the error sink argument for a call, see setError(): a TRY's,
  /// the null check's pending error, or nullptr to fail at once.
  std::string errorSink();

  /// True if a call in the current null check defers its errors.
  bool regionDefersErrors() const {
    return regionDefersErrors_;
  }

  void setRegionDefersErrors() {
    regionDefersErrors_ = true;
  }

  /// True if 'op' may be poisoned: computed in the current null check from a
  /// call that failed. Its register null flag then means poisoned. A null
  /// does not reach there, a null jumps to the end of the check.
  bool mayBePoisoned(const AbstractOperand* op) const {
    return poisoned_.count(op) > 0;
  }

  void addMayBePoisoned(const AbstractOperand* op) {
    poisoned_.insert(op);
  }

  int32_t nextPoisonLabel() {
    return ++poisonLabelCounter_;
  }

  // The innermost TRY, unless a region that keeps errors is inside it.
  std::optional<int32_t> tryErrorLabel() const {
    return tryLabels_.empty() || deferInsideTry()
        ? std::nullopt
        : std::optional<int32_t>(tryLabels_.back());
  }

  void pushTryLabel(int32_t label) {
    tryLabels_.push_back(label);
  }

  void popTryLabel() {
    tryLabels_.pop_back();
  }

  // Starts the code of the conditional 'label'. The operands loaded into
  // registers inside a branch are not in registers after it.
  void pushSwitch(int32_t label);

  // Label of the innermost conditional.
  int32_t switchLabel() const {
    return switches_.back().label;
  }

  // Ends a branch of the innermost conditional: the operands loaded since
  // pushSwitch() are no longer in registers.
  void endSwitchBranch();

  void popSwitch();

  /// Label and result ordinal of the innermost shared subexpression whose
  /// errors are kept, see AbstractOperand::isDeferError.
  struct DeferError {
    int32_t label;
    int32_t ordinal;
    // Number of enclosing TRYs.
    size_t tryDepth;
  };

  // True if the innermost region that keeps errors is inside the innermost
  // TRY.
  bool deferInsideTry() const {
    return !deferErrors_.empty() &&
        deferErrors_.back().tryDepth == tryLabels_.size();
  }

  std::optional<DeferError> deferError() const {
    return deferErrors_.empty()
        ? std::nullopt
        : std::optional<DeferError>(deferErrors_.back());
  }

  void pushDeferError(int32_t label, int32_t ordinal) {
    deferErrors_.push_back({label, ordinal, tryLabels_.size()});
  }

  void popDeferError() {
    deferErrors_.pop_back();
  }

  /// True if 'op' has a variable perr<ordinal> with the error code of the
  /// row in the kernel being generated, see AbstractOperand::isDeferError.
  bool hasErrorVariable(const AbstractOperand* op) const {
    return errorVariables_.count(op) > 0;
  }

  void addErrorVariable(const AbstractOperand* op) {
    errorVariables_.insert(op);
  }

  /// Returns the code that handles the error code in the error variable of
  /// 'input' of the call being generated: inside TRY the result is null,
  /// inside a null check the error is deferred and poisons the result,
  /// which jumps to 'poisonLabel', inside a shared subexpression the error is
  /// kept, else the query fails.
  std::string inputErrorCheck(
      const AbstractOperand& input,
      int32_t poisonLabel);

  template <typename T>
  const T* inputPlanNode(int32_t nodeIndex) {
    const core::PlanNode* node;
    if (nodeIndex >= driverFactory_.planNodes.size()) {
      node = driverFactory_.consumerNode.get();
    } else {
      node = driverFactory_.planNodes[nodeIndex].get();
    }
    VELOX_CHECK_NOT_NULL(node);
    auto result = dynamic_cast<const T*>(node);
    VELOX_CHECK_NOT_NULL(node);
    return result;
  }

 private:
  bool
  addOperator(exec::Operator* op, int32_t& nodeIndex, RowTypePtr& outputType);

  void addFilter(const exec::Expr& expr, const RowTypePtr& outputType);

  AbstractState* newState(
      StateKind kind,
      const std::string& idString,
      const std::string& label);

  void addFilterProject(
      exec::Operator* op,
      RowTypePtr& outputType,
      int32_t& nodeIndex);

  /// Adds a projection operator containing programs starting at 'firstProgram'
  /// for the rest of 'allPrograms_'..
  void makeProject(int32_t firstProgram, RowTypePtr outputType);

  void makeAggregateLayout(AbstractAggregation& aggregate);

  void setAggregateFromPlan(
      const core::AggregationNode::Aggregate& planAggregate,
      AbstractAggInstruction& agg);

  void makeAggregateAccumulate(const core::AggregationNode* node);

  bool reserveMemory();

  // If 'op' is an expression and its inputs may be non-null, then
  // op's conditional nullability is set. If its inputs are known not
  // null at launch time then 'op's vector will not need null flags.
  void setConditionalNullable(AbstractOperand* op);

  // Adds 'op->id' to 'nullableIf' if not already there.
  void addNullableIf(
      const AbstractOperand* op,
      std::vector<OperandId>& nullableIf);

  template <typename T>
  T* makeStep() {
    auto unq = std::make_unique<T>();
    auto* ptr = unq.get();
    allSteps_.push_back(std::move(unq));
    return ptr;
  }

  /// Makes an array of AbstractOperands to correspond to the fields
  /// of 'rowType' in the top level scope. If 'defines' is given,
  /// fills it with the subfield to operand mapping.
  std::vector<AbstractOperand*> rowTypeToOperands(
      const RowTypePtr& rowType,
      DefinesMap* defines = nullptr);

  AbstractOperand* fieldToOperand(
      const core::FieldAccessTypedExpr& field,
      Scope* scope);

  // Returns an operand that keeps the error of 'op' in a row for its users
  // instead of failing the query.
  AbstractOperand* keepErrors(AbstractOperand* op);

  // Returns the operand of the conditional 'expr' of 'kind'. The inputs after
  // the first, or after the first clause, do not share subexpressions with
  // each other.
  AbstractOperand* conditionalOperand(
      const exec::Expr& expr,
      ConditionalKind kind,
      Scope* scope);

  AbstractOperand* exprToOperand(const exec::Expr& expr, Scope* scope);

  // Returns the operand for TRY of the only input of 'tryExpr'. Returns the
  // operand of the input if nothing under it can raise an error.
  AbstractOperand* tryOperand(const exec::Expr& tryExpr, Scope* scope);

  // Fills Segment::shared of the last segment for the subexpressions shared
  // by many of 'exprs'. A shared subexpression that may fail gets an
  // isDeferError operand, which replaces it in the expressions that use it.
  void shareSubexpressions(std::vector<AbstractOperand*>& exprs);

  // Returns the operand for a chain of struct field accesses and map
  // element_at with constant keys, e.g. s.a.b or element_at(m, 12), on a
  // column of a table scan. The scan defines the operand for the subfield and
  // its reader produces it. Returns nullptr if 'expr' is not such a chain.
  AbstractOperand* FOLLY_NULLABLE
  dereferenceOperand(const exec::Expr& expr, Scope* scope);

  Segment& addSegment(
      BoundaryType boundary,
      const core::PlanNode* node,
      RowTypePtr outputType);

  std::vector<AbstractOperand*> tryExprSet(
      const exec::ExprSet& exprSet,
      int32_t begin,
      int32_t end,
      const std::vector<IdentityProjection>* resultProjections,
      const RowTypePtr& outputType);

  void tryFilter(const exec::Expr& expr, const RowTypePtr& outputType);

  void tryFilterProject(
      exec::Operator* op,
      RowTypePtr& outputType,
      int32_t& nodeIndex);

  bool tryPlanOperator(
      exec::Operator* op,
      int32_t& nodeIndex,
      RowTypePtr& outputType);

  void
  placeExpr(PipelineCandidate& candidate, AbstractOperand* op, bool mayDelay);

  // Starts a new kernel if the current box has a retriable call. Called
  // before adding a step that is not an expression.
  void endRetriableBox(PipelineCandidate& candidate);

  // Places the members of 'ops' that contain retriable calls.
  void placeRetriable(
      PipelineCandidate& candidate,
      const std::vector<AbstractOperand*>& ops);

  // Places 'ops', in parallel kernel boxes if worthwhile.
  void placeExprs(
      PipelineCandidate& candidate,
      const std::vector<AbstractOperand*>& ops,
      bool mayDelay);

  // If the independent unplaced members of 'ops' are expensive enough,
  // places their shared subexpressions in the current box and the members
  // in a new level of parallel kernel boxes, followed by a new kernel.
  // Returns the members placed.
  std::vector<AbstractOperand*> placeParallel(
      PipelineCandidate& candidate,
      const std::vector<AbstractOperand*>& ops,
      bool mayDelay);

  // True if there is a sink after 'segmentIdx'.
  bool hasSink(int32_t sigmentIdx);

  void placeAggregation(PipelineCandidate& candidate, Segment& segment);

  NullCheck* addNullCheck(PipelineCandidate& candidate, AbstractOperand* op);

  // Places the TRY 'op': a TryBegin, the expression under it and the Compute
  // of the TRY result, in the current box.
  void placeTry(PipelineCandidate& candidate, AbstractOperand* op);

  // Places the conditional 'op': the operands it shares with other
  // expressions, then the conditions and values of its clauses between
  // SwitchSteps and the Compute of the result.
  void placeConditional(PipelineCandidate& candidate, AbstractOperand* op);

  // Places 'op', whose Expr does not propagate nulls, e.g. a call with a
  // lambda or a conditional argument: the arguments, then a null check of
  // the arguments and the call.
  void placeCheckingArguments(
      PipelineCandidate& candidate,
      AbstractOperand* op);

  // Places the unplaced TRYs under 'op' before the null check of 'op', so
  // that the check sees the nulls they make. A TRY does not propagate the
  // nulls of the expression under it, so it cannot be inside the check.
  void placeTriesUnder(PipelineCandidate& candidate, AbstractOperand* op);

  void markOutputStored(PipelineCandidate& candidate, Segment& segment);

  void markWraps(int32_t pipelineIdx);

  // Partitions the Driver's Operators into segments, one per cardinality
  // change. 'operatorIndex' is the index of the first considered operator and
  // is set to one after the last converted operator.
  bool makeSegments(int32_t& operatorIndex);

  void recordCandidate(PipelineCandidate& candidate, int32_t lastSegmentIdx);

  void planSegment(
      PipelineCandidate& candidate,
      float inputBatch,
      int32_t segmentIdx);

  void planPipelines();

  // Marks the operands in 'resultOrder_' as copied to
  // host.
  void markHostOutput();

  void pickBest();

  void generatePrograms();

  void makeLevel(std::vector<KernelBox>& level);

  void makeLevelKernel(std::vector<KernelBox>& level);

  // Return true if 'nthWrap' is the wrappedAt of any of 'params'.
  bool isWrapInParams(int32_t nthWrap, const LevelParams& params);

  void setOperandByCandidate(PipelineCandidate& candidate);

  void fillExtraWrap(OperandSet& extraWrap);

  // Transforms the leading operators into WaveOperators with codegen.
  // 'operatorIndex' is set to 1 after the index of the last transformed
  // operator inde the original Driver.
  RowTypePtr makeOperators(
      int32_t& operatorIndex,
      std::vector<OperandId>& resultOrder);

  // Generates a check for lane active.
  void generateSkip();

  std::shared_ptr<GpuArena> arena_;

  // The operator and output operand where the Value is first defined.
  DefinesMap definedBy_;

  // The Operand where Value is available after all projections placed to date.
  DefinesMap projectedTo_;

  // Index of WaveOperator producing the operand.
  folly::F14FastMap<AbstractOperand*, int32_t> operandOperatorIndex_;

  folly::F14FastMap<AbstractOperand*, Program*> definedIn_;

  const exec::DriverFactory& driverFactory_;
  exec::Driver& driver_;
  std::shared_ptr<WaveRuntimeObjects> runtime_;
  SubfieldMap& subfields_;

  std::vector<std::vector<ProgramPtr>> pendingLevels_;

  // All AbstractOperands. Handed off to WaveDriver after plan conversion.
  std::vector<std::unique_ptr<AbstractOperand>>& operands_;
  std::vector<std::unique_ptr<AbstractState>>& operatorStates_;

  // The Wave operators generated so far.
  std::vector<std::unique_ptr<WaveOperator>> operators_;

  // The program being generated.
  std::shared_ptr<Program> currentProgram_;

  // Sequence number for operands.
  int32_t operandCounter_{0};
  int32_t wrapCounter_{0};
  int32_t lastPlacedWrap_{-1};
  int32_t stateCounter_{0};
  InstructionStatus instructionStatus_;

  // All InstructionStatus records in instructions that have them. Used for
  // patching the final grid size when this is known.
  std::vector<InstructionStatus*> allStatuses_;

  int32_t nthContinuable_{0};
  folly::F14FastMap<std::string, std::shared_ptr<exec::Expr>> fieldToExpr_;

  // Distinct includes pulled in by functions called from the generated kernel.
  folly::F14FastSet<std::string> includes_;

  // Deduplicates declareNamed().
  folly::F14FastSet<std::string> namedDeclares_;

  // The deferred error wrapper of an operand that is an argument of a call
  // whose Expr does not propagate nulls, see exprToOperand().
  folly::F14FastMap<AbstractOperand*, AbstractOperand*> argumentWrappers_;

  // Texts of the function templates defined in the module being generated.
  folly::F14FastSet<std::string> templateDefinitions_;

  // Names of the lambda functors defined in the module being generated.
  folly::F14FastMap<const exec::LambdaExpr*, std::string> lambdaFunctors_;

  // The allocating calls of each functor in 'lambdaFunctors_', see
  // functorAllocations().
  folly::F14FastMap<std::string, std::vector<LambdaAllocation>>
      functorAllocations_;

  // Counter for names of lambda functors.
  int32_t lambdaCounter_{0};

  // Text of the #include section for the generated kernel.
  std::stringstream includeText_;

  // Concatenated text of inlineable definitions of functions called from the
  // kernel.
  std::stringstream inlines_;
  std::stringstream declarations_;

  //  Text of the kernel being generated.
  std::stringstream generated_;
  bool insideNullPropagating_{false};
  // Labels of the TRYs around the code being generated, innermost last.
  std::vector<int32_t> tryLabels_;

  // The conditionals around the code being generated, innermost last, with
  // the operands in registers at their start.
  struct SwitchState {
    int32_t label{0};
    folly::F14FastSet<AbstractOperand*> registers;
  };
  std::vector<SwitchState> switches_;

  // See deferError().
  std::vector<DeferError> deferErrors_;

  // See hasErrorVariable().
  folly::F14FastSet<const AbstractOperand*> errorVariables_;

  // See nullCheckLabel().
  std::optional<int32_t> nullCheckLabel_;

  // See regionDefersErrors().
  bool regionDefersErrors_{false};

  // See mayBePoisoned().
  folly::F14FastSet<const AbstractOperand*> poisoned_;

  // Counter for labels of poisoned results in generated code.
  int32_t poisonLabelCounter_{0};
  int32_t labelCounter_{0};
  int32_t nextSyncLabel_{0};

  // Counter for making labels to jump to for continuing from continuable
  // instructions.
  int32_t nextContinueLabel_{0};

  thread_local static PipelineCandidate* currentCandidate_;
  thread_local static KernelBox* currentBox_;

  // Distinct functions inlined in kernel.
  folly::F14FastSet<FunctionKey> functions_;

  // The programs generated for a kernel.
  std::vector<ProgramPtr> programs_;

  // All programs for the interpreted generation.
  std::vector<ProgramPtr> allPrograms_;

  // Query wide counter for kernels.
  int32_t kernelCounter_{0};

  // PlanNodeId of the first operator. Used in making unique kernel name.
  std::string startNodeId_;

  Branches branches_;
  std::vector<Segment> segments_;
  Scope topScope_;

  std::vector<OperandId>* resultOrder_{nullptr};

  // Owns the steps of pipeline candidates.
  std::vector<std::unique_ptr<KernelStep>> allSteps_;

  // The number of the pipeline being generated.
  thread_local static int32_t pipelineIdx_;

  // The sequence number of the kernel in the pipeline being generated.
  thread_local static int32_t kernelSeq_;

  thread_local static int32_t branchIdx_;

  int32_t stepIdx_;

  // Recursion depth of placeExpr().
  int32_t placeDepth_{0};

  // Candidates being considered for a pipeline.
  std::vector<PipelineCandidate> candidates_;

  // Selected candidates for all stages, e.g. from scan to agg and from agg to
  // end. These are actually generated.
  std::vector<PipelineCandidate> selectedPipelines_;

  // Renames of columns introduced by project nodes that rename a top level
  // column to something else with no expression.
  std::vector<std::unordered_map<std::string, std::string>> renames_;

  // For each in 'renames_', a copy of 'topScope' before the rename was
  // installed.
  std::vector<Scope> topScopes_;

  // True after the plan is entirely in terms of AbstractOperand. If true,
  // mapping from field names to AbstractOperand is no longer allowed.
  bool namesResolved_{false};

  // Counter for making names for wraps.
  int32_t wrapId_{0};

  // Counter for names of agg structs and classes.
  int32_t aggCounter_{0};

  // Operands that have a declaration. Set when emitting code.
  OperandSet declared_;

  // Names of __global__ in the compiled module being generated.
  std::vector<std::string> kernelEntryPoints_;

  // Text of parallel kernels for variable length functions in the module
  // being generated.
  std::stringstream parallelKernels_;

  // Function definitions in 'parallelKernels_'.
  folly::F14FastSet<std::string> parallelDefinitions_;

  // Maps from the continue idx of the instruction to the kernel entry
  // point of the kernel that manages the resource associated with the
  // instruction. For example, serial of the AbstractAggregation maps
  // to the kernel entry point index for the rehash kernel.
  folly::F14FastMap<int32_t, int32_t> serialToEntryPointIdx_;

  // The shared memory needed by the kernel being generated.
  int32_t sharedSize_{0};

  // Mutex serializing the background code generation after missing kernel
  // cache.
  std::mutex generateMutex_;
  memory::MemoryPool* pool_{nullptr};
};

void registerWaveFunctions();

/// True if input 'inputIdx' of a call with the lambda arguments 'lambdas' is
/// an argument that the function takes with its null flag, see
/// FunctionMetadata::nullableArguments.
bool isNullableArgument(
    const FunctionMetadata& metadata,
    const std::vector<LambdaArg>& lambdas,
    int32_t inputIdx);

/// Cost of the body of 'lambda' for one element, comparable to
/// FunctionMetadata::cost.
int32_t lambdaCost(const exec::LambdaExpr& lambda);

/// Registers functions over strings, arrays and maps.
void registerVarlenFunctions();

/// Number of levels of parallel kernel boxes planned in the process. For
/// tests.
int64_t numParallelKernelLevels();

const std::string cudaTypeName(const Type& type);

const std::string cudaAtomicTypeName(const Type& type);

int32_t cudaTypeAlign(const Type& type);

int32_t cudaTypeSize(const Type& type);

/// Replaces occurrences of 'from' with 'to' in 'str'.
std::string
replaceAll(std::string str, const std::string& from, const std::string& to);

WaveRegistry& waveRegistry();
AggregateRegistry& aggregateRegistry();

/// Registers adapter to add Wave operators to Drivers.
void registerWave();

} // namespace facebook::velox::wave

namespace std {
template <>
struct hash<::facebook::velox::wave::CodePosition> {
  size_t operator()(const ::facebook::velox::wave::CodePosition pos) const {
    return (1 + pos.kernelSeq) * 211 + pos.branchIdx * 31 + pos.step * 29;
  }
};
} // namespace std
