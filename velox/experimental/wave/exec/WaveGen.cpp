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

#include <bit>
#include "velox/experimental/wave/exec/AggregateGen.h"
#include "velox/experimental/wave/exec/Project.h"
#include "velox/experimental/wave/exec/TableScan.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/Values.h"

DECLARE_bool(wave_print_time);
DECLARE_bool(cuda_G);

DEFINE_int32(
    wave_thread_max_elements,
    256,
    "A variable length function gives up on a row with more elements (bytes "
    "for strings) and leaves it to a parallel kernel");

namespace facebook::velox::wave {

thread_local int32_t CompileState::pipelineIdx_;
thread_local int32_t CompileState::kernelSeq_;
thread_local int32_t CompileState::branchIdx_;
thread_local PipelineCandidate* CompileState::currentCandidate_;
thread_local KernelBox* CompileState::currentBox_;

const std::string cudaTypeName(const Type& type) {
  switch (type.kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BOOLEAN:
      return "bool";
    case TypeKind::TINYINT:
      return "int8_t";
    case TypeKind::SMALLINT:
      return "int16_t";
    case TypeKind::INTEGER:
      return "int32_t";
    case TypeKind::BIGINT:
      return "int64_t";
    case TypeKind::REAL:
      return "float";
    case TypeKind::DOUBLE:
      return "double";
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return "StringView";
    case TypeKind::ARRAY:
      return fmt::format("ArrayView<{}>", cudaTypeName(*type.childAt(0)));
    case TypeKind::MAP:
      return fmt::format(
          "MapView<{}, {}>",
          cudaTypeName(*type.childAt(0)),
          cudaTypeName(*type.childAt(1)));
    case TypeKind::ROW: {
      std::string fields;
      for (auto i = 0; i < type.size(); ++i) {
        fields += (i == 0 ? "" : ", ") + cudaTypeName(*type.childAt(i));
      }
      return fmt::format("RowView<{}>", fields);
    }
    default:
      VELOX_UNSUPPORTED("No gen for type {}", type.toString());
  }
}

const std::string cudaAtomicTypeName(const Type& type) {
  switch (type.kind()) {
    case TypeKind::BIGINT:
      return "long long";
    case TypeKind::INTEGER:
      return "int";
    default:
      VELOX_UNSUPPORTED(
          "Type not supported for Cuda atomic {}", type.toString());
  }
}

int32_t cudaTypeAlign(const Type& type) {
  return type.cppSizeInBytes();
}

int32_t cudaTypeSize(const Type& type) {
  return type.cppSizeInBytes();
}

bool KernelStep::references(AbstractOperand* op) {
  bool found = false;
  visitReferences([&](AbstractOperand* referenced) {
    if (found) {
      return;
    }
    if (op == referenced) {
      found = true;
    }
  });
  return found;
}

int32_t CompileState::ordinal(const AbstractOperand& op) {
  auto& params = selectedPipelines_[pipelineIdx_].levelParams[kernelSeq_];
  if (params.input.contains(op.id)) {
    return params.input.ordinal(op.id);
  }
  if (params.local.contains(op.id)) {
    return params.input.size() + params.local.ordinal(op.id);
  }
  if (params.output.contains(op.id)) {
    return params.input.size() + params.local.size() +
        params.output.ordinal(op.id);
  }
  VELOX_UNREACHABLE();
}

int32_t CompileState::stateOrdinal(const AbstractState& state) {
  auto& params = selectedPipelines_[pipelineIdx_].levelParams[kernelSeq_];
  return params.states.ordinal(state.id);
}

int32_t CompileState::declareVariable(const AbstractOperand& op) {
  auto ord = ordinal(op);
  if (declared_.contains(op.id)) {
    return ord;
  }
  declared_.add(op.id);
  declarations_ << fmt::format("{} r{};\n", cudaTypeName(*op.type), ord);
  return ord;
}

void CompileState::declareNamed(const std::string& line) {
  if (namedDeclares_.count(line)) {
    return;
  }
  namedDeclares_.insert(line);
  declarations_ << line << std::endl;
}

void CompileState::declareNamed(
    const std::string& type,
    const std::string& name,
    const std::string& debugInit) {
  if (namedDeclares_.count(name)) {
    return;
  }
  namedDeclares_.insert(name);
  declarations_ << "  " << type << " " << name;
  if (FLAGS_cuda_G) {
    declarations_ << " = reinterpret_cast<" << type << ">(" << debugInit
                  << ");\n";
  } else {
    declarations_ << ";\n";
  }
}

bool CompileState::hasMoreReferences(AbstractOperand* op, int32_t pc) {
  for (auto i = pc; i < currentBox_->steps.size(); ++i) {
    if (!currentBox_->steps[i]->preservesRegisters()) {
      return false;
    }
    if (currentBox_->steps[i]->references(op)) {
      return true;
    }
  }
  return false;
}

void CompileState::clearInRegister() {
  errorVariables_.clear();
  for (auto& op : operands_) {
    op->inRegister = false;
    op->registerNullBit = AbstractOperand::kNoNullBit;
  }
}

std::string KernelBox::toString() const {
  std::stringstream out;
  for (auto i = 0; i < steps.size(); ++i) {
    out << i << ": " << steps[i]->toString();
  }
  return out.str();
}

void NullCheck::visitReferences(
    std::function<void(AbstractOperand*)> visitor) const {
  for (auto& op : operands) {
    visitor(op);
  }
}

void NullCheck::generateMain(CompileState& state, int32_t /*syncLable*/) {
  std::vector<AbstractOperand*> lastUse;
  bool isFirst = true;
  state.setInsideNullPropagating(true);
  state.setNullCheckLabel(label);
  state.declareNamed(fmt::format("int32_t pendingError{};", label));
  state.generated() << fmt::format("pendingError{} = 0;\n", label);
  {
    // An argument's error is the call's error before any null is seen.
    for (auto* op : keptErrors) {
      if (!state.hasErrorVariable(op)) {
        continue;
      }
      const auto ord = state.ordinal(*op);
      if (auto tryLabel = state.tryErrorLabel()) {
        state.generated() << fmt::format(
            "if (perr{} != 0) {{ goto tryNull{}; }}\n", ord, tryLabel.value());
        continue;
      }
      state.setRegionDefersErrors();
      state.generated() << fmt::format(
          "if (perr{} != 0) {{\n"
          "  if (pendingError{} == 0) {{ pendingError{} = perr{}; }}\n"
          "  goto end{};\n"
          "}}\n",
          ord,
          label,
          label,
          ord,
          label);
    }
  }

  for (auto* op : operands) {
    if (!op->inRegister && state.hasMoreReferences(op, endIdx + 1)) {
      if (isFirst) {
        state.declareNamed(fmt::format("bool anyNull{};", label));
        state.generated() << fmt::format("  anyNull{} = false;\n", label);
        isFirst = false;
      }
      auto& flags = state.flags(*op);
      bool mayWrap = state.mayWrap(flags.wrappedAt);
      auto ordinal = state.declareVariable(*op);
      state.generated() << fmt::format(
          "anyNull{} |= setRegisterNull(nulls{}, {}, !valueOrNull<{}>(operands, {}, blockBase, r{}));\n",
          label,
          ordinal / 32,
          ordinal & 31,
          mayWrap ? "true" : "false",
          ordinal,
          ordinal);
      op->inRegister = true;
    } else {
      lastUse.push_back(op);
    }
  }
  if (!isFirst) {
    state.generated() << fmt::format(
        "if (anyNull{}) {{ goto end{};}}\n", label, label);
  }
  for (auto* op : lastUse) {
    if (op->inRegister) {
      auto ord = state.ordinal(*op);
      // A row with an error is not null, see inputErrorCheck().
      state.generated() << fmt::format(
          "if (isRegisterNull(nulls{}, {}){}) {{goto end{};}}\n",
          ord / 32,
          ord & 31,
          state.hasErrorVariable(op) ? fmt::format(" && perr{} == 0", ord) : "",
          label);
      continue;
    }
    auto& flags = state.flags(*op);

    bool mayWrap = state.mayWrap(flags.wrappedAt);
    auto ord = state.declareVariable(*op);
    state.generated() << fmt::format(
        "if (!valueOrNull<{}>(operands, {}, blockBase, r{})) {{goto end{};}}\n",
        mayWrap ? "true" : "false",
        ord,
        ord,
        label);
    op->inRegister = true;
  }
}

std::string NullCheck::toString() const {
  std::stringstream out;
  out << "NullCheck: null in (";
  for (auto& op : operands) {
    out << op->toString() << " ";
  }
  out << ") makes null in " << result->toString() << std::endl;
  return out.str();
}

namespace {
// Emits the handling of a deferred error of the null check 'label' that
// stands.
void generatePendingError(CompileState& state, int32_t label) {
  if (auto tryLabel = state.tryErrorLabel();
      state.regionDefersErrors() && tryLabel) {
    state.generated() << fmt::format(
        "if (pendingError{} != 0) {{ goto tryNull{}; }}\n",
        label,
        tryLabel.value());
  } else if (auto defer = state.deferError();
             state.regionDefersErrors() && defer) {
    // The error is kept for the users of the shared subexpression.
    state.generated() << fmt::format(
        "if (pendingError{} != 0) {{\n"
        "  if (perr{} == 0) {{ perr{} = pendingError{}; }}\n"
        "  goto deferErr{};\n"
        "}}\n",
        label,
        defer->ordinal,
        defer->ordinal,
        label,
        defer->label);
  } else if (state.regionDefersErrors()) {
    state.generated() << fmt::format(
        "if (pendingError{} != 0) {{\n"
        "  setError(shared, laneStatus, nullptr, pendingError{});\n"
        "  goto sync{};\n"
        "}}\n",
        label,
        label,
        state.nextSyncLabel());
  }
}
} // namespace

void EndNullCheck::generateMain(CompileState& state, int32_t /*syncLable*/) {
  auto ord = state.ordinal(*result);
  // Nothing in the expression was null, so a deferred error stands.
  generatePendingError(state, label);
  state.generated() << fmt::format("goto skip{};\n", label)
                    << fmt::format("end{}: \n", label);
  auto flags = state.flags(*result);
  state.generated() << fmt::format(
      "setRegisterNull(nulls{}, {}, true);\n", ord / 32, ord & 31, true);
  if (flags.needStore) {
    state.generated() << fmt::format(
        "setNull(operands, {}, blockBase, true);\n", ord);
  }
  if (keepArgumentErrors) {
    // An argument's error jumped here and stands.
    generatePendingError(state, label);
  }
  state.generated() << fmt::format("skip{}: ;\n", label);
  state.setInsideNullPropagating(false);
  state.setNullCheckLabel(std::nullopt);
}

std::string CompileState::literalText(const AbstractOperand& op) {
  auto& constant = op.constant;
  switch (op.type->kind()) {
    case TypeKind::BIGINT: {
      const auto value = constant->as<SimpleVector<int64_t>>()->valueAt(0);
      // The minimum has no literal: its negation does not fit.
      if (value == std::numeric_limits<int64_t>::min()) {
        return "(-9223372036854775807LL - 1)";
      }
      return fmt::format("{}LL", value);
    }
    case TypeKind::INTEGER:
      return fmt::format(
          "int32_t({})", constant->as<SimpleVector<int32_t>>()->valueAt(0));
    case TypeKind::SMALLINT:
      return fmt::format(
          "int16_t({})", constant->as<SimpleVector<int16_t>>()->valueAt(0));
    case TypeKind::TINYINT:
      return fmt::format(
          "int8_t({})",
          static_cast<int32_t>(
              constant->as<SimpleVector<int8_t>>()->valueAt(0)));
    case TypeKind::REAL:
      // The bits, so that the value is exact, also NaN and infinity.
      return fmt::format(
          "__int_as_float({})",
          std::bit_cast<int32_t>(
              constant->as<SimpleVector<float>>()->valueAt(0)));
    case TypeKind::DOUBLE:
      return fmt::format(
          "__longlong_as_double({}LL)",
          std::bit_cast<int64_t>(
              constant->as<SimpleVector<double>>()->valueAt(0)));
    case TypeKind::BOOLEAN:
      return constant->as<SimpleVector<bool>>()->valueAt(0) ? "true" : "false";
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY: {
      auto string = constant->as<SimpleVector<velox::StringView>>()->valueAt(0);
      auto name = fmt::format("wlit{}", op.id);
      if (namedDeclares_.count(name) == 0) {
        namedDeclares_.insert(name);
        // In unified memory: a result may point to the literal, and the host
        // reads results in place, see WaveVector::copyToVelox().
        inlines_ << "__managed__ char " << name << "[] = {";
        for (auto i = 0; i < string.size(); ++i) {
          inlines_ << static_cast<int32_t>(string.data()[i]) << ",";
        }
        inlines_ << "0};\n";
      }
      return fmt::format("makeStringView({}, {})", name, string.size());
    }
    default:
      VELOX_NYI("Unsupported type");
  }
}

void CompileState::generateOperand(const AbstractOperand& op) {
  if (op.constant) {
    generated_ << literalText(op);
    return;
  }
  if (op.inRegister && insideNullPropagating_) {
    generated_ << fmt::format(" r{} ", ordinal(op));
    return;
  }
  if (op.notNull || insideNullPropagating_) {
    auto& flags = this->flags(op);
    bool mayWrap = this->mayWrap(flags.wrappedAt);
    generated_ << fmt::format(
        "nonNullOperand<{}, {}>(operands, {}, blockBase)",
        mayWrap,
        cudaTypeName(*op.type),
        ordinal(op));
  }
}

std::string CompileState::errorSink() {
  if (nullCheckLabel_.has_value()) {
    regionDefersErrors_ = true;
    return fmt::format("&pendingError{}", nullCheckLabel_.value());
  }
  if (!tryLabels_.empty() && !deferInsideTry()) {
    declareNamed("int32_t tryError;");
    return "&tryError";
  }
  if (!deferErrors_.empty()) {
    return fmt::format("&perr{}", deferErrors_.back().ordinal);
  }
  return "nullptr";
}

std::string CompileState::inputErrorCheck(
    const AbstractOperand& input,
    int32_t poisonLabel) {
  const auto inputOrd = ordinal(input);
  if (nullCheckLabel_.has_value()) {
    regionDefersErrors_ = true;
    return fmt::format(
        "if (perr{} != 0) {{\n"
        "  if (pendingError{} == 0) {{ pendingError{} = perr{}; }}\n"
        "  goto poison{};\n"
        "}}\n",
        inputOrd,
        nullCheckLabel_.value(),
        nullCheckLabel_.value(),
        inputOrd,
        poisonLabel);
  }
  if (!tryLabels_.empty() && !deferInsideTry()) {
    return fmt::format(
        "if (perr{} != 0) {{ goto tryNull{}; }}\n",
        inputOrd,
        tryLabels_.back());
  }
  if (!deferErrors_.empty()) {
    auto& defer = deferErrors_.back();
    return fmt::format(
        "if (perr{} != 0) {{\n"
        "  if (perr{} == 0) {{ perr{} = perr{}; }}\n"
        "  goto deferErr{};\n"
        "}}\n",
        inputOrd,
        defer.ordinal,
        defer.ordinal,
        inputOrd,
        defer.label);
  }
  return fmt::format(
      "if (perr{} != 0) {{\n"
      "  setError(shared, laneStatus, nullptr, perr{});\n"
      "  goto sync{};\n"
      "}}\n",
      inputOrd,
      inputOrd,
      nextSyncLabel());
}

void CompileState::pushSwitch(int32_t label) {
  auto& registers = switches_.emplace_back(SwitchState{label, {}}).registers;
  for (auto& op : operands_) {
    if (op->inRegister) {
      registers.insert(op.get());
    }
  }
}

void CompileState::endSwitchBranch() {
  auto& registers = switches_.back().registers;
  for (auto& op : operands_) {
    if (op->inRegister && !registers.contains(op.get())) {
      op->inRegister = false;
    }
  }
}

void CompileState::popSwitch() {
  endSwitchBranch();
  switches_.pop_back();
}

void SwitchStep::generateMain(CompileState& state, int32_t /*syncLabel*/) {
  auto& out = state.generated();
  switch (part) {
    case Part::kBegin: {
      const auto ord = state.declareVariable(*result);
      state.pushSwitch(label);
      if (result->conditional == ConditionalKind::kAnd ||
          result->conditional == ConditionalKind::kOr) {
        state.declareNamed(fmt::format("int32_t perr{};", ord));
        state.declareNamed(fmt::format("bool anyNull{};", ord));
        out << fmt::format("perr{} = 0;\nanyNull{} = false;\n", ord, ord);
      }
      return;
    }
    case Part::kInput:
      generateInput(state);
      return;
    case Part::kCondition: {
      state.ensureOperand(operand);
      if (state.hasErrorVariable(operand)) {
        out << state.inputErrorCheck(*operand, 0);
      }
      out << fmt::format(
          "if ({} || !{}) {{ goto switchNext{}_{}; }}\n",
          state.isNull(operand),
          state.operandValue(operand),
          label,
          clause);
      return;
    }
    case Part::kValue: {
      const auto ord = state.ordinal(*result);
      if (operand == nullptr || operand->literalNull) {
        out << fmt::format(
            "setRegisterNull(nulls{}, {}, true);\n", ord / 32, ord & 31);
      } else {
        state.ensureOperand(operand);
        if (state.hasErrorVariable(operand)) {
          out << state.inputErrorCheck(*operand, 0);
        }
        out << fmt::format(
            "if ({}) {{\n"
            "  setRegisterNull(nulls{}, {}, true);\n"
            "}} else {{\n"
            "  r{} = {};\n"
            "}}\n",
            state.isNull(operand),
            ord / 32,
            ord & 31,
            ord,
            state.operandValue(operand));
      }
      if (!isElse) {
        out << fmt::format(
            "goto switchEnd{};\nswitchNext{}_{}: ;\n", label, label, clause);
        state.endSwitchBranch();
      }
      return;
    }
  }
}

void SwitchStep::generateInput(CompileState& state) {
  auto& out = state.generated();
  const auto ord = state.ordinal(*result);
  auto setNull = [&]() {
    return fmt::format(
        "setRegisterNull(nulls{}, {}, true);", ord / 32, ord & 31);
  };
  if (operand->literalNull) {
    if (isElse && result->conditional == ConditionalKind::kCoalesce) {
      out << setNull() << "\n";
    }
  } else {
    state.ensureOperand(operand);
  }
  if (result->conditional == ConditionalKind::kCoalesce) {
    if (operand->literalNull) {
      return;
    }
    if (state.hasErrorVariable(operand)) {
      out << state.inputErrorCheck(*operand, 0);
    }
    if (isElse) {
      out << fmt::format(
          "if ({}) {{ {} }} else {{ r{} = {}; }}\n",
          state.isNull(operand),
          setNull(),
          ord,
          state.operandValue(operand));
      return;
    }
    out << fmt::format(
        "if (!{}) {{ r{} = {}; goto switchEnd{}; }}\n",
        state.isNull(operand),
        ord,
        state.operandValue(operand),
        label);
    return;
  }
  // and, or: an input with the deciding value decides the row also if an
  // earlier input had an error or was null.
  const bool isAnd = result->conditional == ConditionalKind::kAnd;
  if (operand->literalNull) {
    out << fmt::format("anyNull{} = true;\n", ord);
  } else {
    if (state.hasErrorVariable(operand)) {
      const auto inputOrd = state.ordinal(*operand);
      out << fmt::format(
          "if (perr{} != 0) {{\n"
          "  if (perr{} == 0) {{ perr{} = perr{}; }}\n"
          "}} else ",
          inputOrd,
          ord,
          ord,
          inputOrd);
    }
    out << fmt::format(
        "if ({}) {{\n"
        "  anyNull{} = true;\n"
        "}} else if ({}{}) {{\n"
        "  r{} = {};\n"
        "  goto switchEnd{};\n"
        "}}\n",
        state.isNull(operand),
        ord,
        isAnd ? "!" : "",
        state.operandValue(operand),
        ord,
        isAnd ? "false" : "true",
        label);
  }
  if (!isElse) {
    return;
  }
  out << state.inputErrorCheck(*result, 0)
      << fmt::format(
             "if (anyNull{}) {{ {} }} else {{ r{} = {}; }}\n",
             ord,
             setNull(),
             ord,
             isAnd ? "true" : "false");
}

void TryBegin::generateMain(CompileState& state, int32_t /*syncLabel*/) {
  if (deferError) {
    auto ord = state.declareVariable(*result);
    state.declareNamed(fmt::format("int32_t perr{};", ord));
    state.generated() << fmt::format("perr{} = 0;\n", ord);
    state.pushDeferError(label, ord);
    return;
  }
  state.pushTryLabel(label);
}

namespace {
// Ends the code of a TRY: the result is the value of the expression under
// the TRY, or null for a lane that jumped to the error label.
void generateTryEnd(CompileState& state, AbstractOperand& result) {
  auto label = state.tryErrorLabel().value();
  state.popTryLabel();
  VELOX_CHECK(!result.inputs.empty());
  auto* input = result.inputs[0];
  state.ensureOperand(input);
  auto ord = state.declareVariable(result);
  auto inputOrd = state.ordinal(*input);
  auto& out = state.generated();
  out << fmt::format(
             "if ({}) {{\n"
             "  setRegisterNull(nulls{}, {}, true);\n"
             "}} else {{\n"
             "  r{} = r{};\n"
             "}}\n"
             "goto tryEnd{};\n",
             state.isNull(input),
             ord / 32,
             ord & 31,
             ord,
             inputOrd,
             label)
      << fmt::format(
             "tryNull{}:\n"
             "laneStatus = ErrorCode::kOk;\n"
             "setRegisterNull(nulls{}, {}, true);\n"
             "tryEnd{}: ;\n",
             label,
             ord / 32,
             ord & 31,
             label);
  result.inRegister = true;
  if (state.flags(result).needStore) {
    result.isStored = true;
    out << fmt::format(
        "if (isRegisterNull(nulls{}, {})) {{ setNull(operands, {}, blockBase, "
        "true); }} else {{ storeResult<{}>(operands, {}, blockBase, r{}); }}\n",
        ord / 32,
        ord & 31,
        ord,
        cudaTypeName(*result.type),
        ord,
        ord);
  }
}
// Ends the code of a shared subexpression whose errors are kept: the result
// is the value of the subexpression, or for a row with an error, null with
// the error code in perr<ordinal>.
void generateDeferErrorEnd(CompileState& state, AbstractOperand& result) {
  auto defer = state.deferError().value();
  state.popDeferError();
  VELOX_CHECK(!result.inputs.empty());
  auto* input = result.inputs[0];
  state.ensureOperand(input);
  auto ord = state.declareVariable(result);
  VELOX_CHECK_EQ(ord, defer.ordinal);
  auto inputOrd = state.ordinal(*input);
  auto& out = state.generated();
  if (state.hasErrorVariable(input)) {
    // The input is itself a kept error, e.g. a shared subexpression.
    out << fmt::format(
        "if (perr{} != 0) {{\n"
        "  if (perr{} == 0) {{ perr{} = perr{}; }}\n"
        "  goto deferErr{};\n"
        "}}\n",
        inputOrd,
        ord,
        ord,
        inputOrd,
        defer.label);
  }
  out << fmt::format(
             "if ({}) {{\n"
             "  setRegisterNull(nulls{}, {}, true);\n"
             "}} else {{\n"
             "  r{} = r{};\n"
             "}}\n"
             "goto deferEnd{};\n",
             state.isNull(input),
             ord / 32,
             ord & 31,
             ord,
             inputOrd,
             defer.label)
      << fmt::format(
             "deferErr{}:\n"
             "laneStatus = ErrorCode::kOk;\n"
             "setRegisterNull(nulls{}, {}, true);\n"
             "deferEnd{}: ;\n",
             defer.label,
             ord / 32,
             ord & 31,
             defer.label);
  result.inRegister = true;
  state.addErrorVariable(&result);
  auto& flags = state.flags(result);
  if (flags.needStore) {
    result.isStored = true;
    // A use in another kernel does not see the error, so it fails the query.
    // A use in this kernel, e.g. by a function that may give up and has its
    // inputs stored for the kernel of rows given up on, sees the error and
    // does not run for the row.
    if (!flags.lastUse.empty() &&
        flags.lastUse.kernelSeq != flags.definedIn.kernelSeq) {
      out << fmt::format(
          "if (perr{} != 0) {{\n"
          "  setError(shared, laneStatus, nullptr, perr{});\n"
          "  goto sync{};\n"
          "}}\n",
          ord,
          ord,
          state.nextSyncLabel());
    }
    out << fmt::format(
        "if (isRegisterNull(nulls{}, {})) {{ setNull(operands, {}, blockBase, "
        "true); }} else {{ storeResult<{}>(operands, {}, blockBase, r{}); }}\n",
        ord / 32,
        ord & 31,
        ord,
        cudaTypeName(*result.type),
        ord,
        ord);
  }
}
} // namespace

namespace {
// Ends the code of a conditional. The SwitchSteps before have set the result.
void generateSwitchEnd(CompileState& state, AbstractOperand& result) {
  auto ord = state.ordinal(result);
  auto& out = state.generated();
  const auto label = state.switchLabel();
  out << fmt::format("switchEnd{}: ;\n", label);
  state.popSwitch();
  result.inRegister = true;
  if (state.flags(result).needStore) {
    result.isStored = true;
    out << fmt::format(
        "if (isRegisterNull(nulls{}, {})) {{ setNull(operands, {}, blockBase, "
        "true); }} else {{ storeResult<{}>(operands, {}, blockBase, r{}); }}\n",
        ord / 32,
        ord & 31,
        ord,
        cudaTypeName(*result.type),
        ord,
        ord);
  }
}
} // namespace

namespace {
// Calls 'func' for each argument of the call 'op' in order, with the operand
// or, for a lambda argument, with the lambda.
// 'func' also gets the index of the operand in the inputs of 'op'.
template <typename Func>
void forEachArgument(const AbstractOperand& op, Func func) {
  if (op.lambdas.empty()) {
    for (auto i = 0; i < op.inputs.size(); ++i) {
      func(op.inputs[i], nullptr, i);
    }
    return;
  }
  int32_t next = 0;
  size_t lambdaIdx = 0;
  for (int32_t i = 0; i < op.expr->inputs().size(); ++i) {
    if (lambdaIdx < op.lambdas.size() && op.lambdas[lambdaIdx].argIdx == i) {
      func(nullptr, &op.lambdas[lambdaIdx++], -1);
    } else {
      func(op.inputs[next], nullptr, next);
      ++next;
    }
  }
}
} // namespace

void Compute::generateMain(CompileState& state, int32_t /*syncLable*/) {
  if (operand->conditional != ConditionalKind::kNone) {
    generateSwitchEnd(state, *operand);
    return;
  }
  if (operand->isTry) {
    generateTryEnd(state, *operand);
    return;
  }
  if (operand->isDeferError) {
    generateDeferErrorEnd(state, *operand);
    return;
  }
  VELOX_CHECK_NOT_NULL(operand->expr);
  auto& flags = state.flags(*operand);
  auto ord = state.declareVariable(*operand);
  auto md = state.functionReferenced(operand);
  auto& out = state.generated();
  // A function with a lambda whose body allocates is retried like an
  // allocating function, also if it does not take a VarlenContext.
  const bool takesContext = md.allocates || md.mayGiveUp;
  const bool varlen = takesContext || operand->lambdaAllocates;
  if (!operand->lambdas.empty()) {
    state.setLambdaAllocations(*operand);
  }
  const auto typeName = cudaTypeName(*operand->type);
  int32_t grid = 0;
  int32_t block = 0;
  // Inside a null check, also under TRY, an error is deferred: a null
  // argument of the null-propagating call cancels it, as in Velox. An error
  // that stands at the end of the null check goes to the TRY.
  const auto nullCheckLabel = state.nullCheckLabel();
  const auto tryLabel =
      nullCheckLabel.has_value() ? std::nullopt : state.tryErrorLabel();
  if (continueInstruction) {
    auto* status = continueInstruction->mutableInstructionStatus();
    if (status) {
      grid = status->gridState | (status->gridStateSize << 16);
      block = status->blockState;
    }
  }
  if (md.mayReturnNull) {
    state.declareNamed(fmt::format("bool notNull{};", ord));
  }
  // Inside a null check, an error is deferred and poisons the result: calls
  // that depend on it do not run, as in Velox, which takes the row out of
  // their evaluation. Calls that do not depend on it still run, and a null
  // from one of them cancels the error.
  const bool defers = nullCheckLabel.has_value() && md.maySetStatus;
  // Outside of TRY and null checks, inside a shared subexpression whose
  // errors are kept.
  const auto deferError = tryLabel.has_value() || nullCheckLabel.has_value()
      ? std::nullopt
      : state.deferError();
  const bool deferErrors =
      tryLabel.has_value() || defers || deferError.has_value();
  bool hasInputErrors = false;
  for (auto* input : operand->inputs) {
    hasInputErrors = hasInputErrors || state.hasErrorVariable(input);
  }
  std::string poisonedInputs;
  for (auto* input : operand->inputs) {
    if (state.mayBePoisoned(input)) {
      auto inputOrd = state.ordinal(*input);
      poisonedInputs += fmt::format(
          "{}isRegisterNull(nulls{}, {})",
          poisonedInputs.empty() ? "" : " || ",
          inputOrd / 32,
          inputOrd & 31);
    }
  }
  const bool usesPoison = defers || !poisonedInputs.empty() ||
      (hasInputErrors && !tryLabel.has_value() && nullCheckLabel.has_value());
  const int32_t poisonLabel = usesPoison ? state.nextPoisonLabel() : 0;
  if (!poisonedInputs.empty()) {
    out << fmt::format(
        "if ({}) {{ goto poison{}; }}\n", poisonedInputs, poisonLabel);
  }
  for (auto* input : operand->inputs) {
    if (state.hasErrorVariable(input)) {
      out << state.inputErrorCheck(*input, poisonLabel);
    }
  }
  state.loadNullableInputs(*operand, md);
  if (varlen) {
    state.declareNamed("VarlenContext varlenContext;");
    // On a retry launch, rows computed by an earlier launch or by a parallel
    // kernel load the result.
    if (tryLabel.has_value() && md.mayGiveUp) {
      out << fmt::format(
          "if (shared->isContinue && varlenRowError(operands, {}, blockBase)) "
          "{{\n"
          "  laneStatus = ErrorCode::kError;\n"
          "  goto tryNull{};\n"
          "}}\n",
          ord,
          tryLabel.value());
    } else if (deferError.has_value() && md.mayGiveUp) {
      out << fmt::format(
          "if (shared->isContinue && varlenRowError(operands, {}, blockBase)) "
          "{{\n"
          "  if (perr{} == 0) {{\n"
          "    perr{} = operands[{}]->varlen->deferredError;\n"
          "  }}\n"
          "  goto deferErr{};\n"
          "}}\n",
          ord,
          deferError->ordinal,
          deferError->ordinal,
          ord,
          deferError->label);
    } else if (defers && md.mayGiveUp) {
      out << fmt::format(
          "if (shared->isContinue && varlenRowError(operands, {}, blockBase)) "
          "{{\n"
          "  if (pendingError{} == 0) {{\n"
          "    pendingError{} = operands[{}]->varlen->deferredError;\n"
          "  }}\n"
          "  goto poison{};\n"
          "}}\n",
          ord,
          nullCheckLabel.value(),
          nullCheckLabel.value(),
          ord,
          poisonLabel);
    }
    out << fmt::format(
        "if (shared->isContinue && varlenRowDone(operands, {}, blockBase)) {{\n",
        ord);
    if (md.mayReturnNull) {
      out << fmt::format(
          "  notNull{} = valueOrNull<false>(operands, {}, blockBase, r{});\n",
          ord,
          ord,
          ord);
    } else {
      out << fmt::format(
          "  r{} = nonNullOperand<false, {}>(operands, {}, blockBase);\n",
          ord,
          typeName,
          ord);
    }
    out << fmt::format(
               "  setVarlenRowState(operands, {}, blockBase, "
               "VarlenRowState::kDone);\n",
               ord)
        << "} else {\n"
        << fmt::format(
               "varlenContext = VarlenContext{{operands[{}], blockBase + "
               "static_cast<int32_t>(threadIdx.x), {}, &laneStatus, {}}};\n",
               ord,
               FLAGS_wave_thread_max_elements,
               deferErrors);
  }
  if (md.mayReturnNull) {
    out << fmt::format("notNull{} = {}(", ord, operand->expr->name());
  } else {
    out << fmt::format("r{} = {}(", ord, operand->expr->name());
  }
  bool first = true;
  auto separator = [&]() {
    if (!first) {
      out << ", ";
    }
    first = false;
  };
  if (takesContext) {
    separator();
    out << "varlenContext";
  }
  if (md.maySetShared || md.maySetStatus) {
    separator();
    out << fmt::format(
        "shared, laneStatus, {}, {}, {}", state.errorSink(), grid, block);
  }
  forEachArgument(
      *operand,
      [&](const AbstractOperand* input,
          const LambdaArg* lambda,
          int32_t inputIdx) {
        separator();
        if (lambda) {
          out << state.lambdaInstance(*operand, *lambda);
        } else if (isNullableArgument(md, operand->lambdas, inputIdx)) {
          out << state.valueAndNull(*input, "");
        } else {
          state.generateOperand(*input);
        }
      });
  if (md.mayReturnNull) {
    separator();
    out << "r" << ord;
  }
  out << ");\n";
  if (!takesContext && operand->lambdaAllocates) {
    out << "if (laneStatus == ErrorCode::kInsufficientMemory) {\n"
        << "  varlenNoSpace(varlenContext);\n"
        << "}\n";
  }
  operand->inRegister = true;
  if (defers) {
    out << fmt::format(
        "  if (laneStatus == ErrorCode::kError) {{\n"
        "    laneStatus = ErrorCode::kOk;\n"
        "    goto poison{};\n"
        "  }}\n",
        poisonLabel);
  }
  if (md.maySetStatus || varlen) {
    if (tryLabel.has_value() && !varlen) {
      out << fmt::format(
          "  if (laneStatus != ErrorCode::kOk) {{ goto tryNull{};}}\n",
          tryLabel.value());
    } else if (deferError.has_value() && !varlen) {
      out << fmt::format(
          "  if (laneStatus != ErrorCode::kOk) {{ goto deferErr{};}}\n",
          deferError->label);
    } else if (varlen) {
      if (tryLabel.has_value()) {
        out << fmt::format(
            "  if (laneStatus == ErrorCode::kError) {{ goto tryNull{}; }}\n",
            tryLabel.value());
      } else if (deferError.has_value()) {
        out << fmt::format(
            "  if (laneStatus == ErrorCode::kError) {{ goto deferErr{}; }}\n",
            deferError->label);
      }
      out << fmt::format(
          "  if (laneStatus != ErrorCode::kOk) {{\n"
          "    if (laneStatus == ErrorCode::kInsufficientMemory) {{\n"
          "      setRetryPending(shared);\n"
          "    }}\n"
          "    goto sync{};\n"
          "  }}\n",
          state.nextSyncLabel());
    } else {
      out << fmt::format(
          "  if (laneStatus != ErrorCode::kOk) {{ goto sync{}; }}\n",
          state.nextSyncLabel());
    }
  }
  if (varlen) {
    out << fmt::format(
        "setVarlenRowState(operands, {}, blockBase, VarlenRowState::kDone);\n"
        "}}\n",
        ord);
  }
  if (md.mayReturnNull) {
    out << fmt::format(
        "if (!notNull{}) {{ setRegisterNull(nulls{}, {}, true); }}\n",
        ord,
        ord / 32,
        ord & 31);
  }
  if (flags.needStore) {
    operand->isStored = true;
    if (md.mayReturnNull) {
      out << fmt::format(
          "if (notNull{}) {{ storeResult<{}>(operands, {}, blockBase, r{}); }}"
          " else {{ setNull(operands, {}, blockBase, true); }}\n",
          ord,
          typeName,
          ord,
          ord,
          ord);
    } else {
      out << fmt::format(
          "storeResult<{}>(operands, {}, blockBase, r{});\n",
          typeName,
          ord,
          ord);
    }
  }
  if (md.mayReturnNull && state.nullCheckLabel().has_value()) {
    out << fmt::format(
        "if (!notNull{}) {{ goto end{}; }}\n",
        ord,
        state.nullCheckLabel().value());
  }
  if (usesPoison) {
    out << fmt::format(
        "goto poisonDone{};\n"
        "poison{}:\n"
        "setRegisterNull(nulls{}, {}, true);\n"
        "poisonDone{}: ;\n",
        poisonLabel,
        poisonLabel,
        ord / 32,
        ord & 31,
        poisonLabel);
    state.addMayBePoisoned(operand);
  }
  if (md.mayGiveUp) {
    generateParallel(state, md, deferErrors);
  }
}

void Compute::generateParallel(
    CompileState& state,
    const FunctionMetadata& metadata,
    bool deferErrors) {
  VELOX_CHECK(
      !metadata.parallelText.empty(),
      "Function that may give up has no parallel variant: {}",
      operand->expr->name());
  auto* instruction = dynamic_cast<AbstractVarlen*>(continueInstruction);
  VELOX_CHECK_NOT_NULL(instruction);
  std::vector<TypePtr> types;
  for (auto& input : operand->expr->inputs()) {
    types.push_back(input->type());
  }
  FunctionKey key(operand->expr->name(), types);
  auto definition = waveRegistry().makeParallelDefinition(key, operand->type);
  auto ord = state.ordinal(*operand);
  auto name = fmt::format("wvarlen{}", instruction->serial);
  const auto typeName = cudaTypeName(*operand->type);
  std::stringstream text;
  text << "template <typename Group>\n"
       << "__device__ void " << name
       << "_row(Group& group, Operand** operands, int32_t row) {\n"
       << "  ErrorCode status = ErrorCode::kOk;\n"
       << fmt::format(
              "  VarlenContext context{{operands[{}], row, 0x7fffffff, "
              "&status, {}}};\n",
              ord,
              deferErrors)
       << "  " << typeName << " result;\n"
       << "  bool notNull = " << operand->expr->name()
       << "_group(group, context, result";
  forEachArgument(
      *operand,
      [&](const AbstractOperand* input,
          const LambdaArg* lambda,
          int32_t inputIdx) {
        text << ", ";
        if (lambda) {
          text << state.lambdaInstance(*operand, *lambda, "row");
        } else if (isNullableArgument(metadata, operand->lambdas, inputIdx)) {
          text << state.valueAndNull(*input, "row");
        } else if (input->constant) {
          text << state.literalText(*input);
        } else {
          text << fmt::format(
              "loadRow<{}>(operands, {}, row)",
              cudaTypeName(*input->type),
              state.ordinal(*input));
        }
      });
  text << ");\n"
       << "  if (group.rank() == 0 && status == ErrorCode::kOk) {\n"
       << fmt::format("    auto* op = operands[{}];\n", ord)
       << "    if (notNull) {\n"
       << "      if (op->nulls) { op->nulls[row] = kNotNull; }\n"
       << "      StoreAt<" << typeName << ">::put(op, row, result);\n"
       << "    } else {\n"
       << "      op->nulls[row] = kNull;\n"
       << "    }\n"
       << "    op->varlen->rowState[row] =\n"
       << "        static_cast<uint8_t>(VarlenRowState::kGiveUpDone);\n"
       << "  } else if (group.rank() == 0 && status == ErrorCode::kError) {\n"
       << fmt::format("    operands[{}]->varlen->rowState[row] =\n", ord)
       << "        static_cast<uint8_t>(VarlenRowState::kGiveUpError);\n"
       << "  }\n"
       << "}\n\n"
       << "void __global__ __launch_bounds__(1024) " << name
       << "(VarlenParallelParams params) {\n"
       << "  __shared__ int64_t groupScratch[32];\n"
       << "  auto& work = params.dispatch[blockIdx.x];\n"
       << "  Operand** operands = params.operands;\n"
       << "  if (work.blockPerRow) {\n"
       << "    BlockGroup group{groupScratch};\n"
       << "    " << name << "_row(group, operands, params.rows[work.first]);\n"
       << "  } else {\n"
       << "    int32_t warp = threadIdx.x / 32;\n"
       << "    if (warp < work.count) {\n"
       << "      WarpGroup group;\n"
       << "      " << name
       << "_row(group, operands, params.rows[work.first + warp]);\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
  instruction->parallelEntryPoint =
      state.addParallelKernel(definition, text.str(), name);
}

std::string Compute::preContinueCode(CompileState& state) {
  return state.varlenPreContinueCode(state.currentBox());
}

std::unique_ptr<AbstractInstruction> Compute::addInstruction(
    CompileState& state) {
  if (!operand->retriable) {
    return nullptr;
  }
  auto instruction = std::make_unique<AbstractVarlen>(
      state.nextSerial(), operand, operand->inputs, state.nextContinueLabel());
  continueInstruction = instruction.get();
  return instruction;
}

int32_t CompileState::addParallelKernel(
    const std::string& definition,
    const std::string& text,
    const std::string& name) {
  if (parallelDefinitions_.insert(definition).second) {
    parallelKernels_ << definition << "\n";
  }
  parallelKernels_ << text << "\n";
  kernelEntryPoints_.push_back(fmt::format("facebook::velox::wave::{}", name));
  return static_cast<int32_t>(kernelEntryPoints_.size() - 1);
}

std::string Compute::toString() const {
  std::stringstream out;
  if (operand->expr) {
    out << operand->expr->name() << "(";
    for (auto& in : operand->inputs) {
      out << in->toString() << " ";
    }
    out << ")" << std::endl;
  } else {
    out << operand->toString() << std::endl;
  }
  return out.str();
}

void CompileState::ensureOperand(AbstractOperand* op) {
  if (op->inRegister || op->constant || op->literalNull) {
    return;
  }
  auto& flags = this->flags(*op);
  bool mayWrap = this->mayWrap(flags.wrappedAt);
  if (op->isStored) {
    auto ord = declareVariable(*op);
    if (op->notNull) {
      generated_ << fmt::format(
          "  r{} = nonNullOperand<{}, {}>(operands, {}, blockBase);\n",
          ord,
          mayWrap,
          cudaTypeName(*op->type),
          ord);
    } else {
      generated_ << fmt::format(
          "  loadValueOrNull<{}>(operands, {}, blockBase, r{}, nulls{});\n",
          mayWrap,
          ord,
          ord,
          ord / 32);
    }
    op->inRegister = true;
  } else {
    VELOX_FAIL("Expression should have been generated at this point.");
  }
}

std::string CompileState::isNull(const AbstractOperand* op) {
  if (op->notNull) {
    return "false";
  }
  if (op->literalNull) {
    return "true";
  }
  auto ord = ordinal(*op);
  if (op->inRegister) {
    return fmt::format("(0 == (nulls{} & (1U << {})))", ord / 32, ord & 31);
  }
  VELOX_FAIL("Expecting op in register");
}

std::string CompileState::operandValue(const AbstractOperand* op) {
  if (op->constant) {
    return literalText(*op);
  }
  VELOX_CHECK(op->inRegister);
  return fmt::format("r{}", ordinal(*op));
}

std::string CompileState::generateIsTrue(const AbstractOperand& op) {
  auto ord = ordinal(op);
  if (op.inRegister) {
    if (op.notNull) {
      declareNamed(fmt::format("bool flag{};\n", ord));
      generated_ << fmt::format("flag{} = r{}", ord, ord);
    } else {
      declareNamed(fmt::format("bool flag{};\n", ord));
      generated_ << fmt::format(
          "flag{} = r{} && !isRegisterNull(nulls{}, {});\n",
          ord,
          ord,
          ord / 32,
          ord & 31);
    }
  } else {
    auto& flags = this->flags(op);
    bool mayWrap = this->mayWrap(!flags.wrappedAt);
    if (op.notNull || insideNullPropagating_) {
      declareNamed(fmt::format("bool flag{};\n", ord));
      generated_ << fmt::format(
          "flag{} = nonNullOperand<bool, {}>(operands, {}, blockBase)",
          ord,
          mayWrap,
          ord);
    } else {
      declareNamed(fmt::format("bool flag{};\n", ord));
      generated_ << fmt::format(
          "if (!valueOrNull<{}, bool>(operands, {}, blockBase, flag{})) {{ flag{} = false; }};\n",
          mayWrap ? "true" : "false",
          ord,
          ord,
          ord);
    }
  }
  return fmt::format("flag{}", ord);
}

FunctionMetadata CompileState::functionReferenced(const AbstractOperand* op) {
  std::vector<TypePtr> types;
  types.reserve(op->expr->inputs().size());
  for (auto& input : op->expr->inputs()) {
    types.push_back(input->type());
  }
  return functionReferenced(op->expr->name(), types, op->type);
}

void CompileState::addInclude(const std::string& path) {
  auto line = fmt::format("#include \"{}\"", path);
  if (includes_.count(line) != 0) {
    return;
  }
  includes_.insert(line);
  includeText_ << line << std::endl;
}

FunctionMetadata CompileState::functionReferenced(
    const std::string& name,
    const std::vector<TypePtr>& types,
    const TypePtr& resultType) {
  FunctionKey key(name, types);
  auto metadata = waveRegistry().metadata(key);
  if (functions_.count(key)) {
    return metadata;
  }
  functions_.insert(key);
  auto definition = waveRegistry().makeDefinition(key, resultType);
  if (!definition.includeLine.empty() &&
      includes_.find(definition.includeLine) == includes_.end()) {
    includes_.insert(definition.includeLine);
    includeText_ << definition.includeLine << std::endl;
  }
  // A function with a lambda argument is a template over the functor type.
  // Keys that differ only in the lambda's types have the same template.
  if (definition.definition.starts_with("template")) {
    if (templateDefinitions_.insert(definition.definition).second) {
      inlines_ << definition.definition << std::endl;
    }
  } else {
    inlines_ << "inline __device__ " << definition.definition << std::endl;
  }
  return metadata;
}

int32_t CompileState::nextWrapId() {
  return ++wrapId_;
}

int32_t CompileState::wrapLiteral(const WrapInfo& info, int32_t nthWrap) {
  // We take one Operand of each group of Operands that shares a
  // wrappedAt such that the Operand's lifetime crosses the
  // filter. The wrap that is initialized here is first in the indices
  // list. Like this the code can init this to nullptr without relying
  // on the host inniting this.
  CodePosition filter(kernelSeq_, 0, stepIdx_);
  std::unordered_set<int32_t> wraps;
  std::vector<OperandIndex> ordinals;
  int32_t initializedWrap = -1;
  for (auto& op : operands_) {
    auto& flags = currentCandidate_->flags(op.get());
    if (!flags.lastUse.empty() && !flags.definedIn.empty() &&
        filter.isBefore(flags.lastUse) && flags.definedIn.isBefore(filter)) {
      auto wrappedAt = flags.wrappedAt;
      if (wrappedAt == AbstractOperand::kNoWrap) {
        op->wrappedAt = nthWrap;
        flags.wrappedAt = nthWrap;
        wrappedAt = nthWrap;
      }
      if (wraps.count(wrappedAt)) {
        continue;
      }
      wraps.insert(wrappedAt);
      ordinals.push_back(ordinal(*op));
      if (wrappedAt == nthWrap) {
        initializedWrap = ordinals.back();
      }
    }
  }
  generated_ << fmt::format("const OperandIndex wraps{}[] = {{", nthWrap);
  generated_ << initializedWrap << (ordinals.size() > 1 ? "," : "");
  for (auto i = 0; i < ordinals.size(); ++i) {
    if (ordinals[i] == initializedWrap) {
      continue;
    }
    generated_ << ordinals[i];
    if (i < ordinals.size() - 1) {
      generated_ << ", ";
    }
  }
  generated_ << "};\n";
  return ordinals.size();
}

void Filter::generateMain(CompileState& state, int32_t syncLabel) {
  auto flagValue = state.generateIsTrue(*flag);
  auto& out = state.generated();
  out << fmt::format(" sync{}:\n", syncLabel);
  out << fmt::format(
      "filterKernel({}, operands, {}, blockBase, shared, laneStatus);\n",
      flagValue,
      state.ordinal(*indices));
  state.generateWrap(wrapInfo_, nthWrap, indices);
}

std::string operandIdArray(
    CompileState& state,
    const std::string& name,
    const std::vector<AbstractOperand*> more) {
  std::stringstream out;
  if (more.empty()) {
    out << "const OperandIndex* " << name << " = nullptr;\n";
  } else {
    out << "  const OperandIndex " << name << "[] = {";
    for (auto i = 0; i < more.size(); ++i) {
      out << state.ordinal(*more[i]);
      if (i < more.size() - 1) {
        out << ", ";
      }
    }

    out << "};\n";
  }
  return out.str();
}

void CompileState::generateWrap(
    WrapInfo& info,
    int32_t nthWrap,
    const AbstractOperand* indices) {
  auto& out = generated_;
  if (info.needRewind) {
    out << operandIdArray(
        *this, fmt::format("wraps{}", nthWrap), info.rewrapped);
    out << operandIdArray(
        *this, fmt::format("idxs{}", nthWrap), info.wrapIndices);
    out << operandIdArray(
        *this, fmt::format("back{}", nthWrap), info.wrapBackup);
    out << fmt::format(
        "wrapKernel({}, wraps{}, idxs{}, back{}, {}, {}, shared);\n",
        info.wrappedHere ? ordinal(*info.wrappedHere) : kEmpty,
        nthWrap,
        nthWrap,
        nthWrap,
        info.wrapIndices.size(),
        ordinal(*indices));
  } else {
    auto numWraps = wrapLiteral(info, nthWrap);
    out << fmt::format(
        "wrapKernel(wraps{}, {}, {}, operands, blockBase, shared);\n",
        nthWrap,
        numWraps,
        ordinal(*indices));
  }
  lastPlacedWrap() = nthWrap;
  clearInRegister();
}

void AggregateProbe::generateMain(CompileState& state, int32_t syncLabel) {
  makeAggregateOps(state, *this, false);
  makeAggregateProbe(state, *this, syncLabel);
}

std::string AggregateProbe::preContinueCode(CompileState& state) {
  return "    laneStatus = laneStatus == ErrorCode::kInsufficientMemory\n"
         "      ? ErrorCode::kOk : ErrorCode::kInactive;\n";
}

std::unique_ptr<AbstractInstruction> AggregateProbe::addInstruction(
    CompileState& state) {
  RowTypePtr type;
  static std::vector<AbstractAggInstruction> empty;
  auto agg = std::make_unique<AbstractAggregation>(
      state.nextSerial(), keys, empty, this->state, type);
  int32_t offset =
      sizeof(int32_t) + bits::roundUp(keys.size() + updates.size(), 32) / 8;
  for (auto& key : keys) {
    int32_t align = cudaTypeAlign(*key->type);
    int32_t width = cudaTypeSize(*key->type);
    offset = bits::roundUp(offset, align) + width;
  }
  for (auto& update : updates) {
    auto [size, align] = update->generator->accumulatorSizeAndAlign(*update);
    offset = bits::roundUp(offset, align) + size;
  }
  agg->roundedRowSize = bits::roundUp(offset, 8);
  abstractAggregation = agg.get();
  agg->continueLabel = continueLabelN;
  return agg;
}

std::string AggregateProbe::toString() const {
  std::stringstream out;
  out << "aggregateProbe {";
  for (auto& key : keys) {
    out << key->toString() << " ";
  }
  out << "}\n";
  if (rows) {
    out << "  row=" << rows->toString() << "\n";
  }
  if (!inlinedUpdates.empty()) {
    out << "  inlined {\n";
    for (auto& update : inlinedUpdates) {
      out << update->toString();
    }
    out << "\n}\n";
  }

  return out.str();
}

void AggregateUpdate::generateMain(CompileState& state, int32_t /*syncLabel*/) {
}

void ReadAggregation::generateMain(CompileState& state, int32_t syncLabel) {
  visitResults([&](auto op) { op->isStored = true; });
  makeAggregateOps(state, *probe, true);
  makeReadAggregation(state, *this, syncLabel);
}

std::string ReadAggregation::preContinueCode(CompileState& state) {
  // A read aggregation has all lanes on and marks the ones aftter end as off in
  // the operator code.
  return "    laneStatus = ErrorCode::kOk;\n;";
}

std::string AggregateUpdate::toString() const {
  std::stringstream out;
  out << name << "(";
  for (auto& arg : args) {
    out << arg->toString() << " ";
  }
  out << ")\n";
  return out.str();
}

std::unique_ptr<AbstractInstruction> ReadAggregation::addInstruction(
    CompileState& state) {
  return std::make_unique<AbstractReadAggregation>(
      state.nextSerial(), probe->abstractAggregation, continueLabelN);
}

void writeDebugFile(const KernelSpec& spec) {
  try {
    std::ofstream out(spec.filePath, std::ios_base::out | std::ios_base::trunc);
    out << spec.code;
    out.close();
  } catch (const std::exception& e) {
    LOG(ERROR) << "Error saving compiled file /tmp/" << spec.filePath << " "
               << e.what();
  }
}

void CompileState::generateSkip() {
  generated_ << fmt::format(
      "  if (laneStatus != ErrorCode::kOk) {{ goto sync{}; }}\n",
      nextSyncLabel_);
}

int32_t findLastWrap(const PipelineCandidate& candidate, int32_t kernelSeq) {
  for (int32_t k = kernelSeq - 1; k >= 0; --k) {
    if (candidate.steps[k].size() > 1) {
      continue;
    }
    auto& steps = candidate.steps[k][0].steps;
    for (int32_t i = steps.size() - 1; i >= 0; --i) {
      auto s = steps[i]->isWrap();
      if (s != AbstractOperand::kNoWrap) {
        return s;
      }
    }
  }
  return -1;
}

std::string checkLaneStatus() {
#ifdef BLOCK_STATUS_CHECK
  return "  if ((int)laneStatus > 4) {\n"
         "printf(\"bad laneStatus\\n\");\n"
         "  }\n";
#else
  return "";
#endif
}

ProgramKey CompileState::makeLevelText(
    int32_t pipelineIdx,
    int32_t kernelSeq,
    KernelSpec& spec) {
  std::lock_guard<std::mutex> l(generateMutex_);
  VELOX_CHECK(generated_.str().empty());
  VELOX_CHECK(inlines_.str().empty());
  sharedSize_ = 0;
  insideNullPropagating_ = false;
  declared_ = OperandSet();
  currentCandidate_ = &selectedPipelines_[pipelineIdx];
  pipelineIdx_ = pipelineIdx;
  kernelSeq_ = kernelSeq;
  auto& level = selectedPipelines_[pipelineIdx_].steps[kernelSeq_];
  lastPlacedWrap_ = findLastWrap(*currentCandidate_, kernelSeq);

  std::stringstream head;
  auto kernelName = fmt::format("wavegen{}_{}", startNodeId_, ++kernelCounter_);
  kernelEntryPoints_ = {fmt::format("facebook::velox::wave::{}", kernelName)};
  generated_ << "  GENERATED_PREAMBLE(0);\n";
  auto& params = currentCandidate_->levelParams[kernelSeq_];
  int32_t numRegs =
      params.input.size() + params.local.size() + params.output.size();
  for (auto i = 0; i < numRegs; i += 32) {
    generated_ << fmt::format("  nulls{} = ~0;\n", i / 32);
  }
  // Retriable calls in the level share one continue label. A retry launch
  // runs the retried rows through their box again.
  const int32_t varlenLabel = level[0].varlenLabel;
  if (varlenLabel >= 0) {
    declareNamed("bool keepOk;");
    generated_ << "  keepOk = false;\n";
  }

  const bool multiBox = level.size() > 1;
  for (branchIdx_ = 0; branchIdx_ < level.size(); ++branchIdx_) {
    auto& box = level[branchIdx_];
    currentBox_ = &box;
    clearInRegister();
    bool anyRetry = false;
    bool needActiveCheck = true;
    if (multiBox) {
      generated_ << fmt::format(
          "if (shared->programIdx == {}) {{\n", branchIdx_);
    }
    generated_ << "if (!shared->isContinue) {\n" << checkLaneStatus();
    // Results of an earlier batch must not look computed on a retry.
    for (auto* step : box.steps) {
      if (step->kind() == StepKind::kOperand) {
        auto* op = step->as<Compute>().operand;
        if (op->varlenAllocates || op->varlenMayGiveUp) {
          generated_ << fmt::format(
              "  setVarlenRowState(operands, {}, blockBase, "
              "VarlenRowState::kNone);\n",
              ordinal(*op));
        }
      }
    }
    generated_ << "  }\n";
    auto varlenContinue = fmt::format("continue{}_{}", varlenLabel, branchIdx_);
    if (varlenLabel >= 0) {
      anyRetry = true;
      generated_ << "if (shared->isContinue) {\n"
                 << checkLaneStatus() << "switch(shared->startLabel) {\n"
                 << fmt::format(
                        "case {}: {} goto {};\n",
                        varlenLabel,
                        varlenPreContinueCode(box),
                        varlenContinue);
    }

    for (stepIdx_ = 0; stepIdx_ < box.steps.size(); ++stepIdx_) {
      auto* step = box.steps[stepIdx_];
      auto label = step->continueLabel();
      if (label.has_value() && label.value() != varlenLabel) {
        if (!anyRetry) {
          anyRetry = true;
          generated_ << "if (shared->isContinue) {\n"
                     << checkLaneStatus() << "switch(shared->startLabel) {\n";
        }
        generated_ << fmt::format(
            "case {}: {} goto continue{};\n",
            label.value(),
            step->preContinueCode(*this),
            label.value());
      }
    }
    if (anyRetry) {
      generated_ << fmt::format("    case {}: return;\n}}\n}}\n", kSkipBranch);
    }
    if (varlenLabel >= 0) {
      // Retriable calls are only in boxes without barriers, so the box
      // starts here.
      generated_ << " " << varlenContinue << ":\n";
    }
    for (stepIdx_ = 0; stepIdx_ < box.steps.size(); ++stepIdx_) {
      if (needActiveCheck) {
        for (auto next = stepIdx_; next < box.steps.size(); ++next) {
          auto label = box.steps[next]->continueLabel();
          if (label.has_value() && box.steps[next]->autoContinueLabel() &&
              label.value() != varlenLabel) {
            generated_ << fmt::format(" continue{}:\n", label.value());
          }
          if (box.steps[next]->isBarrier()) {
            break;
          }
        }
        generateSkip();
        needActiveCheck = false;
      }
      // Generate the  code for first execution.
      auto step = box.steps[stepIdx_];
      sharedSize_ = std::max<int32_t>(sharedSize_, step->sharedMemorySize());

      int32_t syncLabel = nextSyncLabel_;
      if (step->isBarrier()) {
        syncLabel = nextSyncLabel_;
        ++nextSyncLabel_;
        needActiveCheck = true;
      }
      step->generateMain(*this, syncLabel);
    }
    if (multiBox) {
      generated_ << "}\n";
    }
  }
  generated_ << fmt::format("sync{}: ;\n", nextSyncLabel_);
  if (varlenLabel >= 0) {
    generated_ << "  if (keepOk) { laneStatus = ErrorCode::kOk; }\n";
  }
  // Boxes of a multibox kernel see the same rows. A box records only the
  // lanes it turns off so that it does not overwrite another box's status.
  generated_
      << (multiBox ? " PROGRAM_EPILOGUE_MULTI();\n}\n}\n"
                   : " PROGRAM_EPILOGUE();\n}\n}\n");
  head
      << "#include \"velox/experimental/wave/exec/WaveCore.cuh\"\n"
      << includeText_.str() << std::endl
      << "namespace facebook::velox::wave {\n"
      << inlines_.str() << std::endl
      << parallelKernels_.str() << std::endl
      << fmt::format(
             "void __global__ __launch_bounds__(1024) {}(KernelParams params) {{\n",
             kernelName);

  for (auto i = 0; i < numRegs; i += 32) {
    head << fmt::format(" uint32_t nulls{};\n", i / 32);
  }
  head << declarations_.str();
  head << generated_.str();

  // Reset the generated text and state before generating the next kernel.
  generated_ = std::stringstream();
  declarations_ = std::stringstream();
  inlines_ = std::stringstream();
  parallelKernels_ = std::stringstream();
  parallelDefinitions_.clear();
  includeText_ = std::stringstream();
  includes_.clear();
  namedDeclares_.clear();
  functions_.clear();
  templateDefinitions_.clear();
  lambdaFunctors_.clear();
  functorAllocations_.clear();
  std::vector<AbstractOperand*> input;
  std::vector<AbstractOperand*> local;
  std::vector<AbstractOperand*> output;
  params.input.forEach(
      [&](int32_t id) { input.push_back(operands_[id].get()); });

  params.local.forEach(
      [&](int32_t id) { local.push_back(operands_[id].get()); });
  params.output.forEach(
      [&](int32_t id) { output.push_back(operands_[id].get()); });

  spec.code = head.str();
  spec.entryPoints = std::move(kernelEntryPoints_);
  // The kernel name is per CompileState. The sequence number keeps files of
  // different queries apart.
  static std::atomic<int32_t> debugFileCounter{0};
  spec.filePath = fmt::format("/tmp/{}_{}.cu", kernelName, ++debugFileCounter);
  // Write the geneerated code to a file for debugger.
  writeDebugFile(spec);

  return ProgramKey{
      head.str(), std::move(input), std::move(local), std::move(output)};
}

bool CompileState::isWrapInParams(int32_t nthWrap, const LevelParams& params) {
  bool found = false;
  params.input.forEach(
      [&](int32_t id) { found |= operands_[id]->wrappedAt == nthWrap; });
  return found;
}

void CompileState::fillExtraWrap(OperandSet& extraWrap) {
  auto& candidate = selectedPipelines_[pipelineIdx_];
  // Loop over all operands in the pipeline. If there are wraps in the current
  // level, mark the operands not in the kernel but defined before and accessed
  // after as extr raps.
  if (candidate.steps[kernelSeq_].size() > 1) {
    // If there are multiple branches there is no cardinality change or wraps
    // from the level.
    return;
  }
  auto& box = candidate.steps[kernelSeq_][0];
  int32_t nthWrap = AbstractOperand::kNoWrap;
  for (auto& step : box.steps) {
    nthWrap = step->isWrap();
    if (nthWrap != AbstractOperand::kNoWrap) {
      break;
    }
  }
  if (nthWrap == AbstractOperand::kNoWrap) {
    return;
  }
  auto params = candidate.levelParams[kernelSeq_];
  OperandSet wraps;
  params.input.forEach([&](int32_t id) {
    auto* op = operands_[id].get();
    if (op->wrappedAt != AbstractOperand::kNoWrap) {
      wraps.add(op->wrappedAt);
    }
  });
  for (auto i = 0; i < candidate.operandFlags.size(); ++i) {
    auto& flags = candidate.operandFlags[i];
    if (flags.definedIn.empty() || params.input.contains(i)) {
      continue;
    }
    if (flags.definedIn.kernelSeq < kernelSeq_ &&
        flags.lastUse.kernelSeq > kernelSeq_ &&
        (operands_[i]->wrappedAt == AbstractOperand::kNoWrap ||
         operands_[i]->wrappedAt > nthWrap)) {
      operands_[i]->wrappedAt = nthWrap;
      // We need to add the wrap to extra wraps if no existing parameter of the
      // kernel has the wrap.
      if (!wraps.contains(nthWrap)) {
        extraWrap.add(nthWrap);
      }
    }
  }
}

namespace {
// Makes the retriable calls of 'level' share the continue label of the
// first.
void shareVarlenLabel(std::vector<KernelBox>& level) {
  int32_t label = -1;
  for (auto& box : level) {
    for (auto& instruction : box.instructions) {
      if (instruction->opCode != OpCode::kVarlen) {
        continue;
      }
      auto& varlen = instruction->as<AbstractVarlen>();
      if (label < 0) {
        label = varlen.continueLabel;
      }
      varlen.continueLabel = label;
    }
  }
  VELOX_CHECK(!level.empty());
  level[0].varlenLabel = label;
}
} // namespace

std::string CompileState::varlenPreContinueCode(const KernelBox& box) {
  // The host marks the lanes that any box turned off with kContinue, see
  // Program::canAdvance(). A box runs again only for the lanes that one of
  // its own retriable calls turned off; the row states of the calls tell
  // which. Other lanes keep their status and skip the box. The boxes of a
  // level share the lane status: a lane that another box has already turned
  // off again in this launch reads kInsufficientMemory and is still a lane
  // to retry.
  std::string retry;
  for (auto* step : box.steps) {
    if (step->kind() != StepKind::kOperand) {
      continue;
    }
    auto* op = step->as<Compute>().operand;
    if (op->varlenAllocates || op->varlenMayGiveUp) {
      retry += fmt::format(
          "{}varlenRowRetry(operands, {}, blockBase)",
          retry.empty() ? "" : " || ",
          ordinal(*op));
    }
  }
  if (retry.empty()) {
    retry = "false";
  }
  return fmt::format(
      "keepOk = laneStatus == ErrorCode::kOk ||\n"
      "        laneStatus == ErrorCode::kContinue;\n"
      "    laneStatus = (laneStatus == ErrorCode::kContinue ||\n"
      "        laneStatus == ErrorCode::kInsufficientMemory) && ({})\n"
      "      ? ErrorCode::kOk : ErrorCode::kInactive;\n"
      "    keepOk = keepOk && laneStatus != ErrorCode::kOk;\n",
      retry);
}

void CompileState::makeLevel(std::vector<KernelBox>& level) {
  int32_t kernelEntryPointCounter = 1;
  for (branchIdx_ = 0; branchIdx_ < level.size(); ++branchIdx_) {
    currentBox_ = &level[branchIdx_];
    for (stepIdx_ = 0; stepIdx_ < currentBox_->steps.size(); ++stepIdx_) {
      auto instructionUnique =
          currentBox_->steps[stepIdx_]->addInstruction(*this);
      if (instructionUnique) {
        currentBox_->instructions.push_back(std::move(instructionUnique));
        auto* instruction = currentBox_->instructions.back().get();
        instruction->reserveState(instructionStatus_);
        auto* status = instruction->mutableInstructionStatus();
        if (status) {
          allStatuses_.push_back(status);
        }
        if (instruction->opCode == OpCode::kVarlen) {
          instruction->as<AbstractVarlen>().branchIdx = branchIdx_;
        }
        auto opInst = dynamic_cast<AbstractOperator*>(instruction);
        if (opInst) {
          if (auto* agg = dynamic_cast<AbstractAggregation*>(opInst)) {
            level[0].kernelEntryPoints_[agg->continueIdx()] =
                kernelEntryPointCounter++;
          }
          if (auto* build = dynamic_cast<AbstractHashBuild*>(opInst)) {
            level[0].kernelEntryPoints_[build->continueIdx()] =
                kernelEntryPointCounter++;
          }
          AbstractState* state = opInst->state;
          state->instruction = instruction;
        }
      }
    }
  }
  shareVarlenLabel(level);
}

void CompileState::makeLevelKernel(std::vector<KernelBox>& level) {
  KernelSpec spec;
  auto& firstBox = level[0];
  makeLevelText(pipelineIdx_, kernelSeq_, spec);
  std::unique_ptr<CompiledKernel> kernel;
  {
    PrintTime t("compile");
    kernel = CompiledKernel::getKernel(spec.code, [spec]() { return spec; });
    // Sync with compilation to serialize compile order.
    auto info = kernel->info(0);
    if (FLAGS_wave_print_time) {
      t.setComment(info.toString());
    }
  }
  auto& params = currentCandidate_->levelParams[kernelSeq_];
  auto numBranches = currentCandidate_->steps[kernelSeq_].size();
  OperandSet extraWrap;
  fillExtraWrap(extraWrap);
  std::vector<std::unique_ptr<ProgramState>> states;
  params.states.forEach([&](int32_t id) {
    auto* abstractState = operatorStates_[id].get();
    auto programState = std::make_unique<ProgramState>();
    programState->stateId = abstractState->id;
    programState->isGlobal = true;
    programState->create = abstractState->instruction->stateCreateFunction();

    states.push_back(std::move(programState));
  });
  auto program = std::make_shared<Program>(
      params.input,
      params.local,
      params.output,
      extraWrap,
      numBranches,
      sharedSize_,
      operands_,
      std::move(states),
      std::move(kernel));
  for (auto& pair : firstBox.kernelEntryPoints_) {
    program->addEntryPointForSerial(pair.first, pair.second);
  }
  for (auto& box : level) {
    for (auto& i : box.instructions) {
      program->add(std::move(i));
    }
  }
  programs_.push_back(std::move(program));
}

bool emptyLevel(const std::vector<KernelBox>& level) {
  return level.empty() || level[0].steps.empty();
}

// Sets 'op's output operand ids to be the outputs generated by steps from
// 'begin' to 'end'.
void PipelineCandidate::setOutputIds(
    CompileState* state,
    WaveOperator* op,
    int32_t begin,
    int32_t end) {
  for (auto i = begin; i < end; ++i) {
    auto& params = levelParams[i];
    params.output.forEach([&](auto id) {
      op->addOutputId(id);
      auto* operand = state->operandById(id);
      operand->isStored = true;
    });
  }
}

void CompileState::setOperandByCandidate(PipelineCandidate& candidate) {
  for (auto i = 0; i < candidate.operandFlags.size() && i < operands_.size();
       ++i) {
    auto& flags = candidate.operandFlags[i];
    if (!flags.definedIn.empty() &&
        flags.wrappedAt != AbstractOperand::kNoWrap) {
      operands_[i]->wrappedAt = flags.wrappedAt;
    }
  }
}

void CompileState::generatePrograms() {
  // We can move the per-candidate Operand flags to the operands themselves.
  for (pipelineIdx_ = 0; pipelineIdx_ < selectedPipelines_.size();
       ++pipelineIdx_) {
    setOperandByCandidate(selectedPipelines_[pipelineIdx_]);
  }
  for (pipelineIdx_ = 0; pipelineIdx_ < selectedPipelines_.size();
       ++pipelineIdx_) {
    currentCandidate_ = &selectedPipelines_[pipelineIdx_];
    auto& firstStep = currentCandidate_->steps[0][0].steps.front();
    int32_t start = 0;
    auto firstOperatorIdx = operators_.size();
    if (firstStep->kind() == StepKind::kTableScan) {
      auto& scanStep = firstStep->as<TableScanStep>();
      operators_.push_back(
          std::make_unique<TableScan>(
              *this,
              operators_.size(),
              *scanStep.node,
              std::move(scanStep.defines)));
      start = 1;
    }
    instructionStatus_ = InstructionStatus();
    // The error status is first after the BlockStatus array.
    instructionStatus_.gridState = sizeof(KernelError);
    if (firstStep->kind() == StepKind::kValues) {
      operators_.push_back(
          std::make_unique<Values>(*this, *firstStep->as<ValuesStep>().node));
      start = 1;
    }

    if (start == 1) {
      currentCandidate_->setOutputIds(this, operators_[0].get(), 0, 1);
    }
    for (kernelSeq_ = start; kernelSeq_ < currentCandidate_->steps.size();
         ++kernelSeq_) {
      if (emptyLevel(currentCandidate_->steps[kernelSeq_])) {
        continue;
      }
      makeLevel(currentCandidate_->steps[kernelSeq_]);
    }

    instructionStatus_.gridStateSize = instructionStatus_.gridState;
    for (auto* status : allStatuses_) {
      status->gridStateSize = instructionStatus_.gridState;
    }
    programs_.clear();
    for (kernelSeq_ = start; kernelSeq_ < currentCandidate_->steps.size();
         ++kernelSeq_) {
      if (emptyLevel(currentCandidate_->steps[kernelSeq_])) {
        continue;
      }
      makeLevelKernel(currentCandidate_->steps[kernelSeq_]);
    }

    std::vector<std::vector<ProgramPtr>> levels;
    for (auto& program : programs_) {
      levels.emplace_back();
      levels.back().push_back(std::move(program));
    }
    if (!levels.empty()) {
      operators_.push_back(
          std::make_unique<Project>(
              *this,
              selectedPipelines_[pipelineIdx_].outputType,
              std::move(levels)));
      currentCandidate_->setOutputIds(
          this,
          operators_.back().get(),
          start,
          currentCandidate_->steps.size());
    }
    operators_.at(firstOperatorIdx)->setInstructionStatus(instructionStatus_);
  }
}

} // namespace facebook::velox::wave
