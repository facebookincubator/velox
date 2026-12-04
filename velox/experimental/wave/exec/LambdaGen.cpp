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

#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/expression/ConstantExpr.h"
#include "velox/expression/FieldReference.h"
#include "velox/expression/LambdaExpr.h"
#include "velox/expression/SwitchExpr.h"

/// Code generation for lambdas. The body of a lambda becomes a device
/// functor that evaluates the body for one element:
///
///   struct Lambda1 {
///     static constexpr int64_t kCost = 2;
///     int64_t c0; bool c0Null;  // Captured columns.
///     __device__ int8_t operator()(int64_t p0, bool p0Null, int64_t& result,
///         int32_t& error) const;
///   };
///
/// The call returns kLambdaNotNull, kLambdaNull or kLambdaError with the
/// message code in 'error'. Functions with lambda arguments are templates
/// over the functor type, see VarlenFunctions.cuh. The same functor serves the
/// thread kernel and the kernel for rows given up on.
///
/// A call in the body that allocates gets its own allocator, owned by the
/// result vector of the function with the lambda. The allocators of a
/// functor's call sites are chained by VarlenAllocator::body, and the functor
/// has the first in 'allocators'. A nested lambda's call sites follow the
/// sites of the body that contains it. If an allocation fails, the call's
/// value is null for the rest of the body and the functor returns
/// kLambdaNoSpace. The function with the lambda then fails the row with
/// kInsufficientMemory, and the row is computed again after the allocators
/// grow. Expressions have no side effects other than allocation, so running
/// the row again gives the same result.
namespace facebook::velox::wave {
namespace {

using exec::Expr;

int32_t exprCost(const Expr& expr) {
  if (dynamic_cast<const exec::FieldReference*>(&expr) ||
      dynamic_cast<const exec::ConstantExpr*>(&expr)) {
    return 0;
  }
  int32_t cost = 1;
  for (auto& input : expr.inputs()) {
    cost += exprCost(*input);
  }
  return cost;
}

// Generates the body of a lambda functor. Each expression of the body is a
// node n with the variables s<n> (outcome), v<n> (value) and e<n> (message
// code of an error).
class LambdaBodyGen {
 public:
  LambdaBodyGen(CompileState& state, const exec::LambdaExpr& lambda)
      : state_(state) {
    const auto& signature = *lambda.signature();
    for (auto i = 0; i < signature.size(); ++i) {
      parameters_[signature.nameOf(i)] = i;
    }
    const auto& captures = lambda.captures();
    for (auto i = 0; i < captures.size(); ++i) {
      captures_[captures[i]->name()] = i;
    }
  }

  // Emits the code of 'expr'. Returns its node.
  int32_t emit(const Expr& expr) {
    if (auto* field = dynamic_cast<const exec::FieldReference*>(&expr)) {
      return emitField(*field);
    }
    if (auto* constant = dynamic_cast<const exec::ConstantExpr*>(&expr)) {
      return emitConstant(*constant);
    }
    VELOX_CHECK(
        !dynamic_cast<const exec::LambdaExpr*>(&expr),
        "A lambda must be a function argument: {}",
        expr.toString());
    if (expr.isSpecialForm()) {
      if (expr.isTry()) {
        return emitTry(expr);
      }
      if (dynamic_cast<const exec::SwitchExpr*>(&expr)) {
        return emitSwitch(expr);
      }
      if (expr.isAnd() || expr.isOr()) {
        return emitConjunct(expr, expr.isAnd());
      }
      if (expr.name() == "coalesce") {
        return emitCoalesce(expr);
      }
      VELOX_UNSUPPORTED(
          "No special form in a lambda in Wave: {}", expr.toString());
    }
    return emitCall(expr);
  }

  std::stringstream& out() {
    return out_;
  }

  std::vector<LambdaAllocation>& allocations() {
    return allocations_;
  }

 private:
  int32_t declare(const Type& type) {
    const auto n = ++counter_;
    out_ << fmt::format(
        "int8_t s{}; {} v{}{{}}; int32_t e{} = 0;\n",
        n,
        cudaTypeName(type),
        n,
        n);
    return n;
  }

  // Sets node 'to' to node 'from'.
  void assign(int32_t to, int32_t from) {
    out_ << fmt::format(
        "s{} = s{}; v{} = v{}; e{} = e{};\n", to, from, to, from, to, from);
  }

  void setError(int32_t to, int32_t from) {
    out_ << fmt::format("s{} = kLambdaError; e{} = e{};\n", to, to, from);
  }

  int32_t emitField(const exec::FieldReference& field) {
    VELOX_CHECK(
        field.inputs().empty(),
        "No struct field access in a lambda in Wave: {}",
        field.toString());
    std::string name;
    if (auto it = parameters_.find(field.name()); it != parameters_.end()) {
      name = fmt::format("p{}", it->second);
    } else if (auto it2 = captures_.find(field.name());
               it2 != captures_.end()) {
      name = fmt::format("c{}", it2->second);
    } else {
      VELOX_FAIL("Unknown field in lambda: {}", field.name());
    }
    const auto n = declare(*field.type());
    out_ << fmt::format(
        "s{} = {}Null ? kLambdaNull : kLambdaNotNull; v{} = {};\n",
        n,
        name,
        n,
        name);
    return n;
  }

  int32_t emitConstant(const exec::ConstantExpr& constant) {
    const auto n = declare(*constant.type());
    if (constant.value()->isNullAt(0)) {
      out_ << fmt::format("s{} = kLambdaNull;\n", n);
      return n;
    }
    auto* op = state_.newOperand(constant.type(), constant.toString());
    op->constant = constant.value();
    out_ << fmt::format(
        "s{} = kLambdaNotNull; v{} = {};\n", n, n, state_.literalText(*op));
    return n;
  }

  int32_t emitTry(const Expr& expr) {
    const auto input = emit(*expr.inputs()[0]);
    const auto n = declare(*expr.type());
    out_ << fmt::format(
        "s{} = s{} == kLambdaError ? kLambdaNull : s{}; v{} = v{};\n",
        n,
        input,
        input,
        n,
        input);
    return n;
  }

  // IF and SWITCH: conditions in order, an error in a condition is the
  // result.
  int32_t emitSwitch(const Expr& expr) {
    const auto n = declare(*expr.type());
    emitCases(expr.inputs(), 0, n);
    return n;
  }

  void emitCases(
      const std::vector<exec::ExprPtr>& inputs,
      int32_t first,
      int32_t n) {
    if (first == inputs.size()) {
      out_ << fmt::format("s{} = kLambdaNull;\n", n);
      return;
    }
    out_ << "{\n";
    if (first == inputs.size() - 1) {
      assign(n, emit(*inputs[first]));
      out_ << "}\n";
      return;
    }
    const auto condition = emit(*inputs[first]);
    out_ << fmt::format("if (s{} == kLambdaError) {{\n", condition);
    setError(n, condition);
    out_ << fmt::format(
        "}} else if (s{} == kLambdaNotNull && v{}) {{\n", condition, condition);
    assign(n, emit(*inputs[first + 1]));
    out_ << "} else {\n";
    emitCases(inputs, first + 2, n);
    out_ << "}\n}\n";
  }

  // AND: false if an input is false, else an error if an input has one,
  // else null if an input is null. OR is the same with true.
  int32_t emitConjunct(const Expr& expr, bool isAnd) {
    std::vector<int32_t> inputs;
    for (auto& input : expr.inputs()) {
      inputs.push_back(emit(*input));
    }
    const auto n = declare(*expr.type());
    std::string decided;
    for (auto input : inputs) {
      decided += fmt::format(
          "{}(s{} == kLambdaNotNull && {}v{})",
          decided.empty() ? "" : " || ",
          input,
          isAnd ? "!" : "",
          input);
    }
    out_ << fmt::format(
        "if ({}) {{ s{} = kLambdaNotNull; v{} = {}; }}\n",
        decided,
        n,
        n,
        isAnd ? "false" : "true");
    for (auto input : inputs) {
      out_ << fmt::format("else if (s{} == kLambdaError) {{ ", input);
      setError(n, input);
      out_ << "}\n";
    }
    std::string anyNull;
    for (auto input : inputs) {
      anyNull += fmt::format(
          "{}s{} == kLambdaNull", anyNull.empty() ? "" : " || ", input);
    }
    out_ << fmt::format(
        "else if ({}) {{ s{} = kLambdaNull; }}\n"
        "else {{ s{} = kLambdaNotNull; v{} = {}; }}\n",
        anyNull,
        n,
        n,
        n,
        isAnd ? "true" : "false");
    return n;
  }

  // The first input that is not null. An error before it is the result.
  int32_t emitCoalesce(const Expr& expr) {
    const auto n = declare(*expr.type());
    out_ << fmt::format("s{} = kLambdaNull;\n", n);
    for (auto& input : expr.inputs()) {
      out_ << fmt::format("if (s{} == kLambdaNull) {{\n", n);
      assign(n, emit(*input));
    }
    for (auto i = 0; i < expr.inputs().size(); ++i) {
      out_ << "}\n";
    }
    return n;
  }

  // Returns an instance of the functor of 'lambda', a lambda in the body. Its
  // captures are parameters or captures of this lambda.
  std::string nestedLambda(const exec::LambdaExpr& lambda) {
    auto name = state_.lambdaFunctor(lambda);
    std::string captures;
    for (auto& capture : lambda.captures()) {
      std::string value;
      if (auto it = parameters_.find(capture->name());
          it != parameters_.end()) {
        value = fmt::format("p{}", it->second);
      } else if (auto it2 = captures_.find(capture->name());
                 it2 != captures_.end()) {
        value = fmt::format("c{}", it2->second);
      } else {
        VELOX_FAIL("Unknown capture in nested lambda: {}", capture->name());
      }
      captures += fmt::format(
          "{}{}, {}Null", captures.empty() ? "" : ", ", value, value);
    }
    const auto& nested = state_.functorAllocations(name);
    if (!nested.empty()) {
      captures += fmt::format(
          "{}bodyAllocator(allocators, {})",
          captures.empty() ? "" : ", ",
          allocations_.size());
      allocations_.insert(allocations_.end(), nested.begin(), nested.end());
    }
    return fmt::format("{}{{{}}}", name, captures);
  }

  // A function call. A null argument makes the result null, else an error
  // in an argument is the result. For a function that Velox does not mark
  // default null, an error comes before a null. Lambda arguments run on this
  // thread, see nestedLambda().
  int32_t emitCall(const Expr& expr) {
    auto metadata = waveRegistry().metadata(FunctionKey(expr.name(), [&]() {
      std::vector<TypePtr> types;
      for (auto& input : expr.inputs()) {
        types.push_back(input->type());
      }
      return types;
    }()));
    // Node of each argument, -1 for a lambda, which has its text in
    // 'lambdas'.
    std::vector<int32_t> args;
    std::vector<std::string> lambdas(expr.inputs().size());
    std::vector<TypePtr> types;
    for (auto i = 0; i < expr.inputs().size(); ++i) {
      auto& input = expr.inputs()[i];
      types.push_back(input->type());
      if (auto* lambda = dynamic_cast<const exec::LambdaExpr*>(input.get())) {
        lambdas[i] = nestedLambda(*lambda);
        args.push_back(-1);
        continue;
      }
      args.push_back(emit(*input));
    }
    state_.functionReferenced(expr.name(), types, expr.type());
    auto isNullable = [&](int32_t i) {
      return std::find(
                 metadata.nullableArguments.begin(),
                 metadata.nullableArguments.end(),
                 i) != metadata.nullableArguments.end();
    };
    const auto n = declare(*expr.type());
    std::string anyNull;
    std::string errors;
    for (auto i = 0; i < args.size(); ++i) {
      if (args[i] < 0) {
        continue;
      }
      if (!isNullable(i)) {
        anyNull += fmt::format(
            "{}s{} == kLambdaNull", anyNull.empty() ? "" : " || ", args[i]);
      }
      errors += fmt::format(
          "if (s{} == kLambdaError) {{ s{} = kLambdaError; e{} = e{}; }}\nelse ",
          args[i],
          n,
          n,
          args[i]);
    }
    const auto nullText = anyNull.empty()
        ? std::string()
        : fmt::format("if ({}) {{ s{} = kLambdaNull; }}\nelse ", anyNull, n);
    if (expr.vectorFunctionMetadata().defaultNullBehavior) {
      out_ << nullText << errors;
    } else {
      out_ << errors << nullText;
    }
    out_ << fmt::format("{{\nErrorCode st{} = ErrorCode::kOk;\n", n);
    std::string call = metadata.mayReturnNull
        ? fmt::format("bool notNull{} = {}(", n, expr.name())
        : fmt::format("v{} = {}(", n, expr.name());
    bool first = true;
    auto separator = [&]() {
      if (!first) {
        call += ", ";
      }
      first = false;
    };
    if (metadata.allocates || metadata.mayGiveUp) {
      // The body runs on one thread for one element, so a function on a
      // nested array does not give up.
      std::string allocator = "nullptr";
      if (metadata.allocates) {
        allocator =
            fmt::format("bodyAllocator(allocators, {})", allocations_.size());
        allocations_.push_back(
            {expr.type(), metadata.allocationLevels, metadata.unitsPerRow});
      }
      out_ << fmt::format(
          "VarlenContext context{}{{nullptr, 0, 0x7fffffff, &st{}, false, "
          "{}}};\n",
          n,
          n,
          allocator);
      separator();
      call += fmt::format("context{}", n);
    }
    if (metadata.maySetShared || metadata.maySetStatus) {
      separator();
      call += fmt::format("nullptr, st{}, &e{}, 0, 0", n, n);
    }
    for (auto i = 0; i < args.size(); ++i) {
      separator();
      if (args[i] < 0) {
        call += lambdas[i];
      } else if (isNullable(i)) {
        call += fmt::format("v{}, s{} == kLambdaNull", args[i], args[i]);
      } else {
        call += fmt::format("v{}", args[i]);
      }
    }
    if (metadata.mayReturnNull) {
      separator();
      call += fmt::format("v{}", n);
    }
    out_ << call << ");\n";
    const auto outcome = fmt::format(
        "st{} == ErrorCode::kError ? kLambdaError : {}",
        n,
        metadata.mayReturnNull
            ? fmt::format("notNull{} ? kLambdaNotNull : kLambdaNull", n)
            : std::string("kLambdaNotNull"));
    if (allocations_.empty()) {
      out_ << fmt::format("s{} = {};\n}}\n", n, outcome);
    } else {
      // A call with a lambda argument fails like an allocating call if its
      // lambda did not get space.
      out_ << fmt::format(
          "if (st{} == ErrorCode::kInsufficientMemory) {{\n"
          "  noSpace = true;\n"
          "  s{} = kLambdaNull;\n"
          "}} else {{\n"
          "  s{} = {};\n"
          "}}\n}}\n",
          n,
          n,
          n,
          outcome);
    }
    return n;
  }

  CompileState& state_;
  folly::F14FastMap<std::string, int32_t> parameters_;
  folly::F14FastMap<std::string, int32_t> captures_;
  std::stringstream out_;
  int32_t counter_{0};
  std::vector<LambdaAllocation> allocations_;
};

} // namespace

int32_t lambdaCost(const exec::LambdaExpr& lambda) {
  return std::max(1, exprCost(*lambda.body()));
}

std::string CompileState::lambdaFunctor(const exec::LambdaExpr& lambda) {
  if (auto it = lambdaFunctors_.find(&lambda); it != lambdaFunctors_.end()) {
    return it->second;
  }
  auto name = fmt::format("Lambda{}", ++lambdaCounter_);
  LambdaBodyGen gen(*this, lambda);
  const auto result = gen.emit(*lambda.body());
  // The body may add function definitions to 'inlines_', so the functor
  // comes after them.
  inlines_ << "struct " << name << " {\n"
           << fmt::format(
                  "  using Result = {};\n"
                  "  static constexpr int64_t kCost = {};\n",
                  cudaTypeName(*lambda.body()->type()),
                  lambdaCost(lambda));
  for (auto& capture : lambda.captures()) {
    const auto i = &capture - lambda.captures().data();
    inlines_ << fmt::format(
        "  {} c{}; bool c{}Null;\n", cudaTypeName(*capture->type()), i, i);
  }
  const bool allocates = !gen.allocations().empty();
  if (allocates) {
    inlines_ << "  VarlenAllocator* allocators;\n";
  }
  inlines_ << "  __device__ int8_t operator()(";
  const auto& signature = *lambda.signature();
  for (auto i = 0; i < signature.size(); ++i) {
    inlines_ << fmt::format(
        "{} p{}, bool p{}Null, ", cudaTypeName(*signature.childAt(i)), i, i);
  }
  inlines_ << cudaTypeName(*lambda.body()->type())
           << "& result, int32_t& error) const {\n"
           << (allocates ? "bool noSpace = false;\n" : "") << gen.out().str()
           << (allocates ? "if (noSpace) { return kLambdaNoSpace; }\n" : "")
           << fmt::format(
                  "result = v{}; error = e{}; return s{};\n",
                  result,
                  result,
                  result)
           << "  }\n};\n";
  lambdaFunctors_[&lambda] = name;
  functorAllocations_[name] = std::move(gen.allocations());
  return name;
}

const std::vector<LambdaAllocation>& CompileState::functorAllocations(
    const std::string& functor) const {
  static const std::vector<LambdaAllocation> kNoAllocations;
  auto it = functorAllocations_.find(functor);
  return it == functorAllocations_.end() ? kNoAllocations : it->second;
}

void CompileState::setLambdaAllocations(AbstractOperand& op) {
  op.lambdaAllocations.clear();
  for (auto& lambda : op.lambdas) {
    const auto& allocations = functorAllocations(lambdaFunctor(*lambda.lambda));
    op.lambdaAllocations.insert(
        op.lambdaAllocations.end(), allocations.begin(), allocations.end());
  }
  VELOX_CHECK_EQ(
      op.lambdaAllocates,
      !op.lambdaAllocations.empty(),
      "Planned and generated allocations in lambdas differ: {}",
      op.toString());
}

bool isNullableArgument(
    const FunctionMetadata& metadata,
    const std::vector<LambdaArg>& lambdas,
    int32_t inputIdx) {
  if (metadata.nullableArguments.empty() ||
      (!lambdas.empty() && inputIdx >= lambdas[0].firstCapture)) {
    return false;
  }
  // The position in the arguments counts the lambdas before.
  auto position = inputIdx;
  for (auto& lambda : lambdas) {
    if (lambda.argIdx <= position) {
      ++position;
    }
  }
  return std::find(
             metadata.nullableArguments.begin(),
             metadata.nullableArguments.end(),
             position) != metadata.nullableArguments.end();
}

void CompileState::loadNullableInputs(
    const AbstractOperand& op,
    const FunctionMetadata& metadata) {
  for (auto i = 0; i < op.inputs.size(); ++i) {
    auto* input = op.inputs[i];
    const bool isCapture =
        !op.lambdas.empty() && i >= op.lambdas[0].firstCapture;
    if (input->constant || input->inRegister ||
        !(isCapture || isNullableArgument(metadata, op.lambdas, i))) {
      continue;
    }
    const auto ord = declareVariable(*input);
    generated_ << fmt::format(
        "loadValueOrNull<{}>(operands, {}, blockBase, r{}, nulls{});\n",
        mayWrap(flags(*input).wrappedAt),
        ord,
        ord,
        ord / 32);
    // Not marked in register: the call may be skipped for the row, e.g.
    // for a null argument, and a later use loads the input again.
  }
}

std::string CompileState::valueAndNull(
    const AbstractOperand& op,
    const std::string& row) {
  if (op.literalNull) {
    return "{}, true";
  }
  if (op.constant) {
    return literalText(op) + ", false";
  }
  const auto ord = ordinal(op);
  if (!row.empty()) {
    return fmt::format(
        "loadRow<{}>(operands, {}, {}), loadRowNull(operands, {}, {})",
        cudaTypeName(*op.type),
        ord,
        row,
        ord,
        row);
  }
  return fmt::format(
      "r{}, {}",
      ord,
      op.notNull
          ? std::string("false")
          : fmt::format("isRegisterNull(nulls{}, {})", ord / 32, ord & 31));
}

std::string CompileState::lambdaInstance(
    const AbstractOperand& op,
    const LambdaArg& lambda,
    const std::string& row) {
  auto name = lambdaFunctor(*lambda.lambda);
  std::string captures;
  for (auto i = 0; i < lambda.numCaptures; ++i) {
    if (!captures.empty()) {
      captures += ", ";
    }
    captures += valueAndNull(*op.inputs[lambda.firstCapture + i], row);
  }
  if (!functorAllocations(name).empty()) {
    // The sites of the lambdas before this one come first.
    int32_t first = 0;
    for (auto& other : op.lambdas) {
      if (other.lambda == lambda.lambda) {
        break;
      }
      first += static_cast<int32_t>(
          functorAllocations(lambdaFunctor(*other.lambda)).size());
    }
    captures += fmt::format(
        "{}bodyAllocator(operands[{}]->varlen->body, {})",
        captures.empty() ? "" : ", ",
        ordinal(op),
        first);
  }
  return fmt::format("{}{{{}}}", name, captures);
}

} // namespace facebook::velox::wave
