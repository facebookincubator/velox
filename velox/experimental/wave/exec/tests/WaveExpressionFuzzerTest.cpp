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

#include <cuda_runtime.h> // @manual
#include <folly/ScopeGuard.h>
#include <gflags/gflags.h>
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/expression/fuzzer/ExpressionFuzzer.h"
#include "velox/expression/fuzzer/SpecialFormSignatureGenerator.h"
#include "velox/functions/FunctionRegistry.h"

DEFINE_int64(
    wave_expression_fuzzer_seed,
    1,
    "Seed of the first iteration. Iteration i uses seed + i");
DEFINE_int32(
    wave_expression_fuzzer_iterations,
    30,
    "Number of expression sets to generate and compare with Velox on CPU");
DEFINE_int32(wave_expression_fuzzer_rows, 1'000, "Rows of input per iteration");

DECLARE_int32(wave_varlen_units_per_row);
DECLARE_int32(wave_thread_max_elements);

namespace facebook::velox::wave {
namespace {

using namespace facebook::velox::exec::test;

// Returns the signature text of 'type', e.g. array(bigint).
std::string signatureText(const Type& type) {
  switch (type.kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::ARRAY:
      return fmt::format("array({})", signatureText(*type.childAt(0)));
    case TypeKind::MAP:
      return fmt::format(
          "map({},{})",
          signatureText(*type.childAt(0)),
          signatureText(*type.childAt(1)));
    case TypeKind::ROW: {
      std::string fields;
      for (auto i = 0; i < type.size(); ++i) {
        fields += (i == 0 ? "" : ",") + signatureText(*type.childAt(i));
      }
      return fmt::format("row({})", fields);
    }
    default: {
      auto name = type.toString();
      std::transform(name.begin(), name.end(), name.begin(), ::tolower);
      return name;
    }
  }
}

bool isWaveType(const Type& type) {
  switch (type.kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
      // Not a custom type like DATE or JSON.
      return type.toString() == TypeKindName::toName(type.kind());
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
    case TypeKind::FUNCTION:
      for (auto i = 0; i < type.size(); ++i) {
        if (!isWaveType(*type.childAt(i))) {
          return false;
        }
      }
      return true;
    default:
      return false;
  }
}

// The special forms that the fuzzer generates for Wave.
constexpr const char* kConditionals = "if,switch,and,or,coalesce";

bool isConditional(const std::string& name) {
  return name == "if" || name == "switch" || name == "and" || name == "or" ||
      name == "coalesce";
}

bool hasConditional(const core::TypedExprPtr& expr) {
  if (auto call = std::dynamic_pointer_cast<const core::CallTypedExpr>(expr);
      call && isConditional(call->name())) {
    return true;
  }
  if (auto lambda =
          std::dynamic_pointer_cast<const core::LambdaTypedExpr>(expr)) {
    return hasConditional(lambda->body());
  }
  for (const auto& input : expr->inputs()) {
    if (hasConditional(input)) {
      return true;
    }
  }
  return false;
}

// True if Wave runs 'body' in a lambda: calls of Wave functions, also with
// lambdas, scalar constants and fields.
bool isWaveLambdaBody(const core::TypedExprPtr& body) {
  if (auto lambda =
          std::dynamic_pointer_cast<const core::LambdaTypedExpr>(body)) {
    return isWaveLambdaBody(lambda->body());
  }
  if (auto constant =
          std::dynamic_pointer_cast<const core::ConstantTypedExpr>(body)) {
    return constant->type()->isPrimitiveType();
  }
  if (std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(body)) {
    return body->inputs().empty();
  }
  auto call = std::dynamic_pointer_cast<const core::CallTypedExpr>(body);
  if (!call) {
    return false;
  }
  std::vector<TypePtr> types;
  for (const auto& input : call->inputs()) {
    if (!isWaveLambdaBody(input)) {
      return false;
    }
    types.push_back(input->type());
  }
  if (isConditional(call->name())) {
    return true;
  }
  auto* metadata = waveRegistry().tryMetadata(FunctionKey(call->name(), types));
  return metadata != nullptr;
}

bool hasLambda(const core::TypedExprPtr& expr) {
  if (std::dynamic_pointer_cast<const core::LambdaTypedExpr>(expr)) {
    return true;
  }
  for (const auto& input : expr->inputs()) {
    if (hasLambda(input)) {
      return true;
    }
  }
  return false;
}

// True if all types in 'expr' are supported by Wave.
bool hasWaveTypes(const core::TypedExprPtr& expr) {
  if (!isWaveType(*expr->type())) {
    return false;
  }
  if (auto lambda =
          std::dynamic_pointer_cast<const core::LambdaTypedExpr>(expr)) {
    return isWaveLambdaBody(lambda->body());
  }
  for (const auto& input : expr->inputs()) {
    if (!hasWaveTypes(input)) {
      return false;
    }
  }
  return true;
}

class WaveExpressionFuzzerTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    registerWave();
  }

  // Signatures of the functions registered for Wave. Registrations by exact
  // argument types get the return type that Velox resolves for them. concat
  // is registered for up to many arguments because Velox flattens nested
  // concats. Only the narrow ones are generated, so that concat is not picked
  // more often than other functions.
  FunctionSignatureMap waveSignatures() {
    constexpr int32_t kMaxConcatArgs = 4;
    FunctionSignatureMap signatures;
    for (const auto& key : waveRegistry().exactKeys()) {
      if (key.name == "concat" && key.types.size() > kMaxConcatArgs) {
        continue;
      }
      auto returnType = resolveFunction(key.name, key.types);
      if (!returnType) {
        continue;
      }
      exec::FunctionSignatureBuilder builder;
      builder.returnType(signatureText(*returnType));
      for (const auto& type : key.types) {
        builder.argumentType(signatureText(*type));
      }
      ownedSignatures_.push_back(builder.build());
      signatures[key.name].push_back(ownedSignatures_.back().get());
    }
    for (const auto& [name, signature] : waveRegistry().genericSignatures()) {
      if (name == "concat" &&
          signature->argumentTypes().size() > kMaxConcatArgs) {
        continue;
      }
      signatures[name].push_back(signature.get());
    }
    fuzzer::SpecialFormSignatureGenerator().appendSpecialForms(
        signatures, kConditionals);
    return signatures;
  }

  // Replaces constants that are not scalars with new input columns. Wave
  // inlines only scalar constants.
  core::TypedExprPtr complexConstantsToColumns(
      const core::TypedExprPtr& expr,
      std::vector<std::string>& names,
      std::vector<TypePtr>& types) {
    if (auto constant =
            std::dynamic_pointer_cast<const core::ConstantTypedExpr>(expr)) {
      if (constant->type()->isPrimitiveType()) {
        return expr;
      }
      names.push_back(fmt::format("k{}", names.size()));
      types.push_back(constant->type());
      return std::make_shared<core::FieldAccessTypedExpr>(
          constant->type(), names.back());
    }
    std::vector<core::TypedExprPtr> inputs;
    for (const auto& input : expr->inputs()) {
      inputs.push_back(complexConstantsToColumns(input, names, types));
    }
    return expr->withInputs(std::move(inputs));
  }

  // Runs 'plan' on CPU. Returns the message of a user error, or nullopt and
  // sets 'result'.
  std::optional<std::string> runOnCpu(
      const core::PlanNodePtr& plan,
      RowVectorPtr& result) {
    auto saved = std::move(exec::DriverFactory::adapters);
    exec::DriverFactory::adapters.clear();
    auto guard = folly::makeGuard(
        [&]() { exec::DriverFactory::adapters = std::move(saved); });
    return run(plan, result);
  }

  std::optional<std::string> run(
      const core::PlanNodePtr& plan,
      RowVectorPtr& result) {
    try {
      result = AssertQueryBuilder(plan).copyResults(pool());
      return std::nullopt;
    } catch (const VeloxUserError& error) {
      return error.message();
    } catch (const VeloxRuntimeError& error) {
      return "runtime error: " + error.message() + " at " + error.file() + ":" +
          std::to_string(error.line());
    }
  }

  // Generates expressions and input for 'seed'. Returns false if no
  // expression set with only Wave types was generated.
  bool generate(
      int64_t seed,
      std::vector<core::TypedExprPtr>& expressions,
      RowVectorPtr& input) {
    VectorFuzzer::Options vectorOptions;
    vectorOptions.vectorSize = FLAGS_wave_expression_fuzzer_rows;
    vectorOptions.nullRatio = 0.1;
    vectorOptions.containerLength = 6;
    vectorOptions.containerVariableLength = true;
    vectorOptions.stringLength = 20;
    vectorOptions.stringVariableLength = true;
    vectorOptions.complexElementsMaxSize = 20'000;
    vectorOptions.normalizeMapKeys = true;
    auto vectorFuzzer =
        std::make_shared<VectorFuzzer>(vectorOptions, pool(), seed);
    fuzzer::ExpressionFuzzer::Options options;
    options.enableComplexTypes = true;
    options.enableColumnReuse = true;
    options.enableExpressionReuse = true;
    options.maxLevelOfNesting = 4;
    options.nullRatio = 0.1;
    fuzzer::ExpressionFuzzer expressionFuzzer(
        waveSignatures(), seed, vectorFuzzer, options);
    constexpr int32_t kMaxAttempts = 20;
    for (auto attempt = 0; attempt < kMaxAttempts; ++attempt) {
      auto data = expressionFuzzer.fuzzExpressions(3);
      if (!isWaveType(*data.inputType)) {
        continue;
      }
      bool supported = true;
      for (const auto& expression : data.expressions) {
        supported = supported && hasWaveTypes(expression);
      }
      if (!supported) {
        continue;
      }
      auto names = data.inputType->names();
      auto types = data.inputType->children();
      expressions.clear();
      for (const auto& expression : data.expressions) {
        auto rewritten = complexConstantsToColumns(expression, names, types);
        // Every third expression is under TRY.
        if (expressions.size() % 3 == 1) {
          rewritten = std::make_shared<core::CallTypedExpr>(
              rewritten->type(),
              std::vector<core::TypedExprPtr>{rewritten},
              "try");
        }
        expressions.push_back(rewritten);
      }
      input = vectorFuzzer->fuzzInputFlatRow(
          ROW(std::move(names), std::move(types)));
      return true;
    }
    return false;
  }

  // Returns the expressions of 'expressions' that differ between Wave and
  // CPU when projected alone.
  std::string differingExpressions(
      const RowVectorPtr& input,
      const std::vector<core::TypedExprPtr>& expressions) {
    std::string result;
    for (const auto& expression : expressions) {
      auto plan = PlanBuilder()
                      .values({input})
                      .projectExpressions({expression})
                      .planNode();
      RowVectorPtr expected;
      RowVectorPtr actual;
      const auto cpuError = runOnCpu(plan, expected);
      const auto waveError = run(plan, actual);
      if (cpuError.has_value() != waveError.has_value()) {
        result += fmt::format(
            "  {}: CPU {}, Wave {}\n",
            expression->toString(),
            cpuError.value_or("ok"),
            waveError.value_or("ok"));
      } else if (
          !cpuError.has_value() && !assertEqualResults({expected}, {actual})) {
        result += fmt::format("  {}: results differ\n", expression->toString());
      }
    }
    return result;
  }

  std::vector<exec::FunctionSignaturePtr> ownedSignatures_;
};

// Compares Wave with Velox on CPU for random expressions of the functions
// registered for Wave. Both must fail or both must give the same result.
// Small allocations and a low give up threshold make rows retry and go to the
// kernels for rows given up on.
TEST_F(WaveExpressionFuzzerTest, compareWithCpu) {
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 2;
  FLAGS_wave_thread_max_elements = 8;
  int32_t numCompared = 0;
  int32_t numBothFailed = 0;
  int32_t numWithLambdas = 0;
  int32_t numWithConditionals = 0;
  for (auto iteration = 0; iteration < FLAGS_wave_expression_fuzzer_iterations;
       ++iteration) {
    const auto seed = FLAGS_wave_expression_fuzzer_seed + iteration;
    std::vector<core::TypedExprPtr> expressions;
    RowVectorPtr input;
    if (!generate(seed, expressions, input)) {
      continue;
    }
    std::string description =
        fmt::format("seed {}, input {}:\n", seed, input->type()->toString());
    for (const auto& expression : expressions) {
      description += "  " + expression->toString() + "\n";
    }
    SCOPED_TRACE(description);
    numWithLambdas += std::any_of(
        expressions.begin(), expressions.end(), [](const auto& expression) {
          return hasLambda(expression);
        });
    numWithConditionals += std::any_of(
        expressions.begin(), expressions.end(), [](const auto& expression) {
          return hasConditional(expression);
        });
    auto plan = PlanBuilder()
                    .values({input})
                    .projectExpressions(expressions)
                    .planNode();
    RowVectorPtr expected;
    RowVectorPtr actual;
    const auto cpuError = runOnCpu(plan, expected);
    const auto waveError = run(plan, actual);
    if (cpuError.has_value() != waveError.has_value() ||
        (!cpuError.has_value() && !assertEqualResults({expected}, {actual}))) {
      FAIL() << "Wave and CPU differ"
             << (cpuError.has_value() ? ". Only CPU failed: " + *cpuError : "")
             << (waveError.has_value() ? ". Only Wave failed: " + *waveError
                                       : "")
             << "\nAlone, these differ:\n"
             << differingExpressions(input, expressions);
    }
    if (cpuError.has_value()) {
      ++numBothFailed;
      continue;
    }
    ++numCompared;
  }
  LOG(INFO) << numCompared << " expression sets gave the same result, "
            << numBothFailed << " failed on CPU and Wave, " << numWithLambdas
            << " had lambdas, " << numWithConditionals << " had conditionals";
}

} // namespace
} // namespace facebook::velox::wave
