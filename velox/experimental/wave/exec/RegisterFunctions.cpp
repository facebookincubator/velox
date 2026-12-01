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
#include "velox/experimental/wave/exec/WaveRegistry.h"

namespace facebook::velox::wave {
namespace {
const std::vector<TypePtr>& integralTypes() {
  static const std::vector<TypePtr> types = {
      TINYINT(), SMALLINT(), INTEGER(), BIGINT()};
  return types;
}

const std::vector<TypePtr>& floatingPointTypes() {
  static const std::vector<TypePtr> types = {REAL(), DOUBLE()};
  return types;
}

const std::vector<TypePtr>& numericTypes() {
  static const std::vector<TypePtr> types = {
      TINYINT(), SMALLINT(), INTEGER(), BIGINT(), REAL(), DOUBLE()};
  return types;
}

// Registers 'text' for two arguments of each of 'types'.
void registerBinary(
    const std::string& name,
    const std::vector<TypePtr>& types,
    FunctionMetadata metadata,
    const std::string& text) {
  for (const auto& type : types) {
    waveRegistry().registerFunction(
        FunctionKey(name, {type, type}), metadata, "", text);
  }
}

constexpr const char* kStringFunctionsInclude =
    "#include \"velox/experimental/wave/common/StringFunctions.h\"";

void registerStringFunctions() {
  struct Compare {
    const char* name;
    const char* text;
  };
  std::vector<Compare> compares = {
      {"eq", "bool eq($1$ x, $2$ y) { return x == y; }"},
      {"neq", "bool neq($1$ x, $2$ y) { return x != y; }"},
      {"lt",
       "bool lt($1$ x, $2$ y) { return stringCompare(x.data(), x.size(), y.data(), y.size()) < 0; }"},
      {"lte",
       "bool lte($1$ x, $2$ y) { return stringCompare(x.data(), x.size(), y.data(), y.size()) <= 0; }"},
      {"gt",
       "bool gt($1$ x, $2$ y) { return stringCompare(x.data(), x.size(), y.data(), y.size()) > 0; }"},
      {"gte",
       "bool gte($1$ x, $2$ y) { return stringCompare(x.data(), x.size(), y.data(), y.size()) >= 0; }"},
  };
  FunctionMetadata plain;
  for (auto& compare : compares) {
    waveRegistry().registerFunction(
        FunctionKey(compare.name, {VARCHAR(), VARCHAR()}),
        plain,
        kStringFunctionsInclude,
        compare.text);
  }
  // Counts code points: every byte that is not a UTF-8 continuation byte.
  waveRegistry().registerFunction(
      FunctionKey("length", {VARCHAR()}),
      plain,
      "",
      "$R$ length($1$ s) {\n"
      "  int64_t n = 0;\n"
      "  auto* data = s.data();\n"
      "  for (int32_t i = 0; i < s.size(); ++i) {\n"
      "    n += (data[i] & 0xc0) != 0x80;\n"
      "  }\n"
      "  return n;\n"
      "}");
}

} // namespace

#define FULL_BINARY_ARGS                                             \
  "(WaveShared* shared, ErrorCode& laneStatus, int32_t* errorSink, " \
  "int32_t grid, int32_t block, $1$ x, $2$ y)"

// Message codes of arithmetic errors, as in Velox without the values.
constexpr int32_t kDivisionByZero = 1;
constexpr int32_t kIntegerOverflow = kIntegerOverflowMessage;
constexpr int32_t kModulusByZero = 13;

// Integer arithmetic that fails on overflow, as in Velox. 'op' is
// addOverflows, subtractOverflows or multiplyOverflows.
std::string checkedText(const std::string& name, const std::string& op) {
  return "$R$ " + name + FULL_BINARY_ARGS + " {\n  $R$ result;\n  if (" + op +
      "(x, y, result)) {\n    setError(shared, laneStatus, errorSink, " +
      std::to_string(kIntegerOverflow) + ");\n  }\n  return result;\n}";
}

const std::string& integerDivideText() {
  static const std::string text =
      "$R$ divide" FULL_BINARY_ARGS
      " {\n"
      "  if (y == 0) {\n"
      "    setError(shared, laneStatus, errorSink, " +
      std::to_string(kDivisionByZero) +
      ");\n"
      "    return 0;\n"
      "  }\n"
      "  if (y == -1) {\n"
      "    $R$ result;\n"
      "    if (subtractOverflows<$R$>(0, x, result)) {\n"
      "      setError(shared, laneStatus, errorSink, " +
      std::to_string(kIntegerOverflow) +
      ");\n"
      "    }\n"
      "    return result;\n"
      "  }\n"
      "  return x / y;\n"
      "}";
  return text;
}

const std::string& integerModText() {
  static const std::string text =
      "$R$ mod" FULL_BINARY_ARGS
      " {\n"
      "  if (y == 0) {\n"
      "    setError(shared, laneStatus, errorSink, " +
      std::to_string(kModulusByZero) +
      ");\n"
      "    return 0;\n"
      "  }\n"
      "  return y == -1 ? 0 : x % y;\n"
      "}";
  return text;
}

void registerWaveFunctions() {
  const FunctionMetadata withStatus(true, true);
  registerBinary(
      "plus", integralTypes(), withStatus, checkedText("plus", "addOverflows"));
  registerBinary(
      "minus",
      integralTypes(),
      withStatus,
      checkedText("minus", "subtractOverflows"));
  registerBinary(
      "multiply",
      integralTypes(),
      withStatus,
      checkedText("multiply", "multiplyOverflows"));
  registerBinary("divide", integralTypes(), withStatus, integerDivideText());
  registerBinary("mod", integralTypes(), withStatus, integerModText());
  const FunctionMetadata plain;
  registerBinary(
      "plus",
      floatingPointTypes(),
      plain,
      "$R$ plus($1$ x, $2$ y) { return x + y; }");
  registerBinary(
      "minus",
      floatingPointTypes(),
      plain,
      "$R$ minus($1$ x, $2$ y) { return x - y; }");
  registerBinary(
      "multiply",
      floatingPointTypes(),
      plain,
      "$R$ multiply($1$ x, $2$ y) { return x * y; }");
  registerBinary(
      "divide",
      floatingPointTypes(),
      plain,
      "$R$ divide($1$ x, $2$ y) { return x / y; }");
  // NaN for a zero divisor, as in Presto.
  registerBinary(
      "mod",
      floatingPointTypes(),
      plain,
      "$R$ mod($1$ x, $2$ y) { return y == 0 ? $R$(nan(\"\")) : fmod(x, y); }");

  registerBinary(
      "lt",
      integralTypes(),
      FunctionMetadata(),
      "bool lt($1$ x, $2$ y) { return x < y; }");
  registerBinary(
      "lte",
      integralTypes(),
      FunctionMetadata(),
      "bool lte($1$ x, $2$ y) { return x <= y; }");
  registerBinary(
      "eq",
      integralTypes(),
      FunctionMetadata(),
      "bool eq($1$ x, $2$ y) { return x == y; }");
  registerBinary(
      "neq",
      integralTypes(),
      FunctionMetadata(),
      "bool neq($1$ x, $2$ y) { return x != y; }");
  registerBinary(
      "gt",
      integralTypes(),
      FunctionMetadata(),
      "bool gt($1$ x, $2$ y) { return x > y; }");
  registerBinary(
      "gte",
      integralTypes(),
      FunctionMetadata(),
      "bool gte($1$ x, $2$ y) { return x >= y; }");

  // NaN equals NaN and is greater than all other values, as in Velox.
  const std::string nanLess = "(!isnan(x) && (isnan(y) || x < y))";
  const std::string nanGreater = "(!isnan(y) && (isnan(x) || x > y))";
  const std::string nanEquals = "(x == y || (isnan(x) && isnan(y)))";
  for (const auto& [name, condition] :
       std::vector<std::pair<std::string, std::string>>{
           {"lt", nanLess},
           {"gt", nanGreater},
           {"lte", "!" + nanGreater},
           {"gte", "!" + nanLess},
           {"eq", nanEquals},
           {"neq", "!" + nanEquals}}) {
    registerBinary(
        name,
        floatingPointTypes(),
        FunctionMetadata(),
        "bool " + name + "($1$ x, $2$ y) { return " + condition + "; }");
  }

  // The reduction of sum(). Not a SQL function.
  registerBinary(
      "aggregate_plus",
      numericTypes(),
      plain,
      "$R$ aggregate_plus($1$ x, $2$ y) { return x + y; }");

  registerStringFunctions();
  registerVarlenFunctions();

  waveRegistry().registerMessage(kDivisionByZero, "division by zero");
  waveRegistry().registerMessage(kIntegerOverflow, "integer overflow");
  waveRegistry().registerMessage(kModulusByZero, "Cannot divide by 0");
}

} // namespace facebook::velox::wave
