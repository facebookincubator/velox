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

constexpr const char* kInclude =
    "#include \"velox/experimental/wave/exec/VarlenFunctions.cuh\"";

constexpr int32_t kSubscriptOutOfBounds = 2;
constexpr int32_t kIndexStartsAtOne = 3;
constexpr int32_t kNegativeSliceLength = 4;
// Codes of the errors of combinations() are this plus the error of
// arrayCombinations().
constexpr int32_t kCombinationsErrorBase = 4;
constexpr int32_t kContainsNestedNull = 8;
// Velox flattens nested concats into one call with all their arguments.
constexpr int32_t kMaxConcatArgs = 128;
// Codes of the errors of map() are this plus the error of mapFromArrays().
constexpr int32_t kMapErrorBase = 8;

#define STATUS_ARGS                                                 \
  "WaveShared* shared, ErrorCode& laneStatus, int32_t* errorSink, " \
  "int32_t grid, int32_t block"

const std::vector<TypePtr>& elementTypes() {
  static const std::vector<TypePtr> types = {
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR()};
  return types;
}

const std::vector<TypePtr>& integralTypes() {
  static const std::vector<TypePtr> types = {
      TINYINT(), SMALLINT(), INTEGER(), BIGINT()};
  return types;
}

const std::vector<TypePtr>& floatingPointTypes() {
  static const std::vector<TypePtr> types = {REAL(), DOUBLE()};
  return types;
}

const std::vector<TypePtr>& mapKeyTypes() {
  static const std::vector<TypePtr> types = {INTEGER(), BIGINT(), VARCHAR()};
  return types;
}

const std::vector<TypePtr>& indexTypes() {
  static const std::vector<TypePtr> types = {INTEGER(), BIGINT()};
  return types;
}

void add(
    const std::string& name,
    const std::vector<TypePtr>& types,
    FunctionMetadata metadata,
    const std::string& text) {
  waveRegistry().registerFunction(
      FunctionKey(name, types), metadata, kInclude, text);
}

// Registers 'text' for the argument types that bind to 'signature'.
void addGeneric(
    const std::string& name,
    exec::FunctionSignaturePtr signature,
    const FunctionMetadata& metadata,
    const std::string& text) {
  waveRegistry().registerGeneric(
      name, std::move(signature), metadata, kInclude, text);
}

// A signature with the type variables 'variables', e.g. {"T"}.
exec::FunctionSignatureBuilder signature(
    const std::vector<std::string>& variables) {
  exec::FunctionSignatureBuilder builder;
  for (const auto& variable : variables) {
    builder.typeVariable(variable);
  }
  return builder;
}

FunctionMetadata nullable() {
  FunctionMetadata metadata;
  metadata.mayReturnNull = true;
  return metadata;
}

// Gives up on rows with too much work for one thread. 'parallelText'
// is the variant for a group of threads per row.
FunctionMetadata givesUp(FunctionMetadata metadata, std::string parallelText) {
  metadata.mayGiveUp = true;
  metadata.parallelText = std::move(parallelText);
  metadata.costPerElement = 1;
  return metadata;
}

FunctionMetadata allocating(int32_t unitsPerRow) {
  FunctionMetadata metadata;
  metadata.allocates = true;
  metadata.unitsPerRow = unitsPerRow;
  metadata.costPerElement = 1;
  return metadata;
}

FunctionMetadata withStatus(bool mayReturnNull) {
  FunctionMetadata metadata(true, true);
  metadata.mayReturnNull = mayReturnNull;
  return metadata;
}

std::string subscriptText(const std::string& name, int32_t zeroIndexError) {
  return "bool " + name +
      "(" STATUS_ARGS
      ", $1$ a, $2$ i, $E1$& result) {\n"
      "  if (" +
      (zeroIndexError == kIndexStartsAtOne
           ? std::string("i == 0")
           : std::string("i <= 0 || i > a.size")) +
      ") {\n"
      "    setError(shared, laneStatus, errorSink, " +
      std::to_string(zeroIndexError) +
      ");\n"
      "    return false;\n"
      "  }\n"
      "  bool outOfRange;\n"
      "  return elementAt(a, i, result, outOfRange);\n"
      "}";
}

void registerArrayConsumers() {
  FunctionMetadata plain;
  addGeneric(
      "cardinality",
      signature({"T"}).returnType("bigint").argumentType("array(T)").build(),
      plain,
      "int64_t cardinality($1$ a) { return a.size; }");
  addGeneric(
      "contains",
      signature({"T"})
          .returnType("boolean")
          .argumentType("array(T)")
          .argumentType("T")
          .build(),
      givesUp(
          withStatus(true),
          "template <typename Group>\n"
          "__device__ bool contains_group(Group& group, VarlenContext& context, bool& result, $1$ a, $2$ x) {\n"
          "  bool error;\n"
          "  bool notNull = arrayContains(group, a, x, result, error);\n"
          "  if (error && group.rank() == 0) {\n"
          "    varlenError(context, " +
              std::to_string(kContainsNestedNull) +
              ");\n"
              "  }\n"
              "  return notNull;\n"
              "}"),
      "bool contains(VarlenContext& context, " STATUS_ARGS
      ", $1$ a, $2$ x, bool& result) {\n"
      "  if (varlenGiveUp(context, DeepWork<$T$>::of(a))) { return true; }\n"
      "  bool error;\n"
      "  bool notNull = arrayContains(ThreadGroup(), a, x, result, error);\n"
      "  if (error) {\n"
      "    setError(shared, laneStatus, errorSink, " +
          std::to_string(kContainsNestedNull) +
          ");\n"
          "  }\n"
          "  return notNull;\n"
          "}");
  for (auto& index : indexTypes()) {
    for (const auto& [name, error] :
         std::vector<std::pair<std::string, int32_t>>{
             {"subscript", kSubscriptOutOfBounds},
             {"element_at", kIndexStartsAtOne}}) {
      addGeneric(
          name,
          signature({"T"})
              .returnType("T")
              .argumentType("array(T)")
              .argumentType(index->toString())
              .build(),
          withStatus(true),
          subscriptText(name, error));
    }
  }
  for (auto& element : elementTypes()) {
    if (element->kind() == TypeKind::BOOLEAN) {
      continue;
    }
    for (const auto& [name, isMax] : std::vector<std::pair<std::string, bool>>{
             {"array_max", true}, {"array_min", false}}) {
      auto kMax = isMax ? std::string("true") : std::string("false");
      add(name,
          {ARRAY(element)},
          givesUp(
              nullable(),
              "template <typename Group>\n"
              "__device__ bool " +
                  name +
                  "_group(Group& group, VarlenContext& context, $E1$& result, $1$ a) {\n"
                  "  return arrayMaxMin<" +
                  kMax +
                  ">(group, a, result);\n"
                  "}"),
          "bool " + name +
              "(VarlenContext& context, $1$ a, $E1$& result) {\n"
              "  if (varlenGiveUp(context, a.size)) { return true; }\n"
              "  return arrayMaxMin<" +
              kMax +
              ">(ThreadGroup(), a, result);\n"
              "}");
    }
  }
  for (auto& element : integralTypes()) {
    auto sum = givesUp(
        withStatus(false),
        "template <typename Group>\n"
        "__device__ bool array_sum_group(Group& group, VarlenContext& context, $R$& result, $1$ a) {\n"
        "  if (arraySumOverflows<$R$>(group, a, result) && group.rank() == 0) {\n"
        "    varlenError(context, " +
            std::to_string(kIntegerOverflowMessage) +
            ");\n"
            "  }\n"
            "  return true;\n"
            "}");
    add("array_sum",
        {ARRAY(element)},
        sum,
        "$R$ array_sum(VarlenContext& context, " STATUS_ARGS
        ", $1$ a) {\n"
        "  if (varlenGiveUp(context, a.size)) { return 0; }\n"
        "  $R$ result;\n"
        "  if (arraySumOverflows<$R$>(ThreadGroup(), a, result)) {\n"
        "    setError(shared, laneStatus, errorSink, " +
            std::to_string(kIntegerOverflowMessage) +
            ");\n"
            "  }\n"
            "  return result;\n"
            "}");
  }
  for (auto& element : floatingPointTypes()) {
    add("array_sum",
        {ARRAY(element)},
        givesUp(
            plain,
            "template <typename Group>\n"
            "__device__ bool array_sum_group(Group& group, VarlenContext& context, $R$& result, $1$ a) {\n"
            "  result = arraySum<$R$>(group, a);\n"
            "  return true;\n"
            "}"),
        "$R$ array_sum(VarlenContext& context, $1$ a) {\n"
        "  if (varlenGiveUp(context, a.size)) { return 0; }\n"
        "  return arraySum<$R$>(ThreadGroup(), a);\n"
        "}");
  }
}

void registerMapConsumers() {
  FunctionMetadata plain;
  addGeneric(
      "cardinality",
      signature({"K", "V"})
          .returnType("bigint")
          .argumentType("map(K,V)")
          .build(),
      plain,
      "int64_t cardinality($1$ m) { return m.size; }");
  for (auto& key : mapKeyTypes()) {
    for (auto& value : elementTypes()) {
      add("element_at",
          {MAP(key, value), key},
          nullable(),
          "bool element_at($1$ m, $2$ key, $V1$& result) {\n"
          "  return mapElementAt(ThreadGroup(), m, key, result);\n"
          "}");
    }
  }
}

// Functions whose results reference the bytes or elements of an input.
void registerViews() {
  FunctionMetadata plain;
  for (auto& index : indexTypes()) {
    add("substr",
        {VARCHAR(), index},
        plain,
        "StringView substr($1$ s, $2$ start) {\n"
        "  return substrView(s, start, 0x7fffffffffffffffLL);\n"
        "}");
    add("substr",
        {VARCHAR(), index, index},
        plain,
        "StringView substr($1$ s, $2$ start, $3$ length) {\n"
        "  return substrView(s, start, length);\n"
        "}");
    addGeneric(
        "slice",
        signature({"T"})
            .returnType("array(T)")
            .argumentType("array(T)")
            .argumentType(index->toString())
            .argumentType(index->toString())
            .build(),
        withStatus(false),
        "$R$ slice(" STATUS_ARGS
        ", $1$ a, $2$ start, $3$ length) {\n"
        "  $R$ result;\n"
        "  int32_t error;\n"
        "  if (!sliceView(a, start, length, result, error)) {\n"
        "    setError(shared, laneStatus, errorSink, error == 1 ? " +
            std::to_string(kIndexStartsAtOne) + " : " +
            std::to_string(kNegativeSliceLength) +
            ");\n"
            "  }\n"
            "  return result;\n"
            "}");
  }
  add("trim",
      {VARCHAR()},
      plain,
      "StringView trim($1$ s) { return trimView<true, true>(s); }");
  add("ltrim",
      {VARCHAR()},
      plain,
      "StringView ltrim($1$ s) { return trimView<true, false>(s); }");
  add("rtrim",
      {VARCHAR()},
      plain,
      "StringView rtrim($1$ s) { return trimView<false, true>(s); }");
  addGeneric(
      "map_keys",
      signature({"K", "V"})
          .returnType("array(K)")
          .argumentType("map(K,V)")
          .build(),
      plain,
      "$R$ map_keys($1$ m) { return $R${m.keys, m.offset, m.size}; }");
  addGeneric(
      "map_values",
      signature({"K", "V"})
          .returnType("array(V)")
          .argumentType("map(K,V)")
          .build(),
      plain,
      "$R$ map_values($1$ m) { return $R${m.keys + 1, m.offset, m.size}; }");
}

// map_concat() and map() for keys of mapKeyTypes() and any values.
void registerAllocatingMaps() {
  for (const auto& key : mapKeyTypes()) {
    const auto mapType = fmt::format("map({},V)", key->toString());
    addGeneric(
        "map_concat",
        signature({"V"})
            .returnType(mapType)
            .argumentType(mapType)
            .argumentType(mapType)
            .build(),
        givesUp(
            allocating(8),
            "template <typename Group>\n"
            "__device__ bool map_concat_group(Group& group, VarlenContext& context, $R$& result, $1$ a, $2$ b) {\n"
            "  mapConcat(group, context, a, b, result);\n"
            "  return true;\n"
            "}"),
        "$R$ map_concat(VarlenContext& context, $1$ a, $2$ b) {\n"
        "  $R$ result{nullptr, 0, 0};\n"
        "  if (varlenGiveUp(context, mapConcatWork(a, b))) { return result; }\n"
        "  mapConcat(ThreadGroup(), context, a, b, result);\n"
        "  return result;\n"
        "}");
    auto map = givesUp(
        allocating(8),
        "template <typename Group>\n"
        "__device__ bool map_group(Group& group, VarlenContext& context, $R$& result, $1$ k, $2$ v) {\n"
        "  int32_t error;\n"
        "  if (!mapFromArrays(group, context, k, v, result, error) &&\n"
        "      error != 0 && group.rank() == 0) {\n"
        "    varlenError(context, " +
            std::to_string(kMapErrorBase) +
            " + error);\n"
            "  }\n"
            "  return true;\n"
            "}");
    map.maySetStatus = true;
    map.maySetShared = true;
    addGeneric(
        "map",
        signature({"V"})
            .returnType(mapType)
            .argumentType(fmt::format("array({})", key->toString()))
            .argumentType("array(V)")
            .build(),
        map,
        "$R$ map(VarlenContext& context, " STATUS_ARGS
        ", $1$ k, $2$ v) {\n"
        "  $R$ result{nullptr, 0, 0};\n"
        "  if (varlenGiveUp(context, mapFromArraysWork(k.size))) { return result; }\n"
        "  int32_t error;\n"
        "  if (!mapFromArrays(ThreadGroup(), context, k, v, result, error) &&\n"
        "      error != 0) {\n"
        "    setError(shared, laneStatus, errorSink, " +
            std::to_string(kMapErrorBase) +
            " + error);\n"
            "  }\n"
            "  return result;\n"
            "}");
  }
}

// Functions that allocate their results.
void registerAllocating() {
  for (auto numArgs = 2; numArgs <= kMaxConcatArgs; ++numArgs) {
    std::string params;
    std::string parts;
    for (auto i = 1; i <= numArgs; ++i) {
      params += fmt::format(", ${}$ s{}", i, i);
      parts += fmt::format("{}s{}", i == 1 ? "" : ", ", i);
    }
    add("concat",
        std::vector<TypePtr>(numArgs, VARCHAR()),
        allocating(32),
        "StringView concat(VarlenContext& context" + params +
            ") {\n"
            "  StringView parts[] = {" +
            parts +
            "};\n"
            "  return concatStrings(context, parts, " +
            std::to_string(numArgs) +
            ");\n"
            "}");
  }
  add("reverse",
      {VARCHAR()},
      allocating(24),
      "StringView reverse(VarlenContext& context, $1$ s) {\n"
      "  return reverseString(context, s);\n"
      "}");
  // Velox's concat of arrays takes any number of arguments, and nested
  // concats are flattened into one.
  for (auto numArgs = 2; numArgs <= kMaxConcatArgs; ++numArgs) {
    auto builder = signature({"T"});
    builder.returnType("array(T)");
    std::string params;
    std::string parts;
    std::string work;
    for (auto i = 1; i <= numArgs; ++i) {
      builder.argumentType("array(T)");
      params += fmt::format(", ${}$ a{}", i, i);
      parts += fmt::format("{}a{}", i == 1 ? "" : ", ", i);
      work += fmt::format("{}copyWork(a{})", i == 1 ? "" : " + ", i);
    }
    const auto partsArray = fmt::format("  $1$ parts[] = {{{}}};\n", parts);
    addGeneric(
        "concat",
        builder.build(),
        givesUp(
            allocating(16),
            "template <typename Group>\n"
            "__device__ bool concat_group(Group& group, VarlenContext& context, $R$& result" +
                params + ") {\n" + partsArray +
                "  arrayConcat(group, context, parts, " +
                std::to_string(numArgs) +
                ", result);\n"
                "  return true;\n"
                "}"),
        "$R$ concat(VarlenContext& context" + params +
            ") {\n"
            "  $R$ result{nullptr, 0, 0};\n"
            "  if (varlenGiveUp(context, " +
            work + ")) { return result; }\n" + partsArray +
            "  arrayConcat(ThreadGroup(), context, parts, " +
            std::to_string(numArgs) +
            ", result);\n"
            "  return result;\n"
            "}");
  }
  addGeneric(
      "reverse",
      signature({"T"}).returnType("array(T)").argumentType("array(T)").build(),
      givesUp(
          allocating(8),
          "template <typename Group>\n"
          "__device__ bool reverse_group(Group& group, VarlenContext& context, $R$& result, $1$ a) {\n"
          "  arrayReverse(group, context, a, result);\n"
          "  return true;\n"
          "}"),
      "$R$ reverse(VarlenContext& context, $1$ a) {\n"
      "  $R$ result{nullptr, 0, 0};\n"
      "  if (varlenGiveUp(context, copyWork(a))) { return result; }\n"
      "  arrayReverse(ThreadGroup(), context, a, result);\n"
      "  return result;\n"
      "}");
  registerAllocatingMaps();
  auto combinations = givesUp(
      allocating(16),
      "template <typename Group>\n"
      "__device__ bool combinations_group(Group& group, VarlenContext& context, $R$& result, $1$ a, $2$ k) {\n"
      "  int32_t error;\n"
      "  if (!arrayCombinations(group, context, a, k, result, error) &&\n"
      "      error != 0 && group.rank() == 0) {\n"
      "    varlenError(context, " +
          std::to_string(kCombinationsErrorBase) +
          " + error);\n"
          "  }\n"
          "  return true;\n"
          "}");
  combinations.maySetStatus = true;
  combinations.maySetShared = true;
  combinations.allocationLevels = 2;
  addGeneric(
      "combinations",
      signature({"T"})
          .returnType("array(array(T))")
          .argumentType("array(T)")
          .argumentType("integer")
          .build(),
      combinations,
      "$R$ combinations(VarlenContext& context, " STATUS_ARGS
      ", $1$ a, $2$ k) {\n"
      "  $R$ result{nullptr, 0, 0};\n"
      "  if (varlenGiveUp(context, combinationsWork(a, k))) { return result; }\n"
      "  int32_t error;\n"
      "  if (!arrayCombinations(ThreadGroup(), context, a, k, result, error) &&\n"
      "      error != 0) {\n"
      "    setError(shared, laneStatus, errorSink, " +
          std::to_string(kCombinationsErrorBase) +
          " + error);\n"
          "  }\n"
          "  return result;\n"
          "}");
}

} // namespace

void registerVarlenFunctions() {
  registerAllocating();
  registerArrayConsumers();
  registerMapConsumers();
  registerViews();
  waveRegistry().registerMessage(
      kNegativeSliceLength,
      "The value of length argument of slice() function should not be negative");
  waveRegistry().registerMessage(
      kSubscriptOutOfBounds, "Array subscript out of bounds");
  waveRegistry().registerMessage(
      kIndexStartsAtOne, "SQL array indices start at 1");
  waveRegistry().registerMessage(
      kCombinationsErrorBase + 1, "combination size must not be negative");
  waveRegistry().registerMessage(
      kCombinationsErrorBase + 2, "combination size must not exceed 5");
  waveRegistry().registerMessage(
      kCombinationsErrorBase + 3, "combinations exceed max size of 100000");
  waveRegistry().registerMessage(
      kContainsNestedNull,
      "contains does not support arrays with elements that contain null");
  waveRegistry().registerMessage(
      kMapErrorBase + 1, "Key and value arrays must be the same length");
  waveRegistry().registerMessage(kMapErrorBase + 2, "map key cannot be null");
  waveRegistry().registerMessage(
      kMapErrorBase + 3, "Duplicate map keys are not allowed");
}

} // namespace facebook::velox::wave
