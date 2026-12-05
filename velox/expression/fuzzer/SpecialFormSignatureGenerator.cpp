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
#include "velox/expression/fuzzer/SpecialFormSignatureGenerator.h"
#include "velox/expression/SpecialFormRegistry.h"
#include "velox/expression/signature_parser/ParseUtil.h"

namespace facebook::velox::fuzzer {
namespace {

// Returns pointers into 'signatures', valid while 'signatures' lives.
std::vector<const exec::FunctionSignature*> toRawSignatures(
    const std::vector<exec::FunctionSignaturePtr>& signatures) {
  std::vector<const exec::FunctionSignature*> rawSignatures;
  rawSignatures.reserve(signatures.size());
  for (const auto& signature : signatures) {
    rawSignatures.push_back(signature.get());
  }
  return rawSignatures;
}

} // namespace

void SpecialFormSignatureGenerator::appendSpecialForms(
    FunctionSignatureMap& signatureMap,
    const std::string& specialForms) const {
  const auto& fallback = getSignatures();
  for (const auto& name : exec::splitNames(specialForms)) {
    const auto* form = exec::specialFormRegistry().getSpecialForm(name);
    const auto* formSignatures =
        form != nullptr ? &form->signatures() : nullptr;
    if (formSignatures != nullptr && !formSignatures->empty()) {
      signatureMap.insert({name, toRawSignatures(*formSignatures)});
    } else if (auto it = fallback.find(name); it != fallback.end()) {
      signatureMap.insert({name, toRawSignatures(it->second)});
    } else {
      LOG(INFO) << "Skipping special form: " << name;
    }
  }
}

void SpecialFormSignatureGenerator::addCastFromIntegralSignatures(
    const std::string& toType,
    std::vector<exec::FunctionSignaturePtr>& signatures) const {
  for (const auto& fromType : kIntegralTypes_) {
    signatures.push_back(makeCastSignature(fromType, toType));
  }
}

void SpecialFormSignatureGenerator::addCastFromFloatingPointSignatures(
    const std::string& toType,
    std::vector<exec::FunctionSignaturePtr>& signatures) const {
  for (const auto& fromType : kFloatingPointTypes_) {
    signatures.push_back(makeCastSignature(fromType, toType));
  }
}

void SpecialFormSignatureGenerator::addCastFromDecimalSignatures(
    const std::string& toType,
    std::vector<exec::FunctionSignaturePtr>& signatures) const {
  for (const auto& fromType : kDecimalTypes_) {
    signatures.push_back(makeCastSignature(fromType, toType));
  }
}

void SpecialFormSignatureGenerator::addCastFromVarcharSignature(
    const std::string& toType,
    std::vector<exec::FunctionSignaturePtr>& signatures) const {
  signatures.push_back(makeCastSignature("varchar", toType));
}

void SpecialFormSignatureGenerator::addCastFromTimestampSignature(
    const std::string& toType,
    std::vector<exec::FunctionSignaturePtr>& signatures) const {
  signatures.push_back(makeCastSignature("timestamp", toType));
}

void SpecialFormSignatureGenerator::addCastFromTimeSignature(
    const std::string& toType,
    std::vector<exec::FunctionSignaturePtr>& signatures) const {
  signatures.push_back(makeCastSignature("time", toType));
}

void SpecialFormSignatureGenerator::addCastFromDateSignature(
    const std::string& toType,
    std::vector<exec::FunctionSignaturePtr>& signatures) const {
  signatures.push_back(makeCastSignature("date", toType));
}

const std::unordered_map<std::string, std::vector<exec::FunctionSignaturePtr>>&
SpecialFormSignatureGenerator::getSignatures() const {
  const static std::
      unordered_map<std::string, std::vector<exec::FunctionSignaturePtr>>
          kSpecialForms{
              {"switch", getSignaturesForSwitch()},
              {"case", getSignaturesForCase()},
              {"cast", getSignaturesForCast()}};
  return kSpecialForms;
}

std::vector<exec::FunctionSignaturePtr>
SpecialFormSignatureGenerator::getSignaturesForSwitch() const {
  // Signature: Switch (condition, then) -> output:
  // boolean, T -> T
  // This is only used to bind to a randomly selected type for the
  // output, then while generating arguments, an override is used
  // to generate inputs that can create variation of multiple
  // cases and may or may not include a final else clause.
  return {exec::FunctionSignatureBuilder()
              .typeVariable("T")
              .argumentType("boolean")
              .argumentType("T")
              .returnType("T")
              .build()};
}

std::vector<exec::FunctionSignaturePtr>
SpecialFormSignatureGenerator::getSignaturesForCase() const {
  // Signature: case (subject, when, then) -> output:
  // S, S, R -> R
  // CaseExpr::create resolves 'eq' for the subject type S via the
  // VectorFunction registry, falling back to the SimpleFunction registry —
  // the latter has a Generic<T1>, Generic<T1> eq registration so any
  // comparable type is accepted. The fuzzer binds S to a randomly selected
  // type and generates the variable number of WHEN/THEN pairs (and optional
  // ELSE) via an override; this single signature defines the slot types.
  return {exec::FunctionSignatureBuilder()
              .typeVariable("S")
              .typeVariable("R")
              .argumentType("S")
              .argumentType("S")
              .argumentType("R")
              .returnType("R")
              .build()};
}

std::vector<exec::FunctionSignaturePtr>
SpecialFormSignatureGenerator::getCommonSignaturesForCast() const {
  std::vector<exec::FunctionSignaturePtr> signatures;

  // To integral types.
  for (const auto& toType : kIntegralTypes_) {
    addCastFromIntegralSignatures(toType, signatures);
    addCastFromFloatingPointSignatures(toType, signatures);
    addCastFromDecimalSignatures(toType, signatures);
    addCastFromVarcharSignature(toType, signatures);
  }

  // To floating-point types.
  for (const auto& toType : kFloatingPointTypes_) {
    addCastFromIntegralSignatures(toType, signatures);
    addCastFromFloatingPointSignatures(toType, signatures);
    addCastFromDecimalSignatures(toType, signatures);
    addCastFromVarcharSignature(toType, signatures);
  }

  // To decimal type.
  for (const auto& toType : kDecimalTypes_) {
    addCastFromIntegralSignatures(toType, signatures);
    addCastFromFloatingPointSignatures(toType, signatures);
    addCastFromDecimalSignatures(toType, signatures);
    addCastFromVarcharSignature(toType, signatures);
  }

  // To varchar type.
  addCastFromIntegralSignatures("varchar", signatures);
  addCastFromFloatingPointSignatures("varchar", signatures);
  addCastFromDecimalSignatures("varchar", signatures);
  addCastFromVarcharSignature("varchar", signatures);
  addCastFromDateSignature("varchar", signatures);
  addCastFromTimestampSignature("varchar", signatures);
  addCastFromTimeSignature("varchar", signatures);

  // To timestamp type.
  addCastFromVarcharSignature("timestamp", signatures);
  addCastFromDateSignature("timestamp", signatures);

  // To date type.
  addCastFromVarcharSignature("date", signatures);
  addCastFromTimestampSignature("date", signatures);

  return signatures;
}

std::vector<exec::FunctionSignaturePtr>
SpecialFormSignatureGenerator::getSignaturesForCast() const {
  std::vector<exec::FunctionSignaturePtr> signatures =
      getCommonSignaturesForCast();

  // Presto-specific: To time type (uses TIME, not TIME_MICRO_UTC).
  addCastFromVarcharSignature("time", signatures);

  // P4HyperLogLog <-> HyperLogLog casts
  signatures.push_back(makeCastSignature("hyperloglog", "p4hyperloglog"));
  signatures.push_back(makeCastSignature("p4hyperloglog", "hyperloglog"));

  // For each supported translation pair T --> U, add signatures of array(T) -->
  // array(U), map(varchar, T) --> map(varchar, U), row(T) --> row(U).
  auto size = signatures.size();
  for (auto i = 0; i < size; ++i) {
    auto from = signatures[i]->argumentTypes()[0].baseName();
    auto to = signatures[i]->returnType().baseName();

    // Signature parsing of nested decimal type is not supported.
    if (from == "DECIMAL" || to == "DECIMAL") {
      continue;
    }

    signatures.push_back(makeCastSignature(
        fmt::format("array({})", from), fmt::format("array({})", to)));

    signatures.push_back(makeCastSignature(
        fmt::format("map(varchar, {})", from),
        fmt::format("map(varchar, {})", to)));

    signatures.push_back(makeCastSignature(
        fmt::format("row({})", from), fmt::format("row({})", to)));
  }
  return signatures;
}

exec::FunctionSignaturePtr SpecialFormSignatureGenerator::makeCastSignature(
    const std::string& fromType,
    const std::string& toType) const {
  return exec::FunctionSignatureBuilder()
      .argumentType(fromType)
      .returnType(toType)
      .build();
}
} // namespace facebook::velox::fuzzer
