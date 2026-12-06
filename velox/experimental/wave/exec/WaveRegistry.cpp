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
#include "velox/expression/SignatureBinder.h"

namespace facebook::velox::wave {

FunctionMatch WaveRegistry::find(const FunctionKey& key) const {
  auto it = data_.find(key);
  if (it != data_.end()) {
    return {&it->second, {}};
  }
  auto generic = generic_.find(key.name);
  if (generic == generic_.end()) {
    return {};
  }
  for (const auto& candidate : generic->second) {
    if (candidate.signature->argumentTypes().size() != key.types.size()) {
      continue;
    }
    exec::SignatureBinder binder(
        *candidate.signature, key.types, TypeCoercer::defaults());
    if (!binder.tryBind()) {
      continue;
    }
    FunctionMatch match{&candidate.entry, {}};
    for (const auto& [name, variable] : candidate.signature->variables()) {
      if (!variable.isTypeParameter()) {
        continue;
      }
      auto type = binder.tryResolveType(exec::TypeSignature(name, {}));
      VELOX_CHECK_NOT_NULL(type, "Unbound type variable {}", name);
      match.variables.emplace_back(name, std::move(type));
    }
    return match;
  }
  return {};
}

FunctionMetadata WaveRegistry::metadata(const FunctionKey& key) const {
  auto match = find(key);
  if (match.entry == nullptr) {
    std::string types;
    for (const auto& type : key.types) {
      types += (types.empty() ? "" : ", ") + type->toString();
    }
    VELOX_FAIL("No Wave function: {}({})", key.name, types);
  }
  return match.entry->metadata;
}

const FunctionMetadata* WaveRegistry::tryMetadata(
    const FunctionKey& key) const {
  auto match = find(key);
  return match.entry ? &match.entry->metadata : nullptr;
}

void WaveRegistry::registerGeneric(
    const std::string& name,
    exec::FunctionSignaturePtr signature,
    const FunctionMetadata& metadata,
    const std::string& includeLine,
    const std::string& text) {
  generic_[name].push_back(
      {std::move(signature),
       {.metadata = metadata, .includeLine = includeLine, .text = text}});
}

namespace {
// Replaces $E<suffix>$ with the element (array) or key (map) type and
// $V<suffix>$ with the value (map) type of 'type'.
std::string substituteChildTypes(
    std::string text,
    const std::string& suffix,
    const Type& type) {
  if (type.isArray() || type.isMap()) {
    text = replaceAll(
        text, fmt::format("$E{}$", suffix), cudaTypeName(*type.childAt(0)));
  }
  if (type.isMap()) {
    text = replaceAll(
        text, fmt::format("$V{}$", suffix), cudaTypeName(*type.childAt(1)));
  }
  return text;
}

std::string substituteTypes(
    std::string text,
    const FunctionKey& key,
    const TypePtr& returnType,
    const FunctionMatch& match) {
  for (const auto& [name, type] : match.variables) {
    text = replaceAll(text, fmt::format("${}$", name), cudaTypeName(*type));
  }
  text = replaceAll(text, "$R$", cudaTypeName(*returnType));
  text = substituteChildTypes(text, "R", *returnType);
  for (auto i = 0; i < key.types.size(); ++i) {
    // A lambda argument is a template parameter of the function.
    if (key.types[i]->kind() == TypeKind::FUNCTION) {
      continue;
    }
    text = replaceAll(
        text, fmt::format("${}$", i + 1), cudaTypeName(*key.types[i]));
    text = substituteChildTypes(text, std::to_string(i + 1), *key.types[i]);
  }
  return text;
}
} // namespace

std::string WaveRegistry::makeParallelDefinition(
    const FunctionKey& key,
    const TypePtr& returnType) const {
  auto match = find(key);
  if (!match.entry || match.entry->metadata.parallelText.empty()) {
    return "";
  }
  return substituteTypes(
      match.entry->metadata.parallelText, key, returnType, match);
}

void WaveRegistry::registerFunction(
    const FunctionKey& key,
    FunctionMetadata& metadata,
    const std::string& includeLine,
    const std::string& text) {
  FunctionEntry entry{
      .metadata = metadata, .includeLine = includeLine, .text = text};
  data_[key] = std::move(entry);
}

std::string
replaceAll(std::string str, const std::string& from, const std::string& to) {
  size_t start_pos = 0;
  while ((start_pos = str.find(from, start_pos)) != std::string::npos) {
    str.replace(start_pos, from.length(), to);
    start_pos += to.length();
  }
  return str;
}

FunctionDefinition WaveRegistry::makeDefinition(
    const FunctionKey& key,
    const TypePtr returnType) const {
  auto match = find(key);
  if (!match.entry) {
    std::stringstream signature;
    for (auto& arg : key.types) {
      signature << arg->toString() << " ";
    }
    VELOX_FAIL("No definition in Wave for {}({})", key.name, signature.str());
  }
  return {
      substituteTypes(match.entry->text, key, returnType, match),
      match.entry->includeLine};
}

bool WaveRegistry::registerMessage(int32_t key, std::string message) {
  registerKernelMessage(key, std::move(message));
  return true;
}

std::string WaveRegistry::message(int32_t key) {
  return kernelMessage(key);
}

std::vector<FunctionKey> WaveRegistry::exactKeys() const {
  std::vector<FunctionKey> keys;
  keys.reserve(data_.size());
  for (const auto& [key, entry] : data_) {
    keys.push_back(key);
  }
  return keys;
}

std::vector<std::pair<std::string, exec::FunctionSignaturePtr>>
WaveRegistry::genericSignatures() const {
  std::vector<std::pair<std::string, exec::FunctionSignaturePtr>> result;
  for (const auto& [name, entries] : generic_) {
    for (const auto& entry : entries) {
      result.emplace_back(name, entry.signature);
    }
  }
  return result;
}

} // namespace facebook::velox::wave
