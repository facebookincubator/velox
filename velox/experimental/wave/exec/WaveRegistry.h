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

#include "velox/expression/FunctionSignature.h"
#include "velox/type/Type.h"

namespace facebook::velox::wave {

struct FunctionDefinition {
  /// Text of the function, e.g. "inline __device__ int32_t onePlus(WaveShared*
  /// /*s*/, int32_t a) { return a + 1; }"
  std::string definition;

  // If non-empty, specifies an include to add to the translation unit. The
  // content is the full #include line.
  std::string includeLine;
};

/// Identifies a function by name and argument types.
struct FunctionKey {
  FunctionKey(const std::string& name, const std::vector<TypePtr>& types)
      : name(name), types(types) {}

  const std::string name;
  const std::vector<TypePtr> types;

  bool operator==(const FunctionKey& other) const {
    if (name != other.name || types.size() != other.types.size()) {
      return false;
    }
    for (auto i = 0; i < types.size(); ++i) {
      if (!types[i]->kindEquals(other.types[i])) {
        return false;
      }
    }
    return true;
  }
};
} // namespace facebook::velox::wave

namespace std {
template <>
struct hash<::facebook::velox::wave::FunctionKey> {
  size_t operator()(const ::facebook::velox::wave::FunctionKey key) const {
    size_t typeHash = 11;
    for (auto i = 0; i < key.types.size(); ++i) {
      typeHash *= key.types[i]->hashKind();
    }
    return std::hash<std::string>()(key.name) * typeHash;
  }
};
} // namespace std

namespace facebook::velox::wave {

/// Wave-specific function properties.
struct FunctionMetadata {
  FunctionMetadata() = default;

  FunctionMetadata(bool maySetStatus, bool maySetShared)
      : maySetStatus(maySetStatus), maySetShared(maySetShared) {}

  /// True if may turn off the lane, e.g. for error.
  bool maySetStatus{false};

  /// True if needs the WaveShared* for context.
  bool maySetShared{false};

  /// True if the function may return null. The function then takes a
  /// reference to the result as last argument and returns false for null.
  bool mayReturnNull{false};

  /// Cost per row in abstract units comparable to FLAGS_ld_cost and
  /// FLAGS_st_cost, excluding per element cost.
  int32_t cost{1};

  /// Cost per element (byte for strings) of variable length arguments.
  int32_t costPerElement{0};

  /// True if allocates variable length results. Takes a VarlenContext as
  /// first argument.
  bool allocates{false};

  /// True if gives up on inputs with more than VarlenContext::maxElements
  /// elements. Takes a VarlenContext as first argument. Requires
  /// 'parallelText'.
  bool mayGiveUp{false};

  /// Expected units allocated per row (bytes for strings, elements for
  /// arrays).
  int32_t unitsPerRow{0};

  /// Number of nested levels the function allocates. 2 for a result whose
  /// elements and elements of elements are new, e.g. combinations(). The
  /// function then allocates from VarlenAllocator::next as well.
  int32_t allocationLevels{1};

  /// Positions of the arguments that may be null, e.g. the initial state of
  /// reduce(). Such an argument is passed as the value followed by a bool
  /// that is true for null, and a null in it does not make the result null.
  std::vector<int32_t> nullableArguments;

  /// Text of the parallel variant for rows that the thread variant gives up
  /// on. Same placeholders as the function text. Defines
  /// 'template <typename Group> void <name>_group(Group& group,
  /// VarlenContext& context, $R$& result, <args>)' that is called by all
  /// threads of 'group' for one row and sets 'result' on group.rank() == 0.
  std::string parallelText;
};

/// Message code of integer overflow in arithmetic and sums.
constexpr int32_t kIntegerOverflowMessage = 12;

struct FunctionEntry {
  FunctionMetadata metadata;
  std::string includeLine;
  // Text containing placeholders for argument/return types.
  std::string text;
};

/// A registration for all argument types that bind to 'signature'.
struct GenericFunctionEntry {
  exec::FunctionSignaturePtr signature;
  FunctionEntry entry;
};

/// The registration for a FunctionKey and the types bound to the type
/// variables of its signature, if generic.
struct FunctionMatch {
  const FunctionEntry* entry{nullptr};
  std::vector<std::pair<std::string, TypePtr>> variables;
};

/// Contains registration for Velox functions on GPU. The key is the name and
/// argument type list. The result of retrieval is an inline __device__ function
/// definition to add  to a generated kernel. Some functions like lambdas have a
/// special codegen pattern. These are known separately.
class WaveRegistry {
 public:
  FunctionMetadata metadata(const FunctionKey& key) const;

  /// Returns the metadata of 'key' or nullptr if not registered.
  const FunctionMetadata* tryMetadata(const FunctionKey& key) const;

  // Produces the text to include to the kernel. The return type is resolved at
  // this time, so it does not have to be inferred again and is passed as
  // 'returnType'.
  FunctionDefinition makeDefinition(
      const FunctionKey& key,
      const TypePtr returnType) const;

  /// Returns the parallel variant of 'key' with types substituted. Empty if
  /// none.
  std::string makeParallelDefinition(
      const FunctionKey& key,
      const TypePtr& returnType) const;

  /// Registers 'text' for 'key'.
  void registerFunction(
      const FunctionKey& key,
      FunctionMetadata& metadata,
      const std::string& includeLine,
      const std::string& text);

  /// Registers 'text' for the argument types that bind to 'signature', e.g.
  /// concat(array(T), array(T)) -> array(T). Registrations by exact key take
  /// precedence, then generic ones in registration order. In 'text' and the
  /// parallel text, $<variable>$ is replaced by the device type bound to a
  /// type variable, e.g. $T$. Variables are replaced first, so a variable
  /// must not be named like a placeholder, e.g. R or V1.
  void registerGeneric(
      const std::string& name,
      exec::FunctionSignaturePtr signature,
      const FunctionMetadata& metadata,
      const std::string& includeLine,
      const std::string& text);

  bool registerMessage(int32_t key, std::string message);

  /// Returns the keys of the registrations by exact argument types.
  std::vector<FunctionKey> exactKeys() const;

  /// Returns the names and signatures of the registrations with type
  /// variables.
  std::vector<std::pair<std::string, exec::FunctionSignaturePtr>>
  genericSignatures() const;

  std::string message(int32_t key);

 private:
  // Returns the exact or generic registration for 'key'. 'entry' is nullptr
  // if none.
  FunctionMatch find(const FunctionKey& key) const;

  folly::F14FastMap<FunctionKey, FunctionEntry> data_;
  folly::F14FastMap<std::string, std::vector<GenericFunctionEntry>> generic_;
};

} // namespace facebook::velox::wave

namespace folly {
template <>
struct hasher<::facebook::velox::wave::FunctionKey> {
  size_t operator()(const ::facebook::velox::wave::FunctionKey key) const {
    size_t typeHash = 11;
    for (auto i = 0; i < key.types.size(); ++i) {
      typeHash *= key.types[i]->hashKind();
    }
    return std::hash<std::string>()(key.name) * typeHash;
  }
};
} // namespace folly
