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
#include <folly/container/F14Map.h>
#include <limits>
#include "velox/functions/lib/Re2Functions.h"
#include "velox/functions/lib/string/StringImpl.h"

namespace facebook::velox::functions::sparksql {
namespace {

using ::re2::RE2;

// REGEXP_REPLACE(string, pattern, overwrite) → string
// REGEXP_REPLACE(string, pattern, overwrite, position) → string
//
// If a string has a substring that matches the given pattern, replace
// the match in the string with overwrite and return the string. If
// optional parameter position is provided, only make replacements
// after that position in the string (1 indexed).
//
// If position <= 0, throw error.
// If position > length string, return string.
template <typename T>
struct RegexpReplaceFunction {
  RegexpReplaceFunction() : cache_(0) {}

  VELOX_DEFINE_FUNCTION_TYPES(T);

  static constexpr bool is_default_ascii_behavior = true;

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& inputTypes,
      const core::QueryConfig& config,
      const arg_type<Varchar>* stringInput,
      const arg_type<Varchar>* pattern,
      const arg_type<Varchar>* replacement) {
    initialize(inputTypes, config, stringInput, pattern, replacement, nullptr);
  }

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*stringInput*/,
      const arg_type<Varchar>* pattern,
      const arg_type<Varchar>* replacement,
      const arg_type<int32_t>* /*position*/) {
    if (pattern) {
      const auto processedPattern = prepareRegexpReplacePattern(*pattern);
      re_.emplace(processedPattern, RE2::Quiet);
      VELOX_USER_CHECK(
          re_->ok(),
          "Invalid regular expression {}: {}.",
          processedPattern,
          re_->error());

      if (replacement) {
        // Only when both the 'replacement' and 'pattern' are constants can they
        // be processed during initialization; otherwise, each row needs to be
        // processed separately.
        constantReplacement_ =
            prepareRegexpReplaceReplacement(re_.value(), *replacement);
      }
    }
    cache_.setMaxCompiledRegexes(config.exprMaxCompiledRegexes());
  }

  void call(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement) {
    call(result, stringInput, pattern, replacement, 1);
  }

  void call(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement,
      const arg_type<int32_t>& position) {
    if (performChecks(
            result, stringInput, pattern, replacement, position - 1)) {
      return;
    }
    size_t start = functions::stringImpl::cappedByteLength<false>(
        stringInput, position - 1);
    if (start > stringInput.size() + 1) {
      result = stringInput;
      return;
    }
    performReplace(result, stringInput, pattern, replacement, start);
  }

  void callAscii(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement) {
    callAscii(result, stringInput, pattern, replacement, 1);
  }

  void callAscii(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replacement,
      const arg_type<int32_t>& position) {
    if (performChecks(
            result, stringInput, pattern, replacement, position - 1)) {
      return;
    }
    performReplace(result, stringInput, pattern, replacement, position - 1);
  }

 private:
  bool performChecks(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replace,
      const arg_type<int32_t>& position) {
    VELOX_USER_CHECK_GE(
        position + 1, 1, "regexp_replace requires a position >= 1");
    if (position > stringInput.size()) {
      result = stringInput;
      return true;
    }

    if (stringInput.size() == 0 && pattern.size() == 0 && position == 1) {
      result = replace;
      return true;
    }
    return false;
  }

  void performReplace(
      out_type<Varchar>& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern,
      const arg_type<Varchar>& replace,
      const arg_type<int32_t>& position) {
    auto& re = ensurePattern(pattern);
    const auto& processedReplacement = constantReplacement_.has_value()
        ? constantReplacement_.value()
        : prepareRegexpReplaceReplacement(re, replace);

    std::string prefix(stringInput.data(), position);
    std::string targetString(
        stringInput.data() + position, stringInput.size() - position);

    RE2::GlobalReplace(&targetString, re, processedReplacement);
    result = prefix + targetString;
  }

  RE2& ensurePattern(const arg_type<Varchar>& pattern) {
    if (re_.has_value()) {
      return re_.value();
    }
    auto processedPattern = prepareRegexpReplacePattern(pattern);
    return *cache_.findOrCompile(StringView(processedPattern));
  }

  // Used when pattern is constant.
  std::optional<RE2> re_;

  // Used when replacement is constant.
  std::optional<std::string> constantReplacement_;

  // Used when pattern is not constant.
  detail::ReCache cache_;
};

} // namespace

// These functions delegate to the RE2-based implementations in
// velox/functions/lib/Re2Functions.h.
std::shared_ptr<exec::VectorFunction> makeRLike(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config) {
  return makeRe2Search(name, inputArgs, config);
}

std::vector<std::shared_ptr<exec::FunctionSignature>> rlikeSignatures() {
  // varchar|unknown, constant varchar|unknown -> boolean
  std::vector<std::shared_ptr<exec::FunctionSignature>> signatures;
  for (const auto* input : {"varchar", "unknown"}) {
    for (const auto* pattern : {"varchar", "unknown"}) {
      signatures.push_back(
          exec::FunctionSignatureBuilder()
              .returnType("boolean")
              .argumentType(input)
              .constantArgumentType(pattern)
              .build());
    }
  }
  return signatures;
}

std::shared_ptr<exec::VectorFunction> makeRegexExtract(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config) {
  return makeRe2Extract(name, inputArgs, config, /*emptyNoMatch=*/true);
}

std::vector<std::shared_ptr<exec::FunctionSignature>>
regexpExtractSignatures() {
  // varchar, constant varchar -> varchar
  // varchar, constant varchar, integer|bigint -> varchar
  std::vector<std::shared_ptr<exec::FunctionSignature>> signatures{
      exec::FunctionSignatureBuilder()
          .returnType("varchar")
          .argumentType("varchar")
          .constantArgumentType("varchar")
          .build()};
  for (const auto* groupId : {"bigint", "integer"}) {
    signatures.push_back(
        exec::FunctionSignatureBuilder()
            .returnType("varchar")
            .argumentType("varchar")
            .constantArgumentType("varchar")
            .argumentType(groupId)
            .build());
  }
  return signatures;
}

void registerRegexpReplace(const std::string& prefix) {
  registerFunction<RegexpReplaceFunction, Varchar, Varchar, Varchar, Varchar>(
      {prefix + "regexp_replace"});
  registerFunction<
      RegexpReplaceFunction,
      Varchar,
      Varchar,
      Varchar,
      Varchar,
      int32_t>({prefix + "regexp_replace"});
}

template <typename T>
struct RegexpInstrFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  FOLLY_ALWAYS_INLINE void initialize(
      const std::vector<TypePtr>& /*inputTypes*/,
      const core::QueryConfig& config,
      const arg_type<Varchar>* /*stringInput*/,
      const arg_type<Varchar>* pattern) {
    if (pattern) {
      const auto processedPattern = prepareRegexpReplacePattern(*pattern);
      re_.emplace(processedPattern, RE2::Quiet);
      VELOX_USER_CHECK(
          re_->ok(),
          "Invalid regular expression {}: {}.",
          processedPattern,
          re_->error());
    }
    cache_.setMaxCompiledRegexes(config.exprMaxCompiledRegexes());
  }

  FOLLY_ALWAYS_INLINE void call(
      int32_t& result,
      const arg_type<Varchar>& stringInput,
      const arg_type<Varchar>& pattern) {
    const re2::StringPiece input(stringInput.data(), stringInput.size());
    const RE2& re = re_.has_value() ? re_.value() : getOrCompileRegex(pattern);

    re2::StringPiece match;
    if (re.Match(input, 0, input.size(), RE2::UNANCHORED, &match, 1)) {
      const size_t byteOffset =
          static_cast<size_t>(match.data() - input.data());
      if (byteOffset == 0) {
        result = 1;
      } else {
        const int64_t charCount =
            functions::stringCore::lengthUnicode(input.data(), byteOffset);
        VELOX_USER_CHECK_LE(
            charCount,
            static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1,
            "regexp_instr: string has too many characters for int32_t result");
        result = static_cast<int32_t>(charCount + 1);
      }
    } else {
      result = 0;
    }
  }

 private:
  const RE2& getOrCompileRegex(const arg_type<Varchar>& pattern) {
    processedPatternBuf_ = prepareRegexpReplacePattern(pattern);
    return *cache_.findOrCompile(StringView(processedPatternBuf_));
  }

  std::optional<RE2> re_;
  detail::ReCache cache_{0};
  std::string processedPatternBuf_;
};

void registerRegexpInstr(const std::string& prefix) {
  registerFunction<RegexpInstrFunction, int32_t, Varchar, Varchar>(
      {prefix + "regexp_instr"});
}

} // namespace facebook::velox::functions::sparksql
