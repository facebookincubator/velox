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

#include <cstdint>
#include <optional>

namespace facebook::velox::core {

/// Carries facts about the evaluator that expressions are compiled for. A
/// function reads them in initialize(), which runs during compilation.
struct ExprCompilationContext {
  /// See ExecCtx::driverUniqueId().
  std::optional<int64_t> driverUniqueId;

  /// Returns the context of the expressions this thread is compiling, or an
  /// empty context if none.
  static const ExprCompilationContext& current();

  class Scope;
};

/// Makes ExprCompilationContext::current() return 'context' for the lifetime of
/// the scope.
class ExprCompilationContext::Scope {
 public:
  explicit Scope(ExprCompilationContext context);

  ~Scope();

  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  // Value of current() before this scope, restored on exit.
  const ExprCompilationContext saved_;
};

} // namespace facebook::velox::core
