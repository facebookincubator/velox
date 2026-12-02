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

#include "velox/core/ExprCompilationContext.h"

namespace facebook::velox::core {
namespace {
thread_local ExprCompilationContext currentContext;
} // namespace

// static
const ExprCompilationContext& ExprCompilationContext::current() {
  return currentContext;
}

ExprCompilationContext::Scope::Scope(ExprCompilationContext context)
    : saved_(currentContext) {
  currentContext = std::move(context);
}

ExprCompilationContext::Scope::~Scope() {
  currentContext = saved_;
}

} // namespace facebook::velox::core
