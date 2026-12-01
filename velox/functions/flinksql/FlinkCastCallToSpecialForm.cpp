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
#include "velox/functions/flinksql/FlinkCastCallToSpecialForm.h"

#include "velox/functions/flinksql/FlinkCastHooks.h"

namespace facebook::velox::functions::flinksql {

exec::ExprPtr FlinkCastCallToSpecialForm::constructSpecialForm(
    const TypePtr& type,
    std::vector<exec::ExprPtr>&& compiledChildren,
    bool trackCpuUsage,
    const core::QueryConfig& config) {
  VELOX_CHECK_EQ(
      compiledChildren.size(),
      1,
      "CAST statements expect exactly 1 argument, received {}.",
      compiledChildren.size());
  return std::make_shared<exec::CastExpr>(
      type,
      std::move(compiledChildren[0]),
      trackCpuUsage,
      /*isTryCast=*/false,
      std::make_shared<FlinkCastHooks>(config));
}

exec::ExprPtr FlinkTryCastCallToSpecialForm::constructSpecialForm(
    const TypePtr& type,
    std::vector<exec::ExprPtr>&& compiledChildren,
    bool trackCpuUsage,
    const core::QueryConfig& config) {
  VELOX_CHECK_EQ(
      compiledChildren.size(),
      1,
      "TRY CAST statements expect exactly 1 argument, received {}.",
      compiledChildren.size());
  return std::make_shared<exec::CastExpr>(
      type,
      std::move(compiledChildren[0]),
      trackCpuUsage,
      /*isTryCast=*/true,
      std::make_shared<FlinkCastHooks>(config));
}

} // namespace facebook::velox::functions::flinksql
