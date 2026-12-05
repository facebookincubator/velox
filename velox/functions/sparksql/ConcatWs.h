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

#include "velox/expression/FunctionCallToSpecialForm.h"

namespace facebook::velox::functions::sparksql {

class ConcatWsCallToSpecialForm : public exec::FunctionCallToSpecialForm {
 public:
  TypePtr resolveType(const std::vector<TypePtr>& argTypes) override;

  exec::ExprPtr constructSpecialForm(
      const TypePtr& type,
      std::vector<exec::ExprPtr>&& args,
      bool trackCpuUsage,
      const core::QueryConfig& config) override;

  exec::VectorFunctionMetadata metadata() const override {
    return exec::VectorFunctionMetadataBuilder()
        .defaultNullBehavior(false)
        .build();
  }

  /// Returns the signature for a varchar separator followed by any number of
  /// varchar values. Array arguments, which the form also accepts, are left
  /// out.
  const std::vector<exec::FunctionSignaturePtr>& signatures() const override;

  static constexpr const char* kConcatWs = "concat_ws";
};
} // namespace facebook::velox::functions::sparksql
