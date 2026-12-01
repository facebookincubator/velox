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

#include "velox/expression/PrestoCastHooks.h"

namespace facebook::velox::functions::flinksql {

/// Provides cast hooks following Flink semantics. Identical to Presto's hooks
/// except that a fraction is cut toward zero, not rounded, when casting a
/// DECIMAL, REAL or DOUBLE to an integer type (CAST(2.5 AS INT) is 2).
class FlinkCastHooks : public exec::PrestoCastHooks {
 public:
  using exec::PrestoCastHooks::PrestoCastHooks;

  /// Cuts the fraction of a DECIMAL toward zero when casting to an integer
  /// type.
  bool truncate() const override {
    return true;
  }

  /// Cuts the fraction of a REAL or DOUBLE toward zero when casting to an
  /// integer type.
  exec::PolicyType getPolicy() const override {
    return exec::PolicyType::FlinkCastPolicy;
  }
};

} // namespace facebook::velox::functions::flinksql
