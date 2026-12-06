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

#include <string_view>

namespace facebook::velox::exec {

/// Names of a fixed point's runtime stats, which its task's stats carry on
/// the FixedPointNode's operator.
struct FixedPointStatNames {
  /// Number of iterations the loop ran, recorded once per task. The loop's
  /// duration is the operator's blocked time.
  static constexpr std::string_view kNumIterations = "numIterations";

  /// Wall time to create the loop's state and run its initial plans.
  static constexpr std::string_view kInitWallNanos = "initWallNanos";

  /// Wall time of the loop's iterations, one value per iteration: its body,
  /// state write and convergence check. The sum is the total; min and max are
  /// the fastest and slowest iterations.
  static constexpr std::string_view kIterationWallNanos = "iterationWallNanos";

  /// Present when the loop ran maxIterations without converging, although it
  /// checks for convergence (errorWhenMaxIterationReached=false).
  static constexpr std::string_view kMaxIterationsReached =
      "maxIterationsReached";
};

} // namespace facebook::velox::exec
