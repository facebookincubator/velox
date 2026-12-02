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

#include <string>
#include <string_view>

namespace facebook::velox::connector::paimon {

/// Merges serialized Apache DataSketches theta sketches as the theta_sketch
/// aggregate function of Paimon Java 1.4.1 does, with the DataSketches Java
/// 4.2.0 that Paimon bundles.
class PaimonThetaSketch {
 public:
  /// Returns the union of 'accumulator' and 'input' as Paimon's
  /// ThetaSketch.union returns it: a union of 4,096 nominal entries and the
  /// default seed takes 'accumulator', then 'input', and serializes its result
  /// as an ordered compact sketch. Takes sketches of serialization versions 1
  /// to 4, compressed ones included, and skips images shorter than 16 bytes
  /// as Java does. Throws a user error for bytes that Java rejects, and for
  /// compressed sketches cut short. Other sketches cut short, which Java reads
  /// past the end of, fail in the stream that reads them.
  static std::string merge(
      std::string_view accumulator,
      std::string_view input);
};

} // namespace facebook::velox::connector::paimon
