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

/// Merges serialized Apache DataSketches HLL sketches as the hll_sketch
/// aggregate function of Paimon Java 1.4.1 does, with the DataSketches Java
/// 4.2.0 that Paimon bundles.
class PaimonHllSketch {
 public:
  /// Returns the union of 'accumulator' and 'input' as Paimon's
  /// HllSketchUtil.union returns it. A union sized by the lgK (log2 number of
  /// registers) of 'input' takes 'input', then 'accumulator', and returns its
  /// result as a compact HLL_4 sketch. Takes sketches in list, set and HLL
  /// modes, of types HLL_4, HLL_6 and HLL_8, compact or updatable. As in
  /// Java, only the lgK of 'input' is range-checked, and 'accumulator' is
  /// read first, so its errors come first.
  ///
  /// Throws a user error with Java's message for bytes that Java rejects.
  /// Velox also throws a user error, with a message of its own, where Java
  /// fails in other ways:
  /// - Sketches cut short, and lists of more than 8 coupons. Java reports
  ///   most of them with a bounds error of its memory, and reads past the end
  ///   of compact sets, exceptions and inputs shorter than 4 bytes.
  /// - Invalid preambles. Java reports them with a dump of the preamble.
  /// - Modes and types of 3, lgK values whose arrays Java cannot allocate or
  ///   index, and hash tables of negative size. Java fails on them with JDK
  ///   exceptions.
  /// - HLL_4 registers that mark an exception in a sketch without
  ///   exceptions. Java fails with a NullPointerException.
  /// - Sets whose coupon count is below their number of coupons. Java writes
  ///   past the end of its result.
  static std::string merge(
      std::string_view accumulator,
      std::string_view input);
};

} // namespace facebook::velox::connector::paimon
