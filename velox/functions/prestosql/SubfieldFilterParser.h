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

#include "velox/expression/ExprToSubfieldFilter.h"

namespace facebook::velox::functions::prestosql {

/// Converts predicates on Presto functions into subfield filters.
class SubfieldFilterParser : public exec::DefaultSubfieldFilterParser {
 public:
  /// @param prefix The prefix Presto functions are registered with.
  explicit SubfieldFilterParser(const std::string& prefix);
};

} // namespace facebook::velox::functions::prestosql
