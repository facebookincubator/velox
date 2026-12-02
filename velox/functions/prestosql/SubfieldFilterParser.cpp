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
#include "velox/functions/prestosql/SubfieldFilterParser.h"

namespace facebook::velox::functions::prestosql {

// 'in' and 'is_null' are registered without the prefix.
SubfieldFilterParser::SubfieldFilterParser(const std::string& prefix)
    : DefaultSubfieldFilterParser({
          {prefix + "eq", FunctionKind::kEqual},
          {prefix + "neq", FunctionKind::kNotEqual},
          {prefix + "lt", FunctionKind::kLessThan},
          {prefix + "lte", FunctionKind::kLessThanOrEqual},
          {prefix + "gt", FunctionKind::kGreaterThan},
          {prefix + "gte", FunctionKind::kGreaterThanOrEqual},
          {prefix + "between", FunctionKind::kBetween},
          {"in", FunctionKind::kIn},
          {"is_null", FunctionKind::kIsNull},
          {prefix + "not", FunctionKind::kNot},
          {prefix + "rand", FunctionKind::kRand},
          {prefix + "random", FunctionKind::kRand},
      }) {}

} // namespace facebook::velox::functions::prestosql
