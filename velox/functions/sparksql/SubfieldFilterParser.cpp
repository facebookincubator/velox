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
#include "velox/functions/sparksql/SubfieldFilterParser.h"

namespace facebook::velox::functions::sparksql {

SubfieldFilterParser::SubfieldFilterParser(const std::string& prefix)
    : DefaultSubfieldFilterParser({
          {prefix + "equalto", FunctionKind::kEqual},
          {prefix + "lessthan", FunctionKind::kLessThan},
          {prefix + "lessthanorequal", FunctionKind::kLessThanOrEqual},
          {prefix + "greaterthan", FunctionKind::kGreaterThan},
          {prefix + "greaterthanorequal", FunctionKind::kGreaterThanOrEqual},
          {prefix + "between", FunctionKind::kBetween},
          {prefix + "in", FunctionKind::kIn},
          {prefix + "isnull", FunctionKind::kIsNull},
          {prefix + "isnotnull", FunctionKind::kIsNotNull},
          {prefix + "not", FunctionKind::kNot},
          {prefix + "rand", FunctionKind::kRand},
          {prefix + "random", FunctionKind::kRand},
      }) {}

} // namespace facebook::velox::functions::sparksql
