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

#include "velox/type/TypeCoercer.h"

namespace facebook::velox::functions::sparksql {

/// Coercion rule set for Spark SQL: legacy mode, or ANSI mode with
/// 'ansiEnabled' (spark.sql.ansi.enabled). Returned coercer is a singleton.
///
/// Widening rules unify types as Spark's findWiderTypeForTwo does: numbers in
/// the order TINYINT < SMALLINT < INTEGER < BIGINT < REAL < DOUBLE, integers
/// to decimals, DATE to TIMESTAMP, and a string with another type to VARCHAR
/// (legacy) or to that type (ANSI; BIGINT for integers, DOUBLE for REAL).
/// Non-widening rules add the casts Spark makes only to a function's declared
/// argument type: numeric narrowing, VARCHAR to other types and any type to
/// VARCHAR.
const TypeCoercer& typeCoercer(bool ansiEnabled);

} // namespace facebook::velox::functions::sparksql
