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

#include "velox/expression/VectorFunction.h"

namespace facebook::velox::functions {

/// Returns the signatures of the function made by makeArrayPosition():
/// array(T), T -> bigint and array(T), T, bigint -> bigint.
std::vector<std::shared_ptr<exec::FunctionSignature>> arrayPositionSignatures();

/// Makes a function that returns the 1-based position of the first occurrence
/// of the element in the array, or 0 if not found. The optional third argument
/// selects the n-th occurrence instead, counting from the end if negative.
std::unique_ptr<exec::VectorFunction> makeArrayPosition();

} // namespace facebook::velox::functions
