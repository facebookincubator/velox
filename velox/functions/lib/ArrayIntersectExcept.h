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

/// Returns the signatures of the function made by makeArrayIntersect():
/// array(T), array(T) -> array(T) and array(array(T)) -> array(T).
std::vector<std::shared_ptr<exec::FunctionSignature>>
arrayIntersectSignatures();

/// Makes a function that returns the elements in the intersection of two
/// arrays, or of all the arrays in an array of arrays, without duplicates.
std::shared_ptr<exec::VectorFunction> makeArrayIntersect(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config);

/// Returns the signatures of the function made by makeArrayExcept():
/// array(T), array(T) -> array(T).
std::vector<std::shared_ptr<exec::FunctionSignature>> arrayExceptSignatures();

/// Makes a function that returns the elements in the first array but not in
/// the second array, without duplicates.
std::shared_ptr<exec::VectorFunction> makeArrayExcept(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config);

/// Returns the signatures of the function made by makeArraysOverlap():
/// array(T), array(T) -> boolean.
std::vector<std::shared_ptr<exec::FunctionSignature>> arraysOverlapSignatures();

/// Makes a function that returns true if two arrays have a non-null element in
/// common. If they do not, returns NULL when either array has a NULL element
/// and false otherwise.
std::shared_ptr<exec::VectorFunction> makeArraysOverlap(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config);

} // namespace facebook::velox::functions
