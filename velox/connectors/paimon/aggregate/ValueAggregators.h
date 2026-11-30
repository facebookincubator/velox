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

#include <memory>
#include <string>

#include "velox/connectors/paimon/PaimonFieldAggregator.h"

namespace facebook::velox::connector::paimon::aggregate {

/// Creates the aggregator of 'function' for column 'column' of type 'type' if
/// the function computes a value from the input values of a key: 'sum',
/// 'product', 'bool_and' and 'bool_or'. Returns nullptr for other functions.
/// Throws a user error for a type the function does not take.
std::unique_ptr<PaimonFieldAggregator> createValueAggregator(
    const std::string& function,
    const std::string& column,
    const TypePtr& type);

} // namespace facebook::velox::connector::paimon::aggregate
