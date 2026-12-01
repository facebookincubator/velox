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

/// Creates the aggregator of 'aggregation' for column 'column' of type 'type'
/// if its function builds a collection from the input values of a key:
/// 'listagg', 'collect', 'merge_map', 'merge_map_with_keytime', 'nested_update'
/// and 'nested_partial_update'. Returns nullptr for other functions. Throws a
/// user error for a type the function does not take or an option it rejects.
std::unique_ptr<PaimonFieldAggregator> createCollectionAggregator(
    const PaimonTableHandle::MergeOptions::FieldAggregation& aggregation,
    const std::string& column,
    const TypePtr& type);

} // namespace facebook::velox::connector::paimon::aggregate
