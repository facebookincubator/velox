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
#include "velox/exec/ExchangeRowFilter.h"

#include <folly/hash/Hash.h>

#include "velox/common/base/BitUtil.h"

namespace facebook::velox::exec {
namespace {
void checkPart(int32_t numParts, int32_t part) {
  VELOX_CHECK_GT(numParts, 0);
  VELOX_CHECK_GE(part, 0);
  VELOX_CHECK_LT(part, numParts);
}
} // namespace

RowPartFilter::RowPartFilter(uint64_t pageHash, int32_t numParts, int32_t part)
    : pageHash_{pageHash}, numParts_{numParts}, part_{part} {
  checkPart(numParts_, part_);
}

void RowPartFilter::apply(
    const RowVector& /*input*/,
    vector_size_t begin,
    vector_size_t end,
    int64_t firstRowInPage,
    SelectivityVector& rows) const {
  for (auto row = begin; row < end; ++row) {
    const uint64_t rowInPage = firstRowInPage + (row - begin);
    if ((pageHash_ + rowInPage) % numParts_ != part_) {
      rows.setValid(row, false);
    }
  }
  rows.updateBounds();
}

RowOfRowPartFilter::RowOfRowPartFilter(
    uint64_t pageHash,
    int32_t numParts,
    int32_t part,
    uint64_t rowPageHash,
    int32_t numRowParts,
    int32_t rowPart)
    : pageHash_{pageHash},
      numParts_{numParts},
      part_{part},
      rowPageHash_{rowPageHash},
      numRowParts_{numRowParts},
      rowPart_{rowPart} {
  checkPart(numParts_, part_);
  checkPart(numRowParts_, rowPart_);
}

void RowOfRowPartFilter::apply(
    const RowVector& /*input*/,
    vector_size_t begin,
    vector_size_t end,
    int64_t firstRowInPage,
    SelectivityVector& rows) const {
  for (auto row = begin; row < end; ++row) {
    const uint64_t position = pageHash_ + firstRowInPage + (row - begin);
    if (position % numParts_ != part_ ||
        (rowPageHash_ + position / numParts_) % numRowParts_ != rowPart_) {
      rows.setValid(row, false);
    }
  }
  rows.updateBounds();
}

KeyHashPartFilter::KeyHashPartFilter(
    std::vector<column_index_t> keyChannels,
    uint64_t seed,
    int32_t numParts,
    int32_t part)
    : keyChannels_{std::move(keyChannels)},
      seed_{seed},
      numParts_{numParts},
      part_{part} {
  VELOX_CHECK(!keyChannels_.empty());
  checkPart(numParts_, part_);
}

uint64_t KeyHashPartFilter::hashRow(const RowVector& input, vector_size_t row)
    const {
  uint64_t hash = seed_;
  for (const auto channel : keyChannels_) {
    hash = bits::hashMix(hash, input.childAt(channel)->hashValueAt(row));
  }
  return folly::hash::twang_mix64(hash);
}

void KeyHashPartFilter::apply(
    const RowVector& input,
    vector_size_t begin,
    vector_size_t end,
    int64_t /*firstRowInPage*/,
    SelectivityVector& rows) const {
  for (auto row = begin; row < end; ++row) {
    if (hashRow(input, row) % numParts_ != part_) {
      rows.setValid(row, false);
    }
  }
  rows.updateBounds();
}

ConjunctRowFilter::ConjunctRowFilter(
    std::vector<std::shared_ptr<const ExchangeRowFilter>> filters)
    : filters_{std::move(filters)} {
  VELOX_CHECK(!filters_.empty());
}

void ConjunctRowFilter::apply(
    const RowVector& input,
    vector_size_t begin,
    vector_size_t end,
    int64_t firstRowInPage,
    SelectivityVector& rows) const {
  for (const auto& filter : filters_) {
    filter->apply(input, begin, end, firstRowInPage, rows);
  }
}

} // namespace facebook::velox::exec
