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
#include <vector>

#include "velox/vector/ComplexVector.h"
#include "velox/vector/SelectivityVector.h"

namespace facebook::velox::exec {

/// Selects the rows of a received exchange page to keep, so that several
/// readers of the same partition each read a disjoint part of it. An exchange
/// source attaches a filter to the pages it receives
/// (SerializedPageBase::setRowFilter()), and the Exchange operator applies it
/// to the rows it deserializes from them. A filter must select the same rows
/// on every read of the same page.
class ExchangeRowFilter {
 public:
  virtual ~ExchangeRowFilter() = default;

  /// Deselects in 'rows' the rows of 'input' in [begin, end) that the filter
  /// drops. Row 'begin' of 'input' is row 'firstRowInPage' of its page.
  virtual void apply(
      const RowVector& input,
      vector_size_t begin,
      vector_size_t end,
      int64_t firstRowInPage,
      SelectivityVector& rows) const = 0;
};

/// Keeps row r of a page if (pageHash + r) % numParts == part. 'pageHash' is
/// a fixed hash of the page's identity, e.g. its producer and sequence number,
/// so that parts 0 to numParts - 1 are disjoint, cover the page, and do not
/// depend on the order pages arrive in. Part i of N is parts i and i + N of
/// 2N.
class RowPartFilter : public ExchangeRowFilter {
 public:
  RowPartFilter(uint64_t pageHash, int32_t numParts, int32_t part);

  void apply(
      const RowVector& input,
      vector_size_t begin,
      vector_size_t end,
      int64_t firstRowInPage,
      SelectivityVector& rows) const override;

 private:
  const uint64_t pageHash_;
  const int32_t numParts_;
  const int32_t part_;
};

/// Keeps row r of a page if (pageHash + r) % numParts == part, as
/// RowPartFilter, and of those the ones whose rank k = (pageHash + r) /
/// numParts among them has (rowPageHash + k) % numRowParts == rowPart. A row
/// part of a row part, even within each page; two RowPartFilters with
/// numParts and numRowParts that share a factor would give some row parts
/// whole pages and others none.
class RowOfRowPartFilter : public ExchangeRowFilter {
 public:
  RowOfRowPartFilter(
      uint64_t pageHash,
      int32_t numParts,
      int32_t part,
      uint64_t rowPageHash,
      int32_t numRowParts,
      int32_t rowPart);

  void apply(
      const RowVector& input,
      vector_size_t begin,
      vector_size_t end,
      int64_t firstRowInPage,
      SelectivityVector& rows) const override;

 private:
  const uint64_t pageHash_;
  const int32_t numParts_;
  const int32_t part_;
  const uint64_t rowPageHash_;
  const int32_t numRowParts_;
  const int32_t rowPart_;
};

/// Keeps the rows whose key hash modulo 'numParts' is 'part'. Keeps every key
/// whole, so the same part of both inputs of a join match. The hash combines
/// the hashes of the key columns starting from 'seed' and mixes the result; it
/// must differ from the partition function of the shuffle, or every row of a
/// partition would fall in one part.
class KeyHashPartFilter : public ExchangeRowFilter {
 public:
  KeyHashPartFilter(
      std::vector<column_index_t> keyChannels,
      uint64_t seed,
      int32_t numParts,
      int32_t part);

  void apply(
      const RowVector& input,
      vector_size_t begin,
      vector_size_t end,
      int64_t firstRowInPage,
      SelectivityVector& rows) const override;

  /// Returns the hash of row 'row' of 'input' that the filter divides by.
  uint64_t hashRow(const RowVector& input, vector_size_t row) const;

 private:
  const std::vector<column_index_t> keyChannels_;
  const uint64_t seed_;
  const int32_t numParts_;
  const int32_t part_;
};

/// Keeps the rows that every one of 'filters' keeps, e.g. a key hash part
/// divided further by row.
class ConjunctRowFilter : public ExchangeRowFilter {
 public:
  explicit ConjunctRowFilter(
      std::vector<std::shared_ptr<const ExchangeRowFilter>> filters);

  void apply(
      const RowVector& input,
      vector_size_t begin,
      vector_size_t end,
      int64_t firstRowInPage,
      SelectivityVector& rows) const override;

 private:
  const std::vector<std::shared_ptr<const ExchangeRowFilter>> filters_;
};

} // namespace facebook::velox::exec
