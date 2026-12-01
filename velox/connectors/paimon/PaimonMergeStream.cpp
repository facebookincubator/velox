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
#include "velox/connectors/paimon/PaimonMergeStream.h"

#include <folly/String.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#include "velox/common/base/BitUtil.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::connector::paimon {
namespace {

// Returns 'name' in lowercase if 'lowerCase' is true.
std::string systemColumnName(std::string_view name, bool lowerCase) {
  std::string result{name};
  if (lowerCase) {
    folly::toLowerAscii(result);
  }
  return result;
}

// Returns true if a row of 'vector' is null.
bool hasNulls(const BaseVector& vector) {
  DecodedVector decoded(vector);
  const auto* nulls = decoded.nulls();
  return nulls != nullptr &&
      !bits::isAllSet(nulls, 0, vector.size(), bits::kNotNull);
}

// Checks that the key, _SEQUENCE_NUMBER and _VALUE_KIND columns of a merge
// read have no nulls. Columns missing from the file read as nulls. Paimon
// primary keys are not null, and null keys would merge every row into one key.
void checkMergeColumnsNotNull(
    const RowVector& batch,
    const PaimonMergeLayout& layout,
    std::string_view path) {
  for (column_index_t i = 0; i < layout.numKeys; ++i) {
    VELOX_USER_CHECK(
        !hasNulls(*batch.childAt(i)),
        "Paimon primary-key file must have a non-null {} column: {}",
        layout.type->nameOf(i),
        path);
  }
  VELOX_USER_CHECK(
      !hasNulls(*batch.childAt(layout.sequenceNumberChannel())),
      "Paimon primary-key file must have a non-null _SEQUENCE_NUMBER "
      "column: {}",
      path);
  VELOX_USER_CHECK(
      !hasNulls(*batch.childAt(layout.valueKindChannel())),
      "Paimon primary-key file must have a non-null _VALUE_KIND column: {}",
      path);
}

} // namespace

// static
PaimonMergeLayout PaimonMergeLayout::create(
    const PaimonTableHandle& tableHandle,
    const RowTypePtr& valueColumns,
    bool lowerCaseSystemColumns) {
  const auto& rowType = tableHandle.rowType();
  const auto& keys = tableHandle.nonPartitionPrimaryKeys();
  const auto& partitionKeys = tableHandle.partitionKeys();
  const auto& options = tableHandle.mergeOptions();
  const auto contains = [](const std::vector<std::string>& names,
                           const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };

  PaimonMergeLayout layout;
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  for (const auto& key : keys) {
    names.push_back(key);
    types.push_back(rowType->findChild(key));
    layout.compareFlags.push_back({.nullsFirst = true, .ascending = true});
  }
  layout.numKeys = static_cast<column_index_t>(keys.size());
  // Keys compare equal within a key, and partition columns within a split.
  for (const auto& field : options.sequenceFields) {
    if (contains(keys, field) || contains(partitionKeys, field)) {
      continue;
    }
    names.push_back(field);
    types.push_back(rowType->findChild(field));
    // Paimon Java puts nulls first in either order.
    layout.compareFlags.push_back(
        {.nullsFirst = true, .ascending = options.sequenceFieldsAscending});
  }
  names.push_back(
      systemColumnName(kSequenceNumberColumn, lowerCaseSystemColumns));
  types.push_back(BIGINT());
  layout.compareFlags.push_back({.nullsFirst = true, .ascending = true});
  names.push_back(systemColumnName(kValueKindColumn, lowerCaseSystemColumns));
  types.push_back(TINYINT());
  for (column_index_t i = 0; i < valueColumns->size(); ++i) {
    const auto& name = valueColumns->nameOf(i);
    VELOX_CHECK(
        !contains(names, name), "Duplicate Paimon merge column: {}", name);
    names.push_back(name);
    types.push_back(valueColumns->childAt(i));
  }
  layout.type = ROW(std::move(names), std::move(types));
  return layout;
}

PaimonMergeStream::PaimonMergeStream(
    size_t fileIndex,
    const PaimonDataFile& dataFile,
    std::unique_ptr<connector::FileSplitReader> reader,
    std::unique_ptr<PaimonDeletionVectorReader> deletionVectorReader,
    std::shared_ptr<const PaimonMergeLayout> layout,
    uint64_t batchSize,
    memory::MemoryPool* pool)
    : fileIndex_(fileIndex),
      dataFile_(dataFile),
      reader_(std::move(reader)),
      layout_(std::move(layout)),
      batchSize_(batchSize),
      pool_(pool),
      deletionVectorReader_(std::move(deletionVectorReader)),
      deletedRows_(
          deletionVectorReader_ != nullptr
              ? AlignedBuffer::allocate<uint64_t>(bits::nwords(batchSize), pool)
              : nullptr) {
  // An empty split, such as a missing file the session ignores, has no row
  // reader and adds no rows.
  atEnd_ = reader_->emptySplit();
  if (!atEnd_) {
    skipDeletedRows();
  }
}

namespace {

// Orders the signs of two zeros of a REAL or DOUBLE column as Paimon Java after
// 1.4.1 does: it compares keys and sequence fields with Float.compare and
// Double.compare, which order -0.0 before 0.0, while Velox, like Paimon Java
// 1.4.1, compares them as equal. Returns a negative value if row 'row' of
// 'vector' is -0.0 and row 'otherRow' of 'otherVector' is 0.0, a positive
// value for the reverse, and 0 for other values, nulls and other types.
int32_t compareZeroSigns(
    const BaseVector& vector,
    vector_size_t row,
    const BaseVector& otherVector,
    vector_size_t otherRow) {
  const auto kind = vector.typeKind();
  if (kind != TypeKind::REAL && kind != TypeKind::DOUBLE) {
    return 0;
  }
  if (vector.isNullAt(row) || otherVector.isNullAt(otherRow)) {
    return 0;
  }
  // Widening a REAL to a double keeps the sign of a zero.
  const auto valueAt =
      [kind](const BaseVector& column, vector_size_t index) -> double {
    if (kind == TypeKind::REAL) {
      return column.asUnchecked<SimpleVector<float>>()->valueAt(index);
    }
    return column.asUnchecked<SimpleVector<double>>()->valueAt(index);
  };
  const auto value = valueAt(vector, row);
  const auto otherValue = valueAt(otherVector, otherRow);
  if (value != 0 || otherValue != 0) {
    return 0;
  }
  return static_cast<int32_t>(std::signbit(otherValue)) -
      static_cast<int32_t>(std::signbit(value));
}

} // namespace

int32_t PaimonMergeStream::compare(const MergeStream& other) const {
  const auto& otherStream = static_cast<const PaimonMergeStream&>(other);
  const auto& compareFlags = layout_->compareFlags;
  VELOX_DCHECK_EQ(orderColumns_.size(), compareFlags.size());
  VELOX_DCHECK_EQ(otherStream.orderColumns_.size(), compareFlags.size());
  for (column_index_t i = 0; i < compareFlags.size(); ++i) {
    const auto& flags = compareFlags[i];
    // NOLINTNEXTLINE(facebook-hte-MemberUncheckedArrayBounds)
    const auto& column = *orderColumns_[i];
    // NOLINTNEXTLINE(facebook-hte-ParameterUncheckedArrayBounds)
    const auto& otherColumn = *otherStream.orderColumns_[i];
    const auto result =
        column.compare(&otherColumn, row_, otherStream.row_, flags).value();
    if (result != 0) {
      return result;
    }
    const auto zeroSignResult =
        compareZeroSigns(column, row_, otherColumn, otherStream.row_);
    if (zeroSignResult != 0) {
      return flags.ascending ? zeroSignResult : -zeroSignResult;
    }
  }
  // Rows of a key tie on sequence number when two writers of a bucket restore
  // the same snapshot, since each numbers its rows from the largest sequence
  // number in the bucket. Like Paimon Java after 1.4.1, a DELETE or
  // UPDATE_BEFORE row then comes before an INSERT or UPDATE_AFTER row, so
  // deduplicate returns the latter. The file order breaks the remaining ties,
  // which keeps the result deterministic. Each file has one stream, and the
  // merge never compares a stream with itself.
  const auto retract = isRetract();
  if (retract != otherStream.isRetract()) {
    return retract ? -1 : 1;
  }
  VELOX_DCHECK_NE(fileIndex_, otherStream.fileIndex_);
  return fileIndex_ < otherStream.fileIndex_ ? -1 : 1;
}

bool PaimonMergeStream::hasSameKey(const RowVector& batch, vector_size_t row)
    const {
  for (column_index_t i = 0; i < layout_->numKeys; ++i) {
    const auto& column = *batch_->childAt(i);
    const auto& otherColumn = *batch.childAt(i);
    if (!column.equalValueAt(&otherColumn, row_, row) ||
        compareZeroSigns(column, row_, otherColumn, row) != 0) {
      return false;
    }
  }
  return true;
}

bool PaimonMergeStream::isRetract() const {
  return paimon::isRetract(rowKind());
}

void PaimonMergeStream::skipDeletedRows() {
  for (;;) {
    if (row_ == numBatchRows_ && !loadBatch()) {
      atEnd_ = true;
      return;
    }
    if (!hasDeletedRows_ ||
        !bits::isBitSet(deletedRows_->as<uint64_t>(), row_)) {
      return;
    }
    ++row_;
  }
}

bool PaimonMergeStream::loadBatch() {
  batchStartRow_ += numBatchRows_;
  row_ = 0;
  // Reuses the previous batch unless the current key still refers to it.
  VectorPtr output = std::move(batch_);
  if (output == nullptr || output.use_count() > 1) {
    output = BaseVector::create(layout_->type, 0, pool_);
  }
  numBatchRows_ = static_cast<vector_size_t>(reader_->next(batchSize_, output));
  // The row count in the metadata of the file sizes its row selection, so the
  // file must have exactly that many rows. Checking each batch fails before a
  // row past the count can be selected.
  if (numBatchRows_ == 0) {
    VELOX_USER_CHECK_EQ(
        batchStartRow_,
        dataFile_.rowCount,
        "Paimon data file row count must match its metadata: {}",
        dataFile_.path);
    return false;
  }
  VELOX_USER_CHECK_LE(
      batchStartRow_ + numBatchRows_,
      dataFile_.rowCount,
      "Paimon data file row count must match its metadata: {}",
      dataFile_.path);
  batch_ = std::static_pointer_cast<RowVector>(output);
  VELOX_CHECK_EQ(batch_->size(), numBatchRows_);
  for (auto& child : batch_->children()) {
    child = BaseVector::loadedVectorShared(child);
  }
  checkMergeColumnsNotNull(*batch_, *layout_, dataFile_.path);
  rowKinds_ = batch_->childAt(layout_->valueKindChannel())
                  ->asChecked<SimpleVector<int8_t>>();
  orderColumns_.clear();
  for (column_index_t i = 0; i < layout_->compareFlags.size(); ++i) {
    orderColumns_.push_back(batch_->childAt(i).get());
  }

  hasDeletedRows_ =
      deletionVectorReader_ != nullptr && !deletionVectorReader_->noMoreData();
  if (hasDeletedRows_) {
    std::memset(
        deletedRows_->asMutable<uint64_t>(),
        0,
        bits::nwords(numBatchRows_) * sizeof(uint64_t));
    deletionVectorReader_->readDeletePositions(
        batchStartRow_, numBatchRows_, deletedRows_);
  }
  return true;
}

} // namespace facebook::velox::connector::paimon
