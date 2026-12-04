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

#include "velox/vector/tests/utils/VectorMaker.h"

namespace facebook::velox::test {

// static
namespace {

// Returns the names of 'numColumns' columns: c0, c1, ...
std::vector<std::string> columnNames(size_t numColumns) {
  std::vector<std::string> names;
  names.reserve(numColumns);
  for (size_t i = 0; i < numColumns; ++i) {
    names.push_back(fmt::format("c{}", i));
  }
  return names;
}

} // namespace

RowTypePtr VectorMaker::rowType(std::vector<TypePtr>&& types) {
  auto names = columnNames(types.size());
  return ROW(std::move(names), std::move(types));
}

VectorMaker::JsonRows VectorMaker::parseJsonRows(
    const std::vector<std::string>& jsonRows,
    size_t numTypes,
    const RowTypePtr& rowType) {
  std::vector<folly::dynamic> rows;
  rows.reserve(jsonRows.size());
  std::optional<size_t> numFields;
  if (rowType != nullptr) {
    numFields = rowType->size();
  }
  for (const auto& jsonRow : jsonRows) {
    VELOX_CHECK(!jsonRow.empty(), "A JSON row must not be empty");
    rows.push_back(folly::parseJson(jsonRow));
    const auto& row = rows.back();
    if (row.isNull()) {
      continue;
    }
    VELOX_CHECK(
        row.isArray(), "A row must be a JSON array or null: {}", jsonRow);
    if (!numFields.has_value()) {
      numFields = row.size();
    }
    VELOX_CHECK_EQ(
        row.size(), *numFields, "Rows must have the same number of fields");
  }
  VELOX_CHECK(
      numFields.has_value(),
      "Without a row type, at least one row must be non-null");
  if (numTypes > 1) {
    VELOX_CHECK_EQ(
        *numFields, numTypes, "A row must have one value per field type");
  }
  return {std::move(rows), *numFields};
}

RowVectorPtr VectorMaker::rowVectorFromJsonFields(
    const std::vector<folly::dynamic>& rows,
    const RowTypePtr& rowType,
    const std::vector<VectorPtr>& children) {
  auto result = rowType != nullptr ? rowVector(rowType->names(), children)
                                   : rowVector(children);
  for (size_t i = 0; i < rows.size(); ++i) {
    if (rows[i].isNull()) {
      result->setNull(static_cast<vector_size_t>(i), true);
    }
  }
  return result;
}

RowVectorPtr VectorMaker::rowVector(const std::vector<VectorPtr>& children) {
  return rowVector(columnNames(children.size()), children);
}

RowVectorPtr VectorMaker::rowVector(
    std::vector<std::string> childNames,
    const std::vector<VectorPtr>& children) {
  std::vector<TypePtr> childTypes;
  childTypes.resize(children.size());
  for (int i = 0; i < children.size(); i++) {
    childTypes[i] = children[i]->type();
  }
  auto rowType = ROW(std::move(childNames), std::move(childTypes));
  const size_t vectorSize = children.empty() ? 0 : children.front()->size();

  return std::make_shared<RowVector>(
      pool_, rowType, BufferPtr(nullptr), vectorSize, children);
}

RowVectorPtr VectorMaker::rowVector(
    const RowTypePtr& rowType,
    vector_size_t size) {
  return std::make_shared<RowVector>(
      pool_, rowType, BufferPtr(nullptr), size, std::vector<VectorPtr>{});
}

vector_size_t VectorMaker::createOffsetsAndSizes(
    vector_size_t size,
    std::function<vector_size_t(vector_size_t /* row */)> sizeAt,
    std::function<bool(vector_size_t /*row */)> isNullAt,
    BufferPtr* nulls,
    BufferPtr* offsets,
    BufferPtr* sizes) {
  *offsets = allocateOffsets(size, pool_);
  *sizes = allocateSizes(size, pool_);

  auto rawOffsets = (*offsets)->asMutable<vector_size_t>();
  auto rawSizes = (*sizes)->asMutable<vector_size_t>();

  uint64_t* rawNulls;
  if (isNullAt) {
    *nulls = allocateNulls(size, pool_);
    rawNulls = (*nulls)->asMutable<uint64_t>();
  }

  vector_size_t offset = 0;
  for (vector_size_t i = 0; i < size; ++i) {
    if (isNullAt && isNullAt(i)) {
      bits::setNull(rawNulls, i, true);
      rawOffsets[i] = 0;
      rawSizes[i] = 0;
      continue;
    }
    auto s = sizeAt(i);
    rawOffsets[i] = offset;
    rawSizes[i] = s;
    offset += s;
  }
  return offset;
}

ArrayVectorPtr VectorMaker::allNullArrayVector(
    vector_size_t size,
    const TypePtr& elementType) {
  BufferPtr nulls = allocateNulls(size, pool_, bits::kNull);
  BufferPtr offsets = allocateOffsets(size, pool_);
  BufferPtr sizes = allocateSizes(size, pool_);

  return std::make_shared<ArrayVector>(
      pool_, ARRAY(elementType), nulls, size, offsets, sizes, nullptr);
}

MapVectorPtr VectorMaker::allNullMapVector(
    vector_size_t size,
    const TypePtr& keyType,
    const TypePtr& valueType) {
  BufferPtr nulls = allocateNulls(size, pool_, bits::kNull);
  BufferPtr offsets = allocateOffsets(size, pool_);
  BufferPtr sizes = allocateSizes(size, pool_);

  return std::make_shared<MapVector>(
      pool_,
      MAP(keyType, valueType),
      nulls,
      size,
      offsets,
      sizes,
      nullptr,
      nullptr);
}

namespace {
template <TypeKind kind>
void setNotNullValue(
    const VectorPtr& vector,
    vector_size_t index,
    variant value) {
  using T = typename TypeTraits<kind>::NativeType;

  if constexpr (std::is_same_v<T, StringView>) {
    vector->asFlatVector<T>()->set(
        index, StringView(value.value<const char*>()));
  } else {
    vector->asFlatVector<T>()->set(index, value.value<T>());
  }
}
} // namespace

ArrayVectorPtr VectorMaker::arrayOfRowVector(
    const RowTypePtr& rowType,
    const std::vector<std::vector<variant>>& data) {
  vector_size_t size = data.size();
  BufferPtr offsets = allocateOffsets(size, pool_);
  BufferPtr sizes = allocateSizes(size, pool_);

  auto rawOffsets = offsets->asMutable<vector_size_t>();
  auto rawSizes = sizes->asMutable<vector_size_t>();

  // Count number of elements.
  vector_size_t numElements = 0;
  for (const auto& array : data) {
    numElements += array.size();
  }

  // Create the underlying vector.
  auto rowVector = BaseVector::create<RowVector>(rowType, numElements, pool_);
  for (auto& field : rowVector->children()) {
    field->resize(numElements);
  }

  vector_size_t currentIdx = 0;
  for (const auto& arrayValue : data) {
    *rawSizes++ = arrayValue.size();
    *rawOffsets++ = currentIdx;

    for (auto& arrayElement : arrayValue) {
      if (arrayElement.isNull()) {
        rowVector->setNull(currentIdx, true);
      } else {
        for (auto i = 0; i < rowType->size(); i++) {
          const auto& value = arrayElement.row()[i];
          if (value.isNull()) {
            rowVector->childAt(i)->setNull(currentIdx, true);
          } else {
            VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
                setNotNullValue,
                rowType->childAt(i)->kind(),
                rowVector->childAt(i),
                currentIdx,
                value);
          }
        }
      }
      currentIdx++;
    }
  }

  return std::make_shared<ArrayVector>(
      pool_,
      ARRAY(rowType),
      nullptr,
      size,
      offsets,
      sizes,
      std::move(rowVector),
      0);
}

ArrayVectorPtr VectorMaker::arrayVector(
    const std::vector<vector_size_t>& offsets,
    const VectorPtr& elements,
    const std::vector<vector_size_t>& nulls) {
  const auto size = offsets.size();
  BufferPtr offsetsBuffer = allocateOffsets(size, pool_);
  BufferPtr sizesBuffer = allocateSizes(size, pool_);
  BufferPtr nullsBuffer = nullptr;
  auto rawOffsets = offsetsBuffer->asMutable<vector_size_t>();
  auto rawSizes = sizesBuffer->asMutable<vector_size_t>();

  for (int i = 0; i < size - 1; i++) {
    rawSizes[i] = offsets[i + 1] - offsets[i];
  }
  rawSizes[size - 1] = elements->size() - offsets.back();

  memcpy(rawOffsets, offsets.data(), size * sizeof(vector_size_t));

  if (!nulls.empty()) {
    nullsBuffer = allocateNulls(size, pool_);
    auto rawNulls = nullsBuffer->asMutable<uint64_t>();

    for (int i = 0; i < nulls.size(); i++) {
      bits::setNull(rawNulls, nulls[i]);
    }
  }

  return std::make_shared<ArrayVector>(
      pool_,
      ARRAY(elements->type()),
      nullsBuffer,
      size,
      offsetsBuffer,
      sizesBuffer,
      elements);
}

MapVectorPtr VectorMaker::mapVector(
    const std::vector<vector_size_t>& offsets,
    const VectorPtr& keys,
    const VectorPtr& values,
    const std::vector<vector_size_t>& nulls) {
  VELOX_CHECK_EQ(keys->size(), values->size());

  // Derive sizes from consecutive offsets.
  const auto size = offsets.size();
  std::vector<vector_size_t> sizes(size);
  for (size_t i = 0; i + 1 < size; ++i) {
    sizes[i] = offsets[i + 1] - offsets[i];
  }
  if (size > 0) {
    sizes.back() = keys->size() - offsets.back();
  }

  return mapVector(offsets, sizes, keys, values, nulls);
}

MapVectorPtr VectorMaker::mapVector(
    const std::vector<vector_size_t>& offsets,
    const std::vector<vector_size_t>& sizes,
    const VectorPtr& keys,
    const VectorPtr& values,
    const std::vector<vector_size_t>& nulls) {
  VELOX_CHECK_EQ(offsets.size(), sizes.size());

  const auto numRows = offsets.size();
  BufferPtr offsetsBuffer = allocateOffsets(numRows, pool_);
  BufferPtr sizesBuffer = allocateSizes(numRows, pool_);
  memcpy(
      offsetsBuffer->asMutable<vector_size_t>(),
      offsets.data(),
      numRows * sizeof(vector_size_t));
  memcpy(
      sizesBuffer->asMutable<vector_size_t>(),
      sizes.data(),
      numRows * sizeof(vector_size_t));

  BufferPtr nullsBuffer = nullptr;
  if (!nulls.empty()) {
    nullsBuffer = allocateNulls(numRows, pool_);
    auto rawNulls = nullsBuffer->asMutable<uint64_t>();
    for (const auto idx : nulls) {
      bits::setNull(rawNulls, idx);
    }
  }

  return std::make_shared<MapVector>(
      pool_,
      MAP(keys->type(), values->type()),
      nullsBuffer,
      numRows,
      offsetsBuffer,
      sizesBuffer,
      keys,
      values);
}
} // namespace facebook::velox::test
