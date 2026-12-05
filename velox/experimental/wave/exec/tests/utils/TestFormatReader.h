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

#include "velox/connectors/hive/FileHandle.h"
#include "velox/experimental/wave/dwio/ColumnReader.h"
#include "velox/experimental/wave/exec/tests/utils/FileFormat.h"
#include "velox/type/Subfield.h"

namespace facebook::velox::wave::test {

class TestFormatData : public wave::FormatData {
 public:
  static constexpr int32_t kNotRegistered = -1;

  explicit TestFormatData(OperandId operand) : operand_(operand) {}

  /// Binds 'this' to 'column' of a stripe of 'totalRows' rows.
  void bind(int32_t totalRows, const test::Column* column);

  void clear() override;

  bool hasNulls() const override {
    return column_->nulls != nullptr;
  }

  int32_t totalRows() const override {
    return totalRows_;
  }

  void griddize(
      ColumnOp& op,
      int32_t blockSize,
      int32_t numBlocks,
      ResultStaging& deviceStaging,
      ResultStaging& resultStaging,
      SplitStaging& staging,
      DecodePrograms& programs,
      ReadStream& stream) override;

 protected:
  void stage(ResultStaging& deviceStaging, SplitStaging& staging) override;

  WaveTypeKind stepKind() const override {
    return static_cast<WaveTypeKind>(column_->kind);
  }

  void setDecode(
      GpuDecode& step,
      ColumnOp& op,
      int32_t blockIdx,
      SplitStaging& staging) override;

 private:
  // Stages movement of nulls to device if any. Returns the id of the buffer or
  // kNotRegisterd.
  int32_t stageNulls(ResultStaging& deviceStaging, SplitStaging& splitStaging);

  void decodeAlphabet(
      ColumnOp& op,
      Column* alphabet,
      ResultStaging& deviceStaging,
      ResultStaging& resultStaging,
      SplitStaging& staging,
      DecodePrograms& programs,
      ReadStream& stream);

  const OperandId operand_;

  int32_t totalRows_{0};

  const test::Column* column_{nullptr};
  bool nullsStaged_{false};
  // The values of the column.
  StagedBuffers values_;

  // Device side encoded alphabet for dictionary encoding.
  void* rawAlphabet_{nullptr};

  // Device side decoded alphabet for dictionary encoding.
  void* decodedAlphabet_{nullptr};
  uint32_t* filterBitmap_{nullptr};
};

/// FormatSlot of a column of a test table.
struct TestFormatSlot : public FormatSlot {
  std::shared_ptr<const dwio::common::TypeWithId> type;
  OperandId operand{kNoOperand};
};

class TestFormatParams : public wave::FormatParams {
 public:
  /// Makes the slots of a tree.
  TestFormatParams(
      memory::MemoryPool& pool,
      dwio::common::ColumnRuntimeStats& stats)
      : FormatParams(pool, stats) {}

  /// Binds the slots of a tree to 'stripe'.
  TestFormatParams(
      memory::MemoryPool& pool,
      dwio::common::ColumnRuntimeStats& stats,
      const test::Stripe* stripe)
      : FormatParams(pool, stats), stripe_(stripe) {}

  void bindSlot(
      const FormatSlot& slot,
      std::vector<const FormatData*> levels,
      const FormatData* nestedLengths,
      std::unique_ptr<FormatData>& data) override;

 protected:
  std::unique_ptr<FormatSlot> makeSlot(
      const std::shared_ptr<const dwio::common::TypeWithId>& type,
      const velox::common::ScanSpec& scanSpec,
      OperandId operand) override;

 private:
  const test::Stripe* const stripe_{nullptr};
};

class TestFormatReader {
 public:
  static std::unique_ptr<ColumnReader> build(
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      TestFormatParams& params,
      common::ScanSpec& scanSpec,
      std::vector<std::unique_ptr<common::Subfield::PathElement>>& path,
      const DefinesMap& defines,
      bool isRoot = false);
};

} // namespace facebook::velox::wave::test
