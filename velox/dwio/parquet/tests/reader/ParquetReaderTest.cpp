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

#include <arrow/io/file.h>
#include <arrow/io/memory.h>
#include <gmock/gmock.h>
#include <algorithm>
#include <numeric>

#include "velox/common/Casts.h"
#include "velox/common/base/RandomUtil.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/common/Mutation.h"
#include "velox/dwio/parquet/common/ParquetRuntimeStats.h"
#include "velox/dwio/parquet/reader/ParquetColumnReader.h"
#include "velox/dwio/parquet/reader/ParquetData.h"
#include "velox/dwio/parquet/reader/ParquetStatsContext.h"
#include "velox/dwio/parquet/reader/SemanticVersion.h"
#include "velox/dwio/parquet/reader/StructColumnReader.h"
#include "velox/dwio/parquet/tests/ParquetTestBase.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"
#include "velox/dwio/parquet/writer/arrow/ColumnWriter.h"
#include "velox/dwio/parquet/writer/arrow/FileWriter.h"
#include "velox/dwio/parquet/writer/arrow/Schema.h"
#include "velox/expression/ExprToSubfieldFilter.h"
#include "velox/type/DecimalUtil.h"
#include "velox/vector/tests/utils/VectorMaker.h"

using namespace facebook::velox;
using namespace facebook::velox::common;
using namespace facebook::velox::dwio::common;
using namespace facebook::velox::parquet;

class ParquetReaderTest : public ParquetTestBase {
 public:
  struct RepDefSourceInfo {
    uint32_t column;
    TypeKind kind;
  };

  RepDefSourceInfo syntheticRepDefSourceInfo(
      ParquetReader& reader,
      const dwio::common::ReaderOptions& readerOptions,
      common::ScanSpec& scanSpec) {
    dwio::common::SplitStats splitStats{FileFormat::PARQUET};
    ParquetParams params(
        *leafPool_,
        splitStats,
        reader.fileMetaData(),
        readerOptions.sessionTimezone(),
        TimestampPrecision::kMilliseconds,
        /*nullStructIfAllFieldsMissing=*/false);
    auto rootReader = ParquetColumnReader::build(
        makeColumnReaderOptions(readerOptions),
        reader.rowType(),
        reader.typeWithId(),
        params,
        scanSpec);
    auto* rootStruct = dynamic_cast<StructColumnReader*>(rootReader.get());
    VELOX_CHECK_NOT_NULL(rootStruct);
    VELOX_CHECK_EQ(rootStruct->children().size(), 1);
    auto* nestedStruct =
        dynamic_cast<StructColumnReader*>(rootStruct->children().front());
    VELOX_CHECK_NOT_NULL(nestedStruct);
    auto* sourceReader = nestedStruct->repDefSourceReader();
    VELOX_CHECK_NOT_NULL(sourceReader);
    return {
        sourceReader->fileType().column(),
        sourceReader->fileType().type()->kind()};
  }

  void assertReadWithExpected(
      const std::string& fileName,
      const RowTypePtr& rowType,
      const RowVectorPtr& expected) {
    auto readerBundle = readerBuilder(fileName, rowType).build();
    assertReadWithReaderAndExpected(
        rowType, *readerBundle.rowReader, expected, *pool_);
  }

  void assertReadWithFilters(
      const std::string& fileName,
      const RowTypePtr& fileSchema,
      FilterMap filters,
      const RowVectorPtr& expected) {
    auto reader = createReader(fileName);
    assertReadWithReaderAndFilters(
        *reader, fileSchema, std::move(filters), expected);
  }

  // Loads lazy columns while the deleted-row bitmap is still alive.
  VectorPtr read(
      dwio::common::RowReader& rowReader,
      const RowTypePtr& rowType,
      uint64_t numRows,
      const std::vector<vector_size_t>& deletedRows) {
    std::vector<uint64_t> deletedRowBits(bits::nwords(numRows));
    for (const auto row : deletedRows) {
      bits::setBit(deletedRowBits.data(), row);
    }
    dwio::common::Mutation mutation;
    mutation.deletedRows = deletedRowBits.data();

    VectorPtr result = BaseVector::create(rowType, 0, leafPool_.get());
    EXPECT_EQ(
        rowReader.next(
            numRows, result, deletedRows.empty() ? nullptr : &mutation),
        numRows);
    result->loadedVector();
    return result;
  }

  // Builds ReaderOptions with the Parquet thrift footer-memory tracking
  // path enabled by a 1-byte threshold so any footer engages tracking.
  dwio::common::ReaderOptions makeThriftTrackingReaderOptions() {
    auto readerOptions = makeDefaultReaderOptions();
    auto parquetOptions = std::make_shared<ParquetReaderOptions>();
    parquetOptions->setFooterMemoryTrackingThreshold(1);
    readerOptions.setFormatSpecificOptions(std::move(parquetOptions));
    return readerOptions;
  }
};

TEST_F(ParquetReaderTest, createFormatOptions) {
  config::ConfigBase connectorConfig({
      {std::string(ParquetConfig::kAllowInt32Narrowing), "false"},
      {std::string(ParquetConfig::kFooterMemoryTrackingThreshold), "99"},
  });
  config::ConfigBase session({
      {std::string(ParquetConfig::kAllowInt32NarrowingSession), "true"},
      {std::string(ParquetConfig::kFooterMemoryTrackingThresholdSession), "1"},
  });

  ParquetReaderFactory factory;
  auto parquetOptions = checkedPointerCast<ParquetReaderOptions>(
      factory.createFormatOptions(connectorConfig, session));
  EXPECT_TRUE(parquetOptions->allowInt32Narrowing());
  EXPECT_EQ(parquetOptions->footerMemoryTrackingThreshold(), 1);
}

TEST_F(ParquetReaderTest, parseSample) {
  // sample.parquet holds two columns (a: BIGINT, b: DOUBLE) and
  // 20 rows (10 rows per group). Group offsets are 153 and 614.
  // Data is in plain uncompressed format:
  //   a: [1..20]
  //   b: [1.0..20.0]
  auto readerBundle = readerBuilder("sample.parquet", sampleSchema()).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 20ULL);

  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 2ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::BIGINT);
  auto col1 = type->childAt(1);
  EXPECT_EQ(col1->type()->kind(), TypeKind::DOUBLE);
  EXPECT_EQ(type->childByName("a"), col0);
  EXPECT_EQ(type->childByName("b"), col1);

  auto expected = makeRowVector({
      makeFlatVector<int64_t>(20, [](auto row) { return row + 1; }),
      makeFlatVector<double>(20, [](auto row) { return row + 1; }),
  });

  assertReadWithReaderAndExpected(
      sampleSchema(), *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, parquetFieldIdColumnMapping) {
  const auto itemWriteType = ROW({"name", "quantity"}, {VARCHAR(), BIGINT()});
  const auto attributeWriteType = ROW({"name", "score"}, {VARCHAR(), BIGINT()});
  const auto writeType =
      ROW({"id", "flag", "ignored", "items", "attributes"},
          {BIGINT(),
           BOOLEAN(),
           VARCHAR(),
           ARRAY(itemWriteType),
           MAP(VARCHAR(), attributeWriteType)});
  const auto itemValues = makeRowVector(
      itemWriteType->names(),
      {makeFlatVector<std::string>({"apple", "banana", "pear"}),
       makeFlatVector<int64_t>({5, 7, 11})});
  const auto attributeValues = makeRowVector(
      attributeWriteType->names(),
      {makeFlatVector<std::string>({"first", "second"}),
       makeFlatVector<int64_t>({101, 202})});
  auto data = makeRowVector(
      writeType->names(),
      {makeFlatVector<int64_t>({10, 20}),
       makeFlatVector<bool>({true, false}),
       makeFlatVector<std::string>({"skip-a", "skip-b"}),
       makeArrayVector({0, 2}, itemValues),
       makeMapVector(
           {0, 1},
           makeFlatVector<std::string>({"left", "right"}),
           attributeValues)});

  ParquetWriterOptions writerOptions;
  writerOptions.parquetFieldIds = {
      ParquetFieldId{10, {}},
      ParquetFieldId{20, {}},
      ParquetFieldId{30, {}},
      ParquetFieldId{
          40,
          {ParquetFieldId{
              41, {ParquetFieldId{42, {}}, ParquetFieldId{43, {}}}}}},
      ParquetFieldId{
          50,
          {ParquetFieldId{51, {}},
           ParquetFieldId{
               52, {ParquetFieldId{53, {}}, ParquetFieldId{54, {}}}}}},
  };
  auto* sink = write(data, writerOptions);

  const auto itemReadType = ROW({"amount", "label"}, {BIGINT(), VARCHAR()});
  const auto attributeReadType =
      ROW({"points", "title"}, {BIGINT(), VARCHAR()});
  const auto outputType =
      ROW({"enabled", "items", "attributes", "id"},
          {BOOLEAN(),
           ARRAY(itemReadType),
           MAP(VARCHAR(), attributeReadType),
           BIGINT()});

  auto readerOptions = makeDefaultReaderOptions();
  readerOptions.setFileSchema(outputType);
  readerOptions.setColumnMappingMode(ColumnMappingMode::kParquetFieldId);
  readerOptions.setFieldIds({
      ParquetFieldId{20, {}},
      ParquetFieldId{
          40,
          {ParquetFieldId{
              41, {ParquetFieldId{43, {}}, ParquetFieldId{42, {}}}}}},
      ParquetFieldId{
          50,
          {ParquetFieldId{51, {}},
           ParquetFieldId{
               52, {ParquetFieldId{54, {}}, ParquetFieldId{53, {}}}}}},
      ParquetFieldId{10, {}},
  });

  auto readerBundle =
      readerBuilder(*sink, outputType).options(readerOptions).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 2ULL);
  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 4ULL);
  EXPECT_EQ(type->childByName("enabled")->type()->kind(), TypeKind::BOOLEAN);
  EXPECT_EQ(type->childByName("items")->type()->kind(), TypeKind::ARRAY);
  EXPECT_EQ(type->childByName("attributes")->type()->kind(), TypeKind::MAP);
  EXPECT_EQ(type->childByName("id")->type()->kind(), TypeKind::BIGINT);

  const auto expectedItemValues = makeRowVector(
      itemReadType->names(),
      {makeFlatVector<int64_t>({5, 7, 11}),
       makeFlatVector<std::string>({"apple", "banana", "pear"})});
  const auto expectedAttributeValues = makeRowVector(
      attributeReadType->names(),
      {makeFlatVector<int64_t>({101, 202}),
       makeFlatVector<std::string>({"first", "second"})});
  auto expected = makeRowVector(
      outputType->names(),
      {makeFlatVector<bool>({true, false}),
       makeArrayVector({0, 2}, expectedItemValues),
       makeMapVector(
           {0, 1},
           makeFlatVector<std::string>({"left", "right"}),
           expectedAttributeValues),
       makeFlatVector<int64_t>({10, 20})});
  assertReadWithReaderAndExpected(
      outputType, *readerBundle.rowReader, expected, *leafPool_);

  const auto projectedItemReadType = ROW({"amount"}, {BIGINT()});
  const auto projectedAttributeReadType = ROW({"points"}, {BIGINT()});
  const auto projectedOutputType =
      ROW({"items", "attributes"},
          {ARRAY(projectedItemReadType),
           MAP(VARCHAR(), projectedAttributeReadType)});
  auto projectedReaderOptions = makeDefaultReaderOptions();
  projectedReaderOptions.setFileSchema(projectedOutputType);
  projectedReaderOptions.setColumnMappingMode(
      ColumnMappingMode::kParquetFieldId);
  projectedReaderOptions.setFieldIds({
      ParquetFieldId{40, {ParquetFieldId{41, {ParquetFieldId{43, {}}}}}},
      ParquetFieldId{
          50,
          {ParquetFieldId{51, {}},
           ParquetFieldId{52, {ParquetFieldId{54, {}}}}}},
  });

  auto projectedReaderBundle = readerBuilder(*sink, projectedOutputType)
                                   .options(projectedReaderOptions)
                                   .build();
  const auto projectedExpectedItemValues = makeRowVector(
      projectedItemReadType->names(), {makeFlatVector<int64_t>({5, 7, 11})});
  const auto projectedExpectedAttributeValues = makeRowVector(
      projectedAttributeReadType->names(),
      {makeFlatVector<int64_t>({101, 202})});
  auto projectedExpected = makeRowVector(
      projectedOutputType->names(),
      {makeArrayVector({0, 2}, projectedExpectedItemValues),
       makeMapVector(
           {0, 1},
           makeFlatVector<std::string>({"left", "right"}),
           projectedExpectedAttributeValues)});
  assertReadWithReaderAndExpected(
      projectedOutputType,
      *projectedReaderBundle.rowReader,
      projectedExpected,
      *leafPool_);
}

// Regression test for isChildMissing incorrectly using the channel-index
// guard (channel >= fileType->size) in kParquetFieldId mode.
//
// When a new column is inserted before existing ones (e.g. ADD COLUMN z FIRST),
// the output channel of the trailing columns shifts up.  For a file written
// with [a(fid=1), b(fid=2)] and read with requested schema
// [z(fid=3), a(fid=1), b(fid=2)], b lands at output channel 2.  The file has
// only 2 columns, so channel(b)=2 >= fileSize=2 would incorrectly mark b as
// missing.  The fix extends the name-based path (containsChild) to cover
// kParquetFieldId, which correctly identifies z as absent and a/b as present.
TEST_F(ParquetReaderTest, parquetFieldIdInsertedColumnNotNullFilled) {
  // Write [a(fid=1), b(fid=2)] — two rows.
  auto writeType = ROW({"a", "b"}, {INTEGER(), VARCHAR()});
  auto data = makeRowVector(
      writeType->names(),
      {makeFlatVector<int32_t>({1, 2}),
       makeFlatVector<std::string>({"x", "y"})});
  ParquetWriterOptions writerOptions;
  writerOptions.parquetFieldIds = {
      ParquetFieldId{1, {}}, ParquetFieldId{2, {}}};
  auto* sink = write(data, writerOptions);

  // Read back with output schema [z(fid=3), a(fid=1), b(fid=2)].
  // z has no matching field id in the file → null-fill.
  // a and b are present → must carry their original values.
  const auto outputType =
      ROW({"z", "a", "b"}, {INTEGER(), INTEGER(), VARCHAR()});
  auto readerOptions = makeDefaultReaderOptions();
  readerOptions.setFileSchema(outputType);
  readerOptions.setColumnMappingMode(ColumnMappingMode::kParquetFieldId);
  readerOptions.setFieldIds(
      {ParquetFieldId{3, {}}, ParquetFieldId{1, {}}, ParquetFieldId{2, {}}});

  auto readerBundle =
      readerBuilder(*sink, outputType).options(readerOptions).build();
  auto expected = makeRowVector(
      outputType->names(),
      {makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt}),
       makeFlatVector<int32_t>({1, 2}),
       makeFlatVector<std::string>({"x", "y"})});
  assertReadWithReaderAndExpected(
      outputType, *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, nestedNameColumnMapping) {
  auto data = makeNamedRowVector(
      "nested",
      makeRowVector(
          // Make positional and name-based mapping disagree.
          {"padding", "present"},
          {makeFlatVector<int32_t>({10, 20, 30}),
           makeFlatVector<int32_t>({1, 2, 3})}));
  auto* sink = write(data);

  const auto outputNestedType = ROW({"present", "missing"}, INTEGER());
  const auto outputType = ROW("nested", outputNestedType);
  auto readerOptions = makeDefaultReaderOptions();
  readerOptions.setFileSchema(outputType);
  readerOptions.setColumnMappingMode(ColumnMappingMode::kName);

  auto readerBundle =
      readerBuilder(*sink, outputType).options(readerOptions).build();
  auto expected = makeNamedRowVector(
      "nested",
      makeRowVector(
          {"present", "missing"},
          {makeFlatVector<int32_t>({1, 2, 3}),
           makeNullableFlatVector<int32_t>(
               {std::nullopt, std::nullopt, std::nullopt})}));
  assertReadWithReaderAndExpected(
      outputType, *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, parseEmptyNestedList) {
  // parse_empty_nested_list.parquet holds 1,000 rows of the following data:
  //
  // { "msg": { "a": { "b": [] } } }
  //
  // The create table SQL is:
  //
  // CREATE TABLE test (
  //   msg ROW(
  //     a ROW(
  //       b ARRAY<INTEGER>
  //     )
  //   )
  // )
  // WITH (
  //   format = 'PARQUET'
  // );
  //
  // All 1000 rows in one row group.
  // Data is in RLE_DICTIONARY Snappy format.
  auto schema = ROW("msg", ROW("a", ROW("b", ARRAY(INTEGER()))));
  auto readerBundle =
      readerBuilder("parse_empty_nested_list.parquet", schema).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 1000ULL);

  // Ensure the intact data structure
  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  auto colMsg = type->childAt(0);
  EXPECT_EQ(colMsg->type()->kind(), TypeKind::ROW);

  EXPECT_EQ(colMsg->size(), 1ULL);
  auto childMsgA = colMsg->childAt(0);
  EXPECT_EQ(childMsgA->type()->kind(), TypeKind::ROW);

  EXPECT_EQ(childMsgA->size(), 1ULL);
  auto childMsgAB = childMsgA->childAt(0);
  EXPECT_EQ(childMsgAB->type()->kind(), TypeKind::ARRAY);

  EXPECT_EQ(childMsgAB->size(), 1ULL);
  auto childMsgABElement = childMsgAB->childAt(0);
  EXPECT_EQ(childMsgABElement->type()->kind(), TypeKind::INTEGER);

  EXPECT_EQ(type->childByName("msg"), colMsg);
  EXPECT_EQ(colMsg->childByName("a"), childMsgA);
  EXPECT_EQ(childMsgA->childByName("b"), childMsgAB);

  // Ensure actual data can be read

  auto expected =
      makeRowVector({makeRowVector({makeRowVector({makeArrayVector<int32_t>(
          1000,
          // Create empty list
          [](auto) { return 0; },
          [](auto) { return 0; },
          [](auto) { return false; })})})});

  assertReadWithReaderAndExpected(
      schema, *readerBundle.rowReader, expected, *leafPool_);
}

namespace {

// Writes a legacy two-level LIST whose repeated group is the row element, with
// Parquet field IDs on every node. The Velox writer always emits three-level
// LISTs, so use the low-level writer to control the physical schema.
//
//   message schema {
//     optional group <listName> (LIST) = 1 {
//       repeated group <elementName> = 2 {
//         optional int64 id = 3;
//         optional binary name (STRING) = 4; // Only if 'withNameField'.
//       }
//     }
//   }
//
// Rows: [{1, "a"}, {null, "b"}], [], null, [{3, null}].
void writeLegacyListOfRow(
    const std::string& filePath,
    const std::string& listName,
    const std::string& elementName,
    bool withNameField) {
  namespace parquet_arrow = facebook::velox::parquet::arrow;
  using parquet_arrow::ConvertedType;
  using parquet_arrow::Repetition;
  using parquet_arrow::schema::GroupNode;
  using parquet_arrow::schema::PrimitiveNode;

  parquet_arrow::schema::NodeVector fields{
      PrimitiveNode::make(
          "id",
          Repetition::kOptional,
          parquet_arrow::Type::kInt64,
          ConvertedType::kNone,
          /*length=*/-1,
          /*precision=*/-1,
          /*scale=*/-1,
          /*fieldId=*/3),
  };
  if (withNameField) {
    fields.push_back(
        PrimitiveNode::make(
            "name",
            Repetition::kOptional,
            parquet_arrow::Type::kByteArray,
            ConvertedType::kUtf8,
            /*length=*/-1,
            /*precision=*/-1,
            /*scale=*/-1,
            /*fieldId=*/4));
  }
  auto element = GroupNode::make(
      elementName,
      Repetition::kRepeated,
      fields,
      ConvertedType::kNone,
      /*fieldId=*/2);
  auto list = GroupNode::make(
      listName,
      Repetition::kOptional,
      {element},
      ConvertedType::kList,
      /*fieldId=*/1);
  auto schema = std::static_pointer_cast<GroupNode>(
      GroupNode::make("schema", Repetition::kRequired, {list}));

  auto sink = ::arrow::io::FileOutputStream::Open(filePath).ValueOrDie();
  auto fileWriter = parquet_arrow::ParquetFileWriter::open(sink, schema);
  auto* rowGroupWriter = fileWriter->appendRowGroup();

  // Definition levels: 0 = null list, 1 = empty list, 2 = null leaf in a
  // present element, 3 = non-null leaf.
  const std::vector<int16_t> repetitionLevels{0, 1, 0, 0, 0};
  const std::vector<int16_t> idDefinitionLevels{3, 2, 1, 0, 3};
  const std::vector<int64_t> ids{1, 3};
  static_cast<parquet_arrow::Int64Writer*>(rowGroupWriter->nextColumn())
      ->writeBatch(
          repetitionLevels.size(),
          idDefinitionLevels.data(),
          repetitionLevels.data(),
          ids.data());

  if (withNameField) {
    const std::vector<int16_t> nameDefinitionLevels{3, 3, 1, 0, 2};
    const std::vector<parquet_arrow::ByteArray> names{
        parquet_arrow::ByteArray("a"),
        parquet_arrow::ByteArray("b"),
    };
    static_cast<parquet_arrow::ByteArrayWriter*>(rowGroupWriter->nextColumn())
        ->writeBatch(
            repetitionLevels.size(),
            nameDefinitionLevels.data(),
            repetitionLevels.data(),
            names.data());
  }

  fileWriter->close();
  VELOX_CHECK(sink->Close().ok());
}

} // namespace

TEST_F(ParquetReaderTest, parseUnannotatedList) {
  // unannotated_list.parquet has the following the schema
  // the list is defined without the middle layer
  // message ParquetSchema {
  //   optional group self (LIST) {
  //     repeated group self_tuple {
  //       optional int64 a;
  //       optional boolean b;
  //       required binary c (STRING);
  //     }
  //   }
  // }
  auto reader = createReader("unannotated_list.parquet");

  EXPECT_EQ(reader->numberOfRows(), 22ULL);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::ARRAY);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col0)->name_, "self");

  EXPECT_EQ(col0->size(), 1ULL);
  EXPECT_EQ(col0->childAt(0)->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col0->childAt(0))
          ->name_,
      "dummy");

  EXPECT_EQ(col0->childAt(0)->childAt(0)->type()->kind(), TypeKind::BIGINT);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          col0->childAt(0)->childAt(0))
          ->name_,
      "a");

  EXPECT_EQ(col0->childAt(0)->childAt(1)->type()->kind(), TypeKind::BOOLEAN);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          col0->childAt(0)->childAt(1))
          ->name_,
      "b");

  EXPECT_EQ(col0->childAt(0)->childAt(2)->type()->kind(), TypeKind::VARCHAR);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          col0->childAt(0)->childAt(2))
          ->name_,
      "c");

  {
    // A single-field "<list>_tuple" group is the element. The match uses the
    // physical names, so reading names as lowercase does not change it.
    SCOPED_TRACE("Single-field <list>_tuple element read as lowercase");
    const auto filePath = tempPath_->getPath() + "/tuple_list_of_row.parquet";
    writeLegacyListOfRow(
        filePath, "Items", "Items_tuple", /*withNameField=*/false);

    const auto itemType = ROW("id", BIGINT());
    const auto outputType = ROW("items", ARRAY(itemType));
    auto readerOptions = makeDefaultReaderOptions();
    readerOptions.setFileSchema(outputType);
    readerOptions.setColumnMappingMode(ColumnMappingMode::kName);
    readerOptions.setFileColumnNamesReadAsLowerCase(true);
    auto readerBundle = ParquetReaderBuilder(
                            leafPool_.get(),
                            dataIoStats_,
                            metadataIoStats_,
                            filePath,
                            outputType)
                            .options(readerOptions)
                            .build();
    EXPECT_EQ(
        readerBundle.reader->rowType()->toString(), outputType->toString());

    auto expected = makeRowVector(
        outputType->names(),
        {
            makeArrayVector(
                {0, 2, 2, 2},
                makeRowVector(
                    itemType->names(),
                    {
                        makeNullableFlatVector<int64_t>({1, std::nullopt, 3}),
                    }),
                /*nulls=*/{2}),
        });
    assertReadWithReaderAndExpected(
        outputType, *readerBundle.rowReader, expected, *leafPool_);
  }
}

TEST_F(ParquetReaderTest, parseUnannotatedMap) {
  // unannotated_map.parquet has the following the schema
  // the map is defined with a MAP_KEY_VALUE node
  // message hive_schema {
  // optional group test (MAP) {
  //   repeated group key_value (MAP_KEY_VALUE) {
  //       required binary key (STRING);
  //       optional int64 value;
  //   }
  //  }
  //}
  const std::string filename("unnotated_map.parquet");

  auto reader = createReader(filename);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::MAP);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col0)->name_, "test");

  EXPECT_EQ(col0->size(), 2ULL);
  EXPECT_EQ(col0->childAt(0)->type()->kind(), TypeKind::VARCHAR);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col0->childAt(0))
          ->name_,
      "key");

  EXPECT_EQ(col0->childAt(1)->type()->kind(), TypeKind::BIGINT);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col0->childAt(1))
          ->name_,
      "value");
}

TEST_F(ParquetReaderTest, parseLegacyListWithMultipleChildren) {
  // listmultiplechildren.parquet has the following the schema
  // message hive_schema {
  //  optional group test (LIST) {
  //    repeated group array {
  //      optional int64 a;
  //      optional boolean b;
  //      optional binary c (STRING);
  //    }
  //  }
  // }
  // Namely, node 'array' has >1 child
  const std::string filename("listmultiplechildren.parquet");

  auto reader = createReader(filename);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::ARRAY);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col0)->name_, "test");

  EXPECT_EQ(col0->size(), 1ULL);
  EXPECT_EQ(col0->childAt(0)->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col0->childAt(0))
          ->name_,
      "dummy");

  EXPECT_EQ(col0->childAt(0)->childAt(0)->type()->kind(), TypeKind::BIGINT);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          col0->childAt(0)->childAt(0))
          ->name_,
      "a");

  EXPECT_EQ(col0->childAt(0)->childAt(1)->type()->kind(), TypeKind::BOOLEAN);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          col0->childAt(0)->childAt(1))
          ->name_,
      "b");

  EXPECT_EQ(col0->childAt(0)->childAt(2)->type()->kind(), TypeKind::VARCHAR);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          col0->childAt(0)->childAt(2))
          ->name_,
      "c");
}

TEST_F(ParquetReaderTest, parseArrayOfRowHiveReservedKeywords) {
  // array_of_row_hive_reserved_keywords.parquet was created using Hive's
  // built-in Parquet writer with the following schema:
  //  message hive_schema {
  //    optional int32 id;
  //    optional group items (LIST) {
  //      repeated group bag {
  //        optional group array_element {
  //          optional binary name (STRING);
  //          optional int32 quantity;
  //          optional double price;
  //        }
  //      }
  //    }
  //  }
  const std::string expectedVeloxType =
      "ROW<id:INTEGER,items:ARRAY<ROW<name:VARCHAR,quantity:INTEGER,price:DOUBLE>>>";
  auto reader = createReader("array_of_row_hive_reserved_keywords.parquet");
  EXPECT_EQ(reader->rowType()->toString(), expectedVeloxType);
  EXPECT_EQ(reader->numberOfRows(), 6ULL);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 2ULL);

  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::INTEGER);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col0)->name_, "id");

  auto col1 = type->childAt(1);
  EXPECT_EQ(col1->type()->kind(), TypeKind::ARRAY);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(col1)->name_, "items");
  EXPECT_EQ(col1->size(), 1ULL);

  auto arrayElement = col1->childAt(0);
  EXPECT_EQ(arrayElement->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(arrayElement)->name_,
      "array_element");
  EXPECT_EQ(arrayElement->size(), 3ULL);

  EXPECT_EQ(arrayElement->childAt(0)->type()->kind(), TypeKind::VARCHAR);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          arrayElement->childAt(0))
          ->name_,
      "name");

  EXPECT_EQ(arrayElement->childAt(1)->type()->kind(), TypeKind::INTEGER);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          arrayElement->childAt(1))
          ->name_,
      "quantity");

  EXPECT_EQ(arrayElement->childAt(2)->type()->kind(), TypeKind::DOUBLE);
  EXPECT_EQ(
      std::static_pointer_cast<const ParquetTypeWithId>(
          arrayElement->childAt(2))
          ->name_,
      "price");
}

TEST_F(ParquetReaderTest, parseArrayOfRowWithPositionMapping) {
  // Covers kPosition when requested names differ from physical names for
  // legacy LIST layouts. The LIST shape must still be inferred from the
  // physical repeated-node names, not the requested positional names.
  {
    SCOPED_TRACE("Three-level LIST with reserved names");
    const auto itemType =
        ROW({"renamed_name", "renamed_quantity", "renamed_price"},
            {VARCHAR(), INTEGER(), DOUBLE()});
    const auto outputType =
        ROW({"renamed_id", "renamed_items"}, {INTEGER(), ARRAY(itemType)});
    auto readerOptions = makeDefaultReaderOptions();
    readerOptions.setFileSchema(outputType);
    readerOptions.setColumnMappingMode(ColumnMappingMode::kPosition);
    auto readerBundle =
        readerBuilder("array_of_row_hive_reserved_keywords.parquet", outputType)
            .options(readerOptions)
            .build();

    EXPECT_EQ(
        readerBundle.reader->rowType()->toString(), outputType->toString());
    auto type = readerBundle.reader->typeWithId();
    ASSERT_EQ(type->size(), 2ULL);

    auto items = type->childByName("renamed_items");
    ASSERT_EQ(items->type()->kind(), TypeKind::ARRAY);
    ASSERT_EQ(items->size(), 1ULL);
    auto arrayElement = items->childAt(0);
    EXPECT_EQ(arrayElement->type()->kind(), TypeKind::ROW);
    EXPECT_EQ(arrayElement->type()->toString(), itemType->toString());
  }

  {
    SCOPED_TRACE("Two-level LIST whose repeated group is the element");
    const auto filePath = tempPath_->getPath() + "/legacy_list_of_row.parquet";
    writeLegacyListOfRow(filePath, "items", "array", /*withNameField=*/true);

    const auto itemType =
        ROW({{"renamed_id", BIGINT()}, {"renamed_name", VARCHAR()}});
    const auto outputType = ROW("renamed_items", ARRAY(itemType));
    auto readerOptions = makeDefaultReaderOptions();
    readerOptions.setFileSchema(outputType);
    readerOptions.setColumnMappingMode(ColumnMappingMode::kPosition);
    auto readerBundle = ParquetReaderBuilder(
                            leafPool_.get(),
                            dataIoStats_,
                            metadataIoStats_,
                            filePath,
                            outputType)
                            .options(readerOptions)
                            .build();
    EXPECT_EQ(
        readerBundle.reader->rowType()->toString(), outputType->toString());

    auto expected = makeRowVector(
        outputType->names(),
        {
            makeArrayVector(
                {0, 2, 2, 2},
                makeRowVector(
                    itemType->names(),
                    {
                        makeNullableFlatVector<int64_t>({1, std::nullopt, 3}),
                        makeNullableFlatVector<std::string>(
                            {"a", "b", std::nullopt}),
                    }),
                /*nulls=*/{2}),
        });
    assertReadWithReaderAndExpected(
        outputType, *readerBundle.rowReader, expected, *leafPool_);
  }
}

TEST_F(ParquetReaderTest, parseArrayOfRowWithParquetFieldIdMapping) {
  // Covers kParquetFieldId for a legacy two-level LIST whose repeated group is
  // the row element.
  auto buildReader = [this](
                         const std::string& filePath,
                         const RowTypePtr& outputType,
                         std::vector<ParquetFieldId> fieldIds) {
    auto readerOptions = makeDefaultReaderOptions();
    readerOptions.setFileSchema(outputType);
    readerOptions.setColumnMappingMode(ColumnMappingMode::kParquetFieldId);
    readerOptions.setFieldIds(std::move(fieldIds));
    return ParquetReaderBuilder(
               leafPool_.get(),
               dataIoStats_,
               metadataIoStats_,
               filePath,
               outputType)
        .options(readerOptions)
        .build();
  };

  {
    SCOPED_TRACE("Renamed, reordered and missing element fields");
    const auto filePath = tempPath_->getPath() + "/legacy_list_of_row.parquet";
    writeLegacyListOfRow(filePath, "items", "array", /*withNameField=*/true);

    const auto itemType =
        ROW({{"label", VARCHAR()}, {"missing", DOUBLE()}, {"key", BIGINT()}});
    const auto outputType = ROW("renamed_items", ARRAY(itemType));
    auto readerBundle = buildReader(
        filePath,
        outputType,
        {
            ParquetFieldId{
                1,
                {ParquetFieldId{
                    2,
                    {
                        ParquetFieldId{4, {}},
                        ParquetFieldId{99, {}},
                        ParquetFieldId{3, {}},
                    }}}},
        });

    // The file schema keeps physical field order and takes requested names.
    EXPECT_EQ(
        readerBundle.reader->rowType()->toString(),
        "ROW<renamed_items:ARRAY<ROW<key:BIGINT,label:VARCHAR>>>");

    auto expected = makeRowVector(
        outputType->names(),
        {
            makeArrayVector(
                {0, 2, 2, 2},
                makeRowVector(
                    itemType->names(),
                    {
                        makeNullableFlatVector<std::string>(
                            {"a", "b", std::nullopt}),
                        makeNullableFlatVector<double>(
                            {std::nullopt, std::nullopt, std::nullopt}),
                        makeNullableFlatVector<int64_t>({1, std::nullopt, 3}),
                    }),
                /*nulls=*/{2}),
        });
    assertReadWithReaderAndExpected(
        outputType, *readerBundle.rowReader, expected, *leafPool_);
  }

  {
    // The repeated group is named neither "array" nor "items_tuple", so only
    // its physical field count makes it the element. Selecting one of its two
    // fields must keep it a row element.
    SCOPED_TRACE("Subset of element fields");
    const auto filePath = tempPath_->getPath() + "/record_list_of_row.parquet";
    writeLegacyListOfRow(filePath, "items", "record", /*withNameField=*/true);

    const auto itemType = ROW("key", BIGINT());
    const auto outputType = ROW("items", ARRAY(itemType));
    auto readerBundle = buildReader(
        filePath,
        outputType,
        {
            ParquetFieldId{1, {ParquetFieldId{2, {ParquetFieldId{3, {}}}}}},
        });
    EXPECT_EQ(
        readerBundle.reader->rowType()->toString(), outputType->toString());

    auto expected = makeRowVector(
        outputType->names(),
        {
            makeArrayVector(
                {0, 2, 2, 2},
                makeRowVector(
                    itemType->names(),
                    {
                        makeNullableFlatVector<int64_t>({1, std::nullopt, 3}),
                    }),
                /*nulls=*/{2}),
        });
    assertReadWithReaderAndExpected(
        outputType, *readerBundle.rowReader, expected, *leafPool_);
  }
}

TEST_F(ParquetReaderTest, parseSampleRange1) {
  auto readerBundle =
      readerBuilder("sample.parquet", sampleSchema()).byteRange(0, 200).build();
  auto expected = makeRowVector({
      makeFlatVector<int64_t>(10, [](auto row) { return row + 1; }),
      makeFlatVector<double>(10, [](auto row) { return row + 1; }),
  });
  assertReadWithReaderAndExpected(
      sampleSchema(), *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, parseSampleRange2) {
  auto readerBundle = readerBuilder("sample.parquet", sampleSchema())
                          .byteRange(200, 500)
                          .build();
  auto expected = makeRowVector({
      makeFlatVector<int64_t>(10, [](auto row) { return row + 11; }),
      makeFlatVector<double>(10, [](auto row) { return row + 11; }),
  });
  assertReadWithReaderAndExpected(
      sampleSchema(), *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, parseSampleEmptyRange) {
  auto readerBundle = readerBuilder("sample.parquet", sampleSchema())
                          .byteRange(300, 10)
                          .build();

  VectorPtr result;
  EXPECT_EQ(readerBundle.rowReader->next(1000, result), 0);
}

TEST_F(ParquetReaderTest, parseReadAsLowerCase) {
  // upper.parquet holds two columns (A: BIGINT, b: BIGINT) and
  // 2 rows.
  auto readerOptions = makeDefaultReaderOptions();
  auto outputRowType = ROW({"a", "b"}, {BIGINT(), BIGINT()});
  readerOptions.setFileSchema(outputRowType);
  readerOptions.setFileColumnNamesReadAsLowerCase(true);
  auto reader = createReader("upper.parquet", readerOptions);
  EXPECT_EQ(reader->numberOfRows(), 2ULL);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 2ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::BIGINT);
  auto col1 = type->childAt(1);
  EXPECT_EQ(col1->type()->kind(), TypeKind::BIGINT);
  EXPECT_EQ(type->childByName("a"), col0);
  EXPECT_EQ(type->childByName("b"), col1);
}

TEST_F(ParquetReaderTest, parseRowMapArrayReadAsLowerCase) {
  // upper_complex.parquet holds one row of type
  // root
  //  |-- Cc: struct (nullable = true)
  //  |    |-- CcLong0: long (nullable = true)
  //  |    |-- CcMap1: map (nullable = true)
  //  |    |    |-- key: string
  //  |    |    |-- value: struct (valueContainsNull = true)
  //  |    |    |    |-- CcArray2: array (nullable = true)
  //  |    |    |    |    |-- element: struct (containsNull = true)
  //  |    |    |    |    |    |-- CcInt3: integer (nullable = true)
  // data
  // +-----------------------+
  // |Cc                     |
  // +-----------------------+
  // |{120, {key -> {[{1}]}}}|
  // +-----------------------+
  auto readerOptions = makeDefaultReaderOptions();
  readerOptions.setFileColumnNamesReadAsLowerCase(true);
  auto reader = createReader("upper_complex.parquet", readerOptions);

  EXPECT_EQ(reader->numberOfRows(), 1ULL);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);

  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(type->childByName("cc"), col0);

  auto col0_0 = col0->childAt(0);
  EXPECT_EQ(col0_0->type()->kind(), TypeKind::BIGINT);
  EXPECT_EQ(col0->childByName("cclong0"), col0_0);

  auto col0_1 = col0->childAt(1);
  EXPECT_EQ(col0_1->type()->kind(), TypeKind::MAP);
  EXPECT_EQ(col0->childByName("ccmap1"), col0_1);

  auto col0_1_0 = col0_1->childAt(0);
  EXPECT_EQ(col0_1_0->type()->kind(), TypeKind::VARCHAR);

  auto col0_1_1 = col0_1->childAt(1);
  EXPECT_EQ(col0_1_1->type()->kind(), TypeKind::ROW);

  auto col0_1_1_0 = col0_1_1->childAt(0);
  EXPECT_EQ(col0_1_1_0->type()->kind(), TypeKind::ARRAY);
  EXPECT_EQ(col0_1_1->childByName("ccarray2"), col0_1_1_0);

  auto col0_1_1_0_0 = col0_1_1_0->childAt(0);
  EXPECT_EQ(col0_1_1_0_0->type()->kind(), TypeKind::ROW);
  auto col0_1_1_0_0_0 = col0_1_1_0_0->childAt(0);
  EXPECT_EQ(col0_1_1_0_0_0->type()->kind(), TypeKind::INTEGER);
  EXPECT_EQ(col0_1_1_0_0->childByName("ccint3"), col0_1_1_0_0_0);
}

TEST_F(ParquetReaderTest, parseEmpty) {
  // empty.parquet holds two columns (a: BIGINT, b: DOUBLE) and
  // 0 rows.
  auto reader = createReader("empty.parquet");
  EXPECT_EQ(reader->numberOfRows(), 0ULL);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 2ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::BIGINT);
  auto col1 = type->childAt(1);
  EXPECT_EQ(col1->type()->kind(), TypeKind::DOUBLE);
  EXPECT_EQ(type->childByName("a"), col0);
  EXPECT_EQ(type->childByName("b"), col1);
}

TEST_F(ParquetReaderTest, parseInt) {
  // int.parquet holds integer columns (int: INTEGER, bigint: BIGINT)
  // and 10 rows.
  // Data is in plain uncompressed format:
  //   int: [100 .. 109]
  //   bigint: [1000 .. 1009]
  auto readerBundle = readerBuilder("int.parquet", intSchema()).build();

  EXPECT_EQ(readerBundle.reader->numberOfRows(), 10ULL);

  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 2ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::INTEGER);
  auto col1 = type->childAt(1);
  EXPECT_EQ(col1->type()->kind(), TypeKind::BIGINT);

  auto expected = makeRowVector({
      makeFlatVector<int32_t>(10, [](auto row) { return row + 100; }),
      makeFlatVector<int64_t>(10, [](auto row) { return row + 1000; }),
  });
  assertReadWithReaderAndExpected(
      intSchema(), *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, parseUnsignedInt1) {
  // uint.parquet holds unsigned integer columns (uint8: TINYINT, uint16:
  // SMALLINT, uint32: INTEGER, uint64: BIGINT) and 3 rows. Data is in plain
  // uncompressed format:
  //   uint8: [255, 3, 3]
  //   uint16: [65535, 2000, 3000]
  //   uint32: [4294967295, 2000000000, 3000000000]
  //   uint64: [18446744073709551615, 2000000000000000000, 3000000000000000000]
  auto rowType =
      ROW({"uint8", "uint16", "uint32", "uint64"},
          {TINYINT(), SMALLINT(), INTEGER(), BIGINT()});
  auto readerBundle = readerBuilder("uint.parquet", rowType).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 3ULL);
  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 4ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::TINYINT);
  auto col1 = type->childAt(1);
  EXPECT_EQ(col1->type()->kind(), TypeKind::SMALLINT);
  auto col2 = type->childAt(2);
  EXPECT_EQ(col2->type()->kind(), TypeKind::INTEGER);
  auto col3 = type->childAt(3);
  EXPECT_EQ(col3->type()->kind(), TypeKind::BIGINT);

  auto expected = makeRowVector(
      {makeFlatVector<uint8_t>({255, 2, 3}),
       makeFlatVector<uint16_t>({65535, 2000, 3000}),
       makeFlatVector<uint32_t>({4294967295, 2000000000, 3000000000}),
       makeFlatVector<uint64_t>(
           {18446744073709551615ULL,
            2000000000000000000ULL,
            3000000000000000000ULL})});
  assertReadWithReaderAndExpected(
      rowType, *readerBundle.rowReader, expected, *pool_);
}

TEST_F(ParquetReaderTest, parseUnsignedInt2) {
  auto rowType =
      ROW({"uint8", "uint16", "uint32", "uint64"},
          {SMALLINT(), SMALLINT(), INTEGER(), BIGINT()});
  auto expected = makeRowVector(
      {makeFlatVector<uint16_t>({255, 2, 3}),
       makeFlatVector<uint16_t>({65535, 2000, 3000}),
       makeFlatVector<uint32_t>({4294967295, 2000000000, 3000000000}),
       makeFlatVector<uint64_t>(
           {18446744073709551615ULL,
            2000000000000000000ULL,
            3000000000000000000ULL})});
  assertReadWithExpected("uint.parquet", rowType, expected);
}

TEST_F(ParquetReaderTest, parseUnsignedInt3) {
  auto rowType =
      ROW({"uint8", "uint16", "uint32", "uint64"},
          {SMALLINT(), INTEGER(), INTEGER(), BIGINT()});
  auto expected = makeRowVector(
      {makeFlatVector<uint16_t>({255, 2, 3}),
       makeFlatVector<uint32_t>({65535, 2000, 3000}),
       makeFlatVector<uint32_t>({4294967295, 2000000000, 3000000000}),
       makeFlatVector<uint64_t>(
           {18446744073709551615ULL,
            2000000000000000000ULL,
            3000000000000000000ULL})});
  assertReadWithExpected("uint.parquet", rowType, expected);
}

TEST_F(ParquetReaderTest, parseUnsignedInt4) {
  auto rowType =
      ROW({"uint8", "uint16", "uint32", "uint64"},
          {SMALLINT(), INTEGER(), INTEGER(), DECIMAL(20, 0)});
  auto expected = makeRowVector(
      {makeFlatVector<uint16_t>({255, 2, 3}),
       makeFlatVector<uint32_t>({65535, 2000, 3000}),
       makeFlatVector<uint32_t>({4294967295, 2000000000, 3000000000}),
       makeFlatVector<uint128_t>(
           {18446744073709551615ULL,
            2000000000000000000ULL,
            3000000000000000000ULL})});
  assertReadWithExpected("uint.parquet", rowType, expected);
}

TEST_F(ParquetReaderTest, parseUnsignedInt5) {
  auto rowType =
      ROW({"uint8", "uint16", "uint32", "uint64"},
          {SMALLINT(), INTEGER(), BIGINT(), DECIMAL(20, 0)});
  auto expected = makeRowVector(
      {makeFlatVector<uint16_t>({255, 2, 3}),
       makeFlatVector<uint32_t>({65535, 2000, 3000}),
       makeFlatVector<uint64_t>({4294967295, 2000000000, 3000000000}),
       makeFlatVector<uint128_t>(
           {18446744073709551615ULL,
            2000000000000000000ULL,
            3000000000000000000ULL})});
  assertReadWithExpected("uint.parquet", rowType, expected);
}

TEST_F(ParquetReaderTest, parseDate) {
  // date.parquet holds a single column (date: DATE) and
  // 25 rows.
  // Data is in plain uncompressed format:
  //   date: [1969-12-27 .. 1970-01-20]
  auto readerBundle = readerBuilder("date.parquet", dateSchema()).build();

  EXPECT_EQ(readerBundle.reader->numberOfRows(), 25ULL);

  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type(), DATE());
  EXPECT_EQ(type->childByName("date"), col0);

  auto expected = makeRowVector({
      makeFlatVector<int32_t>(25, [](auto row) { return row - 5; }),
  });
  assertReadWithReaderAndExpected(
      dateSchema(), *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, parseRowMapArray) {
  // sample.parquet holds one row of type (ROW(BIGINT c0, MAP(VARCHAR,
  // ARRAY(INTEGER)) c1) c)
  auto reader = createReader("row_map_array.parquet");

  EXPECT_EQ(reader->numberOfRows(), 1ULL);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);

  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(type->childByName("c"), col0);

  auto col0_0 = col0->childAt(0);
  EXPECT_EQ(col0_0->type()->kind(), TypeKind::BIGINT);
  EXPECT_EQ(col0->childByName("c0"), col0_0);

  auto col0_1 = col0->childAt(1);
  EXPECT_EQ(col0_1->type()->kind(), TypeKind::MAP);
  EXPECT_EQ(col0->childByName("c1"), col0_1);

  auto col0_1_0 = col0_1->childAt(0);
  EXPECT_EQ(col0_1_0->type()->kind(), TypeKind::VARCHAR);

  auto col0_1_1 = col0_1->childAt(1);
  EXPECT_EQ(col0_1_1->type()->kind(), TypeKind::ARRAY);

  auto col0_1_1_0 = col0_1_1->childAt(0);
  EXPECT_EQ(col0_1_1_0->type()->kind(), TypeKind::INTEGER);
}

TEST_F(ParquetReaderTest, projectNoColumns) {
  // This is the case for count(*).
  auto rowType = ROW({}, {});
  auto readerBundle =
      readerBuilder("sample.parquet", rowType).withScanSpecOnly().build();
  auto result = BaseVector::create(rowType, 1, leafPool_.get());
  constexpr int kBatchSize = 100;
  ASSERT_TRUE(readerBundle.rowReader->next(kBatchSize, result));
  EXPECT_EQ(result->size(), 10);
  ASSERT_TRUE(readerBundle.rowReader->next(kBatchSize, result));
  EXPECT_EQ(result->size(), 10);
  ASSERT_FALSE(readerBundle.rowReader->next(kBatchSize, result));
}

TEST_F(ParquetReaderTest, parseIntDecimal) {
  // decimal_dict.parquet two columns (a: DECIMAL(7,2), b: DECIMAL(14,2)) and
  // 6 rows.
  // The physical type of the decimal columns:
  //   a: int32
  //   b: int64
  // Data is in dictionary encoding:
  //   a: [11.11, 11.11, 22.22, 22.22, 33.33, 33.33]
  //   b: [11.11, 11.11, 22.22, 22.22, 33.33, 33.33]
  auto rowType = ROW({"a", "b"}, {DECIMAL(7, 2), DECIMAL(14, 2)});
  auto readerBundle =
      readerBuilder("decimal_dict.parquet", rowType).withScanSpecOnly().build();

  EXPECT_EQ(readerBundle.reader->numberOfRows(), 6ULL);

  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 2ULL);
  auto col0 = type->childAt(0);
  auto col1 = type->childAt(1);
  EXPECT_EQ(col0->type()->kind(), TypeKind::BIGINT);
  EXPECT_EQ(col1->type()->kind(), TypeKind::BIGINT);

  int64_t expectValues[3] = {1111, 2222, 3333};
  auto result = BaseVector::create(rowType, 1, leafPool_.get());
  readerBundle.rowReader->next(6, result);
  EXPECT_EQ(result->size(), 6ULL);
  auto decimals = result->as<RowVector>();
  auto a = decimals->childAt(0)
               ->loadedVector()
               ->asFlatVector<int64_t>()
               ->rawValues();
  auto b = decimals->childAt(1)
               ->loadedVector()
               ->asFlatVector<int64_t>()
               ->rawValues();
  for (int i = 0; i < 3; i++) {
    int index = 2 * i;
    EXPECT_EQ(a[index], expectValues[i]);
    EXPECT_EQ(a[index + 1], expectValues[i]);
    EXPECT_EQ(b[index], expectValues[i]);
    EXPECT_EQ(b[index + 1], expectValues[i]);
  }
}

// Reads FIXED_LEN_BYTE_ARRAY decimals whose column chunks start with
// dictionary-encoded pages and fall back to DELTA_BYTE_ARRAY pages, the layout
// parquet-mr writes with v2 pages. See decimal_delta_byte_array.parquet in
// examples/README.md for the fixture.
TEST_F(ParquetReaderTest, decimalDictionaryFallbackToDeltaByteArray) {
  const std::string fileName("decimal_delta_byte_array.parquet");
  const auto rowType = ROW({
      {"id", BIGINT()},
      {"short5", DECIMAL(10, 2)},
      {"short8", DECIMAL(18, 2)},
      {"long13", DECIMAL(30, 10)},
      {"long16", DECIMAL(38, 10)},
  });

  {
    auto reader = createReader(fileName);
    const auto rowGroup = reader->fileMetaData().rowGroup(0);
    for (auto column = 1; column < rowType->size(); ++column) {
      EXPECT_THAT(
          rowGroup.columnChunk(column).encodings(),
          testing::IsSupersetOf({
              thrift::Encoding::RLE_DICTIONARY,
              thrift::Encoding::DELTA_BYTE_ARRAY,
          }));
    }
  }

  const auto unscaledValue = [](int64_t id, int128_t multiplier) {
    const int64_t base = id < 200 ? id % 10 : id;
    const int128_t value = base * multiplier;
    return (base / 4) % 2 == 1 ? -value : value;
  };
  const auto makeExpected = [&](const std::vector<int64_t>& ids) {
    const auto size = static_cast<vector_size_t>(ids.size());
    const auto isNullAt = [&](vector_size_t row) { return ids[row] % 11 == 5; };
    const auto makeDecimals = [&]<typename T>(
                                  T multiplier, const TypePtr& type) {
      return makeFlatVector<T>(
          size,
          [&](auto row) {
            return static_cast<T>(unscaledValue(ids[row], multiplier));
          },
          isNullAt,
          type);
    };
    return makeRowVector(
        rowType->names(),
        {
            makeFlatVector<int64_t>(ids),
            makeDecimals(int64_t{10'000'001}, rowType->childAt(1)),
            makeDecimals(int64_t{999'999'999'999'999}, rowType->childAt(2)),
            makeDecimals(
                DecimalUtil::kPowersOfTen[26] + 7'919, rowType->childAt(3)),
            makeDecimals(
                DecimalUtil::kPowersOfTen[34] + 7'919, rowType->childAt(4)),
        });
  };

  constexpr int64_t kNumRows = 500;
  std::vector<int64_t> ids(kNumRows);
  std::iota(ids.begin(), ids.end(), 0);
  assertReadWithExpected(fileName, rowType, makeExpected(ids));

  // Selecting every third row makes the decimal readers skip values within and
  // across both dictionary and DELTA_BYTE_ARRAY pages.
  std::vector<int64_t> selectedIds;
  for (int64_t id = 0; id < kNumRows; id += 3) {
    selectedIds.push_back(id);
  }
  FilterMap filters;
  filters.insert(
      {"id",
       std::make_unique<common::BigintValuesUsingBitmask>(
           0, kNumRows - 1, selectedIds, false)});
  assertReadWithFilters(
      fileName, rowType, std::move(filters), makeExpected(selectedIds));
}

namespace {

// A Parquet file starts with the magic number and ends with the footer, the
// footer length as a 4-byte little-endian integer, and the magic number.
constexpr std::string_view kMagic{"PAR1"};

// Returns the footer of Parquet 'file' and the offset where it starts.
std::pair<thrift::FileMetaData, size_t> readFooter(std::string_view file) {
  uint32_t footerLength;
  std::memcpy(
      &footerLength,
      file.data() + file.size() - kMagic.size() - sizeof(footerLength),
      sizeof(footerLength));
  const auto footerOffset =
      file.size() - kMagic.size() - sizeof(footerLength) - footerLength;

  thrift::FileMetaData metadata;
  thrift::deserialize(&metadata, file.substr(footerOffset, footerLength));
  return {std::move(metadata), footerOffset};
}

// Returns 'data', which holds the leading magic number and the column chunks
// of a Parquet file, followed by 'metadata' as the footer.
std::string appendFooter(
    std::string data,
    const thrift::FileMetaData& metadata) {
  const auto footerOffset = data.size();
  folly::IOBufQueue footer;
  thrift::serialize(metadata, &footer);
  footer.appendToString(data);
  const uint32_t footerLength = data.size() - footerOffset;
  data.append(
      reinterpret_cast<const char*>(&footerLength), sizeof(footerLength));
  data.append(kMagic);
  return data;
}

// Returns a copy of Parquet 'file' whose schema element at 'schemaIndex'
// declares 'typeLength'. The column data is unchanged.
std::string overrideTypeLength(
    std::string_view file,
    size_t schemaIndex,
    int32_t typeLength) {
  auto [metadata, footerOffset] = readFooter(file);
  metadata.schema()->at(schemaIndex).type_length() = typeLength;
  return appendFooter(std::string(file.substr(0, footerOffset)), metadata);
}

// Creates a reader over the Parquet file held in 'file'.
std::unique_ptr<ParquetReader> createReaderFromBytes(
    std::string file,
    const dwio::common::ReaderOptions& readerOptions) {
  return std::make_unique<ParquetReader>(
      std::make_unique<BufferedInput>(
          std::make_shared<InMemoryReadFile>(std::move(file)),
          readerOptions.memoryPool()),
      readerOptions);
}

// Returns a Parquet file with an optional FIXED_LEN_BYTE_ARRAY('typeLength')
// column named 'value' that holds 'values'. A DECIMAL 'type' annotates the
// column as such, and VARBINARY leaves it unannotated. Data pages use
// 'encoding', where RLE_DICTIONARY means dictionary encoding. The Velox writer
// cannot produce these files because it writes decimals in the fewest bytes
// and strings as BYTE_ARRAY.
std::string writeFixedLenByteArray(
    const TypePtr& type,
    int32_t typeLength,
    parquet::arrow::Encoding::type encoding,
    const std::vector<std::optional<std::string>>& values) {
  namespace parquet_arrow = facebook::velox::parquet::arrow;
  using parquet_arrow::Repetition;
  using parquet_arrow::schema::GroupNode;
  using parquet_arrow::schema::PrimitiveNode;

  VELOX_CHECK(type->isDecimal() || type->isVarbinary());
  auto convertedType = parquet_arrow::ConvertedType::kNone;
  int32_t precision = -1;
  int32_t scale = -1;
  if (type->isDecimal()) {
    convertedType = parquet_arrow::ConvertedType::kDecimal;
    std::tie(precision, scale) = getDecimalPrecisionScale(*type);
  }
  auto schema = std::static_pointer_cast<GroupNode>(GroupNode::make(
      "schema",
      Repetition::kRequired,
      {PrimitiveNode::make(
          "value",
          Repetition::kOptional,
          parquet_arrow::Type::kFixedLenByteArray,
          convertedType,
          typeLength,
          precision,
          scale)}));
  parquet_arrow::WriterProperties::Builder properties;
  if (encoding == parquet_arrow::Encoding::kRleDictionary) {
    properties.enableDictionary();
  } else {
    properties.disableDictionary()->encoding(encoding);
  }
  auto sink = parquet_arrow::createOutputStream();
  auto fileWriter =
      parquet_arrow::ParquetFileWriter::open(sink, schema, properties.build());

  std::vector<int16_t> definitionLevels;
  std::vector<parquet_arrow::FLBA> nonNullValues;
  for (const auto& value : values) {
    definitionLevels.push_back(value.has_value() ? 1 : 0);
    if (value.has_value()) {
      VELOX_CHECK_EQ(value->size(), static_cast<size_t>(typeLength));
      nonNullValues.emplace_back(
          reinterpret_cast<const uint8_t*>(value->data()));
    }
  }
  static_cast<parquet_arrow::FixedLenByteArrayWriter*>(
      fileWriter->appendRowGroup()->nextColumn())
      ->writeBatch(
          values.size(),
          definitionLevels.data(),
          /*repLevels=*/nullptr,
          nonNullValues.data());
  fileWriter->close();
  PARQUET_ASSIGN_OR_THROW(auto buffer, sink->Finish());
  return buffer->ToString();
}

// Returns the 'numBytes' least significant bytes of 'value' in big-endian
// order. Bytes beyond the 16 of 'value' are its sign extension.
std::string toBigEndian(int128_t value, int32_t numBytes) {
  std::string bytes(numBytes, '\0');
  for (int32_t i = 0; i < numBytes; ++i) {
    bytes[numBytes - 1 - i] = static_cast<char>(value >> std::min(8 * i, 127));
  }
  return bytes;
}

// Returns a copy of Parquet 'first' whose column chunk is followed by the pages
// of the column chunk of Parquet 'second'. Both files must hold one column of
// the same type in one row group without a dictionary page, and use the same
// compression. The writers used in tests switch encodings within a column
// chunk only to fall back from dictionary encoding.
std::string concatenateColumnChunks(
    std::string_view first,
    std::string_view second) {
  auto metadata = readFooter(first).first;
  const auto secondMetadata = readFooter(second).first;
  auto& rowGroup = metadata.row_groups()->at(0);
  auto& columnChunk = rowGroup.columns()->at(0);
  auto& columnMetadata = columnChunk.meta_data().value();
  const auto& secondRowGroup = secondMetadata.row_groups()->at(0);
  const auto& secondColumnMetadata =
      secondRowGroup.columns()->at(0).meta_data().value();
  VELOX_CHECK(!columnMetadata.dictionary_page_offset().has_value());
  VELOX_CHECK(!secondColumnMetadata.dictionary_page_offset().has_value());

  // Drops what follows the column chunk of 'first', such as its page index.
  std::string data(first.substr(
      0,
      *columnMetadata.data_page_offset() +
          *columnMetadata.total_compressed_size()));
  data.append(second.substr(
      *secondColumnMetadata.data_page_offset(),
      *secondColumnMetadata.total_compressed_size()));

  *metadata.num_rows() += *secondMetadata.num_rows();
  *rowGroup.num_rows() += *secondRowGroup.num_rows();
  *rowGroup.total_byte_size() += *secondRowGroup.total_byte_size();
  if (rowGroup.total_compressed_size().has_value()) {
    rowGroup.total_compressed_size().value() +=
        secondRowGroup.total_compressed_size().value();
  }
  *columnMetadata.num_values() += *secondColumnMetadata.num_values();
  *columnMetadata.total_uncompressed_size() +=
      *secondColumnMetadata.total_uncompressed_size();
  *columnMetadata.total_compressed_size() +=
      *secondColumnMetadata.total_compressed_size();
  auto& encodings = *columnMetadata.encodings();
  for (const auto encoding : *secondColumnMetadata.encodings()) {
    if (std::find(encodings.begin(), encodings.end(), encoding) ==
        encodings.end()) {
      encodings.push_back(encoding);
    }
  }
  // These describe the pages of 'first' only.
  columnMetadata.statistics().reset();
  columnMetadata.encoding_stats().reset();
  columnMetadata.size_statistics().reset();
  columnChunk.offset_index_offset().reset();
  columnChunk.offset_index_length().reset();
  columnChunk.column_index_offset().reset();
  columnChunk.column_index_length().reset();
  return appendFooter(std::move(data), metadata);
}

} // namespace

// A column chunk may hold pages of different encodings. Skipping values on a
// page must use the decoder of that page, not one kept from an earlier page.
TEST_F(ParquetReaderTest, decimalSkipAfterPageEncodingChange) {
  const auto type = DECIMAL(10, 2);
  const auto rowType = ROW("value", type);
  // DECIMAL(10, 2) is written as FIXED_LEN_BYTE_ARRAY(5).
  const auto writeValues = [&](parquet::arrow::Encoding::type encoding,
                               const std::vector<int64_t>& values) {
    std::vector<std::optional<std::string>> bytes;
    for (const auto value : values) {
      bytes.push_back(toBigEndian(value, 5));
    }
    return writeFixedLenByteArray(type, /*typeLength=*/5, encoding, bytes);
  };
  const auto makeExpected = [&](const std::vector<int64_t>& values) {
    return makeRowVector({"value"}, {makeFlatVector<int64_t>(values, type)});
  };
  // The column chunk holds a PLAIN page and then a DELTA_BYTE_ARRAY page.
  const auto file = concatenateColumnChunks(
      writeValues(parquet::arrow::Encoding::kPlain, {5}),
      writeValues(parquet::arrow::Encoding::kDeltaByteArray, {10, 20, 30}));

  {
    auto reader = createReaderFromBytes(file, makeDefaultReaderOptions());
    auto rowReader = createRowReaderFromReader(*reader, rowType);
    assertReadWithReaderAndExpected(
        rowType, *rowReader, makeExpected({5, 10, 20, 30}), *leafPool_);
  }

  {
    // Deleting row 1 skips the first value of the DELTA_BYTE_ARRAY page after
    // the PLAIN page is read.
    auto reader = createReaderFromBytes(file, makeDefaultReaderOptions());
    auto rowReader = createRowReaderFromReader(*reader, rowType);
    auto result = read(*rowReader, rowType, 4, {1});
    ASSERT_EQ(result->size(), 3);
    assertEqualVectorPart(makeExpected({5, 20, 30}), result, 0);
  }
}

// A FIXED_LEN_BYTE_ARRAY value must be exactly as long as the type length of
// its column. DELTA_BYTE_ARRAY stores the length of each value, so a corrupt
// file can hold values of other lengths, which must not be decoded as
// decimals.
TEST_F(ParquetReaderTest, decimalDeltaByteArrayLengthMismatch) {
  // DECIMAL(10, 2) is written as FIXED_LEN_BYTE_ARRAY(5).
  const auto data = makeRowVector(
      {"a"}, {makeFlatVector<int64_t>({12'345, -678}, DECIMAL(10, 2))});
  ParquetWriterOptions writerOptions;
  writerOptions.enableDictionary = false;
  writerOptions.enableStoreDecimalAsInteger = false;
  writerOptions.encoding = parquet::arrow::Encoding::kDeltaByteArray;
  const auto* sink = write(data, writerOptions);
  const std::string_view file(sink->data(), sink->size());

  for (const int32_t typeLength : {4, 6}) {
    SCOPED_TRACE(fmt::format("Type length: {}", typeLength));
    auto reader = createReaderFromBytes(
        overrideTypeLength(file, /*schemaIndex=*/1, typeLength),
        makeDefaultReaderOptions());
    auto rowReader = createRowReaderFromReader(*reader, data->rowType());
    VELOX_ASSERT_THROW(
        read(*rowReader, data->rowType(), data->size(), {}),
        fmt::format(
            "(5 vs. {}) DELTA_BYTE_ARRAY value length must equal the FIXED_LEN_BYTE_ARRAY type length",
            typeLength));
  }
}

// A PLAIN page stores FIXED_LEN_BYTE_ARRAY values back to back. Reads and
// skips must not go past the end of a corrupt page that is too short for its
// values.
TEST_F(ParquetReaderTest, decimalTruncatedPlainPage) {
  const auto rowType = ROW("value", DECIMAL(10, 2));
  // The page holds three 5-byte values, 15 bytes in total, but the column
  // declares 8-byte values.
  const auto file = overrideTypeLength(
      writeFixedLenByteArray(
          rowType->childAt(0),
          /*typeLength=*/5,
          parquet::arrow::Encoding::kPlain,
          {toBigEndian(1, 5), toBigEndian(2, 5), toBigEndian(3, 5)}),
      /*schemaIndex=*/1,
      /*typeLength=*/8);

  {
    // Reading the second value needs bytes 8 to 15.
    auto reader = createReaderFromBytes(file, makeDefaultReaderOptions());
    auto rowReader = createRowReaderFromReader(*reader, rowType);
    VELOX_ASSERT_THROW(
        read(*rowReader, rowType, 3, {}),
        "(8 vs. 7) FIXED_LEN_BYTE_ARRAY values must not extend past the end of the page");
  }

  {
    // Reading only the third value skips the first two, which need 16 bytes.
    auto reader = createReaderFromBytes(file, makeDefaultReaderOptions());
    auto rowReader = createRowReaderFromReader(*reader, rowType);
    VELOX_ASSERT_THROW(
        read(*rowReader, rowType, 3, {0, 1}),
        "(16 vs. 15) FIXED_LEN_BYTE_ARRAY values must not extend past the end of the page");
  }
}

// The Parquet spec allows a FIXED_LEN_BYTE_ARRAY decimal to be wider than its
// precision needs, e.g. DECIMAL(10, 2) in 16 bytes. Values are read if the
// extra leading bytes are sign extension and throw otherwise, the same way on
// every page encoding.
TEST_F(ParquetReaderTest, decimalWideFixedLenByteArray) {
  const std::vector<std::pair<parquet::arrow::Encoding::type, thrift::Encoding>>
      encodings = {
          {parquet::arrow::Encoding::kPlain, thrift::Encoding::PLAIN},
          {parquet::arrow::Encoding::kRleDictionary,
           thrift::Encoding::RLE_DICTIONARY},
          {parquet::arrow::Encoding::kDeltaByteArray,
           thrift::Encoding::DELTA_BYTE_ARRAY},
      };

  const auto testRead = [&]<typename T>(
                            const TypePtr& type,
                            int32_t typeLength,
                            const std::vector<std::optional<T>>& values) {
    std::vector<std::optional<std::string>> bytes;
    for (const auto& value : values) {
      bytes.push_back(
          value.has_value()
              ? std::make_optional(toBigEndian(*value, typeLength))
              : std::nullopt);
    }
    const auto rowType = ROW("value", type);
    const auto expected =
        makeRowVector({"value"}, {makeNullableFlatVector<T>(values, type)});
    for (const auto& [encoding, thriftEncoding] : encodings) {
      SCOPED_TRACE(
          fmt::format(
              "{} in {} bytes, {}",
              type->toString(),
              typeLength,
              parquet::arrow::encodingToString(encoding)));
      auto reader = createReaderFromBytes(
          writeFixedLenByteArray(type, typeLength, encoding, bytes),
          makeDefaultReaderOptions());
      const auto rowGroup = reader->fileMetaData().rowGroup(0);
      EXPECT_THAT(
          rowGroup.columnChunk(0).encodings(),
          testing::Contains(thriftEncoding));
      EXPECT_EQ(
          rowGroup.columnChunk(0).hasDictionaryPageOffset(),
          thriftEncoding == thrift::Encoding::RLE_DICTIONARY);
      EXPECT_EQ(*reader->typeWithId()->childAt(0)->type(), *type);

      auto rowReader = createRowReaderFromReader(*reader, rowType);
      assertReadWithReaderAndExpected(
          rowType, *rowReader, expected, *leafPool_);
    }
  };

  constexpr int64_t kShortMax = 9'999'999'999;
  testRead(
      DECIMAL(10, 2),
      /*typeLength=*/16,
      std::vector<std::optional<int64_t>>{
          12'345, std::nullopt, -678, 0, kShortMax, -kShortMax});
  const int128_t longMax = DecimalUtil::kPowersOfTen[30] - 1;
  testRead(
      DECIMAL(30, 2),
      /*typeLength=*/20,
      std::vector<std::optional<int128_t>>{
          12'345, std::nullopt, -678, 0, longMax, -longMax});

  // 2^63 needs 9 bytes, so it does not fit in the int64_t that holds
  // DECIMAL(10, 2). Dictionary pages fail when the dictionary is loaded.
  for (const auto& [encoding, thriftEncoding] : encodings) {
    SCOPED_TRACE(parquet::arrow::encodingToString(encoding));
    const auto rowType = ROW("value", DECIMAL(10, 2));
    auto reader = createReaderFromBytes(
        writeFixedLenByteArray(
            DECIMAL(10, 2),
            /*typeLength=*/16,
            encoding,
            {toBigEndian(12'345, 16), toBigEndian(int128_t{1} << 63, 16)}),
        makeDefaultReaderOptions());
    auto rowReader = createRowReaderFromReader(*reader, rowType);
    VELOX_ASSERT_THROW(
        read(*rowReader, rowType, 2, {}),
        "Decimal value of 16 bytes does not fit in 8 bytes");
  }
}

TEST_F(ParquetReaderTest, fixedLenByteArrayNonPositiveLength) {
  const auto file = writeFixedLenByteArray(
      DECIMAL(10, 2),
      /*typeLength=*/16,
      parquet::arrow::Encoding::kPlain,
      {toBigEndian(12'345, 16)});
  for (const int32_t typeLength : {0, -1}) {
    SCOPED_TRACE(fmt::format("Type length: {}", typeLength));
    VELOX_ASSERT_THROW(
        createReaderFromBytes(
            overrideTypeLength(file, /*schemaIndex=*/1, typeLength),
            makeDefaultReaderOptions()),
        "FIXED_LEN_BYTE_ARRAY requires a positive length");
  }
}

TEST_F(ParquetReaderTest, parseMapKeyValueAsMap) {
  // map_key_value.parquet holds a single map column (key: VARCHAR, b: BIGINT)
  // and 1 row that contains 8 map entries. It is with older version of Parquet
  // and uses MAP_KEY_VALUE instead of MAP as the map SchemaElement
  // converted_type. It has 5 SchemaElements in the schema, in the format of
  // schemaIdx: <repetition> <type> name (<converted type>):
  //
  // 0: REQUIRED BOOLEAN hive_schema (UTF8)
  // 1:   OPTIONAL BOOLEAN test (MAP_KEY_VALUE)
  // 2:     REPEATED BOOLEAN map (UTF8)
  // 3:       REQUIRED BYTE_ARRAY key (UTF8)
  // 4:       OPTIONAL INT64 value (UTF8)

  auto fileSchema =
      ROW("test", createType<TypeKind::MAP>({VARCHAR(), BIGINT()}));
  auto readerBundle =
      readerBuilder("map_key_value.parquet", fileSchema).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 1ULL);

  auto rowType = readerBundle.reader->typeWithId();
  EXPECT_EQ(rowType->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(rowType->size(), 1ULL);

  auto mapColumnType = rowType->childAt(0);
  EXPECT_EQ(mapColumnType->type()->kind(), TypeKind::MAP);

  auto mapKeyType = mapColumnType->childAt(0);
  EXPECT_EQ(mapKeyType->type()->kind(), TypeKind::VARCHAR);

  auto mapValueType = mapColumnType->childAt(1);
  EXPECT_EQ(mapValueType->type()->kind(), TypeKind::BIGINT);

  auto expected = makeRowVector({vectorMaker_.mapVector<std::string, int64_t>(
      {{{"0", 0},
        {"1", 1},
        {"2", 2},
        {"3", 3},
        {"4", 4},
        {"5", 5},
        {"6", 6},
        {"7", 7}}})});

  assertReadWithReaderAndExpected(
      fileSchema, *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, parseRowArrayTest) {
  // schema:
  //   optionalPrimitive:int
  //   requiredPrimitive:int
  //   repeatedPrimitive:array<int>
  //   optionalMessage:struct<someId:int>
  //   requiredMessage:struct<someId:int>
  //   repeatedMessage:array<struct<someId:int>>
  auto outputRowType =
      ROW({"optionalPrimitive",
           "requiredPrimitive",
           "repeatedPrimitive",
           "optionalMessage",
           "requiredMessage",
           "repeatedMessage"},
          {INTEGER(),
           INTEGER(),
           ARRAY(INTEGER()),
           ROW("someId", INTEGER()),
           ROW("someId", INTEGER()),
           ARRAY(ROW("someId", INTEGER()))});
  auto readerBundle =
      readerBuilder("proto-struct-with-array.parquet", outputRowType).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 1ULL);
  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 6ULL);
  auto col6Type = type->childAt(5);
  EXPECT_EQ(col6Type->type()->kind(), TypeKind::ARRAY);
  auto col61Type = col6Type->childAt(0);
  EXPECT_EQ(col61Type->type()->kind(), TypeKind::ROW);

  VectorPtr result = BaseVector::create(outputRowType, 0, &*leafPool_);

  ASSERT_TRUE(readerBundle.rowReader->next(1, result));
  // data: 10, 9, <empty>, null, {9}, 2 elements starting at 0 {{9}, {10}}}
  auto structArray =
      result->as<RowVector>()->childAt(5)->loadedVector()->as<ArrayVector>();
  auto structEle = structArray->elements()
                       ->as<RowVector>()
                       ->childAt(0)
                       ->asFlatVector<int32_t>()
                       ->valueAt(0);
  EXPECT_EQ(structEle, 9);
}

TEST_F(ParquetReaderTest, readSampleBigintRangeFilter) {
  // Read sample.parquet with the int filter "a BETWEEN 16 AND 20".
  FilterMap filters;
  filters.insert({"a", Filter::between(16, 20)});
  auto expected = makeRowVector({
      makeFlatVector<int64_t>(5, [](auto row) { return row + 16; }),
      makeFlatVector<double>(5, [](auto row) { return row + 16; }),
  });
  assertReadWithFilters(
      "sample.parquet", sampleSchema(), std::move(filters), expected);
}

TEST_F(ParquetReaderTest, readSampleBigintValuesUsingBitmaskFilter) {
  // Read sample.parquet with the int filter "a in 16, 17, 18, 19, 20".
  std::vector<int64_t> values{16, 17, 18, 19, 20};
  auto bigintBitmaskFilter = std::make_unique<common::BigintValuesUsingBitmask>(
      16, 20, std::move(values), false);
  FilterMap filters;
  filters.insert({"a", std::move(bigintBitmaskFilter)});
  auto expected = makeRowVector({
      makeFlatVector<int64_t>(5, [](auto row) { return row + 16; }),
      makeFlatVector<double>(5, [](auto row) { return row + 16; }),
  });
  assertReadWithFilters(
      "sample.parquet", sampleSchema(), std::move(filters), expected);
}

TEST_F(ParquetReaderTest, readSampleEqualFilter) {
  // Read sample.parquet with the int filter "a = 16".
  FilterMap filters;
  filters.insert({"a", Filter::equal(16)});

  auto expected = makeRowVector({
      makeFlatVector<int64_t>(1, [](auto row) { return row + 16; }),
      makeFlatVector<double>(1, [](auto row) { return row + 16; }),
  });

  assertReadWithFilters(
      "sample.parquet", sampleSchema(), std::move(filters), expected);
}

TEST_F(ParquetReaderTest, dateFilters) {
  // Read date.parquet with the date filter "date BETWEEN 5 AND 14".
  FilterMap filters;
  filters.insert({"date", Filter::between(5, 14)});

  auto expected = makeRowVector({
      makeFlatVector<int32_t>(10, [](auto row) { return row + 5; }),
  });

  assertReadWithFilters(
      "date.parquet", dateSchema(), std::move(filters), expected);
}

TEST_F(ParquetReaderTest, intMultipleFilters) {
  // Filter int BETWEEN 102 AND 120 AND bigint BETWEEN 900 AND 1006.
  FilterMap filters;
  filters.insert({"int", Filter::between(102, 120)});
  filters.insert({"bigint", Filter::between(900, 1006)});

  auto expected = makeRowVector({
      makeFlatVector<int32_t>(5, [](auto row) { return row + 102; }),
      makeFlatVector<int64_t>(5, [](auto row) { return row + 1002; }),
  });

  assertReadWithFilters(
      "int.parquet", intSchema(), std::move(filters), expected);
}

TEST_F(ParquetReaderTest, doubleFilters) {
  // Read sample.parquet with the double filter "b < 10.0".
  FilterMap filters;
  filters.insert({"b", Filter::lessThanDouble(10.0)});

  auto expected = makeRowVector({
      makeFlatVector<int64_t>(9, [](auto row) { return row + 1; }),
      makeFlatVector<double>(9, [](auto row) { return row + 1; }),
  });

  assertReadWithFilters(
      "sample.parquet", sampleSchema(), std::move(filters), expected);
  filters.clear();

  // Test "b <= 10.0".
  filters.insert({"b", Filter::lessThanOrEqualDouble(10.0)});
  expected = makeRowVector({
      makeFlatVector<int64_t>(10, [](auto row) { return row + 1; }),
      makeFlatVector<double>(10, [](auto row) { return row + 1; }),
  });
  assertReadWithFilters(
      "sample.parquet", sampleSchema(), std::move(filters), expected);
  filters.clear();

  // Test "b between 10.0 and 14.0".
  filters.insert({"b", Filter::betweenDouble(10.0, 14.0)});
  expected = makeRowVector({
      makeFlatVector<int64_t>(5, [](auto row) { return row + 10; }),
      makeFlatVector<double>(5, [](auto row) { return row + 10; }),
  });
  assertReadWithFilters(
      "sample.parquet", sampleSchema(), std::move(filters), expected);
  filters.clear();

  // Test "b > 14.0".
  filters.insert({"b", Filter::greaterThanDouble(14.0)});
  expected = makeRowVector({
      makeFlatVector<int64_t>(6, [](auto row) { return row + 15; }),
      makeFlatVector<double>(6, [](auto row) { return row + 15; }),
  });
  assertReadWithFilters(
      "sample.parquet", sampleSchema(), std::move(filters), expected);
  filters.clear();

  // Test "b >= 14.0".
  filters.insert({"b", Filter::greaterThanOrEqualDouble(14.0)});
  expected = makeRowVector({
      makeFlatVector<int64_t>(7, [](auto row) { return row + 14; }),
      makeFlatVector<double>(7, [](auto row) { return row + 14; }),
  });
  assertReadWithFilters(
      "sample.parquet", sampleSchema(), std::move(filters), expected);
  filters.clear();
}

TEST_F(ParquetReaderTest, varcharFilters) {
  // Test "name < 'CANADA'".
  FilterMap filters;
  filters.insert({"name", Filter::lessThan("CANADA")});

  auto expected = makeRowVector({
      makeFlatVector<int64_t>({0, 1, 2}),
      makeFlatVector<std::string>({"ALGERIA", "ARGENTINA", "BRAZIL"}),
      makeFlatVector<int64_t>({0, 1, 1}),
  });

  auto rowType =
      ROW({"nationkey", "name", "regionkey"}, {BIGINT(), VARCHAR(), BIGINT()});

  assertReadWithFilters(
      "nation.parquet", rowType, std::move(filters), expected);
  filters.clear();

  // Test "name <= 'CANADA'".
  filters.insert({"name", Filter::lessThanOrEqual("CANADA")});
  expected = makeRowVector({
      makeFlatVector<int64_t>({0, 1, 2, 3}),
      makeFlatVector<std::string>({"ALGERIA", "ARGENTINA", "BRAZIL", "CANADA"}),
      makeFlatVector<int64_t>({0, 1, 1, 1}),
  });
  assertReadWithFilters(
      "nation.parquet", rowType, std::move(filters), expected);
  filters.clear();

  // Test "name > UNITED KINGDOM".
  filters.insert({"name", Filter::greaterThan("UNITED KINGDOM")});
  expected = makeRowVector({
      makeFlatVector<int64_t>({21, 24}),
      makeFlatVector<std::string>({"VIETNAM", "UNITED STATES"}),
      makeFlatVector<int64_t>({2, 1}),
  });
  assertReadWithFilters(
      "nation.parquet", rowType, std::move(filters), expected);
  filters.clear();

  // Test "name >= 'UNITED KINGDOM'".
  filters.insert({"name", Filter::greaterThanOrEqual("UNITED KINGDOM")});
  expected = makeRowVector({
      makeFlatVector<int64_t>({21, 23, 24}),
      makeFlatVector<std::string>(
          {"VIETNAM", "UNITED KINGDOM", "UNITED STATES"}),
      makeFlatVector<int64_t>({2, 3, 1}),
  });
  assertReadWithFilters(
      "nation.parquet", rowType, std::move(filters), expected);
  filters.clear();

  // Test "name = 'CANADA'".
  filters.insert({"name", Filter::equal("CANADA")});
  expected = makeRowVector({
      makeFlatVector<int64_t>(1, [](auto row) { return row + 3; }),
      makeFlatVector<std::string>({"CANADA"}),
      makeFlatVector<int64_t>(1, [](auto row) { return row + 1; }),
  });
  assertReadWithFilters(
      "nation.parquet", rowType, std::move(filters), expected);
  filters.clear();

  // Test "name IN ('CANADA', 'UNITED KINGDOM')".
  filters.insert(
      {"name", Filter::in({std::string("CANADA"), "UNITED KINGDOM"})});
  expected = makeRowVector({
      makeFlatVector<int64_t>({3, 23}),
      makeFlatVector<std::string>({"CANADA", "UNITED KINGDOM"}),
      makeFlatVector<int64_t>({1, 3}),
  });
  assertReadWithFilters(
      "nation.parquet", rowType, std::move(filters), expected);
  filters.clear();

  // Test "name IN ('UNITED STATES', 'CANADA', 'INDIA', 'RUSSIA')".
  filters.insert(
      {"name",
       Filter::in(
           {std::string("UNITED STATES"), "INDIA", "CANADA", "RUSSIA"})});
  expected = makeRowVector({
      makeFlatVector<int64_t>({3, 8, 22, 24}),
      makeFlatVector<std::string>(
          {"CANADA", "INDIA", "RUSSIA", "UNITED STATES"}),
      makeFlatVector<int64_t>({1, 2, 3, 1}),
  });
  assertReadWithFilters(
      "nation.parquet", rowType, std::move(filters), expected);
  filters.clear();
}

TEST_F(ParquetReaderTest, readDifferentEncodingsWithFilter) {
  FilterMap filters;
  filters.insert({"n_1", Filter::equal(1)});
  auto rowType = ROW({"n_0", "n_1", "n_2"}, {INTEGER(), INTEGER(), VARCHAR()});
  auto expected = makeRowVector({
      makeFlatVector<int32_t>({1, 2, 3, 4, 1, 2, 3, 4, 6, 9}),
      makeFlatVector<int32_t>(10, [](auto /*row*/) { return 1; }),
      makeNullableFlatVector<std::string>(
          {"A",
           "B",
           std::nullopt,
           std::nullopt,
           "A",
           "B",
           std::nullopt,
           std::nullopt,
           "F",
           std::nullopt}),
  });
  assertReadWithFilters(
      "different_encodings_with_filter.parquet",
      rowType,
      std::move(filters),
      expected);
}

// This test is to verify filterRowGroups() doesn't throw the fileOffset Velox
// check failure
TEST_F(ParquetReaderTest, filterRowGroups) {
  // decimal_no_ColumnMetadata.parquet has one columns a: DECIMAL(9,1). It
  // doesn't have ColumnMetaData, and rowGroups_[0].columns[0].file_offset is 0.
  auto rowType = ROW("_c0", DECIMAL(9, 1));
  auto readerBundle =
      readerBuilder("decimal_no_ColumnMetadata.parquet", rowType)
          .withScanSpecOnly()
          .build();

  EXPECT_EQ(readerBundle.reader->numberOfRows(), 10ULL);
}

TEST_F(ParquetReaderTest, shouldIgnoreStatsForParquetMRVersions) {
  SemanticVersion v181("parquet-mr", 1, 8, 1);
  ParquetStatsContext ctx181{std::optional<SemanticVersion>(v181)};
  EXPECT_TRUE(ctx181.shouldIgnoreStatistics(thrift::Type::BYTE_ARRAY))
      << "ParquetStatsContext(parquet-mr 1.8.1) should ignore string stats";

  SemanticVersion v182("parquet-mr", 1, 8, 2);
  ParquetStatsContext ctx182{std::optional<SemanticVersion>(v182)};
  EXPECT_FALSE(ctx182.shouldIgnoreStatistics(thrift::Type::BYTE_ARRAY))
      << "ParquetStatsContext(parquet-mr 1.8.2) should not ignore string stats";
}

TEST_F(ParquetReaderTest, parseSemanticVersion) {
  auto version = SemanticVersion::parse("parquet-mr version 1.8.2");

  ASSERT_TRUE(version.has_value());
  EXPECT_EQ(version->toString(), "1.8.2");
}

TEST_F(ParquetReaderTest, parseOutOfRangeSemanticVersion) {
  for (const auto& input :
       {"parquet-mr version 999999999999999999999999.1.0",
        "parquet-mr version 1.999999999999999999999999.0",
        "parquet-mr version 1.0.999999999999999999999999"}) {
    EXPECT_NO_THROW({ EXPECT_FALSE(SemanticVersion::parse(input)); });
  }
}

// This test is to verify filterRowGroups() doesn't fail if offset is 0
TEST_F(ParquetReaderTest, filterRowGroupsWithZeroOffset) {
  auto rowType = ROW("IDX", INTEGER());
  auto readerBundle = readerBuilder("zero_offset_row_group.parquet", rowType)
                          .withScanSpecOnly()
                          .build();

  EXPECT_EQ(readerBundle.reader->numberOfRows(), 1L);
}

TEST_F(ParquetReaderTest, parseLongTagged) {
  // This is a case for long with annonation read
  auto reader = createReader("tagged_long.parquet");

  EXPECT_EQ(reader->numberOfRows(), 4ULL);

  auto type = reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  auto col0 = type->childAt(0);
  EXPECT_EQ(col0->type()->kind(), TypeKind::BIGINT);
  EXPECT_EQ(type->childByName("_c0"), col0);
}

TEST_F(ParquetReaderTest, preloadSmallFile) {
  const std::string sample(getExampleFilePath("sample.parquet"));

  auto file = std::make_shared<LocalReadFile>(sample);
  auto input = std::make_unique<BufferedInput>(
      file, FileIoContext{.pool = leafPool_.get()});

  auto reader = std::make_unique<ParquetReader>(
      std::move(input), makeDefaultReaderOptions());

  auto rowReader = createRowReaderFromReader(*reader, sampleSchema());

  // Ensure the input is small parquet file.
  const auto fileSize = file->size();
  ASSERT_TRUE(
      fileSize <= dwio::common::ReaderOptions::kDefaultFilePreloadThreshold ||
      fileSize <= dwio::common::ReaderOptions::kDefaultFooterSpeculativeIoSize);

  // Check the whole file already loaded.
  ASSERT_EQ(file->bytesRead(), fileSize);

  // Reset bytes read to check for duplicate reads.
  file->resetBytesRead();

  constexpr int kBatchSize = 10;
  auto result = BaseVector::create(sampleSchema(), 1, leafPool_.get());
  while (rowReader->next(kBatchSize, result)) {
    // Check no duplicate reads.
    ASSERT_EQ(file->bytesRead(), 0);
  }
}

TEST_F(ParquetReaderTest, prefetchRowGroups) {
  auto rowType = ROW("id", BIGINT());
  const int numRowGroups = 4;

  auto readerOptions = makeDefaultReaderOptions();
  // Disable preload of file.
  readerOptions.setFilePreloadThreshold(0);

  // Test different number of prefetch row groups.
  // 2: Less than total number of row groups.
  // 4: Exactly as total number of row groups.
  // 10: More than total number of row groups.
  const std::vector<int> numPrefetchRowGroups{
      dwio::common::ReaderOptions::kDefaultPrefetchRowGroups, 2, 4, 10};
  for (auto numPrefetch : numPrefetchRowGroups) {
    readerOptions.setPrefetchRowGroups(numPrefetch);

    auto reader = createReader("multiple_row_groups.parquet", readerOptions);
    EXPECT_EQ(reader->fileMetaData().numRowGroups(), numRowGroups);

    auto rowReader = createRowReaderFromReader(*reader, rowType, false);
    auto parquetRowReader = dynamic_cast<ParquetRowReader*>(rowReader.get());

    constexpr int kBatchSize = 1000;
    auto result = BaseVector::create(rowType, kBatchSize, pool_.get());

    for (int i = 0; i < numRowGroups; i++) {
      if (i > 0) {
        // If it's not the first row group, check if the previous row group has
        // been evicted.
        EXPECT_FALSE(parquetRowReader->isRowGroupBuffered(i - 1));
      }
      EXPECT_TRUE(parquetRowReader->isRowGroupBuffered(i));
      if (i < numRowGroups - 1) {
        // If it's not the last row group, check if the configured number of
        // row groups have been prefetched.
        for (int j = 1; j <= numPrefetch && i + j < numRowGroups; j++) {
          EXPECT_TRUE(parquetRowReader->isRowGroupBuffered(i + j));
        }
      }

      // Read current row group.
      auto actualRows = parquetRowReader->next(kBatchSize, result);
      // kBatchSize should be large enough to hold the entire row group.
      EXPECT_LE(actualRows, kBatchSize);
      // Advance to the next row group.
      parquetRowReader->nextRowNumber();
    }
  }
}

TEST_F(ParquetReaderTest, testEmptyRowGroups) {
  // empty_row_groups.parquet contains empty row groups
  auto fileSchema = ROW("a", INTEGER());
  auto readerBundle =
      readerBuilder("empty_row_groups.parquet", fileSchema).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 5ULL);

  auto rowType = readerBundle.reader->typeWithId();
  EXPECT_EQ(rowType->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(rowType->size(), 1ULL);

  auto integerType = rowType->childAt(0);
  EXPECT_EQ(integerType->type()->kind(), TypeKind::INTEGER);

  auto expected = makeRowVector({makeFlatVector<int32_t>({0, 3, 3, 3, 3})});

  assertReadWithReaderAndExpected(
      fileSchema, *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, testEnumType) {
  // enum_type.parquet contains 1 column (ENUM) with 3 rows.
  auto fileSchema = ROW("test", VARCHAR());
  auto readerBundle = readerBuilder("enum_type.parquet", fileSchema).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 3ULL);

  auto rowType = readerBundle.reader->typeWithId();
  EXPECT_EQ(rowType->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(rowType->size(), 1ULL);

  EXPECT_EQ(rowType->childAt(0)->type()->kind(), TypeKind::VARCHAR);

  auto expected =
      makeRowVector({makeFlatVector<StringView>({"FOO", "BAR", "FOO"})});

  assertReadWithReaderAndExpected(
      fileSchema, *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, readVarbinaryFromFLBA) {
  const std::string filename("varbinary_flba.parquet");
  auto selectedType = ROW("flba_field", VARBINARY());
  auto readerBundle = readerBuilder(filename, selectedType).build();

  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 8ULL);
  auto flbaCol =
      std::static_pointer_cast<const ParquetTypeWithId>(type->childAt(6));
  EXPECT_EQ(flbaCol->name_, "flba_field");
  EXPECT_EQ(flbaCol->parquetType_, thrift::Type::FIXED_LEN_BYTE_ARRAY);

  auto expected = std::string(1024, '*');
  VectorPtr result = BaseVector::create(selectedType, 0, &(*leafPool_));
  readerBundle.rowReader->next(1, result);
  EXPECT_EQ(
      expected,
      result->as<RowVector>()
          ->childAt(0)
          ->loadedVector()
          ->asFlatVector<StringView>()
          ->valueAt(0));
}

// Regression test for skipping FIXED_LEN_BYTE_ARRAY values under a filter on a
// sibling column. See flba_skip.parquet in examples/README.md for the fixture.
TEST_F(ParquetReaderTest, fixedLenByteArraySkipWithFilter) {
  const std::string filename("flba_skip.parquet");
  const auto fileSchema = ROW({"key", "value"}, {INTEGER(), VARBINARY()});

  constexpr int32_t kNumRows = 40;
  std::vector<int64_t> evenKeys;
  for (int64_t i = 0; i < kNumRows; i += 2) {
    evenKeys.push_back(i);
  }
  const auto kNumSelected = static_cast<vector_size_t>(evenKeys.size());
  FilterMap filters;
  filters.insert(
      {"key",
       std::make_unique<common::BigintValuesUsingBitmask>(
           0, kNumRows - 2, std::move(evenKeys), false)});

  // Backing storage for the expected 4-byte big-endian values.
  std::vector<std::string> valueStore;
  for (int32_t i = 0; i < kNumRows; i += 2) {
    const auto u = static_cast<uint32_t>(i);
    std::string bytes(4, '\0');
    bytes[0] = static_cast<char>((u >> 24) & 0xffU);
    bytes[1] = static_cast<char>((u >> 16) & 0xffU);
    bytes[2] = static_cast<char>((u >> 8) & 0xffU);
    bytes[3] = static_cast<char>(u & 0xffU);
    valueStore.push_back(std::move(bytes));
  }
  auto expected = makeRowVector(
      {"key", "value"},
      {
          makeFlatVector<int32_t>(
              kNumSelected, [](auto row) { return row * 2; }),
          makeFlatVector<StringView>(
              kNumSelected,
              [&](auto row) { return StringView(valueStore[row]); },
              nullptr,
              VARBINARY()),
      });

  assertReadWithFilters(filename, fileSchema, std::move(filters), expected);
}

// Reads the dictionary-encoded FIXED_LEN_BYTE_ARRAY column of
// flba_dictionary_string_binary.parquet. See examples/README.md for the
// fixture.
TEST_F(ParquetReaderTest, readDictFLBAStringBinary) {
  const std::string filename("flba_dictionary_string_binary.parquet");
  const std::string berry("b\0rry", 5);
  const std::vector<std::optional<std::string>> values = {
      "apple",
      std::nullopt,
      berry,
      "cider",
      "apple",
      std::nullopt,
      "cider",
      berry,
  };

  // Without a file schema, the unannotated column reads as VARBINARY.
  {
    const auto rowType = ROW("value", VARBINARY());
    auto readerBundle = readerBuilder(filename, rowType).build();
    EXPECT_EQ(readerBundle.reader->numberOfRows(), 8ULL);
    auto column = std::static_pointer_cast<const ParquetTypeWithId>(
        readerBundle.reader->typeWithId()->childAt(0));
    EXPECT_EQ(column->parquetType_, thrift::Type::FIXED_LEN_BYTE_ARRAY);
    EXPECT_EQ(*column->type(), *VARBINARY());

    auto expected = makeNamedRowVector(
        "value", makeNullableFlatVector<std::string>(values, VARBINARY()));
    assertReadWithReaderAndExpected(
        rowType, *readerBundle.rowReader, expected, *leafPool_);
  }

  // A VARCHAR file schema reads the same bytes as VARCHAR.
  {
    const auto rowType = ROW("value", VARCHAR());
    auto readerOptions = makeDefaultReaderOptions();
    readerOptions.setFileSchema(rowType);
    auto readerBundle =
        readerBuilder(filename, rowType).options(readerOptions).build();
    EXPECT_EQ(
        *readerBundle.reader->typeWithId()->childAt(0)->type(), *VARCHAR());

    auto expected = makeNamedRowVector(
        "value", makeNullableFlatVector<std::string>(values, VARCHAR()));
    assertReadWithReaderAndExpected(
        rowType, *readerBundle.rowReader, expected, *leafPool_);
  }

  // A BytesValues filter selects rows by dictionary value and drops nulls.
  {
    FilterMap filters;
    filters.insert(
        {"value",
         std::make_unique<common::BytesValues>(
             std::vector<std::string>{"apple", berry},
             /*nullAllowed=*/false)});
    auto expected = makeNamedRowVector(
        "value",
        makeFlatVector<std::string>(
            {"apple", berry, "apple", berry}, VARBINARY()));
    assertReadWithFilters(
        filename, ROW("value", VARBINARY()), std::move(filters), expected);
  }
}

// Reads FIXED_LEN_BYTE_ARRAY strings from DELTA_BYTE_ARRAY pages, which
// parquet-mr writes with v2 pages when dictionary encoding is disabled or falls
// back.
TEST_F(ParquetReaderTest, readDeltaByteArrayFLBAStringBinary) {
  const std::string berry("b\0rry", 5);
  const std::vector<std::optional<std::string>> values = {
      "apple",
      std::nullopt,
      berry,
      "cider",
      "apple",
      std::nullopt,
      "cider",
      berry,
  };
  const auto file = writeFixedLenByteArray(
      VARBINARY(),
      /*typeLength=*/5,
      parquet::arrow::Encoding::kDeltaByteArray,
      values);

  // Without a file schema, the unannotated column reads as VARBINARY.
  {
    const auto rowType = ROW("value", VARBINARY());
    auto reader = createReaderFromBytes(file, makeDefaultReaderOptions());
    EXPECT_THAT(
        reader->fileMetaData().rowGroup(0).columnChunk(0).encodings(),
        testing::Contains(thrift::Encoding::DELTA_BYTE_ARRAY));
    auto column = std::static_pointer_cast<const ParquetTypeWithId>(
        reader->typeWithId()->childAt(0));
    EXPECT_EQ(column->parquetType_, thrift::Type::FIXED_LEN_BYTE_ARRAY);
    EXPECT_EQ(*column->type(), *VARBINARY());

    auto rowReader = createRowReaderFromReader(*reader, rowType);
    auto expected = makeRowVector(
        {"value"}, {makeNullableFlatVector<std::string>(values, VARBINARY())});
    assertReadWithReaderAndExpected(rowType, *rowReader, expected, *leafPool_);
  }

  // A VARCHAR file schema reads the same bytes as VARCHAR.
  {
    const auto rowType = ROW("value", VARCHAR());
    auto readerOptions = makeDefaultReaderOptions();
    readerOptions.setFileSchema(rowType);
    auto reader = createReaderFromBytes(file, readerOptions);
    EXPECT_EQ(*reader->typeWithId()->childAt(0)->type(), *VARCHAR());

    auto rowReader = createRowReaderFromReader(*reader, rowType);
    auto expected = makeRowVector(
        {"value"}, {makeNullableFlatVector<std::string>(values, VARCHAR())});
    assertReadWithReaderAndExpected(rowType, *rowReader, expected, *leafPool_);
  }

  // A BytesValues filter selects rows by value and drops nulls.
  {
    auto reader = createReaderFromBytes(file, makeDefaultReaderOptions());
    FilterMap filters;
    filters.insert(
        {"value",
         std::make_unique<common::BytesValues>(
             std::vector<std::string>{"apple", berry},
             /*nullAllowed=*/false)});
    auto expected = makeRowVector(
        {"value"},
        {makeFlatVector<std::string>(
            {"apple", berry, "apple", berry}, VARBINARY())});
    assertReadWithReaderAndFilters(
        *reader, ROW("value", VARBINARY()), std::move(filters), expected);
  }

  // Values must be as long as the type length of the column.
  {
    const auto rowType = ROW("value", VARBINARY());
    auto reader = createReaderFromBytes(
        overrideTypeLength(file, /*schemaIndex=*/1, /*typeLength=*/6),
        makeDefaultReaderOptions());
    auto rowReader = createRowReaderFromReader(*reader, rowType);
    VELOX_ASSERT_THROW(
        read(*rowReader, rowType, values.size(), {}),
        "(5 vs. 6) DELTA_BYTE_ARRAY value length must equal the FIXED_LEN_BYTE_ARRAY type length");
  }
}

TEST_F(ParquetReaderTest, readBinaryAsStringFromNation) {
  const std::string filename("nation.parquet");

  auto readerOptions = makeDefaultReaderOptions();
  auto outputRowType =
      ROW({"nationkey", "name", "regionkey", "comment"},
          {BIGINT(), VARCHAR(), BIGINT(), VARCHAR()});

  readerOptions.setFileSchema(outputRowType);
  auto reader = createReader(filename, readerOptions);
  EXPECT_EQ(reader->numberOfRows(), 25ULL);
  auto rowType = reader->typeWithId();
  EXPECT_EQ(rowType->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(rowType->size(), 4ULL);
  EXPECT_EQ(rowType->childAt(1)->type()->kind(), TypeKind::VARCHAR);

  auto rowReader = createRowReaderFromReader(*reader, outputRowType);

  auto expected = std::string("ALGERIA");
  VectorPtr result = BaseVector::create(outputRowType, 0, &(*leafPool_));
  rowReader->next(1, result);
  auto nameVector = result->as<RowVector>()->childAt(1);
  ASSERT_TRUE(isLazyNotLoaded(*nameVector));
  EXPECT_EQ(
      expected,
      nameVector->loadedVector()->asFlatVector<StringView>()->valueAt(0));
}

TEST_F(ParquetReaderTest, readComplexType) {
  const std::string filename("complex_with_varchar_varbinary.parquet");

  auto readerOptions = makeDefaultReaderOptions();
  auto outputRowType =
      ROW({"a", "b", "c", "d"},
          {ARRAY(VARCHAR()),
           ARRAY(VARBINARY()),
           MAP(VARCHAR(), BIGINT()),
           MAP(VARBINARY(), BIGINT())});

  readerOptions.setFileSchema(outputRowType);
  auto reader = createReader(filename, readerOptions);
  EXPECT_EQ(reader->numberOfRows(), 1);
  auto rowType = reader->rowType();
  EXPECT_EQ(rowType->kind(), TypeKind::ROW);
  EXPECT_EQ(rowType->size(), 4);
  EXPECT_EQ(*rowType, *outputRowType);

  auto rowReader = createRowReaderFromReader(*reader, outputRowType);

  VectorPtr result = BaseVector::create(outputRowType, 0, &(*leafPool_));
  rowReader->next(1, result);
  auto aColVector = result->as<RowVector>()
                        ->childAt(0)
                        ->loadedVector()
                        ->as<ArrayVector>()
                        ->elements();
  EXPECT_EQ(aColVector->size(), 3);
  EXPECT_EQ(aColVector->encoding(), VectorEncoding::Simple::DICTIONARY);
  EXPECT_EQ(
      aColVector->asUnchecked<DictionaryVector<StringView>>()->valueAt(0).str(),
      "AAAA");

  auto cColVector =
      result->as<RowVector>()->childAt(2)->loadedVector()->as<MapVector>();
  auto mapKeys = cColVector->mapKeys();
  EXPECT_EQ(mapKeys->size(), 2);
  EXPECT_EQ(mapKeys->encoding(), VectorEncoding::Simple::DICTIONARY);
  EXPECT_EQ(
      mapKeys->asUnchecked<DictionaryVector<StringView>>()->valueAt(0).str(),
      "foo");
}

TEST_F(ParquetReaderTest, readFixedLenBinaryAsStringFromUuid) {
  const std::string filename("uuid.parquet");

  auto readerOptions = makeDefaultReaderOptions();
  auto outputRowType = ROW("uuid_field", VARCHAR());

  readerOptions.setFileSchema(outputRowType);
  auto reader = createReader(filename, readerOptions);
  EXPECT_EQ(reader->numberOfRows(), 3ULL);
  auto rowType = reader->typeWithId();
  EXPECT_EQ(rowType->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(rowType->size(), 1ULL);
  EXPECT_EQ(rowType->childAt(0)->type()->kind(), TypeKind::VARCHAR);

  auto rowReader = createRowReaderFromReader(*reader, outputRowType);

  auto expected = std::string("5468454a-363f-ccc8-7d0b-76072a75dfaa");
  VectorPtr result = BaseVector::create(outputRowType, 0, &(*leafPool_));
  rowReader->next(1, result);
  auto uuidVector = result->as<RowVector>()->childAt(0);
  ASSERT_TRUE(isLazyNotLoaded(*uuidVector));
  EXPECT_EQ(
      expected,
      uuidVector->loadedVector()->asFlatVector<StringView>()->valueAt(0));
}

TEST_F(ParquetReaderTest, testV2PageWithZeroMaxDefRep) {
  auto outputRowType = ROW("regionkey", BIGINT());
  auto readerBundle = readerBuilder("v2_page.parquet", outputRowType).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 5ULL);

  auto rowType = readerBundle.reader->typeWithId();
  EXPECT_EQ(rowType->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(rowType->size(), 1ULL);

  EXPECT_EQ(rowType->childAt(0)->type()->kind(), TypeKind::BIGINT);

  auto expected = makeRowVector({makeFlatVector<int64_t>({0, 1, 2, 3, 4})});

  assertReadWithReaderAndExpected(
      outputRowType, *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, readComplexTypeWithV2Page) {
  auto outputRowType =
      ROW({"nums", "props"}, {ARRAY(INTEGER()), MAP(VARCHAR(), INTEGER())});
  auto readerBundle =
      readerBuilder("complex_type_v2_page.parquet", outputRowType).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 1ULL);

  auto rowType = readerBundle.reader->typeWithId();
  EXPECT_EQ(rowType->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(rowType->size(), 2ULL);

  auto expected = makeRowVector(
      {makeArrayVectorFromJson<int32_t>({"[4 ,5]"}),
       makeMapVectorFromJson<std::string, int32_t>(
           {"{\"x\": 99, \"y\": 100}"})});
  assertReadWithReaderAndExpected(
      outputRowType, *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, arrayOfMapOfIntKeyArrayValue) {
  //  The Schema is of type
  //  message hive_schema {
  //    optional group test (LIST) {
  //      repeated group array (MAP) {
  //        repeated group key_value (MAP_KEY_VALUE) {
  //          required binary key (UTF8);
  //          optional group value (LIST) {
  //            repeated int32 array;
  //          }
  //        }
  //      }
  //    }
  //  }
  const std::string expectedVeloxType =
      "ROW<test:ARRAY<MAP<VARCHAR,ARRAY<INTEGER>>>>";
  auto rowType = ROW("test", ARRAY(MAP(VARCHAR(), ARRAY(INTEGER()))));
  auto readerBundle =
      readerBuilder("array_of_map_of_int_key_array_value.parquet", rowType)
          .withScanSpecOnly()
          .build();
  EXPECT_EQ(readerBundle.reader->rowType()->toString(), expectedVeloxType);
  auto type = readerBundle.reader->typeWithId();
  auto result = BaseVector::create(rowType, 10, leafPool_.get());
  constexpr int kBatchSize = 1000;
  while (readerBundle.rowReader->next(kBatchSize, result)) {
  }
}

TEST_F(ParquetReaderTest, arrayOfMapOfIntKeyStructValue) {
  //  The Schema is of type
  //   message hive_schema {
  //    optional group test (LIST) {
  //      repeated group array (MAP) {
  //        repeated group key_value (MAP_KEY_VALUE) {
  //          required int32 key;
  //          optional group value {
  //            optional binary stringfield (UTF8);
  //            optional int64 longfield;
  //          }
  //        }
  //      }
  //    }
  //  }
  const std::string expectedVeloxType =
      "ROW<test:ARRAY<MAP<INTEGER,ROW<stringfield:VARCHAR,longfield:BIGINT>>>>";
  auto reader = createReader("array_of_map_of_int_key_struct_value.parquet");
  EXPECT_EQ(reader->rowType()->toString(), expectedVeloxType);
  auto type = reader->typeWithId();
  auto rowType = reader->rowType();
  auto rowReader = createRowReaderFromReader(*reader, rowType, false);
  auto result = BaseVector::create(rowType, 10, leafPool_.get());
  constexpr int kBatchSize = 1000;
  while (rowReader->next(kBatchSize, result)) {
  }
}

TEST_F(ParquetReaderTest, structOfArrayOfArray) {
  //  The Schema is of type
  //  message hive_schema {
  //    optional group test {
  //      optional group stringarrayfield (LIST) {
  //        repeated group array (LIST) {
  //          repeated binary array (UTF8);
  //        }
  //      }
  //      optional group intarrayfield (LIST) {
  //        repeated group array (LIST) {
  //          repeated int32 array;
  //        }
  //      }
  //    }
  //  }
  const std::string expectedVeloxType =
      "ROW<test:ROW<stringarrayfield:ARRAY<ARRAY<VARCHAR>>,intarrayfield:ARRAY<ARRAY<INTEGER>>>>";
  auto rowType =
      ROW("test",
          ROW({"stringarrayfield", "intarrayfield"},
              {ARRAY(ARRAY(VARCHAR())), ARRAY(ARRAY(INTEGER()))}));
  auto readerBundle = readerBuilder("struct_of_array_of_array.parquet", rowType)
                          .withScanSpecOnly()
                          .build();
  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  EXPECT_EQ(readerBundle.reader->rowType()->toString(), expectedVeloxType);

  auto test_column = type->childAt(0);
  EXPECT_EQ(test_column->type()->kind(), TypeKind::ROW);
  EXPECT_EQ(type->childByName("test"), test_column);

  // test_column has 2 children
  EXPECT_EQ(test_column->size(), 2ULL);
  // explore 1st child of test_column
  auto stringarrayfield_column = test_column->childAt(0);
  EXPECT_EQ(stringarrayfield_column->type()->kind(), TypeKind::ARRAY);

  // stringarrayfield_column column has 1 child
  EXPECT_EQ(stringarrayfield_column->size(), 1ULL);
  // explore 1st child of stringarrayfield_column
  auto array_column = stringarrayfield_column->childAt(0);
  EXPECT_EQ(array_column->type()->kind(), TypeKind::ARRAY);

  // array_column column has 1 child
  EXPECT_EQ(array_column->size(), 1ULL);
  // explore 1st child of array_column
  auto array_leaf_column = array_column->childAt(0);
  EXPECT_EQ(array_leaf_column->type()->kind(), TypeKind::VARCHAR);

  // explore 2nd child of test_column
  auto intarrayfield_column = test_column->childAt(1);
  EXPECT_EQ(intarrayfield_column->type()->kind(), TypeKind::ARRAY);
  EXPECT_EQ(test_column->childByName("intarrayfield"), intarrayfield_column);

  // intarrayfield_column column has 1 child
  EXPECT_EQ(intarrayfield_column->size(), 1ULL);
  // explore 1st child of intarrayfield_column
  auto array_column_for_intarrayfield = intarrayfield_column->childAt(0);
  EXPECT_EQ(array_column_for_intarrayfield->type()->kind(), TypeKind::ARRAY);

  // array_column_for_intarrayfield column has 1 child
  EXPECT_EQ(array_column_for_intarrayfield->size(), 1ULL);
  // explore 1st child
  auto array_leaf_column_for_intarrayfield =
      array_column_for_intarrayfield->childAt(0);
  EXPECT_EQ(
      array_leaf_column_for_intarrayfield->type()->kind(), TypeKind::INTEGER);

  auto result = BaseVector::create(rowType, 10, leafPool_.get());
  constexpr int kBatchSize = 1000;
  while (readerBundle.rowReader->next(kBatchSize, result)) {
  }
}

TEST_F(ParquetReaderTest, cheapestRepDefSource) {
  constexpr vector_size_t kNumRows = 100;
  constexpr vector_size_t kElementsPerRow = 10;
  std::vector<vector_size_t> detailOffsets(kNumRows);
  for (auto row = 0; row < kNumRows; ++row) {
    detailOffsets[row] = row * kElementsPerRow;
  }
  const auto details = makeArrayVector(
      detailOffsets,
      makeNamedRowVector(
          "value",
          makeFlatVector<std::string>(kNumRows * kElementsPerRow, [](auto row) {
            return std::string(256, 'x') + std::to_string(row);
          })));
  const auto vector = makeNamedRowVector(
      "target",
      makeRowVector(
          {"details", "suffix"},
          {details, makeFlatVector<std::string>(kNumRows, [](auto row) {
             return "s" + std::to_string(row);
           })}));
  const auto* sink = write(vector, ParquetWriterOptions{});

  auto readerOptions = makeDefaultReaderOptions();
  auto reader = createReaderInMemory(*sink, readerOptions);
  const auto fileMetaData = reader->fileMetaData();
  ASSERT_EQ(fileMetaData.numRowGroups(), 1);
  const auto rowGroup = fileMetaData.rowGroup(0);
  ASSERT_LT(
      rowGroup.columnChunk(1).readSize(), rowGroup.columnChunk(0).readSize());

  auto scanSpec = std::make_shared<ScanSpec>("");
  auto* targetSpec = scanSpec->getOrCreateChild(Subfield("target"));
  targetSpec->setFilter(Filter::isNotNull());
  targetSpec->setProjectOut(false);
  const auto source =
      syntheticRepDefSourceInfo(*reader, readerOptions, *scanSpec);
  EXPECT_EQ(source.column, 1);
  EXPECT_EQ(source.kind, TypeKind::VARCHAR);
}

// The first physical branch ends in a legacy repeated VARCHAR. Reading the
// enclosing struct with no logical children must use the cheaper INTEGER leaf.
TEST_F(ParquetReaderTest, legacyRepDefSource) {
  auto readerOptions = makeDefaultReaderOptions();
  readerOptions.setColumnMappingMode(ColumnMappingMode::kName);
  auto reader = createReader("struct_of_array_of_array.parquet", readerOptions);
  auto scanSpec = std::make_shared<ScanSpec>("");
  auto* structSpec = scanSpec->getOrCreateChild(Subfield("test"));
  structSpec->setFilter(Filter::isNotNull());
  structSpec->setProjectOut(false);

  const auto fileMetaData = reader->fileMetaData();
  ASSERT_EQ(fileMetaData.numRowGroups(), 1);
  const auto rowGroup = fileMetaData.rowGroup(0);
  ASSERT_LT(
      rowGroup.columnChunk(1).readSize(), rowGroup.columnChunk(0).readSize());
  const auto source =
      syntheticRepDefSourceInfo(*reader, readerOptions, *scanSpec);
  EXPECT_EQ(source.column, 1);
  EXPECT_EQ(source.kind, TypeKind::INTEGER);

  RowReaderOptions options;
  options.setScanSpec(scanSpec);
  auto rowReader = reader->createRowReader(options);
  auto result = BaseVector::create(ROW({}, {}), 0, leafPool_.get());
  EXPECT_EQ(rowReader->next(20'000, result), 13'520);
  EXPECT_EQ(result->size(), 13'520);
}

TEST_F(ParquetReaderTest, testLzoDataPage) {
  auto outputRowType = ROW(
      {"test"},
      {ROW({"intfield", "stringarrayfield"}, {INTEGER(), ARRAY(VARCHAR())})});
  auto readerBundle = readerBuilder("lzo.parquet", outputRowType).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 23'547ULL);

  VectorPtr result = BaseVector::create(outputRowType, 0, &*leafPool_);
  readerBundle.rowReader->next(23'547ULL, result);
  EXPECT_EQ(23'547ULL, result->size());
  auto* rowVector = result->asUnchecked<RowVector>();
  auto* values =
      rowVector->childAt(0)->loadedVector()->asUnchecked<RowVector>();
  auto* intField = values->childAt(0)->loadedVector()->asFlatVector<int32_t>();
  auto* stringArray = values->childAt(1)->loadedVector()->as<ArrayVector>();
  EXPECT_EQ(intField->valueAt(0), 1);
  EXPECT_EQ(intField->valueAt(23'546), 13);
  EXPECT_EQ(
      stringArray->elements()->asFlatVector<StringView>()->valueAt(0).str(),
      "0");
  EXPECT_EQ(
      stringArray->elements()
          ->asFlatVector<StringView>()
          ->valueAt(31'232)
          .str(),
      "31232");
}

TEST_F(ParquetReaderTest, testEmptyV2DataPage) {
  auto outputRowType = ROW("test", REAL());
  auto readerBundle =
      readerBuilder("empty_v2datapage.parquet", outputRowType).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows(), 30001ULL);
  EXPECT_EQ(*(readerBundle.reader->typeWithId()->type()), *outputRowType);

  auto expected = makeRowVector({makeFlatVector<float>(
      30001, [](auto /*row*/) { return 1; }, nullEvery(1))});

  assertReadWithReaderAndExpected(
      outputRowType, *readerBundle.rowReader, expected, *leafPool_);
}

TEST_F(ParquetReaderTest, parquet251) {
  FilterMap filters;
  filters.insert({"str", Filter::equal("2")});
  auto expected = makeRowVector({
      makeFlatVector<std::string>({"2"}),
  });
  auto rowType = ROW("str", VARCHAR());
  assertReadWithFilters(
      "parquet-251.parquet", rowType, std::move(filters), expected);
}

TEST_F(ParquetReaderTest, fileColumnVarcharToMetadataColumnMismatchTest) {
  auto readerOptions = makeDefaultReaderOptions();

  auto runVarcharColTest = [&](const TypePtr& requestedType) {
    // The type in the file is a BYTE_ARRAY resolving to VARCHAR.
    // The requested type must match with what is requested as otherwise:
    // - errors occur in the column readers
    // - SIGSEGVs can be encountered during partitioning and subsequent
    // operators following the table scan
    auto outputRowType =
        ROW({"nationkey", "name", "regionkey", "comment"},
            {BIGINT(), requestedType, BIGINT(), VARCHAR()});

    // Sets the metadata schema requested, for example from Hive, and not the
    // schema from the file.
    readerOptions.setFileSchema(outputRowType);
    VELOX_ASSERT_THROW(
        createReader("nation.parquet", readerOptions),
        fmt::format(
            "Converted type VARCHAR is not allowed for requested type {} for file column 'name'",
            requestedType->toString()));
  };

  auto types = std::vector<TypePtr>{
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      DECIMAL(10, 2),
      REAL(),
      DOUBLE(),
      TIMESTAMP(),
      DATE(),
      VARBINARY()};

  for (const auto& type : types) {
    runVarcharColTest(type);
  }
}

TEST_F(ParquetReaderTest, readerWithSchema) {
  // Create an in-memory writer.
  auto sink = std::make_unique<MemorySink>(
      1024 * 1024, dwio::common::FileSink::Options{.pool = leafPool_.get()});
  auto sinkPtr = sink.get();
  const auto data = makeRowVector(
      {makeFlatVector<int64_t>({1}),
       makeArrayVectorFromJson<int32_t>({"[4 ,5]"})});
  parquet::ParquetWriterOptions writerOptions;
  dwio::common::WriterOptions options;
  options.formatSpecificOptions =
      std::make_shared<parquet::ParquetWriterOptions>(writerOptions);

  // key, element are Parquet reserved keywords.
  // Ensure we handle them properly during the schema inference.
  auto schema = ROW({"key", "element"}, {BIGINT(), ARRAY(INTEGER())});

  auto writer = std::make_unique<facebook::velox::parquet::Writer>(
      std::move(sink), options, rootPool_, schema);
  writer->write(data);
  writer->close();

  // Create the reader.
  auto readerOptions = makeDefaultReaderOptions();
  readerOptions.setFileSchema(schema);
  std::string dataBuf(sinkPtr->data(), sinkPtr->size());
  auto file = std::make_shared<InMemoryReadFile>(std::move(dataBuf));
  auto buffer = std::make_unique<dwio::common::BufferedInput>(
      file, FileIoContext{.pool = &readerOptions.memoryPool()});
  ParquetReader reader(std::move(buffer), readerOptions);

  EXPECT_EQ(reader.rowType()->toString(), schema->toString());
}

// Test that loadFileMetaData rejects a Parquet trailer whose 4-byte
// footerLength is near UINT32_MAX. The validation footerLength + 12 must be
// computed in 64-bit; a 32-bit computation wraps to a tiny value that passes
// the file-length check and drives an out-of-bounds read while reassembling
// the footer.
TEST_F(ParquetReaderTest, corruptFooterLengthWraps) {
  // Trailer layout: [padding][4-byte footerLength][PAR1]. Choosing a
  // footerLength close to UINT32_MAX makes footerLength + 12 wrap to 4 in
  // 32-bit arithmetic, which trivially satisfies the wrapped guard.
  std::string dataBuf(8, '\0');
  const uint32_t corruptFooterLength = 0xFFFFFFF8;
  dataBuf.append(
      reinterpret_cast<const char*>(&corruptFooterLength), sizeof(uint32_t));
  dataBuf.append("PAR1");

  auto readerOptions = makeDefaultReaderOptions();
  auto file = std::make_shared<InMemoryReadFile>(std::move(dataBuf));
  auto buffer = std::make_unique<dwio::common::BufferedInput>(
      file, FileIoContext{.pool = &readerOptions.memoryPool()});

  VELOX_ASSERT_THROW(
      ParquetReader(std::move(buffer), readerOptions),
      "is inconsistent with file length");
}

// Regression test for the BooleanDecoder dense fast path. A dense read whose
// row count is not a multiple of 8 must preserve the unread bits of the
// current byte so a subsequent read resumes at the correct bit. Reading a
// plain-encoded boolean page in two dense chunks split at row 3 (a
// non-multiple of 8) previously dropped the remaining 5 bits of the first
// byte and misaligned every following value.
TEST_F(ParquetReaderTest, booleanDenseReadSplitAcrossByte) {
  const auto rowType = ROW({"b"}, {BOOLEAN()});
  // 40 rows span 5 encoded bytes; the pattern is non-periodic over a byte so
  // a misaligned resume produces observably wrong values.
  constexpr int32_t kNumRows = 40;
  auto values = makeFlatVector<bool>(
      kNumRows, [](auto row) { return (row % 3) == 0 || (row % 7) == 0; });
  auto data = makeNamedRowVector("b", values);

  auto* sink = write(data);
  auto readerBundle = readerBuilder(*sink, rowType).build();
  ASSERT_EQ(readerBundle.reader->numberOfRows(), kNumRows);

  auto& rowReader = *readerBundle.rowReader;
  auto result = BaseVector::create(rowType, 0, leafPool_.get());

  // First dense chunk: 3 rows, ending mid first byte (non-multiple of 8).
  ASSERT_EQ(rowReader.next(3, result), 3);
  {
    auto* flat = result->as<RowVector>()
                     ->childAt(0)
                     ->loadedVector()
                     ->asFlatVector<bool>();
    for (int32_t i = 0; i < 3; ++i) {
      EXPECT_EQ(flat->valueAt(i), values->valueAt(i)) << "row " << i;
    }
  }

  // Second dense chunk: the remaining rows must resume at row 3.
  ASSERT_EQ(rowReader.next(kNumRows, result), kNumRows - 3);
  {
    auto* flat = result->as<RowVector>()
                     ->childAt(0)
                     ->loadedVector()
                     ->asFlatVector<bool>();
    for (int32_t i = 0; i < kNumRows - 3; ++i) {
      EXPECT_EQ(flat->valueAt(i), values->valueAt(i + 3)) << "row " << (i + 3);
    }
  }
}

TEST_F(ParquetReaderTest, columnStatistics) {
  auto data = makeRowVector(
      {"a", "b", "c"},
      {
          makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
          makeFlatVector<double>({1.1, 2.2, 3.3, 4.4, 5.5}),
          makeFlatVector<std::string>({"aaa", "bbb", "ccc", "ddd", "eee"}),
      });

  auto* sink = write(data);
  auto reader = createReaderInMemory(*sink);
  const auto& schema = reader->typeWithId();

  // Root ROW type — no stats for non-leaf.
  EXPECT_EQ(reader->columnStatistics(schema->id()), nullptr);

  // Out of range.
  EXPECT_EQ(reader->columnStatistics(schema->maxId() + 1), nullptr);

  // BIGINT column.
  {
    auto stats = reader->columnStatistics(schema->childByName("a")->id());
    ASSERT_NE(stats, nullptr);
    EXPECT_EQ(stats->getNumberOfValues(), 5);
    EXPECT_FALSE(stats->hasNull().value());
    auto* intStats =
        dynamic_cast<dwio::common::IntegerColumnStatistics*>(stats.get());
    ASSERT_NE(intStats, nullptr);
    EXPECT_EQ(intStats->getMinimum(), 1);
    EXPECT_EQ(intStats->getMaximum(), 5);
  }

  // DOUBLE column.
  {
    auto stats = reader->columnStatistics(schema->childByName("b")->id());
    ASSERT_NE(stats, nullptr);
    EXPECT_EQ(stats->getNumberOfValues(), 5);
    EXPECT_FALSE(stats->hasNull().value());
    auto* doubleStats =
        dynamic_cast<dwio::common::DoubleColumnStatistics*>(stats.get());
    ASSERT_NE(doubleStats, nullptr);
    EXPECT_EQ(doubleStats->getMinimum(), 1.1);
    EXPECT_EQ(doubleStats->getMaximum(), 5.5);
  }

  // VARCHAR column.
  {
    auto stats = reader->columnStatistics(schema->childByName("c")->id());
    ASSERT_NE(stats, nullptr);
    EXPECT_EQ(stats->getNumberOfValues(), 5);
    EXPECT_FALSE(stats->hasNull().value());
    auto* stringStats =
        dynamic_cast<dwio::common::StringColumnStatistics*>(stats.get());
    ASSERT_NE(stringStats, nullptr);
    EXPECT_EQ(stringStats->getMinimum(), "aaa");
    EXPECT_EQ(stringStats->getMaximum(), "eee");
  }
}

TEST_F(ParquetReaderTest, columnStatisticsWithNulls) {
  auto data = makeRowVector(
      {"a"},
      {
          makeNullableFlatVector<int64_t>(
              {1, std::nullopt, 3, std::nullopt, 5}),
      });

  auto* sink = write(data);
  auto reader = createReaderInMemory(*sink);
  const auto& schema = reader->typeWithId();

  auto stats = reader->columnStatistics(schema->childByName("a")->id());
  ASSERT_NE(stats, nullptr);
  EXPECT_EQ(stats->getNumberOfValues(), 3);
  EXPECT_TRUE(stats->hasNull().value());
  auto* intStats =
      dynamic_cast<dwio::common::IntegerColumnStatistics*>(stats.get());
  ASSERT_NE(intStats, nullptr);
  EXPECT_EQ(intStats->getMinimum(), 1);
  EXPECT_EQ(intStats->getMaximum(), 5);
}

TEST_F(ParquetReaderTest, columnStatisticsMultipleRowGroups) {
  // Use a small flush size to force multiple row groups.
  dwio::common::WriterOptions writerOptions;
  writerOptions.memoryPool = rootPool_.get();
  writerOptions.flushPolicyFactory = []() {
    return std::make_unique<parquet::LambdaFlushPolicy>(
        /*rowsInRowGroup=*/5,
        /*bytesInRowGroup=*/1'024 * 1'024,
        []() { return false; });
  };

  auto data = makeRowVector(
      {"a"},
      {
          makeFlatVector<int64_t>({10, 20, 30, 40, 50, 1, 2, 3, 4, 5}),
      });

  auto* sink = write(data, writerOptions, parquet::ParquetWriterOptions{});
  auto reader = createReaderInMemory(*sink);

  // Verify we have multiple row groups.
  ASSERT_GT(reader->fileMetaData().numRowGroups(), 1);

  const auto& schema = reader->typeWithId();
  auto stats = reader->columnStatistics(schema->childByName("a")->id());
  ASSERT_NE(stats, nullptr);
  EXPECT_EQ(stats->getNumberOfValues(), 10);
  EXPECT_FALSE(stats->hasNull().value());
  auto* intStats =
      dynamic_cast<dwio::common::IntegerColumnStatistics*>(stats.get());
  ASSERT_NE(intStats, nullptr);
  // Global min/max across all row groups.
  EXPECT_EQ(intStats->getMinimum(), 1);
  EXPECT_EQ(intStats->getMaximum(), 50);
}

TEST_F(ParquetReaderTest, readNullTypeWithRequestedSchema) {
  constexpr vector_size_t kRows = 7;
  const auto rowType =
      ROW({"unknown", "struct_unknown", "array_unknown", "map_unknown"},
          {UNKNOWN(),
           ROW({"n"}, {UNKNOWN()}),
           ARRAY(UNKNOWN()),
           MAP(VARCHAR(), UNKNOWN())});

  auto unknownVector =
      BaseVector::createNullConstant(UNKNOWN(), kRows, pool_.get());
  auto structUnknownVector = makeRowVector(
      {"n"},
      {BaseVector::createNullConstant(UNKNOWN(), kRows, pool_.get())},
      [](vector_size_t row) { return row == 3; });
  auto arrayUnknownVector = makeArrayVector(
      {0, 2, 2, 3, 3, 6, 6},
      BaseVector::createNullConstant(UNKNOWN(), 6, pool_.get()),
      {1});
  auto mapUnknownVector = makeMapVector(
      {0, 1, 1, 3, 3, 4, 4},
      makeFlatVector<std::string>({"a", "b", "c", "d"}),
      BaseVector::createNullConstant(UNKNOWN(), 4, pool_.get()),
      {1, 5});

  auto data = makeRowVector(
      rowType->names(),
      {unknownVector,
       structUnknownVector,
       arrayUnknownVector,
       mapUnknownVector});

  auto* sink = write(data);
  auto reader = createReaderInMemory(*sink);

  EXPECT_EQ(reader->numberOfRows(), kRows);
  EXPECT_EQ(reader->rowType()->toString(), rowType->toString());

  auto scanSpec = makeScanSpec(rowType);
  scanSpec->getOrCreateChild(facebook::velox::common::Subfield("unknown"))
      ->setFilter(Filter::isNull());
  auto rowReaderOpts = makeRowReaderOpts(rowType);
  rowReaderOpts.setScanSpec(scanSpec);
  auto rowReader = reader->createRowReader(rowReaderOpts);

  assertReadWithReaderAndExpected(rowType, *rowReader, data, *leafPool_);
}

// A column with the UNKNOWN annotation can be read as any requested type. All
// values are null.
TEST_F(ParquetReaderTest, readNullTypeAsRequestedType) {
  constexpr vector_size_t kRows = 7;
  const std::vector<std::string> names = {
      "unknown", "struct_unknown", "array_unknown", "map_unknown"};
  auto makeType = [&](const TypePtr& type) {
    return ROW(
        names, {type, ROW({"n"}, {type}), ARRAY(type), MAP(VARCHAR(), type)});
  };
  auto makeData = [&](const TypePtr& type) {
    return makeRowVector(
        names,
        {BaseVector::createNullConstant(type, kRows, pool_.get()),
         makeRowVector(
             {"n"},
             {BaseVector::createNullConstant(type, kRows, pool_.get())},
             [](vector_size_t row) { return row == 3; }),
         makeArrayVector(
             {0, 2, 2, 3, 3, 6, 6},
             BaseVector::createNullConstant(type, 6, pool_.get()),
             {1}),
         makeMapVector(
             {0, 1, 1, 3, 3, 4, 4},
             makeFlatVector<std::string>({"a", "b", "c", "d"}),
             BaseVector::createNullConstant(type, 4, pool_.get()),
             {1, 5})});
  };

  // The writer stores UNKNOWN as INT32 with the UNKNOWN annotation.
  auto* sink = write(makeData(UNKNOWN()));

  for (const TypePtr& type :
       std::vector<TypePtr>{UNKNOWN(), INTEGER(), BOOLEAN(), VARCHAR()}) {
    SCOPED_TRACE(type->toString());
    const auto requestedType = makeType(type);
    auto readerOptions = makeDefaultReaderOptions();
    readerOptions.setFileSchema(requestedType);
    auto reader = createReaderInMemory(*sink, readerOptions);
    // The file schema keeps UNKNOWN. The column reader returns nulls of the
    // requested type.
    EXPECT_EQ(reader->rowType()->toString(), makeType(UNKNOWN())->toString());

    auto rowReaderOpts = makeRowReaderOpts(requestedType);
    rowReaderOpts.setScanSpec(makeScanSpec(requestedType));
    auto rowReader = reader->createRowReader(rowReaderOpts);
    assertReadWithReaderAndExpected(
        requestedType, *rowReader, makeData(type), *leafPool_);
  }
}

TEST_F(ParquetReaderTest, timestampFilters) {
  constexpr vector_size_t kNumRows = 4'096;
  std::vector<int64_t> denseRows(kNumRows);
  std::iota(denseRows.begin(), denseRows.end(), 0);
  const std::vector<int64_t> sparseRows{
      3, 31, 32, 127, 128, 255, 1'001, 2'047, 4'095};
  std::vector<std::unique_ptr<Filter>> filters;
  filters.push_back(
      Filter::between(Timestamp(-86'400, 1), Timestamp(50 * 86'400, 0), true));
  filters.push_back(
      Filter::between(Timestamp(-86'400, 1), Timestamp(50 * 86'400, 0), false));
  filters.push_back(Filter::isNotNull());
  filters.push_back(nullptr);

  for (bool hasNulls : {false, true}) {
    SCOPED_TRACE(fmt::format("hasNulls={}", hasNulls));
    auto timestamps = makeFlatVector<Timestamp>(
        kNumRows,
        [](auto row) {
          const int64_t days = row < 1'000 ? row % 8 - 4 : row - 2'000;
          return Timestamp(days * 86'400, 0);
        },
        [&](auto row) { return hasNulls && row % 11 == 0; });
    auto data = makeRowVector(
        {"id", "col"}, {makeFlatVector<int64_t>(denseRows), timestamps});

    const auto testRead = [&](const dwio::common::MemorySink& sink,
                              int32_t batchSize) {
      for (const auto& rows : {denseRows, sparseRows}) {
        const bool sparse = rows.size() != kNumRows;
        SCOPED_TRACE(fmt::format("sparse={}", sparse));
        for (const auto& filter : filters) {
          SCOPED_TRACE(filter ? filter->toString() : "unfiltered");
          std::vector<int64_t> expectedIds;
          for (auto row : rows) {
            if (!filter ||
                (timestamps->isNullAt(row)
                     ? filter->testNull()
                     : filter->testTimestamp(timestamps->valueAt(row)))) {
              expectedIds.push_back(row);
            }
          }
          for (bool projectTimestamp : {false, true}) {
            SCOPED_TRACE(fmt::format("projectTimestamp={}", projectTimestamp));
            auto reader = createReaderInMemory(sink);
            auto scanSpec = makeScanSpec(data->rowType());
            if (sparse) {
              scanSpec->childByName("id")->setFilter(Filter::in(rows));
            }
            auto* timestampSpec = scanSpec->childByName("col");
            if (filter) {
              timestampSpec->setFilter(filter->clone());
            }
            timestampSpec->setProjectOut(projectTimestamp);
            auto options = makeRowReaderOpts(data->rowType());
            options.setScanSpec(scanSpec);
            auto rowReader = reader->createRowReader(options);
            const auto outputType =
                projectTimestamp ? data->rowType() : ROW("id", BIGINT());
            VectorPtr result =
                BaseVector::create(outputType, 0, leafPool_.get());
            std::vector<int64_t> actualIds;
            while (rowReader->next(batchSize, result)) {
              auto* output = result->as<RowVector>();
              const auto* ids = output->childAt(0)
                                    ->loadedVector()
                                    ->as<SimpleVector<int64_t>>();
              const auto* values = projectTimestamp
                  ? output->childAt(1)
                        ->loadedVector()
                        ->as<SimpleVector<Timestamp>>()
                  : nullptr;
              for (auto row = 0; row < output->size(); ++row) {
                const auto id = ids->valueAt(row);
                ASSERT_GE(id, 0);
                ASSERT_LT(id, kNumRows);
                actualIds.push_back(id);
                if (values) {
                  ASSERT_EQ(values->isNullAt(row), timestamps->isNullAt(id));
                  if (!values->isNullAt(row)) {
                    ASSERT_EQ(values->valueAt(row), timestamps->valueAt(id));
                  }
                }
              }
            }
            EXPECT_THAT(actualIds, testing::ElementsAreArray(expectedIds));
          }
        }
      }
    };

    for (auto encoding :
         {parquet::arrow::Encoding::kPlain,
          parquet::arrow::Encoding::kRleDictionary,
          parquet::arrow::Encoding::kDeltaBinaryPacked}) {
      const bool enableDictionary =
          encoding == parquet::arrow::Encoding::kRleDictionary;
      for (bool dataPageV2 : {false, true}) {
        // Exercise page boundaries and multiple decoder batches within a page.
        for (const auto& [pageSize, batchSize] :
             {std::pair{128, 127},
              std::pair{128, 2'048},
              std::pair{1'048'576, 4'096}}) {
          SCOPED_TRACE(
              fmt::format(
                  "encoding={}, dataPageV2={}, pageSize={}, batchSize={}",
                  static_cast<int>(encoding),
                  dataPageV2,
                  pageSize,
                  batchSize));
          ParquetWriterOptions writerOptions;
          writerOptions.enableDictionary = enableDictionary;
          writerOptions.encoding =
              enableDictionary ? parquet::arrow::Encoding::kPlain : encoding;
          writerOptions.parquetWriteTimestampUnit =
              TimestampPrecision::kMicroseconds;
          writerOptions.useParquetDataPageV2 = dataPageV2;
          writerOptions.dataPageSize = pageSize;
          writerOptions.batchSize = 64;
          writerOptions.dictionaryPageSizeLimit = 64;
          auto* sink = write(data, writerOptions);
          auto reader = createReaderInMemory(*sink);
          ASSERT_EQ(
              std::static_pointer_cast<const ParquetTypeWithId>(
                  reader->typeWithId()->childAt(1))
                  ->parquetType_,
              thrift::Type::INT64);
          ASSERT_THAT(
              reader->fileMetaData().rowGroup(0).columnChunk(1).encodings(),
              testing::Contains(static_cast<thrift::Encoding>(encoding)));
          testRead(*sink, batchSize);
        }
      }
    }
  }
}

TEST_F(ParquetReaderTest, columnStatisticsTimestamp) {
  auto data = makeRowVector(
      {"ts"},
      {
          makeFlatVector<Timestamp>(
              {Timestamp::fromMicros(1'000'000),
               Timestamp::fromMicros(2'000'000),
               Timestamp::fromMicros(3'000'000),
               Timestamp::fromMicros(4'000'000),
               Timestamp::fromMicros(5'000'000)}),
      });

  ParquetWriterOptions writerOptions;
  writerOptions.parquetWriteTimestampUnit = TimestampPrecision::kMicroseconds;
  dwio::common::WriterOptions options;
  options.memoryPool = rootPool_.get();
  auto* sink = write(data, options, writerOptions);
  auto reader = createReaderInMemory(*sink);
  const auto& schema = reader->typeWithId();

  auto stats = reader->columnStatistics(schema->childByName("ts")->id());
  ASSERT_NE(stats, nullptr);
  EXPECT_EQ(stats->getNumberOfValues(), 5);
  EXPECT_FALSE(stats->hasNull().value());
  auto* tsStats =
      dynamic_cast<dwio::common::TimestampColumnStatistics*>(stats.get());
  ASSERT_NE(tsStats, nullptr);
  EXPECT_EQ(tsStats->getMinimum(), Timestamp::fromMicros(1'000'000));
  EXPECT_EQ(tsStats->getMaximum(), Timestamp::fromMicros(5'000'000));
}

TEST_F(ParquetReaderTest, timestampRowGroupPruning) {
  // Two row groups with non-overlapping timestamp ranges.
  auto batch1 = makeNamedRowVector(
      "ts",
      makeFlatVector<Timestamp>(
          {Timestamp::fromMicros(1'000'000),
           Timestamp::fromMicros(2'000'000),
           Timestamp::fromMicros(3'000'000)}));
  auto batch2 = makeNamedRowVector(
      "ts",
      makeFlatVector<Timestamp>(
          {Timestamp::fromMicros(10'000'000),
           Timestamp::fromMicros(11'000'000),
           Timestamp::fromMicros(12'000'000)}));

  ParquetWriterOptions writerOptions;
  writerOptions.parquetWriteTimestampUnit = TimestampPrecision::kMicroseconds;
  dwio::common::WriterOptions options;
  options.memoryPool = rootPool_.get();
  options.flushPolicyFactory = []() {
    return std::make_unique<parquet::LambdaFlushPolicy>(
        /*rowsInRowGroup=*/3,
        /*bytesInRowGroup=*/1'024 * 1'024,
        []() { return false; });
  };
  auto* sink = write({batch1, batch2}, options, writerOptions);
  auto reader = createReaderInMemory(*sink);
  ASSERT_EQ(reader->fileMetaData().numRowGroups(), 2);

  const auto rowType = ROW({"ts"}, {TIMESTAMP()});

  // Filter matches only the second row group.
  FilterMap filters;
  filters.insert(
      {"ts",
       std::make_unique<common::TimestampRange>(
           Timestamp::fromMicros(10'000'000),
           Timestamp::fromMicros(12'000'000),
           false)});
  auto expected = makeNamedRowVector(
      "ts",
      makeFlatVector<Timestamp>(
          {Timestamp::fromMicros(10'000'000),
           Timestamp::fromMicros(11'000'000),
           Timestamp::fromMicros(12'000'000)}));
  assertReadWithReaderAndFilters(
      *reader, rowType, std::move(filters), expected);
}

TEST_F(ParquetReaderTest, readTimeMillis) {
  // Write TIME data using the parquet writer.
  // The writer exports Velox TIME as Arrow time32 with milliseconds unit,
  // which maps to Parquet TIME_MILLIS (INT32).
  const auto rowType = ROW("time_col", TIME());

  auto data = makeRowVector(
      rowType->names(),
      {makeNullableFlatVector<int64_t>(
          {1, 1'000, 3'600'000, std::nullopt, 43'200'000, 86'399'999},
          TIME())});
  auto sink = write(data);

  auto readerBundle = readerBuilder(*sink, rowType).build();

  EXPECT_EQ(readerBundle.reader->numberOfRows(), 6ULL);

  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  auto col0 = type->childAt(0);
  EXPECT_TRUE(col0->type()->isTime());

  assertReadWithReaderAndExpected(
      rowType, *readerBundle.rowReader, data, *leafPool_);
}

TEST_F(ParquetReaderTest, readTimeMicros) {
  // Write TIME MICRO UTC data using the parquet writer.
  // The writer exports Velox TIME MICRO UTC as Arrow time64 with microseconds
  // unit, which maps to Parquet TIME_MICROS (INT64).
  const auto rowType = ROW("time_col", TIME_MICRO_UTC());

  auto data = makeRowVector(
      rowType->names(),
      {makeNullableFlatVector<int64_t>(
          {0,
           1,
           1'000,
           3'600'000'000,
           std::nullopt,
           43'200'000'000,
           86'399'999'999},
          TIME_MICRO_UTC())});
  auto sink = write(data);

  auto readerBundle = readerBuilder(*sink, rowType).build();

  EXPECT_EQ(readerBundle.reader->numberOfRows(), 7ULL);

  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 1ULL);
  auto col0 = type->childAt(0);
  EXPECT_TRUE(col0->type()->isTime());
  EXPECT_TRUE(col0->type()->equivalent(*TIME_MICRO_UTC()));

  assertReadWithReaderAndExpected(
      rowType, *readerBundle.rowReader, data, *leafPool_);
}

TEST_F(ParquetReaderTest, timeMicrosTypeMismatch) {
  const auto fileType = ROW("time_col", TIME_MICRO_UTC());
  const auto data = makeRowVector(
      fileType->names(), {makeFlatVector<int64_t>({0}, TIME_MICRO_UTC())});
  const auto sink = write(data);

  auto readerOptions = makeDefaultReaderOptions();
  readerOptions.setFileSchema(ROW("time_col", BIGINT()));
  VELOX_ASSERT_THROW(
      createReaderInMemory(*sink, readerOptions),
      "Converted type TIME MICRO UTC is not allowed for requested type BIGINT "
      "for file column 'time_col'");
}

TEST_F(ParquetReaderTest, readTimeWithMultipleColumns) {
  const auto rowType =
      ROW({"id", "time_col", "name"}, {INTEGER(), TIME(), VARCHAR()});

  auto data = makeRowVector(
      rowType->names(),
      {
          makeFlatVector<int32_t>({1, 2, 3, 4, 5}),
          makeFlatVector<int64_t>(
              {0, 1'000, 3'600'000, 43'200'000, 86'399'999}, TIME()),
          makeFlatVector<StringView>({"a", "b", "c", "d", "e"}),
      });

  auto sink = write(data);

  auto readerBundle = readerBuilder(*sink, rowType).build();

  EXPECT_EQ(readerBundle.reader->numberOfRows(), 5ULL);

  auto type = readerBundle.reader->typeWithId();
  EXPECT_EQ(type->size(), 3ULL);
  EXPECT_EQ(type->childAt(0)->type()->kind(), TypeKind::INTEGER);
  EXPECT_TRUE(type->childAt(1)->type()->isTime());
  EXPECT_EQ(type->childAt(2)->type()->kind(), TypeKind::VARCHAR);

  assertReadWithReaderAndExpected(
      rowType, *readerBundle.rowReader, data, *leafPool_);
}

// Verifies that when the footer size exceeds the configured threshold, memory
// for the deserialized Thrift footer is reported to the pool when the row
// reader is created and released when the reader is destroyed.
TEST_F(ParquetReaderTest, thriftMemoryTracking) {
  auto readerOptions = makeThriftTrackingReaderOptions();
  const auto initialUsage = leafPool_->usedBytes();
  {
    auto reader = createReader("sample.parquet", readerOptions);
    EXPECT_EQ(reader->numberOfRows(), 20ULL);
    auto rowReaderOpts = makeRowReaderOpts(sampleSchema());
    rowReaderOpts.setScanSpec(makeScanSpec(sampleSchema()));
    auto rowReader = reader->createRowReader(rowReaderOpts);

    // Reported bytes must at least cover FileMetaData plus one ColumnChunk
    // per (row group * column); anything smaller would mean per-row-group
    // payload is not accounted for.
    const auto memoryAfterRowReader = leafPool_->usedBytes();
    const auto reportedBytes = memoryAfterRowReader - initialUsage;
    const auto numRowGroups = reader->fileMetaData().numRowGroups();
    EXPECT_GT(numRowGroups, 0);
    const auto numColumns = sampleSchema()->size();
    EXPECT_GE(
        reportedBytes,
        sizeof(thrift::FileMetaData) +
            numRowGroups * numColumns * sizeof(thrift::ColumnChunk));

    auto result = BaseVector::create(sampleSchema(), 0, leafPool_.get());
    rowReader->next(10, result);
    EXPECT_EQ(result->size(), 10);

    // Reading does not release any of the reported memory.
    EXPECT_GE(leafPool_->usedBytes(), memoryAfterRowReader);
  }

  // Destroying the reader returns memory to the pre-tracking baseline.
  EXPECT_EQ(leafPool_->usedBytes(), initialUsage);
}

// Verifies that the ParquetReader, not the RowReader, owns the tracked
// footer memory: a single external allocation is made when the reader
// is constructed, no further external allocations are made when row
// readers are created or destroyed (including a second row reader on
// the same ParquetReader), and the reservation is balanced by frees
// after the reader is destroyed.
TEST_F(ParquetReaderTest, thriftMemoryOwnedByReader) {
  auto readerOptions = makeThriftTrackingReaderOptions();
  const auto initialAllocs = leafPool_->stats().numExternalAllocs;
  const auto initialFrees = leafPool_->stats().numExternalFrees;
  {
    auto reader = createReader("sample.parquet", readerOptions);
    EXPECT_EQ(leafPool_->stats().numExternalAllocs, initialAllocs + 1);
    EXPECT_EQ(leafPool_->stats().numExternalFrees, initialFrees);

    {
      // Full-range row reader: no row groups skipped, no accounting change.
      auto rowReaderOpts = makeRowReaderOpts(sampleSchema());
      rowReaderOpts.setScanSpec(makeScanSpec(sampleSchema()));
      auto rowReader = reader->createRowReader(rowReaderOpts);
      EXPECT_EQ(leafPool_->stats().numExternalAllocs, initialAllocs + 1);
      EXPECT_EQ(leafPool_->stats().numExternalFrees, initialFrees);
    }
    EXPECT_EQ(leafPool_->stats().numExternalAllocs, initialAllocs + 1);
    EXPECT_EQ(leafPool_->stats().numExternalFrees, initialFrees);

    // A second row reader on the same ParquetReader does not allocate.
    // Range (0, 1) is out-of-file, so no row groups match — this also
    // sidesteps a pre-existing multi-row-reader prefetch limitation in
    // ParquetData::seekToRowGroup unrelated to footer accounting.
    auto emptyRangeRowReaderOpts = makeRowReaderOpts(sampleSchema());
    emptyRangeRowReaderOpts.setScanSpec(makeScanSpec(sampleSchema()));
    emptyRangeRowReaderOpts.range(0, 1);
    auto emptyRangeRowReader = reader->createRowReader(emptyRangeRowReaderOpts);
    EXPECT_EQ(leafPool_->stats().numExternalAllocs, initialAllocs + 1);
  }
  // Every external alloc is paired with at least one free across the
  // reader's lifetime (frees may include early releases from skipped
  // row groups in addition to the final release in ~ReaderBase).
  EXPECT_EQ(leafPool_->stats().numExternalAllocs, initialAllocs + 1);
  EXPECT_GE(leafPool_->stats().numExternalFrees, initialFrees + 1);
}

// Verifies that the estimated footer size is surfaced via the per-scan
// runtime stat, and appears in the runtime-metric map for operator
// stats consumers.
TEST_F(ParquetReaderTest, thriftMemoryRuntimeStat) {
  auto readerOptions = makeThriftTrackingReaderOptions();
  auto reader = createReader("sample.parquet", readerOptions);
  auto rowReaderOpts = makeRowReaderOpts(sampleSchema());
  rowReaderOpts.setScanSpec(makeScanSpec(sampleSchema()));
  auto rowReader = reader->createRowReader(rowReaderOpts);

  dwio::common::RuntimeStats stats;
  rowReader->updateRuntimeStats(stats);

  auto metrics = stats.toRuntimeMetricMap();
  const auto metricName = fmt::format(
      "{}.{}",
      FileFormatName::toName(FileFormat::PARQUET),
      ParquetRuntimeStats::kFooterEstimatedBytes);
  ASSERT_TRUE(metrics.count(metricName));
  EXPECT_GT(metrics[metricName].sum, 0);
  EXPECT_EQ(metrics[metricName].unit, RuntimeCounter::Unit::kBytes);
}

// Verifies that without tracking the runtime stat stays at zero and
// the metric is not emitted in the metric map (kept off the operator
// stats panel for non-tracking scans).
TEST_F(ParquetReaderTest, thriftMemoryRuntimeStatAbsentWithoutTracking) {
  auto reader = createReader("sample.parquet");
  auto rowReaderOpts = makeRowReaderOpts(sampleSchema());
  rowReaderOpts.setScanSpec(makeScanSpec(sampleSchema()));
  auto rowReader = reader->createRowReader(rowReaderOpts);

  dwio::common::RuntimeStats stats;
  rowReader->updateRuntimeStats(stats);

  auto metrics = stats.toRuntimeMetricMap();
  const auto metricName = fmt::format(
      "{}.{}",
      FileFormatName::toName(FileFormat::PARQUET),
      ParquetRuntimeStats::kFooterEstimatedBytes);
  EXPECT_EQ(metrics.count(metricName), 0);
}

// Verifies that without setting the threshold the tracking path is
// disabled: no external allocation is reported, and ~ReaderBase has
// nothing to release.
TEST_F(ParquetReaderTest, thriftMemoryNotTrackedByDefault) {
  // Default threshold (uint64::max) leaves tracking disabled.
  const auto initialExternalAllocs = leafPool_->stats().numExternalAllocs;
  {
    auto reader = createReader("sample.parquet");
    auto rowReaderOpts = makeRowReaderOpts(sampleSchema());
    rowReaderOpts.setScanSpec(makeScanSpec(sampleSchema()));
    auto rowReader = reader->createRowReader(rowReaderOpts);
    EXPECT_EQ(leafPool_->stats().numExternalAllocs, initialExternalAllocs);
  }
  EXPECT_EQ(leafPool_->stats().numExternalAllocs, initialExternalAllocs);
  EXPECT_EQ(leafPool_->stats().numExternalFrees, 0);
}

// Verifies that when row groups are skipped via the scan range, the portion
// of the Thrift footer memory belonging to those row groups is released back
// to the pool when the row reader runs filterRowGroups.
TEST_F(ParquetReaderTest, thriftMemoryReleasedForSkippedRowGroups) {
  const auto rowType = ROW({"id"}, {BIGINT()});
  auto readerOptions = makeThriftTrackingReaderOptions();
  const auto initialUsage = leafPool_->usedBytes();
  {
    auto reader = createReader("multiple_row_groups.parquet", readerOptions);
    const auto numRowGroups = reader->fileMetaData().numRowGroups();
    ASSERT_GT(numRowGroups, 1);

    // Full footer footprint is reported at reader construction.
    const auto memoryAfterReader = leafPool_->usedBytes();
    EXPECT_GT(memoryAfterReader, initialUsage);

    // Scan range covers only row group 0; later groups are cleared.
    const auto secondRowGroupOffset =
        reader->fileMetaData().rowGroup(1).fileOffset();
    ASSERT_GT(secondRowGroupOffset, 0);

    RowReaderOptions rowReaderOpts;
    rowReaderOpts.setScanSpec(makeScanSpec(rowType));
    rowReaderOpts.range(0, secondRowGroupOffset);
    auto rowReader = reader->createRowReader(rowReaderOpts);

    // Cleared row groups' bytes are released; row group 0 still tracked.
    EXPECT_LT(leafPool_->usedBytes(), memoryAfterReader);
    EXPECT_GT(leafPool_->usedBytes(), initialUsage);
  }

  EXPECT_EQ(leafPool_->usedBytes(), initialUsage);
}

TEST_F(ParquetReaderTest, byteStreamSplitFloat) {
  // bss_float.parquet: 100 rows of REQUIRED float encoded with
  // BYTE_STREAM_SPLIT, no compression, data page v1. The values were generated
  // with numpy's default RNG (seed 42) and stored as float32.
  auto schema = ROW({"float_val"}, {REAL()});
  auto readerBundle = readerBuilder("bss_float.parquet", schema).build();
  EXPECT_EQ(readerBundle.reader->numberOfRows().value(), 100ULL);

  auto result = BaseVector::create(schema, 0, leafPool_.get());
  EXPECT_TRUE(readerBundle.rowReader->next(100, result));
  EXPECT_EQ(result->size(), 100);

  auto* floatColumn = result->as<RowVector>()
                          ->childAt(0)
                          ->loadedVector()
                          ->asFlatVector<float>();
  ASSERT_TRUE(floatColumn != nullptr);
  ASSERT_EQ(floatColumn->size(), 100);

  // Spot-check decoded values across the page to confirm the split byte
  // streams are reassembled in the correct order.
  const std::vector<std::pair<vector_size_t, float>> expected = {
      {0, 0.49671414494514465f},
      {1, -0.13826429843902588f},
      {2, 0.6476885676383972f},
      {50, 0.32408398389816284f},
      {74, -2.6197450160980225f},
      {99, -0.23458713293075562f}};
  for (const auto& [index, value] : expected) {
    EXPECT_FALSE(floatColumn->isNullAt(index));
    EXPECT_FLOAT_EQ(floatColumn->valueAt(index), value);
  }
}

namespace {

// Five row groups of 1,000 rows. c0 is the row number; the other columns are
// nullable strings, structs and arrays, so skipping into a row group has to
// skip nulls and repeated values.
class ParquetSplitRowRangeTest : public ParquetTestBase {
 protected:
  static constexpr int32_t kRowsPerRowGroup = 1'000;
  static constexpr int32_t kNumRows = 5 * kRowsPerRowGroup;
  static constexpr uint64_t kAll{std::numeric_limits<uint64_t>::max()};

  void SetUp() override {
    ParquetTestBase::SetUp();
    data_ = makeRowVector(
        {"c0", "c1", "c2", "c3"},
        {
            makeFlatVector<int64_t>(kNumRows, [](auto row) { return row; }),
            makeFlatVector<std::string>(
                kNumRows,
                [](auto row) { return fmt::format("s{}", row); },
                [](auto row) { return row % 7 == 0; }),
            makeRowVector(
                {"x"},
                {makeFlatVector<int32_t>(
                    kNumRows,
                    [](auto row) { return row * 2; },
                    [](auto row) { return row % 5 == 0; })},
                [](auto row) { return row % 3 == 0; }),
            makeArrayVector<int32_t>(
                kNumRows,
                [](auto row) { return row % 4; },
                [](auto row, auto i) { return row + i; },
                [](auto row) { return row % 11 == 0; }),
        });
    schema_ = asRowType(data_->type());
    dwio::common::WriterOptions options;
    options.memoryPool = rootPool_.get();
    options.flushPolicyFactory = []() {
      return std::make_unique<parquet::LambdaFlushPolicy>(
          kRowsPerRowGroup, 1L << 30, []() { return false; });
    };
    sink_ = write(data_, options, parquet::ParquetWriterOptions{});
    auto reader = createReaderInMemory(*sink_);
    ASSERT_EQ(reader->fileMetaData().numRowGroups(), 5);
    // Byte offset of each row group, as the reader assigns row groups to byte
    // ranges.
    for (int i = 0; i < 5; ++i) {
      auto rowGroup = reader->fileMetaData().rowGroup(i);
      if (rowGroup.hasFileOffset() && rowGroup.fileOffset() != 0) {
        rowGroupOffsets_.push_back(rowGroup.fileOffset());
        continue;
      }
      auto column = rowGroup.columnChunk(0);
      rowGroupOffsets_.push_back(
          column.hasDictionaryPageOffset() ? column.dictionaryPageOffset()
                                           : column.dataPageOffset());
    }
  }

  // A row reader drops the metadata of row groups it skips from its reader, so
  // each row reader gets a reader of its own.
  std::unique_ptr<RowReader> createRowReader(const RowReaderOptions& options) {
    readers_.push_back(createReaderInMemory(*sink_));
    return readers_.back()->createRowReader(options);
  }

  RowReaderOptions options(
      SplitRowRange range,
      int firstRowGroup = 0,
      std::unique_ptr<common::Filter> filter = nullptr) {
    auto spec = makeScanSpec(schema_);
    if (filter) {
      spec->childByName("c0")->setFilter(std::move(filter));
    }
    auto result = makeRowReaderOpts(schema_);
    result.setScanSpec(spec);
    result.setSplitRowRange(range);
    result.range(rowGroupOffsets_[firstRowGroup], kAll / 2);
    return result;
  }

  // Reads all rows in batches of 700, applying 'mutation', into one vector.
  RowVectorPtr read(
      RowReader& rowReader,
      const dwio::common::Mutation* mutation = nullptr) {
    auto result = BaseVector::create<RowVector>(schema_, 0, pool());
    VectorPtr batch = BaseVector::create(schema_, 0, pool());
    while (rowReader.next(700, batch, mutation) > 0) {
      const auto offset = result->size();
      result->resize(offset + batch->size());
      result->copy(batch.get(), offset, 0, batch->size());
    }
    return result;
  }

  RowVectorPtr read(const RowReaderOptions& options) {
    return read(*createRowReader(options));
  }

  // Checks that 'range' of the split starting at 'firstRowGroup' reads rows
  // [begin, end) of the file.
  void verify(
      SplitRowRange range,
      int firstRowGroup,
      vector_size_t begin,
      vector_size_t end) {
    SCOPED_TRACE(
        fmt::format(
            "firstRowGroup {} firstRow {} numRows {}",
            firstRowGroup,
            range.firstRow,
            range.numRows));
    test::assertEqualVectors(
        data_->slice(begin, end - begin), read(options(range, firstRowGroup)));
  }

  // Reads 'range' of the split starting at 'firstRowGroup' twice with one
  // sampler, like two splits of a scan, and checks that the kept rows are
  // those that trying each of rows [begin, end) in turn would keep.
  void verifySampling(
      SplitRowRange range,
      int firstRowGroup,
      vector_size_t begin,
      vector_size_t end,
      double sampleRate,
      uint32_t seed) {
    SCOPED_TRACE(
        fmt::format(
            "firstRowGroup {} firstRow {} numRows {} sampleRate {} seed {}",
            firstRowGroup,
            range.firstRow,
            range.numRows,
            sampleRate,
            seed));
    random::setSeed(seed);
    random::RandomSkipTracker randomSkip(sampleRate);
    dwio::common::Mutation mutation;
    mutation.randomSkip = &randomSkip;
    auto actual = BaseVector::create<RowVector>(schema_, 0, pool());
    for (int i = 0; i < 2; ++i) {
      auto rows =
          read(*createRowReader(options(range, firstRowGroup)), &mutation);
      actual->append(rows.get());
    }

    random::setSeed(seed);
    random::RandomSkipTracker expectedSkip(sampleRate);
    std::vector<vector_size_t> expectedRows;
    for (int i = 0; i < 2; ++i) {
      for (auto row = begin; row < end; ++row) {
        if (expectedSkip.testOne()) {
          expectedRows.push_back(row);
        }
      }
    }
    ASSERT_EQ(actual->size(), expectedRows.size());
    for (vector_size_t i = 0; i < actual->size(); ++i) {
      ASSERT_TRUE(actual->equalValueAt(data_.get(), i, expectedRows[i]))
          << "row " << expectedRows[i];
    }
  }

  RowVectorPtr data_;
  RowTypePtr schema_;
  dwio::common::MemorySink* sink_{nullptr};
  std::vector<uint64_t> rowGroupOffsets_;
  std::vector<std::unique_ptr<ParquetReader>> readers_;
};

} // namespace

TEST_F(ParquetSplitRowRangeTest, ranges) {
  verify({0, kAll}, 0, 0, kNumRows);
  verify({1, 2}, 0, 1, 3);
  // Starts mid row group.
  verify({1'500, 300}, 0, 1'500, 1'800);
  // Crosses row groups.
  verify({900, 2'250}, 0, 900, 3'150);
  verify({4'500, kAll}, 0, 4'500, kNumRows);
  verify({4'999, 1}, 0, 4'999, kNumRows);
  verify({kNumRows, 1}, 0, 0, 0);
  verify({3, 0}, 0, 0, 0);
}

TEST_F(ParquetSplitRowRangeTest, countsRowsFromSplitStart) {
  verify({0, 2}, 1, 1'000, 1'002);
  verify({1'500, 1'000}, 2, 3'500, 4'500);
  verify({1'999, kAll}, 3, 4'999, kNumRows);
  verify({2'000, 1}, 3, 0, 0);
}

TEST_F(ParquetSplitRowRangeTest, filter) {
  // The filter keeps rows 1,700-2,600: row groups 1 and 2 by stats.
  auto rowReader = createRowReader(options(
      {1'500, 3'000},
      0,
      std::make_unique<common::BigintRange>(1'700, 2'600, false)));
  test::assertEqualVectors(data_->slice(1'700, 901), read(*rowReader));
  dwio::common::RuntimeStats stats;
  rowReader->updateRuntimeStats(stats);
  // Row groups 3 and 4 fail the stats filter. Row group 0 is outside the row
  // range, so it is not counted.
  EXPECT_EQ(stats.skippedStrides, 2);

  // The row range starts inside the rows the filter keeps.
  test::assertEqualVectors(
      data_->slice(1'800, 801),
      read(options(
          {1'800, 3'000},
          0,
          std::make_unique<common::BigintRange>(1'700, 2'600, false))));
}

TEST_F(ParquetSplitRowRangeTest, randomSampling) {
  for (const double sampleRate : {0.5, 0.1, 0.001}) {
    for (uint32_t seed = 1; seed <= 10; ++seed) {
      verifySampling({0, kAll}, 0, 0, kNumRows, sampleRate, seed);
      verifySampling({1'500, 300}, 0, 1'500, 1'800, sampleRate, seed);
      verifySampling({900, 2'250}, 0, 900, 3'150, sampleRate, seed);
      verifySampling({4'500, kAll}, 0, 4'500, kNumRows, sampleRate, seed);
      verifySampling({1'500, 1'000}, 2, 3'500, 4'500, sampleRate, seed);
    }
  }
}

TEST_F(ParquetSplitRowRangeTest, rowNumbers) {
  auto opts = options({1'500, 2'000});
  RowNumberColumnInfo rowNumberColumnInfo;
  rowNumberColumnInfo.insertPosition = 4;
  rowNumberColumnInfo.name = "row_number";
  opts.setRowNumberColumnInfo(rowNumberColumnInfo);
  auto rowReader = createRowReader(opts);
  EXPECT_EQ(rowReader->nextRowNumber(), 1'500);
  VectorPtr batch = BaseVector::create(schema_, 0, pool());
  int64_t expected = 1'500;
  while (rowReader->next(700, batch) > 0) {
    auto* row = batch->as<RowVector>();
    ASSERT_EQ(row->childrenSize(), 5);
    DecodedVector values(*row->childAt(0));
    DecodedVector rowNumbers(*row->childAt(4));
    for (vector_size_t i = 0; i < batch->size(); ++i) {
      ASSERT_EQ(values.valueAt<int64_t>(i), expected);
      ASSERT_EQ(rowNumbers.valueAt<int64_t>(i), expected);
      ++expected;
    }
  }
  EXPECT_EQ(expected, 3'500);
}
