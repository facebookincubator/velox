/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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
#include "velox/dwio/nimble/common/SchemaUtils.h"

#include <fmt/ranges.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <folly/Random.h>

#include <algorithm>
#include <initializer_list>
#include <memory>
#include <string_view>
#include <vector>
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/HybridFlatMap.h"
#include "velox/dwio/nimble/common/SchemaBuilder.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/SchemaSerialization.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/tests/SchemaUtils.h"
#include "velox/type/Subfield.h"
#include "velox/type/Type.h"

using namespace facebook;
using namespace facebook::nimble;
using Subfield = velox::common::Subfield;
using testing::ElementsAre;
using testing::FieldsAre;
using testing::IsEmpty;
using testing::IsSupersetOf;
using testing::Optional;

namespace {

// Returns the pool that Hybrid FlatMap schemas are read and written with.
velox::memory::MemoryPool& schemaPool() {
  // Owns its manager, which tests that reset the default manager cannot free.
  static velox::memory::MemoryManager manager;
  static const auto pool = manager.addLeafPool();
  return *pool;
}

std::vector<Subfield> makeSubfields(
    std::initializer_list<std::string_view> paths) {
  std::vector<Subfield> subfields;
  subfields.reserve(paths.size());
  for (const auto path : paths) {
    subfields.emplace_back(std::string{path});
  }
  return subfields;
}

std::shared_ptr<TypeBuilder> makeAllKindValueType(SchemaBuilder& builder) {
  auto scalar = builder.createScalarTypeBuilder(ScalarKind::Int64);
  scalar->setAttributes({{"scalar", "attribute"}});
  auto timestamp = builder.createTimestampMicroNanoTypeBuilder();
  timestamp->setAttributes({{"timestamp", "attribute"}});
  auto array =
      test::array(builder, builder.createScalarTypeBuilder(ScalarKind::Int32));
  auto offsetArray = test::arrayWithOffsets(
      builder, builder.createScalarTypeBuilder(ScalarKind::Int16));
  auto mapKeys = builder.createScalarTypeBuilder(ScalarKind::String);
  auto mapValues = builder.createScalarTypeBuilder(ScalarKind::Double);
  auto map = test::map(builder, std::move(mapKeys), std::move(mapValues));
  auto slidingKeys = builder.createScalarTypeBuilder(ScalarKind::Int8);
  auto slidingValues = builder.createScalarTypeBuilder(ScalarKind::Bool);
  auto slidingMap = test::slidingWindowMap(
      builder, std::move(slidingKeys), std::move(slidingValues));
  auto row = test::row(
      builder,
      {{"scalar", std::move(scalar)},
       {"timestamp", std::move(timestamp)},
       {"array", std::move(array)},
       {"offset_array", std::move(offsetArray)},
       {"map", std::move(map)},
       {"sliding_map", std::move(slidingMap)}});
  row->setAttributes({{"value", "attribute"}});
  return row;
}

// Recursively compares two nimble Type trees for structural equivalence.
// Checks kind, names, children count, scalar kinds, and FlatMap key scalar
// kinds. Ignores stream offsets (they differ between the two overloads).
void expectSameType(const Type& a, const Type& b, const std::string& path) {
  SCOPED_TRACE(path);
  ASSERT_EQ(a.kind(), b.kind());

  switch (a.kind()) {
    case Kind::Scalar:
      EXPECT_EQ(
          a.asScalar().scalarDescriptor().scalarKind(),
          b.asScalar().scalarDescriptor().scalarKind());
      break;
    case Kind::TimestampMicroNano:
      break;
    case Kind::Row: {
      const auto& ra = a.asRow();
      const auto& rb = b.asRow();
      ASSERT_EQ(ra.childrenCount(), rb.childrenCount());
      for (size_t i = 0; i < ra.childrenCount(); ++i) {
        EXPECT_EQ(ra.nameAt(i), rb.nameAt(i));
        expectSameType(
            *ra.childAt(i), *rb.childAt(i), path + "." + ra.nameAt(i));
      }
      break;
    }
    case Kind::Array:
      expectSameType(
          *a.asArray().elements(), *b.asArray().elements(), path + "[]");
      break;
    case Kind::ArrayWithOffsets:
      expectSameType(
          *a.asArrayWithOffsets().elements(),
          *b.asArrayWithOffsets().elements(),
          path + "[]");
      break;
    case Kind::SlidingWindowArray:
      expectSameType(
          *a.asSlidingWindowArray().elements(),
          *b.asSlidingWindowArray().elements(),
          path + "[]");
      break;
    case Kind::Map:
      expectSameType(*a.asMap().keys(), *b.asMap().keys(), path + ".keys");
      expectSameType(
          *a.asMap().values(), *b.asMap().values(), path + ".values");
      break;
    case Kind::SlidingWindowMap:
      expectSameType(
          *a.asSlidingWindowMap().keys(),
          *b.asSlidingWindowMap().keys(),
          path + ".keys");
      expectSameType(
          *a.asSlidingWindowMap().values(),
          *b.asSlidingWindowMap().values(),
          path + ".values");
      break;
    case Kind::FlatMap: {
      const auto& fa = a.asFlatMap();
      const auto& fb = b.asFlatMap();
      EXPECT_EQ(fa.keyScalarKind(), fb.keyScalarKind());
      ASSERT_EQ(fa.childrenCount(), fb.childrenCount());
      for (size_t i = 0; i < fa.childrenCount(); ++i) {
        EXPECT_EQ(fa.nameAt(i), fb.nameAt(i));
        expectSameType(
            *fa.childAt(i), *fb.childAt(i), path + "[" + fa.nameAt(i) + "]");
      }
      break;
    }
    case Kind::HybridFlatMap: {
      const auto& lhsMap = a.asHybridFlatMap();
      const auto& rhsMap = b.asHybridFlatMap();
      EXPECT_EQ(lhsMap.keyScalarKind(), rhsMap.keyScalarKind());
      ASSERT_EQ(lhsMap.groupCount(), rhsMap.groupCount());
      for (size_t i = 0; i < lhsMap.groupCount(); ++i) {
        const auto& lhsGroup = lhsMap.groupAt(i);
        const auto& rhsGroup = rhsMap.groupAt(i);
        EXPECT_EQ(lhsGroup.groupId, rhsGroup.groupId);
        EXPECT_EQ(lhsGroup.groupKeys, rhsGroup.groupKeys);
        expectSameType(
            *lhsGroup.valueType,
            *rhsGroup.valueType,
            path + ".group[" + std::to_string(i) + "]");
      }
      break;
    }
    default:
      FAIL() << "Unexpected kind at " << path;
  }
}

} // namespace

TEST(SchemaUtilsTest, resolvesValueStreamSubfields) {
  const auto veloxType = velox::ROW({
      {"top_level", velox::VARCHAR()},
      {"nested", velox::ROW({{"target", velox::VARCHAR()}})},
      {"items", velox::ARRAY(velox::VARCHAR())},
      {"properties", velox::MAP(velox::INTEGER(), velox::VARCHAR())},
  });
  const auto typeWithId = velox::dwio::common::TypeWithId::create(veloxType);

  SchemaBuilder schemaBuilder;
  auto nested = test::row(
      schemaBuilder,
      {{"target", schemaBuilder.createScalarTypeBuilder(ScalarKind::String)}});
  auto items = test::array(
      schemaBuilder, schemaBuilder.createScalarTypeBuilder(ScalarKind::String));
  auto properties = test::map(
      schemaBuilder,
      schemaBuilder.createScalarTypeBuilder(ScalarKind::Int32),
      schemaBuilder.createScalarTypeBuilder(ScalarKind::String));
  auto typeBuilder = test::row(
      schemaBuilder,
      {{"top_level", schemaBuilder.createScalarTypeBuilder(ScalarKind::String)},
       {"nested", std::move(nested)},
       {"items", std::move(items)},
       {"properties", std::move(properties)}});

  for (const auto path :
       {"top_level", "nested.target", "items[*]", "properties[*]"}) {
    SCOPED_TRACE(path);
    const auto subfield = parseValueStreamSubfield(path);
    EXPECT_TRUE(
        resolveValueStreamSubfield(*typeWithId, subfield).type()->isVarchar());
    const auto& builderNode =
        resolveValueStreamSubfield(*typeBuilder, subfield);
    EXPECT_EQ(builderNode.kind(), Kind::Scalar);
    EXPECT_EQ(
        builderNode.asScalar().scalarDescriptor().scalarKind(),
        ScalarKind::String);
  }
}

TEST(SchemaUtilsTest, rejectsAllSubscriptOnRowAndFlatMap) {
  const auto veloxType = velox::ROW({
      {"nested", velox::ROW({{"target", velox::VARCHAR()}})},
  });
  const auto typeWithId = velox::dwio::common::TypeWithId::create(veloxType);
  NIMBLE_ASSERT_USER_THROW(
      resolveValueStreamSubfield(
          *typeWithId, parseValueStreamSubfield("nested[*]")),
      "Value stream subfield path cannot apply [*]");

  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder flatMapChildAdder;
  auto nested = test::row(
      schemaBuilder,
      {{"target", schemaBuilder.createScalarTypeBuilder(ScalarKind::String)}});
  auto flatMap = test::flatMap(
      schemaBuilder,
      ScalarKind::Int32,
      [](SchemaBuilder& builder) {
        return builder.createScalarTypeBuilder(ScalarKind::String);
      },
      flatMapChildAdder);
  auto typeBuilder = test::row(
      schemaBuilder,
      {{"nested", std::move(nested)}, {"flat_map", std::move(flatMap)}});
  flatMapChildAdder.addChild("1");

  for (const auto path : {"nested[*]", "flat_map[*]"}) {
    SCOPED_TRACE(path);
    NIMBLE_ASSERT_USER_THROW(
        resolveValueStreamSubfield(
            *typeBuilder, parseValueStreamSubfield(path)),
        "Value stream subfield path cannot apply [*]");
  }
}

// --- convertToVeloxType tests ---

TEST(SchemaUtilsTest, convertScalarToVelox) {
  struct TestCase {
    ScalarKind scalarKind;
    velox::TypeKind expectedVeloxKind;
  };

  std::vector<TestCase> cases = {
      {ScalarKind::Int8, velox::TypeKind::TINYINT},
      {ScalarKind::Int16, velox::TypeKind::SMALLINT},
      {ScalarKind::Int32, velox::TypeKind::INTEGER},
      {ScalarKind::Int64, velox::TypeKind::BIGINT},
      {ScalarKind::Float, velox::TypeKind::REAL},
      {ScalarKind::Double, velox::TypeKind::DOUBLE},
      {ScalarKind::Bool, velox::TypeKind::BOOLEAN},
      {ScalarKind::String, velox::TypeKind::VARCHAR},
      {ScalarKind::Binary, velox::TypeKind::VARBINARY},
  };

  for (const auto& tc : cases) {
    SchemaBuilder schemaBuilder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({{"f", builder.createScalarTypeBuilder(tc.scalarKind)}}));
    auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    auto& row = nimbleType->asRow();
    auto veloxType = convertToVeloxType(*row.childAt(0));
    EXPECT_EQ(tc.expectedVeloxKind, veloxType->kind())
        << toString(tc.scalarKind);
  }
}

TEST(SchemaUtilsTest, convertUnsupportedScalarToVeloxThrows) {
  std::vector<ScalarKind> unsupported = {
      ScalarKind::UInt8,
      ScalarKind::UInt16,
      ScalarKind::UInt32,
      ScalarKind::UInt64,
      ScalarKind::Undefined,
  };

  for (auto kind : unsupported) {
    SchemaBuilder schemaBuilder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({{"f", builder.createScalarTypeBuilder(kind)}}));
    auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    auto& row = nimbleType->asRow();
    EXPECT_THROW(convertToVeloxType(*row.childAt(0)), NimbleUserError)
        << toString(kind);
  }
}

TEST(SchemaUtilsTest, convertTimestampMicroNanoToVelox) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder, NIMBLE_ROW({{"ts", NIMBLE_TIMESTAMPMICRONANO()}}));
  auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  auto& row = nimbleType->asRow();
  auto veloxType = convertToVeloxType(*row.childAt(0));
  EXPECT_EQ(velox::TypeKind::TIMESTAMP, veloxType->kind());
}

TEST(SchemaUtilsTest, convertRowToVelox) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({{"a", NIMBLE_TINYINT()}, {"b", NIMBLE_BIGINT()}}));
  auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  auto veloxType = convertToVeloxType(*nimbleType);
  EXPECT_EQ(velox::TypeKind::ROW, veloxType->kind());
  auto& veloxRow = veloxType->asRow();
  ASSERT_EQ(2, veloxRow.size());
  EXPECT_EQ("a", veloxRow.nameOf(0));
  EXPECT_EQ("b", veloxRow.nameOf(1));
  EXPECT_EQ(velox::TypeKind::TINYINT, veloxRow.childAt(0)->kind());
  EXPECT_EQ(velox::TypeKind::BIGINT, veloxRow.childAt(1)->kind());
}

TEST(SchemaUtilsTest, convertArrayToVelox) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder, NIMBLE_ROW({{"arr", NIMBLE_ARRAY(NIMBLE_BIGINT())}}));
  auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  auto& row = nimbleType->asRow();
  auto veloxType = convertToVeloxType(*row.childAt(0));
  EXPECT_EQ(velox::TypeKind::ARRAY, veloxType->kind());
  EXPECT_EQ(
      velox::TypeKind::BIGINT, veloxType->asArray().elementType()->kind());
}

TEST(SchemaUtilsTest, convertArrayWithOffsetsToVelox) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder, NIMBLE_ROW({{"oa", NIMBLE_OFFSETARRAY(NIMBLE_BIGINT())}}));
  auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  auto& row = nimbleType->asRow();
  auto veloxType = convertToVeloxType(*row.childAt(0));
  EXPECT_EQ(velox::TypeKind::ARRAY, veloxType->kind());
  EXPECT_EQ(
      velox::TypeKind::BIGINT, veloxType->asArray().elementType()->kind());
}

TEST(SchemaUtilsTest, convertSlidingWindowArrayToVelox) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({{"swa", NIMBLE_SLIDINGWINDOWARRAY(NIMBLE_BIGINT())}}));
  auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  auto veloxType = convertToVeloxType(*nimbleType->asRow().childAt(0));
  EXPECT_EQ(velox::TypeKind::ARRAY, veloxType->kind());
  EXPECT_EQ(
      velox::TypeKind::BIGINT, veloxType->asArray().elementType()->kind());
}

TEST(SchemaUtilsTest, projectSlidingWindowArray) {
  {
    // A top-level column keeps its kind and its offsets, lengths and elements
    // streams. The offsets and lengths are barrier streams.
    SchemaBuilder schemaBuilder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({
            {"id", NIMBLE_BIGINT()},
            {"swa", NIMBLE_SLIDINGWINDOWARRAY(NIMBLE_BIGINT())},
        }));
    const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    const auto projection =
        buildProjectedNimbleType(source.get(), makeSubfields({"swa"}));
    const auto& row = projection.nimbleType->asRow();
    ASSERT_EQ(row.childrenCount(), 1);
    EXPECT_EQ(row.nameAt(0), "swa");
    ASSERT_EQ(row.childAt(0)->kind(), Kind::SlidingWindowArray);
    EXPECT_EQ(
        row.childAt(0)
            ->asSlidingWindowArray()
            .elements()
            ->asScalar()
            .scalarDescriptor()
            .scalarKind(),
        ScalarKind::Int64);
    const auto& sourceRow = source->asRow();
    const auto& sourceArray = sourceRow.childAt(1)->asSlidingWindowArray();
    EXPECT_THAT(
        projection.streamOffsets,
        ElementsAre(
            sourceRow.nullsDescriptor().offset(),
            sourceArray.offsetsDescriptor().offset(),
            sourceArray.lengthsDescriptor().offset(),
            sourceArray.elements()->asScalar().scalarDescriptor().offset()));
    EXPECT_THAT(
        projection.barrierStreams, ElementsAre(true, true, true, false));
    EXPECT_EQ(
        projectionStreamOffsets(
            *projection.nimbleType, /*stringStreams=*/nullptr)
            .size(),
        projection.streamOffsets.size());
  }
  {
    // The arrays under every FlatMap key, missing keys included, are
    // SlidingWindowArray.
    SchemaBuilder schemaBuilder;
    test::FlatMapChildAdder featuresAdder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({
            {"features",
             NIMBLE_FLATMAP(
                 String,
                 NIMBLE_SLIDINGWINDOWARRAY(NIMBLE_BIGINT()),
                 featuresAdder)},
        }));
    featuresAdder.addChild("a");
    const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    const auto projection = buildProjectedNimbleType(
        source.get(), makeSubfields({"features[\"a\"]", "features[\"b\"]"}));
    const auto& features =
        projection.nimbleType->asRow().childAt(0)->asFlatMap();
    ASSERT_EQ(features.childrenCount(), 2);
    EXPECT_EQ(features.nameAt(0), "a");
    EXPECT_EQ(features.childAt(0)->kind(), Kind::SlidingWindowArray);
    EXPECT_EQ(features.nameAt(1), "b");
    EXPECT_EQ(features.childAt(1)->kind(), Kind::SlidingWindowArray);
    const auto& sourceRow = source->asRow();
    const auto& sourceFeatures = sourceRow.childAt(0)->asFlatMap();
    const auto& sourceArray = sourceFeatures.childAt(0)->asSlidingWindowArray();
    EXPECT_THAT(
        projection.streamOffsets,
        ElementsAre(
            sourceRow.nullsDescriptor().offset(),
            sourceFeatures.nullsDescriptor().offset(),
            sourceArray.offsetsDescriptor().offset(),
            sourceArray.lengthsDescriptor().offset(),
            sourceArray.elements()->asScalar().scalarDescriptor().offset(),
            sourceFeatures.inMapDescriptorAt(0).offset(),
            // Missing key b: offsets, lengths, elements, and in-map.
            UINT32_MAX,
            UINT32_MAX,
            UINT32_MAX,
            UINT32_MAX));
    EXPECT_EQ(
        projectionStreamOffsets(
            *projection.nimbleType, /*stringStreams=*/nullptr)
            .size(),
        projection.streamOffsets.size());
  }
}

TEST(SchemaUtilsTest, projectNestedEncodedTypeFails) {
  // The writer encodes every array or map of a listed column, but a projection
  // encodes only the column itself or the values of a FlatMap column.
  constexpr std::string_view kError{
      "Projection of a nested ArrayWithOffsets, SlidingWindowArray or "
      "SlidingWindowMap is not supported"};
  {
    // An ArrayWithOffsets in a Row field fails the column, even when the
    // projected subfield leaves it out.
    SchemaBuilder schemaBuilder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({
            {"session",
             NIMBLE_ROW({
                 {"id", NIMBLE_BIGINT()},
                 {"tags", NIMBLE_OFFSETARRAY(NIMBLE_BIGINT())},
             })},
        }));
    const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    NIMBLE_ASSERT_THROW(
        buildProjectedNimbleType(source.get(), makeSubfields({"session"})),
        kError);
    NIMBLE_ASSERT_THROW(
        buildProjectedNimbleType(source.get(), makeSubfields({"session.id"})),
        kError);
  }
  {
    // A SlidingWindowArray in a Row field.
    SchemaBuilder schemaBuilder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({
            {"session",
             NIMBLE_ROW({
                 {"id", NIMBLE_BIGINT()},
                 {"events", NIMBLE_SLIDINGWINDOWARRAY(NIMBLE_BIGINT())},
             })},
        }));
    const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    NIMBLE_ASSERT_THROW(
        buildProjectedNimbleType(source.get(), makeSubfields({"session"})),
        kError);
  }
  {
    // A SlidingWindowMap in a Row field.
    SchemaBuilder schemaBuilder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({
            {"session",
             NIMBLE_ROW({
                 {"id", NIMBLE_BIGINT()},
                 {"scores",
                  NIMBLE_SLIDINGWINDOWMAP(NIMBLE_STRING(), NIMBLE_BIGINT())},
             })},
        }));
    const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    NIMBLE_ASSERT_THROW(
        buildProjectedNimbleType(source.get(), makeSubfields({"session"})),
        kError);
  }
  {
    // An ArrayWithOffsets in the Row values of a FlatMap, for a present key
    // and for a missing key, which projects the value type of the first key.
    SchemaBuilder schemaBuilder;
    test::FlatMapChildAdder featuresAdder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({
            {"features",
             NIMBLE_FLATMAP(
                 String,
                 NIMBLE_ROW({{"tags", NIMBLE_OFFSETARRAY(NIMBLE_BIGINT())}}),
                 featuresAdder)},
        }));
    featuresAdder.addChild("a");
    const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    NIMBLE_ASSERT_THROW(
        buildProjectedNimbleType(
            source.get(), makeSubfields({"features[\"a\"]"})),
        kError);
    NIMBLE_ASSERT_THROW(
        buildProjectedNimbleType(
            source.get(), makeSubfields({"features[\"b\"]"})),
        kError);
  }
  {
    // An ArrayWithOffsets in the values of a SlidingWindowMap column.
    SchemaBuilder schemaBuilder;
    NIMBLE_SCHEMA(
        schemaBuilder,
        NIMBLE_ROW({
            {"scores",
             NIMBLE_SLIDINGWINDOWMAP(
                 NIMBLE_STRING(), NIMBLE_OFFSETARRAY(NIMBLE_BIGINT()))},
        }));
    const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());
    NIMBLE_ASSERT_THROW(
        buildProjectedNimbleType(source.get(), makeSubfields({"scores"})),
        kError);
  }
}

TEST(SchemaUtilsTest, projectColumnBesideSlidingWindowArray) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id", NIMBLE_BIGINT()},
          {"swa", NIMBLE_SLIDINGWINDOWARRAY(NIMBLE_BIGINT())},
      }));
  const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  const auto projection =
      buildProjectedNimbleType(source.get(), makeSubfields({"id"}));
  const auto& row = projection.nimbleType->asRow();
  ASSERT_EQ(row.childrenCount(), 1);
  EXPECT_EQ(row.nameAt(0), "id");
  const auto& sourceRow = source->asRow();
  EXPECT_THAT(
      projection.streamOffsets,
      ElementsAre(
          sourceRow.nullsDescriptor().offset(),
          sourceRow.childAt(0)->asScalar().scalarDescriptor().offset()));
}

TEST(SchemaUtilsTest, convertMapToVelox) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({{"m", NIMBLE_MAP(NIMBLE_STRING(), NIMBLE_INTEGER())}}));
  auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  auto& row = nimbleType->asRow();
  auto veloxType = convertToVeloxType(*row.childAt(0));
  EXPECT_EQ(velox::TypeKind::MAP, veloxType->kind());
  EXPECT_EQ(velox::TypeKind::VARCHAR, veloxType->asMap().keyType()->kind());
  EXPECT_EQ(velox::TypeKind::INTEGER, veloxType->asMap().valueType()->kind());
}

TEST(SchemaUtilsTest, convertSlidingWindowMapToVelox) {
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW(
          {{"swm",
            NIMBLE_SLIDINGWINDOWMAP(NIMBLE_STRING(), NIMBLE_INTEGER())}}));
  auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  auto& row = nimbleType->asRow();
  auto veloxType = convertToVeloxType(*row.childAt(0));
  EXPECT_EQ(velox::TypeKind::MAP, veloxType->kind());
  EXPECT_EQ(velox::TypeKind::VARCHAR, veloxType->asMap().keyType()->kind());
  EXPECT_EQ(velox::TypeKind::INTEGER, veloxType->asMap().valueType()->kind());
}

TEST(SchemaUtilsTest, convertFlatMapToVelox) {
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder adder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({{"fm", NIMBLE_FLATMAP(String, NIMBLE_INTEGER(), adder)}}));
  adder.addChild("key1");
  auto nimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  auto& row = nimbleType->asRow();
  auto veloxType = convertToVeloxType(*row.childAt(0));
  EXPECT_EQ(velox::TypeKind::MAP, veloxType->kind());
  EXPECT_EQ(velox::TypeKind::VARCHAR, veloxType->asMap().keyType()->kind());
  EXPECT_EQ(velox::TypeKind::INTEGER, veloxType->asMap().valueType()->kind());
}

// --- convertToNimbleType tests ---

TEST(SchemaUtilsTest, convertVeloxScalarToNimble) {
  struct TestCase {
    velox::TypePtr veloxType;
    ScalarKind expectedScalarKind;
  };

  std::vector<TestCase> cases = {
      {velox::BOOLEAN(), ScalarKind::Bool},
      {velox::TINYINT(), ScalarKind::Int8},
      {velox::SMALLINT(), ScalarKind::Int16},
      {velox::INTEGER(), ScalarKind::Int32},
      {velox::BIGINT(), ScalarKind::Int64},
      {velox::REAL(), ScalarKind::Float},
      {velox::DOUBLE(), ScalarKind::Double},
      {velox::VARCHAR(), ScalarKind::String},
      {velox::VARBINARY(), ScalarKind::Binary},
  };

  for (const auto& tc : cases) {
    auto nimbleType = convertToNimbleType(*tc.veloxType);
    ASSERT_EQ(Kind::Scalar, nimbleType->kind()) << tc.veloxType->toString();
    EXPECT_EQ(
        tc.expectedScalarKind,
        nimbleType->asScalar().scalarDescriptor().scalarKind())
        << tc.veloxType->toString();
  }
}

TEST(SchemaUtilsTest, convertVeloxTimestampToNimble) {
  auto nimbleType = convertToNimbleType(*velox::TIMESTAMP());
  ASSERT_EQ(Kind::TimestampMicroNano, nimbleType->kind());
}

TEST(SchemaUtilsTest, convertVeloxArrayToNimble) {
  auto vType = velox::ARRAY(velox::BIGINT());
  auto nimbleType = convertToNimbleType(*vType);
  ASSERT_EQ(Kind::Array, nimbleType->kind());
  auto& arr = nimbleType->asArray();
  EXPECT_EQ(Kind::Scalar, arr.elements()->kind());
  EXPECT_EQ(
      ScalarKind::Int64,
      arr.elements()->asScalar().scalarDescriptor().scalarKind());
}

TEST(SchemaUtilsTest, convertVeloxMapToNimble) {
  auto vType = velox::MAP(velox::VARCHAR(), velox::INTEGER());
  auto nimbleType = convertToNimbleType(*vType);
  ASSERT_EQ(Kind::Map, nimbleType->kind());
  auto& map = nimbleType->asMap();
  EXPECT_EQ(
      ScalarKind::String,
      map.keys()->asScalar().scalarDescriptor().scalarKind());
  EXPECT_EQ(
      ScalarKind::Int32,
      map.values()->asScalar().scalarDescriptor().scalarKind());
}

TEST(SchemaUtilsTest, convertVeloxRowToNimble) {
  auto vType = velox::ROW({"x", "y"}, {velox::TINYINT(), velox::DOUBLE()});
  auto nimbleType = convertToNimbleType(*vType);
  ASSERT_EQ(Kind::Row, nimbleType->kind());
  auto& row = nimbleType->asRow();
  ASSERT_EQ(2, row.childrenCount());
  EXPECT_EQ("x", row.nameAt(0));
  EXPECT_EQ("y", row.nameAt(1));
  EXPECT_EQ(
      ScalarKind::Int8,
      row.childAt(0)->asScalar().scalarDescriptor().scalarKind());
  EXPECT_EQ(
      ScalarKind::Double,
      row.childAt(1)->asScalar().scalarDescriptor().scalarKind());
}

TEST(SchemaUtilsTest, hybridFlatMapKeyKind) {
  EXPECT_EQ(hybridFlatMapKeyKind(*velox::TINYINT()), ScalarKind::Int8);
  EXPECT_EQ(hybridFlatMapKeyKind(*velox::SMALLINT()), ScalarKind::Int16);
  EXPECT_EQ(hybridFlatMapKeyKind(*velox::INTEGER()), ScalarKind::Int32);
  EXPECT_EQ(hybridFlatMapKeyKind(*velox::BIGINT()), ScalarKind::Int64);
  EXPECT_EQ(hybridFlatMapKeyKind(*velox::VARCHAR()), ScalarKind::String);

  // Every key kind it returns is one HybridFlatMap accepts.
  for (const auto& keyType : std::vector<velox::TypePtr>{
           velox::TINYINT(),
           velox::SMALLINT(),
           velox::INTEGER(),
           velox::BIGINT(),
           velox::VARCHAR()}) {
    SCOPED_TRACE(keyType->toString());
    EXPECT_TRUE(
        HybridFlatMap::supportedKeyKind(hybridFlatMapKeyKind(*keyType)));
  }

  for (const auto& keyType : std::vector<velox::TypePtr>{
           velox::BOOLEAN(),
           velox::REAL(),
           velox::DOUBLE(),
           velox::VARBINARY(),
           velox::TIMESTAMP(),
           velox::HUGEINT(),
           velox::ARRAY(velox::BIGINT()),
           velox::MAP(velox::BIGINT(), velox::BIGINT()),
           velox::ROW("a", velox::BIGINT())}) {
    SCOPED_TRACE(keyType->toString());
    NIMBLE_ASSERT_USER_THROW(
        hybridFlatMapKeyKind(*keyType),
        fmt::format(
            "Unsupported hybrid FlatMap key type {}.", keyType->toString()));
  }
}

TEST(SchemaUtilsTest, hybridFlatMapKeyKindOfColumn) {
  const auto rowType = velox::ROW({
      {"int_map", velox::MAP(velox::INTEGER(), velox::BIGINT())},
      {"bigint_map", velox::MAP(velox::BIGINT(), velox::BIGINT())},
      {"varchar_map", velox::MAP(velox::VARCHAR(), velox::BIGINT())},
      {"real_map", velox::MAP(velox::REAL(), velox::BIGINT())},
      {"array", velox::ARRAY(velox::BIGINT())},
  });
  EXPECT_EQ(hybridFlatMapKeyKind(*rowType, "int_map"), ScalarKind::Int32);
  EXPECT_EQ(hybridFlatMapKeyKind(*rowType, "bigint_map"), ScalarKind::Int64);
  EXPECT_EQ(hybridFlatMapKeyKind(*rowType, "varchar_map"), ScalarKind::String);
  NIMBLE_ASSERT_USER_THROW(
      hybridFlatMapKeyKind(*rowType, "real_map"),
      "Unsupported hybrid FlatMap key type REAL.");
  NIMBLE_ASSERT_USER_THROW(
      hybridFlatMapKeyKind(*rowType, "array"),
      "Hybrid FlatMap column array must be a MAP, not ARRAY<BIGINT>.");
  NIMBLE_ASSERT_USER_THROW(
      hybridFlatMapKeyKind(*rowType, "missing"),
      "Hybrid FlatMap column missing is not in the row type.");
}

// --- Round-trip tests ---

TEST(SchemaUtilsTest, roundTripScalarTypes) {
  std::vector<velox::TypePtr> scalarTypes = {
      velox::BOOLEAN(),
      velox::TINYINT(),
      velox::SMALLINT(),
      velox::INTEGER(),
      velox::BIGINT(),
      velox::REAL(),
      velox::DOUBLE(),
      velox::VARCHAR(),
      velox::VARBINARY(),
  };

  for (const auto& vType : scalarTypes) {
    auto nimbleType = convertToNimbleType(*vType);
    auto roundTripped = convertToVeloxType(*nimbleType);
    EXPECT_TRUE(vType->equivalent(*roundTripped))
        << "Failed round-trip for " << vType->toString() << " got "
        << roundTripped->toString();
  }
}

TEST(SchemaUtilsTest, roundTripTimestamp) {
  auto vType = velox::TIMESTAMP();
  auto nimbleType = convertToNimbleType(*vType);
  auto roundTripped = convertToVeloxType(*nimbleType);
  EXPECT_TRUE(vType->equivalent(*roundTripped));
}

TEST(SchemaUtilsTest, roundTripArray) {
  auto vType = velox::ARRAY(velox::INTEGER());
  auto nimbleType = convertToNimbleType(*vType);
  auto roundTripped = convertToVeloxType(*nimbleType);
  EXPECT_TRUE(vType->equivalent(*roundTripped)) << roundTripped->toString();
}

TEST(SchemaUtilsTest, roundTripMap) {
  auto vType = velox::MAP(velox::VARCHAR(), velox::BIGINT());
  auto nimbleType = convertToNimbleType(*vType);
  auto roundTripped = convertToVeloxType(*nimbleType);
  EXPECT_TRUE(vType->equivalent(*roundTripped)) << roundTripped->toString();
}

TEST(SchemaUtilsTest, roundTripRow) {
  auto vType = velox::ROW({"a", "b"}, {velox::TINYINT(), velox::DOUBLE()});
  auto nimbleType = convertToNimbleType(*vType);
  auto roundTripped = convertToVeloxType(*nimbleType);
  EXPECT_TRUE(vType->equivalent(*roundTripped)) << roundTripped->toString();
}

TEST(SchemaUtilsTest, projectionStreamOffsets) {
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder featuresAdder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id", NIMBLE_BIGINT()},
          {"created_at", NIMBLE_TIMESTAMPMICRONANO()},
          {"items", NIMBLE_ARRAY(NIMBLE_INTEGER())},
          {"tags", NIMBLE_OFFSETARRAY(NIMBLE_STRING())},
          {"attributes", NIMBLE_MAP(NIMBLE_STRING(), NIMBLE_BIGINT())},
          {"properties",
           NIMBLE_SLIDINGWINDOWMAP(NIMBLE_STRING(), NIMBLE_INTEGER())},
          {"features", NIMBLE_FLATMAP(String, NIMBLE_DOUBLE(), featuresAdder)},
      }));
  featuresAdder.addChild("a");
  featuresAdder.addChild("b");
  const auto schema = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  const auto& root = schema->asRow();
  const auto& id = root.childAt(0)->asScalar();
  const auto& createdAt = root.childAt(1)->asTimestampMicroNano();
  const auto& items = root.childAt(2)->asArray();
  const auto& tags = root.childAt(3)->asArrayWithOffsets();
  const auto& attributes = root.childAt(4)->asMap();
  const auto& properties = root.childAt(5)->asSlidingWindowMap();
  const auto& features = root.childAt(6)->asFlatMap();

  // Of these streams, only the elements of 'tags' and the keys of 'attributes'
  // and 'properties' hold strings.
  const std::vector<bool> expectedStringStreams{
      /*root nulls=*/false,
      /*id=*/false,
      /*created_at micros=*/false,
      /*created_at nanos=*/false,
      /*items lengths=*/false,
      /*items elements=*/false,
      /*tags offsets=*/false,
      /*tags lengths=*/false,
      /*tags elements=*/true,
      /*attributes lengths=*/false,
      /*attributes keys=*/true,
      /*attributes values=*/false,
      /*properties offsets=*/false,
      /*properties lengths=*/false,
      /*properties keys=*/true,
      /*properties values=*/false,
      /*features nulls=*/false,
      /*features a=*/false,
      /*features a in-map=*/false,
      /*features b=*/false,
      /*features b in-map=*/false,
  };

  // Reporting the streams of strings leaves the offsets unchanged.
  for (const bool withStringStreams : {false, true}) {
    SCOPED_TRACE(fmt::format("withStringStreams={}", withStringStreams));
    std::vector<bool> stringStreams;
    EXPECT_THAT(
        projectionStreamOffsets(
            *schema, withStringStreams ? &stringStreams : nullptr),
        testing::ElementsAre(
            root.nullsDescriptor().offset(),
            id.scalarDescriptor().offset(),
            createdAt.microsDescriptor().offset(),
            createdAt.nanosDescriptor().offset(),
            items.lengthsDescriptor().offset(),
            items.elements()->asScalar().scalarDescriptor().offset(),
            tags.offsetsDescriptor().offset(),
            tags.lengthsDescriptor().offset(),
            tags.elements()->asScalar().scalarDescriptor().offset(),
            attributes.lengthsDescriptor().offset(),
            attributes.keys()->asScalar().scalarDescriptor().offset(),
            attributes.values()->asScalar().scalarDescriptor().offset(),
            properties.offsetsDescriptor().offset(),
            properties.lengthsDescriptor().offset(),
            properties.keys()->asScalar().scalarDescriptor().offset(),
            properties.values()->asScalar().scalarDescriptor().offset(),
            features.nullsDescriptor().offset(),
            features.childAt(0)->asScalar().scalarDescriptor().offset(),
            features.inMapDescriptorAt(0).offset(),
            features.childAt(1)->asScalar().scalarDescriptor().offset(),
            features.inMapDescriptorAt(1).offset()));
    if (withStringStreams) {
      EXPECT_EQ(stringStreams, expectedStringStreams);
    }
  }
}

TEST(SchemaUtilsTest, projectionStreamOffsetsOfStringStreams) {
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder featuresAdder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id", NIMBLE_BIGINT()},
          {"name", NIMBLE_STRING()},
          {"payload", NIMBLE_BINARY()},
          {"tags", NIMBLE_ARRAY(NIMBLE_STRING())},
          {"attributes", NIMBLE_MAP(NIMBLE_STRING(), NIMBLE_BIGINT())},
          {"features", NIMBLE_FLATMAP(String, NIMBLE_STRING(), featuresAdder)},
      }));
  featuresAdder.addChild("a");
  const auto schema = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  // Only the values of String and Binary scalars hold strings. Null, length
  // and in-map streams do not, and the keys of a flat map are no stream.
  const std::vector<bool> expected{
      /*root nulls=*/false,
      /*id=*/false,
      /*name=*/true,
      /*payload=*/true,
      /*tags lengths=*/false,
      /*tags elements=*/true,
      /*attributes lengths=*/false,
      /*attributes keys=*/true,
      /*attributes values=*/false,
      /*features nulls=*/false,
      /*features a=*/true,
      /*features a in-map=*/false,
  };

  // Starts from a stale entry, which the call replaces.
  std::vector<bool> stringStreams{true};
  const auto streamOffsets = projectionStreamOffsets(*schema, &stringStreams);
  EXPECT_EQ(stringStreams, expected);
  EXPECT_EQ(streamOffsets.size(), expected.size());
}

// The keys that groups holding none lend to a type builder.
const std::vector<std::string> kNoGroupKeys;

TEST(SchemaUtilsTest, remapsEveryHybridValueTypeStream) {
  SchemaBuilder builder{&schemaPool()};
  auto root = builder.createRowTypeBuilder(1);
  auto hybridMap = builder.createHybridFlatMapTypeBuilder(
      ScalarKind::Int64, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"1"};
  hybridMap->addGroup(0, groupKeys, makeAllKindValueType(builder));
  hybridMap->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      makeAllKindValueType(builder));
  root->addChild("features", hybridMap);
  const auto source =
      SchemaReader::getSchema(builder.schemaNodes(), &schemaPool());
  const auto projection = buildProjectedNimbleType(
      source.get(), makeSubfields({"features[1]"}), &schemaPool());
  const auto& projectedMap =
      projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(projectedMap.groupCount(), 1);
  EXPECT_EQ(projectedMap.groupAt(0).groupKeys, (std::vector<std::string>{"1"}));
  const auto& row = projectedMap.groupAt(0).valueType->asRow();
  EXPECT_EQ(row.nullsDescriptor().offset(), 2);
  EXPECT_EQ(row.childAt(0)->asScalar().scalarDescriptor().offset(), 3);
  EXPECT_EQ(
      row.childAt(1)->asTimestampMicroNano().microsDescriptor().offset(), 4);
  EXPECT_EQ(
      row.childAt(1)->asTimestampMicroNano().nanosDescriptor().offset(), 5);
  EXPECT_EQ(row.childAt(2)->asArray().lengthsDescriptor().offset(), 6);
  EXPECT_EQ(
      row.childAt(2)
          ->asArray()
          .elements()
          ->asScalar()
          .scalarDescriptor()
          .offset(),
      7);
  EXPECT_EQ(
      row.childAt(3)->asArrayWithOffsets().offsetsDescriptor().offset(), 8);
  EXPECT_EQ(
      row.childAt(3)->asArrayWithOffsets().lengthsDescriptor().offset(), 9);
  EXPECT_EQ(
      row.childAt(3)
          ->asArrayWithOffsets()
          .elements()
          ->asScalar()
          .scalarDescriptor()
          .offset(),
      10);
  const auto& map = row.childAt(4)->asMap();
  EXPECT_EQ(map.lengthsDescriptor().offset(), 11);
  EXPECT_EQ(map.keys()->asScalar().scalarDescriptor().offset(), 12);
  EXPECT_EQ(map.values()->asScalar().scalarDescriptor().offset(), 13);
  const auto& slidingMap = row.childAt(5)->asSlidingWindowMap();
  EXPECT_EQ(slidingMap.offsetsDescriptor().offset(), 14);
  EXPECT_EQ(slidingMap.lengthsDescriptor().offset(), 15);
  EXPECT_EQ(slidingMap.keys()->asScalar().scalarDescriptor().offset(), 16);
  EXPECT_EQ(slidingMap.values()->asScalar().scalarDescriptor().offset(), 17);
  EXPECT_EQ(projectedMap.groupAt(0).keyPresenceDescriptor.offset(), 18);
  EXPECT_EQ(projectedMap.groupAt(0).inMapDescriptor.offset(), 19);
  EXPECT_EQ(
      row.attributes(),
      (std::vector<std::pair<std::string, std::string>>{
          {"value", "attribute"}}));
  EXPECT_EQ(
      row.childAt(0)->attributes(),
      (std::vector<std::pair<std::string, std::string>>{
          {"scalar", "attribute"}}));
  EXPECT_EQ(
      row.childAt(1)->attributes(),
      (std::vector<std::pair<std::string, std::string>>{
          {"timestamp", "attribute"}}));
  const auto& sourceRoot = source->asRow();
  const auto& sourceMap = sourceRoot.childAt(0)->asHybridFlatMap();
  const auto& sourceGroup = sourceMap.groupAt(0);
  const auto& sourceValue = sourceGroup.valueType->asRow();
  const auto& sourceTimestamp = sourceValue.childAt(1)->asTimestampMicroNano();
  const auto& sourceArray = sourceValue.childAt(2)->asArray();
  const auto& sourceOffsetArray = sourceValue.childAt(3)->asArrayWithOffsets();
  const auto& sourceNestedMap = sourceValue.childAt(4)->asMap();
  const auto& sourceSlidingMap = sourceValue.childAt(5)->asSlidingWindowMap();
  std::vector<uint32_t> expectedStreamOffsets{
      sourceRoot.nullsDescriptor().offset(),
      sourceMap.nullsDescriptor().offset(),
      sourceValue.nullsDescriptor().offset(),
      sourceValue.childAt(0)->asScalar().scalarDescriptor().offset(),
      sourceTimestamp.microsDescriptor().offset(),
      sourceTimestamp.nanosDescriptor().offset(),
      sourceArray.lengthsDescriptor().offset(),
      sourceArray.elements()->asScalar().scalarDescriptor().offset(),
      sourceOffsetArray.offsetsDescriptor().offset(),
      sourceOffsetArray.lengthsDescriptor().offset(),
      sourceOffsetArray.elements()->asScalar().scalarDescriptor().offset(),
      sourceNestedMap.lengthsDescriptor().offset(),
      sourceNestedMap.keys()->asScalar().scalarDescriptor().offset(),
      sourceNestedMap.values()->asScalar().scalarDescriptor().offset(),
      sourceSlidingMap.offsetsDescriptor().offset(),
      sourceSlidingMap.lengthsDescriptor().offset(),
      sourceSlidingMap.keys()->asScalar().scalarDescriptor().offset(),
      sourceSlidingMap.values()->asScalar().scalarDescriptor().offset(),
      sourceGroup.keyPresenceDescriptor.offset(),
      sourceGroup.inMapDescriptor.offset(),
  };
  EXPECT_EQ(projection.streamOffsets, expectedStreamOffsets);
  EXPECT_EQ(
      std::find(
          projection.streamOffsets.begin(),
          projection.streamOffsets.end(),
          UINT32_MAX),
      projection.streamOffsets.end());

  std::vector<bool> expectedBarriers(expectedStreamOffsets.size(), false);
  expectedBarriers[0] = true;
  expectedBarriers[1] = true;
  expectedBarriers[2] = true;
  // The offsets and lengths of offset_array and sliding_map are barrier
  // streams.
  expectedBarriers[8] = true;
  expectedBarriers[9] = true;
  expectedBarriers[14] = true;
  expectedBarriers[15] = true;
  expectedBarriers[18] = true;
  EXPECT_EQ(projection.barrierStreams, expectedBarriers);

  SchemaBuilder nestedFlatMapBuilder{&schemaPool()};
  auto nestedRoot = nestedFlatMapBuilder.createRowTypeBuilder(1);
  auto nestedHybrid = nestedFlatMapBuilder.createHybridFlatMapTypeBuilder(
      ScalarKind::Int32, HybridFlatMap::KeyPresenceMode::kBitmap);
  const auto makeFlatMapValue = [&]() {
    auto value =
        nestedFlatMapBuilder.createFlatMapTypeBuilder(ScalarKind::Int32);
    value->addChild(
        "1", nestedFlatMapBuilder.createScalarTypeBuilder(ScalarKind::Int64));
    return value;
  };
  const std::vector<std::string> nestedGroupKeys{"1"};
  nestedHybrid->addGroup(0, nestedGroupKeys, makeFlatMapValue());
  nestedHybrid->addGroup(
      HybridFlatMap::kDefaultGroupId, kNoGroupKeys, makeFlatMapValue());
  nestedRoot->addChild("features", nestedHybrid);
  const auto nestedSchema = SchemaReader::getSchema(
      nestedFlatMapBuilder.schemaNodes(), &schemaPool());
  NIMBLE_ASSERT_THROW(
      buildProjectedNimbleType(
          nestedSchema.get(), makeSubfields({"features[1]"}), &schemaPool()),
      "Nested FlatMap values are not supported");
}

TEST(SchemaUtilsTest, hybridProjectionKeepsSlidingWindowArray) {
  // A Hybrid FlatMap copies its value types from the source, so its
  // SlidingWindowArray values keep their kind and streams.
  SchemaBuilder builder{&schemaPool()};
  auto root = builder.createRowTypeBuilder(1);
  auto hybridMap = builder.createHybridFlatMapTypeBuilder(
      ScalarKind::Int64, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"1"};
  hybridMap->addGroup(
      0,
      groupKeys,
      test::slidingWindowArray(
          builder, builder.createScalarTypeBuilder(ScalarKind::Int64)));
  hybridMap->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      test::slidingWindowArray(
          builder, builder.createScalarTypeBuilder(ScalarKind::Int64)));
  root->addChild("features", hybridMap);
  const auto source =
      SchemaReader::getSchema(builder.schemaNodes(), &schemaPool());
  const auto projection = buildProjectedNimbleType(
      source.get(), makeSubfields({"features[1]"}), &schemaPool());
  const auto& projectedMap =
      projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(projectedMap.groupCount(), 1);
  EXPECT_EQ(
      projectedMap.groupAt(0).valueType->kind(), Kind::SlidingWindowArray);
  const auto& sourceArray = source->asRow()
                                .childAt(0)
                                ->asHybridFlatMap()
                                .groupAt(0)
                                .valueType->asSlidingWindowArray();
  EXPECT_THAT(
      projection.streamOffsets,
      IsSupersetOf({
          sourceArray.offsetsDescriptor().offset(),
          sourceArray.lengthsDescriptor().offset(),
          sourceArray.elements()->asScalar().scalarDescriptor().offset(),
      }));
}

TEST(SchemaUtilsTest, hybridProjectionRetainsOnlySelectedGroups) {
  SchemaBuilder builder{&schemaPool()};
  auto root = builder.createRowTypeBuilder(1);
  auto hybridMap = builder.createHybridFlatMapTypeBuilder(
      ScalarKind::Int64, HybridFlatMap::KeyPresenceMode::kBitmap);
  const auto addGroup = [&](uint32_t groupId,
                            const std::vector<std::string>& keys) {
    hybridMap->addGroup(
        groupId, keys, builder.createScalarTypeBuilder(ScalarKind::Double));
  };
  const std::vector<std::string> firstGroupKeys{"1"};
  const std::vector<std::string> secondGroupKeys{"2", "3"};
  std::vector<std::string> defaultKeys;
  addGroup(0, firstGroupKeys);
  addGroup(1, secondGroupKeys);
  addGroup(HybridFlatMap::kDefaultGroupId, defaultKeys);
  defaultKeys.push_back("9");
  root->addChild("features", hybridMap);
  const auto schema =
      SchemaReader::getSchema(builder.schemaNodes(), &schemaPool());
  const auto& sourceRoot = schema->asRow();
  const auto& sourceMap = sourceRoot.childAt(0)->asHybridFlatMap();

  // Key "2" resolves to group 1, so only that physical group appears in the
  // projected schema and stream mapping.
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[2]");
  const auto projection =
      buildProjectedNimbleType(schema.get(), subfields, &schemaPool());
  const auto& projectedMap =
      projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();

  ASSERT_EQ(projectedMap.groupCount(), 1);
  EXPECT_EQ(projectedMap.groupAt(0).groupId, 1);
  NIMBLE_ASSERT_THROW(
      projectedMap.defaultGroup(), "Hybrid FlatMap Default group is missing");
  EXPECT_EQ(
      projectedMap.groupAt(0).groupKeys, (std::vector<std::string>{"2", "3"}));
  EXPECT_EQ(
      projectedMap.valueType().asScalar().scalarDescriptor().scalarKind(),
      ScalarKind::Double);
  EXPECT_TRUE(projectedMap.attributes().empty());
  const auto& sourceGroup = sourceMap.groupAt(1);
  EXPECT_THAT(
      projection.streamOffsets,
      ElementsAre(
          sourceRoot.nullsDescriptor().offset(),
          sourceMap.nullsDescriptor().offset(),
          sourceGroup.valueType->asScalar().scalarDescriptor().offset(),
          sourceGroup.keyPresenceDescriptor.offset(),
          sourceGroup.inMapDescriptor.offset()));
  EXPECT_THAT(
      projection.barrierStreams, ElementsAre(true, true, false, true, false));

  SchemaSerializer serializer{&schemaPool()};
  const auto serializedProjection =
      std::string(serializer.serialize(*projection.nimbleType));
  const auto roundTripped =
      SchemaDeserializer::deserialize(serializedProjection, &schemaPool());
  const auto& roundTrippedMap =
      roundTripped->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(roundTrippedMap.groupCount(), 1);
  EXPECT_EQ(roundTrippedMap.groupAt(0).groupId, 1);
  EXPECT_EQ(
      roundTrippedMap.groupAt(0).groupKeys,
      (std::vector<std::string>{"2", "3"}));
  EXPECT_TRUE(roundTrippedMap.attributes().empty());

  // A key recorded in Default selects only Default's streams.
  std::vector<Subfield> unconfigured;
  unconfigured.emplace_back("features[9]");
  const auto defaultProjection =
      buildProjectedNimbleType(schema.get(), unconfigured, &schemaPool());
  const auto& defaultMap =
      defaultProjection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(defaultMap.groupCount(), 1);
  EXPECT_EQ(defaultMap.groupAt(0).groupId, HybridFlatMap::kDefaultGroupId);
  EXPECT_EQ(defaultMap.groupAt(0).groupKeys, (std::vector<std::string>{"9"}));
  const auto& sourceDefault = sourceMap.defaultGroup();
  EXPECT_THAT(
      defaultProjection.streamOffsets,
      ElementsAre(
          sourceRoot.nullsDescriptor().offset(),
          sourceMap.nullsDescriptor().offset(),
          sourceDefault.valueType->asScalar().scalarDescriptor().offset(),
          sourceDefault.keyPresenceDescriptor.offset(),
          sourceDefault.inMapDescriptor.offset()));

  // A configured key and a key recorded in Default select group 1 and Default.
  std::vector<Subfield> mixed;
  mixed.emplace_back("features[2]");
  mixed.emplace_back("features[9]");
  const auto mixedProjection =
      buildProjectedNimbleType(schema.get(), mixed, &schemaPool());
  const auto& mixedMap =
      mixedProjection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(mixedMap.groupCount(), 2);
  EXPECT_EQ(mixedMap.groupAt(0).groupId, 1);
  EXPECT_EQ(
      mixedMap.groupAt(0).groupKeys, (std::vector<std::string>{"2", "3"}));
  EXPECT_EQ(mixedMap.groupAt(1).groupId, HybridFlatMap::kDefaultGroupId);
  EXPECT_EQ(mixedMap.groupAt(1).groupKeys, (std::vector<std::string>{"9"}));
  EXPECT_THAT(
      mixedProjection.streamOffsets,
      ElementsAre(
          sourceRoot.nullsDescriptor().offset(),
          sourceMap.nullsDescriptor().offset(),
          sourceGroup.valueType->asScalar().scalarDescriptor().offset(),
          sourceGroup.keyPresenceDescriptor.offset(),
          sourceGroup.inMapDescriptor.offset(),
          sourceDefault.valueType->asScalar().scalarDescriptor().offset(),
          sourceDefault.keyPresenceDescriptor.offset(),
          sourceDefault.inMapDescriptor.offset()));
  EXPECT_THAT(
      mixedProjection.barrierStreams,
      ElementsAre(true, true, false, true, false, false, true, false));

  // Group selection is deduplicated and emitted in source schema order, not
  // request order.
  std::vector<Subfield> reordered;
  reordered.emplace_back("features[9]");
  reordered.emplace_back("features[3]");
  reordered.emplace_back("features[1]");
  reordered.emplace_back("features[2]");
  const auto reorderedProjection =
      buildProjectedNimbleType(schema.get(), reordered, &schemaPool());
  const auto& reorderedMap =
      reorderedProjection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(reorderedMap.groupCount(), 3);
  EXPECT_EQ(reorderedMap.groupAt(0).groupId, 0);
  EXPECT_EQ(reorderedMap.groupAt(1).groupId, 1);
  EXPECT_EQ(reorderedMap.groupAt(2).groupId, HybridFlatMap::kDefaultGroupId);
  EXPECT_EQ(reorderedMap.groupAt(0).groupKeys, (std::vector<std::string>{"1"}));
  EXPECT_EQ(
      reorderedMap.groupAt(1).groupKeys, (std::vector<std::string>{"2", "3"}));
  EXPECT_EQ(reorderedMap.groupAt(2).groupKeys, (std::vector<std::string>{"9"}));
}

TEST(SchemaUtilsTest, hybridProjectionUsesEmptyDefaultForAbsentKeys) {
  SchemaBuilder builder{&schemaPool()};
  auto root = builder.createRowTypeBuilder(1);
  auto hybridMap = builder.createHybridFlatMapTypeBuilder(
      ScalarKind::Int64, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"1"};
  hybridMap->addGroup(
      0, groupKeys, builder.createScalarTypeBuilder(ScalarKind::Double));
  std::vector<std::string> defaultKeys;
  hybridMap->addGroup(
      HybridFlatMap::kDefaultGroupId,
      defaultKeys,
      builder.createScalarTypeBuilder(ScalarKind::Double));
  defaultKeys.push_back("9");
  root->addChild("features", hybridMap);
  const auto schema =
      SchemaReader::getSchema(builder.schemaNodes(), &schemaPool());
  const auto& sourceRoot = schema->asRow();
  const auto& sourceMap = sourceRoot.childAt(0)->asHybridFlatMap();

  // A key in no group keeps the column as a keyless Default group whose
  // streams map to no source stream.
  {
    const auto projection = buildProjectedNimbleType(
        schema.get(), makeSubfields({"features[99]"}), &schemaPool());
    const auto& projectedMap =
        projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
    ASSERT_EQ(projectedMap.groupCount(), 1);
    EXPECT_EQ(projectedMap.groupAt(0).groupId, HybridFlatMap::kDefaultGroupId);
    EXPECT_THAT(projectedMap.groupAt(0).groupKeys, IsEmpty());
    EXPECT_EQ(
        projectedMap.valueType().asScalar().scalarDescriptor().scalarKind(),
        ScalarKind::Double);
    EXPECT_THAT(
        projection.streamOffsets,
        ElementsAre(
            sourceRoot.nullsDescriptor().offset(),
            sourceMap.nullsDescriptor().offset(),
            UINT32_MAX,
            UINT32_MAX,
            UINT32_MAX));
    EXPECT_THAT(
        projection.barrierStreams, ElementsAre(true, true, false, true, false));

    SchemaSerializer serializer{&schemaPool()};
    const auto roundTripped = SchemaDeserializer::deserialize(
        std::string(serializer.serialize(*projection.nimbleType)),
        &schemaPool());
    const auto& roundTrippedMap =
        roundTripped->asRow().childAt(0)->asHybridFlatMap();
    ASSERT_EQ(roundTrippedMap.groupCount(), 1);
    EXPECT_EQ(
        roundTrippedMap.groupAt(0).groupId, HybridFlatMap::kDefaultGroupId);
    EXPECT_THAT(roundTrippedMap.groupAt(0).groupKeys, IsEmpty());
  }

  // An absent key next to a configured key adds no group.
  {
    const auto projection = buildProjectedNimbleType(
        schema.get(),
        makeSubfields({"features[1]", "features[99]"}),
        &schemaPool());
    const auto& projectedMap =
        projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
    ASSERT_EQ(projectedMap.groupCount(), 1);
    EXPECT_EQ(projectedMap.groupAt(0).groupId, 0);
    const auto& sourceGroup = sourceMap.groupAt(0);
    EXPECT_THAT(
        projection.streamOffsets,
        ElementsAre(
            sourceRoot.nullsDescriptor().offset(),
            sourceMap.nullsDescriptor().offset(),
            sourceGroup.valueType->asScalar().scalarDescriptor().offset(),
            sourceGroup.keyPresenceDescriptor.offset(),
            sourceGroup.inMapDescriptor.offset()));
  }

  // Projecting configured key 1 drops Default. Projecting that schema again
  // with an absent key still yields the keyless Default group.
  {
    const auto configured = buildProjectedNimbleType(
        schema.get(), makeSubfields({"features[1]"}), &schemaPool());
    const auto projection = buildProjectedNimbleType(
        configured.nimbleType.get(),
        makeSubfields({"features[99]"}),
        &schemaPool());
    const auto& projectedMap =
        projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
    ASSERT_EQ(projectedMap.groupCount(), 1);
    EXPECT_EQ(projectedMap.groupAt(0).groupId, HybridFlatMap::kDefaultGroupId);
    EXPECT_THAT(projectedMap.groupAt(0).groupKeys, IsEmpty());
    const auto& configuredRoot = configured.nimbleType->asRow();
    EXPECT_THAT(
        projection.streamOffsets,
        ElementsAre(
            configuredRoot.nullsDescriptor().offset(),
            configuredRoot.childAt(0)
                ->asHybridFlatMap()
                .nullsDescriptor()
                .offset(),
            UINT32_MAX,
            UINT32_MAX,
            UINT32_MAX));
  }
}

TEST(SchemaUtilsTest, hybridProjectionSelectsKeyListDefaultForUngroupedKey) {
  SchemaBuilder builder{&schemaPool()};
  auto root = builder.createRowTypeBuilder(1);
  auto hybridMap = builder.createHybridFlatMapTypeBuilder(
      ScalarKind::Int64, HybridFlatMap::KeyPresenceMode::kKeyList);
  const std::vector<std::string> groupKeys{"1"};
  hybridMap->addGroup(
      0, groupKeys, builder.createScalarTypeBuilder(ScalarKind::Double));
  hybridMap->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      builder.createScalarTypeBuilder(ScalarKind::Double));
  root->addChild("features", hybridMap);
  const auto schema =
      SchemaReader::getSchema(builder.schemaNodes(), &schemaPool());
  const auto& sourceRoot = schema->asRow();
  const auto& sourceMap = sourceRoot.childAt(0)->asHybridFlatMap();
  const auto& sourceGroup = sourceMap.groupAt(0);
  const auto& sourceDefault = sourceMap.defaultGroup();

  // Any batch may list a key in no configured group in its Default, so the key
  // selects the whole Default group, which keeps listing its keys.
  {
    const auto projection = buildProjectedNimbleType(
        schema.get(), makeSubfields({"features[99]"}), &schemaPool());
    const auto& projectedMap =
        projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
    EXPECT_EQ(
        projectedMap.defaultGroupKeyPresenceMode(),
        HybridFlatMap::KeyPresenceMode::kKeyList);
    ASSERT_EQ(projectedMap.groupCount(), 1);
    EXPECT_EQ(projectedMap.groupAt(0).groupId, HybridFlatMap::kDefaultGroupId);
    EXPECT_THAT(
        projection.streamOffsets,
        ElementsAre(
            sourceRoot.nullsDescriptor().offset(),
            sourceMap.nullsDescriptor().offset(),
            sourceDefault.valueType->asScalar().scalarDescriptor().offset(),
            sourceDefault.keyPresenceDescriptor.offset(),
            sourceDefault.inMapDescriptor.offset()));

    SchemaSerializer serializer{&schemaPool()};
    const auto roundTripped = SchemaDeserializer::deserialize(
        std::string(serializer.serialize(*projection.nimbleType)),
        &schemaPool());
    const auto& roundTrippedMap =
        roundTripped->asRow().childAt(0)->asHybridFlatMap();
    EXPECT_EQ(
        roundTrippedMap.defaultGroupKeyPresenceMode(),
        HybridFlatMap::KeyPresenceMode::kKeyList);
    EXPECT_EQ(
        roundTrippedMap.defaultGroup().keyPresenceDescriptor.scalarKind(),
        ScalarKind::Int64);
  }

  // A configured key next to an ungrouped key selects both groups.
  {
    const auto projection = buildProjectedNimbleType(
        schema.get(),
        makeSubfields({"features[1]", "features[99]"}),
        &schemaPool());
    EXPECT_THAT(
        projection.streamOffsets,
        ElementsAre(
            sourceRoot.nullsDescriptor().offset(),
            sourceMap.nullsDescriptor().offset(),
            sourceGroup.valueType->asScalar().scalarDescriptor().offset(),
            sourceGroup.keyPresenceDescriptor.offset(),
            sourceGroup.inMapDescriptor.offset(),
            sourceDefault.valueType->asScalar().scalarDescriptor().offset(),
            sourceDefault.keyPresenceDescriptor.offset(),
            sourceDefault.inMapDescriptor.offset()));
  }

  // A source that projected Default away has nothing to select for an
  // ungrouped key, so the column keeps a keyless Default group.
  {
    const auto configured = buildProjectedNimbleType(
        schema.get(), makeSubfields({"features[1]"}), &schemaPool());
    const auto projection = buildProjectedNimbleType(
        configured.nimbleType.get(),
        makeSubfields({"features[99]"}),
        &schemaPool());
    const auto& projectedMap =
        projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
    ASSERT_EQ(projectedMap.groupCount(), 1);
    EXPECT_EQ(projectedMap.groupAt(0).groupId, HybridFlatMap::kDefaultGroupId);
    const auto& configuredRoot = configured.nimbleType->asRow();
    EXPECT_THAT(
        projection.streamOffsets,
        ElementsAre(
            configuredRoot.nullsDescriptor().offset(),
            configuredRoot.childAt(0)
                ->asHybridFlatMap()
                .nullsDescriptor()
                .offset(),
            UINT32_MAX,
            UINT32_MAX,
            UINT32_MAX));
  }
}

// --- convertToNimbleType with projected subfields tests ---

TEST(SchemaUtilsTest, projectionScalarOnly) {
  auto veloxType = velox::ROW(
      {"col_a", "col_b", "col_c"},
      {velox::INTEGER(), velox::BIGINT(), velox::VARCHAR()});

  std::vector<Subfield> subfields;
  subfields.emplace_back("col_a");
  subfields.emplace_back("col_b");
  subfields.emplace_back("col_c");

  auto projectedNimbleTypeFromVelox =
      buildProjectedNimbleType(*veloxType, subfields);
  ASSERT_EQ(Kind::Row, projectedNimbleTypeFromVelox->kind());
  const auto& row = projectedNimbleTypeFromVelox->asRow();
  ASSERT_EQ(3, row.childrenCount());
  EXPECT_EQ("col_a", row.nameAt(0));
  EXPECT_EQ("col_b", row.nameAt(1));
  EXPECT_EQ("col_c", row.nameAt(2));

  EXPECT_EQ(Kind::Scalar, row.childAt(0)->kind());
  EXPECT_EQ(
      ScalarKind::Int32,
      row.childAt(0)->asScalar().scalarDescriptor().scalarKind());
  EXPECT_EQ(Kind::Scalar, row.childAt(1)->kind());
  EXPECT_EQ(
      ScalarKind::Int64,
      row.childAt(1)->asScalar().scalarDescriptor().scalarKind());
  EXPECT_EQ(Kind::Scalar, row.childAt(2)->kind());
  EXPECT_EQ(
      ScalarKind::String,
      row.childAt(2)->asScalar().scalarDescriptor().scalarKind());
}

TEST(SchemaUtilsTest, projectionFlatMap) {
  // Velox type has MAP columns (FlatMap in file).
  auto veloxType = velox::ROW(
      {"user_id", "int_traits_map", "long_traits_map"},
      {velox::BIGINT(),
       velox::MAP(velox::INTEGER(), velox::ARRAY(velox::INTEGER())),
       velox::MAP(velox::INTEGER(), velox::ARRAY(velox::BIGINT()))});

  std::vector<Subfield> subfields;
  subfields.emplace_back("user_id");
  subfields.emplace_back("int_traits_map[2]");
  subfields.emplace_back("int_traits_map[387]");
  subfields.emplace_back("long_traits_map[10]");

  ColumnEncodings encodings;
  encodings.flatMapColumns.insert("int_traits_map");
  encodings.flatMapColumns.insert("long_traits_map");

  auto projectedNimbleTypeFromVelox =
      buildProjectedNimbleType(*veloxType, subfields, encodings);
  ASSERT_EQ(Kind::Row, projectedNimbleTypeFromVelox->kind());
  const auto& row = projectedNimbleTypeFromVelox->asRow();
  ASSERT_EQ(3, row.childrenCount());

  // user_id: scalar.
  EXPECT_EQ("user_id", row.nameAt(0));
  EXPECT_EQ(Kind::Scalar, row.childAt(0)->kind());
  EXPECT_EQ(
      ScalarKind::Int64,
      row.childAt(0)->asScalar().scalarDescriptor().scalarKind());

  // int_traits_map: FlatMap with 2 keys.
  EXPECT_EQ("int_traits_map", row.nameAt(1));
  ASSERT_EQ(Kind::FlatMap, row.childAt(1)->kind());
  const auto& intFlatMap = row.childAt(1)->asFlatMap();
  EXPECT_EQ(ScalarKind::Int32, intFlatMap.keyScalarKind());
  ASSERT_EQ(2, intFlatMap.childrenCount());
  EXPECT_EQ("2", intFlatMap.nameAt(0));
  EXPECT_EQ("387", intFlatMap.nameAt(1));
  // Value type: Array<Int32>.
  ASSERT_EQ(Kind::Array, intFlatMap.childAt(0)->kind());
  EXPECT_EQ(
      ScalarKind::Int32,
      intFlatMap.childAt(0)
          ->asArray()
          .elements()
          ->asScalar()
          .scalarDescriptor()
          .scalarKind());

  // long_traits_map: FlatMap with 1 key.
  EXPECT_EQ("long_traits_map", row.nameAt(2));
  ASSERT_EQ(Kind::FlatMap, row.childAt(2)->kind());
  const auto& longFlatMap = row.childAt(2)->asFlatMap();
  EXPECT_EQ(ScalarKind::Int32, longFlatMap.keyScalarKind());
  ASSERT_EQ(1, longFlatMap.childrenCount());
  EXPECT_EQ("10", longFlatMap.nameAt(0));
  // Value type: Array<Int64>.
  ASSERT_EQ(Kind::Array, longFlatMap.childAt(0)->kind());
  EXPECT_EQ(
      ScalarKind::Int64,
      longFlatMap.childAt(0)
          ->asArray()
          .elements()
          ->asScalar()
          .scalarDescriptor()
          .scalarKind());
}

TEST(SchemaUtilsTest, projectionDictionaryArray) {
  // dictionaryArrayColumns: ARRAY columns become ArrayWithOffsets.
  auto veloxType = velox::ROW(
      {"id", "tags", "scores"},
      {velox::BIGINT(),
       velox::ARRAY(velox::VARCHAR()),
       velox::ARRAY(velox::INTEGER())});

  std::vector<Subfield> subfields;
  subfields.emplace_back("id");
  subfields.emplace_back("tags");
  subfields.emplace_back("scores");

  ColumnEncodings encodings;
  encodings.dictionaryArrayColumns.insert("tags");

  auto projectedNimbleTypeFromVelox =
      buildProjectedNimbleType(*veloxType, subfields, encodings);
  ASSERT_EQ(Kind::Row, projectedNimbleTypeFromVelox->kind());
  const auto& row = projectedNimbleTypeFromVelox->asRow();
  ASSERT_EQ(3, row.childrenCount());

  // id: scalar.
  EXPECT_EQ("id", row.nameAt(0));
  EXPECT_EQ(Kind::Scalar, row.childAt(0)->kind());

  // tags: ArrayWithOffsets (dictionaryArray encoding).
  EXPECT_EQ("tags", row.nameAt(1));
  ASSERT_EQ(Kind::ArrayWithOffsets, row.childAt(1)->kind());
  const auto& tagsArray = row.childAt(1)->asArrayWithOffsets();
  EXPECT_EQ(Kind::Scalar, tagsArray.elements()->kind());
  EXPECT_EQ(
      ScalarKind::String,
      tagsArray.elements()->asScalar().scalarDescriptor().scalarKind());

  // scores: plain Array (not in dictionaryArrayColumns).
  EXPECT_EQ("scores", row.nameAt(2));
  ASSERT_EQ(Kind::Array, row.childAt(2)->kind());
  const auto& scoresArray = row.childAt(2)->asArray();
  EXPECT_EQ(Kind::Scalar, scoresArray.elements()->kind());
  EXPECT_EQ(
      ScalarKind::Int32,
      scoresArray.elements()->asScalar().scalarDescriptor().scalarKind());
}

TEST(SchemaUtilsTest, projectionDictionaryArrayFails) {
  {
    // The writer accepts only scalar elements.
    const auto veloxType =
        velox::ROW("tags", velox::ARRAY(velox::ARRAY(velox::BIGINT())));
    ColumnEncodings encodings;
    encodings.dictionaryArrayColumns = {"tags"};
    NIMBLE_ASSERT_USER_THROW(
        buildProjectedNimbleType(
            *veloxType, makeSubfields({"tags"}), encodings),
        "ArrayWithOffsets and SlidingWindowArray elements must be scalars");
  }
  {
    // The same holds for the arrays under the keys of a FlatMap.
    const auto veloxType = velox::ROW(
        "features",
        velox::MAP(
            velox::INTEGER(), velox::ARRAY(velox::ARRAY(velox::BIGINT()))));
    ColumnEncodings encodings;
    encodings.dictionaryArrayColumns = {"features"};
    encodings.flatMapColumns = {"features"};
    NIMBLE_ASSERT_USER_THROW(
        buildProjectedNimbleType(
            *veloxType, makeSubfields({"features[1]"}), encodings),
        "ArrayWithOffsets and SlidingWindowArray elements must be scalars");
  }
}

TEST(SchemaUtilsTest, projectionSlidingWindowArray) {
  // slidingWindowArrayColumns: ARRAY columns and the values of FlatMap columns
  // become SlidingWindowArray.
  const auto veloxType = velox::ROW({
      {"events", velox::ARRAY(velox::BIGINT())},
      {"features", velox::MAP(velox::INTEGER(), velox::ARRAY(velox::BIGINT()))},
      {"tags", velox::ARRAY(velox::INTEGER())},
  });
  ColumnEncodings encodings;
  encodings.slidingWindowArrayColumns = {"events", "features"};
  encodings.flatMapColumns = {"features"};

  const auto projected = buildProjectedNimbleType(
      *veloxType,
      makeSubfields({"events", "features[1]", "features[2]", "tags"}),
      encodings);
  const auto& row = projected->asRow();
  ASSERT_EQ(row.childrenCount(), 3);
  ASSERT_EQ(row.childAt(0)->kind(), Kind::SlidingWindowArray);
  EXPECT_EQ(
      row.childAt(0)
          ->asSlidingWindowArray()
          .elements()
          ->asScalar()
          .scalarDescriptor()
          .scalarKind(),
      ScalarKind::Int64);
  const auto& features = row.childAt(1)->asFlatMap();
  ASSERT_EQ(features.childrenCount(), 2);
  EXPECT_EQ(features.childAt(0)->kind(), Kind::SlidingWindowArray);
  EXPECT_EQ(features.childAt(1)->kind(), Kind::SlidingWindowArray);
  // tags: plain Array (not in slidingWindowArrayColumns).
  EXPECT_EQ(row.childAt(2)->kind(), Kind::Array);
}

TEST(SchemaUtilsTest, projectionSlidingWindowArrayFails) {
  {
    // The writer accepts only scalar elements.
    const auto veloxType =
        velox::ROW("windows", velox::ARRAY(velox::ARRAY(velox::BIGINT())));
    ColumnEncodings encodings;
    encodings.slidingWindowArrayColumns = {"windows"};
    NIMBLE_ASSERT_USER_THROW(
        buildProjectedNimbleType(
            *veloxType, makeSubfields({"windows"}), encodings),
        "ArrayWithOffsets and SlidingWindowArray elements must be scalars");
  }
  {
    // The same holds for the arrays under the keys of a FlatMap.
    const auto veloxType = velox::ROW(
        "features",
        velox::MAP(
            velox::INTEGER(), velox::ARRAY(velox::ARRAY(velox::BIGINT()))));
    ColumnEncodings encodings;
    encodings.slidingWindowArrayColumns = {"features"};
    encodings.flatMapColumns = {"features"};
    NIMBLE_ASSERT_USER_THROW(
        buildProjectedNimbleType(
            *veloxType, makeSubfields({"features[1]"}), encodings),
        "ArrayWithOffsets and SlidingWindowArray elements must be scalars");
  }
  {
    // As in WriterOptions, a column must not be in both lists.
    const auto veloxType = velox::ROW("events", velox::ARRAY(velox::BIGINT()));
    ColumnEncodings encodings;
    encodings.slidingWindowArrayColumns = {"events"};
    encodings.dictionaryArrayColumns = {"events"};
    NIMBLE_ASSERT_USER_THROW(
        buildProjectedNimbleType(
            *veloxType, makeSubfields({"events"}), encodings),
        "Column must not be in both dictionaryArrayColumns and "
        "slidingWindowArrayColumns: events");
  }
}

TEST(SchemaUtilsTest, projectionDeduplicatedMap) {
  // deduplicatedMapColumns: MAP columns become SlidingWindowMap.
  auto veloxType = velox::ROW(
      {"id", "dedup_map", "regular_map"},
      {velox::BIGINT(),
       velox::MAP(velox::VARCHAR(), velox::INTEGER()),
       velox::MAP(velox::VARCHAR(), velox::BIGINT())});

  std::vector<Subfield> subfields;
  subfields.emplace_back("id");
  subfields.emplace_back("dedup_map");
  subfields.emplace_back("regular_map");

  ColumnEncodings encodings;
  encodings.deduplicatedMapColumns.insert("dedup_map");

  auto projectedNimbleTypeFromVelox =
      buildProjectedNimbleType(*veloxType, subfields, encodings);
  ASSERT_EQ(Kind::Row, projectedNimbleTypeFromVelox->kind());
  const auto& row = projectedNimbleTypeFromVelox->asRow();
  ASSERT_EQ(3, row.childrenCount());

  // id: scalar.
  EXPECT_EQ("id", row.nameAt(0));
  EXPECT_EQ(Kind::Scalar, row.childAt(0)->kind());

  // dedup_map: SlidingWindowMap (deduplicatedMap encoding).
  EXPECT_EQ("dedup_map", row.nameAt(1));
  ASSERT_EQ(Kind::SlidingWindowMap, row.childAt(1)->kind());
  const auto& dedupMap = row.childAt(1)->asSlidingWindowMap();
  EXPECT_EQ(Kind::Scalar, dedupMap.keys()->kind());
  EXPECT_EQ(
      ScalarKind::String,
      dedupMap.keys()->asScalar().scalarDescriptor().scalarKind());
  EXPECT_EQ(Kind::Scalar, dedupMap.values()->kind());
  EXPECT_EQ(
      ScalarKind::Int32,
      dedupMap.values()->asScalar().scalarDescriptor().scalarKind());

  // regular_map: plain Map (not in deduplicatedMapColumns).
  EXPECT_EQ("regular_map", row.nameAt(2));
  ASSERT_EQ(Kind::Map, row.childAt(2)->kind());
  const auto& regularMap = row.childAt(2)->asMap();
  EXPECT_EQ(
      ScalarKind::String,
      regularMap.keys()->asScalar().scalarDescriptor().scalarKind());
  EXPECT_EQ(
      ScalarKind::Int64,
      regularMap.values()->asScalar().scalarDescriptor().scalarKind());
}

TEST(SchemaUtilsTest, projectionMixedEncodings) {
  // All three encoding types together.
  auto veloxType = velox::ROW(
      {"id", "dict_arr", "dedup_map", "flat_map"},
      {velox::BIGINT(),
       velox::ARRAY(velox::VARCHAR()),
       velox::MAP(velox::VARCHAR(), velox::INTEGER()),
       velox::MAP(velox::INTEGER(), velox::DOUBLE())});

  std::vector<Subfield> subfields;
  subfields.emplace_back("id");
  subfields.emplace_back("dict_arr");
  subfields.emplace_back("dedup_map");
  subfields.emplace_back("flat_map[1]");
  subfields.emplace_back("flat_map[5]");

  ColumnEncodings encodings;
  encodings.dictionaryArrayColumns.insert("dict_arr");
  encodings.deduplicatedMapColumns.insert("dedup_map");
  encodings.flatMapColumns.insert("flat_map");

  auto projectedNimbleTypeFromVelox =
      buildProjectedNimbleType(*veloxType, subfields, encodings);
  ASSERT_EQ(Kind::Row, projectedNimbleTypeFromVelox->kind());
  const auto& row = projectedNimbleTypeFromVelox->asRow();
  ASSERT_EQ(4, row.childrenCount());

  // id: scalar.
  EXPECT_EQ("id", row.nameAt(0));
  EXPECT_EQ(Kind::Scalar, row.childAt(0)->kind());

  // dict_arr: ArrayWithOffsets.
  EXPECT_EQ("dict_arr", row.nameAt(1));
  ASSERT_EQ(Kind::ArrayWithOffsets, row.childAt(1)->kind());

  // dedup_map: SlidingWindowMap.
  EXPECT_EQ("dedup_map", row.nameAt(2));
  ASSERT_EQ(Kind::SlidingWindowMap, row.childAt(2)->kind());

  // flat_map: FlatMap with 2 keys.
  EXPECT_EQ("flat_map", row.nameAt(3));
  ASSERT_EQ(Kind::FlatMap, row.childAt(3)->kind());
  const auto& flatMap = row.childAt(3)->asFlatMap();
  EXPECT_EQ(ScalarKind::Int32, flatMap.keyScalarKind());
  ASSERT_EQ(2, flatMap.childrenCount());
  EXPECT_EQ("1", flatMap.nameAt(0));
  EXPECT_EQ("5", flatMap.nameAt(1));
}

TEST(SchemaUtilsTest, fullFlatMapProjectionFails) {
  auto veloxType = velox::ROW(
      {"user_id", "traits_map"},
      {velox::BIGINT(),
       velox::MAP(velox::INTEGER(), velox::ARRAY(velox::INTEGER()))});

  // Projecting entire FlatMap column without key subscripts should fail.
  std::vector<Subfield> subfields;
  subfields.emplace_back("user_id");
  subfields.emplace_back("traits_map");

  ColumnEncodings encodings;
  encodings.flatMapColumns.insert("traits_map");

  NIMBLE_ASSERT_THROW(
      buildProjectedNimbleType(*veloxType, subfields, encodings),
      "Cannot project entire FlatMap column without key subscripts");
}

TEST(SchemaUtilsTest, projectionOnlyProjectedColumns) {
  // Verify that unprojected columns are excluded from the output.
  auto veloxType = velox::ROW(
      {"col_a", "col_b", "col_c"},
      {velox::INTEGER(), velox::BIGINT(), velox::VARCHAR()});

  std::vector<Subfield> subfields;
  subfields.emplace_back("col_a");
  subfields.emplace_back("col_c");

  auto projectedNimbleTypeFromVelox =
      buildProjectedNimbleType(*veloxType, subfields);
  ASSERT_EQ(Kind::Row, projectedNimbleTypeFromVelox->kind());
  const auto& row = projectedNimbleTypeFromVelox->asRow();
  ASSERT_EQ(2, row.childrenCount());
  EXPECT_EQ("col_a", row.nameAt(0));
  EXPECT_EQ("col_c", row.nameAt(1));
}

TEST(SchemaUtilsTest, projectionDeep) {
  auto veloxType = velox::ROW(
      {"map_col"},
      {velox::MAP(
          velox::VARCHAR(), velox::ROW({"inner"}, {velox::INTEGER()}))});

  // "map_col["key"].inner" — depth 3, projects FlatMap key "key" with only
  // the "inner" field of the value struct.
  std::vector<std::unique_ptr<velox::common::Subfield::PathElement>> path;
  path.push_back(std::make_unique<Subfield::NestedField>("map_col"));
  path.push_back(std::make_unique<Subfield::StringSubscript>("key"));
  path.push_back(std::make_unique<Subfield::NestedField>("inner"));

  std::vector<Subfield> subfields;
  subfields.emplace_back(std::move(path));

  ColumnEncodings encodings;
  encodings.flatMapColumns.insert("map_col");

  auto projectedNimbleTypeFromVelox =
      buildProjectedNimbleType(*veloxType, subfields, encodings);
  ASSERT_EQ(projectedNimbleTypeFromVelox->kind(), Kind::Row);
  const auto& root = projectedNimbleTypeFromVelox->asRow();
  ASSERT_EQ(root.childrenCount(), 1);
  EXPECT_EQ(root.nameAt(0), "map_col");

  // map_col should be a FlatMap with one key "key".
  ASSERT_EQ(root.childAt(0)->kind(), Kind::FlatMap);
  const auto& flatMap = root.childAt(0)->asFlatMap();
  ASSERT_EQ(flatMap.childrenCount(), 1);
  EXPECT_EQ(flatMap.nameAt(0), "key");

  // The value type should be a Row with only the "inner" field.
  ASSERT_EQ(flatMap.childAt(0)->kind(), Kind::Row);
  const auto& valueRow = flatMap.childAt(0)->asRow();
  ASSERT_EQ(valueRow.childrenCount(), 1);
  EXPECT_EQ(valueRow.nameAt(0), "inner");
  EXPECT_EQ(valueRow.childAt(0)->kind(), Kind::Scalar);
}

TEST(SchemaUtilsTest, projectionDeepWithStreamOffsets) {
  // Build nimble schema: root Row with a FlatMap column whose values are
  // Row(inner_a: INT, inner_b: STRING).
  //
  // Schema tree (stream offsets assigned by SchemaBuilder in DFS order):
  //   Row nulls [0]
  //     FlatMap nulls [1]
  //       key1: Row nulls [2]
  //         inner_a: INT [3]
  //         inner_b: STRING [4]
  //       key1 inMap: BOOL [5]
  //       key2: Row nulls [6]
  //         inner_a: INT [7]
  //         inner_b: STRING [8]
  //       key2 inMap: BOOL [9]
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder childAdder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"map_col",
           NIMBLE_FLATMAP(
               String,
               NIMBLE_ROW({
                   {"inner_a", NIMBLE_INTEGER()},
                   {"inner_b", NIMBLE_STRING()},
               }),
               childAdder)},
      }));
  childAdder.addChild("key1");
  childAdder.addChild("key2");
  auto convertedNimbleType =
      SchemaReader::getSchema(schemaBuilder.schemaNodes());

  // Project "map_col["key1"].inner_b" — depth 3: FlatMap key + struct field.
  std::vector<std::unique_ptr<velox::common::Subfield::PathElement>> path;
  path.push_back(std::make_unique<Subfield::NestedField>("map_col"));
  path.push_back(std::make_unique<Subfield::StringSubscript>("key1"));
  path.push_back(std::make_unique<Subfield::NestedField>("inner_b"));

  std::vector<Subfield> subfields;
  subfields.emplace_back(std::move(path));

  // Drive the projection through the same nimble-source API the projectors
  // use: derive projected schema metadata in one pass.
  auto projection =
      buildProjectedNimbleType(convertedNimbleType.get(), subfields);

  // Verify projected schema structure.
  ASSERT_EQ(projection.nimbleType->kind(), Kind::Row);
  const auto& root = projection.nimbleType->asRow();
  ASSERT_EQ(root.childrenCount(), 1);
  EXPECT_EQ(root.nameAt(0), "map_col");

  ASSERT_EQ(root.childAt(0)->kind(), Kind::FlatMap);
  const auto& flatMap = root.childAt(0)->asFlatMap();
  ASSERT_EQ(flatMap.childrenCount(), 1);
  EXPECT_EQ(flatMap.nameAt(0), "key1");

  // Value should be a Row with only "inner_b" (not "inner_a").
  ASSERT_EQ(flatMap.childAt(0)->kind(), Kind::Row);
  const auto& valueRow = flatMap.childAt(0)->asRow();
  ASSERT_EQ(valueRow.childrenCount(), 1);
  EXPECT_EQ(valueRow.nameAt(0), "inner_b");
  EXPECT_EQ(valueRow.childAt(0)->kind(), Kind::Scalar);

  // Verify projected stream offsets enumerate source positions in DFS +
  // FlatMap-alphabetical order. Source offsets here reflect the order the
  // SchemaBuilder allocates them (FlatMap nulls first because the
  // FlatMapTypeBuilder is constructed before the outer Row, value subtrees
  // for each key are built lazily inside addChild):
  //   FlatMap.nulls = 0, outer Row.nulls = 1,
  //   key1.inner_a = 2, key1.inner_b = 3, key1.Row.nulls = 4, key1.inMap = 5,
  //   key2.inner_a = 6, key2.inner_b = 7, key2.Row.nulls = 8, key2.inMap = 9.
  // The walker visits: outer-Row.nulls (1), map_col-FlatMap.nulls (0),
  // key1.Row.nulls (4), key1.inner_b (3), key1.inMap (5).
  EXPECT_EQ(projection.streamOffsets, std::vector<uint32_t>({1, 0, 4, 3, 5}));
  EXPECT_EQ(
      projection.barrierStreams,
      std::vector<bool>({true, true, true, false, false}));
}

TEST(SchemaUtilsTest, projectionKeepsStructSelectedWhole) {
  // A subfield that names a struct selects all of it, so listing fields of the
  // struct as well does not narrow it, in any order and at any depth.
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id", NIMBLE_BIGINT()},
          {"s",
           NIMBLE_ROW({
               {"x", NIMBLE_INTEGER()},
               {"inner",
                NIMBLE_ROW({
                    {"y", NIMBLE_STRING()},
                    {"z", NIMBLE_DOUBLE()},
                })},
           })},
      }));
  const auto schema = SchemaReader::getSchema(schemaBuilder.schemaNodes());
  const auto toSubfields = [](const std::vector<std::string>& paths) {
    std::vector<Subfield> subfields;
    subfields.reserve(paths.size());
    for (const auto& path : paths) {
      subfields.emplace_back(path);
    }
    return subfields;
  };

  struct TestCase {
    std::vector<std::string> subfields;
    // Subfields without the fields of a struct that is selected whole.
    std::vector<std::string> expectedSubfields;

    std::string debugString() const {
      return fmt::format(
          "subfields [{}], expected [{}]",
          fmt::join(subfields, ", "),
          fmt::join(expectedSubfields, ", "));
    }
  };
  const std::vector<TestCase> testCases{
      {{"s", "s.x"}, {"s"}},
      {{"s.x", "s"}, {"s"}},
      {{"s", "s.inner.y"}, {"s"}},
      {{"s.inner.y", "s", "s.x"}, {"s"}},
      {{"s.inner", "s.inner.y", "s.x"}, {"s.inner", "s.x"}},
      {{"s.inner.z", "id", "s.inner"}, {"id", "s.inner"}},
  };
  const auto veloxType = velox::asRowType(convertToVeloxType(*schema));
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.debugString());
    const auto projection =
        buildProjectedNimbleType(schema.get(), toSubfields(testCase.subfields));
    const auto expected = buildProjectedNimbleType(
        schema.get(), toSubfields(testCase.expectedSubfields));
    EXPECT_EQ(
        convertToVeloxType(*projection.nimbleType)->toString(),
        convertToVeloxType(*expected.nimbleType)->toString());
    EXPECT_EQ(projection.streamOffsets, expected.streamOffsets);
    EXPECT_EQ(projection.barrierStreams, expected.barrierStreams);

    // The velox-source overload, which builds the projected schema above,
    // agrees on its own.
    EXPECT_EQ(
        convertToVeloxType(*buildProjectedNimbleType(
                               *veloxType, toSubfields(testCase.subfields)))
            ->toString(),
        convertToVeloxType(
            *buildProjectedNimbleType(
                *veloxType, toSubfields(testCase.expectedSubfields)))
            ->toString());
  }
}

TEST(SchemaUtilsTest, projectionMarksBarrierStreams) {
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder featuresAdder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id", NIMBLE_BIGINT()},
          {"profile",
           NIMBLE_ROW({
               {"age", NIMBLE_INTEGER()},
               {"name", NIMBLE_STRING()},
           })},
          {"features",
           NIMBLE_FLATMAP(
               String,
               NIMBLE_ROW({
                   {"score", NIMBLE_INTEGER()},
                   {"label", NIMBLE_STRING()},
               }),
               featuresAdder)},
      }));
  featuresAdder.addChild("a");
  featuresAdder.addChild("b");
  auto sourceNimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  const auto rowChild = [](const RowType& row,
                           const char* name) -> const Type& {
    return *row.childAt(row.findChild(name).value());
  };
  const auto scalarOffset = [](const Type& type) {
    return type.asScalar().scalarDescriptor().offset();
  };
  struct SourceStreamOffsets {
    uint32_t rootNull;
    uint32_t id;
    uint32_t profileNull;
    uint32_t profileAge;
    uint32_t featuresNull;
    uint32_t featureARowNull;
    uint32_t featureAScore;
    uint32_t featureAInMap;
  };
  const auto sourceOffsets = [&]() {
    const auto& root = sourceNimbleType->asRow();
    const auto& profile = rowChild(root, "profile").asRow();
    const auto& features = rowChild(root, "features").asFlatMap();
    const auto featureAIdx = features.findChild("a").value();
    const auto& featureARow = features.childAt(featureAIdx)->asRow();
    return SourceStreamOffsets{
        root.nullsDescriptor().offset(),
        scalarOffset(rowChild(root, "id")),
        profile.nullsDescriptor().offset(),
        scalarOffset(rowChild(profile, "age")),
        features.nullsDescriptor().offset(),
        featureARow.nullsDescriptor().offset(),
        scalarOffset(rowChild(featureARow, "score")),
        features.inMapDescriptorAt(featureAIdx).offset()};
  }();

  auto project = [&](const std::vector<Subfield>& subfields) {
    return buildProjectedNimbleType(sourceNimbleType.get(), subfields);
  };

  enum class ProjectedShape {
    Scalar,
    RowWithAge,
    FlatMapWithScore,
    FlatMapWithFullRow,
  };
  struct TestCase {
    std::string name;
    std::string subfield;
    ProjectedShape shape;
    std::vector<uint32_t> expectedStreamOffsets;
    std::vector<bool> expectedBarrierStreams;
  };
  const std::vector<TestCase> testCases{
      {"scalar",
       "id",
       ProjectedShape::Scalar,
       {sourceOffsets.rootNull, sourceOffsets.id},
       {true, false}},
      {"nested-row",
       "profile.age",
       ProjectedShape::RowWithAge,
       {sourceOffsets.rootNull,
        sourceOffsets.profileNull,
        sourceOffsets.profileAge},
       {true, true, false}},
      {"flatmap-row-value",
       "features[\"a\"].score",
       ProjectedShape::FlatMapWithScore,
       {sourceOffsets.rootNull,
        sourceOffsets.featuresNull,
        sourceOffsets.featureARowNull,
        sourceOffsets.featureAScore,
        sourceOffsets.featureAInMap},
       {true, true, true, false, false}},
      {"missing-flatmap-row-value",
       "features[\"missing\"]",
       ProjectedShape::FlatMapWithFullRow,
       {sourceOffsets.rootNull,
        sourceOffsets.featuresNull,
        UINT32_MAX,
        UINT32_MAX,
        UINT32_MAX,
        UINT32_MAX},
       {true, true, true, false, false, false}},
  };

  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    std::vector<Subfield> subfields;
    subfields.emplace_back(testCase.subfield);

    auto metadata = project(subfields);

    ASSERT_EQ(metadata.nimbleType->kind(), Kind::Row);
    const auto& projectedRoot = metadata.nimbleType->asRow();
    ASSERT_EQ(projectedRoot.childrenCount(), 1);
    switch (testCase.shape) {
      case ProjectedShape::Scalar:
        EXPECT_EQ(projectedRoot.nameAt(0), "id");
        EXPECT_EQ(projectedRoot.childAt(0)->kind(), Kind::Scalar);
        break;
      case ProjectedShape::RowWithAge: {
        EXPECT_EQ(projectedRoot.nameAt(0), "profile");
        ASSERT_EQ(projectedRoot.childAt(0)->kind(), Kind::Row);
        const auto& projectedProfile = projectedRoot.childAt(0)->asRow();
        ASSERT_EQ(projectedProfile.childrenCount(), 1);
        EXPECT_EQ(projectedProfile.nameAt(0), "age");
        break;
      }
      case ProjectedShape::FlatMapWithScore: {
        EXPECT_EQ(projectedRoot.nameAt(0), "features");
        ASSERT_EQ(projectedRoot.childAt(0)->kind(), Kind::FlatMap);
        const auto& projectedFeatures = projectedRoot.childAt(0)->asFlatMap();
        ASSERT_EQ(projectedFeatures.childrenCount(), 1);
        EXPECT_EQ(projectedFeatures.nameAt(0), "a");
        ASSERT_EQ(projectedFeatures.childAt(0)->kind(), Kind::Row);
        const auto& projectedFeatureA = projectedFeatures.childAt(0)->asRow();
        ASSERT_EQ(projectedFeatureA.childrenCount(), 1);
        EXPECT_EQ(projectedFeatureA.nameAt(0), "score");
        break;
      }
      case ProjectedShape::FlatMapWithFullRow: {
        EXPECT_EQ(projectedRoot.nameAt(0), "features");
        ASSERT_EQ(projectedRoot.childAt(0)->kind(), Kind::FlatMap);
        const auto& projectedFeatures = projectedRoot.childAt(0)->asFlatMap();
        ASSERT_EQ(projectedFeatures.childrenCount(), 1);
        EXPECT_EQ(projectedFeatures.nameAt(0), "missing");
        ASSERT_EQ(projectedFeatures.childAt(0)->kind(), Kind::Row);
        const auto& projectedFeature = projectedFeatures.childAt(0)->asRow();
        ASSERT_EQ(projectedFeature.childrenCount(), 2);
        EXPECT_EQ(projectedFeature.nameAt(0), "score");
        EXPECT_EQ(projectedFeature.nameAt(1), "label");
        break;
      }
    }
    EXPECT_EQ(metadata.streamOffsets, testCase.expectedStreamOffsets);
    EXPECT_EQ(metadata.barrierStreams, testCase.expectedBarrierStreams);
  }
}

TEST(SchemaUtilsTest, projectionMissingFlatMapComplexValueUsesPlaceholders) {
  SchemaBuilder builder;
  auto root = builder.createRowTypeBuilder(1);
  auto flatMap = builder.createFlatMapTypeBuilder(ScalarKind::String);
  auto scalar = builder.createScalarTypeBuilder(ScalarKind::Int64);
  auto timestamp = builder.createTimestampMicroNanoTypeBuilder();
  auto array =
      test::array(builder, builder.createScalarTypeBuilder(ScalarKind::Int32));
  auto mapKey = builder.createScalarTypeBuilder(ScalarKind::String);
  auto mapValue = builder.createScalarTypeBuilder(ScalarKind::Double);
  auto map = test::map(builder, std::move(mapKey), std::move(mapValue));
  auto value = test::row(
      builder,
      {{"scalar", std::move(scalar)},
       {"timestamp", std::move(timestamp)},
       {"array", std::move(array)},
       {"map", std::move(map)}});
  flatMap->addChild("present", std::move(value));
  root->addChild("features", flatMap);
  const auto source = SchemaReader::getSchema(builder.schemaNodes());

  const auto projection = buildProjectedNimbleType(
      source.get(), makeSubfields({"features[\"missing\"]"}));
  std::vector<uint32_t> expectedStreamOffsets(12, UINT32_MAX);
  const auto& sourceRoot = source->asRow();
  const auto& sourceMap = sourceRoot.childAt(0)->asFlatMap();
  expectedStreamOffsets[0] = sourceRoot.nullsDescriptor().offset();
  expectedStreamOffsets[1] = sourceMap.nullsDescriptor().offset();
  EXPECT_EQ(projection.streamOffsets, expectedStreamOffsets);

  std::vector<bool> expectedBarriers(12, false);
  expectedBarriers[0] = true;
  expectedBarriers[1] = true;
  expectedBarriers[2] = true;
  EXPECT_EQ(projection.barrierStreams, expectedBarriers);
}

TEST(SchemaUtilsTest, nestedFlatMapProjectionFails) {
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder featuresAdder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"nested",
           NIMBLE_ROW({
               {"features",
                NIMBLE_FLATMAP(String, NIMBLE_INTEGER(), featuresAdder)},
           })},
      }));
  featuresAdder.addChild("a");
  auto sourceNimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  std::vector<Subfield> subfields;
  subfields.emplace_back("nested");

  NIMBLE_ASSERT_THROW(
      buildProjectedNimbleType(sourceNimbleType.get(), subfields),
      "FlatMap projection is supported only for top-level columns");
}

TEST(SchemaUtilsTest, hybridFlatMapProjectionUsesSchemaGroups) {
  SchemaBuilder schemaBuilder{&schemaPool()};
  auto root = schemaBuilder.createRowTypeBuilder(1);
  auto features = schemaBuilder.createHybridFlatMapTypeBuilder(
      ScalarKind::String, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"configured"};
  features->addGroup(
      0, groupKeys, schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  features->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  root->addChild("features", features);
  const auto schema =
      SchemaReader::getSchema(schemaBuilder.schemaNodes(), &schemaPool());
  std::vector<Subfield> subfields;
  subfields.emplace_back("features");

  const auto projection =
      buildProjectedNimbleType(schema.get(), subfields, &schemaPool());
  const auto& projectedMap =
      projection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(projectedMap.groupCount(), 2);
  EXPECT_EQ(projectedMap.groupAt(0).groupId, 0);
  EXPECT_EQ(projectedMap.groupAt(1).groupId, HybridFlatMap::kDefaultGroupId);

  const auto configuredProjection = buildProjectedNimbleType(
      schema.get(), makeSubfields({"features[\"configured\"]"}), &schemaPool());
  const auto& configuredMap =
      configuredProjection.nimbleType->asRow().childAt(0)->asHybridFlatMap();
  ASSERT_EQ(configuredMap.groupCount(), 1);
  EXPECT_EQ(configuredMap.groupAt(0).groupId, 0);
  EXPECT_EQ(
      configuredMap.groupAt(0).groupKeys,
      (std::vector<std::string>{"configured"}));
  NIMBLE_ASSERT_THROW(
      buildProjectedNimbleType(
          schema.get(), makeSubfields({"features[\"\"]"}), &schemaPool()),
      "Hybrid FlatMap key projection cannot use an empty key");
  NIMBLE_ASSERT_THROW(
      buildProjectedNimbleType(
          schema.get(),
          makeSubfields({"features[\"configured\"].nested"}),
          &schemaPool()),
      "Nested projection inside hybrid FlatMap key 'configured' is not supported");
}

TEST(SchemaUtilsTest, hybridFlatMapProjectionNumbersFollowingColumn) {
  SchemaBuilder schemaBuilder{&schemaPool()};
  auto root = schemaBuilder.createRowTypeBuilder(2);
  auto features = schemaBuilder.createHybridFlatMapTypeBuilder(
      ScalarKind::String, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"configured"};
  features->addGroup(
      0, groupKeys, schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  features->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  root->addChild("features", features);
  root->addChild(
      "id", schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  const auto schema =
      SchemaReader::getSchema(schemaBuilder.schemaNodes(), &schemaPool());
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"configured\"]");
  subfields.emplace_back("id");

  const auto projection =
      buildProjectedNimbleType(schema.get(), subfields, &schemaPool());

  // A projected descriptor offset indexes projection.streamOffsets. The final
  // Hybrid FlatMap shape is built before the following column, so the latter
  // receives the next dense offset.
  const auto& projectedRoot = projection.nimbleType->asRow();
  EXPECT_EQ(
      projectedRoot.childAt(1)->asScalar().scalarDescriptor().offset(),
      projection.streamOffsets.size() - 1);

  // Descriptor offsets must be dense and in walk order, because the reader
  // resolves a decoder by the offset and the blob numbers its slots by
  // position in streamOffsets.
  EXPECT_EQ(projectedRoot.nullsDescriptor().offset(), 0);
  const auto& projectedMap = projectedRoot.childAt(0)->asHybridFlatMap();
  EXPECT_EQ(projectedMap.nullsDescriptor().offset(), 1);
  ASSERT_EQ(projectedMap.groupCount(), 1);
  EXPECT_EQ(
      projectedMap.groupAt(0).valueType->asScalar().scalarDescriptor().offset(),
      2);
  EXPECT_EQ(projectedMap.groupAt(0).keyPresenceDescriptor.offset(), 3);
  EXPECT_EQ(projectedMap.groupAt(0).inMapDescriptor.offset(), 4);
  EXPECT_EQ(projection.streamOffsets.size(), 6);
  EXPECT_EQ(projection.barrierStreams.size(), projection.streamOffsets.size());
}

TEST(SchemaUtilsTest, hybridFlatMapEmptyDefaultNumbersFollowingColumn) {
  SchemaBuilder schemaBuilder{&schemaPool()};
  auto root = schemaBuilder.createRowTypeBuilder(2);
  auto features = schemaBuilder.createHybridFlatMapTypeBuilder(
      ScalarKind::String, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"configured"};
  features->addGroup(0, groupKeys, makeAllKindValueType(schemaBuilder));
  features->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      makeAllKindValueType(schemaBuilder));
  root->addChild("features", features);
  root->addChild(
      "id", schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  const auto schema =
      SchemaReader::getSchema(schemaBuilder.schemaNodes(), &schemaPool());

  const auto projection = buildProjectedNimbleType(
      schema.get(),
      makeSubfields({"features[\"absent\"]", "id"}),
      &schemaPool());

  // The keyless Default group needs one placeholder for each value stream, then
  // one each for key presence and in-map. A wrong count would shift the
  // following column onto another column's source stream.
  constexpr size_t kNumValueStreams{16};
  const auto& sourceRoot = schema->asRow();
  std::vector<uint32_t> expectedStreamOffsets{
      sourceRoot.nullsDescriptor().offset(),
      sourceRoot.childAt(0)->asHybridFlatMap().nullsDescriptor().offset(),
  };
  expectedStreamOffsets.insert(
      expectedStreamOffsets.end(), kNumValueStreams + 2, UINT32_MAX);
  expectedStreamOffsets.push_back(
      sourceRoot.childAt(1)->asScalar().scalarDescriptor().offset());
  EXPECT_EQ(projection.streamOffsets, expectedStreamOffsets);
  EXPECT_EQ(
      projection.streamOffsets.size(),
      schemaNodes(*projection.nimbleType, &schemaPool()).size());

  std::vector<bool> expectedBarriers(expectedStreamOffsets.size(), false);
  expectedBarriers[0] = true;
  expectedBarriers[1] = true;
  expectedBarriers[2] = true;
  // The placeholder offsets and lengths of offset_array and sliding_map are
  // barrier streams.
  expectedBarriers[8] = true;
  expectedBarriers[9] = true;
  expectedBarriers[14] = true;
  expectedBarriers[15] = true;
  expectedBarriers[2 + kNumValueStreams] = true;
  EXPECT_EQ(projection.barrierStreams, expectedBarriers);

  const auto& projectedRoot = projection.nimbleType->asRow();
  const auto& projectedMap = projectedRoot.childAt(0)->asHybridFlatMap();
  ASSERT_EQ(projectedMap.groupCount(), 1);
  EXPECT_EQ(projectedMap.groupAt(0).groupId, HybridFlatMap::kDefaultGroupId);
  EXPECT_THAT(projectedMap.groupAt(0).groupKeys, IsEmpty());
  EXPECT_EQ(
      projectedMap.groupAt(0).inMapDescriptor.offset(),
      2 + kNumValueStreams + 1);
  EXPECT_EQ(
      projectedRoot.childAt(1)->asScalar().scalarDescriptor().offset(),
      expectedStreamOffsets.size() - 1);
}

TEST(SchemaUtilsTest, hybridFlatMapProjectionNumbersFollowingFlatMap) {
  SchemaBuilder schemaBuilder{&schemaPool()};
  auto root = schemaBuilder.createRowTypeBuilder(2);
  auto features = schemaBuilder.createHybridFlatMapTypeBuilder(
      ScalarKind::String, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"configured"};
  features->addGroup(
      0, groupKeys, schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  features->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  root->addChild("features", features);
  auto flatMap = schemaBuilder.createFlatMapTypeBuilder(ScalarKind::String);
  flatMap->addChild(
      "a", schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  flatMap->addChild(
      "b", schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  root->addChild("fm", flatMap);
  const auto schema =
      SchemaReader::getSchema(schemaBuilder.schemaNodes(), &schemaPool());
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"configured\"]");
  subfields.emplace_back("fm[\"a\"]");

  const auto projection =
      buildProjectedNimbleType(schema.get(), subfields, &schemaPool());

  // A FlatMap carries an in-map descriptor per key alongside its nulls stream,
  // so it verifies every following descriptor is allocated after the HFM.
  const auto& projectedFlatMap =
      projection.nimbleType->asRow().childAt(1)->asFlatMap();
  ASSERT_EQ(projectedFlatMap.childrenCount(), 1);
  EXPECT_EQ(projectedFlatMap.nullsDescriptor().offset(), 5);
  EXPECT_EQ(
      projectedFlatMap.childAt(0)->asScalar().scalarDescriptor().offset(), 6);
  EXPECT_EQ(projectedFlatMap.inMapDescriptorAt(0).offset(), 7);
  EXPECT_EQ(projection.streamOffsets.size(), 8);
}

TEST(SchemaUtilsTest, hybridFlatMapProjectionNumbersMultipleHybridColumns) {
  SchemaBuilder schemaBuilder{&schemaPool()};
  auto root = schemaBuilder.createRowTypeBuilder(3);
  const auto addHybrid = [&](std::string_view name,
                             const std::vector<std::string>& groupKeys) {
    auto map = schemaBuilder.createHybridFlatMapTypeBuilder(
        ScalarKind::String, HybridFlatMap::KeyPresenceMode::kBitmap);
    map->addGroup(
        0, groupKeys, schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
    map->addGroup(
        HybridFlatMap::kDefaultGroupId,
        kNoGroupKeys,
        schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
    root->addChild(std::string{name}, map);
  };
  const std::vector<std::string> firstGroupKeys{"first_key"};
  const std::vector<std::string> secondGroupKeys{"second_key"};
  addHybrid("first", firstGroupKeys);
  addHybrid("second", secondGroupKeys);
  root->addChild(
      "id", schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  const auto schema =
      SchemaReader::getSchema(schemaBuilder.schemaNodes(), &schemaPool());
  std::vector<Subfield> subfields;
  subfields.emplace_back("first[\"first_key\"]");
  subfields.emplace_back("second[\"second_key\"]");
  subfields.emplace_back("id");

  const auto projection =
      buildProjectedNimbleType(schema.get(), subfields, &schemaPool());

  // Each selected HFM is built with its final stream count before the next
  // column, so the second HFM and trailing scalar receive cumulative offsets.
  const auto& projectedRoot = projection.nimbleType->asRow();
  EXPECT_EQ(projection.streamOffsets.size(), 10);
  EXPECT_EQ(
      projectedRoot.childAt(1)->asHybridFlatMap().nullsDescriptor().offset(),
      5);
  EXPECT_EQ(
      projectedRoot.childAt(2)->asScalar().scalarDescriptor().offset(), 9);
}

TEST(SchemaUtilsTest, hybridFlatMapProjectionNumbersFollowingNestedRow) {
  SchemaBuilder schemaBuilder{&schemaPool()};
  auto root = schemaBuilder.createRowTypeBuilder(2);
  auto features = schemaBuilder.createHybridFlatMapTypeBuilder(
      ScalarKind::String, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"configured"};
  features->addGroup(
      0, groupKeys, schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  features->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  root->addChild("features", features);
  auto nested = schemaBuilder.createRowTypeBuilder(2);
  nested->addChild(
      "scalar", schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  auto array = schemaBuilder.createArrayTypeBuilder();
  array->setChildren(schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  nested->addChild("array", array);
  root->addChild("nested", nested);
  const auto schema =
      SchemaReader::getSchema(schemaBuilder.schemaNodes(), &schemaPool());
  std::vector<Subfield> subfields;
  subfields.emplace_back("features[\"configured\"]");
  subfields.emplace_back("nested");

  const auto projection =
      buildProjectedNimbleType(schema.get(), subfields, &schemaPool());

  // The following nested subtree is allocated contiguously after the HFM.
  const auto& projectedNested =
      projection.nimbleType->asRow().childAt(1)->asRow();
  EXPECT_EQ(projectedNested.nullsDescriptor().offset(), 5);
  EXPECT_EQ(
      projectedNested.childAt(0)->asScalar().scalarDescriptor().offset(), 6);
  const auto& projectedArray = projectedNested.childAt(1)->asArray();
  EXPECT_EQ(projectedArray.lengthsDescriptor().offset(), 7);
  EXPECT_EQ(
      projectedArray.elements()->asScalar().scalarDescriptor().offset(), 8);
  EXPECT_EQ(projection.streamOffsets.size(), 9);
}

TEST(SchemaUtilsTest, hybridFlatMapProjectionNumbersFollowingArrayWithOffsets) {
  SchemaBuilder schemaBuilder{&schemaPool()};
  auto root = schemaBuilder.createRowTypeBuilder(2);
  auto features = schemaBuilder.createHybridFlatMapTypeBuilder(
      ScalarKind::String, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"configured"};
  features->addGroup(
      0, groupKeys, schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  features->addGroup(
      HybridFlatMap::kDefaultGroupId,
      kNoGroupKeys,
      schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  root->addChild("features", features);
  auto array = schemaBuilder.createArrayWithOffsetsTypeBuilder();
  array->setChildren(schemaBuilder.createScalarTypeBuilder(ScalarKind::Int64));
  root->addChild("array", array);
  const auto schema =
      SchemaReader::getSchema(schemaBuilder.schemaNodes(), &schemaPool());

  const auto projection = buildProjectedNimbleType(
      schema.get(),
      makeSubfields({"features[\"configured\"]", "array"}),
      &schemaPool());

  const auto& projectedArray =
      projection.nimbleType->asRow().childAt(1)->asArrayWithOffsets();
  EXPECT_EQ(projectedArray.offsetsDescriptor().offset(), 5);
  EXPECT_EQ(projectedArray.lengthsDescriptor().offset(), 6);
  EXPECT_EQ(
      projectedArray.elements()->asScalar().scalarDescriptor().offset(), 7);
  EXPECT_EQ(projection.streamOffsets.size(), 8);
}

TEST(SchemaUtilsTest, hybridFlatMapConvertsToVeloxMap) {
  SchemaBuilder builder{&schemaPool()};
  const auto makeValue = [&]() {
    auto array = builder.createArrayTypeBuilder();
    array->setChildren(builder.createScalarTypeBuilder(ScalarKind::String));
    return array;
  };
  auto hybridMap = builder.createHybridFlatMapTypeBuilder(
      ScalarKind::Int32, HybridFlatMap::KeyPresenceMode::kBitmap);
  const std::vector<std::string> groupKeys{"1"};
  hybridMap->addGroup(0, groupKeys, makeValue());
  hybridMap->addGroup(
      HybridFlatMap::kDefaultGroupId, kNoGroupKeys, makeValue());

  const auto schema =
      SchemaReader::getSchema(builder.schemaNodes(), &schemaPool());
  const auto veloxType = convertToVeloxType(*schema);
  ASSERT_EQ(veloxType->kind(), velox::TypeKind::MAP);
  EXPECT_EQ(veloxType->asMap().keyType()->kind(), velox::TypeKind::INTEGER);
  ASSERT_EQ(veloxType->asMap().valueType()->kind(), velox::TypeKind::ARRAY);
  EXPECT_EQ(
      veloxType->asMap().valueType()->asArray().elementType()->kind(),
      velox::TypeKind::VARCHAR);
}

TEST(SchemaUtilsTest, projectionEncodingHintsSlidingWindowMap) {
  // Exercise `deriveColumnEncodings` + `emitOffsets` SlidingWindowMap branch
  // at the buildProjectedNimbleType(const Type*) level. No Projector test
  // serializes a
  // SlidingWindowMap top-level column, so this is the only test that locks
  // the encoding-hint-driven schema shape + per-descriptor offset order.
  //
  // Source schema (offsets assigned by SchemaBuilder in construction order):
  //   id BIGINT = 0
  //   dedup_map.key STRING = 1
  //   dedup_map.value INTEGER = 2
  //   dedup_map.offsetsDesc = 3, dedup_map.lengthsDesc = 4
  //   outer Row.nulls = 5
  SchemaBuilder schemaBuilder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id", NIMBLE_BIGINT()},
          {"dedup_map",
           NIMBLE_SLIDINGWINDOWMAP(NIMBLE_STRING(), NIMBLE_INTEGER())},
      }));
  auto sourceNimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  std::vector<Subfield> subfields;
  subfields.emplace_back("id");
  subfields.emplace_back("dedup_map");

  auto projection = buildProjectedNimbleType(sourceNimbleType.get(), subfields);

  // Verify the SlidingWindowMap encoding is preserved (this is the path
  // through getColumnEncodings → deduplicatedMapColumns → velox-source
  // builder's SlidingWindowMap branch).
  ASSERT_EQ(projection.nimbleType->kind(), Kind::Row);
  const auto& root = projection.nimbleType->asRow();
  ASSERT_EQ(root.childrenCount(), 2);
  EXPECT_EQ(root.nameAt(0), "id");
  EXPECT_EQ(root.childAt(0)->kind(), Kind::Scalar);
  EXPECT_EQ(root.nameAt(1), "dedup_map");
  EXPECT_EQ(root.childAt(1)->kind(), Kind::SlidingWindowMap);

  // Walker visits: outer-Row.nulls (5), id Scalar (0), dedup_map offsets (3),
  // lengths (4), keys (1), values (2). The offsets and lengths of the
  // SlidingWindowMap are barrier streams.
  EXPECT_EQ(
      projection.streamOffsets, std::vector<uint32_t>({5, 0, 3, 4, 1, 2}));
  EXPECT_EQ(
      projection.barrierStreams,
      std::vector<bool>({true, false, true, true, false, false}));
}

TEST(SchemaUtilsTest, projectionEncodingHintsMixed) {
  // Combine all three encoding-bearing top-level Kinds (ArrayWithOffsets,
  // SlidingWindowMap, FlatMap) plus a plain Scalar, with one missing FlatMap
  // key to exercise the UINT32_MAX placeholder path of `emitOffsets`
  // (via `emitPlaceholderOffsets` on a Scalar value template).
  //
  // Source schema offsets (construction order; FlatMap value subtrees are
  // built lazily inside addChild after the outer Row's ctor runs):
  //   id BIGINT = 0
  //   tags.element STRING = 1
  //   tags.offsetsDesc = 2, tags.lengthsDesc = 3
  //   dedup_map.key STRING = 4, dedup_map.value INTEGER = 5
  //   dedup_map.offsetsDesc = 6, dedup_map.lengthsDesc = 7
  //   features.nulls = 8 (FlatMap ctor)
  //   outer Row.nulls = 9 (outer Row ctor)
  //   features["a"].value INTEGER = 10, features["a"].inMap = 11
  //   features["c"].value INTEGER = 12, features["c"].inMap = 13
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder featuresAdder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id", NIMBLE_BIGINT()},
          {"tags", NIMBLE_OFFSETARRAY(NIMBLE_STRING())},
          {"dedup_map",
           NIMBLE_SLIDINGWINDOWMAP(NIMBLE_STRING(), NIMBLE_INTEGER())},
          {"features", NIMBLE_FLATMAP(String, NIMBLE_INTEGER(), featuresAdder)},
      }));
  featuresAdder.addChild("a");
  featuresAdder.addChild("c");
  auto sourceNimbleType = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  std::vector<Subfield> subfields;
  subfields.emplace_back("id");
  subfields.emplace_back("tags");
  subfields.emplace_back("dedup_map");
  subfields.emplace_back("features[\"a\"]");
  subfields.emplace_back("features[\"missing\"]");

  auto projection = buildProjectedNimbleType(sourceNimbleType.get(), subfields);

  // All three encoding-specific Kinds survive the projection.
  ASSERT_EQ(projection.nimbleType->kind(), Kind::Row);
  const auto& root = projection.nimbleType->asRow();
  ASSERT_EQ(root.childrenCount(), 4);
  EXPECT_EQ(root.childAt(0)->kind(), Kind::Scalar);
  EXPECT_EQ(root.childAt(1)->kind(), Kind::ArrayWithOffsets);
  EXPECT_EQ(root.childAt(2)->kind(), Kind::SlidingWindowMap);
  ASSERT_EQ(root.childAt(3)->kind(), Kind::FlatMap);

  // FlatMap children are alphabetical: real "a" then synthetic "missing".
  const auto& flatMap = root.childAt(3)->asFlatMap();
  ASSERT_EQ(flatMap.childrenCount(), 2);
  EXPECT_EQ(flatMap.nameAt(0), "a");
  EXPECT_EQ(flatMap.nameAt(1), "missing");

  // Walker visits, in order:
  //   outer Row.nulls (9), id Scalar (0),
  //   tags offsets (2), lengths (3), element (1),
  //   dedup_map offsets (6), lengths (7), key (4), value (5),
  //   features.nulls (8),
  //     "a" value (10), "a" inMap (11),
  //     "missing" value (UINT32_MAX), "missing" inMap
  //     (UINT32_MAX).
  EXPECT_EQ(
      projection.streamOffsets,
      std::vector<uint32_t>(
          {9, 0, 2, 3, 1, 6, 7, 4, 5, 8, 10, 11, UINT32_MAX, UINT32_MAX}));
  // Barrier streams: the Row and FlatMap nulls, and the offsets and lengths of
  // the ArrayWithOffsets and the SlidingWindowMap.
  EXPECT_EQ(
      projection.barrierStreams,
      std::vector<bool>(
          {true,
           false,
           true,
           true,
           false,
           true,
           true,
           false,
           false,
           true,
           false,
           false,
           false,
           false}));
}

TEST(SchemaUtilsTest, projectionEncodingHintsFlatMapValues) {
  // A writer column in flatMapColumns and dictionaryArrayColumns stores the
  // array of every key as ArrayWithOffsets, and one in flatMapColumns and
  // deduplicatedMapColumns stores the map of every key as SlidingWindowMap.
  // The projection keeps these value kinds for present and missing keys, so
  // its schema has one stream for every projected source stream.
  SchemaBuilder schemaBuilder;
  test::FlatMapChildAdder idListsAdder;
  test::FlatMapChildAdder scoreMapsAdder;
  NIMBLE_SCHEMA(
      schemaBuilder,
      NIMBLE_ROW({
          {"id_lists",
           NIMBLE_FLATMAP(
               Int32, NIMBLE_OFFSETARRAY(NIMBLE_BIGINT()), idListsAdder)},
          {"score_maps",
           NIMBLE_FLATMAP(
               Int32,
               NIMBLE_SLIDINGWINDOWMAP(NIMBLE_INTEGER(), NIMBLE_REAL()),
               scoreMapsAdder)},
      }));
  idListsAdder.addChild("1");
  scoreMapsAdder.addChild("2");
  const auto source = SchemaReader::getSchema(schemaBuilder.schemaNodes());

  const auto projection = buildProjectedNimbleType(
      source.get(),
      makeSubfields({"id_lists[1]", "id_lists[3]", "score_maps[2]"}));

  const auto& root = projection.nimbleType->asRow();
  ASSERT_EQ(root.childrenCount(), 2);
  const auto& idLists = root.childAt(0)->asFlatMap();
  ASSERT_EQ(idLists.childrenCount(), 2);
  EXPECT_EQ(idLists.nameAt(0), "1");
  EXPECT_EQ(idLists.childAt(0)->kind(), Kind::ArrayWithOffsets);
  EXPECT_EQ(idLists.nameAt(1), "3");
  EXPECT_EQ(idLists.childAt(1)->kind(), Kind::ArrayWithOffsets);
  const auto& scoreMaps = root.childAt(1)->asFlatMap();
  ASSERT_EQ(scoreMaps.childrenCount(), 1);
  EXPECT_EQ(scoreMaps.childAt(0)->kind(), Kind::SlidingWindowMap);

  const auto& sourceRoot = source->asRow();
  const auto& sourceIdLists = sourceRoot.childAt(0)->asFlatMap();
  const auto& sourceIdList = sourceIdLists.childAt(0)->asArrayWithOffsets();
  const auto& sourceScoreMaps = sourceRoot.childAt(1)->asFlatMap();
  const auto& sourceScoreMap = sourceScoreMaps.childAt(0)->asSlidingWindowMap();
  EXPECT_THAT(
      projection.streamOffsets,
      ElementsAre(
          sourceRoot.nullsDescriptor().offset(),
          sourceIdLists.nullsDescriptor().offset(),
          sourceIdList.offsetsDescriptor().offset(),
          sourceIdList.lengthsDescriptor().offset(),
          sourceIdList.elements()->asScalar().scalarDescriptor().offset(),
          sourceIdLists.inMapDescriptorAt(0).offset(),
          // Missing key 3: offsets, lengths, elements, and in-map.
          UINT32_MAX,
          UINT32_MAX,
          UINT32_MAX,
          UINT32_MAX,
          sourceScoreMaps.nullsDescriptor().offset(),
          sourceScoreMap.offsetsDescriptor().offset(),
          sourceScoreMap.lengthsDescriptor().offset(),
          sourceScoreMap.keys()->asScalar().scalarDescriptor().offset(),
          sourceScoreMap.values()->asScalar().scalarDescriptor().offset(),
          sourceScoreMaps.inMapDescriptorAt(0).offset()));
  EXPECT_EQ(
      projectionStreamOffsets(*projection.nimbleType, /*stringStreams=*/nullptr)
          .size(),
      projection.streamOffsets.size());
}

TEST(SchemaUtilsTest, projectionEmptySubfieldsFails) {
  auto type = velox::ROW({{"a", velox::BIGINT()}, {"b", velox::VARCHAR()}});
  std::vector<Subfield> subfields;
  NIMBLE_ASSERT_THROW(
      buildProjectedNimbleType(type->asRow(), subfields, {}),
      "projectedSubfields must not be empty");
}
