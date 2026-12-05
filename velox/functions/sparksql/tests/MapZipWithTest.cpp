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

#include "velox/common/testutil/OptionalEmpty.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

using namespace facebook::velox::test;

class MapZipWithTest : public SparkFunctionBaseTest {
 protected:
  // Adds the two values of each key, taking 0 for a missing value.
  static constexpr std::string_view kZip =
      "map_zip_with(c0, c1, (k, v1, v2) -> add(coalesce(v1, 0), coalesce(v2, 0)))";

  // Asserts the keys and the values of the map that 'expression' returns,
  // which list the entries in the order of the map.
  void assertKeysAndValues(
      std::string_view expression,
      const RowVectorPtr& data,
      const VectorPtr& expectedKeys,
      const VectorPtr& expectedValues) {
    assertEqualVectors(
        expectedKeys, evaluate(fmt::format("map_keys({})", expression), data));
    assertEqualVectors(
        expectedValues,
        evaluate(fmt::format("map_values({})", expression), data));
  }
};

// The result lists the keys of the first map in their order, then the keys
// only in the second map in their order.
TEST_F(MapZipWithTest, keyOrder) {
  {
    SCOPED_TRACE("Flat keys");
    // makeMapVectorFromJson does not keep the key order.
    auto data = makeRowVector({
        makeNullableMapVector<int64_t, int64_t>({
            {{{3, 30}, {1, 10}}},
            common::testutil::optionalEmpty,
            {{{5, 50}, {4, 40}}},
            std::nullopt,
            {{{6, 60}}},
        }),
        makeNullableMapVector<int64_t, int64_t>({
            {{{2, 200}, {1, 100}, {0, 0}}},
            {{{2, 200}, {1, 100}}},
            common::testutil::optionalEmpty,
            {{{1, 100}}},
            std::nullopt,
        }),
    });
    auto expectedKeys = makeArrayVectorFromJson<int64_t>({
        "[3, 1, 2, 0]",
        "[2, 1]",
        "[5, 4]",
        "null",
        "null",
    });
    assertKeysAndValues(
        kZip,
        data,
        expectedKeys,
        makeArrayVectorFromJson<int64_t>({
            "[30, 110, 200, 0]",
            "[200, 100]",
            "[50, 40]",
            "null",
            "null",
        }));

    // Takes a result as the first input. A map marked as having sorted keys is
    // not sorted again, so the result must not be marked.
    assertKeysAndValues(
        kZip,
        makeRowVector({evaluate(std::string(kZip), data), data->childAt(1)}),
        expectedKeys,
        makeArrayVectorFromJson<int64_t>({
            "[30, 210, 400, 0]",
            "[400, 200]",
            "[50, 40]",
            "null",
            "null",
        }));
  }

  {
    SCOPED_TRACE("Dictionary-encoded keys");
    auto data = makeRowVector({
        makeMapVector(
            {0},
            wrapInDictionary(
                makeIndices({1, 0}), makeFlatVector<int64_t>({1, 3})),
            makeFlatVector<int64_t>({30, 10})),
        makeMapVector(
            {0},
            wrapInDictionary(
                makeIndices({1, 0}), makeFlatVector<int64_t>({1, 2})),
            makeFlatVector<int64_t>({200, 100})),
    });
    assertKeysAndValues(
        kZip,
        data,
        makeArrayVectorFromJson<int64_t>({"[3, 1, 2]"}),
        makeArrayVectorFromJson<int64_t>({"[30, 110, 200]"}));
  }

  {
    SCOPED_TRACE("Dictionary-encoded maps");
    auto data = makeRowVector({
        wrapInDictionary(
            makeIndices({1, 0}),
            makeMapVector<int64_t, int64_t>({
                {{3, 30}, {1, 10}},
                {{5, 50}, {4, 40}},
            })),
        wrapInDictionary(
            makeIndices({1, 0}),
            makeMapVector<int64_t, int64_t>({
                {{2, 200}, {1, 100}},
                {{6, 600}, {5, 500}},
            })),
    });
    assertKeysAndValues(
        kZip,
        data,
        makeArrayVectorFromJson<int64_t>({"[5, 4, 6]", "[3, 1, 2]"}),
        makeArrayVectorFromJson<int64_t>({"[550, 40, 600]", "[30, 110, 200]"}));
  }

  {
    SCOPED_TRACE("Conditional");
    // Zips the maps only in the rows where c2 is true.
    auto data = makeRowVector({
        makeMapVector<int64_t, int64_t>({
            {{3, 30}, {1, 10}},
            {{5, 50}, {4, 40}},
            {{8, 80}, {7, 70}},
            {{9, 90}},
        }),
        makeMapVector<int64_t, int64_t>({
            {{2, 200}, {1, 100}},
            {{6, 600}, {5, 500}},
            {{0, 0}},
            {{9, 900}, {8, 800}},
        }),
        makeFlatVector<bool>({false, true, false, true}),
    });
    assertKeysAndValues(
        fmt::format("if(c2, {}, c0)", kZip),
        data,
        makeArrayVectorFromJson<int64_t>({
            "[3, 1]",
            "[5, 4, 6]",
            "[8, 7]",
            "[9, 8]",
        }),
        makeArrayVectorFromJson<int64_t>({
            "[30, 10]",
            "[550, 40, 600]",
            "[80, 70]",
            "[990, 800]",
        }));
  }
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
