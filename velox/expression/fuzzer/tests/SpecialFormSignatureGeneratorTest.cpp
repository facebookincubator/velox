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

#include "velox/expression/fuzzer/SpecialFormSignatureGenerator.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/expression/SpecialFormRegistry.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"

namespace facebook::velox::fuzzer::test {
namespace {

class SpecialFormSignatureGeneratorTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    functions::prestosql::registerAllScalarFunctions();
  }
};

// Exposes the fallback table.
class FallbackExposingGenerator : public SpecialFormSignatureGenerator {
 public:
  using SpecialFormSignatureGenerator::getSignatures;
};

// Matches a signature pointer to an expected signature by its string form.
MATCHER(SameSignature, "") {
  return std::get<0>(arg)->toString() == std::get<1>(arg)->toString();
}

TEST_F(SpecialFormSignatureGeneratorTest, prefersFormSignaturesOverTable) {
  const auto* atTimeZone =
      exec::specialFormRegistry().getSpecialForm("at_timezone");
  ASSERT_NE(atTimeZone, nullptr);
  const auto* conjunct = exec::specialFormRegistry().getSpecialForm("and");
  ASSERT_NE(conjunct, nullptr);
  const FallbackExposingGenerator generator;

  FunctionSignatureMap signatureMap;
  generator.appendSpecialForms(signatureMap, "at_timezone,cast,and");

  // 'cast' is registered but reports no signatures.
  EXPECT_THAT(
      signatureMap,
      testing::UnorderedElementsAre(
          testing::Pair(
              "at_timezone",
              testing::Pointwise(SameSignature(), atTimeZone->signatures())),
          testing::Pair(
              "cast",
              testing::Pointwise(
                  SameSignature(), generator.getSignatures().at("cast"))),
          testing::Pair(
              "and",
              testing::Pointwise(SameSignature(), conjunct->signatures()))));
}

TEST_F(SpecialFormSignatureGeneratorTest, unknownFormIsSkipped) {
  FunctionSignatureMap signatureMap;
  SpecialFormSignatureGenerator().appendSpecialForms(
      signatureMap, "and,no_such_form");

  EXPECT_THAT(signatureMap, testing::UnorderedElementsAre(testing::Key("and")));
}

} // namespace
} // namespace facebook::velox::fuzzer::test
