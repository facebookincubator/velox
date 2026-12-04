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
#include "velox/functions/sparksql/coercion/SparkCoercions.h"

namespace facebook::velox::functions::sparksql {

namespace {

// Builds a rule set from two chains per source type, each in order of
// preference: widening targets, then non-widening targets. Costs follow the
// order. Non-widening costs start at kNonWideningCost, above any sum of
// widening costs, so overload resolution picks a signature that the
// arguments widen to over one that needs a non-widening rule, as Spark widens
// both sides of a comparison or arithmetic.
class RuleSet {
 public:
  static constexpr int32_t kNonWideningCost = 1'000;

  RuleSet& add(
      const TypePtr& from,
      const std::vector<TypePtr>& widening,
      const std::vector<TypePtr>& nonWidening) {
    int32_t cost = 0;
    for (const auto& to : widening) {
      rules_.push_back({from, to, ++cost, /*widening=*/true});
    }
    cost = kNonWideningCost;
    for (const auto& to : nonWidening) {
      rules_.push_back({from, to, ++cost, /*widening=*/false});
    }
    return *this;
  }

  const std::vector<CoercionEntry>& rules() const {
    return rules_;
  }

 private:
  std::vector<CoercionEntry> rules_;
};

// Spark's TypeCoercion (legacy) and AnsiTypeCoercion. A string unifies with
// another type to VARCHAR in legacy mode and to that type in ANSI mode, so
// casts between VARCHAR and other types are widening in one direction or the
// other.
std::vector<CoercionEntry> sparkRules(bool ansi) {
  // Casts of an atomic type to VARCHAR: widening in legacy mode.
  const std::vector<TypePtr> toVarchar{VARCHAR()};
  const std::vector<TypePtr> none;
  const auto& legacyToVarchar = ansi ? none : toVarchar;
  const auto& ansiToVarchar = ansi ? toVarchar : none;

  const auto concat = [](std::vector<TypePtr> types,
                         const std::vector<TypePtr>& more) {
    types.insert(types.end(), more.begin(), more.end());
    return types;
  };

  RuleSet rules;
  rules
      .add(
          TINYINT(),
          concat(
              {SMALLINT(),
               INTEGER(),
               BIGINT(),
               DECIMAL(3, 0),
               REAL(),
               DOUBLE()},
              legacyToVarchar),
          ansiToVarchar)
      .add(
          SMALLINT(),
          concat(
              {INTEGER(), BIGINT(), DECIMAL(5, 0), REAL(), DOUBLE()},
              legacyToVarchar),
          concat({TINYINT()}, ansiToVarchar))
      .add(
          INTEGER(),
          concat({BIGINT(), DECIMAL(10, 0), REAL(), DOUBLE()}, legacyToVarchar),
          concat({SMALLINT(), TINYINT()}, ansiToVarchar))
      .add(
          BIGINT(),
          concat({DECIMAL(20, 0), REAL(), DOUBLE()}, legacyToVarchar),
          concat({INTEGER(), SMALLINT(), TINYINT()}, ansiToVarchar))
      .add(
          REAL(),
          concat({DOUBLE()}, legacyToVarchar),
          concat({BIGINT(), INTEGER(), SMALLINT(), TINYINT()}, ansiToVarchar))
      .add(
          DOUBLE(),
          legacyToVarchar,
          concat(
              {REAL(), BIGINT(), INTEGER(), SMALLINT(), TINYINT()},
              ansiToVarchar))
      .add(
          DECIMAL(1, 0),
          concat({DOUBLE()}, legacyToVarchar),
          concat(
              {REAL(), BIGINT(), INTEGER(), SMALLINT(), TINYINT()},
              ansiToVarchar))
      .add(DATE(), concat({TIMESTAMP()}, legacyToVarchar), ansiToVarchar)
      .add(TIMESTAMP(), legacyToVarchar, concat({DATE()}, ansiToVarchar))
      .add(BOOLEAN(), {}, {VARCHAR()})
      .add(VARBINARY(), {}, {VARCHAR()});

  if (ansi) {
    rules.add(
        VARCHAR(),
        {BIGINT(), DOUBLE(), DATE(), TIMESTAMP(), BOOLEAN(), VARBINARY()},
        {INTEGER(), SMALLINT(), TINYINT(), REAL()});
  } else {
    // A function that takes any numeric type gets DOUBLE, as in Spark.
    rules.add(
        VARCHAR(),
        {},
        {DOUBLE(),
         BIGINT(),
         INTEGER(),
         SMALLINT(),
         TINYINT(),
         REAL(),
         DATE(),
         TIMESTAMP(),
         VARBINARY()});
  }

  rules.add(
      UNKNOWN(),
      {TINYINT(),
       BOOLEAN(),
       SMALLINT(),
       INTEGER(),
       BIGINT(),
       DECIMAL(1, 0),
       REAL(),
       DOUBLE(),
       VARCHAR(),
       VARBINARY(),
       DATE(),
       TIMESTAMP()},
      {});
  return rules.rules();
}

} // namespace

const TypeCoercer& typeCoercer(bool ansiEnabled) {
  static const TypeCoercer legacy{sparkRules(/*ansi=*/false)};
  static const TypeCoercer ansi{sparkRules(/*ansi=*/true)};
  return ansiEnabled ? ansi : legacy;
}

} // namespace facebook::velox::functions::sparksql
