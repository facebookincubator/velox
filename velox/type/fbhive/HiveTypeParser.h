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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "velox/type/Type.h"

namespace facebook::velox::type::fbhive {

// TODO : Find out what to do with these types
// NUMERIC, INTERVAL, VARCHAR
enum class TokenType {
  Boolean,
  Byte,
  Short,
  Integer,
  Date,
  Long,
  Float,
  Double,
  String,
  Binary,
  // TimestampWithTimeZone must precede Timestamp: the tokenizer matches
  // keywords by prefix in this declaration order, so "timestamp" would
  // otherwise greedily match the first 9 characters of "timestamp with local
  // time zone" and leave the rest unconsumed. Same ordering requirement as
  // TimeMicroUtc/Time below.
  TimestampWithTimeZone,
  Timestamp,
  Opaque,
  List,
  Map,
  Struct,
  StartSubType,
  EndSubType,
  Colon,
  Comma,
  Number,
  Identifier,
  EndOfStream,
  Decimal,
  // TimeMicroUtc must precede Time so the longer keyword is matched first
  // by the prefix-iteration tokenizer (the same trick used for Timestamp
  // vs Time).
  TimeMicroUtc,
  Time,
  LeftRoundBracket,
  RightRoundBracket,
  // "void" is the Hive/Presto serialization of the Iceberg V3 unknown type.
  Void,
  MaxTokenType
};

struct TokenMetadata {
  TokenType tokenType;
  velox::TypeKind typeKind;
  std::vector<std::string> tokenString;
  bool isPrimitiveType;

  TokenMetadata(
      TokenType typ,
      velox::TypeKind kind,
      std::vector<std::string>&& ts,
      bool ip)
      : tokenType(typ),
        typeKind(kind),
        tokenString(std::move(ts)),
        isPrimitiveType(ip) {}
};

struct Token {
  TokenMetadata* metadata;
  std::string_view value;

  TokenType tokenType() const;

  velox::TypeKind typeKind() const;

  bool isPrimitiveType() const;

  bool isValidType() const;

  bool isEOS() const;

  bool isOpaqueType() const;
};

struct TokenAndRemaining : public Token {
  std::string_view remaining;
};

struct Result {
  TypePtr type;
};

struct ResultList {
  std::vector<TypePtr> typelist;
  std::vector<std::string> names;
};

class HiveTypeParser {
 public:
  HiveTypeParser();

  TypePtr parse(std::string_view input);

 private:
  int8_t makeTokenId(TokenType tokenType) const;

  Result parseType();

  ResultList parseTypeList(bool hasFieldNames);

  TokenType lookAhead() const;

  Token eatToken(TokenType tokenType, bool ignorePredefined = false);

  Token nextToken(bool ignorePredefined = false);

  TokenAndRemaining nextToken(
      std::string_view sv,
      bool ignorePredefined = false) const;

  TokenAndRemaining makeExtendedToken(
      TokenMetadata* tokenMetadata,
      std::string_view sv,
      size_t len) const;

  template <TokenType KIND, velox::TypeKind TYPEKIND>
  void setupMetadata(const char* tok = "") {
    setupMetadata<KIND, TYPEKIND>(std::vector<std::string>{std::string{tok}});
  }

  template <TokenType KIND, velox::TypeKind TYPEKIND>
  void setupMetadata(std::vector<std::string>&& tokens) {
    static constexpr bool isPrimitive =
        velox::TypeTraits<TYPEKIND>::isPrimitiveType;
    metadata_[makeTokenId(KIND)] = std::make_unique<TokenMetadata>(
        KIND, TYPEKIND, std::move(tokens), isPrimitive);
  }

  TokenMetadata* getMetadata(TokenType type) const;

  std::vector<std::unique_ptr<TokenMetadata>> metadata_;
  std::string_view remaining_;
};

} // namespace facebook::velox::type::fbhive
