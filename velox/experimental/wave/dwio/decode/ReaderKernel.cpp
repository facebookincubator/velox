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

#include "velox/experimental/wave/dwio/decode/ReaderKernel.h"

#include <fmt/format.h>
#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>
#include <folly/hash/Hash.h>
#include <gflags/gflags.h>
#include <algorithm>
#include <cctype>
#include <fstream>
#include <mutex>
#include <numeric>

#include "velox/common/base/Exceptions.h"
#include "velox/experimental/wave/dwio/decode/DecodeStep.h"

DEFINE_bool(
    wave_print_reader_kernels,
    false,
    "Write the source of each new compiled reader kernel to /tmp");

DEFINE_bool(
    wave_reader_kernel_info,
    false,
    "Append the registers, local memory, shared memory and occupancy of each "
    "new compiled reader kernel and of each of its ops compiled alone to "
    "/tmp/wave_reader_info.txt");

namespace facebook::velox::wave {

namespace {

const char* stepName(DecodeStep step) {
  switch (step) { // NOLINT(clang-diagnostic-switch-enum)
    case DecodeStep::kSelective32:
      return "kSelective32";
    case DecodeStep::kSelective64:
      return "kSelective64";
    case DecodeStep::kSelective32Chunked:
      return "kSelective32Chunked";
    case DecodeStep::kSelective64Chunked:
      return "kSelective64Chunked";
    case DecodeStep::kCompact64:
      return "kCompact64";
    case DecodeStep::kTrivial:
      return "kTrivial";
    case DecodeStep::kDictionaryOnBitpack:
      return "kDictionaryOnBitpack";
    case DecodeStep::kSparseBool:
      return "kSparseBool";
    case DecodeStep::kMainlyConstant:
      return "kMainlyConstant";
    case DecodeStep::kVarint:
      return "kVarint";
    case DecodeStep::kRleTotalLength:
      return "kRleTotalLength";
    case DecodeStep::kRle:
      return "kRle";
    case DecodeStep::kMakeScatterIndices:
      return "kMakeScatterIndices";
    case DecodeStep::kRowCountNoFilter:
      return "kRowCountNoFilter";
    case DecodeStep::kCountBits:
      return "kCountBits";
    case DecodeStep::kNimble:
      return "kNimble";
    case DecodeStep::kNimblePrepare:
      return "kNimblePrepare";
    case DecodeStep::kNested:
      return "kNested";
    case DecodeStep::kExpandLengths:
      return "kExpandLengths";
    case DecodeStep::kStructNullFilter:
      return "kStructNullFilter";
    default:
      VELOX_FAIL(
          "DecodeStep has no compiled reader implementation: {}",
          static_cast<int32_t>(step));
  }
}

const char* filterName(WaveFilterKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case WaveFilterKind::kAlwaysTrue:
      return "kAlwaysTrue";
    case WaveFilterKind::kBigintRange:
      return "kBigintRange";
    case WaveFilterKind::kDictFilter:
      return "kDictFilter";
    case WaveFilterKind::kNull:
      return "kNull";
    case WaveFilterKind::kNotNull:
      return "kNotNull";
    case WaveFilterKind::kFloatRange:
      return "kFloatRange";
    case WaveFilterKind::kDoubleRange:
      return "kDoubleRange";
    case WaveFilterKind::kNegatedBigintRange:
      return "kNegatedBigintRange";
    case WaveFilterKind::kBigintBitmap:
      return "kBigintBitmap";
    case WaveFilterKind::kNegatedBigintBitmap:
      return "kNegatedBigintBitmap";
    case WaveFilterKind::kBigintHash:
      return "kBigintHash";
    case WaveFilterKind::kNegatedBigintHash:
      return "kNegatedBigintHash";
    case WaveFilterKind::kBytesRange:
      return "kBytesRange";
    case WaveFilterKind::kNegatedBytesRange:
      return "kNegatedBytesRange";
    case WaveFilterKind::kBytesValues:
      return "kBytesValues";
    case WaveFilterKind::kNegatedBytesValues:
      return "kNegatedBytesValues";
    default:
      VELOX_FAIL(
          "Filter kind has no compiled reader implementation: {}",
          static_cast<int32_t>(kind));
  }
}

const char* nullModeName(NullMode mode) {
  switch (mode) {
    case NullMode::kDenseNonNull:
      return "kDenseNonNull";
    case NullMode::kSparseNonNull:
      return "kSparseNonNull";
    case NullMode::kDenseNullable:
      return "kDenseNullable";
    case NullMode::kSparseNullable:
      return "kSparseNullable";
  }
  VELOX_UNREACHABLE();
}

const char* dictModeName(DictMode mode) {
  switch (mode) {
    case DictMode::kNone:
      return "kNone";
    case DictMode::kDict:
      return "kDict";
    case DictMode::kDictFilter:
      return "kDictFilter";
    case DictMode::kRecordFilter:
      return "kRecordFilter";
  }
  VELOX_UNREACHABLE();
}

// Maps a type to the integer type of the same width. The decoders move bits,
// so REAL decodes as INTEGER and DOUBLE as BIGINT.
WaveTypeKind integerKind(WaveTypeKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case WaveTypeKind::TINYINT:
    case WaveTypeKind::SMALLINT:
    case WaveTypeKind::INTEGER:
    case WaveTypeKind::BIGINT:
      return kind;
    case WaveTypeKind::REAL:
      return WaveTypeKind::INTEGER;
    case WaveTypeKind::DOUBLE:
      return WaveTypeKind::BIGINT;
    default:
      VELOX_FAIL(
          "Type has no compiled reader implementation: {}",
          static_cast<int32_t>(kind));
  }
}

const char* typeName(WaveTypeKind kind, bool isSigned) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case WaveTypeKind::TINYINT:
      return isSigned ? "int8_t" : "uint8_t";
    case WaveTypeKind::SMALLINT:
      return isSigned ? "int16_t" : "uint16_t";
    case WaveTypeKind::INTEGER:
      return isSigned ? "int32_t" : "uint32_t";
    case WaveTypeKind::BIGINT:
      return isSigned ? "int64_t" : "uint64_t";
    case WaveTypeKind::VARCHAR:
      return "StringView";
    default:
      VELOX_UNREACHABLE();
  }
}

bool isNullable(NullMode mode) {
  return mode == NullMode::kDenseNullable || mode == NullMode::kSparseNullable;
}

struct AccessorRegistry {
  std::vector<std::string> accessors;
  folly::F14FastMap<std::string, int32_t> ids;
};

folly::Synchronized<AccessorRegistry>& accessorRegistry() {
  static folly::Synchronized<AccessorRegistry> registry;
  return registry;
}

// Returns true for the filter kinds that a string column can have.
bool isStringFilter(WaveFilterKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case WaveFilterKind::kAlwaysTrue:
    case WaveFilterKind::kNull:
    case WaveFilterKind::kNotNull:
    case WaveFilterKind::kBytesRange:
    case WaveFilterKind::kNegatedBytesRange:
    case WaveFilterKind::kBytesValues:
    case WaveFilterKind::kNegatedBytesValues:
      return true;
    default:
      return false;
  }
}

void setNimbleSignature(const GpuDecode& op, DecodeSignature& signature) {
  VELOX_CHECK(
      op.nullMode == NullMode::kDenseNonNull ||
          op.nullMode == NullMode::kSparseNonNull,
      "Nimble decode does not support nulls");
  VELOX_CHECK(
      op.filterKind != WaveFilterKind::kDictFilter,
      "Filter kind has no compiled Nimble implementation: {}",
      static_cast<int32_t>(op.filterKind));
  signature.encoding = op.encoding;
  if (op.dataType == WaveTypeKind::VARCHAR ||
      op.dataType == WaveTypeKind::VARBINARY) {
    VELOX_CHECK(
        isStringFilter(op.filterKind),
        "Filter kind has no compiled Nimble implementation for strings: {}",
        static_cast<int32_t>(op.filterKind));
    signature.dataType = WaveTypeKind::VARCHAR;
  } else {
    // Values are decoded as integers of the width of the type. Float filters
    // test the bits as floats.
    signature.dataType = integerKind(op.dataType);
  }
  signature.nullMode = op.nullMode;
  signature.filterKind = op.filterKind;
  if (signature.filterKind != WaveFilterKind::kAlwaysTrue) {
    signature.hasResult = op.result != nullptr;
  }
  signature.variant = op.column().accessorsId;
}

// Chooses the index type and normalizes the dict mode. Only kRecordFilter
// changes the instantiation of a selective op beyond the filter and index
// type.
void setSelectiveSignature(const GpuDecode& op, DecodeSignature& signature) {
  if (op.encoding == DecodeStep::kNimble) {
    setNimbleSignature(op, signature);
    return;
  }
  VELOX_CHECK(
      op.encoding == DecodeStep::kDictionaryOnBitpack,
      "Selective decode only supports kDictionaryOnBitpack encoding: {}",
      static_cast<int32_t>(op.encoding));
  const bool is64 = op.step == DecodeStep::kSelective64;
  signature.encoding = op.encoding;
  signature.dataType = is64 ? WaveTypeKind::BIGINT : WaveTypeKind::INTEGER;
  signature.indexType = signature.dataType;
  signature.nullMode = op.nullMode;
  if (op.dictMode == DictMode::kDictFilter) {
    signature.filterKind = WaveFilterKind::kDictFilter;
    signature.indexType = WaveTypeKind::INTEGER;
  } else if (op.filterKind == WaveFilterKind::kAlwaysTrue) {
    if (is64 && op.dictMode == DictMode::kDict) {
      signature.indexType = WaveTypeKind::INTEGER;
    }
  } else if (op.filterKind == WaveFilterKind::kBigintRange) {
    signature.filterKind = WaveFilterKind::kBigintRange;
    if (op.dictMode == DictMode::kRecordFilter) {
      signature.dictMode = DictMode::kRecordFilter;
    }
  } else {
    VELOX_FAIL(
        "Filter kind has no compiled reader implementation: {}",
        static_cast<int32_t>(op.filterKind));
  }
  // Without a filter all values are written whether or not the op has a
  // result.
  if (signature.filterKind != WaveFilterKind::kAlwaysTrue) {
    signature.hasResult = op.result != nullptr;
  }
}

} // namespace

int32_t accessorListId(const std::string& accessors) {
  auto id = accessorRegistry().withRLock([&](const auto& registry) {
    auto it = registry.ids.find(accessors);
    return it == registry.ids.end() ? -1 : it->second;
  });
  if (id >= 0) {
    return id;
  }
  return accessorRegistry().withWLock([&](auto& registry) {
    auto [it, isNew] =
        registry.ids.emplace(accessors, registry.accessors.size());
    if (isNew) {
      registry.accessors.push_back(accessors);
    }
    return it->second;
  });
}

std::string accessorList(int32_t id) {
  return accessorRegistry().withRLock([&](const auto& registry) {
    VELOX_CHECK_LT(id, registry.accessors.size());
    return registry.accessors[id];
  });
}

DecodeSignature decodeSignature(const GpuDecode& op) {
  DecodeSignature signature;
  signature.step = op.step;
  switch (op.step) { // NOLINT(clang-diagnostic-switch-enum)
    case DecodeStep::kSelective32:
    case DecodeStep::kSelective64:
      setSelectiveSignature(op, signature);
      break;
    case DecodeStep::kSelective32Chunked:
    case DecodeStep::kSelective64Chunked:
      signature.nullMode = isNullable(op.nullMode) ? NullMode::kDenseNullable
                                                   : NullMode::kDenseNonNull;
      break;
    case DecodeStep::kTrivial:
      signature.dataType = integerKind(op.data.trivial.dataType);
      break;
    case DecodeStep::kDictionaryOnBitpack:
      VELOX_CHECK(
          op.data.dictionaryOnBitpack.dataType != WaveTypeKind::REAL &&
              op.data.dictionaryOnBitpack.dataType != WaveTypeKind::DOUBLE,
          "kDictionaryOnBitpack does not support floating point");
      signature.dataType = integerKind(op.data.dictionaryOnBitpack.dataType);
      break;
    case DecodeStep::kMainlyConstant:
      signature.dataType = integerKind(op.data.mainlyConstant.dataType);
      break;
    case DecodeStep::kRle:
      signature.dataType = integerKind(op.data.rle.valueType);
      break;
    case DecodeStep::kVarint:
      VELOX_CHECK(
          op.data.varint.resultType == WaveTypeKind::INTEGER ||
              op.data.varint.resultType == WaveTypeKind::BIGINT,
          "kVarint only supports INTEGER and BIGINT");
      signature.dataType = op.data.varint.resultType;
      break;
    case DecodeStep::kCountBits: {
      auto stride = op.data.countBits.resultStride;
      VELOX_CHECK(
          stride == 256 || stride == 512 || stride == 1024 || stride == 2048,
          "kCountBits stride must be 256, 512, 1024 or 2048: {}",
          stride);
      signature.variant = stride;
      break;
    }
    case DecodeStep::kCompact64:
      // Compacts values of the column type, of any width. Strings are
      // StringViews.
      signature.dataType = op.dataType == WaveTypeKind::VARCHAR ||
              op.dataType == WaveTypeKind::VARBINARY
          ? WaveTypeKind::VARCHAR
          : integerKind(op.dataType);
      break;
    case DecodeStep::kNimblePrepare:
      // The prepare function and its template arguments are in the accessor
      // registry. Only a dictionary and an RLE have a filter, which they test
      // on the alphabet or the run values. The null filters test no values.
      signature.encoding = DecodeStep::kNimble;
      signature.variant = op.data.nimble.column.accessorsId;
      if (op.filterKind != WaveFilterKind::kNull &&
          op.filterKind != WaveFilterKind::kNotNull) {
        signature.filterKind = op.filterKind;
      }
      break;
    case DecodeStep::kStructNullFilter:
      VELOX_CHECK(
          op.filterKind == WaveFilterKind::kNull ||
              op.filterKind == WaveFilterKind::kNotNull,
          "A struct filter must be IS NULL or IS NOT NULL: {}",
          filterName(op.filterKind));
      signature.filterKind = op.filterKind;
      signature.nullMode = op.nullMode == NullMode::kSparseNonNull ||
              op.nullMode == NullMode::kSparseNullable
          ? NullMode::kSparseNonNull
          : NullMode::kDenseNonNull;
      break;
    case DecodeStep::kNested:
    case DecodeStep::kExpandLengths:
    case DecodeStep::kSparseBool:
    case DecodeStep::kRleTotalLength:
    case DecodeStep::kMakeScatterIndices:
    case DecodeStep::kRowCountNoFilter:
      break;
    default:
      VELOX_FAIL(
          "DecodeStep has no compiled reader implementation: {}",
          static_cast<int32_t>(op.step));
  }
  return signature;
}

std::string DecodeSignature::toString() const {
  if (encoding == DecodeStep::kNimble) {
    // The accessor id is process local. The text identifies the kernel.
    DecodeSignature copy = *this;
    copy.variant = 0;
    copy.encoding = DecodeStep::kUnsupported;
    return fmt::format("{}.N[{}]", copy.toString(), accessorList(variant));
  }
  return fmt::format(
      "{}.{}.{}.{}.{}.{}.{}.{}.{}",
      static_cast<int32_t>(step),
      static_cast<int32_t>(encoding),
      static_cast<int32_t>(dataType),
      static_cast<int32_t>(indexType),
      static_cast<int32_t>(filterKind),
      static_cast<int32_t>(nullMode),
      static_cast<int32_t>(dictMode),
      hasResult ? 1 : 0,
      variant);
}

namespace {

const char* filterDescription(WaveFilterKind kind) {
  switch (kind) {
    case WaveFilterKind::kAlwaysTrue:
      return "none, all rows pass";
    case WaveFilterKind::kNotNull:
      return "IS NOT NULL, tests no values";
    case WaveFilterKind::kNull:
      return "IS NULL, tests no values";
    case WaveFilterKind::kBigintRange:
      return "integer range";
    case WaveFilterKind::kNegatedBigintRange:
      return "integer outside of a range (<>, NOT BETWEEN)";
    case WaveFilterKind::kFloatRange:
      return "REAL range, the bits are tested as float";
    case WaveFilterKind::kDoubleRange:
      return "DOUBLE range, the bits are tested as double";
    case WaveFilterKind::kBigintBitmap:
      return "integer IN, bitmap of a small range";
    case WaveFilterKind::kNegatedBigintBitmap:
      return "integer NOT IN, bitmap of a small range";
    case WaveFilterKind::kBigintHash:
      return "integer IN, open addressing hash table";
    case WaveFilterKind::kNegatedBigintHash:
      return "integer NOT IN, open addressing hash table";
    case WaveFilterKind::kBytesRange:
      return "string range, compares with the bounds";
    case WaveFilterKind::kNegatedBytesRange:
      return "string outside of a range, compares with the bounds";
    case WaveFilterKind::kBytesValues:
      return "string IN, string hash set";
    case WaveFilterKind::kNegatedBytesValues:
      return "string NOT IN, string hash set";
    case WaveFilterKind::kDictFilter:
      return "bitmap of passing dictionary indices";
  }
  return "unknown";
}

// Names of Nimble accessors and what they read.
constexpr std::pair<const char*, const char*> kAccessorLegend[] = {
    {"NNullable", "nulls, then the values of the non-null rows"},
    {"NDict", "dictionary: indices, then the alphabet"},
    {"NRle", "run lengths and run values"},
    {"NMainlyConstantString", "common string with exceptions"},
    {"NMainlyConstant", "common value with exceptions"},
    {"NConstantString", "one string"},
    {"NConstant", "one value"},
    {"NString", "lengths and string bytes"},
    {"NFbw", "fixed bit width or trivial"},
    {"NVarint", "varint"},
    {"NSimdFor", "SIMD frame of reference bit packing"},
    {"NBlockBits", "block bit packing"},
    {"NBoolTrivial", "bools, a bit each"},
    {"NBoolConstant", "the same bool for all rows"},
    {"NSparseBool", "positions of the rows with the rare bool"},
    {"NBoolRle", "runs of alternating bools"},
    {"NDelta", "Delta or DeltaBlock, values made by a prepare op"},
};

// What each prepare function makes.
constexpr std::pair<const char*, const char*> kPrepareLegend[] = {
    {"prepareLengths",
     "Makes the element offsets and null flags of a stream of array or map "
     "lengths."},
    {"prepareArrayOffsets",
     "Makes the element starts, ends and null flags of the rows of an array "
     "with offsets from the element starts of its distinct arrays."},
    {"prepareStructNulls",
     "Makes the rank bitmap of the non-null rows of a struct."},
    {"prepareStringOffsets",
     "Makes the offsets of the strings of a Trivial string node from their "
     "lengths."},
    {"prepareRunEnds", "Makes the last row of each run of an RLE node."},
    {"prepareVarintOffsets",
     "Makes the offset of each value of a Varint node."},
    {"prepareRunFilter",
     "Makes the last row of each run of an RLE node and tests the filter on "
     "the value of each run."},
    {"prepareDelta",
     "Makes the value of each row of a Delta node from its restatements and "
     "deltas."},
    {"prepareDeltaBlock",
     "Makes the value of each row of a DeltaBlock node from the base of each "
     "block and the deltas."},
    {"prepareAlphabet",
     "Tests the filter on the alphabet of a Dictionary node and makes a bit "
     "per passing entry."},
};

// Splits the text of a prepare op into the function and the template
// arguments after the block size.
std::pair<std::string, std::string> prepareParts(int32_t accessorsId) {
  auto text = accessorList(accessorsId);
  const auto comma = text.find(", ");
  if (comma == std::string::npos) {
    return {std::move(text), ""};
  }
  return {text.substr(0, comma), text.substr(comma + 2)};
}

// Returns a line per accessor in 'accessors' with what it reads.
std::vector<std::string> accessorLegend(const std::string& accessors) {
  folly::F14FastSet<std::string> names;
  std::string name;
  for (const char c : accessors + " ") {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
      name.push_back(c);
    } else if (!name.empty()) {
      names.insert(std::move(name));
      name.clear();
    }
  }
  std::vector<std::string> lines;
  for (const auto& [accessor, meaning] : kAccessorLegend) {
    if (names.contains(accessor)) {
      lines.push_back(fmt::format("  {}: {}", accessor, meaning));
    }
  }
  return lines;
}

} // namespace

std::vector<std::string> DecodeSignature::describe() const {
  std::vector<std::string> lines;
  switch (step) { // NOLINT(clang-diagnostic-switch-enum)
    case DecodeStep::kSelective32:
    case DecodeStep::kSelective64:
      if (encoding == DecodeStep::kNimble) {
        const auto accessors = accessorList(variant);
        lines.push_back(
            fmt::format(
                "Decodes a Nimble column of {}.", typeName(dataType, true)));
        lines.push_back(
            fmt::format("Filter: {}.", filterDescription(filterKind)));
        if (filterKind != WaveFilterKind::kAlwaysTrue) {
          lines.emplace_back(
              hasResult ? "Writes the values of the passing rows."
                        : "Filter only, writes no values.");
        }
        lines.emplace_back(
            nullMode == NullMode::kSparseNonNull
                ? "Rows: the rows that passed the filters of earlier columns."
                : "Rows: all rows of the TB.");
        lines.push_back(fmt::format("Encoding: {}", accessors));
        for (auto& line : accessorLegend(accessors)) {
          lines.push_back(std::move(line));
        }
      } else {
        lines.push_back(
            fmt::format(
                "Decodes {} values of {}, filter: {}, dictionary mode {}.",
                stepName(encoding),
                typeName(dataType, true),
                filterDescription(filterKind),
                dictModeName(dictMode)));
      }
      break;
    case DecodeStep::kNimblePrepare: {
      const auto [function, arguments] = prepareParts(variant);
      if (function == "prepareRankBitmap") {
        lines.emplace_back(
            arguments.starts_with("true")
                ? "Makes the rank bitmap of the non-null rows of a Nullable "
                  "node."
                : "Makes the rank bitmap of the rows with other values of a "
                  "MainlyConstant node.");
      }
      for (const auto& [name, meaning] : kPrepareLegend) {
        if (function == name) {
          lines.emplace_back(meaning);
        }
      }
      if (filterKind != WaveFilterKind::kAlwaysTrue) {
        lines.push_back(
            fmt::format("Filter: {}.", filterDescription(filterKind)));
      }
      if (!arguments.empty()) {
        lines.push_back(fmt::format("Template arguments: {}", arguments));
        for (auto& line : accessorLegend(arguments)) {
          lines.push_back(std::move(line));
        }
      }
      break;
    }
    case DecodeStep::kStructNullFilter:
      lines.push_back(
          fmt::format(
              "Filter: struct {}, tested on the nulls of the struct and of "
              "the structs that enclose it.",
              filterKind == WaveFilterKind::kNull ? "IS NULL" : "IS NOT NULL"));
      lines.emplace_back(
          nullMode == NullMode::kSparseNonNull
              ? "Rows: the rows that passed the filters of earlier columns."
              : "Rows: all rows of the TB.");
      break;
    case DecodeStep::kCompact64:
      lines.push_back(
          fmt::format(
              "Compacts {} values to the rows that passed a later filter.",
              typeName(dataType, true)));
      break;
    case DecodeStep::kCountBits:
      lines.push_back(fmt::format("Counts set bits per {} rows.", variant));
      break;
    default:
      lines.push_back(fmt::format("Runs {}.", stepName(step)));
      break;
  }
  return lines;
}

std::string DecodeSignature::call(int32_t blockSize) const {
  switch (step) { // NOLINT(clang-diagnostic-switch-enum)
    case DecodeStep::kSelective32:
    case DecodeStep::kSelective64:
      if (encoding == DecodeStep::kNimble) {
        return fmt::format(
            "{{ using namespace detail; "
            "decodeColumn<NimbleFormat, {}, {}, WaveFilterKind::{}, {}, {}, "
            "{}>(&op); }}",
            typeName(dataType, true),
            blockSize,
            filterName(filterKind),
            hasResult ? "true" : "false",
            nullMode == NullMode::kSparseNonNull ? "true" : "false",
            accessorList(variant));
      }
      return fmt::format(
          "detail::decodeSelective<{}, {}, DecodeStep::{}, WaveFilterKind::{}, "
          "{}, {}, NullMode::{}, DictMode::{}>(&op);",
          typeName(dataType, true),
          blockSize,
          stepName(encoding),
          filterName(filterKind),
          hasResult ? "true" : "false",
          typeName(indexType, true),
          nullModeName(nullMode),
          dictModeName(dictMode));
    case DecodeStep::kSelective32Chunked:
    case DecodeStep::kSelective64Chunked:
      return fmt::format(
          "detail::selectiveFilterChunked<{}, {}, {}>(&op);",
          step == DecodeStep::kSelective32Chunked ? "int32_t" : "int64_t",
          blockSize,
          isNullable(nullMode) ? "true" : "false");
    case DecodeStep::kCompact64:
      return fmt::format(
          "detail::compactValues<{}, {}>(&op);",
          typeName(dataType, true),
          blockSize);
    case DecodeStep::kCountBits:
      return fmt::format("detail::countBits<{}, {}>(op);", blockSize, variant);
    case DecodeStep::kTrivial:
      return fmt::format(
          "detail::decodeTrivial<{}>(op.data.trivial);",
          typeName(dataType, false));
    case DecodeStep::kDictionaryOnBitpack:
      return fmt::format(
          "detail::decodeDictionaryOnBitpack<{}>(op.data.dictionaryOnBitpack);",
          typeName(dataType, true));
    case DecodeStep::kSparseBool:
      return "detail::decodeSparseBool(op.data.sparseBool);";
    case DecodeStep::kNimblePrepare: {
      const auto [function, arguments] = prepareParts(variant);
      auto templateArguments = fmt::format("{}", blockSize);
      if (filterKind != WaveFilterKind::kAlwaysTrue) {
        templateArguments +=
            fmt::format(", WaveFilterKind::{}", filterName(filterKind));
      }
      if (!arguments.empty()) {
        templateArguments += ", " + arguments;
      }
      return fmt::format(
          "{{ using namespace detail; {}<{}>(&op); }}",
          function,
          templateArguments);
    }
    case DecodeStep::kNested:
      return fmt::format("detail::nestedRows<{}>(&op);", blockSize);
    case DecodeStep::kStructNullFilter:
      return fmt::format(
          "detail::filterStructNulls<{}, WaveFilterKind::{}, {}>(&op);",
          blockSize,
          filterName(filterKind),
          nullMode == NullMode::kSparseNonNull ? "true" : "false");
    case DecodeStep::kExpandLengths:
      return fmt::format("detail::expandLengths<{}>(&op);", blockSize);
    case DecodeStep::kMainlyConstant:
      return fmt::format(
          "detail::decodeMainlyConstant<{}, {}>(op.data.mainlyConstant);",
          blockSize,
          typeName(dataType, false));
    case DecodeStep::kVarint:
      return fmt::format(
          "detail::decodeVarintOp<{}, {}>(op.data.varint);",
          blockSize,
          typeName(dataType, false));
    case DecodeStep::kRleTotalLength:
      return fmt::format(
          "detail::rleTotalLength<{}>(op.data.rleTotalLength);", blockSize);
    case DecodeStep::kRle:
      return fmt::format(
          "detail::decodeRle<{}, {}>(op.data.rle);",
          blockSize,
          typeName(dataType, false));
    case DecodeStep::kMakeScatterIndices:
      return fmt::format(
          "detail::makeScatterIndices<{}>(op.data.makeScatterIndices);",
          blockSize);
    case DecodeStep::kRowCountNoFilter:
      return fmt::format(
          "detail::setRowCountNoFilter<{}>(op.data.rowCountNoFilter);",
          blockSize);
    default:
      VELOX_UNREACHABLE();
  }
}

std::string ReaderKernelKey::toString() const {
  std::string result = fmt::format("wave_reader:{}", blockSize);
  for (const auto& signature : signatures) {
    result += ":";
    result += signature.toString();
  }
  return result;
}

int32_t ReaderKernelKey::opcode(const DecodeSignature& signature) const {
  auto it = std::lower_bound(signatures.begin(), signatures.end(), signature);
  VELOX_CHECK(it != signatures.end() && *it == signature);
  return static_cast<int32_t>(it - signatures.begin());
}

int32_t ReaderKernelKey::sharedMemorySize() const {
  int32_t size{0};
  for (const auto& signature : signatures) {
    size = std::max(size, decodeSharedMemorySize(signature.step, blockSize));
  }
  // Allow aligning at 16.
  return size > 0 ? size + 15 : 0;
}

namespace {

struct DecodeSignatureHasher {
  size_t operator()(const DecodeSignature& signature) const {
    return folly::hash::hash_combine(
        signature.step,
        signature.encoding,
        signature.dataType,
        signature.indexType,
        signature.filterKind,
        signature.nullMode,
        signature.dictMode,
        signature.hasResult,
        signature.variant);
  }
};

} // namespace

ReaderKernelKey makeReaderKernelKey(
    const std::vector<GpuDecode*>& ops,
    int32_t blockSize) {
  ReaderKernelKey key;
  key.blockSize = blockSize;
  // There are thousands of ops and a few distinct signatures.
  folly::F14FastMap<DecodeSignature, int32_t, DecodeSignatureHasher> distinct;
  std::vector<int32_t> opDistinct;
  opDistinct.reserve(ops.size());
  for (const auto* op : ops) {
    auto [it, isNew] = distinct.try_emplace(
        decodeSignature(*op), static_cast<int32_t>(distinct.size()));
    if (isNew) {
      key.signatures.push_back(it->first);
    }
    opDistinct.push_back(it->second);
  }
  VELOX_CHECK_LE(
      key.signatures.size(),
      256,
      "Too many distinct decode ops in one reader kernel");
  std::vector<int32_t> order(key.signatures.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int32_t left, int32_t right) {
    return key.signatures[left] < key.signatures[right];
  });
  std::vector<int32_t> opcodes(order.size());
  std::vector<DecodeSignature> sorted;
  sorted.reserve(order.size());
  for (auto i = 0; i < order.size(); ++i) {
    opcodes[order[i]] = i;
    sorted.push_back(key.signatures[order[i]]);
  }
  key.signatures = std::move(sorted);
  for (auto i = 0; i < ops.size(); ++i) {
    ops[i]->opcode = opcodes[opDistinct[i]];
  }
  return key;
}

namespace {

std::string readerOpText(const ReaderKernelKey& key) {
  std::string text =
      "__device__ __forceinline__ void readerOp(GpuDecode& op) {\n";
  if (key.signatures.size() == 1) {
    for (const auto& line : key.signatures[0].describe()) {
      text += fmt::format("  // {}\n", line);
    }
    text += fmt::format("  {}\n}}\n\n", key.signatures[0].call(key.blockSize));
    return text;
  }
  text += "  switch (op.opcode) {\n";
  for (auto i = 0; i < key.signatures.size(); ++i) {
    for (const auto& line : key.signatures[i].describe()) {
      text += fmt::format("    // {}\n", line);
    }
    text += fmt::format(
        "    case {}:\n      {}\n      break;\n",
        i,
        key.signatures[i].call(key.blockSize));
  }
  text += "  }\n}\n\n";
  return text;
}

// waveReader runs the ops of the TB's program from GpuDecodeParams. The
// parameter is __grid_constant__ so that taking its address does not copy it
// to local memory. Inline ops are therefore read only.
// waveReaderSingle runs one op per TB, copied to shared memory with space for
// 'temp' after it.
constexpr const char* kReaderEntries = R"(
__global__ void __launch_bounds__({0}) waveReader(__grid_constant__ const GpuDecodeParams inlineParams) {{
  __shared__ const GpuDecodeParams* params;
  __shared__ int32_t programStart;
  __shared__ int32_t programEnd;
  __shared__ GpuDecode* ops;
  if (threadIdx.x == 0) {{
    params = inlineParams.external ? inlineParams.external : &inlineParams;
    programStart = blockIdx.x == 0 ? 0 : params->ends[blockIdx.x - 1];
    programEnd = params->ends[blockIdx.x];
    ops = const_cast<GpuDecode*>(reinterpret_cast<const GpuDecode*>(&params->ends[0] + roundUp(gridDim.x, 4)));
  }}
  __syncthreads();
  for (auto i = programStart; i < programEnd; ++i) {{
    readerOp(ops[i]);
  }}
  __syncthreads();
}}

__global__ void __launch_bounds__({0}) waveReaderSingle(GpuDecode* plan) {{
  constexpr int32_t kOpSize = 1 + sizeof(GpuDecode) / 8;
  __shared__ int64_t shared[kOpSize + 8];
  if (threadIdx.x == 0) {{
    auto op = reinterpret_cast<int64_t*>(&plan[blockIdx.x]);
    for (auto i = 0; i < kOpSize; ++i) {{
      shared[i] = op[i];
    }}
    reinterpret_cast<GpuDecode*>(&shared)->temp =
        reinterpret_cast<int32_t*>(&shared[kOpSize]);
  }}
  __syncthreads();
  readerOp(*reinterpret_cast<GpuDecode*>(&shared));
  __syncthreads();
}}
)";

folly::Synchronized<folly::F14FastSet<std::string>>& requestedKeys() {
  static folly::Synchronized<folly::F14FastSet<std::string>> keys;
  return keys;
}

} // namespace

KernelSpec readerKernelSpec(const ReaderKernelKey& key) {
  KernelSpec spec;
  spec.code =
      "#include \"velox/experimental/wave/dwio/decode/NimbleOps.cuh\"\n"
      "\nnamespace facebook::velox::wave {\n\n" +
      readerOpText(key) + fmt::format(kReaderEntries, key.blockSize) +
      "\n} // namespace facebook::velox::wave\n";
  spec.entryPoints = {
      "facebook::velox::wave::waveReader",
      "facebook::velox::wave::waveReaderSingle"};
  spec.filePath = fmt::format(
      "/tmp/wave_reader_{}.cu", std::hash<std::string>{}(key.toString()));
  return spec;
}

namespace {

std::unique_ptr<CompiledKernel> compileReaderKernel(
    const ReaderKernelKey& key,
    const std::string& keyString) {
  return CompiledKernel::getKernel(
      keyString, [key]() { return readerKernelSpec(key); });
}

// Returns the resources of entry 'entry' of 'kernel' and the blocks per SM of
// a launch of 'key'. Waits for the compilation.
std::string resourceText(
    CompiledKernel& kernel,
    ReaderEntry entry,
    const ReaderKernelKey& key) {
  const auto index = static_cast<int32_t>(entry);
  const auto info = kernel.info(index);
  const auto dynamicShared = key.sharedMemorySize();
  return fmt::format(
      "regs={} local={} staticShared={} dynamicShared={} blocksPerSM={} "
      "compileMs={}",
      info.numRegs,
      info.localMemory,
      info.sharedMemory,
      dynamicShared,
      kernel.occupancy(index, key.blockSize, dynamicShared),
      info.compileMs);
}

// Ops compiled alone for their resources.
folly::Synchronized<folly::F14FastSet<std::string>>& measuredOps() {
  static folly::Synchronized<folly::F14FastSet<std::string>> ops;
  return ops;
}

// Appends the resources of 'kernel' for 'key' and of each op of 'key' that was
// not measured before, compiled alone, to /tmp/wave_reader_info.txt. Local
// memory is spills and stack.
void recordKernelInfo(
    const ReaderKernelKey& key,
    const std::string& keyString,
    CompiledKernel& kernel) {
  std::string text = fmt::format(
      "kernel {} ops={}\n  waveReader: {}\n  waveReaderSingle: {}\n",
      std::hash<std::string>{}(keyString),
      key.signatures.size(),
      resourceText(kernel, ReaderEntry::kPrograms, key),
      resourceText(kernel, ReaderEntry::kSingle, key));
  for (const auto& signature : key.signatures) {
    const auto call = signature.call(key.blockSize);
    if (!measuredOps().wlock()->insert(call).second) {
      continue;
    }
    ReaderKernelKey single;
    single.blockSize = key.blockSize;
    single.signatures = {signature};
    const auto singleString = single.toString();
    auto singleKernel = compileReaderKernel(single, singleString);
    text += fmt::format(
        "  op: {} {}\n",
        resourceText(*singleKernel, ReaderEntry::kPrograms, single),
        call);
  }
  static std::mutex mutex;
  std::lock_guard<std::mutex> l(mutex);
  std::ofstream out("/tmp/wave_reader_info.txt", std::ios_base::app);
  out << text;
}

} // namespace

ReaderKernel getReaderKernel(const ReaderKernelKey& key) {
  auto keyString = key.toString();
  const bool isNew = requestedKeys().wlock()->insert(keyString).second;
  if (isNew && FLAGS_wave_print_reader_kernels) {
    auto spec = readerKernelSpec(key);
    std::ofstream out(spec.filePath, std::ios_base::out | std::ios_base::trunc);
    out << "// " << keyString << "\n" << spec.code;
  }
  auto kernel = compileReaderKernel(key, keyString);
  if (isNew && FLAGS_wave_reader_kernel_info) {
    recordKernelInfo(key, keyString, *kernel);
  }
  return {std::move(kernel), isNew};
}

} // namespace facebook::velox::wave
