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
#include "velox/connectors/paimon/PaimonThetaSketch.h"

#include <folly/container/F14Set.h>
#include <folly/io/Cursor.h>
#include <folly/io/IOBuf.h>
#include <folly/lang/Bits.h>
#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/ByteStream.h"

namespace facebook::velox::connector::paimon {
namespace {

// Theta of a sketch that keeps every hash, Java's Long.MAX_VALUE. Hashes are
// positive longs, and a sketch keeps those below its theta.
constexpr int64_t kMaxTheta{std::numeric_limits<int64_t>::max()};
// Log2 of the nominal entries of Paimon's union, DataSketches' default 4,096.
constexpr int kLgNominalEntries{12};
constexpr size_t kNominalEntries{1 << kLgNominalEntries};
// Log2 of the hash table size the union starts with,
// ThetaUtil.startingSubMultiple(kLgNominalEntries + 1, kLgResizeFactor, 5).
constexpr int kStartingLgTableSize{7};
// Log2 of DataSketches' default resize factor X8.
constexpr int kLgResizeFactor{3};
// Seed hash of DataSketches' default seed 9001, which Paimon uses.
constexpr uint16_t kDefaultSeedHash{0x93cc};

// The preamble of a serialized sketch, Java's theta PreambleUtil.
constexpr size_t kPreLongsByte{0};
constexpr size_t kSerialVersionByte{1};
constexpr size_t kFamilyByte{2};
// Compressed sketches, of serialization version 4, keep the bits of an entry
// and the bytes of their number of entries where version 3 keeps the log2
// numbers of nominal entries and of hash table slots.
constexpr size_t kEntryBitsByte{3};
constexpr size_t kNumEntriesBytesByte{4};
constexpr size_t kLgTableSizeByte{4};
constexpr size_t kFlagsByte{5};
constexpr size_t kSeedHashShort{6};
// The second preamble long keeps the int number of entries and the float
// sampling probability p, and the third the theta long. The hashes follow.
constexpr uint8_t kPreLongsMask{0x3f};
constexpr uint8_t kSerialVersion{3};
constexpr uint8_t kAlphaFamily{1};
constexpr uint8_t kCompactFamily{3};
constexpr uint8_t kUnionFamily{4};
constexpr uint8_t kReadOnlyFlag{1 << 1};
constexpr uint8_t kEmptyFlag{1 << 2};
constexpr uint8_t kCompactFlag{1 << 3};
constexpr uint8_t kOrderedFlag{1 << 4};
constexpr uint8_t kSingleItemFlag{1 << 5};

// The first 8 bytes of a serialized sketch, whose fields sit at the k*Byte
// and k*Short offsets.
using Preamble = std::array<uint8_t, 8>;

int preambleLongs(const Preamble& preamble) {
  return preamble[kPreLongsByte] & kPreLongsMask;
}

// Family.idToFamily(family).toString(), which fails for an id of no family.
std::string_view familyName(uint8_t family) {
  static constexpr std::array<std::string_view, 19> kNames{
      "",
      "ALPHA",
      "QUICKSELECT",
      "COMPACT",
      "UNION",
      "INTERSECTION",
      "ANOTB",
      "HLL",
      "QUANTILES",
      "TUPLE",
      "FREQUENCY",
      "RESERVOIR",
      "RESERVOIR_UNION",
      "VAROPT",
      "VAROPT_UNION",
      "KLL",
      "CPC",
      "REQ",
      "COUNTMIN",
  };
  VELOX_USER_CHECK_NE(
      family, 0, "Possible Corruption: Illegal Family ID: {}", family);
  VELOX_USER_CHECK_LT(
      family,
      kNames.size(),
      "Possible Corruption: Illegal Family ID: {}",
      family);
  return kNames[family];
}

void checkSeedHash(const Preamble& preamble) {
  const auto seedHash = folly::Endian::little(
      folly::loadUnaligned<uint16_t>(preamble.data() + kSeedHashShort));
  VELOX_USER_CHECK_EQ(
      seedHash,
      kDefaultSeedHash,
      "Incompatible Seed Hashes. {:x}, {:x}",
      kDefaultSeedHash,
      seedHash);
}

// ForwardCompatibility.validateInputSize, which checks the sizes of sketches
// of serialization versions 1 and 2.
void checkSize(int64_t numBytes, std::string_view sketch) {
  VELOX_USER_CHECK_LE(
      numBytes,
      static_cast<int64_t>(sketch.size()),
      "Input Memory or byte[] size is too small: Required Bytes: {}, "
      "bytesIn: {}",
      numBytes,
      sketch.size());
}

// SingleItemSketch.otherCheckForSingleItem of a sketch of serialization
// version 3 and one preamble long: flags that say read-only, compact and
// ordered mark a sketch of one hash even without the single-item flag, which
// early writers left out.
bool isSingleItem(uint8_t family, uint8_t flags) {
  constexpr uint8_t kSingleItemFlags{
      kReadOnlyFlag | kCompactFlag | kOrderedFlag};
  return (family == kCompactFamily && (flags & 0x1f) == kSingleItemFlags) ||
      (flags & kSingleItemFlag) != 0;
}

// CompactSketch.heapifyV4 of the 'numEntries' hashes of a compressed sketch
// in 'bytes'. A compressed sketch keeps the differences of its ascending
// hashes, the first one from 0, in 'entryBits' bits each as BitPacking writes
// them: most significant bit first, from the high bit of a byte down. Java
// unpacks blocks of 8, whose differences take 1 to 63 bits, and then the rest
// one by one.
std::vector<int64_t> decodeCompressedHashes(
    std::string_view bytes,
    int32_t numEntries,
    int entryBits) {
  if (numEntries == 0) {
    return {};
  }
  VELOX_USER_CHECK_NE(entryBits, 0, "wrong number of bits {}", entryBits);
  VELOX_USER_CHECK(
      numEntries < 8 || entryBits <= 63, "wrong number of bits {}", entryBits);
  const uint64_t numBits = static_cast<uint64_t>(numEntries) * entryBits;
  VELOX_USER_CHECK_LE(
      (numBits + 7) / 8, bytes.size(), "Truncated theta sketch");
  std::vector<int64_t> hashes;
  hashes.reserve(numEntries);
  uint64_t hash{0};
  uint64_t bitOffset{0};
  for (int32_t i = 0; i < numEntries; ++i) {
    // Java's long shifts drop the high bits of a difference of more than 64
    // bits.
    uint64_t difference{0};
    for (int numRemainingBits = entryBits; numRemainingBits > 0;) {
      const auto byte = static_cast<uint8_t>(bytes[bitOffset / 8]);
      const int numAvailableBits = 8 - static_cast<int>(bitOffset % 8);
      const int numChunkBits = std::min(numAvailableBits, numRemainingBits);
      difference = (difference << numChunkBits) |
          ((byte >> (numAvailableBits - numChunkBits)) &
           ((1u << numChunkBits) - 1));
      numRemainingBits -= numChunkBits;
      bitOffset += numChunkBits;
    }
    hash += difference;
    hashes.push_back(static_cast<int64_t>(hash));
  }
  return hashes;
}

// Java's theta UnionImpl as Paimon builds it, with 4,096 nominal entries, the
// default seed, p = 1 and resize factor X8. Its HeapQuickSelectSketch gadget
// keeps the hashes below its theta in a hash table that grows 8 times up to
// 2^13 slots and, once 15/16 full at that size, rebuilds to its 4,096
// smallest hashes, the next one becoming its theta. Where a hash sits in the
// table changes neither the rebuilds nor the result, so a set stands in for
// the table.
class ThetaUnion {
 public:
  // UnionImpl.union(Memory) of a serialized sketch.
  void update(std::string_view sketch);

  // UnionImpl.getResult(), serialized as CompactSketch.toByteArray() does.
  std::string result() const;

 private:
  // The updates of a sketch by serialization version take its 'preamble' and
  // 'stream' over its bytes, past the preamble.

  // ForwardCompatibility.heapify1to3, then UnionImpl.union(Sketch).
  void updateVersion1(
      std::string_view sketch,
      const Preamble& preamble,
      ByteInputStream& stream);

  // ForwardCompatibility.heapify2to3, then UnionImpl.union(Sketch).
  void updateVersion2(
      std::string_view sketch,
      const Preamble& preamble,
      ByteInputStream& stream);

  // UnionImpl.processVer3.
  void updateVersion3(const Preamble& preamble, ByteInputStream& stream);

  // CompactSketch.heapifyV4, then UnionImpl.union(Sketch).
  void updateVersion4(
      std::string_view sketch,
      const Preamble& preamble,
      ByteInputStream& stream);

  // The part of heapify1to3 and heapify2to3 that reads the hashes of a sketch
  // of 'preLongs' preamble longs, then UnionImpl.union(Sketch).
  void updateHeapified(
      std::string_view sketch,
      int preLongs,
      ByteInputStream& stream);

  // UnionImpl.union(Sketch) of a sketch with 'theta' and 'numEntries'
  // ascending hashes, which 'nextHash' returns in order.
  template <typename NextHash>
  void updateOrdered(int64_t theta, int32_t numEntries, NextHash nextHash);

  // HeapQuickSelectSketch.hashUpdate of a hash.
  void insert(int64_t hash);

  // Most hashes the gadget table keeps before it grows or rebuilds,
  // HeapQuickSelectSketch.setHashTableThreshold.
  size_t capacity() const {
    const double fraction =
        lgTableSize_ <= kLgNominalEntries ? 0.5 : 15.0 / 16.0;
    return static_cast<size_t>(fraction * (1 << lgTableSize_));
  }

  int lgTableSize_{kStartingLgTableSize};
  int64_t gadgetTheta_{kMaxTheta};
  int64_t unionTheta_{kMaxTheta};
  folly::F14FastSet<int64_t> hashes_;
};

void ThetaUnion::update(std::string_view sketch) {
  // Shorter images are empty sketches or garbage, which Java skips.
  if (sketch.size() < 16) {
    return;
  }
  // ByteRange takes a mutable buffer, which the stream only reads.
  BufferInputStream stream({ByteRange{
      const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(sketch.data())),
      static_cast<int64_t>(sketch.size()),
      0}});
  Preamble preamble;
  stream.readBytes(preamble.data(), preamble.size());
  const auto serialVersion = preamble[kSerialVersionByte];
  switch (serialVersion) {
    case 1:
      updateVersion1(sketch, preamble, stream);
      break;
    case 2:
      updateVersion2(sketch, preamble, stream);
      break;
    case 3:
      updateVersion3(preamble, stream);
      break;
    case 4:
      updateVersion4(sketch, preamble, stream);
      break;
    default:
      VELOX_USER_FAIL("SerVer is unknown: {}", serialVersion);
  }
}

template <typename NextHash>
void ThetaUnion::updateOrdered(
    int64_t theta,
    int32_t numEntries,
    NextHash nextHash) {
  unionTheta_ = std::min({unionTheta_, theta, gadgetTheta_});
  for (int32_t i = 0; i < numEntries; ++i) {
    const int64_t hash = nextHash();
    // Hashes ascend, so none of the rest is below theta.
    if (hash >= unionTheta_) {
      break;
    }
    insert(hash);
  }
  unionTheta_ = std::min(unionTheta_, gadgetTheta_);
}

// Sketches of serialization version 1 have no seed hash.
void ThetaUnion::updateVersion1(
    std::string_view sketch,
    const Preamble& preamble,
    ByteInputStream& stream) {
  const auto preLongs = preambleLongs(preamble);
  VELOX_USER_CHECK_EQ(
      preLongs, 3, "PreLongs must be 3 for SerVer 1: {}", preLongs);
  const auto family = preamble[kFamilyByte];
  VELOX_USER_CHECK_GE(
      family,
      kAlphaFamily,
      "Family ID (Sketch Type) must be 1 to 3: {}",
      family);
  VELOX_USER_CHECK_LE(
      family,
      kCompactFamily,
      "Family ID (Sketch Type) must be 1 to 3: {}",
      family);
  // Java takes an image of no hash for an empty sketch.
  if (sketch.size() <= 24) {
    return;
  }
  updateHeapified(sketch, preLongs, stream);
}

void ThetaUnion::updateVersion2(
    std::string_view sketch,
    const Preamble& preamble,
    ByteInputStream& stream) {
  checkSeedHash(preamble);
  const auto family = preamble[kFamilyByte];
  VELOX_USER_CHECK_GE(
      family, kAlphaFamily, "Family (Sketch Type) must be 1 to 4: {}", family);
  VELOX_USER_CHECK_LE(
      family, kUnionFamily, "Family (Sketch Type) must be 1 to 4: {}", family);
  const auto preLongs = preambleLongs(preamble);
  // A preamble of one long is an empty sketch.
  if (preLongs == 1) {
    return;
  }
  VELOX_USER_CHECK(
      preLongs == 2 || preLongs == 3,
      "PreLongs must be 1,2, or 3: {}",
      preLongs);
  checkSize(preLongs * 8, sketch);
  updateHeapified(sketch, preLongs, stream);
}

// A sketch of no hash and theta 1 is empty, and a sketch of one hash and
// theta 1 a SingleItemSketch, which union(Sketch) gives the gadget alone. The
// fields after the preamble end where the hashes start.
void ThetaUnion::updateHeapified(
    std::string_view sketch,
    int preLongs,
    ByteInputStream& stream) {
  const auto numEntries = stream.read<int32_t>();
  // The sampling probability p.
  stream.skip(sizeof(float));
  const int64_t theta = preLongs == 3 ? stream.read<int64_t>() : kMaxTheta;
  if (numEntries == 0 && theta == kMaxTheta) {
    return;
  }
  checkSize((int64_t{numEntries} + preLongs) * 8, sketch);
  const auto nextHash = [&]() { return stream.read<int64_t>(); };
  if (numEntries == 1 && theta == kMaxTheta) {
    insert(nextHash());
    return;
  }
  // Java fails to allocate the array of the hashes.
  VELOX_USER_CHECK_GE(
      numEntries,
      0,
      "Negative number of entries in a theta sketch: {}",
      numEntries);
  updateOrdered(theta, numEntries, nextHash);
}

void ThetaUnion::updateVersion3(
    const Preamble& preamble,
    ByteInputStream& stream) {
  const auto family = preamble[kFamilyByte];
  VELOX_USER_CHECK_GE(
      family,
      kAlphaFamily,
      "Family must be Alpha, QuickSelect, or Compact: {}",
      familyName(family));
  VELOX_USER_CHECK_LE(
      family,
      kCompactFamily,
      "Family must be Alpha, QuickSelect, or Compact: {}",
      familyName(family));
  const auto preLongs = preambleLongs(preamble);
  const auto flags = preamble[kFlagsByte];
  if (preLongs == 1) {
    if (isSingleItem(family, flags)) {
      insert(stream.read<int64_t>());
    }
    return;
  }
  checkSeedHash(preamble);
  const auto numEntries = stream.read<int32_t>();
  // The sampling probability p.
  stream.skip(sizeof(float));
  int64_t theta{kMaxTheta};
  if (preLongs == 2) {
    if (numEntries == 0) {
      return;
    }
  } else {
    theta = stream.read<int64_t>();
  }
  // The hashes start after the preamble longs, which Java reads only as far
  // as it takes hashes.
  auto nextHash = [&, offset = int64_t{preLongs} * 8]() mutable {
    stream.seekp(offset);
    offset += 8;
    return stream.read<int64_t>();
  };
  if ((flags & kOrderedFlag) != 0) {
    updateOrdered(theta, numEntries, nextHash);
    return;
  }
  // Unordered compact sketches list their hashes, and update sketches
  // serialize their hash table, empty slots included. Java counts the slots
  // with an int shift, which takes the shift modulo 32.
  int32_t numSlots{numEntries};
  if ((flags & kCompactFlag) == 0) {
    const auto lgTableSize = preamble[kLgTableSizeByte];
    numSlots = static_cast<int32_t>(uint32_t{1} << (lgTableSize % 32));
  }
  unionTheta_ = std::min({unionTheta_, theta, gadgetTheta_});
  for (int32_t i = 0; i < numSlots; ++i) {
    const auto hash = nextHash();
    if (hash <= 0 || hash >= unionTheta_) {
      continue;
    }
    insert(hash);
  }
  unionTheta_ = std::min(unionTheta_, gadgetTheta_);
}

void ThetaUnion::updateVersion4(
    std::string_view sketch,
    const Preamble& preamble,
    ByteInputStream& stream) {
  checkSeedHash(preamble);
  const auto family = preamble[kFamilyByte];
  VELOX_USER_CHECK_EQ(
      family,
      kCompactFamily,
      "Corrupted: {} is not Compact!",
      familyName(family));
  int64_t theta{kMaxTheta};
  if (preambleLongs(preamble) > 1) {
    theta = stream.read<int64_t>();
  }
  // Java ORs the bytes of the number of entries into an int, with shifts
  // modulo 32.
  const auto numEntriesBytes = preamble[kNumEntriesBytesByte];
  uint32_t numEntries{0};
  for (int i = 0; i < numEntriesBytes; ++i) {
    numEntries |= uint32_t{stream.read<uint8_t>()} << (i * 8 % 32);
  }
  const auto signedNumEntries = static_cast<int32_t>(numEntries);
  // Java fails to allocate the array of the hashes.
  VELOX_USER_CHECK_GE(
      signedNumEntries,
      0,
      "Negative number of entries in a theta sketch: {}",
      signedNumEntries);
  const auto hashes = decodeCompressedHashes(
      sketch.substr(static_cast<size_t>(stream.tellp())),
      signedNumEntries,
      preamble[kEntryBitsByte]);
  if ((preamble[kFlagsByte] & kEmptyFlag) != 0) {
    VELOX_USER_CHECK(
        hashes.empty(), "Illegal State: Empty=true and Current Count != 0.");
    return;
  }
  updateOrdered(theta, signedNumEntries, [it = hashes.begin()]() mutable {
    return *it++;
  });
}

void ThetaUnion::insert(int64_t hash) {
  VELOX_USER_CHECK_GE(
      hash, 0, "Data Corruption: hash was negative: Hash: {}", hash);
  if (hash == 0 || hash >= gadgetTheta_) {
    return;
  }
  if (!hashes_.insert(hash).second || hashes_.size() <= capacity()) {
    return;
  }
  if (lgTableSize_ <= kLgNominalEntries) {
    lgTableSize_ =
        std::min(lgTableSize_ + kLgResizeFactor, kLgNominalEntries + 1);
    return;
  }
  // HeapQuickSelectSketch.quickSelectAndRebuild.
  std::vector<int64_t> hashes(hashes_.begin(), hashes_.end());
  std::nth_element(
      hashes.begin(), hashes.begin() + kNominalEntries, hashes.end());
  gadgetTheta_ = hashes[kNominalEntries];
  hashes_.clear();
  hashes_.insert(hashes.begin(), hashes.begin() + kNominalEntries);
}

// CompactSketch.toByteArray of a sketch of 'preLongs' preamble longs and the
// ascending 'hashes' below 'theta'. A compact sketch keeps 0 for the log2
// sizes of its nominal entries and of its hash table.
std::string toCompactSketch(
    uint8_t preLongs,
    uint8_t flags,
    uint16_t seedHash,
    int64_t theta,
    const std::vector<int64_t>& hashes) {
  std::string bytes(8 * (preLongs + hashes.size()), '\0');
  folly::IOBuf buffer(folly::IOBuf::WRAP_BUFFER, bytes.data(), bytes.size());
  folly::io::RWPrivateCursor cursor(&buffer);
  cursor.write(preLongs);
  cursor.write(kSerialVersion);
  cursor.write(kCompactFamily);
  cursor.write<uint16_t>(0);
  cursor.write(flags);
  cursor.writeLE(seedHash);
  if (preLongs > 1) {
    cursor.writeLE(static_cast<int32_t>(hashes.size()));
    // The sampling probability p, 1 for the union.
    cursor.writeLE(1.0f);
  }
  if (preLongs > 2) {
    cursor.writeLE(theta);
  }
  for (const auto hash : hashes) {
    cursor.writeLE(hash);
  }
  return bytes;
}

std::string ThetaUnion::result() const {
  std::vector<int64_t> hashes(hashes_.begin(), hashes_.end());
  // The gadget can hold more than the nominal entries until it rebuilds. The
  // result keeps the nominal number of smallest hashes.
  int64_t theta = std::min(gadgetTheta_, unionTheta_);
  if (hashes.size() > kNominalEntries) {
    std::nth_element(
        hashes.begin(), hashes.begin() + kNominalEntries, hashes.end());
    theta = std::min(theta, hashes[kNominalEntries]);
  }
  hashes.erase(
      std::remove_if(
          hashes.begin(),
          hashes.end(),
          [&](int64_t hash) { return hash >= theta; }),
      hashes.end());
  std::sort(hashes.begin(), hashes.end());

  // A result of no hash and theta 1 is the empty sketch, which has no seed
  // hash, whatever sketches the union took.
  if (hashes.empty() && theta == kMaxTheta) {
    return toCompactSketch(
        /*preLongs=*/1,
        kReadOnlyFlag | kEmptyFlag | kCompactFlag | kOrderedFlag,
        /*seedHash=*/0,
        theta,
        hashes);
  }
  // CompactOperations.computeCompactPreLongs. A result of one hash and theta
  // 1 is a SingleItemSketch.
  const uint8_t preLongs = theta < kMaxTheta ? 3 : hashes.size() > 1 ? 2 : 1;
  uint8_t flags{kReadOnlyFlag | kCompactFlag | kOrderedFlag};
  if (preLongs == 1) {
    flags |= kSingleItemFlag;
  }
  return toCompactSketch(preLongs, flags, kDefaultSeedHash, theta, hashes);
}

} // namespace

std::string PaimonThetaSketch::merge(
    std::string_view accumulator,
    std::string_view input) {
  ThetaUnion thetaUnion;
  thetaUnion.update(accumulator);
  thetaUnion.update(input);
  return thetaUnion.result();
}

} // namespace facebook::velox::connector::paimon
