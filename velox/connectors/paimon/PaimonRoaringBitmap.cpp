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
#include "velox/connectors/paimon/PaimonRoaringBitmap.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/ByteStream.h"

namespace facebook::velox::connector::paimon {
namespace {

// Number of values a container of a Roaring bitmap covers: those that share
// the high bits.
constexpr int32_t kRoaringContainerValues{1 << 16};
// Most values of an array container, Java's ArrayContainer.DEFAULT_MAX_SIZE.
constexpr int32_t kRoaringMaxArrayValues{4'096};
constexpr int32_t kRoaringBitmapWords{kRoaringContainerValues / 64};
// Serialized size of a bitmap container.
constexpr int32_t kRoaringBitmapBytes{kRoaringContainerValues / 8};

// Returns a stream over 'data', whose values are little-endian. Reading past
// the end of 'data' fails in the stream.
BufferInputStream makeStream(std::string_view data) {
  // ByteRange takes a mutable buffer, which the stream only reads.
  return BufferInputStream({ByteRange{
      const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(data.data())),
      static_cast<int64_t>(data.size()),
      0}});
}

// Appends the little-endian bytes of 'value' to 'bytes'.
template <typename T>
void appendLittleEndian(T value, std::string& bytes) {
  bytes.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

// A container of the values of a Roaring bitmap that share the high bits, as
// Java's RoaringBitmap and Roaring64Bitmap hold it. The kind decides the
// serialized form. Java's container operations pick the kind of a result from
// the kinds of their inputs, so containers keep the kinds Java would give them.
struct RoaringContainer {
  // Container types of Java's Roaring64Bitmap serialization.
  enum class Kind : uint8_t { kRun = 0, kBitmap = 1, kArray = 2 };

  explicit RoaringContainer(Kind kind) : kind{kind} {}

  Kind kind;
  // The values of an array, or the start and length - 1 of each run, as
  // stored.
  std::vector<uint16_t> values;
  // The bits of the values of a bitmap.
  std::vector<uint64_t> words;
  // The number of values of a bitmap as its serialization states it, which
  // Java keeps.
  int32_t bitmapCardinality{0};
};

using RoaringWords = std::array<uint64_t, kRoaringBitmapWords>;

// Returns the number of runs that the run container 'container' stores, two
// values per run.
int32_t numStoredRuns(const RoaringContainer& container) {
  VELOX_CHECK_EQ(container.values.size() % 2, 0);
  return static_cast<int32_t>(container.values.size() / 2);
}

// Container.getCardinality.
int32_t roaringCardinality(const RoaringContainer& container) {
  switch (container.kind) {
    case RoaringContainer::Kind::kArray:
      return static_cast<int32_t>(container.values.size());
    case RoaringContainer::Kind::kBitmap:
      return container.bitmapCardinality;
    case RoaringContainer::Kind::kRun: {
      // A run stores its start and its length - 1, so it holds one value more
      // than its stored length.
      const auto numRuns = numStoredRuns(container);
      auto cardinality = numRuns;
      for (int32_t run = 0; run < numRuns; ++run) {
        cardinality += container.values[2 * run + 1];
      }
      return cardinality;
    }
  }
  VELOX_UNREACHABLE();
}

// Returns the number of runs of the bits of 'words': the set bits whose
// previous bit, in their word or at the end of the word before, is clear.
// Java's BitmapContainer counts the same runs at their ends.
int32_t countRoaringRuns(const uint64_t* words) {
  // Each word needs only its own bits and the top bit of the word before,
  // which keeps the vectorized loop short.
  int32_t numRuns = __builtin_popcountll(words[0] & ~(words[0] << 1));
  for (int32_t i = 1; i < kRoaringBitmapWords; ++i) {
    numRuns += __builtin_popcountll(
        words[i] & ~((words[i] << 1) | (words[i - 1] >> 63)));
  }
  return numRuns;
}

// Container.numberOfRuns.
int32_t countRoaringRuns(const RoaringContainer& container) {
  switch (container.kind) {
    case RoaringContainer::Kind::kArray: {
      // ArrayContainer.numberOfRuns counts the values that do not follow the
      // value before them.
      const auto& values = container.values;
      if (values.empty()) {
        return 0;
      }
      int32_t numRuns{1};
      for (size_t i = 1; i < values.size(); ++i) {
        if (values[i - 1] + 1 != values[i]) {
          ++numRuns;
        }
      }
      return numRuns;
    }
    case RoaringContainer::Kind::kBitmap:
      return countRoaringRuns(container.words.data());
    case RoaringContainer::Kind::kRun:
      return numStoredRuns(container);
  }
  VELOX_UNREACHABLE();
}

// Sets the bits of the values of 'container' in 'words'.
void setRoaringValues(const RoaringContainer& container, uint64_t* words) {
  switch (container.kind) {
    case RoaringContainer::Kind::kArray:
      for (const auto value : container.values) {
        bits::setBit(words, value);
      }
      return;
    case RoaringContainer::Kind::kBitmap:
      for (int32_t i = 0; i < kRoaringBitmapWords; ++i) {
        words[i] |= container.words[i];
      }
      return;
    case RoaringContainer::Kind::kRun: {
      const auto numRuns = numStoredRuns(container);
      for (int32_t run = 0; run < numRuns; ++run) {
        const int32_t start = container.values[2 * run];
        bits::fillBits(
            words, start, start + container.values[2 * run + 1] + 1, true);
      }
      return;
    }
  }
  VELOX_UNREACHABLE();
}

// Returns the first value at or after 'begin' whose bit in 'words' is 'set',
// or kRoaringContainerValues if there is none.
int32_t nextRoaringValue(const uint64_t* words, int32_t begin, bool set) {
  for (int32_t i = begin / 64; i < kRoaringBitmapWords; ++i) {
    auto word = set ? words[i] : ~words[i];
    if (i == begin / 64) {
      word &= ~uint64_t{0} << (begin % 64);
    }
    if (word != 0) {
      return i * 64 + __builtin_ctzll(word);
    }
  }
  return kRoaringContainerValues;
}

// Returns the values of 'words' as a container of 'kind', as Java's
// conversions between kinds build it.
RoaringContainer makeRoaringContainer(
    const uint64_t* words,
    RoaringContainer::Kind kind) {
  RoaringContainer container{kind};
  switch (kind) {
    case RoaringContainer::Kind::kArray:
      for (int32_t i = 0; i < kRoaringBitmapWords; ++i) {
        for (auto word = words[i]; word != 0; word &= word - 1) {
          container.values.push_back(
              static_cast<uint16_t>(i * 64 + __builtin_ctzll(word)));
        }
      }
      break;
    case RoaringContainer::Kind::kBitmap:
      container.words.assign(words, words + kRoaringBitmapWords);
      container.bitmapCardinality = static_cast<int32_t>(
          bits::countBits(words, 0, kRoaringContainerValues));
      break;
    case RoaringContainer::Kind::kRun: {
      auto start = nextRoaringValue(words, 0, true);
      while (start < kRoaringContainerValues) {
        const auto end = nextRoaringValue(words, start, false);
        container.values.push_back(static_cast<uint16_t>(start));
        container.values.push_back(static_cast<uint16_t>(end - start - 1));
        start = end < kRoaringContainerValues
            ? nextRoaringValue(words, end, true)
            : kRoaringContainerValues;
      }
      break;
    }
  }
  return container;
}

// Returns whether runs of 'numRuns' take no more bytes than an array of
// 'cardinality' values or a bitmap, as RunContainer.toEfficientContainer
// decides.
bool efficientRun(int32_t numRuns, int32_t cardinality) {
  return 2 + 4 * numRuns <= std::min(kRoaringBitmapBytes, 2 * cardinality + 2);
}

// Returns the container Java's Container.ior returns for 'input' ORed into
// 'container'.
RoaringContainer orRoaringContainers(
    const RoaringContainer& container,
    const RoaringContainer& input) {
  using Kind = RoaringContainer::Kind;
  RoaringWords words{};
  setRoaringValues(container, words.data());
  setRoaringValues(input, words.data());
  const auto cardinality = static_cast<int32_t>(
      bits::countBits(words.data(), 0, kRoaringContainerValues));
  // ORing a bitmap gives a bitmap. Java gives runs for some full results,
  // which runOptimize also makes of a full bitmap.
  if (container.kind == Kind::kBitmap || input.kind == Kind::kBitmap) {
    return makeRoaringContainer(words.data(), Kind::kBitmap);
  }
  // ArrayContainer.ior(ArrayContainer): an array, or a bitmap for more than
  // 4,096 values.
  if (container.kind == Kind::kArray && input.kind == Kind::kArray) {
    return makeRoaringContainer(
        words.data(),
        cardinality <= kRoaringMaxArrayValues ? Kind::kArray : Kind::kBitmap);
  }
  // RunContainer.ior and RunContainer.or(ArrayContainer) end with
  // toEfficientContainer.
  if (efficientRun(countRoaringRuns(words.data()), cardinality)) {
    return makeRoaringContainer(words.data(), Kind::kRun);
  }
  return makeRoaringContainer(
      words.data(),
      cardinality <= kRoaringMaxArrayValues ? Kind::kArray : Kind::kBitmap);
}

// Container.runOptimize, which turns arrays and bitmaps into runs where runs
// take fewer bytes, and runs into an array or a bitmap where runs take more.
// With 'keepRuns', runs stay runs, as Roaring64Bitmap.runOptimize takes only
// results that are runs.
RoaringContainer runOptimizeRoaring(RoaringContainer container, bool keepRuns) {
  using Kind = RoaringContainer::Kind;
  const auto cardinality = roaringCardinality(container);
  const auto numRuns = countRoaringRuns(container);
  switch (container.kind) {
    case Kind::kArray: {
      // ArrayContainer.runOptimize and the RunContainer(ArrayContainer)
      // constructor, which builds runs from the values as stored.
      if (2 * cardinality <= 2 + 4 * numRuns) {
        return container;
      }
      RoaringContainer runs{Kind::kRun};
      int32_t previous{-2};
      for (const auto value : container.values) {
        if (value == previous + 1) {
          ++runs.values.back();
        } else {
          runs.values.push_back(value);
          runs.values.push_back(0);
        }
        previous = value;
      }
      return runs;
    }
    case Kind::kBitmap:
      if (2 + 4 * numRuns >= kRoaringBitmapBytes) {
        return container;
      }
      return makeRoaringContainer(container.words.data(), Kind::kRun);
    case Kind::kRun: {
      if (keepRuns || efficientRun(numRuns, cardinality)) {
        return container;
      }
      // RunContainer.toBitmapOrArrayContainer.
      if (cardinality <= kRoaringMaxArrayValues) {
        RoaringContainer array{Kind::kArray};
        for (int32_t run = 0; run < numRuns; ++run) {
          const int32_t start = container.values[2 * run];
          const int32_t end = start + container.values[2 * run + 1];
          for (int32_t value = start; value <= end; ++value) {
            array.values.push_back(static_cast<uint16_t>(value));
          }
        }
        return array;
      }
      RoaringContainer bitmap{Kind::kBitmap};
      bitmap.words.resize(kRoaringBitmapWords);
      setRoaringValues(container, bitmap.words.data());
      bitmap.bitmapCardinality = cardinality;
      return bitmap;
    }
  }
  VELOX_UNREACHABLE();
}

// Reads 'count' 16-bit values.
std::vector<uint16_t> readRoaringValues(ByteInputStream& stream, size_t count) {
  std::vector<uint16_t> values(count);
  stream.readBytes(values.data(), static_cast<int32_t>(2 * count));
  return values;
}

// Reads the runs of a run container: their number, then the start and length
// - 1 of each. Fails for a run past the end of the container, which Java
// would read or write past its arrays for.
std::vector<uint16_t> readRoaringRuns(ByteInputStream& stream) {
  const auto numRuns = stream.read<uint16_t>();
  auto runs = readRoaringValues(stream, 2 * size_t{numRuns});
  for (size_t i = 0; i < runs.size(); i += 2) {
    if (runs[i] + runs[i + 1] >= kRoaringContainerValues) {
      VELOX_USER_FAIL(
          "Run ends past its container: {} + {}", runs[i], runs[i + 1]);
    }
  }
  return runs;
}

std::vector<uint64_t> readRoaringWords(ByteInputStream& stream) {
  std::vector<uint64_t> words(kRoaringBitmapWords);
  stream.readBytes(words.data(), kRoaringBitmapBytes);
  return words;
}

// Container.writeArray: the values of an array, the words of a bitmap, or the
// number of runs and the runs.
void writeRoaringContainer(
    const RoaringContainer& container,
    std::string& bytes) {
  if (container.kind == RoaringContainer::Kind::kBitmap) {
    for (const auto word : container.words) {
      appendLittleEndian(word, bytes);
    }
    return;
  }
  if (container.kind == RoaringContainer::Kind::kRun) {
    appendLittleEndian(static_cast<uint16_t>(numStoredRuns(container)), bytes);
  }
  for (const auto value : container.values) {
    appendLittleEndian(value, bytes);
  }
}

// Container.getArraySizeInBytes: the size of the payload of 'container'.
int32_t roaringContainerBytes(const RoaringContainer& container) {
  switch (container.kind) {
    case RoaringContainer::Kind::kArray:
      return 2 * roaringCardinality(container);
    case RoaringContainer::Kind::kBitmap:
      return kRoaringBitmapBytes;
    case RoaringContainer::Kind::kRun:
      return 2 + 4 * numStoredRuns(container);
  }
  VELOX_UNREACHABLE();
}

// Container.contains of the value whose low 16 bits are 'low'.
bool containsRoaringValue(const RoaringContainer& container, uint16_t low) {
  switch (container.kind) {
    case RoaringContainer::Kind::kArray:
      return std::binary_search(
          container.values.begin(), container.values.end(), low);
    case RoaringContainer::Kind::kBitmap:
      return bits::isBitSet(container.words.data(), low);
    case RoaringContainer::Kind::kRun: {
      const auto numRuns = numStoredRuns(container);
      for (int32_t run = 0; run < numRuns; ++run) {
        const int32_t start = container.values[2 * run];
        if (low < start) {
          return false;
        }
        if (low <= start + container.values[2 * run + 1]) {
          return true;
        }
      }
      return false;
    }
  }
  VELOX_UNREACHABLE();
}

// A RoaringBitmap: the containers by the high 16 bits of their values, in
// increasing order.
using Roaring32 = std::vector<std::pair<uint16_t, RoaringContainer>>;

constexpr uint32_t kRoaringCookie{12'347};
constexpr uint32_t kRoaringCookieWithoutRuns{12'346};

// RoaringArray.deserialize: the portable Roaring format.
Roaring32 deserializeRoaring32(std::string_view data) {
  auto stream = makeStream(data);
  const auto cookie = stream.read<uint32_t>();
  const bool hasRuns = (cookie & 0xFFFF) == kRoaringCookie;
  if (!hasRuns && cookie != kRoaringCookieWithoutRuns) {
    VELOX_USER_FAIL("Unknown cookie: {}", static_cast<int32_t>(cookie));
  }
  const int64_t size = hasRuns ? static_cast<int64_t>(cookie >> 16) + 1
                               : static_cast<int64_t>(stream.read<int32_t>());
  if (size < 0 || size > kRoaringContainerValues) {
    VELOX_USER_FAIL("Invalid number of containers: {}", size);
  }
  std::vector<uint8_t> runMarkers;
  if (hasRuns) {
    runMarkers.resize((size + 7) / 8);
    stream.readBytes(
        runMarkers.data(), static_cast<int32_t>(runMarkers.size()));
  }
  std::vector<uint16_t> keys(size);
  std::vector<int32_t> cardinalities(size);
  for (int64_t i = 0; i < size; ++i) {
    keys[i] = stream.read<uint16_t>();
    cardinalities[i] = 1 + stream.read<uint16_t>();
    // RoaringBitmap.or merges the containers by their keys.
    if (i > 0 && keys[i] <= keys[i - 1]) {
      VELOX_USER_FAIL(
          "Container keys must increase: {} after {}", keys[i], keys[i - 1]);
    }
  }
  // Skips the offsets of the containers.
  if (!hasRuns || size >= 4) {
    stream.skip(static_cast<int32_t>(4 * size));
  }
  Roaring32 bitmap;
  bitmap.reserve(size);
  for (int64_t i = 0; i < size; ++i) {
    const bool isRun = hasRuns && ((runMarkers[i / 8] >> (i % 8)) & 1);
    RoaringContainer container{RoaringContainer::Kind::kArray};
    if (isRun) {
      container.kind = RoaringContainer::Kind::kRun;
      container.values = readRoaringRuns(stream);
    } else if (cardinalities[i] > kRoaringMaxArrayValues) {
      container.kind = RoaringContainer::Kind::kBitmap;
      container.words = readRoaringWords(stream);
      container.bitmapCardinality = cardinalities[i];
    } else {
      container.values = readRoaringValues(stream, cardinalities[i]);
    }
    bitmap.emplace_back(keys[i], std::move(container));
  }
  return bitmap;
}

// RoaringArray.serialize.
std::string serializeRoaring32(const Roaring32& bitmap) {
  const auto size = static_cast<uint32_t>(bitmap.size());
  const bool hasRuns =
      std::any_of(bitmap.begin(), bitmap.end(), [](const auto& entry) {
        return entry.second.kind == RoaringContainer::Kind::kRun;
      });
  std::string bytes;
  uint32_t offset{0};
  if (hasRuns) {
    appendLittleEndian(kRoaringCookie | ((size - 1) << 16), bytes);
    for (uint32_t i = 0; i < size; i += 8) {
      uint8_t runMarkers{0};
      for (uint32_t j = 0; j < 8 && i + j < size; ++j) {
        if (bitmap[i + j].second.kind == RoaringContainer::Kind::kRun) {
          runMarkers |= 1 << j;
        }
      }
      appendLittleEndian(runMarkers, bytes);
    }
    offset = 4 + 8 * size + (size + 7) / 8;
  } else {
    appendLittleEndian(kRoaringCookieWithoutRuns, bytes);
    appendLittleEndian(size, bytes);
    offset = 8 + 8 * size;
  }
  for (const auto& [key, container] : bitmap) {
    appendLittleEndian(key, bytes);
    appendLittleEndian(
        static_cast<uint16_t>(roaringCardinality(container) - 1), bytes);
  }
  if (!hasRuns || size >= 4) {
    for (const auto& [_, container] : bitmap) {
      appendLittleEndian(offset, bytes);
      offset += roaringContainerBytes(container);
    }
  }
  for (const auto& [_, container] : bitmap) {
    writeRoaringContainer(container, bytes);
  }
  return bytes;
}

// Java's RoaringBitmap: the containers by the high 16 bits of their values.
class PaimonRoaringBitmap32 final : public PaimonRoaringBitmap {
 public:
  PaimonRoaringBitmap32() = default;

  explicit PaimonRoaringBitmap32(std::string_view data)
      : containers_(deserializeRoaring32(data)) {}

  Type type() const override {
    return Type::k32Bit;
  }

  // RoaringBitmap.or: copies the containers of the keys only 'other' has, and
  // ORs the containers of the keys both have as Container.ior does.
  void orWith(const PaimonRoaringBitmap& other) override {
    VELOX_CHECK(
        other.type() == Type::k32Bit,
        "Cannot OR a 64-bit bitmap into a 32-bit bitmap");
    if (&other == this) {
      return;
    }
    Roaring32 result;
    size_t index{0};
    size_t otherIndex{0};
    const auto& otherContainers =
        static_cast<const PaimonRoaringBitmap32&>(other).containers_;
    while (index < containers_.size() || otherIndex < otherContainers.size()) {
      if (otherIndex == otherContainers.size() ||
          (index < containers_.size() &&
           containers_[index].first < otherContainers[otherIndex].first)) {
        result.push_back(std::move(containers_[index++]));
      } else if (
          index == containers_.size() ||
          otherContainers[otherIndex].first < containers_[index].first) {
        result.push_back(otherContainers[otherIndex++]);
      } else {
        result.emplace_back(
            otherContainers[otherIndex].first,
            orRoaringContainers(
                containers_[index++].second,
                otherContainers[otherIndex].second));
        ++otherIndex;
      }
    }
    containers_ = std::move(result);
  }

  void optimize() override {
    for (auto& [_, container] : containers_) {
      container = runOptimizeRoaring(std::move(container), /*keepRuns=*/false);
    }
  }

  std::string serialize() const override {
    return serializeRoaring32(containers_);
  }

  uint64_t cardinality() const override {
    uint64_t cardinality{0};
    for (const auto& [_, container] : containers_) {
      cardinality += roaringCardinality(container);
    }
    return cardinality;
  }

  bool contains(uint64_t value) const override {
    if (value > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    const auto key = static_cast<uint16_t>(value >> 16);
    const auto it = std::lower_bound(
        containers_.begin(),
        containers_.end(),
        key,
        [](const auto& entry, uint16_t target) {
          return entry.first < target;
        });
    return it != containers_.end() && it->first == key &&
        containsRoaringValue(it->second, static_cast<uint16_t>(value));
  }

 private:
  Roaring32 containers_;
};

// Java's Roaring64Bitmap: an adaptive radix tree (ART) from the high 48 bits of
// the values to the index of their container in a store of containers. The
// serialization writes the nodes of the tree and the slots of the store as
// they are, so merges replay Java's operations on both. The methods follow
// Java's Art, Node4, Node16, Node48, Node256 and Containers classes.
class PaimonRoaringBitmap64 final : public PaimonRoaringBitmap {
 public:
  PaimonRoaringBitmap64() = default;

  // HighLowContainer.deserialize.
  explicit PaimonRoaringBitmap64(std::string_view data) {
    auto stream = makeStream(data);
    if (stream.read<uint8_t>() == 0) {
      return;
    }
    keySize_ = stream.read<int64_t>();
    root_ = deserializeNode(stream, /*keyDepth=*/0);
    deserializeContainers(stream);
  }

  Type type() const override {
    return Type::k64Bit;
  }

  // Roaring64Bitmap.or: ORs the containers of the keys of 'other' that the
  // bitmap has into its containers, and inserts the other keys with copies of
  // their containers.
  void orWith(const PaimonRoaringBitmap& otherBitmap) override {
    VELOX_CHECK(
        otherBitmap.type() == Type::k64Bit,
        "Cannot OR a 32-bit bitmap into a 64-bit bitmap");
    const auto& other = static_cast<const PaimonRoaringBitmap64&>(otherBitmap);
    if (other.root_ == kNoNode || &other == this) {
      return;
    }
    other.forEachLeaf(other.root_, [&](const Node& leaf) {
      const auto& otherContainer = other.container(leaf.containerIndex);
      const auto index = findContainerIndex(leaf.key);
      if (index < 0) {
        // HighLowContainer.put.
        const auto newIndex = addContainer(otherContainer);
        root_ = insert(root_, leaf.key, /*depth=*/0, newIndex);
        ++keySize_;
      } else {
        replaceContainer(
            index, orRoaringContainers(container(index), otherContainer));
      }
    });
  }

  // Roaring64Bitmap.runOptimize, which visits the containers as Java's
  // ContainerIterator does.
  void optimize() override {
    if (containerSize_ <= 0) {
      return;
    }
    size_t nextArray{0};
    size_t array{0};
    size_t slot{0};
    bool arrayDone{true};
    while (true) {
      bool found{false};
      while (arrayDone && nextArray < containers_.size()) {
        array = nextArray++;
        slot = 0;
        while (slot < containers_[array].size()) {
          if (containers_[array][slot++].has_value()) {
            arrayDone = false;
            found = true;
            break;
          }
        }
      }
      if (!arrayDone && !found) {
        while (slot < containers_[array].size()) {
          if (containers_[array][slot++].has_value()) {
            found = true;
            break;
          }
        }
        if (slot == containers_[array].size()) {
          arrayDone = true;
        }
      }
      if (!found) {
        return;
      }
      auto& container = containers_[array][slot - 1];
      container = runOptimizeRoaring(std::move(*container), /*keepRuns=*/true);
    }
  }

  // HighLowContainer.serialize.
  std::string serialize() const override {
    std::string bytes;
    if (root_ == kNoNode) {
      appendLittleEndian<uint8_t>(0, bytes);
      return bytes;
    }
    appendLittleEndian<uint8_t>(1, bytes);
    appendLittleEndian(keySize_, bytes);
    serializeNode(root_, bytes);
    // Containers.serialize.
    appendLittleEndian(static_cast<int32_t>(containers_.size()), bytes);
    for (const auto& array : containers_) {
      appendLittleEndian<uint8_t>(0xFE, bytes);
      appendLittleEndian(static_cast<int32_t>(array.size()), bytes);
      for (const auto& container : array) {
        if (!container.has_value()) {
          appendLittleEndian<uint8_t>(0, bytes);
          continue;
        }
        appendLittleEndian<uint8_t>(1, bytes);
        appendLittleEndian(static_cast<uint8_t>(container->kind), bytes);
        appendLittleEndian(roaringCardinality(*container), bytes);
        writeRoaringContainer(*container, bytes);
      }
    }
    appendLittleEndian(containerSize_, bytes);
    appendLittleEndian(firstLevelIndex_, bytes);
    appendLittleEndian(secondLevelIndex_, bytes);
    return bytes;
  }

  uint64_t cardinality() const override {
    uint64_t cardinality{0};
    if (root_ != kNoNode) {
      forEachLeaf(root_, [&](const Node& leaf) {
        cardinality += roaringCardinality(container(leaf.containerIndex));
      });
    }
    return cardinality;
  }

  bool contains(uint64_t value) const override {
    const auto bytes = bigEndianBytes(value);
    Key key;
    std::copy_n(bytes.begin(), kKeyBytes, key.begin());
    const auto index = findContainerIndex(key);
    return index >= 0 &&
        containsRoaringValue(container(index), static_cast<uint16_t>(value));
  }

 private:
  // Ordinals of Java's NodeType.
  enum class NodeType : uint8_t {
    kNode4 = 0,
    kNode16 = 1,
    kNode48 = 2,
    kNode256 = 3,
    kLeaf = 4,
  };

  // The 6 high bytes of the values of a container, in big-endian order.
  using Key = std::array<uint8_t, 6>;

  static constexpr int32_t kNoNode{-1};
  // Node.ILLEGAL_IDX.
  static constexpr int32_t kNoPosition{-1};
  static constexpr uint8_t kNoSlot{0xFF};
  static constexpr int32_t kKeyBytes{6};

  // A node of the tree. Inner nodes skip their prefix bytes of the key, then
  // pick a child by the next key byte. Fields a node type does not use stay
  // empty.
  struct Node {
    NodeType type{NodeType::kLeaf};
    // Prefix bytes. A split shortens prefixLength and keeps the bytes past it.
    int8_t prefixLength{0};
    std::vector<uint8_t> prefix;
    int16_t count{0};
    // Node4: the key bytes of the children, the first in the highest byte.
    uint32_t keyBytes4{0};
    // Node16: the key bytes of the children, the first in the highest byte of
    // keyBytes16First.
    uint64_t keyBytes16First{0};
    uint64_t keyBytes16Second{0};
    // Node48: the slot of the child of each key byte, kNoSlot if none, the
    // slot of key byte i in bits 56 - 8 * (i % 8) of word i / 8. Node256: the
    // bit of each key byte.
    std::vector<uint64_t> mask;
    // Node4 and Node16: children in key order. Node48: children by slot.
    // Node256: children by key byte. kNoNode for none.
    std::vector<int32_t> children;
    // Leaf: the key and the index of its container.
    Key key{};
    int64_t containerIndex{0};
  };

  // Returns a node of 'type' without children, as the NodeX constructors
  // create it.
  static Node makeNode(NodeType type, int32_t prefixLength) {
    Node node;
    node.type = type;
    node.prefixLength = static_cast<int8_t>(prefixLength);
    node.prefix.resize(prefixLength);
    switch (type) {
      case NodeType::kNode4:
        node.children.resize(4, kNoNode);
        break;
      case NodeType::kNode16:
        node.children.resize(16, kNoNode);
        break;
      case NodeType::kNode48:
        node.mask.resize(32, ~uint64_t{0});
        node.children.resize(48, kNoNode);
        break;
      case NodeType::kNode256:
        node.mask.resize(4, 0);
        node.children.resize(256, kNoNode);
        break;
      case NodeType::kLeaf:
        break;
    }
    return node;
  }

  int32_t addNode(Node node) {
    nodes_.push_back(std::move(node));
    return static_cast<int32_t>(nodes_.size()) - 1;
  }

  int32_t addLeaf(const Key& key, int64_t containerIndex) {
    auto leaf = makeNode(NodeType::kLeaf, 0);
    leaf.key = key;
    leaf.containerIndex = containerIndex;
    return addNode(std::move(leaf));
  }

  // Art.deserialize: a node, then for an inner node its children in key
  // order. 'keyDepth' is the number of key bytes the parents consume. Fails
  // for a node past the key, which Java would index the key past its end for.
  int32_t deserializeNode(ByteInputStream& stream, int32_t keyDepth) {
    // Node.deserializeHeader.
    const auto type = stream.read<uint8_t>();
    const auto count = stream.read<int16_t>();
    const auto prefixLength = stream.read<int8_t>();
    std::vector<uint8_t> prefix;
    if (prefixLength > 0) {
      prefix.resize(prefixLength);
      stream.readBytes(prefix.data(), prefixLength);
    }
    if (type > static_cast<uint8_t>(NodeType::kLeaf)) {
      VELOX_USER_FAIL("Unknown node type: {}", type);
    }
    // Java creates the prefix of an inner node by its length.
    if (prefixLength < 0 && type != static_cast<uint8_t>(NodeType::kLeaf)) {
      VELOX_USER_FAIL("Invalid prefix length: {}", prefixLength);
    }
    auto node = makeNode(static_cast<NodeType>(type), 0);
    node.count = count;
    node.prefixLength = prefixLength;
    node.prefix = std::move(prefix);
    switch (node.type) {
      case NodeType::kNode4:
        node.keyBytes4 = stream.read<uint32_t>();
        break;
      case NodeType::kNode16:
        node.keyBytes16First = stream.read<uint64_t>();
        node.keyBytes16Second = stream.read<uint64_t>();
        break;
      case NodeType::kNode48:
      case NodeType::kNode256:
        for (auto& word : node.mask) {
          word = stream.read<uint64_t>();
        }
        break;
      case NodeType::kLeaf:
        stream.readBytes(node.key.data(), kKeyBytes);
        node.containerIndex = stream.read<int64_t>();
        return addNode(std::move(node));
    }
    if (count <= 0 || count > static_cast<int32_t>(node.children.size())) {
      VELOX_USER_FAIL("Invalid number of children: {}", count);
    }
    const auto childDepth = keyDepth + prefixLength + 1;
    if (childDepth > kKeyBytes) {
      VELOX_USER_FAIL("Inner node past the end of the key");
    }
    std::vector<int32_t> children(count);
    for (auto& child : children) {
      child = deserializeNode(stream, childDepth);
    }
    // NodeX.replaceChildren.
    switch (node.type) {
      case NodeType::kNode4:
      case NodeType::kNode16:
        std::copy(children.begin(), children.end(), node.children.begin());
        break;
      case NodeType::kNode48: {
        size_t next{0};
        std::vector<bool> usedSlots(node.children.size());
        for (int32_t keyByte = 0; keyByte < 256; ++keyByte) {
          const auto slot = node48Slot(node, keyByte);
          if (slot == kNoSlot) {
            continue;
          }
          if (slot >= node.children.size() || next == children.size()) {
            VELOX_USER_FAIL("Node of 48 children does not match its count");
          }
          // A second key byte of the slot would replace the child of the
          // first.
          if (usedSlots[slot]) {
            VELOX_USER_FAIL("Node of 48 children uses slot {} twice", slot);
          }
          usedSlots[slot] = true;
          node.children[slot] = children[next++];
        }
        if (next != children.size()) {
          VELOX_USER_FAIL("Node of 48 children does not match its count");
        }
        break;
      }
      case NodeType::kNode256: {
        if (bits::countBits(node.mask.data(), 0, 256) !=
            static_cast<uint64_t>(count)) {
          VELOX_USER_FAIL("Node of 256 children does not match its count");
        }
        size_t next{0};
        bits::forEachSetBit(node.mask.data(), 0, 256, [&](int32_t keyByte) {
          node.children[keyByte] = children[next++];
        });
        break;
      }
      case NodeType::kLeaf:
        VELOX_UNREACHABLE();
    }
    return addNode(std::move(node));
  }

  // Containers.deserialize.
  void deserializeContainers(ByteInputStream& stream) {
    const auto numArrays = stream.read<int32_t>();
    if (numArrays < 0) {
      VELOX_USER_FAIL("Invalid number of container arrays: {}", numArrays);
    }
    for (int32_t i = 0; i < numArrays; ++i) {
      // Skips the trim tag, which Java ignores.
      stream.read<uint8_t>();
      const auto numSlots = stream.read<int32_t>();
      if (numSlots < 0) {
        VELOX_USER_FAIL("Invalid container array size: {}", numSlots);
      }
      auto& array = containers_.emplace_back();
      for (int32_t slot = 0; slot < numSlots; ++slot) {
        const auto tag = stream.read<uint8_t>();
        if (tag == 0) {
          array.emplace_back();
          continue;
        }
        if (tag != 1) {
          VELOX_USER_FAIL("Unknown container tag: {}", tag);
        }
        // Containers.instanceContainer.
        const auto type = stream.read<uint8_t>();
        const auto cardinality = stream.read<int32_t>();
        RoaringContainer container{RoaringContainer::Kind::kArray};
        switch (type) {
          case static_cast<uint8_t>(RoaringContainer::Kind::kRun):
            container.kind = RoaringContainer::Kind::kRun;
            container.values = readRoaringRuns(stream);
            break;
          case static_cast<uint8_t>(RoaringContainer::Kind::kBitmap):
            container.kind = RoaringContainer::Kind::kBitmap;
            container.words = readRoaringWords(stream);
            container.bitmapCardinality = cardinality;
            break;
          case static_cast<uint8_t>(RoaringContainer::Kind::kArray):
            // Checks the cardinality against the bytes left before allocating
            // for its values.
            if (cardinality < 0 ||
                2 * static_cast<uint64_t>(cardinality) >
                    stream.remainingSize()) {
              VELOX_USER_FAIL("Invalid cardinality: {}", cardinality);
            }
            container.values = readRoaringValues(stream, cardinality);
            break;
          default:
            VELOX_USER_FAIL("Unknown container type: {}", type);
        }
        array.emplace_back(std::move(container));
      }
    }
    containerSize_ = stream.read<int64_t>();
    firstLevelIndex_ = stream.read<int32_t>();
    secondLevelIndex_ = stream.read<int32_t>();
  }

  // Returns the array and the slot of the container at 'index', which Java
  // splits as Containers.getContainer does. Fails for a slot without a
  // container, where Java reads past the store.
  std::pair<size_t, size_t> containerPosition(int64_t index) const {
    const auto array = static_cast<uint64_t>(index) >> 32;
    const auto slot = static_cast<int32_t>(index);
    if (array >= containers_.size() || slot < 0 ||
        slot >= static_cast<int32_t>(containers_[array].size()) ||
        !containers_[array][slot].has_value()) {
      VELOX_USER_FAIL("Missing container: {}", index);
    }
    return {array, slot};
  }

  // Containers.getContainer.
  const RoaringContainer& container(int64_t index) const {
    const auto [array, slot] = containerPosition(index);
    return *containers_[array][slot];
  }

  // Containers.replace.
  void replaceContainer(int64_t index, RoaringContainer container) {
    const auto [array, slot] = containerPosition(index);
    containers_[array][slot] = std::move(container);
  }

  // Containers.addContainer: the slot after the last container added, in an
  // array that grows by half when full.
  int64_t addContainer(const RoaringContainer& container) {
    // Containers.MAX_JVM_ARRAY_OFFSET.
    constexpr int32_t kMaxArrayOffset{std::numeric_limits<int32_t>::max() - 9};
    if (secondLevelIndex_ + 1 == kMaxArrayOffset || firstLevelIndex_ == -1) {
      containers_.emplace_back(1);
      ++firstLevelIndex_;
      secondLevelIndex_ = 0;
    } else {
      ++secondLevelIndex_;
    }
    // A store Java wrote has its last container in an array, so the next
    // slot is free and at most one past the array.
    if (firstLevelIndex_ < 0 ||
        firstLevelIndex_ >= static_cast<int32_t>(containers_.size()) ||
        secondLevelIndex_ < 0 ||
        secondLevelIndex_ >
            static_cast<int32_t>(containers_[firstLevelIndex_].size()) ||
        (secondLevelIndex_ <
             static_cast<int32_t>(containers_[firstLevelIndex_].size()) &&
         containers_[firstLevelIndex_][secondLevelIndex_].has_value())) {
      VELOX_USER_FAIL(
          "Invalid index of the last container: {}, {}",
          firstLevelIndex_,
          secondLevelIndex_);
    }
    // Containers.grow.
    auto& array = containers_[firstLevelIndex_];
    const auto capacity = static_cast<int32_t>(array.size());
    const auto minCapacity = secondLevelIndex_ + 1;
    if (minCapacity > capacity) {
      array.resize(std::max(capacity + (capacity >> 1), minCapacity));
    }
    array[secondLevelIndex_] = container;
    ++containerSize_;
    return (static_cast<int64_t>(firstLevelIndex_) << 32) | secondLevelIndex_;
  }

  // Node48.childrenIdx.
  static uint8_t node48Slot(const Node& node, int32_t keyByte) {
    return static_cast<uint8_t>(
        node.mask[keyByte / 8] >> (56 - 8 * (keyByte % 8)));
  }

  // Node48.setOneByte.
  static void setNode48Slot(Node& node, int32_t keyByte, uint8_t slot) {
    const auto shift = 56 - 8 * (keyByte % 8);
    auto& word = node.mask[keyByte / 8];
    word = (word & ~(uint64_t{0xFF} << shift)) |
        (static_cast<uint64_t>(slot) << shift);
  }

  // Node.binarySearch over the unsigned key bytes [0, 'size') of 'keyBytes'.
  static int32_t
  binarySearch(const uint8_t* keyBytes, int32_t size, uint8_t keyByte) {
    int32_t low{0};
    int32_t high{size - 1};
    while (low <= high) {
      const auto middle = static_cast<int32_t>(
          (static_cast<uint32_t>(low) + static_cast<uint32_t>(high)) >> 1);
      if (keyBytes[middle] < keyByte) {
        low = middle + 1;
      } else if (keyBytes[middle] > keyByte) {
        high = middle - 1;
      } else {
        return middle;
      }
    }
    return kNoPosition;
  }

  // Returns the bytes of 'value' from the highest, as LongUtils.toBDBytes and
  // IntegerUtil.toBDBytes do.
  template <typename T>
  static std::array<uint8_t, sizeof(T)> bigEndianBytes(T value) {
    std::array<uint8_t, sizeof(T)> bytes{};
    for (size_t i = 0; i < sizeof(T); ++i) {
      bytes[i] = static_cast<uint8_t>(value >> (8 * (sizeof(T) - 1 - i)));
    }
    return bytes;
  }

  template <typename T>
  static T fromBigEndianBytes(const uint8_t* bytes) {
    T value{0};
    for (size_t i = 0; i < sizeof(T); ++i) {
      value = static_cast<T>(value << 8) | bytes[i];
    }
    return value;
  }

  // NodeX.getChildPos: the position of the child of 'keyByte', or
  // kNoPosition.
  static int32_t childPosition(const Node& node, uint8_t keyByte) {
    switch (node.type) {
      case NodeType::kNode4: {
        const auto keyBytes = bigEndianBytes(node.keyBytes4);
        for (int32_t i = 0; i < node.count; ++i) {
          if (keyBytes[i] == keyByte) {
            return i;
          }
        }
        return kNoPosition;
      }
      case NodeType::kNode16: {
        const auto first = bigEndianBytes(node.keyBytes16First);
        if (node.count <= 8) {
          return binarySearch(first.data(), node.count, keyByte);
        }
        const auto position = binarySearch(first.data(), 8, keyByte);
        if (position != kNoPosition) {
          return position;
        }
        const auto second = bigEndianBytes(node.keyBytes16Second);
        const auto secondPosition =
            binarySearch(second.data(), node.count - 8, keyByte);
        return secondPosition == kNoPosition ? kNoPosition : 8 + secondPosition;
      }
      case NodeType::kNode48:
        return node48Slot(node, keyByte) == kNoSlot ? kNoPosition : keyByte;
      case NodeType::kNode256:
        return node.children[keyByte] == kNoNode ? kNoPosition : keyByte;
      case NodeType::kLeaf:
        break;
    }
    VELOX_UNREACHABLE();
  }

  // NodeX.getChild: the child at a position of childPosition().
  static int32_t childAt(const Node& node, int32_t position) {
    if (node.type == NodeType::kNode48) {
      return node.children[node48Slot(node, position)];
    }
    return node.children[position];
  }

  // NodeX.replaceNode.
  static void replaceChild(Node& node, int32_t position, int32_t child) {
    if (node.type == NodeType::kNode48) {
      node.children[node48Slot(node, position)] = child;
      return;
    }
    node.children[position] = child;
  }

  // Calls 'visit' with the children of the inner node 'node' in key order, as
  // Node.getNextLargerPos walks them.
  template <typename Visit>
  static void forEachChild(const Node& node, Visit visit) {
    switch (node.type) {
      case NodeType::kNode4:
      case NodeType::kNode16:
        for (int32_t position = 0; position < node.count; ++position) {
          visit(node.children[position]);
        }
        return;
      case NodeType::kNode48:
        for (int32_t keyByte = 0; keyByte < 256; ++keyByte) {
          const auto slot = node48Slot(node, keyByte);
          if (slot != kNoSlot) {
            visit(node.children[slot]);
          }
        }
        return;
      case NodeType::kNode256:
        bits::forEachSetBit(node.mask.data(), 0, 256, [&](int32_t keyByte) {
          visit(node.children[keyByte]);
        });
        return;
      case NodeType::kLeaf:
        break;
    }
    VELOX_UNREACHABLE();
  }

  // Calls 'visit' with the leaves under 'nodeIndex' in key order, as Java's
  // KeyIterator visits them.
  template <typename Visit>
  void forEachLeaf(int32_t nodeIndex, const Visit& visit) const {
    const auto& node = nodes_[nodeIndex];
    if (node.type == NodeType::kLeaf) {
      visit(node);
      return;
    }
    forEachChild(node, [&](int32_t child) { forEachLeaf(child, visit); });
  }

  // Java's Arrays.mismatch of 'left' and 'right': the first position where
  // they differ, the length of the shorter if it is a prefix of the other, or
  // -1 if they are equal.
  static int32_t mismatch(
      const uint8_t* left,
      int32_t leftLength,
      const uint8_t* right,
      int32_t rightLength) {
    const auto length = std::min(leftLength, rightLength);
    for (int32_t i = 0; i < length; ++i) {
      if (left[i] != right[i]) {
        return i;
      }
    }
    return leftLength == rightLength ? -1 : length;
  }

  // Art.commonPrefixLength.
  static int32_t commonPrefixLength(
      const uint8_t* left,
      int32_t leftLength,
      const uint8_t* right,
      int32_t rightLength) {
    const auto minLength = std::min(leftLength, rightLength);
    const auto position = mismatch(left, leftLength, right, rightLength);
    if (leftLength != rightLength && position >= minLength) {
      return minLength;
    }
    return position;
  }

  // Art.findByKey: the container index of the leaf of 'key', or -1.
  int64_t findContainerIndex(const Key& key) const {
    auto nodeIndex = root_;
    int32_t depth{0};
    while (nodeIndex != kNoNode) {
      const auto& node = nodes_[nodeIndex];
      if (node.type == NodeType::kLeaf) {
        if (depth == kKeyBytes) {
          return node.containerIndex;
        }
        const bool matches = std::equal(
            node.key.begin() + depth, node.key.end(), key.begin() + depth);
        return matches ? node.containerIndex : -1;
      }
      if (node.prefixLength > 0) {
        const auto commonLength = commonPrefixLength(
            key.data() + depth,
            kKeyBytes - depth,
            node.prefix.data(),
            node.prefixLength);
        if (commonLength != node.prefixLength) {
          return -1;
        }
        depth += node.prefixLength;
      }
      const auto position = childPosition(node, key[depth]);
      if (position == kNoPosition) {
        return -1;
      }
      nodeIndex = childAt(node, position);
      ++depth;
    }
    return -1;
  }

  // Art.insert: inserts the leaf of 'key' under the node 'nodeIndex' at
  // 'depth' and returns the node that replaces 'nodeIndex'.
  int32_t insert(
      int32_t nodeIndex,
      const Key& key,
      int32_t depth,
      int64_t containerIndex) {
    if (nodeIndex == kNoNode) {
      return addLeaf(key, containerIndex);
    }
    if (nodes_[nodeIndex].type == NodeType::kLeaf) {
      // Splits the leaf into a node of 4 children with the key bytes the
      // two keys share as prefix.
      const auto leafKey = nodes_[nodeIndex].key;
      const auto commonPrefix = commonPrefixLength(
          leafKey.data() + depth,
          kKeyBytes - depth,
          key.data() + depth,
          kKeyBytes - depth);
      if (commonPrefix < 0) {
        VELOX_USER_FAIL("Key in the tree twice");
      }
      nodes_[nodeIndex].prefixLength = 0;
      nodes_[nodeIndex].prefix.clear();
      auto node4 = makeNode(NodeType::kNode4, commonPrefix);
      std::copy_n(key.begin() + depth, commonPrefix, node4.prefix.begin());
      auto node4Index = addNode(std::move(node4));
      node4Index =
          insertChild(node4Index, nodeIndex, leafKey[depth + commonPrefix]);
      const auto leafIndex = addLeaf(key, containerIndex);
      return insertChild(node4Index, leafIndex, key[depth + commonPrefix]);
    }
    if (nodes_[nodeIndex].prefixLength > 0) {
      const auto prefixLength = nodes_[nodeIndex].prefixLength;
      const auto position = mismatch(
          nodes_[nodeIndex].prefix.data(),
          prefixLength,
          key.data() + depth,
          kKeyBytes - depth);
      if (position != prefixLength) {
        // Splits the prefix: a node of 4 children takes the bytes before
        // the mismatch, and the node keeps the bytes after it.
        auto node4 = makeNode(NodeType::kNode4, position);
        std::copy_n(
            nodes_[nodeIndex].prefix.begin(), position, node4.prefix.begin());
        const auto keyByte = nodes_[nodeIndex].prefix[position];
        auto node4Index = addNode(std::move(node4));
        node4Index = insertChild(node4Index, nodeIndex, keyByte);
        auto& node = nodes_[nodeIndex];
        node.prefixLength = static_cast<int8_t>(prefixLength - (position + 1));
        if (node.prefixLength > 0) {
          std::copy_n(
              node.prefix.begin() + position + 1,
              node.prefixLength,
              node.prefix.begin());
        } else {
          node.prefix.clear();
        }
        const auto leafIndex = addLeaf(key, containerIndex);
        return insertChild(node4Index, leafIndex, key[position + depth]);
      }
      depth += prefixLength;
    }
    const auto position = childPosition(nodes_[nodeIndex], key[depth]);
    if (position != kNoPosition) {
      const auto childIndex = childAt(nodes_[nodeIndex], position);
      const auto freshChild =
          insert(childIndex, key, depth + 1, containerIndex);
      if (freshChild != childIndex) {
        replaceChild(nodes_[nodeIndex], position, freshChild);
      }
      return nodeIndex;
    }
    const auto leafIndex = addLeaf(key, containerIndex);
    return insertChild(nodeIndex, leafIndex, key[depth]);
  }

  // Node.sortSmallByteArray: an insertion sort of the key bytes [left, right]
  // by unsigned value, moving the children with them.
  static void sortSmallByteArray(
      uint8_t* keyBytes,
      int32_t* children,
      int32_t left,
      int32_t right) {
    for (int32_t i = left, j = i; i < right; j = ++i) {
      const auto keyByte = keyBytes[i + 1];
      const auto childIndex = children[i + 1];
      while (keyByte < keyBytes[j]) {
        keyBytes[j + 1] = keyBytes[j];
        children[j + 1] = children[j];
        if (j-- == left) {
          break;
        }
      }
      keyBytes[j + 1] = keyByte;
      children[j + 1] = childIndex;
    }
  }

  // Node.copyPrefix.
  static void copyPrefix(const Node& source, Node& target) {
    target.prefixLength = source.prefixLength;
    target.prefix.assign(
        source.prefix.begin(), source.prefix.begin() + source.prefixLength);
  }

  // Node.insertLeaf: adds the child 'childIndex' of 'keyByte' to the inner
  // node 'nodeIndex', and returns the node that replaces it when it grows.
  int32_t insertChild(int32_t nodeIndex, int32_t childIndex, uint8_t keyByte) {
    auto& node = nodes_[nodeIndex];
    switch (node.type) {
      case NodeType::kNode4: {
        if (node.count < 4) {
          auto keyBytes = bigEndianBytes(node.keyBytes4);
          keyBytes[node.count] = keyByte;
          node.children[node.count] = childIndex;
          ++node.count;
          sortSmallByteArray(
              keyBytes.data(), node.children.data(), 0, node.count - 1);
          node.keyBytes4 = fromBigEndianBytes<uint32_t>(keyBytes.data());
          return nodeIndex;
        }
        auto node16 = makeNode(NodeType::kNode16, node.prefixLength);
        node16.count = 4;
        node16.keyBytes16First = static_cast<uint64_t>(node.keyBytes4) << 32;
        std::copy_n(node.children.begin(), 4, node16.children.begin());
        copyPrefix(node, node16);
        return insertChild(addNode(std::move(node16)), childIndex, keyByte);
      }
      case NodeType::kNode16: {
        if (node.count < 16) {
          std::array<uint8_t, 16> keyBytes{};
          const auto first = bigEndianBytes(node.keyBytes16First);
          const auto second = bigEndianBytes(node.keyBytes16Second);
          std::copy(first.begin(), first.end(), keyBytes.begin());
          std::copy(second.begin(), second.end(), keyBytes.begin() + 8);
          keyBytes[node.count] = keyByte;
          node.children[node.count] = childIndex;
          sortSmallByteArray(
              keyBytes.data(), node.children.data(), 0, node.count);
          ++node.count;
          node.keyBytes16First = fromBigEndianBytes<uint64_t>(keyBytes.data());
          if (node.count > 8) {
            node.keyBytes16Second =
                fromBigEndianBytes<uint64_t>(keyBytes.data() + 8);
          }
          return nodeIndex;
        }
        auto node48 = makeNode(NodeType::kNode48, node.prefixLength);
        const auto first = bigEndianBytes(node.keyBytes16First);
        const auto second = bigEndianBytes(node.keyBytes16Second);
        for (int32_t i = 0; i < 16; ++i) {
          setNode48Slot(
              node48,
              i < 8 ? first[i] : second[i - 8],
              static_cast<uint8_t>(i));
          node48.children[i] = node.children[i];
        }
        copyPrefix(node, node48);
        node48.count = node.count;
        return insertChild(addNode(std::move(node48)), childIndex, keyByte);
      }
      case NodeType::kNode48: {
        if (node.count < 48) {
          int32_t slot = node.count;
          if (node.children[slot] != kNoNode) {
            slot = 0;
            while (slot < 48 && node.children[slot] != kNoNode) {
              ++slot;
            }
            if (slot == 48) {
              VELOX_USER_FAIL("Node of 48 children has no free slot");
            }
          }
          node.children[slot] = childIndex;
          setNode48Slot(node, keyByte, static_cast<uint8_t>(slot));
          ++node.count;
          return nodeIndex;
        }
        auto node256 = makeNode(NodeType::kNode256, node.prefixLength);
        for (int32_t key = 0; key < 256; ++key) {
          const auto slot = node48Slot(node, key);
          if (slot != kNoSlot) {
            node256.children[key] = node.children[slot];
            bits::setBit(node256.mask.data(), key);
          }
        }
        node256.count = node.count;
        copyPrefix(node, node256);
        return insertChild(addNode(std::move(node256)), childIndex, keyByte);
      }
      case NodeType::kNode256:
        ++node.count;
        node.children[keyByte] = childIndex;
        bits::setBit(node.mask.data(), keyByte);
        return nodeIndex;
      case NodeType::kLeaf:
        break;
    }
    VELOX_UNREACHABLE();
  }

  // Node.serialize: the header, the body, then for an inner node its
  // children in key order.
  void serializeNode(int32_t nodeIndex, std::string& bytes) const {
    const auto& node = nodes_[nodeIndex];
    appendLittleEndian(static_cast<uint8_t>(node.type), bytes);
    appendLittleEndian(node.count, bytes);
    appendLittleEndian(node.prefixLength, bytes);
    if (node.prefixLength > 0) {
      bytes.append(
          reinterpret_cast<const char*>(node.prefix.data()), node.prefixLength);
    }
    switch (node.type) {
      case NodeType::kNode4:
        appendLittleEndian(node.keyBytes4, bytes);
        break;
      case NodeType::kNode16:
        appendLittleEndian(node.keyBytes16First, bytes);
        appendLittleEndian(node.keyBytes16Second, bytes);
        break;
      case NodeType::kNode48:
      case NodeType::kNode256:
        for (const auto word : node.mask) {
          appendLittleEndian(word, bytes);
        }
        break;
      case NodeType::kLeaf:
        bytes.append(reinterpret_cast<const char*>(node.key.data()), kKeyBytes);
        appendLittleEndian(node.containerIndex, bytes);
        return;
    }
    forEachChild(node, [&](int32_t child) {
      VELOX_CHECK_NE(child, kNoNode);
      serializeNode(child, bytes);
    });
  }

  std::vector<Node> nodes_;
  int32_t root_{kNoNode};
  // Art.keySize.
  int64_t keySize_{0};
  // Containers.containerArrays: the slots of the store, std::nullopt for an
  // empty slot.
  std::vector<std::vector<std::optional<RoaringContainer>>> containers_;
  // Containers.containerSize, firstLevelIdx and secondLevelIdx: the number of
  // containers and the index of the last one added.
  int64_t containerSize_{0};
  int32_t firstLevelIndex_{-1};
  int32_t secondLevelIndex_{0};
};

} // namespace

// static
std::unique_ptr<PaimonRoaringBitmap> PaimonRoaringBitmap::create(Type type) {
  if (type == Type::k64Bit) {
    return std::make_unique<PaimonRoaringBitmap64>();
  }
  return std::make_unique<PaimonRoaringBitmap32>();
}

// static
std::unique_ptr<PaimonRoaringBitmap> PaimonRoaringBitmap::deserialize(
    Type type,
    std::string_view data) {
  if (type == Type::k64Bit) {
    return std::make_unique<PaimonRoaringBitmap64>(data);
  }
  return std::make_unique<PaimonRoaringBitmap32>(data);
}

} // namespace facebook::velox::connector::paimon
