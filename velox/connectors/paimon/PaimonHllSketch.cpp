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
#include "velox/connectors/paimon/PaimonHllSketch.h"

#include <folly/io/Cursor.h>
#include <folly/io/IOBuf.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <optional>
#include <variant>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/ByteStream.h"

namespace facebook::velox::connector::paimon {
namespace {

// The preamble of a serialized sketch, Java's hll PreambleUtil.
constexpr size_t kPreIntsByte{0};
constexpr size_t kSerVerByte{1};
constexpr size_t kFamilyByte{2};
constexpr size_t kLgKByte{3};
// The log2 size of the hash table of a set, or of the exceptions of an HLL_4
// sketch.
constexpr size_t kLgArrByte{4};
constexpr size_t kFlagsByte{5};
// The coupon count of a list, and the smallest register value in HLL mode.
constexpr size_t kListCountByte{6};
constexpr size_t kCurMinByte{6};
constexpr size_t kModeByte{7};
constexpr size_t kListIntArrStart{8};
constexpr size_t kHashSetCountInt{8};
constexpr size_t kHashSetIntArrStart{12};
// HLL mode keeps the doubles hipAccum, kxq0 and kxq1, then the ints
// numAtCurMin and auxCount, then the registers.
constexpr size_t kHipAccumDouble{8};
constexpr size_t kHllByteArrStart{40};
constexpr uint8_t kPreIntsMask{0x3f};
constexpr uint8_t kSerVer{1};
constexpr uint8_t kHllFamily{7};
// The largest id of Java's Family.idToFamily.
constexpr int kMaxFamilyId{18};
constexpr uint8_t kEmptyFlag{1 << 2};
constexpr uint8_t kCompactFlag{1 << 3};
constexpr uint8_t kOutOfOrderFlag{1 << 4};
constexpr uint8_t kRebuildCurMinNumKxQFlag{1 << 5};
constexpr int kMinLgK{4};
constexpr int kMaxLgK{21};
constexpr int kLgInitListSize{3};
constexpr int kLgInitSetSize{5};
// A coupon keeps a slot in its low 26 bits and a register value above them.
constexpr int kKeyBits26{26};
constexpr int32_t kKeyMask26{(1 << kKeyBits26) - 1};
// An HLL_4 register of this value keeps its value among the exceptions.
constexpr int kAuxToken{15};
// HllUtil.LG_AUX_ARR_INTS: the log2 size of the hash table the exceptions of
// an HLL_4 sketch start with, by lgK.
constexpr std::array<int, 27> kLgAuxArrInts{
    0, 2, 2, 2, 2,  2,  2,  3,  3,  3,  4,  4,  5,  5,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
};
// CouponMapping.xArr and yArr: the estimates of numbers of coupons, which a
// list or a set promoting to HLL mode starts its HIP estimate with.
constexpr std::array<double, 40> kCouponCounts{
    0.0,         1.0,         20.0,        400.0,       8'000.0,
    160'000.0,   300'000.0,   600'000.0,   900'000.0,   1'200'000.0,
    1'500'000.0, 1'800'000.0, 2'100'000.0, 2'400'000.0, 2'700'000.0,
    3'000'000.0, 3'300'000.0, 3'600'000.0, 3'900'000.0, 4'200'000.0,
    4'500'000.0, 4'800'000.0, 5'100'000.0, 5'400'000.0, 5'700'000.0,
    6'000'000.0, 6'300'000.0, 6'600'000.0, 6'900'000.0, 7'200'000.0,
    7'500'000.0, 7'800'000.0, 8'100'000.0, 8'400'000.0, 8'700'000.0,
    9'000'000.0, 9'300'000.0, 9'600'000.0, 9'900'000.0, 1.02E7,
};
constexpr std::array<double, 40> kCouponEstimates{
    0.0,
    1.0,
    20.00000094374026,
    400.0003963713384,
    8'000.158929460209,
    160'063.60677637596,
    300'223.70715976635,
    600'895.593385617,
    902'016.8065120955,
    1'203'588.498319951,
    1'505'611.8245524743,
    1'808'087.9449319066,
    2'111'018.0231759353,
    2'414'403.22701425,
    2'718'244.728205189,
    3'022'543.702552454,
    3'327'301.329921909,
    3'632'518.794258454,
    3'938'197.283602969,
    4'244'337.990109356,
    4'550'942.110061649,
    4'858'010.843891189,
    5'165'545.396193897,
    5'473'546.975747645,
    5'782'016.7955296505,
    6'090'956.072734016,
    6'400'366.028789296,
    6'710'247.889376201,
    7'020'602.884445314,
    7'331'432.248234972,
    7'642'737.219289148,
    7'954'519.0404754765,
    8'266'778.959003342,
    8'579'518.226442046,
    8'892'738.098739047,
    9'206'439.836238328,
    9'520'624.703698829,
    9'835'293.97031292,
    1.0150448909725029E7,
    1.0466090800050326E7,
};

// Java's CurMode.
enum class Mode { kList, kSet, kHll };

// Java's TgtHllType: registers of 4, 6 and 8 bits.
enum class Type { kHll4, kHll6, kHll8 };

std::string_view modeName(Mode mode) {
  switch (mode) {
    case Mode::kList:
      return "LIST";
    case Mode::kSet:
      return "SET";
    case Mode::kHll:
      return "HLL";
    default:
      VELOX_FAIL("Unknown Mode: {}", static_cast<int>(mode));
  }
}

int preambleInts(Mode mode) {
  switch (mode) {
    case Mode::kList:
      return 2;
    case Mode::kSet:
      return 3;
    case Mode::kHll:
      return 10;
    default:
      VELOX_FAIL("Unknown Mode: {}", static_cast<int>(mode));
  }
}

// Java's int arithmetic: shifts take their distance modulo 32, and results
// wrap around.
int32_t shiftLeft(int32_t value, int shift) {
  return static_cast<int32_t>(static_cast<uint32_t>(value) << (shift & 31));
}

int32_t unsignedShiftRight(int32_t value, int shift) {
  return static_cast<int32_t>(static_cast<uint32_t>(value) >> (shift & 31));
}

int32_t wrappingAdd(int32_t lhs, int32_t rhs) {
  return static_cast<int32_t>(
      static_cast<uint32_t>(lhs) + static_cast<uint32_t>(rhs));
}

int32_t wrappingMultiply(int32_t lhs, int32_t rhs) {
  return static_cast<int32_t>(
      static_cast<uint32_t>(lhs) * static_cast<uint32_t>(rhs));
}

// (1 << bits) - 1.
int32_t lowBitsMask(int bits) {
  return wrappingAdd(shiftLeft(1, bits), -1);
}

// HllUtil.pair: a coupon of 'slot' and 'value'.
int32_t pair(int32_t slot, int value) {
  return shiftLeft(value, kKeyBits26) | (slot & kKeyMask26);
}

int pairValue(int32_t coupon) {
  return unsignedShiftRight(coupon, kKeyBits26);
}

int32_t pairLow26(int32_t coupon) {
  return coupon & kKeyMask26;
}

// HllUtil.invPow2: 2^-exponent.
double invPow2(int exponent) {
  return std::bit_cast<double>(static_cast<uint64_t>(1'023 - exponent) << 52);
}

// Java's Double.toString of an int: decimal below 10^7 in magnitude, and
// computerized scientific notation from there.
std::string javaDoubleToString(int32_t value) {
  if (value > -10'000'000 && value < 10'000'000) {
    return std::to_string(value) + ".0";
  }
  const auto digits = std::to_string(std::abs(int64_t{value}));
  const auto lastDigit = digits.find_last_not_of('0');
  return (value < 0 ? "-" : "") + digits.substr(0, 1) + "." +
      (lastDigit == 0 ? "0" : digits.substr(1, lastDigit)) + "E" +
      std::to_string(digits.size() - 1);
}

void checkSize(std::string_view sketch, uint64_t numBytes) {
  VELOX_USER_CHECK_LE(
      numBytes,
      sketch.size(),
      "Truncated HLL sketch: needs {} bytes, has {}",
      numBytes,
      sketch.size());
}

// The number of ints of a hash table of 2^lgArr slots, which Java fails to
// allocate for a negative number.
int32_t tableSize(int lgArr) {
  const auto size = shiftLeft(1, lgArr);
  VELOX_USER_CHECK_GE(size, 0, "Invalid HLL sketch lgArr: {}", lgArr);
  return size;
}

// HllUtil.LG_AUX_ARR_INTS[lgK], which Java fails to index past lgK 26.
int initialLgAuxArrInts(int lgK) {
  VELOX_USER_CHECK_GE(lgK, 0, "Invalid HLL sketch lgK: {}", lgK);
  VELOX_USER_CHECK_LT(
      lgK,
      static_cast<int>(kLgAuxArrInts.size()),
      "Invalid HLL sketch lgK: {}",
      lgK);
  return kLgAuxArrInts[lgK];
}

// HllArray.hll4ArrBytes, hll6ArrBytes and hll8ArrBytes, which Java fails to
// allocate the registers of for a negative number.
int32_t registerBytes(Type type, int lgK) {
  int32_t numBytes;
  switch (type) {
    case Type::kHll4:
      numBytes = shiftLeft(1, lgK - 1);
      break;
    case Type::kHll6:
      numBytes =
          unsignedShiftRight(wrappingMultiply(shiftLeft(1, lgK), 3), 2) + 1;
      break;
    case Type::kHll8:
      numBytes = shiftLeft(1, lgK);
      break;
    default:
      VELOX_FAIL("Unknown Type: {}", static_cast<int>(type));
  }
  VELOX_USER_CHECK_GE(numBytes, 0, "Invalid HLL sketch lgK: {}", lgK);
  return numBytes;
}

// Util.ceilingIntPowerOf2.
int32_t ceilingIntPowerOf2(int32_t value) {
  constexpr int32_t kTopIntPowerOf2{1 << 30};
  if (value <= 1) {
    return 1;
  }
  if (value >= kTopIntPowerOf2) {
    return kTopIntPowerOf2;
  }
  return static_cast<int32_t>(
      std::bit_floor(static_cast<uint32_t>(value - 1) << 1));
}

// Util.exactLog2OfLong of an int.
int exactLog2(int32_t powerOf2) {
  VELOX_USER_CHECK_GT(
      powerOf2, 0, "Argument 'powerOf2' must be a positive power of 2.");
  VELOX_USER_CHECK_EQ(
      powerOf2 & (powerOf2 - 1),
      0,
      "Argument 'powerOf2' must be a positive power of 2.");
  return std::countr_zero(static_cast<uint32_t>(powerOf2));
}

// PreambleUtil.computeLgArr: the log2 size of the hash table of a set or of
// the exceptions of an HLL_4 sketch of 'count' coupons, whose compact image
// does not keep it.
int computeLgArr(Mode mode, int32_t count, int lgK) {
  int32_t ceilPwr2 = ceilingIntPowerOf2(count);
  if (wrappingMultiply(4, count) > wrappingMultiply(3, ceilPwr2)) {
    ceilPwr2 = shiftLeft(ceilPwr2, 1);
  }
  if (mode == Mode::kSet) {
    return std::max(kLgInitSetSize, exactLog2(ceilPwr2));
  }
  // Java reads the table before it checks the power of 2.
  const int lgInitAuxArrInts = initialLgAuxArrInts(lgK);
  return std::max(lgInitAuxArrInts, exactLog2(ceilPwr2));
}

// CubicInterpolation.usingXAndYTables of CouponMapping, of a coupon count:
// AbstractCoupons.getEstimate.
double couponEstimate(int32_t count) {
  const double x = count;
  VELOX_USER_CHECK_GE(
      x,
      kCouponCounts.front(),
      "X value out of range: {}",
      javaDoubleToString(count));
  VELOX_USER_CHECK_LE(
      x,
      kCouponCounts.back(),
      "X value out of range: {}",
      javaDoubleToString(count));
  if (x == kCouponCounts.back()) {
    return std::max(kCouponEstimates.back(), x);
  }
  // Java's recursive findStraddle.
  size_t left{0};
  size_t right{kCouponCounts.size() - 1};
  while (left + 1 != right) {
    const size_t middle = left + (right - left) / 2;
    if (kCouponCounts[middle] <= x) {
      left = middle;
    } else {
      right = middle;
    }
  }
  // Interpolates through the 4 points around x, those at the ends shifted
  // into the tables.
  const size_t offset = left == 0        ? 0
      : left == kCouponCounts.size() - 2 ? left - 2
                                         : left - 1;
  const double x0 = kCouponCounts[offset];
  const double x1 = kCouponCounts[offset + 1];
  const double x2 = kCouponCounts[offset + 2];
  const double x3 = kCouponCounts[offset + 3];
  const double l0Numer = (x - x1) * (x - x2) * (x - x3);
  const double l1Numer = (x - x0) * (x - x2) * (x - x3);
  const double l2Numer = (x - x0) * (x - x1) * (x - x3);
  const double l3Numer = (x - x0) * (x - x1) * (x - x2);
  const double l0Denom = (x0 - x1) * (x0 - x2) * (x0 - x3);
  const double l1Denom = (x1 - x0) * (x1 - x2) * (x1 - x3);
  const double l2Denom = (x2 - x0) * (x2 - x1) * (x2 - x3);
  const double l3Denom = (x3 - x0) * (x3 - x1) * (x3 - x2);
  const double term0 = (kCouponEstimates[offset] * l0Numer) / l0Denom;
  const double term1 = (kCouponEstimates[offset + 1] * l1Numer) / l1Denom;
  const double term2 = (kCouponEstimates[offset + 2] * l2Numer) / l2Denom;
  const double term3 = (kCouponEstimates[offset + 3] * l3Numer) / l3Denom;
  return std::max(term0 + term1 + term2 + term3, x);
}

// Java's CouponList in list mode and CouponHashSet in set mode: coupons, which
// a list keeps in the order it takes them, and a set in a hash table of
// 2^lgArr slots.
struct Coupons {
  // An empty list or set, CouponList(lgK, type, mode).
  static Coupons make(int lgK, Type type, Mode mode) {
    const int lgArr = mode == Mode::kList ? kLgInitListSize : kLgInitSetSize;
    return {lgK, type, mode, lgArr, 0, std::vector<int32_t>(1 << lgArr)};
  }

  int lgK;
  Type type;
  Mode mode;
  int lgArr;
  int32_t count;
  std::vector<int32_t> array;
};

// HeapAuxHashMap.find: the index of 'slot' in the hash table of exceptions
// 'array', or the bitwise complement of the empty index it goes to.
int32_t findAux(
    const std::vector<int32_t>& array,
    int lgAuxArrInts,
    int lgK,
    int32_t slot) {
  const int32_t auxArrMask = lowBitsMask(lgAuxArrInts);
  const int32_t configKMask = lowBitsMask(lgK);
  int32_t probe = slot & auxArrMask;
  const int32_t loopIndex = probe;
  do {
    const int32_t value = array[probe];
    if (value == 0) {
      return ~probe;
    }
    if (slot == (value & configKMask)) {
      return probe;
    }
    const int32_t stride = unsignedShiftRight(slot, lgAuxArrInts) | 1;
    probe = wrappingAdd(probe, stride) & auxArrMask;
  } while (probe != loopIndex);
  VELOX_USER_FAIL("Key not found and no empty slots!");
}

// Java's HeapAuxHashMap: the exceptions of an HLL_4 sketch, coupons of the
// slots whose registers are 15 or more above curMin, in a hash table that
// grows once 3/4 full.
struct AuxHashMap {
  AuxHashMap(int lgAuxArrInts, int lgK)
      : lgK{lgK}, lgAuxArrInts{lgAuxArrInts}, array(tableSize(lgAuxArrInts)) {}

  // Fails for a slot that the map has.
  void mustAdd(int32_t slot, int value) {
    const auto index = findAux(array, lgAuxArrInts, lgK, slot);
    const auto coupon = pair(slot, value);
    VELOX_USER_CHECK_LT(
        index,
        0,
        "Found a slotNo that should not be there: SlotNo: {}, Value: {}",
        pairLow26(coupon),
        pairValue(coupon));
    array[~index] = coupon;
    auxCount = wrappingAdd(auxCount, 1);
    if (wrappingMultiply(4, auxCount) >
        wrappingMultiply(3, static_cast<int32_t>(array.size()))) {
      growAuxSpace();
    }
  }

  // Fails for a slot that the map does not have.
  int mustFindValueFor(int32_t slot) const {
    const auto index = findAux(array, lgAuxArrInts, lgK, slot);
    VELOX_USER_CHECK_GE(index, 0, "SlotNo not found: {}", slot);
    return pairValue(array[index]);
  }

  int lgK;
  int lgAuxArrInts;
  int32_t auxCount{0};
  std::vector<int32_t> array;

 private:
  void growAuxSpace() {
    const auto oldArray = std::move(array);
    const int32_t configKMask = lowBitsMask(lgK);
    ++lgAuxArrInts;
    array = std::vector<int32_t>(tableSize(lgAuxArrInts));
    for (const auto coupon : oldArray) {
      if (coupon == 0) {
        continue;
      }
      const auto index =
          findAux(array, lgAuxArrInts, lgK, coupon & configKMask);
      // Two coupons of a slot fit an lgK above 26 only, which Java fails to
      // move.
      VELOX_USER_CHECK_LT(index, 0, "Invalid HLL sketch lgK: {}", lgK);
      array[~index] = coupon;
    }
  }
};

// Java's Hll4Array, Hll6Array and Hll8Array: 2^lgK registers of 4, 6 or 8
// bits, which keep the largest value of their slots, and the HIP estimate
// and KxQ registers that coupons update incrementally. An HLL_4 register
// keeps its value less curMin, or 15 for an exception.
struct HllArray {
  HllArray(int lgK, Type type)
      : lgK{lgK},
        type{type},
        numAtCurMin{shiftLeft(1, lgK)},
        kxq0{static_cast<double>(shiftLeft(1, lgK))},
        registers(registerBytes(type, lgK)) {}

  int32_t numSlots() const {
    return shiftLeft(1, lgK);
  }

  // getSlotValue.
  int slotValue(int32_t slot) const {
    switch (type) {
      case Type::kHll4: {
        const int nibble =
            (registers[unsignedShiftRight(slot, 1)] >> ((slot & 1) * 4)) & 15;
        if (nibble != kAuxToken) {
          return nibble + curMin;
        }
        // Java fails with a NullPointerException for no exceptions.
        VELOX_USER_CHECK(auxHashMap.has_value(), "SlotNo not found: {}", slot);
        return auxHashMap->mustFindValueFor(slot);
      }
      case Type::kHll6: {
        // Java reads the 2 bytes a register starts in, which the register of
        // lgK 0 has 1 of.
        const int32_t startBit = wrappingMultiply(slot, 6);
        const auto byteIndex =
            static_cast<size_t>(unsignedShiftRight(startBit, 3));
        VELOX_USER_CHECK_LT(
            byteIndex + 1, registers.size(), "Invalid HLL sketch lgK: {}", lgK);
        const int bits = registers[byteIndex] | (registers[byteIndex + 1] << 8);
        return (bits >> (startBit & 7)) & 63;
      }
      case Type::kHll8:
        return registers[slot] & 63;
      default:
        VELOX_FAIL("Unknown Type: {}", static_cast<int>(type));
    }
  }

  // Hll4Array.putNibble.
  void putNibble(int32_t slot, int value) {
    auto& byte = registers[unsignedShiftRight(slot, 1)];
    if ((slot & 1) == 0) {
      byte = static_cast<uint8_t>((byte & 0xf0) | (value & 15));
    } else {
      byte = static_cast<uint8_t>((byte & 15) | ((value << 4) & 0xf0));
    }
  }

  // An out-of-order sketch drops its HIP estimate.
  void putOutOfOrder(bool newOutOfOrder) {
    if (newOutOfOrder) {
      hipAccum = 0;
    }
    outOfOrder = newOutOfOrder;
  }

  int lgK;
  Type type;
  bool outOfOrder{false};
  // Flag bit 5: KxQ registers, curMin and numAtCurMin that an off-heap union
  // leaves stale, which the union rebuilds before its result.
  bool rebuildCurMinNumKxQ{false};
  int curMin{0};
  int32_t numAtCurMin;
  double hipAccum{0};
  double kxq0;
  double kxq1{0};
  std::vector<uint8_t> registers;
  std::optional<AuxHashMap> auxHashMap;
};

// A heap sketch, HllSketchImpl.
using Sketch = std::variant<Coupons, HllArray>;

int lgConfigK(const Sketch& sketch) {
  return std::visit([](const auto& impl) { return impl.lgK; }, sketch);
}

Mode curMode(const Sketch& sketch) {
  const auto* coupons = std::get_if<Coupons>(&sketch);
  return coupons != nullptr ? coupons->mode : Mode::kHll;
}

// Sketches in HLL mode are never empty.
bool isEmpty(const Sketch& sketch) {
  const auto* coupons = std::get_if<Coupons>(&sketch);
  return coupons != nullptr && coupons->count == 0;
}

// AbstractCoupons.find: the index of 'coupon' in the hash table 'array' of
// 2^lgArr slots, or the bitwise complement of the empty index it goes to.
int32_t
findCoupon(const std::vector<int32_t>& array, int lgArr, int32_t coupon) {
  const auto arrayMask = static_cast<int32_t>(array.size()) - 1;
  int32_t probe = coupon & arrayMask;
  const int32_t loopIndex = probe;
  do {
    const int32_t value = array[probe];
    if (value == 0) {
      return ~probe;
    }
    if (value == coupon) {
      return probe;
    }
    const int32_t stride = unsignedShiftRight(coupon & kKeyMask26, lgArr) | 1;
    probe = wrappingAdd(probe, stride) & arrayMask;
  } while (probe != loopIndex);
  VELOX_USER_FAIL("Key not found and no empty slots!");
}

// CouponHashSet.growHashSet.
std::vector<int32_t> growHashSet(const std::vector<int32_t>& array, int lgArr) {
  std::vector<int32_t> grownArray(tableSize(lgArr));
  for (const auto coupon : array) {
    if (coupon == 0) {
      continue;
    }
    const auto index = findCoupon(grownArray, lgArr, coupon);
    VELOX_USER_CHECK_LT(index, 0, "Error: found duplicate.");
    grownArray[~index] = coupon;
  }
  return grownArray;
}

// CouponHashSet.couponUpdate up to its promotion: returns whether the set,
// 3/4 full at 2^(lgK - 3) slots, is to promote to HLL mode.
bool insertCoupon(int32_t coupon, Coupons& set) {
  const auto index = findCoupon(set.array, set.lgArr, coupon);
  if (index >= 0) {
    return false;
  }
  set.array[~index] = coupon;
  set.count = wrappingAdd(set.count, 1);
  if (wrappingMultiply(4, set.count) <=
      wrappingMultiply(3, shiftLeft(1, set.lgArr))) {
    return false;
  }
  if (set.lgArr == set.lgK - 3) {
    return true;
  }
  ++set.lgArr;
  set.array = growHashSet(set.array, set.lgArr);
  return false;
}

// AbstractHllArray.hipAndKxQIncrementalUpdate of a register that goes from
// 'oldValue' to 'newValue'.
void hipAndKxQIncrementalUpdate(int oldValue, int newValue, HllArray& hll) {
  double kxq0 = hll.kxq0;
  double kxq1 = hll.kxq1;
  hll.hipAccum += static_cast<double>(shiftLeft(1, hll.lgK)) / (kxq0 + kxq1);
  if (oldValue < 32) {
    kxq0 -= invPow2(oldValue);
    hll.kxq0 = kxq0;
  } else {
    kxq1 -= invPow2(oldValue);
    hll.kxq1 = kxq1;
  }
  if (newValue < 32) {
    kxq0 += invPow2(newValue);
    hll.kxq0 = kxq0;
  } else {
    kxq1 += invPow2(newValue);
    hll.kxq1 = kxq1;
  }
}

// Hll8Array.updateSlotWithKxQ, where numAtCurMin counts the empty registers.
void updateSlotWithKxQ(int32_t slot, int value, HllArray& hll8) {
  const int oldValue = hll8.registers[slot] & 63;
  if (value <= oldValue) {
    return;
  }
  hll8.registers[slot] = static_cast<uint8_t>(value & 63);
  hipAndKxQIncrementalUpdate(oldValue, value, hll8);
  if (oldValue == 0) {
    hll8.numAtCurMin = wrappingAdd(hll8.numAtCurMin, -1);
  }
}

// Hll8Array.updateSlotNoKxQ, which keeps the low 8 bits of the larger value.
void updateSlotNoKxQ(int32_t slot, int value, HllArray& hll8) {
  const int oldValue = hll8.registers[slot] & 63;
  hll8.registers[slot] = static_cast<uint8_t>(std::max(value, oldValue));
}

// HllArray.couponUpdate of an HLL_8 sketch, the type of the union's sketches.
void hllCouponUpdate(int32_t coupon, HllArray& hll8) {
  updateSlotWithKxQ(coupon & lowBitsMask(hll8.lgK), pairValue(coupon), hll8);
}

// AbstractCoupons.promoteHeapListOrSetToHll, whose HIP estimate starts from
// the estimate of its coupons.
HllArray promoteToHll(const Coupons& coupons) {
  HllArray hll(coupons.lgK, coupons.type);
  for (const auto coupon : coupons.array) {
    if (coupon != 0) {
      hllCouponUpdate(coupon, hll);
    }
  }
  hll.hipAccum = couponEstimate(coupons.count);
  return hll;
}

// CouponList.promoteHeapListToSet. A set of 8 coupons neither grows nor
// promotes.
Coupons promoteListToSet(const Coupons& list) {
  auto set = Coupons::make(list.lgK, list.type, Mode::kSet);
  for (int32_t i = 0; i < list.count; ++i) {
    insertCoupon(list.array[i], set);
  }
  return set;
}

// HllSketch.couponUpdate of a union sketch, which promotes a list of 8
// coupons to a set, or to HLL mode below lgK 8, and a set to HLL mode.
void couponUpdate(int32_t coupon, Sketch& sketch) {
  if (pairValue(coupon) == 0) {
    return;
  }
  if (auto* hll = std::get_if<HllArray>(&sketch); hll != nullptr) {
    hllCouponUpdate(coupon, *hll);
    return;
  }
  auto& coupons = std::get<Coupons>(sketch);
  if (coupons.mode == Mode::kSet) {
    if (insertCoupon(coupon, coupons)) {
      sketch = promoteToHll(coupons);
    }
    return;
  }
  // The list of the union promotes before it fills up, so it has an empty
  // index.
  for (auto& listCoupon : coupons.array) {
    if (listCoupon == coupon) {
      return;
    }
    if (listCoupon != 0) {
      continue;
    }
    listCoupon = coupon;
    ++coupons.count;
    if (coupons.count < static_cast<int32_t>(coupons.array.size())) {
      return;
    }
    if (coupons.lgK < 8) {
      sketch = promoteToHll(coupons);
    } else {
      sketch = promoteListToSet(coupons);
    }
    return;
  }
  VELOX_UNREACHABLE();
}

// AbstractCoupons.mergeTo.
void mergeTo(const Coupons& source, Sketch& target) {
  for (const auto coupon : source.array) {
    if (coupon != 0) {
      couponUpdate(coupon, target);
    }
  }
}

// Union.curMinAndNum: the smallest register value and the number of
// registers of it, as a coupon, which keeps the low 6 bits of the value and
// the low 26 bits of the number.
int32_t curMinAndNum(const HllArray& hll) {
  int curMin{64};
  int32_t numAtCurMin{0};
  for (int32_t slot = 0; slot < hll.numSlots(); ++slot) {
    const int value = hll.slotValue(slot);
    if (value > curMin) {
      continue;
    }
    if (value < curMin) {
      curMin = value;
      numAtCurMin = 1;
    } else {
      ++numAtCurMin;
    }
  }
  return pair(numAtCurMin, curMin);
}

// Conversions.convertToHll4, which rebuilds the KxQ registers, curMin and
// numAtCurMin, and keeps the HIP estimate.
HllArray convertToHll4(const HllArray& source) {
  HllArray hll4(source.lgK, Type::kHll4);
  hll4.putOutOfOrder(source.outOfOrder);
  const auto curMinAndNumAtCurMin = curMinAndNum(source);
  const int curMin = pairValue(curMinAndNumAtCurMin);
  for (int32_t slot = 0; slot < source.numSlots(); ++slot) {
    const int value = source.slotValue(slot);
    if (value == 0) {
      continue;
    }
    hipAndKxQIncrementalUpdate(0, value, hll4);
    if (value < curMin + kAuxToken) {
      hll4.putNibble(slot, value - curMin);
      continue;
    }
    hll4.putNibble(slot, kAuxToken);
    if (!hll4.auxHashMap.has_value()) {
      hll4.auxHashMap.emplace(initialLgAuxArrInts(source.lgK), source.lgK);
    }
    hll4.auxHashMap->mustAdd(slot, value);
  }
  hll4.curMin = curMin;
  hll4.numAtCurMin = pairLow26(curMinAndNumAtCurMin);
  hll4.hipAccum = source.hipAccum;
  return hll4;
}

// Conversions.convertToHll8, which rebuilds the KxQ registers and keeps the
// HIP estimate. numAtCurMin counts the registers of a value other than 0, of
// which a coupon keeps the low 6 bits.
HllArray convertToHll8(const HllArray& source) {
  HllArray hll8(source.lgK, Type::kHll8);
  hll8.putOutOfOrder(source.outOfOrder);
  int32_t numZeros = shiftLeft(1, source.lgK);
  for (int32_t slot = 0; slot < source.numSlots(); ++slot) {
    const int value = source.slotValue(slot);
    if (value != 0) {
      --numZeros;
      hllCouponUpdate(pair(slot, value), hll8);
    }
  }
  hll8.numAtCurMin = numZeros;
  hll8.hipAccum = source.hipAccum;
  return hll8;
}

// HllArray.copyAs.
HllArray copyAs(HllArray hll, Type type) {
  if (hll.type == type) {
    return hll;
  }
  return type == Type::kHll4 ? convertToHll4(hll) : convertToHll8(hll);
}

// Union.downsample: an HLL_8 sketch of 'lgK' of the registers of 'source',
// folded, with its HIP estimate and out-of-order flag.
HllArray downsample(const HllArray& source, int lgK) {
  HllArray hll8(lgK, Type::kHll8);
  for (int32_t slot = 0; slot < source.numSlots(); ++slot) {
    const int value = source.slotValue(slot);
    if (value != 0) {
      hllCouponUpdate(pair(slot, value), hll8);
    }
  }
  hll8.hipAccum = source.hipAccum;
  hll8.putOutOfOrder(source.outOfOrder);
  return hll8;
}

// Union.mergeHlltoHLLmode: the registers of 'source' into the HLL_8 'target',
// folded when 'sourceLgK' is above 'targetLgK'. Java compares HLL_8 registers
// as signed bytes, and reads HLL_4 and HLL_6 registers a byte and 3 bytes at
// a time.
void mergeHllToHllMode(
    const HllArray& source,
    int sourceLgK,
    int targetLgK,
    HllArray& target) {
  const int32_t sourceK = shiftLeft(1, sourceLgK);
  const bool fold = sourceLgK > targetLgK;
  const int32_t targetKMask = lowBitsMask(targetLgK);
  const auto targetSlot = [&](int32_t slot) {
    return fold ? slot & targetKMask : slot;
  };
  switch (source.type) {
    case Type::kHll4: {
      const auto valueAt = [&](int nibble, int32_t slot) {
        if (nibble != kAuxToken) {
          return nibble + source.curMin;
        }
        VELOX_USER_CHECK(
            source.auxHashMap.has_value(), "SlotNo not found: {}", slot);
        return source.auxHashMap->mustFindValueFor(slot);
      };
      size_t byteIndex{0};
      for (int32_t slot = 0; slot < sourceK; slot += 2) {
        const uint8_t byte = source.registers[byteIndex++];
        updateSlotNoKxQ(targetSlot(slot), valueAt(byte & 15, slot), target);
        updateSlotNoKxQ(
            targetSlot(slot + 1), valueAt(byte >> 4, slot + 1), target);
      }
      break;
    }
    case Type::kHll6: {
      size_t byteIndex{0};
      for (int32_t slot = 0; slot < sourceK; slot += 4) {
        VELOX_USER_CHECK_LE(
            byteIndex + 3,
            source.registers.size(),
            "Invalid HLL sketch lgK: {}",
            sourceLgK);
        const int byte1 = source.registers[byteIndex++];
        const int byte2 = source.registers[byteIndex++];
        const int byte3 = source.registers[byteIndex++];
        updateSlotNoKxQ(targetSlot(slot), byte1 & 63, target);
        updateSlotNoKxQ(
            targetSlot(slot + 1), (byte1 >> 6) | ((byte2 & 15) << 2), target);
        updateSlotNoKxQ(
            targetSlot(slot + 2), (byte2 >> 4) | ((byte3 & 3) << 4), target);
        updateSlotNoKxQ(targetSlot(slot + 3), byte3 >> 2, target);
      }
      break;
    }
    case Type::kHll8:
      for (int32_t slot = 0; slot < sourceK; ++slot) {
        auto& targetRegister = target.registers[targetSlot(slot)];
        targetRegister = static_cast<uint8_t>(std::max(
            static_cast<int8_t>(source.registers[slot]),
            static_cast<int8_t>(targetRegister)));
      }
      break;
    default:
      VELOX_FAIL("Unknown Type: {}", static_cast<int>(source.type));
  }
  target.rebuildCurMinNumKxQ = true;
}

// Union.checkRebuildCurMinNumKxQ: rebuilds the KxQ registers, curMin and
// numAtCurMin of an HLL_8 sketch that flag bit 5 marks stale, and keeps its
// HIP estimate.
void checkRebuildCurMinNumKxQ(HllArray& hll) {
  if (!hll.rebuildCurMinNumKxQ || hll.type != Type::kHll8) {
    return;
  }
  int curMin{64};
  int32_t numAtCurMin{0};
  double kxq0 = shiftLeft(1, hll.lgK);
  double kxq1{0};
  for (int32_t slot = 0; slot < hll.numSlots(); ++slot) {
    const int value = hll.slotValue(slot);
    if (value > 0) {
      if (value < 32) {
        kxq0 += invPow2(value) - 1.0;
      } else {
        kxq1 += invPow2(value) - 1.0;
      }
    }
    if (value > curMin) {
      continue;
    }
    if (value < curMin) {
      curMin = value;
      numAtCurMin = 1;
    } else {
      ++numAtCurMin;
    }
  }
  hll.kxq0 = kxq0;
  hll.kxq1 = kxq1;
  hll.curMin = curMin;
  hll.numAtCurMin = numAtCurMin;
  hll.rebuildCurMinNumKxQ = false;
}

// The first 8 bytes of a serialized sketch, whose fields sit at the k*Byte
// offsets.
using Preamble = std::array<uint8_t, 8>;

// HeapAuxHashMap.heapify of the 'auxCount' exceptions at 'auxStart', where
// 'stream' is. A compact image lists them, and an updatable image keeps their
// hash table, whose size it keeps in the lgArr byte. Java reads past the end
// of both, which Velox fails on.
AuxHashMap heapifyAux(
    std::string_view sketch,
    const Preamble& preamble,
    uint64_t auxStart,
    int lgK,
    int32_t auxCount,
    bool compact,
    ByteInputStream& stream) {
  const int lgAuxArrInts =
      compact ? computeLgArr(Mode::kHll, auxCount, lgK) : preamble[kLgArrByte];
  const int32_t numCoupons = compact ? auxCount : tableSize(lgAuxArrInts);
  checkSize(sketch, auxStart + 4 * static_cast<uint64_t>(numCoupons));
  AuxHashMap auxHashMap(lgAuxArrInts, lgK);
  const int32_t configKMask = lowBitsMask(lgK);
  for (int32_t i = 0; i < numCoupons; ++i) {
    const auto coupon = stream.read<int32_t>();
    if (!compact && coupon == 0) {
      continue;
    }
    auxHashMap.mustAdd(pairLow26(coupon) & configKMask, pairValue(coupon));
  }
  return auxHashMap;
}

// CouponList.heapifyList of a sketch whose 'stream' is past its preamble.
// Java checks neither the lgK nor the empty flag of a list.
Coupons heapifyList(
    std::string_view sketch,
    const Preamble& preamble,
    Type type,
    ByteInputStream& stream) {
  auto list = Coupons::make(preamble[kLgKByte], type, Mode::kList);
  list.count = preamble[kListCountByte];
  checkSize(sketch, kListIntArrStart + 4 * list.count);
  // Java fails to copy them into its array of 8.
  VELOX_USER_CHECK_LE(
      list.count,
      static_cast<int32_t>(list.array.size()),
      "Invalid HLL sketch list count: {}",
      list.count);
  for (int32_t i = 0; i < list.count; ++i) {
    list.array[i] = stream.read<int32_t>();
  }
  return list;
}

// CouponHashSet.heapifySet of a sketch whose 'stream' is past its preamble. A
// compact image lists the coupons, which a set of 32 slots takes one by one,
// and an updatable image keeps the hash table and count, which Java takes as
// they are. Java promotes a compact set as it takes its coupons, and drops
// the promotion, which fails for lgK above 26 only, and for 12,582,913
// coupons or more.
Coupons heapifySet(
    std::string_view sketch,
    const Preamble& preamble,
    Type type,
    ByteInputStream& stream) {
  auto set = Coupons::make(preamble[kLgKByte], type, Mode::kSet);
  const auto count = stream.read<int32_t>();
  int lgArr = preamble[kLgArrByte];
  if (lgArr < kLgInitSetSize) {
    lgArr = computeLgArr(Mode::kSet, count, set.lgK);
  }
  if ((preamble[kFlagsByte] & kCompactFlag) != 0) {
    if (count > 0) {
      checkSize(sketch, kHashSetIntArrStart + 4 * static_cast<uint64_t>(count));
    }
    for (int32_t i = 0; i < count; ++i) {
      insertCoupon(stream.read<int32_t>(), set);
    }
    return set;
  }
  const auto numSlots = tableSize(lgArr);
  checkSize(sketch, kHashSetIntArrStart + 4 * static_cast<uint64_t>(numSlots));
  set.lgArr = lgArr;
  set.count = count;
  set.array.resize(numSlots);
  for (int32_t i = 0; i < numSlots; ++i) {
    set.array[i] = stream.read<int32_t>();
  }
  return set;
}

// Hll4Array.heapify, Hll6Array.heapify and Hll8Array.heapify of a sketch whose
// 'stream' is past its preamble. Java ignores the exception count of HLL_6
// and HLL_8 sketches, and a count that is not positive.
HllArray heapifyHll(
    std::string_view sketch,
    const Preamble& preamble,
    Type type,
    bool checkRebuild,
    ByteInputStream& stream) {
  const int lgK = preamble[kLgKByte];
  checkSize(
      sketch,
      kHllByteArrStart + static_cast<uint64_t>(registerBytes(type, lgK)));
  HllArray hll(lgK, type);
  const auto flags = preamble[kFlagsByte];
  hll.putOutOfOrder((flags & kOutOfOrderFlag) != 0);
  hll.curMin = preamble[kCurMinByte];
  hll.hipAccum = stream.read<double>();
  hll.kxq0 = stream.read<double>();
  hll.kxq1 = stream.read<double>();
  hll.numAtCurMin = stream.read<int32_t>();
  const auto auxCount = stream.read<int32_t>();
  hll.rebuildCurMinNumKxQ = (flags & kRebuildCurMinNumKxQFlag) != 0;
  stream.readBytes(
      hll.registers.data(), static_cast<int32_t>(hll.registers.size()));
  if (type == Type::kHll4 && auxCount > 0) {
    hll.auxHashMap = heapifyAux(
        sketch,
        preamble,
        kHllByteArrStart + hll.registers.size(),
        lgK,
        auxCount,
        (flags & kCompactFlag) != 0,
        stream);
  }
  if (checkRebuild) {
    checkRebuildCurMinNumKxQ(hll);
  }
  return hll;
}

// PreambleUtil.extractTgtHllType.
Type extractType(const Preamble& preamble) {
  const int type = (preamble[kModeByte] >> 2) & 3;
  // Java fails to look up the type.
  VELOX_USER_CHECK_NE(type, 3, "Invalid HLL sketch type: {}", type);
  return static_cast<Type>(type);
}

// HllSketch.checkPreamble: the mode of a sketch of a valid preamble.
Mode checkPreamble(std::string_view sketch, const Preamble& preamble) {
  const int preInts = preamble[kPreIntsByte] & kPreIntsMask;
  checkSize(sketch, preInts * 4);
  const int serVer = preamble[kSerVerByte];
  const int family = preamble[kFamilyByte];
  const int modeOrdinal = preamble[kModeByte] & 3;
  // Java fails to look up the mode.
  VELOX_USER_CHECK_NE(
      modeOrdinal, 3, "Invalid HLL sketch mode: {}", modeOrdinal);
  const auto mode = static_cast<Mode>(modeOrdinal);
  if (family == kHllFamily && serVer == kSerVer &&
      preInts == preambleInts(mode)) {
    return mode;
  }
  // Java reports the preamble with the names of its family, of a signed
  // byte, and type, which fail for ids of none.
  const int familyId = static_cast<int8_t>(family);
  VELOX_USER_CHECK_GE(
      familyId, 1, "Possible Corruption: Illegal Family ID: {}", familyId);
  VELOX_USER_CHECK_LE(
      familyId,
      kMaxFamilyId,
      "Possible Corruption: Illegal Family ID: {}",
      familyId);
  extractType(preamble);
  VELOX_USER_FAIL(
      "Possible Corruption, Invalid Preamble: Preamble Ints: {}, SerVer: {}, "
      "Family ID: {}, Mode: {}",
      preInts,
      serVer,
      family,
      modeName(mode));
}

// HllSketch.heapify. Java rebuilds the stale KxQ registers, curMin and
// numAtCurMin of an HLL_8 sketch when 'checkRebuild' says.
Sketch heapify(std::string_view sketch, bool checkRebuild) {
  checkSize(sketch, sizeof(Preamble));
  // ByteRange takes a mutable buffer, which the stream only reads.
  BufferInputStream stream({ByteRange{
      const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(sketch.data())),
      static_cast<int64_t>(sketch.size()),
      0}});
  Preamble preamble;
  stream.readBytes(preamble.data(), preamble.size());
  const auto mode = checkPreamble(sketch, preamble);
  const auto type = extractType(preamble);
  switch (mode) {
    case Mode::kList:
      return heapifyList(sketch, preamble, type, stream);
    case Mode::kSet:
      return heapifySet(sketch, preamble, type, stream);
    case Mode::kHll:
      return heapifyHll(sketch, preamble, type, checkRebuild, stream);
    default:
      VELOX_FAIL("Unknown Mode: {}", static_cast<int>(mode));
  }
}

// ToByteArrayImpl.toHllByteArray of a compact HLL_4 sketch.
std::string toCompactByteArray(const HllArray& hll4) {
  const size_t auxStart = kHllByteArrStart + hll4.registers.size();
  const int32_t auxCount =
      hll4.auxHashMap.has_value() ? hll4.auxHashMap->auxCount : 0;
  std::string bytes(auxStart + 4 * static_cast<size_t>(auxCount), '\0');
  bytes[kPreIntsByte] = static_cast<char>(preambleInts(Mode::kHll));
  bytes[kSerVerByte] = static_cast<char>(kSerVer);
  bytes[kFamilyByte] = static_cast<char>(kHllFamily);
  bytes[kLgKByte] = static_cast<char>(hll4.lgK);
  uint8_t flags{kCompactFlag};
  if (hll4.outOfOrder) {
    flags |= kOutOfOrderFlag;
  }
  if (hll4.rebuildCurMinNumKxQ) {
    flags |= kRebuildCurMinNumKxQFlag;
  }
  bytes[kFlagsByte] = static_cast<char>(flags);
  bytes[kCurMinByte] = static_cast<char>(hll4.curMin);
  bytes[kModeByte] = static_cast<char>(Mode::kHll);
  folly::IOBuf buffer(folly::IOBuf::WRAP_BUFFER, bytes.data(), bytes.size());
  folly::io::RWPrivateCursor cursor(&buffer);
  cursor.skip(kHipAccumDouble);
  cursor.writeLE(hll4.hipAccum);
  cursor.writeLE(hll4.kxq0);
  cursor.writeLE(hll4.kxq1);
  cursor.writeLE(hll4.numAtCurMin);
  cursor.writeLE(auxCount);
  cursor.push(hll4.registers.data(), hll4.registers.size());
  if (!hll4.auxHashMap.has_value()) {
    return bytes;
  }
  bytes[kLgArrByte] = static_cast<char>(hll4.auxHashMap->lgAuxArrInts);
  for (const auto coupon : hll4.auxHashMap->array) {
    if (coupon != 0) {
      cursor.writeLE(coupon);
    }
  }
  return bytes;
}

// ToByteArrayImpl.toCouponByteArray of a compact list or set of type HLL_4.
// Java sizes the image by the count, with int arithmetic, and writes past its
// end for more coupons.
std::string toCompactByteArray(const Coupons& coupons) {
  const bool list = coupons.mode == Mode::kList;
  const auto dataStart =
      static_cast<int32_t>(list ? kListIntArrStart : kHashSetIntArrStart);
  const auto numCoupons = std::count_if(
      coupons.array.begin(), coupons.array.end(), [](auto coupon) {
        return coupon != 0;
      });
  const int32_t numBytes = wrappingAdd(dataStart, shiftLeft(coupons.count, 2));
  VELOX_USER_CHECK_GE(
      numBytes,
      dataStart + 4 * numCoupons,
      "Invalid HLL sketch coupon count: {} for {} coupons",
      coupons.count,
      numCoupons);
  std::string bytes(numBytes, '\0');
  bytes[kPreIntsByte] = static_cast<char>(preambleInts(coupons.mode));
  bytes[kSerVerByte] = static_cast<char>(kSerVer);
  bytes[kFamilyByte] = static_cast<char>(kHllFamily);
  bytes[kLgKByte] = static_cast<char>(coupons.lgK);
  bytes[kLgArrByte] = static_cast<char>(coupons.lgArr);
  bytes[kFlagsByte] =
      static_cast<char>((coupons.count == 0 ? kEmptyFlag : 0) | kCompactFlag);
  bytes[kModeByte] = static_cast<char>(coupons.mode);
  folly::IOBuf buffer(folly::IOBuf::WRAP_BUFFER, bytes.data(), bytes.size());
  folly::io::RWPrivateCursor cursor(&buffer);
  if (list) {
    bytes[kListCountByte] = static_cast<char>(coupons.count);
    cursor.skip(kListIntArrStart);
  } else {
    cursor.skip(kHashSetCountInt);
    cursor.writeLE(coupons.count);
  }
  for (const auto coupon : coupons.array) {
    if (coupon != 0) {
      cursor.writeLE(coupon);
    }
  }
  return bytes;
}

// Java's Union of heap sketches, whose gadget, the union's sketch, is of type
// HLL_8 and starts as an empty list of 'lgMaxK'.
class HllUnion {
 public:
  explicit HllUnion(int lgMaxK)
      : lgMaxK_{lgMaxK},
        gadget_{Coupons::make(lgMaxK, Type::kHll8, Mode::kList)} {}

  // Union.unionImpl.
  void update(Sketch source);

  // Union.getResult(HLL_4), serialized as HllSketch.toCompactByteArray does.
  std::string result();

 private:
  const int lgMaxK_;
  Sketch gadget_;
};

void HllUnion::update(Sketch source) {
  if (auto* coupons = std::get_if<Coupons>(&source); coupons != nullptr) {
    if (coupons->count == 0) {
      return;
    }
    // A set of the lgK of an empty gadget becomes the gadget.
    if (coupons->mode == Mode::kSet && isEmpty(gadget_) &&
        coupons->lgK == lgConfigK(gadget_)) {
      coupons->type = Type::kHll8;
      gadget_ = std::move(*coupons);
      return;
    }
    mergeTo(*coupons, gadget_);
    return;
  }
  auto& hll = std::get<HllArray>(source);
  const int gadgetLgK = lgConfigK(gadget_);
  const int gadgetMode =
      isEmpty(gadget_) ? 3 : static_cast<int>(curMode(gadget_));
  const int unionCase = (hll.lgK > lgMaxK_ ? 16 : 0) |
      (hll.lgK < gadgetLgK ? 8 : 0) | (gadgetMode << 1);
  switch (unionCase) {
    // A gadget of coupons merges into a copy of the source, or into the
    // source downsampled to lgMaxK.
    case 0:
    case 2:
    case 8:
    case 10:
    case 16:
    case 18: {
      Sketch result{
          unionCase < 16 ? copyAs(std::move(hll), Type::kHll8)
                         : downsample(hll, lgMaxK_)};
      mergeTo(std::get<Coupons>(gadget_), result);
      gadget_ = std::move(result);
      return;
    }
    // The source merges into a gadget in HLL mode, or into the gadget
    // downsampled to the lgK of the source, which becomes out of order.
    case 4:
    case 20: {
      auto& gadget = std::get<HllArray>(gadget_);
      mergeHllToHllMode(hll, hll.lgK, gadgetLgK, gadget);
      gadget.putOutOfOrder(true);
      return;
    }
    case 12: {
      auto result = downsample(std::get<HllArray>(gadget_), hll.lgK);
      mergeHllToHllMode(hll, hll.lgK, gadgetLgK, result);
      result.putOutOfOrder(true);
      gadget_ = std::move(result);
      return;
    }
    // A copy of the source, or the source downsampled to lgMaxK, replaces an
    // empty gadget.
    case 6:
    case 14:
      gadget_ = copyAs(std::move(hll), Type::kHll8);
      return;
    case 22:
      gadget_ = downsample(hll, lgMaxK_);
      return;
    default:
      VELOX_FAIL("Unexpected HLL union case: {}", unionCase);
  }
}

std::string HllUnion::result() {
  // Java rebuilds the stale KxQ registers, curMin and numAtCurMin of the
  // gadget first, which the conversion to HLL_4 rebuilds again.
  if (auto* hll = std::get_if<HllArray>(&gadget_); hll != nullptr) {
    return toCompactByteArray(copyAs(std::move(*hll), Type::kHll4));
  }
  return toCompactByteArray(std::get<Coupons>(gadget_));
}

} // namespace

std::string PaimonHllSketch::merge(
    std::string_view accumulator,
    std::string_view input) {
  auto accumulatorSketch = heapify(accumulator, /*checkRebuild=*/true);
  // Union.heapify of the input checks its lgK, of a signed byte.
  checkSize(input, kLgKByte + 1);
  const int lgMaxK = static_cast<int8_t>(input[kLgKByte]);
  VELOX_USER_CHECK_GE(
      lgMaxK,
      kMinLgK,
      "Log K must be between {} and {}, inclusive: {}",
      kMinLgK,
      kMaxLgK,
      lgMaxK);
  VELOX_USER_CHECK_LE(
      lgMaxK,
      kMaxLgK,
      "Log K must be between {} and {}, inclusive: {}",
      kMinLgK,
      kMaxLgK,
      lgMaxK);
  auto inputSketch = heapify(input, /*checkRebuild=*/false);
  HllUnion hllUnion(lgMaxK);
  hllUnion.update(std::move(inputSketch));
  hllUnion.update(std::move(accumulatorSketch));
  return hllUnion.result();
}

} // namespace facebook::velox::connector::paimon
