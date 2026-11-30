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

#include <folly/String.h>
#include <folly/lang/Bits.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::connector::paimon {
namespace {

constexpr int64_t kMaxTheta{std::numeric_limits<int64_t>::max()};

// The empty compact sketch, as DataSketches Java serializes it.
constexpr char kEmptySketch[]{"01030300001e0000"};

// Sketches in hex and the hex of the union Paimon Java 1.4.1's
// ThetaSketch.union returns for them.
struct MergeTestParam {
  std::string testName;
  std::string accumulator;
  std::string input;
  std::string expected;

  std::string debugString() const {
    return testName;
  }
};

void testMerge(const std::vector<MergeTestParam>& testSettings) {
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    EXPECT_EQ(
        folly::hexlify(
            PaimonThetaSketch::merge(
                folly::unhexlify(testData.accumulator),
                folly::unhexlify(testData.input))),
        testData.expected);
  }
}

// Sketches of serialization version 3, which DataSketches Java 4.2.0 writes:
// compact sketches, ordered or not, and update sketches, which serialize
// their hash table.
TEST(PaimonThetaSketchTest, merge) {
  testMerge({
      {"empty sketches",
       "01030300001e0000",
       "01030300001e0000",
       "01030300001e0000"},
      {"an empty accumulator",
       "01030300001e0000",
       "02030300001acc93030000000000803f15f97dcbbd86a105c397fc1281709d1e"
       "ba40b3c1da06695d",
       "02030300001acc93030000000000803f15f97dcbbd86a105c397fc1281709d1e"
       "ba40b3c1da06695d"},
      {"single items",
       "01030300003acc9315f97dcbbd86a105",
       "01030300003acc93c397fc1281709d1e",
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"the same single item",
       "01030300003acc93e0f48bea9983c37c",
       "01030300003acc93e0f48bea9983c37c",
       "01030300003acc93e0f48bea9983c37c"},
      {"an unordered sketch",
       "02030300000acc93050000000000803f15f97dcbbd86a105ba40b3c1da06695d"
       "bd3273724691cc1440de2ee1c9db3d08c397fc1281709d1e",
       "02030300001acc93060000000000803f40de2ee1c9db3d08698bb991b8685708"
       "fe162113fb98bc10bd3273724691cc141ad1300b998c2f22e0f48bea9983c37c",
       "02030300001acc93090000000000803f15f97dcbbd86a10540de2ee1c9db3d08"
       "698bb991b8685708fe162113fb98bc10bd3273724691cc14c397fc1281709d1e"
       "1ad1300b998c2f22ba40b3c1da06695de0f48bea9983c37c"},
      {"an update sketch",
       "c30302040500cc930a0000000000803fffffffffffffff7f40de2ee1c9db3d08"
       "00000000000000000000000000000000c397fc1281709d1e0000000000000000"
       "0000000000000000000000000000000000000000000000000000000000000000"
       "698bb991b868570800000000000000001ad1300b998c2f220000000000000000"
       "00000000000000000000000000000000e0f48bea9983c37c0000000000000000"
       "0000000000000000000000000000000000000000000000000000000000000000"
       "15f97dcbbd86a10500000000000000000000000000000000d82d23774bb9357e"
       "0000000000000000ba40b3c1da06695d00000000000000000000000000000000"
       "bd3273724691cc14fe162113fb98bc100000000000000000",
       "02030300001acc93100000000000803ffb38798913248f01698bb991b8685708"
       "fe162113fb98bc10bd3273724691cc146da916bc4a66611e23a55b381afd741f"
       "3ebadca36f6fb6201ad1300b998c2f22571ec49caf41973a67f8adf578d98b3f"
       "e1ee28e20ad8cd44b7621a298d094b48643d126e8bd73b49dc9ffcb1d447286f"
       "e0f48bea9983c37cd82d23774bb9357e",
       "02030300001acc93140000000000803ffb38798913248f0115f97dcbbd86a105"
       "40de2ee1c9db3d08698bb991b8685708fe162113fb98bc10bd3273724691cc14"
       "6da916bc4a66611ec397fc1281709d1e23a55b381afd741f3ebadca36f6fb620"
       "1ad1300b998c2f22571ec49caf41973a67f8adf578d98b3fe1ee28e20ad8cd44"
       "b7621a298d094b48643d126e8bd73b49ba40b3c1da06695ddc9ffcb1d447286f"
       "e0f48bea9983c37cd82d23774bb9357e"},
      {"an update sketch past its nominal entries",
       "c30302040500cc93170000000000803fca0361aae7339f1540de2ee1c9db3d08"
       "614ecd35427f6f0be2dacf9fcdeabe0463319a572b2de6070000000000000000"
       "00000000000000006f2bbce0f96b5d110000000000000000e8a7bd68fe0b8604"
       "698bb991b86857086aa9cade240aed050a22dbb71c875f01435b5536eef09b0f"
       "ed0b4d6d52ba060500000000000000000f5d1190dc88b1030000000000000000"
       "919df55cf66fba11b21e8b1c4525480bf328775e8c381f130000000000000000"
       "15f97dcbbd86a1050000000000000000f7ce79d2837fc9056a918b0b0be72c0f"
       "b26f45601710360c0000000000000000fb38798913248f0183b932ccf95b7f0d"
       "bd3273724691cc14fe162113fb98bc100000000000000000",
       "01030300001e0000",
       "03030300001acc93170000000000803fca0361aae7339f150a22dbb71c875f01"
       "fb38798913248f010f5d1190dc88b103e8a7bd68fe0b8604e2dacf9fcdeabe04"
       "ed0b4d6d52ba060515f97dcbbd86a105f7ce79d2837fc9056aa9cade240aed05"
       "63319a572b2de60740de2ee1c9db3d08698bb991b8685708b21e8b1c4525480b"
       "614ecd35427f6f0bb26f45601710360c83b932ccf95b7f0d6a918b0b0be72c0f"
       "435b5536eef09b0ffe162113fb98bc106f2bbce0f96b5d11919df55cf66fba11"
       "f328775e8c381f13bd3273724691cc14"},
      {"a sampled sketch",
       "03030300001acc931d0000000000803f0000000000000040fb38798913248f01"
       "e2dacf9fcdeabe0415f97dcbbd86a10540de2ee1c9db3d08698bb991b8685708"
       "fe162113fb98bc10919df55cf66fba11bd3273724691cc14ca0361aae7339f15"
       "9ba3841106ddc91b4ff24de0bc0cae1c6da916bc4a66611ec397fc1281709d1e"
       "23a55b381afd741f3ebadca36f6fb620b6f28e894f5f72211ad1300b998c2f22"
       "f796fbd50949aa25cb5d302df6c43c28d5b943d7862936299ad4182833a6a12d"
       "67d0f76013084c2e9912b1088513b73046e2c432ab245535571ec49caf41973a"
       "c234e6e259841d3b5cab5440133d793ddb9704f17adb223e67f8adf578d98b3f",
       "02030300001acc93140000000000803ffb38798913248f0115f97dcbbd86a105"
       "40de2ee1c9db3d08698bb991b8685708fe162113fb98bc10bd3273724691cc14"
       "6da916bc4a66611ec397fc1281709d1e23a55b381afd741f3ebadca36f6fb620"
       "1ad1300b998c2f22571ec49caf41973a67f8adf578d98b3fe1ee28e20ad8cd44"
       "b7621a298d094b48643d126e8bd73b49ba40b3c1da06695ddc9ffcb1d447286f"
       "e0f48bea9983c37cd82d23774bb9357e",
       "03030300001acc931d0000000000803f0000000000000040fb38798913248f01"
       "e2dacf9fcdeabe0415f97dcbbd86a10540de2ee1c9db3d08698bb991b8685708"
       "fe162113fb98bc10919df55cf66fba11bd3273724691cc14ca0361aae7339f15"
       "9ba3841106ddc91b4ff24de0bc0cae1c6da916bc4a66611ec397fc1281709d1e"
       "23a55b381afd741f3ebadca36f6fb620b6f28e894f5f72211ad1300b998c2f22"
       "f796fbd50949aa25cb5d302df6c43c28d5b943d7862936299ad4182833a6a12d"
       "67d0f76013084c2e9912b1088513b73046e2c432ab245535571ec49caf41973a"
       "c234e6e259841d3b5cab5440133d793ddb9704f17adb223e67f8adf578d98b3f"},
      {"a sampled sketch of no hash",
       "03030300001acc93000000000000803f000000c09bc42000",
       "01030300001e0000",
       "03030300001acc93000000000000803f000000c09bc42000"},
      {"an estimating sketch",
       "03030300001acc93160000000000803f614ecd35427f6f0bfa74b34c16b16e00"
       "0a22dbb71c875f0188655737d10a7401fb38798913248f010f5d1190dc88b103"
       "4962bb9062b6fc03e8a7bd68fe0b8604e2dacf9fcdeabe04ed0b4d6d52ba0605"
       "15f97dcbbd86a1052596796c863eb205f7ce79d2837fc9056aa9cade240aed05"
       "63319a572b2de60740de2ee1c9db3d08698bb991b8685708dc3f9f540c995a08"
       "fa69f9593ca28308a0fd066176e58e08f385d11765f6c508be111e938546fe08"
       "b21e8b1c4525480b",
       "03030300001acc93110000000000803fa8c1da2d5ffa8709deac6be1e1d96500"
       "fa74b34c16b16e00e4c758129ac4060188655737d10a7401b9bf9feafa9eaa01"
       "393eeb1613ceb3034962bb9062b6fc0345a54733acacdd0452ec19491d2d6805"
       "2596796c863eb2055dbd9f79e3553207f9a53149b2f7e1078e958d10615df007"
       "1f728df16d810e08fa69f9593ca28308a0fd066176e58e081cf5d5c57106c408",
       "03030300001acc93200000000000803fa8c1da2d5ffa8709deac6be1e1d96500"
       "fa74b34c16b16e00e4c758129ac406010a22dbb71c875f0188655737d10a7401"
       "fb38798913248f01b9bf9feafa9eaa010f5d1190dc88b103393eeb1613ceb303"
       "4962bb9062b6fc03e8a7bd68fe0b8604e2dacf9fcdeabe0445a54733acacdd04"
       "ed0b4d6d52ba060552ec19491d2d680515f97dcbbd86a1052596796c863eb205"
       "f7ce79d2837fc9056aa9cade240aed055dbd9f79e3553207f9a53149b2f7e107"
       "63319a572b2de6078e958d10615df0071f728df16d810e0840de2ee1c9db3d08"
       "698bb991b8685708dc3f9f540c995a08fa69f9593ca28308a0fd066176e58e08"
       "1cf5d5c57106c408f385d11765f6c508be111e938546fe08"},
      {"another seed, empty",
       "01030300001e0000",
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"an empty sketch of 3 preamble longs",
       "03030300001acc93000000000000803fffffffffffffff7f",
       kEmptySketch,
       "01030300001e0000"},
      {"2 preamble longs and no hash",
       "02030300001acc93000000000000803f",
       kEmptySketch,
       "01030300001e0000"},
      {"a single item of hash 0",
       "01030300003acc930000000000000000",
       kEmptySketch,
       "01030300001e0000"},
      {"a single item of another seed",
       "01030300003ab60515f97dcbbd86a105",
       kEmptySketch,
       "01030300003acc9315f97dcbbd86a105"},
      {"a single item without its flag",
       "01030300001acc9315f97dcbbd86a105",
       kEmptySketch,
       "01030300003acc9315f97dcbbd86a105"},
      {"one preamble long without the single-item flags",
       "01030300000acc9315f97dcbbd86a105",
       kEmptySketch,
       "01030300001e0000"},
      {"one preamble long with the single-item flag only",
       "010301000020000015f97dcbbd86a105",
       kEmptySketch,
       "01030300003acc9315f97dcbbd86a105"},
      {"an ordered sketch with hash 0",
       "02030300001acc93020000000000803f000000000000000015f97dcbbd86a105",
       kEmptySketch,
       "01030300003acc9315f97dcbbd86a105"},
      {"4 preamble longs",
       "04030300001acc93020000000000803fffffffffffffff7f0000000000000000"
       "15f97dcbbd86a105c397fc1281709d1e",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"an update sketch of 2^31 slots",
       "c30302041f00cc930a0000000000803fffffffffffffff7f40de2ee1c9db3d08"
       "0000000000000000",
       kEmptySketch,
       "01030300001e0000"},
      {"an update sketch of 2^32 slots",
       "c30302042000cc930a0000000000803fffffffffffffff7f40de2ee1c9db3d08"
       "0000000000000000",
       kEmptySketch,
       "01030300003acc9340de2ee1c9db3d08"},
      {"an update sketch of 2^33 slots",
       "c30302042100cc930a0000000000803fffffffffffffff7f40de2ee1c9db3d08"
       "0000000000000000",
       kEmptySketch,
       "01030300003acc9340de2ee1c9db3d08"},
      {"an unordered sketch of negative hashes",
       "02030300000acc93030000000000803fffffffffffffffff0000000000000000"
       "15f97dcbbd86a105",
       kEmptySketch,
       "01030300003acc9315f97dcbbd86a105"},
      {"a negative number of entries",
       "02030300001acc93ffffffff0000803f15f97dcbbd86a105",
       kEmptySketch,
       "01030300001e0000"},
  });
}

// Java reads sketches of serialization versions 1 and 2, which earlier
// DataSketches versions wrote, as ordered compact sketches.
TEST(PaimonThetaSketchTest, mergeVersions1And2) {
  testMerge({
      {"version 1",
       "0301030000000000020000000000803fffffffffffffff7f15f97dcbbd86a105"
       "c397fc1281709d1e",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"version 1, one hash",
       "0301030000000000010000000000803fffffffffffffff7f15f97dcbbd86a105",
       kEmptySketch,
       "01030300003acc9315f97dcbbd86a105"},
      {"version 1, theta",
       "0301030000000000010000000000803f000000000000004015f97dcbbd86a105",
       kEmptySketch,
       "03030300001acc93010000000000803f000000000000004015f97dcbbd86a105"},
      {"version 1, theta and no hash",
       "0301030000000000000000000000803f000000000000004015f97dcbbd86a105",
       kEmptySketch,
       "03030300001acc93000000000000803f0000000000000040"},
      {"version 1, 24 bytes",
       "0301030000000000020000000000803fffffffffffffff7f",
       kEmptySketch,
       "01030300001e0000"},
      {"version 1, 16 bytes",
       "0301030000000000020000000000803f",
       kEmptySketch,
       "01030300001e0000"},
      {"version 1, any seed hash",
       "030103000000b605020000000000803fffffffffffffff7f15f97dcbbd86a105"
       "c397fc1281709d1e",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"version 2, one preamble long",
       "01020300001acc930000000000000000",
       kEmptySketch,
       "01030300001e0000"},
      {"version 2, 2 preamble longs and no hash",
       "02020300001acc93000000000000803f",
       kEmptySketch,
       "01030300001e0000"},
      {"version 2, 2 preamble longs and one hash",
       "02020300001acc93010000000000803f15f97dcbbd86a105",
       kEmptySketch,
       "01030300003acc9315f97dcbbd86a105"},
      {"version 2, 3 preamble longs",
       "03020300001acc93010000000000803f000000000000004015f97dcbbd86a105",
       kEmptySketch,
       "03030300001acc93010000000000803f000000000000004015f97dcbbd86a105"},
      {"version 2, 3 preamble longs and one hash",
       "03020300001acc93010000000000803fffffffffffffff7f15f97dcbbd86a105",
       kEmptySketch,
       "01030300003acc9315f97dcbbd86a105"},
      {"version 2, theta and no hash",
       "03020300001acc93000000000000803f0000000000000040",
       kEmptySketch,
       "03030300001acc93000000000000803f0000000000000040"},
      {"version 2, hashes over theta",
       "03020300001acc93020000000000803f000000000000001015f97dcbbd86a105"
       "c397fc1281709d1e",
       kEmptySketch,
       "03030300001acc93010000000000803f000000000000001015f97dcbbd86a105"},
      {"version 2, union family",
       "02020400001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"version 2, unordered flags",
       "02020300000acc93020000000000803fc397fc1281709d1e15f97dcbbd86a105",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
  });
}

// Compressed sketches of serialization version 4, which
// CompactSketch.toByteArrayCompressed writes.
TEST(PaimonThetaSketchTest, mergeCompressed) {
  testMerge({
      {"99 hashes",
       "0104033c011acc936315f871cb7db220a02f9cf6d19e16f122264c9069824140"
       "d48321d8ac4ad9038decf371232fa047cf84cd7d310b09acc6b5e30ed28027f8"
       "c606fbd5e20238aa10c50da731f9230678cf87f9057ae9e8994acdd0198ceeb0"
       "8aad292f0bc8c8ad1934902759fd19422faf0c690d52a7821511494be26bed49"
       "d11ad8b113f58d7e706f09e32ac9c9d9120a80cdccbbbbb0a0d2fecd9b147105"
       "d03fc7c397222164c89601818b621ad58ba13fc09ca0d2a2a137edd10d43730a"
       "dd2fb508f006f8138cc4d0731ec805d07637ecf0aad159622cfbba0395e5d6c9"
       "c52fa0ddc8e46de04a2a0d590a96de86cf403c0a3656e5ee560d78c99255f0d6"
       "014172556b81151b061890136478de105a66deaf6aaa9700c9ef589473210094"
       "fc17778032aa01b923c80da79aa0b525d6596ccf1b07c1bf22cecabb52497aa8"
       "44714b0d1e89385978df6200a9e866bfa6d0b40f96490aa135c0a0833a490c17"
       "cfdd00630293ed10f3e012a77d8f6054ff1c4f17e77a2b3a9133e5559f6f52de"
       "0d693e85f79e0240aa61e038defbcd26b0b71a7b9423209433c0de0f7a460473"
       "efad35054eb2943c748e70031312e61f5ea43fd694d8419e5b925257069db660"
       "e6ce9ba08642aa4622166b11ee294f41c6e540399edd601799551033747093a6"
       "ef10a99e67b0afec7f168fdfe04a9608c001b45de5f76d50018b5fd574cd7992"
       "0f371ccca986fd111e6c69fb2b584206765342da75100dade8897699e7329763"
       "446d55d0b900aefb5423204aa0f0cdfe44f7daad26ffbaae3b5151033c798815"
       "395afa005be0aaf345f7515db977e12354e413f9a69b6763d9139650bc920bfe"
       "7c2abfffec46ba81602852da612b6d26573049a5c418daa23c672b6c2365a082"
       "c65729c0315f80fd144cf2e3733413b374cfa1e18f844da87990ef9f750d0804"
       "86a31b7e90a1dd7555b965721781075caa40bb305356a62a3e9948078c602051"
       "c6c860e16fdb3608391f81a57eea12cefbe08fcea89ceb8596127abb079fe076"
       "e001ef0efab8283017235b18c9738f80",
       kEmptySketch,
       "02030300001acc93630000000000803f0a22dbb71c875f01fb38798913248f01"
       "0f5d1190dc88b103e8a7bd68fe0b8604e2dacf9fcdeabe04ed0b4d6d52ba0605"
       "15f97dcbbd86a105f7ce79d2837fc9056aa9cade240aed0563319a572b2de607"
       "40de2ee1c9db3d08698bb991b8685708b21e8b1c4525480b614ecd35427f6f0b"
       "b26f45601710360c83b932ccf95b7f0d6a918b0b0be72c0f435b5536eef09b0f"
       "fe162113fb98bc106f2bbce0f96b5d11919df55cf66fba11f328775e8c381f13"
       "bd3273724691cc14ca0361aae7339f1559545c7d9564d619cc24210aa95cdd19"
       "9ba3841106ddc91b559fb1735fae741c4ff24de0bc0cae1c793c2e4ea1d58b1d"
       "6da916bc4a66611ec397fc1281709d1e23a55b381afd741f3ebadca36f6fb620"
       "1f4824da70f81721b6f28e894f5f7221c624d61245fe7e217057568a5cfa1322"
       "1ad1300b998c2f2235a09d646fb2e422ea4b8a9161ce6023f796fbd50949aa25"
       "178d896d8fdc9227cb5d302df6c43c28d5b943d786293629b2895be3cf63b929"
       "f0982c22f993bf29efed8cb1763bd22998a12f29f52c972b76f49ec84a12cb2c"
       "9ad4182833a6a12d67d0f76013084c2e9912b1088513b730df8cc0e645474b31"
       "cae110ba40869231dde48048b5c2263446e2c432ab2455359d34578e49662d3a"
       "571ec49caf41973ac234e6e259841d3b16a302d7ee663c3c6b3c1a37cc05763c"
       "5cab5440133d793ddb9704f17adb223e67f8adf578d98b3fb765a5dbd68d8d3f"
       "503df232d443a63f4dc49bfff07ab541d1794e9fb761c742e1ee28e20ad8cd44"
       "548d927993b6a8450d5ee8e6d7194048b7621a298d094b48643d126e8bd73b49"
       "7452c75136d3ab4b6ead0067be4ce84ee30c3516c90aee4ec76158f740c44b50"
       "589fceadaa5e8b51d49dda3f67af2155ea45460466afcd5710b371654002f657"
       "ba40b3c1da06695d5aa6d62d066ea55f52bcd9c978d3d167862fbdbcc5e7ce68"
       "7e48dbb6121f0a6af3e7ca478cc7576edc9ffcb1d447286f4e05b6074a25ca6f"
       "01115ad2bf35427149aa98fc658c9571cf16b50168520e72ee4fbd3743c2ef72"
       "ac3fead8311a0a7b42c5d575dae8997bb0ccd3ef8a94c17ce0f48bea9983c37c"
       "d82d23774bb9357e"},
      {"theta",
       "0204033a011acc93614ecd35427f6f0b161bac45932cdd3e8f0d6066b27ad100"
       "520ed1fdf10df81b19425221d37388993241a6090504b2d8600aa053a225566f"
       "6009167c38decf371232fa11f3e1335f4c42c9acc6b5e30ed28042df2283ee74"
       "401740fd660038d208e2a84314369cdf9230678cf87f915eba7a2652b374198c"
       "eeb08aad2900cc14f0b96d1cc290930055a2a1e02d0ce81c364e983710eeb6ca"
       "88530e14081ed322f2e49debf896d0cf40",
       kEmptySketch,
       "03030300001acc93160000000000803f614ecd35427f6f0bfa74b34c16b16e00"
       "0a22dbb71c875f0188655737d10a7401fb38798913248f010f5d1190dc88b103"
       "4962bb9062b6fc03e8a7bd68fe0b8604e2dacf9fcdeabe04ed0b4d6d52ba0605"
       "15f97dcbbd86a1052596796c863eb205f7ce79d2837fc9056aa9cade240aed05"
       "63319a572b2de60740de2ee1c9db3d08698bb991b8685708dc3f9f540c995a08"
       "fa69f9593ca28308a0fd066176e58e08f385d11765f6c508be111e938546fe08"
       "b21e8b1c4525480b"},
      {"2 hashes",
       "0104033d011acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"8 hashes",
       "0104033e011acc930816861af72df7e45429c550c15b0e52b006633bac22ab4a"
       "4865304281678b95103fe12d7d486efc9d0df3aa0896506fb2e5966badaa3ddf"
       "5a7cbf28d8b426",
       kEmptySketch,
       "02030300001acc93080000000000803f15f97dcbbd86a10540de2ee1c9db3d08"
       "698bb991b8685708fe162113fb98bc10bd3273724691cc14c397fc1281709d1e"
       "ba40b3c1da06695de0f48bea9983c37c"},
      {"9 hashes",
       "0104033e011acc930916861af72df7e45429c550c15b0e52b006633bac22ab4a"
       "4865304281678b95103fe12d7d486efc9d0df3aa08965060e48705fe0d0e55fb"
       "397a41b6826fa07d69f2fca362d098",
       kEmptySketch,
       "02030300001acc93090000000000803f15f97dcbbd86a10540de2ee1c9db3d08"
       "698bb991b8685708fe162113fb98bc10bd3273724691cc14c397fc1281709d1e"
       "1ad1300b998c2f22ba40b3c1da06695de0f48bea9983c37c"},
      {"hashes over theta",
       "0204033d011acc930000000000000010022d0c35ee5befc8ae3efa70d1dfa7ab"
       "80",
       kEmptySketch,
       "03030300001acc93010000000000803f000000000000001015f97dcbbd86a105"},
      {"3 preamble longs",
       "0304033d011acc93ffffffffffffff7f022d0c35ee5befc8ae3efa70d1dfa7ab"
       "80",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"no preamble long",
       "0004033d011acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"no entry byte",
       "0104033d001acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "01030300001e0000"},
      {"2 entry bytes",
       "0104033d021acc9302002d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"5 entry bytes",
       "0104033d051acc9302000000002d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"empty flag and no hash",
       "0104033d001ecc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "01030300001e0000"},
      {"unordered flags",
       "0104033d010acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"single-item flag",
       "0104033d013acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "02030300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e"},
      {"64 bits per hash",
       "01040340011acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       kEmptySketch,
       "02030300001acc93020000000000803faec8ef5bee350c2d2e74973bc0a6066c"},
      {"65 bits per hash",
       "01040341011acc93022d0c35ee5befc8ae3efa70d1dfa7ab8000",
       kEmptySketch,
       "02030300001acc93020000000000803f5c3f7e36242f02565c91dfb7dc6b185a"},
  });
}

// Returns 'numHashes' hashes below 'theta': splitmix64 values shifted right by
// one bit, as the Java oracle generated them.
std::vector<int64_t>
makeHashes(uint64_t seed, size_t numHashes, int64_t theta) {
  std::vector<int64_t> hashes;
  hashes.reserve(numHashes);
  uint64_t state{seed};
  while (hashes.size() < numHashes) {
    state += 0x9e3779b97f4a7c15;
    uint64_t value{state};
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9;
    value = (value ^ (value >> 27)) * 0x94d049bb133111eb;
    value ^= value >> 31;
    const auto hash = static_cast<int64_t>(value >> 1);
    if (hash != 0 && hash < theta) {
      hashes.push_back(hash);
    }
  }
  return hashes;
}

template <typename T>
void appendLittleEndian(T value, std::string& bytes) {
  const auto littleEndian = folly::Endian::little(value);
  bytes.append(
      reinterpret_cast<const char*>(&littleEndian), sizeof(littleEndian));
}

// Returns an ordered compact sketch of the distinct 'hashes' and 'theta', as
// DataSketches Java serializes it.
std::string makeCompactSketch(std::vector<int64_t> hashes, int64_t theta) {
  std::sort(hashes.begin(), hashes.end());
  hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
  const char preLongs = theta < kMaxTheta ? 3 : 2;
  // Serialization version 3, the compact family, and the read-only, compact
  // and ordered flags.
  std::string bytes{preLongs, 3, 3, 0, 0, 0x1a};
  appendLittleEndian<uint16_t>(0x93cc, bytes);
  appendLittleEndian(static_cast<int32_t>(hashes.size()), bytes);
  appendLittleEndian(1.0f, bytes);
  if (preLongs == 3) {
    appendLittleEndian(theta, bytes);
  }
  for (const auto hash : hashes) {
    appendLittleEndian(hash, bytes);
  }
  return bytes;
}

template <typename T>
T readLittleEndian(std::string_view bytes, size_t offset) {
  T value;
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return folly::Endian::little(value);
}

// Java's Arrays.hashCode of 'bytes'.
int32_t javaHashCode(std::string_view bytes) {
  uint32_t hash{1};
  for (const char byte : bytes) {
    hash = 31 * hash + static_cast<uint32_t>(static_cast<int8_t>(byte));
  }
  return static_cast<int32_t>(hash);
}

// Unions of more hashes than the 4,096 nominal entries keep the smallest
// 4,096, and their gadget rebuilds once it holds more than 7,680. Expected
// sizes, numbers of hashes, thetas and Arrays.hashCode values of the results
// are Paimon Java 1.4.1's.
TEST(PaimonThetaSketchTest, mergeLargeSketches) {
  struct TestParam {
    std::string testName;
    uint64_t accumulatorSeed;
    size_t numAccumulatorHashes;
    int64_t accumulatorTheta;
    uint64_t inputSeed;
    size_t numInputHashes;
    int64_t inputTheta;
    size_t expectedSize;
    int32_t expectedNumHashes;
    int64_t expectedTheta;
    int32_t expectedHashCode;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      {"more than nominal entries",
       1,
       3'000,
       kMaxTheta,
       2,
       3'000,
       kMaxTheta,
       32'792,
       4'096,
       6'249'309'095'108'814'410,
       -1'869'348'113},
      {"a rebuild",
       3,
       5'000,
       kMaxTheta,
       4,
       5'000,
       kMaxTheta,
       32'792,
       4'096,
       3'738'340'186'914'180'131,
       663'894'617},
      {"two rebuilds",
       5,
       9'000,
       kMaxTheta,
       6,
       9'000,
       kMaxTheta,
       32'792,
       4'096,
       2'082'400'681'612'010'788,
       1'284'261'996},
      {"estimating inputs",
       7,
       2'000,
       kMaxTheta / 4,
       8,
       6'000,
       kMaxTheta / 2,
       32'792,
       4'096,
       1'905'155'413'307'679'216,
       1'688'414'828},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto result = PaimonThetaSketch::merge(
        makeCompactSketch(
            makeHashes(
                testData.accumulatorSeed,
                testData.numAccumulatorHashes,
                testData.accumulatorTheta),
            testData.accumulatorTheta),
        makeCompactSketch(
            makeHashes(
                testData.inputSeed,
                testData.numInputHashes,
                testData.inputTheta),
            testData.inputTheta));
    ASSERT_EQ(result.size(), testData.expectedSize);
    EXPECT_EQ(readLittleEndian<int32_t>(result, 8), testData.expectedNumHashes);
    EXPECT_EQ(readLittleEndian<int64_t>(result, 16), testData.expectedTheta);
    EXPECT_EQ(javaHashCode(result), testData.expectedHashCode);
  }
}

// Sketches that Java rejects fail with Java's messages. Velox reports what is
// wrong with the sketches Java fails on with exceptions of the JDK: a negative
// number of entries, and compressed sketches cut short or of differences of 0
// bits. Java reads past the end of other sketches cut short, which fail in the
// stream that reads them.
TEST(PaimonThetaSketchTest, errors) {
  struct TestParam {
    std::string testName;
    std::string sketch;
    std::string expectedError;

    std::string debugString() const {
      return testName;
    }
  };
  const std::vector<TestParam> testSettings{
      // A sketch of the seed 123, whose seed hash is 0x05b6.
      {"version 3, another seed",
       "02030300001ab605020000000000803feaf5478c5a546d1c64347bf08ad17b73",
       "Incompatible Seed Hashes. 93cc, 5b6"},
      {"version 3, HLL family",
       "02030700000000000000000000000000",
       "Family must be Alpha, QuickSelect, or Compact: HLL"},
      {"a negative single item",
       "01030300003acc93ffffffffffffffff",
       "Data Corruption: hash was negative: Hash: -1"},
      {"a negative hash",
       "02030300001acc93020000000000803fffffffffffffffff15f97dcbbd86a105",
       "Data Corruption: hash was negative: Hash: -1"},
      {"version 0",
       "02000300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "SerVer is unknown: 0"},
      {"version 5",
       "02050300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "SerVer is unknown: 5"},
      {"version 3, family 0",
       "02030000001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "Possible Corruption: Illegal Family ID: 0"},
      {"version 3, union family",
       "02030400001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "Family must be Alpha, QuickSelect, or Compact: UNION"},
      {"version 3, family 19",
       "02031300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "Possible Corruption: Illegal Family ID: 19"},
      {"version 1, 2 preamble longs",
       "0201030000000000020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "PreLongs must be 3 for SerVer 1: 2"},
      {"version 1, union family",
       "0301040000000000020000000000803fffffffffffffff7f15f97dcbbd86a105"
       "c397fc1281709d1e",
       "Family ID (Sketch Type) must be 1 to 3: 4"},
      {"version 1, cut short",
       "0301030000000000020000000000803fffffffffffffff7f15f97dcbbd86a105",
       "Input Memory or byte[] size is too small: Required Bytes: 40, bytesIn: 32"},
      {"version 1, negative number of entries",
       "0301030000000000ffffffff0000803fffffffffffffff7f15f97dcbbd86a105"
       "c397fc1281709d1e",
       "Negative number of entries in a theta sketch: -1"},
      {"version 2, empty of no seed hash",
       "01020300001e00000000000000000000",
       "Incompatible Seed Hashes. 93cc, 0"},
      {"version 2, family 0 of another seed",
       "02020000001a0000020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "Incompatible Seed Hashes. 93cc, 0"},
      {"version 2, another seed",
       "02020300001ab605020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "Incompatible Seed Hashes. 93cc, 5b6"},
      {"version 2, 4 preamble longs and family 0",
       "04020000001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "Family (Sketch Type) must be 1 to 4: 0"},
      {"version 2, 4 preamble longs",
       "04020300001acc93010000000000803fffffffffffffff7f15f97dcbbd86a105",
       "PreLongs must be 1,2, or 3: 4"},
      {"version 2, no preamble long",
       "00020300001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "PreLongs must be 1,2, or 3: 0"},
      {"version 2, family 0",
       "02020000001acc93020000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "Family (Sketch Type) must be 1 to 4: 0"},
      {"version 2, cut short",
       "02020300001acc93030000000000803f15f97dcbbd86a105c397fc1281709d1e",
       "Input Memory or byte[] size is too small: Required Bytes: 40, bytesIn: 32"},
      {"version 2, no theta",
       "03020300001acc93020000000000803f",
       "Input Memory or byte[] size is too small: Required Bytes: 24, bytesIn: 16"},
      {"version 2, no hash",
       "02020300001acc93010000000000803f",
       "Input Memory or byte[] size is too small: Required Bytes: 24, bytesIn: 16"},
      {"version 2, negative number of entries",
       "02020300001acc93ffffffff0000803f15f97dcbbd86a105c397fc1281709d1e",
       "Negative number of entries in a theta sketch: -1"},
      {"version 4, another seed",
       "0104033f011ab6050338daa8b5188febd44e6aaeb5f0d97dd61b9e8c173fe6f8"
       "28",
       "Incompatible Seed Hashes. 93cc, 5b6"},
      {"version 4, family 0 of another seed",
       "0104003d011a0000022d0c35ee5befc8ae3efa70d1dfa7ab80",
       "Incompatible Seed Hashes. 93cc, 0"},
      {"version 4, family 0",
       "0104003d011acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       "Possible Corruption: Illegal Family ID: 0"},
      {"version 4, alpha family",
       "0104013d011acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       "Corrupted: ALPHA is not Compact!"},
      {"version 4, union family",
       "0104043d011acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       "Corrupted: UNION is not Compact!"},
      {"version 4, empty flag and hashes",
       "0104033d011ecc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       "Illegal State: Empty=true and Current Count != 0."},
      {"version 4, 8 hashes of 64 bits",
       "01040340011acc930816861af72df7e45429c550c15b0e52b006633bac22ab4a"
       "4865304281678b95103fe12d7d486efc9d0df3aa0896506fb2e5966badaa3ddf"
       "5a7cbf28d8b4260000",
       "wrong number of bits 64"},
      {"version 4, 8 hashes of 0 bits",
       "01040300011acc930816861af72df7e45429c550c15b0e52b006633bac22ab4a"
       "4865304281678b95103fe12d7d486efc9d0df3aa0896506fb2e5966badaa3ddf"
       "5a7cbf28d8b426",
       "wrong number of bits 0"},
      {"version 4, 2 hashes of 0 bits",
       "01040300011acc93022d0c35ee5befc8ae3efa70d1dfa7ab80",
       "wrong number of bits 0"},
      {"version 4, cut short",
       "0104033d011acc93022d0c35ee5befc8ae3efa70d1df",
       "Truncated theta sketch"},
      {"version 4, negative number of entries",
       "0104033d041acc93ffffffff2d0c35ee5befc8ae3efa70d1dfa7ab80",
       "Negative number of entries in a theta sketch: -1"},
  };
  const auto empty = folly::unhexlify(kEmptySketch);
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto sketch = folly::unhexlify(testData.sketch);
    VELOX_ASSERT_USER_THROW(
        PaimonThetaSketch::merge(sketch, empty), testData.expectedError);
    VELOX_ASSERT_USER_THROW(
        PaimonThetaSketch::merge(empty, sketch), testData.expectedError);
  }
  // A sketch of version 3 whose second hash is cut short.
  const auto cutShort = folly::unhexlify(
      "02030300001acc93030000000000803f15f97dcbbd86a105c397fc128170");
  VELOX_ASSERT_RUNTIME_THROW(
      PaimonThetaSketch::merge(cutShort, empty),
      "Reading past end of BufferInputStream");
  VELOX_ASSERT_RUNTIME_THROW(
      PaimonThetaSketch::merge(empty, cutShort),
      "Reading past end of BufferInputStream");
}

} // namespace
} // namespace facebook::velox::connector::paimon
