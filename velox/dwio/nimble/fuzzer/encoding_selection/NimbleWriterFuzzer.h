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
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/stats/VectorizedStatistics.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"

namespace facebook::nimble::fuzzer {

/// Tallies how often each candidate was offered and actually selected across
/// the unfiltered and forced phases. The forced policy silently falls back to
/// Trivial whenever EncodingSizeEstimation rejects a stream, so those
/// fallbacks are kept separate from an unfiltered policy simply choosing a
/// different compatible candidate.
///
/// Counts are per encoded chunk, not per stream: chunking splits one stream
/// into many chunks, each of which carries its own encoding tree.
struct EncodingCoverage {
  /// Files whose policy candidate set contained this encoding.
  uint64_t numFilesOffered{0};

  /// Files where at least one chunk used this encoding.
  uint64_t numFilesApplied{0};

  /// Unfiltered files where at least one chunk used this encoding.
  uint64_t numUnfilteredFilesApplied{0};

  /// Chunks whose top-level encoding is this one.
  uint64_t numChunksApplied{0};

  /// Files written in the repair phase with only this encoding requested.
  uint64_t numForcedFilesWritten{0};

  /// Chunks in forced files that fell back to another encoding.
  uint64_t numForcedChunksFellBack{0};
};

/// A requested encoding paired with the Nimble DataType of the stream it was
/// requested for. Encoding compatibility is defined on DataType, so this is the
/// granularity at which "was it exercised" can actually be answered.
using EncodingPair = std::pair<DataType, EncodingType>;

/// Chunk-level tally for one EncodingPair. EncodingCoverage cannot stand in for
/// this: it is keyed on the encoding alone, so an encoding applied to Int64
/// marks itself covered while every other type it accepts goes untested.
struct PairCoverage {
  /// Chunks of this DataType whose top-level encoding is the requested one.
  uint64_t numChunksApplied{0};

  /// Chunks in forced files that fell back to another encoding.
  uint64_t numForcedChunksFellBack{0};

  /// Files whose policy offered this encoding to a stream of this DataType.
  /// This, not the chunk counts, is how well sampled the pair is: chunk counts
  /// scale with
  /// maxStreamChunkRawSize and with how many nested streams a schema carries,
  /// so a single unlucky final-iteration schema can run up dozens of chunks
  /// for one DataType and make a one-draw pair look well established.
  uint64_t numFilesSeen{0};
};

/// Counts the physical stream and metadata shapes validated during the run.
struct ChunkStatsVerificationCoverage {
  /// Breaks the validated streams and chunks down by physical stream kind: a
  /// scalar kind such as Int64 for value streams, or a structural stream such
  /// as Array.lengths or Row.nulls.
  struct StreamKindCoverage {
    /// Counts V2-indexed streams and those split into multiple chunks.
    uint64_t numStreams{0};
    uint64_t numMultiChunkStreams{0};

    /// Counts chunks, their rows and their decoded nulls.
    uint64_t numChunks{0};
    uint64_t numRows{0};
    uint64_t numNulls{0};

    /// Counts decoded null distributions.
    uint64_t numZeroNullChunks{0};
    uint64_t numPartiallyNullChunks{0};
    uint64_t numFullyNullChunks{0};

    /// Counts chunks carrying min/max bounds, and those whose min equals
    /// their max.
    uint64_t numBoundedChunks{0};
    uint64_t numSingleValueChunks{0};

    /// Counts chunks without min/max, by why the writer omitted them: every
    /// row is null, a value is NaN, or the min or max string is longer than
    /// maxChunkStringStatSize.
    uint64_t numAllNullUnboundedChunks{0};
    uint64_t numNaNUnboundedChunks{0};
    uint64_t numLongStringUnboundedChunks{0};
  };

  /// Counts files whose V2 chunk stats were enabled or disabled.
  uint64_t numV2IndexedFiles{0};
  uint64_t numUnindexedFiles{0};

  /// Counts V2 indexes and chunks carrying min/max bounds.
  uint64_t numV2IndexedStreams{0};
  uint64_t numV2BoundedChunks{0};

  /// Counts indexed groups and stripes.
  uint64_t numStripeGroups{0};
  uint64_t numStripes{0};

  /// Counts files whose chunk stats span more than one stripe group.
  uint64_t numMultiGroupFiles{0};

  /// Counts present scalar-value streams, structural streams emitted for
  /// complex types, and streams split into multiple chunks.
  uint64_t numScalarStreams{0};
  uint64_t numStructuralStreams{0};
  uint64_t numMultiChunkStreams{0};

  /// Counts chunk positions within their streams.
  uint64_t numFirstChunks{0};
  uint64_t numMiddleChunks{0};
  uint64_t numFinalChunks{0};

  /// Counts decoded null distributions.
  uint64_t numZeroNullChunks{0};
  uint64_t numPartiallyNullChunks{0};
  uint64_t numFullyNullChunks{0};

  /// Counts physical chunk-wrapper compression states.
  uint64_t numCompressedChunks{0};
  uint64_t numUncompressedChunks{0};

  /// Counts every written file by its stripe count, keyed first by the flush
  /// regime drawn for it. Count keys here and below are power-of-two floors
  /// capped at 16: key 4 counts files with 4 to 7 stripes, and key 16 those
  /// with 16 or more.
  std::map<std::string, std::map<uint32_t, uint64_t>> filesByStripes;

  /// Counts every written file by its stripe-group count, keyed first by
  /// whether its metadataFlushThreshold was lowered.
  std::map<std::string, std::map<uint32_t, uint64_t>> filesByStripeGroups;

  /// Counts V2-indexed streams by their chunk count within one stripe.
  std::map<uint32_t, uint64_t> streamsByChunks;

  /// Validated streams and chunks per kind of scalar-value stream, such as
  /// Int64 or Timestamp.micros.
  std::map<std::string, StreamKindCoverage> scalarStreamKinds;

  /// Validated streams and chunks per kind of structural stream that a complex
  /// type emits, such as Array.lengths or Row.nulls.
  std::map<std::string, StreamKindCoverage> complexStreamKinds;

  /// Counts iterations that nulled every other batch of some column, and how
  /// many of them produced a fully-null chunk.
  uint64_t numNullBatchIterations{0};
  uint64_t numNullBatchIterationsWithFullyNullChunk{0};
};

/// Counts point lookups: selective reads of a whole file with filters on one to
/// three top-level columns, checked against the input.
struct PointLookupCoverage {
  /// Tallies a group of lookups.
  struct LookupCounts {
    /// Counts lookups, and those where chunk stats let the reader skip rows.
    uint64_t numLookups{0};
    uint64_t numLookupsWithChunkSkips{0};

    /// Counts rows the lookups returned, and rows chunk stats skipped.
    uint64_t numMatchedRows{0};
    uint64_t numChunkSkippedRows{0};

    /// Counts lookups whose file the connector would skip without reading it,
    /// because the file statistics of a filtered column show that no row
    /// passes that column's filter.
    uint64_t numLookupsPrunedByFileStats{0};
  };

  /// Keyed by the number of filtered columns.
  std::map<uint32_t, LookupCounts> byNumColumns;

  /// Keyed by how the reader read the file statistics: "eager" decodes all of
  /// them when it opens the file, and "lazy" reads each one on first use.
  std::map<std::string, LookupCounts> byFileStatsMode;

  /// Keyed by column type, such as BIGINT, then by filter kind: equal, in,
  /// atMost, atLeast, between, aboveMax, isNull or isNotNull. A lookup counts
  /// once under each of its filters.
  std::map<std::string, std::map<std::string, LookupCounts>> byType;

  /// Keyed by "anchored" or "unanchored", then by the power-of-two floor of the
  /// rows a lookup returned, capped at 1,024. Anchored lookups filter so that
  /// blocks of consecutive input rows match.
  std::map<std::string, std::map<uint32_t, uint64_t>> lookupsByMatchedRows;
};

/// Reader paths a written file is verified through. The batch reader and the
/// selective reader consume encodings through different code, so an encoding
/// can round-trip on one path and fail on another. Adding ALP and Fsst to the
/// writer's candidate set previously required repairing the deserialization
/// tables by hand (D114295784); covering both paths here turns that class of
/// gap into a fuzzer failure.
enum class ReaderPath {
  /// nimble::BatchReader.
  kBatchReader,

  /// Selective reader.
  kSelectiveReader,
};

/// Every reader path a file is checked through, in verification order.
inline constexpr std::array<ReaderPath, 2> kAllReaderPaths = {
    ReaderPath::kBatchReader,
    ReaderPath::kSelectiveReader,
};

std::string_view toString(ReaderPath readerPath);

/// Result of one runFixed round.
enum class WriteOutcome {
  /// The requested encoding was applied to at least one chunk, and every
  /// reader path decoded the file back to the input.
  kApplied,

  /// The file was written and verified, but no chunk used the requested
  /// encoding.
  kNotApplied,
};

/// Writable encodings the fuzzer requests. The list is derived from
/// ManualEncodingSelectionPolicyFactory::possibleEncodings(), which is also the
/// source of truth for the 'encodings:' key of
/// nimble.encoding_selection_config.
std::vector<EncodingType> allCandidateEncodings();

/// Builds one compact JSON object shaped like a capping/exposure payload: a
/// stable `t1` array plus sparsely present numeric-ID array fields. `rowIndex`
/// deliberately controls empty and long arrays so a fixed seed covers those
/// boundary shapes instead of depending on probability alone.
std::string makeCappingJsonValue(uint64_t seed, uint64_t rowIndex);

/// Number of unfiltered random-policy files written before coverage repair.
inline constexpr uint32_t kNumUnfilteredRounds = 10;

/// Whether an encoding may only be requested for a stream that is not REAL or
/// DOUBLE. SimdForBitpack and Huffman can be selected for a floating-point
/// stream because their write-side gate tests physicalType (uint32_t/uint64_t,
/// hence integral). DeltaBlock's direct gate tests the logical type, but a
/// Nullable float's nested policy sees the physical type and can select it
/// there. Every read-side gate rejects all three for float and double,
/// producing a file no selective reader can decode. See T283330065.
///
/// The restriction is per stream, not per schema: a schema holding one REAL
/// column alongside integer columns still exercises these encodings on the
/// integer columns.
bool isIntegralOnlyEncoding(EncodingType encodingType);

/// Whether EncodingSizeEstimation's *type* gate admits 'encodingType' for a
/// stream of 'dataType', independent of the data itself.
///
/// The estimator collapses two very different rejections into one
/// std::nullopt: "this encoding can never encode this type" (permanent) and
/// "this encoding does not suit these particular values" (data-dependent).
/// Only the first is knowable from the type alone, and it is what separates a
/// coverage hole from a combination that was never applicable. This predicate
/// recovers it by mirroring the `if constexpr` gates and the
/// numeric/bool/string dispatch in EncodingSizeEstimation.
///
/// It mirrors the *write* side only: SimdForBitpack and Huffman are reported
/// compatible with Float and Double because that is what the write-side gate
/// does -- it tests physicalType, which is integral for floats -- even though
/// no reader can decode the result (T283330065). Callers that also care about
/// readability must exclude those separately. Nothing pins this mirror to
/// EncodingSizeEstimation; it has drifted once (T283801877).
bool isTypeCompatible(EncodingType encodingType, DataType dataType);

/// Knobs for a fuzzer run. Everything else is derived from the seed so a
/// failing run reproduces from the logged seed alone.
struct NimbleWriterFuzzerOptions {
  uint64_t seed{0};

  /// Maximum nesting depth of the generated schema.
  int32_t maxSchemaDepth{3};

  /// Rows per written batch.
  uint32_t batchSize{200};

  /// Batches written per file.
  uint32_t numBatches{3};

  /// Whether to randomize compression, chunking and flush configuration per
  /// file. Deterministic callers turn this off so a run depends only on the
  /// data and the requested encoding, not on the writer-config draw order.
  bool randomizeWriterConfig{true};
};

/// Differential writer fuzzer. Each run generates one random schema and
/// dataset, first writes kNumUnfilteredRounds files whose streams and nested
/// nodes choose naturally from the default random-policy candidates, then
/// writes one forced file for each candidate not observed in that phase. It
/// decodes every file and asserts it reproduces the input exactly. Because all
/// files in a run hold the same data, agreement across encodings is checked
/// implicitly by comparing each against the common input.
///
/// The question is whether the bytes a given encoding produced are correct, so
/// the loop decodes each file once. runFixed() takes every ReaderPath instead,
/// which is what EncodingDispatchConsistencyTest uses to pin the dispatch
/// tables.
class NimbleWriterFuzzer {
 public:
  NimbleWriterFuzzer(
      NimbleWriterFuzzerOptions options,
      velox::memory::MemoryPool& rootPool);

  ~NimbleWriterFuzzer();

  /// Runs kNumUnfilteredRounds random-selection rounds, records which candidate
  /// encodings they used, then runs one forced repair round for each missing
  /// candidate. One reader path is selected deterministically from the seed,
  /// so repeated iterations cover all paths without decoding each file more
  /// than once. Throws NimbleInternalError on the first mismatch, with the
  /// seed, selection mode and reader path in the message.
  void run();

  /// Runs one write/read/verify round over caller-supplied data instead of
  /// fuzzed input, requesting a single encoding, and reads the result back
  /// through every ReaderPath. Lets a deterministic test drive the write path
  /// the fuzzer uses while also pinning every reader dispatch table.
  WriteOutcome runFixed(
      const std::vector<velox::VectorPtr>& batches,
      EncodingType encodingType);

  /// Decodes every chunk of 'file' at the Encoding level and compares the
  /// values against 'column' directly, with no reader constructed. This is the
  /// write-path check: a mismatch is the encoder's, and it names the chunk and
  /// index rather than a row of a reassembled RowVector. It also pins the
  /// DataType and row count each chunk declares, which a vector comparison
  /// structurally cannot see.
  ///
  /// Requires a single flat scalar column with no nulls, because that is the
  /// only shape whose stream-to-column mapping is unambiguous without
  /// reimplementing FieldWriter's decomposition. Returns false when the input
  /// does not qualify, so callers can fall back to reader-based verification.
  bool verifyEncodedColumn(
      const std::string& file,
      const velox::VectorPtr& batch,
      EncodingType encodingType);

  /// Advances the seed and reader-path rotation for the next run().
  void reSeed();

  uint64_t seed() const {
    return options_.seed;
  }

  /// Candidate encoding to outcome tally, accumulated across every run().
  const std::map<EncodingType, EncodingCoverage>& coverage() const {
    return coverage_;
  }

  /// Per (DataType, encoding) chunk tally, accumulated across every run().
  const std::map<EncodingPair, PairCoverage>& pairCoverage() const {
    return pairCoverage_;
  }

  uint64_t numUnfilteredFilesWritten() const {
    return numUnfilteredFilesWritten_;
  }

  /// Physical chunk and metadata shapes validated, accumulated across every
  /// run().
  const ChunkStatsVerificationCoverage& chunkStatsCoverage() const {
    return chunkStatsCoverage_;
  }

  /// Point lookups run, accumulated across every run().
  const PointLookupCoverage& pointLookupCoverage() const {
    return pointLookupCoverage_;
  }

  /// Logs the coverage tally with never-applied encodings first, so a candidate
  /// that exercises nothing is the first thing visible in a CI log.
  void logCoverage() const;

  /// Logs, per DataType, which encodings were applied to it, which were
  /// requested but never landed, and which its type can never accept. This is
  /// the view that shows a hole inside an encoding that logCoverage() reports
  /// as covered.
  void logPairCoverage() const;

  /// Logs two blocks: the chunk layouts validated by the run, then the values
  /// their chunk stats recorded.
  void logChunkStatsCoverage() const;

  /// Logs the point lookups run, by filtered columns, file statistics mode,
  /// rows returned, and column type and filter kind.
  void logPointLookupCoverage() const;

  /// Candidate encodings that were never applied to a single chunk, either
  /// because no iteration drew a schema they accept or because every stream
  /// fell back to Trivial. A non-empty result means the run verified fewer
  /// encodings than its candidate list claims, which no round-trip assertion
  /// can detect on its own.
  std::vector<EncodingType> unappliedEncodings() const;

  /// EncodingPairs the run should have covered but did not. The expected set is
  /// built from the DataTypes the run actually produced, so it can never demand
  /// a type no schema carried, crossed with the encodings whose acceptance
  /// depends only on that type.
  ///
  /// Encodings with a data precondition -- Constant needs a single-valued
  /// stream, DeltaBlock a non-decreasing one, Huffman an alphabet of at least
  /// two values -- are reported by logPairCoverage() but excluded here.
  /// Whether they land is a property of the data draw, so demanding them would
  /// gate CI on the draw rather than on a regression.
  ///
  /// Pairs offered in too few independently seeded files are excluded for the
  /// same reason; a handful of opportunities cannot support a conclusion
  /// either way.
  std::vector<EncodingPair> unappliedPairs() const;

  /// Names of required chunk-stats metadata shapes not observed by the run.
  std::vector<std::string_view> uncoveredChunkStatsShapes() const;

 private:
  // Writes 'batches', returning the file bytes. When 'encodingType' is set,
  // that is the only value candidate. Reversed additionally offers ordered
  // encodings for its nested values. Otherwise the policy chooses from its
  // full default set. The write type is taken from batches[0].
  std::string writeFile(
      const std::vector<velox::VectorPtr>& batches,
      std::optional<EncodingType> encodingType,
      uint64_t iterationSeed);

  // Validates the chunk-stats section against independently parsed and decoded
  // physical chunks, and records which metadata shapes were exercised. Checks
  // two things about the bounds of every chunk:
  // - They equal the bounds predicted with the writer's rules.
  // - They hold every value of the chunk, NaN counting as larger than every
  //   other value, whatever those rules are.
  // 'flushRegime' and 'metadataFlushThreshold' name the writer settings drawn
  // for the file, which key its stripe and stripe-group counts.
  void verifyChunkStatsMetadata(
      const std::string& file,
      bool chunkStatsEnabled,
      uint32_t maxStringStatSize,
      std::string_view flushRegime,
      std::string_view metadataFlushThreshold);

  // Verifies file-level column statistics against the data that was actually
  // written:
  // - Value count, null count, min and max equal the values predicted with the
  //   writer's rules.
  // - Every stored min/max holds the node's values, NaN counting as larger than
  //   every other value, whatever those rules are.
  // - A lazy read of the statistics returns what the eager read returned, for
  //   every node. It visits the nodes in an order drawn from 'lazyReadSeed'.
  void verifyColumnStatistics(
      const std::string& file,
      const velox::RowTypePtr& schema,
      const std::vector<velox::VectorPtr>& batches,
      const VectorizedFileStats::Options& statsOptions,
      uint64_t lazyReadSeed);

  // Verifies the serialized schema round-trips back to the written Velox type,
  // and that per-stream byte ranges within each stripe are non-overlapping.
  void verifySchemaAndStripeGroupConsistency(
      const std::string& file,
      const velox::RowTypePtr& schema);

  // Reads 'file' through 'readerPath' and compares every row against
  // 'batches'. Throws on the first difference. Selective reads run with the
  // scan fast path on.
  void readAndVerify(
      const std::string& file,
      const velox::RowTypePtr& schema,
      const std::vector<velox::VectorPtr>& batches,
      std::string_view selectionContext,
      ReaderPath readerPath);

  // Reads 'file' through the selective reader with filters on one to three
  // random top-level scalar columns, drawn from 'lookupSeed': equality, IN, a
  // range or a null check, with bounds taken from the input. Most lookups are
  // anchored on blocks of consecutive rows that every filter accepts, so they
  // return many rows. Checks the returned rows against the input rows all
  // filters accept. Chunk stats let the reader skip chunks that cannot match,
  // and each skip seeks with the chunk index, so a wrong stat, merged skip
  // range or lookup returns the wrong rows. Also runs the connector's check
  // for skipping the whole file by its column statistics, and fails when it
  // would skip a file holding a row that passes every filter. Half of the
  // lookups read those statistics lazily. Every lookup runs with the scan fast
  // path on. Unanchored lookups can filter above a column's largest value,
  // which only NaN rows pass.
  void verifyPointLookup(
      const std::string& file,
      const velox::RowTypePtr& schema,
      const std::vector<velox::VectorPtr>& batches,
      uint64_t lookupSeed);

  // Records the encodings an unfiltered random-policy file actually used and
  // returns the candidate encodings observed in that file.
  std::set<EncodingType> recordUnfilteredCoverage(const std::string& file);

  // Records whether a file forced to 'encodingType' applied it or fell back.
  void recordForcedCoverage(const std::string& file, EncodingType encodingType);

  // Runs 'readerPaths' over a freshly written file and records coverage.
  // Returns whether the requested encoding was applied to at least one chunk.
  bool verifyReaderPaths(
      const std::string& file,
      const velox::RowTypePtr& schema,
      const std::vector<velox::VectorPtr>& batches,
      EncodingType encodingType,
      std::span<const ReaderPath> readerPaths);

  // Non-const because reSeed() advances the seed between runs.
  NimbleWriterFuzzerOptions options_;
  velox::memory::MemoryPool& rootPool_;
  const std::shared_ptr<velox::memory::MemoryPool> leafPool_;
  std::map<EncodingType, EncodingCoverage> coverage_;
  std::map<EncodingPair, PairCoverage> pairCoverage_;
  uint64_t numUnfilteredFilesWritten_{0};
  ChunkStatsVerificationCoverage chunkStatsCoverage_;
  PointLookupCoverage pointLookupCoverage_;
  // DataTypes some stream actually carried. Bounds what unappliedPairs() may
  // demand, and is deliberately observed rather than derived from the schema:
  // the writer emits Uint32 length streams, Bool null streams and the Uint16
  // sub-microsecond stream of a TIMESTAMP column, none of which a leaf column
  // type predicts.
  std::set<DataType> observedDataTypes_;
};

} // namespace facebook::nimble::fuzzer
