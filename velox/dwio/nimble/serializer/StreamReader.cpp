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

#include "velox/dwio/nimble/serializer/StreamReader.h"

#include <algorithm>
#include <limits>
#include <utility>

#include <folly/ScopeGuard.h>
#include <folly/coro/BlockingWait.h>

#include "velox/common/Casts.h"
#include "velox/common/base/BitUtil.h"
#include "velox/dwio/common/TypeWithId.h"
#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/reader/FieldReader.h"
#include "velox/dwio/nimble/serializer/EncodingViewDecoder.h"

namespace facebook::nimble {
namespace {

void validateFieldReaderOffsets(
    std::span<const uint32_t> projectionOffsets,
    std::vector<uint32_t> readerOffsets) {
  NIMBLE_CHECK_EQ(
      projectionOffsets.size(),
      readerOffsets.size(),
      "Projection and FieldReader stream counts must match");
  auto sortedProjectionOffsets =
      std::vector<uint32_t>{projectionOffsets.begin(), projectionOffsets.end()};
  std::sort(sortedProjectionOffsets.begin(), sortedProjectionOffsets.end());
  std::sort(readerOffsets.begin(), readerOffsets.end());
  NIMBLE_CHECK(
      sortedProjectionOffsets == readerOffsets,
      "Projection and FieldReader stream offsets must match");
}

// Checks that 'output' is of 'outputType', and that 'ranges' are non-empty,
// ordered and disjoint. Returns the number of rows that the ranges select.
uint64_t validateRead(
    const velox::TypePtr& outputType,
    std::span<const RowRange> ranges,
    const velox::VectorPtr& output) {
  NIMBLE_CHECK_NOT_NULL(output);
  NIMBLE_CHECK(
      output->type()->equivalent(*outputType),
      "Output type does not match the projected schema: {} vs. {}",
      output->type()->toString(),
      outputType->toString());
  NIMBLE_CHECK(!ranges.empty(), "Read ranges must not be empty");

  uint64_t numReadRows{0};
  for (size_t i{0}; i < ranges.size(); ++i) {
    const auto& range = ranges[i];
    NIMBLE_CHECK(!range.empty(), "Read range must not be empty");
    if (i > 0) {
      NIMBLE_CHECK_LE(
          ranges[i - 1].endRow,
          range.startRow,
          "Read ranges must be ordered and disjoint");
    }

    const auto numRows = range.numRows();
    NIMBLE_CHECK_LE(
        numRows,
        std::numeric_limits<velox::vector_size_t>::max() - numReadRows,
        "Read rows exceed the Velox vector row limit");
    numReadRows += numRows;
  }
  return numReadRows;
}

// Validates one request and builds its dense source-to-output mapping.
std::vector<velox::BaseVector::CopyRange> makeOutputRanges(
    const velox::TypePtr& outputType,
    std::span<const RowRange> ranges,
    velox::vector_size_t outputOffset,
    velox::VectorPtr& output) {
  const auto numReadRows = validateRead(outputType, ranges, output);
  NIMBLE_CHECK_GE(outputOffset, 0, "Output offset must be non-negative");
  const auto outputEnd = static_cast<uint64_t>(outputOffset) + numReadRows;
  NIMBLE_CHECK_LE(
      outputEnd,
      static_cast<uint64_t>(output->size()),
      "Read rows exceed the output vector");

  std::vector<velox::BaseVector::CopyRange> outputRanges;
  outputRanges.reserve(ranges.size());
  auto nextOutputOffset = outputOffset;
  velox::vector_size_t nextSourceOffset{0};
  for (const auto& range : ranges) {
    outputRanges.push_back({
        .sourceIndex = nextSourceOffset,
        .targetIndex = nextOutputOffset,
        .count = static_cast<velox::vector_size_t>(range.numRows()),
    });
    nextSourceOffset += static_cast<velox::vector_size_t>(range.numRows());
    nextOutputOffset += static_cast<velox::vector_size_t>(range.numRows());
  }
  return outputRanges;
}

// Checks that no two of 'outputRanges' write the same output row.
void checkDisjointTargets(
    std::span<const velox::BaseVector::CopyRange> outputRanges) {
  const auto byTarget = [](const velox::BaseVector::CopyRange& lhs,
                           const velox::BaseVector::CopyRange& rhs) {
    return lhs.targetIndex < rhs.targetIndex;
  };
  const auto checkSortedTargets =
      [](std::span<const velox::BaseVector::CopyRange> sortedRanges) {
        for (size_t i{1}; i < sortedRanges.size(); ++i) {
          NIMBLE_CHECK_LE(
              sortedRanges[i - 1].targetIndex + sortedRanges[i - 1].count,
              sortedRanges[i].targetIndex,
              "Output ranges must not overlap");
        }
      };

  // Sorts a copy only for targets out of order, so that ascending targets,
  // such as those of contiguous rows, cost no allocation.
  if (std::is_sorted(outputRanges.begin(), outputRanges.end(), byTarget)) {
    checkSortedTargets(outputRanges);
    return;
  }
  std::vector<velox::BaseVector::CopyRange> sortedRanges{
      outputRanges.begin(), outputRanges.end()};
  std::sort(sortedRanges.begin(), sortedRanges.end(), byTarget);
  checkSortedTargets(sortedRanges);
}

// Validates one request whose rows 'outputRanges' place in 'output', one range
// per source range. The FieldReaders of timestamps and nested types pair output
// range i with source range i and ignore its source index, while those of
// other scalars copy from the source index. The source indices must therefore
// count the decoded rows in order, so that both agree.
void validateOutputRanges(
    const velox::TypePtr& outputType,
    std::span<const RowRange> sourceRanges,
    std::span<const velox::BaseVector::CopyRange> outputRanges,
    const velox::VectorPtr& output) {
  validateRead(outputType, sourceRanges, output);
  NIMBLE_CHECK_EQ(
      outputRanges.size(),
      sourceRanges.size(),
      "Output ranges must pair with the source ranges");
  velox::vector_size_t numPrecedingRows{0};
  for (size_t i{0}; i < outputRanges.size(); ++i) {
    const auto& outputRange = outputRanges[i];
    NIMBLE_CHECK_EQ(
        outputRange.count,
        static_cast<velox::vector_size_t>(sourceRanges[i].numRows()),
        "Output range must hold the rows of its source range");
    NIMBLE_CHECK_EQ(
        outputRange.sourceIndex,
        numPrecedingRows,
        "Output ranges must take the decoded rows in source order");
    NIMBLE_CHECK_GE(
        outputRange.targetIndex, 0, "Output range target must be non-negative");
    NIMBLE_CHECK_LE(
        static_cast<uint64_t>(outputRange.targetIndex) +
            static_cast<uint64_t>(outputRange.count),
        static_cast<uint64_t>(output->size()),
        "Read rows exceed the output vector");
    numPrecedingRows += outputRange.count;
  }
  checkDisjointTargets(outputRanges);
}

// Checks that a stripe supplies one stream per projected stream.
void checkStreamCount(size_t numStreams, size_t numProjectedStreams) {
  NIMBLE_CHECK_EQ(
      numStreams,
      numProjectedStreams,
      "Stream count must match the projected schema");
}

// Packs one bit per stream into 'key', set when the stream is present. Reuses
// the capacity of 'key'.
void makePresenceKey(
    std::span<const std::string_view> streams,
    Vector<uint8_t>& key) {
  key.resize(velox::bits::nbytes(streams.size()));
  for (size_t i{0}; i < streams.size(); ++i) {
    velox::bits::setBit(key.data(), i, !streams[i].empty());
  }
}

// Returns true when 'key' is the presence key of 'streams'. Compares the
// streams with 'key' directly, so no key is built for the streams.
bool matchesPresenceKey(
    std::span<const std::string_view> streams,
    const Vector<uint8_t>& key) {
  if (key.size() != velox::bits::nbytes(streams.size())) {
    return false;
  }
  for (size_t i{0}; i < streams.size(); ++i) {
    if (velox::bits::isBitSet(key.data(), i) == streams[i].empty()) {
      return false;
    }
  }
  return true;
}

// Returns the Velox type that the reader decodes 'type' into: 'requestedType'
// when it is set, else the type that 'type' converts to. FieldReaderFactory
// matches the columns of a requested type with those of 'type' by position,
// so it needs one column per column of 'type'.
velox::TypePtr toReaderType(
    const Type& type,
    const velox::TypePtr& requestedType) {
  if (requestedType == nullptr) {
    return convertToVeloxType(type);
  }

  NIMBLE_USER_CHECK_EQ(
      type.kind(),
      Kind::Row,
      "A schema read as a requested type must be a Row");
  NIMBLE_USER_CHECK_EQ(
      requestedType->kind(),
      velox::TypeKind::ROW,
      "A requested type must be a ROW");
  NIMBLE_USER_CHECK_EQ(
      requestedType->size(),
      type.asRow().childrenCount(),
      "A requested type must have one column per schema column");
  return requestedType;
}

// Returns the field reader parameters that decode the fields of a stripe of
// 'type' into 'readerType' as 'options' configure, and update the counters in
// 'stats'. Each column that options.readFlatMapFieldAsStruct names reads as a
// struct of the keys that 'type' gives the column. FieldReaderFactory finds
// the column by its name in 'readerType', which a requested type can rename.
FieldReaderParams toReaderParams(
    const Type& type,
    const velox::Type& readerType,
    const StreamReader::Options& options,
    FieldReader::Stats* stats) {
  FieldReaderParams params{
      .readFlatMapFieldAsStruct = options.readFlatMapFieldAsStruct,
      .decodeExecutor = options.decodeExecutor,
      .maxDecodeParallelism = options.maxDecodeParallelism,
      .minStreamsPerDecodeTask = options.minStreamsPerDecodeTask,
      // Reuse is safe since rebuildReader() keeps every decoder it creates.
      .reuseFlatMapKeyNodes = options.reuseFlatMapKeyNodes,
      .stats = stats,
  };
  if (options.readFlatMapFieldAsStruct.empty()) {
    return params;
  }

  NIMBLE_USER_CHECK_EQ(
      type.kind(),
      Kind::Row,
      "A schema that reads FlatMaps as structs must be a Row");
  const auto& row = type.asRow();
  const auto& readerRow = readerType.asRow();
  for (const auto& name : options.readFlatMapFieldAsStruct) {
    const auto column = readerRow.getChildIdxIfExists(name);
    NIMBLE_USER_CHECK(
        column.has_value(),
        "A column read as a struct must be in the {}: {}",
        options.requestedType == nullptr ? "schema" : "requested type",
        name);
    const auto& child = *row.childAt(column.value());
    NIMBLE_USER_CHECK(
        child.isFlatMap(),
        "A column read as a struct must be a FlatMap: {}",
        name);

    // FieldReaderFactory reads the FlatMap from the MAP type that
    // 'readerType' gives it, and returns it as a struct.
    NIMBLE_USER_CHECK_EQ(
        readerRow.childAt(column.value())->kind(),
        velox::TypeKind::MAP,
        "A column read as a struct must be a MAP in the requested type: {}",
        name);

    // The struct reads every key of the schema, since the reader binds every
    // stream of the schema. When a FlatMap is empty, the writer creates one
    // child with an empty name to carry its value type, which is no key, as
    // FieldReaderFactory treats it.
    const auto& flatMap = child.asFlatMap();
    auto numKeys = flatMap.childrenCount();
    if (numKeys == 1 && flatMap.nameAt(0).empty()) {
      numKeys = 0;
    }
    NIMBLE_USER_CHECK_GT(
        numKeys, 0, "A FlatMap read as a struct must have a key: {}", name);
    std::vector<std::string> keys;
    keys.reserve(numKeys);
    for (size_t key{0}; key < numKeys; ++key) {
      keys.emplace_back(flatMap.nameAt(key));
    }
    params.flatMapFeatureSelector.emplace(
        name,
        FeatureSelection{
            .features = std::move(keys),
            .mode = SelectionMode::Include,
        });
  }
  return params;
}

} // namespace

struct StreamReader::CachedReader {
  // Decoders for present streams, keyed by stream id.
  folly::F14FastMap<uint32_t, std::unique_ptr<Decoder>> decodersByStreamId;

  // Decoders of streams absent from the current stripe, keyed by stream id.
  // rebuildReader() moves a decoder here when its stream leaves and back when
  // the stream returns, so that a stream keeps one decoder across stripes,
  // which lets the reader factory reuse the key nodes built over it.
  folly::F14FastMap<uint32_t, std::unique_ptr<Decoder>>
      sparseDecodersByStreamId;

  // Points to the same decoders in stream order, with null for absent streams.
  std::vector<EncodingViewDecoder*> streamDecoders;

  // Root of the FieldReader tree built over decodersByStreamId.
  std::unique_ptr<FieldReader> root;

  // Unbinds every decoder from the chunks of the stripe. The decoders, their
  // views and the tree stay, since only the views reference a stripe's bytes,
  // which unbound views read no more, so that the next stripe can rebind the
  // decoders and their views and, with the same presence pattern, keep the
  // tree.
  void reset() {
    for (auto* decoder : streamDecoders) {
      if (decoder != nullptr) {
        decoder->release();
      }
    }
  }

  // Moves the decoder of a stream that the stripe lacks, if the stream has
  // one, to sparseDecodersByStreamId. The decoder must stay alive, since key
  // nodes that the reader factory keeps point to it.
  void keepDecoder(uint32_t streamId) {
    const auto present = decodersByStreamId.find(streamId);
    if (present == decodersByStreamId.end()) {
      return;
    }
    NIMBLE_DEBUG_ONLY const bool kept =
        sparseDecodersByStreamId.emplace(streamId, std::move(present->second))
            .second;
    NIMBLE_DCHECK(kept, "A stream must not have two decoders");
    decodersByStreamId.erase(present);
  }

  // Returns the decoder of a stream that the stripe has, moving it back from
  // sparseDecodersByStreamId when the stream returns, or null when the stream
  // has no decoder yet.
  EncodingViewDecoder* findDecoder(uint32_t streamId) {
    const auto present = decodersByStreamId.find(streamId);
    if (present != decodersByStreamId.end()) {
      return static_cast<EncodingViewDecoder*>(present->second.get());
    }
    const auto sparse = sparseDecodersByStreamId.find(streamId);
    if (sparse == sparseDecodersByStreamId.end()) {
      return nullptr;
    }
    auto* decoder = static_cast<EncodingViewDecoder*>(sparse->second.get());
    decodersByStreamId.emplace(streamId, std::move(sparse->second));
    sparseDecodersByStreamId.erase(sparse);
    return decoder;
  }
};

StreamReader::StreamReader(
    std::shared_ptr<const Type> type,
    velox::memory::MemoryPool* pool,
    Options options)
    : type_{std::move(type)},
      pool_{velox::checkedNotNull(pool)},
      readerOptions_{std::move(options)},
      cachedKey_{pool_} {
  init();
  NIMBLE_CHECK_NOT_NULL(outputType_);
}

void StreamReader::init() {
  const auto readerType = toReaderType(
      *velox::checkedNotNull(type_.get()), readerOptions_.requestedType);
  const auto typeWithId =
      std::shared_ptr<const velox::dwio::common::TypeWithId>{
          velox::dwio::common::TypeWithId::create(readerType)};
  std::vector<uint32_t> readerOffsets;
  readerFactory_ = FieldReaderFactory::create(
      toReaderParams(*type_, *readerType, readerOptions_, &stats_),
      type_,
      typeWithId,
      readerOffsets,
      [](uint32_t /*nodeId*/) { return true; },
      pool_);

  // Types each FlatMap read as a struct as that struct, unlike typeWithId.
  outputType_ = readerFactory_->veloxType();
  inputOffsets_ = projectionStreamOffsets(*type_, &stringStreams_);
  validateFieldReaderOffsets(inputOffsets_, std::move(readerOffsets));
  decodedStringBuffers_.resize(inputOffsets_.size());
}

StreamReader::~StreamReader() = default;

folly::coro::Task<void> StreamReader::co_read(
    std::span<const std::string_view> streams,
    std::span<const RowRange> ranges,
    velox::vector_size_t outputOffset,
    const Encoding::Options& options,
    velox::VectorPtr& output) {
  checkStreamCount(streams.size(), inputOffsets_.size());
  const auto outputRanges =
      makeOutputRanges(outputType_, ranges, outputOffset, output);
  prepareRead(streams, /*streamBufferHolders=*/{}, /*alphabets=*/{}, options);

  // The streams are only valid during this call.
  SCOPE_EXIT {
    reset();
  };
  co_await co_decodeRows(ranges, outputRanges, output);
}

folly::coro::Task<void> StreamReader::co_read(
    std::span<const RowRange> ranges,
    velox::vector_size_t outputOffset,
    velox::VectorPtr& output) {
  const auto outputRanges =
      makeOutputRanges(outputType_, ranges, outputOffset, output);
  co_await co_decodeRows(ranges, outputRanges, output);
}

folly::coro::Task<void> StreamReader::co_read(
    std::span<const RowRange> sourceRanges,
    std::span<const velox::BaseVector::CopyRange> outputRanges,
    velox::VectorPtr& output) {
  validateOutputRanges(outputType_, sourceRanges, outputRanges, output);
  co_await co_decodeRows(sourceRanges, outputRanges, output);
}

void StreamReader::read(
    std::span<const RowRange> sourceRanges,
    std::span<const velox::BaseVector::CopyRange> outputRanges,
    velox::VectorPtr& output) {
  // A reader that decodes serially runs the whole read on this thread, so the
  // wait never blocks on decode tasks of an executor.
  NIMBLE_USER_CHECK(
      !readerOptions_.parallelDecodeEnabled(),
      "Synchronous reads must decode serially");
  folly::coro::blockingWait(co_read(sourceRanges, outputRanges, output));
}

void StreamReader::setStreams(
    std::span<const std::string_view> streams,
    std::span<const velox::BufferPtr> streamBufferHolders,
    const SharedDictionaryAlphabets& alphabets,
    const Encoding::Options& options) {
  checkStreamCount(streams.size(), inputOffsets_.size());
  if (!streamBufferHolders.empty()) {
    NIMBLE_USER_CHECK_EQ(
        streamBufferHolders.size(),
        streams.size(),
        "Stream buffer holders must align with the streams");
  }
  if (!alphabets.empty()) {
    NIMBLE_USER_CHECK_NULL(
        options.sharedDictionaryAlphabet,
        "Shared dictionary alphabets must come from the map or the options, not both");
  }
  prepareRead(streams, streamBufferHolders, alphabets, options);
}

StreamReader::CachedReader& StreamReader::reader() const {
  NIMBLE_CHECK(hasBoundStreams(), "No streams are bound");
  return *cachedReader_;
}

std::unique_ptr<EncodingView> StreamReader::makeEncodingView(
    std::string_view encoding,
    velox::Buffer* inputStringBuffer,
    std::unique_ptr<EncodingView> view) {
  // Points options_ to the chunk's buffer only while the view is created or
  // rebound, which is safe because the streams bind one at a time, and spares
  // a copy of the options for each chunk.
  options_.inputStringBuffer = inputStringBuffer;
  SCOPE_EXIT {
    options_.inputStringBuffer = nullptr;
  };
  return rebindEncodingView(std::move(view), encoding, pool_, options_);
}

DecodedStringBuffers* StreamReader::ensureDecodedStringBuffers(
    size_t streamIndex) {
  auto& buffers = decodedStringBuffers_[streamIndex];
  if (buffers == nullptr) {
    buffers = std::make_unique<DecodedStringBuffers>(pool_);
    stringBufferStreams_.push_back(streamIndex);
  }
  return buffers.get();
}

folly::coro::Task<void> StreamReader::co_next(
    uint32_t numRows,
    velox::VectorPtr& output) {
  co_await reader().root->co_next(numRows, output);
}

folly::coro::Task<void> StreamReader::co_skip(uint32_t numRows) {
  co_await reader().root->co_skip(numRows);
}

void StreamReader::reset() {
  // Unbind the views before the chunk buffers they reference go away. This
  // covers a reader that a failed bind left partly rebound.
  if (cachedReader_ != nullptr) {
    cachedReader_->reset();
  }
  streamsBound_ = false;
  decompressedChunks_.clear();
  loadedChunkBufferHolders_.clear();
  streamBufferHolders_.clear();

  // Keeps the decoded string buffers, so that the strings of the next stripe
  // go on after those of this one, which its outputs may hold.
  if (readerOptions_.keepDecodedStringBuffersAcrossStripes) {
    return;
  }

  // Clears the decoded string buffers of the stripe, whose views are unbound,
  // for the next stripe.
  for (const auto streamIndex : stringBufferStreams_) {
    decodedStringBuffers_[streamIndex]->clear();
  }
}

void StreamReader::loadChunks(std::string_view stream, size_t streamIndex) {
  const bool stringStream = stringStreams_[streamIndex];
  loadedChunks_.clear();
  loadedChunkBufferHolders_.clear();
  while (!stream.empty()) {
    NIMBLE_CHECK_FILE_GE(
        stream.size(), kChunkHeaderSize, "Truncated chunk header in stream");
    const char* header = stream.data();
    const auto [length, compressionType] = readChunkHeader(header);
    stream.remove_prefix(kChunkHeaderSize);
    NIMBLE_CHECK_FILE_LE(
        length, stream.size(), "Chunk data exceeds stream boundary");
    const auto payload = stream.substr(0, length);
    stream.remove_prefix(length);
    const bool compressed = compressionType != CompressionType::Uncompressed;
    if (!compressed) {
      loadedChunks_.push_back(payload);
    } else {
      // ChunkedStreamWriter compresses chunks only with Zstd or Lz4.
      NIMBLE_CHECK_FILE(
          compressionType == CompressionType::Zstd ||
              compressionType == CompressionType::Lz4,
          "Unsupported chunk compression type: {}",
          compressionType);
      auto decompressed = Compression::uncompress(
          // @lint-ignore NULLSAFECLANG nullable-dereference
          *pool_,
          compressionType,
          DataType::String,
          payload,
          /*decompressCounter=*/nullptr);
      loadedChunks_.emplace_back(
          decompressed->as<char>(), decompressed->size());
      decompressedChunks_.push_back(std::move(decompressed));
    }
    // Only string values can point into the bytes of their chunk, so only a
    // stream of strings records the buffers of its chunks. A point lookup
    // binds every stream of its stripe, most of which hold other values.
    if (!stringStream) {
      continue;
    }
    if (compressed) {
      loadedChunkBufferHolders_.push_back(decompressedChunks_.back());
    } else if (streamBufferHolders_.empty()) {
      loadedChunkBufferHolders_.emplace_back();
    } else {
      loadedChunkBufferHolders_.push_back(streamBufferHolders_[streamIndex]);
    }
  }
}

void StreamReader::bindStream(
    std::string_view stream,
    size_t streamIndex,
    const SharedDictionaryAlphabets& alphabets,
    const std::function<void()>& bindDecoder) {
  loadChunks(stream, streamIndex);

  // Gives the views of the stream's chunks buffers to decode strings into
  // that only they share, so that a read of the stream holds a few buffers
  // instead of at least one for each chunk. The decoder creates the
  // views before it returns, and they keep a pointer to the buffers, which
  // the reader owns, so options_ points to them only meanwhile.
  options_.decodedStringBuffers = stringStreams_[streamIndex]
      ? ensureDecodedStringBuffers(streamIndex)
      : nullptr;
  SCOPE_EXIT {
    options_.decodedStringBuffers = nullptr;
  };
  const auto it = alphabets.find(static_cast<uint32_t>(streamIndex));
  if (it == alphabets.end()) {
    bindDecoder();
    return;
  }

  // setStreams() takes alphabets from the map or the options, not both. The
  // decoder creates the views of the chunks before it returns, so options_
  // carries the stream's alphabet only meanwhile.
  NIMBLE_CHECK_NULL(options_.sharedDictionaryAlphabet);
  options_.sharedDictionaryAlphabet = it->second;
  SCOPE_EXIT {
    options_.sharedDictionaryAlphabet.reset();
  };
  bindDecoder();
}

void StreamReader::rebuildReader(
    std::span<const std::string_view> streams,
    const SharedDictionaryAlphabets& alphabets) {
  const EncodingViewDecoder::EncodingViewFactory encodingViewFactory =
      [this](
          std::string_view encoding,
          velox::Buffer* inputStringBuffer,
          std::unique_ptr<EncodingView> view) {
        return makeEncodingView(encoding, inputStringBuffer, std::move(view));
      };
  auto& cachedReader = *cachedReader_;
  cachedReader.streamDecoders.assign(streams.size(), nullptr);
  cachedReader.decodersByStreamId.reserve(streams.size());
  for (size_t i{0}; i < streams.size(); ++i) {
    const auto streamId = inputOffsets_[i];
    if (streams[i].empty()) {
      cachedReader.keepDecoder(streamId);
      continue;
    }

    if (auto* decoder = cachedReader.findDecoder(streamId);
        decoder != nullptr) {
      bindStream(streams[i], i, alphabets, [&] {
        // @lint-ignore NULLSAFECLANG nullable-dereference
        decoder->rebind(
            loadedChunks_, loadedChunkBufferHolders_, options_.bufferPool);
      });
      cachedReader.streamDecoders[i] = decoder;
      continue;
    }

    // TODO: Support encodings without an EncodingView.
    std::unique_ptr<EncodingViewDecoder> decoder;
    bindStream(streams[i], i, alphabets, [&] {
      decoder = std::make_unique<EncodingViewDecoder>(
          loadedChunks_,
          loadedChunkBufferHolders_,
          pool_,
          options_.bufferPool,
          encodingViewFactory);
    });
    cachedReader.streamDecoders[i] = decoder.get();
    cachedReader.decodersByStreamId.emplace(streamId, std::move(decoder));
  }
  cachedReader.root =
      readerFactory_->createReader(cachedReader.decodersByStreamId);
}

void StreamReader::prepareRead(
    std::span<const std::string_view> streams,
    std::span<const velox::BufferPtr> streamBufferHolders,
    const SharedDictionaryAlphabets& alphabets,
    const Encoding::Options& options) {
  NIMBLE_USER_CHECK_NULL(
      options.decodedStringBuffers,
      "Decoded string buffers must not be set, since the reader creates them for each stream of strings");
  reset();
  options_ = options;
  if (!streamBufferHolders.empty()) {
    streamBufferHolders_.resize(streamBufferHolders.size());
    for (size_t i{0}; i < streamBufferHolders.size(); ++i) {
      if (stringStreams_[i]) {
        streamBufferHolders_[i] = streamBufferHolders[i];
      }
    }
  }
  if (readerOptions_.parallelDecodeEnabled()) {
    // TODO: Make the encoding buffer pool safe for parallel decoding.
    options_.bufferPool = nullptr;
  }
  if (cachedReader_ != nullptr && cachedReader_->root != nullptr &&
      matchesPresenceKey(streams, cachedKey_)) {
    // The reader points to its decoders, so rebinding replaces their views and
    // keeps the reader.
    for (size_t i{0}; i < streams.size(); ++i) {
      if (!streams[i].empty()) {
        bindStream(streams[i], i, alphabets, [&] {
          cachedReader_->streamDecoders[i]->rebind(
              loadedChunks_, loadedChunkBufferHolders_, options_.bufferPool);
        });
      }
    }
    cachedReader_->root->reset();
  } else {
    if (cachedReader_ == nullptr) {
      cachedReader_ = std::make_unique<CachedReader>();
    }
    // Drop the tree first, so that a failure below leaves no usable reader
    // paired with another pattern's key.
    cachedReader_->root.reset();
    makePresenceKey(streams, cachedKey_);
    rebuildReader(streams, alphabets);
  }
  streamsBound_ = true;
}

folly::coro::Task<void> StreamReader::co_decodeRows(
    std::span<const RowRange> sourceRanges,
    std::span<const velox::BaseVector::CopyRange> outputRanges,
    velox::VectorPtr& output) {
  co_await reader().root->co_read(sourceRanges, outputRanges, output);
}

} // namespace facebook::nimble
