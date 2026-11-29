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

#include "velox/dwio/nimble/index/NimbleIndexProjector.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <typeinfo>
#include <utility>

#include "folly/ScopeGuard.h"
#include "folly/container/F14Map.h"
#include "velox/common/Casts.h"
#include "velox/common/base/Portability.h"
#include "velox/common/base/SuccinctPrinter.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/index/ClusterIndex.h"
#include "velox/dwio/nimble/selective/StripeRowSelector.h"
#include "velox/dwio/nimble/serializer/StreamDataWriter.h"
#include "velox/dwio/nimble/serializer/StreamReader.h"
#include "velox/dwio/nimble/serializer/StreamSlicer.h"

namespace facebook::nimble {

using namespace facebook::velox; // NOLINT(google-build-using-namespace)

namespace {

bool hasProjectedHybridFlatMaps(const NimbleTypeProjection& projection) {
  const auto& root = projection.nimbleType->asRow();
  for (size_t i = 0; i < root.childrenCount(); ++i) {
    if (root.childAt(i)->isHybridFlatMap() &&
        root.childAt(i)->asHybridFlatMap().groupCount() > 0) {
      return true;
    }
  }
  return false;
}

// Returns the streams that a co-load locates in each stripe: the projected
// streams of 'projection', then the key stream of 'clusterIndex', which holds
// the key chunk of the stripe.
std::vector<uint32_t> coLoadStreamIds(
    const NimbleTypeProjection& projection,
    const index::ClusterIndexBase& clusterIndex) {
  std::vector<uint32_t> streamIds;
  streamIds.reserve(projection.streamOffsets.size() + 1);
  streamIds.insert(
      streamIds.end(),
      projection.streamOffsets.begin(),
      projection.streamOffsets.end());
  streamIds.emplace_back(clusterIndex.keyStreamId());
  return streamIds;
}

// Source stream offset that a projection records for a stream the source
// lacks, such as a requested flat map key absent from the file.
constexpr uint32_t kMissingSourceStream{std::numeric_limits<uint32_t>::max()};

// Returns the position in 'projection' of each stream of 'subset', a
// projection of some of the same subfields, or -1 for a stream the source
// lacks. Returns an empty vector when both are the same projection.
std::vector<int32_t> streamPositions(
    const std::shared_ptr<const NimbleTypeProjection>& projection,
    const std::shared_ptr<const NimbleTypeProjection>& subset) {
  if (projection == subset) {
    return {};
  }
  folly::F14FastMap<uint32_t, int32_t> positionBySourceStream;
  for (size_t position = 0; position < projection->streamOffsets.size();
       ++position) {
    const auto sourceStream = projection->streamOffsets[position];
    if (sourceStream != kMissingSourceStream) {
      positionBySourceStream.emplace(
          sourceStream, static_cast<int32_t>(position));
    }
  }
  std::vector<int32_t> positions;
  positions.reserve(subset->streamOffsets.size());
  for (const auto sourceStream : subset->streamOffsets) {
    if (sourceStream == kMissingSourceStream) {
      positions.push_back(-1);
      continue;
    }
    const auto it = positionBySourceStream.find(sourceStream);
    NIMBLE_CHECK(
        it != positionBySourceStream.end(),
        "Every stream of a projection subset must be among the loaded streams");
    positions.push_back(it->second);
  }
  return positions;
}

// Returns true if 'subfield' names a Hybrid FlatMap column of 'schema' or a
// part of one.
bool onHybridFlatMap(const Type& schema, const Subfield& subfield) {
  const auto& row = schema.asRow();
  const auto index = row.findChild(subfield.baseName());
  return index.has_value() && row.childAt(*index)->isHybridFlatMap();
}

// Returns true if 'subfield' names a flat map column of 'schema' or a part of
// one.
bool onFlatMap(const Type& schema, const Subfield& subfield) {
  const auto& row = schema.asRow();
  const auto index = row.findChild(subfield.baseName());
  return index.has_value() && row.childAt(*index)->isFlatMap();
}

// Sorts 'ranges' by start row and merges the overlapping and adjacent ones in
// place, giving the union of the request ranges of a stripe.
void mergeRequestRanges(std::vector<RowRange>& ranges) {
  if (ranges.empty()) {
    return;
  }
  std::sort(ranges.begin(), ranges.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.startRow < rhs.startRow;
  });
  size_t outputIndex{0};
  for (size_t inputIndex = 1; inputIndex < ranges.size(); ++inputIndex) {
    if (ranges[inputIndex].startRow <= ranges[outputIndex].endRow) {
      ranges[outputIndex].endRow =
          std::max(ranges[outputIndex].endRow, ranges[inputIndex].endRow);
    } else {
      ranges[++outputIndex] = ranges[inputIndex];
    }
  }
  ranges.resize(outputIndex + 1);
}

void validateReaderOptions(const velox::dwio::common::ReaderOptions& options) {
  NIMBLE_CHECK_NOT_NULL(
      options.dataIoStats(),
      "NimbleIndexProjector requires ReaderOptions::dataIoStats to be set");
  NIMBLE_CHECK_NOT_NULL(
      options.metadataIoStats(),
      "NimbleIndexProjector requires ReaderOptions::metadataIoStats to be set");
  NIMBLE_CHECK_NOT_NULL(
      options.indexIoStats(),
      "NimbleIndexProjector requires ReaderOptions::indexIoStats to be set");
}

} // namespace

std::string NimbleIndexProjector::Stats::toString() const {
  return fmt::format(
      "Stats(numReadStripes={}, numLoadedStripes={}, numSlicedStripes={}, "
      "slicedStripePct={:.2f}%, numReadRows={}, numProjectedRows={}, "
      "numOutputBytes={}, numPlannedBytes={}, numMaxBytesTruncations={}, "
      "numKeyStreamCoLoads={}, numReusedFlatMapKeyNodes={}, "
      "numFilterInputRows={}, lookupTiming=[{}], prepareTiming=[{}], "
      "scanTiming=[{}], projectionTiming=[{}], filterTiming=[{}])",
      numReadStripes,
      numLoadedStripes,
      numSlicedStripes,
      numReadStripes == 0
          ? 0.0
          : 100.0 * static_cast<double>(numSlicedStripes) / numReadStripes,
      numReadRows,
      numProjectedRows,
      velox::succinctBytes(numOutputBytes),
      velox::succinctBytes(numPlannedBytes),
      numMaxBytesTruncations,
      numKeyStreamCoLoads,
      numReusedFlatMapKeyNodes,
      numFilterInputRows,
      lookupTiming.toString(),
      prepareTiming.toString(),
      scanTiming.toString(),
      projectionTiming.toString(),
      filterTiming.toString());
}

template <typename Update>
void NimbleIndexProjector::updateStats(Update&& update) {
  velox::tsan_lock_guard<std::mutex> lock(statsLock_);
  std::forward<Update>(update)(stats_);
}

void NimbleIndexProjector::recordStatsTiming(
    velox::CpuWallTiming Stats::* field,
    const velox::CpuWallTiming& timing) {
  updateStats([field, &timing](Stats& stats) { (stats.*field).add(timing); });
}

void NimbleIndexProjector::setTimingEnabled(bool enabled) {
  timingEnabled_ = enabled;
}

void NimbleIndexProjector::setVerifyStreamChecksums(
    bool verifyStreamChecksums) {
  if (verifyStreamChecksums == (streamChecksum_ != nullptr)) {
    return;
  }
  streamChecksum_.reset();
  streamTrailerSize_ = 0;
  streamTrailerChecksumOffset_ = 0;
  initStreamChecksum(verifyStreamChecksums);
}

NimbleIndexProjector::Stats NimbleIndexProjector::stats() const {
  velox::tsan_lock_guard<std::mutex> lock(statsLock_);
  auto stats = stats_;

  // The stream reader counts the key nodes that it reuses, so a report reads
  // its count instead of each projection adding to stats_.
  if (streamReader_ != nullptr) {
    stats.numReusedFlatMapKeyNodes =
        streamReader_->stats().numReusedFlatMapKeyNodes();
  }
  return stats;
}

namespace {

// Adapter that lets serializer helpers append directly into an already
// allocated IOBuf. resize() only advances the IOBuf length within existing
// tailroom; it never reallocates.
class IOBufAppender {
 public:
  explicit IOBufAppender(folly::IOBuf& buffer) : buffer_{buffer} {}

  size_t size() const {
    return buffer_.length();
  }

  void resize(size_t size) {
    const auto currentSize = buffer_.length();
    NIMBLE_CHECK_GE(
        size, currentSize, "IOBufAppender only supports appending data");
    const auto appendSize = size - currentSize;
    NIMBLE_CHECK_LE(
        appendSize,
        buffer_.tailroom(),
        "Estimated trailer tailroom is too small: {} > {}",
        appendSize,
        buffer_.tailroom());
    buffer_.append(appendSize);
  }

  char* data() {
    return reinterpret_cast<char*>(buffer_.writableData());
  }

 private:
  folly::IOBuf& buffer_;
};

constexpr auto kTabletTrailerEncoding = EncodingType::FixedBitWidth;

size_t estimateTabletTrailerSize(
    size_t numPresentStreams,
    size_t numUniqueStreams) {
  return serde::detail::estimateTrailerSize(
      numPresentStreams,
      numUniqueStreams,
      kTabletTrailerEncoding,
      kTabletTrailerEncoding,
      kTabletTrailerEncoding);
}

template <typename Buffer>
void writeTabletTrailer(
    const std::vector<uint32_t>& streamIds,
    const std::vector<uint32_t>& streamSizeIndices,
    const std::vector<uint32_t>& uniqueStreamSizes,
    Buffer& buffer) {
  serde::detail::writeTrailer(
      streamIds,
      streamSizeIndices,
      uniqueStreamSizes,
      kTabletTrailerEncoding,
      kTabletTrailerEncoding,
      kTabletTrailerEncoding,
      buffer);
}

std::unique_ptr<DataInput> createDataInput(
    const velox::FileHandle& fileHandle,
    const velox::dwio::common::ReaderOptions& options,
    BlockCache* blockCache) {
  if (blockCache != nullptr) {
    return std::make_unique<CachedDataInput>(
        fileHandle.file,
        CachedDataInput::Options{
            .pool = &options.memoryPool(),
            .cache = blockCache,
            .fileId = fileHandle.uuid,
            .ioStats = options.dataIoStats(),
        });
  }

  DirectDataInput::Options dataInputOptions;
  dataInputOptions.pool = &options.memoryPool();
  dataInputOptions.ioStats = options.dataIoStats();
  dataInputOptions.maxCoalesceDistance = options.maxCoalesceDistance();
  dataInputOptions.maxCoalesceBytes = options.maxCoalesceBytes();
  return std::make_unique<DirectDataInput>(fileHandle.file, dataInputOptions);
}

void freeDataHandle(void* /*buf*/, void* userData) {
  delete static_cast<DataInput::Handle*>(userData);
}

} // namespace

std::unique_ptr<NimbleIndexProjector> NimbleIndexProjector::create(
    TabletReaderCache& tabletReaderCache,
    const velox::FileHandle& fileHandle,
    const std::vector<Subfield>& projectedSubfields,
    folly::F14FastSet<std::string> readFlatMapFieldAsStruct,
    BlockCache* blockCache,
    const velox::dwio::common::ReaderOptions& options) {
  validateReaderOptions(options);
  auto cached = tabletReaderCache.get(
      fileHandle.file, TabletReader::configureOptions(options));
  auto projection =
      std::make_shared<NimbleTypeProjection>(buildProjectedNimbleType(
          cached->nimbleSchema().get(),
          projectedSubfields,
          &options.memoryPool()));
  // Aliased onto `cached` so the projector owns the cache entry, not just the
  // tablet. The entry holds the IoStatistics the tablet writes its metadata and
  // index reads into, and retiring it hands those totals off and stops watching
  // them -- so an entry that retired while this projector was still reading
  // would leave the rest of its IO reported by nobody.
  auto tablet = std::shared_ptr<TabletReader>(cached, cached->tablet().get());
  return create(
      std::move(tablet),
      fileHandle,
      std::move(projection),
      std::move(readFlatMapFieldAsStruct),
      blockCache,
      options);
}

std::unique_ptr<NimbleIndexProjector> NimbleIndexProjector::create(
    TabletReaderCache& tabletReaderCache,
    const velox::FileHandle& fileHandle,
    const std::vector<Subfield>& outputSubfields,
    const velox::common::SubfieldFilters& filters,
    folly::F14FastSet<std::string> readFlatMapFieldAsStruct,
    BlockCache* blockCache,
    const velox::dwio::common::ReaderOptions& options) {
  if (filters.empty()) {
    return create(
        tabletReaderCache,
        fileHandle,
        outputSubfields,
        std::move(readFlatMapFieldAsStruct),
        blockCache,
        options);
  }
  validateReaderOptions(options);
  auto cached = tabletReaderCache.get(
      fileHandle.file, TabletReader::configureOptions(options));
  const auto* schema = cached->nimbleSchema().get();
  StripeRowSelector::validateFilters(filters, *schema);

  std::vector<Subfield> loadedSubfields;
  loadedSubfields.reserve(outputSubfields.size() + filters.size());
  for (const auto& subfield : outputSubfields) {
    loadedSubfields.push_back(subfield.clone());
  }
  // Skips filter subfields under an output subfield: the output subfield loads
  // them already, and listing both narrows the output subfield to the nested
  // field.
  for (const auto& [subfield, _] : filters) {
    const bool loadedByOutput = std::any_of(
        outputSubfields.begin(),
        outputSubfields.end(),
        [&subfield](const auto& outputSubfield) {
          return outputSubfield.isPrefix(subfield);
        });
    if (!loadedByOutput) {
      loadedSubfields.push_back(subfield.clone());
    }
  }
  // A flat map column projects only through its keys, so a filter on the
  // column itself reads the column's nulls through a loaded key.
  for (const auto& [subfield, _] : filters) {
    if (subfield.path().size() != 1 || !onFlatMap(*schema, subfield)) {
      continue;
    }
    NIMBLE_USER_CHECK(
        std::any_of(
            loadedSubfields.begin(),
            loadedSubfields.end(),
            [&subfield](const auto& loadedSubfield) {
              return loadedSubfield.path().size() > 1 &&
                  loadedSubfield.baseName() == subfield.baseName();
            }),
        "A filter on a flat map column needs one of the column's keys among "
        "the returned or filtered subfields: {}",
        subfield.toString());
  }
  auto outputProjection = std::make_shared<NimbleTypeProjection>(
      buildProjectedNimbleType(schema, outputSubfields, &options.memoryPool()));
  auto projection = std::make_shared<NimbleTypeProjection>(
      buildProjectedNimbleType(schema, loadedSubfields, &options.memoryPool()));
  // Aliased onto `cached` for the same reason as in the overload above.
  auto tablet = std::shared_ptr<TabletReader>(cached, cached->tablet().get());
  Encoding::Options encodingOptions;
  encodingOptions.useVarintRowCount =
      tablet->properties().compactRowCountEncoding();
  // The selective readers cannot read Hybrid FlatMap columns, which only
  // returned columns can be. The row selector gets a projection without them
  // and then selects rows without reading the returned columns. It does the
  // same when FlatMap columns return as structs, which the selective readers
  // return as maps, so the stream reader decodes the returned columns.
  std::vector<Subfield> selectorSubfields;
  for (const auto& subfield : loadedSubfields) {
    if (!onHybridFlatMap(*schema, subfield)) {
      selectorSubfields.push_back(subfield.clone());
    }
  }
  auto selectorProjection = projection;
  std::shared_ptr<const NimbleTypeProjection> selectorOutputProjection;
  if (selectorSubfields.size() != loadedSubfields.size()) {
    selectorProjection =
        std::make_shared<NimbleTypeProjection>(buildProjectedNimbleType(
            schema, selectorSubfields, &options.memoryPool()));
  } else if (readFlatMapFieldAsStruct.empty()) {
    selectorOutputProjection = outputProjection;
  }
  auto rowSelector = std::make_unique<StripeRowSelector>(
      std::move(selectorProjection),
      filters,
      std::move(selectorOutputProjection),
      encodingOptions,
      &options.memoryPool());
  return std::unique_ptr<NimbleIndexProjector>(new NimbleIndexProjector(
      std::move(tablet),
      fileHandle.file,
      createDataInput(fileHandle, options, blockCache),
      std::move(projection),
      std::move(outputProjection),
      std::move(rowSelector),
      std::move(readFlatMapFieldAsStruct),
      &options.memoryPool(),
      options.dataIoStats(),
      options.verifyStreamChecksums(),
      options.coLoadKeyStreams()));
}

std::unique_ptr<NimbleIndexProjector> NimbleIndexProjector::create(
    std::shared_ptr<TabletReader> tablet,
    const velox::FileHandle& fileHandle,
    std::shared_ptr<const NimbleTypeProjection> projection,
    folly::F14FastSet<std::string> readFlatMapFieldAsStruct,
    BlockCache* blockCache,
    const velox::dwio::common::ReaderOptions& options) {
  validateReaderOptions(options);
  NIMBLE_CHECK_NOT_NULL(tablet);
  NIMBLE_CHECK_NOT_NULL(projection);
  auto outputProjection = projection;
  return std::unique_ptr<NimbleIndexProjector>(new NimbleIndexProjector(
      std::move(tablet),
      fileHandle.file,
      createDataInput(fileHandle, options, blockCache),
      std::move(projection),
      std::move(outputProjection),
      /*rowSelector=*/nullptr,
      std::move(readFlatMapFieldAsStruct),
      &options.memoryPool(),
      options.dataIoStats(),
      options.verifyStreamChecksums(),
      options.coLoadKeyStreams()));
}

NimbleIndexProjector::NimbleIndexProjector(
    std::shared_ptr<TabletReader> tablet,
    std::shared_ptr<velox::ReadFile> file,
    std::unique_ptr<DataInput> dataInput,
    std::shared_ptr<const NimbleTypeProjection> projection,
    std::shared_ptr<const NimbleTypeProjection> outputProjection,
    std::unique_ptr<StripeRowSelector> rowSelector,
    folly::F14FastSet<std::string> readFlatMapFieldAsStruct,
    velox::memory::MemoryPool* pool,
    std::shared_ptr<velox::io::IoStatistics> ioStats,
    bool verifyStreamChecksums,
    bool coLoadKeyStreams)
    : file_{std::move(file)},
      tablet_{std::move(tablet)},
      ioStats_{std::move(ioStats)},
      pool_{pool},
      clusterIndex_{velox::checkedNotNull(tablet_->clusterIndex())},
      numStripes_{tablet_->stripeCount()},
      coLoadKeyStreams_{
          coLoadKeyStreams &&
          clusterIndex_->keyStreamLayout() == index::KeyStreamLayout::kStripe},
      projection_{std::move(projection)},
      outputProjection_{std::move(outputProjection)},
      hasProjectedHybridFlatMaps_{
          hasProjectedHybridFlatMaps(*outputProjection_)},
      coLoadStreamIds_{
          coLoadKeyStreams_ ? coLoadStreamIds(*projection_, *clusterIndex_)
                            : std::vector<uint32_t>{}},
      readFlatMapFieldAsStruct_{std::move(readFlatMapFieldAsStruct)},
      outputStreamPositions_{streamPositions(projection_, outputProjection_)},
      rowSelector_{std::move(rowSelector)},
      selectorStreamPositions_{
          rowSelector_ == nullptr
              ? std::vector<int32_t>{}
              : streamPositions(projection_, rowSelector_->projection())},
      dataInput_{std::move(dataInput)} {
  NIMBLE_CHECK(
      !tablet_->properties().hasTopLevelNulls(),
      "NimbleIndexProjector does not support top-level null rows");
  NIMBLE_CHECK_GT(numStripes_, 0, "NimbleIndexProjector requires stripes");
  // File-level index ranges address rows with 32-bit offsets.
  NIMBLE_CHECK_LE(
      tablet_->tabletRowCount(),
      std::numeric_limits<uint32_t>::max(),
      "NimbleIndexProjector row count exceeds supported range");
  validateProjection();
  initStreamChecksum(verifyStreamChecksums);

  // Rejects the whole file rather than only the projected streams: no cheap
  // per-stream binding query exists for file and external scopes, and
  // resolving an alphabet just to test for one would decode it.
  if (tablet_->hasStripeDictionaries() ||
      tablet_->hasFileOrExternalDictionaries()) {
    NIMBLE_UNSUPPORTED(
        "NimbleIndexProjector does not support shared dictionary encoding");
  }

  NIMBLE_CHECK_EQ(
      projection_->streamOffsets.size(),
      projection_->barrierStreams.size(),
      "Projected stream offsets and barrier stream mask must align");
  NIMBLE_CHECK_EQ(
      outputProjection_->streamOffsets.size(),
      outputProjection_->barrierStreams.size(),
      "Returned stream offsets and barrier stream mask must align");
  if (rowSelector_ == nullptr) {
    NIMBLE_CHECK(
        projection_ == outputProjection_,
        "An unfiltered projector returns the columns it loads");
  }
}

NimbleIndexProjector::~NimbleIndexProjector() = default;

void NimbleIndexProjector::initStreamChecksum(bool verifyStreamChecksums) {
  // A file whose stream trailers carry no checksum is read unverified. Each
  // stream's checksum uses the file's ChecksumType, the same one the postscript
  // records for the whole-file checksum, so when verifying, a type this binary
  // cannot build is rejected outright by ChecksumFactory.
  const auto& streamTrailerLayout = tablet_->properties().streamTrailerLayout();
  if (!verifyStreamChecksums ||
      !streamTrailerLayout.checksumOffset().has_value()) {
    return;
  }
  streamChecksum_ = ChecksumFactory::create(tablet_->checksumType());
  streamTrailerSize_ = streamTrailerLayout.size();
  streamTrailerChecksumOffset_ = *streamTrailerLayout.checksumOffset();
}

void NimbleIndexProjector::loadStripes(
    const index::IndexLookup::LookupRequest& request,
    const Options& options) {
  initRequest(request, options);
  if (!coLoadKeyStreams_ || request.options().rowRange.has_value() ||
      typeid(request) != typeid(index::IndexLookup::LookupRequest)) {
    lookupRows();
    prepareStripes();
    loadStripeStreams();
    return;
  }

  // The lookup and the resume keys read the key chunks of a co-load, so
  // ctx_.coLoadedKeyChunks keeps them until the request ends.
  coLoadStripes();
  lookupRows();
  prepareStripes();
  assignCoLoadedStreams();
}

NimbleIndexProjector::SerializedResult NimbleIndexProjector::projectStreams(
    const index::IndexLookup::LookupRequest& request,
    const Options& options) {
  SCOPE_EXIT {
    clearRequest();
  };
  loadStripes(request, options);
  selectRows(/*readValues=*/false);
  return processStripeStreams();
}

folly::coro::Task<NimbleIndexProjector::RowProjectionResult>
NimbleIndexProjector::co_projectRows(
    const index::IndexLookup::LookupRequest& request,
    const Options& options) {
  if (rowSelector_ != nullptr && rowSelector_->readsValues()) {
    co_return projectSelectedRows(request, options);
  }
  ensureStreamReader();
  SCOPE_EXIT {
    clearRequest();
  };
  loadStripes(request, options);
  selectRows(/*readValues=*/false);
  NIMBLE_CHECK_NOT_NULL(streamReader_);
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::projectionTiming, timing);
      }};
  auto result = makeRowProjectionResult(streamReader_->outputType());

  ScopedVector<velox::vector_size_t> stripeOutputRows{
      ctx_.numRequests, pool_, &encodingBufferPool_};
  std::fill(stripeOutputRows.begin(), stripeOutputRows.end(), 0);
  const auto decodingOptions = encodingOptions(options.cacheEncodingView);
  for (size_t stripeOffset{0}; stripeOffset < ctx_.plan.stripeIndices.size();
       ++stripeOffset) {
    updateStats([numRows = ctx_.plan.numRows[stripeOffset]](Stats& stats) {
      ++stats.numReadStripes;
      stats.numReadRows += numRows;
    });
    // StreamReader consumes one view per projected stream and can read
    // duplicate views directly. Canonical metadata is only needed when
    // serializing a stripe to emit each unique payload once.
    const auto& streams = collectOutputStreamViews(
                              stripeOffset,
                              /*resolveCanonicalStreams=*/false)
                              .streams;
    const auto streamBufferHolders = options.zeroCopyStrings
        ? makeStreamBufferHolders(
              streams, streamReader_->stringStreams(), ctx_.dataHandle)
        : std::vector<velox::BufferPtr>{};
    streamReader_->setStreams(
        streams, streamBufferHolders, /*alphabets=*/{}, decodingOptions);
    // Release the views before the stripe's streams go away.
    SCOPE_EXIT {
      streamReader_->reset();
    };
    // co_read() takes the output by reference and may reassign it, so it gets
    // its own handle rather than result.values; the check below holds it to
    // filling the vector this function allocated.
    velox::VectorPtr outputVector = result.values;
    // Reads the ranges whose output rows follow each other, and whose source
    // rows ascend without overlap, in one call, so the readers walk their
    // streams once for the run instead of once for each request.
    std::vector<RowRange> runRanges;
    velox::vector_size_t runOutputOffset{0};
    velox::vector_size_t runRows{0};
    for (const auto& range : plannedStripeRanges(stripeOffset)) {
      const auto runs = collectRuns(stripeOffset, range.rowRange);
      if (runs.empty()) {
        continue;
      }
      uint32_t numRows{0};
      for (const auto& run : runs) {
        numRows += run.numRows();
      }
      const auto outputOffset = result.responses[range.requestIndex].offset +
          stripeOutputRows[range.requestIndex];
      if (!runRanges.empty() &&
          (outputOffset != runOutputOffset + runRows ||
           runs.front().startRow < runRanges.back().endRow)) {
        co_await streamReader_->co_read(
            runRanges, runOutputOffset, outputVector);
        runRanges.clear();
      }
      if (runRanges.empty()) {
        runOutputOffset = outputOffset;
        runRows = 0;
      }
      // Copies the runs, which the next collectRuns() call overwrites.
      runRanges.insert(runRanges.end(), runs.begin(), runs.end());
      runRows += static_cast<velox::vector_size_t>(numRows);
      stripeOutputRows[range.requestIndex] +=
          static_cast<velox::vector_size_t>(numRows);
      updateStats(
          [numRows](Stats& stats) { stats.numProjectedRows += numRows; });
    }
    if (!runRanges.empty()) {
      co_await streamReader_->co_read(runRanges, runOutputOffset, outputVector);
    }
    NIMBLE_CHECK_EQ(
        static_cast<const void*>(outputVector.get()),
        static_cast<const void*>(result.values.get()),
        "Read must not replace the output vector");
  }

  for (size_t i{0}; i < ctx_.numRequests; ++i) {
    NIMBLE_CHECK_EQ(
        stripeOutputRows[i],
        result.responses[i].size,
        "Decoded response row count mismatch");
  }
  updateStats([outputBytes = result.values->retainedSize()](Stats& stats) {
    stats.numOutputBytes += outputBytes;
  });
  co_return result;
}

NimbleIndexProjector::RowProjectionResult
NimbleIndexProjector::projectSelectedRows(
    const index::IndexLookup::LookupRequest& request,
    const Options& options) {
  SCOPE_EXIT {
    clearRequest();
  };
  loadStripes(request, options);
  selectRows(/*readValues=*/true);
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::projectionTiming, timing);
      }};
  auto result = makeRowProjectionResult(
      convertToVeloxType(*outputProjection_->nimbleType));
  copySelectedValues(result);
  updateStats([outputBytes = result.values->retainedSize()](Stats& stats) {
    stats.numOutputBytes += outputBytes;
  });
  return result;
}

NimbleIndexProjector::RowProjectionResult
NimbleIndexProjector::makeRowProjectionResult(
    const velox::TypePtr& outputType) {
  RowProjectionResult result;
  result.responses.resize(ctx_.numRequests);

  auto& outputRowsPerRequest = ctx_.outputRowsPerRequest;
  outputRowsPerRequest.assign(ctx_.numRequests, 0);
  for (size_t stripeOffset{0}; stripeOffset < ctx_.plan.stripeIndices.size();
       ++stripeOffset) {
    for (const auto& range : plannedStripeRanges(stripeOffset)) {
      outputRowsPerRequest[range.requestIndex] +=
          numSelectedRows(stripeOffset, range.rowRange);
    }
  }

  uint64_t totalRows{0};
  prepareResumeKeys();
  for (size_t i{0}; i < ctx_.numRequests; ++i) {
    NIMBLE_CHECK_LE(
        totalRows + outputRowsPerRequest[i],
        static_cast<uint64_t>(std::numeric_limits<velox::vector_size_t>::max()),
        "Vector result exceeds the Velox vector row limit");
    result.responses[i] = RowProjectionResponse{
        .offset = static_cast<velox::vector_size_t>(totalRows),
        .size = static_cast<velox::vector_size_t>(outputRowsPerRequest[i]),
        .resumeKey = ctx_.resumeKeys[i],
    };
    totalRows += outputRowsPerRequest[i];
  }

  result.values =
      velox::checkedPointerCast<velox::RowVector>(velox::BaseVector::create(
          outputType, static_cast<velox::vector_size_t>(totalRows), pool_));
  return result;
}

std::vector<StripeSelection> NimbleIndexProjector::lookup(
    const velox::serializer::EncodedKeyBounds& bounds) {
  std::unique_ptr<index::KeyCursor> keyCursor;
  return lookup(bounds, /*keyChunk=*/std::nullopt, keyCursor);
}

std::vector<StripeSelection> NimbleIndexProjector::lookup(
    const velox::serializer::EncodedKeyBounds& bounds,
    const std::optional<index::ClusterIndexBase::KeyChunk>& keyChunk,
    std::unique_ptr<index::KeyCursor>& keyCursor) {
  NIMBLE_CHECK_NULL(ctx_.request, "Cannot look up rows during a projection");
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::lookupTiming, timing);
      }};
  auto result = clusterIndex().seek(bounds, keyChunk);
  keyCursor = std::move(result.keyCursor);
  return lookup(result.rows);
}

nimble::StripeRange NimbleIndexProjector::lookupStripes(
    const velox::serializer::EncodedKeyBounds& bounds) {
  NIMBLE_CHECK_NULL(ctx_.request, "Cannot look up rows during a projection");
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::lookupTiming, timing);
      }};
  const auto stripes = clusterIndex_->lookupStripes(
      *index::IndexLookup::LookupRequest::rangeScan({bounds}));
  NIMBLE_CHECK_EQ(stripes.size(), 1);
  return stripes.front();
}

std::vector<StripeSelection> NimbleIndexProjector::lookup(
    const RowRange& rowRange) {
  NIMBLE_CHECK_NULL(ctx_.request, "Cannot look up rows during a projection");
  NIMBLE_CHECK_LE(rowRange.endRow, tablet_->tabletRowCount());
  if (rowRange.empty()) {
    return {};
  }

  const auto firstStripeIndex = tablet_->rowToStripe(rowRange.startRow);
  const auto endStripeIndex = tablet_->rowToStripe(rowRange.endRow - 1) + 1;
  std::vector<StripeSelection> stripeSelections;
  stripeSelections.reserve(endStripeIndex - firstStripeIndex);
  for (auto stripeIndex = firstStripeIndex; stripeIndex < endStripeIndex;
       ++stripeIndex) {
    stripeSelections.push_back(
        StripeSelection{
            .stripeIndex = stripeIndex,
            .startRow =
                static_cast<uint32_t>(tablet_->stripeStartRow(stripeIndex)),
            .numRows = stripeRowCount(stripeIndex),
            .rowRange = stripeRowRange(stripeIndex, rowRange),
        });
  }
  return stripeSelections;
}

std::vector<facebook::nimble::ProjectedStripe>
NimbleIndexProjector::loadStripeStreams(
    uint32_t stripeOffset,
    uint32_t numStripes) {
  NIMBLE_CHECK_NULL(ctx_.request, "Cannot load stripes during a projection");
  // Iterators decode the loaded streams with projectedNimbleType(), which for
  // a filtered projector covers only the returned columns.
  NIMBLE_USER_CHECK_NULL(
      rowSelector_, "A filtered projector cannot load stripes for iterators");
  SCOPE_EXIT {
    clearRequest();
  };

  {
    OptionalCpuWallTimer timer{
        timingEnabled_, [this](const velox::CpuWallTiming& timing) {
          recordStatsTiming(&Stats::prepareTiming, timing);
        }};
    const auto stripes = tablet_->stripeIdentifiers(stripeOffset, numStripes);
    NIMBLE_CHECK_EQ(stripes.size(), numStripes);
    // The key stream of a stripe holds the key chunk of its rows.
    if (coLoadKeyStreams_) {
      std::vector<uint32_t> stripeIndices(numStripes);
      std::iota(stripeIndices.begin(), stripeIndices.end(), stripeOffset);
      addStripesToCoLoad(stripeIndices, stripes);
    }
    for (uint32_t i{0}; i < numStripes; ++i) {
      const auto stripeIndex = stripeOffset + i;
      const auto streams = coLoadKeyStreams_
          ? locateCoLoadedStreams(stripeIndex)
          : locateStripeStreams(stripes[i]);
      appendStripePlan(stripeIndex, /*rangeOffset=*/0, streams);
      updateStats([projectedBytes = streams.projectedBytes](Stats& stats) {
        stats.numPlannedBytes += projectedBytes;
      });
    }
  }

  std::vector<index::ClusterIndexBase::KeyChunk> keyChunks;
  if (coLoadKeyStreams_) {
    keyChunks = loadCoLoadedStreams();
    NIMBLE_CHECK_EQ(keyChunks.size(), numStripes);
    assignCoLoadedStreams();
  } else {
    loadStripeStreams();
  }

  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::projectionTiming, timing);
      }};
  std::vector<facebook::nimble::ProjectedStripe> result;
  result.reserve(numStripes);
  for (uint32_t i{0}; i < numStripes; ++i) {
    const auto stripeIndex = stripeOffset + i;
    auto& streams = collectStripeStreamViews(
                        i,
                        /*resolveCanonicalStreams=*/false)
                        .streams;
    const auto numRows = ctx_.plan.numRows[i];
    const auto stripeBytes = ctx_.plan.projectedBytes[i];
    updateStats([hasStreams = ctx_.plan.numStreams[i] > 0,
                 numRows,
                 stripeBytes](Stats& stats) {
      if (hasStreams) {
        ++stats.numReadStripes;
        stats.numReadRows += numRows;
      }
      stats.numProjectedRows += numRows;
      stats.numOutputBytes += stripeBytes;
    });
    result.push_back(
        facebook::nimble::ProjectedStripe{
            .selection =
                StripeSelection{
                    .stripeIndex = stripeIndex,
                    .startRow = static_cast<uint32_t>(
                        tablet_->stripeStartRow(stripeIndex)),
                    .numRows = numRows,
                    .rowRange = RowRange{0, numRows},
                },
            .streams = std::move(streams),
            .dataHandle = ctx_.dataHandle,
            .keyChunk = keyChunks.empty() ? std::nullopt
                                          : std::make_optional(keyChunks[i]),
        });
  }
  return result;
}

Encoding::Options NimbleIndexProjector::encodingOptions(
    bool cacheEncodingView) {
  Encoding::Options options;
  options.useVarintRowCount = tablet_->properties().compactRowCountEncoding();
  options.bufferPool = &encodingBufferPool_;
  options.cacheEncodingView = cacheEncodingView;
  return options;
}

void NimbleIndexProjector::ensureStreamReader() {
  if (streamReader_ != nullptr) {
    return;
  }
  auto streamReader = std::make_unique<StreamReader>(
      outputProjection_->nimbleType,
      pool_,
      StreamReader::Options{
          .readFlatMapFieldAsStruct = readFlatMapFieldAsStruct_,
      });

  // stats() reads the stream reader, from any thread, under the stats lock.
  velox::tsan_lock_guard<std::mutex> lock(statsLock_);
  streamReader_ = std::move(streamReader);
}

void NimbleIndexProjector::setResumeKey(
    uint32_t requestIndex,
    uint32_t resolvedStripeIndex,
    uint32_t readEndRow,
    bool partialRead) {
  if (ctx_.resumeKeys[requestIndex].has_value()) {
    return;
  }
  // More rows remain iff we clipped mid-stripe, or the request continues into
  // the next stripe. A request occupies one contiguous stripe span, so
  // "continues" can only mean the immediately-next stripe -- no scan needed.
  bool hasMore = partialRead;
  const auto& resolvedStripes = ctx_.stripeRanges.resolvedStripes;
  const uint32_t nextResolvedStripeIndex = resolvedStripeIndex + 1;
  // Only the immediately-next stripe can continue the request, so skip the
  // scan when the next resolved stripe is not adjacent. Requests cover one
  // contiguous stripe run, so a non-adjacent successor could never hold this
  // request anyway -- the adjacency test just avoids scanning its ranges to
  // find that out.
  if (!hasMore && nextResolvedStripeIndex < resolvedStripes.size() &&
      resolvedStripes[nextResolvedStripeIndex] ==
          resolvedStripes[resolvedStripeIndex] + 1) {
    const auto ranges = ctx_.stripeRanges.getRanges(nextResolvedStripeIndex);
    hasMore = std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) {
      return range.requestIndex == requestIndex;
    });
  }
  // The first un-returned row is row readEndRow of this stripe, the clip
  // point, for a mid-stripe cut, and the first row of the next stripe for a
  // boundary cap, where readEndRow is this stripe's end.
  if (hasMore) {
    const uint32_t stripeIndex = resolvedStripes[resolvedStripeIndex];
    ctx_.resumeKeys[requestIndex] = partialRead
        ? keyAtStripeRow(stripeIndex, readEndRow)
        : keyAtStripeRow(stripeIndex + 1, /*rowInStripe=*/0);
  }
}

std::string NimbleIndexProjector::keyAtStripeRow(
    uint32_t stripe,
    uint32_t rowInStripe) const {
  if (ctx_.coLoadedKeyChunks.empty()) {
    return clusterIndex_->keyAtRow(
        static_cast<uint32_t>(tablet_->stripeStartRow(stripe)) + rowInStripe);
  }
  const auto* keyChunk = coLoadedKeyChunk(stripe);
  NIMBLE_CHECK_NOT_NULL(
      keyChunk,
      "A resume key must be in a stripe that the co-load loaded: {}",
      stripe);
  return clusterIndex_->keyAtRow(rowInStripe, *keyChunk);
}

namespace {

// Loads stripe-group metadata while planning this projection, so the stripes
// of a group share one load. Planning asks for the stripes its key lookups
// found, the resolved stripes, in ascending order. A co-load, which picks its
// stripes before the key lookups, uses the stripes that index metadata finds
// for the requests as its resolved stripes. The stripe groups that hold
// them are the resolved groups. A load takes the group of the stripe asked
// for, whatever its size, plus the next resolved groups while the load's
// summed StripeGroupDescriptor::metadataSize stays within a byte budget. The
// first group that does not fit ends the load. The groups of the last load
// form the window. Stripes are asked for in ascending order, so a stripe
// outside the window lies past all of the window's groups, and its load
// replaces the window.
//
// For example, take resolved stripes {2, 3, 8, 15}, where stripes 2 and 3 are
// in group 1, stripe 8 is in group 4 and stripe 15 is in group 7. Calls name a
// stripe by its position in the resolved stripes, so stripeIdentifier(0) asks
// for stripe 2. With a budget that fits two groups, stripeIdentifier(0) loads
// groups 1 and 4. stripeIdentifier(1) and stripeIdentifier(2) use that window,
// and stripeIdentifier(3) loads group 7.
class StripeGroupLoader {
 public:
  // Groups `resolvedStripes` by stripe group from metadata held in memory, so
  // it does no IO. `resolvedStripes` must be strictly ascending, and must
  // outlive this object unchanged. `maxBytesPerLoad` is the byte budget of a
  // load; see
  // NimbleIndexProjector::Options::maxStripeGroupMetadataBytesPerLoad.
  StripeGroupLoader(
      const TabletReader& tablet,
      std::span<const uint32_t> resolvedStripes,
      uint64_t maxBytesPerLoad)
      : tablet_{tablet},
        resolvedStripes_{resolvedStripes},
        maxBytesPerLoad_{maxBytesPerLoad} {
    for (const auto& descriptor :
         tablet_.stripeGroupDescriptors(resolvedStripes_)) {
      if (!resolvedGroups_.empty() &&
          resolvedGroups_.back().index == descriptor.index) {
        ++numResolvedStripesPerGroup_.back();
        continue;
      }
      resolvedGroups_.push_back(descriptor);
      numResolvedStripesPerGroup_.push_back(1);
    }

    // Starts the cursor at the group of the first resolved stripe.
    if (!numResolvedStripesPerGroup_.empty()) {
      groupEndResolvedStripeIndex_ = numResolvedStripesPerGroup_.front();
    }
  }

  // Returns the identifier of `resolvedStripes[resolvedStripeIndex]`. Loads
  // the window that starts at the stripe's group when the window does not hold
  // it. Calls must pass strictly ascending `resolvedStripeIndex` values.
  StripeIdentifier stripeIdentifier(uint32_t resolvedStripeIndex) {
    NIMBLE_CHECK_GT(
        int64_t{resolvedStripeIndex},
        lastResolvedStripeIndex_,
        "Resolved stripe indices must ascend.");
    lastResolvedStripeIndex_ = resolvedStripeIndex;

    // One call can pass several groups, because planning skips the lookup of a
    // stripe whose requests have all hit maxRowsPerRequest.
    while (groupEndResolvedStripeIndex_ <= resolvedStripeIndex) {
      ++resolvedGroupIndex_;
      groupStartResolvedStripeIndex_ = groupEndResolvedStripeIndex_;
      groupEndResolvedStripeIndex_ +=
          numResolvedStripesPerGroup_.at(resolvedGroupIndex_);
    }
    if (resolvedGroupIndex_ >= loadedEndResolvedGroupIndex_) {
      load();
    }
    const auto& loadedStripeGroup = loadedStripeGroups_.at(
        resolvedGroupIndex_ - loadedStartResolvedGroupIndex_);
    return StripeIdentifier{
        resolvedStripes_[resolvedStripeIndex],
        loadedStripeGroup.stripeGroup(),
        loadedStripeGroup.chunkStats()};
  }

 private:
  // Replaces the window with the one that starts at `resolvedGroupIndex_`,
  // loading its groups in one TabletReader::stripeIdentifiers() call. Ending
  // the window at the first group that does not fit keeps its groups
  // consecutive in `resolvedGroups_`, so the next load releases only groups
  // that planning has passed.
  void load() {
    // Releasing the loaded groups first keeps planning from holding more than
    // one load's groups.
    loadedStripeGroups_.clear();
    std::vector<uint32_t> firstStripes;
    uint64_t numBytes{0};
    uint32_t resolvedStripeIndex{groupStartResolvedStripeIndex_};
    size_t resolvedGroupIndex{resolvedGroupIndex_};
    for (; resolvedGroupIndex < resolvedGroups_.size(); ++resolvedGroupIndex) {
      numBytes += resolvedGroups_.at(resolvedGroupIndex).metadataSize;
      if (resolvedGroupIndex > resolvedGroupIndex_ &&
          numBytes > maxBytesPerLoad_) {
        break;
      }
      firstStripes.push_back(resolvedStripes_[resolvedStripeIndex]);
      resolvedStripeIndex += numResolvedStripesPerGroup_.at(resolvedGroupIndex);
    }
    loadedStripeGroups_ = tablet_.stripeIdentifiers(firstStripes);
    loadedStartResolvedGroupIndex_ = resolvedGroupIndex_;
    loadedEndResolvedGroupIndex_ = resolvedGroupIndex;
  }

  // Reads and caches the stripe groups.
  const TabletReader& tablet_;

  // Stripes the key lookups found, in ascending order. A position in it is a
  // resolved stripe index.
  const std::span<const uint32_t> resolvedStripes_;

  // Limits the extra groups of a load by the load's summed
  // StripeGroupDescriptor::metadataSize.
  const uint64_t maxBytesPerLoad_;

  // Descriptor of each resolved group, in order. A position in it is a
  // resolved group index.
  std::vector<StripeGroupDescriptor> resolvedGroups_;

  // Number of resolved stripes in each resolved group. A group's resolved
  // stripes are consecutive in `resolvedStripes_`, because it ascends.
  std::vector<uint32_t> numResolvedStripesPerGroup_;

  // Argument of the last stripeIdentifier() call, or -1 before the first.
  // Used only to check that calls pass strictly ascending
  // `resolvedStripeIndex` values.
  int64_t lastResolvedStripeIndex_{-1};

  // Resolved group index of the group that holds the stripe being planned.
  size_t resolvedGroupIndex_{0};

  // Resolved stripe indices of the first resolved stripe of the group at
  // `resolvedGroupIndex_` and one past its last.
  uint32_t groupStartResolvedStripeIndex_{0};
  uint32_t groupEndResolvedStripeIndex_{0};

  // Resolved group indices of the first loaded group and one past the last.
  size_t loadedStartResolvedGroupIndex_{0};
  size_t loadedEndResolvedGroupIndex_{0};

  // One identifier per loaded group, in order. Each one's stripe group and
  // chunk stats serve every stripe of its group.
  std::vector<StripeIdentifier> loadedStripeGroups_;
};

} // namespace

void NimbleIndexProjector::prepareStripes() {
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::prepareTiming, timing);
      }};
  uint64_t totalRows{0};
  uint64_t totalBytes{0};
  const auto maxRowsPerRequest = ctx_.options->maxRowsPerRequest;
  const auto needResumeKey = ctx_.options->needResumeKey;
  auto& rowsPerRequest = ctx_.rowsPerRequest;
  rowsPerRequest.assign(ctx_.numRequests, 0);
  ctx_.resumeKeys.assign(ctx_.numRequests, std::nullopt);
  // Reserve against the number of stripes that carry ranges, not the min..max
  // span: the CSR is now indexed by position in resolvedStripes, so the span
  // is an over-estimate whenever the requested stripes are sparse.
  const auto numResolvedStripes =
      static_cast<uint32_t>(ctx_.stripeRanges.resolvedStripes.size());
  ctx_.plan.stripeIndices.reserve(numResolvedStripes);
  ctx_.plan.numRows.reserve(numResolvedStripes);
  ctx_.plan.requiredBarriers.reserve(numResolvedStripes);
  ctx_.plan.numStreams.reserve(numResolvedStripes);
  ctx_.plan.projectedBytes.reserve(numResolvedStripes);
  ctx_.plan.stripeFileOffsets.reserve(numResolvedStripes);
  ctx_.plan.stripeSizes.reserve(numResolvedStripes);
  ctx_.plan.stripeRangeOffsets.reserve(numResolvedStripes + 1);
  ctx_.plan.projectedStreams.reserve(
      static_cast<size_t>(numResolvedStripes) *
      projection_->streamOffsets.size());
  ctx_.plan.stripeRanges.reserve(ctx_.stripeRanges.ranges.size());

  // A co-load has located the streams of every stripe that planning can reach,
  // so planning then loads no stripe-group metadata.
  std::optional<StripeGroupLoader> stripeGroupLoader;
  if (ctx_.coLoadedKeyChunks.empty()) {
    stripeGroupLoader.emplace(
        *tablet_,
        ctx_.stripeRanges.resolvedStripes,
        ctx_.options->maxStripeGroupMetadataBytesPerLoad);
  }
  for (uint32_t resolvedStripeIndex = 0;
       resolvedStripeIndex < numResolvedStripes;
       ++resolvedStripeIndex) {
    auto spanRanges = ctx_.stripeRanges.getRanges(resolvedStripeIndex);
    const uint32_t stripeIndex =
        ctx_.stripeRanges.resolvedStripes[resolvedStripeIndex];

    const auto rangeOffset = ctx_.plan.stripeRanges.size();
    uint32_t numStripeRanges{0};

    // Located on demand by the first range that can still take rows. A stripe
    // whose requests have all hit maxRowsPerRequest retains nothing and is
    // dropped below, so it skips the lookup. The old ordering got that skip for
    // free by locating only after the numStripeRanges check. The lookup loads
    // stripe-group and chunk-stats metadata when the stripe is outside the
    // StripeGroupLoader's window, and TabletReader::streamLocations() scans
    // every projected stream. After a co-load, the lookup copies the locations
    // that the co-load recorded instead.
    std::optional<StripeStreams> streams;

    uint64_t stripeRows{0};
    for (const auto& range : spanRanges) {
      const auto requestIndex = range.requestIndex;
      if (maxRowsPerRequest > 0 &&
          rowsPerRequest[requestIndex] >= maxRowsPerRequest) {
        continue;
      }

      if (!streams.has_value()) {
        streams = stripeGroupLoader.has_value()
            ? locateStripeStreams(
                  stripeGroupLoader->stripeIdentifier(resolvedStripeIndex))
            : locateCoLoadedStreams(stripeIndex);
      }
      // Omit stripes with no projected streams from the serialized result.
      // These stripes contribute no slices, so charging their rows against
      // maxRowsPerRequest would starve later stripes that carry data. A
      // filtered projector also loads filter-only streams, so it checks the
      // streams of the returned columns, as an unfiltered projection of them
      // would.
      if (streams->numOutputStreams == 0) {
        continue;
      }

      auto stripeRange = range;
      const auto numRows =
          static_cast<uint64_t>(stripeRange.rowRange.numRows());
      if (maxRowsPerRequest == 0) {
        rowsPerRequest[requestIndex] += numRows;
        stripeRows += numRows;
        ctx_.plan.stripeRanges.push_back(stripeRange);
        ++numStripeRanges;
        continue;
      }

      const auto remaining = maxRowsPerRequest - rowsPerRequest[requestIndex];
      const auto rowsToRead = std::min(numRows, remaining);
      rowsPerRequest[requestIndex] += rowsToRead;
      stripeRows += rowsToRead;

      // The hard cap cut this request mid-stripe: clip its range to the rows we
      // keep. Clipping is independent of resume keys and always applies.
      const bool partialRead = rowsToRead < numRows;
      if (partialRead) {
        stripeRange.rowRange.endRow =
            stripeRange.rowRange.startRow + static_cast<uint32_t>(rowsToRead);
      }

      // Once the request reaches its cap (via a mid-stripe clip or by landing
      // exactly on this stripe's end), record where it resumes.
      if (needResumeKey && rowsPerRequest[requestIndex] >= maxRowsPerRequest) {
        setResumeKey(
            requestIndex,
            resolvedStripeIndex,
            stripeRange.rowRange.endRow,
            partialRead);
      }
      ctx_.plan.stripeRanges.push_back(stripeRange);
      ++numStripeRanges;
    }

    if (numStripeRanges == 0) {
      continue;
    }

    // A retained range means the lookup ran, so `streams` is engaged.
    appendStripePlan(stripeIndex, rangeOffset, *streams);
    totalRows += stripeRows;
    totalBytes += streams->projectedBytes;
    const bool maxBytesReached =
        ctx_.options->maxBytes > 0 && totalBytes >= ctx_.options->maxBytes;
    if ((ctx_.options->maxRows > 0 && totalRows >= ctx_.options->maxRows) ||
        maxBytesReached) {
      // Reaching the budget on the last planned stripe cuts nothing short.
      if (maxBytesReached && resolvedStripeIndex + 1 < numResolvedStripes) {
        updateStats([](Stats& stats) { ++stats.numMaxBytesTruncations; });
      }
      ctx_.plan.truncated = true;
      break;
    }
  }
  updateStats(
      [totalBytes](Stats& stats) { stats.numPlannedBytes += totalBytes; });
  ctx_.plan.stripeRangeOffsets.push_back(ctx_.plan.stripeRanges.size());
  ctx_.plan.projectedStreams.resize(
      ctx_.plan.stripeIndices.size() * projection_->streamOffsets.size());
}

void NimbleIndexProjector::initRequest(
    const index::IndexLookup::LookupRequest& request,
    const Options& options) {
  NIMBLE_CHECK_NULL(ctx_.request, "Projection is not reentrant");
  NIMBLE_CHECK_NULL(ctx_.options, "Projection is not reentrant");
  NIMBLE_USER_CHECK_EQ(
      request.mode(),
      index::IndexLookup::LookupRequest::Mode::RangeScan,
      "Projection requires a range-scan request");
  NIMBLE_CHECK(
      std::isfinite(options.maxOverfetchRowsRatio) &&
          options.maxOverfetchRowsRatio >= 0.0 &&
          options.maxOverfetchRowsRatio <= 1.0,
      "maxOverfetchRowsRatio must be between 0.0 and 1.0. Got: {}",
      options.maxOverfetchRowsRatio);
  ctx_.request = &request;
  ctx_.options = &options;
  ctx_.numRequests = static_cast<uint32_t>(request.size());
}

void NimbleIndexProjector::clearRequest() {
  ctx_.request = nullptr;
  ctx_.options = nullptr;
  ctx_.numRequests = 0;
  ctx_.stripeRanges.clear();
  ctx_.plan.stripeIndices.clear();
  ctx_.plan.numRows.clear();
  ctx_.plan.requiredBarriers.clear();
  ctx_.plan.numStreams.clear();
  ctx_.plan.projectedBytes.clear();
  ctx_.plan.stripeFileOffsets.clear();
  ctx_.plan.stripeSizes.clear();
  ctx_.plan.projectedStreams.clear();
  ctx_.plan.stripeRangeOffsets.clear();
  ctx_.plan.stripeRanges.clear();
  ctx_.plan.truncated = false;
  ctx_.resumeKeys.clear();
  ctx_.dataInputIndices.clear();
  ctx_.coLoadedStripes.clear();
  ctx_.coLoadedStreams.clear();
  ctx_.coLoadRequestStripes.clear();
  ctx_.coLoadedKeyChunks.clear();
  ctx_.unloadedRequests.clear();
  ctx_.dataHandle.reset();
  ctx_.packedStripes.clear();
  ctx_.stripePackRanges.clear();
  ctx_.rowsPerRequest.clear();
  ctx_.outputRowsPerRequest.clear();
  ctx_.selectedRows.clear();
  ctx_.selectedRowOffsets.clear();
  ctx_.selectedValues.clear();
  ctx_.selectedValueOffsets.clear();
  ctx_.valueCopyRanges.clear();
  ctx_.selectorViewsScratch.clear();
  ctx_.unionRanges.clear();
  ctx_.runs.clear();
  ctx_.outputViewsScratch.clear();
  ctx_.resolvedStripesScratch.clear();
  ctx_.sliceCounts.clear();
  ctx_.emittedSlices.clear();
  ctx_.sliceOutputBuffer.reset();
  ctx_.sliceOutputChunks.reset();
  ctx_.packScratch.clear();
  ctx_.streamViewsScratch.clear();
  dataInput_->clear();
}

RowRange NimbleIndexProjector::stripeRowRange(
    uint32_t stripe,
    const RowRange& rowRangeLimit) const {
  const auto stripeStart =
      static_cast<uint32_t>(tablet_->stripeStartRow(stripe));
  const auto stripeEnd = stripeStart + stripeRowCount(stripe);
  const auto startRow = std::max(rowRangeLimit.startRow, stripeStart);
  const auto endRow = std::min(rowRangeLimit.endRow, stripeEnd);
  if (startRow >= endRow) {
    return RowRange{};
  }
  return RowRange(startRow - stripeStart, endRow - stripeStart);
}

void NimbleIndexProjector::lookupRows() {
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::lookupTiming, timing);
      }};

  const auto result = ctx_.coLoadedKeyChunks.empty()
      ? clusterIndex_->lookup(*ctx_.request)
      : lookupCoLoadedRows();

  struct ResolvedRequest {
    uint32_t requestIndex;
    uint32_t startStripe;
    uint32_t endStripe;
    RowRange rowRange;
  };

  std::vector<ResolvedRequest> resolvedRequests;
  resolvedRequests.reserve(ctx_.numRequests);
  for (uint32_t requestIndex = 0; requestIndex < ctx_.numRequests;
       ++requestIndex) {
    const auto& ranges = result[requestIndex];
    if (ranges.empty()) {
      continue;
    }
    NIMBLE_CHECK_EQ(ranges.size(), 1, "Expected single row range per lookup");
    const auto& range = ranges.front();
    NIMBLE_CHECK(!range.empty());
    NIMBLE_CHECK_LE(
        range.endRow,
        tablet_->tabletRowCount(),
        "Projected row range exceeds the tablet");

    const uint32_t startStripe = tablet_->rowToStripe(range.startRow);
    const uint32_t endStripe = tablet_->rowToStripe(range.endRow - 1) + 1;
    NIMBLE_CHECK_LE(endStripe, numStripes_);
    NIMBLE_CHECK_LT(startStripe, endStripe);

    resolvedRequests.push_back({requestIndex, startStripe, endStripe, range});
  }

  if (resolvedRequests.empty()) {
    return;
  }

  // Collect one entry per (request, stripe) pair, then group. Everything here
  // is O(entries) -- a few hundred -- where a span-indexed CSR would zero-fill
  // and prefix-sum the whole min..max stripe span, which for scattered probes
  // is three orders of magnitude larger than the number of stripes with
  // ranges.
  auto& scratch = ctx_.resolvedStripesScratch;
  scratch.clear();
  for (const auto& request : resolvedRequests) {
    for (uint32_t stripe = request.startStripe; stripe < request.endStripe;
         ++stripe) {
      scratch.push_back(
          {stripe,
           StripeRange{
               request.requestIndex,
               stripeRowRange(stripe, request.rowRange)}});
    }
  }
  // Ordering on (stripe, request) is a total order, so an unstable sort still
  // leaves the ranges within a stripe in request order, matching the
  // write-cursor fill this replaces.
  std::sort(
      scratch.begin(), scratch.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.tabletStripeIndex != rhs.tabletStripeIndex) {
          return lhs.tabletStripeIndex < rhs.tabletStripeIndex;
        }
        return lhs.range.requestIndex < rhs.range.requestIndex;
      });

  auto& stripeRanges = ctx_.stripeRanges;
  stripeRanges.ranges.reserve(scratch.size());
  stripeRanges.offsets.push_back(0);
  for (size_t i = 0; i < scratch.size(); ++i) {
    if (i == 0) {
      stripeRanges.resolvedStripes.push_back(scratch[i].tabletStripeIndex);
    } else if (
        scratch[i].tabletStripeIndex != scratch[i - 1].tabletStripeIndex) {
      stripeRanges.offsets.push_back(static_cast<uint32_t>(i));
      stripeRanges.resolvedStripes.push_back(scratch[i].tabletStripeIndex);
    }
    stripeRanges.ranges.push_back(scratch[i].range);
  }
  stripeRanges.offsets.push_back(static_cast<uint32_t>(scratch.size()));
  NIMBLE_CHECK_EQ(
      stripeRanges.offsets.size(),
      stripeRanges.resolvedStripes.size() + 1,
      "Stripe range offsets must have one entry per resolved stripe plus one");
}

index::IndexLookup::LookupResult NimbleIndexProjector::lookupCoLoadedRows()
    const {
  const auto& requestStripes = ctx_.coLoadRequestStripes;
  std::vector<RowRange> rowRanges;
  rowRanges.reserve(requestStripes.size());
  std::vector<uint32_t> offsets;
  offsets.reserve(requestStripes.size() + 1);
  offsets.emplace_back(0);
  for (uint32_t requestIndex = 0; requestIndex < requestStripes.size();
       ++requestIndex) {
    const auto rows = coLoadedRequestRows(requestIndex);
    if (!rows.empty()) {
      rowRanges.emplace_back(rows);
    }
    offsets.emplace_back(rowRanges.size());
  }
  return index::IndexLookup::LookupResult{
      std::move(rowRanges), std::move(offsets)};
}

RowRange NimbleIndexProjector::coLoadedRequestRows(
    uint32_t requestIndex) const {
  const auto& stripes = ctx_.coLoadRequestStripes[requestIndex];
  if (stripes.empty()) {
    return {};
  }
  // A request whose first stripe the co-load did not load starts past where
  // the limits stop planning.
  const auto* firstKeyChunk = coLoadedKeyChunk(stripes.startStripe);
  if (firstKeyChunk == nullptr) {
    return {};
  }
  const auto& keyBounds = ctx_.request->rangeBound(requestIndex);
  auto startRow =
      static_cast<uint32_t>(tablet_->stripeStartRow(stripes.startStripe));
  if (keyBounds.lowerKey.has_value()) {
    const auto rowInChunk =
        clusterIndex_->seekRow(*keyBounds.lowerKey, *firstKeyChunk);
    NIMBLE_CHECK(
        rowInChunk.has_value(),
        "The first stripe of a request must hold its lower key: {}",
        requestIndex);
    startRow += *rowInChunk;
  }
  if (!keyBounds.upperKey.has_value()) {
    return RowRange(
        startRow,
        static_cast<uint32_t>(tablet_->stripeStartRow(stripes.endStripe)));
  }

  // Every row before the last stripe is below the upper key. Without the key
  // chunk of that stripe, the rows end at its first row: the co-load loads one
  // stripe past where the limits, or maxRowsPerRequest for this request, stop
  // planning, so planning takes no row of the last stripe.
  const auto lastStripe = stripes.endStripe - 1;
  auto endRow = static_cast<uint32_t>(tablet_->stripeStartRow(lastStripe));
  const auto* lastKeyChunk = coLoadedKeyChunk(lastStripe);
  if (lastKeyChunk != nullptr) {
    // An upper key past the last key of the file is past every key of the
    // last stripe, where the stripes of the request then end.
    endRow += clusterIndex_->seekRow(*keyBounds.upperKey, *lastKeyChunk)
                  .value_or(tablet_->stripeRowCount(lastStripe));
  }
  return RowRange(startRow, endRow);
}

const ClusterIndexBase::KeyChunk* NimbleIndexProjector::coLoadedKeyChunk(
    uint32_t stripe) const {
  const auto& keyChunks = ctx_.coLoadedKeyChunks;
  const auto it = std::find_if(
      keyChunks.begin(), keyChunks.end(), [&](const auto& keyChunk) {
        return keyChunk.stripe == stripe;
      });
  return it != keyChunks.end() ? &*it : nullptr;
}

namespace {

// Returns whether the non-empty ranges of 'ranges' come in the order of their
// first stripes.
bool inStartOrder(std::span<const nimble::StripeRange> ranges) {
  uint32_t startStripe{0};
  for (const auto& range : ranges) {
    if (range.empty()) {
      continue;
    }
    if (range.startStripe < startStripe) {
      return false;
    }
    startStripe = range.startStripe;
  }
  return true;
}

// Returns every stripe of 'requestStripes', ascending and each once.
std::vector<uint32_t> requestedStripes(
    std::span<const nimble::StripeRange> requestStripes) {
  // Requests in key order have their stripes in file order, so they need no
  // sorted copy.
  std::vector<nimble::StripeRange> sortedRanges;
  auto ranges = requestStripes;
  if (!inStartOrder(requestStripes)) {
    sortedRanges.reserve(requestStripes.size());
    for (const auto& range : requestStripes) {
      if (!range.empty()) {
        sortedRanges.emplace_back(range);
      }
    }
    std::sort(
        sortedRanges.begin(),
        sortedRanges.end(),
        [](const nimble::StripeRange& lhs, const nimble::StripeRange& rhs) {
          return lhs.startStripe < rhs.startStripe;
        });
    ranges = sortedRanges;
  }

  // Calls 'addRun' with the stripes [startStripe, endStripe) that each range
  // adds to the ranges before it in start order, those past the end of the
  // furthest of them, so the runs ascend and do not overlap.
  const auto forEachDisjointRun = [ranges](const auto& addRun) {
    uint32_t endStripe{0};
    for (const auto& range : ranges) {
      if (range.empty() || range.endStripe <= endStripe) {
        continue;
      }
      addRun(std::max(range.startStripe, endStripe), range.endStripe);
      endStripe = range.endStripe;
    }
  };
  size_t numStripes{0};
  forEachDisjointRun([&](uint32_t startStripe, uint32_t endStripe) {
    numStripes += endStripe - startStripe;
  });
  std::vector<uint32_t> stripes(numStripes);
  auto nextStripe = stripes.begin();
  forEachDisjointRun([&](uint32_t startStripe, uint32_t endStripe) {
    const auto runEnd = nextStripe + (endStripe - startStripe);
    std::iota(nextStripe, runEnd, startStripe);
    nextStripe = runEnd;
  });
  return stripes;
}

// Returns the indices of the requests in 'requestStripes' that have stripes,
// in the order of their first stripes.
std::vector<uint32_t> sortRequests(
    std::span<const nimble::StripeRange> requestStripes) {
  std::vector<uint32_t> requests;
  requests.reserve(requestStripes.size());
  for (uint32_t requestIndex = 0; requestIndex < requestStripes.size();
       ++requestIndex) {
    if (!requestStripes[requestIndex].empty()) {
      requests.emplace_back(requestIndex);
    }
  }
  if (!inStartOrder(requestStripes)) {
    std::sort(
        requests.begin(), requests.end(), [&](uint32_t lhs, uint32_t rhs) {
          return requestStripes[lhs].startStripe <
              requestStripes[rhs].startStripe;
        });
  }
  return requests;
}

// Returns whether 'stripe' holds a bound of the request whose stripes are
// 'requestStripeRange': its first or its last stripe.
bool isRequestBound(
    const nimble::StripeRange& requestStripeRange,
    uint32_t stripe) {
  return stripe == requestStripeRange.startStripe ||
      stripe + 1 == requestStripeRange.endStripe;
}

// A request that covers the current stripe of the co-load walk. Rows that
// prepareStripes() takes from the request before the stripe are at least
// estimatedRows, tracked under maxRowsPerRequest only. The walk keeps the
// request while it covers the current stripe, and under maxRowsPerRequest only
// up to the stripe right after the one where it reached the cap.
struct CoveringRequest {
  uint32_t requestIndex;
  uint64_t estimatedRows{0};
};

// Returns the rows that prepareStripes() takes at least from 'stripe', which
// holds projected streams and 'numStripeRows' rows, over the requests in
// 'coveringRequests', and adds them to each request under
// 'maxRowsPerRequest'. Follows prepareStripes() over whole stripes: a request
// selects every row of each of its stripes but the first and the last, which
// hold its bounds, and maybe no row of those two.
uint64_t estimateStripeRows(
    std::span<const nimble::StripeRange> requestStripes,
    uint32_t stripe,
    uint64_t numStripeRows,
    uint64_t maxRowsPerRequest,
    std::vector<CoveringRequest>& coveringRequests) {
  uint64_t estimatedRequestRows{0};
  for (auto& request : coveringRequests) {
    const uint64_t minStripeRows =
        isRequestBound(requestStripes[request.requestIndex], stripe)
        ? 0
        : numStripeRows;
    if (maxRowsPerRequest == 0) {
      estimatedRequestRows += minStripeRows;
      continue;
    }

    // prepareStripes() takes no more than 'maxRowsPerRequest' rows from the
    // request, so none once the request reached it.
    const auto estimatedStripeRows =
        std::min(minStripeRows, maxRowsPerRequest - request.estimatedRows);
    estimatedRequestRows += estimatedStripeRows;
    request.estimatedRows += estimatedStripeRows;
  }
  return estimatedRequestRows;
}

} // namespace

void NimbleIndexProjector::coLoadStripes() {
  {
    OptionalCpuWallTimer timer{
        timingEnabled_, [this](const velox::CpuWallTiming& timing) {
          recordStatsTiming(&Stats::lookupTiming, timing);
        }};
    ctx_.coLoadRequestStripes = clusterIndex_->lookupStripes(*ctx_.request);
  }
  const auto& requestStripes = ctx_.coLoadRequestStripes;
  selectStripesToCoLoad(requestStripes);
  if (ctx_.coLoadedStripes.empty()) {
    return;
  }

  // The lookup seeks keys only in the loaded stripes. It selects no row of a
  // request whose first stripe the co-load did not load, which starts past
  // where the limits stop planning. It can select rows past the loaded stripes
  // of a request whose last stripe the co-load did not load, which planning
  // stops before.
  const auto& coLoadedStripes = ctx_.coLoadedStripes;
  const auto isCoLoaded = [&](uint32_t stripe) {
    return std::binary_search(
        coLoadedStripes.begin(), coLoadedStripes.end(), stripe);
  };
  for (uint32_t requestIndex = 0; requestIndex < requestStripes.size();
       ++requestIndex) {
    const auto& stripes = requestStripes[requestIndex];
    // A request that selects no stripe selects no row either.
    if (stripes.empty()) {
      continue;
    }
    if (!isCoLoaded(stripes.startStripe)) {
      NIMBLE_CHECK(
          ctx_.request->rangeBound(requestIndex).lowerKey.has_value(),
          "A request without a lower key must start in a loaded stripe");
      ctx_.unloadedRequests.emplace_back(requestIndex);
    }
  }
  ctx_.coLoadedKeyChunks = loadCoLoadedStreams();
}

void NimbleIndexProjector::selectStripesToCoLoad(
    std::span<const nimble::StripeRange> requestStripes) {
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::prepareTiming, timing);
      }};
  NIMBLE_CHECK_EQ(requestStripes.size(), ctx_.numRequests);
  const auto stripes = requestedStripes(requestStripes);
  if (stripes.empty()) {
    return;
  }

  // Reserves for the most that the co-load picks: every requested stripe.
  ctx_.coLoadedStripes.reserve(stripes.size());
  ctx_.coLoadedStreams.reserve(stripes.size() * coLoadStreamIds_.size());
  const auto& options = *velox::checkedNotNull(ctx_.options);
  const auto numProjectedStreams = projection_->streamOffsets.size();
  std::vector<StripeGroup::StreamMetadata> streams(coLoadStreamIds_.size());
  NIMBLE_CHECK_EQ(
      streams.size(),
      numProjectedStreams + 1,
      "Co-loaded streams must be the projected streams, then the key stream");
  StripeGroupLoader stripeGroupLoader{
      *tablet_, stripes, options.maxStripeGroupMetadataBytesPerLoad};

  // Locates the streams of the stripe at 'index' in 'stripes' into
  // 'streams', and returns the totals of its projected streams.
  const auto locateStreams = [&](uint32_t index) {
    // TODO: Locate the streams of the stripes of a stripe group in one batch,
    // rather than one stripe at a time.
    tablet_->streamLocations(
        stripeGroupLoader.stripeIdentifier(index), coLoadStreamIds_, streams);
    return toStripeStreams(std::span{streams}.first(numProjectedStreams));
  };

  // The limits apply to the requests in stripe order, as in prepareStripes(),
  // so they need the rows of each request apart, here rounded out to its
  // stripes, which are consecutive. The walk over 'stripes' keeps the requests
  // that cover the current stripe: it adds each at its first stripe and drops
  // it after its last, or under maxRowsPerRequest after the stripe right after
  // the one where it reached the cap.
  const auto requests = sortRequests(requestStripes);
  size_t numSelectedRequests{0};
  std::vector<CoveringRequest> coveringRequests;
  coveringRequests.reserve(requests.size());
  const auto maxRowsPerRequest = options.maxRowsPerRequest;

  // estimatedRows and estimatedBytes are at most the rows and projected bytes
  // that prepareStripes() plans up to a stripe, so it stops at or before the
  // stripe where they reach maxRows or maxBytes.
  uint64_t estimatedRows{0};
  uint64_t estimatedBytes{0};

  // Whether prepareStripes() stops at or before a stripe already passed.
  bool limitsReached{false};
  for (uint32_t index = 0; index < stripes.size(); ++index) {
    const auto stripeIndex = stripes[index];

    // The limits stop prepareStripes() at or before the stripe before this
    // one, so a request that continues past there resumes at the first key of
    // the next stripe. Picks that stripe, if it is this one, for its key
    // stream, and nothing after it.
    if (limitsReached) {
      if (stripeIndex == stripes[index - 1] + 1) {
        locateStreams(index);
        addCoLoadedStripe(stripeIndex, streams);
      }
      break;
    }
    std::erase_if(coveringRequests, [&](const CoveringRequest& request) {
      return requestStripes[request.requestIndex].endStripe <= stripeIndex;
    });
    while (numSelectedRequests < requests.size() &&
           requestStripes[requests[numSelectedRequests]].startStripe <=
               stripeIndex) {
      coveringRequests.emplace_back(
          CoveringRequest{.requestIndex = requests[numSelectedRequests++]});
    }

    // Whether a request that may still take rows asks for rows of the stripe,
    // so that prepareStripes() can plan it. prepareStripes() takes no rows
    // from a request once the request reached maxRowsPerRequest.
    const bool isStripeRequested = maxRowsPerRequest == 0 ||
        std::any_of(coveringRequests.begin(),
                    coveringRequests.end(),
                    [&](const CoveringRequest& request) {
                      return request.estimatedRows < maxRowsPerRequest;
                    });

    // Whether a request reached maxRowsPerRequest in the stripe before, so
    // that it may resume at the first key of this one. The walk drops a
    // request at the cap after this stripe, so it can only have reached the
    // cap in the stripe before.
    const bool isResumeStripe = maxRowsPerRequest > 0 &&
        std::any_of(coveringRequests.begin(),
                    coveringRequests.end(),
                    [&](const CoveringRequest& request) {
                      return request.estimatedRows >= maxRowsPerRequest;
                    });

    // Picks each requested stripe. Without limits, that is every stripe, as
    // the projection reads all of them. A requested stripe that holds no
    // projected stream is picked too, so that prepareStripes() drops it
    // without stripe-group metadata, and the co-load reads only its key
    // stream. Also picks each resume stripe that no request asks rows of, for
    // its key stream.
    if (!isStripeRequested && !isResumeStripe) {
      continue;
    }
    const auto stripeStreams = locateStreams(index);
    addCoLoadedStripe(stripeIndex, streams);
    if (isResumeStripe) {
      std::erase_if(coveringRequests, [&](const CoveringRequest& request) {
        return request.estimatedRows >= maxRowsPerRequest;
      });
    }
    if (!isStripeRequested) {
      continue;
    }

    // prepareStripes() takes no rows from a stripe that holds no projected
    // stream.
    uint64_t estimatedRequestRows{0};
    if (stripeStreams.numStreams > 0) {
      estimatedRequestRows = estimateStripeRows(
          requestStripes,
          stripeIndex,
          stripeRowCount(stripeIndex),
          maxRowsPerRequest,
          coveringRequests);
    }
    estimatedRows += estimatedRequestRows;

    // Whether, without maxRowsPerRequest, a request asks for all the rows of
    // the stripe, so that prepareStripes() plans it for sure. A request takes
    // all the rows of a stripe that does not hold its bounds unless it reached
    // maxRowsPerRequest before, so without the cap, the stripe counts rows
    // only from a request that takes all of them. A request may have reached
    // the cap in its first stripe already, though that stripe counts no rows,
    // so the walk does not know whether the request takes rows from its later
    // stripes. For simplicity, no stripe counts bytes under maxRowsPerRequest.
    // Only the row limits, maxRowsPerRequest and maxRows, then bound the walk,
    // so the co-load can read stripes past where maxBytes stops planning.
    const bool isFullStripe =
        maxRowsPerRequest == 0 && estimatedRequestRows > 0;
    if (isFullStripe) {
      estimatedBytes += stripeStreams.projectedBytes;
    }
    limitsReached = (options.maxRows > 0 && estimatedRows >= options.maxRows) ||
        (options.maxBytes > 0 && estimatedBytes >= options.maxBytes);
  }
}

void NimbleIndexProjector::addCoLoadedStripe(
    uint32_t stripe,
    std::span<const StripeGroup::StreamMetadata> streams) {
  NIMBLE_CHECK_FILE_GT(
      streams.back().size,
      0,
      "Stripe has no cluster index key stream: {}",
      stripe);
  ctx_.coLoadedStripes.emplace_back(stripe);
  ctx_.coLoadedStreams.insert(
      ctx_.coLoadedStreams.end(), streams.begin(), streams.end());
}

void NimbleIndexProjector::addStripesToCoLoad(
    std::span<const uint32_t> stripes,
    std::span<const StripeIdentifier> stripeIdentifiers) {
  NIMBLE_CHECK_EQ(stripeIdentifiers.size(), stripes.size());
  ctx_.coLoadedStripes.reserve(stripes.size());
  ctx_.coLoadedStreams.reserve(stripes.size() * coLoadStreamIds_.size());
  std::vector<StripeGroup::StreamMetadata> streams(coLoadStreamIds_.size());
  for (size_t i = 0; i < stripes.size(); ++i) {
    tablet_->streamLocations(stripeIdentifiers[i], coLoadStreamIds_, streams);
    addCoLoadedStripe(stripes[i], streams);
  }
}

std::vector<index::ClusterIndexBase::KeyChunk>
NimbleIndexProjector::loadCoLoadedStreams() {
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::scanTiming, timing);
      }};
  const auto& coLoadedStripes = ctx_.coLoadedStripes;
  const auto numProjectedStreams = projection_->streamOffsets.size();

  // coLoadedStreams holds the projected streams of each stripe, then its key
  // stream, and dataInputIndices takes the same layout.
  const auto numStripeStreams = numProjectedStreams + 1;
  ctx_.dataInputIndices.assign(
      coLoadedStripes.size() * numStripeStreams, std::nullopt);
  dataInput_->reserve(
      static_cast<uint32_t>(coLoadedStripes.size() * numStripeStreams));
  for (size_t index = 0; index < coLoadedStripes.size(); ++index) {
    const auto stripe = coLoadedStripes[index];
    enqueueStripeStreams(
        tablet_->stripeOffset(stripe),
        tablet_->stripeSize(stripe),
        std::span{ctx_.coLoadedStreams}.subspan(
            index * numStripeStreams, numStripeStreams),
        std::span{ctx_.dataInputIndices}.subspan(
            index * numStripeStreams, numStripeStreams));
  }

  updateStats([numStripes = static_cast<uint32_t>(coLoadedStripes.size())](
                  Stats& stats) {
    ++stats.numKeyStreamCoLoads;
    stats.numLoadedStripes += numStripes;
  });
  loadEnqueuedStreams();
  return coLoadedKeyChunks();
}

std::vector<index::ClusterIndexBase::KeyChunk>
NimbleIndexProjector::coLoadedKeyChunks() const {
  const auto& coLoadedStripes = ctx_.coLoadedStripes;
  const auto numProjectedStreams = projection_->streamOffsets.size();
  const auto numStripeStreams = numProjectedStreams + 1;
  std::vector<index::ClusterIndexBase::KeyChunk> keyChunks;
  keyChunks.reserve(coLoadedStripes.size());
  for (size_t index = 0; index < coLoadedStripes.size(); ++index) {
    const auto keyStreamIndex = index * numStripeStreams + numProjectedStreams;
    // Drops the stream trailer, which the load read to verify the stream.
    keyChunks.push_back(
        {.stripe = coLoadedStripes[index],
         .data =
             std::string_view{
                 dataInput_
                     ->bufferRef(ctx_.dataInputIndices[keyStreamIndex].value())
                     .data,
                 ctx_.coLoadedStreams[keyStreamIndex].size},
         .dataHandle = ctx_.dataHandle});
  }
  return keyChunks;
}

void NimbleIndexProjector::assignCoLoadedStreams() {
  const auto numProjectedStreams = projection_->streamOffsets.size();
  const auto numStripeStreams = numProjectedStreams + 1;
  const auto numPlannedStripes = ctx_.plan.stripeIndices.size();
  auto& dataInputIndices = ctx_.dataInputIndices;

  // Compacts in place, from numStripeStreams entries per co-loaded stripe to
  // numProjectedStreams per planned stripe, which drops the key streams. The
  // planned stripes ascend among the co-loaded stripes, so the offset of a
  // planned stripe never exceeds its co-load position, and each copy moves
  // entries down over positions already read or skipped.
  size_t position{0};
  for (size_t stripeOffset = 0; stripeOffset < numPlannedStripes;
       ++stripeOffset) {
    const auto stripeIndex = ctx_.plan.stripeIndices[stripeOffset];
    while (position < ctx_.coLoadedStripes.size() &&
           ctx_.coLoadedStripes[position] < stripeIndex) {
      ++position;
    }
    NIMBLE_CHECK_LT(
        position, ctx_.coLoadedStripes.size(), "Planned stripe was not loaded");
    NIMBLE_CHECK_EQ(
        ctx_.coLoadedStripes[position],
        stripeIndex,
        "Planned stripe was not loaded");
    std::copy_n(
        dataInputIndices.data() + position * numStripeStreams,
        numProjectedStreams,
        dataInputIndices.data() + stripeOffset * numProjectedStreams);
  }
  dataInputIndices.resize(numPlannedStripes * numProjectedStreams);

  // dataInputIndices now follows the plan, which locates the stripes, and
  // planning is done with the stream locations of the co-load.
  ctx_.coLoadedStripes.clear();
  ctx_.coLoadedStreams.clear();
}

void NimbleIndexProjector::verifyStreamChecksum(
    uint32_t enqueueIndex,
    std::string_view data) const {
  // The region was enqueued as the stream's bytes followed by its stream
  // trailer.
  NIMBLE_CHECK_GE(
      data.size(),
      streamTrailerSize_,
      "Loaded stream region is shorter than its stream trailer.");
  const auto streamSize = data.size() - streamTrailerSize_;
  const char* checksumPos =
      data.data() + streamSize + streamTrailerChecksumOffset_;
  const auto expected = encoding::readUint32(checksumPos);
  data = data.substr(0, streamSize);
  const auto computed = streamChecksum_->computeChecksum32(data);
  if (computed == expected) [[likely]] {
    return;
  }
  NIMBLE_CHECK_FILE(
      false,
      "Stream checksum mismatch in {}: {}, {} bytes. "
      "Computed {:#x}, file records {:#x}. The bytes read from storage differ from those written.",
      file_->getName(),
      loadedStreamDescription(enqueueIndex),
      data.size(),
      computed,
      expected);
}

std::string NimbleIndexProjector::loadedStreamDescription(
    uint32_t enqueueIndex) const {
  // Cold path, so the scan costs nothing in the common case. A co-load lays
  // out its stripes by position in coLoadedStripes, each with its key stream
  // after its projected streams, a scan by offset in the plan.
  const bool coLoad = !ctx_.coLoadedStripes.empty();
  const auto numProjectedStreams = projection_->streamOffsets.size();
  const auto numStripeStreams =
      coLoad ? numProjectedStreams + 1 : numProjectedStreams;

  // dataInputIndices is laid out as [stripe * numStripeStreams + streamIndex],
  // so locating the enqueue index recovers both coordinates by division.
  constexpr auto kUnknown = std::numeric_limits<uint32_t>::max();
  auto stripeIndex = kUnknown;
  auto streamId = kUnknown;
  auto projectedIndex = kUnknown;
  for (size_t i = 0; i < ctx_.dataInputIndices.size(); ++i) {
    if (ctx_.dataInputIndices[i] != enqueueIndex) {
      continue;
    }
    const auto stripe = i / numStripeStreams;
    stripeIndex =
        coLoad ? ctx_.coLoadedStripes[stripe] : ctx_.plan.stripeIndices[stripe];
    const auto streamIndex = i % numStripeStreams;
    if (streamIndex == numProjectedStreams) {
      return fmt::format("stripe {}, cluster index key stream", stripeIndex);
    }
    projectedIndex = static_cast<uint32_t>(streamIndex);
    streamId = projection_->streamOffsets[projectedIndex];
    break;
  }
  return fmt::format(
      "stripe {}, stream {} (projected index {})",
      stripeIndex,
      streamId,
      projectedIndex);
}

void NimbleIndexProjector::loadStripeStreams() {
  const auto numPlannedStripes = ctx_.plan.stripeIndices.size();
  if (numPlannedStripes == 0) {
    return;
  }
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::scanTiming, timing);
      }};

  uint32_t totalStreams = 0;
  for (const auto numStreams : ctx_.plan.numStreams) {
    totalStreams += numStreams;
  }
  if (totalStreams == 0) {
    // Selected rows can have no stored streams for the projected columns.
    return;
  }
  dataInput_->reserve(totalStreams);

  const auto numProjectedStreams = projection_->streamOffsets.size();
  ctx_.dataInputIndices.resize(numPlannedStripes * numProjectedStreams);
  uint32_t numLoadedStripes{0};
  for (size_t stripeOffset = 0; stripeOffset < numPlannedStripes;
       ++stripeOffset) {
    if (ctx_.plan.numStreams[stripeOffset] == 0) {
      // Preserve metadata-only selections without enqueueing data reads.
      continue;
    }
    ++numLoadedStripes;
    enqueueStripeStreams(
        ctx_.plan.stripeFileOffsets[stripeOffset],
        ctx_.plan.stripeSizes[stripeOffset],
        stripeProjectedStreams(stripeOffset),
        std::span{ctx_.dataInputIndices}.subspan(
            stripeOffset * numProjectedStreams, numProjectedStreams));
  }

  updateStats([numLoadedStripes](Stats& stats) {
    stats.numLoadedStripes += numLoadedStripes;
  });
  loadEnqueuedStreams();
}

void NimbleIndexProjector::enqueueStripeStreams(
    uint64_t stripeOffset,
    uint64_t stripeSize,
    std::span<const StripeGroup::StreamMetadata> streams,
    std::span<std::optional<uint32_t>> dataInputIndices) {
  NIMBLE_CHECK_EQ(dataInputIndices.size(), streams.size());
  if (dataInput_->cached()) {
    dataInput_->startGroup(velox::common::Region{stripeOffset, stripeSize});
  } else {
    dataInput_->startGroup();
  }

  // Reads each stream with its stream trailer, which holds its checksum.
  for (size_t streamIndex = 0; streamIndex < streams.size(); ++streamIndex) {
    const auto& stream = streams[streamIndex];
    if (stream.size == 0) {
      continue;
    }
    dataInputIndices[streamIndex] = dataInput_->enqueue(
        velox::common::Region{
            stripeOffset + stream.offset,
            uint64_t{stream.size} + streamTrailerSize_});
  }
}

void NimbleIndexProjector::loadEnqueuedStreams() {
  if (streamChecksum_ == nullptr) {
    ctx_.dataHandle = dataInput_->load();
    return;
  }
  ctx_.dataHandle =
      dataInput_->load([this](uint32_t enqueueIndex, std::string_view data) {
        verifyStreamChecksum(enqueueIndex, data);
      });
}

NimbleIndexProjector::SerializedResult
NimbleIndexProjector::processStripeStreams() {
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::projectionTiming, timing);
      }};
  SerializedResult result;
  result.responses.resize(ctx_.numRequests);
  ctx_.packedStripes.resize(ctx_.plan.stripeIndices.size());
  const auto estimatedSliceOutputBytes = prepareStripePackRanges();
  const bool hasSlicedStripes = estimatedSliceOutputBytes > 0;
  if (hasSlicedStripes) {
    ctx_.sliceOutputBuffer =
        std::make_unique<Buffer>(*pool_, estimatedSliceOutputBytes);
    ctx_.sliceOutputChunks = std::make_shared<std::vector<velox::BufferPtr>>();
  }

  for (size_t i = 0; i < ctx_.plan.stripeIndices.size(); ++i) {
    updateStats([](Stats& stats) { ++stats.numReadStripes; });
    // A stripe of a filtered projector with no selected row returns nothing.
    if (ctx_.stripePackRanges[i].empty()) {
      continue;
    }
    ctx_.packedStripes[i] = packStripe(i, ctx_.stripePackRanges[i]);
  }
  if (hasSlicedStripes) {
    finalizeSliceOutputBuffer();
  }
  prepareResumeKeys();
  for (size_t i{0}; i < result.responses.size(); ++i) {
    result.responses[i].resumeKey = ctx_.resumeKeys[i];
  }
  buildResult(result);
  return result;
}

serde::StreamSlicer& NimbleIndexProjector::streamSlicer() {
  if (streamSlicer_ == nullptr) {
    streamSlicer_ = std::make_unique<serde::StreamSlicer>(
        outputProjection_->nimbleType,
        pool_,
        serde::StreamSlicer::Options{
            .streamVersion = SerializationVersion::kTablet,
            .streamHasChunkHeader = true,
            .streamsUseVarintRowCount =
                tablet_->properties().compactRowCountEncoding(),
        });
  }
  return *streamSlicer_;
}

void NimbleIndexProjector::validateProjection() const {
  NIMBLE_CHECK_EQ(
      projection_->nimbleType->kind(),
      Kind::Row,
      "NimbleIndexProjector requires a row projection");
}

uint64_t NimbleIndexProjector::prepareStripePackRanges() {
  uint64_t estimatedSlicedBytes{0};
  ctx_.stripePackRanges.resize(ctx_.plan.stripeIndices.size());
  for (size_t stripeOffset{0}; stripeOffset < ctx_.plan.stripeIndices.size();
       ++stripeOffset) {
    const RowRange stripeRange{0, ctx_.plan.numRows[stripeOffset]};
    const auto packRange = stripeRowRangeToPack(stripeOffset);
    ctx_.stripePackRanges[stripeOffset] = packRange;
    if (!packRange.empty() && packRange != stripeRange) {
      // Full-stripe packing reuses loaded stream views; only sliced stripes
      // need caller-owned output buffer capacity.
      estimatedSlicedBytes +=
          estimateSlicedStripeBytes(stripeOffset, packRange);
    }
  }
  return estimatedSlicedBytes;
}

uint64_t NimbleIndexProjector::estimateSlicedStripeBytes(
    size_t stripeOffset,
    const RowRange& packRange) const {
  NIMBLE_CHECK_LT(
      stripeOffset,
      ctx_.plan.stripeIndices.size(),
      "Stripe offset is out of range");
  const auto numRows = ctx_.plan.numRows[stripeOffset];
  NIMBLE_CHECK_GT(numRows, 0, "Stripe must contain rows");
  NIMBLE_CHECK_LE(
      packRange.numRows(), numRows, "Pack range cannot exceed stripe rows");
  const auto scaledBytes = static_cast<uint64_t>(std::ceil(
      static_cast<double>(ctx_.plan.projectedBytes[stripeOffset]) *
      packRange.numRows() / numRows));
  // Sliced stream payload bytes scale with rows, but per-stream metadata and
  // output-buffer allocation granularity need extra room.
  const auto estimatedStreamOverheadBytes =
      static_cast<uint64_t>(ctx_.plan.numStreams[stripeOffset]) * 32 + 4'096;
  return std::max(
             scaledBytes + scaledBytes / 4,
             ctx_.plan.projectedBytes[stripeOffset] / 2) +
      estimatedStreamOverheadBytes;
}

Buffer& NimbleIndexProjector::sliceOutputBuffer() {
  NIMBLE_CHECK_NOT_NULL(
      ctx_.sliceOutputBuffer, "Sliced output buffer must be initialized");
  return *ctx_.sliceOutputBuffer;
}

void NimbleIndexProjector::finalizeSliceOutputBuffer() {
  NIMBLE_CHECK_NOT_NULL(
      ctx_.sliceOutputBuffer, "Sliced output buffer must be initialized");
  NIMBLE_CHECK_NOT_NULL(
      ctx_.sliceOutputChunks, "Sliced output chunk owner must be initialized");
  // Partial-stripe IOBuf nodes already hold shared_ptr copies to this vector.
  // Populate it now so those nodes keep the transferred Buffer chunks alive,
  // then drop the context's reference.
  *ctx_.sliceOutputChunks = ctx_.sliceOutputBuffer->transferBuffers();
  ctx_.sliceOutputBuffer.reset();
  ctx_.sliceOutputChunks.reset();
}

NimbleIndexProjector::StripeStreams NimbleIndexProjector::locateStripeStreams(
    const StripeIdentifier& stripe) {
  auto& plan = ctx_.plan;
  const auto stripeOffset = plan.stripeIndices.size();
  const auto numProjectedStreams = projection_->streamOffsets.size();
  // prepareStripes() reserves room for the projected streams of every stripe
  // that it can plan, so this never allocates.
  plan.projectedStreams.resize((stripeOffset + 1) * numProjectedStreams);

  auto projectedStreams = std::span{plan.projectedStreams}.subspan(
      stripeOffset * numProjectedStreams, numProjectedStreams);
  tablet_->streamLocations(
      stripe, projection_->streamOffsets, projectedStreams);
  return toStripeStreams(projectedStreams);
}

NimbleIndexProjector::StripeStreams NimbleIndexProjector::locateCoLoadedStreams(
    uint32_t stripe) {
  const auto& coLoadedStripes = ctx_.coLoadedStripes;
  const auto it =
      std::find(coLoadedStripes.begin(), coLoadedStripes.end(), stripe);
  NIMBLE_CHECK(
      it != coLoadedStripes.end(),
      "Planning reached a stripe that the co-load did not locate: {}",
      stripe);

  // Stages the stripe's projected streams as locateStripeStreams() does, in
  // the room that prepareStripes() reserves.
  auto& plan = ctx_.plan;
  const auto stripeOffset = plan.stripeIndices.size();
  const auto numProjectedStreams = projection_->streamOffsets.size();
  plan.projectedStreams.resize((stripeOffset + 1) * numProjectedStreams);
  auto projectedStreams = std::span{plan.projectedStreams}.subspan(
      stripeOffset * numProjectedStreams, numProjectedStreams);

  // coLoadedStreams holds the projected streams of each stripe, then its key
  // stream.
  const auto position = static_cast<size_t>(it - coLoadedStripes.begin());
  const auto coLoadedStreams = std::span{ctx_.coLoadedStreams}.subspan(
      position * (numProjectedStreams + 1), numProjectedStreams);
  std::copy(
      coLoadedStreams.begin(), coLoadedStreams.end(), projectedStreams.begin());
  return toStripeStreams(projectedStreams);
}

NimbleIndexProjector::StripeStreams NimbleIndexProjector::toStripeStreams(
    std::span<const StripeGroup::StreamMetadata> projectedStreams) const {
  StripeStreams streams{.requiredBarrier = hasProjectedHybridFlatMaps_};
  for (const auto& stream : projectedStreams) {
    if (stream.size > 0) {
      ++streams.numStreams;
      streams.projectedBytes += stream.size;
    }
  }
  // The returned streams make up the output, so filter-only streams neither
  // count as output streams nor make the output a barrier.
  for (size_t i = 0; i < outputProjection_->streamOffsets.size(); ++i) {
    const auto position = outputStreamPositions_.empty()
        ? static_cast<int32_t>(i)
        : outputStreamPositions_[i];
    if (position < 0 || projectedStreams[position].size == 0) {
      continue;
    }
    ++streams.numOutputStreams;
    if (outputProjection_->barrierStreams[i]) {
      // A present barrier-sensitive stream also requires isolated decoding.
      streams.requiredBarrier = true;
    }
  }
  return streams;
}

void NimbleIndexProjector::appendStripePlan(
    uint32_t stripeIndex,
    size_t rangeOffset,
    const StripeStreams& streams) {
  // Iterators retain rows whose projected columns have no stored streams.
  auto& plan = ctx_.plan;
  plan.stripeIndices.push_back(stripeIndex);
  plan.numRows.push_back(stripeRowCount(stripeIndex));
  plan.requiredBarriers.push_back(streams.requiredBarrier);
  plan.numStreams.push_back(streams.numStreams);
  plan.projectedBytes.push_back(streams.projectedBytes);
  plan.stripeFileOffsets.push_back(tablet_->stripeOffset(stripeIndex));
  plan.stripeSizes.push_back(
      dataInput_->cached() ? tablet_->stripeSize(stripeIndex) : 0);
  plan.stripeRangeOffsets.push_back(rangeOffset);
}

std::span<const StripeGroup::StreamMetadata>
NimbleIndexProjector::stripeProjectedStreams(size_t stripeOffset) const {
  const auto numProjectedStreams = projection_->streamOffsets.size();
  const auto projectedStreamsOffset = stripeOffset * numProjectedStreams;
  NIMBLE_CHECK_LE(
      projectedStreamsOffset + numProjectedStreams,
      ctx_.plan.projectedStreams.size(),
      "Stripe projected stream range exceeds plan storage");
  return std::span{ctx_.plan.projectedStreams}.subspan(
      projectedStreamsOffset, numProjectedStreams);
}

std::span<const NimbleIndexProjector::StripeRange>
NimbleIndexProjector::plannedStripeRanges(size_t stripeOffset) const {
  NIMBLE_CHECK_LT(
      stripeOffset,
      ctx_.plan.stripeIndices.size(),
      "Stripe offset out of range");
  NIMBLE_CHECK_LT(
      stripeOffset + 1,
      ctx_.plan.stripeRangeOffsets.size(),
      "Stripe range offsets must include a final sentinel");
  const auto beginOffset = ctx_.plan.stripeRangeOffsets[stripeOffset];
  const auto endOffset = ctx_.plan.stripeRangeOffsets[stripeOffset + 1];
  NIMBLE_CHECK_LE(
      endOffset,
      ctx_.plan.stripeRanges.size(),
      "Stripe request range exceeds plan storage");
  return std::span{ctx_.plan.stripeRanges}.subspan(
      beginOffset, endOffset - beginOffset);
}

RowRange NimbleIndexProjector::stripeRowRangeToPack(size_t stripeOffset) const {
  const RowRange stripeRange{0, ctx_.plan.numRows[stripeOffset]};
  // A filtered stripe packs the rows from its first to its last selected row,
  // and nothing when it selects no row.
  RowRange requestedRange;
  if (rowSelector_ != nullptr) {
    const auto selectedRows = selectedStripeRows(stripeOffset);
    if (selectedRows.empty()) {
      return RowRange{};
    }
    requestedRange = RowRange{selectedRows.front(), selectedRows.back() + 1};
  } else {
    uint32_t startRow = ctx_.plan.numRows[stripeOffset];
    uint32_t endRow = 0;
    for (const auto& range : plannedStripeRanges(stripeOffset)) {
      startRow = std::min(startRow, range.rowRange.startRow);
      endRow = std::max(endRow, range.rowRange.endRow);
    }
    NIMBLE_CHECK_LT(
        startRow, endRow, "Planned stripe must have non-empty ranges");
    requestedRange = RowRange{startRow, endRow};
  }

  // Hybrid FlatMap key-presence bitmaps, in-map bits, and values describe one
  // key-major batch. They cannot be sliced as one contiguous row range, so
  // retain the complete batch and let the kTablet range restrict output.
  if (hasProjectedHybridFlatMaps_ ||
      ctx_.options->maxOverfetchRowsRatio >= 1.0) {
    return stripeRange;
  }
  if (requestedRange == stripeRange) {
    return stripeRange;
  }

  const auto overfetchRows =
      ctx_.plan.numRows[stripeOffset] - requestedRange.numRows();
  const auto overfetchRowsRatio =
      static_cast<double>(overfetchRows) / ctx_.plan.numRows[stripeOffset];
  return overfetchRowsRatio > ctx_.options->maxOverfetchRowsRatio
      ? requestedRange
      : stripeRange;
}

NimbleIndexProjector::PackedStripe NimbleIndexProjector::packStripe(
    size_t stripeOffset,
    const RowRange& packRange) {
  const auto numProjectedStreams = outputProjection_->streamOffsets.size();
  auto& packScratch = ctx_.packScratch;
  SCOPE_EXIT {
    packScratch.clear();
  };
  packScratch.reserve(numProjectedStreams);
  const RowRange stripeRange{0, ctx_.plan.numRows[stripeOffset]};
  if (packRange == stripeRange) {
    return packFullStripe(stripeOffset);
  }
  updateStats([](Stats& stats) { ++stats.numSlicedStripes; });
  return packPartialStripe(stripeOffset, packRange);
}

NimbleIndexProjector::PackedStripe NimbleIndexProjector::packFullStripe(
    size_t stripeOffset) {
  const auto numProjectedStreams = outputProjection_->streamOffsets.size();
  auto& packScratch = ctx_.packScratch;
  const auto& loadedStreams =
      collectOutputStreamViews(stripeOffset, /*resolveCanonicalStreams=*/true);
  const auto numRows = ctx_.plan.numRows[stripeOffset];
  const RowRange stripeRange{0, numRows};

  // Each unique stream is wrapped zero-copy into the output chain. Streams that
  // are physically contiguous in the DataInput read buffer are merged into a
  // single IOBuf node — fewer nodes means cheaper appendToChain here and
  // cheaper cloneAsValue per request in buildResult. Every node takes ownership
  // of its own refcounted DataInput::Handle on the read buffer, so the whole
  // chain is managed (folly::IOBuf::isManaged()) and self-contained: each node
  // keeps the loaded data alive independently, so no node dangles if it is
  // separated from its siblings.
  std::unique_ptr<folly::IOBuf> chain;
  const char* runData = nullptr;
  uint64_t runLength = 0;
  const auto flushRun = [&]() {
    if (runData == nullptr) {
      return;
    }
    // TODO: each run allocates a fresh DataInput::Handle (a heap shared_ptr
    // copy pinning the read buffer). If this allocation shows up in CPU
    // profiling, use a slab cache or reuse a single Handle/buffer across the
    // chain's nodes.
    auto node = folly::IOBuf::takeOwnership(
        const_cast<char*>(runData),
        runLength,
        freeDataHandle,
        new DataInput::Handle(ctx_.dataHandle));
    if (chain == nullptr) {
      chain = std::move(node);
    } else {
      chain->appendToChain(std::move(node));
    }
    runData = nullptr;
    runLength = 0;
  };

  uint32_t bodyOffset{0};
  auto& canonicalStreamSizeIndices = packScratch.canonicalStreamSizeIndices;
  canonicalStreamSizeIndices.assign(numProjectedStreams, std::nullopt);
  for (const auto projectedIndex : loadedStreams.presentIndices) {
    const auto streamData = loadedStreams.streams[projectedIndex];
    NIMBLE_CHECK_GT(streamData.size(), 0, "Projected stream must not be empty");
    packScratch.streamIds.emplace_back(static_cast<uint32_t>(projectedIndex));

    const auto canonicalProjectedIndex =
        *loadedStreams.canonicalIndices[projectedIndex];
    if (canonicalProjectedIndex != projectedIndex) {
      NIMBLE_CHECK(
          canonicalStreamSizeIndices[canonicalProjectedIndex].has_value(),
          "Duplicate stream must refer to an earlier stream in the stripe");
      packScratch.streamSizeIndices.emplace_back(
          *canonicalStreamSizeIndices[canonicalProjectedIndex]);
      canonicalStreamSizeIndices[projectedIndex] =
          canonicalStreamSizeIndices[canonicalProjectedIndex];
      continue;
    }
    const auto streamSize = static_cast<uint32_t>(streamData.size());
    const auto streamSizeIndex =
        static_cast<uint32_t>(packScratch.uniqueStreamSizes.size());
    canonicalStreamSizeIndices[projectedIndex] = streamSizeIndex;
    packScratch.streamSizeIndices.emplace_back(streamSizeIndex);
    packScratch.uniqueStreamSizes.emplace_back(streamSize);
    bodyOffset += streamSize;

    if (runData != nullptr && streamData.data() == runData + runLength) {
      // Contiguous in the read buffer: extend the current run rather than
      // adding another IOBuf node.
      runLength += streamData.size();
    } else {
      flushRun();
      runData = streamData.data();
      runLength = streamData.size();
    }
  }
  flushRun();

  const auto estimatedTrailerSize = estimateTabletTrailerSize(
      packScratch.streamIds.size(), packScratch.uniqueStreamSizes.size());
  // The trailer is a small standalone node with an estimated upper-bound
  // capacity. createCombined() keeps the IOBuf object and byte storage in one
  // allocation, avoiding the extra backing-buffer allocation that create()
  // would use.
  auto trailer = folly::IOBuf::createCombined(estimatedTrailerSize);
  IOBufAppender trailerBuf{*trailer};
  writeTabletTrailer(
      packScratch.streamIds,
      packScratch.streamSizeIndices,
      packScratch.uniqueStreamSizes,
      trailerBuf);

  NIMBLE_CHECK_NOT_NULL(chain);
  const auto trailerSize = trailer->length();
  chain->appendToChain(std::move(trailer));

  // projectedBytes counts logical projected stream bytes, including duplicate
  // slots. bodyOffset is the physical body size after deduplication.
  const size_t bodySize = bodyOffset + trailerSize;
  updateStats([numRows, bodySize](Stats& stats) {
    stats.numReadRows += numRows;
    stats.numOutputBytes += bodySize;
  });
  return {
      .body = std::move(*chain),
      .rowRange = stripeRange,
      .requiredBarrier = ctx_.plan.requiredBarriers[stripeOffset],
      .streamHasChunkHeader = true,
  };
}

NimbleIndexProjector::StripeStreamViews&
NimbleIndexProjector::collectStripeStreamViews(
    size_t stripeOffset,
    bool resolveCanonicalStreams) {
  const auto projectedStreams = stripeProjectedStreams(stripeOffset);
  const auto numProjectedStreams = projection_->streamOffsets.size();
  auto& loadedStreams = ctx_.streamViewsScratch;
  loadedStreams.clear();
  loadedStreams.streams.assign(numProjectedStreams, {});
  if (resolveCanonicalStreams) {
    loadedStreams.presentIndices.reserve(ctx_.plan.numStreams[stripeOffset]);
    loadedStreams.canonicalIndices.resize(numProjectedStreams);
  }
  if (ctx_.plan.numStreams[stripeOffset] == 0) {
    // Empty views represent absent columns; no data handle was loaded.
    return loadedStreams;
  }

  // Fetch the bufferRefs span once per stripe -- the alternative
  // dataInput_->bufferRef(enqueueIndex) per iteration is a vtable dispatch
  // plus a per-call state check, paid ~numProjectedStreams times per stripe.
  const auto bufferRefs = dataInput_->bufferRefs();

  uint32_t streamEnqueueBase{0};
  const auto dataInputBase = stripeOffset * numProjectedStreams;
  for (size_t i = 0; i < numProjectedStreams; ++i) {
    if (projectedStreams[i].size == 0) {
      continue;
    }
    NIMBLE_CHECK(
        ctx_.dataInputIndices[dataInputBase + i].has_value(),
        "Present projected stream must have an enqueued data input index");
    const auto enqueueIndex = *ctx_.dataInputIndices[dataInputBase + i];
    if (loadedStreams.presentIndices.empty()) {
      streamEnqueueBase = enqueueIndex;
    }
    // Extract the three BufferRef fields to registers up front. Otherwise the
    // compiler is forced to re-load them across the intervening writes to
    // loadedStreams.presentIndices/streams (opaque calls like emplace_back
    // conservatively invalidate reference-into-heap loads).
    const auto& streamLocation = projectedStreams[i];
    const auto& bufferRef = bufferRefs[enqueueIndex];
    const auto bufLen = bufferRef.length;
    const auto* bufData = bufferRef.data;
    const auto bufCanonical = bufferRef.canonicalIndex;
    NIMBLE_CHECK_EQ(
        bufLen,
        uint64_t{streamLocation.size} + streamTrailerSize_,
        "Loaded stream length must match projected stream length");

    // Drops the stream trailer, if one was read to verify the stream.
    loadedStreams.streams[i] = std::string_view(bufData, streamLocation.size);
    if (!resolveCanonicalStreams) {
      continue;
    }
    loadedStreams.presentIndices.emplace_back(i);

    size_t canonicalProjectedIndex = i;
    if (bufCanonical != enqueueIndex) {
      NIMBLE_CHECK_GE(
          bufCanonical,
          streamEnqueueBase,
          "Duplicate stream must refer to the current stripe");
      const auto canonicalIndexOffset = bufCanonical - streamEnqueueBase;
      NIMBLE_CHECK_LT(
          canonicalIndexOffset,
          loadedStreams.presentIndices.size(),
          "Duplicate stream must refer to an earlier stream in the stripe");
      canonicalProjectedIndex =
          loadedStreams.presentIndices[canonicalIndexOffset];
    }
    loadedStreams.canonicalIndices[i] = canonicalProjectedIndex;

    if (canonicalProjectedIndex != i) {
      loadedStreams.streams[i] = loadedStreams.streams[canonicalProjectedIndex];
      continue;
    }
  }
  return loadedStreams;
}

NimbleIndexProjector::StripeStreamViews&
NimbleIndexProjector::collectOutputStreamViews(
    size_t stripeOffset,
    bool resolveCanonicalStreams) {
  auto& loadedStreams =
      collectStripeStreamViews(stripeOffset, resolveCanonicalStreams);
  if (outputStreamPositions_.empty()) {
    return loadedStreams;
  }
  const auto numOutputStreams = outputStreamPositions_.size();
  auto& outputStreams = ctx_.outputViewsScratch;
  outputStreams.clear();
  outputStreams.streams.assign(numOutputStreams, {});
  if (resolveCanonicalStreams) {
    outputStreams.canonicalIndices.resize(numOutputStreams);
  }
  // First output position holding the bytes of each canonical loaded stream.
  folly::F14FastMap<size_t, size_t> outputPositionByCanonical;
  for (size_t outputPosition = 0; outputPosition < numOutputStreams;
       ++outputPosition) {
    const auto loadedPosition = outputStreamPositions_[outputPosition];
    if (loadedPosition < 0 || loadedStreams.streams[loadedPosition].empty()) {
      continue;
    }
    outputStreams.streams[outputPosition] =
        loadedStreams.streams[loadedPosition];
    if (!resolveCanonicalStreams) {
      continue;
    }
    outputStreams.presentIndices.push_back(outputPosition);
    const auto [it, _] = outputPositionByCanonical.emplace(
        *loadedStreams.canonicalIndices[loadedPosition], outputPosition);
    outputStreams.canonicalIndices[outputPosition] = it->second;
  }
  return outputStreams;
}

std::span<const std::string_view>
NimbleIndexProjector::collectSelectorStreamViews(size_t stripeOffset) {
  const auto& loadedStreams =
      collectStripeStreamViews(stripeOffset, /*resolveCanonicalStreams=*/false)
          .streams;
  if (selectorStreamPositions_.empty()) {
    return loadedStreams;
  }
  auto& selectorStreams = ctx_.selectorViewsScratch;
  selectorStreams.assign(selectorStreamPositions_.size(), {});
  for (size_t i = 0; i < selectorStreamPositions_.size(); ++i) {
    if (const auto position = selectorStreamPositions_[i]; position >= 0) {
      selectorStreams[i] = loadedStreams[position];
    }
  }
  return selectorStreams;
}

void NimbleIndexProjector::selectRows(bool readValues) {
  if (rowSelector_ == nullptr) {
    return;
  }
  OptionalCpuWallTimer timer{
      timingEnabled_, [this](const velox::CpuWallTiming& timing) {
        recordStatsTiming(&Stats::filterTiming, timing);
      }};
  auto& selectedRows = ctx_.selectedRows;
  auto& selectedRowOffsets = ctx_.selectedRowOffsets;
  auto& selectedValues = ctx_.selectedValues;
  auto& selectedValueOffsets = ctx_.selectedValueOffsets;
  selectedRows.clear();
  selectedRowOffsets.assign(1, 0);
  selectedValues.clear();
  selectedValueOffsets.assign(1, 0);
  uint64_t numInputRows{0};
  for (size_t stripeOffset = 0; stripeOffset < ctx_.plan.stripeIndices.size();
       ++stripeOffset) {
    auto& unionRanges = ctx_.unionRanges;
    unionRanges.clear();
    for (const auto& range : plannedStripeRanges(stripeOffset)) {
      unionRanges.push_back(range.rowRange);
    }
    mergeRequestRanges(unionRanges);
    for (const auto& range : unionRanges) {
      numInputRows += range.numRows();
    }
    const auto stripeIndex = ctx_.plan.stripeIndices[stripeOffset];
    const auto firstBatch = selectedValues.size();
    rowSelector_->select(
        collectSelectorStreamViews(stripeOffset),
        stripeIndex,
        tablet_->stripeIdentifier(stripeIndex).chunkStats(),
        unionRanges,
        selectedRows,
        readValues ? &selectedValues : nullptr);
    selectedRowOffsets.push_back(selectedRows.size());
    for (auto batch = firstBatch; batch < selectedValues.size(); ++batch) {
      selectedValueOffsets.push_back(
          selectedValueOffsets.back() + selectedValues[batch]->size());
    }
    if (readValues) {
      NIMBLE_CHECK_EQ(
          selectedValueOffsets.back(),
          selectedRows.size(),
          "Every selected row must have returned values");
    }
  }
  updateStats([numInputRows](Stats& stats) {
    stats.numFilterInputRows += numInputRows;
  });
}

std::span<const uint32_t> NimbleIndexProjector::selectedStripeRows(
    size_t stripeOffset) const {
  NIMBLE_CHECK_LT(
      stripeOffset + 1,
      ctx_.selectedRowOffsets.size(),
      "Rows must be selected for every planned stripe");
  const auto begin = ctx_.selectedRowOffsets[stripeOffset];
  const auto end = ctx_.selectedRowOffsets[stripeOffset + 1];
  return std::span{ctx_.selectedRows}.subspan(begin, end - begin);
}

uint32_t NimbleIndexProjector::numSelectedRows(
    size_t stripeOffset,
    const RowRange& range) const {
  if (rowSelector_ == nullptr) {
    return range.numRows();
  }
  const auto selectedRows = selectedStripeRows(stripeOffset);
  const auto first = std::lower_bound(
      selectedRows.begin(), selectedRows.end(), range.startRow);
  return static_cast<uint32_t>(
      std::lower_bound(first, selectedRows.end(), range.endRow) - first);
}

std::span<const RowRange> NimbleIndexProjector::collectRuns(
    size_t stripeOffset,
    const RowRange& range) {
  auto& runs = ctx_.runs;
  runs.clear();
  if (rowSelector_ == nullptr) {
    runs.push_back(range);
    return runs;
  }
  const auto selectedRows = selectedStripeRows(stripeOffset);
  for (auto it = std::lower_bound(
           selectedRows.begin(), selectedRows.end(), range.startRow);
       it != selectedRows.end() && *it < range.endRow;
       ++it) {
    if (!runs.empty() && runs.back().endRow == *it) {
      ++runs.back().endRow;
    } else {
      runs.emplace_back(*it, *it + 1);
    }
  }
  return runs;
}

void NimbleIndexProjector::copySelectedValues(RowProjectionResult& result) {
  const auto& selectedValues = ctx_.selectedValues;
  const auto& valueOffsets = ctx_.selectedValueOffsets;
  auto& copyRanges = ctx_.valueCopyRanges;
  copyRanges.resize(selectedValues.size());
  for (auto& ranges : copyRanges) {
    ranges.clear();
  }
  ScopedVector<velox::vector_size_t> copiedRows{
      ctx_.numRequests, pool_, &encodingBufferPool_};
  std::fill(copiedRows.begin(), copiedRows.end(), 0);
  for (size_t stripeOffset{0}; stripeOffset < ctx_.plan.stripeIndices.size();
       ++stripeOffset) {
    updateStats([numRows = ctx_.plan.numRows[stripeOffset]](Stats& stats) {
      ++stats.numReadStripes;
      stats.numReadRows += numRows;
    });
    const auto stripeRows = selectedStripeRows(stripeOffset);
    const auto stripeBegin = ctx_.selectedRowOffsets[stripeOffset];
    for (const auto& range : plannedStripeRanges(stripeOffset)) {
      const auto first = std::lower_bound(
          stripeRows.begin(), stripeRows.end(), range.rowRange.startRow);
      const auto last =
          std::lower_bound(first, stripeRows.end(), range.rowRange.endRow);
      if (first == last) {
        continue;
      }
      auto selectedIndex =
          stripeBegin + static_cast<size_t>(first - stripeRows.begin());
      const auto selectedEnd =
          stripeBegin + static_cast<size_t>(last - stripeRows.begin());
      auto targetIndex = result.responses[range.requestIndex].offset +
          copiedRows[range.requestIndex];
      copiedRows[range.requestIndex] +=
          static_cast<velox::vector_size_t>(selectedEnd - selectedIndex);
      // The selected rows of one range can come from several reads.
      auto batch = static_cast<size_t>(
          std::upper_bound(
              valueOffsets.begin(), valueOffsets.end(), selectedIndex) -
          valueOffsets.begin() - 1);
      while (selectedIndex < selectedEnd) {
        const auto batchEnd = std::min(valueOffsets[batch + 1], selectedEnd);
        const auto numRows =
            static_cast<velox::vector_size_t>(batchEnd - selectedIndex);
        copyRanges[batch].push_back({
            .sourceIndex = static_cast<velox::vector_size_t>(
                selectedIndex - valueOffsets[batch]),
            .targetIndex = targetIndex,
            .count = numRows,
        });
        targetIndex += numRows;
        selectedIndex = batchEnd;
        ++batch;
      }
    }
  }
  // The copies share the string buffers of the read vectors, which the
  // decoders allocated, so strings outlive the loaded streams.
  for (size_t batch = 0; batch < selectedValues.size(); ++batch) {
    if (!copyRanges[batch].empty()) {
      result.values->copyRanges(selectedValues[batch].get(), copyRanges[batch]);
    }
  }

  uint64_t numProjectedRows{0};
  for (size_t i{0}; i < ctx_.numRequests; ++i) {
    NIMBLE_CHECK_EQ(
        copiedRows[i],
        result.responses[i].size,
        "Copied response row count mismatch");
    numProjectedRows += copiedRows[i];
  }
  updateStats([numProjectedRows](Stats& stats) {
    stats.numProjectedRows += numProjectedRows;
  });
}

NimbleIndexProjector::PackedStripe NimbleIndexProjector::packPartialStripe(
    size_t stripeOffset,
    const RowRange& packRange) {
  NIMBLE_CHECK_GT(
      packRange.numRows(), 0, "Partial stripe range must not be empty");
  const auto& loadedStreams =
      collectOutputStreamViews(stripeOffset, /*resolveCanonicalStreams=*/false);
  auto sliced = streamSlicer().slice(
      loadedStreams.streams,
      packRange.startRow,
      packRange.numRows(),
      &sliceOutputBuffer());

  size_t bodySize{0};
  auto& packScratch = ctx_.packScratch;
  for (uint32_t projectedIndex{0}; projectedIndex < sliced.streams.size();
       ++projectedIndex) {
    const auto stream = sliced.streams[projectedIndex];
    if (stream.empty()) {
      continue;
    }
    packScratch.streamIds.emplace_back(projectedIndex);
    packScratch.streamSizeIndices.emplace_back(
        static_cast<uint32_t>(packScratch.uniqueStreamSizes.size()));
    packScratch.uniqueStreamSizes.emplace_back(
        static_cast<uint32_t>(stream.size()));
    bodySize += stream.size();
  }
  NIMBLE_CHECK_GT(
      bodySize, 0, "Non-empty partial stripe must produce a sliced body");

  auto slicedBody = serde::StreamSlicer::takeOwnershipAsIOBuf(
      sliced.streams, std::shared_ptr<const void>{ctx_.sliceOutputChunks});
  auto chain = std::make_unique<folly::IOBuf>(std::move(slicedBody));
  NIMBLE_CHECK_EQ(
      bodySize,
      chain->computeChainDataLength(),
      "Sliced stream sizes must match the sliced body");

  const auto estimatedTrailerSize = estimateTabletTrailerSize(
      packScratch.streamIds.size(), packScratch.uniqueStreamSizes.size());
  auto trailer = folly::IOBuf::createCombined(estimatedTrailerSize);
  IOBufAppender trailerBuffer{*trailer};
  writeTabletTrailer(
      packScratch.streamIds,
      packScratch.streamSizeIndices,
      packScratch.uniqueStreamSizes,
      trailerBuffer);
  bodySize += trailer->length();
  chain->appendToChain(std::move(trailer));

  updateStats(
      [numRows = ctx_.plan.numRows[stripeOffset], bodySize](Stats& stats) {
        stats.numReadRows += numRows;
        stats.numOutputBytes += bodySize;
      });
  return {
      .body = std::move(*chain),
      .rowRange = packRange,
      .requiredBarrier = sliced.requiredBarrier,
      .streamHasChunkHeader = false,
  };
}

void NimbleIndexProjector::prepareResumeKeys() {
  // A co-load leaves unloaded the first stripes only of requests that start
  // past where the limits stop planning.
  if (!ctx_.unloadedRequests.empty()) {
    NIMBLE_CHECK(
        ctx_.plan.truncated,
        "Planning must stop before the requests that a co-load did not load");
  }
  if (!ctx_.options->needResumeKey) {
    return;
  }
  if (!ctx_.plan.truncated) {
    return;
  }
  const auto lastStripeOffset = ctx_.plan.stripeIndices.size() - 1;
  const auto stripeIndex = ctx_.plan.stripeIndices[lastStripeOffset];
  // resolvedStripes is ascending, so the stripes from here on are the ones
  // planning never processed.
  const auto& resolvedStripes = ctx_.stripeRanges.resolvedStripes;
  const auto firstUnprocessed = static_cast<uint32_t>(
      std::upper_bound(
          resolvedStripes.begin(), resolvedStripes.end(), stripeIndex) -
      resolvedStripes.begin());

  // A request covers one contiguous stripe run, so a request planned in the
  // last stripe can only continue into the adjacent stripe. Decodes the first
  // key of that stripe only for a request that continues there: a co-load
  // skips the stripe when only requests at their caps cover it.
  if (firstUnprocessed < resolvedStripes.size() &&
      resolvedStripes[firstUnprocessed] == stripeIndex + 1) {
    const auto nextRanges = ctx_.stripeRanges.getRanges(firstUnprocessed);
    std::optional<std::string> nextStripeResumeKey;
    for (const auto& request : plannedStripeRanges(lastStripeOffset)) {
      auto& resumeKey = ctx_.resumeKeys[request.requestIndex];
      if (resumeKey.has_value() ||
          std::none_of(
              nextRanges.begin(), nextRanges.end(), [&](const auto& range) {
                return range.requestIndex == request.requestIndex;
              })) {
        continue;
      }
      if (!nextStripeResumeKey.has_value()) {
        nextStripeResumeKey =
            keyAtStripeRow(stripeIndex + 1, /*rowInStripe=*/0);
      }
      resumeKey = nextStripeResumeKey;
    }
  }

  // A request whose ranges all lie in unprocessed stripes was never reached,
  // so it resumes from its original lower key. A reached request that
  // continues past the cut already has its key, set above or by setResumeKey()
  // when it hit maxRowsPerRequest, and so does a never-reached request seen in
  // an earlier unprocessed stripe. A request that matched no rows has no
  // ranges, so it is not sent back to re-scan.
  for (auto resolvedStripeIndex = firstUnprocessed;
       resolvedStripeIndex < resolvedStripes.size();
       ++resolvedStripeIndex) {
    for (const auto& range : ctx_.stripeRanges.getRanges(resolvedStripeIndex)) {
      auto& resumeKey = ctx_.resumeKeys[range.requestIndex];
      if (resumeKey.has_value()) {
        continue;
      }
      const auto& keyBounds = ctx_.request->rangeBound(range.requestIndex);
      NIMBLE_CHECK(
          keyBounds.lowerKey.has_value(),
          "Request {} has no lowerKey: unbounded lower requests start from "
          "stripe 0 and should have been processed before truncation",
          range.requestIndex);
      resumeKey = *keyBounds.lowerKey;
    }
  }

  // A request that a co-load did not look up has no ranges, as it starts past
  // where the limits stop planning, so it resumes from its lower key whether
  // or not it matches rows.
  for (const auto requestIndex : ctx_.unloadedRequests) {
    ctx_.resumeKeys[requestIndex] =
        *ctx_.request->rangeBound(requestIndex).lowerKey;
  }
}

namespace {

/// Builds a kTablet IOBuf chain: [header] -> [shared body+trailer].
folly::IOBuf assembleStripeSlice(
    uint32_t numRows,
    bool requiredBarrier,
    bool streamEncodingUsesVarintRowCount,
    bool streamHasChunkHeader,
    RowRange rowRange,
    folly::IOBuf body,
    std::optional<std::string> resumeKey = std::nullopt) {
  serde::TabletChunkHeader header{
      .rowCount = numRows,
      .requiredBarrier = requiredBarrier,
      .streamEncodingUsesVarintRowCount = streamEncodingUsesVarintRowCount,
      .streamHasChunkHeader = streamHasChunkHeader,
      .rowRange = rowRange,
      .resumeKey = std::move(resumeKey),
  };
  auto serializedHeader =
      std::make_unique<folly::IOBuf>(serde::createTabletChunkHeader(header));
  serializedHeader->appendToChain(
      std::make_unique<folly::IOBuf>(std::move(body)));
  return std::move(*serializedHeader);
}

// Builds a header-only kTablet IOBuf for a request cut short without a row to
// return, either before any of its rows were read or after the filters
// rejected every row it read: no rows, an empty row range, and the resume key.
folly::IOBuf assembleResumeKeySlice(std::string resumeKey) {
  return serde::createTabletChunkHeader(
      serde::TabletChunkHeader{
          .rowRange = {},
          .resumeKey = std::move(resumeKey),
      });
}

} // namespace

void NimbleIndexProjector::buildResult(SerializedResult& result) {
  // Build per-response slice counts for reserve. Each run of a request range
  // becomes one slice.
  auto& sliceCounts = ctx_.sliceCounts;
  sliceCounts.assign(ctx_.numRequests, 0);
  for (size_t i = 0; i < ctx_.plan.stripeIndices.size(); ++i) {
    for (const auto& range : plannedStripeRanges(i)) {
      sliceCounts[range.requestIndex] += collectRuns(i, range.rowRange).size();
    }
  }
  for (size_t i = 0; i < ctx_.numRequests; ++i) {
    result.responses[i].slices.reserve(sliceCounts[i]);
  }

  // Track per-response how many slices have been emitted so we know when
  // we're at the last one (for embedding the resume key).
  auto& emittedSlices = ctx_.emittedSlices;
  emittedSlices.assign(ctx_.numRequests, 0);

  for (size_t i = 0; i < ctx_.plan.stripeIndices.size(); ++i) {
    auto& packedStripe = ctx_.packedStripes[i];

    for (const auto& range : plannedStripeRanges(i)) {
      for (const auto& run : collectRuns(i, range.rowRange)) {
        NIMBLE_CHECK(!run.empty());
        NIMBLE_CHECK(
            packedStripe.rowRange.contains(run),
            "Packed stripe range {} must contain run {}",
            packedStripe.rowRange.toString(),
            run.toString());
        const RowRange packedRelativeRange{
            run.startRow - packedStripe.rowRange.startRow,
            run.endRow - packedStripe.rowRange.startRow};
        updateStats([numRows = run.numRows()](Stats& stats) {
          stats.numProjectedRows += numRows;
        });
        ++emittedSlices[range.requestIndex];
        const bool isLastSlice = emittedSlices[range.requestIndex] ==
            sliceCounts[range.requestIndex];
        auto& response = result.responses[range.requestIndex];
        response.slices.emplace_back(assembleStripeSlice(
            packedStripe.rowRange.numRows(),
            packedStripe.requiredBarrier,
            tablet_->properties().compactRowCountEncoding(),
            packedStripe.streamHasChunkHeader,
            packedRelativeRange,
            packedStripe.body.cloneAsValue(),
            isLastSlice ? response.resumeKey : std::nullopt));
      }
    }
  }

  for (auto& response : result.responses) {
    if (response.slices.empty() && response.resumeKey.has_value()) {
      response.slices.emplace_back(assembleResumeKeySlice(*response.resumeKey));
    }
  }
}

} // namespace facebook::nimble
