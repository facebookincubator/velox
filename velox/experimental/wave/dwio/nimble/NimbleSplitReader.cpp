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

#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"

#include "velox/common/Casts.h"
#include "velox/experimental/wave/dwio/StructColumnReader.h"

#include <algorithm>
#include <numeric>

#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/common/FileSplitReader.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/experimental/wave/exec/Wave.h"

// NOLINTNEXTLINE(facebook-hte-PreventUseOfDeclareGflag)
DECLARE_int32(staging_bytes_per_thread);

namespace facebook::velox::wave {

using common::Subfield;

NimbleSplitReader::NimbleSplitReader(
    const std::shared_ptr<connector::ConnectorSplit>& split,
    const SplitReaderParams& params,
    const DefinesMap* defines)
    : StripedSplitReader(params, defines),
      pool_(params.connectorQueryCtx->memoryPool()) {
  auto hiveSplit =
      std::dynamic_pointer_cast<connector::hive::HiveConnectorSplit>(split);
  VELOX_CHECK_NOT_NULL(hiveSplit);
  const auto* queryCtx = params_.connectorQueryCtx;
  fileHandle_ = params_.fileHandleFactory->generate(
      FileHandleKey{
          .filename = hiveSplit->readPath(),
          .tokenProvider = queryCtx->fsTokenProvider()},
      hiveSplit->properties.has_value() ? &*hiveSplit->properties : nullptr,
      params_.ioStats.get());
  // The same options and BufferedInput as a CPU reader of the split, e.g. a
  // CachedBufferedInput if there is a cache.
  dwio::common::ReaderOptions readerOptions(queryCtx->memoryPool(), nullptr);
  connector::FileSplitReader::configureReaderOptions(
      params_.hiveConfig,
      queryCtx,
      hiveSplit,
      params_.hiveTableHandle->dataColumns(),
      params_.hiveTableHandle->tableParameters(),
      hiveSplit->serdeParameters,
      readerOptions);
  readerOptions.setFileFormat(dwio::common::FileFormat::NIMBLE);
  readerOptions.setDataIoStats(params_.ioStatistics);
  if (auto* cache = queryCtx->cache()) {
    readerOptions.setFileHandle(fileHandle_.get());
    readerOptions.setCache(cache);
  }
  auto input = connector::BufferedInputBuilder::getInstance()->create(
      *fileHandle_,
      readerOptions,
      queryCtx,
      params_.ioStatistics,
      params_.ioStats,
      params_.executor);
  readerBase_ = nimble::ReaderBase::create(std::move(input), readerOptions);
  VELOX_CHECK_NOT_NULL(readerBase_);
  const auto& tablet = readerBase_->tablet();
  const uint64_t end = hiveSplit->start + hiveSplit->length;
  for (uint32_t i = 0; i < tablet.stripeCount(); ++i) {
    const auto offset = tablet.stripeOffset(i);
    if (offset >= hiveSplit->start && offset < end) {
      stripes_.push_back(i);
    }
  }
  fileInfo_.file = fileHandle_->file.get();
  fileInfo_.fileId = &fileHandle_->uuid;
  fileInfo_.cache = params_.connectorQueryCtx->cache();
}

namespace {

// A stream of a stripe to copy from its input to 'offset' in the pinned
// buffer of the stripe.
struct StreamCopy {
  uint32_t streamId;
  // The stream in the BufferedInput, nullptr for a read without one.
  std::unique_ptr<dwio::common::SeekableInputStream> input;
  int64_t offset;
  int32_t size;
  // Offset of the stream in the file.
  uint64_t fileOffset;
};

// Copies copies[begin] to copies[end - 1] to 'pinned' and zeros the padding
// after each.
void copyStreamRange(
    std::vector<StreamCopy>& copies,
    size_t begin,
    size_t end,
    char* pinned) {
  VELOX_CHECK_LE(end, copies.size());
  for (auto i = begin; i < end; ++i) {
    auto* destination = pinned + copies[i].offset;
    const void* data;
    int32_t size;
    int64_t copied = 0;
    while (copies[i].input->Next(&data, &size)) {
      memcpy(destination + copied, data, size);
      copied += size;
    }
    VELOX_CHECK_EQ(copied, copies[i].size);
    const auto slotSize = bits::roundUp(
        copies[i].size + NimbleStripe::kStreamPadding, sizeof(int64_t));
    memset(destination + copied, 0, slotSize - copied);
  }
}

// Copies 'copies' to 'pinned' on several threads, a shard per about
// FLAGS_staging_bytes_per_thread bytes. The last shard is copied on the
// calling thread. Returns after all shards are copied.
void copyStreams(std::vector<StreamCopy>& copies, char* pinned) {
  std::vector<folly::Future<folly::Unit>> shards;
  size_t first = 0;
  int64_t shardBytes = 0;
  for (size_t i = 0; i + 1 < copies.size(); ++i) {
    shardBytes += copies[i].size;
    if (shardBytes < FLAGS_staging_bytes_per_thread) {
      continue;
    }
    shards.push_back(
        folly::via(WaveStream::copyExecutor(), [&copies, first, i, pinned]() {
          copyStreamRange(copies, first, i + 1, pinned);
        }));
    first = i + 1;
    shardBytes = 0;
  }
  shards.push_back(folly::makeFutureWith([&copies, first, pinned]() {
    copyStreamRange(copies, first, copies.size(), pinned);
  }));
  // Waits for all shards before an error can free 'copies'.
  for (auto& shard : folly::collectAll(std::move(shards)).get()) {
    shard.throwUnlessValue();
  }
}

} // namespace

NimbleSplitReader::~NimbleSplitReader() {
  // The read uses the memory pool of the query.
  if (prefetch_.valid()) {
    std::move(prefetch_).wait();
  }
}

const std::vector<uint32_t>& NimbleSplitReader::streamIds() {
  if (streamIdsInitialized_) {
    return streamIds_;
  }
  const auto& nimbleRow = readerBase_->nimbleSchema()->asRow();
  folly::F14FastMap<std::string_view, uint32_t> nameToIndex;
  for (auto i = 0; i < nimbleRow.childrenCount(); ++i) {
    nameToIndex.emplace(nimbleRow.nameAt(i), i);
  }
  const auto children = params_.scanSpec->stableChildren();
  for (const auto& childSpec : *children) {
    auto it = nameToIndex.find(childSpec->fieldName());
    if (it == nameToIndex.end() || childSpec->isConstant()) {
      // The column is not in the file.
      continue;
    }
    NimbleFormatReader::addStreamIds(
        *nimbleRow.childAt(it->second), childSpec.get(), streamIds_);
  }
  streamIdsInitialized_ = true;
  return streamIds_;
}

namespace {
// Reads the streams of 'copies' from 'file' to their places in 'pinned' with
// one vectored read over the range of the stripe that has them. The ranges
// between the streams are skipped.
void readStreamsDirect(
    const ReadFile& file,
    const std::vector<StreamCopy>& copies,
    char* pinned) {
  std::vector<int32_t> order(copies.size());
  VELOX_CHECK(!order.empty());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int32_t lhs, int32_t rhs) {
    return copies[lhs].fileOffset < copies[rhs].fileOffset;
  });
  std::vector<folly::Range<char*>> buffers;
  std::vector<int32_t> overlapping;
  const uint64_t start = copies[order[0]].fileOffset;
  uint64_t position = start;
  for (auto i : order) {
    const auto& copy = copies[i];
    if (copy.fileOffset < position) {
      overlapping.push_back(i);
      continue;
    }
    if (copy.fileOffset > position) {
      buffers.emplace_back(nullptr, copy.fileOffset - position);
    }
    buffers.emplace_back(pinned + copy.offset, copy.size);
    position = copy.fileOffset + copy.size;
  }
  const auto numRead = file.preadv(start, buffers);
  VELOX_CHECK_EQ(numRead, position - start, "Short read of Nimble stripe");
  for (auto i : overlapping) {
    const auto& copy = copies[i];
    file.pread(copy.fileOffset, copy.size, pinned + copy.offset);
  }
}

// Zeros the padding after each stream in 'pinned'.
void zeroPadding(const std::vector<StreamCopy>& copies, char* pinned) {
  for (const auto& copy : copies) {
    const auto slotSize = bits::roundUp(
        copy.size + NimbleStripe::kStreamPadding, sizeof(int64_t));
    memset(pinned + copy.offset + copy.size, 0, slotSize - copy.size);
  }
}

// Makes the NimbleStripe of 'copies' in 'pinned'. All its streams go to the
// device in one transfer.
std::unique_ptr<NimbleStripe> makeStripe(
    int32_t numRows,
    WaveBufferPtr pinned,
    int64_t pinnedSize,
    const std::vector<StreamCopy>& copies) {
  auto result = std::make_unique<NimbleStripe>();
  result->numRows = numRows;
  if (pinnedSize == 0) {
    return result;
  }
  auto* data = pinned->as<char>();
  Staging stripeStaging(
      data, static_cast<int32_t>(pinnedSize), common::Region{});
  stripeStaging.pinned = true;
  auto stripeBuffers = std::make_shared<StagedBuffers>();
  stripeBuffers->add(stripeStaging);
  for (const auto& copy : copies) {
    result->streams[copy.streamId] = NimbleStreamBytes{
        .data = std::string_view(data + copy.offset, copy.size),
        .pinned = true,
        .stripeBuffers = stripeBuffers,
        .stripeOffset = copy.offset};
  }
  result->pinned = std::move(pinned);
  return result;
}
} // namespace

folly::Future<std::unique_ptr<NimbleStripe>> NimbleSplitReader::readStripe(
    uint32_t stripe) {
  const auto& tablet = readerBase_->tablet();
  const auto& ids = streamIds();
  const auto stripeIdentifier = tablet.stripeIdentifier(stripe);
  std::vector<nimble::TabletReader::StreamMetadata> locations(ids.size());
  tablet.streamLocations(stripeIdentifier, ids, locations);
  const auto stripeOffset = tablet.stripeOffset(stripe);
  // Without a cache, the streams are read from the file directly to pinned
  // memory. Otherwise they are read through a BufferedInput of the stripe.
  const bool direct = fileInfo_.cache == nullptr && fileInfo_.file != nullptr;
  std::shared_ptr<dwio::common::BufferedInput> input;
  if (!direct) {
    input = readerBase_->input().clone();
    VELOX_CHECK_NOT_NULL(input);
  }
  // Each stream is followed by padding and starts at a multiple of 8 bytes in
  // the pinned buffer.
  std::vector<StreamCopy> copies;
  int64_t pinnedSize = 0;
  for (auto i = 0; i < ids.size(); ++i) {
    if (locations[i].size == 0) {
      continue;
    }
    const uint64_t fileOffset = stripeOffset + locations[i].offset;
    std::unique_ptr<dwio::common::SeekableInputStream> stream;
    if (!direct) {
      dwio::common::StreamIdentifier sid(static_cast<int32_t>(ids[i]));
      stream = input->enqueue({fileOffset, locations[i].size}, &sid);
    }
    copies.push_back(
        {ids[i],
         std::move(stream),
         pinnedSize,
         static_cast<int32_t>(locations[i].size),
         fileOffset});
    pinnedSize += static_cast<int64_t>(bits::roundUp(
        locations[i].size + NimbleStripe::kStreamPadding, sizeof(int64_t)));
  }
  const auto numRows = static_cast<int32_t>(tablet.stripeRowCount(stripe));
  auto load = [input = std::move(input),
               file = direct ? fileInfo_.file : nullptr,
               copies = std::move(copies),
               pinnedSize,
               numRows = numRows]() mutable {
    if (pinnedSize == 0) {
      return makeStripe(numRows, nullptr, 0, copies);
    }
    auto pinned = getTransferArena().allocate<char>(pinnedSize);
    if (file != nullptr) {
      readStreamsDirect(*file, copies, pinned->as<char>());
      zeroPadding(copies, pinned->as<char>());
    } else {
      input->load(dwio::common::LogType::STREAM);
      copyStreams(copies, pinned->as<char>());
    }
    return makeStripe(numRows, std::move(pinned), pinnedSize, copies);
  };
  if (params_.executor == nullptr) {
    return folly::makeFutureWith(std::move(load));
  }
  return folly::via(params_.executor, std::move(load));
}

void NimbleSplitReader::prepareSplit(
    std::shared_ptr<common::MetadataFilter> /*metadataFilter*/,
    dwio::common::RuntimeStats& /*runtimeStats*/) {
  if (!stripes_.empty()) {
    prefetchStripe(0);
  }
}

void NimbleSplitReader::prefetchStripe(int32_t index) {
  VELOX_CHECK(!prefetch_.valid());
  prefetchIndex_ = index;
  prefetch_ = readStripe(stripes_[index]).thenValue([](auto stripe) {
    return Prefetch{std::shared_ptr<NimbleStripe>(std::move(stripe)), nullptr};
  });
  if (hasDriver()) {
    bindAhead();
  }
}

void NimbleSplitReader::driverSet() {
  // A preloaded split reads its first stripe before it knows its driver.
  if (prefetch_.valid()) {
    bindAhead();
  }
}

void NimbleSplitReader::bindAhead() {
  ensureTree();
  auto bind = [this, binding = newBinding()](Prefetch prefetch) mutable {
    if (!prefetch.binding) {
      bindTo(*binding, prefetch.stripe);
      prefetch.binding = std::move(binding);
    }
    return prefetch;
  };
  if (params_.executor) {
    prefetch_ =
        std::move(prefetch_).via(params_.executor).thenValue(std::move(bind));
  } else {
    prefetch_ = std::move(prefetch_).thenValue(std::move(bind));
  }
}

void NimbleSplitReader::bindTo(
    StripeBinding& binding,
    const std::shared_ptr<NimbleStripe>& stripe) {
  NimbleFormatParams formatParams(*pool_, readerStats_, *stripe);
  binding.bind(formatParams, stripe);
}

std::string NimbleSplitReader::treeKey() {
  // The tree depends on the streams the scan reads and on the file schema.
  const auto& ids = streamIds();
  std::string key(
      reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint32_t));
  const size_t typeHash = readerBase_->fileSchemaWithId()->type()->hash();
  key.append(reinterpret_cast<const char*>(&typeHash), sizeof(typeHash));
  return key;
}

std::shared_ptr<const ReaderTree> NimbleSplitReader::makeTree() {
  NimbleFormatParams formatParams(*pool_, readerStats_);
  std::vector<std::unique_ptr<Subfield::PathElement>> path;
  auto root = NimbleFormatReader::build(
      params_.readerOutputType,
      readerBase_->fileSchemaWithId(),
      readerBase_->nimbleSchema().get(),
      formatParams,
      *params_.scanSpec,
      path,
      *defines_,
      true);
  return std::make_shared<const ReaderTree>(
      checkedPointerCast<StructColumnReader>(std::move(root)),
      formatParams.releaseSlots(),
      params_.scanSpec);
}

std::shared_ptr<StripeBinding> NimbleSplitReader::bindStripe(
    int32_t index,
    int32_t& numRows) {
  Prefetch prefetch;
  if (prefetch_.valid() && prefetchIndex_ == index) {
    prefetch = std::move(prefetch_).get();
  } else {
    prefetch.stripe = readStripe(stripes_[index]).get();
  }
  VELOX_CHECK_NOT_NULL(prefetch.stripe);
  numRows = prefetch.stripe->numRows;
  if (!prefetch.binding) {
    prefetch.binding = newBinding();
    VELOX_CHECK_NOT_NULL(prefetch.binding);
    bindTo(*prefetch.binding, prefetch.stripe);
  }
  return std::move(prefetch.binding);
}

namespace {

class NimbleReadStream : public ReadStream {
 public:
  using ReadStream::ReadStream;

  bool countBytesToDevice() const override {
    return false;
  }
};

} // namespace

std::unique_ptr<ReadStream> NimbleSplitReader::makeReadStream(
    std::shared_ptr<StripeBinding> binding,
    WaveStream& waveStream) {
  return std::make_unique<NimbleReadStream>(
      std::move(binding), waveStream, params_.ioStatistics.get(), fileInfo_);
}

namespace {

class NimbleSplitReaderFactory : public WaveSplitReaderFactory {
 public:
  std::shared_ptr<WaveSplitReader> create(
      const std::shared_ptr<connector::ConnectorSplit>& split,
      const SplitReaderParams& params,
      const DefinesMap* defines) override {
    auto* hiveSplit =
        dynamic_cast<connector::hive::HiveConnectorSplit*>(split.get());
    if (!hiveSplit ||
        hiveSplit->fileFormat != dwio::common::FileFormat::NIMBLE) {
      return nullptr;
    }
    return std::make_shared<NimbleSplitReader>(split, params, defines);
  }
};

} // namespace

// static
void NimbleSplitReader::registerFactory() {
  static bool registered = false;
  if (registered) {
    return;
  }
  registered = true;
  WaveSplitReader::registerFactory(
      std::make_unique<NimbleSplitReaderFactory>());
}

} // namespace facebook::velox::wave
