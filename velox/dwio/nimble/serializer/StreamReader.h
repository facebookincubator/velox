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

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <folly/Executor.h>
#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>
#include <folly/coro/Task.h>
#include "velox/buffer/Buffer.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/RowRange.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/common/Encoding.h"
#include "velox/dwio/nimble/encodings/views/DecodedStringBuffers.h"
#include "velox/dwio/nimble/reader/Decoder.h"
#include "velox/dwio/nimble/reader/FieldReader.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::nimble {

class EncodingView;
class FieldReader;
class FieldReaderFactory;
class SharedDictionaryAlphabet;
class Type;

/// Decodes selected rows from the streams of one projected Nimble type through
/// FieldReader. Scalar leaves use Decoder's random-access EncodingView path.
/// Requires an EncodingView for the encoding of every chunk.
class StreamReader {
 public:
  /// Maps the index of a stream in the layout of co_read() and setStreams() to
  /// the alphabet of its shared dictionary. The index, not a descriptor
  /// offset, names the stream, because a projected type numbers its streams
  /// apart from the file it was projected from.
  using SharedDictionaryAlphabets = folly::
      F14FastMap<uint32_t, std::shared_ptr<const SharedDictionaryAlphabet>>;

  /// Configures how the reader decodes the fields of a stripe.
  struct Options {
    /// Runs the tasks that decode child fields in parallel. Null decodes
    /// serially. Must outlive the reader.
    folly::Executor* decodeExecutor{nullptr};

    /// Maximum parallel decode tasks across the field reader tree. Zero or one
    /// decodes serially.
    uint32_t maxDecodeParallelism{0};

    /// Minimum nested scalar streams per planned decode task, so that each
    /// task has enough work to amortize scheduling it.
    uint32_t minStreamsPerDecodeTask{1};

    /// Names the top-level FlatMap columns of the projected schema, which must
    /// then be a Row, that the reader returns as structs instead of maps. The
    /// names are those of requestedType when it is set. A struct has one field
    /// per key that the schema gives its column, in the schema's key order,
    /// typed as the map's values. A field is null in a row that lacks its key.
    /// For example, a column "features" whose keys in the schema are "a" and
    /// "b" reads as ROW(a, b), and the map {"b": 2} reads as {a: null, b: 2}.
    folly::F14FastSet<std::string> readFlatMapFieldAsStruct{};

    /// Keeps the buffers that the strings of each stream decode into from one
    /// binding to the next, so that the strings of the next stripe go on in
    /// the last buffer instead of a new one of 32 KB, and the buffers keep
    /// growing to 1 MB across stripes instead of starting over in each. Suits
    /// a scan, whose stripes decode many strings each. Between bindings the
    /// reader then holds the last buffer of each stream of strings, up to
    /// 1 MB, and the outputs of consecutive stripes can share a buffer, which
    /// keeps the strings of both alive. Off, each binding starts over and the
    /// reader holds no buffer between bindings, which suits a reader that
    /// waits between point lookups.
    bool keepDecodedStringBuffersAcrossStripes{false};

    /// Reuses the key nodes of FlatMap readers across stripes, for keys whose
    /// streams keep their decoders, instead of building them for each stripe
    /// with another stream presence pattern. stats() counts the reused nodes.
    /// See FieldReaderParams::reuseFlatMapKeyNodes.
    bool reuseFlatMapKeyNodes{true};

    /// Velox type of the rows that the reader returns, instead of the type
    /// that the projected schema converts to. The schema must then be a Row,
    /// and the type a ROW with one child per column, matched by position. The
    /// reader names the columns as the type does, which can differ from the
    /// schema. A column reads as the logical type of its child, such as DATE
    /// over Int32 values or a DECIMAL of up to 18 digits over Int64 values. A
    /// child can also widen its column: integers to a larger integer type,
    /// such as Int32 to BIGINT, and Float to DOUBLE. Any other scalar type
    /// fails, including a DECIMAL of more than 18 digits. A FlatMap column
    /// that readFlatMapFieldAsStruct names keeps its MAP type here, and
    /// outputType() types it as a struct.
    velox::TypePtr requestedType{};

    /// Returns true when the reader can decode child fields in parallel.
    bool parallelDecodeEnabled() const {
      return decodeExecutor != nullptr && maxDecodeParallelism > 1;
    }
  };

  /// Binds the projected schema and initializes its reusable reader metadata.
  /// Decodes child fields as 'options' configure.
  StreamReader(
      std::shared_ptr<const Type> type,
      velox::memory::MemoryPool* pool,
      Options options);

  ~StreamReader();

  /// Returns the Velox type of the rows that the reader returns:
  /// Options::requestedType, or that of the projected schema when it is null,
  /// with each column that Options::readFlatMapFieldAsStruct names typed as a
  /// ROW of its keys.
  const velox::TypePtr& outputType() const {
    return outputType_;
  }

  /// Decodes source ranges contiguously starting at `outputOffset`.
  /// Source ranges must be non-empty, ordered by `startRow`, and disjoint.
  /// `streams` must follow the projected schema's serialization traversal
  /// order. A present stream can hold several chunks. `options` configure the
  /// encodings of the chunks as in setStreams(). Binds no shared dictionary
  /// alphabets: read streams encoded with them through setStreams().
  /// String outputs retain backing buffers across calls so values written by
  /// earlier calls remain valid until the assembled output is released.
  /// Inputs and output must remain valid until the returned task completes.
  folly::coro::Task<void> co_read(
      std::span<const std::string_view> streams,
      std::span<const RowRange> ranges,
      velox::vector_size_t outputOffset,
      const Encoding::Options& options,
      velox::VectorPtr& output);

  /// Decodes source ranges of the stripe bound by setStreams() contiguously
  /// starting at `outputOffset`, without rebinding it. Ranges, output and
  /// lifetime requirements match the overload above.
  folly::coro::Task<void> co_read(
      std::span<const RowRange> ranges,
      velox::vector_size_t outputOffset,
      velox::VectorPtr& output);

  /// Decodes source ranges of the stripe bound by setStreams() into the rows
  /// of `output` that `outputRanges` place them at, without rebinding it.
  /// Source ranges must be non-empty, ordered by `startRow`, and disjoint.
  /// `outputRanges` holds one range per source range, in the same order. Range
  /// i places the rows of source range i: its `count` is their number, and its
  /// `sourceIndex` the number of rows of the source ranges before it. Its
  /// `targetIndex` is the output row of the first of them. Targets can be in
  /// any order, such as descending, but must lie in `output` and must not
  /// overlap. To place the rows of one source range apart, split the range.
  /// For example, source ranges [0, 2) and [5, 6) go to output rows 4, 5 and 1
  /// with output ranges {0, 4, 2} and {2, 1, 1}, as {sourceIndex, targetIndex,
  /// count}. The other rows of `output` keep their values. `output` must be of
  /// outputType(). String outputs retain backing buffers as with the overloads
  /// above. Inputs and output must remain valid until the returned task
  /// completes.
  folly::coro::Task<void> co_read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output);

  /// Decodes as the co_read() above does, and returns once `output` holds the
  /// rows. Requires a reader that decodes serially, without
  /// Options::parallelDecodeEnabled(), so that the read runs to completion on
  /// the calling thread instead of waiting for decode tasks on an executor.
  void read(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output);

  /// Binds one stripe's already-loaded streams for decoding. `streams` must
  /// follow the same layout as in co_read(). The stream storage must outlive
  /// this binding.
  ///
  /// `streamBufferHolders` holds the bytes of the streams: it is empty, or has
  /// one buffer per stream, aligned with `streams`, null for a stream without
  /// one. Streams can share a buffer, which must hold all of each stream. The
  /// reader keeps the buffers of the streams of strings until the binding
  /// ends. A read of strings that covers at least a quarter of the rows of the
  /// chunks it spans keeps the values that lie in its stream's buffer, or in
  /// the buffers that the encodings' views decompress or decode them into, by
  /// holding the buffers in the output instead of copying the values (see
  /// EncodingViewDecoder). Without a buffer, the values that lie in the
  /// stream are copied.
  ///
  /// `alphabets` maps the index in `streams` of each stream encoded with a
  /// shared dictionary to its alphabet. A file or external dictionary is the
  /// same in every stripe of a file, while a stripe dictionary differs from
  /// stripe to stripe, so each binding passes its own.
  /// `options.sharedDictionaryAlphabet` must be null when `alphabets` is not
  /// empty. The views of the chunks keep the alphabets they use, so the map
  /// need not outlive this call.
  ///
  /// `options` configure the encodings of the chunks of this binding only, so
  /// each stripe can decode with options of its own. The decoders and the
  /// views of their encodings take scratch buffers from `options.bufferPool`
  /// when it is not null. A view outlives its binding, so that the next
  /// binding of its stream rebinds it to the chunk at its position when the
  /// chunk has the same encoding and data type (EncodingView::rebind())
  /// instead of creating a view. The views keep the scratch buffers that they
  /// reuse and return them to the pool of their last binding when they are
  /// destroyed, so the pool must outlive the reader, and must not serve
  /// another thread while a stripe is bound. The views of the chunks of each
  /// stream of strings, cached or not, decode strings into buffers that they
  /// share, which the reader keeps for each stream and starts over at each
  /// binding, unless Options::keepDecodedStringBuffersAcrossStripes is set, so
  /// that a read of a stream holds a few buffers instead of at least one for
  /// each chunk. A dense read of FSST strings, such as a scan, decodes its rows
  /// straight into them, and holds just the buffers of its rows.
  /// `options.decodedStringBuffers` must be null.
  void setStreams(
      std::span<const std::string_view> streams,
      std::span<const velox::BufferPtr> streamBufferHolders,
      const SharedDictionaryAlphabets& alphabets,
      const Encoding::Options& options);

  /// Returns whether the stream at each index, in the layout of setStreams(),
  /// holds strings: the values of a String or Binary scalar. setStreams()
  /// keeps the buffers of these streams only, so a caller need not create
  /// buffers for the others.
  const std::vector<bool>& stringStreams() const {
    return stringStreams_;
  }

  /// Decodes the next rows from the currently bound stripe asynchronously.
  /// Reuses uniquely owned vectors. Supplied output must match outputType();
  /// reset incompatible output before calling.
  /// `output` must remain valid until the returned task completes.
  folly::coro::Task<void> co_next(uint32_t numRows, velox::VectorPtr& output);

  /// Advances within the currently bound stripe asynchronously without
  /// materializing rows.
  folly::coro::Task<void> co_skip(uint32_t numRows);

  /// Releases the currently bound stripe. The cached reader stays for the next
  /// stripe, and so do the views of the chunks, which read the bytes of the
  /// stripe no more, for the next binding to rebind, and, with
  /// Options::keepDecodedStringBuffersAcrossStripes, the buffers that strings
  /// decode into.
  void reset();

  /// Returns the counters of the field readers of this reader, across the
  /// stripes that it read.
  const FieldReader::Stats& stats() const {
    return stats_;
  }

 private:
  // Keeps the decoders of the present streams together with the FieldReader
  // tree built over them for one stream-presence pattern. Binding another
  // stripe with the same pattern replaces the decoders' views and keeps the
  // tree. Another pattern rebuilds the tree, and keeps the decoder of each
  // stream that the stripe lacks for when the stream returns.
  struct CachedReader;

  // Initializes the schema-derived reader factory and stream offsets.
  void init();

  // Binds one stripe's streams with 'options' and 'alphabets',
  // reusing the cached reader for their stream-presence pattern when there is
  // one. Requires one stream per projected stream. 'streamBufferHolders' is
  // empty, or has one buffer or null per stream, as in setStreams(). Keeps
  // those of the streams of strings in streamBufferHolders_ until the binding
  // ends.
  void prepareRead(
      std::span<const std::string_view> streams,
      std::span<const velox::BufferPtr> streamBufferHolders,
      const SharedDictionaryAlphabets& alphabets,
      const Encoding::Options& options);

  // Splits 'stream', the stream at 'streamIndex' in the layout of co_read(),
  // into the encodings of its chunks, in stream order, and stores them in
  // loadedChunks_. Decompresses the encodings of compressed chunks into
  // buffers that stay alive until the next reset(). For a stream of strings,
  // also stores the buffer that holds each chunk in loadedChunkBufferHolders_:
  // the stream's buffer in streamBufferHolders_, or null, for an uncompressed
  // chunk, and its decompressed bytes for a compressed chunk.
  void loadChunks(std::string_view stream, size_t streamIndex);

  // Rebuilds the FieldReader tree over one stripe's streams in the cached
  // reader. Rebinds the decoders of the present streams, creating those of
  // streams that it has not seen, and keeps the decoders of absent streams
  // for when the streams return.
  void rebuildReader(
      std::span<const std::string_view> streams,
      const SharedDictionaryAlphabets& alphabets);

  // Loads the chunks of 'stream', the stream at 'streamIndex' in the layout of
  // co_read(), and runs 'bindDecoder' to bind a decoder to them. Meanwhile
  // options_ carries the stream's alphabet in 'alphabets' if it has one, so
  // the views that the decoder creates read SharedDictionary chunks with it.
  // The views keep the alphabet, and options_ drops it on return, so nothing
  // refers to the map after this call. Meanwhile options_ also points to the
  // stream's buffers from ensureDecodedStringBuffers(), if any, which the
  // views of the stream's chunks share.
  void bindStream(
      std::string_view stream,
      size_t streamIndex,
      const SharedDictionaryAlphabets& alphabets,
      const std::function<void()>& bindDecoder);

  // Returns the view of the encoding of one chunk for the decoders, with
  // options_ and 'inputStringBuffer', the buffer that holds the chunk or null,
  // as what its Encoding::Options::inputStringBuffer points to: 'view', the
  // view of a chunk of an earlier binding of the stream, rebound to the
  // encoding when it rebinds, or else a new view. The reader keeps the buffer
  // until the binding ends.
  std::unique_ptr<EncodingView> makeEncodingView(
      std::string_view encoding,
      velox::Buffer* inputStringBuffer,
      std::unique_ptr<EncodingView> view);

  // Returns the buffers that the views of the chunks in loadedChunks_, those
  // of the stream of strings at 'streamIndex', share to decode strings into,
  // cached or not. Creates them at the first binding of the stream and reuses
  // them after.
  DecodedStringBuffers* ensureDecodedStringBuffers(size_t streamIndex);

  // Returns true when a stripe is bound to the cached reader.
  bool hasBoundStreams() const {
    return streamsBound_;
  }

  // Returns the cached reader of the bound stripe. Fails when no stripe is
  // bound.
  CachedReader& reader() const;

  // Decodes selected rows through the configured reader tree asynchronously.
  folly::coro::Task<void> co_decodeRows(
      std::span<const RowRange> sourceRanges,
      std::span<const velox::BaseVector::CopyRange> outputRanges,
      velox::VectorPtr& output);

  // Projected schema shared by every stream set decoded by this instance.
  const std::shared_ptr<const Type> type_;

  // Owns all buffers allocated while decoding.
  velox::memory::MemoryPool* const pool_;

  // Configures the parallel decoding of child fields.
  const Options readerOptions_;

  // Configures the encodings of the bound stripe. Each binding sets it, and the
  // decoders read it when they create the views of the chunks of the binding.
  Encoding::Options options_;

  // Descriptor offsets corresponding positionally to input projection streams.
  std::vector<uint32_t> inputOffsets_;

  // See stats(). Declared before readerFactory_, whose factories update it.
  FieldReader::Stats stats_;

  // Builds a FieldReader tree for each stream binding.
  std::unique_ptr<FieldReaderFactory> readerFactory_;

  // Velox type of the rows that readerFactory_ decodes, used when allocating
  // each result. Set by init().
  velox::TypePtr outputType_;

  // Holds the buffers that the views of the chunks of each stream of strings
  // decode strings into, in the layout of co_read(), or null for a stream
  // that has bound no strings. ensureDecodedStringBuffers() creates them, and
  // reset() clears them for the next stripe unless readerOptions_ keeps them
  // across stripes. Declared before cachedReader_, so that they outlive the
  // views that point to them.
  std::vector<std::unique_ptr<DecodedStringBuffers>> decodedStringBuffers_;

  // The indices of the streams whose entry of decodedStringBuffers_ is set, so
  // that reset() clears those without visiting every stream.
  std::vector<size_t> stringBufferStreams_;

  // Whether the stream at each index, in the layout of co_read(), holds
  // strings, from the scalar kind of its descriptor in type_. Bindings of a
  // stream of other values, such as most of those of each point lookup, skip
  // the chunk buffer holders and the decoded string buffers.
  std::vector<bool> stringStreams_;

  // Keeps the buffers that setStreams() got for the streams of strings of the
  // bound stripe alive until reset(), because the views of their chunks point
  // to them. Null for a stream of other values, whose views never do. Empty
  // when setStreams() got none. Declared before cachedReader_, so that they
  // outlive the views that point to them.
  std::vector<velox::BufferPtr> streamBufferHolders_;

  // Keeps the decompressed bytes of compressed chunks alive until reset(),
  // because the decoders' views point into them. Buffers from every stream of
  // the bound stripe accumulate in load order. Nothing looks them up, so the
  // order has no meaning. Declared before cachedReader_, so that they outlive
  // the views that point into them.
  std::vector<velox::BufferPtr> decompressedChunks_;

  // Holds the reader of the most recently bound stream-presence pattern. A
  // stripe with the same pattern reuses it, and a stripe with any other pattern
  // rebuilds its tree in place.
  std::unique_ptr<CachedReader> cachedReader_;

  // Holds the presence key of cachedReader_. Bit i of a key is set when stream
  // i is present.
  Vector<uint8_t> cachedKey_;

  // Holds the encodings of the stream that loadChunks() split last, one per
  // chunk in stream order, for the decoder that binds them next, which creates
  // the view of each chunk from them whatever values the stream holds. Reused
  // across calls to avoid an allocation per stream. Owns no bytes: each view
  // points into the stream or into a buffer in decompressedChunks_.
  std::vector<std::string_view> loadedChunks_;

  // Holds the buffer that holds each of loadedChunks_, or null, for the
  // decoder that binds them next, when they hold strings: a buffer of
  // streamBufferHolders_ or decompressedChunks_. Empty for a stream of other
  // values.
  std::vector<velox::BufferPtr> loadedChunkBufferHolders_;

  // Set while a stripe is bound to cachedReader_.
  bool streamsBound_{false};
};

} // namespace facebook::nimble
