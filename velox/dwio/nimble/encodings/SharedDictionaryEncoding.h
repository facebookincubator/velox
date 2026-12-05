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

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/core.h>

#include "velox/buffer/Buffer.h"
#include "velox/common/Casts.h"
#include "velox/common/EnumDeclare.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/DataTypeDispatch.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/DictionaryEncoding.h"
#include "velox/dwio/nimble/encodings/NullableEncoding.h"
#include "velox/dwio/nimble/encodings/common/Encoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/common/EncodingType.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelection.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSizeEstimation.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"

namespace facebook::nimble {

/// Identifies where an alphabet is stored or resolved, and the dictionary id
/// namespace to use. The scope controls both dictionary lifetime and whether
/// the reader loads an in-stripe auxiliary stream, the file catalog, or an
/// external catalog.
enum class SharedDictionaryScope : uint8_t {
  /// Alphabet is stored as an auxiliary stream in the current stripe, and its
  /// dictionary id is local to that stripe.
  Stripe = 0,
  /// Alphabet is stored once in the file shared dictionary catalog, and its
  /// dictionary id is local to that file. Value 1 is reserved so unknown
  /// historical values remain invalid.
  File = 2,
  /// Alphabet is resolved from an external catalog, and its dictionary id is
  /// interpreted by the configured resolver.
  External = 3,
};

VELOX_DECLARE_ENUM_NAME(SharedDictionaryScope);

inline SharedDictionaryScope toSharedDictionaryScope(uint8_t value) {
  const auto scope = static_cast<SharedDictionaryScope>(value);
  switch (scope) {
    case SharedDictionaryScope::Stripe:
    case SharedDictionaryScope::File:
    case SharedDictionaryScope::External:
      return scope;
  }
  NIMBLE_UNSUPPORTED(
      "Unsupported shared dictionary scope {}.", static_cast<int>(value));
}

inline constexpr uint32_t kMaxSharedDictionarySize =
    std::numeric_limits<uint32_t>::max();

inline constexpr uint32_t kInvalidSharedDictionaryId =
    std::numeric_limits<uint32_t>::max();

namespace detail {

template <typename T>
class FixedEncodingSelectionPolicy final : public EncodingSelectionPolicy<T> {
 public:
  using physicalType = typename TypeTraits<T>::physicalType;

  explicit FixedEncodingSelectionPolicy(EncodingType encodingType)
      : encodingType_{encodingType} {}

  EncodingSelectionResult select(
      std::span<const physicalType> /* values */,
      const Statistics<physicalType>& /* statistics */,
      const Encoding::Options& /* options */) final {
    return {
        .encodingType = encodingType_,
        .encodingConfig = {},
        .estimatedSize = std::nullopt,
    };
  }

  EncodingSelectionResult selectNullable(
      std::span<const physicalType> /* values */,
      std::span<const bool> /* nulls */,
      const Statistics<physicalType>& /* statistics */,
      const Encoding::Options& /* options */) final {
    NIMBLE_UNREACHABLE(
        "Fixed encoding selection does not support nullable values.");
  }

 private:
  std::unique_ptr<EncodingSelectionPolicyBase> createImpl(
      EncodingType parentEncodingType,
      NestedEncodingIdentifier nestedEncodingIdentifier,
      DataType nestedDataType) final {
    auto nestedEncodingReadFactors =
        ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors();
    nestedEncodingReadFactors.erase(
        std::remove_if(
            nestedEncodingReadFactors.begin(),
            nestedEncodingReadFactors.end(),
            [parentEncodingType](const auto& entry) {
              return entry.first == parentEncodingType;
            }),
        nestedEncodingReadFactors.end());
    UNIQUE_PTR_FACTORY(
        nestedDataType,
        ManualEncodingSelectionPolicy,
        std::move(nestedEncodingReadFactors),
        std::nullopt,
        nestedEncodingIdentifier);
  }

  const EncodingType encodingType_;
};

/// Encodes a Dictionary root and pins nested alphabet and indices encodings
/// when they are supplied.
/// Slicing uses it to rebuild a local dictionary with the encodings the sliced
/// stream already used. Nested streams without a pinned encoding fall back to
/// manual selection minus the parent encoding.
template <typename T>
class PreservedDictionaryEncodingSelectionPolicy final
    : public EncodingSelectionPolicy<T> {
 public:
  using physicalType = typename TypeTraits<T>::physicalType;

  explicit PreservedDictionaryEncodingSelectionPolicy(
      std::optional<EncodingType> alphabetEncodingType = std::nullopt,
      std::optional<EncodingType> indicesEncodingType = std::nullopt)
      : alphabetEncodingType_{alphabetEncodingType},
        indicesEncodingType_{indicesEncodingType} {}

  EncodingSelectionResult select(
      std::span<const physicalType> /* values */,
      const Statistics<physicalType>& /* statistics */,
      const Encoding::Options& /* options */) final {
    return {
        .encodingType = EncodingType::Dictionary,
        .encodingConfig = {},
        .estimatedSize = std::nullopt,
    };
  }

  EncodingSelectionResult selectNullable(
      std::span<const physicalType> /* values */,
      std::span<const bool> /* nulls */,
      const Statistics<physicalType>& /* statistics */,
      const Encoding::Options& /* options */) final {
    NIMBLE_UNREACHABLE(
        "Preserved dictionary encoding selection does not support nullable "
        "values.");
  }

 private:
  std::unique_ptr<EncodingSelectionPolicyBase> createImpl(
      EncodingType parentEncodingType,
      NestedEncodingIdentifier nestedEncodingIdentifier,
      DataType nestedDataType) final {
    if (parentEncodingType == EncodingType::Dictionary &&
        nestedEncodingIdentifier == EncodingIdentifiers::Dictionary::Alphabet &&
        alphabetEncodingType_.has_value()) {
      UNIQUE_PTR_FACTORY(
          nestedDataType, FixedEncodingSelectionPolicy, *alphabetEncodingType_);
    }
    if (parentEncodingType == EncodingType::Dictionary &&
        nestedEncodingIdentifier == EncodingIdentifiers::Dictionary::Indices &&
        indicesEncodingType_.has_value()) {
      UNIQUE_PTR_FACTORY(
          nestedDataType, FixedEncodingSelectionPolicy, *indicesEncodingType_);
    }

    auto nestedEncodingReadFactors =
        ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors();
    nestedEncodingReadFactors.erase(
        std::remove_if(
            nestedEncodingReadFactors.begin(),
            nestedEncodingReadFactors.end(),
            [parentEncodingType](const auto& entry) {
              return entry.first == parentEncodingType;
            }),
        nestedEncodingReadFactors.end());
    UNIQUE_PTR_FACTORY(
        nestedDataType,
        ManualEncodingSelectionPolicy,
        std::move(nestedEncodingReadFactors),
        std::nullopt,
        nestedEncodingIdentifier);
  }

  const std::optional<EncodingType> alphabetEncodingType_;
  const std::optional<EncodingType> indicesEncodingType_;
};

} // namespace detail

/// Provides indexed access to one immutable shared dictionary alphabet.
///
/// An alphabet is always a Nimble encoded stream: writers serialize the
/// dictionary entries with encode(), and readers hand those same bytes to the
/// constructor. Encodings with an EncodingView are read by index straight from
/// the stream; the rest are decoded once into pool backed storage, so any
/// encoding can store an alphabet. Alphabets stay uncompressed either way,
/// because compression is invisible to supportsEncodingView() and would make
/// that choice unreliable.
class SharedDictionaryAlphabet {
 public:
  /// Creates an alphabet backed by bytes kept alive by encodedAlphabetOwner.
  static std::shared_ptr<const SharedDictionaryAlphabet> create(
      std::string_view encodedAlphabet,
      std::shared_ptr<const void> encodedAlphabetOwner,
      velox::memory::MemoryPool* pool);

  /// Serializes alphabet entries into the form the constructor accepts.
  ///
  /// candidateEncodings restricts the alphabet's own encoding; nested streams
  /// always choose from the default candidates. An empty list uses the
  /// default candidates except Dictionary, MainlyConstant and RLE, which
  /// cannot win on distinct entries.
  template <typename T>
  static std::string_view encode(
      std::span<const T> values,
      std::span<const EncodingType> candidateEncodings,
      Buffer& buffer,
      const Encoding::Options& options = {}) {
    return EncodingFactory::encode<T>(
        createEncodingPolicy<T>(candidateEncodings), values, buffer, options);
  }

  /// Returns the encoded size encode() would produce for values. Writers use
  /// this to size a dictionary before they commit to shared dictionary
  /// encoding. Throws when the selected encoding has no size model.
  template <typename T>
  static uint64_t estimateSize(
      std::span<const T> values,
      std::span<const EncodingType> candidateEncodings,
      const Encoding::Options& options) {
    using physicalType = typename TypeTraits<T>::physicalType;
    static_assert(sizeof(T) == sizeof(physicalType));
    const std::span<const physicalType> physicalValues{
        reinterpret_cast<const physicalType*>(values.data()), values.size()};
    const auto statistics = Statistics<physicalType>::create(physicalValues);
    auto policy = createEncodingPolicy<T>(candidateEncodings);
    const auto selection = policy->select(physicalValues, statistics, options);
    const auto estimate = selection.estimatedSize.has_value()
        ? selection.estimatedSize
        : detail::EncodingSizeEstimation<T>::estimateSize(
              *policy,
              selection.encodingType,
              physicalValues,
              statistics,
              options);
    NIMBLE_USER_CHECK(
        estimate.has_value(),
        "{} cannot size a shared dictionary alphabet of {} entries.",
        selection.encodingType,
        values.size());
    return estimate.value();
  }

  /// Returns the Nimble data type shared by all alphabet entries.
  DataType dataType() const {
    return dataType_;
  }

  /// Returns the number of entries the alphabet holds.
  uint32_t entryCount() const {
    return entryCount_;
  }

  /// Returns the Nimble encoding the serialized alphabet uses. Slicing reuses
  /// it so a rewritten local dictionary keeps the layout it came from.
  EncodingType encodingType() const {
    return encodingType_;
  }

  /// Returns the encoded alphabet stream passed to create().
  std::string_view encodedAlphabet() const {
    return encodedAlphabet_;
  }

  /// Returns the entry stored at index. T must match dataType().
  template <typename T>
  typename TypeTraits<T>::physicalType physicalValueAt(uint32_t index) const {
    checkEntryType<T>();
    checkEntryIndex(index);
    typename TypeTraits<T>::physicalType value;
    if (entryView_ != nullptr) {
      entryView_->readAt(index, &value);
      return value;
    }
    return decodedEntries<T>()[index];
  }

  /// Copies the entries selected by indices into output, which must have room
  /// for indices.size() values. T must match dataType().
  template <typename T>
  void materialize(
      std::span<const uint32_t> indices,
      typename TypeTraits<T>::physicalType* output) const {
    checkEntryType<T>();
    for (const auto index : indices) {
      checkEntryIndex(index);
    }
    if (entryView_ != nullptr) {
      entryView_->readAt(indices, output);
      return;
    }
    const auto entries = decodedEntries<T>();
    for (size_t i = 0; i < indices.size(); ++i) {
      output[i] = entries[indices[i]];
    }
  }

  /// Copies every entry into output in alphabet order. T must match dataType().
  template <typename T>
  void materializeAll(Vector<T>& output) const {
    checkEntryType<T>();
    output.resize(entryCount_);
    if (entryCount_ == 0) {
      return;
    }
    auto physicalOutput = EncodingPhysicalType<T>::asEncodingPhysicalTypeSpan(
        std::span<T>{output.data(), output.size()});
    if (entryView_ != nullptr) {
      entryView_->read(/*offset=*/0, entryCount_, physicalOutput.data());
      return;
    }
    const auto entries = decodedEntries<T>();
    std::copy(entries.begin(), entries.end(), physicalOutput.begin());
  }

  /// Reads the string entries selected by 'indices' into 'output', which must
  /// have room for indices.size() values. Passes to 'addStringBuffer', which
  /// must not be null, buffers that hold every non-empty entry it returns.
  /// The entries stay valid while those buffers live, also after the alphabet
  /// is gone, so a reader can keep them instead of copying them. The alphabet
  /// must hold strings.
  void readStrings(
      std::span<const uint32_t> indices,
      const std::function<void(velox::BufferPtr)>& addStringBuffer,
      std::string_view* output) const;

 private:
  SharedDictionaryAlphabet(
      std::string_view encoded,
      const Encoding::Options& options,
      velox::BufferPtr encodedAlphabetBuffer,
      std::shared_ptr<const void> encodedAlphabetOwner,
      velox::memory::MemoryPool* pool);

  void decodeEntries(Encoding& encoding, velox::memory::MemoryPool* pool) {
    NIMBLE_RETURN_BY_DATA_TYPE_OR(
        // The macro's default case handles Undefined.
        // @lint-ignore CLANGTIDY clang-diagnostic-switch-enum
        dataType_,
        T,
        (decodeEntriesTyped<T>(encoding, pool), void()),
        NIMBLE_UNSUPPORTED(
            "{} is not supported by shared dictionary alphabets.", dataType_));
  }

  template <typename T>
  void decodeEntriesTyped(Encoding& encoding, velox::memory::MemoryPool* pool) {
    entries_ =
        velox::AlignedBuffer::allocate<typename TypeTraits<T>::physicalType>(
            entryCount_, pool);
    encoding.materialize(entryCount_, entries_->asMutable<void>());
  }

  inline void checkEntryIndex(uint32_t index) const {
    NIMBLE_DCHECK_LT(
        index, entryCount_, "Shared dictionary index exceeds alphabet size.");
  }

  template <typename T>
  std::span<const typename TypeTraits<T>::physicalType> decodedEntries() const {
    NIMBLE_CHECK_NOT_NULL(entries_);
    return {entries_->as<typename TypeTraits<T>::physicalType>(), entryCount_};
  }

  template <typename T>
  static std::unique_ptr<EncodingSelectionPolicy<T>> createEncodingPolicy(
      std::span<const EncodingType> candidateEncodings) {
    // Compression is disabled because supportsEncodingView() only sees the
    // encoding type, so a compressed stream would be mistaken for one the
    // reader can index into.
    //
    // candidateEncodings restricts the alphabet's own encoding. Nested streams,
    // such as the lengths of a string alphabet, choose from every default
    // candidate instead of inheriting that restriction.
    const ManualEncodingSelectionPolicyFactory factory{
        encodingReadFactors(candidateEncodings),
        /*compressionOptions=*/std::nullopt,
        ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors()};
    auto policy = factory.createPolicy(TypeTraits<T>::dataType);
    return std::unique_ptr<EncodingSelectionPolicy<T>>(
        static_cast<EncodingSelectionPolicy<T>*>(policy.release()));
  }

  static std::vector<std::pair<EncodingType, float>> encodingReadFactors(
      std::span<const EncodingType> candidateEncodings) {
    if (candidateEncodings.empty()) {
      // Alphabet entries are distinct, so encodings that pay off only on
      // repeated values cannot win. Skipping them also skips the unique-value
      // statistics Dictionary and MainlyConstant would compute.
      auto readFactors =
          ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors();
      std::erase_if(readFactors, [](const auto& entry) {
        return entry.first == EncodingType::Dictionary ||
            entry.first == EncodingType::MainlyConstant ||
            entry.first == EncodingType::RLE;
      });
      return readFactors;
    }
    std::vector<std::pair<EncodingType, float>> readFactors;
    readFactors.reserve(candidateEncodings.size());
    for (const auto encodingType : candidateEncodings) {
      readFactors.emplace_back(encodingType, 1.0f);
    }
    return readFactors;
  }

  // Reading with the wrong T makes the view write its own physical type into a
  // buffer sized for T, so this guards memory safety rather than just
  // correctness. Every caller resolves the alphabet and checks its type once up
  // front, so this stays a debug assertion instead of a per-entry branch. The
  // view bounds checks the index itself.
  template <typename T>
  void checkEntryType() const {
    static_assert(
        !std::is_same_v<T, std::string>,
        "Use std::string_view for shared dictionary string alphabets.");
    NIMBLE_DCHECK_EQ(
        dataType(),
        TypeTraits<T>::dataType,
        "Shared dictionary alphabet has unexpected type.");
  }

  // Keeps borrowed encoded bytes alive when create() receives an owner.
  const std::shared_ptr<const void> encodedAlphabetOwner_;
  // Holds the encoded bytes for entryView_, whose options point to it. The view
  // passes it to the reads whose strings point into those bytes, which keeps
  // the bytes alive after the alphabet is gone. Declared before entryView_ so
  // that it outlives the view.
  const velox::BufferPtr encodedAlphabetBuffer_;
  const std::string_view encodedAlphabet_;
  const DataType dataType_;
  const EncodingType encodingType_;
  uint32_t entryCount_{0};

  // entryView_ and entries_ are mutually exclusive lookup modes. entryBuffers_
  // hold the bytes of the variable-width values in entries_, and readStrings()
  // passes them so that those values can outlive the alphabet.
  std::vector<velox::BufferPtr> entryBuffers_;
  // Entries decoded up front for encodings without a view.
  velox::BufferPtr entries_;
  // Reads entries straight from the encoded stream when the encoding supports
  // indexed access.
  const std::unique_ptr<EncodingView> entryView_;
};

/// Resolves external shared dictionaries referenced by a tablet.
class ExternalDictionaryResolver {
 public:
  virtual ~ExternalDictionaryResolver() = default;

  virtual std::shared_ptr<const SharedDictionaryAlphabet> resolve(
      uint32_t dictionaryId,
      DataType dataType) const = 0;
};

/// The layout for a shared dictionary encoding is an encoding prefix followed
/// by its children, the nested encodings. A row whose value the dictionary
/// holds stores an index into it. A row whose value the dictionary lacks, a
/// miss, stores the value itself, an exception. A dictionary misses values
/// when it is pruned to keep only some of a column's values. The children:
///   varint size + indices: a Uint32 encoding of one index per row in the
///                 dictionary. Size 0 when every row is a miss.
///   varint size + inDictionary: a Bool encoding of one flag per row, true
///                 for a row in the dictionary. Size 0 when no row is a miss.
///   exceptions:   the rest, an encoding of the stream's physical type (e.g.
///                 Uint32 for Int32) holding one value per miss. Empty when
///                 no row is a miss.
/// E.g. the Int32 rows [40, 5, 7, 40] against the dictionary [7, 40] store
/// indices [1, 0, 1], inDictionary [true, false, true, true] and exceptions
/// [5]. Without misses, the rows [40, 7] store only indices [1, 0]. The
/// value stream's catalog binding supplies the alphabet.
template <typename T>
class SharedDictionaryEncoding
    : public TypedEncoding<T, typename TypeTraits<T>::physicalType> {
 public:
  using physicalType = typename TypeTraits<T>::physicalType;

  SharedDictionaryEncoding(
      velox::memory::MemoryPool& pool,
      std::string_view data,
      std::function<void*(uint32_t)> stringBufferFactory,
      const Encoding::Options& options = {});

  ~SharedDictionaryEncoding() override {
    this->releaseBuffer(indicesBuffer_);
  }

  SharedDictionaryEncoding(const SharedDictionaryEncoding&) = delete;
  SharedDictionaryEncoding& operator=(const SharedDictionaryEncoding&) = delete;
  SharedDictionaryEncoding(SharedDictionaryEncoding&&) = delete;
  SharedDictionaryEncoding& operator=(SharedDictionaryEncoding&&) = delete;

  void reset() final;

  void skip(uint32_t rowCount) final;

  void materialize(uint32_t rowCount, void* buffer) final;

  template <typename V>
  void readWithVisitor(V& visitor, ReadWithVisitorParams& params);

  void materializeIndices(uint32_t rowCount, uint32_t* buffer) override {
    if (inDictionaryEncoding_ != nullptr) {
      NIMBLE_NOT_IMPLEMENTED(
          "Materializing the indices of a shared dictionary encoding with "
          "exceptions is not supported: an exception has no index.");
    }
    indicesEncoding_->materialize(rowCount, buffer);
  }

  bool dictionaryEnabled() const override {
    // TODO: Enable dictionary preservation after SharedDictionary implements
    // readIndicesWithVisitor().
    return false;
  }

  uint32_t dictionarySize() const override {
    return alphabet_->entryCount();
  }

  /// Encodes `values` in the layout the class comment describes, with the
  /// dictionary input of `selection.sharedDictionaryInput()`: the index of
  /// each value in the dictionary, and with misses, the in-dictionary flag of
  /// each value. The values the dictionary misses become the exceptions. E.g.
  /// the values [40, 5, 7, 40] against the dictionary [7, 40] pass indices
  /// [1, 0, 1] and inDictionary [true, false, true, true], and the exceptions
  /// are [5]. The children are encoded through `selection.encodeNested()`:
  /// Indices (Uint32), InDictionary (Bool) and Exceptions (the physical type).
  static std::string_view encode(
      EncodingSelection<physicalType>& selection,
      std::span<const physicalType> values,
      Buffer& buffer,
      const Encoding::Options& options = {});

  /// Encodes `values` as SharedDictionary with the writer's dictionary input,
  /// without selecting an encoding for this stream. `policy` selects the
  /// children's encodings: Indices (Uint32), InDictionary (Bool) and
  /// Exceptions (the physical type).
  ///
  /// Why this exists: some writers decide the encoding by configuration, not
  /// by encoding selection. E.g. the serde encodes every stream it was given a
  /// shared dictionary for as SharedDictionary, so it has nothing to select.
  static std::string_view encode(
      std::unique_ptr<EncodingSelectionPolicy<T>>&& policy,
      SharedDictionaryEncodingInput input,
      std::span<const T> values,
      Buffer& buffer,
      const Encoding::Options& options = {});

  static std::string_view encodeNullable(
      EncodingSelection<physicalType>&& selection,
      std::span<const physicalType> values,
      std::span<const bool> nulls,
      Buffer& buffer,
      const Encoding::Options& options = {});

  static std::string_view slice(
      std::string_view encoded,
      uint32_t offset,
      uint32_t length,
      Buffer& buffer,
      const Encoding::Options& options = {});

  std::string debugString(int offset) const final;

 protected:
  // Rebinds the children to those of 'data', which shares the alphabet of
  // the construction options. rebind() has already checked its prefix.
  bool rebindImpl(
      std::string_view data,
      const std::function<void*(uint32_t)>& stringBufferFactory) final;

 private:
  // Reads the children from 'data', rebinding each existing child of the
  // same encoding and data type and creating the others, and checks that
  // they fit together. Drops a child the stream omits. Throws when they do
  // not fit, which means the file is corrupted.
  void init(
      std::string_view data,
      const std::function<void*(uint32_t)>& stringBufferFactory);

  static std::string_view encodeMaterializedDictionarySlice(
      const SharedDictionaryAlphabet& alphabet,
      std::string_view encodedIndices,
      uint32_t offset,
      uint32_t length,
      Buffer& buffer,
      const Encoding::Options& options = {});

  static void materializeLocalDictionaryIndices(
      std::span<const uint32_t> sortedUniqueSharedIndices,
      std::span<const uint32_t> slicedSharedIndices,
      std::span<uint32_t> localIndices);

  uint32_t* ensureIndexBuffer(uint32_t numElements) {
    const auto bytes = numElements * sizeof(uint32_t);
    if (indicesBuffer_ == nullptr || indicesBuffer_->capacity() < bytes) {
      if (indicesBuffer_ != nullptr) {
        this->releaseBuffer(indicesBuffer_);
      }
      indicesBuffer_ = this->getBuffer(bytes);
    }
    return indicesBuffer_->asMutable<uint32_t>();
  }

  // Rows indicesEncoding_ holds: one per in-dictionary row.
  uint32_t indicesRowCount() const {
    return indicesEncoding_ == nullptr ? 0 : indicesEncoding_->rowCount();
  }

  // Reads the next 'numIndices' indices and writes the alphabet entries they
  // select to 'output'.
  void materializeDictionaryValues(uint32_t numIndices, physicalType* output);

  // Checks the indices of one read against the alphabet size, so corrupt
  // indices fail instead of reading past the alphabet.
  void checkIndices(std::span<const uint32_t> indices) const;

  // Reads the in-dictionary flags of the next 'rowCount' rows into
  // inDictionaryBuffer_ and reserves the index and exception rows they
  // consume. Returns how many of the rows are in the dictionary.
  uint32_t loadInDictionaryStream(uint32_t rowCount);

  std::shared_ptr<const SharedDictionaryAlphabet> alphabet_;
  // Null when every row is a miss.
  std::unique_ptr<Encoding> indicesEncoding_;
  // Flags the rows in the dictionary. Null when no row is a miss.
  std::unique_ptr<Encoding> inDictionaryEncoding_;
  // Holds the values of the misses. Null when no row is a miss.
  std::unique_ptr<Encoding> exceptionsEncoding_;
  velox::BufferPtr indicesBuffer_;
  Vector<bool> inDictionaryBuffer_;
  // The exceptions of one read, in row order.
  Vector<physicalType> exceptionsBuffer_;
  // Rows read from indicesEncoding_ and exceptionsEncoding_. Reads check
  // them against those encodings' row counts, so corrupt in-dictionary flags
  // fail instead of reading past either encoding.
  uint32_t indicesRowsRead_{0};
  uint32_t exceptionsRowsRead_{0};
};

template <typename T>
SharedDictionaryEncoding<T>::SharedDictionaryEncoding(
    velox::memory::MemoryPool& pool,
    std::string_view data,
    std::function<void*(uint32_t)> stringBufferFactory,
    const Encoding::Options& options)
    : TypedEncoding<T, physicalType>{pool, data, options},
      alphabet_{options.sharedDictionaryAlphabet},
      inDictionaryBuffer_{&pool},
      exceptionsBuffer_{&pool} {
  static_assert(isSharedDictionaryType<T>());
  NIMBLE_CHECK_NOT_NULL(
      alphabet_, "Shared dictionary encoding requires an alphabet.");
  NIMBLE_CHECK_EQ(
      alphabet_->dataType(),
      TypeTraits<T>::dataType,
      "Shared dictionary alphabet has unexpected type.");
  init(data, stringBufferFactory);
}

template <typename T>
bool SharedDictionaryEncoding<T>::rebindImpl(
    std::string_view data,
    const std::function<void*(uint32_t)>& stringBufferFactory) {
  init(data, stringBufferFactory);
  return true;
}

template <typename T>
void SharedDictionaryEncoding<T>::init(
    std::string_view data,
    const std::function<void*(uint32_t)>& stringBufferFactory) {
  // The children follow the prefix:
  //   varint indicesSize | indices
  //   varint inDictionarySize | inDictionary
  //   exceptions
  std::string_view body = data.substr(this->dataOffset());
  const auto indicesData = encoding::readLengthPrefixedBytes(body);
  const auto inDictionaryData = encoding::readLengthPrefixedBytes(body);
  // The exceptions run to the end of 'data'.
  const auto exceptionsData = body;
  NIMBLE_CHECK_FILE_EQ(
      inDictionaryData.empty(),
      exceptionsData.empty(),
      "Shared dictionary stores in-dictionary flags exactly when it stores "
      "exceptions.");

  // Rebinds 'child' to 'childData', or creates it when there is no child to
  // rebind, and checks its data type. Returns null when the stream omits the
  // child, e.g. the in-dictionary flags of a stream without misses.
  const auto initChild =
      [&](std::string_view childData,
          std::unique_ptr<Encoding> child,
          DataType dataType,
          std::string_view typeMismatchMessage) -> std::unique_ptr<Encoding> {
    if (childData.empty()) {
      return nullptr;
    }
    child = this->rebindChild(childData, stringBufferFactory, std::move(child));
    NIMBLE_CHECK_FILE_EQ(
        child->dataType(), dataType, "{}", typeMismatchMessage);
    return child;
  };
  indicesEncoding_ = initChild(
      indicesData,
      std::move(indicesEncoding_),
      DataType::Uint32,
      "Shared dictionary indices have unexpected type.");
  inDictionaryEncoding_ = initChild(
      inDictionaryData,
      std::move(inDictionaryEncoding_),
      DataType::Bool,
      "Shared dictionary in-dictionary flags have unexpected type.");
  exceptionsEncoding_ = initChild(
      exceptionsData,
      std::move(exceptionsEncoding_),
      TypeTraits<physicalType>::dataType,
      "Shared dictionary exceptions have unexpected type.");

  // Without exceptions, every row is in the dictionary, so the indices must be
  // stored.
  NIMBLE_CHECK_FILE(
      indicesEncoding_ != nullptr || exceptionsEncoding_ != nullptr,
      "Shared dictionary encoding is missing its indices.");
  if (inDictionaryEncoding_ != nullptr) {
    NIMBLE_CHECK_FILE_EQ(
        inDictionaryEncoding_->rowCount(),
        this->rowCount(),
        "Shared dictionary in-dictionary flag count differs from row count.");
  }
  const uint32_t numExceptions =
      exceptionsEncoding_ == nullptr ? 0 : exceptionsEncoding_->rowCount();
  NIMBLE_CHECK_FILE_EQ(
      uint64_t{indicesRowCount()} + numExceptions,
      this->rowCount(),
      "Shared dictionary index and exception counts differ from row count.");
  indicesRowsRead_ = 0;
  exceptionsRowsRead_ = 0;
}

template <typename T>
void SharedDictionaryEncoding<T>::reset() {
  if (indicesEncoding_ != nullptr) {
    indicesEncoding_->reset();
  }
  if (inDictionaryEncoding_ != nullptr) {
    inDictionaryEncoding_->reset();
    exceptionsEncoding_->reset();
  }
  indicesRowsRead_ = 0;
  exceptionsRowsRead_ = 0;
}

template <typename T>
uint32_t SharedDictionaryEncoding<T>::loadInDictionaryStream(
    uint32_t rowCount) {
  inDictionaryBuffer_.resize(rowCount);
  inDictionaryEncoding_->materialize(rowCount, inDictionaryBuffer_.data());
  const auto numInDictionary = static_cast<uint32_t>(
      std::count(inDictionaryBuffer_.begin(), inDictionaryBuffer_.end(), true));
  const auto numExceptions = rowCount - numInDictionary;

  // Checked before the nested reads: those trust their row counts.
  NIMBLE_CHECK_FILE_LE(
      uint64_t{indicesRowsRead_} + numInDictionary,
      indicesRowCount(),
      "Shared dictionary in-dictionary flags exceed the index count.");
  NIMBLE_CHECK_FILE_LE(
      uint64_t{exceptionsRowsRead_} + numExceptions,
      exceptionsEncoding_->rowCount(),
      "Shared dictionary in-dictionary flags exceed the exception count.");
  indicesRowsRead_ += numInDictionary;
  exceptionsRowsRead_ += numExceptions;
  return numInDictionary;
}

template <typename T>
void SharedDictionaryEncoding<T>::skip(uint32_t rowCount) {
  if (inDictionaryEncoding_ == nullptr) {
    indicesEncoding_->skip(rowCount);
    return;
  }
  const auto numInDictionary = loadInDictionaryStream(rowCount);
  const auto numExceptions = rowCount - numInDictionary;
  if (numInDictionary > 0) {
    indicesEncoding_->skip(numInDictionary);
  }
  if (numExceptions > 0) {
    exceptionsEncoding_->skip(numExceptions);
  }
}

template <typename T>
void SharedDictionaryEncoding<T>::checkIndices(
    std::span<const uint32_t> indices) const {
  if (indices.empty()) {
    return;
  }
  const auto maxIndex = *std::max_element(indices.begin(), indices.end());
  NIMBLE_CHECK_FILE_LT(
      maxIndex,
      alphabet_->entryCount(),
      "Shared dictionary index exceeds alphabet size.");
}

template <typename T>
void SharedDictionaryEncoding<T>::materializeDictionaryValues(
    uint32_t numIndices,
    physicalType* output) {
  auto* indices = ensureIndexBuffer(numIndices);
  indicesEncoding_->materialize(numIndices, indices);
  const std::span<const uint32_t> indicesSpan{indices, numIndices};
  checkIndices(indicesSpan);
  alphabet_->template materialize<T>(indicesSpan, output);
}

template <typename T>
void SharedDictionaryEncoding<T>::materialize(uint32_t rowCount, void* buffer) {
  auto* output = static_cast<physicalType*>(buffer);
  if (inDictionaryEncoding_ == nullptr) {
    materializeDictionaryValues(rowCount, output);
    return;
  }

  const auto numInDictionary = loadInDictionaryStream(rowCount);
  const auto numExceptions = rowCount - numInDictionary;
  const auto* inDictionary = inDictionaryBuffer_.data();

  // The first pass writes the dictionary values to their rows. It reads them
  // packed into the front of 'output', then moves each to its row, starting
  // from the last. A value's row is never before its packed position, so no
  // value is overwritten before it moves.
  if (numInDictionary > 0) {
    materializeDictionaryValues(numInDictionary, output);
    uint32_t numValuesLeft{numInDictionary};
    for (uint32_t row = rowCount; numValuesLeft > 0;) {
      --row;
      if (inDictionary[row]) {
        output[row] = output[--numValuesLeft];
      }
    }
  }

  // The second pass writes the exceptions to the other rows.
  if (numExceptions > 0) {
    exceptionsBuffer_.resize(numExceptions);
    // String exceptions point into buffers from the stringBufferFactory, which
    // outlive this read.
    exceptionsEncoding_->materialize(numExceptions, exceptionsBuffer_.data());
    uint32_t nextException{0};
    for (uint32_t row = 0; row < rowCount; ++row) {
      if (!inDictionary[row]) {
        output[row] = exceptionsBuffer_[nextException++];
      }
    }
  }
}

template <typename T>
template <typename V>
void SharedDictionaryEncoding<T>::readWithVisitor(
    V& visitor,
    ReadWithVisitorParams& params) {
  if (inDictionaryEncoding_ != nullptr) {
    // Rows interleave dictionary values and exceptions, so each row is
    // decoded on its own, as MainlyConstant does on its slow path.
    detail::readWithVisitorSlow(
        visitor,
        params,
        [&](auto numRows) { skip(numRows); },
        [&] {
          physicalType value;
          materialize(1, &value);
          return value;
        });
    return;
  }
  if constexpr (sizeof(T) < sizeof(uint32_t)) {
    // Nested index decoders may use the reader values buffer before the hook
    // copies indices out, so it must fit uint32_t indices rather than T values.
    visitor.reader().template ensureValuesCapacity<uint32_t>(
        visitor.numRows(), /*preserveValues=*/true);
  }
  const auto startRowIndex = visitor.rowIndex();
  const auto numIndices = visitor.numRows() - startRowIndex;
  auto* indices = ensureIndexBuffer(numIndices);
  velox::common::AlwaysTrue indicesFilter;
  detail::DictionaryIndicesHook indicesHook(indices, startRowIndex);
  auto indicesVisitor = DecoderVisitor<
      int32_t,
      velox::common::AlwaysTrue,
      velox::dwio::common::ExtractToHook<detail::DictionaryIndicesHook>,
      V::dense>(
      indicesFilter,
      &visitor.reader(),
      velox::RowSet(visitor.rows(), visitor.numRows()),
      velox::dwio::common::ExtractToHook<detail::DictionaryIndicesHook>(
          &indicesHook));
  indicesVisitor.setRowIndex(startRowIndex);
  callReadWithVisitor(*indicesEncoding_, indicesVisitor, params);
  detail::readWithVisitorSlow(visitor, params, nullptr, [&] {
    const auto index = indices[visitor.rowIndex() - startRowIndex];
    NIMBLE_CHECK_FILE_LT(
        index,
        alphabet_->entryCount(),
        "Shared dictionary index exceeds alphabet size.");
    return alphabet_->template physicalValueAt<T>(index);
  });
}

template <typename T>
std::string_view SharedDictionaryEncoding<T>::encode(
    EncodingSelection<physicalType>& selection,
    std::span<const physicalType> values,
    Buffer& buffer,
    const Encoding::Options& options) {
  static_assert(isSharedDictionaryType<T>());
  const auto& sharedDictionaryInput = selection.sharedDictionaryInput();
  NIMBLE_CHECK(
      sharedDictionaryInput.has_value(),
      "SharedDictionary encoding requires writer-provided dictionary "
      "indices.");
  const auto indices = sharedDictionaryInput->indices;
  const auto inDictionary = sharedDictionaryInput->inDictionary;
  NIMBLE_CHECK_LE(
      values.size(),
      kMaxSharedDictionarySize,
      "Shared dictionary row count exceeds maximum.");
  // The values the dictionary misses, in row order.
  Vector<physicalType> exceptions{&buffer.getMemoryPool()};
  if (inDictionary.empty()) {
    NIMBLE_CHECK_EQ(
        indices.size(),
        values.size(),
        "SharedDictionary index count differs from value count.");
  } else {
    NIMBLE_CHECK_EQ(
        inDictionary.size(),
        values.size(),
        "Shared dictionary in-dictionary flags must cover every row.");
    NIMBLE_CHECK_EQ(
        static_cast<size_t>(
            std::count(inDictionary.begin(), inDictionary.end(), true)),
        indices.size(),
        "Shared dictionary in-dictionary flags must match the index count.");
    for (size_t i = 0; i < values.size(); ++i) {
      if (!inDictionary[i]) {
        exceptions.push_back(values[i]);
      }
    }
    // The decoder expects flags exactly when there are exceptions.
    NIMBLE_CHECK_GT(
        exceptions.size(),
        0,
        "Shared dictionary in-dictionary flags must flag a miss.");
  }

  ScopedEncodingBuffer scopedBuffer{
      &buffer.getMemoryPool(), options.encodingBufferPool};
  // Indices are written unless every row is a miss, so a stream without
  // misses has them even when it has no rows.
  const auto encodedIndices = indices.empty() && !exceptions.empty()
      ? std::string_view{}
      : selection.template encodeNested<uint32_t>(
            EncodingIdentifiers::SharedDictionary::Indices,
            indices,
            scopedBuffer.get(),
            options);
  const auto encodedInDictionary = inDictionary.empty()
      ? std::string_view{}
      : selection.template encodeNested<bool>(
            EncodingIdentifiers::SharedDictionary::InDictionary,
            inDictionary,
            scopedBuffer.get(),
            options);
  const auto encodedExceptions = exceptions.empty()
      ? std::string_view{}
      : selection.template encodeNested<physicalType>(
            EncodingIdentifiers::SharedDictionary::Exceptions,
            std::span<const physicalType>{exceptions.data(), exceptions.size()},
            scopedBuffer.get(),
            options);
  NIMBLE_CHECK_LE(
      encodedIndices.size(),
      std::numeric_limits<uint32_t>::max(),
      "Shared dictionary index encoding exceeds maximum size.");
  NIMBLE_CHECK_LE(
      encodedInDictionary.size(),
      std::numeric_limits<uint32_t>::max(),
      "Shared dictionary in-dictionary encoding exceeds maximum size.");

  const auto encodedRowCount = static_cast<uint32_t>(values.size());
  const uint64_t encodingSize =
      uint64_t{Encoding::serializePrefixSize(
          encodedRowCount, options.useVarintRowCount)} +
      varint::varintSize(static_cast<uint32_t>(encodedIndices.size())) +
      encodedIndices.size() +
      varint::varintSize(static_cast<uint32_t>(encodedInDictionary.size())) +
      encodedInDictionary.size() + encodedExceptions.size();
  char* reserved = buffer.reserve(encodingSize);
  char* pos = reserved;
  Encoding::serializePrefix(
      EncodingType::SharedDictionary,
      TypeTraits<T>::dataType,
      encodedRowCount,
      options.useVarintRowCount,
      pos);
  encoding::writeVarintString(encodedIndices, pos);
  encoding::writeVarintString(encodedInDictionary, pos);
  encoding::writeBytes(encodedExceptions, pos);
  NIMBLE_CHECK_EQ(
      static_cast<uint64_t>(pos - reserved),
      encodingSize,
      "Encoding size mismatch.");
  return {reserved, encodingSize};
}

template <typename T>
std::string_view SharedDictionaryEncoding<T>::encode(
    std::unique_ptr<EncodingSelectionPolicy<T>>&& policy,
    SharedDictionaryEncodingInput input,
    std::span<const T> values,
    Buffer& buffer,
    const Encoding::Options& options) {
  // Shared dictionary types store their values unchanged in the physical type.
  const std::span<const physicalType> physicalValues{
      reinterpret_cast<const physicalType*>(values.data()), values.size()};
  // Statistics::create() only keeps the values; nothing is computed here.
  EncodingSelection<physicalType> selection{
      EncodingSelectionResult{
          .encodingType = EncodingType::SharedDictionary,
          .sharedDictionaryInput = input},
      Statistics<physicalType>::create(physicalValues),
      std::move(policy)};
  return encode(selection, physicalValues, buffer, options);
}

template <typename T>
std::string_view SharedDictionaryEncoding<T>::encodeNullable(
    EncodingSelection<physicalType>&& selection,
    std::span<const physicalType> values,
    std::span<const bool> nulls,
    Buffer& buffer,
    const Encoding::Options& options) {
  static_assert(isSharedDictionaryType<T>());

  auto nullsPolicy = selection.template createNestedPolicy<bool>(
      EncodingType::Nullable, EncodingIdentifiers::Nullable::Nulls);
  NIMBLE_CHECK_NOT_NULL(nullsPolicy);
  auto typedNullsPolicy = std::unique_ptr<EncodingSelectionPolicy<bool>>(
      static_cast<EncodingSelectionPolicy<bool>*>(nullsPolicy.release()));
  auto* pool = &buffer.getMemoryPool();
  ScopedEncodingBuffer scopedBuffer{pool, options.encodingBufferPool};
  const auto serializedValues = EncodingFactory::encode<T>(
      std::move(selection), values, scopedBuffer.get(), options);
  const auto serializedNulls = EncodingFactory::encode<bool>(
      std::move(typedNullsPolicy), nulls, scopedBuffer.get(), options);
  return NullableEncoding<T>::encodeNullable(
      static_cast<uint32_t>(nulls.size()),
      serializedValues,
      serializedNulls,
      buffer,
      options);
}

template <typename T>
std::string_view SharedDictionaryEncoding<T>::slice(
    std::string_view encoded,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  static_assert(isSharedDictionaryType<T>());
  EncodingPrefix::checkSliceRange(
      EncodingPrefix::readRowCount(encoded, options.useVarintRowCount),
      offset,
      length);

  NIMBLE_CHECK_NOT_NULL(
      options.sharedDictionaryAlphabet,
      "Shared dictionary slicing requires an alphabet.");
  std::string_view body = encoded.substr(
      EncodingPrefix::prefixSize(encoded, options.useVarintRowCount));
  const auto encodedIndices = encoding::readLengthPrefixedBytes(body);
  const auto encodedInDictionary = encoding::readLengthPrefixedBytes(body);
  if (!encodedInDictionary.empty()) {
    NIMBLE_NOT_IMPLEMENTED(
        "Slicing a shared dictionary encoding with exceptions is not "
        "supported yet.");
  }

  const auto alphabet = options.sharedDictionaryAlphabet;
  NIMBLE_CHECK_NOT_NULL(alphabet);
  NIMBLE_CHECK_EQ(
      alphabet->dataType(),
      TypeTraits<T>::dataType,
      "Shared dictionary alphabet has unexpected type.");

  return encodeMaterializedDictionarySlice(
      *alphabet, encodedIndices, offset, length, buffer, options);
}

template <typename T>
void SharedDictionaryEncoding<T>::materializeLocalDictionaryIndices(
    std::span<const uint32_t> sortedUniqueSharedIndices,
    std::span<const uint32_t> slicedSharedIndices,
    std::span<uint32_t> localIndices) {
  NIMBLE_DCHECK_GT(sortedUniqueSharedIndices.size(), 1);
  NIMBLE_DCHECK_EQ(localIndices.size(), slicedSharedIndices.size());

  for (size_t i{0}; i < slicedSharedIndices.size(); ++i) {
    const auto it = std::lower_bound(
        sortedUniqueSharedIndices.begin(),
        sortedUniqueSharedIndices.end(),
        slicedSharedIndices[i]);
    NIMBLE_CHECK(
        it != sortedUniqueSharedIndices.end() && *it == slicedSharedIndices[i],
        "Shared dictionary slice index missing from local dictionary.");
    localIndices[i] = static_cast<uint32_t>(
        std::distance(sortedUniqueSharedIndices.begin(), it));
  }
}

template <typename ValueType>
uint64_t getValueSize(const ValueType& value) {
  if constexpr (isStringType<ValueType>()) {
    return sizeof(uint32_t) + value.size();
  } else {
    return sizeof(ValueType);
  }
}

template <typename T>
std::string_view SharedDictionaryEncoding<T>::encodeMaterializedDictionarySlice(
    const SharedDictionaryAlphabet& alphabet,
    std::string_view encodedIndices,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  auto* pool = &buffer.getMemoryPool();
  ScopedEncodingBuffer scopedBuffer{pool, options.encodingBufferPool};
  ScopedVector<uint32_t> slicedIndices{length, pool, options.bufferPool};
  auto indicesEncoding = EncodingFactory{options}.create(
      *pool, encodedIndices, [&scopedBuffer](uint32_t size) -> void* {
        return scopedBuffer.get().reserve(size);
      });
  indicesEncoding->skip(offset);
  indicesEncoding->materialize(length, slicedIndices.data());

  ScopedVector<uint32_t> uniqueIndices{length, pool, options.bufferPool};
  std::copy(slicedIndices.begin(), slicedIndices.end(), uniqueIndices.begin());
  std::sort(uniqueIndices.begin(), uniqueIndices.end());
  uniqueIndices.resize(
      static_cast<uint64_t>(
          std::unique(uniqueIndices.begin(), uniqueIndices.end()) -
          uniqueIndices.begin()));

  ScopedVector<physicalType> values{
      uniqueIndices.size(), pool, options.bufferPool};
  alphabet.template materialize<T>(
      std::span<const uint32_t>{uniqueIndices.data(), uniqueIndices.size()},
      values.data());

  if (uniqueIndices.size() == 1) {
    const uint64_t encodingSize =
        EncodingPrefix::serializedSize(length, options.useVarintRowCount) +
        getValueSize(values[0]);
    char* reserved = buffer.reserve(encodingSize);
    char* writePos = reserved;
    EncodingPrefix::serialize(
        EncodingType::Constant,
        TypeTraits<T>::dataType,
        length,
        options.useVarintRowCount,
        writePos);
    encoding::write<physicalType>(values[0], writePos);
    NIMBLE_CHECK_EQ(
        static_cast<uint64_t>(writePos - reserved),
        encodingSize,
        "Encoding size mismatch.");
    return {reserved, encodingSize};
  }

  ScopedVector<uint32_t> localIndices{length, pool, options.bufferPool};
  materializeLocalDictionaryIndices(uniqueIndices, slicedIndices, localIndices);

  // TODO: When the slice references most of the shared alphabet, consider
  // preserving the shared dictionary form by slicing the shared alphabet or
  // carrying the full shared alphabet instead of rebuilding a local dictionary.
  auto policy =
      std::make_unique<detail::PreservedDictionaryEncodingSelectionPolicy<T>>(
          alphabet.encodingType(),
          EncodingPrefix::encodingType(encodedIndices));
  EncodingSelection<physicalType> selection{
      {.encodingType = EncodingType::Dictionary},
      Statistics<physicalType>::create(
          std::span<const physicalType>{values.data(), values.size()}),
      std::move(policy)};
  // TODO: Reuses the Dictionary nested-encoding identifiers. That is
  // unambiguous today because the shared-dictionary streams are already
  // distinguishable by their dictionary stream identifiers, but dedicated
  // EncodingIdentifiers::SharedDictionary entries would be more future proof.
  const auto serializedAlphabet = selection.template encodeNested<physicalType>(
      EncodingIdentifiers::Dictionary::Alphabet,
      std::span<const physicalType>{values.data(), values.size()},
      scopedBuffer.get(),
      options);
  const auto serializedIndices = selection.template encodeNested<uint32_t>(
      EncodingIdentifiers::Dictionary::Indices,
      std::span<const uint32_t>{localIndices.data(), localIndices.size()},
      scopedBuffer.get(),
      options);

  NIMBLE_CHECK_LE(
      serializedAlphabet.size(),
      std::numeric_limits<uint32_t>::max(),
      "Shared dictionary slice alphabet encoding exceeds maximum size.");
  const uint64_t encodingSize =
      EncodingPrefix::serializedSize(length, options.useVarintRowCount) +
      sizeof(uint32_t) + serializedAlphabet.size() + serializedIndices.size();
  char* reserved = buffer.reserve(encodingSize);
  char* writePos = reserved;
  EncodingPrefix::serialize(
      EncodingType::Dictionary,
      TypeTraits<T>::dataType,
      length,
      options.useVarintRowCount,
      writePos);
  encoding::writeUint32(
      static_cast<uint32_t>(serializedAlphabet.size()), writePos);
  encoding::writeBytes(serializedAlphabet, writePos);
  encoding::writeBytes(serializedIndices, writePos);
  NIMBLE_CHECK_EQ(
      static_cast<uint64_t>(writePos - reserved),
      encodingSize,
      "Encoding size mismatch.");
  return {reserved, encodingSize};
}

template <typename T>
std::string SharedDictionaryEncoding<T>::debugString(int offset) const {
  if (inDictionaryEncoding_ == nullptr) {
    return fmt::format(
        "{}\n{}entries={}\n{}indices child:\n{}",
        Encoding::debugString(offset),
        std::string(offset + 2, ' '),
        dictionarySize(),
        std::string(offset, ' '),
        indicesEncoding_->debugString(offset + 2));
  }
  return fmt::format(
      "{}\n{}entries={}\n{}inDictionary child:\n{}\n{}indices child:\n{}\n{}"
      "exceptions child:\n{}",
      Encoding::debugString(offset),
      std::string(offset + 2, ' '),
      dictionarySize(),
      std::string(offset, ' '),
      inDictionaryEncoding_->debugString(offset + 2),
      std::string(offset, ' '),
      indicesEncoding_ == nullptr ? std::string(offset + 2, ' ') + "none"
                                  : indicesEncoding_->debugString(offset + 2),
      std::string(offset, ' '),
      exceptionsEncoding_->debugString(offset + 2));
}

} // namespace facebook::nimble

template <>
struct fmt::formatter<facebook::nimble::SharedDictionaryScope>
    : fmt::formatter<std::string_view> {
  auto format(
      facebook::nimble::SharedDictionaryScope scope,
      format_context& ctx) const {
    switch (scope) {
      case facebook::nimble::SharedDictionaryScope::Stripe:
      case facebook::nimble::SharedDictionaryScope::File:
      case facebook::nimble::SharedDictionaryScope::External:
        return fmt::formatter<std::string_view>::format(
            facebook::nimble::SharedDictionaryScopeName::toName(scope), ctx);
    }
    return fmt::formatter<std::string_view>::format(
        fmt::format("Unknown({})", static_cast<int>(scope)), ctx);
  }
};
