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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <folly/Range.h>
#include <folly/container/F14Map.h>
#include <folly/synchronization/CallOnce.h>

#include "velox/common/time/CpuWallTimer.h"
#include "velox/dwio/nimble/index/IndexLookup.h"
#include "velox/dwio/nimble/index/VectorIndexConfig.h"
#include "velox/dwio/nimble/tablet/MetadataBuffer.h"

namespace faiss {
struct Index;
} // namespace faiss

namespace facebook::nimble {
class MetadataInput;
} // namespace facebook::nimble

namespace facebook::nimble::index {

class GpuVectorIndex;

/// Reads a FAISS-based vector similarity search index from a Nimble file.
///
/// The FAISS index is immutable after construction. Concurrent searches use
/// request-local parameters and synchronize FAISS global statistics when
/// necessary.
class VectorIndex {
 public:
  /// Defines index-specific search behavior.
  struct SearchOptions {
    enum class Kind {
      kIvf,
      kHnsw,
    };

    virtual ~SearchOptions() = default;

    virtual Kind kind() const = 0;
  };

  /// Configures IVF-specific search behavior.
  struct IvfSearchOptions final : SearchOptions {
    explicit IvfSearchOptions(uint32_t _numProbes)
        : IvfSearchOptions{_numProbes, 0, false} {}

    IvfSearchOptions(
        uint32_t _numProbes,
        uint64_t _maxCodes,
        bool _ensureTopKFull)
        : numProbes{_numProbes},
          maxCodes{_maxCodes},
          ensureTopKFull{_ensureTopKFull} {}

    Kind kind() const override {
      return Kind::kIvf;
    }

    /// Sets the number of coarse partitions to probe.
    const uint32_t numProbes;

    /// Limits distance computations per query. Zero allows unlimited scans.
    const uint64_t maxCodes;

    /// Allows scans beyond maxCodes until FAISS can fill the requested Top-K.
    const bool ensureTopKFull;
  };

  /// Configures HNSW-specific search behavior.
  struct HnswSearchOptions final : SearchOptions {
    explicit HnswSearchOptions(uint32_t _searchDepth)
        : searchDepth{_searchDepth} {}

    Kind kind() const override {
      return Kind::kHnsw;
    }

    /// Sets the HNSW candidate-list size. Filtered searches may require a
    /// larger depth because FAISS applies row eligibility to result admission,
    /// while graph traversal still visits ineligible rows.
    const uint32_t searchDepth;
  };

  /// Configures one or more nearest-neighbor queries.
  struct SearchConfig {
    /// Identifies rows that may participate in nearest-neighbor search.
    ///
    /// Bitmap storage must remain valid and immutable until search returns.
    class RowSelection {
     public:
      /// Selects every indexed row.
      static RowSelection all();

      /// Creates a selection from an LSB-first bitmap. Bit i selects row i
      /// covered by the index and is stored in byte i / 8. The bitmap must
      /// contain ceil(numVectors() / 8) bytes.
      static RowSelection fromBitmap(std::span<const uint8_t> bitmap);

      /// Creates a selection from a half-open index-local row range.
      static RowSelection fromRange(RowRange range);

      /// Returns the bitmap when this selection uses one.
      std::optional<std::span<const uint8_t>> bitmap() const;

      /// Returns the range when this selection uses one.
      std::optional<RowRange> range() const;

     private:
      struct AllRows {};

      using Selection =
          std::variant<AllRows, std::span<const uint8_t>, RowRange>;

      explicit RowSelection(Selection selection);

      // Stores exactly one supported row selection.
      Selection selection_;
    };

    /// Sets the number of vectors in 'queryVectors'.
    uint32_t numQueries;

    /// Supplies 'numQueries' contiguous query vectors.
    std::vector<float> queryVectors;

    /// Sets the maximum number of nearest neighbors returned per query.
    uint32_t numNeighbors{10};

    /// Limits FAISS OpenMP parallelism across queries in this batch. A value
    /// above one does not accelerate a single-query batch. Keep this at one
    /// when the caller already parallelizes independent searches.
    uint32_t numSearchThreads{1};

    /// Configures the selected index implementation.
    std::shared_ptr<const SearchOptions> searchOptions;

    /// Restricts every query to the same set of eligible indexed rows. All
    /// indexed rows are eligible by default.
    RowSelection rowSelection{RowSelection::all()};

    /// Requests a GPU search. The first search builds or copies a device index
    /// and later searches reuse it. Falls back to CPU search when GPU support
    /// is not built, no device is visible, cuVS rejects the index, the IVF
    /// search sets maxCodes, or the search exceeds a backend limit. RaBitQ
    /// searches with row filters also use the CPU. HNSW SQ8 GPU search builds
    /// a CAGRA graph from reconstructed vectors, so its neighbors can differ
    /// from the CPU HNSW graph. RaBitQ GPU search builds
    /// a cuVS IVF-RaBitQ index from decoded vectors and supports L2 only.
    /// SearchStats::usedGpu reports which path ran.
    bool useGpu{false};
  };

  /// Identifies one nearest-neighbor match and its metric-specific score.
  struct SearchResult {
    /// Identifies the zero-based row in the file.
    int64_t rowId{0};

    /// Contains squared Euclidean distance for L2, where smaller is better.
    /// Contains similarity for cosine and dot product, where larger is better.
    float score{0};
  };

  /// Reports aggregate work performed by an IVF implementation, including
  /// repeated native searches used to fill incomplete results.
  struct IvfSearchStats {
    /// Counts IVF partitions scanned across all queries.
    size_t numPartitionsScanned{0};

    /// Counts indexed-vector distance computations while scanning partitions.
    /// Excludes distance computations used for coarse partition assignment.
    size_t numDistanceComputations{0};

    /// Counts updates to native TopK heaps across all queries.
    size_t numHeapUpdates{0};
  };

  /// Reports work performed by one native search batch.
  struct SearchStats {
    /// Counts queries processed by the native search.
    size_t numQueries{0};

    /// Counts neighbors returned across all queries.
    size_t numResults{0};

    // TODO: Replace calling-thread CPU in both timings with CPU aggregated
    // across FAISS workers for multi-threaded searches.
    /// Measures coarse partition assignment for IVF searches. CPU time covers
    /// the calling thread; wall time covers the full elapsed operation.
    velox::CpuWallTiming partitionAssignmentTiming;

    /// Measures native index search after coarse partition assignment. CPU time
    /// covers the calling thread; wall time covers the full elapsed operation.
    velox::CpuWallTiming searchTiming;

    /// Contains IVF counters when the implementation reports them.
    std::optional<IvfSearchStats> ivf;

    /// Reports whether the batch ran on the GPU. GPU searches assign
    /// partitions on the device, so partitionAssignmentTiming stays empty and
    /// ivf is not set.
    bool usedGpu{false};
  };

  /// Stores batch results contiguously while preserving each query's
  /// score-ordered range.
  class SearchResults {
   public:
    /// Constructs results from flat matches, per-query offsets, and statistics.
    SearchResults(
        std::vector<SearchResult> results,
        std::vector<size_t> resultOffsets,
        SearchStats stats);

    SearchResults(const SearchResults&) = delete;
    SearchResults& operator=(const SearchResults&) = delete;
    SearchResults(SearchResults&&) = default;
    SearchResults& operator=(SearchResults&&) = default;
    ~SearchResults() = default;

    /// Returns the number of queries represented by this result.
    size_t numQueries() const;

    /// Returns the total number of neighbors across all queries.
    size_t totalNumResults() const;

    /// Returns the score-ordered results for one query.
    folly::Range<const SearchResult*> results(size_t queryIndex) const&;
    folly::Range<const SearchResult*> results(size_t queryIndex) const&& =
        delete;

    /// Returns native search statistics.
    const SearchStats& stats() const;

   private:
    // Stores all matches in query order.
    std::vector<SearchResult> results_;

    // Locates each query's half-open range in results_.
    std::vector<size_t> resultOffsets_;

    // Stores work performed by the native search.
    SearchStats stats_;
  };

  /// Describes the logical vector index stored in a Nimble file.
  struct Metadata {
    /// Identifies the indexed top-level column.
    std::string columnName;

    /// Defines the required width of indexed and query vectors.
    uint32_t dimensions{0};

    /// Determines whether search scores are distances or similarities.
    VectorDistanceMetric metric{VectorDistanceMetric::kL2};

    /// Selects the concrete FAISS implementation to validate and query.
    VectorIndexType indexType{VectorIndexType::kIvfSq8};

    /// Bounds the valid row labels returned by FAISS.
    uint64_t numVectors{0};
  };

  /// Deserializes an index backed by bytes retained by indexData.
  static std::shared_ptr<const VectorIndex> create(
      Metadata metadata,
      std::string_view serializedIndex,
      std::shared_ptr<const void> indexData);

  ~VectorIndex();

  /// Returns whether this build includes FAISS GPU support and a CUDA device
  /// is visible.
  static bool gpuSearchAvailable();

  /// Whether IVF-RaBitQ searches may run on the GPU. Off until GPU recall
  /// matches the CPU: on random vectors, recall@10 was 35.5% on the GPU and
  /// 49.5% on the CPU.
  static constexpr bool kGpuIvfRaBitQEnabled{false};

  /// Searches query vectors together and preserves query order.
  SearchResults search(const SearchConfig& config) const;

  /// Returns the column name this index was built on.
  const std::string& columnName() const;

  /// Returns the vector dimensionality.
  uint32_t dimensions() const;

  /// Returns the distance metric.
  VectorDistanceMetric metric() const;

  /// Returns the index type.
  VectorIndexType indexType() const;

  /// Returns the number of indexed vectors.
  uint64_t numVectors() const;

 private:
  // Constructs and validates one eagerly deserialized FAISS index.
  VectorIndex(
      Metadata metadata,
      std::string_view serializedIndex,
      std::shared_ptr<const void> indexData);

  // Identifies the indexed top-level column.
  const std::string columnName_;

  // Defines the required width of search queries.
  const uint32_t dimensions_;

  // Determines how FAISS scores candidate vectors.
  const VectorDistanceMetric metric_;

  // Identifies the serialized FAISS index implementation.
  const VectorIndexType indexType_;

  // Bounds valid row IDs returned by FAISS.
  const uint64_t numVectors_;

  // Remains immutable so concurrent searches only read shared state.
  const std::unique_ptr<faiss::Index> faissIndex_;

  // Keeps zero-copy FAISS views valid for index types that use them.
  std::shared_ptr<const void> indexData_;

  // Returns the device copy of the index, creating it on first use. Returns
  // null when the index cannot be searched on the GPU.
  const GpuVectorIndex* gpuIndex() const;

  // Copies the index to the GPU at most once, on the first GPU search.
  mutable folly::once_flag gpuIndexOnce_;

  // Remains null when GPU search is unavailable for this index.
  mutable std::shared_ptr<const GpuVectorIndex> gpuIndex_;
};

/// Describes the vector indexes in a Nimble file without loading their data.
///
/// Call load() to materialize only the index needed for a query.
class VectorIndexDirectory {
 public:
  /// Parses a vector-index directory and captures options used to create its
  /// index data input on the first load.
  static VectorIndexDirectory create(
      Section directorySection,
      const IndexLookup::Options& options);

  /// Returns the number of indexes described by the directory.
  size_t numIndexes() const;

  /// Returns whether the directory describes an index for the column.
  bool contains(std::string_view columnName) const;

  /// Loads an immutable index that callers may retain and reuse.
  std::shared_ptr<const VectorIndex> load(std::string_view columnName) const;

 private:
  struct InputState;

  struct Entry {
    // Defines the index and validates its serialized FAISS representation.
    VectorIndex::Metadata metadata;

    // Locates the serialized FAISS representation in the Nimble file.
    MetadataSection indexSection;
  };

  VectorIndexDirectory(
      folly::F14FastMap<std::string, Entry> entries,
      std::shared_ptr<InputState> inputState);

  // Keys descriptors by top-level column name for direct lookup.
  folly::F14FastMap<std::string, Entry> entries_;

  // Lazily creates and owns the index-specific metadata input.
  std::shared_ptr<InputState> inputState_;
};

} // namespace facebook::nimble::index
