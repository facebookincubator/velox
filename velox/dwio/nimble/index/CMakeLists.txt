# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
add_library(
  nimble_index
  TrieKeyReader.cpp
  BlockedBloomFilter.cpp
  BloomFilter.cpp
  ChunkStats.cpp
  ChunkStatsGroup.cpp
  ClusterIndex.cpp
  ClusterIndexBase.cpp
  ClusterIndexFactory.cpp
  ClusterIndexWriter.cpp
  ClusterIndexWriterBase.cpp
  DenseIndexFactory.cpp
  DenseIndexRegistry.cpp
  FlatClusterIndexFactory.cpp
  HashIndex.cpp
  HashIndexWriter.cpp
  TrieClusterIndex.cpp
  TrieClusterIndexFactory.cpp
  TrieClusterIndexWriter.cpp
  IndexConfig.cpp
  IndexFilter.cpp
  IndexKeyEncoder.cpp
  KeyChunkBuilder.cpp
  KeyChunkDecoder.cpp
  KeyReader.cpp
  KeyEncoding.cpp
  SortedIndex.cpp
  SortedIndexWriter.cpp
  IndexLookup.cpp
  IndexWriter.cpp
  SortOrder.cpp
  VectorIndexWriter.h
  VectorIndexConfig.h
  SortedIndexWriter.h
  TrieClusterIndex.h
  TrieClusterIndexFactory.h
  TrieClusterIndexWriter.h
  TrieKeyFormat.h
  TrieKeyReader.h
  SortedIndexConfig.h
  SortedIndex.h
  SortOrder.h
  KeyEncoding.h
  KeyChunkBuilder.h
  KeyChunkDecoder.h
  KeyComparator.h
  KeyReader.h
  KeyCursor.h
  IndexWriter.h
  IndexTypes.h
  IndexSerialization.h
  IndexLookup.h
  IndexKeyEncoder.h
  IndexFilter.h
  IndexFactoryRegistry.h
  IndexConstants.h
  IndexConfig.h
  FlatClusterIndexFactory.h
  HashIndexWriter.h
  HashIndexUtils.h
  HashIndexConfig.h
  HashIndex.h
  DenseIndexRegistry.h
  DenseIndexFactory.h
  ClusterIndexWriter.h
  ClusterIndexWriterBase.h
  ClusterIndexFactory.h
  ClusterIndexConfig.h
  ClusterIndex.h
  ClusterIndexBase.h
  ChunkStatsGroup.h
  ChunkStats.h
  BlockedBloomFilter.h
  BloomFilter.h
)

target_link_libraries(
  nimble_index
  nimble_block_cache
  nimble_buffer_growth_policy
  nimble_chunked_stream_writer
  nimble_common
  nimble_compression
  nimble_data_input
  nimble_encodings
  nimble_tablet_common
  nimble_cluster_index_fb
  nimble_chunk_stats_fb
  nimble_hash_index_fb
  nimble_index_fb
  nimble_bloom_filter_fb
  nimble_sorted_index_fb
  velox_core
  velox_type
  velox_vector
  nimble_velox_common
  velox_key_encoder
  fmt::fmt
  velox_dwio_common
  velox_memory
  Folly::folly
)

add_library(
  nimble_vector_index
  VectorIndex.cpp
  VectorIndexWriter.cpp
  VectorIndexUtility.cpp
  VectorIndex.h
  VectorIndexUtility.h
)
target_link_libraries(
  nimble_vector_index
  nimble_index
  nimble_common
  nimble_tablet_common
  nimble_vector_index_fb
  velox_buffer
  velox_memory
  velox_time
  velox_type
  velox_vector
  FAISS::faiss
  Folly::folly
  OpenMP::OpenMP_CXX
)
# container-deps/include can hold an older faiss. This target links the faiss
# Velox built, so those headers have to win.
if(faiss_SOURCE_DIR)
  target_include_directories(nimble_vector_index BEFORE PRIVATE "${faiss_SOURCE_DIR}")
endif()
if(VELOX_ENABLE_FAISS_GPU)
  target_sources(nimble_vector_index PRIVATE VectorIndexGpu.cpp VectorIndexGpu.h)
  # FAISS GPU headers include RAFT. Those include paths stay private to
  # faiss_gpu_objs, so this target has to see them through cuVS.
  target_link_libraries(nimble_vector_index CUDA::cudart cuvs::cuvs cuvs::cuvs_cpp_headers)
  target_compile_definitions(nimble_vector_index PUBLIC VELOX_ENABLE_FAISS_GPU)
endif()

if(NIMBLE_BUILD_TESTING)
  add_subdirectory(tests)
endif()

# Moved from velox/index/CMakeLists.txt when the nimble/velox/ folder was
# flattened.
add_library(
  nimble_index_projector
  NimbleIndexProjector.cpp
  NimbleIndexProjector.h
  StripeStreams.cpp
  StripeStreams.h
)
target_link_libraries(
  nimble_index_projector
  nimble_data_input
  nimble_index
  nimble_stream_data_writer
  nimble_stream_slicer
  nimble_tablet_reader
  nimble_tablet_reader_cache
  nimble_velox_common
  velox_caching
  velox_time
  velox_key_encoder
  velox_type
  Folly::folly
)

add_library(
  nimble_index_iterator
  IndexScanCursor.cpp
  IndexScanCursor.h
  NimbleIterator.cpp
  NimbleIterator.h
  NimbleRowIterator.cpp
)
target_link_libraries(
  nimble_index_iterator
  nimble_index_projector
  nimble_stream_reader
  velox_buffer
  velox_row_fast
  velox_test_util
  Folly::folly
)
