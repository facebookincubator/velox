# Copyright (c) Facebook, Inc. and its affiliates.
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

include_guard(GLOBAL)

# Headers for the Theta sketch of the cuDF backend. Included by cudf.cmake after
# cuDF, whose CCCL sources provide cudax.

# datasketches-cuda commit cf21bea from 2026-12-04 (apache/datasketches-cuda#23,
# byte-range keys), built on CCCL 3.6.0 like cuDF 26.12
set(VELOX_datasketches_cuda_COMMIT cf21beae97edd07927ac80bb83ad657a9846b33f)
set(
  VELOX_datasketches_cuda_BUILD_SHA256_CHECKSUM
  9f2611b3bff03777f63291fe30ef4a682a75f315d3a745ec36bedd0291190bcb
)
set(
  VELOX_datasketches_cuda_SOURCE_URL
  "https://github.com/PointKernel/datasketches-cuda/archive/${VELOX_datasketches_cuda_COMMIT}.tar.gz"
)
velox_resolve_dependency_url(datasketches_cuda)

# Only the headers are used. SOURCE_SUBDIR names a directory without a
# CMakeLists.txt, so the project's own build is not configured.
FetchContent_Declare(
  datasketches_cuda
  URL ${VELOX_datasketches_cuda_SOURCE_URL}
  URL_HASH ${VELOX_datasketches_cuda_BUILD_SHA256_CHECKSUM}
  SOURCE_SUBDIR
  include
  UPDATE_DISCONNECTED 1
)
FetchContent_MakeAvailable(datasketches_cuda)

# The Theta headers include two datasketches-cpp headers. Presto's CPU
# sketch_theta uses this datasketches-cpp version.
set(VELOX_datasketches_cpp_VERSION 5.2.0)
set(
  VELOX_datasketches_cpp_BUILD_SHA256_CHECKSUM
  63e6bda660ee9730cc39746de87fd983118c28149e32ff9389fac98b27010a53
)
set(
  VELOX_datasketches_cpp_SOURCE_URL
  "https://github.com/apache/datasketches-cpp/archive/refs/tags/${VELOX_datasketches_cpp_VERSION}.tar.gz"
)
velox_resolve_dependency_url(datasketches_cpp)

FetchContent_Declare(
  datasketches_cpp
  URL ${VELOX_datasketches_cpp_SOURCE_URL}
  URL_HASH ${VELOX_datasketches_cpp_BUILD_SHA256_CHECKSUM}
  SOURCE_SUBDIR
  common/include
  UPDATE_DISCONNECTED 1
)
FetchContent_MakeAvailable(datasketches_cpp)

# The Theta headers also include cudax, which is in the CCCL sources cuDF
# fetched but not part of the cuDF build.
set(VELOX_CUDAX_INCLUDE_DIR "${CPM_PACKAGE_CCCL_SOURCE_DIR}/cudax/include")
if(NOT EXISTS "${VELOX_CUDAX_INCLUDE_DIR}/cuda/experimental")
  message(FATAL_ERROR "cudax headers not found in the CCCL sources: ${VELOX_CUDAX_INCLUDE_DIR}")
endif()

add_library(velox_datasketches_cuda INTERFACE)
target_include_directories(
  velox_datasketches_cuda
  SYSTEM
  INTERFACE
    ${datasketches_cuda_SOURCE_DIR}/include
    ${datasketches_cpp_SOURCE_DIR}/common/include
    ${VELOX_CUDAX_INCLUDE_DIR}
)
