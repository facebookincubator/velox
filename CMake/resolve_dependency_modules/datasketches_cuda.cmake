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

# Headers for the Theta sketch of the cuDF backend. Resolved after cuDF, whose
# CCCL sources provide cudax.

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

# Download only: only the headers are used.
FetchContent_Declare(
  datasketches_cuda
  URL ${VELOX_datasketches_cuda_SOURCE_URL}
  URL_HASH ${VELOX_datasketches_cuda_BUILD_SHA256_CHECKSUM}
  SOURCE_SUBDIR
  no-cmake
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

# Download only: only the headers are used.
FetchContent_Declare(
  datasketches_cpp
  URL ${VELOX_datasketches_cpp_SOURCE_URL}
  URL_HASH ${VELOX_datasketches_cpp_BUILD_SHA256_CHECKSUM}
  SOURCE_SUBDIR
  no-cmake
  UPDATE_DISCONNECTED 1
)
FetchContent_MakeAvailable(datasketches_cpp)

# The Theta headers also include cudax, which is in the CCCL sources fetched
# for a cuDF built from source but not part of the cuDF build. Without those
# sources, as with a system cuDF, cudax_DIR must name it.
find_package(
  cudax
  ${LIBCUDACXX_VERSION}
  EXACT
  CONFIG
  QUIET
  NO_DEFAULT_PATH
  HINTS "${CPM_PACKAGE_CCCL_SOURCE_DIR}/lib/cmake/cudax"
)
if(NOT cudax_FOUND)
  message(
    FATAL_ERROR
    "The Theta sketch of the cuDF backend needs cudax of the CCCL version cuDF uses (${LIBCUDACXX_VERSION}), "
    "and no CCCL sources that provide it were fetched for cuDF. "
    "Set cudax_DIR to the lib/cmake/cudax directory of that CCCL version."
  )
endif()

add_library(datasketches_cuda INTERFACE)
add_library(datasketches::cuda ALIAS datasketches_cuda)
target_include_directories(
  datasketches_cuda
  SYSTEM
  INTERFACE ${datasketches_cuda_SOURCE_DIR}/include ${datasketches_cpp_SOURCE_DIR}/common/include
)
target_link_libraries(datasketches_cuda INTERFACE cudax::cudax)
