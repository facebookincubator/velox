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
cmake_minimum_required(VERSION 3.28)
message(STATUS "Building using CMake version: ${CMAKE_VERSION}")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)
set(CMAKE_CXX_EXTENSIONS ON) # Big Int is an extension
message(STATUS "CXX standard: ${CMAKE_CXX_STANDARD}")

# The policy allows us to change options without caching.
cmake_policy(SET CMP0077 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

# Sets new behavior for CMP0135, which controls how timestamps are extracted
# when using ExternalProject_Add():
# https://cmake.org/cmake/help/latest/policy/CMP0135.html
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
  set(CMAKE_POLICY_DEFAULT_CMP0135 NEW)
endif()

# Set the project name.
project(velox)

# If we are in an active conda env disable search in system paths and add env to
# prefix path
if(DEFINED ENV{CONDA_PREFIX})
  if(NOT DEFINED ENV{VELOX_DEPENDENCY_SOURCE} OR "$ENV{VELOX_DEPENDENCY_SOURCE}" STREQUAL "CONDA")
    message(STATUS "Using Conda environment: $ENV{CONDA_PREFIX}")
    set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH FALSE)
    list(APPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
    # Override in case it was set to CONDA
    set(ENV{VELOX_DEPENDENCY_SOURCE} AUTO)
  elseif(
    DEFINED ENV{VELOX_DEPENDENCY_SOURCE}
    AND NOT "$ENV{VELOX_DEPENDENCY_SOURCE}" STREQUAL "CONDA"
  )
    message(STATUS "Overriding Conda environment: $ENV{CONDA_PREFIX}")
  endif()
endif()

if(DEFINED ENV{INSTALL_PREFIX})
  message(STATUS "Dependency install directory set to: $ENV{INSTALL_PREFIX}")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{INSTALL_PREFIX}")
endif()

list(
  PREPEND
  CMAKE_MODULE_PATH
  "${PROJECT_SOURCE_DIR}/CMake"
  "${PROJECT_SOURCE_DIR}/CMake/third-party"
)

# Include our ThirdPartyToolchain dependencies macros
include(ResolveDependency)
include(VeloxUtils)
include(CMakeDependentOption)
include(CheckIPOSupported)

velox_set_with_default(VELOX_DEPENDENCY_SOURCE_DEFAULT VELOX_DEPENDENCY_SOURCE AUTO)
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# Add all options below
option(
  VELOX_BUILD_TESTING
  "Enable Velox tests. This will enable all other build options automatically."
  ON
)
option(
  VELOX_BUILD_MINIMAL
  "Build a minimal set of components only. This will override other build options."
  OFF
)
option(
  VELOX_BUILD_MINIMAL_WITH_DWIO
  "Build a minimal set of components, including DWIO (file format readers/writers).
   This will override other build options."
  OFF
)
option(VELOX_MONO_LIBRARY "Build single unified library." ON)
option(ENABLE_ALL_WARNINGS "Enable -Wall and -Wextra compiler warnings." ON)
option(VELOX_BUILD_SHARED "Build Velox as shared libraries." OFF)
option(VELOX_BUILD_CMAKE_PACKAGE "Build CMake package for Velox." OFF)
option(VELOX_ENABLE_LTO "Enable link-time optimization (IPO/LTO)." OFF)
option(VELOX_SKIP_WAVE_BRANCH_KERNEL_TEST "Disable Wave branch kernel test." OFF)
# While it's possible to build both in one go we currently want to build either
# static or shared.
cmake_dependent_option(
  VELOX_BUILD_STATIC
  "Build Velox as static libraries."
  ON
  "NOT VELOX_BUILD_SHARED"
  OFF
)

if(VELOX_BUILD_SHARED AND NOT VELOX_MONO_LIBRARY)
  # The large number of targets currently in use within Velox make a shared
  # build when not using the mono library brittle and labor intensive
  set(VELOX_MONO_LIBRARY ON)
endif()

if(VELOX_BUILD_SHARED)
  message(
    WARNING
    "When building Velox as a shared library it's recommended to build against a shared build of folly to avoid issues with linking of gflags. "
    "This is currently NOT being enforced so user discretion is advised."
  )
endif()

if(VELOX_ENABLE_LTO)
  check_ipo_supported(RESULT VELOX_IPO_SUPPORTED OUTPUT VELOX_IPO_ERROR LANGUAGES CXX)
  if(NOT VELOX_IPO_SUPPORTED)
    message(
      FATAL_ERROR
      "VELOX_ENABLE_LTO requested, but IPO/LTO is not supported: ${VELOX_IPO_ERROR}"
    )
  endif()
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
  message(STATUS "VELOX_ENABLE_LTO enabled")
endif()

# option() always creates a BOOL variable so we have to use a normal cache
# variable with STRING type for this option.
#
# * AUTO: Try SYSTEM first fall back to BUNDLED.
# * SYSTEM: Use installed dependencies via find_package.
# * BUNDLED: Build dependencies from source.
set(
  VELOX_DEPENDENCY_SOURCE
  ${VELOX_DEPENDENCY_SOURCE_DEFAULT}
  CACHE STRING
  "Default source for all dependencies with source builds enabled: AUTO SYSTEM BUNDLED."
)
set(
  VELOX_GFLAGS_TYPE
  "shared"
  CACHE STRING
  "Specify whether to find the gflags package as a shared or static package"
)
option(VELOX_ENABLE_EXEC "Build exec." ON)
option(VELOX_ENABLE_AGGREGATES "Build aggregates." ON)
option(VELOX_ENABLE_HIVE_CONNECTOR "Build Hive connector." ON)
option(VELOX_ENABLE_TPCH_CONNECTOR "Build TPC-H connector." ON)
option(VELOX_ENABLE_TPCDS_CONNECTOR "Build TPC-DS connector." ON)
option(VELOX_ENABLE_PRESTO_FUNCTIONS "Build Presto SQL functions." ON)
option(VELOX_ENABLE_SPARK_FUNCTIONS "Build Spark SQL functions." ON)
option(VELOX_ENABLE_ICEBERG_FUNCTIONS "Build Iceberg functions." ON)
option(VELOX_ENABLE_EXPRESSION "Build expression." ON)
option(
  VELOX_ENABLE_EXAMPLES
  "Build examples. This will enable VELOX_ENABLE_EXPRESSION automatically."
  OFF
)
option(VELOX_ENABLE_BENCHMARKS "Enable Velox top level benchmarks." OFF)
option(VELOX_ENABLE_BENCHMARKS_BASIC "Enable Velox basic benchmarks." OFF)
option(VELOX_ENABLE_S3 "Build S3 Connector" OFF)
option(VELOX_ENABLE_GCS "Build GCS Connector" OFF)
option(VELOX_ENABLE_ABFS "Build Abfs Connector" OFF)
option(VELOX_ENABLE_HDFS "Build Hdfs Connector" OFF)
option(VELOX_ENABLE_PARQUET "Enable Parquet support" ON)
option(VELOX_ENABLE_NIMBLE "Enable Nimble support" OFF)
option(VELOX_ENABLE_ARROW "Enable Arrow support" OFF)
option(VELOX_ENABLE_GEO "Enable Geospatial support" ON)
option(VELOX_ENABLE_REMOTE_FUNCTIONS "Enable remote function support" OFF)
option(
  VELOX_ENABLE_LOCAL_RUNNER_SERVICE
  "Enable LocalRunnerService and VeloxQueryRunner for expression fuzzer regression testing"
  OFF
)
option(VELOX_ENABLE_CCACHE "Use ccache if installed." ON)
option(VELOX_ENABLE_COMPRESSION_LZ4 "Enable Lz4 compression support." OFF)

option(VELOX_BUILD_TEST_UTILS "Builds Velox test utilities" OFF)
option(VELOX_BUILD_VECTOR_TEST_UTILS "Builds Velox vector test utilities" OFF)
option(VELOX_BUILD_PYTHON_PACKAGE "Builds Velox Python bindings" OFF)
option(VELOX_PYTHON_LEGACY_ONLY "Build only the pyvelox module" OFF)
option(VELOX_BUILD_RUNNER "Builds velox runner" ON)
option(
  VELOX_ENABLE_INT64_BUILD_PARTITION_BOUND
  "make buildPartitionBounds_ a vector int64 instead of int32 to avoid integer overflow when the hashtable has billions of records"
  OFF
)
option(VELOX_SIMDJSON_SKIPUTF8VALIDATION "Skip simdjson utf8 validation in JSON parsing" OFF)
option(VELOX_ENABLE_FAISS "Build faiss vector search support" OFF)
option(
  VELOX_ENABLE_FAISS_GPU
  "Build faiss GPU indexes backed by cuVS. Requires VELOX_ENABLE_CUDF."
  OFF
)
option(VELOX_ENABLE_PYTHON_CALL "Build the operator that runs Python functions" OFF)
option(VELOX_ENABLE_TORCHWAVE "Build TorchWave experimental subsystem." OFF)
option(VELOX_ENABLE_CXL "Build CXL experimental memory subsystem (Linux only)." OFF)

# Explicitly force compilers to generate colored output. Compilers usually do
# this by default if they detect the output is a terminal, but this assumption
# is broken if you use ninja.
option(VELOX_FORCE_COLORED_OUTPUT "Always produce ANSI-colored output (GNU/Clang only)." OFF)

# Enable the address and undefined behavior sanitizers. They can run together.
option(
  VELOX_ENABLE_ASAN_UBSAN_SANITIZERS
  "Builds velox with Clang ASAN and UBSAN sanitizer flags"
  OFF
)

if(${VELOX_BUILD_MINIMAL} OR ${VELOX_BUILD_MINIMAL_WITH_DWIO})
  # Enable and disable components for velox base build
  set(VELOX_BUILD_TESTING OFF)
  set(VELOX_ENABLE_PRESTO_FUNCTIONS ON)
  set(VELOX_ENABLE_EXPRESSION ON)
  set(VELOX_ENABLE_EXEC OFF)
  set(VELOX_ENABLE_AGGREGATES OFF)
  set(VELOX_ENABLE_HIVE_CONNECTOR OFF)
  set(VELOX_ENABLE_TPCH_CONNECTOR OFF)
  set(VELOX_ENABLE_TPCDS_CONNECTOR OFF)
  set(VELOX_ENABLE_SPARK_FUNCTIONS OFF)
  set(VELOX_ENABLE_EXAMPLES OFF)
  set(VELOX_ENABLE_S3 OFF)
  set(VELOX_ENABLE_GCS OFF)
  set(VELOX_ENABLE_ABFS OFF)
else()
  if(VELOX_BUILD_CMAKE_PACKAGE)
    message(
      FATAL_ERROR
      "VELOX_BUILD_CMAKE_PACKAGE is only available with "
      "VELOX_BUILD_MINIMAL=ON or VELOX_BUILD_MINIMAL_WITH_DWIO=ON for now."
    )
  endif()
endif()

if(${VELOX_ENABLE_BENCHMARKS})
  set(VELOX_ENABLE_BENCHMARKS_BASIC ON)
endif()

if(VELOX_ENABLE_BENCHMARKS_BASIC)
  set(VELOX_BUILD_TEST_UTILS ON)
endif()

if(VELOX_ENABLE_TORCHWAVE)
  set(VELOX_ENABLE_WAVE ON)
  if(DEFINED ENV{TORCH_DIR})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{TORCH_DIR}")
  endif()
  find_package(Torch REQUIRED)
  message(STATUS "Found Torch: ${TORCH_INSTALL_PREFIX}")
endif()

if(VELOX_ENABLE_CUDF)
  if(NOT "${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
    message(FATAL_ERROR "cuDF requires GCC. Found ${CMAKE_CXX_COMPILER_ID}.")
  elseif(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13.3)
    message(FATAL_ERROR "cuDF requires GCC >= 13.3. Found GCC ${CMAKE_CXX_COMPILER_VERSION}.")
  endif()
  message(STATUS "Building curl from source to satisfy cuDF curl version requirement")
  set(CURL_SOURCE BUNDLED)
  velox_resolve_dependency(CURL)
endif()

if(VELOX_BUILD_TESTING OR VELOX_BUILD_TEST_UTILS)
  # cuDF bundles curl since it needs a specific version.
  # Use bundled or system curl otherwise.
  if(NOT VELOX_ENABLE_CUDF)
    velox_set_source(CURL)
    velox_resolve_dependency(CURL)
  endif()
  set(VELOX_ENABLE_DUCKDB ON)
  set(VELOX_ENABLE_PARSE ON)
endif()

if(${VELOX_BUILD_TESTING} OR ${VELOX_BUILD_MINIMAL_WITH_DWIO} OR ${VELOX_ENABLE_HIVE_CONNECTOR})
  set(VELOX_ENABLE_COMPRESSION_LZ4 ON)
endif()

if(${VELOX_ENABLE_EXAMPLES})
  set(VELOX_ENABLE_EXPRESSION ON)
endif()

if(${VELOX_BUILD_PYTHON_PACKAGE})
  set(VELOX_ENABLE_PRESTO_FUNCTIONS ON)
  set(VELOX_ENABLE_DUCKDB ON)
  set(VELOX_ENABLE_EXPRESSION ON)
  set(VELOX_ENABLE_PARSE ON)
  set(VELOX_ENABLE_EXEC ON)
  set(VELOX_ENABLE_AGGREGATES ON)
  set(VELOX_ENABLE_SPARK_FUNCTIONS ON)

  if(NOT VELOX_PYTHON_LEGACY_ONLY)
    set(VELOX_BUILD_RUNNER OFF)
    set(VELOX_BUILD_TEST_UTILS ON) # required for velox_exec_test_lib
  endif()
endif()

if(${VELOX_ENABLE_DUCKDB})
  velox_set_source(DuckDB)
  velox_resolve_dependency(DuckDB)
endif()

if(VELOX_ENABLE_FAISS_GPU AND NOT VELOX_ENABLE_CUDF)
  message(FATAL_ERROR "VELOX_ENABLE_FAISS_GPU requires VELOX_ENABLE_CUDF.")
endif()
if(VELOX_ENABLE_FAISS_GPU AND NOT (VELOX_ENABLE_FAISS OR VELOX_ENABLE_NIMBLE))
  message(FATAL_ERROR "VELOX_ENABLE_FAISS_GPU requires VELOX_ENABLE_FAISS or VELOX_ENABLE_NIMBLE.")
endif()

if(VELOX_ENABLE_FAISS OR VELOX_ENABLE_NIMBLE)
  # On macOS, OpenMP and BLAS for FAISS come from Homebrew, which installs
  # them outside the default search paths.
  if(CMAKE_SYSTEM_NAME MATCHES "Darwin")
    foreach(formula libomp openblas)
      execute_process(
        COMMAND brew --prefix ${formula}
        RESULT_VARIABLE BREW_RESULT
        OUTPUT_VARIABLE BREW_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
      )
      if(BREW_RESULT EQUAL 0 AND EXISTS "${BREW_PREFIX}")
        list(APPEND CMAKE_PREFIX_PATH "${BREW_PREFIX}")
      endif()
    endforeach()
  endif()
  # GPU faiss must share cuDF's rmm, so it is resolved after cuDF below.
  if(NOT VELOX_ENABLE_FAISS_GPU)
    # The installed FAISS package links OpenMP::OpenMP_CXX without defining it,
    # so the target must exist in this scope before FAISS is resolved.
    find_package(OpenMP REQUIRED)
    velox_set_source(faiss)
    # FAISS 1.11.0 does not install faiss/impl/zerocopy_io.h, which the vector
    # index includes.
    velox_resolve_dependency(faiss 1.12.0)
    if(NOT TARGET FAISS::faiss)
      add_library(FAISS::faiss ALIAS faiss)
    endif()
  endif()
endif()

if(DEFINED ENV{INSTALL_PREFIX})
  # Allow installed package headers to be picked up before brew/system package
  # headers. We set this after DuckDB bundling since DuckDB uses its own
  # dependencies.
  include_directories(BEFORE "$ENV{INSTALL_PREFIX}/include")
endif()

# Homebrew's unversioned openssl formula is OpenSSL 4, which Folly at
# FB_OS_VERSION and the bundled gRPC do not build against. On macOS, default to
# Homebrew's OpenSSL 3 unless the caller already chose an OpenSSL root, as a
# CMake variable or in the environment.
if(APPLE AND NOT OPENSSL_ROOT_DIR AND "$ENV{OPENSSL_ROOT_DIR}" STREQUAL "")
  find_program(VELOX_BREW_EXECUTABLE brew)
  if(VELOX_BREW_EXECUTABLE)
    execute_process(
      COMMAND ${VELOX_BREW_EXECUTABLE} --prefix openssl@3
      RESULT_VARIABLE VELOX_BREW_OPENSSL3_RESULT
      OUTPUT_VARIABLE VELOX_BREW_OPENSSL3_PREFIX
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(VELOX_BREW_OPENSSL3_RESULT EQUAL 0 AND IS_DIRECTORY "${VELOX_BREW_OPENSSL3_PREFIX}")
      message(STATUS "Using Homebrew OpenSSL 3 from ${VELOX_BREW_OPENSSL3_PREFIX}")
      set(OPENSSL_ROOT_DIR "${VELOX_BREW_OPENSSL3_PREFIX}")
    else()
      message(
        WARNING
        "Homebrew openssl@3 was not found. Folly at FB_OS_VERSION and the bundled gRPC do not build against OpenSSL 4; run scripts/setup-macos.sh or set OPENSSL_ROOT_DIR."
      )
    endif()
  endif()
endif()

# We look for OpenSSL here to cache the result enforce the version across our
# dependencies.
find_package(OpenSSL REQUIRED)

if(APPLE)
  # Folly::folly_deps exports $(brew --prefix)/include (for libevent) ahead of
  # the OpenSSL include directory. With Homebrew's OpenSSL 4 linked there, Velox
  # sources that include <openssl/*.h> would compile against OpenSSL 4 headers
  # while linking the OpenSSL found above, so put its headers first.
  include_directories(SYSTEM ${OPENSSL_INCLUDE_DIR})
endif()

if(
  VELOX_ENABLE_CCACHE
  AND NOT CMAKE_C_COMPILER_LAUNCHER
  AND NOT CMAKE_CXX_COMPILER_LAUNCHER
  AND NOT CMAKE_CUDA_COMPILER_LAUNCHER
)
  find_program(CCACHE_FOUND ccache)

  if(CCACHE_FOUND)
    message(STATUS "Using ccache: ${CCACHE_FOUND}")
    set(CMAKE_C_COMPILER_LAUNCHER ${CCACHE_FOUND})
    set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_FOUND})
    set(CMAKE_CUDA_COMPILER_LAUNCHER ${CCACHE_FOUND})
    # keep comments as they might matter to the compiler
    set(ENV{CCACHE_COMMENTS} "1")
  endif()
endif()

if(${VELOX_FORCE_COLORED_OUTPUT})
  if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
    add_compile_options(-fdiagnostics-color=always)
  elseif(
    "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang"
    OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang"
  )
    add_compile_options(-fcolor-diagnostics)
  endif()
endif()

if(VELOX_ENABLE_S3)
  # Set AWS_ROOT_DIR if you have a custom install location of AWS SDK CPP.
  if(AWSSDK_ROOT_DIR)
    list(APPEND CMAKE_PREFIX_PATH ${AWSSDK_ROOT_DIR})
  endif()
  find_package(AWSSDK 1.11.806 REQUIRED COMPONENTS s3;identity-management)
  add_definitions(-DVELOX_ENABLE_S3)
endif()

if(VELOX_ENABLE_CXL AND NOT (UNIX AND NOT APPLE))
  # libnuma's numa_tonode_memory page binding is unavailable off Linux.
  message(STATUS "VELOX_ENABLE_CXL is only supported on Linux; forcing OFF.")
  set(VELOX_ENABLE_CXL OFF)
endif()
if(VELOX_ENABLE_CXL)
  add_compile_definitions(VELOX_ENABLE_CXL)
endif()

if(VELOX_ENABLE_ABFS)
  # Set AZURESDK_ROOT_DIR if you have a custom install location of Azure Storage
  # SDK CPP.
  if(AZURESDK_ROOT_DIR)
    list(APPEND CMAKE_PREFIX_PATH ${AZURESDK_ROOT_DIR})
  endif()
  # files-datalake is built on blobs
  find_package(azure-storage-files-datalake-cpp CONFIG REQUIRED)
  find_package(azure-identity-cpp CONFIG REQUIRED)
  add_definitions(-DVELOX_ENABLE_ABFS)
endif()

if(VELOX_ENABLE_HDFS)
  add_definitions(-DVELOX_ENABLE_HDFS)
  # JVM libhdfs requires arrow dependency.
  set(VELOX_ENABLE_ARROW ON)
endif()

if(VELOX_ENABLE_PYTHON_CALL)
  # The Python worker exchanges Arrow IPC streams.
  set(VELOX_ENABLE_ARROW ON)
endif()

if(VELOX_ENABLE_PARQUET)
  add_definitions(-DVELOX_ENABLE_PARQUET)
  # Native Parquet reader requires Arrow Parquet writer, which are
  # included in Arrow.
  set(VELOX_ENABLE_ARROW ON)
endif()

# make buildPartitionBounds_ a vector int64 instead of int32 to avoid integer
# overflow
if(${VELOX_ENABLE_INT64_BUILD_PARTITION_BOUND})
  add_compile_definitions(VELOX_ENABLE_INT64_BUILD_PARTITION_BOUND)
endif()

# MacOSX enables two-level namespace by default:
# http://mirror.informatimago.com/next/developer.apple.com/releasenotes/DeveloperTools/TwoLevelNamespaces.html
# Enables -flat_namespace so type_info can be deduplicated across .so boundaries
if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
  add_link_options("-Wl,-flat_namespace")
endif()

if(UNIX AND NOT APPLE)
  # linker flags, -export-dynamic for rtti
  add_link_options("-Wl,-export-dynamic")
endif()

# Required so velox code can be used in a dynamic library
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)

# For C++20 support we need GNU GCC11 (or later versions) or Clang/AppleClang 15
# (or later versions) to get support for the used features.
if(
  NOT
    (
      (
        "${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU"
        AND ${CMAKE_CXX_COMPILER_VERSION} VERSION_GREATER_EQUAL 11
      )
      OR
        (
          (
            "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang"
            OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang"
          )
          AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15
        )
    )
)
  message(
    FATAL_ERROR
    "Unsupported compiler ${CMAKE_CXX_COMPILER_ID} with version ${CMAKE_CXX_COMPILER_VERSION} found."
  )
endif()

execute_process(
  COMMAND
    bash -c
    "( source ${CMAKE_CURRENT_SOURCE_DIR}/scripts/setup-helper-functions.sh && echo -n $(get_cxx_flags $ENV{CPU_TARGET}))"
  OUTPUT_VARIABLE SCRIPT_CXX_FLAGS
  RESULT_VARIABLE COMMAND_STATUS
)

if(COMMAND_STATUS EQUAL "1")
  message(FATAL_ERROR "Unable to determine compiler flags!")
endif()
message("Setting CMAKE_CXX_FLAGS=${SCRIPT_CXX_FLAGS}")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${SCRIPT_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DUSE_VELOX_COMMON_BASE")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DHAS_UNCAUGHT_EXCEPTIONS")
if(${CMAKE_SYSTEM_PROCESSOR} MATCHES "aarch64")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsigned-char")
endif()

# C++14 sized deallocation is on by default in GCC but not in Clang before 19.
# Headers such as s2geometry's port.h call ::operator delete(ptr, size).
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsized-deallocation")
endif()

# Folly's exception tracer records the stack of a throw inside a coroutine by
# walking frame pointers, and crashes if a frame on the way omits them.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-omit-frame-pointer")

# Under Ninja, we are able to designate certain targets large enough to require
# restricted parallelism.
if("${MAX_HIGH_MEM_JOBS}")
  set_property(GLOBAL PROPERTY JOB_POOLS "high_memory_pool=${MAX_HIGH_MEM_JOBS}")
else()
  set_property(GLOBAL PROPERTY JOB_POOLS high_memory_pool=1000)
endif()

if("${MAX_LINK_JOBS}")
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS "link_job_pool=${MAX_LINK_JOBS}")
  set(CMAKE_JOB_POOL_LINK link_job_pool)
endif()

if(ENABLE_ALL_WARNINGS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(
      KNOWN_WARNINGS
      "-Wno-unused \
         -Wno-unused-parameter \
         -Wno-sign-compare \
         -Wno-ignored-qualifiers \
         -Wno-range-loop-analysis \
         -Wno-mismatched-tags \
         -Wno-nullability-completeness"
    )
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra ${KNOWN_WARNINGS}")
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(VELOX_GCC_WARNING_FLAGS_FILE "${CMAKE_CURRENT_SOURCE_DIR}/CMake/GccWarningFlags.txt")
    file(STRINGS "${VELOX_GCC_WARNING_FLAGS_FILE}" VELOX_GCC_WARNING_FLAGS REGEX "^-")
    set_property(
      DIRECTORY
      APPEND
      PROPERTY CMAKE_CONFIGURE_DEPENDS "${VELOX_GCC_WARNING_FLAGS_FILE}"
    )
    list(JOIN VELOX_GCC_WARNING_FLAGS " " VELOX_GCC_WARNING_FLAGS)
    string(APPEND CMAKE_CXX_FLAGS " ${VELOX_GCC_WARNING_FLAGS}")
  endif()
endif()

if(VELOX_ENABLE_WAVE OR VELOX_ENABLE_CUDF)
  enable_language(CUDA)
  # Use same C++ standard throughout
  set(CMAKE_CUDA_STANDARD ${CMAKE_CXX_STANDARD})
  set(CMAKE_CUDA_STANDARD_REQUIRED ${CMAKE_CXX_STANDARD_REQUIRED})
  # Determine CUDA_ARCHITECTURES automatically.
  cmake_policy(SET CMP0104 NEW)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # it will fail later in the build otherwise
    message(FATAL_ERROR "-DCMAKE_CUDA_ARCHITECTURES= must be set")
  endif()
  if(CMAKE_BUILD_TYPE MATCHES Debug)
    set(VELOX_CUDA_DEBUG_FLAGS "$<$<COMPILE_LANGUAGE:CUDA>:-G>")
  endif()
  find_package(CUDAToolkit REQUIRED)
  # Suppress deprecated GPU targets warning for CUDA 12.8.x
  if(
    CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8.0
    AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0.0
  )
    string(APPEND CMAKE_CUDA_FLAGS " -Wno-deprecated-gpu-targets")
  endif()
  if(VELOX_ENABLE_CUDF)
    foreach(arch ${CMAKE_CUDA_ARCHITECTURES})
      if(arch LESS 70)
        message(
          FATAL_ERROR
          "CUDA architecture ${arch} is below 70. CUDF requires Volta (SM 70) or newer GPUs."
        )
      endif()
    endforeach()
    set(VELOX_ENABLE_ARROW ON)
    velox_set_source(cudf)
    velox_resolve_dependency(cudf)
    if(VELOX_ENABLE_FAISS_GPU)
      # System installs rarely match cuDF's rmm or provide GPU faiss.
      if(NOT DEFINED cuvs_SOURCE)
        set(cuvs_SOURCE BUNDLED)
      endif()
      if(NOT DEFINED faiss_SOURCE)
        set(faiss_SOURCE BUNDLED)
      endif()
      velox_set_source(cuvs)
      velox_resolve_dependency(cuvs)
      velox_set_source(faiss)
      velox_resolve_dependency(faiss)
      if(NOT TARGET FAISS::faiss)
        add_library(FAISS::faiss ALIAS faiss)
      endif()
    endif()
    if(TARGET aws-cpp-sdk-core)
      # Fix for AWS SDK CPP using hardcoded system curl instead of soft link to curl
      get_target_property(override_curl_lib aws-cpp-sdk-core INTERFACE_LINK_LIBRARIES)
      list(REMOVE_ITEM override_curl_lib "/usr/lib64/libcurl.so")
      list(APPEND override_curl_lib "\$<LINK_ONLY:CURL::libcurl>")
      set_target_properties(
        aws-cpp-sdk-core
        PROPERTIES INTERFACE_LINK_LIBRARIES "${override_curl_lib}"
      )
    endif()
  endif()
endif()

# Set after the test of the CUDA compiler. Otherwise, the test fails with
# -latomic not found because it is added right after the compiler exe.
# Only link libatomic if compiler-rt is not available (compiler-rt provides atomic implementation)
velox_configure_clang_atomic_linker_flags()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_SYSTEM_NAME MATCHES "Darwin")
  execute_process(
    COMMAND brew --prefix icu4c
    RESULT_VARIABLE BREW_ICU4C
    OUTPUT_VARIABLE BREW_ICU4C_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(BREW_ICU4C EQUAL 0 AND EXISTS "${BREW_ICU4C_PREFIX}")
    message(STATUS "Found icu4c installed by Homebrew at ${BREW_ICU4C_PREFIX}")
    list(APPEND CMAKE_PREFIX_PATH "${BREW_ICU4C_PREFIX}")
  else()
    list(APPEND CMAKE_PREFIX_PATH "/usr/local/opt/icu4c")
  endif()
endif()

velox_set_source(ICU)
velox_resolve_dependency(
  ICU
  COMPONENTS data i18n io uc tu
)

set(
  BOOST_COMPONENTS
  atomic
  context
  date_time
  filesystem
  program_options
  regex
  thread
)
set(
  BOOST_OPTIONAL_COMPONENTS
  system # Boost.System is header only since Boost 1.89
)

velox_set_source(Boost)
velox_resolve_dependency(
  Boost
  1.77.0
  MODULE
  COMPONENTS ${BOOST_COMPONENTS}
  OPTIONAL_COMPONENTS ${BOOST_OPTIONAL_COMPONENTS}
)
if(NOT TARGET Boost::system)
  add_library(Boost::system ALIAS Boost::headers)
endif()

velox_set_source(gflags)

velox_resolve_dependency(gflags COMPONENTS ${VELOX_GFLAGS_TYPE})

if(NOT TARGET gflags::gflags)
  # This is a bit convoluted, but we want to be able to use gflags::gflags as a
  # target even when velox is built as a subproject which uses
  # `find_package(gflags)` which does not create a globally imported target that
  # we can ALIAS.
  add_library(gflags::gflags ALIAS gflags)
endif()

if(${gflags_SOURCE} STREQUAL "BUNDLED")
  # Allow explicit glog_SOURCE override (e.g. when system glog is built
  # against the same gflags version as BUNDLED).
  if(DEFINED ENV{glog_SOURCE})
    set(glog_SOURCE $ENV{glog_SOURCE})
  else()
    set(glog_SOURCE BUNDLED)
  endif()
else()
  set(glog_SOURCE SYSTEM)
endif()
velox_resolve_dependency(glog)

velox_set_source(fmt)
velox_resolve_dependency(fmt 9.0.0)

if(VELOX_ENABLE_COMPRESSION_LZ4)
  find_package(lz4 REQUIRED)
endif()

if(${VELOX_BUILD_MINIMAL_WITH_DWIO} OR ${VELOX_ENABLE_HIVE_CONNECTOR})
  # DWIO needs all sorts of stream compression libraries.
  #
  # TODO: make these optional and pluggable.
  find_package(ZLIB REQUIRED)
  find_package(zstd REQUIRED)
  find_package(Snappy REQUIRED)
  # Ensure zstd::zstd target exists - handle different zstd package configurations
  if(NOT TARGET zstd::zstd)
    if(TARGET zstd::libzstd_static)
      add_library(zstd::zstd ALIAS zstd::libzstd_static)
    elseif(TARGET zstd::libzstd_shared)
      add_library(zstd::zstd ALIAS zstd::libzstd_shared)
    else()
      # Fallback: use Findzstd.cmake to create the target
      include(Findzstd)
    endif()
  endif()
endif()

velox_set_source(re2)
velox_resolve_dependency(re2)

if(${VELOX_BUILD_PYTHON_PACKAGE})
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
  velox_set_source(pybind11)
  velox_resolve_dependency(pybind11 2.10.0)
endif()

# DWIO (ORC/DWRF) depends on protobuf. Nimble's serializer does too.
if(
  ${VELOX_BUILD_MINIMAL_WITH_DWIO}
  OR ${VELOX_ENABLE_HIVE_CONNECTOR}
  OR VELOX_ENABLE_GCS
  OR VELOX_ENABLE_NIMBLE
)
  # Locate or build protobuf. Use CONFIG mode so Protobuf's own
  # protobuf-config.cmake declares the transitive dependencies that
  # Protobuf 22+ introduced (utf8_range, expanded Abseil components).
  # The CMake FindProtobuf.cmake module predates these and does not
  # propagate them, leading to unresolved utf8_range / absl symbols
  # when statically linking libprotobuf.a.
  #
  # The requested version is the Protobuf C++ runtime major (7), not
  # the product version (35.1). protobuf-config-version.cmake installed
  # by Protobuf 22+ requires PACKAGE_FIND_VERSION_MAJOR to equal the
  # runtime major; requesting "35.1" is rejected (35 != 7) even though
  # the installed PACKAGE_VERSION is reported as "35.1.0". Requesting
  # "7" matches the runtime line Christian documents in
  # facebookincubator/velox#19467 (Protobuf 35.1 = C++ 7.x runtime,
  # which is what Meta is using internally per @kgpai) and continues
  # to accept any Protobuf whose runtime is 7.x.
  velox_set_source(Protobuf)
  velox_resolve_dependency(Protobuf 7 CONFIG REQUIRED)
  include_directories(${Protobuf_INCLUDE_DIRS})
endif()

velox_set_source(simdjson)
velox_resolve_dependency(simdjson 4.3.0)

# libxml2 backs the Spark XPath functions and is only needed when Spark
# functions are enabled.
if(VELOX_ENABLE_SPARK_FUNCTIONS)
  velox_set_source(LibXml2)
  velox_resolve_dependency(LibXml2)
endif()

velox_set_source(FastFloat)
velox_resolve_dependency(FastFloat)

velox_set_source(folly)
velox_resolve_dependency(folly)

if(${VELOX_BUILD_TESTING})
  # Spark query runner depends on absl, gRPC. The versions match
  # scripts/setup-versions.sh so that, in AUTO mode, older system installs are
  # rejected and the bundled versions are built.
  velox_set_source(absl)
  velox_resolve_dependency(absl 20250512 CONFIG)

  # 'gRPC_CARES_PROVIDER' is set as 'package', which means c-ares library needs
  # to be installed on the system, instead of being built by gRPC.
  velox_set_source(c-ares)
  velox_resolve_dependency(c-ares)

  velox_set_source(gRPC)
  velox_resolve_dependency(gRPC 1.83.0 CONFIG)
endif()

# FBThrift is required by remote functions and LocalRunnerService.
if(VELOX_ENABLE_REMOTE_FUNCTIONS OR VELOX_ENABLE_PARQUET OR VELOX_ENABLE_LOCAL_RUNNER_SERVICE)
  set(VELOX_NEEDS_FBTHRIFT ON)
endif()

# TODO: Move this to use resolve_dependency(). For some reason, FBThrift
# requires clients to explicitly install fizz and wangle.
if(VELOX_NEEDS_FBTHRIFT)
  find_package(fizz CONFIG REQUIRED)
  find_package(wangle CONFIG REQUIRED)
  find_package(FBThrift CONFIG REQUIRED)

  # Workaround for a missing edge in the system-installed FBThrift's
  # exported CMake graph. At the pinned FB_OS_VERSION, fbthrift's own
  # `target_link_libraries(thriftmetadata PUBLIC ...)` block does not
  # declare an xxhash dep on `thriftmetadata` — the conditional
  # `if(Xxhash_FOUND) target_link_libraries(thriftmetadata PUBLIC
  # ${Xxhash_LIBRARY})` block was added later in fbthrift mainline.
  # Meanwhile `libthriftmetadata.a` itself does call XXH3_64bits(),
  # so the binary needs xxhash but the exported FBThriftTargets.cmake
  # doesn't declare it. Symptom (only with VELOX_BUILD_SHARED=ON +
  # VELOX_MONO_LIBRARY=ON, where libvelox.so doesn't drag xxhash in
  # incidentally): `undefined reference to symbol 'XXH3_64bits'` on
  # any test executable that links FBThrift through velox.
  # Tracking: https://github.com/facebook/fbthrift/issues/651,
  # https://github.com/facebookincubator/velox/issues/13153.
  # Remove once FB_OS_VERSION is bumped past the commit that adds the
  # `if(Xxhash_FOUND)` block AND the velox-dev container is rebuilt
  # against that fixed fbthrift release.
  if(TARGET FBThrift::thriftmetadata)
    find_library(VELOX_XXHASH_LIB xxhash REQUIRED)
    set_property(
      TARGET FBThrift::thriftmetadata
      APPEND
      PROPERTY INTERFACE_LINK_LIBRARIES "${VELOX_XXHASH_LIB}"
    )
  endif()
endif()

if(VELOX_ENABLE_GCS)
  velox_set_source(google_cloud_cpp_storage)
  velox_resolve_dependency(google_cloud_cpp_storage CONFIG 3.11.0 REQUIRED)
  add_definitions(-DVELOX_ENABLE_GCS)
endif()

# GCC needs to link a library to enable std::filesystem.
# GCC needs to enable co-routines. We only support compiler that
# support coroutines.
if("${CMAKE_CXX_COMPILER_ID}" MATCHES "GNU")
  # Find Threads library
  find_package(Threads REQUIRED)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fcoroutines>)
  # Explicitly enable folly coroutines when compiler supports them.
  # This is required for folly::coro::AsyncGenerator to work correctly.
  add_compile_definitions(FOLLY_HAS_COROUTINES=1)
elseif("${CMAKE_CXX_COMPILER_ID}" MATCHES "AppleClang")
  # Handle Apple toolchain Clang change of name of variable.
  # Remove when upgrading to the latest FBOS version where this has been addressed.
  add_compile_options(-D_LIBCPP_HAS_NO_ASAN)
endif()

if(VELOX_BUILD_TESTING AND NOT VELOX_ENABLE_DUCKDB)
  message(
    FATAL_ERROR
    "Unit tests require duckDB to be enabled (VELOX_ENABLE_DUCKDB=ON or VELOX_BUILD_TESTING=OFF)"
  )
endif()

set(VELOX_DISABLE_GOOGLETEST OFF)
if(NOT VELOX_BUILD_TEST_UTILS AND NOT VELOX_BUILD_TESTING)
  set(VELOX_DISABLE_GOOGLETEST ON)
  add_definitions(-DVELOX_DISABLE_GOOGLETEST)
endif()

# On macOS, search Homebrew for keg-only versions of Bison and Flex. Xcode does
# not provide new enough versions for us to use.
if(CMAKE_HOST_SYSTEM_NAME MATCHES "Darwin")
  execute_process(
    COMMAND brew --prefix bison
    RESULT_VARIABLE BREW_BISON
    OUTPUT_VARIABLE BREW_BISON_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(BREW_BISON EQUAL 0 AND EXISTS "${BREW_BISON_PREFIX}")
    message(STATUS "Found Bison keg installed by Homebrew at ${BREW_BISON_PREFIX}")
    set(BISON_EXECUTABLE "${BREW_BISON_PREFIX}/bin/bison")
  endif()

  execute_process(
    COMMAND brew --prefix flex
    RESULT_VARIABLE BREW_FLEX
    OUTPUT_VARIABLE BREW_FLEX_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(BREW_FLEX EQUAL 0 AND EXISTS "${BREW_FLEX_PREFIX}")
    message(STATUS "Found Flex keg installed by Homebrew at ${BREW_FLEX_PREFIX}")
    set(FLEX_EXECUTABLE "${BREW_FLEX_PREFIX}/bin/flex")
    set(FLEX_INCLUDE_DIR "${BREW_FLEX_PREFIX}/include")
  endif()
endif()
find_package(BISON 3.0.4 REQUIRED)
find_package(FLEX 2.5.13 REQUIRED)
find_package(double-conversion 3.1.5 REQUIRED)

include_directories(SYSTEM velox)
include_directories(SYSTEM velox/external)

if(NOT VELOX_DISABLE_GOOGLETEST)
  velox_set_source(GTest)
  velox_resolve_dependency(GTest)
  set(VELOX_GTEST_INCUDE_DIR "${gtest_SOURCE_DIR}/include" PARENT_SCOPE)
endif()

velox_set_source(xsimd)
velox_resolve_dependency(xsimd 10.0.0)

velox_set_source(stemmer)
velox_resolve_dependency(stemmer)

if(VELOX_BUILD_TESTING)
  set(BUILD_TESTING ON)
  include(CTest) # include after project() but before add_subdirectory()
endif()

include_directories(.)

# Adding this down here prevents warnings in dependencies from stopping the
# build
if("${TREAT_WARNINGS_AS_ERRORS}")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # The file lists the only GCC warnings that fail the build and explains
    # how they were chosen.
    set(VELOX_GCC_FATAL_WARNINGS_FILE "${CMAKE_CURRENT_SOURCE_DIR}/CMake/GccFatalWarnings.txt")
    file(STRINGS "${VELOX_GCC_FATAL_WARNINGS_FILE}" VELOX_GCC_FATAL_WARNINGS REGEX "^[^#]")
    set_property(
      DIRECTORY
      APPEND
      PROPERTY CMAKE_CONFIGURE_DEPENDS "${VELOX_GCC_FATAL_WARNINGS_FILE}"
    )
    include(CheckCXXCompilerFlag)
    foreach(warning IN LISTS VELOX_GCC_FATAL_WARNINGS)
      # GCC rejects -Werror= for a warning it does not know, and newer GCC
      # releases add warnings to this list.
      string(MAKE_C_IDENTIFIER "VELOX_GCC_HAS_WERROR_${warning}" supported)
      check_cxx_compiler_flag("-Werror=${warning}" ${supported})
      if(${supported})
        string(APPEND CMAKE_CXX_FLAGS " -Werror=${warning}")
      endif()
    endforeach()
  else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
  endif()
endif()

# Enable the ASAN and UBSAN sanitzers for Clang 20 and above.
if(
  VELOX_ENABLE_ASAN_UBSAN_SANITIZERS
  AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
  AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 20
)
  set(
    CMAKE_CXX_FLAGS
    "${CMAKE_CXX_FLAGS} -O1 -fsanitize=address -fsanitize=undefined -DVELOX_ENABLE_ASAN_UBSAN_SANITIZERS"
  )
  # Skip alignment errors and member access check for now.
  # https://github.com/facebookincubator/velox/issues/15811
  # https://github.com/facebookincubator/velox/issues/15810
  set(
    CMAKE_EXE_LINKER_FLAGS
    "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address -fsanitize=undefined -fno-sanitize=alignment -fno-sanitize=vptr"
  )
endif()

message("FINAL CMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}")
message("FINAL CMAKE_EXE_LINKER_FLAGS=${CMAKE_EXE_LINKER_FLAGS}")

if(VELOX_ENABLE_ARROW)
  velox_set_source(Arrow)
  velox_resolve_dependency(Arrow)
endif()

if(VELOX_ENABLE_GEO)
  velox_set_source(geos)
  velox_resolve_dependency(geos)
endif()

if(VELOX_ENABLE_GEO)
  list(PREPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/CMake/resolve_dependency_modules/s2geometry)
  velox_set_source(s2geometry)
  velox_resolve_dependency(s2geometry)
endif()

# Resolved last, after every other dependency. OpenZL vendors its own copy of
# zstd, whose CMake defines an `uninstall` target. GEOS defines one too, but
# without the `if(NOT TARGET uninstall)` guard that zstd has, so GEOS fails
# outright if anything claimed the name first. Ordering Nimble after GEOS lets
# GEOS win the race and zstd skip, which is the only arrangement in which a
# BUNDLED build of both succeeds. Nothing between here and add_subdirectory()
# needs these targets.
if(VELOX_ENABLE_NIMBLE)
  # Nimble is the only consumer of both, so they are resolved here rather than
  # unconditionally. FlatBuffers supplies both the runtime library and the flatc
  # code generator that turns Nimble's .fbs schemas into C++ headers. Nimble's
  # third dependency, FSST, is vendored under velox/external/fsst instead.
  velox_set_source(flatbuffers)
  velox_resolve_dependency(flatbuffers)
  # With cuDF enabled, its CPM download satisfies find_package(flatbuffers), so
  # neither FindFlatBuffers.cmake nor flatbuffers.cmake sets the include dir.
  if(NOT FLATBUFFERS_INCLUDE_DIR AND CPM_PACKAGE_flatbuffers_SOURCE_DIR)
    set(FLATBUFFERS_INCLUDE_DIR "${CPM_PACKAGE_flatbuffers_SOURCE_DIR}/include")
  endif()
  # build_flatbuffers() only ships with FlatBuffers 22.9.4 and later, and a
  # bundled build does not put the package's own modules on CMAKE_MODULE_PATH at
  # all, so CMake/third-party/BuildFlatBuffers.cmake is used unconditionally to
  # keep a single code path. It resolves flatc from FLATBUFFERS_FLATC_EXECUTABLE,
  # the flatbuffers::flatc target or the flatc target, whichever the resolved
  # package provides.
  include(BuildFlatBuffers)

  velox_set_source(openzl)
  velox_resolve_dependency(openzl)
  # A bundled build exposes the bare target names while find_package() exposes
  # namespaced ones. Aliasing between them is not safe: a find_package() that
  # reports the package as not found still leaves its imported OpenZL:: targets
  # behind, so `if(NOT TARGET OpenZL::openzl_cpp)` would skip the alias and
  # consumers would link the rejected system package. Select on the resolution
  # mode instead, which is unambiguous.
  if(openzl_SOURCE STREQUAL "SYSTEM")
    set(VELOX_OPENZL_LIBRARIES OpenZL::openzl OpenZL::openzl_cpp)
  else()
    set(VELOX_OPENZL_LIBRARIES openzl openzl_cpp)
  endif()
endif()

# Warnings that Velox holds its own code to but not its dependencies. Compile
# options added here reach only targets defined from this point on, so they
# skip every dependency resolved above. They come after CMAKE_CXX_FLAGS on the
# command line, so they override the GCC suppression of implicit-fallthrough.
if(ENABLE_ALL_WARNINGS)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wimplicit-fallthrough>)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wunreachable-code-break>)
  endif()
endif()

add_subdirectory(velox)
