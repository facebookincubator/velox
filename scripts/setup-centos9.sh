#!/bin/bash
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
# shellcheck source-path=SCRIPT_DIR

# This script documents setting up a Centos9 host for Velox
# development.  Running it should make you ready to compile.
#
# Environment variables:
# * INSTALL_PREREQUISITES="N": Skip installation of packages for build.
# * PROMPT_ALWAYS_RESPOND="n": Automatically respond to interactive prompts.
#     Use "n" to never wipe directories.
#
# You can also run individual functions below by specifying them as arguments:
# $ scripts/setup-centos9.sh install_googletest install_fmt
#

set -efx -o pipefail
# Some of the packages must be build with the same compiler flags
# so that some low level types are the same size. Also, disable warnings.
SCRIPT_DIR=$(dirname "${BASH_SOURCE[0]}")
source "$SCRIPT_DIR"/setup-common.sh
CXXFLAGS=$(get_cxx_flags) # Used by boost.
export CXXFLAGS
export COMPILER_FLAGS=${CXXFLAGS}
SUDO="${SUDO:-""}"
USE_CLANG="${USE_CLANG:-false}"
# The Clang that USE_CLANG builds with: the system Clang, whose OpenMP runtime
# vector search (FAISS) needs.
CLANG_CC=/usr/bin/clang
CLANG_CXX=/usr/bin/clang++
export INSTALL_PREFIX=${INSTALL_PREFIX:-"/usr/local"}
DEPENDENCY_DIR=${DEPENDENCY_DIR:-$(pwd)/deps-download}
export UV_TOOL_BIN_DIR="${UV_TOOL_BIN_DIR:-"$INSTALL_PREFIX"/bin}"

function dnf_install {
  dnf install -y -q --setopt=install_weak_deps=False "$@"
}

# Installs the system Clang with its OpenMP runtime. libomp-devel puts omp.h in
# the header directory of the Clang of the same version, so it is pinned to the
# installed Clang.
function install_clang_with_openmp {
  dnf_install clang
  dnf_install "libomp-devel-$(rpm -q --queryformat '%{VERSION}' clang)" \
    gcc-toolset-13-libatomic-devel
}

# Install packages required for build.
function install_build_prerequisites {
  dnf update -y
  dnf_install epel-release dnf-plugins-core # For ccache, ninja
  if grep -q CentOS /etc/os-release; then
    dnf config-manager --set-enabled crb
    dnf update -y
  fi
  dnf_install autoconf automake ccache clang compiler-rt \
    gcc-toolset-12 gcc-toolset-14 git libtool libunwind-devel \
    llvm ninja-build python3-pip python3-devel wget which

  install_uv
  uv_install --force cmake@4.3.2

  if [[ ${USE_CLANG} != "false" ]]; then
    install_clang_with_openmp
  fi
}

# Install dependencies from the package managers.
function install_velox_deps_from_dnf {
  dnf_install libevent-devel c-ares-devel \
    openssl-devel re2-devel libzstd-devel lz4-devel double-conversion-devel \
    libdwarf-devel elfutils-libelf-devel curl-devel libicu-devel libatomic bison flex \
    libsodium-devel zlib-devel gtest-devel gmock-devel xxhash-devel

  install_faiss_deps
}

function install_conda {
  dnf_install conda
}

function install_gflags {
  # Remove an older version if present.
  dnf remove -y gflags
  wget_and_untar https://github.com/gflags/gflags/archive/"${GFLAGS_VERSION}".tar.gz gflags
  # Always Release. A Debug gflags installs as libgflags_debug.so instead of
  # libgflags.so, so a binary linked against it will not start in an image that
  # has the Release build. We never need to debug into gflags itself.
  cmake_install_dir gflags -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=ON -DBUILD_gflags_LIB=ON -DCMAKE_BUILD_TYPE=Release
  # CentOS 9 does not include ${INSTALL_PREFIX}/lib in the default ldconfig
  # search paths. Register it so that downstream builds (e.g. fbthrift's
  # thrift1 compiler) can find libgflags.so at runtime.
  echo "${INSTALL_PREFIX}/lib" >/etc/ld.so.conf.d/usr-local.conf
  ldconfig
}

function install_faiss_deps {
  dnf_install openblas-devel libomp
}

function install_cxl_deps {
  dnf_install numactl-devel
}

function install_velox_deps {
  run_and_time install_velox_deps_from_dnf
  run_and_time install_conda
  run_and_time install_gflags
  run_and_time install_glog
  run_and_time install_snappy
  run_and_time install_boost
  run_and_time install_protobuf
  run_and_time install_grpc
  run_and_time install_fmt
  run_and_time install_fast_float
  run_and_time install_flatbuffers
  run_and_time install_openzl
  run_and_time install_folly
  run_and_time install_fizz
  run_and_time install_wangle
  run_and_time install_mvfst
  run_and_time install_fbthrift
  run_and_time install_duckdb
  run_and_time install_stemmer
  run_and_time install_arrow
  run_and_time install_xsimd
  run_and_time install_simdjson
  run_and_time install_geos
  run_and_time install_s2geometry
  run_and_time install_faiss
}

(return 2>/dev/null) && return # If script was sourced, don't run commands.

(
  if [[ $# -ne 0 ]]; then
    if [[ ${USE_CLANG} != "false" ]]; then
      export CC=${CLANG_CC}
      export CXX=${CLANG_CXX}
    else
      # Activate gcc12; enable errors on unset variables afterwards.
      source /opt/rh/gcc-toolset-12/enable || exit 1
      set -u
    fi

    for cmd in "$@"; do
      run_and_time "${cmd}"
    done
    echo "All specified dependencies installed!"
  else
    if [ "${INSTALL_PREREQUISITES:-Y}" == "Y" ]; then
      echo "Installing build dependencies"
      run_and_time install_build_prerequisites
    else
      echo "Skipping installation of build dependencies since INSTALL_PREREQUISITES is not set"
    fi
    if [[ ${USE_CLANG} != "false" ]]; then
      export CC=${CLANG_CC}
      export CXX=${CLANG_CXX}
    else
      # Activate gcc12; enable errors on unset variables afterwards.
      source /opt/rh/gcc-toolset-12/enable || exit 1
      set -u
    fi
    install_velox_deps
    echo "All dependencies for Velox installed!"
    if [[ ${USE_CLANG} != "false" ]]; then
      echo "To use clang for the Velox build set the CC and CXX environment variables in your session."
      echo "  export CC=${CLANG_CC}"
      echo "  export CXX=${CLANG_CXX}"
    fi
    dnf clean all
  fi
)
