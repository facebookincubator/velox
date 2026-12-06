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

# cuDF and cuVS both add rmm and kvikio with rapids_cpm_find(), which takes the
# first FetchContent declaration. cudf.cmake includes this file, and cuvs.cmake
# includes it when cuDF is off, so both build against the same pins.

# rmm commit 8c688be from 2026-11-17 (release/26.12 branch)
set(VELOX_rmm_VERSION 26.12)
set(VELOX_rmm_COMMIT 8c688befbc49f7bfbd2eebfb8733952f87ff3bfc)
set(
  VELOX_rmm_BUILD_SHA256_CHECKSUM
  853ebc460d5dd0af8640b3de2d18f30c85e86c80fb89c6d8faaf29302563d8f7
)
set(VELOX_rmm_SOURCE_URL "https://github.com/rapidsai/rmm/archive/${VELOX_rmm_COMMIT}.tar.gz")
velox_resolve_dependency_url(rmm)

# kvikio commit d9b082b from 2026-11-14 (release/26.12 branch)
set(VELOX_kvikio_VERSION 26.12)
set(VELOX_kvikio_COMMIT d9b082b0423232f18a4de089b289d8f3ff84bc4b)
set(
  VELOX_kvikio_BUILD_SHA256_CHECKSUM
  f95fd52a06795d635474879865373cf90497916ac1d6e7276245d1efe5409e0a
)
set(
  VELOX_kvikio_SOURCE_URL
  "https://github.com/rapidsai/kvikio/archive/${VELOX_kvikio_COMMIT}.tar.gz"
)
velox_resolve_dependency_url(kvikio)

FetchContent_Declare(
  rmm
  URL ${VELOX_rmm_SOURCE_URL}
  URL_HASH ${VELOX_rmm_BUILD_SHA256_CHECKSUM}
  SOURCE_SUBDIR
  cpp
  UPDATE_DISCONNECTED 1
)

FetchContent_Declare(
  kvikio
  URL ${VELOX_kvikio_SOURCE_URL}
  URL_HASH ${VELOX_kvikio_BUILD_SHA256_CHECKSUM}
  SOURCE_SUBDIR
  cpp
  UPDATE_DISCONNECTED 1
)
