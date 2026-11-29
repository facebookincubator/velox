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
  nimble_velox_selective
  ChunkPruner.cpp
  ChunkedDecoder.cpp
  ColumnReader.cpp
  FlatMapColumnReader.cpp
  FlatMapKeyNode.cpp
  IntegerColumnReader.cpp
  IntegerColumnReader_processFilter_DropValues.cpp
  IntegerColumnReader_processFilter_ExtractToReader.cpp
  LoadedStripeStreams.cpp
  NimbleData.cpp
  ReaderBase.cpp
  RowSizeTracker.cpp
  SelectiveNimbleReader.cpp
  SelectiveNimbleIndexReader.cpp
  SelectiveNimbleReaderInitHookOSS.cpp
  StringColumnReader.cpp
  StripeRowSelector.cpp
  StructColumnReader.cpp
  StructColumnReader.cpp
  TimestampColumnReader.cpp
  VariableLengthColumnReader.cpp
  VariableLengthColumnReader.h
  TimestampColumnReader.h
  StructColumnReader.h
  StripeRowSelector.h
  StringColumnReader.h
  SelectiveNimbleReader.h
  SelectiveNimbleIndexReader.h
  RowSizeTracker.h
  ReaderBase.h
  NullColumnReader.h
  NimbleData.h
  NimbleReaderFuzzerStats.h
  LoadedStripeStreams.h
  IntegerColumnReader.h
  FloatingPointColumnReader.h
  FlatMapKeyNode.h
  FlatMapColumnReader.h
  ColumnReader.h
  ColumnLoader.h
  ChunkedDecoder.h
  ChunkPruner.h
  ByteColumnReader.h
)
target_link_libraries(
  nimble_velox_selective
  nimble_tablet_reader_cache
  nimble_compression
  nimble_batch_reader
  nimble_stream_reader
  nimble_writer
  nimble_velox_common
)

if(NIMBLE_BUILD_TESTING)
  add_subdirectory(tests)
endif()
