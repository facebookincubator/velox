/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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

#include "velox/common/EnumDeclare.h"
#include "velox/common/memory/Memory.h"
#include "velox/vector/BaseVector.h"

/// These 2 definitions should be included by user from either
///   1. <arrow/c/abi.h> or
///   2. "velox/vector/arrow/Abi.h"
struct ArrowArray;
struct ArrowSchema;

enum class TimestampUnit : uint8_t {
  kSecond = 0 /*10^0 second is equal to 1 second*/,
  kMilli = 3 /*10^3 milliseconds are equal to 1 second*/,
  kMicro = 6 /*10^6 microseconds are equal to 1 second*/,
  kNano = 9 /*10^9 nanoseconds are equal to 1 second*/
};

struct ArrowOptions {
  /// Physical layout used to export variable-width values to Arrow.
  enum class VarTypeLayout : uint8_t {
    /// 32-bit offsets (Arrow String/Binary).
    kDefault,
    /// Arrow StringView.
    kStringView,
    /// 64-bit offsets (Arrow LargeString/LargeBinary).
    kLarge,
  };

  VELOX_DECLARE_EMBEDDED_ENUM_NAME(VarTypeLayout);

  bool flattenDictionary{false};
  // NOTE: flattenConstant is only supported for scalar types.
  bool flattenConstant{false};
  TimestampUnit timestampUnit = TimestampUnit::kNano;
  std::optional<std::string> timestampTimeZone{std::nullopt};
  // Layout used for VARCHAR and VARBINARY.
  VarTypeLayout varTypeLayout{VarTypeLayout::kDefault};
  // Export VARBINARY as UTF-8 string (for consumers that lack binary support).
  bool exportVarbinaryAsString = false;
  /// Respect the width component of decimal type format string on export.
  /// Default to false for now until Arrow 18 upgrade is completed and Parquet
  /// reader/writer code is adapted to support Decimal64. CUDF I/O sets this to
  /// true as it uses NanoArrow 0.7.0 which already supports Decimal64.
  bool useDecimalTypeWidth = false;
};

namespace facebook::velox {

/// Export a generic Velox Vector to an ArrowArray, as defined by Arrow's C data
/// interface:
///
///   https://arrow.apache.org/docs/format/CDataInterface.html
///
/// The output ArrowArray needs to be allocated by the consumer (either in the
/// heap or stack), and after usage, the standard REQUIRES the client to call
/// the release() function (or memory will leak).
///
/// After exporting, the ArrowArray will hold ownership to the underlying Vector
/// being referenced, so the consumer does not need to explicitly hold on to the
/// input Vector shared_ptr.
///
/// The function takes a memory pool where allocations will be made (in cases
/// where the conversion is not zero-copy, e.g. for strings) and throws in case
/// the conversion is not implemented yet.
///
/// Example usage:
///
///   ArrowArray arrowArray;
///   arrow::exportToArrow(inputVector, arrowArray);
///   inputVector.reset(); // don't need to hold on to this shared_ptr.
///
///   (use arrowArray)
///
///   arrowArray.release(&arrowArray);
void exportToArrow(
    const VectorPtr& vector,
    ArrowArray& arrowArray,
    memory::MemoryPool* pool,
    const ArrowOptions& options = ArrowOptions{});

/// Export the type of a Velox vector to an ArrowSchema.
///
/// The guidelines on API usage and memory management are the same as the ones
/// described for the VectorPtr->ArrowArray export function.
///
/// The function throws in case there was no valid conversion available.
///
/// Example usage:
///
///   ArrowSchema arrowSchema;
///   arrow::exportToArrow(inputType, arrowSchema);
///   inputType.reset(); // don't need to hold on to this shared_ptr.
///
///   (use arrowSchema)
///
///   arrowSchema.release(&arrowSchema);
///
/// NOTE: Since Arrow couples type and encoding, we need both Velox type and
/// actual data (containing encoding) to create an ArrowSchema.
void exportToArrow(
    const VectorPtr&,
    ArrowSchema&,
    const ArrowOptions& = ArrowOptions{});

/// Import an ArrowSchema into a Velox Type object.
///
/// This function does the exact opposite of the function above. TypePtr carries
/// all buffers they need to represent types, so after this function returns,
/// the client is free to release any buffers associated with the input
/// ArrowSchema object.
///
/// The function throws in case there was no valid conversion available.
///
/// Example usage:
///
///   ArrowSchema arrowSchema;
///   ... // fills arrowSchema
///   auto type = arrow::importToArrow(arrowSchema);
///
///   arrowSchema.release(&arrowSchema);
///
TypePtr importFromArrow(const ArrowSchema& arrowSchema);

/// Import an ArrowArray and ArrowSchema into a Velox vector.
///
/// This function takes both an ArrowArray (which contains the buffers) and an
/// ArrowSchema (which describes the data type), since a Velox vector needs
/// both (buffer and type). A memory pool is also required, since all vectors
/// carry a pointer to it, but not really used in most cases - unless the
/// conversion itself requires a new allocation. In most cases no new
/// allocations are required, unless for arrays of varchars (or varbinaries) and
/// complex types written out of order.
///
/// The new Velox vector returned contains only references to the underlying
/// buffers, so it's the client's responsibility to ensure the buffer's
/// lifetime.
///
/// The buffers must follow Arrow's recommended alignment and padding: aligned
/// and padded to a multiple of 8 or 64 bytes
/// (https://arrow.apache.org/docs/format/Columnar.html#buffer-alignment-and-padding).
/// Such buffers meet the contract on Buffer, so the import needs no copy to
/// align or pad them. Long decimals that aren't 16-byte aligned are still
/// copied, and types whose Arrow and Velox representations differ, such as
/// timestamps, are converted into new buffers. Buffers that don't follow it get
/// no guarantees.
///
/// The function throws in case the conversion fails.
///
/// Example usage:
///
///   ArrowSchema arrowSchema;
///   ArrowArray arrowArray;
///   ... // fills structures
///   auto vector = arrow::importToArrow(arrowSchema, arrowArray, pool);
///   ... // ensure buffers in arrowArray remain alive while vector is used.
///
VectorPtr importFromArrowAsViewer(
    const ArrowSchema& arrowSchema,
    const ArrowArray& arrowArray,
    memory::MemoryPool* pool);

/// Import an ArrowArray and ArrowSchema into a Velox vector, acquiring
/// ownership over the input data.
///
/// Similar to importFromArrowAsViewer but the ownership of arrowSchema and
/// arrowArray will be taken over. Specifically, the returned Vector will own a
/// copy of arrowSchema and arrowArray.
///
/// The inputs arrowSchema and arrowArray will be marked as released by setting
/// their release callback to nullptr
/// (https://arrow.apache.org/docs/format/CDataInterface.html). Afterwards, the
/// returned Vector will be responsible for calling the release callbacks when
/// destructed.
///
/// The inputs are marked released even if the import throws. A failed import
/// has already called their release callbacks, so the caller must not release
/// them again.
///
/// The buffers must follow the same alignment and padding as for
/// importFromArrowAsViewer.
VectorPtr importFromArrowAsOwner(
    ArrowSchema& arrowSchema,
    ArrowArray& arrowArray,
    memory::MemoryPool* pool);

/// Imports an ArrowArray into a Velox vector like importFromArrowAsViewer
/// without 'rows', but copies or converts only the rows selected by 'rows'.
/// The result has arrowArray.length rows. Rows that 'rows' does not select
/// hold valid but unspecified values, such as empty strings, so the result can
/// be copied whole, but only the selected rows hold the Arrow values. Types
/// imported without a copy are returned whole, as without 'rows'.
///
/// Throws if 'rows' select a row at or beyond arrowArray.length.
VectorPtr importFromArrowAsViewer(
    const ArrowSchema& arrowSchema,
    const ArrowArray& arrowArray,
    const SelectivityVector& rows,
    memory::MemoryPool* pool);

/// Imports an ArrowArray into a Velox vector like importFromArrowAsOwner
/// without 'rows', copying or converting only the rows selected by 'rows' like
/// importFromArrowAsViewer with 'rows'.
VectorPtr importFromArrowAsOwner(
    ArrowSchema& arrowSchema,
    ArrowArray& arrowArray,
    const SelectivityVector& rows,
    memory::MemoryPool* pool);

} // namespace facebook::velox
