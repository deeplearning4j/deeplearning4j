/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_ELEMENTTYPETABLE_H
#define LIBND4J_KERNELSPEC_ELEMENTTYPETABLE_H

#include <array/DataType.h>

#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <utility>

// The one sd::DataType -> element-kind table (ADR-0154). Every compiled lane
// used to keep its own switch from DataType to its backend's element type
// (CPU-MLIR, MLX, Triton, NVRTC, PTX, Vulkan, StableHLO/PJRT, oneDNN, OpenVINO,
// ACL, NNAPI). Those switches disagreed at the edges (FLOAT8 spelled by the
// StableHLO emitter but rejected by PJRT; BOOL held as i1 by one lane and i8
// by another, with the storage/compute distinction re-derived per lane). This
// header states each element's facts once:
//
//  - its class (float / signed / unsigned / bool), bit width and IEEE layout;
//  - the BOOL rule: BOOL is STORED as one byte holding 0 or 1 (storageBits 8)
//    and COMPUTED as a 1-bit truth value (valueBits 1). A load of BOOL storage
//    is `byte != 0`, a store is `truth ? 1 : 0`;
//  - the type an expression HOLDS the storage in (heldAs): the KernelExpr
//    NATIVE_FLOAT contract widens HALF / BFLOAT16 / FLOAT8 storage to FLOAT32
//    and keeps DOUBLE; integer and BOOL storage are held as themselves;
//  - the canonical NaN encoding the framework's conversions store into a
//    float narrower than FLOAT32 (float16 0x7FFF through __float2half_rn,
//    bfloat16 0x7FC0 through bfloat16::operator=, FP8 0x7F, types/float8.h).
//
// Spellings for each textual / dialect consumer (MLIR builtin types,
// StableHLO text, CUDA C, PTX memory suffixes) are defined once here. Vendor
// SDK enums (oneDNN data_type, OpenVINO element::Type, ACL DataType, NNAPI
// OperandCode, PJRT_Buffer_Type, MLX Dtype) never enter this header: a lane
// maps the vendor-agnostic ElementKind to its own enum with one
// VendorElementMap (below), declared in the lane's own translation unit where
// the SDK header already is. Both directions (DataType -> vendor and vendor ->
// DataType) come from that one table.
//
// Host only, no SDK, no MLIR. ElementTypeMlir.h adds the mlir::Type builder
// for translation units already compiled against MLIR.

namespace sd {
namespace kernelspec {

enum class ElementClass : uint8_t { NONE = 0, FLOAT, SIGNED_INTEGER, UNSIGNED_INTEGER, BOOLEAN };

// The vendor-agnostic element kind. Append-only; a lane's VendorElementMap
// names the kinds it maps, every other kind is unmapped.
enum class ElementKind : uint8_t {
  NONE = 0,
  BOOL,
  F8E4M3FN,  // DataType::FLOAT8: 1-4-3, bias 7, no infinity, NaN 0x7F / 0xFF
  F8E5M2,    // DataType::FLOAT8_E5M2: 1-5-2, bias 15, IEEE infinity and NaN
  F16,
  BF16,
  F32,
  F64,
  S8,
  S16,
  S32,
  S64,
  U8,
  U16,
  U32,
  U64
};
inline constexpr int kElementKindCount = static_cast<int>(ElementKind::U64) + 1;

const char* elementKindName(ElementKind kind);

struct ElementTypeInfo {
  DataType type = DataType::UNKNOWN;
  ElementKind kind = ElementKind::NONE;
  ElementClass elementClass = ElementClass::NONE;
  const char* name = "UNKNOWN";
  // Bits one element occupies in an NDArray buffer. BOOL: 8.
  uint8_t storageBits = 0;
  // Bits of the value an expression computes on. BOOL: 1 (a truth value);
  // every other type: storageBits.
  uint8_t valueBits = 0;
  // IEEE-style layout of a float format (0 for integers and BOOL). mantissaBits
  // counts the explicit fraction bits.
  uint8_t exponentBits = 0;
  uint8_t mantissaBits = 0;
  bool hasInfinity = false;
  // The one NaN encoding the framework's device conversions store into this
  // format, or 0 when no encoding is pinned (FLOAT32 / DOUBLE keep the
  // computed NaN; integers have none). A lane narrowing into a pinned format
  // must store exactly these bits for every NaN (sign and payload dropped).
  uint16_t canonicalNanBits = 0;
  // The type an expression holds this storage in under the NATIVE_FLOAT
  // contract: FLOAT32 for HALF / BFLOAT16 / FLOAT8 / FLOAT32, DOUBLE for
  // DOUBLE; integer and BOOL storage are held as themselves.
  DataType heldAs = DataType::UNKNOWN;

  bool known() const { return kind != ElementKind::NONE; }
  bool isFloat() const { return elementClass == ElementClass::FLOAT; }
  bool isBool() const { return elementClass == ElementClass::BOOLEAN; }
  bool isInteger() const {
    return elementClass == ElementClass::SIGNED_INTEGER || elementClass == ElementClass::UNSIGNED_INTEGER;
  }
  bool isUnsignedInteger() const { return elementClass == ElementClass::UNSIGNED_INTEGER; }
  // Two's complement integers and every float format carry a sign.
  bool isSigned() const { return elementClass == ElementClass::SIGNED_INTEGER || isFloat(); }
  // BOOL compares and orders like an unsigned 1-bit integer (false < true).
  bool comparesUnsigned() const { return isUnsignedInteger() || isBool(); }
  // A float narrower than FLOAT32 (HALF, BFLOAT16, FLOAT8 variants).
  bool isNarrowFloat() const { return isFloat() && storageBits < 32; }
};

// The record for `type`; the NONE record (known() == false) for a DataType no
// lane stores (INHERIT, HALF2, QINT*, UTF*, ANY, AUTO, UNKNOWN).
const ElementTypeInfo& elementTypeInfo(DataType type);
const ElementTypeInfo& elementTypeInfo(ElementKind kind);
inline ElementKind elementKind(DataType type) { return elementTypeInfo(type).kind; }
inline DataType dataTypeOf(ElementKind kind) { return elementTypeInfo(kind).type; }

// Whether every value `from` holds is a value of `to`, so converting is exact for every input,
// derived from the two records alone: BOOL into any known type; an integer into an integer whose
// range contains it, or into a float whose significand (mantissaBits + 1) holds its value bits; a
// float into a float with at least its exponent and mantissa bits that keeps infinity when `from`
// has it. A float never converts exactly into an integer. False for an unknown type.
bool conversionIsExact(DataType from, DataType to);

// ── spellings ───────────────────────────────────────────────────────────────
// Each returns "" for a type the consumer has no spelling for; the caller
// declines the slot with that as its reason, never substitutes another type.

// MLIR builtin element type. Integers are signless (iN for both signs; the
// operation, not the type, carries signedness in arith). BOOL is i1 as a
// computed truth value, i8 as stored bytes (`asStorage`).
const char* mlirElementSpelling(DataType type, bool asStorage = false);

// StableHLO element type: signed iN, unsigned uiN, BOOL i1, f8E4M3FN / f8E5M2
// for the two FP8 formats (the PJRT buffer types F8E4M3FN / F8E5M2).
const char* stableHloElementSpelling(DataType type);

// CUDA C, in the dialect the shared NVRTC prelude declares: fixed-width
// <stdint.h> integers, float / double, bool, and the prelude's 16-bit storage
// structs sd_half / sd_bf16 for HALF / BFLOAT16 (bit containers converted
// explicitly, never cuda_fp16's operator-overloaded types). FP8 has none.
const char* cudaCElementSpelling(DataType type);
// The CUDA C type of a kernel ARGUMENT element, i.e. of NDArray storage: BOOL
// is its byte (uint8_t); every other type is cudaCElementSpelling.
const char* cudaCStorageSpelling(DataType type);

// PTX ld.global / st.global type suffix for one stored element: f32 / f64,
// b16 for HALF / BFLOAT16 / 16-bit integers, s8 / u8 for 8-bit integers, u8
// for BOOL's byte, b32 / b64 for 32 / 64-bit integers.
const char* ptxMemorySuffix(DataType type);
// The PTX register container an integer value of `type` is held in: 8-bit
// values live in 16-bit registers (PTX has no 8-bit arithmetic); 0 for a type
// that is not an integer.
int ptxIntegerContainerBits(DataType type);

// ── integral holding ────────────────────────────────────────────────────────

// The integer DataType of `bits` (8 / 16 / 32 / 64) and signedness; UNKNOWN
// for any other width.
DataType integerDataType(int bits, bool isSigned);

// Whether an integer of `bits` has an IEEE float counterpart ExprOp::BITCAST
// can produce (64 -> f64, 32 -> f32, 16 -> f16). The one width rule
// MlirNarrowing.h's kspecBitcastElement applies when it builds the actual
// mlir::Type; declared here (no MLIR dependency) so an admission-only lane
// (CpuLaneTypeMetadata, which never constructs an mlir::Type and must stay
// compiler-free) can state the identical admission rule kspecBitcastElement
// enforces at emission, instead of a locally re-derived width list that can
// silently disagree with it.
inline bool kspecBitcastWidthOk(unsigned bits) { return bits == 16 || bits == 32 || bits == 64; }

// The type ExprOp::BITCAST's result holds for an operand held in `from`: the
// same-width value in the opposite representation -- a float's signed integer
// pattern, an integer's IEEE float (kspecBitcastWidthOk) -- or UNKNOWN where
// the op has no meaning (BOOL, an 8-bit type). `from` is the type the VALUE is
// held in, i.e. the compute type for a loaded operand: a HALF or BFLOAT16
// element is widened to FLOAT32 on load, so its BITCAST is INT32. A consumer
// that stores the result narrows from this type (exprOutputValueType).
inline DataType kspecBitcastResultType(DataType from) {
  const ElementTypeInfo& source = elementTypeInfo(from);
  if (!source.known() || !kspecBitcastWidthOk(source.storageBits)) return DataType::UNKNOWN;
  if (source.isFloat())
    return source.storageBits == 16 ? DataType::INT16 : source.storageBits == 32 ? DataType::INT32 : DataType::INT64;
  if (!source.isInteger()) return DataType::UNKNOWN;
  return source.storageBits == 16 ? DataType::HALF : source.storageBits == 32 ? DataType::FLOAT32 : DataType::DOUBLE;
}

// How a lane holds an INTEGRAL compute type in an integer register: the
// width and the signedness its arithmetic, comparisons and shifts follow.
// Integers: their own valueBits and signedness. BOOL: its 1-bit truth value
// on a lane with a 1-bit integer (`oneBitTruth`: CPU-MLIR, Triton, MLX ...),
// otherwise its storage byte (unsigned 8: NVRTC, PTX, Vulkan). Both holdings
// agree on every program admission lets through: admitKernelExpr declines,
// once for every lane, any op over BOOL compute whose result leaves {0, 1}.
// bits == 0 for a type that is neither an integer nor BOOL.
struct IntegralHolding {
  int bits = 0;
  bool isSigned = false;
  bool isBool = false;
  DataType type = DataType::UNKNOWN;  // the integer type of (bits, isSigned); BOOL itself at 1 bit
  bool valid() const { return bits != 0; }
};
IntegralHolding integralHoldingOf(DataType type, bool oneBitTruth);

// ── vendor enums ────────────────────────────────────────────────────────────

// A lane's one table from ElementKind to its vendor SDK's element enum, e.g.
//
//   static const kernelspec::VendorElementMap<ov::element::Type> kOvElements(
//       ov::element::dynamic,
//       {{ElementKind::F32, ov::element::f32}, {ElementKind::F16, ov::element::f16}, ...});
//
// declared once in the lane's translation unit. Kinds the table does not name
// are unmapped: find() returns false and the lane declines with a reason.
// Vendor needs only copy construction and (for dataTypeOf) equality; it need
// not be default-constructible (MLX's Dtype is not).
template <typename Vendor>
class VendorElementMap {
 public:
  VendorElementMap(Vendor unmapped, std::initializer_list<std::pair<ElementKind, Vendor>> entries)
      : unmapped_(unmapped) {
    for (const auto& entry : entries) {
      if (entry.first == ElementKind::NONE) continue;
      byKind_[static_cast<size_t>(entry.first)].emplace(entry.second);
    }
  }

  bool mapped(DataType type) const { return byKind_[static_cast<size_t>(elementKind(type))].has_value(); }

  // The vendor element for `type`; false when the table does not map it.
  bool find(DataType type, Vendor& out) const {
    const auto& slot = byKind_[static_cast<size_t>(elementKind(type))];
    if (!slot.has_value()) return false;
    out = *slot;
    return true;
  }

  // The vendor element for `type`, or the table's unmapped value.
  Vendor operator()(DataType type) const {
    const auto& slot = byKind_[static_cast<size_t>(elementKind(type))];
    return slot.has_value() ? *slot : unmapped_;
  }

  // The DataType whose kind the table maps to `vendor` (the first such kind
  // in ElementKind order), or UNKNOWN. Requires Vendor equality.
  DataType dataTypeOf(const Vendor& vendor) const {
    for (int k = 1; k < kElementKindCount; ++k) {
      const auto& slot = byKind_[static_cast<size_t>(k)];
      if (slot.has_value() && *slot == vendor) return kernelspec::dataTypeOf(static_cast<ElementKind>(k));
    }
    return DataType::UNKNOWN;
  }

 private:
  Vendor unmapped_;
  std::array<std::optional<Vendor>, kElementKindCount> byKind_{};
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ELEMENTTYPETABLE_H
