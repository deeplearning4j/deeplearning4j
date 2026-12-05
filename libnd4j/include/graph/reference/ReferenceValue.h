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

#ifndef LIBND4J_GRAPH_REFERENCE_REFERENCEVALUE_H
#define LIBND4J_GRAPH_REFERENCE_REFERENCEVALUE_H

// The reference-interpreter lane's Value type (ADR-0141 reference
// lane). Unlike every compiled/delegated lane (MLX, CPU-MLIR, Triton, ...),
// RefWholeLane / RefStreamedLane never build IR: a RefValue holds REAL
// element bits, decoded and recomputed by plain C++ immediately, so the two
// reference lanes are themselves an executable oracle, not a code generator.
//
// A RefValue's `bits` always holds the value's elements in `type`'s own
// storage width, one element per `uint64_t` slot (the low `storageBits(type)`
// bits of each slot; any remaining high bits are zero). This is the single
// canonical representation both lanes convert to/from when they need a
// C++ double or int64_t to compute with (ReferenceArithmetic.h); nothing in
// this header interprets them.
//
//   RefWholeLane (wholeSpace = true): one RefValue per operand holds the
//     WHOLE tensor, in C order; `tile` is its shape and
//     bits.size() == product(tile).
//   RefStreamedLane: one RefValue holds one tile per SIMT invocation, for
//     every invocation of the current row at once; `invocations` is the SIMT
//     width and bits.size() == invocations (a scalar position/value per
//     invocation; `tile` is unused and left empty).

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <system/common.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/float8.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

// What a RefValue represents, mirroring the four kinds RowDispatch.h's token
// contract distinguishes (WIDEN/NARROW operand roles, SELECT's boolean
// condition, a position/index value). Used only by the mechanical token
// contract checks (ReferenceKernelLane.cpp's requireToken), never by
// arithmetic itself (which reads `type` alone).
enum class RefRole : uint8_t { COMPUTE = 0, STORAGE, TRUTH, POSITION };

inline const char* refRoleName(RefRole role) {
  switch (role) {
    case RefRole::COMPUTE: return "COMPUTE";
    case RefRole::STORAGE: return "STORAGE";
    case RefRole::TRUTH: return "TRUTH";
    case RefRole::POSITION: return "POSITION";
  }
  return "COMPUTE";
}

struct RefValue {
  RefRole role = RefRole::COMPUTE;
  DataType type = DataType::UNKNOWN;
  // RefStreamedLane: the SIMT width this value holds one scalar per. 1 for
  // every RefWholeLane value (there `bits.size()` alone carries the count).
  LongType invocations = 1;
  // RefWholeLane only: the whole-tensor C-order shape bits.size() lays out.
  // Left empty by RefStreamedLane (and by any RefWholeLane scalar constant).
  std::vector<LongType> tile;
  std::vector<uint64_t> bits;

  LongType elements() const { return static_cast<LongType>(bits.size()); }
  bool empty() const { return bits.empty(); }

  static RefValue scalar(DataType type, RefRole role, uint64_t bits1) {
    RefValue v;
    v.role = role;
    v.type = type;
    v.bits.push_back(bits1);
    return v;
  }
};

// ── bit <-> native encode/decode ────────────────────────────────────────────
//
// The one place either lane turns a raw element slot into a C++ number it can
// compute with, and back. Dispatches by DataType, never by lane: both lanes
// share these so a HALF/BFLOAT16 value round-trips identically regardless of
// which lane holds it. Floating types decode/encode through `double`
// (exact for FLOAT32/DOUBLE, the native narrowing/widening rule for
// HALF/BFLOAT16 through their own `operator float()`/converting constructor);
// integer types decode/encode through `int64_t`, sign- or zero-extended by
// the type's own signedness so INT64/UINT64 round-trip exactly; BOOL decodes
// as 0/1.

// True when `type` is held through the integer (int64_t) decode path,
// including BOOL (0/1). Sourced from the one element-fact table
// (ElementTypeTable.h, ADR-0154) instead of re-deriving "integer or bool"
// locally: isInteger() covers INT*/UINT*, isBool() covers BOOL.
inline bool refIsIntegralType(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  return info.isInteger() || info.isBool();
}

// BOOL compares/orders unsigned (comparesUnsigned()'s own rule); every other
// case is the central table's UNSIGNED_INTEGER class.
inline bool refIsUnsignedType(DataType type) {
  return elementTypeInfo(type).comparesUnsigned();
}

inline double refDecodeFloat(uint64_t raw, DataType type) {
  switch (type) {
    case DataType::FLOAT32: {
      uint32_t bits32 = static_cast<uint32_t>(raw);
      float f;
      std::memcpy(&f, &bits32, sizeof(f));
      return static_cast<double>(f);
    }
    case DataType::DOUBLE: {
      double d;
      std::memcpy(&d, &raw, sizeof(d));
      return d;
    }
    case DataType::HALF:
      return static_cast<double>(static_cast<float>(float16::fromBits(static_cast<uint16_t>(raw))));
    case DataType::BFLOAT16:
      return static_cast<double>(static_cast<float>(bfloat16::fromBits(static_cast<uint16_t>(raw))));
    case DataType::FLOAT8:
      return static_cast<double>(
          static_cast<float>(float8_e4m3(quarter_e4m3{static_cast<unsigned char>(raw)})));
    case DataType::FLOAT8_E5M2:
      return static_cast<double>(
          static_cast<float>(float8_e5m2(quarter_e5m2{static_cast<unsigned char>(raw)})));
    default:
      // Reached only by a mis-routed caller: every float-kind DataType is
      // handled above.
      THROW_EXCEPTION("refDecodeFloat: not a floating storage type");
      return 0.0;
  }
}

inline uint64_t refEncodeFloat(double value, DataType type) {
  switch (type) {
    case DataType::FLOAT32: {
      const float f = static_cast<float>(value);
      uint32_t bits32;
      std::memcpy(&bits32, &f, sizeof(bits32));
      return static_cast<uint64_t>(bits32);
    }
    case DataType::DOUBLE: {
      uint64_t raw;
      std::memcpy(&raw, &value, sizeof(raw));
      return raw;
    }
    case DataType::HALF:
      return static_cast<uint64_t>(float16(value).data.getX());
    case DataType::BFLOAT16:
      return static_cast<uint64_t>(bfloat16(value)._data);
    case DataType::FLOAT8:
      return static_cast<uint64_t>(float8_e4m3(value).data.x);
    case DataType::FLOAT8_E5M2:
      return static_cast<uint64_t>(float8_e5m2(value).data.x);
    default:
      THROW_EXCEPTION("refEncodeFloat: not a floating storage type");
      return 0;
  }
}

inline int64_t refDecodeInt(uint64_t raw, DataType type) {
  switch (type) {
    case DataType::BOOL:
    case DataType::UINT8: return static_cast<int64_t>(static_cast<uint8_t>(raw));
    case DataType::INT8: return static_cast<int64_t>(static_cast<int8_t>(static_cast<uint8_t>(raw)));
    case DataType::UINT16: return static_cast<int64_t>(static_cast<uint16_t>(raw));
    case DataType::INT16: return static_cast<int64_t>(static_cast<int16_t>(static_cast<uint16_t>(raw)));
    case DataType::UINT32: return static_cast<int64_t>(static_cast<uint32_t>(raw));
    case DataType::INT32: return static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(raw)));
    case DataType::UINT64: return static_cast<int64_t>(static_cast<uint64_t>(raw));
    case DataType::INT64: return static_cast<int64_t>(raw);
    default:
      THROW_EXCEPTION("refDecodeInt: not an integral storage type");
      return 0;
  }
}

inline uint64_t refEncodeInt(int64_t value, DataType type) {
  switch (type) {
    case DataType::BOOL: return (value != 0) ? 1ULL : 0ULL;
    case DataType::UINT8: return static_cast<uint64_t>(static_cast<uint8_t>(value));
    case DataType::INT8: return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(value)));
    case DataType::UINT16: return static_cast<uint64_t>(static_cast<uint16_t>(value));
    case DataType::INT16: return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(value)));
    case DataType::UINT32: return static_cast<uint64_t>(static_cast<uint32_t>(value));
    case DataType::INT32: return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(value)));
    case DataType::UINT64: return static_cast<uint64_t>(value);
    case DataType::INT64: return static_cast<uint64_t>(value);
    default:
      THROW_EXCEPTION("refEncodeInt: not an integral storage type");
      return 0;
  }
}

// Reads element `i` of `v` as a double regardless of `v.type`'s kind
// (integers represented exactly up to 2^53; used only for comparison/display
// in the harness report, never for lane arithmetic itself).
inline double refElementAsDouble(const RefValue& v, size_t i) {
  if (i >= v.bits.size()) return 0.0;
  return refIsIntegralType(v.type) ? static_cast<double>(refDecodeInt(v.bits[i], v.type))
                                   : refDecodeFloat(v.bits[i], v.type);
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_REFERENCEVALUE_H
