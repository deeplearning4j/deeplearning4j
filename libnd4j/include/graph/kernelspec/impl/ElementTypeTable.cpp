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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>

namespace sd {
namespace kernelspec {

namespace {

using C = ElementClass;
using K = ElementKind;

// One row per ElementKind, in ElementKind order (kRows[k].kind == k, checked
// by elementTypeInfo(ElementKind)).
//   type, kind, class, name, storageBits, valueBits, exponentBits,
//   mantissaBits, hasInfinity, canonicalNanBits, heldAs
//
// exponentBits/mantissaBits/storageBits/elementClass come from DataTypeUtils, the one owner of a
// type's bit layout and kind (ADR-0166 migration item 1): kRows holds no parallel dtype facts of
// its own, only the KernelExpr-lane facts DataTypeUtils does not model (canonicalNanBits, heldAs
// and BOOL's 1-bit valueBits).
//
// canonicalNanBits: float16 through __float2half_rn (cvt.rn.f16.f32) stores
// 0x7FFF for every NaN; bfloat16::operator=(float) forces 0x7FC0;
// types/float8.h converts every NaN to the positive 0x7F in both FP8 formats.
//
// constexpr keeps kRows constant-initialized: other translation units read it from their own
// static registration, before any dynamic initializer of this one could have run.
constexpr uint8_t exponentBitsOf(DataType type) { return static_cast<uint8_t>(DataTypeUtils::exponentBits(type)); }
constexpr uint8_t mantissaBitsOf(DataType type) { return static_cast<uint8_t>(DataTypeUtils::mantissaBits(type)); }
constexpr uint8_t storageBitsOf(DataType type) { return static_cast<uint8_t>(DataTypeUtils::storageBits(type)); }
constexpr ElementClass elementClassOf(DataType type) {
  if (type == DataType::BOOL) return ElementClass::BOOLEAN;
  if (DataTypeUtils::isFloatType(type)) return ElementClass::FLOAT;
  return DataTypeUtils::isUnsignedIntType(type) ? ElementClass::UNSIGNED_INTEGER : ElementClass::SIGNED_INTEGER;
}
constexpr uint8_t valueBitsOf(DataType type) {
  return type == DataType::BOOL ? 1 : storageBitsOf(type);
}

constexpr ElementTypeInfo kRows[kElementKindCount] = {
    {DataType::UNKNOWN, K::NONE, C::NONE, "UNKNOWN", 0, 0, 0, 0, false, 0, DataType::UNKNOWN},
    {DataType::BOOL, K::BOOL, elementClassOf(DataType::BOOL), "BOOL", storageBitsOf(DataType::BOOL),
     valueBitsOf(DataType::BOOL), 0, 0, false, 0, DataType::BOOL},
    {DataType::FLOAT8, K::F8E4M3FN, elementClassOf(DataType::FLOAT8), "FLOAT8",
     storageBitsOf(DataType::FLOAT8), valueBitsOf(DataType::FLOAT8), exponentBitsOf(DataType::FLOAT8),
     mantissaBitsOf(DataType::FLOAT8), false, 0x7F, DataType::FLOAT32},
    {DataType::FLOAT8_E5M2, K::F8E5M2, elementClassOf(DataType::FLOAT8_E5M2), "FLOAT8_E5M2",
     storageBitsOf(DataType::FLOAT8_E5M2), valueBitsOf(DataType::FLOAT8_E5M2), exponentBitsOf(DataType::FLOAT8_E5M2),
     mantissaBitsOf(DataType::FLOAT8_E5M2), true, 0x7F, DataType::FLOAT32},
    {DataType::HALF, K::F16, elementClassOf(DataType::HALF), "HALF", storageBitsOf(DataType::HALF),
     valueBitsOf(DataType::HALF), exponentBitsOf(DataType::HALF), mantissaBitsOf(DataType::HALF),
     true, 0x7FFF, DataType::FLOAT32},
    {DataType::BFLOAT16, K::BF16, elementClassOf(DataType::BFLOAT16), "BFLOAT16", storageBitsOf(DataType::BFLOAT16),
     valueBitsOf(DataType::BFLOAT16), exponentBitsOf(DataType::BFLOAT16),
     mantissaBitsOf(DataType::BFLOAT16), true, 0x7FC0, DataType::FLOAT32},
    {DataType::FLOAT32, K::F32, elementClassOf(DataType::FLOAT32), "FLOAT32", storageBitsOf(DataType::FLOAT32),
     valueBitsOf(DataType::FLOAT32), exponentBitsOf(DataType::FLOAT32),
     mantissaBitsOf(DataType::FLOAT32), true, 0, DataType::FLOAT32},
    {DataType::DOUBLE, K::F64, elementClassOf(DataType::DOUBLE), "DOUBLE", storageBitsOf(DataType::DOUBLE),
     valueBitsOf(DataType::DOUBLE), exponentBitsOf(DataType::DOUBLE),
     mantissaBitsOf(DataType::DOUBLE), true, 0, DataType::DOUBLE},
    {DataType::INT8, K::S8, elementClassOf(DataType::INT8), "INT8", storageBitsOf(DataType::INT8),
     valueBitsOf(DataType::INT8), 0, 0, false, 0, DataType::INT8},
    {DataType::INT16, K::S16, elementClassOf(DataType::INT16), "INT16", storageBitsOf(DataType::INT16),
     valueBitsOf(DataType::INT16), 0, 0, false, 0, DataType::INT16},
    {DataType::INT32, K::S32, elementClassOf(DataType::INT32), "INT32", storageBitsOf(DataType::INT32),
     valueBitsOf(DataType::INT32), 0, 0, false, 0, DataType::INT32},
    {DataType::INT64, K::S64, elementClassOf(DataType::INT64), "INT64", storageBitsOf(DataType::INT64),
     valueBitsOf(DataType::INT64), 0, 0, false, 0, DataType::INT64},
    {DataType::UINT8, K::U8, elementClassOf(DataType::UINT8), "UINT8", storageBitsOf(DataType::UINT8),
     valueBitsOf(DataType::UINT8), 0, 0, false, 0, DataType::UINT8},
    {DataType::UINT16, K::U16, elementClassOf(DataType::UINT16), "UINT16", storageBitsOf(DataType::UINT16),
     valueBitsOf(DataType::UINT16), 0, 0, false, 0, DataType::UINT16},
    {DataType::UINT32, K::U32, elementClassOf(DataType::UINT32), "UINT32", storageBitsOf(DataType::UINT32),
     valueBitsOf(DataType::UINT32), 0, 0, false, 0, DataType::UINT32},
    {DataType::UINT64, K::U64, elementClassOf(DataType::UINT64), "UINT64", storageBitsOf(DataType::UINT64),
     valueBitsOf(DataType::UINT64), 0, 0, false, 0, DataType::UINT64},
};

K kindOf(DataType type) {
  switch (type) {
    case DataType::BOOL: return K::BOOL;
    case DataType::FLOAT8: return K::F8E4M3FN;
    case DataType::FLOAT8_E5M2: return K::F8E5M2;
    case DataType::HALF: return K::F16;
    case DataType::BFLOAT16: return K::BF16;
    case DataType::FLOAT32: return K::F32;
    case DataType::DOUBLE: return K::F64;
    case DataType::INT8: return K::S8;
    case DataType::INT16: return K::S16;
    case DataType::INT32: return K::S32;
    case DataType::INT64: return K::S64;
    case DataType::UINT8: return K::U8;
    case DataType::UINT16: return K::U16;
    case DataType::UINT32: return K::U32;
    case DataType::UINT64: return K::U64;
    default: return K::NONE;
  }
}

}  // namespace

const char* elementKindName(ElementKind kind) { return elementTypeInfo(kind).name; }

const ElementTypeInfo& elementTypeInfo(ElementKind kind) {
  const auto ordinal = static_cast<int>(kind);
  if (ordinal < 0 || ordinal >= kElementKindCount || kRows[ordinal].kind != kind) return kRows[0];
  return kRows[ordinal];
}

const ElementTypeInfo& elementTypeInfo(DataType type) { return elementTypeInfo(kindOf(type)); }

const char* mlirElementSpelling(DataType type, bool asStorage) {
  switch (elementKind(type)) {
    case K::BOOL: return asStorage ? "i8" : "i1";
    case K::F8E4M3FN:
    case K::F8E5M2: return asStorage ? "i8" : "";
    case K::F16: return "f16";
    case K::BF16: return "bf16";
    case K::F32: return "f32";
    case K::F64: return "f64";
    case K::S8:
    case K::U8: return "i8";
    case K::S16:
    case K::U16: return "i16";
    case K::S32:
    case K::U32: return "i32";
    case K::S64:
    case K::U64: return "i64";
    default: return "";
  }
}

const char* stableHloElementSpelling(DataType type) {
  switch (elementKind(type)) {
    case K::BOOL: return "i1";
    case K::F8E4M3FN: return "f8E4M3FN";
    case K::F8E5M2: return "f8E5M2";
    case K::F16: return "f16";
    case K::BF16: return "bf16";
    case K::F32: return "f32";
    case K::F64: return "f64";
    case K::S8: return "i8";
    case K::S16: return "i16";
    case K::S32: return "i32";
    case K::S64: return "i64";
    case K::U8: return "ui8";
    case K::U16: return "ui16";
    case K::U32: return "ui32";
    case K::U64: return "ui64";
    default: return "";
  }
}

const char* cudaCElementSpelling(DataType type) {
  switch (elementKind(type)) {
    case K::BOOL: return "bool";
    case K::F16: return "sd_half";
    case K::BF16: return "sd_bf16";
    case K::F32: return "float";
    case K::F64: return "double";
    case K::S8: return "int8_t";
    case K::S16: return "int16_t";
    case K::S32: return "int32_t";
    case K::S64: return "int64_t";
    case K::U8: return "uint8_t";
    case K::U16: return "uint16_t";
    case K::U32: return "uint32_t";
    case K::U64: return "uint64_t";
    // FP8 storage: the one-byte code, held as its unsigned byte. ADR-0154's
    // FP8 compositions (ConversionCompositions.h composeToFp8Bits /
    // composeFromFp8Bits) already generate the encode/decode arithmetic over
    // that byte, so the NVRTC prelude needs only this storage spelling — no
    // CUDA fp8 header (nvrtcCreateProgram has no default include path, the
    // same reason sd_half/sd_bf16 are hand-declared above).
    case K::F8E4M3FN: return "sd_fp8e4m3";
    case K::F8E5M2: return "sd_fp8e5m2";
    default: return "";
  }
}

const char* cudaCStorageSpelling(DataType type) {
  return elementKind(type) == K::BOOL ? "uint8_t" : cudaCElementSpelling(type);
}

const char* ptxMemorySuffix(DataType type) {
  switch (elementKind(type)) {
    case K::BOOL: return "u8";
    case K::F16:
    case K::BF16: return "b16";
    case K::F32: return "f32";
    case K::F64: return "f64";
    case K::S8: return "s8";
    // FP8 storage is one byte (ADR-0154): u8, the same suffix BOOL's byte uses.
    case K::F8E4M3FN:
    case K::F8E5M2:
    case K::U8: return "u8";
    case K::S16:
    case K::U16: return "b16";
    case K::S32:
    case K::U32: return "b32";
    case K::S64:
    case K::U64: return "b64";
    default: return "";
  }
}

int ptxIntegerContainerBits(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.isInteger()) return 0;
  return info.valueBits <= 16 ? 16 : info.valueBits;
}

DataType integerDataType(int bits, bool isSigned) {
  switch (bits) {
    case 8: return isSigned ? DataType::INT8 : DataType::UINT8;
    case 16: return isSigned ? DataType::INT16 : DataType::UINT16;
    case 32: return isSigned ? DataType::INT32 : DataType::UINT32;
    case 64: return isSigned ? DataType::INT64 : DataType::UINT64;
    default: return DataType::UNKNOWN;
  }
}

IntegralHolding integralHoldingOf(DataType type, bool oneBitTruth) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  IntegralHolding holding;
  if (info.isInteger()) {
    holding.bits = info.valueBits;
    holding.isSigned = !info.isUnsignedInteger();
    holding.type = type;
  } else if (info.isBool()) {
    holding.isBool = true;
    holding.isSigned = false;
    holding.bits = oneBitTruth ? info.valueBits : info.storageBits;
    holding.type = oneBitTruth ? DataType::BOOL : integerDataType(info.storageBits, false);
  }
  return holding;
}

bool conversionIsExact(DataType from, DataType to) {
  const ElementTypeInfo& source = elementTypeInfo(from);
  const ElementTypeInfo& target = elementTypeInfo(to);
  if (!source.known() || !target.known()) return false;
  if (from == to || source.isBool()) return true;
  if (target.isBool()) return false;
  if (source.isInteger()) {
    // Magnitude bits of the integer's largest value: a signed type spends one bit on the sign.
    const int magnitudeBits = source.valueBits - (source.isUnsignedInteger() ? 0 : 1);
    if (target.isFloat()) return magnitudeBits <= target.mantissaBits + 1;
    if (source.isUnsignedInteger())
      return target.isUnsignedInteger() ? source.valueBits <= target.valueBits : source.valueBits < target.valueBits;
    return !target.isUnsignedInteger() && source.valueBits <= target.valueBits;
  }
  // A float: only into a float that holds its whole exponent range and significand. With both at
  // least as wide, every subnormal of `from` is a value of `to` too.
  if (!source.isFloat() || !target.isFloat()) return false;
  if (source.hasInfinity && !target.hasInfinity) return false;
  return source.exponentBits <= target.exponentBits && source.mantissaBits <= target.mantissaBits;
}

}  // namespace kernelspec
}  // namespace sd
