/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/kernelspec/SpecialValueBits.h>

#include <graph/kernelspec/ElementTypeTable.h>
#include <system/common.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/float8.h>

#include <cstring>
#include <sstream>

namespace sd {
namespace kernelspec {
namespace {

const char* specialValueKindName(SpecialValueKind kind) {
  switch (kind) {
    case SpecialValueKind::QUIET_NAN: return "QUIET_NAN";
    case SpecialValueKind::POSITIVE_INFINITY: return "POSITIVE_INFINITY";
    case SpecialValueKind::NEGATIVE_INFINITY: return "NEGATIVE_INFINITY";
    case SpecialValueKind::NEGATIVE_ZERO: return "NEGATIVE_ZERO";
  }
  return "UNKNOWN_SPECIAL_VALUE_KIND";
}

}  // namespace

bool specialValueRepresentable(DataType type, SpecialValueKind kind) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!info.known() || !info.isFloat()) return false;
  if ((kind == SpecialValueKind::POSITIVE_INFINITY || kind == SpecialValueKind::NEGATIVE_INFINITY) &&
      !info.hasInfinity)
    return false;
  return true;
}

uint64_t specialValueBits(DataType type, SpecialValueKind kind) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (!specialValueRepresentable(type, kind)) {
    std::ostringstream message;
    message << "SpecialValueBits: " << (info.known() ? info.name : "UNKNOWN") << " cannot represent "
             << specialValueKindName(kind);
    THROW_EXCEPTION(message.str().c_str());
  }
  const uint64_t signBit = static_cast<uint64_t>(1) << (info.storageBits - 1);
  switch (kind) {
    case SpecialValueKind::NEGATIVE_ZERO:
      return signBit;
    case SpecialValueKind::POSITIVE_INFINITY:
    case SpecialValueKind::NEGATIVE_INFINITY: {
      const uint64_t exponentAllOnes = ((static_cast<uint64_t>(1) << info.exponentBits) - 1) << info.mantissaBits;
      return exponentAllOnes | (kind == SpecialValueKind::NEGATIVE_INFINITY ? signBit : uint64_t{0});
    }
    case SpecialValueKind::QUIET_NAN: {
      if (info.canonicalNanBits != 0) return static_cast<uint64_t>(info.canonicalNanBits);
      // FLOAT32 / DOUBLE: canonicalNanBits == 0 ("the computed NaN, never
      // pinned" -- ElementTypeTable.h). The one IEEE-754 quiet NaN every
      // platform this codebase builds for already produces for
      // std::numeric_limits<T>::quiet_NaN(): sign 0, exponent all-1s,
      // mantissa MSB (the quiet bit) set, every other mantissa bit 0.
      const uint64_t exponentAllOnes = ((static_cast<uint64_t>(1) << info.exponentBits) - 1) << info.mantissaBits;
      const uint64_t quietBit = static_cast<uint64_t>(1) << (info.mantissaBits - 1);
      return exponentAllOnes | quietBit;
    }
  }
  THROW_EXCEPTION("SpecialValueBits: unknown SpecialValueKind");
}

double specialValueAsDouble(DataType type, SpecialValueKind kind) {
  const uint64_t bits = specialValueBits(type, kind);  // THROWs first when unrepresentable.
  switch (elementKind(type)) {
    case ElementKind::F64: {
      double value;
      std::memcpy(&value, &bits, sizeof(value));
      return value;
    }
    case ElementKind::F32: {
      const uint32_t bits32 = static_cast<uint32_t>(bits);
      float value;
      std::memcpy(&value, &bits32, sizeof(value));
      return static_cast<double>(value);
    }
    // HALF / BFLOAT16 / FLOAT8 / FLOAT8_E5M2: constructed directly from the
    // bit pattern (never through a value-converting constructor, exactly
    // the fromBits() / Bits-wrapper idiom each type reserves for this), then
    // widened through that type's own `operator float()` -- the identical
    // widening every lane's NATIVE_FLOAT contract already performs, so the
    // double this returns is the exact value a lane holding this constant
    // in its FLOAT32 compute type would hold too.
    case ElementKind::F16:
      return static_cast<double>(static_cast<float>(::float16::fromBits(static_cast<uint16_t>(bits))));
    case ElementKind::BF16:
      return static_cast<double>(static_cast<float>(::bfloat16::fromBits(static_cast<uint16_t>(bits))));
    case ElementKind::F8E4M3FN:
      return static_cast<double>(
          static_cast<float>(sd::float8_e4m3(sd::quarter_e4m3{static_cast<unsigned char>(bits)})));
    case ElementKind::F8E5M2:
      return static_cast<double>(
          static_cast<float>(sd::float8_e5m2(sd::quarter_e5m2{static_cast<unsigned char>(bits)})));
    default: {
      std::ostringstream message;
      message << "SpecialValueBits: " << elementTypeInfo(type).name << " has no double widening for "
               << specialValueKindName(kind);
      THROW_EXCEPTION(message.str().c_str());
    }
  }
  return 0.0;
}

}  // namespace kernelspec
}  // namespace sd
