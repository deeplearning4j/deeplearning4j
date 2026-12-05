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

#include <graph/kernelspec/ConversionCompositions.h>
#include <system/common.h>
#include <types/saturating_cast.h>

#include <cmath>
#include <string>

namespace sd {
namespace kernelspec {

namespace conversion_detail {
void throwConversion(const char* what) { THROW_EXCEPTION(what); }
}  // namespace conversion_detail

const char* conversionRuleName(ConversionRule rule) {
  switch (rule) {
    case ConversionRule::IDENTITY: return "IDENTITY";
    case ConversionRule::TO_BOOL: return "TO_BOOL";
    case ConversionRule::FROM_BOOL: return "FROM_BOOL";
    case ConversionRule::INTEGER_WRAP: return "INTEGER_WRAP";
    case ConversionRule::INTEGER_TO_FLOAT: return "INTEGER_TO_FLOAT";
    case ConversionRule::FLOAT_WIDEN: return "FLOAT_WIDEN";
    case ConversionRule::FLOAT_NARROW: return "FLOAT_NARROW";
    case ConversionRule::FP8_NARROW: return "FP8_NARROW";
    case ConversionRule::SATURATING_FLOAT_TO_INT: return "SATURATING_FLOAT_TO_INT";
    case ConversionRule::UNDEFINED: return "UNDEFINED";
  }
  return "?";
}

ConversionRule conversionRuleOf(DataType from, DataType to) {
  const ElementTypeInfo& source = elementTypeInfo(from);
  const ElementTypeInfo& target = elementTypeInfo(to);
  if (!source.known() || !target.known()) return ConversionRule::UNDEFINED;
  if (source.kind == target.kind) return ConversionRule::IDENTITY;
  if (target.isBool()) return ConversionRule::TO_BOOL;
  if (source.isBool()) return ConversionRule::FROM_BOOL;
  const bool sourceFp8 = source.isFloat() && source.storageBits == 8;
  const bool targetFp8 = target.isFloat() && target.storageBits == 8;
  if (source.isInteger()) {
    if (target.isInteger()) return ConversionRule::INTEGER_WRAP;
    return targetFp8 ? ConversionRule::FP8_NARROW : ConversionRule::INTEGER_TO_FLOAT;
  }
  // source is a float from here on. An FP8 value decodes exactly to FLOAT32 (composeFromFp8Bits) and then follows
  // the float rule, as native's sd_cast widens it to float (types/saturating_cast.h).
  if (target.isInteger()) return ConversionRule::SATURATING_FLOAT_TO_INT;
  if (targetFp8) return ConversionRule::FP8_NARROW;
  // Every FP8 value is exact in HALF, BFLOAT16, FLOAT32 and DOUBLE, as every
  // HALF / BFLOAT16 value is in FLOAT32 and DOUBLE.
  if (source.storageBits < target.storageBits) return ConversionRule::FLOAT_WIDEN;
  // DOUBLE -> FLOAT32 / 16-bit, FLOAT32 -> 16-bit, and HALF <-> BFLOAT16
  // (neither holds the other; the value widens to FLOAT32 exactly, then
  // rounds once).
  return ConversionRule::FLOAT_NARROW;
}

namespace {

template <typename IntZ>
void fillBounds(SaturatingConversionPlan& plan) {
  using Bounds = SaturatingIntBounds<IntZ>;
  plan.lower = Bounds::lower;
  plan.upperExclusive = Bounds::upperExclusive;
  plan.maxBits = static_cast<uint64_t>(Bounds::maxInt);
}

}  // namespace

SaturatingConversionPlan saturatingConversionPlan(DataType from, DataType to) {
  SaturatingConversionPlan plan;
  if (conversionRuleOf(from, to) != ConversionRule::SATURATING_FLOAT_TO_INT) return plan;
  switch (to) {
    case DataType::INT8: fillBounds<int8_t>(plan); break;
    case DataType::UINT8: fillBounds<uint8_t>(plan); break;
    case DataType::INT16: fillBounds<int16_t>(plan); break;
    case DataType::UINT16: fillBounds<uint16_t>(plan); break;
    case DataType::INT32: fillBounds<int32_t>(plan); break;
    case DataType::UINT32: fillBounds<uint32_t>(plan); break;
    case DataType::INT64: fillBounds<int64_t>(plan); break;
    case DataType::UINT64: fillBounds<uint64_t>(plan); break;
    default: return plan;
  }
  plan.valid = true;
  plan.source = from;
  plan.destination = to;
  // HALF / BFLOAT16 widen to FLOAT32 exactly (sd_cast); FLOAT32 and DOUBLE
  // clamp at their own width -- exactly the NATIVE_FLOAT "held as" widening
  // (ElementTypeTable.h). An FP8 code clamps in FLOAT32, the domain it decodes
  // to exactly (composeFromFp8Bits; sd_cast's IsNarrowFloatStorage branch).
  const ElementTypeInfo& source = elementTypeInfo(from);
  plan.floatType = source.isFloat() && source.storageBits == 8 ? DataType::FLOAT32 : source.heldAs;
  if (elementTypeInfo(to).valueBits < 32) {
    // max(Z) is exact in FLOAT32: clamp to it directly, no patch.
    plan.clampHigh = plan.upperExclusive - 1.0;
    plan.patchMax = false;
  } else {
    // upperExclusive is a power of two 2^k; the largest floatType value below
    // it is 2^k - 2^(k - p) with p the type's significand precision (24 / 53):
    // saturating_cast.h's hi - hi * (eps * 0.5), computed exactly.
    // Significand precision = explicit mantissa bits + the implicit leading bit
    // (ElementTypeTable.h's IEEE layout fields), not a hand-listed 53/24 pair.
    const int precision = elementTypeInfo(plan.floatType).mantissaBits + 1;
    int exponent = 0;
    std::frexp(plan.upperExclusive, &exponent);  // upperExclusive = 0.5 * 2^exponent
    const int k = exponent - 1;
    plan.clampHigh = std::ldexp(1.0, k) - std::ldexp(1.0, k - precision);
    plan.patchMax = true;
  }
  return plan;
}

StorageNarrowing storageNarrowingOf(DataType from, DataType to) {
  StorageNarrowing plan;
  const ConversionRule rule = conversionRuleOf(from, to);
  const ElementTypeInfo& source = elementTypeInfo(from);
  const ElementTypeInfo& target = elementTypeInfo(to);
  if (rule == ConversionRule::FLOAT_NARROW) {
    plan.valid = true;
    plan.throughOddFloat = from == DataType::DOUBLE && target.storageBits < 32;
    plan.nanBits = target.canonicalNanBits;
  } else if (rule == ConversionRule::INTEGER_TO_FLOAT) {
    plan.valid = true;
    plan.throughOddFloat = source.valueBits >= 32 && to == DataType::BFLOAT16;
  }
  return plan;
}

std::string conversionRejection(DataType from, DataType to, const ConversionPrimitiveSupport& support,
                                const char* laneName) {
  const std::string lane = laneName != nullptr ? laneName : "lane";
  const ElementTypeInfo& source = elementTypeInfo(from);
  const ElementTypeInfo& target = elementTypeInfo(to);
  const std::string pair = std::string(source.name) + " -> " + target.name;
  const ConversionRule rule = conversionRuleOf(from, to);
  if (rule == ConversionRule::UNDEFINED)
    return lane + " rejects the " + pair + " conversion: it has no portable native semantics";
  // Every conversion from or to FP8 -- widening and truth included -- runs
  // only through the byte-held FP8 compositions (composeToFp8Bits /
  // composeFromFp8Bits / composeFp8Truth / composeBoolToFp8Bits): no backend's
  // own FP8 element type reproduces types/float8.h on every target.
  const bool fp8Pair = (source.isFloat() && source.storageBits == 8) || (target.isFloat() && target.storageBits == 8);
  if (fp8Pair && rule != ConversionRule::IDENTITY) {
    if (!support.fp8)
      return lane + " has no exact types/float8.h conversion for " + pair +
             ": it does not hold FP8 as its byte through the FP8 compositions";
    if (!support.bitcast || !support.unsigned32)
      return lane + " cannot convert " + pair + " bit-exactly: the FP8 compositions need BITCAST and UINT32";
    if (target.isFloat() && target.canonicalNanBits != 0 && target.storageBits == 16 && !support.unsigned16)
      return lane + " cannot store the canonical " + target.name + " NaN for " + pair +
             ": pinning its bits needs UINT16 bit patterns";
  }
  if (!support.float64 && (from == DataType::DOUBLE || to == DataType::DOUBLE))
    return lane + " holds no DOUBLE value for the " + pair + " conversion";
  if (!support.integer64 && ((source.isInteger() && source.valueBits == 64) ||
                             (target.isInteger() && target.valueBits == 64)))
    return lane + " holds no 64-bit integer for the " + pair + " conversion";
  const StorageNarrowing narrowing = storageNarrowingOf(from, to);
  if (narrowing.throughOddFloat) {
    if (!support.bitcast)
      return lane + " cannot round " + pair + " once: rounding to odd through FLOAT32 needs BITCAST, which it lacks";
    if (!support.unsigned32)
      return lane + " cannot round " + pair + " once: rounding to odd through FLOAT32 needs UINT32 bit patterns";
    if (from == DataType::DOUBLE && !support.float64)
      return lane + " cannot round " + pair + " once: it holds no DOUBLE value";
  }
  if (narrowing.nanBits != 0 && (!support.bitcast || !support.unsigned16))
    return lane + " cannot store the canonical " + target.name +
           " NaN for " + pair + ": pinning its bits needs BITCAST and UINT16 bit patterns";
  return "";
}

}  // namespace kernelspec
}  // namespace sd
