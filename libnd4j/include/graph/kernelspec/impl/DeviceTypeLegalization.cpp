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
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/DeviceProfileOverride.h>
#include <graph/kernelspec/DeviceTypeLegalization.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/LaneEngineNames.h>
#include <graph/kernelspec/MonotoneKey.h>
#include <graph/kernelspec/RouteVerdict.h>
#include <graph/kernelspec/SoftFloat32.h>
#include <graph/kernelspec/SoftFloat64.h>
#include <graph/kernelspec/SoftFloat64Math.h>
#include <types/float16.h>
#include <types/bfloat16.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <set>

namespace sd {
namespace kernelspec {

// ── 1. the plan ───────────────────────────────────────────────────────────────

DataType legalizedComputeType(const DeviceProfile& device, DataType compute) {
  if (compute == DataType::DOUBLE && device.legalizes(TypeLegalization::FP64_SOFT_EXACT)) return DataType::UINT64;
  return compute;
}

DataType legalizedStorageCarrier(const DeviceProfile& device, DataType storage) {
  if (storage == DataType::DOUBLE && device.legalizes(TypeLegalization::FP64_SOFT_EXACT)) return DataType::UINT64;
  return storage;
}

namespace {

// Adds the legalizations `device` applies to carry `type` to `mask`. `asStorage`: `type` is an operand's
// storage type (the packed and FP8 legalizations are storage's; the 64-bit ones are storage's and compute's).
void addTypeLegalizations(const DeviceProfile& device, DataType type, bool asStorage, TypeLegalizationMask& mask) {
  switch (type) {
    case DataType::DOUBLE:
      if (device.legalizes(TypeLegalization::FP64_SOFT_EXACT))
        mask |= typeLegalizationBit(TypeLegalization::FP64_SOFT_EXACT);
      break;
    case DataType::INT64:
    case DataType::UINT64:
      if (device.legalizes(TypeLegalization::INT64_WORD_PAIR))
        mask |= typeLegalizationBit(TypeLegalization::INT64_WORD_PAIR);
      break;
    case DataType::BOOL:
    case DataType::INT8:
    case DataType::UINT8:
      if (asStorage && device.legalizes(TypeLegalization::STORAGE8_PACKED))
        mask |= typeLegalizationBit(TypeLegalization::STORAGE8_PACKED);
      break;
    case DataType::FLOAT8:
    case DataType::FLOAT8_E5M2:
      if (!asStorage) break;
      if (device.legalizes(TypeLegalization::STORAGE8_PACKED))
        mask |= typeLegalizationBit(TypeLegalization::STORAGE8_PACKED);
      if (device.legalizes(TypeLegalization::FP8_WIDEN_NARROW))
        mask |= typeLegalizationBit(TypeLegalization::FP8_WIDEN_NARROW);
      break;
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::BFLOAT16:
      if (asStorage && device.legalizes(TypeLegalization::STORAGE16_PACKED))
        mask |= typeLegalizationBit(TypeLegalization::STORAGE16_PACKED);
      break;
    case DataType::HALF:
      // A HALF element on a device with no native HALF storage is its UINT16 code: it converts to and from FLOAT32 by
      // the central compositions (FP16_WIDEN_NARROW) and rides the device's 16-bit integer storage -- packed two to a
      // word when the device has none (STORAGE16_PACKED, which carries HALF only as that code, so it is planned only
      // with the conversion). A STORAGE type's legalizations: the compute type is FLOAT32.
      if (!asStorage || !device.legalizes(TypeLegalization::FP16_WIDEN_NARROW)) break;
      mask |= typeLegalizationBit(TypeLegalization::FP16_WIDEN_NARROW);
      if (device.legalizes(TypeLegalization::STORAGE16_PACKED))
        mask |= typeLegalizationBit(TypeLegalization::STORAGE16_PACKED);
      break;
    default: break;
  }
}

}  // namespace

std::string DeviceTypePlan::describe() const {
  std::string text;
  const auto add = [&text](const char* part) {
    if (!text.empty()) text += "; ";
    text += part;
  };
  if (applies(TypeLegalization::FP64_SOFT_EXACT))
    add("DOUBLE computes exactly from integer operations on its 64-bit pattern (FP64_SOFT_EXACT)");
  if (applies(TypeLegalization::INT64_WORD_PAIR)) add("64-bit integers run on 32-bit word pairs (INT64_WORD_PAIR)");
  if (applies(TypeLegalization::STORAGE8_PACKED)) add("8-bit storage packed four to a 32-bit word (STORAGE8_PACKED)");
  if (applies(TypeLegalization::STORAGE16_PACKED))
    add("16-bit storage packed two to a 32-bit word (STORAGE16_PACKED)");
  if (applies(TypeLegalization::FP8_WIDEN_NARROW))
    add("FP8 widens to FLOAT32 and narrows by round-to-nearest-even with saturation (FP8_WIDEN_NARROW)");
  if (applies(TypeLegalization::FP16_WIDEN_NARROW))
    add("HALF is its UINT16 code, widened to FLOAT32 and narrowed by round-to-nearest-even with native's NaN and "
        "overflow bits (FP16_WIDEN_NARROW)");
  return text;
}

DeviceTypePlan planDeviceTypes(const DeviceProfile& device, DataType compute, DataType storage) {
  DeviceTypePlan plan;
  plan.compute = compute;
  plan.storage = storage;
  plan.computeAs = legalizedComputeType(device, compute);
  plan.storageAs = legalizedStorageCarrier(device, storage);
  addTypeLegalizations(device, compute, /*asStorage=*/false, plan.legalizations);
  addTypeLegalizations(device, storage, /*asStorage=*/true, plan.legalizations);
  return plan;
}

// ── 2. reference arithmetic ───────────────────────────────────────────────────

WordPair wordPairOf(uint64_t value) {
  WordPair pair;
  pair.lo = static_cast<uint32_t>(value & 0xFFFFFFFFull);
  pair.hi = static_cast<uint32_t>(value >> 32);
  return pair;
}

uint64_t wordPairValue(const WordPair& value) {
  return (static_cast<uint64_t>(value.hi) << 32) | static_cast<uint64_t>(value.lo);
}

WordPair wordPairAdd(const WordPair& a, const WordPair& b) {
  WordPair sum;
  sum.lo = a.lo + b.lo;
  const uint32_t carry = sum.lo < a.lo ? 1u : 0u;
  sum.hi = a.hi + b.hi + carry;
  return sum;
}

WordPair wordPairSub(const WordPair& a, const WordPair& b) {
  WordPair difference;
  difference.lo = a.lo - b.lo;
  const uint32_t borrow = a.lo < b.lo ? 1u : 0u;
  difference.hi = a.hi - b.hi - borrow;
  return difference;
}

WordPair wordPairNeg(const WordPair& a) { return wordPairSub(WordPair(), a); }

namespace {

// The 64-bit product of two 32-bit words as (low, high), from 16-bit limbs: no 64-bit instruction.
void multiplyWords(uint32_t a, uint32_t b, uint32_t& lo, uint32_t& hi) {
  const uint32_t a0 = a & 0xFFFFu, a1 = a >> 16, b0 = b & 0xFFFFu, b1 = b >> 16;
  const uint32_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const uint32_t middle = (p00 >> 16) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
  lo = (p00 & 0xFFFFu) | (middle << 16);
  hi = p11 + (p01 >> 16) + (p10 >> 16) + (middle >> 16);
}

}  // namespace

WordPair wordPairMul(const WordPair& a, const WordPair& b) {
  WordPair product;
  uint32_t high = 0;
  multiplyWords(a.lo, b.lo, product.lo, high);
  product.hi = high + a.lo * b.hi + a.hi * b.lo;
  return product;
}

WordPair wordPairShl(const WordPair& a, uint32_t amount) {
  if (amount == 0) return a;
  WordPair shifted;
  if (amount < 32) {
    shifted.hi = (a.hi << amount) | (a.lo >> (32 - amount));
    shifted.lo = a.lo << amount;
  } else {
    shifted.hi = a.lo << (amount - 32);
    shifted.lo = 0;
  }
  return shifted;
}

WordPair wordPairShr(const WordPair& a, uint32_t amount, bool arithmetic) {
  if (amount == 0) return a;
  const uint32_t fill = arithmetic && (a.hi >> 31) != 0 ? 0xFFFFFFFFu : 0u;
  WordPair shifted;
  if (amount < 32) {
    shifted.lo = (a.lo >> amount) | (a.hi << (32 - amount));
    shifted.hi = (a.hi >> amount) | (fill << (32 - amount));
  } else {
    shifted.lo = (a.hi >> (amount - 32)) | (amount == 32 ? 0u : fill << (64 - amount));
    shifted.hi = fill;
  }
  return shifted;
}

bool wordPairUnsignedLess(const WordPair& a, const WordPair& b) {
  return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

bool wordPairSignedLess(const WordPair& a, const WordPair& b) {
  const bool aNegative = (a.hi >> 31) != 0, bNegative = (b.hi >> 31) != 0;
  if (aNegative != bNegative) return aNegative;
  return wordPairUnsignedLess(a, b);
}

void wordPairDivModUnsigned(const WordPair& dividend, const WordPair& divisor, WordPair& quotient,
                            WordPair& remainder) {
  WordPair q, r, n = dividend;
  for (int step = 0; step < 64; ++step) {
    // r = (r << 1) | the top bit of n. A remainder whose top bit was set before the shift is at least 2^63, so
    // the shifted value is at least 2^64 and so at least the divisor, whatever the divisor is: it always subtracts.
    const bool carried = (r.hi >> 31) != 0;
    r = wordPairShl(r, 1);
    r.lo |= n.hi >> 31;
    n = wordPairShl(n, 1);
    q = wordPairShl(q, 1);
    if (carried || !wordPairUnsignedLess(r, divisor)) {
      r = wordPairSub(r, divisor);
      q.lo |= 1u;
    }
  }
  quotient = q;
  remainder = r;
}

void wordPairDivModSigned(const WordPair& dividend, const WordPair& divisor, WordPair& quotient,
                          WordPair& remainder) {
  const bool negativeDividend = (dividend.hi >> 31) != 0, negativeDivisor = (divisor.hi >> 31) != 0;
  WordPair q, r;
  wordPairDivModUnsigned(negativeDividend ? wordPairNeg(dividend) : dividend,
                         negativeDivisor ? wordPairNeg(divisor) : divisor, q, r);
  quotient = negativeDividend != negativeDivisor ? wordPairNeg(q) : q;
  remainder = negativeDividend ? wordPairNeg(r) : r;
}

namespace {

// The number of leading zero bits of a nonzero 32-bit word (32 for zero), by halving.
int leadingZeros32(uint32_t value) {
  int count = 0;
  for (int shift : {16, 8, 4, 2, 1}) {
    if ((value >> (32 - shift)) == 0) {
      count += shift;
      value <<= shift;
    }
  }
  return value == 0 ? 32 : count;
}

}  // namespace

float wordPairToFloat(const WordPair& value, bool isSigned) {
  const bool negative = isSigned && (value.hi >> 31) != 0;
  const WordPair magnitude = negative ? wordPairNeg(value) : value;
  if (magnitude.hi == 0 && magnitude.lo == 0) return 0.0f;
  const int leading = magnitude.hi != 0 ? leadingZeros32(magnitude.hi) : 32 + leadingZeros32(magnitude.lo);
  const WordPair normalized = wordPairShl(magnitude, static_cast<uint32_t>(leading));
  // The top 24 bits are the significand; the next bit rounds and every lower bit is the sticky remainder.
  uint32_t significand = normalized.hi >> 8;
  const bool guard = ((normalized.hi >> 7) & 1u) != 0;
  const bool sticky = (normalized.hi & 0x7Fu) != 0 || normalized.lo != 0;
  if (guard && (sticky || (significand & 1u) != 0)) ++significand;
  int exponent = 127 + 63 - leading;
  if (significand == 0x1000000u) {  // rounded up to 2^24: renormalize
    significand >>= 1;
    ++exponent;
  }
  const uint32_t bits =
      (negative ? 0x80000000u : 0u) | (static_cast<uint32_t>(exponent) << 23) | (significand & 0x7FFFFFu);
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

WordPair wordPairFromFloat(float value, bool isSigned) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const bool negative = (bits >> 31) != 0;
  const int exponent = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  if (exponent < 0) return WordPair();  // |value| < 1 truncates to zero
  WordPair magnitude;
  magnitude.lo = (bits & 0x7FFFFFu) | 0x800000u;  // the value is significand * 2^(exponent - 23)
  magnitude = exponent >= 23 ? wordPairShl(magnitude, static_cast<uint32_t>(exponent - 23))
                             : wordPairShr(magnitude, static_cast<uint32_t>(23 - exponent), false);
  return isSigned && negative ? wordPairNeg(magnitude) : magnitude;
}

uint32_t packedLoad(const uint32_t* words, int64_t index, int bits) {
  const int64_t bitOffset = index * bits;
  const uint32_t mask = bits >= 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
  return (words[bitOffset / 32] >> static_cast<int>(bitOffset % 32)) & mask;
}

uint32_t packedStoreWord(uint32_t word, int64_t index, int bits, uint32_t value) {
  const int shift = static_cast<int>((index * bits) % 32);
  const uint32_t mask = bits >= 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u);
  return (word & ~(mask << shift)) | ((value & mask) << shift);
}

// ── 3. the catalog self-check ─────────────────────────────────────────────────

namespace {

// The capability whose absence `legalization` stands in for (typeLegalizationOfCapability's inverse).
DeviceCapability capabilityOfLegalization(TypeLegalization legalization) {
  switch (legalization) {
    case TypeLegalization::FP64_SOFT_EXACT: return DeviceCapability::FP64;
    case TypeLegalization::INT64_WORD_PAIR: return DeviceCapability::INT64;
    case TypeLegalization::STORAGE8_PACKED: return DeviceCapability::STORAGE8;
    case TypeLegalization::STORAGE16_PACKED: return DeviceCapability::STORAGE16;
    case TypeLegalization::FP8_WIDEN_NARROW: return DeviceCapability::FP8;
    // FP16_WIDEN_NARROW stands in for no single capability (the fact is the storage list not carrying HALF, which a
    // profile builder derives from several features); checkPolicy states its rule from the list and never asks here.
    case TypeLegalization::FP16_WIDEN_NARROW: break;
  }
  return DeviceCapability::FP64;
}

// The device a defect line names: the engine and the profile's id.
std::string cellText(const std::string& engine, const DeviceProfile& device) {
  return "engine=" + engine + " device=" + (device.deviceId.empty() ? std::string("(unnamed)") : device.deviceId);
}

// The type a statement over `storage` computes in: the 64-bit types compute in themselves, FP8, HALF and BFLOAT16
// widen to FLOAT32, every other narrow type computes in INT32.
DataType computeFor(DataType storage) {
  switch (storage) {
    case DataType::DOUBLE:
    case DataType::INT64:
    case DataType::UINT64: return storage;
    case DataType::FLOAT8:
    case DataType::FLOAT8_E5M2:
    case DataType::HALF:
    case DataType::BFLOAT16: return DataType::FLOAT32;
    default: return DataType::INT32;
  }
}

// The types a legalization can carry: the report's rows and the policy check's walk.
const DataType kLegalizable[] = {DataType::DOUBLE, DataType::INT64,       DataType::UINT64, DataType::BOOL,
                                 DataType::INT8,   DataType::UINT8,       DataType::FLOAT8, DataType::FLOAT8_E5M2,
                                 DataType::INT16,  DataType::UINT16,      DataType::BFLOAT16, DataType::HALF};

// Whether `device` runs a statement over `type` only because its engine legalizes something the type needs: the
// plan applies a legalization and every admission question (the type rule, the storage list, the compute list)
// answers yes.
bool admittedByLegalization(const DeviceProfile& device, const std::string& engine, DataType type) {
  const DataType compute = computeFor(type);
  if (!planDeviceTypes(device, compute, type).legalized()) return false;
  return deviceTypeRejection(device, compute, type, engine.c_str()).empty() && device.holdsStorage(type) &&
         device.computesIn(compute);
}

void checkPolicy(std::vector<std::string>& defects) {
  for (const std::string& engine : registeredLaneEngineNames()) {
    const TypeLegalizationMask declared = engineTypeLegalizations(engine);
    for (const DeviceProfile& device : coverageDeviceProfiles(engine)) {
      const std::string cell = cellText(engine, device);
      // legalizes() is exactly "the engine declared it and the device lacks the native capability" (the soft
      // binary64 also needs the 64-bit integers its pattern words are computed with: the device has INT64 or its
      // engine pairs them), and hasOrLegalizes() is has() or legalizes().
      for (int l = 0; l < kTypeLegalizationCount; ++l) {
        const auto legalization = static_cast<TypeLegalization>(l);
        const bool isDeclared = (declared & typeLegalizationBit(legalization)) != 0;
        if (legalization == TypeLegalization::FP16_WIDEN_NARROW) {
          // No single capability stands behind it: a device holds HALF natively exactly when its storage list carries
          // HALF (Vulkan: shaderFloat16 AND storageBuffer16BitAccess). So the bit holds when the engine declared it,
          // the device has a list (an unlisted profile holds every type), the list carries no HALF, and the device holds
          // the 16-bit integer storage the UINT16 code rides (its own, or the engine's packed words).
          const bool nativeHalf = std::find(device.storageTypes.begin(), device.storageTypes.end(), DataType::HALF) !=
                                  device.storageTypes.end();
          const bool expectedHalf =
              isDeclared && !device.storageTypes.empty() && !nativeHalf && device.holdsStorage(DataType::UINT16);
          if (device.legalizes(legalization) != expectedHalf)
            defects.push_back("DEVICE_TYPE_LEGALIZATION " + cell + " legalizes(FP16_WIDEN_NARROW) is " +
                              (device.legalizes(legalization) ? "true" : "false") + ", but the engine " +
                              (isDeclared ? "declares it" : "declares no such legalization") + " and the device " +
                              (nativeHalf ? "holds HALF natively" : "has no native HALF storage") +
                              (device.holdsStorage(DataType::UINT16) ? " and holds UINT16" : " and holds no UINT16"));
          if (device.legalizes(legalization) &&
              (!device.holdsStorage(DataType::HALF) || !device.computesIn(DataType::FLOAT32)))
            defects.push_back("DEVICE_TYPE_LEGALIZATION " + cell +
                              " legalizes FP16_WIDEN_NARROW but does not hold HALF and compute FLOAT32");
          continue;
        }
        const DeviceCapability capability = capabilityOfLegalization(legalization);
        const bool needsWords = legalization == TypeLegalization::FP64_SOFT_EXACT &&
                                !device.has(DeviceCapability::INT64) &&
                                (declared & typeLegalizationBit(TypeLegalization::INT64_WORD_PAIR)) == 0;
        const bool expected = isDeclared && !device.has(capability) && !needsWords;
        if (device.legalizes(legalization) != expected)
          defects.push_back("DEVICE_TYPE_LEGALIZATION " + cell + " legalizes(" + typeLegalizationName(legalization) +
                            ") is " + (device.legalizes(legalization) ? "true" : "false") + ", but the engine " +
                            (isDeclared ? "declares it" : "declares no such legalization") + " and the device " +
                            (device.has(capability) ? "has " : "lacks ") + deviceCapabilityName(capability));
        if (device.hasOrLegalizes(capability) != (device.has(capability) || expected))
          defects.push_back("DEVICE_TYPE_LEGALIZATION " + cell + " hasOrLegalizes(" + deviceCapabilityName(capability) +
                            ") disagrees with has() or legalizes()");
      }
      // The 64-bit types are ARITHMETIC: the type rule admits a compute exactly when the device has the capability or
      // its engine legalizes it, and a legalized 64-bit type is held and computed.
      const struct {
        DataType type;
        DeviceCapability capability;
        TypeLegalization legalization;
      } wide[] = {{DataType::DOUBLE, DeviceCapability::FP64, TypeLegalization::FP64_SOFT_EXACT},
                  {DataType::INT64, DeviceCapability::INT64, TypeLegalization::INT64_WORD_PAIR},
                  {DataType::UINT64, DeviceCapability::INT64, TypeLegalization::INT64_WORD_PAIR}};
      for (const auto& entry : wide) {
        const bool admits = device.has(entry.capability) || device.legalizes(entry.legalization);
        const RouteVerdict verdict = deviceTypeRejection(device, entry.type, entry.type, engine.c_str());
        if (verdict.empty() != admits)
          defects.push_back("DEVICE_TYPE_LEGALIZATION " + cell + " deviceTypeRejection(" +
                            DataTypeUtils::asString(entry.type) + ") " + (verdict.empty() ? "admits" : "declines") +
                            ", but the device " + (device.has(entry.capability) ? "has " : "lacks ") +
                            deviceCapabilityName(entry.capability) + " and the engine " +
                            (device.legalizes(entry.legalization) ? "legalizes" : "does not legalize") + " it");
        if (device.legalizes(entry.legalization) && (!device.holdsStorage(entry.type) || !device.computesIn(entry.type)))
          defects.push_back("DEVICE_TYPE_LEGALIZATION " + cell + " legalizes " +
                            typeLegalizationName(entry.legalization) + " but does not hold and compute " +
                            DataTypeUtils::asString(entry.type));
      }
      // 8- and 16-bit storage: the type rule admits it exactly when the device has its width's capability or the
      // engine packs it. A HALF element is an f16 value no integer packing carries as such, so it needs the
      // capability or the engine's FP16_WIDEN_NARROW (HALF carried as its UINT16 code, widened and narrowed by the
      // central compositions).
      const DataType narrow[] = {DataType::BOOL,  DataType::INT8,  DataType::UINT8,    DataType::FLOAT8,
                                 DataType::FLOAT8_E5M2, DataType::INT16, DataType::UINT16, DataType::BFLOAT16,
                                 DataType::HALF};
      for (const DataType type : narrow) {
        const int bits = elementTypeInfo(type).storageBits;
        const DeviceCapability capability = bits == 8 ? DeviceCapability::STORAGE8 : DeviceCapability::STORAGE16;
        const bool isHalf = type == DataType::HALF;
        const bool admits = device.has(capability) ||
                            (isHalf ? device.legalizes(TypeLegalization::FP16_WIDEN_NARROW)
                                    : device.hasOrLegalizes(capability));
        const RouteVerdict verdict = deviceTypeRejection(device, DataType::INT32, type, engine.c_str());
        if (verdict.empty() != admits)
          defects.push_back("DEVICE_TYPE_LEGALIZATION " + cell + " deviceTypeRejection(storage " +
                            DataTypeUtils::asString(type) + ") " + (verdict.empty() ? "admits" : "declines") +
                            ", but the device " + (device.has(capability) ? "has " : "lacks ") +
                            deviceCapabilityName(capability) +
                            (isHalf ? (device.legalizes(TypeLegalization::FP16_WIDEN_NARROW)
                                           ? " and its engine legalizes FP16_WIDEN_NARROW"
                                           : " and its engine does not legalize FP16_WIDEN_NARROW")
                                    : ""));
      }
      // A plan that applies a legalization never names a type the device then declines: every legalizable type the
      // plan legalizes is held and computed (the FP8 types also need their conversion capability, so they are
      // excluded from this walk when the device lacks it).
      for (const DataType type : kLegalizable) {
        const DataType compute = computeFor(type);
        const DeviceTypePlan plan = planDeviceTypes(device, compute, type);
        if (!plan.legalized() || plan.describe().empty())
          continue;
        const bool fp8 = type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2;
        if (fp8 && !device.hasOrLegalizes(DeviceCapability::FP8)) continue;
        const RouteVerdict verdict = deviceTypeRejection(device, compute, type, engine.c_str());
        if (!verdict.empty())
          defects.push_back("DEVICE_TYPE_LEGALIZATION " + cell + " plans [" + plan.describe() + "] for " +
                            DataTypeUtils::asString(type) + " yet declines it: " + verdict.text());
      }
    }
  }
}

// A fixed corpus of 64-bit words: the edges of both word halves, then xorshift values of every magnitude.
std::vector<uint64_t> wordCorpus() {
  std::vector<uint64_t> values = {0x0ull,
                                  0x1ull,
                                  0x2ull,
                                  0x3ull,
                                  0xFFFFFFFFull,
                                  0x100000000ull,
                                  0x7FFFFFFFull,
                                  0x80000000ull,
                                  0x7FFFFFFFFFFFFFFFull,
                                  0x8000000000000000ull,
                                  0xFFFFFFFFFFFFFFFFull,
                                  0xFFFFFFFFFFFFFFFEull,
                                  0x0000FFFF0000FFFFull,
                                  0x123456789ABCDEF0ull,
                                  10ull,
                                  1000ull,
                                  1000000007ull,
                                  0xFFFFFFFF00000000ull,
                                  0x00000001FFFFFFFFull};
  uint64_t state = 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < 96; ++i) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    values.push_back(state >> (i % 61));
  }
  return values;
}

std::string hexWord(uint64_t value) {
  char text[24];
  std::snprintf(text, sizeof(text), "0x%016llx", static_cast<unsigned long long>(value));
  return text;
}

void checkWordPairArithmetic(std::vector<std::string>& defects) {
  const std::vector<uint64_t> corpus = wordCorpus();
  const auto fail = [&defects](const char* what, uint64_t a, uint64_t b, uint64_t got, uint64_t expected) {
    defects.push_back(std::string("DEVICE_TYPE_LEGALIZATION word-pair ") + what + "(" + hexWord(a) + ", " + hexWord(b) +
                      ") = " + hexWord(got) + ", native 64-bit arithmetic gives " + hexWord(expected));
  };
  // One report per operation: a broken operation fails on most of the corpus, one line names it.
  bool failedRoundTrip = false, failedAdd = false, failedSub = false, failedMul = false, failedLess = false,
       failedDivU = false, failedDivS = false, failedShift = false, failedToFloat = false, failedFromFloat = false;
  for (const uint64_t a : corpus) {
    const WordPair wa = wordPairOf(a);
    if (!failedRoundTrip && wordPairValue(wa) != a) {
      failedRoundTrip = true;
      fail("round trip", a, 0, wordPairValue(wa), a);
    }
    if (!failedShift) {
      for (uint32_t amount = 0; amount < 64; ++amount) {
        const uint64_t left = wordPairValue(wordPairShl(wa, amount));
        const uint64_t right = wordPairValue(wordPairShr(wa, amount, false));
        const uint64_t arithmetic = wordPairValue(wordPairShr(wa, amount, true));
        const uint64_t arithmeticExpected = static_cast<uint64_t>(static_cast<int64_t>(a) >> amount);
        if (left != (a << amount)) {
          failedShift = true;
          fail("shl", a, amount, left, a << amount);
        } else if (right != (a >> amount)) {
          failedShift = true;
          fail("shr", a, amount, right, a >> amount);
        } else if (arithmetic != arithmeticExpected) {
          failedShift = true;
          fail("sar", a, amount, arithmetic, arithmeticExpected);
        }
        if (failedShift) break;
      }
    }
    // int -> float is the single-rounding (nearest even) conversion native's static_cast is.
    if (!failedToFloat && (wordPairToFloat(wa, true) != static_cast<float>(static_cast<int64_t>(a)) ||
                           wordPairToFloat(wa, false) != static_cast<float>(a))) {
      failedToFloat = true;
      defects.push_back("DEVICE_TYPE_LEGALIZATION word-pair wordPairToFloat(" + hexWord(a) +
                        ") differs from the nearest-even FLOAT32 of the 64-bit value");
    }
    // float -> int truncates toward zero: values of every magnitude the corpus word reaches, both signs.
    if (!failedFromFloat) {
      const float positive = static_cast<float>(static_cast<int64_t>(a >> 2));
      const float unsignedValue = static_cast<float>(a >> 1);
      if (wordPairValue(wordPairFromFloat(positive, true)) != static_cast<uint64_t>(static_cast<int64_t>(positive)) ||
          wordPairValue(wordPairFromFloat(-positive, true)) != static_cast<uint64_t>(static_cast<int64_t>(-positive)) ||
          wordPairValue(wordPairFromFloat(unsignedValue, false)) != static_cast<uint64_t>(unsignedValue)) {
        failedFromFloat = true;
        defects.push_back("DEVICE_TYPE_LEGALIZATION word-pair wordPairFromFloat near " + hexWord(a) +
                          " differs from the truncation toward zero of the float");
      }
    }
    for (const uint64_t b : corpus) {
      const WordPair wb = wordPairOf(b);
      if (!failedAdd && wordPairValue(wordPairAdd(wa, wb)) != a + b) {
        failedAdd = true;
        fail("add", a, b, wordPairValue(wordPairAdd(wa, wb)), a + b);
      }
      if (!failedSub && wordPairValue(wordPairSub(wa, wb)) != a - b) {
        failedSub = true;
        fail("sub", a, b, wordPairValue(wordPairSub(wa, wb)), a - b);
      }
      if (!failedMul && wordPairValue(wordPairMul(wa, wb)) != a * b) {
        failedMul = true;
        fail("mul", a, b, wordPairValue(wordPairMul(wa, wb)), a * b);
      }
      if (!failedLess && (wordPairUnsignedLess(wa, wb) != (a < b) ||
                          wordPairSignedLess(wa, wb) != (static_cast<int64_t>(a) < static_cast<int64_t>(b)))) {
        failedLess = true;
        fail("less", a, b, wordPairUnsignedLess(wa, wb) ? 1 : 0, a < b ? 1 : 0);
      }
      if (b == 0) continue;
      WordPair q, r;
      wordPairDivModUnsigned(wa, wb, q, r);
      if (!failedDivU && (wordPairValue(q) != a / b || wordPairValue(r) != a % b)) {
        failedDivU = true;
        fail("udiv", a, b, wordPairValue(q), a / b);
      }
      const int64_t sa = static_cast<int64_t>(a), sb = static_cast<int64_t>(b);
      if (sb == -1 && sa == std::numeric_limits<int64_t>::min()) continue;  // the one overflow: native is undefined
      wordPairDivModSigned(wa, wb, q, r);
      if (!failedDivS &&
          (static_cast<int64_t>(wordPairValue(q)) != sa / sb || static_cast<int64_t>(wordPairValue(r)) != sa % sb)) {
        failedDivS = true;
        fail("sdiv", a, b, wordPairValue(q), static_cast<uint64_t>(sa / sb));
      }
    }
  }
  // float -> int truncation of the fractions and boundaries a word corpus does not reach.
  if (!failedFromFloat) {
    const float samples[] = {0.0f,     0.5f,       0.99999994f, 1.0f,         1.5f,          2.75f,
                             123456.789f, 8388607.5f, 16777216.0f, 16777218.0f, 1.0e10f,       4.0e18f,
                             9.2e18f};
    for (const float sample : samples) {
      if (wordPairValue(wordPairFromFloat(sample, true)) != static_cast<uint64_t>(static_cast<int64_t>(sample)) ||
          wordPairValue(wordPairFromFloat(-sample, true)) != static_cast<uint64_t>(static_cast<int64_t>(-sample)) ||
          wordPairValue(wordPairFromFloat(sample, false)) != static_cast<uint64_t>(sample)) {
        defects.push_back("DEVICE_TYPE_LEGALIZATION word-pair wordPairFromFloat(" + std::to_string(sample) +
                          ") differs from the truncation toward zero of the float");
        break;
      }
    }
  }
}

// Byte `k` of the little-endian image of `words`: the oracle the packed index arithmetic is held to, independent of
// the host's byte order.
uint32_t imageByte(const uint32_t* words, int k) { return (words[k / 4] >> (8 * (k % 4))) & 0xFFu; }

void checkPackedStorage(std::vector<std::string>& defects) {
  // Sixteen words (64 bytes): 64 byte elements or 32 half-word elements.
  uint32_t words[16];
  uint64_t state = 0xD1B54A32D192ED03ull;
  for (uint32_t& word : words) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    word = static_cast<uint32_t>(state >> 16);
  }
  for (const int bits : {8, 16}) {
    const int elements = 512 / bits;
    const int width = bits / 8;
    for (int index = 0; index < elements; ++index) {
      uint32_t expected = 0;
      for (int byte = 0; byte < width; ++byte) expected |= imageByte(words, index * width + byte) << (8 * byte);
      if (packedLoad(words, index, bits) != expected) {
        defects.push_back("DEVICE_TYPE_LEGALIZATION packed " + std::to_string(bits) + "-bit load of element " +
                          std::to_string(index) + " differs from the bytes of the same buffer");
        return;
      }
      // Storing a value changes that element only, and keeps its low `bits` (a wider value is masked, never carried).
      const uint32_t value = (0xA5C3E1F7u >> (index % 5)) ^ (static_cast<uint32_t>(index) * 2654435761u);
      uint32_t edited[16];
      std::copy(words, words + 16, edited);
      const int64_t wordIndex = static_cast<int64_t>(index) * bits / 32;
      edited[wordIndex] = packedStoreWord(words[wordIndex], index, bits, value);
      const uint32_t kept = bits == 8 ? (value & 0xFFu) : (value & 0xFFFFu);
      for (int k = 0; k < 64; ++k) {
        const bool inElement = k >= index * width && k < (index + 1) * width;
        const uint32_t expectedByte = inElement ? ((kept >> (8 * (k - index * width))) & 0xFFu) : imageByte(words, k);
        if (imageByte(edited, k) != expectedByte) {
          defects.push_back("DEVICE_TYPE_LEGALIZATION packed " + std::to_string(bits) + "-bit store of element " +
                            std::to_string(index) + " changed byte " + std::to_string(k) + " it must not touch or " +
                            "kept the wrong bits");
          return;
        }
      }
    }
  }
}

// ── the central soft binary64, on the host ────────────────────────────────────────────────────────────────────────

// SoftFloat64.h's word primitives over plain uint64_t: a boolean is the word 0 / 1, every shift is total (an amount of
// 64 or more shifts everything out), a counted loop is unrolled. The host instantiation of the algorithms the MLIR
// (Vulkan, Level Zero), StableHLO and MLX lanes instantiate over their own words; checkSoftFloat64 holds it to native
// double and float BIT FOR BIT, so the one algorithm every lane lowers through is the one verified here.
struct HostWordPrims {
  using Value = uint64_t;
  uint64_t c(uint64_t v) const { return v; }
  uint64_t bConst(bool b) const { return b ? 1ULL : 0ULL; }
  uint64_t Add(uint64_t a, uint64_t b) const { return a + b; }
  uint64_t Sub(uint64_t a, uint64_t b) const { return a - b; }
  uint64_t Mul(uint64_t a, uint64_t b) const { return a * b; }
  uint64_t And(uint64_t a, uint64_t b) const { return a & b; }
  uint64_t Or(uint64_t a, uint64_t b) const { return a | b; }
  uint64_t Xor(uint64_t a, uint64_t b) const { return a ^ b; }
  // The Prims contract is "every shift amount is in [0, 63]" (SoftFloat64.h); the host self-check enforces it, so an
  // out-of-contract shift throws instead of totalizing (a device shift of an oversize amount is undefined behavior the
  // algorithm must never reach).
  static uint64_t shiftAmount(uint64_t s) {
    if (s >= 64) THROW_EXCEPTION("HostWordPrims: a shift amount outside the Prims contract [0, 63]");
    return s;
  }
  uint64_t Shl(uint64_t a, uint64_t s) const { return a << shiftAmount(s); }
  uint64_t Shru(uint64_t a, uint64_t s) const { return a >> shiftAmount(s); }
  uint64_t Shrs(uint64_t a, uint64_t s) const {
    const int64_t v = static_cast<int64_t>(a);
    return static_cast<uint64_t>(v >> shiftAmount(s));
  }
  uint64_t Eq(uint64_t a, uint64_t b) const { return a == b ? 1ULL : 0ULL; }
  uint64_t Ne(uint64_t a, uint64_t b) const { return a != b ? 1ULL : 0ULL; }
  uint64_t Ult(uint64_t a, uint64_t b) const { return a < b ? 1ULL : 0ULL; }
  uint64_t Ugt(uint64_t a, uint64_t b) const { return a > b ? 1ULL : 0ULL; }
  uint64_t Uge(uint64_t a, uint64_t b) const { return a >= b ? 1ULL : 0ULL; }
  uint64_t Slt(uint64_t a, uint64_t b) const { return static_cast<int64_t>(a) < static_cast<int64_t>(b) ? 1ULL : 0ULL; }
  uint64_t Sle(uint64_t a, uint64_t b) const { return static_cast<int64_t>(a) <= static_cast<int64_t>(b) ? 1ULL : 0ULL; }
  uint64_t Sgt(uint64_t a, uint64_t b) const { return static_cast<int64_t>(a) > static_cast<int64_t>(b) ? 1ULL : 0ULL; }
  uint64_t Sge(uint64_t a, uint64_t b) const { return static_cast<int64_t>(a) >= static_cast<int64_t>(b) ? 1ULL : 0ULL; }
  uint64_t Sel(uint64_t cond, uint64_t t, uint64_t f) const { return cond != 0 ? t : f; }
  uint64_t bAnd(uint64_t a, uint64_t b) const { return (a != 0 && b != 0) ? 1ULL : 0ULL; }
  uint64_t bOr(uint64_t a, uint64_t b) const { return (a != 0 || b != 0) ? 1ULL : 0ULL; }
  uint64_t bNot(uint64_t a) const { return a == 0 ? 1ULL : 0ULL; }
  std::vector<uint64_t> loop(int64_t trips, const std::vector<uint64_t>& inits,
                             const std::function<std::vector<uint64_t>(const std::vector<uint64_t>&)>& body) const {
    return unrolledLoop<uint64_t>(trips, inits, body);
  }
};

using HostSoft = SoftFloat64<HostWordPrims>;

// The thread's floating-point environment reset to the default for the scope: another library's flush-to-zero /
// denormals-are-zero mode on this thread would change NATIVE's subnormal results, never the soft binary64's, and the
// oracle must be native's IEEE arithmetic.
class HostFenvScope {
 public:
  HostFenvScope() {
    std::fegetenv(&saved_);
    std::fesetenv(FE_DFL_ENV);
  }
  ~HostFenvScope() { std::fesetenv(&saved_); }
  HostFenvScope(const HostFenvScope&) = delete;
  HostFenvScope& operator=(const HostFenvScope&) = delete;

 private:
  std::fenv_t saved_;
};

uint64_t doubleBits(double value) {
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

double bitsDouble(uint64_t bits) {
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

uint64_t floatPattern(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float patternFloat(uint64_t pattern) {
  const uint32_t bits = static_cast<uint32_t>(pattern);
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

bool isNaNPattern(uint64_t pattern, const SoftFloatFormat& format) {
  return (pattern & format.magnitude()) > format.infBits();
}

// Equal patterns, except that a NaN matches any NaN: IEEE leaves a NaN's payload and sign unspecified, and every lane
// tests isNaN, never a payload (SoftFloat64.h, "NaN results").
bool samePattern(uint64_t got, uint64_t expected, const SoftFloatFormat& format) {
  return isNaNPattern(expected, format) ? isNaNPattern(got, format) : got == expected;
}

// An arith.cmpf predicate evaluated by native comparisons.
bool nativeCompare(SoftFloatPredicate predicate, double x, double y) {
  const bool unordered = std::isnan(x) || std::isnan(y);
  switch (predicate) {
    case SoftFloatPredicate::AlwaysFalse: return false;
    case SoftFloatPredicate::OEQ: return x == y;
    case SoftFloatPredicate::OGT: return x > y;
    case SoftFloatPredicate::OGE: return x >= y;
    case SoftFloatPredicate::OLT: return x < y;
    case SoftFloatPredicate::OLE: return x <= y;
    case SoftFloatPredicate::ONE: return !unordered && x != y;
    case SoftFloatPredicate::ORD: return !unordered;
    case SoftFloatPredicate::UEQ: return unordered || x == y;
    case SoftFloatPredicate::UGT: return unordered || x > y;
    case SoftFloatPredicate::UGE: return unordered || x >= y;
    case SoftFloatPredicate::ULT: return unordered || x < y;
    case SoftFloatPredicate::ULE: return unordered || x <= y;
    case SoftFloatPredicate::UNE: return unordered || x != y;
    case SoftFloatPredicate::UNO: return unordered;
    case SoftFloatPredicate::AlwaysTrue: return true;
  }
  return false;
}

// maximumf / minimumf (a NaN propagates) and maxnumf / minnumf (a NaN is skipped), with -0 below +0.
double nativeMaxMin(double x, double y, bool maximum, bool propagateNaN) {
  const bool nanX = std::isnan(x), nanY = std::isnan(y);
  if (propagateNaN && (nanX || nanY)) return std::numeric_limits<double>::quiet_NaN();
  if (nanX && nanY) return x;
  if (nanX) return y;
  if (nanY) return x;
  if (x == y) {
    if (x != 0.0) return x;
    const bool negativeX = std::signbit(x), negativeY = std::signbit(y);
    if (maximum) return (!negativeX || !negativeY) ? 0.0 : -0.0;
    return (negativeX || negativeY) ? -0.0 : 0.0;
  }
  return maximum ? (x > y ? x : y) : (x < y ? x : y);
}

// The format's value nearest `x` (round to nearest even) as its bit pattern in the low bits of a word, computed with
// floating-point scaling and nearbyint: an algorithm independent of the soft binary64's integer rounding, so the two
// cannot share a defect. A NaN gives a quiet NaN (only its class is compared).
uint64_t nativeNarrow(double x, const SoftFloatFormat& format) {
  const int fraction = format.fraction;
  const uint64_t sign = std::signbit(x) ? format.signBit() : 0ULL;
  if (std::isnan(x)) return sign | format.quietNaN();
  const double magnitude = std::fabs(x);
  if (std::isinf(magnitude)) return sign | format.infBits();
  if (magnitude == 0.0) return sign;
  const int bias = format.bias();
  const int minExponent = 1 - bias;
  const int quantum = std::max(std::ilogb(magnitude), minExponent) - fraction;  // the spacing is 2^quantum
  const double rounded = std::ldexp(std::nearbyint(std::ldexp(magnitude, -quantum)), quantum);
  if (rounded >= std::ldexp(1.0, bias + 1)) return sign | format.infBits();
  if (rounded < std::ldexp(1.0, minExponent))  // subnormal or zero: the count of quanta is the fraction field
    return sign | static_cast<uint64_t>(std::ldexp(rounded, fraction - minExponent));
  const int exponent = std::ilogb(rounded);
  const uint64_t significand = static_cast<uint64_t>(std::ldexp(rounded, fraction - exponent));
  return sign | (static_cast<uint64_t>(exponent + bias) << fraction) | (significand - (1ULL << fraction));
}

// The exact binary64 value of a bit pattern of `format`.
double nativeExtend(uint64_t pattern, const SoftFloatFormat& format) {
  const bool negative = (pattern & format.signBit()) != 0;
  const uint64_t exponentField = (pattern >> format.fraction) & format.maxExponent();
  const uint64_t fractionField = pattern & ((1ULL << format.fraction) - 1ULL);
  const int bias = format.bias();
  double magnitude;
  if (exponentField == format.maxExponent())
    magnitude = fractionField != 0 ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
  else if (exponentField == 0)
    magnitude = std::ldexp(static_cast<double>(fractionField), 1 - bias - format.fraction);
  else
    magnitude = std::ldexp(static_cast<double>(fractionField | (1ULL << format.fraction)),
                           static_cast<int>(exponentField) - bias - format.fraction);
  return negative ? -magnitude : magnitude;
}

// fptosi / fptoui to `width` bits as native truncation, with the saturation and NaN-is-zero rule of SoftFloat64.h's
// toInteger (the word is the sign-extended / zero-extended result).
uint64_t nativeToInteger(double value, int width, bool isSigned) {
  if (std::isnan(value)) return 0ULL;
  const double truncated = std::trunc(value);
  if (isSigned) {
    const double limit = std::ldexp(1.0, width - 1);
    const int64_t highest = width == 64 ? std::numeric_limits<int64_t>::max() : (int64_t{1} << (width - 1)) - 1;
    const int64_t lowest = width == 64 ? std::numeric_limits<int64_t>::min() : -(int64_t{1} << (width - 1));
    if (truncated >= limit) return static_cast<uint64_t>(highest);
    if (truncated <= -limit) return static_cast<uint64_t>(lowest);
    return static_cast<uint64_t>(static_cast<int64_t>(truncated));
  }
  const double limit = std::ldexp(1.0, width);
  const uint64_t highest = width == 64 ? ~0ULL : (1ULL << width) - 1ULL;
  if (truncated < 0.0) return 0ULL;
  if (truncated >= limit) return highest;
  return static_cast<uint64_t>(truncated);
}

// The fixed operand corpora: edge values, then pseudo-random values of every kind.
struct SoftCorpus {
  std::vector<uint64_t> specials;  // edge values: zeros, infinities, NaNs, subnormals, ties, extremes
  std::vector<uint64_t> values;    // specials, then pseudo-random patterns of every kind
  std::vector<std::pair<uint64_t, uint64_t>> pairs;
  std::vector<std::array<uint64_t, 3>> triples;
};

SoftCorpus buildSoftCorpus() {
  SoftCorpus corpus;
  corpus.specials = {0x0000000000000000ull, 0x8000000000000000ull,  // +-0
                     0x3FF0000000000000ull, 0xBFF0000000000000ull,  // +-1
                     0x4000000000000000ull, 0xC000000000000000ull,  // +-2
                     0x3FE0000000000000ull, 0xBFE0000000000000ull,  // +-0.5
                     0x7FF0000000000000ull, 0xFFF0000000000000ull,  // +-infinity
                     0x7FF8000000000000ull, 0xFFF8000000000000ull,  // quiet NaNs
                     0x7FF0000000000001ull, 0x7FF4000000000000ull,  // signaling NaNs
                     0x0000000000000001ull, 0x8000000000000001ull,  // smallest subnormals
                     0x000FFFFFFFFFFFFFull, 0x0008000000000000ull,  // largest subnormal, 2^-1023
                     0x0010000000000000ull, 0x8010000000000000ull,  // smallest normals
                     0x7FEFFFFFFFFFFFFFull, 0xFFEFFFFFFFFFFFFFull,  // largest finite
                     0x7FE0000000000000ull, 0x3CA0000000000000ull,  // 2^1023, 2^-53
                     0x400921FB54442D18ull, 0x3FB999999999999Aull,  // pi, 0.1
                     0x3FD5555555555555ull, 0x4059000000000000ull,  // 1/3, 100
                     0x4340000000000000ull, 0x4340000000000001ull,  // 2^53, 2^53 + 2
                     0x433FFFFFFFFFFFFFull, 0x4330000000000001ull,  // 2^53 - 1, 2^52 + 1
                     0x432FFFFFFFFFFFFFull, 0x3FF0000000000001ull,  // 2^52 - 0.5, 1 + 2^-52
                     0x3FEFFFFFFFFFFFFFull, 0x3FDFFFFFFFFFFFFFull,  // 1 - 2^-53, 0.49999999999999994
                     0x3FE0000000000001ull, 0x3FF8000000000000ull,  // 0.5 + 2^-53, 1.5
                     0x4004000000000000ull, 0xC004000000000000ull,  // 2.5, -2.5
                     0x43E0000000000000ull, 0xC3E0000000000000ull,  // 2^63, -2^63
                     0x43F0000000000000ull, 0x41DFFFFFFFC00000ull,  // 2^64, 2^31 - 1
                     0x36A0000000000000ull, 0x47EFFFFFE0000000ull};  // 2^-149, FLT_MAX
  uint64_t state = 0x9E3779B97F4A7C15ull;
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  corpus.values = corpus.specials;
  for (int i = 0; i < 96; ++i) corpus.values.push_back(next());  // any sign, exponent and fraction
  for (int i = 0; i < 160; ++i) {  // moderate magnitudes: sums, products and quotients stay finite, so rounding is tested
    const uint64_t sign = next() & 0x8000000000000000ull;
    corpus.values.push_back(sign | ((983ULL + next() % 81ULL) << 52) | (next() & 0xFFFFFFFFFFFFFull));
  }
  for (int i = 0; i < 64; ++i) {  // short fractions: exact results and ties
    const double numerator = static_cast<double>(static_cast<int64_t>(next() % 4001ULL) - 2000);
    corpus.values.push_back(doubleBits(numerator / static_cast<double>(1 << (next() % 13ULL))));
  }
  for (int i = 0; i < 64; ++i) {  // subnormals and the first binades above them
    const uint64_t sign = next() & 0x8000000000000000ull;
    const uint64_t fraction = next() & 0xFFFFFFFFFFFFFull;
    corpus.values.push_back(i % 2 == 0 ? (sign | (fraction >> (next() % 40ULL)))
                                       : (sign | ((1ULL + next() % 3ULL) << 52) | fraction));
  }
  const size_t specialCount = corpus.specials.size();
  for (size_t i = 0; i < specialCount; ++i)
    for (size_t j = 0; j < specialCount; ++j) corpus.pairs.emplace_back(corpus.specials[i], corpus.specials[j]);
  const auto pick = [&]() { return corpus.values[next() % corpus.values.size()]; };
  for (int i = 0; i < 2400; ++i) {
    const uint64_t a = pick();
    corpus.pairs.emplace_back(a, pick());
  }
  // Operands of nearly equal magnitude (cancellation) and of exponents a few to sixty apart (alignment and the sticky bit).
  const int64_t exponentShifts[] = {0, 1, -1, 2, -2, 51, 52, 53, 54, 55, -52, -53, -54, 60, -60};
  for (int i = 0; i < 1800; ++i) {
    const uint64_t a = pick();
    const int64_t exponent = static_cast<int64_t>((a >> 52) & 0x7FF);
    const int64_t shifted = exponent + exponentShifts[next() % 15ULL];
    if (exponent == 0 || exponent == 0x7FF || shifted < 1 || shifted > 2046) continue;
    uint64_t b = (a & 0x800FFFFFFFFFFFFFull) | (static_cast<uint64_t>(shifted) << 52);
    if (next() % 4ULL == 0) b ^= next() & 0xFFULL;
    if (next() & 1ULL) b ^= 0x8000000000000000ull;
    corpus.pairs.emplace_back(a, b);
  }
  // Fused multiply-add: every edge triple over the first sixteen specials, random triples, and cancellations
  // z = -(x * y) +- a few ulps (the result is the rounding error of the product, a deep cancellation).
  for (size_t i = 0; i < 16; ++i)
    for (size_t j = 0; j < 16; ++j)
      for (size_t k = 0; k < 16; ++k)
        corpus.triples.push_back({corpus.specials[i], corpus.specials[j], corpus.specials[k]});
  for (int i = 0; i < 2000; ++i) {
    const uint64_t x = pick(), y = pick();
    corpus.triples.push_back({x, y, pick()});
  }
  for (int i = 0; i < 1500; ++i) {
    const uint64_t x = pick(), y = pick();
    const double product = bitsDouble(x) * bitsDouble(y);
    const uint64_t z = doubleBits(-product) + (next() % 5ULL) - 2ULL;
    corpus.triples.push_back({x, y, z});
  }
  return corpus;
}

// Every operation of SoftFloat64.h the lowerings use, against native arithmetic, bit for bit. One defect line per
// operation (a broken one fails on most of the corpus).
void checkSoftFloat64(std::vector<std::string>& defects) {
  const HostFenvScope environment;
  HostSoft soft;
  const SoftCorpus corpus = buildSoftCorpus();
  std::set<std::string> reported;
  const auto fail = [&](const std::string& operation, const std::string& detail) {
    if (reported.insert(operation).second) defects.push_back("DEVICE_TYPE_LEGALIZATION soft-f64 " + operation + detail);
  };
  const auto text = [](uint64_t got, uint64_t expected) {
    return " = " + hexWord(got) + ", native gives " + hexWord(expected);
  };

  // binary64 arithmetic
  const auto binary = [&](const char* name, const std::function<uint64_t(uint64_t, uint64_t)>& softOp,
                          const std::function<double(double, double)>& nativeOp) {
    for (const auto& pair : corpus.pairs) {
      const uint64_t got = softOp(pair.first, pair.second);
      const uint64_t expected = doubleBits(nativeOp(bitsDouble(pair.first), bitsDouble(pair.second)));
      if (!samePattern(got, expected, kSoftF64)) {
        fail(name, "(" + hexWord(pair.first) + ", " + hexWord(pair.second) + ")" + text(got, expected));
        return;
      }
    }
  };
  binary("add", [&](uint64_t x, uint64_t y) { return soft.add(x, y); }, [](double x, double y) { return x + y; });
  binary("sub", [&](uint64_t x, uint64_t y) { return soft.sub(x, y); }, [](double x, double y) { return x - y; });
  binary("mul", [&](uint64_t x, uint64_t y) { return soft.mul(x, y); }, [](double x, double y) { return x * y; });
  binary("div", [&](uint64_t x, uint64_t y) { return soft.div(x, y); }, [](double x, double y) { return x / y; });
  const struct {
    const char* name;
    bool maximum;
    bool propagateNaN;
  } extrema[] = {{"maximum", true, true}, {"minimum", false, true}, {"maxnum", true, false}, {"minnum", false, false}};
  for (const auto& extremum : extrema) {
    binary(extremum.name,
           [&](uint64_t x, uint64_t y) { return soft.maxMin(x, y, extremum.maximum, extremum.propagateNaN); },
           [&](double x, double y) { return nativeMaxMin(x, y, extremum.maximum, extremum.propagateNaN); });
  }
  const auto unary = [&](const char* name, const std::vector<uint64_t>& inputs,
                         const std::function<uint64_t(uint64_t)>& softOp, const std::function<double(double)>& nativeOp) {
    for (const uint64_t input : inputs) {
      const uint64_t got = softOp(input);
      const uint64_t expected = doubleBits(nativeOp(bitsDouble(input)));
      if (!samePattern(got, expected, kSoftF64)) {
        fail(name, "(" + hexWord(input) + ")" + text(got, expected));
        return;
      }
    }
  };
  unary("sqrt", corpus.values, [&](uint64_t x) { return soft.sqrt(x); }, [](double x) { return std::sqrt(x); });
  unary("rsqrt", corpus.values, [&](uint64_t x) { return soft.rsqrt(x); }, [](double x) { return 1.0 / std::sqrt(x); });
  unary("neg", corpus.values, [&](uint64_t x) { return soft.negf(x); }, [](double x) { return -x; });
  unary("abs", corpus.values, [&](uint64_t x) { return soft.absf(x); }, [](double x) { return std::fabs(x); });
  const struct {
    const char* name;
    SoftFloatRounding mode;
    double (*native)(double);
  } roundings[] = {{"trunc", SoftFloatRounding::TRUNC, [](double x) { return std::trunc(x); }},
                   {"floor", SoftFloatRounding::FLOOR, [](double x) { return std::floor(x); }},
                   {"ceil", SoftFloatRounding::CEIL, [](double x) { return std::ceil(x); }},
                   {"round", SoftFloatRounding::ROUND_AWAY, [](double x) { return std::round(x); }},
                   {"roundeven", SoftFloatRounding::ROUND_EVEN, [](double x) { return std::nearbyint(x); }}};
  for (const auto& rounding : roundings)
    unary(rounding.name, corpus.values, [&](uint64_t x) { return soft.roundIntegral(x, rounding.mode); },
          [&](double x) { return rounding.native(x); });
  for (const auto& triple : corpus.triples) {
    const uint64_t got = soft.fma(triple[0], triple[1], triple[2]);
    const uint64_t expected =
        doubleBits(std::fma(bitsDouble(triple[0]), bitsDouble(triple[1]), bitsDouble(triple[2])));
    if (!samePattern(got, expected, kSoftF64)) {
      fail("fma", "(" + hexWord(triple[0]) + ", " + hexWord(triple[1]) + ", " + hexWord(triple[2]) + ")" +
                      text(got, expected));
      break;
    }
  }

  // every comparison predicate
  const struct {
    const char* name;
    SoftFloatPredicate predicate;
  } predicates[] = {{"cmp.oeq", SoftFloatPredicate::OEQ}, {"cmp.ogt", SoftFloatPredicate::OGT},
                    {"cmp.oge", SoftFloatPredicate::OGE}, {"cmp.olt", SoftFloatPredicate::OLT},
                    {"cmp.ole", SoftFloatPredicate::OLE}, {"cmp.one", SoftFloatPredicate::ONE},
                    {"cmp.ord", SoftFloatPredicate::ORD}, {"cmp.ueq", SoftFloatPredicate::UEQ},
                    {"cmp.ugt", SoftFloatPredicate::UGT}, {"cmp.uge", SoftFloatPredicate::UGE},
                    {"cmp.ult", SoftFloatPredicate::ULT}, {"cmp.ule", SoftFloatPredicate::ULE},
                    {"cmp.une", SoftFloatPredicate::UNE}, {"cmp.uno", SoftFloatPredicate::UNO}};
  for (const auto& entry : predicates) {
    for (const auto& pair : corpus.pairs) {
      const bool got = soft.compare(entry.predicate, pair.first, pair.second) != 0;
      if (got != nativeCompare(entry.predicate, bitsDouble(pair.first), bitsDouble(pair.second))) {
        fail(entry.name, "(" + hexWord(pair.first) + ", " + hexWord(pair.second) + ") = " + (got ? "true" : "false") +
                             ", native gives " + (got ? "false" : "true"));
        break;
      }
    }
  }

  // conversions between binary64 and the narrow formats: exhaustive for the 16-bit ones, sampled for binary32
  uint64_t state = 0x2545F4914F6CDD1Dull;
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  const struct {
    const char* name;
    SoftFloatFormat format;
  } narrowFormats[] = {{"f32", kSoftF32}, {"f16", kSoftF16}, {"bf16", kSoftBF16}};
  for (const auto& entry : narrowFormats) {
    const SoftFloatFormat& format = entry.format;
    const bool isF32 = format.fraction == 23;
    const uint64_t patternCount = 1ULL << format.width();
    // widen: exact, a subnormal source normalized, a NaN quieted
    std::vector<uint64_t> patterns;
    if (!isF32) {
      for (uint64_t p = 0; p < patternCount; ++p) patterns.push_back(p);
    } else {
      for (const uint64_t p : {0x00000000ull, 0x80000000ull, 0x00000001ull, 0x007FFFFFull, 0x00800000ull, 0x3F800000ull,
                               0x7F7FFFFFull, 0x7F800000ull, 0xFF800000ull, 0x7FC00000ull, 0x7F800001ull})
        patterns.push_back(p);
      for (int i = 0; i < 20000; ++i) patterns.push_back(next() & 0xFFFFFFFFull);
    }
    for (const uint64_t pattern : patterns) {
      const uint64_t got = soft.extend(pattern, format);
      const uint64_t expected = isF32 ? doubleBits(static_cast<double>(patternFloat(pattern)))
                                      : doubleBits(nativeExtend(pattern, format));
      if (!samePattern(got, expected, kSoftF64)) {
        fail(std::string("extend.") + entry.name, "(" + hexWord(pattern) + ")" + text(got, expected));
        break;
      }
    }
    // narrow: round to nearest even, the single rounding
    const std::function<uint64_t(double)> oracle = [&](double value) {
      return isF32 ? floatPattern(static_cast<float>(value)) : nativeNarrow(value, format);
    };
    bool narrowFailed = false;
    const auto narrowCase = [&](double value) {
      if (narrowFailed) return;
      const uint64_t got = soft.narrow(doubleBits(value), format);
      const uint64_t expected = oracle(value);
      if (!samePattern(got, expected, format)) {
        narrowFailed = true;
        fail(std::string("narrow.") + entry.name, "(" + hexWord(doubleBits(value)) + ")" + text(got, expected));
      }
    };
    for (const uint64_t bits : corpus.values) narrowCase(bitsDouble(bits));
    // the ties between adjacent values of the format and the doubles either side of each (the sticky bit)
    std::vector<uint64_t> tieBases;
    const uint64_t finiteCount = format.infBits();
    if (!isF32) {
      for (uint64_t p = 0; p < finiteCount; ++p) tieBases.push_back(p);
    } else {
      for (int i = 0; i < 6000; ++i) tieBases.push_back(next() % finiteCount);
      for (const uint64_t p : {0ull, 1ull, 0x7FFFFEull, 0x7FFFFFull, 0x800000ull, 0x7F7FFFFEull})
        tieBases.push_back(p);
    }
    for (const uint64_t p : tieBases) {
      const double low = isF32 ? static_cast<double>(patternFloat(p)) : nativeExtend(p, format);
      const double high = p + 1 < finiteCount ? (isF32 ? static_cast<double>(patternFloat(p + 1)) : nativeExtend(p + 1, format))
                                              : std::ldexp(1.0, format.bias() + 1);
      const double middle = (low + high) / 2.0;
      narrowCase(middle);
      narrowCase(std::nextafter(middle, 0.0));
      narrowCase(std::nextafter(middle, std::numeric_limits<double>::infinity()));
      narrowCase(-middle);
    }
  }
  // 16-bit comparison and maximum / minimum on patterns of the narrow formats (the subnormal pass's f16 / bf16 legs)
  for (const auto& entry : narrowFormats) {
    if (entry.format.fraction == 23) continue;
    const SoftFloatFormat& format = entry.format;
    for (int i = 0; i < 4000; ++i) {
      const uint64_t a = next() & (format.signBit() | format.magnitude()), b = next() & (format.signBit() | format.magnitude());
      const double da = nativeExtend(a, format), db = nativeExtend(b, format);
      for (const auto& predicate : predicates)
        if ((soft.compare(predicate.predicate, a, b, format) != 0) != nativeCompare(predicate.predicate, da, db))
          fail(std::string(predicate.name) + "." + entry.name, "(" + hexWord(a) + ", " + hexWord(b) + ") disagrees with native");
      const uint64_t gotMax = soft.maxMin(a, b, true, false, format);
      const uint64_t expectedMax = nativeNarrow(nativeMaxMin(da, db, true, false), format);
      if (!samePattern(gotMax, expectedMax, format))
        fail(std::string("maxnum.") + entry.name, "(" + hexWord(a) + ", " + hexWord(b) + ")" + text(gotMax, expectedMax));
    }
  }

  // integers: sitofp / uitofp round to nearest even above 2^53; fptosi / fptoui truncate and saturate
  std::vector<uint64_t> words = wordCorpus();
  for (const uint64_t w : {0x20000000000001ull, 0x20000000000003ull, 0x7FFFFFFFFFFFFC00ull, 0xFFFFFFFFFFFFF800ull,
                           0x1FFFFFFFFFFFFFull, 0x40000000000001ull, 0x8000000000000400ull, 0x8000000000000401ull})
    words.push_back(w);
  for (const uint64_t w : words) {
    const uint64_t gotSigned = soft.fromInteger(w, true);
    const uint64_t expectedSigned = doubleBits(static_cast<double>(static_cast<int64_t>(w)));
    if (gotSigned != expectedSigned) {
      fail("sitofp", "(" + hexWord(w) + ")" + text(gotSigned, expectedSigned));
      break;
    }
  }
  for (const uint64_t w : words) {
    const uint64_t gotUnsigned = soft.fromInteger(w, false);
    const uint64_t expectedUnsigned = doubleBits(static_cast<double>(w));
    if (gotUnsigned != expectedUnsigned) {
      fail("uitofp", "(" + hexWord(w) + ")" + text(gotUnsigned, expectedUnsigned));
      break;
    }
  }
  std::vector<uint64_t> floats = corpus.values;
  for (const double probe : {2147483647.9, 2147483648.0, -2147483648.5, -2147483649.0, 4294967295.5, 4294967296.0, 1.0e10,
                             -1.0e10, 0.9999999, -0.9999999, 9.223372036854775e18, 1.8446744073709552e19, -9.3e18}) {
    floats.push_back(doubleBits(probe));
  }
  const struct {
    int width;
    bool isSigned;
  } integerKinds[] = {{32, true}, {32, false}, {64, true}, {64, false}, {8, true}, {16, false}};
  for (const auto& kind : integerKinds) {
    for (const uint64_t bits : floats) {
      const uint64_t got = soft.toInteger(bits, kind.width, kind.isSigned);
      const uint64_t expected = nativeToInteger(bitsDouble(bits), kind.width, kind.isSigned);
      if (got != expected) {
        fail(std::string(kind.isSigned ? "fptosi" : "fptoui") + std::to_string(kind.width), "(" + hexWord(bits) + ")" + text(got, expected));
        break;
      }
    }
  }
}

// ── fmod and remainder, on the host ───────────────────────────────────────────────────────────────────────────────

// HostWordPrims with the contract SoftFloat64Math.h states for its words: a shift amount outside [0, 63] and a zero RemU
// divisor are counted where the totalized host primitives would hide them, so the check reports an algorithm that
// leaves the contract the device lanes (an MLIR shift, an MSL shift, stablehlo.remainder) hold it to.
struct StrictHostWordPrims : HostWordPrims {
  mutable uint64_t outOfContract = 0;
  uint64_t Shl(uint64_t a, uint64_t s) const {
    if (s >= 64) {
      ++outOfContract;
      return 0ULL;
    }
    return a << s;
  }
  uint64_t Shru(uint64_t a, uint64_t s) const {
    if (s >= 64) {
      ++outOfContract;
      return 0ULL;
    }
    return a >> s;
  }
  uint64_t Shrs(uint64_t a, uint64_t s) const {
    if (s >= 64) {
      ++outOfContract;
      return static_cast<int64_t>(a) < 0 ? ~0ULL : 0ULL;
    }
    return static_cast<uint64_t>(static_cast<int64_t>(a) >> s);
  }
  uint64_t RemU(uint64_t a, uint64_t b) const {
    if (b == 0) {
      ++outOfContract;
      return a;
    }
    return a % b;
  }
};

using HostSoftMath = SoftFloat64Math<StrictHostWordPrims>;

// ── the central 32-bit soft float, on the host ──────────────────────────────────────────────────────────────────────────────

// SoftFloat32.h's word primitives over plain uint32_t: a boolean is the word 0 / 1, a counted loop is unrolled, and a
// shift amount outside the Prims contract's [0, 31] is counted (a device shift by 32 or more is undefined, so the
// algorithm must never form one, not even in the arm of a select it discards). checkSoftFloat32 holds this host
// instantiation to native arithmetic bit for bit; the Vulkan soft-float arms (VulkanSoftFloat64.cpp, MlirWord32Prims)
// lower through the same algorithm.
struct HostWord32Prims {
  using Value = uint32_t;
  mutable uint64_t outOfContract = 0;
  uint32_t c(uint32_t v) const { return v; }
  uint32_t bConst(bool b) const { return b ? 1u : 0u; }
  uint32_t Add(uint32_t a, uint32_t b) const { return a + b; }
  uint32_t Sub(uint32_t a, uint32_t b) const { return a - b; }
  uint32_t And(uint32_t a, uint32_t b) const { return a & b; }
  uint32_t Or(uint32_t a, uint32_t b) const { return a | b; }
  uint32_t Xor(uint32_t a, uint32_t b) const { return a ^ b; }
  void MulHiLo(uint32_t a, uint32_t b, uint32_t& hi, uint32_t& lo) const {
    const uint64_t product = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    hi = static_cast<uint32_t>(product >> 32);
    lo = static_cast<uint32_t>(product);
  }
  uint32_t Shl(uint32_t a, uint32_t s) const {
    if (s >= 32) {
      ++outOfContract;
      return 0u;
    }
    return a << s;
  }
  uint32_t Shru(uint32_t a, uint32_t s) const {
    if (s >= 32) {
      ++outOfContract;
      return 0u;
    }
    return a >> s;
  }
  uint32_t Shrs(uint32_t a, uint32_t s) const {
    if (s >= 32) {
      ++outOfContract;
      return static_cast<int32_t>(a) < 0 ? ~0u : 0u;
    }
    return static_cast<uint32_t>(static_cast<int32_t>(a) >> s);
  }
  uint32_t Eq(uint32_t a, uint32_t b) const { return a == b ? 1u : 0u; }
  uint32_t Ne(uint32_t a, uint32_t b) const { return a != b ? 1u : 0u; }
  uint32_t Ult(uint32_t a, uint32_t b) const { return a < b ? 1u : 0u; }
  uint32_t Ugt(uint32_t a, uint32_t b) const { return a > b ? 1u : 0u; }
  uint32_t Uge(uint32_t a, uint32_t b) const { return a >= b ? 1u : 0u; }
  uint32_t Slt(uint32_t a, uint32_t b) const { return static_cast<int32_t>(a) < static_cast<int32_t>(b) ? 1u : 0u; }
  uint32_t Sle(uint32_t a, uint32_t b) const { return static_cast<int32_t>(a) <= static_cast<int32_t>(b) ? 1u : 0u; }
  uint32_t Sgt(uint32_t a, uint32_t b) const { return static_cast<int32_t>(a) > static_cast<int32_t>(b) ? 1u : 0u; }
  uint32_t Sge(uint32_t a, uint32_t b) const { return static_cast<int32_t>(a) >= static_cast<int32_t>(b) ? 1u : 0u; }
  uint32_t Sel(uint32_t cond, uint32_t t, uint32_t f) const { return cond != 0 ? t : f; }
  uint32_t bAnd(uint32_t a, uint32_t b) const { return (a != 0 && b != 0) ? 1u : 0u; }
  uint32_t bOr(uint32_t a, uint32_t b) const { return (a != 0 || b != 0) ? 1u : 0u; }
  uint32_t bNot(uint32_t a) const { return a == 0 ? 1u : 0u; }
  std::vector<uint32_t> loop(int64_t trips, const std::vector<uint32_t>& inits,
                             const std::function<std::vector<uint32_t>(const std::vector<uint32_t>&)>& body) const {
    return unrolledLoop<uint32_t>(trips, inits, body);
  }
};

using HostSoft32 = SoftFloat32<HostWord32Prims>;

// The operand corpora of one format of the 32-bit check, as patterns of that format: edge values, subnormal-heavy and
// moderate pseudo-random values, pairs that cancel or align across every sticky distance, and fma triples including
// deep cancellations z = -(x * y) +- a few ulps.
struct SoftCorpus32 {
  std::vector<uint32_t> values;
  std::vector<std::pair<uint32_t, uint32_t>> pairs;
  std::vector<std::array<uint32_t, 3>> triples;
};

SoftCorpus32 buildSoftCorpus32(const SoftFloatFormat& format,
                               const std::function<uint32_t(uint32_t, uint32_t)>& roundedProduct) {
  SoftCorpus32 corpus;
  const uint32_t fraction = static_cast<uint32_t>(format.fraction);
  const uint32_t sign = static_cast<uint32_t>(format.signBit());
  const uint32_t inf = static_cast<uint32_t>(format.infBits());
  const uint32_t one = static_cast<uint32_t>(format.oneBits());
  const uint32_t fracMask = (1u << fraction) - 1u;
  const uint32_t minNormal = 1u << fraction;
  const uint32_t patternMask = sign | static_cast<uint32_t>(format.magnitude());
  const int maxExponent = static_cast<int>(format.maxExponent());
  const std::vector<uint32_t> specials = {0u, sign,                                  // +-0
                                          one, one | sign,                           // +-1
                                          one + minNormal, one - minNormal,          // 2, 0.5
                                          inf, inf | sign,                           // +-infinity
                                          static_cast<uint32_t>(format.quietNaN()),  // quiet NaN
                                          inf | 1u,                                  // signaling NaN
                                          1u, 1u | sign,                             // smallest subnormals
                                          fracMask, fracMask | sign,                 // largest subnormals
                                          1u << (fraction - 1u), 3u,                 // half the normal range, 3 ulps
                                          minNormal, minNormal | sign,               // smallest normals
                                          minNormal | 1u, (2u << fraction) | fracMask,  // first binade's ends
                                          inf - 1u, (inf - 1u) | sign,                  // largest finite
                                          one | 1u, one - 1u};                          // 1 + ulp, 1 - ulp / 2
  uint64_t state = 0x2545F4914F6CDD1Dull ^ (static_cast<uint64_t>(fraction) << 32);
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  const auto withExponent = [&](uint32_t pattern, int exponent) {
    return (pattern & (sign | fracMask)) | (static_cast<uint32_t>(exponent) << fraction);
  };
  corpus.values = specials;
  for (int i = 0; i < 150; ++i) corpus.values.push_back(static_cast<uint32_t>(next()) & patternMask);
  for (int i = 0; i < 200; ++i) {  // subnormals of every depth
    const uint32_t s = static_cast<uint32_t>(next() & 1ull) * sign;
    corpus.values.push_back(s | ((static_cast<uint32_t>(next()) & fracMask) >> (next() % fraction)));
  }
  for (int i = 0; i < 200; ++i)  // the first normal binades, where a product or quotient underflows
    corpus.values.push_back(withExponent(static_cast<uint32_t>(next()), 1 + static_cast<int>(next() % 3ull)));
  for (int i = 0; i < 150; ++i)  // moderate magnitudes: results stay finite and normal, so rounding is tested
    corpus.values.push_back(withExponent(static_cast<uint32_t>(next()), format.bias() - 8 + static_cast<int>(next() % 17ull)));
  for (int i = 0; i < 100; ++i) {  // short fractions: exact results and ties
    const double numerator = static_cast<double>(static_cast<int64_t>(next() % 401ull) - 200);
    corpus.values.push_back(static_cast<uint32_t>(nativeNarrow(numerator / static_cast<double>(1 << (next() % 9ull)), format)));
  }
  for (const uint32_t a : specials)
    for (const uint32_t b : specials) corpus.pairs.emplace_back(a, b);
  const auto pick = [&]() { return corpus.values[next() % corpus.values.size()]; };
  for (int i = 0; i < 6000; ++i) {
    const uint32_t a = pick();
    corpus.pairs.emplace_back(a, pick());
  }
  // Nearly equal magnitudes (cancellation) and exponents up to past the significand apart (alignment, sticky bit).
  const int f = static_cast<int>(fraction);
  const int exponentShifts[] = {0, 1, -1, 2, -2, f - 1, f, f + 1, f + 2, f + 3, -f, -(f + 1), -(f + 2), 2 * f, -2 * f};
  for (int i = 0; i < 4000; ++i) {
    const uint32_t a = pick();
    const int exponent = static_cast<int>((a >> fraction) & static_cast<uint32_t>(maxExponent));
    const int shifted = exponent + exponentShifts[next() % 15ull];
    if (exponent == 0 || exponent == maxExponent || shifted < 1 || shifted > maxExponent - 1) continue;
    uint32_t b = withExponent(a, shifted);
    if (next() % 4ull == 0) b ^= static_cast<uint32_t>(next()) & 0xFu;
    if (next() & 1ull) b ^= sign;
    corpus.pairs.emplace_back(a, b);
  }
  for (size_t i = 0; i < 12; ++i)
    for (size_t j = 0; j < 12; ++j)
      for (size_t k = 0; k < 12; ++k) corpus.triples.push_back({specials[i], specials[j], specials[k]});
  for (int i = 0; i < 3000; ++i) {
    const uint32_t x = pick(), y = pick();
    corpus.triples.push_back({x, y, pick()});
  }
  for (int i = 0; i < 2500; ++i) {
    const uint32_t x = pick(), y = pick();
    const uint32_t product = roundedProduct(x, y);
    if ((product & static_cast<uint32_t>(format.magnitude())) >= inf) continue;
    const uint32_t z = ((product ^ sign) + static_cast<uint32_t>(next() % 5ull) - 2u) & patternMask;
    corpus.triples.push_back({x, y, z});
  }
  return corpus;
}

// fma(x, y, z) of three values of a format with at most 26 significand bits and binary64's exponent range inside
// (binary16, bfloat16), rounded ONCE into that format, from native double arithmetic alone: x * y is exact in binary64,
// and TwoSum splits product + z exactly into hi + lo. hi rounded into the format is the answer unless hi is exactly a
// midpoint of the format's grid with lo != 0; the exact sum then lies on lo's side of that midpoint, which the next
// double from hi toward lo decides (the format's grid and midpoints are binary64 values, so the exact sum cannot cross
// one hi does not sit on). Independent of SoftFloat32.h and SoftFloat64.h, so it cannot share their defects.
uint64_t nativeFmaNarrow(double x, double y, double z, const SoftFloatFormat& format) {
  const double product = x * y;
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || product == 0.0 || z == 0.0)
    return nativeNarrow(std::fma(x, y, z), format);  // exact operands meet a special or a zero: one rounding
  const double hi = product + z;
  const double shadow = hi - product;
  const double lo = (product - (hi - shadow)) + (z - shadow);
  if (lo == 0.0) return nativeNarrow(hi, format);
  const double magnitude = std::fabs(hi);
  // A pattern's value, the infinity pattern standing for 2^(emax + 1), the value past the largest finite one.
  const auto valueOf = [&format](uint64_t pattern) {
    return pattern == format.infBits() ? std::ldexp(1.0, format.bias() + 1) : nativeExtend(pattern, format);
  };
  const uint64_t nearPattern = nativeNarrow(magnitude, format);
  const double nearValue = valueOf(nearPattern);
  if (nearValue == magnitude) return nativeNarrow(hi, format);
  const uint64_t otherPattern = nearValue < magnitude ? nearPattern + 1 : nearPattern - 1;
  if ((nearValue + valueOf(otherPattern)) * 0.5 != magnitude) return nativeNarrow(hi, format);
  const double towardLo = lo > 0.0 ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
  return nativeNarrow(std::nextafter(hi, towardLo), format);
}

// Every operation of SoftFloat32.h the Vulkan soft arms use, at binary32, binary16 and bfloat16, bit for bit (a NaN
// against any NaN). binary32 is held to native float arithmetic (fmaf; rsqrt as 1.0f / sqrtf). binary16 and bfloat16
// are held to native double arithmetic narrowed by nativeNarrow (exact for + - * / and sqrt: binary64 has at least
// 2p + 2 bits for these formats, so the double rounding is innocuous), rsqrt in its two roundings, and fma to
// nativeFmaNarrow's single rounding into the format, since a binary64 fma result rounded again is not the format's fma.
// No SoftFloat64 arithmetic is involved: binary32 and narrower have this one definition.
void checkSoftFloat32(std::vector<std::string>& defects) {
  const HostFenvScope environment;
  std::set<std::string> reported;
  const struct {
    const char* name;
    SoftFloatFormat format;
  } formats[] = {{"f32", kSoftF32}, {"f16", kSoftF16}, {"bf16", kSoftBF16}};
  for (const auto& entry : formats) {
    const SoftFloatFormat& format = entry.format;
    const bool isF32 = format.fraction == 23;
    HostSoft32 soft;
    const auto fail = [&](const std::string& operation, const std::string& detail) {
      const std::string key = operation + "." + entry.name;
      if (reported.insert(key).second) defects.push_back("DEVICE_TYPE_LEGALIZATION soft-f32 " + key + detail);
    };
    const auto toDouble = [&](uint32_t p) { return isF32 ? static_cast<double>(patternFloat(p)) : nativeExtend(p, format); };
    const auto toFloat = [&](uint32_t p) { return patternFloat(p); };
    const auto narrowed = [&](double v) { return static_cast<uint32_t>(nativeNarrow(v, format)); };
    const auto ofFloat = [&](float v) { return static_cast<uint32_t>(floatPattern(v)); };
    const auto text = [](uint32_t got, uint32_t expected) {
      return " = " + hexWord(got) + ", native gives " + hexWord(expected);
    };
    const auto roundedProduct = [&](uint32_t x, uint32_t y) {
      return isF32 ? ofFloat(toFloat(x) * toFloat(y)) : narrowed(toDouble(x) * toDouble(y));
    };
    const SoftCorpus32 corpus = buildSoftCorpus32(format, roundedProduct);

    const auto binary = [&](const char* name, const std::function<uint32_t(uint32_t, uint32_t)>& softOp,
                            const std::function<float(float, float)>& floatOp,
                            const std::function<double(double, double)>& doubleOp) {
      for (const auto& pair : corpus.pairs) {
        const uint32_t got = softOp(pair.first, pair.second);
        const uint32_t expected = isF32 ? ofFloat(floatOp(toFloat(pair.first), toFloat(pair.second)))
                                        : narrowed(doubleOp(toDouble(pair.first), toDouble(pair.second)));
        if (!samePattern(got, expected, format)) {
          fail(name, "(" + hexWord(pair.first) + ", " + hexWord(pair.second) + ")" + text(got, expected));
          return;
        }
      }
    };
    binary("add", [&](uint32_t x, uint32_t y) { return soft.add(x, y, format); },
           [](float x, float y) { return x + y; }, [](double x, double y) { return x + y; });
    binary("sub", [&](uint32_t x, uint32_t y) { return soft.sub(x, y, format); },
           [](float x, float y) { return x - y; }, [](double x, double y) { return x - y; });
    binary("mul", [&](uint32_t x, uint32_t y) { return soft.mul(x, y, format); },
           [](float x, float y) { return x * y; }, [](double x, double y) { return x * y; });
    binary("div", [&](uint32_t x, uint32_t y) { return soft.div(x, y, format); },
           [](float x, float y) { return x / y; }, [](double x, double y) { return x / y; });

    // sqrt and rsqrt: every pattern of a 16-bit format; binary32's corpus values and a pseudo-random sweep
    std::vector<uint32_t> unaryInputs;
    if (!isF32) {
      for (uint32_t p = 0; p < (1u << format.width()); ++p) unaryInputs.push_back(p);
    } else {
      unaryInputs = corpus.values;
      uint64_t state = 0xD1B54A32D192ED03ull;
      for (int i = 0; i < 40000; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // half of them subnormal: the operands the soft arm is selected for
        const uint32_t p = static_cast<uint32_t>(state);
        unaryInputs.push_back(i % 2 == 0 ? (p & 0x807FFFFFu) : p);
      }
    }
    const auto unary = [&](const char* name, const std::function<uint32_t(uint32_t)>& softOp,
                           const std::function<uint32_t(uint32_t)>& nativeOp) {
      for (const uint32_t input : unaryInputs) {
        const uint32_t got = softOp(input);
        const uint32_t expected = nativeOp(input);
        if (!samePattern(got, expected, format)) {
          fail(name, "(" + hexWord(input) + ")" + text(got, expected));
          return;
        }
      }
    };
    unary("sqrt", [&](uint32_t x) { return soft.sqrt(x, format); },
          [&](uint32_t x) { return isF32 ? ofFloat(std::sqrt(toFloat(x))) : narrowed(std::sqrt(toDouble(x))); });
    unary("rsqrt", [&](uint32_t x) { return soft.rsqrt(x, format); }, [&](uint32_t x) {
      if (isF32) return ofFloat(1.0f / std::sqrt(toFloat(x)));
      const uint32_t root = narrowed(std::sqrt(toDouble(x)));
      return narrowed(1.0 / toDouble(root));
    });

    for (const auto& triple : corpus.triples) {
      const uint32_t got = soft.fma(triple[0], triple[1], triple[2], format);
      const uint32_t expected =
          isF32 ? ofFloat(std::fmaf(toFloat(triple[0]), toFloat(triple[1]), toFloat(triple[2])))
                : static_cast<uint32_t>(
                      nativeFmaNarrow(toDouble(triple[0]), toDouble(triple[1]), toDouble(triple[2]), format));
      if (!samePattern(got, expected, format)) {
        fail("fma", "(" + hexWord(triple[0]) + ", " + hexWord(triple[1]) + ", " + hexWord(triple[2]) + ")" +
                        text(got, expected));
        break;
      }
    }
    if (soft.outOfContract != 0)
      fail("contract", ": " + std::to_string(soft.outOfContract) + " shift amounts outside the Prims contract [0, 31]");
  }
}

// SoftFloat64Math.h's fmod and remainder against std::fmod and std::remainder, bit for bit (a NaN against any NaN): the
// corpus of the arithmetic check, a set of operands whose exponents are any distance apart (a huge value over a tiny
// one is the longest reduction), and exact ties x = (n + 1/2) y, where remainder's even-quotient rule decides.
void checkSoftFloat64Math(std::vector<std::string>& defects) {
  const HostFenvScope environment;
  HostSoftMath soft;
  const SoftCorpus corpus = buildSoftCorpus();
  std::set<std::string> reported;
  const auto fail = [&](const std::string& operation, const std::string& detail) {
    if (reported.insert(operation).second) defects.push_back("DEVICE_TYPE_LEGALIZATION soft-f64 " + operation + detail);
  };
  std::vector<std::pair<uint64_t, uint64_t>> pairs = corpus.pairs;
  uint64_t state = 0xA24BAED4963EE407ull;
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  const uint64_t extremes[] = {0x7FEFFFFFFFFFFFFFull, 0x7FE0000000000001ull, 0x4340000000000001ull,
                               0x0000000000000001ull, 0x000FFFFFFFFFFFFFull, 0x0010000000000000ull,
                               0x0010000000000001ull, 0x3FF0000000000001ull};
  for (const uint64_t a : extremes)
    for (const uint64_t b : extremes) {
      pairs.emplace_back(a, b);
      pairs.emplace_back(a | 0x8000000000000000ull, b);
    }
  for (int i = 0; i < 3000; ++i) {
    const uint64_t a = next();
    pairs.emplace_back(a, next());
  }
  for (int i = 0; i < 600; ++i) {
    const double m = static_cast<double>(1ULL + next() % 1048575ULL);
    const int e = static_cast<int>(next() % 1900ULL) - 1000;
    const double n = static_cast<double>(next() % 1048576ULL);
    const uint64_t y = doubleBits(std::ldexp(m, e));
    const uint64_t x = doubleBits(std::ldexp((2.0 * n + 1.0) * m, e - 1));
    pairs.emplace_back(x, y);
    pairs.emplace_back(x ^ 0x8000000000000000ull, y);
    pairs.emplace_back(x + 1ULL, y);
    pairs.emplace_back(x - 1ULL, y ^ 0x8000000000000000ull);
  }
  const auto binary = [&](const char* name, const std::function<uint64_t(uint64_t, uint64_t)>& softOp,
                          const std::function<double(double, double)>& nativeOp) {
    for (const auto& pair : pairs) {
      const uint64_t got = softOp(pair.first, pair.second);
      const uint64_t expected = doubleBits(nativeOp(bitsDouble(pair.first), bitsDouble(pair.second)));
      if (!samePattern(got, expected, kSoftF64)) {
        fail(name, "(" + hexWord(pair.first) + ", " + hexWord(pair.second) + ") = " + hexWord(got) + ", native gives " +
                       hexWord(expected));
        return;
      }
    }
  };
  binary("fmod", [&](uint64_t x, uint64_t y) { return soft.fmod(x, y); }, [](double x, double y) { return std::fmod(x, y); });
  binary("remainder", [&](uint64_t x, uint64_t y) { return soft.remainder(x, y); },
         [](double x, double y) { return std::remainder(x, y); });
  if (soft.outOfContract != 0)
    fail("fmod-remainder-contract", ": " + std::to_string(soft.outOfContract) +
                                        " shift amounts outside [0, 63] or zero RemU divisors");
}

// ── the order key, on the host ────────────────────────────────────────────────────────────────────────────────────

// MonotoneKey.h over HostWordPrims, held to native's float order for every format a lane keys with it (the Metal float
// MAX / MIN / ARGMAX / ARGMIN rows, the ordered sort of a DOUBLE): over every pattern of the 16-bit formats and a corpus
// of the wider ones, the numbers sorted by value have non-decreasing keys, equal values (the two zeros) have one key and
// different values different keys, every NaN has the extreme key -- the greatest, or the least with `nanLeast` -- no
// number shares it, and a key fits the format's width. The integer maximum of keys is then native's float maximum with
// native's NaN rule, and the first extreme of a row is its first NaN.
void checkMonotoneKey(std::vector<std::string>& defects) {
  const HostFenvScope environment;
  HostWordPrims prims;
  uint64_t state = 0xD1B54A32D192ED03ull;
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  std::set<std::string> reported;
  const auto fail = [&](const std::string& rule, const std::string& detail) {
    if (reported.insert(rule).second) defects.push_back("DEVICE_TYPE_LEGALIZATION monotone key " + rule + " " + detail);
  };
  const struct {
    const char* name;
    SoftFloatFormat format;
  } keyedFormats[] = {{"f64", kSoftF64}, {"f32", kSoftF32}, {"f16", kSoftF16}, {"bf16", kSoftBF16}};
  for (const auto& entry : keyedFormats) {
    const SoftFloatFormat& format = entry.format;
    const uint64_t widthMask = format.signBit() | format.magnitude();
    // The value native gives a pattern of this format, from native's own conversions where it has them.
    const auto valueOf = [&](uint64_t pattern) -> double {
      if (format.fraction == 52) return bitsDouble(pattern);
      if (format.fraction == 23) return static_cast<double>(patternFloat(pattern));
      return nativeExtend(pattern, format);
    };
    std::vector<uint64_t> patterns;
    if (format.width() <= 16) {
      for (uint64_t p = 0; p <= widthMask; ++p) patterns.push_back(p);
    } else {
      const uint64_t fractionMask = (1ULL << format.fraction) - 1ULL;
      const uint64_t edges[] = {uint64_t{0},          uint64_t{1},          uint64_t{2},          fractionMask,
                                fractionMask + 1ULL,  format.infBits() - 1ULL, format.infBits(),     format.infBits() + 1ULL,
                                format.quietNaN(),    format.magnitude()};
      for (const uint64_t magnitude : edges) {
        patterns.push_back(magnitude);
        patterns.push_back(magnitude | format.signBit());
      }
      for (int i = 0; i < 20000; ++i) patterns.push_back(next() & widthMask);
    }
    for (const bool nanLeast : {false, true}) {
      const uint64_t nanKey = nanLeast ? uint64_t{0} : widthMask;
      const std::string mode = std::string(entry.name) + (nanLeast ? ".nanLeast" : ".nanGreatest");
      std::vector<uint64_t> keys(patterns.size());
      std::vector<double> values(patterns.size());
      std::vector<size_t> numbers;
      for (size_t i = 0; i < patterns.size(); ++i) {
        keys[i] = monotoneKey(prims, patterns[i], format, nanLeast);
        values[i] = valueOf(patterns[i]);
        const std::string where = "(" + hexWord(patterns[i]) + ") gives key " + hexWord(keys[i]);
        if (keys[i] > widthMask) fail(mode + ".width", where + ", wider than the format");
        if (std::isnan(values[i])) {
          if (keys[i] != nanKey) fail(mode + ".nan", where + ", not the NaN key " + hexWord(nanKey));
        } else {
          if (keys[i] == nanKey) fail(mode + ".number", where + ", the key a NaN has");
          numbers.push_back(i);
        }
      }
      std::sort(numbers.begin(), numbers.end(), [&](size_t a, size_t b) { return values[a] < values[b]; });
      for (size_t i = 1; i < numbers.size(); ++i) {
        const size_t lower = numbers[i - 1], upper = numbers[i];
        const bool sameValue = !(values[lower] < values[upper]);
        if (sameValue ? keys[lower] != keys[upper] : keys[lower] >= keys[upper])
          fail(mode + ".order", "(" + hexWord(patterns[lower]) + ", " + hexWord(patterns[upper]) + ") give keys " +
                                    hexWord(keys[lower]) + ", " + hexWord(keys[upper]) + " for " +
                                    (sameValue ? "equal" : "ascending") + " values");
      }
    }
  }
}

// ── HALF as its UINT16 code, on the host ──────────────────────────────────────────────────────────────────────────────

// A ConversionLane (ConversionCompositions.h) over host scalars, for the two compositions HALF legalization runs. A Value
// is a bit pattern of at most 32 bits (a UINT16 code, a UINT32 / INT32 word, a FLOAT32, a truth value) and every
// primitive is the plain C++ operation, so the compositions are executed exactly as the device lanes' MLIR conversion
// executes them. A primitive asked for outside what HALF needs, or a shift count outside [0, 31], is counted, never
// guessed: the check then names a composition that leaves the contract the device lanes hold it to.
struct HalfHostLane {
  struct Value {
    uint32_t bits = 0;
  };
  uint64_t outOfContract = 0;

  static Value fromFloat(float f) {
    Value v;
    std::memcpy(&v.bits, &f, sizeof(float));
    return v;
  }
  static float asFloat(const Value& v) {
    float f;
    std::memcpy(&f, &v.bits, sizeof(float));
    return f;
  }

  Value constant(double value, DataType type) {
    if (type == DataType::FLOAT32) return fromFloat(static_cast<float>(value));
    Value v;
    v.bits = static_cast<uint32_t>(static_cast<int64_t>(value));
    return v;
  }
  Value bitsConstant(uint64_t bits, DataType) {
    Value v;
    v.bits = static_cast<uint32_t>(bits);
    return v;
  }
  Value bitcast(const Value& x, DataType, DataType) { return x; }
  // UINT16 <-> UINT32 (zero-extension, truncation) and UINT32 -> FLOAT32 (an integer below 2^24, exact): all the
  // compositions need.
  Value convert(const Value& x, DataType from, DataType to) {
    if (from == DataType::UINT32 && to == DataType::FLOAT32) return fromFloat(static_cast<float>(x.bits));
    Value v = x;
    if (from == DataType::UINT16 && to == DataType::UINT32) return v;
    if (from == DataType::UINT32 && to == DataType::UINT16) {
      v.bits &= 0xFFFFu;
      return v;
    }
    ++outOfContract;
    return v;
  }
  Value unary(ExprOp, const Value& x, DataType) {
    ++outOfContract;
    return x;
  }
  Value binary(ExprOp op, const Value& a, const Value& b, DataType type) {
    Value v;
    if (type == DataType::FLOAT32) {
      if (op != ExprOp::MUL) {
        ++outOfContract;
        return v;
      }
      return fromFloat(asFloat(a) * asFloat(b));
    }
    switch (op) {
      case ExprOp::ADD: v.bits = a.bits + b.bits; break;
      case ExprOp::SUB: v.bits = a.bits - b.bits; break;
      case ExprOp::MUL: v.bits = a.bits * b.bits; break;
      case ExprOp::BIT_AND: v.bits = a.bits & b.bits; break;
      case ExprOp::BIT_OR: v.bits = a.bits | b.bits; break;
      case ExprOp::SHL:
        if (b.bits >= 32u) ++outOfContract;
        else v.bits = a.bits << b.bits;
        break;
      case ExprOp::SHR:
        if (b.bits >= 32u) ++outOfContract;
        else v.bits = type == DataType::INT32 ? static_cast<uint32_t>(static_cast<int32_t>(a.bits) >> b.bits)
                                              : a.bits >> b.bits;
        break;
      default: ++outOfContract; break;
    }
    return v;
  }
  Value compare(ExprOp op, const Value& a, const Value& b, DataType type) {
    Value v;
    if (type == DataType::FLOAT32) {
      ++outOfContract;
      return v;
    }
    const bool isSigned = type == DataType::INT32;
    const int64_t x = isSigned ? static_cast<int64_t>(static_cast<int32_t>(a.bits)) : static_cast<int64_t>(a.bits);
    const int64_t y = isSigned ? static_cast<int64_t>(static_cast<int32_t>(b.bits)) : static_cast<int64_t>(b.bits);
    bool holds = false;
    switch (op) {
      case ExprOp::CMP_LT: holds = x < y; break;
      case ExprOp::CMP_LE: holds = x <= y; break;
      case ExprOp::CMP_GT: holds = x > y; break;
      case ExprOp::CMP_GE: holds = x >= y; break;
      case ExprOp::CMP_EQ: holds = x == y; break;
      case ExprOp::CMP_NE: holds = x != y; break;
      default: ++outOfContract; break;
    }
    v.bits = holds ? 1u : 0u;
    return v;
  }
  Value select(const Value& p, const Value& a, const Value& b, DataType) { return p.bits != 0u ? a : b; }
  Value logical(ExprOp op, const Value& a, const Value& b) {
    Value v;
    if (op == ExprOp::AND) v.bits = (a.bits != 0u && b.bits != 0u) ? 1u : 0u;
    else if (op == ExprOp::OR) v.bits = (a.bits != 0u || b.bits != 0u) ? 1u : 0u;
    else ++outOfContract;
    return v;
  }
};

// ConversionCompositions.h's composeHalfBitsToFloat and composeFloatToHalfBits against types/float16.h (the native HALF
// the lanes with a HALF type convert through), bit for bit: all 65536 codes widen to the bits native's float conversion
// gives (every NaN the one canonical 0x7FFFFFFF), and every FLOAT32 that can decide a rounding narrows to native's code --
// each half value and its neighbours one FLOAT32 ulp either side, the tie between two adjacent halves and its neighbours,
// the zero, subnormal, overflow and infinity boundaries, and a deterministic spread of every exponent. A NaN narrows to the
// canonical 0x7FFF with its sign and payload dropped (ElementTypeInfo::canonicalNanBits, ADR-0154): the F16C build of
// native keeps a payload there, so for a NaN input the canonical code is what is held.
void checkHalfConversion(std::vector<std::string>& defects) {
  const HostFenvScope environment;
  HalfHostLane lane;
  std::set<std::string> reported;
  const auto fail = [&](const std::string& operation, const std::string& detail) {
    if (reported.insert(operation).second) defects.push_back("DEVICE_TYPE_LEGALIZATION half " + operation + detail);
  };
  const auto floatBits = [](float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
  };
  const auto bitsFloat = [](uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };
  const auto nativeWiden = [](uint32_t code) { return static_cast<float>(float16::fromBits(static_cast<uint16_t>(code))); };
  const auto nativeNarrow = [](float f) {
    float16 h;
    h = f;
    return static_cast<uint32_t>(h.data.getX());
  };
  const auto isHalfNan = [](uint32_t code) { return (code & 0x7C00u) == 0x7C00u && (code & 0x03FFu) != 0u; };
  const uint32_t canonicalNan = static_cast<uint32_t>(elementTypeInfo(DataType::HALF).canonicalNanBits);

  // Widen: every code.
  for (uint32_t code = 0; code < 0x10000u; ++code) {
    HalfHostLane::Value in;
    in.bits = code;
    const uint32_t got = composeHalfBitsToFloat(lane, in).bits;
    const uint32_t expected = floatBits(nativeWiden(code));
    if (got != expected) {
      fail("widen", "(" + hexWord(code) + ") = " + hexWord(got) + ", native gives " + hexWord(expected));
      break;
    }
  }

  // Narrow: the FLOAT32 corpus.
  std::vector<uint32_t> inputs;
  for (uint32_t code = 0; code < 0x10000u; ++code) {
    if (isHalfNan(code)) continue;
    const uint32_t value = floatBits(nativeWiden(code));
    inputs.push_back(value);
    inputs.push_back(value + 1u);
    inputs.push_back(value - 1u);
    // The tie between this magnitude and the next one up: exact in FLOAT32 (a 12-bit significand), where round to
    // nearest even decides, and its neighbours either side, where the nearer half does.
    if ((code & 0x8000u) == 0u && code < 0x7BFFu) {
      const float mid = (nativeWiden(code) + nativeWiden(code + 1u)) * 0.5f;
      for (const uint32_t sign : {0u, 0x80000000u}) {
        const uint32_t tie = floatBits(mid) | sign;
        inputs.push_back(tie);
        inputs.push_back(tie + 1u);
        inputs.push_back(tie - 1u);
      }
    }
  }
  const uint32_t boundaries[] = {0x00000000u, 0x00000001u, 0x007FFFFFu, 0x00800000u, 0x32FFFFFFu, 0x33000000u,
                                 0x33000001u, 0x337FFFFFu, 0x33800000u, 0x33800001u, 0x387FFFFFu, 0x38800000u,
                                 0x38800001u, 0x477FE000u, 0x477FEFFFu, 0x477FF000u, 0x477FF001u, 0x47800000u,
                                 0x47800001u, 0x7F7FFFFFu, 0x7F800000u};
  for (const uint32_t magnitude : boundaries)
    for (const uint32_t sign : {0u, 0x80000000u}) inputs.push_back(magnitude | sign);
  uint32_t state = 0x9E3779B9u;
  for (int i = 0; i < 40000; ++i) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    inputs.push_back(state);
  }
  const uint32_t nans[] = {0x7F800001u, 0x7FA00000u, 0x7FC00000u, 0x7FFFFFFFu, 0xFF800001u, 0xFFC00000u, 0xFFFFFFFFu};
  for (const uint32_t input : nans) inputs.push_back(input);

  for (const uint32_t input : inputs) {
    HalfHostLane::Value in;
    in.bits = input;
    const uint32_t got = composeFloatToHalfBits(lane, in).bits;
    const float f = bitsFloat(input);
    if (std::isnan(f)) {
      if (got != canonicalNan)
        fail("narrow-nan", "(" + hexWord(input) + ") = " + hexWord(got) + ", the canonical NaN is " + hexWord(canonicalNan));
      continue;
    }
    const uint32_t expected = nativeNarrow(f);
    if (got != expected) fail("narrow", "(" + hexWord(input) + ") = " + hexWord(got) + ", native gives " + hexWord(expected));
  }
  if (lane.outOfContract != 0)
    fail("contract", ": " + std::to_string(lane.outOfContract) +
                         " primitives outside the lane contract (a shift count outside [0, 31], or an operation the HALF "
                         "compositions are not specified to use)");
}

// The reference arithmetic's groups and the wall time of each. They are deterministic and independent of the
// registered engines, so they run once per process, at catalog init, on every JVM start: their cost is reported
// (DEVICE_TYPE_LEGALIZATION_SELF_CHECK_TIMING) rather than assumed.
struct ArithmeticSelfCheck {
  std::vector<std::string> defects;
  std::vector<std::pair<const char*, int64_t>> microseconds;
};

const ArithmeticSelfCheck& arithmeticSelfCheck() {
  static const ArithmeticSelfCheck run = [] {
    ArithmeticSelfCheck result;
    const auto timed = [&result](const char* group, void (*check)(std::vector<std::string>&)) {
      const auto start = std::chrono::steady_clock::now();
      check(result.defects);
      const auto elapsed = std::chrono::steady_clock::now() - start;
      result.microseconds.emplace_back(group, std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
    };
    timed("wordPair", checkWordPairArithmetic);
    timed("packedStorage", checkPackedStorage);
    timed("softFloat64", checkSoftFloat64);
    timed("softFloat32", checkSoftFloat32);
    timed("softFloat64Math", checkSoftFloat64Math);
    timed("halfConversion", checkHalfConversion);
    timed("monotoneKey", checkMonotoneKey);
    return result;
  }();
  return run;
}

}  // namespace

std::vector<std::string> deviceTypeLegalizationSelfCheck() {
  std::vector<std::string> defects;
  checkPolicy(defects);
  const ArithmeticSelfCheck& arithmetic = arithmeticSelfCheck();
  defects.insert(defects.end(), arithmetic.defects.begin(), arithmetic.defects.end());
  return defects;
}

namespace {

// The binary64 operand corpora of the soft-path checks as words a test can replay on a DEVICE: the same fixed edge values
// and pseudo-random patterns the self-check drives the host reference with, so a legalized device path is compared with
// native on the corpus the reference was proven on. "specials" are the edge values; "values" are those plus the
// pseudo-random patterns of every kind. Hex words, no spaces.
std::string parityCorpusReport() {
  const SoftCorpus corpus = buildSoftCorpus();
  const auto line = [](const char* kind, const std::vector<uint64_t>& words) {
    std::string text = std::string("DEVICE_PARITY_CORPUS kind=") + kind + " words=";
    for (size_t i = 0; i < words.size(); ++i) text += (i == 0 ? "" : ",") + hexWord(words[i]);
    return text + "\n";
  };
  return line("specials", corpus.specials) + line("values", corpus.values);
}

}  // namespace

std::string formatDeviceTypeLegalizationReport() {
  std::string report;
  int engines = 0, legalizingProfiles = 0, profiles = 0;
  for (const std::string& engine : registeredLaneEngineNames()) {
    ++engines;
    for (const DeviceProfile& device : coverageDeviceProfiles(engine)) {
      ++profiles;
      std::string legalizes, admits;
      for (int l = 0; l < kTypeLegalizationCount; ++l) {
        const auto legalization = static_cast<TypeLegalization>(l);
        if (device.legalizes(legalization)) legalizes += (legalizes.empty() ? "" : ",") + std::string(typeLegalizationName(legalization));
      }
      for (const DataType type : kLegalizable)
        if (admittedByLegalization(device, engine, type))
          admits += (admits.empty() ? "" : ",") + DataTypeUtils::asString(type);
      // A device whose engine legalizes nothing for it prints no row: native CPU / CUDA hold every type.
      if (legalizes.empty() && admits.empty()) continue;
      ++legalizingProfiles;
      report += "DEVICE_TYPE_LEGALIZATION engine=" + engine + " device=" + device.deviceId + " legalizes=[" +
                legalizes + "] admits=[" + admits + "]\n";
    }
  }
  report += "DEVICE_TYPE_LEGALIZATION engines=" + std::to_string(engines) + " profiles=" + std::to_string(profiles) +
            " legalizing=" + std::to_string(legalizingProfiles) + "\n";
  // The self-check's own verdict. Its groups run on every host with no device (the policy over the profiles above, then
  // the word pairs, the packed storage, the soft binary64, its fmod and remainder, HALF's conversions against native
  // float16, and the monotone key against native; the 32-bit soft float of the Vulkan subnormal arms against native
  // float), so a reader of the report sees that they ran and held, not only that no issue line was printed.
  report += "DEVICE_TYPE_LEGALIZATION_SELF_CHECK groups=policy,wordPair,packedStorage,softFloat64,softFloat32,softFloat64Math,halfConversion,monotoneKey defects=" +
            std::to_string(deviceTypeLegalizationSelfCheck().size()) + "\n";
  // The wall time of each arithmetic group in this process's one run (at catalog init), in microseconds. It follows the
  // verdict line, which readers find by its prefix first.
  std::string timing = "DEVICE_TYPE_LEGALIZATION_SELF_CHECK_TIMING";
  int64_t totalMicroseconds = 0;
  for (const auto& group : arithmeticSelfCheck().microseconds) {
    timing += std::string(" ") + group.first + "=" + std::to_string(group.second) + "us";
    totalMicroseconds += group.second;
  }
  report += timing + " total=" + std::to_string(totalMicroseconds) + "us\n";
  // The device-profile override in force (ADR-0189), whose effect the per-device lines above already show, and the
  // operand corpora the device parity tests replay on the restricted device.
  report += formatDeviceProfileOverrideReport();
  report += parityCorpusReport();
  return report;
}

}  // namespace kernelspec
}  // namespace sd
