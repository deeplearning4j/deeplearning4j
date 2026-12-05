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

#ifndef LIBND4J_KERNELSPEC_DEVICE_TYPE_LEGALIZATION_H
#define LIBND4J_KERNELSPEC_DEVICE_TYPE_LEGALIZATION_H

// The shared device-type legalization (ADR-0184): what a device cannot hold or
// compute natively is converted in THE LANE'S LOWERING, never declined as a
// row / admission fact, and NEVER NARROWED (a narrowed type differs from native
// by a whole rounding per operation; parity is bit-exact). ONE mechanism for
// every lane, driven by the device's declared DeviceProfile capabilities and by
// the legalizations the lane's lowering declares at its registration
// (DeviceProfile.h's TypeLegalization, registerEngineTypeLegalizations):
//
//   FP64_SOFT_EXACT    DOUBLE computes EXACTLY on a device with no f64: a DOUBLE
//                      value is its IEEE binary64 bit pattern, one 64-bit
//                      word, and every operation is integer arithmetic that
//                      returns the bits native's instruction returns (round to
//                      nearest even, subnormals, infinities, NaNs and signed
//                      zeros included) -- the ONE algorithm definition
//                      SoftFloat64.h, instantiated over each lane's word
//                      primitives (MLIR arith for Vulkan / Level Zero, StableHLO
//                      ui64 tensors, MLX uint64 arrays, host uint64_t for the
//                      self-check below). No numeric property: it is bit-exact.
//   INT64_WORD_PAIR    INT64 / UINT64 compute on exact (low, high) 32-bit word
//                      pairs: add, subtract, multiply, shifts, comparisons,
//                      division and remainder, int <-> float conversions -- the
//                      same value as 64-bit arithmetic for every operand.
//   STORAGE8_PACKED    BOOL / INT8 / UINT8 / FP8 storage packed four to a
//   STORAGE16_PACKED   32-bit word (INT16 / UINT16 / BFLOAT16: two), with an
//                      exact bitfield extract on load and an exact masked
//                      insert on store; never a truncation of the value.
//   FP8_WIDEN_NARROW   FP8 storage is its byte; it widens to FLOAT32 for
//                      compute and narrows back by the central round-to-
//                      nearest-even + saturation rule (ConversionCompositions.h).
//                      HALF and BFLOAT16 storage the same way through their
//                      STORAGE_ROUND statements: FLOAT32 compute, rounded back
//                      to nearest even into the stored format.
//   FP16_WIDEN_NARROW  HALF on a device with no native HALF storage (a Vulkan
//                      device without shaderFloat16 or storageBuffer16BitAccess)
//                      is its UINT16 code: every f16 -> f32 widening and f32 -> f16
//                      narrowing is the central integer composition
//                      (ConversionCompositions.h composeHalfBitsToFloat /
//                      composeFloatToHalfBits: subnormals, infinities, overflow and
//                      the canonical NaN exactly as types/float16.h gives them),
//                      compute is FLOAT32, and the code rides the device's 16-bit
//                      integer storage -- native, or packed two to a word
//                      (STORAGE16_PACKED). The device's storage list is the one fact
//                      (no HALF in it, UINT16 held): a device with native HALF keeps
//                      its native kernels.
//
// Admission asks the device (DeviceProfile::legalizes / hasOrLegalizes); a lane
// binds the carrier types this header names (legalizedComputeType /
// legalizedStorageCarrier); the lowering applies the legalization. Only a type
// no legalization represents declines, with its reason.
//
// This header also holds the legalizations' REFERENCE arithmetic in plain C++:
// the specification the lowerings implement (the Vulkan wide-integer lowering,
// the packed-storage lowering) and the self-check the catalog gate runs on every
// host (deviceTypeLegalizationSelfCheck), so a lowering's semantics are checked
// against native arithmetic where no device of the class exists. The soft
// binary64's reference is SoftFloat64.h itself: the self-check instantiates it
// over plain uint64_t and compares every operation's BITS with native double.

#include <array/DataType.h>
#include <graph/kernelspec/DeviceProfile.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// ── 1. the plan ───────────────────────────────────────────────────────────────

// The type a lane's lowering carries a `compute` statement's values as on
// `device`: UINT64 for a DOUBLE compute on a device whose engine legalizes
// FP64_SOFT_EXACT (the value is still the exact binary64 DOUBLE, held as its
// 64-bit pattern word the central SoftFloat64 computes on), `compute` itself
// otherwise. Never FLOAT32: a DOUBLE is not narrowed.
DataType legalizedComputeType(const DeviceProfile& device, DataType compute);

// The type a `storage` operand is carried as inside the lowering: UINT64 for
// DOUBLE storage on a device whose engine legalizes FP64_SOFT_EXACT (the same
// 64 bits, reinterpreted at the region boundary -- no conversion, no rounding),
// `storage` itself otherwise (a 64-bit integer stays a word pair of its own
// type; packed and FP8 storage stay the stored type, their extract / insert /
// conversion is the lowering's).
DataType legalizedStorageCarrier(const DeviceProfile& device, DataType storage);

// What one (compute, storage) binding needs on one device.
struct DeviceTypePlan {
  DataType compute = DataType::UNKNOWN;    // what the statement computes in, as asked
  DataType storage = DataType::UNKNOWN;    // what the operand holds, as asked
  DataType computeAs = DataType::UNKNOWN;  // what the lowering computes in (legalizedComputeType)
  DataType storageAs = DataType::UNKNOWN;  // what the lowering carries the storage as (legalizedStorageCarrier)
  TypeLegalizationMask legalizations = 0;  // the legalizations this binding applies, as typeLegalizationBit
  bool legalized() const { return legalizations != 0; }
  bool applies(TypeLegalization legalization) const {
    return (legalizations & typeLegalizationBit(legalization)) != 0;
  }
  // "DOUBLE computed exactly from integer operations on its 64-bit pattern (FP64_SOFT_EXACT); 8-bit storage packed
  // four to a 32-bit word (STORAGE8_PACKED)": the text DSP diagnostics and audit reasons name; empty when nothing
  // is legalized.
  std::string describe() const;
};

// No legalization is a numeric property: FP64_SOFT_EXACT returns native's bits, INT64_WORD_PAIR native's integers,
// the packed and FP8 legalizations native's stored values, so a legalized binding is held to ZERO tolerance against
// native -- there is no declared bound, and no narrowed result for one to describe.
DeviceTypePlan planDeviceTypes(const DeviceProfile& device, DataType compute, DataType storage);

// ── 2. reference arithmetic (the lowerings' specification) ──────────────────

// A 64-bit integer as (low, high) 32-bit words: INT64_WORD_PAIR's value. Every
// operation below is the exact two's-complement result of the 64-bit operation
// on the combined values (a signed operation reads the pair as int64_t, an
// unsigned one as uint64_t); the combination across words uses 32-bit adds,
// compares and shifts only.
struct WordPair {
  uint32_t lo = 0;
  uint32_t hi = 0;
};

WordPair wordPairOf(uint64_t value);
uint64_t wordPairValue(const WordPair& value);

WordPair wordPairAdd(const WordPair& a, const WordPair& b);
WordPair wordPairSub(const WordPair& a, const WordPair& b);
WordPair wordPairNeg(const WordPair& a);
// The low 64 bits of the product (the same for signed and unsigned operands).
WordPair wordPairMul(const WordPair& a, const WordPair& b);
// Shifts by `amount` in [0, 63]; the right shift is arithmetic for `arithmetic`.
WordPair wordPairShl(const WordPair& a, uint32_t amount);
WordPair wordPairShr(const WordPair& a, uint32_t amount, bool arithmetic);
bool wordPairUnsignedLess(const WordPair& a, const WordPair& b);
bool wordPairSignedLess(const WordPair& a, const WordPair& b);
// Restoring long division, one quotient bit per step, constant shifts of 1 only: the 64-step loop a
// lowering without 64-bit division emits. `divisor` must be nonzero.
void wordPairDivModUnsigned(const WordPair& dividend, const WordPair& divisor, WordPair& quotient,
                            WordPair& remainder);
// Truncating signed division and remainder (the remainder has the dividend's sign); `divisor` is
// nonzero and, for the quotient, not -1 with the dividend INT64_MIN (the one overflow).
void wordPairDivModSigned(const WordPair& dividend, const WordPair& divisor, WordPair& quotient,
                          WordPair& remainder);
// The correctly rounded (nearest even) FLOAT32 of the signed / unsigned 64-bit value, from the
// words alone: the single-rounding conversion a lowering emits for sitofp / uitofp to f32.
float wordPairToFloat(const WordPair& value, bool isSigned);
// The truncation toward zero of a finite FLOAT32 whose magnitude is below 2^63 (2^64 unsigned), as
// the words: the fptosi / fptoui a lowering emits after the central saturating clamp.
WordPair wordPairFromFloat(float value, bool isSigned);

// Packed storage: `bits` (8 or 16) wide elements in an array of 32-bit words, element i at bit
// (i * bits) % 32 of word (i * bits) / 32, little-endian (the bytes of the same buffer).
uint32_t packedLoad(const uint32_t* words, int64_t index, int bits);
// The word after storing the low `bits` of `value` into element `index` (every other element kept).
uint32_t packedStoreWord(uint32_t word, int64_t index, int bits, uint32_t value);

// ── 3. the catalog self-check ─────────────────────────────────────────────────

// Every defect of the legalization policy and its reference arithmetic, one line each; empty when
// consistent. Runs on every host with no device: the policy over each registered engine's coverage
// profiles (a legalized capability is admitted, an unlegalized one still declines, holdsStorage /
// computesIn / deviceTypeRejection / lacks agree), and the reference arithmetic against native
// 64-bit, byte / half-word and FLOAT32 arithmetic on a fixed corpus, plus the central soft binary64
// (SoftFloat64.h over uint64_t) against native double BIT FOR BIT on every operation the lowerings
// use: add, subtract, multiply, divide, sqrt, fused multiply-add, every comparison predicate,
// maximum / minimum, the five roundings to an integer, the conversions to and from FLOAT32 / HALF /
// BFLOAT16 and from and to integers, over specials, subnormals, ties and a pseudo-random corpus, and
// HALF's own legalization (FP16_WIDEN_NARROW): the central widening of all 65536 HALF codes and the
// narrowing of every FLOAT32 that decides a rounding, against types/float16.h bit for bit.
// KernelSpecConsistency.cpp counts each line as a blocking catalog issue (DEVICE_TYPE_LEGALIZATION).
std::vector<std::string> deviceTypeLegalizationSelfCheck();

// The legalization policy as the catalog report prints it, one line per (engine, coverage profile):
// "DEVICE_TYPE_LEGALIZATION engine=<e> device=<id> legalizes=<names> admits=<types>", the totals line
// "DEVICE_TYPE_LEGALIZATION engines=<n> profiles=<n> legalizing=<n>" and the self-check's verdict
// "DEVICE_TYPE_LEGALIZATION_SELF_CHECK groups=<names> defects=<n>" (deviceTypeLegalizationSelfCheck's defect count).
std::string formatDeviceTypeLegalizationReport();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DEVICE_TYPE_LEGALIZATION_H
