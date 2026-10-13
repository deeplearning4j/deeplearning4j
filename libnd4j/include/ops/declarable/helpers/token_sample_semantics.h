/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// Token-sampling rules shared by every backend (CPU, CUDA, Vulkan).
//
// CPU and CUDA call these functions directly; the Vulkan sampler kernels
// mirror them, and platform-tests check all three against one Java reference.
// A change here is a change to every backend's sampled-token stream.
//
// Implemented stage order (all backends):
//   stop-token suppression -> penalties -> min-p -> typical-p -> XTC
//   -> temperature -> top-k -> softmax -> top-p -> multinomial / greedy
//
// Cutoff contract (top-k, top-p, typical-p): every cutoff KEEPS TIES. A token
// is kept when its key is >= the cutoff key, so all tokens equal to the k-th /
// boundary key survive.
//   - top-k key is the temperature-scaled logit tv = saturate(logit * invTemp)
//     (tokenSampleTemperatureScale; invTemp computed once on the host in f32).
//     Multiplication is correctly rounded on every backend, so the top-k kept
//     set is bit-identical everywhere.
//   - top-p key is the weight w = exp(tv - rowMax) over the top-k survivors: the
//     smallest prefix (descending w) whose mass reaches topP * keptMass; the
//     boundary weight is the cutoff.
// Min-p compares in log space against a host-computed log(minP), so it is exact
// on every backend: keep iff (logit - rowMax) >= log(minP).
// XTC keeps the least probable token among those with p >= threshold; equal
// probabilities resolve to the LOWEST index (tokenSampleXtcTakeOther).
// Penalties count EVERY in-range history token per row (no distinct-token cap).
// Overflow: a stage that scales a logit (temperature, penalties) saturates the
// result to the finite AccT range (tokenSampleSaturate), and a penalized value
// is stored into T clamped to T's finite unmasked range
// (tokenSampleStorePenalized), so a finite unmasked logit never turns into
// +-inf, NaN or the mask sentinel -- a row with a finite unmasked column
// always yields a candidate, never V.
//
// Multinomial pick: target = u * keptMass, scan kept tokens in INDEX order and
// take the first whose running mass reaches target; if rounding leaves none,
// take the kept argmax under greedyTakeOther.
//
// Masked columns (tokenSampleIsMasked): a column whose logit is at or below the
// dtype's mask sentinel -infOrMax<T> (what stop suppression and every filter
// stage store; a true -inf input is masked too) has weight EXACTLY 0 -- never
// exp(-88) from sd_exp's input clamp. It is never kept, never sampled (not even
// with u == 0), never an XTC qualifier, never a greedy candidate, contributes
// nothing to any sum / entropy, and is left untouched by penalties so it stays
// masked. A row with no unmasked column yields vocabSize (V) from both greedy and
// sampling. The test reads the raw (pre-temperature) logit widened to AccT, which
// is exact for every dtype.
//

#ifndef LIBND4J_TOKEN_SAMPLE_SEMANTICS_H
#define LIBND4J_TOKEN_SAMPLE_SEMANTICS_H

#include <array/DataTypeUtils.h>
#include <graph/RandomGenerator.h>
#include <system/common.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

// Node state of the token-sampling RNG stream. Nonzero (RandomGenerator would
// substitute its default for 0) and below 2^32, so a kernel that mixes only the
// low 32-bit state words reproduces it bit-exactly.
static constexpr LongType kTokenSampleNodeState = 0x6B53414DLL;

// Draw indices per row: draw 0 gates XTC, draw 1 is the multinomial target.
static constexpr LongType kTokenSampleDrawXtcGate = 0;
static constexpr LongType kTokenSampleDrawTarget = 1;
static constexpr LongType kTokenSampleDrawsPerRow = 2;

// Resolve the caller seed once per sampling call (or once per decode). A
// positive seed is used as-is; seed <= 0 asks for a nondeterministic stream and
// takes RandomGenerator's own time-based root state.
SD_INLINE SD_HOST LongType resolveTokenSampleSeed(LongType seed) {
  if (seed > 0) return seed;
  graph::RandomGenerator generator(0, kTokenSampleNodeState);
  const LongType root = generator.rootState();
  return root != 0 ? root : 1;
}

// Root seed of one decode step. Never 0: RandomGenerator maps a 0 root to the
// wall clock, which would make that step irreproducible.
SD_INLINE SD_HOST_DEVICE LongType tokenSampleStepSeed(LongType resolvedSeed, LongType step) {
  const LongType root = resolvedSeed + step;
  return root != 0 ? root : 1;
}

// Uniform draw in [0, 1). Bit-identical to
//   RandomGenerator(rootSeed, kTokenSampleNodeState)
//       .relativeT<float>(row * kTokenSampleDrawsPerRow + draw)
// (xoroshiro32 + the 23-bit mantissa fill of relativeT<float>), written out so
// device code can call it without RandomGenerator's host-only constructor.
SD_INLINE SD_HOST_DEVICE float tokenSampleUniform(LongType rootSeed, LongType row, LongType draw) {
  uint64_t s0 = static_cast<uint64_t>(rootSeed != 0 ? rootSeed : 1);
  uint64_t s1 = static_cast<uint64_t>(kTokenSampleNodeState);
  const uint64_t index = static_cast<uint64_t>(row * kTokenSampleDrawsPerRow + draw);
  s0 ^= ((index + 2) * (s1 + 24243287));
  s1 ^= ((index + 2) * (s0 + 723829));
  const uint32_t lower32 = static_cast<uint32_t>(s1 ^ s0);
  const uint32_t mixed = lower32 * 0x9E3779BBu;
  const uint32_t bits = ((mixed << 5) | (mixed >> 27)) * 5u;
  union {
    uint32_t u;
    float f;
  } value;
  value.u = 0x3f800000u | (bits >> 9);
  return value.f - 1.0f;
}

// Mask test for a logit of storage type T read as AccT (the raw value, before
// temperature): at or below the dtype sentinel -infOrMax<T> (-inf for
// float/double, -65504 for half, -max for bfloat16). NaN is not masked.
template <typename T, typename AccT>
SD_INLINE SD_HOST_DEVICE bool tokenSampleIsMasked(AccT value) {
  return value <= -static_cast<AccT>(sd::DataTypeUtils::infOrMax<T>());
}

// Token mask (the optional INT32 mask input of token_sample, sampling_penalties,
// typical_p_filter and xtc_filter): a packed allow-bitmask of ceil(V / 32) words
// per row, bit (v & 31) of word (v >> 5) set = column v allowed. A column whose
// bit is clear reads as the dtype mask sentinel -infOrMax<T> at the LAST
// sequence position -- exactly as if that sentinel had been stored there, so it
// is masked under tokenSampleIsMasked and every rule above applies unchanged.
// `words == nullptr` (no mask input) allows every column.
SD_INLINE SD_HOST_DEVICE bool tokenSampleMaskAllows(const int32_t* words, LongType rowBase, LongType wordStride,
                                                    LongType column) {
  if (words == nullptr) return true;
  const uint32_t word = static_cast<uint32_t>(words[rowBase + (column >> 5) * wordStride]);
  return ((word >> static_cast<uint32_t>(column & 31)) & 1u) != 0u;
}

// The value a masked-input stage reads for one column: the raw logit when the
// mask allows it, otherwise the dtype sentinel -infOrMax<T> widened to AccT
// (the value a materialized masked copy would hold).
template <typename T, typename AccT>
SD_INLINE SD_HOST_DEVICE AccT tokenSampleMaskedRead(T raw, bool allowed) {
  return allowed ? static_cast<AccT>(raw) : -static_cast<AccT>(sd::DataTypeUtils::infOrMax<T>());
}

// Greedy compare: larger value wins, exact ties go to the SMALLER index, and an
// absent candidate (index >= vocabSize, value -inf) never wins.
template <typename AccT>
SD_INLINE SD_HOST_DEVICE bool greedyTakeOther(AccT currentVal, LongType currentIdx, AccT otherVal,
                                              LongType otherIdx, LongType vocabSize) {
  const bool currentValid = currentIdx < vocabSize;
  const bool otherValid = otherIdx < vocabSize;
  if (!otherValid) return false;
  if (!currentValid) return true;
  if (otherVal > currentVal) return true;
  return otherVal == currentVal && otherIdx < currentIdx;
}

// XTC survivor compare (argmin over the qualifying tokens): smaller probability
// wins, exact ties go to the SMALLER index, and an absent candidate (index >=
// vocabSize) never wins. Order-independent, so a tree reduction picks the same
// column for every launch geometry and the serial CPU scan agrees with it.
template <typename AccT>
SD_INLINE SD_HOST_DEVICE bool tokenSampleXtcTakeOther(AccT currentVal, LongType currentIdx, AccT otherVal,
                                                      LongType otherIdx, LongType vocabSize) {
  const bool currentValid = currentIdx < vocabSize;
  const bool otherValid = otherIdx < vocabSize;
  if (!otherValid) return false;
  if (!currentValid) return true;
  if (otherVal < currentVal) return true;
  return otherVal == currentVal && otherIdx < currentIdx;
}

// Sampler block reductions halve the block width each round, so a block that is
// not a power of two would silently drop partials; 256 is the kernels'
// __launch_bounds__ cap. Launchers reject any other "token_sample" geometry.
SD_INLINE SD_HOST bool tokenSampleBlockIsValid(LongType threads) {
  return threads > 0 && threads <= 256 && (threads & (threads - 1)) == 0;
}

// Saturation of a scaled logit to the finite range of its accumulator AccT
// (float or double): +-inf becomes +-DataTypeUtils::max<AccT>() (FLT_MAX /
// DBL_MAX); every finite value, and NaN, passes through unchanged. Every stage
// that scales a logit -- temperature (tokenSampleTemperatureScale) and the
// penalties (tokenSamplePenalize) -- saturates its result, so a finite unmasked
// logit never becomes +-inf: an all -FLT_MAX FLOAT row at temperature < 1 keeps
// rowMax = -FLT_MAX and weights exp(0) = 1 instead of -inf - -inf = NaN (and V).
// The mask decision is unaffected: it is always taken on the raw logit. For any
// input whose scaled value is finite the result is bit-identical.
template <typename AccT>
SD_INLINE SD_HOST_DEVICE AccT tokenSampleSaturate(AccT value) {
  const AccT finiteMax = sd::DataTypeUtils::max<AccT>();
  return value > finiteMax ? finiteMax : (value < -finiteMax ? -finiteMax : value);
}

// Temperature-scaled logit tv = saturate(logit * invTemp), in AccT. Applied to
// every column (masked or not): a masked column's tv only feeds rowMax and the
// top-k key scan, where it stays at or below every unmasked tv (-inf -> -max,
// unmasked tv >= -max), so neither the row max nor the kept unmasked set moves.
template <typename AccT>
SD_INLINE SD_HOST_DEVICE AccT tokenSampleTemperatureScale(AccT logit, AccT invTemp) {
  return tokenSampleSaturate<AccT>(logit * invTemp);
}

// Inverse temperature applied by multiplication (correctly rounded everywhere).
// A temperature so small that 1/temperature exceeds the float range saturates to
// FLT_MAX instead of +inf (0 * inf would make a zero logit NaN); every factor
// that fits a float is the plain static_cast, bit for bit.
SD_INLINE SD_HOST float tokenSampleInverseTemperature(double temperature) {
  if (!(temperature > 0.0)) return 1.0f;
  const double inverse = 1.0 / temperature;
  const float finiteMax = sd::DataTypeUtils::max<float>();
  return inverse >= static_cast<double>(finiteMax) ? finiteMax : static_cast<float>(inverse);
}

// Repetition / frequency / presence penalty for a token seen `count` times, in
// float. Each step saturates (tokenSampleSaturate<float>), so a finite logit
// stays finite and no step can form inf - inf = NaN; finite steps are unchanged.
SD_INLINE SD_HOST_DEVICE float tokenSamplePenalize(float logit, int count, float repPenalty,
                                                   float freqPenalty, float presPenalty) {
  if (repPenalty != 1.0f) {
    logit = tokenSampleSaturate<float>(logit > 0.0f ? logit / repPenalty : logit * repPenalty);
  }
  if (freqPenalty != 0.0f) logit = tokenSampleSaturate<float>(logit - static_cast<float>(count) * freqPenalty);
  if (presPenalty != 0.0f) logit = tokenSampleSaturate<float>(logit - presPenalty);
  return logit;
}

// Range a penalized (unmasked) float logit is stored into a T logits buffer
// with, so that it stays finite AND unmasked when the next stage reads it back:
//   float / double: [-FLT_MAX, FLT_MAX] (the mask sentinel is -inf);
//   half:     [-65472, 65504] -- -65504 (0xFBFF) IS the half sentinel, so the
//             lowest unmasked half is the next value up, 0xFBFE;
//   bfloat16: [-(254/128) * 2^127, (255/128) * 2^127] -- 0xFF7E and 0x7F7F, the
//             bfloat16 sentinel being -max (0xFF7F).
// Both bounds are exact T values, so the static_cast<T> of a clamped value
// stays inside them (rounding is monotonic).
template <typename T>
SD_INLINE SD_HOST_DEVICE float tokenSampleStoreHighest() {
  return std::is_same<T, float16>::value    ? 65504.0f
         : std::is_same<T, bfloat16>::value ? 3.3895313892515355e+38f
                                            : sd::DataTypeUtils::max<float>();
}

template <typename T>
SD_INLINE SD_HOST_DEVICE float tokenSampleStoreLowestUnmasked() {
  return std::is_same<T, float16>::value    ? -65472.0f
         : std::is_same<T, bfloat16>::value ? -3.3762391092936863e+38f
                                            : -sd::DataTypeUtils::max<float>();
}

// static_cast<T> of a penalized float logit, clamped to the store range above.
// Bit-identical to the plain cast for every value that cast kept finite and
// unmasked; a value that would have rounded to +inf, -inf or the T sentinel
// stores the nearest finite unmasked T instead.
template <typename T>
SD_INLINE SD_HOST_DEVICE T tokenSampleStorePenalized(float logit) {
  const float highest = tokenSampleStoreHighest<T>();
  const float lowest = tokenSampleStoreLowestUnmasked<T>();
  return static_cast<T>(logit > highest ? highest : (logit < lowest ? lowest : logit));
}

// Host-computed min-p threshold in log space; see tokenSampleMinPKeeps.
SD_INLINE SD_HOST float tokenSampleMinPLogThreshold(double minP) {
  return static_cast<float>(std::log(minP));
}

SD_INLINE SD_HOST_DEVICE bool tokenSampleMinPKeeps(float logit, float rowMax, float logMinP) {
  return (logit - rowMax) >= logMinP;
}

// XTC fires for a row when its gate draw is below xtcProbability.
SD_INLINE SD_HOST_DEVICE bool tokenSampleXtcFires(float gateDraw, float xtcProbability) {
  return gateDraw < xtcProbability;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_TOKEN_SAMPLE_SEMANTICS_H
