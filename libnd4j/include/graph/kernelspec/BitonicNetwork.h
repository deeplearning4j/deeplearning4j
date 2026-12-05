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

#ifndef LIBND4J_KERNELSPEC_BITONICNETWORK_H
#define LIBND4J_KERNELSPEC_BITONICNETWORK_H

#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// The compare-exchange step schedule an ORDER token's SIMT/GPU association
// folds in, stated once (ADR-0141), mirroring ReduceBlock.h/ScanBlock.h's
// "the order is data, not code" contract. legacy_sort/top_k's CUDA path
// (loops/cuda/specials/bitonicSortStep.cu bitonicSortStepKernelKey, driven
// by a host loop over (j, k) pairs, one kernel launch per pair -- the loop
// itself lives outside bitonicSortStep.cu, which only takes j/k as per-call
// launch parameters) is the classic textbook bitonic sorting network:
//
//   for (k = 2; k <= n; k <<= 1)
//     for (j = k >> 1; j > 0; j >>= 1)
//       launch one compare-exchange pass with this (j, k):
//         each element i is paired with i ^ j; the pair is swapped into
//         ascending or descending order depending on whether (i & k) == 0
//         (ADR-0128's bitonic direction rule) and the row's `descending`.
//
// This requires n (the TAD length being sorted) to be a power of two.
// loops/cuda/specials/bitonicArbitraryStep.cu is the native kernel's own
// fallback for non-power-of-two (or over-sized power-of-two,
// SORT_BITONIC_MAX_LENGTH) full/pair sorts, modeled below as the
// BITONIC_ARBITRARY_LENGTH association / bitonicArbitrarySchedule(): a
// Batcher-style bitonic merge over windows of a power-of-two size, read
// straight from the host loop that drives it
// (legacy/cuda/NativeOps_sort.cu's sort()/sortByKey()/sortByValue()):
//
//   max = windowBound(length)              // = 2 * nextPowerOfTwo(length)
//   for (outerWindow = 2; outerWindow < max; outerWindow <<= 1)
//     n = outerWindow; reverse = 0
//     do { launch step(window = n, reverse); n >>= 1; reverse = 1; }
//     while (n > 1)
//
// Partners past `length` are skipped (a bounds check in the kernel, not a
// padding write) -- the sentinel-by-omission this file's own PADDING note
// below describes for BITONIC_POWER_OF_TWO.
//
// loops/cuda/specials/oesTad.cu is a second, unrelated fallback -- TAD_SORT/
// PAIR_TAD_SORT's per-row network, used for every TAD length (no
// power-of-two requirement at all). It is a plain odd-even transposition
// sort, modeled below as the ODD_EVEN_TRANSPOSITION association /
// oddEvenTranspositionRounds(): `length` rounds, round r comparing every
// disjoint adjacent pair (2*tid + r%2, 2*tid + r%2 + 1) that lies inside
// [0, length) -- pairs (0,1),(2,3),... on an even round, (1,2),(3,4),... on
// an odd one. This is a structurally different schedule from the bitonic
// merge network above (no windows, no merge direction, no padding needed
// for any length >= 1), hence the separate association rather than folding
// both arbitrary-length fallbacks into one.
//
// CROSS-BACKEND CAVEAT, UPDATED (this used to warn CPU and CUDA/Vulkan could
// break ties differently; that gap is now closed for every ORDER kind with
// an observable companion). ops/declarable/helpers/top_k.h's
// legacySortComesBefore / legacySortExchangeGreater is the one native
// comparator every EMIT lane with ties-that-matter now calls directly: CPU's
// paired sort (ops/impl/specials_double.hpp's quickSort_parallel_key/_value,
// backing PAIR_SORT/PAIR_TAD_SORT) calls legacySortComesBefore; CUDA's
// bitonic/arbitrary/odd-even kernels (bitonicSortStep.cu,
// bitonicArbitraryStep.cu, oesTad.cu) call legacySortExchangeGreater, the
// same policy pre-counter-rotated for an exchange-style network's own
// ambient `descending` flip (see that header's doc comment for the proof
// the two shapes agree). top_k/in_top_k already shared one native policy
// this way via topKRanksBefore before this fix. FULL_SORT/TAD_SORT (no
// companion payload riding along) still have an observable tie order for
// floating keys -- +0 / -0 and NaN payloads compare equal yet differ in
// bits -- so the CUDA full sort runs the Key kernels with an original-index
// buffer, and the odd-even TAD kernel breaks ties by logical position.
// What remains open is EMIT-vs-EXPAND, not EMIT-vs-EMIT:
// an EXPAND lane (no native sort primitive of its own) has no C++ function
// to call, so it instead derives the identical policy from
// OrderContract.h's orderComesBeforeExpr(), stated once there as kexpr data
// (ExprOp nodes) a lane's own translator lowers, provably the same case
// split as legacySortComesBefore by construction (see that function's doc
// comment). One policy, stated twice on purpose -- once as C++ for a lane
// with a native primitive to call it from, once as kexpr data for a lane
// that must synthesize it -- never two independently-maintained policies.
//
// STABILITY, for a lane that EXPANDS the token instead (no native sort
// primitive -- the bitonic network below is what it expands to). ADR-0128's
// scatter-grouping order, top_k's documented tie order and legacy_sort's
// documented order all depend on a STABLE sort, and plain bitonic
// compare-exchange is not stable on its own. An EXPAND lane therefore never
// compares on the row's key alone: it compares on the composite key
// (key, originalIndex) -- originalIndex ascending breaks every tie the same
// way a stable sort would, independent of the row's `descending` (direction
// flips the key comparison only; the index tie-break is always ascending).
// This makes the network's own compare-exchange schedule deterministic and
// matches what ADR-0128/top_k/legacy_sort need, WITHOUT requiring the
// network to match CPU's std::sort tie order bit-for-bit (a separate, still
//-open gap the CROSS-BACKEND CAVEAT above states).
//
// PADDING. The network requires a power-of-two length; `nextBitonicLength`
// below gives the lane the padded length to allocate. Pad positions
// [n, paddedLength) get a sentinel key chosen so every sentinel compares as
// the weakest element UNDER THE ROW'S OWN DIRECTION (the value that sorts
// last: the dtype's +infinity-equivalent for an ascending row, the
// -infinity-equivalent for a descending one) -- this pins every sentinel to
// the tail positions regardless of direction, so a lane drops
// [n, paddedLength) unconditionally after the network settles, never
// re-deriving which end holds them. Sentinel originalIndex values are set
// beyond the real array's length (n, n+1, ..., paddedLength-1) purely to
// keep the composite-key comparator total among sentinels too (the network
// still needs a deterministic order between two sentinels mid-pass). A
// sentinel's NaN behavior must match whatever the native sort's own NaN
// placement already is (specials_single.hpp / the CUDA key comparator) --
// NaN is already an extreme-like value in most native comparators, and a
// sentinel must sit on the SAME side NaN does, never a separately invented
// convention that could interleave incorrectly with a real NaN in the row's
// own data.
namespace sd {
namespace kernelspec {

// Which native association an ORDER row's backend resolves to.
enum class OrderAssociation : uint8_t {
  // ops/impl/specials_single.hpp: std::sort / quickSort_parallel_internal,
  // unstable, CPU-style sequential (or threaded-chunked) target.
  SEQUENTIAL_UNSTABLE = 0,
  // loops/cuda/specials/bitonicSortStep.cu: the power-of-two bitonic network
  // below. GPU/SIMT lanes (Triton, Vulkan, NVRTC/PTX) reproduce this.
  BITONIC_POWER_OF_TWO,
  // loops/cuda/specials/bitonicArbitraryStep.cu: the windowed Batcher-style
  // bitonic merge network for a length that need not be a power of two (or
  // exceeds SORT_BITONIC_MAX_LENGTH). See bitonicArbitrarySchedule() below.
  BITONIC_ARBITRARY_LENGTH,
  // loops/cuda/specials/oesTad.cu: the per-TAD odd-even transposition sort,
  // valid for any length >= 1, no padding. See oddEvenTranspositionRounds()
  // below.
  ODD_EVEN_TRANSPOSITION,
};

// One compare-exchange launch of the bitonic network: pass `j, k` of the
// (k = 2; k <= n; k <<= 1) / (j = k >> 1; j > 0; j >>= 1) nested schedule.
// j/k are LongType (not int), matching loops/cuda/specials/bitonicSortStep.cu's launcher
// signatures: windowBound(length) can reach 1 << 31 for length just above 1 << 30, which wraps
// negative under int32 arithmetic. This file has no consumer today, but it is the
// DSL foundation future Vulkan/Triton sort emitters read from -- staying int here would
// re-import the same overflow the day it is wired.
struct BitonicStep {
  LongType j = 0;
  LongType k = 0;
};

// The full (j, k) schedule for a power-of-two length `n`, in launch order.
// Throws when `n` is not a power of two or is less than 2 (BITONIC_POWER_OF_TWO
// has no schedule below that; a row at a shorter/non-power-of-two length must
// resolve to a different association, not pad silently into this one).
std::vector<BitonicStep> bitonicSchedule(LongType n);

// True when `n` is exactly the length BITONIC_POWER_OF_TWO supports.
bool isBitonicLength(LongType n);

// The padded length an EXPAND lane allocates for a non-power-of-two `n`:
// `n` itself when already a power of two (>= 2), else the next power of two
// above it. Positions [n, result) are the sentinel padding the STABILITY/
// PADDING note above states the comparator and tail-truncation rule for.
// Throws when `n < 1`.
LongType nextBitonicLength(LongType n);

// One compare-exchange launch of the BITONIC_ARBITRARY_LENGTH network:
// `window` is the kernel's own parameter name (loops/cuda/specials/
// bitonicArbitraryStep.cu), i.e. the current merge half-step width -- NOT
// the host loop's outer `outerWindow` variable, which only ever appears as
// this step's largest `window` value (`reverse == 0`) before halving.
// `reverse == 0` pairs element j of a window's first half with the
// window's mirrored element (the first step of a merge); `reverse != 0`
// pairs it with element j + half (every later, shrinking step). A partner
// at or past `length` is skipped by the kernel, not padded.
struct BitonicArbitraryStep {
  LongType window = 0;
  int reverse = 0;
};

// The full BITONIC_ARBITRARY_LENGTH schedule for `length` (need not be a
// power of two, and valid for a power of two too -- NativeOps_sort.cu's
// sort()/sortByKey()/sortByValue() fall back to this association whenever
// isPowerOfTwo(length) is false or length exceeds SORT_BITONIC_MAX_LENGTH).
// Empty for `length < 2` (nothing to compare). Throws when `length < 1`.
std::vector<BitonicArbitraryStep> bitonicArbitrarySchedule(LongType length);

// The ODD_EVEN_TRANSPOSITION round count for `length` (loops/cuda/specials/
// oesTad.cu's execOesTadKernelKey): a lane runs `length` rounds; round r in
// [0, length) compares every disjoint adjacent pair (2*tid + r%2,
// 2*tid + r%2 + 1) that lies inside [0, length) -- pairs (0,1),(2,3),... on
// an even round, (1,2),(3,4),... on an odd one. No padding: valid for every
// length >= 1 (length < 2 simply never has an in-range pair on any round).
// Throws when `length < 0`.
LongType oddEvenTranspositionRounds(LongType length);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_BITONICNETWORK_H
