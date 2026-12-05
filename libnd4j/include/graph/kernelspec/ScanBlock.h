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

#ifndef LIBND4J_KERNELSPEC_SCANBLOCK_H
#define LIBND4J_KERNELSPEC_SCANBLOCK_H

#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// The order a SCAN token folds in, stated once (ADR-0141), mirroring
// ReduceBlock.h's "the order is data, not code" contract for REDUCE. A scan
// (cumsum/cumprod/cumsum_bp) is a prefix fold, not a reduction to one value,
// so its association is a *stage sequence* plus a launch geometry rather than
// a merge tree, but the same rule applies: every lowering lane reproduces the
// association its backend's own native kernel resolves to, not an order it
// invents locally.
//
// Two native associations exist today, and they are NOT required to
// bit-match each other (this is a real, pre-existing fp-reassociation gap,
// not one this file introduces):
//
//  - CPU (helpers/cpu/prefix.cpp): one strict serial fold over the whole
//    line in logical (or reverse, when `reverse` is set) order, rounding the
//    running accumulator to the storage dtype after every step. Every
//    CPU-style lane (CPU-MLIR, any sequential-target lane) must reproduce
//    this exact per-step-rounded serial fold, in SERIAL stage order below.
//  - CUDA (helpers/cuda/prefix.cu prefixScanKernel): a tiled Kogge-Stone
//    scan. Every SIMT/GPU-style lane (Triton, Vulkan, NVRTC/PTX) must
//    reproduce this exact KOGGE_STONE_TILED stage order below, at the
//    geometry deriveScanBlock() derives -- the one derivation native CUDA's
//    launcher and every lane share (INC-b74c4b64e8f9) -- not a block width
//    it invents.
//
// Neither recipe is "the" scan order; a row states which one its backend
// resolves to (ScanAssociation in ScanContract.h), and the lane expands
// SCAN in exactly that association.
namespace sd {
namespace kernelspec {

// Which native association a SCAN row's backend resolves to. Selected once
// per lane family (GPU/SIMT lanes get KOGGE_STONE_TILED, CPU-style sequential
// lanes get SERIAL), never guessed per op.
enum class ScanAssociation : uint8_t {
  // helpers/cpu/prefix.cpp: one accumulator, one pass, logical (or reverse)
  // order, rounded to the storage dtype after every element.
  SERIAL = 0,
  // helpers/cuda/prefix.cu prefixScanKernel: tiled Kogge-Stone scan, stage
  // order below, at the AccT-held precision until the final per-tile store.
  KOGGE_STONE_TILED,
};

// The five fixed stages of the tiled Kogge-Stone association
// (prefixScanKernel, one block per scan line, grid-stride over lines, tiles
// of `threads * itemsPerThread` elements per line):
//
//   1. STRIPED_LOAD:   thread t loads tile slots t, t+threads, t+2*threads,
//                       ... (coalesced global access) into shared memory, in
//                       scan order (reverse-indexed into the line when the
//                       row's `reverse` is set). Loads the whole tile before
//                       any thread writes it back (in-place safe).
//   2. BLOCKED_SCAN:    thread t runs an inclusive scan over ITS contiguous
//                       shared-memory segment [t*itemsPerThread,
//                       (t+1)*itemsPerThread) -- the same positions, after
//                       the barrier, hold the scan-ordered elements the
//                       striped load placed there -- and records its
//                       segment's running total.
//   3. KOGGE_STONE:     an inclusive, uniform-control-flow (every thread
//                       participates in every barrier; only active threads
//                       update) Kogge-Stone scan of the per-thread segment
//                       totals, stride doubling 1, 2, 4, ... < threads.
//   4. CARRY_FOLD:      thread t folds the cross-tile carry-in with the
//                       inclusive total of every earlier segment
//                       (totals[t-1]) to get its segment's base, applies
//                       `exclusive` (store the running value BEFORE folding
//                       in the current element, else after) across its
//                       segment, then the block's carry becomes
//                       combine(carry, totals[threads-1]) for the next tile.
//   5. STRIPED_STORE:   thread t writes its (now scanned) tile slots back at
//                       the same striped positions step 1 read from, in the
//                       same (possibly reverse) order.
enum class ScanStage : uint8_t { STRIPED_LOAD = 0, BLOCKED_SCAN, KOGGE_STONE, CARRY_FOLD, STRIPED_STORE };

// The fixed stage sequence of `association`. SERIAL has no stages (it is one
// pass, not a staged tile algorithm); KOGGE_STONE_TILED is the five stages
// above, always in this order.
std::vector<ScanStage> scanStageOrder(ScanAssociation association);

// The tiled association's geometry: `threads` lanes fold `itemsPerThread`
// contiguous elements each, so `tileSize = threads * itemsPerThread` elements
// fold per tile; `blocks = min(max(numLines, 1), maxGridBlocks)` grid-stride
// over scan lines. Derived ONCE, by deriveScanBlock: native CUDA's launcher
// (prefixScanLaunch) and every lane (scan_stage::planOf, conditionsOfScan)
// fold in exactly this geometry. The native launcher only validates it
// against the owning device's limits.
struct ScanBlock {
  unsigned int threads = 0;
  LongType itemsPerThread = 0;
  unsigned int blocks = 0;
  LongType tileSize = 0;
};

// The base the geometry is derived from. The CUDA launcher takes it from the
// "prefix_scan" LaunchDims entry (getLaunchDims, AGENTS.md); every other lane,
// which has no LaunchDims, from resolveScanBlock's reads of the SAME env names
// and defaults: BLOCK_SIZE_PREFIX_SCAN (threads, default 256),
// GRID_SIZE_PREFIX_SCAN (maxGridBlocks, default 65535),
// SHARED_MEM_SIZE_PREFIX_SCAN (sharedBytesBudget, default 16384 bytes).
// `granularity` is the declared thread-group width a short line shrinks to a
// whole multiple of: 32 on every device -- the fold association is part of
// the op's contract, so it never depends on the device's warp size.
struct ScanLaunchBase {
  LongType threads = 0;
  LongType maxGridBlocks = 0;
  LongType sharedBytesBudget = 0;
  LongType granularity = 0;
};

// The declared granularity every caller passes (see ScanLaunchBase).
constexpr LongType kScanGranularity = 32;

// Empty when the base is well formed; otherwise why not (a non-positive
// thread count, grid cap, budget, granularity or accumulator width, or a
// budget that cannot hold even one item per thread).
std::string scanBlockDefect(const ScanLaunchBase& base, size_t accBytes);

// The one geometry derivation. `itemsPerThread` is the largest value for
// which `accBytes * threads * (itemsPerThread + 1)` (tile[] plus totals[],
// prefix.cu's `AccT* totals = tile + tileSize;`) fits the budget, floored at
// 1, then made odd (bank-conflict-free 4-byte segment scans). A short line
// then shrinks: only as many whole `granularity`-wide thread groups as one
// tile needs, then no more items per thread than the line fills, so every
// thread carries data. Throws when scanBlockDefect(base, accBytes) is
// non-empty or lineLength is not positive (an empty line has no geometry;
// every caller returns before deriving one).
ScanBlock deriveScanBlock(const ScanLaunchBase& base, LongType numLines, LongType lineLength, size_t accBytes);

// deriveScanBlock over the env-read base (see ScanLaunchBase) with the
// declared granularity. Throws when `association` is SERIAL (it has no block
// geometry -- callers must not ask for one).
ScanBlock resolveScanBlock(ScanAssociation association, LongType numLines, LongType lineLength, size_t accBytes);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SCANBLOCK_H
