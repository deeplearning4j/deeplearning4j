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

#ifndef LIBND4J_KERNELSPEC_REDUCEBLOCK_H
#define LIBND4J_KERNELSPEC_REDUCEBLOCK_H

#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// The block a row reduction folds in, stated once (ADR-0141). The native
// kernels launch with the width it resolves to, and every lowering lane expands
// REDUCE in the association it resolves to (KernelTemplates.h ReduceOrder), so
// no backend states its own block or order.

namespace sd {
namespace kernelspec {

// From `fromLength` reduced elements on, the block is `threads` wide, or the
// integer in environment variable `env` when that is set.
struct ReduceBlockTier {
  LongType fromLength = 0;
  int threads = 0;
  std::string env;
};

// Thread t of a B-wide block folds elements t, t + B, t + 2B, ... in index
// order; the partials then merge by a binary tree within each `group` threads
// and one tree over the group totals (group 0: one tree over the block). Each
// tree merges position i with i + n/2, and a position with no element holds
// the start, which every partial has already joined, so merging it changes no
// bit (aggregatePartials, which merges only the positions holding elements,
// associates alike).
//
// The one slice of a reduction over every axis spreads across a grid of up to
// `maxBlocks` such blocks, the fewest that cover it (getReduceDims): thread t
// of block b folds elements bB + t, bB + t + S, ... (S the grid's threads),
// each block merges its partials as above, and the block results merge as one
// block's partials do: thread t folds results t, t + B, ... and one tree
// merges them. 0 runs the slice on one block.
struct ReduceBlockSpec {
  std::vector<ReduceBlockTier> tiers;  // ascending fromLength, the first from 0; empty states no block
  int maxThreads = 0;                  // cap after the environment; 0 is none
  bool fitRow = false;                 // a row shorter than the block runs the whole groups that cover it
  int group = 0;
  int maxBlocks = 0;
  std::string maxBlocksEnv;             // optional native grid-cap environment override
  bool gridWhenSingleOutput = false;   // SummaryStats selects its scalar grid by output length
};

// Where a reduced slice runs: on one block (each slice of a reduction along
// some axes), or across the spec's grid (the single slice of a reduction over
// every axis).
enum class ReduceLaunch : uint8_t { BLOCK, GRID };

// One reduced length's block. `threads` is the native launch width and
// `blocks` the blocks one slice spreads across; a lane folds in `lanes`
// partials per block merged by `group`-wide trees, which associates exactly as
// the native block does. `lanes` is 0 when no power of two does.
struct ReduceBlock {
  int threads = 0;
  int lanes = 0;
  int group = 0;
  int blocks = 1;
};

// Empty when `spec` is well formed.
std::string reduceBlockDefect(const ReduceBlockSpec& spec);

// Throws when `spec` is malformed or states no block, or its environment
// override is not a positive integer.
ReduceBlock resolveReduceBlock(const ReduceBlockSpec& spec, LongType length,
                               ReduceLaunch launch = ReduceLaunch::BLOCK);

// The row blocks of the normalization kernels, read by the native kernels
// (helpers/cuda/activations.cu, layer_norm.cu, rms_norm.cu) and by their
// KernelSpec rows.
const ReduceBlockSpec& softmaxRowBlock();
const ReduceBlockSpec& layerNormRowBlock();
const ReduceBlockSpec& rmsNormRowBlock();

// batchnorm's forward row (helpers/cuda/batchnorm.cu's batchnormCuda2,
// launched through LaunchDims.cu's getBatchNormDims): a plain grid-stride
// elementwise kernel over the WHOLE tensor, no cross-thread fold at all --
// SUPPLIED_MOMENTS forward batchnorm has no reduce pass (the mean/variance
// are input operands, not computed here). getBatchNormDims's thread count
// is the fixed SD_MAX_NUM_THREADS/2 (512), independent of length; only its
// grid (never read through the NORM row's BLOCK-launch ReduceBlockSpec
// consumption, see nativeNormOrder) scales with length. Declared so
// nativeOrderOf (KernelTemplates.h) has a width to report for this row's
// NORM-kind row-stage; downstream NORM dispatch never folds across it.
const ReduceBlockSpec& batchNormRowBlock();

// lrn / lrn_bp's row kernels (helpers/cuda/lrn.cu's lrnKernel/lrnBPKernel,
// launched through LaunchDims.cu's lrnDims): one block per row, its threads
// cooperatively load the row into shared memory, then each thread folds its
// own small sliding window (helpers/cpu/lrn.cpp: the same sequential
// `for (s = begin; s < end; s++) squares += ...` per output position) --
// never a cross-thread merge, so "any launch width works" (lrn.cu's own
// comment). lrnDims's thread count is exactly min(tadLength, 1024), the
// row length capped at the hardware limit, with no power-of-two rounding.
const ReduceBlockSpec& lrnRowBlock();

// distillation_kl_loss(_grad)'s two folds (helpers/cuda/distillation_kl_loss.cu):
//   distillationRowBlock  -- kdRowStatsKernel's one block per row
//     (LaunchDims.cu's getDistillationKlRowsDims): its threads stride over the row's classes
//     and every block reduction is device_primitives.cuh's warp tree then warp 0's tree over the
//     warp totals. 256 threads, 512 above 256 classes, 1024 above 512, and a shorter row only
//     the whole warps that cover it (never fewer than one warp).
//   distillationLossBlock -- kdLossKernel's ONE block folding the per-row terms across ROWS
//     (getDistillationKlLossDims): 256 threads by default, the row count rounded up to whole
//     warps when smaller (never fewer than one warp).
// The defaults of BLOCK_SIZE_DISTILLATION_KL_ROWS / BLOCK_SIZE_DISTILLATION_KL_LOSS (1024, 256),
// which the launch dims only ever lower; native CPU folds through the same declared trees
// (helpers/cpu/distillation_kl_loss.cpp via RowBlockFold.h), so host and device agree
// bit-for-bit, and nativeNormOrder / nativeNormRowsOrder resolve them for every compiled lane.
const ReduceBlockSpec& distillationRowBlock();
const ReduceBlockSpec& distillationLossBlock();

// The block and grid of the native reduce and index-reduce kernels
// (execution/cuda/LaunchDims.cu getReduceAlongDimDims, getReduceDims), read by
// them and by the reduction rows.
const ReduceBlockSpec& reduceKernelBlock();

// Native SummaryStats uses summaryStats launch dimensions, not reduceFloat's
// adaptive grid: the count/mean/M2 association must retain its own block/cap.
const ReduceBlockSpec& summaryStatsKernelBlock();

// layer_norm_bp / fused_layer_norm_bp's parameter-gradient (gradGain/gradBias)
// fold: chunk t of the `numRows` rows is exactly
// samediff::ThreadsHelper::threadRange(0, numRows, 1, t, chunks, from, to)'s
// [from, to) (Threads.cpp) -- every chunk but the last floor(numRows/chunks)
// rows, the last absorbing the remainder -- each chunk summed independently
// in ascending row order, the chunk totals then merged LINEARLY in ascending
// chunk order (never a tree). One association, read by the native CUDA
// kernels (helpers/cuda/layer_norm.cu's layerNormParamPartialKernel /
// layerNormParamFinalKernel, which inline this same threadRange formula
// because device code cannot call the host function), by native CPU
// (helpers/cpu/layer_norm.cpp, which calls threadRange directly), and by the
// KernelSpec row's nativeNormParamOrder (NormContract.h) through
// ReduceOrder::chunks / contiguousChunkedPass (KernelTemplates.h), the same
// primitive nativeCpuReduceOrder's whole-array fold already uses.
LongType layerNormParamChunks(LongType numRows);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_REDUCEBLOCK_H
