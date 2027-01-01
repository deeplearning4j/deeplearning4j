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

#include <graph/kernelspec/KernelTuningRegistry.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/StageSchedule.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>

namespace sd {
namespace kernelspec {

namespace {

// isPowerOfTwo/nextPowerOfTwo used to be defined locally here; they are now
// StageSchedule.h's shared sd::kernelspec::isPowerOfTwo/nextPowerOfTwo
// (concept-review finding: the same nextPow2 was written a third time,
// alongside Vulkan's and Triton's own local copies -- see ADR-0141).

// The true hardware ceiling on a CUDA block's thread count, valid for every supported
// compute capability. A row's own algorithmic cap (ReduceBlockSpec::maxThreads, e.g. the
// softmax kernel's 256-thread launch bound) is tighter when the row sets one; an explicit
// environment override is validated against whichever is tighter and rejected outright
// when it is not, rather than silently narrowed to fit: a silently narrowed override no
// longer runs the block width the caller asked for, and gives no sign that it didn't.
constexpr int kMaxThreadsPerBlock = 1024;

int tierThreads(const ReduceBlockTier& tier, const ReduceBlockSpec& spec) {
  if (tier.env.empty()) return tier.threads;
  // Read through the environmentVariable oracle (RuntimeOracles.h).
  std::string setting;
  if (!environmentVariable(tier.env, setting)) return tier.threads;
  const char* text = setting.c_str();
  errno = 0;
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value <= 0 || value > INT_MAX) {
    const std::string message =
        "reduction block: " + tier.env + "='" + text + "' is not a positive thread count";
    THROW_EXCEPTION(message.c_str());
    return 0;
  }
  const int threads = static_cast<int>(value);
  if (!isPowerOfTwo(static_cast<int64_t>(threads))) {
    const std::string message = "reduction block: " + tier.env + "='" + text + "' must be a power of two";
    THROW_EXCEPTION(message.c_str());
    return 0;
  }
  const int cap = spec.maxThreads > 0 ? spec.maxThreads : kMaxThreadsPerBlock;
  if (threads > cap) {
    const std::string message = "reduction block: " + tier.env + "='" + text + "' exceeds the " +
                                std::to_string(cap) + "-thread block limit for this kernel";
    THROW_EXCEPTION(message.c_str());
    return 0;
  }
  return threads;
}

// The blocks a native normalization kernel's warp shuffle trees and warp 0's
// tree over the warp totals (device_primitives.cuh blockReduceSum) merge in.
constexpr int kWarpGroup = 32;

ReduceBlockSpec blockSpec(std::vector<ReduceBlockTier> tiers, int maxThreads, bool fitRow, int group,
                          int maxBlocks = 0) {
  ReduceBlockSpec spec;
  spec.tiers = std::move(tiers);
  spec.maxThreads = maxThreads;
  spec.fitRow = fitRow;
  spec.group = group;
  spec.maxBlocks = maxBlocks;
  const std::string defect = reduceBlockDefect(spec);
  if (!defect.empty()) {
    const std::string message = "reduction block: " + defect;
    THROW_EXCEPTION(message.c_str());
  }
  return spec;
}

}  // namespace

std::string reduceBlockDefect(const ReduceBlockSpec& spec) {
  if (spec.tiers.empty()) {
    if (spec.maxThreads != 0 || spec.fitRow || spec.group != 0 || spec.maxBlocks != 0 ||
        !spec.maxBlocksEnv.empty() || spec.gridWhenSingleOutput)
      return "block fields set without a tier";
    return "";
  }
  if (spec.tiers.front().fromLength != 0) return "the first tier must start at length 0";
  for (size_t i = 0; i < spec.tiers.size(); ++i) {
    if (spec.tiers[i].threads <= 0) return "a tier needs a positive thread count";
    if (i > 0 && spec.tiers[i].fromLength <= spec.tiers[i - 1].fromLength) return "tiers must ascend by length";
  }
  if (spec.maxThreads < 0) return "the thread cap must not be negative";
  if (spec.group != 0 && !isPowerOfTwo(static_cast<int64_t>(spec.group))) return "the merge group must be a power of two";
  if (spec.fitRow && spec.group == 0) return "fitting a row needs a merge group";
  if (spec.maxBlocks < 0) return "the block cap must not be negative";
  if ((!spec.maxBlocksEnv.empty() || spec.gridWhenSingleOutput) && spec.maxBlocks < 1)
    return "a configurable or single-output grid needs a positive block cap";
  if (spec.maxBlocks > 0 && spec.fitRow) return "a grid spreads whole blocks, not a fitted row";
  return "";
}

ReduceBlock resolveReduceBlock(const ReduceBlockSpec& spec, LongType length, ReduceLaunch launch) {
  const std::string defect = reduceBlockDefect(spec);
  if (!defect.empty()) {
    const std::string message = "reduction block: " + defect;
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  if (spec.tiers.empty()) {
    THROW_EXCEPTION("reduction block: the spec states no block");
    return {};
  }
  if (length < 0) {
    THROW_EXCEPTION("reduction block: negative reduced length");
    return {};
  }

  const ReduceBlockTier* tier = &spec.tiers.front();
  for (const ReduceBlockTier& t : spec.tiers)
    if (length >= t.fromLength) tier = &t;
  int threads = tierThreads(*tier, spec);
  int tunedMaxBlocks = 0;
  if (hasActiveKernelTunings()) {
    KernelTuningQuery tq;
    tq.category = "REDUCTION";
    tq.cols = length;
    const ResolvedKernelTuning tr = resolveKernelTuning(tq);
    if (tr.matched) {
      if (tr.config.reduceThreads > 0) {
        int cand = tr.config.reduceThreads;
        if (spec.group > 0) {
          cand = ((cand + spec.group - 1) / spec.group) * spec.group;
        }
        threads = cand;
      }
      if (tr.config.reduceMaxBlocks > 0) {
        tunedMaxBlocks = tr.config.reduceMaxBlocks;
      }
    }
  }
  if (spec.maxThreads > 0 && threads > spec.maxThreads) threads = spec.maxThreads;
  if (spec.fitRow && length < threads) {
    const LongType groups = (length + spec.group - 1) / spec.group;
    threads = static_cast<int>(groups < 1 ? spec.group : groups * spec.group);
  }
  if (spec.group != 0 && threads % spec.group != 0) {
    const std::string message = "reduction block: " + std::to_string(threads) +
                                " threads are not whole groups of " + std::to_string(spec.group);
    THROW_EXCEPTION(message.c_str());
    return {};
  }

  ReduceBlock block;
  block.threads = threads;
  // A block of at least the row holds one element per thread at most, so the
  // threads past it hold the identity and a power-of-two block over the same
  // positions merges alike.
  if (isPowerOfTwo(static_cast<int64_t>(threads)))
    block.lanes = threads;
  else if (threads >= length)
    block.lanes = static_cast<int>(nextPowerOfTwo(static_cast<int64_t>(threads)));
  block.group = block.lanes == 0 ? 0 : spec.group == 0 ? block.lanes : spec.group;
  // The blocks that cover the slice, at most the cap: a slice no longer than
  // one block runs on one.
  if (launch == ReduceLaunch::GRID) {
    int maxBlocks = spec.maxBlocks;
    std::string setting;
    if (!spec.maxBlocksEnv.empty() && environmentVariable(spec.maxBlocksEnv, setting)) {
      const char* text = setting.c_str();
      {
        errno = 0;
        char* end = nullptr;
        const long value = std::strtol(text, &end, 10);
        if (errno != 0 || end == text || *end != '\0' || value <= 0 || value > INT_MAX) {
          const std::string message = "reduction block: " + spec.maxBlocksEnv + "='" + text +
                                      "' is not a positive grid count";
          THROW_EXCEPTION(message.c_str());
        }
        maxBlocks = static_cast<int>(value);
      }
    }
    if (tunedMaxBlocks > 0) maxBlocks = tunedMaxBlocks;
    if (maxBlocks > 1 && length > threads)
      block.blocks = static_cast<int>(std::min<LongType>((length + threads - 1) / threads, maxBlocks));
  }
  return block;
}

// softMaxCuda (helpers/cuda/activations.cu): BLOCK_SIZE_SOFTMAX threads, the
// _LARGE width from 512 elements on, capped by the kernels' 256-thread launch
// bounds.
const ReduceBlockSpec& softmaxRowBlock() {
  static const ReduceBlockSpec spec = blockSpec(
      {{0, 256, "BLOCK_SIZE_SOFTMAX"}, {512, 512, "BLOCK_SIZE_SOFTMAX_LARGE"}}, 256, false, kWarpGroup);
  return spec;
}

// layer_norm's row kernels (helpers/cuda/layer_norm.cu): 256 threads, 512
// above 256 elements, 1024 above 512, and a shorter row only the warps that
// cover it.
const ReduceBlockSpec& layerNormRowBlock() {
  static const ReduceBlockSpec spec =
      blockSpec({{0, 256, ""}, {257, 512, ""}, {513, 1024, ""}}, 0, true, kWarpGroup);
  return spec;
}

// The RMS normalization kernels (helpers/cuda/rms_norm.cu).
const ReduceBlockSpec& rmsNormRowBlock() {
  static const ReduceBlockSpec spec = blockSpec({{0, 256, "BLOCK_SIZE_RMS_NORM_LINEAR"}}, 0, false, kWarpGroup);
  return spec;
}

// The native reduce and index-reduce kernels (loops/cuda/reduce,
// indexreduce.cu): the power of two from 32 to 256 that covers the reduced
// length, whatever the number of slices, then aggregatePartials' one tree over
// the block; a reduction over every axis spreads across up to 512 blocks.
const ReduceBlockSpec& reduceKernelBlock() {
  static const ReduceBlockSpec spec =
      blockSpec({{0, 32, ""}, {33, 64, ""}, {65, 128, ""}, {129, 256, ""}}, 0, false, 0, 512);
  return spec;
}

// batchnormCuda2 (helpers/cuda/batchnorm.cu) via getBatchNormDims
// (LaunchDims.cu): threadsPerBlock = SD_MAX_NUM_THREADS / 2 = 512,
// independent of length -- a fixed-width grid-stride elementwise kernel,
// never a block-tree fold (forward batchnorm's moments are supplied, not
// reduced). No fitRow (the width never shrinks for a short slice) and no
// merge group (there is no merge to group).
const ReduceBlockSpec& batchNormRowBlock() {
  static const ReduceBlockSpec spec = blockSpec({{0, 512, "GRID_SIZE_BATCHNORM"}}, 0, false, 0);
  return spec;
}

// lrnKernel/lrnBPKernel (helpers/cuda/lrn.cu) via lrnDims (LaunchDims.cu):
// numThreads = min(tadLength, 1024), the row length capped at the hardware
// block limit -- fitRow with the smallest group (1) states exactly that
// "fit the row, up to the cap" association, with no larger merge grouping
// because lrn's per-position window sum is folded sequentially by one
// thread, never merged across threads.
const ReduceBlockSpec& lrnRowBlock() {
  static const ReduceBlockSpec spec = blockSpec({{0, 1024, "GRID_SIZE_LRN"}}, 0, true, 1);
  return spec;
}

// kdRowStatsKernel (helpers/cuda/distillation_kl_loss.cu) via getDistillationKlRowsDims
// (LaunchDims.cu), which takes its threadsPerBlock from resolveReduceBlock of THIS spec
// (ADR-0141: the native kernels launch with the width the declared spec resolves to, never
// a second recomputation): threadsPerBlock = 256, 512 above 256 classes, 1024 above 512,
// shrunk to the row's whole warps when the row is shorter (at least one). The tiers name
// BLOCK_SIZE_DISTILLATION_KL_ROWS so the environment override resolves through the declared
// spec on both natives and every lane (the launch dims' own cap stays the grid-cap knob).
// The strided per-thread accumulation and the warp shuffle trees are layer_norm's, hence the
// same tiers and merge group.
const ReduceBlockSpec& distillationRowBlock() {
  static const ReduceBlockSpec spec =
      blockSpec({{0, 256, "BLOCK_SIZE_DISTILLATION_KL_ROWS"},
                 {257, 512, "BLOCK_SIZE_DISTILLATION_KL_ROWS"},
                 {513, 1024, "BLOCK_SIZE_DISTILLATION_KL_ROWS"}},
                0, true, kWarpGroup);
  return spec;
}

// kdLossKernel via getDistillationKlLossDims: one block, the row count rounded up to whole
// warps (at least one), threads striding over the rows and the same block reductions. The
// tier names BLOCK_SIZE_DISTILLATION_KL_LOSS so the environment override resolves through
// the declared spec on both natives and every lane, the same way getDistillationKlLossDims
// takes its width from this spec's resolveReduceBlock.
const ReduceBlockSpec& distillationLossBlock() {
  static const ReduceBlockSpec spec = blockSpec({{0, 256, "BLOCK_SIZE_DISTILLATION_KL_LOSS"}}, 256, true, kWarpGroup);
  return spec;
}

const ReduceBlockSpec& summaryStatsKernelBlock() {
  static const ReduceBlockSpec spec = [] {
    // LaunchDims.h's existing summaryStats defaults and environment knobs.
    ReduceBlockSpec result = blockSpec({{0, SD_CUDA_BLOCK_SIZE, "BLOCK_SIZE_SUMMARY_STATS"}}, 0, false, 0, 256);
    result.maxBlocksEnv = "GRID_SIZE_SUMMARY_STATS";
    result.gridWhenSingleOutput = true;
    return result;
  }();
  return spec;
}

// helpers/cuda/layer_norm.cu's original tuning for its parameter-gradient
// partial kernel: enough chunks that a large batch's rows parallelize, few
// enough that a small one still gives each chunk real work. The partition
// itself -- which rows land in which chunk -- is threadRange's, not a literal
// "exactly kRowsPerChunk, remainder last" split; only the chunk COUNT is
// declared here, so every reader (helpers/cuda/layer_norm.cu,
// helpers/cpu/layer_norm.cpp, KernelTemplates.h's nativeNormParamOrder) feeds
// the identical count into the identical threadRange formula and agrees on
// the resulting boundaries without re-deriving them three times.
LongType layerNormParamChunks(LongType numRows) {
  constexpr LongType kRowsPerChunk = 64;
  return numRows <= 0 ? 0 : (numRows + kRowsPerChunk - 1) / kRowsPerChunk;
}

}  // namespace kernelspec
}  // namespace sd
