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

#ifndef LIBND4J_VULKAN_OP_LOWERINGS_H
#define LIBND4J_VULKAN_OP_LOWERINGS_H

#include <config.h>
#include <system/common.h>

#include <memory>

// ── Feature guards ────────────────────────────────────────────────────────────
// These lowering patterns require both the Vulkan runtime and MLIR compilation.
// config.h makes the numeric 0/1 feature values visible before this header's
// include guard is established, keeping declarations and definitions aligned.

#if defined(HAVE_VULKAN) && HAVE_VULKAN && defined(HAVE_MLIR) && HAVE_MLIR

// MLIR core
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Value.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/Transforms/DialectConversion.h>


// Linalg ops we lower from
#include <mlir/Dialect/Linalg/IR/Linalg.h>

// Arith / Math for intermediate ops
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Math/IR/Math.h>

#include <mlir/Pass/Pass.h>

#include <string>

namespace sd {
namespace graph {

// ─────────────────────────────────────────────────────────────────────────────
//  MatmulToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers linalg.matmul to GPU/SCF/Arith IR. Each GPU invocation computes
// one output element and accumulates the K dimension in nd4j.accumulator_type.
//
class SD_LIB_EXPORT MatmulToSpirv : public mlir::OpRewritePattern<mlir::linalg::MatmulOp> {
 public:
  using OpRewritePattern<mlir::linalg::MatmulOp>::OpRewritePattern;

  /// Lower one linalg.matmul to GPU/SCF/Arith IR.
  mlir::LogicalResult matchAndRewrite(mlir::linalg::MatmulOp op,
                                      mlir::PatternRewriter& rewriter) const override;
};

/// Rank-3 counterpart of MatmulToSpirv.  The leading dimension is the batch
/// index and maps to the Vulkan z grid dimension.
class SD_LIB_EXPORT BatchMatmulToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::BatchMatmulOp> {
 public:
  using OpRewritePattern<mlir::linalg::BatchMatmulOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::BatchMatmulOp op,
      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  BroadcastMatmulToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Covers the matmul shapes that neither linalg.matmul nor linalg.batch_matmul
// can express because their verifiers require every operand to share one
// rank: the ONNX-style broadcast (rank-3 batched activation x plain rank-2
// weight matrix -> rank-3 output) and/or a mixed-precision weight operand
// (narrower floating storage than the activation/output, e.g. the
// nd4j.optimizer.weightDtype fp16-weight pre-cast path). The recorder emits
// these as linalg.generic tagged with nd4j.broadcast_matmul = true; the
// region body is a structural placeholder only, exactly like GatherToSpirv's
// below -- this pattern erases the op and performs the real multiply-add
// loop itself, loading each operand through nd4j.accumulator_type so a
// narrower operand is widened before the multiply and the result is
// narrowed back only once, on the final store.
class SD_LIB_EXPORT BroadcastMatmulToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kBroadcastMatmulAttr = "nd4j.broadcast_matmul";
};

// ─────────────────────────────────────────────────────────────────────────────
//  RmsNormToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers a descriptor-selected RMS normalization generic op to SCF/Arith/Math.
// The sum-of-squares reduction and all normalization arithmetic use
// nd4j.accumulator_type.
//
//   2. Normalise:
//        y[i] = x[i] * rsqrt(variance + epsilon)
//   3. Scale (if a gamma operand is present):
//        y[i] = y[i] * gamma[i]
//
// The variance reduction uses OpGroupIAdd / OpGroupFAdd with
// GroupOperation::Reduce in the Workgroup scope so that all invocations in the
// workgroup cooperate on the reduction in a single pass, without a global
// barrier.  For hidden dims larger than the workgroup size the loop over
// elements is unrolled in the IR.
//
// Expected MLIR op signature (emitted by SameDiff → MLIR bridge):
//   linalg.generic {
//       indexing_maps = [...], iterator_types = ["parallel", "reduction"],
//       nd4j.op_hash = <descriptor-derived hash> : i64, nd4j.epsilon = 1.0e-6 }
//
//
class SD_LIB_EXPORT RmsNormToSpirv : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  /// Pattern guard: only match linalg.generic ops tagged with a descriptor-derived nd4j.op_hash.
  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kEpsilonAttrName = "nd4j.epsilon";
  static constexpr float kDefaultEpsilon = 1.0e-6f;
};

// ─────────────────────────────────────────────────────────────────────────────
//  RopeToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers descriptor-selected RoPE to SCF/Arith IR.
//
// Lowering strategy (per-token, per-head):
//   Given input X[B, S, H, D] and precomputed cos/sin tables indexed by
//   position:
//     x1 = X[b, s, h, 2*i]
//     x2 = X[b, s, h, 2*i+1]
//     out[b, s, h, 2*i]   = x1 * cos[s, i] - x2 * sin[s, i]
//     out[b, s, h, 2*i+1] = x2 * cos[s, i] + x1 * sin[s, i]
//
//   The cos/sin values are read from precomputed buffers.  SPIR-V built-ins
//   OpExtInst (GLSL.std.450 Cos / Sin) are NOT used because we require
//   deterministic output across invocations and Vulkan implementations are
//   permitted to return slightly different results from transcendental built-ins.
//   Instead we read from a frozen cos/sin table that is bound as a storage
//   buffer, guaranteeing bit-exact results across replay.
//
// Expected MLIR op signature:
//   linalg.generic {
//       nd4j.op_hash = <descriptor-derived hash> : i64,
//       nd4j.head_dim = <D>,
//       nd4j.rotary_dim = <D/2> }
//

//
class SD_LIB_EXPORT RopeToSpirv : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kHeadDimAttrName = "nd4j.head_dim";
  static constexpr const char* kRotaryDimAttrName = "nd4j.rotary_dim";
};

// ─────────────────────────────────────────────────────────────────────────────
//  StructuredComputeToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Trait-selected, single-pipeline emitters for structured indexing and fused
// compute schedules. The recipe chooses the actual arithmetic after routing.
// Every floating reduction and dot product uses nd4j.accumulator_type; no
// intermediate tensor or host calculation is used.
class SD_LIB_EXPORT StructuredComputeToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::GenericOp op,
      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  Wave 1: ElementwiseBinaryToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Parameterized pattern that lowers same-shape elementwise binary ops
// (add, subtract, multiply, divide, residual_add) to SCF/Arith IR.
//
// Dispatch dims: (1,1,1) serial loop — correctness over speed (Wave 1 contract).
//
// Expected MLIR op signature:
//   linalg.generic {nd4j.op_hash = <descriptor-derived hash> : i64, nd4j.binary = true,
//                   indexing_maps = [...], iterator_types = ["parallel", ...]}
//
class SD_LIB_EXPORT ElementwiseBinaryToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kBinaryAttr  = "nd4j.binary";
};

// Lowers descriptor-selected ternary elementwise operations such as select.
// The condition is represented by ND4J's byte-addressed BOOL storage ABI.
class SD_LIB_EXPORT ElementwiseTernaryToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kTernaryAttr = "nd4j.ternary";
};

// ─────────────────────────────────────────────────────────────────────────────
//  Wave 1: ElementwiseUnaryToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Parameterized pattern that lowers elementwise unary activation ops
// (silu/swish, gelu, tanh, sigmoid, relu) to SCF/Arith+Math IR.
//
// Dispatch dims: (1,1,1) serial loop (Wave 1).
//
// Expected MLIR op signature:
//   linalg.generic {nd4j.op_hash = <descriptor-derived hash> : i64, nd4j.unary = true,
//                   indexing_maps = [...], iterator_types = ["parallel", ...]}
//
class SD_LIB_EXPORT ElementwiseUnaryToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kUnaryAttr  = "nd4j.unary";
};

// ─────────────────────────────────────────────────────────────────────────────
//  Wave 1: SoftmaxToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers a last-axis-only softmax op to SCF/Arith+Math IR. Rank >= 2: every
// leading dimension (batch, heads, sequence, ...) is flattened into a single
// "outer row" dispatch index (one GPU invocation per outer row), then
// decomposed back into per-dimension MemRef coordinates via
// leadingDimIndices; only the trailing dimension is ever the softmax axis.
// This covers genuine multi-head attention softmax (rank-4
// [batch, heads, seq, seq], axis=-1), not just the rank-2 case.
// Serial three-pass algorithm (max-find → exp-sum → normalize) per row.
// Dispatch dims: (1,1,1) serial loop (Wave 1/Wave 6).
//
// Algorithm per flattened outer row m in [0, outerRows):
//   maxVal = max(x[m, k], k in [0, D))
//   expSum = Σ exp(x[m, k] - maxVal)
//   y[m, k] = exp(x[m, k] - maxVal) / expSum
//
// Expected MLIR op signature:
//   linalg.generic {nd4j.op_hash = <descriptor-derived hash> : i64,
//                   indexing_maps = [...], iterator_types = ["parallel", "reduction"]}
//
class SD_LIB_EXPORT SoftmaxToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
};

// ─────────────────────────────────────────────────────────────────────────────
//  Wave 1: LayerNormToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Per-row serial algorithm matching the rms_norm pattern structure.
// Dispatch dims: (1,1,1) serial loop (Wave 1/Wave 6).
//
// Algorithm per row m in [0, rows):
//   mean     = Σ x[m, k] / D
//   variance = Σ (x[m, k] - mean)^2 / D
//   y[m, k]  = (x[m, k] - mean) / sqrt(variance + epsilon)
//              * gamma[k] + beta[k]   (if scale/bias present)
//
// Expected MLIR op signature:
//                   indexing_maps = [...], iterator_types = ["parallel", "reduction"]}
//
class SD_LIB_EXPORT LayerNormToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kEpsilonAttr   = "nd4j.epsilon";
  static constexpr float       kDefaultEpsilon = 1.0e-5f;
};

// ─────────────────────────────────────────────────────────────────────────────
//  TopKToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers a row-wise, last-dimension-only top-k selection (rank-2 [rows, n]
// input to [rows, k] values + [rows, k] INT64 indices) to SCF/Arith IR.
// One real GPU invocation per row. k is frozen at MLIR-emission time (from
// the op's IArg), enabling a fully unrolled, branch-free compare-exchange
// insertion scan: initialize the row's k slots to empty (index -1); for each
// of the n input elements, carry the current candidate (value, index) through
// the k unrolled stages, at each stage either taking the resident slot's
// (value, index) as the new carry or leaving it in place. The stage compare
// is the cross-backend top_k rank of helpers/top_k.h (topKRanksBefore):
// larger value first, ties by LOWER index, NaN above every non-NaN value —
// a strict total order, so the selection is identical to CPU and CUDA.
// nd4j.sorted = true emits rank order; false re-emits the same k picks in
// ascending index order (an in-row bubble sort over the k distinct indices).
//
// Expected MLIR op signature:
//   linalg.generic {nd4j.op_hash = <descriptor-derived hash> : i64,
//                   nd4j.top_k = true, nd4j.k = <k> : i64,
//                   nd4j.sorted = <true|false>,
//                   indexing_maps = [...], iterator_types = ["parallel"]}
//
class SD_LIB_EXPORT TopKToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kTopKAttr  = "nd4j.top_k";
  static constexpr const char* kKAttr     = "nd4j.k";
  static constexpr const char* kSortedAttr = "nd4j.sorted";
};

// ─────────────────────────────────────────────────────────────────────────────
//  PrefixScanToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Additive prefix scan (cumsum) over the dimensions set in nd4j.scan_axis_mask.
// A row is one combination of the non-scanned dimensions; a segment of
// nd4j.workgroup_size lanes (VulkanRowSchedule) owns it and walks the
// flattened scanned dimensions in C order (from the end when nd4j.reverse) in
// chunks of one element per lane: a workgroup Hillis-Steele scan in AccT gives
// the chunk prefixes, which are offset by the row's running AccT carry;
// nd4j.exclusive stores the prefix before the current element.
//
// Expected MLIR op signature:
//   linalg.generic {nd4j.op_hash = <hash> : i64, nd4j.accumulator_type = <T>,
//                   nd4j.prefix_scan = true, nd4j.scan_axis_mask = <m> : i64,
//                   nd4j.exclusive = <bool>, nd4j.reverse = <bool>, ...}
//
class SD_LIB_EXPORT PrefixScanToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  LegacySortToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers the carrier stages recordLegacySortStages() (VulkanSegmentRecorder.cpp)
// records for the six legacy_sort descriptors (VulkanLoweringContract::SORT),
// dispatched by nd4j.sort_stage. Every stage is a gpu.launch of
// nd4j.workgroup_size invocations over nd4j.sort_grid workgroups that
// grid-strides over its work:
//   0 (copy):    ins(src) outs(dst) -- dst = src.
//   1 (bitonic): ins(params memref<1xi32>) outs(keys [, values]) plus the
//                carrier's `%pc: i32 {nd4j.push_constant}` argument -- one CUDA
//                bitonicArbitraryStep pass over the whole array; the pass's
//                (n, reverse) is the push-constant word log2(n) | reverse << 8.
//   2 (oesTad):  ins(params memref<1xi32>) outs(keys [, values]) -- the CUDA
//                oesTad kernel: one workgroup per row, `length` odd-even
//                phases between workgroup barriers, the row cached in
//                workgroup memory when nd4j.sort_cached is set.
// params[0] != 0 selects descending. Keys compare in their widened compare
// type (f16/bf16 -> f32, BOOL and 8/16-bit integers -> i32 per
// nd4j.sort_key_unsigned) with NaN ordered greatest; elements move as raw
// storage values. Geometry is baked; the pass word and the direction are
// runtime, so every bitonic pass shares one pipeline.
class SD_LIB_EXPORT LegacySortToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;
  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::GenericOp op,
      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  ConvolutionToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers the carrier stages recordConvolutionStages() (VulkanSegmentRecorder.cpp)
// records for VulkanLoweringContract::CONVOLUTION descriptors (conv1d/2d/3d,
// depthwise, separable, deconv2d and their _bp, im2col/col2im, max/avg
// pooling and its _bp, resize_bilinear/nearest), dispatched by
// nd4j.conv_stage. Convolutions follow CUDA ConvolutionUtils: vol2col/im2col
// into op-owned scratch, then the shared block matmul (nd4j.conv_stage 8
// calls the same lowering as MatmulToSpirv). Every other stage is a
// gpu.launch of nd4j.workgroup_size invocations over nd4j.conv_grid
// workgroups that grid-strides over its items:
//   0 vol2col  ins(image[b,C,I..]) outs(col[b,C,K..,O..])
//   1 col2vol  ins(col) outs(image) -- per-element gather, overwrite
//   2 copy     ins(src) outs(dst)
//   3 chansum  ins(src[C,..]) outs(dst[C]) -- one workgroup per channel
//   4 pool     ins(x[b,C,I..]) outs(y[b,C,O..]) -- max/avg
//   5 pool_bp  ins(x, gradO) outs(gradI) -- per-element gather
//   6 resize   ins(x[b,H,W,C]) outs(y[b,OH,OW,C]) -- bilinear/nearest
//   7 bias     ins(bias[C]) outs(out[C,..]) -- out += bias
//   8 gemm     ins(A, B) outs(C) -- nd4j.matmul_schedule from the recorder
// Window geometry is nd4j.conv_window = array<i64: S, k.., s.., p.., d..>.
class SD_LIB_EXPORT ConvolutionToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;
  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::GenericOp op,
      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  GeneralOpToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers the carrier stages recordGeneralOpStages() (VulkanSegmentRecorder.cpp)
// records for VulkanLoweringContract::GENERAL_STAGES descriptors, dispatched
// by nd4j.general_stage. Every stage is a gpu.launch of nd4j.workgroup_size
// invocations over nd4j.general_grid workgroups that grid-strides over its
// work (CUDA's `for (i = tid; i < len; i += gridDim.x * blockDim.x)`). All
// operand geometry is static in the memref types; the recorder re-describes
// views (broadcast = zero stride, reordered dimensions) so a stage indexes
// every operand by the same logical C-order coordinates. See the stage
// numbering (kGeneralStage*) next to the implementation.
class SD_LIB_EXPORT GeneralOpToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;
  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::GenericOp op,
      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  TokenSamplerToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers the device-side token sampler on the CUDA kernel shape
// (ops/declarable/helpers/cuda/token_sample.cu): every stage is ONE
// gpu.launch of nd4j.sampler_grid workgroups x nd4j.workgroup_size
// invocations (the recorder sizes the workgroup with vulkanWorkgroupSize and
// clamps the grid to the device's maxComputeWorkGroupCount[0]); a workgroup
// owns one row at a time and grid-strides over the rows, the invocations of
// the row cooperate through workgroup memory (CUDA __shared__) and
// workgroup-uniform gpu.barrier (__syncthreads). Backs the four standalone
// ops (sampling_penalties, typical_p_filter, xtc_filter, token_sample) and the
// fused decode-session pipeline, all emitted by VulkanSegmentRecorder.cpp
// under VulkanLoweringContract::TOKEN_SAMPLER. The stage math, tie-keeping
// cutoffs, penalty formula and RNG draws mirror
// ops/declarable/helpers/token_sample_semantics.h; read it before changing
// anything below.
//
// Dispatches per logical op (one carrier per dispatch):
//   token_sample greedy          1  (kGreedy: block argmax + stop suppression)
//   token_sample non-greedy      1  (kSampleSelect: suppression, temperature,
//                                    exact top-k, softmax, exact top-p and the
//                                    CDF pick in one kernel)
//   sampling_penalties           1  (kPenalties: history histogram rebuild,
//                                    penalties, runtime-gated min-p)
//   typical_p_filter / xtc_filter 1 (kTypicalP / kXtc)
//   decode session               filters present + 1 select; the session's
//                                    resident counts are appended by the
//                                    select kernel itself.
//
// kSampleSelect mirrors CUDA tempTopKTopPSampleKernel exactly (CUDA AccType<T>
// accumulator, MSB-first top-k key threshold, 32-step top-p bisection, CDF
// pick; see lowerSampleSelect). The filter stages mirror sampling_penalties.cu
// the same way: stop suppression before the penalties, AccType<T> row
// statistics, typical-p's 48-step deviation-threshold bisection, XTC's
// strict-< argmin tree, and -infOrMax<T> for every masked / suppressed entry.
//
// Every numeric knob a step can retune (seed, temperature, topK, topP, minP,
// penalties, typicalP, xtc, stop ids, countsReset, historyLength) is RUNTIME, read from the
// trailing VulkanTokenSampleParamWords storage buffer, so retuning never
// recompiles a kernel and pre-recorded decode command buffers stay valid
// (push constants are baked into the recorded command buffer at record time,
// so they cannot carry per-step values there). Only which stages are present
// is a record-time choice.
//
// Carrier signature (common to every stage):
//   linalg.generic {nd4j.op_hash = <hash> : i64, nd4j.token_sampler = true,
//                   nd4j.sampler_stage = <VulkanTokenSamplerStage> : i32,
//                   nd4j.workgroup_size = <pow2> : i64,
//                   nd4j.sampler_grid = <grid> : i64,
//                   [nd4j.result_layout, nd4j.counts_append,
//                    nd4j.suppress_stops, nd4j.has_history,
//                    nd4j.token_mask] : i64}
// with the optional token mask (nd4j.token_mask) as the second-to-last input
// and the runtime parameter buffer (memref<(kVulkanTokenSampleParamWordCount
// + stop-id capacity) x i32>: the VulkanTokenSampleParamWords header followed
// by the sorted, power-of-two-sized stop-id block) as the last input.
class SD_LIB_EXPORT TokenSamplerToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

  static constexpr const char* kTokenSamplerAttr = "nd4j.token_sampler";
  static constexpr const char* kSamplerStageAttr = "nd4j.sampler_stage";
  // Workgroups launched; rows beyond it are grid-strided. Recorder-chosen
  // min(rows, 65535, maxComputeWorkGroupCount[0]).
  static constexpr const char* kSamplerGridAttr = "nd4j.sampler_grid";
  // kGreedy / kSampleSelect: 0 = the op's INT64 [rows] token output,
  // 1 = the decode session's INT64 [rows, 2] record {token, f64 score bits}.
  static constexpr const char* kResultLayoutAttr = "nd4j.result_layout";
  // kGreedy / kSampleSelect: the trailing output is the session's resident
  // [rows, vocab] i32 counts; append the picked token (zeroing first on a
  // countsReset step).
  static constexpr const char* kCountsAppendAttr = "nd4j.counts_append";
  // Apply the min_new_tokens stop-id suppression while reading the logits
  // (set on the first stage that reads the raw logits).
  static constexpr const char* kSuppressStopsAttr = "nd4j.suppress_stops";
  // kPenalties: an ids input and a counts output are present; the counts
  // are rebuilt on a countsReset step from the first min(L, historyLength
  // word) ids, so a fixed-capacity ids buffer serves every history length.
  static constexpr const char* kHasHistoryAttr = "nd4j.has_history";
  // Every stage: the input just before params is the per-step INT32 packed
  // allow-bitmask (helpers/token_sample.h TokenSampleMaskLayout) as an i32
  // [1 or rows, ceil(vocab / 32)] view. A column whose bit is clear reads as
  // -infOrMax<T> at the sampled (last) position before any other stage,
  // exactly like a suppressed stop column (tokenSampleMaskAllows /
  // tokenSampleMaskedRead in token_sample_semantics.h).
  static constexpr const char* kTokenMaskAttr = "nd4j.token_mask";

 private:
  mlir::LogicalResult lowerGreedy(mlir::linalg::GenericOp op,
                                  mlir::PatternRewriter& rewriter) const;
  mlir::LogicalResult lowerSampleSelect(mlir::linalg::GenericOp op,
                                        mlir::PatternRewriter& rewriter) const;
  mlir::LogicalResult lowerPenalties(mlir::linalg::GenericOp op,
                                     mlir::PatternRewriter& rewriter) const;
  mlir::LogicalResult lowerMinP(mlir::linalg::GenericOp op,
                                mlir::PatternRewriter& rewriter) const;
  mlir::LogicalResult lowerTypicalP(mlir::linalg::GenericOp op,
                                    mlir::PatternRewriter& rewriter) const;
  mlir::LogicalResult lowerXtc(mlir::linalg::GenericOp op,
                               mlir::PatternRewriter& rewriter) const;

  // Order-preserving float -> unsigned monotone key (ascending), CUDA
  // token_sample.cu orderedKeyOf: flips every bit when the sign bit is set,
  // otherwise just sets the sign bit. Exact and branchless. f64 values get the
  // 64-bit key (orderedKeyOf(double)); every other float is keyed as f32
  // (orderedKeyOf(float)). -inf takes the smallest key any non-NaN value takes.
  mlir::Value vulkanMonotoneKey(mlir::OpBuilder& builder, mlir::Location loc,
                                mlir::Value floatValue) const;

  // tokenSampleUniform(rootSeed, row, draw) from
  // ops/declarable/helpers/token_sample_semantics.h, reproduced bit-for-bit:
  // s0 = seedLow (the resolved per-step seed's low 32 bits), s1 =
  // kTokenSampleNodeState (0x6B53414D), index = row*2 + draw. The result is
  // m / 2^23 exactly (a 23-bit mantissa fill).
  mlir::Value vulkanTokenSampleUniform(mlir::OpBuilder& builder,
                                       mlir::Location loc, mlir::Value seedLow,
                                       mlir::Value row,
                                       int64_t draw) const;
};

// ─────────────────────────────────────────────────────────────────────────────
//  EinsumToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Einstein summation over the explicit equation in nd4j.einsum
// ("ij,kj->ik"). One real GPU invocation per output element binds the output
// labels from its coordinates, then sums in AccT, over the flattened product
// of every contracted label, the product of all inputs loaded at the
// label-derived coordinates. A label repeated inside one input reads its
// diagonal.
//
class SD_LIB_EXPORT EinsumToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  WeightedLossToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Weighted squared error (predictions - labels)^2 * weights, with weights
// broadcast by their size-1 extents, under the frozen nd4j.loss_reduction:
// 0 writes every weighted loss (one invocation per element); 1 sums them;
// 2 divides that sum by the summed weights; 3 divides it by the non-zero
// weight count. Modes 1-3 run one workgroup of nd4j.workgroup_size lanes
// striding over the labels with AccT accumulators and a tuple tree reduction
// (the CUDA reduce block), and a zero denominator yields 0 (CPU DivideNoNan).
//
class SD_LIB_EXPORT WeightedLossToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  Training contracts (BROADCAST_BINARY_BP, MATMUL_BP, WEIGHTED_LOSS_GRAD,
//  OPTIMIZER_UPDATER)
// ─────────────────────────────────────────────────────────────────────────────
//
// Each replaces the recorder's all-parallel ABI carrier (operands = inputs
// then outputs in op order, static MemRefs) wholesale. Arithmetic runs in
// the element type T (f32 or f64) with the CPU helper's operation order.

// add_bp / subtract_bp / multiply_bp over (x, y, eps) -> (dLdx, dLdy). One
// invocation per element of the larger gradient; each gradient element sums
// eps (times the other operand for multiply) over the eps coordinates that
// broadcast onto it, in C order. subtract_bp negates dLdy.
class SD_LIB_EXPORT BroadcastBinaryBpToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;
};

// matmul_bp over (x, y, eps) -> (dLdx, dLdy) with frozen nd4j.trans_x/y/z
// and nd4j.alpha, equal-rank batched operands. dLdop(x) = G * op(y)^T and
// dLdop(y) = op(x)^T * G with G = trans_z ? eps^T : eps, transposed back by
// trans_x / trans_y and scaled by alpha. One invocation per element of the
// larger gradient, each a sequential dot product.
class SD_LIB_EXPORT MatmulBpToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;
};

// mean_sqerr_loss_grad over (predictions, weights, labels) ->
// (dLdp, dLdw, dLdl) under the frozen nd4j.loss_reduction (0 treated as 1,
// as on CPU). One workgroup of nd4j.workgroup_size lanes: a lane-strided
// statistics tuple reduction (sum E, sum w, sum E*w, non-zero weight count),
// a lane-strided dLdp/dLdl pass, and a dLdw pass with one weight element per
// lane step reducing over its broadcast extents. Zero denominators yield 0
// (DivideNoNan).
class SD_LIB_EXPORT WeightedLossGradToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;
};

// sgd / nesterovs / ada_grad / rms_prop / ada_delta / adam / adabelief /
// ada_max / ams_grad / nadam updaters over (grad, state...) ->
// (update, state...). One invocation per gradient element; every input is
// loaded before any output is stored, so role-matched in-place aliasing
// (output k == input k) is element-local and safe. Scalar coefficients are
// computed host-side in T and read at run time from a trailing
// RUNTIME_PARAMS memref<N x i32> (one f32 word per coefficient, or a lo/hi
// word pair bitcast to f64 for f64 accumulators), never baked into the
// kernel source.
class SD_LIB_EXPORT OptimizerUpdaterToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;
};

/**
 * Lowers reusable mixed-input, multi-output elementwise kernel contracts.
 * The first recipe is normalize_moments: count/sum/squared-sum to mean/variance.
 */
class SD_LIB_EXPORT MultiOutputElementwiseToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::GenericOp op,
      mlir::PatternRewriter& rewriter) const override;
};

/** One launch for a descriptor-defined list of rank-two GEMM pairs. */
class SD_LIB_EXPORT BatchedMatrixListToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::GenericOp op,
      mlir::PatternRewriter& rewriter) const override;
};

/**
 * Lowers descriptor-defined indexed TAD movement (pullRows) without reading
 * structural arrays on the host. legacy_shuffle is a GENERAL_STAGES op
 * (SLOT_GATHER / SLOT_SCATTER stages in GeneralOpToSpirv).
 */
class SD_LIB_EXPORT IndexedTadMovementToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::GenericOp op,
      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  Wave 2: GatherToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// by integer indices — to SCF/Arith IR.
//
// This covers the inner-loop of LLM token-embedding and KV position lookups.
// Constraint: axis == 0, indices are 1-D (rank-1), table is 2-D [V, D].
// Output is [I, D] where I = number of indices.
// Dispatch dims: (1,1,1) serial (Wave 2 — workgroup parallel is Wave 3).
//
// UNMAPPABLE variants (noted in VulkanOpMappability.h comments):
//
// Expected MLIR op signature:
//   linalg.generic {nd4j.op_hash = <descriptor-derived hash> : i64, nd4j.axis = 0 : i64,
//                   indexing_maps = [...], iterator_types = ["parallel", "parallel"]}
//
class SD_LIB_EXPORT GatherToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kAxisAttr    = "nd4j.axis";
};

// ─────────────────────────────────────────────────────────────────────────────
//  Wave 2: ConcatToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers a concat op (concatenation along one axis) to SCF/Arith IR.
//

// Dispatch dims: (1,1,1) serial (Wave 2).
// The number of inputs is encoded as nd4j.num_inputs attribute and their
// axis-dim contributions as nd4j.input_sizes (list of i64).
//
// Expected MLIR op signature (2-input example):
//   linalg.generic {nd4j.op_hash = <descriptor-derived hash> : i64, nd4j.axis = 1 : i64,
//                   nd4j.num_inputs = 2 : i64,
//                   indexing_maps = [...], iterator_types = ["parallel", "parallel"]}
//
class SD_LIB_EXPORT ConcatToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kAxisAttr     = "nd4j.axis";
  static constexpr const char* kNumInputsAttr = "nd4j.num_inputs";
};

// ─────────────────────────────────────────────────────────────────────────────
//  Wave 2: TransposeToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// Lowers a transpose (permute) op to SCF/Arith IR.
//
// Supports the BNSH↔BSNH 4-D pivot that appears in every attention block,
// plus general rank-N permutations up to rank 4.
// The permutation is encoded as nd4j.permutation (list of i64).
// Dispatch dims: (1,1,1) serial (Wave 2).
//
// Expected MLIR op signature:
//   linalg.generic {nd4j.op_hash = <descriptor-derived hash> : i64, nd4j.permutation = [0,2,1,3] : vector<4xi64>,
//                   indexing_maps = [...], iterator_types = ["parallel",...]}
//
class SD_LIB_EXPORT TransposeToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;

 private:
  static constexpr const char* kPermutationAttr = "nd4j.permutation";
};

// Descriptor-selected, static/replay-safe rank-N movement kernels.  These
// lower gather_nd, tile, repeat, reverse, slice, and stack to one real GPU
// launch over the logical output.  Payload values are copied at their storage
// type, so no floating-only conversion or host-side calculation is involved.
class SD_LIB_EXPORT DataMovementToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::GenericOp op,
      mlir::PatternRewriter& rewriter) const override;
};

// ─────────────────────────────────────────────────────────────────────────────
//  Wave 4: ReduceNDToSpirv
// ─────────────────────────────────────────────────────────────────────────────
//
// The single Vulkan reduction lowering (legacy reduce_float/same/bool/long,
// reduce3, norms, variance/stdev, logsumexp and the index reductions) for
// every rank and axis set.
//
// Lowering strategy (CUDA reduce kernels, one block per output):
//   - Each output element is a row of the input elements that map to it.
//   - A workgroup of nd4j.workgroup_size invocations owns a row (several short
//     rows share one, see VulkanRowSchedule); lanes stride over the row with
//     coalesced reads, keeping partials in nd4j.accumulator_type.
//   - A segmented workgroup tree reduction merges the partials; the row
//     leader finalizes and converts to the output storage type exactly once,
//     at the final store. Grids past the portable group count grid-stride.
//   - Long single-output reductions run as two dispatches (CUDA partial
//     blocks + finalize): nd4j.reduce_stage = 1 writes per-chunk AccT tuples
//     to the nd4j.reduce_partials i32 buffer, nd4j.reduce_stage = 2 merges
//     them in one workgroup and finalizes (VulkanRowSchedule split).
//
// Expected MLIR op signature:
//   linalg.generic {nd4j.op_hash = <descriptor-derived hash> : i64, nd4j.reduce_axes = [...],
//                   nd4j.keep_dims = <bool>, nd4j.nd_reduce = true,
//                   [nd4j.reduce_stage = 1|2 : i64, nd4j.reduce_chunks = <c> : i64,]
//                   nd4j.workgroup_size = <n> : i64,
//                   indexing_maps = [...], iterator_types = [...]}
//
class SD_LIB_EXPORT ReduceNDToSpirv
    : public mlir::OpRewritePattern<mlir::linalg::GenericOp> {
 public:
  using OpRewritePattern<mlir::linalg::GenericOp>::OpRewritePattern;
  mlir::LogicalResult matchAndRewrite(mlir::linalg::GenericOp op,
                                      mlir::PatternRewriter& rewriter) const override;
 private:
  static constexpr const char* kAxesAttr    = "nd4j.reduce_axes";
  static constexpr const char* kKeepDimsAttr = "nd4j.keep_dims";
  static constexpr const char* kNdReduceAttr = "nd4j.nd_reduce";
};

// ─────────────────────────────────────────────────────────────────────────────
//  Registration entry-point
// ─────────────────────────────────────────────────────────────────────────────

/// Populate active Vulkan lowering patterns. Semantic selection for generic
/// operations is descriptor-hash/callback based.
SD_LIB_EXPORT void populateVulkanLoweringPatterns(mlir::RewritePatternSet& patterns);

/// Create and return an MLIR pass that applies all Vulkan lowering patterns
/// as a single OperationPass<mlir::ModuleOp>.
///
/// Usage in a PassManager:
///   pm.addPass(sd::graph::createVulkanOpLoweringPass());
///
SD_LIB_EXPORT std::unique_ptr<mlir::Pass> createVulkanOpLoweringPass();

}  // namespace graph
}  // namespace sd

#endif  // HAVE_VULKAN && HAVE_MLIR
#endif  // LIBND4J_VULKAN_OP_LOWERINGS_H
