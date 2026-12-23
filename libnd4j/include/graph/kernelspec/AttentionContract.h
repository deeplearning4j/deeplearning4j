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

#ifndef LIBND4J_KERNELSPEC_ATTENTIONCONTRACT_H
#define LIBND4J_KERNELSPEC_ATTENTIONCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// The ATTENTION composite's one contract (ADR-0141 §4, ADR-0136 C.6): what a
// forward attention op computes, decoded once from its inputs, args and outputs
// for every lane. A lane emits it to a backend primitive with the same contract
// (MLX fast::scaled_dot_product_attention) or expands it (the Triton fused and
// GGUF emitters), and checks only its own capabilities on top. A non-empty
// reason means the op is outside the contract and runs natively.

namespace sd {
namespace kernelspec {

struct AttentionContract {
  std::string reason;
  // Operand sources of Q, K, V and output 0, in the SlotDescriptor's own
  // encoding: input i is source i, output k is source slot.inputs.size() + k.
  int qSrc = 0, kSrc = 0, vSrc = 0, outSlot = 0;
  int batch = 1, qHeads = 1, kvHeads = 1, seqQ = 1, seqK = 1, headDim = 1;
  // Q/K contract over headDim; V and output carry their own feature extent.
  int valueDim = 1;
  // Projection-bearing attention is a composition, not one QK/PV region.
  // When true, qSrc/kSrc/vSrc are the RAW, pre-projection operands (native's
  // own channel-first [batch, nIn, seq] query/key/value, read before any
  // Wq/Wk/Wv matmul runs) and wqSrc/wkSrc/wvSrc/woSrc (operand sources, same
  // encoding as qSrc/kSrc/vSrc) are the row's own
  // projection weights: Wq/Wk/Wv [nHeads, headDim, nIn], Wo [nHeads *
  // valueDim, outputDim] -- multi_head_dot_product_attention.cpp:35-53's own
  // ABI, read at KernelSpecOpTable.cpp's AttentionArgSpec::projectionInput.
  // batch/qHeads/kvHeads/seqQ/seqK/headDim/valueDim above are already the
  // POST-projection geometry (attentionProjectionGeometry), derived from Q/K/V
  // together with these four weights: a consumer that only reads qSrc/kSrc/
  // vSrc without also reading wqSrc/wkSrc/wvSrc/woSrc cannot run attention
  // directly on them (they are not yet head-split), which is exactly why
  // every ATTENTION/1 consumer before these four fields existed declined a
  // projected row outright (AttentionRegionMapping.h's documented declines,
  // AttentionStageHooks.cpp's fold rejection) rather than misreading them.
  // -1 (the default) when `projected` is false, matching qSrc/kSrc/vSrc's own
  // "0 default, meaningful only when the row wires it" convention elsewhere
  // in this struct (pastKSrc/pastVSrc under dualBuffer, keyCacheSrc/
  // valueCacheSrc under gguf).
  bool projected = false;
  int wqSrc = -1, wkSrc = -1, wvSrc = -1, woSrc = -1;
  // Raw (pre-projection) feature widths of Q/K/V and the post-Wo output
  // width -- the same fields AttentionBpContract::rawNInQ/rawNInK/rawNInV/
  // outputDim already carry for the backward row, read once here so a
  // projected-forward consumer (dispatchAttentionFwdStages,
  // AttentionStageHooks.cpp) never re-derives them from Wq/Wk/Wv/Wo shapes.
  // 0 except when `projected` is true.
  int rawNInQ = 0, rawNInK = 0, rawNInV = 0, outputDim = 0;
  // Q and the current K/V are [B, S, H, D] (rank 3 [B, S, H * D] read as
  // that). kIsBSHD is false in dual-buffer mode, whose past K/V are
  // [B, kvH, pastSeq, D]; the current K/V keep their layout.
  bool qIsBSHD = true, kIsBSHD = true, causal = false;
  // Q/K/V and output are [batch, (head,) feature, sequence] -- features
  // before time -- rather than the [batch, sequence, (head,) feature]
  // convention qIsBSHD/kIsBSHD above describe (dot_product_attention.cpp /
  // multi_head_dot_product_attention.cpp's own native ABI, AttentionArgSpec::
  // channelFirst). Set alongside qIsBSHD = kIsBSHD = false in takeHeads() so
  // the row program (AttentionStageHooks.{h,cpp}, AttentionTemplates.h
  // attentionBshdIndices/attentionRowCoordinates) can distinguish this
  // layout from dualBuffer's unrelated past-K/V BHSD addressing, which also
  // sets kIsBSHD = false but never this field.
  bool channelFirst = false;
  // Query head h reads KV head h / (qHeads / kvHeads). Causal masking is
  // right-aligned: query row r sits at key position r + max(seqK - seqQ, 0)
  // and sees keys up to it. A non-zero window further limits it to the
  // window keys ending there. A row that sees no key outputs zeros.
  int window = 0;
  double scale = 1.0;
  // ONNX past K/V: keys [0, pastSeq) come from past [B, kvH, pastSeq, D] and
  // keys [pastSeq, seqK) from the current K/V.
  bool dualBuffer = false;
  int pastKSrc = 0, pastVSrc = 0, pastSeq = 0, curSeq = 0;
  // DPA v2 KV cache [B, cacheMaxSeq, kvH, D] written in place at the device
  // position held by cachePosSrc. cachePosRank is that one-element operand's own
  // rank (0 for a scalar, 1 for [1]): the coordinate count every gather of it uses.
  // onnx_multi_head_attention's in-place form (gguf with packed heads): the caches are BHSD [B, kvH, C, D] and the
  // window rows are cache axis 2 (AttentionContract.cpp's packedHeads branch). Unset for dot_product_attention_v2's BSHD cache.
  bool cacheBhsd = false;
  bool gguf = false;
  int keyCacheSrc = 0, valueCacheSrc = 0, cachePosSrc = 0, cacheMaxSeq = 0, cachePosRank = 0;
  // Additive logits bias in native's broadcast-safe [batch, head, query, key]
  // mapping (FlashAttentionHelper.cu gqaBiasStrides4D): rank 4 [batch, qHeads,
  // seqQ, cols], rank 3 [batch, seqQ, cols], rank 2 [seqQ, cols], rank 1 [cols];
  // every axis is its full extent or 1 (read at stride 0, the key axis
  // included). Its first seqK columns apply.
  bool hasBias = false;
  int biasSrc = 0;
  std::vector<LongType> biasShape;
  // ONNX present_key/present_value (output 1/2): set when that output is
  // demanded (materialized and not elided) and this contract produces it --
  // both packedHeads branches. The no-past-K/V call's present K/V is a
  // pure copy of the current K/V rows the fold already reads
  // (onnx_multi_head_attention.cpp's "no past" branch), permuted into the
  // op's declared [B, kvH, S, D] (BHSD) layout. The past-K/V concat call
  // (dualBuffer) additionally copies rows [0, pastSeq) verbatim from
  // pastKSrc/pastVSrc (already BHSD) and rows [pastSeq, seqK) the same way
  // the no-past call does. AttentionStageHooks.h's emitAttentionAuxRows
  // writes these from dedicated KernelStages (familyStages' part == 1 / 2
  // for the current-K/V copy, 3 / 4 for dualBuffer's past-K/V copy,
  // appendAttentionAuxStages) that run beside the primary row program
  // instead of inside its store region (present K/V does not depend on the
  // query row/head the primary stage walks). -1 (absent) when not
  // materialized or elided.
  int presentKeySlot = -1, presentValueSlot = -1;
  // dot_product_attention_v2's attentionScores/attentionLogits (output 1/2): set when that
  // output is demanded and this contract's op variant can produce it
  // (binding.cacheWrite -- v2's own row-type flag, mutually exclusive with the ONNX
  // packedHeads branch above). By the time this is set, AttentionContract.cpp's own
  // cacheWrite-branch admission has already rejected training dropout, a query/value mask and
  // INT8 KV scales/caches, so the row that reaches here is always the plain, maskless
  // FlashAttentionHelper::forward()/forwardMasked() call. Layout [B, qHeads, Tq, Tv]
  // (DECLARE_SHAPE_FN's scoresShape, heads before Tq, unlike Q/K/V's own BSHD [B, Tq, H, D]).
  // attentionLogits is the masked pre-softmax logit (scale*QK^T + bias, causal/window exclusion
  // written as -inf, never a large negative -- AttentionStageHooks.cpp's attentionHostRowGraphs
  // ::masked + attentionKeyExcludedGraph); attentionScores is the post-softmax probability
  // weight(logit, rowMax) * inverseMass(mass) over the SAME rowMax/weight/mass graphs and
  // ascending-key fold order the primary row program itself folds, so both are bit-identical to
  // native's own forward rounding. AttentionStageHooks.h's emitAttentionScoresRows writes both
  // from one dedicated KernelStage (familyStages' part == kAttentionScoresLogitsPart,
  // appendAttentionAuxStages) that runs beside the primary row program, on every lane that
  // admits that primary stage -- host (HOST_CHUNKS) or device-cooperative alike: the aux stage's
  // own (batch, query, qHead) decomposition (attentionQueryPosition) folds a multi-row query the
  // same way emitDeviceBlockRows' own primary fold does, not the host row kernel's single-row
  // one. A split past/current KV buffer (dualBuffer) is an ONNX row, whose aux outputs are present
  // K/V and never scores/logits; an active in-place KV cache (gguf) still declines both outputs on
  // every lane (attentionDeviceRowRejection/attentionHostRowRejection's own, unrelated declines).
  // -1 (absent) when not materialized or elided.
  int scoresSlot = -1, logitsSlot = -1;
  // dot_product_attention's optional key mask (its channel-first row's AttentionArgSpec::
  // valueMaskInput, dot_product_attention.cpp:86-111): a non-empty [batch or 1, keys or 1]
  // operand whose complement (1 - mask) * FLT_MAX, formed in the mask's own storage, is
  // subtracted from the scaled logits before softmax. -1 when the call has no mask or an empty
  // one (native ignores it then). dot_product_attention's softmax weights (output 1 when its
  // outputWeights iArg is set, dot_product_attention.cpp:44-50): [batch, (heads,) keys, queries]
  // in the values' storage. -1 when absent. Both are stages of the staged native-mirror program
  // (dispatchAttentionFwdStages, AttentionStageHooks.cpp), which every channel-first row runs.
  int keyMaskSrc = -1, weightsSlot = -1;
  // dot_product_attention_v2's optional query and value masks (AttentionArgSpec::
  // queryMaskInput / valueMaskInput, FlashAttentionHelper::forwardMasked):
  // - valueMaskSrc (rank 1..4 ending in seqK, broadcasting to [batch, qHeads, seqQ, seqK]):
  //   0 -> -inf, non-zero -> 0, added to logits before causal exclusion and softmax;
  // - queryMaskSrc (rank <= 2 after stripping leading/trailing 1s, broadcasting to [batch, seqQ]):
  //   multiplies the attended output after P@V; weights and logits are NOT query-masked.
  // -1 when absent or empty/rank-0 (native ignores empty and rank-0 masks).
  int queryMaskSrc = -1, valueMaskSrc = -1;
  // Every operand source the op reads or writes, for a lane's addressing checks.
  std::vector<int> buffers;
  bool supported() const { return reason.empty(); }
};

// planSourceShapeInfo, the shape lookup over a plan's NativeSlots and arrays,
// is in AttentionContractSlot.h.

// The contract of the forward attention op `slot`, identified by its op-table
// row. Output 0 is the only output a lane writes: any other output that is
// materialized and not elided (slot.optionalOutputs) puts the op outside the
// contract.
AttentionContract describeAttentionContract(const SlotDescriptor& slot);

// Single cross-lane source of truth for whether a flash-attention-style P@V
// accumulation must normalize online (per tile), rather than deferring the
// softmax reciprocal to one multiply after the full key/value reduction
// completes. Every lane that expands the ATTENTION contract into an online
// softmax (native CUDA's FlashAttentionHelper.cu, the Triton GGUF decode
// emitter's tiled fallback, and any future lane with the same structure) must
// consult this function instead of re-deriving the policy locally -- see
// FlashAttentionHelper.cu's FlashNormalizeBeforePv<T> for the native CUDA
// expression of this identical rule; keep both in sync.
//
// The compute/accumulator type is float32 for every storage dtype except
// double (which accumulates in double). An unnormalized P@V numerator can
// transiently reach roughly seqK * max(|V|) before a deferred reciprocal
// divides it back down, so deferring is only safe when the storage dtype's
// own maximum magnitude leaves enormous headroom under the accumulator's
// maximum:
//   - FLOAT32:  storage max == accumulator max               -> zero headroom.
//   - DOUBLE:   storage max == accumulator max (self-accum.)  -> zero headroom.
//   - BFLOAT16: storage max (~3.4e38) == float32 accum. max   -> zero headroom.
//   - HALF:     storage max (~6.5e4) vs. float32 accum. max   -> ~34 orders of
//               magnitude of headroom; the only dtype where deferring is safe.
// Returns true (must normalize online) for every storage dtype except HALF.
bool attentionNormalizeBeforePv(DataType storageType);

// Row-declared window ABI, including the native default. Negative argument
// index denotes ordinary (unwindowed) attention. Validate the returned extent
// before narrowing it to a lane's index type.
LongType attentionWindowArgument(const SlotDescriptor& slot, int windowIArg);

// Backward's ABI is separate from forward's cache ABI; the row declares its
// family (AttentionArgSpec::backward / backwardKind, KernelSpec.h).
// AttentionBpArray records carry each operand's shape, type and emptiness,
// filled from the slot's inputs and outputs.
struct AttentionBpArray {
  std::vector<LongType> shape;
  DataType type = DataType::UNKNOWN;
  bool empty = false;
};
struct AttentionBpContract {
  AttentionContract attention;
  AttentionBpKind kind = AttentionBpKind::FLASH;
  std::string reason;
  std::vector<AttentionBpArray> inputs, outputs;
  int qInput = 0, kInput = 1, vInput = 2, gradInput = 3;
  int qOutput = 0, kOutput = 1, vOutput = 2, biasOutput = -1;
  int logitsInput = -1, keepInput = -1, queryMaskInput = -1, valueMaskInput = -1, biasInput = -1;
  // MULTI_HEAD_PROJECTED's own weight inputs/outputs (plan-local indices into
  // this contract's own `inputs`/`outputs`, not plan sources): Wq/Wk/Wv/Wo at
  // inputs 3-6, dWq/dWk/dWv/dWo at outputs 3-6 (multi_head_dot_product_attention.
  // cpp:177-193's ABI). -1 except when attention.projected.
  int wqInput = -1, wkInput = -1, wvInput = -1, woInput = -1;
  int dWqOutput = -1, dWkOutput = -1, dWvOutput = -1, dWoOutput = -1;
  // Raw (pre-projection) feature widths of Q/K/V and the post-Wo output
  // width, read once here so the stage program never re-derives them from
  // `inputs`/`outputs` shapes. 0 except when attention.projected.
  int rawNInQ = 0, rawNInK = 0, rawNInV = 0, outputDim = 0;
  int valueDim = 0;
  bool legacy = false, biasFlipped = false;
  // Native assigns every workspace intermediate in this storage before the
  // following operation reads it. Only softmax's row state stays in AccT.
  DataType storageType = DataType::UNKNOWN, accumulatorType = DataType::UNKNOWN;
  double scale = 1.0, dropout = 0.0, keepScale = 1.0;
  // Legacy divides the stored logits/dLogits by sqrt(D), rather than
  // multiplying by its rounded reciprocal. Keep the original divisor.
  double normalizationDivisor = 1.0;
  // Normalized [B,H,Sq,Sk] bias, and [B,S] masks, with broadcast dims kept.
  std::vector<LongType> biasShape4, queryMaskShape2, valueMaskShape2;
  bool supported() const { return reason.empty() && attention.supported(); }
};

// The backward contract of `slot`: its inputs and outputs (AttentionBpContract::
// inputs/outputs) are the slot's operands in order.
AttentionBpContract describeAttentionBpContract(AttentionBpKind kind, const SlotDescriptor& slot);

// Shared predicate behind DynamicShapePlanCompiler.java's "demand-aware
// attention outputs" elision for dot_product_attention_v2 / the mirrored
// onnx_multi_head_attention pass: true when `slot`'s op is one the Java
// compiler may have marked optionalOutputMask for, and the operand facts in
// slot.inputs still justify treating a dead aux output (present_key/
// present_value, or DPA's score/logit matrices) as omittable right now. Both
// honor-optionalOutputMask call sites -- AttentionContract.cpp's own
// aux-output admission check (describeAttentionContract) and
// NativeDynamicShapePlan_slotexec.cpp's
// isOptionalOutput/omitAttentionAuxOutputs -- call this instead of each
// re-deriving the op-name list or the mask/cache rank thresholds locally, so
// a dynamic-shape replay's runtime recheck (a non-empty query/value mask, or
// an active KV-cache write, still needs the aux buffers) can never drift
// between admission time and execution time.
//
// Input i's element count is slot.inputs[i].empty() ? 0 : elements(), and its
// rank is shape.size(); both are 0 for an index outside slot.inputs.
bool attentionAuxOutputsElided(const SlotDescriptor& slot);
// The same rule over the row and each input's element count (0 when empty or
// unbound) and rank: the live executor's recheck passes its bound arrays'.
bool attentionAuxOutputsElided(const KernelSpec* row, const std::vector<LongType>& inputLengths,
                               const std::vector<int>& inputRanks);

namespace attention_family {

// The GPU block-tree fold order native CUDA decode attention
// (fusedGQADecodeKernel, FlashAttentionHelper.cu) folds the key dimension
// with, for this contract's shape and storage dtype: `threads` is the SAME
// value getFusedGQADecodeDims resolves through getLaunchDims("fused_gqa_decode")
// for this exact (qHeads, batch, seqK, headDim, dtype) at runtime, so an
// environment override (BLOCK_SIZE_FUSED_GQA_DECODE) changes this declaration
// and native's own launch together -- unlike the old per-lane decline text,
// which cited a static "128 or 256" guess no central field backed. The kernel
// folds each kAttentionDeviceDecodeTileKV-key tile (AttentionTemplates.h)
// with a two-level tree: each of `warps()` warps first shuffle-reduces
// kWarpWidth (32) lanes, then one tree merges the warp partials
// (fusedGQADecodeKernel's Step 2/3, FlashAttentionHelper.cu). `threads` is 0
// on a non-CUDA build, or whenever native would not run the fused decode
// kernel for this exact shape at all; this function states only the fold the
// device kernel's own launch resolves for (qHeads, batch, seqK, headDim,
// dtype), not whether native would dispatch to it for a given op variant --
// attentionHostRowRejection (AttentionStageHooks.h) separately enumerates
// every variant native routes elsewhere (a cache write, dual-buffer past K/V,
// rank mismatch, a multi-row query, ...).
//
// No lane emission consumes this yet: attentionHostRowRejection still
// declines every device (non-HOST_CHUNKS) lane, because reproducing this
// fold needs an actual block-cooperative emitter (tiling, the warp-shuffle
// tree, the online-softmax rescale), not a change of which lane the existing
// per-row sequential host emission (emitHostRows) runs on. This function
// exists so that emitter can be written against the identical association
// native already runs, instead of a lane inventing its own.
//
// Declared with the contract, not with the attention stage hooks: it is a fact
// of the contract and native's launch, read by the hooks and by planners that
// never instantiate a lane (GraphBackendCostModel's attention floors).
// Defined in AttentionStageHooks.cpp.
struct AttentionDeviceFold {
  int threads = 0;
  static constexpr int kWarpWidth = 32;
  // Minimum hardware subgroup width a SPIR-V SIMT device-block attention fold
  // (Vulkan SHADER / Level Zero KERNEL) admits: covers 8-wide (Lavapipe / Intel
  // SIMD8), 16-wide (ARM Mali-G715 / Broadcom V3D / Intel Xe SIMD16), 32-wide
  // (NVIDIA / MoltenVK / AMD RDNA), and 64-wide (Qualcomm Adreno / AMD CDNA)
  // while still rejecting profiles with no subgroup width (0) or sub-8 widths.
  static constexpr int kMinSpirvSubgroupWidth = 8;
  int warps() const { return threads > 0 ? threads / kWarpWidth : 0; }
};
AttentionDeviceFold attentionDeviceFoldOrder(const AttentionContract& contract, DataType storageType);

}  // namespace attention_family

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ATTENTIONCONTRACT_H
