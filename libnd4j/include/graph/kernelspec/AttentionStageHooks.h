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

// The family stage hooks (FamilyStageDispatch.h) of RowProgramKind::ATTENTION,
// ATTENTION_BP and WINDOW.
//
// ATTENTION runs the native host row kernel's program (FlashAttentionHelper.cpp
// cpuDecode4D_): one stage of B * Hq rows, each one (batch, query head) of a
// single-row query. A row widens its query once, folds every visible key's
// logit through the attentionDotLanes()-partial dot and its fixed join
// (AttentionTemplates.h), scales it (attentionScaledDot) and adds the bias,
// takes the running max (softmaxRowMax), then weighs each key
// (softmaxWeight, std::exp), sums the mass and accumulates P@V in the
// binary-scaled frame (attentionHostNumeratorExponent), and stores
// acc * softmaxInverseMass(mass) * 2^e. Every sum runs in ascending key and
// feature order in FLOAT32, as native's. familyStages declines what the host
// row kernel does not run (impl/AttentionStageHooks.cpp names each reason).
//
// A whole-tensor lane (MLX, StableHLO, ...) runs the same contract as ONE stage of whole tensors
// (attention_whole, AttentionWholeTemplates.h), never a vendor fused-SDPA primitive: QK^T and P@V
// are CONTRACTs (the declared TILED_DOT association), the row max and the mass fold in ascending key
// order through the same two passes the device lanes state (attentionDeviceMassPasses), and every
// scalar step maps this file's own host-row graphs, so only the contraction association and the
// exponential's declared transcendental bound can differ from native. The q . k CONTRACT states
// native's own association (TensorTokenArgs::contractLanes = attentionDotLanes()): a vendor dot
// chooses its own K order, the reference lane's own fold honors the request.
//
// ATTENTION_BP runs AttentionBpTemplates.h's explicit workspace/primitive
// schedule through AttentionBpStageHooks.h, preserving every storage boundary.
//
// WINDOW runs PoolingTemplates.h / ResizeTemplates.h (emitPoolingStage,
// emitResizeStage) over window_family::Walk, the window_program lane those
// templates address. A walk value carries the type the program gives it:
// HALF / BFLOAT16 values compute in FLOAT32 and round to their storage after
// every operation, and predicates are 0 / 1 INT64 values.
//
// Admission walks the same program against the lane's tables (tokens, type
// bindings and graphs) and emits nothing, so admission is the build; a
// refusal during emission throws.
//
// Included only from FamilyStageHooks.h, after every RowDispatch.h type and
// the row_dispatch helpers up to admitStage.

#ifndef LIBND4J_KERNELSPEC_ATTENTION_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_ATTENTION_STAGE_HOOKS_H

#ifndef LIBND4J_KERNELSPEC_FAMILY_STAGE_DISPATCH_H
#error "AttentionStageHooks.h is included only from FamilyStageHooks.h (via RowDispatchTemplates.h)"
#endif

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/AttentionBpTemplates.h>
#include <graph/kernelspec/AttentionContract.h>
#include <helpers/AttentionForwardRoute.h>
#include <graph/kernelspec/AttentionTemplates.h>
#include <graph/kernelspec/ExprGraphLane.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/PoolingTemplates.h>
#include <graph/kernelspec/ResizeTemplates.h>
#include <graph/kernelspec/WindowProgram.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

KernelStages familyStages(FamilyTag<RowProgramKind::ATTENTION>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
void familyLaneTypes(FamilyTag<RowProgramKind::ATTENTION>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);
// Whether a forward attention row runs dispatchAttentionFwdStages' staged
// native-mirror program rather than the fused row walk: a projected row
// (multi_head_dot_product_attention) or a channel-first one
// (dot_product_attention). Both natives are matmul -> scale -> mask ->
// softmax stored in T -> matmul, whose association and storage roundings
// the fused online-softmax row walk does not reproduce. Every site that
// picks between the two programs asks this one predicate.
bool attentionForwardRunsStagedProgram(const AttentionContract& c);
// The forward ATTENTION family's own staged program
// (attentionForwardRunsStagedProgram). A projected row (Wq/Wk/Wv/Wo ABI):
// native's multiHeadProject + inner attention + output projection
// (multi_head_dot_product_attention.cpp:104-139), terminating in
// PROJECT_OUTPUT. A channel-first row: dot_product_attention.cpp:80-118,
// terminating in ATTENTION_OUTPUT (and ATTENTION_WEIGHTS when output 1 is
// demanded). Both are expressed through the exact same AttentionBpPart/
// attentionBpAppendPart machinery AttentionBpTemplates.h's backward
// recompute already uses. Declared here (not AttentionBpStageHooks.h)
// because it is an ATTENTION-family, not ATTENTION_BP, dispatch; defined in
// AttentionStageHooks.cpp next to dispatchAttentionBpStages.
AttentionBpStages dispatchAttentionFwdStages(const RowDispatch& dispatch, const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::ATTENTION_BP>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
KernelStages familyStages(FamilyTag<RowProgramKind::WINDOW>, const RowDispatch& dispatch,
                          const LaneTableTraits& traits);
void familyLaneTypes(FamilyTag<RowProgramKind::WINDOW>, const RowDispatch& dispatch, const KernelStage& stage,
                     LaneTypes& types);

namespace attention_family {

// The dot_product_attention_v2 attentionScores/attentionLogits aux KernelStage's own part number
// (AttentionContract::scoresSlot/logitsSlot, appendAttentionAuxStages, admitFamilyStage/
// emitFamilyStage's part >= 1 dispatch): distinct from 1/2/3/4 (ONNX present K/V) so the two aux
// kinds route to admitAttentionScoresStage/emitAttentionScoresRows instead of
// admitAttentionAuxStage/emitAttentionAuxRows.
constexpr int kAttentionScoresLogitsPart = 5;

// The dot_product_attention_v2 in-place KV-cache write aux KernelStages' own part numbers
// (AttentionContract::gguf, appendAttentionAuxStages): distinct from kAttentionScoresLogitsPart
// and from 1/2/3/4 (ONNX present K/V) so they route to admitAttentionCacheWriteStage/
// emitAttentionCacheWriteRows instead of admitAttentionAuxStage/emitAttentionAuxRows. Inserted
// before the primary stage (part == -1) by appendAttentionAuxStages, never appended after it:
// native writes the cache (kvInPlaceWriteBSHD_) before attending over it.
constexpr int kAttentionCacheWriteKeyPart = 6;
constexpr int kAttentionCacheWriteValuePart = 7;

// Split-K low-row device-block attention stages (non-CUDA device lanes when rows <= 32,
// seqK >= 512, valueDim <= 64): Stage A (kAttentionSplitKPart) splits seqK across
// splitK workgroups per query row writing (max, mass, pv[0..DV-1]) into scratch 0;
// Stage B (kAttentionSplitKCombinePart) combines the splitK partials into the final output.
constexpr int kAttentionSplitKPart = 8;
constexpr int kAttentionSplitKCombinePart = 9;

// The number of partial sums an attention logit's q.k contraction folds its
// terms into (term d to partial d mod lanes, ascending d), for the native
// attention this build runs: kAttentionHostDotLanes on a host build (the host
// row kernel, FlashAttentionHelper.cpp cpuDecode4D_), 1 on a CUDA build, where
// every native attention kernel (fusedGQADecodeKernel, the flash forward and
// the scores kernels, FlashAttentionHelper.cu) runs one sequential
// `score += q[d] * k[d]` chain. Every attention emission site (host rows,
// device block rows, the scores/logits aux stage) folds its dot this wide, so
// a logit rounds the way the native op it is compared against rounds it.
int attentionDotLanes();

// The q.k association of the whole-tensor composition's logits (attention_whole::emit) for THIS call. On a host build,
// native's forward4D runs the host row kernel (attentionDotLanes()'s partials) only for an in-place KV call and for a
// single-row query whose operands that kernel reads directly; every other call runs the workspace path, whose
// MmulHelper::matmul folds each logit as one ascending chain (1). Any other build: attentionDotLanes().
int attentionWholeDotLanes(const RowDispatch& dispatch);

// The route native's FlashAttentionHelper takes for THIS call (attentionForwardRoute, helpers/AttentionForwardRoute.h:
// the one routing authority native's forward3D branches on), from the call's facts: the query rank native sees (a
// packed-heads row's op reshapes its [B, S, H * F] query to [B, S, H, F] before it calls FlashAttentionHelper::forward),
// whether an in-place KV cache is active (AttentionContract::gguf), and the build. attention_whole::emit composes P@V
// by it: FORWARD3D_HOST_WORKSPACE contracts the probabilities stored in the query's type, FORWARD4D keeps the numerator
// form, and planOf declines any other route by name. Requires attentionHostRowOperands(dispatch).ok().
AttentionForwardRoute attentionWholeForwardRoute(const RowDispatch& dispatch);

// Whether native's Q K^T for THIS call folds the scale into each query element before its product -- the logit is the
// ascending chain of (scale * q[d]) * k[d], each step rounded in the query's storage -- instead of scaling the finished
// chain: manualBatchedGemm's dense FLOAT32 / DOUBLE path (helpers/ManualBatchedGemmAlpha.h, the gate that kernel
// itself reads), which a host build's workspace GEMM takes with BLAS and oneDNN out of the call (MmulHelper::
// mmulBatched). forward4D always hands it dense permuted copies; forward3D hands it the caller's query, so the query's
// own layout decides there. attention_whole::emit composes the logits by it. Requires
// attentionHostRowOperands(dispatch).ok(). Precondition, shared with attentionWholeDotLanes' one chain: native runs with
// BLAS and oneDNN withdrawn on the thread, as the reference witness holds it (BlasHelper::ThreadDelegationOff around
// the native run and the lane evaluation, graph/reference/ReferenceLaneHarness.cpp:423 and :472); a delegated native
// GEMM folds in its vendor's own order.
bool attentionWholeScalesQuery(const RowDispatch& dispatch);

// The host row program's arithmetic, built once from the contract. Admission
// checks exactly these graphs and emission maps exactly these graphs.
struct AttentionHostRowGraphs {
  int dotLanes = kAttentionHostDotLanes;  // attentionDotLanes(): the partials dotStep folds into
  ExprGraph dotStep;      // INPUT(2) + INPUT(0) * INPUT(1): a dot partial, and P@V's accumulator
  ExprGraph dotJoin;      // the dotLanes partials joined (attentionHostDotJoin, or the one chain itself)
  ExprGraph scaled;       // attentionScaledDot(dot, scale)
  ExprGraph biased;       // logit + bias
  ExprGraph rowMax;       // softmaxRowMax(running max, logit)
  ExprGraph weight;       // softmaxWeight(logit, max), std::exp
  ExprGraph massStep;     // mass + weight
  ExprGraph numerator;    // weight * 2^-e
  ExprGraph inverseMass;  // softmaxInverseMass(mass)
  ExprGraph outputScale;  // inverse mass * 2^e
  ExprGraph product;      // accumulator * output scale
  ExprGraph masked;       // truthy(INPUT(1)) ? softmaxMaskedScore : INPUT(0), INPUT(1) attentionKeyExcludedGraph's
};

AttentionHostRowGraphs attentionHostRowGraphs(const AttentionContract& contract);

// Value-mask exclusion bias: 0 -> -inf, non-zero -> 0 (matching AttentionWholeTemplates.h and
// dot_product_attention_v2 forwardMasked).
inline ExprGraph attentionValueMaskExclusionGraph() {
  return exprGraphOf([](ExprGraph& g) {
    return select(eq(g.input(0), g.c(0.0)), g.c(-std::numeric_limits<double>::infinity()), g.c(0.0));
  });
}

// The causal/window key exclusion, an integral predicate over [query row,
// key], evaluated in the INT64 coordinate region (never rounding positions
// through a float type), as attentionBpBoundsOf is for the backward. With Q
// shorter than K, query row zero denotes K's position max(K-Q,0), as in
// FlashAttentionHelper's CPU/CUDA paths (right-aligned causal). Signed:
// position-window may be negative for early query rows. Non-causal windowing
// is native's symmetric band. Constant false when neither is active.
//
// AttentionContract::gguf (the in-place KV cache) takes a different branch entirely: cachePosSrc
// is a genuinely decode-step-dynamic device value (kv_scatter.cpp:351's cachePos,
// FlashAttentionHelper.cpp:156/.cu:711's currentStart), never known when this graph is built, so
// it is read fresh through ExprOp::INPUT_GATHER instead of being folded into the static
// max(seqK - seqQ, 0) offset above (meaningless once seqK is the cache's full length,
// AttentionContract.cpp's gguf branch). query row (graph.input(0)) is qi, native's own
// FlashAttentionHelper.cpp:263 queryPosition = pos + qi; the unconditional hard prefix cap
// key >= min(pos + curSeq, cacheMaxSeq) (FlashAttentionHelper.cpp:174) applies in addition to,
// not instead of, the causal diagonal. Only ever reached when c.causal (this graph's callers all
// gate on `c.causal || c.window > 0`, and c.window is never set alongside c.gguf).
ExprGraph attentionKeyExcludedGraph(const AttentionContract& contract);
ExprGraph attentionKeyIncludedGraph(const AttentionContract& contract);

// The dot_product_attention_v2 in-place KV-cache write's destination row (AttentionContract::
// gguf, emitAttentionCacheWriteRows): cachePosSrc's position + the row's own current-seq offset
// (graph.input(0)), clamped into [0, cacheMaxSeq). kvInPlaceWriteBSHD_ (kv_scatter.cpp:332-379)
// skips the write outright when this would fall outside the cache; clamping the address here
// (instead of skipping) keeps every row's write statically addressed, matched by
// attentionCacheWriteSelectGraph choosing the cache's own existing value -- a true no-op -- for
// an out-of-range destination. Pure INT64-domain arithmetic (like attentionKeyExcludedGraph),
// evaluated under the same INT64 lane type bind emitAttentionCacheWriteRows applies.
ExprGraph attentionCacheWriteIndexGraph(const AttentionContract& contract);

// The dot_product_attention_v2 in-place KV-cache write's destination-in-range predicate
// (emitAttentionCacheWriteRows): the whole window fits the cache -- kvInPlaceWriteBSHD's rule
// (helpers/kv_window.h KvWindow::admits: 0 <= position <= cacheMaxSeq - curSeq), under which a
// refused window writes NOTHING -- and cachePosSrc's position + the row's own current-seq offset
// (graph.input(0)) falls inside [0, cacheMaxSeq). A raw boolean (like attentionKeyExcludedGraph,
// admitted with predicate=true), evaluated under the same INT64 bind as
// attentionCacheWriteIndexGraph, then carried as a raw input into attentionCacheWriteSelectGraph
// under the ambient compute type -- the same cross-context handoff g.masked's own `excluded`
// input uses.
ExprGraph attentionCacheWriteBoundGraph(const AttentionContract& contract);

// The refused window's kernel status record claim (emitAttentionCacheWriteRows, a dispatch that
// claims the record: RowDispatch::kernelStatusCode, KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD): whether
// cachePosSrc's position lies outside [0, cacheMaxSeq - curSeq] (a raw boolean), and that position
// (an INT64 index value). Both read graph.input(0) not at all and are evaluated, like the bound
// graph, in the INT64 index region; the record's limit is cacheMaxSeq - curSeq, native's maxStart.
ExprGraph attentionCacheWindowRefusedGraph(const AttentionContract& contract);
ExprGraph attentionCacheWindowStartGraph(const AttentionContract& contract);

// The dot_product_attention_v2 in-place KV-cache write's per-feature stored value
// (emitAttentionCacheWriteRows): graph.input(0) (the new K/V value, ambient compute type) when
// graph.input(2) (attentionCacheWriteBoundGraph's raw boolean) is true, else graph.input(1) (the
// cache's own existing value at the clamped address attentionCacheWriteIndexGraph computes) --
// kvInPlaceWriteBSHD_'s skip, reproduced as a no-op write instead of an address-level branch.
// The same graph is a split past/current KV buffer's per-element pick (emitDeviceBlockRows,
// attention_whole::gatherPastCurrent): INPUT(0) the past cache's element, INPUT(1) the current
// window's, INPUT(2) attentionKeyFromPastGraph's raw boolean.
ExprGraph attentionCacheWriteSelectGraph(const AttentionContract& contract);

// The split past/current KV buffer's segment predicate (AttentionContract::dualBuffer): the key
// position graph.input(0), in [0, seqK), lies in the past cache [0, pastSeq) when it falls below
// pastSeq, and in the current window [pastSeq, seqK) otherwise. A raw boolean over the INT64
// index region (admitted with predicate=true, like attentionKeyExcludedGraph), carried as the
// third input of attentionCacheWriteSelectGraph under the ambient compute type. The ONE
// declaration of "which buffer holds this key": the device-block fold's emission, its admission
// and its coverage-fact sources read it, as does the whole-tensor lane (attention_whole).
ExprGraph attentionKeyFromPastGraph(LongType pastSeq);

// The INDEX-domain evaluation of attentionKeyFromPastGraph's predicate (the
// same `key < pastSeq` rule over the integer index region instead of the
// value-domain graph): the two MUST agree -- a past-buffer read selected by
// one and a value picked by the other would disagree. THE ONE index-domain
// declaration of "which buffer holds this key": every clamped row index a
// split-KV consumer computes asks this, never its own io.less copy.
template <typename IO, typename KeyIndex>
auto attentionKeyIndexInPast(IO& io, const KeyIndex& key, LongType pastSeq) {
  return io.less(key, io.constant(pastSeq));
}

// The row's key positions [0, seqK) span a past cache and a current window, so each position's K
// and V is addressed through attentionKeyFromPastGraph. AttentionContract's dual-buffer detection
// sets pastSeq >= 1 with dualBuffer; the explicit bound keeps an empty past cache a plain
// single-buffer row, as attentionHostKeySegments' empty past segment does.
inline bool attentionKeysSplit(const AttentionContract& contract) {
  return contract.dualBuffer && contract.pastSeq > 0;
}

// attentionKeyExcludedGraph's in-place-cache (AttentionContract::gguf) exclusion with the cache
// position as the third GRAPH INPUT instead of an INPUT_GATHER of the position operand: INPUT(0)
// the query row, INPUT(1) the key row, INPUT(2) the cache position, every one in the INT64 index
// region. A whole-tensor lane holds the position operand as one tensor, reads it once and carries
// it to every coordinate as a broadcast grid, so the formula (the hard prefix cap min(pos + curSeq,
// cacheMaxSeq) and the causal diagonal key > pos + row) is declared once and both entry points
// evaluate it.
ExprGraph attentionCacheKeyExcludedGraph(const AttentionContract& contract);
ExprGraph attentionSplitKeyExcludedGraph(const AttentionContract& contract);
ExprGraph attentionSplitKeyIncludedGraph(const AttentionContract& contract);
ReduceOrder attentionSplitKOrder(const RowDispatch& dispatch);
int attentionSplitKCount(const RowDispatch& dispatch, const LaneTableTraits& traits);

// The INT64 index region of the attention families: the stage's own types with the row nulled and
// compute and storage INT64 (positions are never rounded through a float type). The ONE builder of
// that region: every emission that evaluates attentionKeyExcludedGraph / attentionCacheWriteIndexGraph /
// attentionCacheWriteBoundGraph binds it, and every admission of those graphs (admitGraphInIndexRegion)
// binds the same value, so admission walks the graphs at the types emission binds.
// (ProgramPrimitives.cpp's attentionIndexTypesOf states the same region for the coverage facts.)
inline LaneTypes attentionIndexRegionTypes(const LaneTypes& ambient) {
  LaneTypes index = ambient;
  index.row = nullptr;
  index.compute = index.storage = DataType::INT64;
  return index;
}

// The GPU block-tree fold native CUDA decode attention folds the key dimension
// with (AttentionDeviceFold / attentionDeviceFoldOrder) is declared with the
// contract, in AttentionContract.h's attention_family.

// The cooperative fold width/tree a device lane folds ATTENTION's KV axis
// with, for this dispatch's shape and storage dtype: on a CUDA build this IS
// attentionDeviceFoldOrder's own native-matching width (group = kWarpWidth,
// the two-level warp-shuffle tree); on a non-CUDA device build (Vulkan) it is
// derived from the target DeviceProfile's own subgroup size (RowDispatch::
// slot.device.subgroupSize), rounded up to a power of two, group == lanes
// (one subgroup-wide tree, no second level -- Vulkan states no native
// reference to mirror a two-level split against). Either build falls back to
// the ordinary ReduceBlock sizing (reduceKernelBlock()) only when its own
// declaration resolves no width (an unresolved CUDA shape/dtype, or a
// subgroup narrower than kWarpWidth). familyStages (KernelStage::lanes) and
// emitDeviceBlockRows (the actual fold) both call this, so admission and
// emission never disagree about the width a shape resolves to.
ReduceOrder attentionDeviceFoldOrderFor(const RowDispatch& dispatch, DataType storageType);

// The ONE ONLINE_SOFTMAX ReducePass a tile of `features` output features
// folds together in a SINGLE walk of the KV axis: slot 0 (max) and extras[0]
// (mass) are the online-softmax pair; extras[1 + f] is output feature f's
// P@V accumulator -- D + 2 accumulators for a whole head in one walk. A
// caller reaches all `features` finalized outputs through
// kernel_templates::runStreamedPassSlots (KernelTemplates.h) with
// attentionDeviceFinalize(f, normalized) for each f, never by calling
// runStreamedPasses once per feature, which would re-walk the KV axis (and
// recompute the masked/scaled/biased score) once per feature.
// `normalized` is attentionNormalizeBeforePv(storage type)
// (AttentionContract.h, native's FlashNormalizeBeforePv): the P@V extras
// carry the normalized running mean (ReduceMonoid::ONLINE_SOFTMAX extras,
// onlineSoftmaxMergeMean), else the deferred numerator (SUM extras) that the
// finalize divides by the mass (HALF only).
// pass.finalize itself is attentionDeviceFinalize(0, normalized): admitPasses
// always validates it even though foldFinishSlots never reads it.
//
// Only reached when !attentionDevicePvSequential: normalized=true (FLOAT/
// DOUBLE/BFLOAT16) on a non-CUDA device fold (Vulkan's own subgroup walk,
// which states no native two-phase-tile reference to mirror), and
// normalized=false (HALF) everywhere, whose deferred SUM extras already fold
// bit-exactly to native's own deferred chain (onlineSoftmaxMergeMass never
// divides, so a singleton-vs-singleton MERGE and a sequential STEP chain
// reach the identical expression -- see attentionDevicePvSequential's own
// comment for why normalized=true's ONLINE_SOFTMAX/mean extras do not).
ReducePass attentionDevicePass(LongType features, bool normalized);

// The device fold's (max, mass) as native's tile computes them, for
// attentionDevicePvSequential's phase 1: pass 0 a MAX of the scores, pass 1 a
// SUM of softmaxWeight(score, pass 0's max) -- both through the ONE cooperative
// tree attentionDeviceFoldOrderFor declares (fusedGQADecodeKernel Steps 2 and
// 4), run by kernel_templates::runStreamedPasses, each pass finalized as its own
// accumulator. No pairwise (max, mass) merge, which native never evaluates.
std::vector<ReducePass> attentionDeviceMassPasses();

// Scalar online-softmax frame and tile-blend graphs mirroring fusedGQADecodeKernel
// Steps 3 and 4 when seqK exceeds kAttentionDeviceDecodeTileKV (256).
ExprGraph attentionOnlineSoftmaxFrameGraph();
ExprGraph attentionOnlineSoftmaxTileBlendGraph();

// True exactly where the device fold's P@V accumulation must run as native's
// own two-phase-per-tile association (FlashAttentionHelper.cu's
// fusedGQADecodeKernel Step 2-5): phase 1 folds the max, then the mass of
// weights against it, through the cooperative tree (attentionDeviceMassPasses);
// phase 2 computes ONE shared reciprocal
// of the FINISHED tile mass (softmaxInverseMass, g.inverseMass) and
// multiplies every key's weight by it ONCE, then accumulates P@V through a
// plain sequential FMA chain in ascending key order (g.dotStep, the same
// accumulate emitHostRows' own P@V fold uses) -- never a cross-lane MERGE of
// already-weighted partials. That phase-2 shape is exactly what
// emitDeviceBlockRows runs when this returns true; attentionDevicePass's
// ONLINE_SOFTMAX/mean extras (onlineSoftmaxMergeMean) remain the emission
// everywhere else, because their per-side DIVISION (xMean*(xWeight/divisor))
// has no native lane that ever evaluates it, but is the only form a
// non-CUDA device's own cooperative tree can fold multiple elements per
// hardware step through today.
//
// True only for a CUDA build (graph::dspIsCudaBuild(), native's
// fusedGQADecodeKernel being the only device kernel this fold ever
// reproduces) whose shape/dtype actually resolves a fold
// (attentionDeviceFoldOrder(...).threads > 0, the SAME gate
// attentionDeviceFoldOrderFor reads) and whose storage type
// attentionNormalizeBeforePv (FLOAT, DOUBLE, BFLOAT16) -- HALF defers its
// reciprocal to the very end exactly the way attentionDevicePass's deferred
// SUM extras already do, which the comment above already proves bit-exact,
// so this stays false for it (regressing a proven-correct path to fix a
// different one would be its own bug). False on every non-CUDA device build:
// Vulkan's own subgroup fold is a different association with no native
// sequential-chain reference to reproduce, so it keeps running
// attentionDevicePass's ONLINE_SOFTMAX extras unchanged. Declared once so
// admission (admitFamilyStage<ATTENTION>) and emission (emitDeviceBlockRows)
// never disagree about which pass shape a device lane actually runs.
bool attentionDevicePvSequential(const RowDispatch& dispatch, DataType storageType);

// Output feature `feature`'s finalize graph: INPUT(0) the pass's own max
// slot (unread), INPUT(1) the geometry's count (unread), INPUT(2) mass
// (extras[0]), INPUT(3 + feature) that feature's P@V accumulator
// (extras[1 + feature]) -- finalizePass's / foldFinishSlots' generic INPUT
// convention (ReduceContract.h). Deferred: the numerator times
// softmaxInverseMass(mass) (OnlineSoftmaxTemplates.h), 0 for a row that sees
// no visible key. Normalized: the slot itself, already the mean (and 0 for a
// row that sees no key, onlineSoftmaxMergeMean's empty case).
ExprGraph attentionDeviceFinalize(LongType feature, bool normalized);

// The most output features one device-block walk folds together: every
// invocation of the KernelStage::lanes-wide workgroup keeps max, mass, the
// attentionDotLanes() dot partials and one accumulator per feature live in
// registers, so the bound is the device's own register file
// (DeviceProfile::registerFileBytes) divided across the fold's lanes and the
// accumulator type's bytes. Never a constant: a device that reports no
// register file (0, e.g. Vulkan, which exposes no such query) is unbounded
// and folds the whole head in one walk; a tighter device tiles D into the
// fewest walks automatically. Returns at least 1.
LongType attentionDeviceFeatureTileWidth(const RowDispatch& dispatch, const ReduceOrder& order,
                                         DataType storageType);

// The walks emitDeviceBlockRows makes over the KV axis for this dispatch:
// ceil(valueDim / attentionDeviceFeatureTileWidth). Admission, the cost model
// and emission all read this one count.
LongType attentionDeviceWalks(const RowDispatch& dispatch, const ReduceOrder& order, DataType storageType);

// The member-local operands of the host row program (-1: absent).
struct AttentionHostRowOperands {
  int query = -1, key = -1, value = -1, pastKey = -1, pastValue = -1, bias = -1, output = -1;
  int queryRank = 0, keyRank = 0;
  DataType type = DataType::UNKNOWN;
  std::string reason;
  bool ok() const { return reason.empty(); }
};

AttentionHostRowOperands attentionHostRowOperands(const RowDispatch& dispatch);

// A contiguous range of keys read from one source: absolute keys
// [begin, end), source row = key - sourceOffset.
struct AttentionKeySegment {
  bool past = false;
  LongType begin = 0, end = 0, sourceOffset = 0;
};

std::vector<AttentionKeySegment> attentionHostKeySegments(const AttentionContract& contract);

// The logical coordinates of feature `feature` of a [B, S, H, D] row (rank 4)
// or a packed [B, S, H * D] row (rank 3), over the IO's index primitives.
//
// When `channelFirst` is set (AttentionContract::channelFirst --
// dot_product_attention.cpp / multi_head_dot_product_attention.cpp's own
// native ABI: features before time), the same call instead returns the
// coordinates of a [B, H, D, S] row (rank 4) or a [B, D, S] row (rank 3).
// Either branch returns coordinates in the operand's own physical axis
// order; the lane's READ/WRITE still applies that operand's own strides.
template <typename IO, typename Index>
std::vector<Index> attentionRowCoordinates(IO& io, int rank, LongType features, const Index& batch,
                                           const Index& row, const Index& head, LongType feature,
                                           bool channelFirst = false) {
  if (channelFirst) {
    if (rank == 4) return {batch, head, io.constant(feature), row};
    return {batch, io.constant(feature), row};
  }
  if (rank == 4) return {batch, row, head, io.constant(feature)};
  return {batch, row, io.add(io.multiply(head, io.constant(features)), io.constant(feature))};
}

// Computes sum_{f=0}^{D-1} q(f) * k(f) across g.dotLanes independent lanes in
// exact ascending-f modulo-dotLanes order using a runtime TensorOp::LOOP so
// emitted IR size is O(g.dotLanes) instead of O(D). Peeling group 0
// (f = 0..L-1) before e.loop(...) guarantees each loop-carried accumulator
// already holds the exact lane-native type produced by dotStep (vector tile
// inside Triton's CHUNK stream or scalar outside it).
template <typename Lane, typename IO, typename ReadQK>
typename Lane::Value attentionFeatureDot(Lane& lane, const kernel_templates::Emitter<Lane>& e, IO& io,
                                         const AttentionHostRowGraphs& g, LongType D, ReadQK&& readQK) {
  using Value = typename Lane::Value;
  using Index = decltype(io.row());
  const LongType L = g.dotLanes;
  const Value start = e.fill({}, 0.0);
  std::vector<Value> parts(static_cast<size_t>(L), start);
  const LongType fullGroups = D / L;
  const LongType rem = D % L;
  if (fullGroups > 0) {
    for (LongType laneIdx = 0; laneIdx < L; ++laneIdx) {
      auto qk = readQK(io.constant(laneIdx));
      parts[static_cast<size_t>(laneIdx)] =
          e.map(g.dotStep, {qk.first, qk.second, parts[static_cast<size_t>(laneIdx)]}, {});
    }
    if (fullGroups > 1) {
      parts = e.loop(fullGroups - 1, std::move(parts),
                     [&](const std::vector<Value>& state, const Value& round) {
                       const Index roundIdx = LaneIndexBridge<Lane>::index(lane, round);
                       const Index baseF =
                           L == 1 ? io.add(roundIdx, io.constant(1))
                                  : io.add(io.multiply(roundIdx, io.constant(L)), io.constant(L));
                       std::vector<Value> next(state.size());
                       for (LongType laneIdx = 0; laneIdx < L; ++laneIdx) {
                         const Index f = laneIdx == 0 ? baseF : io.add(baseF, io.constant(laneIdx));
                         auto qk = readQK(f);
                         next[static_cast<size_t>(laneIdx)] =
                             e.map(g.dotStep, {qk.first, qk.second, state[static_cast<size_t>(laneIdx)]}, {});
                       }
                       return next;
                     });
    }
  }
  for (LongType r = 0; r < rem; ++r) {
    const LongType f = fullGroups * L + r;
    auto qk = readQK(io.constant(f));
    parts[static_cast<size_t>(r)] = e.map(g.dotStep, {qk.first, qk.second, parts[static_cast<size_t>(r)]}, {});
  }
  return e.map(g.dotJoin, parts, {});
}

template <typename Lane>
void emitHostRows(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                  DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Index = decltype(io.row());
  const AttentionContract& c = d.attention;
  const AttentionHostRowOperands operands = attentionHostRowOperands(d);
  if (!operands.ok()) {
    const std::string message = "RowDispatch: " + operands.reason;
    THROW_EXCEPTION(message.c_str());
  }
  const AttentionHostRowGraphs g = attentionHostRowGraphs(c);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const RouteVerdict bound = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
  const DataType T = operands.type;
  const LongType D = c.headDim, DV = c.valueDim;
  const LongType group = c.qHeads / c.kvHeads;

  // row/head/batch/kvHead/zero and every coordinate built from them are
  // addressing Index values (DispatchIO's own add/subtract/multiply/divide/
  // remainder/constant only accept Index). A loop round arrives as a Value
  // (kernel_templates::Emitter::loop's own TensorOp::LOOP carry type) and
  // crosses into Index only through LaneIndexBridge -- the identity on a
  // unified lane, the real valueFromIndex/indexFromValue hooks on a split one.
  const Index row = io.row();
  const Index head = io.remainder(row, io.constant(c.qHeads));
  const Index batch = io.divide(row, io.constant(c.qHeads));
  const Index kvHead = io.divide(head, io.constant(group));
  const Index zero = io.constant(0);
  auto read = [&](int input, const std::vector<Index>& coords) {
    const DataType inType = d.slot.inputs.at(static_cast<size_t>(input)).type;
    const Value val = e.widen(io.read(input, coords), inType);
    return inType == T ? val : e.widen(e.narrow(val, T), T);
  };
  // The bias is read in its own native-float storage and widened straight to the compute type, the
  // same B -> accumulator conversion native's <T, B> attention kernels apply (FlashAttentionHelper):
  // a FLOAT bias beside HALF q/k/v is never rounded through the query dtype.
  auto readBias = [&](const std::vector<Index>& coords) {
    return e.widen(io.read(operands.bias, coords), d.slot.inputs.at(static_cast<size_t>(operands.bias)).type);
  };

  auto keyCoordinates = [&](bool past, const Index& keyRow, const Index& f) -> std::vector<Index> {
    // An in-place BHSD cache (c.cacheBhsd) addresses rows like the past BHSD branch.
    if (past || c.cacheBhsd) return {batch, kvHead, keyRow, f};
    return attentionBshdIndices(io, operands.keyRank, c.kvHeads, D, batch, keyRow, kvHead, f, c.channelFirst);
  };
  // Native's broadcast-safe mapping (AttentionContract::biasShape): every size-1 axis, the key axis included, is
  // read at 0, and a rank-1 bias is its key axis alone.
  auto biasCoordinates = [&](const Index& key) -> std::vector<Index> {
    const auto& shape = c.biasShape;
    const bool biasTransposed = c.seqQ != c.seqK && shape.size() >= 2 &&
                                shape[shape.size() - 2] == c.seqK && shape.back() == c.seqQ;
    auto axis = [&](size_t a, const Index& v) { return shape[a] == 1 ? zero : v; };
    const Index rowCoord = biasTransposed ? key : zero;
    const Index colCoord = biasTransposed ? zero : key;
    const Index column = axis(shape.size() - 1, colCoord);
    if (shape.size() == 4) return {axis(0, batch), axis(1, head), axis(2, rowCoord), column};
    if (shape.size() == 3) return {axis(0, batch), axis(1, rowCoord), column};
    if (shape.size() == 2) return {axis(0, rowCoord), column};
    return {column};
  };
  // AttentionContract::gguf's written-prefix cap (min(pos + curSeq, cacheMaxSeq), plus the causal
  // diagonal pos + qi when causal; FlashAttentionHelper.cpp:172-175,263-267) is a decode-step-dynamic
  // device value attentionHostKeySegments cannot narrow the walk around (see its own comment), so a
  // gguf row, causal or not, visits the full [0, cacheMaxSeq) cache below and relies on this mask --
  // the same g.masked + attentionKeyExcludedGraph trick emitDeviceBlockRows' own scoreTile already
  // applies -- to zero out (via -inf) the keys past the bound instead. The host row kernel's own
  // query row is always 0 (attentionHostRowRejection enforces seqQ == 1).
  const bool gguf_causal = c.gguf;
  const ExprGraph excludedGraph = attentionKeyExcludedGraph(c);
  const ExprRawInputs maskedRaw{DataType::UNKNOWN, DataType::BOOL};
  const LaneTypes ambientTypes = dispatchLaneTypes(d, stage);
  const LaneTypes indexTypes = attentionIndexRegionTypes(ambientTypes);
  auto logitAt =[&](bool past, const Index& keyRow, const Index& key) -> Value {
    const Value dot = attentionFeatureDot(lane, e, io, g, D, [&](const Index& feature) {
      const Value q = read(operands.query,
                           attentionBshdIndices(io, operands.queryRank, c.qHeads, D, batch, zero, head, feature,
                                                c.channelFirst));
      const Value k = read(past ? operands.pastKey : operands.key, keyCoordinates(past, keyRow, feature));
      return std::pair<Value, Value>{q, k};
    });
    Value logit = e.map(g.scaled, {dot}, {});
    if (operands.bias >= 0) logit = e.map(g.biased, {logit, readBias(biasCoordinates(key))}, {});
    if (gguf_causal) {
      // The SAME indexTypes/ambientTypes switch emitDeviceBlockRows' own maskedLogitAt applies
      // around its LaneIndexBridge conversion and excludedGraph evaluation (both INT64, the
      // coordinate region attentionKeyExcludedGraph's doc comment states), before returning to
      // the ambient compute type for g.masked's own score/excluded map.
      const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
      if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
      const Value qi = e.fill({}, 0.0);
      const Value keyValue = LaneIndexBridge<Lane>::value(lane, key);
      const Value excluded = e.map(excludedGraph, {qi, keyValue}, {});
      const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
      if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
      logit = e.map(g.masked, {logit, excluded}, {}, &maskedRaw);
    }
    return logit;
  };

  using Step = std::function<std::vector<Value>(const std::vector<Value>&, const Value&, bool, const Index&)>;
  const std::vector<AttentionKeySegment> segments = attentionHostKeySegments(c);
  auto foldKeys = [&](std::vector<Value> carried, const Step& step) {
    for (const AttentionKeySegment& segment : segments) {
      carried = e.loop(segment.end - segment.begin, std::move(carried),
                       [&](const std::vector<Value>& state, const Value& round) {
                         const Index roundIndex = LaneIndexBridge<Lane>::index(lane, round);
                         const Index key = io.add(roundIndex, io.constant(segment.begin));
                         const Index keyRow =
                             segment.sourceOffset == 0 ? key : io.subtract(key, io.constant(segment.sourceOffset));
                         return step(state, logitAt(segment.past, keyRow, key), segment.past, keyRow);
                       });
    }
    return carried;
  };

  // Pass 1: the row max over every visible logit.
  const Value maxLogit =
      foldKeys({e.fill({}, -std::numeric_limits<double>::infinity())},
               [&](const std::vector<Value>& state, const Value& logit, bool, const Index&) {
                 return std::vector<Value>{e.map(g.rowMax, {state[0], logit}, {})};
               })
          .at(0);

  // Pass 2: the mass and the binary-scaled P@V accumulator, one per feature.
  std::vector<Value> initial(static_cast<size_t>(DV) + 1, e.fill({}, 0.0));
  const std::vector<Value> state =
      foldKeys(std::move(initial), [&](const std::vector<Value>& carried, const Value& logit, bool past,
                                       const Index& keyRow) {
        const Value w = e.map(g.weight, {logit, maxLogit}, {});
        std::vector<Value> next(carried.size());
        next[0] = e.map(g.massStep, {carried[0], w}, {});
        const Value scaled = e.map(g.numerator, {w}, {});
        for (LongType f = 0; f < DV; ++f) {
          const std::vector<Index> coords = past ? std::vector<Index>{batch, kvHead, keyRow, io.constant(f)}
              : attentionRowCoordinates(io, operands.keyRank, DV, batch, keyRow, kvHead, f, c.channelFirst);
          const Value v = read(past ? operands.pastValue : operands.value, coords);
          next[static_cast<size_t>(f) + 1] = e.map(g.dotStep, {scaled, v, carried[static_cast<size_t>(f) + 1]}, {});
        }
        return next;
      });

  const Value scale = e.map(g.outputScale, {e.map(g.inverseMass, {state[0]}, {})}, {});
  std::vector<Value> outputs;
  outputs.reserve(static_cast<size_t>(DV));
  for (LongType f = 0; f < DV; ++f)
    outputs.push_back(e.narrow(e.map(g.product, {state[static_cast<size_t>(f) + 1], scale}, {}), T));
  row_dispatch::storeMemberRegion(stage, io, [&]() {
    for (LongType f = 0; f < DV; ++f)
      io.write(operands.output,
              attentionRowCoordinates(io, operands.queryRank, DV, batch, zero, head, f, c.channelFirst),
              outputs[static_cast<size_t>(f)]);
  }, epilogue);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
}

// The device-lane counterpart of emitHostRows: one program/workgroup per
// (batch, query, query-head) row (KernelStage::rows, unchanged), its KV axis
// folded cooperatively across KernelStage::lanes invocations instead of
// emitHostRows' sequential host LOOP. ONE ONLINE_SOFTMAX walk
// (attentionDevicePass) carries max, mass and every feature's P@V
// accumulator together: CHUNK stream 0 is the masked/scaled/biased score,
// computed once per key, and stream 1 + t is feature t's V value. Only when
// the device's register file cannot hold D + 2 accumulators per invocation
// (attentionDeviceFeatureTileWidth) is D split into the fewest feature tiles,
// one walk each. The score runs emitHostRows' exact dotStep/dotJoin/scaled/
// biased graphs (attentionHostRowGraphs), so a device lane's logit rounds the
// same way a host lane's does; only the key-axis fold -- sequential there, a
// cooperative tree here -- differs, exactly the one association
// attentionDeviceFoldOrderFor declares. A split past/current KV buffer
// (attentionKeysSplit) runs this same walk over the same [0, seqK) key
// positions: only each position's K and V address differs (keyedRead picks the
// past cache's element or the current window's), never the fold.
template <typename Lane>
void emitDeviceBlockRows(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                         DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Index = decltype(io.row());
  const AttentionContract& c = d.attention;
  const AttentionHostRowOperands operands = attentionHostRowOperands(d);
  if (!operands.ok()) {
    const std::string message = "RowDispatch: " + operands.reason;
    THROW_EXCEPTION(message.c_str());
  }
  const AttentionHostRowGraphs g = attentionHostRowGraphs(c);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const RouteVerdict bound = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
  const DataType T = operands.type;
  const LongType D = c.headDim, DV = c.valueDim;

  // The row's position and every operand coordinate are addressing Index
  // arithmetic over io (AttentionTemplates.h). The causal/window exclusion
  // is attentionKeyExcludedGraph over [query row, key position] in the INT64
  // coordinate region (the query row crossing into Value through
  // LaneIndexBridge, the identity on a unified lane), selected into the
  // walk's score tile by g.masked -- attention bp's BOUNDED_LOGITS form.
  const AttentionQueryPosition<Index> position =
      attentionQueryPosition(io, io.row(), c.qHeads, c.kvHeads, c.seqQ);
  const Index posBatch = position.batch;
  const Index posRow = position.row;
  const Index posHead = position.head;
  // An in-place cache call (c.gguf) is bounded whatever its mask: native caps it at the written prefix.
  const bool bounded = c.causal || c.window > 0 || c.gguf;
  const ExprGraph excludedGraph = attentionKeyExcludedGraph(c);
  const ExprGraph includedGraph = attentionKeyIncludedGraph(c);
  const LaneTypes ambientTypes = dispatchLaneTypes(d, stage);
  const LaneTypes indexTypes = attentionIndexRegionTypes(ambientTypes);
  auto read = [&](int input, const std::vector<Index>& coords) {
    const DataType inType = d.slot.inputs.at(static_cast<size_t>(input)).type;
    const Value val = e.widen(io.read(input, coords), inType);
    return inType == T ? val : e.widen(e.narrow(val, T), T);
  };
  // The bias is read in its own native-float storage and widened straight to the compute type, the
  // same B -> accumulator conversion native's <T, B> attention kernels apply (FlashAttentionHelper):
  // a FLOAT bias beside HALF q/k/v is never rounded through the query dtype.
  auto readBias = [&](const std::vector<Index>& coords) {
    return e.widen(io.read(operands.bias, coords), d.slot.inputs.at(static_cast<size_t>(operands.bias)).type);
  };
  // Every size-1 bias axis broadcasts, the query-row and key axes included (native's
  // broadcast-safe zero strides, FlashAttentionHelper.cu gqaBiasStrides4D): a [B, 1, 1, K]
  // padding mask is read at row 0 for every query row of a prefill, and a rank-1 bias is its key axis alone.
  auto biasCoordinates = [&](const Index& key) -> std::vector<Index> {
    const auto& shape = c.biasShape;
    const Index zero = io.constant(0);
    const bool biasTransposed = c.seqQ != c.seqK && shape.size() >= 2 &&
                                shape[shape.size() - 2] == c.seqK && shape.back() == c.seqQ;
    auto axis = [&](size_t a, const Index& v) { return shape[a] == 1 ? zero : v; };
    const Index rowCoord = biasTransposed ? key : posRow;
    const Index colCoord = biasTransposed ? posRow : key;
    const Index column = axis(shape.size() - 1, colCoord);
    if (shape.size() == 4) return {axis(0, posBatch), axis(1, posHead), axis(2, rowCoord), column};
    if (shape.size() == 3) return {axis(0, posBatch), axis(1, rowCoord), column};
    if (shape.size() == 2) return {axis(0, rowCoord), column};
    return {column};
  };
  // Key position `key` of [0, seqK) addressed through the operand(s) that hold it. A single
  // buffer holds it at row `key`. A split past/current KV buffer (attentionKeysSplit) holds it in
  // the past cache [B, kvH, pastSeq, F] below pastSeq and in the current rows from pastSeq on:
  // each segment is addressed at an in-range row (the other segment's row clamped to its own
  // edge, so the unselected read stays inside its buffer) and the position's segment predicate
  // (attentionKeyFromPastGraph, once per position in the INT64 index region) picks the value
  // through attentionCacheWriteSelectGraph. The fold reads one value per position either way:
  // its association belongs to the key position, never to the buffer that holds it.
  struct KeyAddress {
    Index currentRow;
    Index pastRow;
    Value fromPast;
  };
  const bool split = attentionKeysSplit(c);
  const ExprGraph fromPastGraph = attentionKeyFromPastGraph(c.pastSeq);
  const ExprGraph pickGraph = attentionCacheWriteSelectGraph(c);
  const ExprRawInputs pickRaw{DataType::UNKNOWN, DataType::UNKNOWN, DataType::BOOL};
  auto addressOf = [&](const Index& key) -> KeyAddress {
    if (!split) return KeyAddress{key, key, Value()};
    const Index pastEdge = io.constant(c.pastSeq);
    const Index inPast = attentionKeyIndexInPast(io, key, c.pastSeq);
    const Index currentRow = io.select(inPast, io.constant(0), io.subtract(key, pastEdge));
    const Index pastRow = io.select(inPast, key, io.constant(c.pastSeq - 1));
    const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
    if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
    const Value fromPast = e.map(fromPastGraph, {LaneIndexBridge<Lane>::value(lane, key)}, {});
    const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
    if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
    return KeyAddress{currentRow, pastRow, fromPast};
  };
  // Feature `feature` of K (`current` / `past` its key operands) or of V at the addressed
  // position; `features` is the per-head width of the operand's last axis.
  auto keyedRead = [&](int current, int past, LongType features, const KeyAddress& at,
                       const Index& feature) -> Value {
    // The non-split in-place cache is BHSD (c.cacheBhsd); the split past read below is BHSD as well.
    const std::vector<Index> currentAt =
        c.cacheBhsd && !split ? std::vector<Index>{position.batch, position.kvHead, at.currentRow, feature}
                              : attentionBshdIndices(io, operands.keyRank, c.kvHeads, features, position.batch,
                                                     at.currentRow, position.kvHead, feature, c.channelFirst);
    const Value fromCurrent = read(current, currentAt);
    if (!split) return fromCurrent;
    const Value fromPastCache = read(past, {position.batch, position.kvHead, at.pastRow, feature});
    return e.map(pickGraph, {fromPastCache, fromCurrent, at.fromPast}, {}, &pickRaw);
  };
  const int valueMaskInput = c.valueMaskSrc >= 0 ? dispatchInputOf(d, c.valueMaskSrc) : -1;
  const int queryMaskInput = c.queryMaskSrc >= 0 ? dispatchInputOf(d, c.queryMaskSrc) : -1;
  if ((c.valueMaskSrc >= 0 && valueMaskInput < 0) || (c.queryMaskSrc >= 0 && queryMaskInput < 0))
    THROW_EXCEPTION("RowDispatch: attention query/value mask is not one of the slot's own operands");
  const ExprGraph valueMaskExclusion = attentionValueMaskExclusionGraph();
  auto valueMaskCoordinates = [&](const Index& key) -> std::vector<Index> {
    const auto& shape = d.slot.inputs.at(static_cast<size_t>(valueMaskInput)).shape;
    const Index zero = io.constant(0);
    auto axis = [&](size_t a, const Index& v) { return shape[a] == 1 ? zero : v; };
    const Index column = axis(shape.size() - 1, key);
    if (shape.size() == 4) return {axis(0, posBatch), axis(1, posHead), axis(2, posRow), column};
    if (shape.size() == 3) return {axis(0, posBatch), axis(1, posRow), column};
    if (shape.size() == 2) return {axis(0, posBatch), column};
    return {column};
  };
  Value queryMaskVal;
  if (queryMaskInput >= 0) {
    const auto& shape = d.slot.inputs.at(static_cast<size_t>(queryMaskInput)).shape;
    const Index zero = io.constant(0);
    size_t first = 0, last = shape.size();
    while (last - first > 2 && shape[last - 1] == 1) --last;
    while (last - first > 2 && shape[first] == 1) ++first;
    std::vector<Index> coords(shape.size(), zero);
    if (last - first == 2) {
      if (shape[first] != 1) coords[first] = posBatch;
      if (shape[first + 1] != 1) coords[first + 1] = posRow;
    } else if (last - first == 1) {
      if (shape[first] != 1) coords[first] = posRow;
    }
    const DataType qmType = d.slot.inputs.at(static_cast<size_t>(queryMaskInput)).type;
    queryMaskVal = e.widen(io.read(queryMaskInput, coords), qmType);
  }
  auto applyQueryMask = [&](const Value& val) -> Value {
    return queryMaskInput >= 0 ? e.map(g.product, {val, queryMaskVal}, {}) : val;
  };
  // The identical scaled/biased logit emitHostRows' own logitAt computes for
  // key `key`, evaluated once per key per walk (CHUNK stream 0) and shared by
  // max, mass and every P@V accumulator of the walk; `source` masks it.
  auto scoreAt = [&](const Index& key, const KeyAddress& address) -> Value {
    const Value dot = attentionFeatureDot(lane, e, io, g, D, [&](const Index& feature) {
      const Value q = read(operands.query, attentionBshdIndices(io, operands.queryRank, c.qHeads, D, position.batch,
                                                                position.row, position.head, feature,
                                                                c.channelFirst));
      const Value k = keyedRead(operands.key, operands.pastKey, D, address, feature);
      return std::pair<Value, Value>{q, k};
    });
    Value logit = e.map(g.scaled, {dot}, {});
    if (operands.bias >= 0) logit = e.map(g.biased, {logit, readBias(biasCoordinates(key))}, {});
    if (valueMaskInput >= 0) {
      const DataType vmType = d.slot.inputs.at(static_cast<size_t>(valueMaskInput)).type;
      const Value vm = e.widen(io.read(valueMaskInput, valueMaskCoordinates(key)), vmType);
      const Value keyBias = e.map(valueMaskExclusion, {vm}, {});
      logit = e.map(g.biased, {logit, keyBias}, {});
    }
    return logit;
  };
  const ReduceOrder order = attentionDeviceFoldOrderFor(d, T);
  // admitFamilyStage declines every order runStreamedPassSlots does not fold
  // (a non-power-of-two width, a chunked or blocked order).
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group) ||
      order.chunks > 1 || order.blocks > 1)
    THROW_EXCEPTION("RowDispatch: the device attention fold reached an order its admission declines");
  const bool normalized = attentionNormalizeBeforePv(T);
  const bool sequential = attentionDevicePvSequential(d, T);
  const auto geometry = kernel_templates::streamedGeometry(std::vector<LongType>{1}, c.seqK, order);
  const std::vector<LongType> laneShape{1, static_cast<LongType>(order.lanes)};
  // Hoist the broadcast of the row-invariant query row coordinate once outside
  // the streamed seqK loops so SIMT lanes do not emit shared-memory barriers on
  // every key chunk iteration.
  Value hoistedQueryRow;
  if (bounded) {
    const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
    if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
    hoistedQueryRow = e.broadcast(LaneIndexBridge<Lane>::value(lane, posRow), laneShape);
    const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
    if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
  }
  auto queryRowForShape = [&](const std::vector<LongType>& shape) -> Value {
    if (shape == laneShape) return hoistedQueryRow;
    return e.broadcast(LaneIndexBridge<Lane>::value(lane, posRow), shape);
  };
  // The walk's score tile at `at`, causal/window-excluded keys at the masked
  // score. The tile's key positions are POSITIONS over the same `at` CHUNK
  // stream 0 reads, so each element is masked by its own key ordinal.
#if !defined(SD_CUDA)
  const bool skipExcluded =
      bounded && tables.tensors.mode(TensorOp::WHEN) == TensorTokenMode::EMIT &&
      tables.tensors.predicateRejection(PredicateScope::PER_LANE).empty();
#endif
  auto scoreTile = [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) -> Value {
#if !defined(SD_CUDA)
    if (skipExcluded) {
      const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
      if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
      const Value queryRow = queryRowForShape(shape);
      const Value included = e.map(includedGraph, {queryRow, e.positions(at, shape)}, shape);
      const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
      if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
      const Value negInf = e.fill(shape, -std::numeric_limits<double>::infinity());
      return e.when(included, {negInf},
                    [&](const std::vector<Value>&, const Value&) {
                      return std::vector<Value>{e.chunk(at, shape, 0)};
                    },
                    PredicateScope::PER_LANE)
          .front();
    }
#endif
    const Value score = e.chunk(at, shape, 0);
    if (!bounded) return score;
    const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
    if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
    const Value queryRow = queryRowForShape(shape);
    const Value excluded = e.map(excludedGraph, {queryRow, e.positions(at, shape)}, shape);
    const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
    if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
    // `excluded` is the exclusion graph's boolean, read raw by g.masked's truthy().
    const ExprRawInputs maskedRaw{DataType::UNKNOWN, DataType::BOOL};
    return e.map(g.masked, {score, excluded}, shape, &maskedRaw);
  };
  // scoreTile's own scalar counterpart, for attentionDevicePvSequential's
  // phase-2 walk (one key Index per LOOP round, not a CHUNK of `at`):
  // emitHostRows' logitAt applies the identical gguf_causal mask this same
  // way over a LOOP round's key. Recomputing the score here reaches the same
  // bits scoreTile's CHUNK read of it did in phase 1 -- both evaluate the
  // identical deterministic dot/scale/bias/mask graphs over the same key.
  auto maskedScoreAt = [&](const Index& key, const KeyAddress& address) -> Value {
    const Value score = scoreAt(key, address);
    if (!bounded) return score;
    const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
    if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
    const Value queryRow = LaneIndexBridge<Lane>::value(lane, posRow);
    const Value keyValue = LaneIndexBridge<Lane>::value(lane, key);
    const Value excluded = e.map(excludedGraph, {queryRow, keyValue}, {});
    const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
    if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
    const ExprRawInputs maskedRaw{DataType::UNKNOWN, DataType::BOOL};
    return e.map(g.masked, {score, excluded}, {}, &maskedRaw);
  };

  if (sequential) {
    // attentionDevicePvSequential: native's own two-phase tile structure
    // (FlashAttentionHelper.cu's fusedGQADecodeKernel). Phase 1 folds the max,
    // then the mass of weights against that finished max, ONCE per query row
    // through the cooperative tree (attentionDeviceMassPasses: Steps 2 and 4).
    lane.bindStream(0, [&](Index at, char) -> Value {
      const Index key = row_dispatch::clampBelow(at, c.seqK, io);
      return scoreAt(key, addressOf(key));
    });
    const kernel_templates::StreamElements<Lane> massSource =
        [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
          return std::vector<Value>{scoreTile(at, shape)};
        };
#if !defined(SD_CUDA)
    {
      // Non-CUDA device-block lanes (Vulkan / Level Zero SPIR-V):
      // Shared memory in vulkanTensorHalvingLoop is bounded independently of feature count.
      // When DV <= 64 (e.g. headDim=64), merge the softmax mass SUM into the single P@V SUM
      // pass so the kernel walks seqK only TWICE (Pass 0: MAX; Pass 1: fused SUM of mass and
      // weight*V[0..DV-1], normalized once by invMass at finalize) — eliminating one full
      // Q·K pass and halving software exp evaluations per key.
      constexpr LongType kMaxCoopTile = 64;
      const ExprGraph slot0Map = exprGraphOf([](ExprGraph& eg) { return eg.input(0); });
      if (DV <= kMaxCoopTile && !normalized) {
        const ReducePass maxPass =
            reducePass(ReduceMonoid::MAX, -std::numeric_limits<double>::infinity(), slot0Map, slot0Map);
        const Value finalMaxKept =
            kernel_templates::runStreamedPassSlots(e, maxPass, {slot0Map}, geometry, order, T,
                                                   /*numStreams=*/1, &massSource)
                .front();
        const Value finalMaxLane = e.broadcast(finalMaxKept, geometry.shape);
        for (LongType t = 0; t < DV; ++t) {
          lane.bindStream(static_cast<int>(1 + t), [&, t](Index at, char) -> Value {
            const Index key = row_dispatch::clampBelow(at, c.seqK, io);
            return keyedRead(operands.value, operands.pastValue, DV, addressOf(key), io.constant(t));
          });
        }
        const LongType totalSlots = 1 + DV;
        const kernel_templates::StreamElements<Lane> fusedPvSource =
            [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
              if (skipExcluded) {
                const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
                if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
                const Value queryRow = queryRowForShape(shape);
                const Value included = e.map(includedGraph, {queryRow, e.positions(at, shape)}, shape);
                const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
                if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
                std::vector<Value> zeros(static_cast<size_t>(totalSlots), e.fill(shape, 0.0));
                return e.when(included, std::move(zeros),
                              [&](const std::vector<Value>&, const Value&) {
                                const Value scores = e.chunk(at, shape, 0);
                                const Value weights = e.map(g.weight, {scores, finalMaxLane}, shape);
                                std::vector<Value> terms;
                                terms.reserve(static_cast<size_t>(totalSlots));
                                terms.push_back(weights);
                                for (LongType t = 0; t < DV; ++t) {
                                  const Value v = e.chunk(at, shape, static_cast<int>(1 + t));
                                  terms.push_back(e.map(g.product, {weights, v}, shape));
                                }
                                return terms;
                              },
                              PredicateScope::PER_LANE);
              }
              const Value scores = scoreTile(at, shape);
              const Value weights = e.map(g.weight, {scores, finalMaxLane}, shape);
              std::vector<Value> terms;
              terms.reserve(static_cast<size_t>(totalSlots));
              terms.push_back(weights);
              for (LongType t = 0; t < DV; ++t) {
                const Value v = e.chunk(at, shape, static_cast<int>(1 + t));
                terms.push_back(e.map(g.product, {weights, v}, shape));
              }
              return terms;
            };
        ReducePass fusedPass = reducePass(ReduceMonoid::SUM, 0.0, slot0Map, slot0Map);
        std::vector<ExprGraph> fusedFinalizes;
        fusedFinalizes.reserve(static_cast<size_t>(totalSlots));
        fusedFinalizes.push_back(slot0Map);
        for (LongType s = 1; s < totalSlots; ++s) {
          const int32_t streamIdx = static_cast<int32_t>(s);
          const int32_t finishIdx = static_cast<int32_t>(1 + s);
          fusedPass.extras.push_back(ReduceExtra{
              ReduceMonoid::SUM, 0.0, exprGraphOf([streamIdx](ExprGraph& eg) { return eg.input(streamIdx); })});
          fusedFinalizes.push_back(exprGraphOf([finishIdx](ExprGraph& eg) { return eg.input(finishIdx); }));
        }
        const std::vector<Value> results = kernel_templates::runStreamedPassSlots(
            e, fusedPass, fusedFinalizes, geometry, order, T, static_cast<int>(totalSlots), &fusedPvSource);
        const Value invMassKept = e.map(g.inverseMass, {results.at(0)}, geometry.kept);
        std::vector<Value> normalizedOutputs;
        normalizedOutputs.reserve(static_cast<size_t>(DV));
        for (LongType t = 0; t < DV; ++t) {
          normalizedOutputs.push_back(e.map(g.product, {results.at(static_cast<size_t>(1 + t)), invMassKept},
                                            geometry.kept));
        }
        row_dispatch::storeMemberRegion(stage, io, [&]() {
          for (LongType t = 0; t < DV; ++t) {
            io.write(operands.output,
                     attentionBshdIndices(io, operands.queryRank, c.qHeads, DV, posBatch, posRow, posHead,
                                          io.constant(t), c.channelFirst),
                     e.narrow(applyQueryMask(e.reshape(normalizedOutputs[static_cast<size_t>(t)], {})), T));
          }
        }, epilogue);
        const RouteVerdict restoreDevice = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
        if (!restoreDevice.empty()) THROW_EXCEPTION(restoreDevice.c_str());
        return;
      }

      // Larger headDim (> 64): keep 2-pass mass followed by runtime-looped 64-feature
      // cooperative SUM tiles so emitted IR and register pressure stay O(1) in DV.
      const std::vector<Value> massResults = kernel_templates::runStreamedPasses(
          e, attentionDeviceMassPasses(), geometry, order, T, /*numStreams=*/1, &massSource);
      const Value finalMaxLane = e.broadcast(massResults.at(0), geometry.shape);
      const Value invMassKept = e.map(g.inverseMass, {massResults.at(1)}, geometry.kept);
      const Value invMassLane = e.broadcast(invMassKept, geometry.shape);
      auto emitCoopTile = [&](const Index& tileBase, LongType count) {
        // Keep stream 0 bound to scoreAt (read by scoreTile); bind value
        // features t = 0..count-1 to streams 1..count so scoreTile never reads
        // v[0] as score.
        for (LongType t = 0; t < count; ++t) {
          lane.bindStream(static_cast<int>(1 + t), [&, tileBase, t](Index at, char) -> Value {
            const Index key = row_dispatch::clampBelow(at, c.seqK, io);
            const Index feature = t == 0 ? tileBase : io.add(tileBase, io.constant(t));
            return keyedRead(operands.value, operands.pastValue, DV, addressOf(key), feature);
          });
        }
        const kernel_templates::StreamElements<Lane> pvSource =
            [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
              if (skipExcluded) {
                const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
                if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
                const Value queryRow = queryRowForShape(shape);
                const Value included = e.map(includedGraph, {queryRow, e.positions(at, shape)}, shape);
                const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
                if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
                std::vector<Value> zeros(static_cast<size_t>(count), e.fill(shape, 0.0));
                return e.when(included, std::move(zeros),
                              [&](const std::vector<Value>&, const Value&) {
                                const Value scores = e.chunk(at, shape, 0);
                                const Value weights = e.map(g.weight, {scores, finalMaxLane}, shape);
                                const Value scaled = e.map(g.product, {weights, invMassLane}, shape);
                                std::vector<Value> terms;
                                terms.reserve(static_cast<size_t>(count));
                                for (LongType t = 0; t < count; ++t) {
                                  const Value v = e.chunk(at, shape, static_cast<int>(1 + t));
                                  terms.push_back(e.map(g.product, {scaled, v}, shape));
                                }
                                return terms;
                              },
                              PredicateScope::PER_LANE);
              }
              const Value scores = scoreTile(at, shape);
              const Value weights = e.map(g.weight, {scores, finalMaxLane}, shape);
              const Value scaled = e.map(g.product, {weights, invMassLane}, shape);
              std::vector<Value> terms;
              terms.reserve(static_cast<size_t>(count));
              for (LongType t = 0; t < count; ++t) {
                const Value v = e.chunk(at, shape, static_cast<int>(1 + t));
                terms.push_back(e.map(g.product, {scaled, v}, shape));
              }
              return terms;
            };
        ReducePass pvPass = reducePass(ReduceMonoid::SUM, 0.0, slot0Map, slot0Map);
        std::vector<ExprGraph> pvFinalizes;
        pvFinalizes.reserve(static_cast<size_t>(count));
        pvFinalizes.push_back(slot0Map);
        for (LongType t = 1; t < count; ++t) {
          const int32_t streamIdx = static_cast<int32_t>(t);
          const int32_t finishIdx = static_cast<int32_t>(1 + t);
          pvPass.extras.push_back(ReduceExtra{
              ReduceMonoid::SUM, 0.0, exprGraphOf([streamIdx](ExprGraph& eg) { return eg.input(streamIdx); })});
          pvFinalizes.push_back(exprGraphOf([finishIdx](ExprGraph& eg) { return eg.input(finishIdx); }));
        }
        const std::vector<Value> results = kernel_templates::runStreamedPassSlots(
            e, pvPass, pvFinalizes, geometry, order, T, static_cast<int>(count), &pvSource);
        row_dispatch::storeMemberRegion(stage, io, [&]() {
          for (LongType t = 0; t < count; ++t) {
            const Index feature = t == 0 ? tileBase : io.add(tileBase, io.constant(t));
            io.write(operands.output,
                     attentionBshdIndices(io, operands.queryRank, c.qHeads, DV, posBatch, posRow, posHead,
                                          feature, c.channelFirst),
                     e.narrow(applyQueryMask(e.reshape(results[static_cast<size_t>(t)], {})), T));
          }
        }, {});
      };
      const LongType kCoopTile = std::min<LongType>(kMaxCoopTile, std::max<LongType>(1, DV));
      const LongType fullTiles = DV / kCoopTile;
      const LongType rem = DV % kCoopTile;
      if (fullTiles == 1) {
        emitCoopTile(io.constant(0), kCoopTile);
      } else if (fullTiles > 1) {
        e.loop(fullTiles, {}, [&](const std::vector<Value>&, const Value& tileRound) {
          const Index tileBase = io.multiply(LaneIndexBridge<Lane>::index(lane, tileRound), io.constant(kCoopTile));
          emitCoopTile(tileBase, kCoopTile);
          return std::vector<Value>{};
        });
      }
      if (rem > 0) emitCoopTile(io.constant(fullTiles * kCoopTile), rem);
      if (epilogue) row_dispatch::storeMemberRegion(stage, io, []() {}, epilogue);
      const RouteVerdict restoreDevice = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
      if (!restoreDevice.empty()) THROW_EXCEPTION(restoreDevice.c_str());
      return;
    }
#else
    if (c.seqK > kAttentionDeviceDecodeTileKV) {
      // Multi-tile CUDA decode attention (seqK > GQA_DECODE_TILE_SIZE_KV == 256):
      // mirror FlashAttentionHelper.cu's fusedGQADecodeKernel Steps 1-5 tile by tile
      // (full 256-key tiles in a runtime LOOP plus optional tail tile) so online-softmax
      // rescaling across tiles is bit-identical to native CUDA while emitted IR stays O(1)
      // in both seqK and valueDim.
      const ExprGraph slot0Map = exprGraphOf([](ExprGraph& eg) { return eg.input(0); });
      const ReducePass maxPass =
          reducePass(ReduceMonoid::MAX, -std::numeric_limits<double>::infinity(), slot0Map, slot0Map);
      const ReducePass sumPass = reducePass(ReduceMonoid::SUM, 0.0, slot0Map, slot0Map);
      const ExprGraph frameGraph = attentionOnlineSoftmaxFrameGraph();
      const ExprGraph blendGraph = attentionOnlineSoftmaxTileBlendGraph();
      const ExprGraph addIdxGraph = exprGraphOf([](ExprGraph& eg) { return eg.input(0) + eg.input(1); });
      auto emitTiledSeqTile = [&](const Index& tileBase, LongType count) {
        auto runKvTile = [&](const Index& kvStart, LongType tileLen,
                             const std::vector<Value>& cur) -> std::vector<Value> {
          const auto tileGeom = kernel_templates::streamedGeometry(std::vector<LongType>{1}, tileLen, order);
          lane.bindStream(0, [&, kvStart](Index at, char) -> Value {
            const Index key = row_dispatch::clampBelow(io.add(kvStart, at), c.seqK, io);
            return scoreAt(key, addressOf(key));
          });
          auto tileScoreAt = [&](const kernel_templates::Affine<Value>& at,
                                 const std::vector<LongType>& shape) -> Value {
            const Value score = e.chunk(at, shape, 0);
            if (!bounded) return score;
            const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
            if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
            const Value queryRow = queryRowForShape(shape);
            const Value kvStartVal = e.broadcast(LaneIndexBridge<Lane>::value(lane, kvStart), shape);
            const Value keyPos = e.map(addIdxGraph, {kvStartVal, e.positions(at, shape)}, shape);
            const Value excluded = e.map(excludedGraph, {queryRow, keyPos}, shape);
            const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
            if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
            const ExprRawInputs maskedRaw{DataType::UNKNOWN, DataType::BOOL};
            return e.map(g.masked, {score, excluded}, shape, &maskedRaw);
          };
          const kernel_templates::StreamElements<Lane> tileScoreSource =
              [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
                return std::vector<Value>{tileScoreAt(at, shape)};
              };
          const Value tileMax = e.reshape(
              kernel_templates::runStreamedPassSlots(e, maxPass, {slot0Map}, tileGeom, order, T, /*numStreams=*/1,
                                                     &tileScoreSource)
                  .front(),
              {});
          std::vector<uint8_t> frameBool;
          const std::vector<Value> frameOut = e.mapAll(frameGraph, {cur.at(0), cur.at(1), tileMax}, {}, frameBool);
          const Value newMax = frameOut.at(0);
          const Value rescaledMass = frameOut.at(1);
          const Value newMaxLane = e.broadcast(newMax, tileGeom.shape);
          const kernel_templates::StreamElements<Lane> tileWeightSource =
              [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
                return std::vector<Value>{e.map(g.weight, {tileScoreAt(at, shape), newMaxLane}, shape)};
              };
          const Value tileMass = e.reshape(
              kernel_templates::runStreamedPassSlots(e, sumPass, {slot0Map}, tileGeom, order, T, /*numStreams=*/1,
                                                     &tileWeightSource)
                  .front(),
              {});
          std::vector<uint8_t> blendBool;
          const std::vector<Value> blendOut = e.mapAll(blendGraph, {rescaledMass, tileMass, tileMax}, {}, blendBool);
          const Value newMass = blendOut.at(0);
          const Value tileOldWeight = blendOut.at(1);
          const Value tileInvLNew = blendOut.at(2);
          std::vector<Value> tileAcc(static_cast<size_t>(count), e.fill({}, 0.0));
          tileAcc = e.loop(tileLen, std::move(tileAcc), [&](const std::vector<Value>& inner, const Value& round) {
            const Index key = io.add(kvStart, LaneIndexBridge<Lane>::index(lane, round));
            const KeyAddress address = addressOf(key);
            const Value score = maskedScoreAt(key, address);
            const Value weight = e.map(g.weight, {score, newMax}, {});
            const Value scaledWeight = e.map(g.product, {weight, tileInvLNew}, {});
            std::vector<Value> next(inner.size());
            for (LongType t = 0; t < count; ++t) {
              const Index feature = t == 0 ? tileBase : io.add(tileBase, io.constant(t));
              const Value v = keyedRead(operands.value, operands.pastValue, DV, address, feature);
              next[static_cast<size_t>(t)] = e.map(g.dotStep, {scaledWeight, v, inner[static_cast<size_t>(t)]}, {});
            }
            return next;
          });
          std::vector<Value> nextState;
          nextState.reserve(cur.size());
          nextState.push_back(newMax);
          nextState.push_back(newMass);
          for (LongType t = 0; t < count; ++t) {
            nextState.push_back(
                e.map(g.dotStep, {cur[static_cast<size_t>(2 + t)], tileOldWeight, tileAcc[static_cast<size_t>(t)]}, {}));
          }
          return nextState;
        };
        std::vector<Value> state;
        state.reserve(static_cast<size_t>(2 + count));
        state.push_back(e.fill({}, -std::numeric_limits<double>::infinity()));
        state.push_back(e.fill({}, 0.0));
        for (LongType t = 0; t < count; ++t) state.push_back(e.fill({}, 0.0));
        const LongType fullKvTiles = c.seqK / kAttentionDeviceDecodeTileKV;
        const LongType remKv = c.seqK % kAttentionDeviceDecodeTileKV;
        if (fullKvTiles == 1) {
          state = runKvTile(io.constant(0), kAttentionDeviceDecodeTileKV, state);
        } else if (fullKvTiles > 1) {
          state = e.loop(fullKvTiles, std::move(state), [&](const std::vector<Value>& cur, const Value& kvRound) {
            const Index kvStart =
                io.multiply(LaneIndexBridge<Lane>::index(lane, kvRound), io.constant(kAttentionDeviceDecodeTileKV));
            return runKvTile(kvStart, kAttentionDeviceDecodeTileKV, cur);
          });
        }
        if (remKv > 0) {
          state = runKvTile(io.constant(fullKvTiles * kAttentionDeviceDecodeTileKV), remKv, state);
        }
        row_dispatch::storeMemberRegion(stage, io, [&]() {
          for (LongType t = 0; t < count; ++t) {
            const Index feature = t == 0 ? tileBase : io.add(tileBase, io.constant(t));
            io.write(operands.output,
                     attentionBshdIndices(io, operands.queryRank, c.qHeads, DV, posBatch, posRow, posHead,
                                          feature, c.channelFirst),
                     e.narrow(applyQueryMask(state[static_cast<size_t>(2 + t)]), T));
          }
        }, {});
      };
      constexpr LongType kSeqTile = 16;
      const LongType fullTiles = DV / kSeqTile;
      const LongType rem = DV % kSeqTile;
      if (fullTiles == 1) {
        emitTiledSeqTile(io.constant(0), kSeqTile);
      } else if (fullTiles > 1) {
        e.loop(fullTiles, {}, [&](const std::vector<Value>&, const Value& tileRound) {
          const Index tileBase = io.multiply(LaneIndexBridge<Lane>::index(lane, tileRound), io.constant(kSeqTile));
          emitTiledSeqTile(tileBase, kSeqTile);
          return std::vector<Value>{};
        });
      }
      if (rem > 0) emitTiledSeqTile(io.constant(fullTiles * kSeqTile), rem);
      if (epilogue) row_dispatch::storeMemberRegion(stage, io, []() {}, epilogue);
      const RouteVerdict restoreDevice = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
      if (!restoreDevice.empty()) THROW_EXCEPTION(restoreDevice.c_str());
      return;
    }
    const std::vector<Value> massResults = kernel_templates::runStreamedPasses(
        e, attentionDeviceMassPasses(), geometry, order, T, /*numStreams=*/1, &massSource);
    const Value finalMax = e.reshape(massResults.at(0), {});
    const Value mass = e.reshape(massResults.at(1), {});
    const Value invMass = e.map(g.inverseMass, {mass}, {});
    // Phase 2 (CUDA): tile features into kSeqTile-wide register groups walked by a
    // runtime LOOP so emitted IR and live SSA iter_args stay O(1) in valueDim
    // (avoiding 44k-register PTX explosions at DV=256) while keeping each
    // feature's sequential P@V accumulation order bit-identical to native.
    auto emitSeqTile = [&](const Index& tileBase, LongType count) {
      std::vector<Value> pvAcc(static_cast<size_t>(count), e.fill({}, 0.0));
      pvAcc = e.loop(c.seqK, std::move(pvAcc), [&](const std::vector<Value>& state, const Value& round) {
        const Index key = LaneIndexBridge<Lane>::index(lane, round);
        const KeyAddress address = addressOf(key);
        const Value score = maskedScoreAt(key, address);
        const Value weight = e.map(g.weight, {score, finalMax}, {});
        const Value scaledWeight = e.map(g.product, {weight, invMass}, {});
        std::vector<Value> next(state.size());
        for (LongType t = 0; t < count; ++t) {
          const Index feature = t == 0 ? tileBase : io.add(tileBase, io.constant(t));
          const Value v = keyedRead(operands.value, operands.pastValue, DV, address, feature);
          next[static_cast<size_t>(t)] = e.map(g.dotStep, {scaledWeight, v, state[static_cast<size_t>(t)]}, {});
        }
        return next;
      });
      for (LongType t = 0; t < count; ++t) {
        const Index feature = t == 0 ? tileBase : io.add(tileBase, io.constant(t));
        io.write(operands.output,
                 attentionBshdIndices(io, operands.queryRank, c.qHeads, DV, posBatch, posRow, posHead,
                                      feature, c.channelFirst),
                 e.narrow(applyQueryMask(pvAcc[static_cast<size_t>(t)]), T));
      }
    };
    row_dispatch::storeMemberRegion(stage, io, [&]() {
      constexpr LongType kSeqTile = 16;
      const LongType fullTiles = DV / kSeqTile;
      const LongType rem = DV % kSeqTile;
      if (fullTiles == 1) {
        emitSeqTile(io.constant(0), kSeqTile);
      } else if (fullTiles > 1) {
        e.loop(fullTiles, {}, [&](const std::vector<Value>&, const Value& tileRound) {
          const Index tileBase = io.multiply(LaneIndexBridge<Lane>::index(lane, tileRound), io.constant(kSeqTile));
          emitSeqTile(tileBase, kSeqTile);
          return std::vector<Value>{};
        });
      }
      if (rem > 0) emitSeqTile(io.constant(fullTiles * kSeqTile), rem);
    }, epilogue);
    const RouteVerdict restoreDevice = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    if (!restoreDevice.empty()) THROW_EXCEPTION(restoreDevice.c_str());
    return;
#endif
  }
  const LongType tileWidth = std::max<LongType>(1, attentionDeviceFeatureTileWidth(d, order, T));
  std::vector<Value> outputs(static_cast<size_t>(DV));
  // One walk per feature tile (attentionDeviceWalks: one walk whenever the
  // register file holds DV + 2 accumulators); the score, max and mass are
  // computed once per key and shared by every accumulator of the walk.
  for (LongType tileStart = 0; tileStart < DV; tileStart += tileWidth) {
    const LongType tileFeatures = std::min(tileWidth, DV - tileStart);
    lane.bindStream(0, [&](Index at, char) -> Value {
      const Index key = row_dispatch::clampBelow(at, c.seqK, io);
      return scoreAt(key, addressOf(key));
    });
    for (LongType t = 0; t < tileFeatures; ++t) {
      const LongType feature = tileStart + t;
      lane.bindStream(static_cast<int>(1 + t), [&, feature](Index at, char) -> Value {
        const Index key = row_dispatch::clampBelow(at, c.seqK, io);
        return keyedRead(operands.value, operands.pastValue, DV, addressOf(key), io.constant(feature));
      });
    }
    const kernel_templates::StreamElements<Lane> source =
        [&, tileFeatures](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
          std::vector<Value> values{scoreTile(at, shape)};
          for (LongType t = 0; t < tileFeatures; ++t) values.push_back(e.chunk(at, shape, static_cast<int>(1 + t)));
          return values;
        };
    const ReducePass pass = attentionDevicePass(tileFeatures, normalized);
    std::vector<ExprGraph> finalizes;
    finalizes.reserve(static_cast<size_t>(tileFeatures));
    for (LongType t = 0; t < tileFeatures; ++t) finalizes.push_back(attentionDeviceFinalize(t, normalized));
    const std::vector<Value> results = kernel_templates::runStreamedPassSlots(
        e, pass, finalizes, geometry, order, T, static_cast<int>(1 + tileFeatures), &source);
    for (LongType t = 0; t < tileFeatures; ++t)
      outputs[static_cast<size_t>(tileStart + t)] =
          e.narrow(applyQueryMask(e.reshape(results[static_cast<size_t>(t)], {})), T);
  }
  row_dispatch::storeMemberRegion(stage, io, [&]() {
    for (LongType f = 0; f < DV; ++f)
      io.write(operands.output,
              attentionRowCoordinates(io, operands.queryRank, DV, posBatch, posRow, posHead, f, c.channelFirst),
              outputs[static_cast<size_t>(f)]);
  }, epilogue);
  const RouteVerdict restoreDevice = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!restoreDevice.empty()) THROW_EXCEPTION(restoreDevice.c_str());
}

// Admits `graphs` in the INT64 index region (attentionIndexRegionTypes(ambient)) -- the region
// every emission of the key-exclusion / cache-write index / cache-write bound graphs binds -- and
// restores `ambient` before returning, so the caller's following admissions run at the stage's own
// types again. Each entry is {graph, inputs, predicate}. The first decline wins; a failed restore
// is reported only when nothing declined. ONE walk for every admission of those graphs.
struct IndexRegionGraph {
  ExprGraph graph;
  int inputs;
  bool predicate;
};
template <typename Lane>
RouteVerdict admitGraphsInIndexRegion(Lane& lane, const KernelLane<Lane>& tables, const LaneTypes& ambient,
                                      const std::vector<IndexRegionGraph>& graphs) {
  RouteVerdict why = bindLaneTypes(lane, attentionIndexRegionTypes(ambient));
  for (size_t i = 0; why.empty() && i < graphs.size(); ++i)
    why = kernel_templates::admitGraph(lane, tables.exprs, graphs[i].graph, graphs[i].inputs, graphs[i].predicate);
  const RouteVerdict restored = bindLaneTypes(lane, ambient);
  return why.empty() ? restored : why;
}

// Admission for the aux KernelStage(s) AttentionStageHooks.cpp's
// appendAttentionAuxStages adds beside the primary row program (familyStages'
// part == 1 / 2 / 3 / 4, AttentionContract::presentKeySlot/presentValueSlot):
// one invocation per (batch, kvHead, key position) row (KernelStage.lanes ==
// 0, "rows positions"), no ExprGraph arithmetic and no runtime LOOP -- its
// feature loop unrolls at emission time the same way emitHostRows' own
// per-feature query/output loops do. The dispatchers below run this check on
// every lane regardless of the primary stage's own fold order.
template <typename Lane>
RouteVerdict admitAttentionAuxStage(Lane&, const KernelLane<Lane>& tables, const RowDispatch&,
                                   const KernelStage&) {
  return kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW});
}

// Admission for the attentionScores/attentionLogits aux KernelStage (stage.part ==
// kAttentionScoresLogitsPart, AttentionContract::scoresSlot/logitsSlot): one invocation per
// (batch, query, qHead) row (attentionQueryPosition's launch order, general seqQ) running a
// runtime LOOP over the full key range (unlike admitAttentionAuxStage's unrolled feature loop),
// so this checks exactly the graphs emitAttentionScoresRows maps: every attentionHostRowGraphs
// graph the primary fold itself admits (dot/join/scale/bias/max/weight/mass/inverse-mass), plus
// the probability product and, ONLY when the row is bounded (`c.causal || c.window > 0`, the
// same `bounded` emitAttentionScoresRows' maskedLogitAt tests before it maps g.masked at all), the
// masked score and its attentionKeyExcludedGraph predicate in the INT64 index region
// (attentionIndexRegionTypes, admitGraphsInIndexRegion -- the region emission binds). An
// unbounded row never builds g.masked, so admission must not ask it.
template <typename Lane>
RouteVerdict admitAttentionScoresStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch,
                                      const KernelStage& stage) {
  RouteVerdict why = kernel_templates::requireTokens(
      tables.tensors, {TensorOp::LOOP, TensorOp::FILL, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::BROADCAST});
  if (!why.empty()) return why;
  const AttentionContract& c = dispatch.attention;
  const AttentionHostRowGraphs g = attentionHostRowGraphs(c);
  const std::pair<const char*, std::pair<const ExprGraph*, int>> graphs[] = {
      {"dot step", {&g.dotStep, 3}},         {"dot join", {&g.dotJoin, g.dotLanes}},
      {"scaled dot", {&g.scaled, 1}},        {"bias", {&g.biased, 2}},
      {"row max", {&g.rowMax, 2}},           {"weight", {&g.weight, 2}},
      {"mass", {&g.massStep, 2}},            {"inverse mass", {&g.inverseMass, 1}},
      {"probability", {&g.product, 2}},      {"masked", {&g.masked, 2}}};
  const bool bounded = c.causal || c.window > 0 || c.gguf;
  for (const auto& graph : graphs) {
    if (graph.second.first == &g.biased && !c.hasBias && c.valueMaskSrc < 0) continue;
    if (graph.second.first == &g.masked && !bounded) continue;
    why = kernel_templates::admitGraph(lane, tables.exprs, *graph.second.first, graph.second.second);
    if (!why.empty()) return std::string("attention scores/logits ") + graph.first + ": " + why;
  }
  if (c.valueMaskSrc >= 0) {
    why = kernel_templates::admitGraph(lane, tables.exprs, attentionValueMaskExclusionGraph(), 1);
    if (!why.empty()) return "attention scores/logits value mask: " + why;
  }
  if (bounded) {
    why = admitGraphsInIndexRegion(lane, tables, dispatchLaneTypes(dispatch, stage),
                                   {{attentionKeyExcludedGraph(c), 2, true}});
    if (!why.empty()) return "attention scores/logits key exclusion: " + why;
  }
  return "";
}

// Writes AttentionContract::presentKeySlot (stage.part == 1 or 3) or
// presentValueSlot (stage.part == 2 or 4). Parts 1/2 copy the current K/V
// rows the primary stage already reads (c.kSrc / c.vSrc, the fold's rank-3
// packed [B, S, kvH * D] operand) into present K/V rows [pastSeq, seqK),
// permuted into the op's declared [B, kvH, S, D] (BHSD) present-output
// layout (onnx_multi_head_attention.cpp:349-368's "no past" branch, and
// :262-311's concat branch for its current-K/V half); pastSeq == 0 outside
// dualBuffer, so this is the whole present K/V there. Parts 3/4 (dualBuffer
// only, AttentionContract::dualBuffer) copy present K/V rows [0, pastSeq)
// verbatim from pastKSrc/pastVSrc, which are already [B, kvH, pastSeq, D]
// (BHSD) -- the same layout as the output, so no permutation, just a plain
// row copy (onnx_multi_head_attention.cpp:262-297's concat branch for its
// past-K/V half). Dedicated stages, not stores inside
// emitHostRows/emitDeviceBlockRows: these writes do not depend on the query
// row/head those walk, so sharing their per-query-row loop would repeat the
// whole copy once per query row instead of once over its own (batch,
// kvHead, key position) space.
template <typename Lane>
void emitAttentionAuxRows(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
                          DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Index = decltype(io.row());
  const AttentionContract& c = d.attention;
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const RouteVerdict bound = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
  const bool wantKey = (stage.part == 1 || stage.part == 3) && c.presentKeySlot >= 0;
  const bool wantValue = (stage.part == 2 || stage.part == 4) && c.presentValueSlot >= 0;
  if (!wantKey && !wantValue)
    THROW_EXCEPTION("RowDispatch: the attention aux stage reached a part this contract does not produce");
  const bool isPast = stage.part == 3 || stage.part == 4;
  const int outSlot = wantKey ? c.presentKeySlot : c.presentValueSlot;
  const int srcSlot = isPast ? (wantKey ? c.pastKSrc : c.pastVSrc) : (wantKey ? c.kSrc : c.vSrc);
  const LongType D = wantKey ? c.headDim : c.valueDim;
  const int output = dispatchOutputOf(d, outSlot);
  const int input = dispatchInputOf(d, srcSlot);
  if (output < 0 || input < 0)
    THROW_EXCEPTION("RowDispatch: the attention aux stage resolves no dispatch operand for its present K/V slot");
  const DataType T = d.storage;
  // Past stages: rows = batch * kvHeads * pastSeq over pastKSrc/pastVSrc's
  // own [B, kvH, S, D] layout. Current stages: rows = batch * kvHeads *
  // curSeq over kSrc/vSrc's packed [B, S, kvH * D] layout, shifted by
  // pastSeq when writing into present K/V (appendAttentionAuxStages).
  // Decomposed the same low-to-high way emitHostRows decomposes its own
  // (batch, head) row.
  const LongType rowsSeq = isPast ? c.pastSeq : c.curSeq;
  const Index pos = io.row();
  const Index feature = io.remainder(pos, io.constant(D));
  const Index row = io.divide(pos, io.constant(D));
  const Index seq = io.remainder(row, io.constant(rowsSeq));
  const Index kvHead = io.remainder(io.divide(row, io.constant(rowsSeq)), io.constant(c.kvHeads));
  const Index batch = io.divide(row, io.constant(rowsSeq * c.kvHeads));
  const Index outSeq = isPast ? seq : io.add(io.constant(c.pastSeq), seq);
  row_dispatch::storeMemberRegion(stage, io, [&]() {
    const std::vector<Index> from = isPast
        ? std::vector<Index>{batch, kvHead, seq, feature}
        : std::vector<Index>{batch, seq, io.add(io.multiply(kvHead, io.constant(D)), feature)};
    const std::vector<Index> to = {batch, kvHead, outSeq, feature};
    io.write(output, to, e.narrow(e.widen(io.read(input, from), T), T));
  }, epilogue);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
}

// Admission for the dot_product_attention_v2 in-place KV-cache write aux KernelStage(s)
// appendAttentionAuxStages inserts before the primary stage when AttentionContract::gguf
// (stage.part == kAttentionCacheWriteKeyPart/kAttentionCacheWriteValuePart): one invocation per
// (batch, kvHead, current-seq position) row, the SAME geometry admitAttentionAuxStage's
// present-K/V copy walks, plus the dynamic destination row/bound-predicate read through
// attentionCacheWriteIndexGraph/attentionCacheWriteBoundGraph (both read cachePosSrc fresh
// through ExprOp::INPUT_GATHER, exactly as KvCacheStageHooks.h's kv_scatter_dynamic family reads
// its own per-call position), the value select through attentionCacheWriteSelectGraph, and the
// in-place write back into the aliased key/value cache INPUT -- gated on
// LaneInputWrite<Lane>::available, the same gate KvCacheStageHooks.h's requireInputWrite applies
// before kv_scatter_dynamic's own writeInputTarget.
template <typename Lane>
RouteVerdict admitAttentionCacheWriteStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch,
                                          const KernelStage& stage) {
  if constexpr (!LaneInputWrite<Lane>::available) {
    return std::string(tables.tensors.laneName()) +
           ": the in-place KV-cache write has no in-place-written-input write primitive on this lane";
  }
  RouteVerdict why = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW});
  if (!why.empty()) return why;
  const AttentionContract& c = dispatch.attention;
  // emitAttentionCacheWriteRows evaluates the index and bound graphs in the INT64 index region
  // (attentionIndexRegionTypes) and only the per-feature select at the stage's own types, so the
  // first two are asked in that region (one decline text per graph, as before).
  const LaneTypes ambient = dispatchLaneTypes(dispatch, stage);
  if (c.curSeq > 0) {
    why = admitGraphsInIndexRegion(lane, tables, ambient, {{attentionCacheWriteIndexGraph(c), 1, false}});
    if (!why.empty()) return "attention cache write index: " + why;
    why = admitGraphsInIndexRegion(lane, tables, ambient, {{attentionCacheWriteBoundGraph(c), 1, true}});
    if (!why.empty()) return "attention cache write bound: " + why;
    why = kernel_templates::admitGraph(lane, tables.exprs, attentionCacheWriteSelectGraph(c), 3);
    if (!why.empty()) return "attention cache write select: " + why;
  }
  // A dispatch that claims the kernel status record (a device-memory lane: describeAttentionFamily)
  // records the refused window from its key stage (emitAttentionCacheWriteRows).
  if (dispatch.kernelStatusCode != 0 && stage.part == kAttentionCacheWriteKeyPart) {
    if constexpr (!LaneKernelStatus<Lane>::available) {
      return std::string(tables.tensors.laneName()) +
             ": the in-place KV-cache window refusal claims the kernel status record, which this lane cannot "
             "(KERNEL_STATUS_GAP)";
    } else {
      why = admitGraphsInIndexRegion(lane, tables, ambient,
                                     {{attentionCacheWindowRefusedGraph(c), 1, true},
                                      {attentionCacheWindowStartGraph(c), 1, false}});
      if (!why.empty()) return "attention cache window refusal: " + why;
    }
  }
  return "";
}

// The refused window's claim (attentionCacheWindowRefusedGraph): `claim` holds (refused, start,
// maxStart). Only a device-memory lane's dispatch claims the record (dispatchRecordsKernelStatus), and
// every DEVICE lane implements the statement (the catalog gate's KERNEL_STATUS_GAP); admission
// declines first otherwise, so reaching the throw is a registration defect.
template <typename Lane>
void recordAttentionCacheWindowRefusal(const kernel_templates::Emitter<Lane>& e, int32_t code,
                                       const std::vector<typename Lane::Value>& claim) {
  if constexpr (LaneKernelStatus<Lane>::available) {
    if (e.enter) e.enter();
    e.lane.recordKernelStatus(claim.at(0), code, claim.at(1), claim.at(2));
  } else {
    THROW_EXCEPTION("attention cache write: a lane without recordKernelStatus reached a window refusal on device "
                    "memory (KERNEL_STATUS_GAP)");
  }
}

// Writes AttentionContract::keyCacheSrc/valueCacheSrc (dot_product_attention_v2's in-place KV
// cache, stage.part == kAttentionCacheWriteKeyPart/kAttentionCacheWriteValuePart) from the SAME
// (batch, kvHead, current-seq position) row space admitAttentionAuxStage's present-K/V copy
// walks (curRows == c.batch * c.kvHeads * c.curSeq, appendAttentionAuxStages), inserted before
// the primary stage because native writes the cache before attending over it (kvInPlaceWriteBSHD_,
// kv_scatter.cpp:332-379, called at dot_product_attention_v2.cpp:333-334 before :337-341's
// keys=keyCache/values=valueCache read). The destination row and the in-range predicate are both
// read fresh through cachePosSrc (ExprOp::INPUT_GATHER, never baked: pos is a genuinely
// decode-step-dynamic device value, ADR-0089/0106) by attentionCacheWriteIndexGraph/
// attentionCacheWriteBoundGraph, evaluated under the SAME INT64 lane type bind
// emitDeviceBlockRows' own maskedLogitAt applies around its excludedGraph evaluation; the
// predicate then crosses into the ambient compute type as attentionCacheWriteSelectGraph's own
// raw-bool input (the same handoff g.masked's `excluded` input uses) to choose, per feature,
// between the new K/V value and the cache's own existing value at the clamped (always in-range)
// address attentionCacheWriteIndexGraph computes -- kvInPlaceWriteBSHD_'s
// `dstSeq < 0 || dstSeq >= cacheMaxSeqLen` skip, reproduced as a no-op write (the existing value)
// instead of an address-level branch. The write goes through the in-place-written-INPUT path
// (DispatchIO::writeInput), never a declared output.
template <typename Lane>
void emitAttentionCacheWriteRows(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                 const KernelStage& stage, DispatchIO<Lane>& io,
                                 const std::function<void()>& epilogue) {
  using Index = decltype(io.row());
  using Value = typename Lane::Value;
  const AttentionContract& c = d.attention;
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const RouteVerdict bound = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
  const bool wantKey = stage.part == kAttentionCacheWriteKeyPart;
  const bool wantValue = stage.part == kAttentionCacheWriteValuePart;
  if (!wantKey && !wantValue)
    THROW_EXCEPTION("RowDispatch: the attention cache-write stage reached a part this contract does not produce");
  if (c.curSeq == 0) {
    // Empty current KV window: no cache elements to copy, only record a window refusal if claimed.
    const LaneTypes ambientTypes = dispatchLaneTypes(d, stage);
    const LaneTypes indexTypes = attentionIndexRegionTypes(ambientTypes);
    std::vector<Value> windowClaim;
    if (wantKey && d.kernelStatusCode != 0) {
      const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
      if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
      const Value seqValue = LaneIndexBridge<Lane>::value(lane, io.constant(0));
      windowClaim.push_back(e.map(attentionCacheWindowRefusedGraph(c), {seqValue}, {}));
      windowClaim.push_back(e.map(attentionCacheWindowStartGraph(c), {seqValue}, {}));
      windowClaim.push_back(LaneIndexBridge<Lane>::value(lane, io.constant(c.cacheMaxSeq)));
      const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
      if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
    }
    row_dispatch::storeMemberRegion(stage, io, [&]() {
      if (!windowClaim.empty()) recordAttentionCacheWindowRefusal<Lane>(e, d.kernelStatusCode, windowClaim);
    }, epilogue);
    const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
    if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
    return;
  }
  const int cache = dispatchInputOf(d, wantKey ? c.keyCacheSrc : c.valueCacheSrc);
  const int newKv = dispatchInputOf(d, wantKey ? c.kSrc : c.vSrc);
  const LongType D = wantKey ? c.headDim : c.valueDim;
  if (cache < 0 || newKv < 0)
    THROW_EXCEPTION("RowDispatch: the attention cache-write stage resolves no dispatch operand for its cache slot");
  const DataType T = d.storage;
  // The new K/V operand's own real rank -- rank 4 [B, S, kvH, D] or packed rank 3
  // [B, S, kvH * D], the same ambiguity attentionRowCoordinates already resolves for
  // emitHostRows/emitDeviceBlockRows' own key/value reads (AttentionContract.cpp's gguf branch
  // accepts either). The cache itself is always rank 4 [B, cacheMaxSeq, kvH, D]
  // (AttentionContract.cpp's own kc.size() != 4 reject), so cacheAt below needs no such check.
  const int newKvRank = static_cast<int>(d.slot.inputs.at(static_cast<size_t>(newKv)).shape.size());
  // The SAME (seq, kvHead, batch) decomposition as emitAttentionAuxRows' own current-K/V stage,
  // over c.curSeq rows.
  const LongType rowsSeq = c.curSeq;
  const Index pos = io.row();
  const Index feature = io.remainder(pos, io.constant(D));
  const Index row = io.divide(pos, io.constant(D));
  const Index seq = io.remainder(row, io.constant(rowsSeq));
  const Index kvHead = io.remainder(io.divide(row, io.constant(rowsSeq)), io.constant(c.kvHeads));
  const Index batch = io.divide(row, io.constant(rowsSeq * c.kvHeads));
  const LaneTypes ambientTypes = dispatchLaneTypes(d, stage);
  const LaneTypes indexTypes = attentionIndexRegionTypes(ambientTypes);
  const ExprGraph indexGraph =attentionCacheWriteIndexGraph(c);
  const ExprGraph boundGraph = attentionCacheWriteBoundGraph(c);
  const ExprGraph selectGraph = attentionCacheWriteSelectGraph(c);
  const ExprRawInputs selectRaw{DataType::UNKNOWN, DataType::UNKNOWN, DataType::BOOL};
  // dstSeq/inBounds are both pure INT64-domain (same region attentionKeyExcludedGraph's doc
  // comment states), computed once per element while bound to indexTypes;
  // inBounds crosses into the ambient-type select below as a raw input.
  const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
  if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
  const Value seqValue = LaneIndexBridge<Lane>::value(lane, seq);
  const Value dstSeqValue = e.map(indexGraph, {seqValue}, {});
  const Value inBoundsValue = e.map(boundGraph, {seqValue}, {});
  const Index dstSeq = LaneIndexBridge<Lane>::index(lane, dstSeqValue);
  // The key stage of a dispatch claiming the record reports a refused window as native's writer does:
  // (refused, start, maxStart = cacheMaxSeq - curSeq), in the same index region.
  std::vector<Value> windowClaim;
  if (wantKey && d.kernelStatusCode != 0) {
    windowClaim.push_back(e.map(attentionCacheWindowRefusedGraph(c), {seqValue}, {}));
    windowClaim.push_back(e.map(attentionCacheWindowStartGraph(c), {seqValue}, {}));
    windowClaim.push_back(LaneIndexBridge<Lane>::value(lane, io.constant(c.cacheMaxSeq - c.curSeq)));
  }
  const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
  if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
  row_dispatch::storeMemberRegion(stage, io, [&]() {
    if (!windowClaim.empty()) recordAttentionCacheWindowRefusal<Lane>(e, d.kernelStatusCode, windowClaim);
    const std::vector<Index> newFrom =
        attentionBshdIndices(io, newKvRank, c.kvHeads, D, batch, seq, kvHead, feature, c.channelFirst);
    // The in-place cache is BHSD [B, kvH, C, F] for onnx_multi_head_attention (c.cacheBhsd),
    // BSHD [B, C, kvH, F] for rank-4 caches, or [B, C, F] for rank-3 single-head caches.
    const int cacheRank = static_cast<int>(d.slot.inputs.at(static_cast<size_t>(cache)).shape.size());
    const std::vector<Index> cacheAt =
        c.cacheBhsd ? std::vector<Index>{batch, kvHead, dstSeq, feature}
                    : (cacheRank == 3 ? std::vector<Index>{batch, dstSeq, feature}
                                      : std::vector<Index>{batch, dstSeq, kvHead, feature});
    const DataType newKvType = d.slot.inputs.at(static_cast<size_t>(newKv)).type;
    const DataType cacheType = d.slot.inputs.at(static_cast<size_t>(cache)).type;
    const Value newValue = e.widen(io.read(newKv, newFrom), newKvType);
    const Value existingValue = e.widen(io.read(cache, cacheAt), cacheType);
    const Value selected = e.map(selectGraph, {newValue, existingValue, inBoundsValue}, {}, &selectRaw);
    if constexpr (LaneInputWrite<Lane>::available) io.writeInput(cache, cacheAt, e.narrow(selected, cacheType));
  }, epilogue);
  const RouteVerdict restore = bindLaneTypes(lane, dispatchLaneTypes(d, stage));
  if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
}

// Writes AttentionContract::scoresSlot (attentionScores, dot_product_attention_v2 output 1)
// and/or logitsSlot (attentionLogits, output 2) from one dedicated KernelStage (stage.part ==
// kAttentionScoresLogitsPart) beside the primary row program: one invocation per (batch, query,
// qHead) row (appendAttentionAuxStages' batch*seqQ*qHeads rows, attentionQueryPosition's launch
// order) -- the SAME decomposition emitDeviceBlockRows' own position uses, so this stage runs on
// a device-cooperative row admitting a multi-row query exactly as it runs on a HOST_CHUNKS row
// (where attentionHostRowRejection's seqQ == 1 restriction on the host row kernel collapses
// attentionQueryPosition's query-row component to a constant zero, matching emitHostRows' own
// geometry). Both admitAttentionScoresStage and this function run on every lane that admits the
// primary attention stage (host or device-cooperative); a split past/current KV buffer
// (dualBuffer) is an ONNX row, whose aux outputs are present K/V and never scores/logits
// (AttentionContract.cpp's mutually exclusive onnxPresentKvProducible / v2ScoresLogitsProducible),
// so it never reaches this stage; only an active in-place KV cache (gguf) still declines both
// outputs on every lane (attentionDeviceRowRejection/attentionHostRowRejection's own, unrelated
// declines).
//
// Unlike emitHostRows' own two-pass fold (attentionHostKeySegments narrows the walk to the
// causal/window-visible key range, so masking never runs there), this stage must write a value
// at EVERY key position of [0, seqK): attentionLogits' excluded positions are a literal -inf,
// never omitted (dot_product_attention_v2.cpp's own forwardMasked contract, FlashAttentionHelper
// .h:225-233). It therefore walks the full key range computing the masked score
// emitDeviceBlockRows' own scoreTile already evaluates (attentionHostRowGraphs' dotStep/dotJoin/
// scaled/biased, masked by g.masked + attentionKeyExcludedGraph), then folds rowMax/mass over
// that SAME masked score exactly like emitHostRows' own pass 1/2 fold over the narrowed range --
// a masked key contributes -inf to the max (max(running, -inf) == running, a no-op) and exactly
// 0 to the mass (softmaxWeight's own masked-score guarantee), so folding the full range with
// masking produces bit-identical max/mass to emitHostRows' own narrowed fold. A final third pass
// (only when scoresSlot is requested) re-derives each key's weight against the row's final max
// and writes weight * inverseMass(mass) -- exp(logit - rowMax) / mass, the post-softmax
// probability -- never the numerator/outputScale binary-scaled frame the primary P@V
// accumulator uses (that frame exists only to keep the P@V dot product's partial sums in range;
// attentionScores has no such accumulator to protect).
template <typename Lane>
void emitAttentionScoresRows(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                             const KernelStage& stage, DispatchIO<Lane>& io,
                             const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Index = decltype(io.row());
  const AttentionContract& c = d.attention;
  if (c.scoresSlot < 0 && c.logitsSlot < 0)
    THROW_EXCEPTION("RowDispatch: the attention scores/logits aux stage reached a contract that produces neither");
  const AttentionHostRowOperands operands = attentionHostRowOperands(d);
  if (!operands.ok()) {
    const std::string message = "RowDispatch: " + operands.reason;
    THROW_EXCEPTION(message.c_str());
  }
  const AttentionHostRowGraphs g = attentionHostRowGraphs(c);
  const ExprGraph excludedGraph = attentionKeyExcludedGraph(c);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const LaneTypes ambientTypes = dispatchLaneTypes(d, stage);
  const RouteVerdict bound = bindLaneTypes(lane, ambientTypes);
  if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
  const DataType T = operands.type;
  const LongType D = c.headDim;
  const bool bounded = c.causal || c.window > 0 || c.gguf;

  // (batch, query, query-head) launch order -- the SAME decomposition emitDeviceBlockRows' own
  // position uses, not emitHostRows' (batch, head)-only one: this stage's rows span batch*seqQ*
  // qHeads (appendAttentionAuxStages), so a device-admitted multi-row query decomposes its own
  // query time position here instead of assuming seqQ == 1 the way the host-only row kernel does.
  const AttentionQueryPosition<Index> position = attentionQueryPosition(io, io.row(), c.qHeads, c.kvHeads, c.seqQ);
  const Index posBatch = position.batch;
  const Index posRow = position.row;
  const Index posHead = position.head;
  const Index posKvHead = position.kvHead;
  auto read = [&](int input, const std::vector<Index>& coords) {
    const DataType inType = d.slot.inputs.at(static_cast<size_t>(input)).type;
    const Value val = e.widen(io.read(input, coords), inType);
    return inType == T ? val : e.widen(e.narrow(val, T), T);
  };
  // The bias is read in its own native-float storage and widened straight to the compute type, the
  // same B -> accumulator conversion native's <T, B> attention kernels apply (FlashAttentionHelper):
  // a FLOAT bias beside HALF q/k/v is never rounded through the query dtype.
  auto readBias = [&](const std::vector<Index>& coords) {
    return e.widen(io.read(operands.bias, coords), d.slot.inputs.at(static_cast<size_t>(operands.bias)).type);
  };

  // Every size-1 bias axis broadcasts, the query-row and key axes included -- emitDeviceBlockRows' own
  // biasCoordinates, not emitHostRows' (whose query row is always zero so it never needs axis(2,
  // ...)/axis(1, ...) over the row).
  auto biasCoordinates = [&](const Index& key) -> std::vector<Index> {
    const auto& shape = c.biasShape;
    const Index zero = io.constant(0);
    const bool biasTransposed = c.seqQ != c.seqK && shape.size() >= 2 &&
                                shape[shape.size() - 2] == c.seqK && shape.back() == c.seqQ;
    auto axis = [&](size_t a, const Index& v) { return shape[a] == 1 ? zero : v; };
    const Index rowCoord = biasTransposed ? key : posRow;
    const Index colCoord = biasTransposed ? posRow : key;
    const Index column = axis(shape.size() - 1, colCoord);
    if (shape.size() == 4) return {axis(0, posBatch), axis(1, posHead), axis(2, rowCoord), column};
    if (shape.size() == 3) return {axis(0, posBatch), axis(1, rowCoord), column};
    if (shape.size() == 2) return {axis(0, rowCoord), column};
    return {column};
  };

  const LaneTypes indexTypes = attentionIndexRegionTypes(ambientTypes);
  const int valueMaskInput = c.valueMaskSrc >= 0 ? dispatchInputOf(d, c.valueMaskSrc) : -1;
  if (c.valueMaskSrc >= 0 && valueMaskInput < 0)
    THROW_EXCEPTION("RowDispatch: attention scores/logits value mask is not one of the slot's own operands");
  const ExprGraph valueMaskExclusion = attentionValueMaskExclusionGraph();
  auto valueMaskCoordinates = [&](const Index& key) -> std::vector<Index> {
    const auto& shape = d.slot.inputs.at(static_cast<size_t>(valueMaskInput)).shape;
    const Index zero = io.constant(0);
    auto axis = [&](size_t a, const Index& v) { return shape[a] == 1 ? zero : v; };
    const Index column = axis(shape.size() - 1, key);
    if (shape.size() == 4) return {axis(0, posBatch), axis(1, posHead), axis(2, posRow), column};
    if (shape.size() == 3) return {axis(0, posBatch), axis(1, posRow), column};
    if (shape.size() == 2) return {axis(0, posBatch), column};
    return {column};
  };

  // The masked scaled/biased logit at key `key`: emitHostRows' own logitAt, with a causal/
  // window-excluded key written as -inf (g.masked + attentionKeyExcludedGraph) instead of being
  // skipped -- this stage walks every key; emitHostRows' segment-narrowed fold never does.
  auto maskedLogitAt = [&](const Index& key) -> Value {
    const Value dot = attentionFeatureDot(lane, e, io, g, D, [&](const Index& feature) {
      const Value q = read(operands.query,
                           attentionBshdIndices(io, operands.queryRank, c.qHeads, D, posBatch, posRow, posHead,
                                                feature, c.channelFirst));
      const Value k = read(operands.key,
                           attentionBshdIndices(io, operands.keyRank, c.kvHeads, D, posBatch, key, posKvHead,
                                                feature, c.channelFirst));
      return std::pair<Value, Value>{q, k};
    });
    Value logit = e.map(g.scaled, {dot}, {});
    if (operands.bias >= 0) logit = e.map(g.biased, {logit, readBias(biasCoordinates(key))}, {});
    if (valueMaskInput >= 0) {
      const DataType vmType = d.slot.inputs.at(static_cast<size_t>(valueMaskInput)).type;
      const Value vm = e.widen(io.read(valueMaskInput, valueMaskCoordinates(key)), vmType);
      const Value keyBias = e.map(valueMaskExclusion, {vm}, {});
      logit = e.map(g.biased, {logit, keyBias}, {});
    }
    if (!bounded) return logit;
    const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
    if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
    const Value queryRowValue = LaneIndexBridge<Lane>::value(lane, posRow);
    const Value keyValue = LaneIndexBridge<Lane>::value(lane, key);
    const Value excluded = e.map(excludedGraph, {queryRowValue, keyValue}, {});
    const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
    if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
    // `excluded` is the exclusion graph's boolean, read raw by g.masked's truthy() -- the same
    // ExprRawInputs override emitDeviceBlockRows' own scoreTile passes; without it the boolean's
    // 1-bit storage would be read as a widened ambient-type value instead.
    const ExprRawInputs maskedRaw{DataType::UNKNOWN, DataType::BOOL};
    return e.map(g.masked, {logit, excluded}, {}, &maskedRaw);
  };

  const int logitsOutput = c.logitsSlot >= 0 ? dispatchOutputOf(d, c.logitsSlot) : -1;
  const int scoresOutput = c.scoresSlot >= 0 ? dispatchOutputOf(d, c.scoresSlot) : -1;
  if ((c.logitsSlot >= 0 && logitsOutput < 0) || (c.scoresSlot >= 0 && scoresOutput < 0)) {
    THROW_EXCEPTION(
        "RowDispatch: the attention scores/logits aux stage resolves no dispatch operand for its output slot");
  }
  // dot_product_attention_v2's declared scores/logits shape follows the query rank
  // (dot_product_attention_v2.cpp's shape function): [B, H, Sq, Sk] for rank 4, the single-head
  // [B, Sq, Sk] for rank 3 and [Sq, Sk] for rank 2 -- so the coordinates come from the output
  // operand's own rank, never an assumed four-axis layout.
  auto writeCoords = [&](int output, const Index& key) -> std::vector<Index> {
    switch (d.slot.outputs.at(static_cast<size_t>(output)).shape.size()) {
      case 4: return {posBatch, posHead, posRow, key};
      case 3: return {posBatch, posRow, key};
      case 2: return {posRow, key};
      default: THROW_EXCEPTION("RowDispatch: attention scores/logits output is not rank 2, 3 or 4");
    }
  };

  row_dispatch::storeMemberRegion(stage, io, [&]() {
    // Pass 1: the row max over every (masked) logit; attentionLogits does not depend on the row
    // max, so it is final here and written as a side effect of this same walk.
    const Value maxLogit =
        e.loop(c.seqK, {e.fill({}, -std::numeric_limits<double>::infinity())},
              [&](const std::vector<Value>& state, const Value& round) {
                const Index key = LaneIndexBridge<Lane>::index(lane, round);
                const Value logit = maskedLogitAt(key);
                if (logitsOutput >= 0) io.write(logitsOutput, writeCoords(logitsOutput, key), e.narrow(logit, T));
                return std::vector<Value>{e.map(g.rowMax, {state[0], logit}, {})};
              })
            .at(0);
    if (scoresOutput < 0) return;
    // Pass 2: the mass over every (masked) logit, against the row's final max.
    const Value mass = e.loop(c.seqK, {e.fill({}, 0.0)},
                              [&](const std::vector<Value>& state, const Value& round) {
                                const Index key = LaneIndexBridge<Lane>::index(lane, round);
                                const Value weight = e.map(g.weight, {maskedLogitAt(key), maxLogit}, {});
                                return std::vector<Value>{e.map(g.massStep, {state[0], weight}, {})};
                              })
                          .at(0);
    const Value inverseMass = e.map(g.inverseMass, {mass}, {});
    // Pass 3: attentionScores[row, key] = weight(logit, maxLogit) * inverseMass(mass).
    e.loop(c.seqK, {e.fill({}, 0.0)}, [&](const std::vector<Value>& state, const Value& round) {
      const Index key = LaneIndexBridge<Lane>::index(lane, round);
      const Value weight = e.map(g.weight, {maskedLogitAt(key), maxLogit}, {});
      const Value probability = e.map(g.product, {weight, inverseMass}, {});
      io.write(scoresOutput, writeCoords(scoresOutput, key), e.narrow(probability, T));
      return state;
    });
  }, epilogue);
  const RouteVerdict restore = bindLaneTypes(lane, ambientTypes);
  if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
}

// Admission for the two Split-K low-row device-block attention stages
// (kAttentionSplitKPart and kAttentionSplitKCombinePart).
template <typename Lane>
RouteVerdict admitAttentionSplitKStage(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch,
                                       const KernelStage& stage) {
  const std::string laneName = tables.tensors.laneName();
  if (!tables.exprs.sealed() || !tables.tensors.sealed()) return "the lane tables are not sealed";
  if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
    return laneName + " streams attention's key fold only through an expanded REDUCE";
  const ReduceOrder order = attentionSplitKOrder(dispatch);
  if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group))
    return laneName + " resolves no power-of-two Split-K fold width for this attention shape/dtype";
  RouteVerdict why = kernel_templates::admitPasses(lane, tables, attentionDeviceMassPasses(), /*numStreams=*/1);
  if (!why.empty()) return why;
  why = kernel_templates::requireTokens(
      tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                       TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW,
                       TensorOp::POSITIONS});
  if (!why.empty()) return why;
  const AttentionContract& c = dispatch.attention;
  const AttentionHostRowGraphs g = attentionHostRowGraphs(c);
  if (stage.part == kAttentionSplitKCombinePart) {
    const std::pair<const char*, std::pair<const ExprGraph*, int>> combineGraphs[] = {
        {"weight", {&g.weight, 2}}, {"inverse mass", {&g.inverseMass, 1}}, {"product", {&g.product, 2}}};
    for (const auto& graph : combineGraphs) {
      why = kernel_templates::admitGraph(lane, tables.exprs, *graph.second.first, graph.second.second);
      if (!why.empty()) return std::string("attention split-K combine ") + graph.first + ": " + why;
    }
    return "";
  }
  const int splitK = attentionSplitKCount(dispatch, tables.traits);
  const bool bounded = c.causal || c.window > 0 || c.gguf;
  const bool splitBounded = bounded || (splitK > 1 && (c.seqK % splitK != 0));
  const std::pair<const char*, std::pair<const ExprGraph*, int>> graphs[] = {
      {"dot step", {&g.dotStep, 3}}, {"dot join", {&g.dotJoin, g.dotLanes}},
      {"scaled dot", {&g.scaled, 1}}, {"bias", {&g.biased, 2}}, {"masked score", {&g.masked, 2}},
      {"weight", {&g.weight, 2}}, {"inverse mass", {&g.inverseMass, 1}}, {"product", {&g.product, 2}}};
  for (const auto& graph : graphs) {
    if (graph.second.first == &g.biased && !c.hasBias) continue;
    if (graph.second.first == &g.masked && !splitBounded) continue;
    why = kernel_templates::admitGraph(lane, tables.exprs, *graph.second.first, graph.second.second);
    if (!why.empty()) return std::string("attention split-K ") + graph.first + ": " + why;
  }
  if (splitBounded) {
    why = admitGraphsInIndexRegion(lane, tables, dispatchLaneTypes(dispatch, stage),
                                   {{attentionSplitKeyExcludedGraph(c), 3, true},
                                    {attentionSplitKeyIncludedGraph(c), 3, true}});
    if (!why.empty()) return "attention split-K key exclusion: " + why;
  }
  if (attentionKeysSplit(c)) {
    why = admitGraphsInIndexRegion(lane, tables, dispatchLaneTypes(dispatch, stage),
                                   {{attentionKeyFromPastGraph(c.pastSeq), 1, true}});
    if (!why.empty()) return "attention split-K past / current key source: " + why;
    why = kernel_templates::admitGraph(lane, tables.exprs, attentionCacheWriteSelectGraph(c), 3);
    if (!why.empty()) return "attention split-K past / current pick: " + why;
  }
  return "";
}

// Stage A of Split-K low-row device-block attention (kAttentionSplitKPart):
// each workgroup computes one [splitStart, splitStart + chunk) slice of one (batch, query, qHead)
// row via a single-subgroup 2-pass (MAX, fused SUM of mass + w*V[0..DV-1]) walk and writes
// (partialMax, partialMass, partialPv[0..DV-1]) into scratch 0.
template <typename Lane>
void emitAttentionSplitKRows(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                             const KernelStage& stage, DispatchIO<Lane>& io) {
  using Value = typename Lane::Value;
  using Index = decltype(io.row());
  const AttentionContract& c = d.attention;
  const AttentionHostRowOperands operands = attentionHostRowOperands(d);
  if (!operands.ok()) {
    const std::string message = "RowDispatch: " + operands.reason;
    THROW_EXCEPTION(message.c_str());
  }
  const AttentionHostRowGraphs g = attentionHostRowGraphs(c);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const LaneTypes ambientTypes = dispatchLaneTypes(d, stage);
  const RouteVerdict bound = bindLaneTypes(lane, ambientTypes);
  if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
  const DataType T = operands.type;
  const DataType accType = ambientTypes.compute;
  const LongType D = c.headDim, DV = c.valueDim;
  const int splitK = attentionSplitKCount(d, tables.traits);
  const LongType chunk = (c.seqK + splitK - 1) / splitK;
  const Index stageRow = io.row();
  const Index splitIdx = io.remainder(stageRow, io.constant(splitK));
  const Index origRow = io.divide(stageRow, io.constant(splitK));
  const Index splitStart = io.multiply(splitIdx, io.constant(chunk));
  const AttentionQueryPosition<Index> position = attentionQueryPosition(io, origRow, c.qHeads, c.kvHeads, c.seqQ);
  const Index posBatch = position.batch;
  const Index posRow = position.row;
  const Index posHead = position.head;
  const bool bounded = c.causal || c.window > 0 || c.gguf;
  const bool splitBounded = bounded || (c.seqK % splitK != 0);
  const ExprGraph splitExcludedGraph = attentionSplitKeyExcludedGraph(c);
  const ExprGraph splitIncludedGraph = attentionSplitKeyIncludedGraph(c);
  const LaneTypes indexTypes = attentionIndexRegionTypes(ambientTypes);
  auto read = [&](int input, const std::vector<Index>& coords) {
    const DataType inType = d.slot.inputs.at(static_cast<size_t>(input)).type;
    const Value val = e.widen(io.read(input, coords), inType);
    return inType == T ? val : e.widen(e.narrow(val, T), T);
  };
  auto readBias = [&](const std::vector<Index>& coords) {
    return e.widen(io.read(operands.bias, coords), d.slot.inputs.at(static_cast<size_t>(operands.bias)).type);
  };
  auto biasCoordinates = [&](const Index& key) -> std::vector<Index> {
    const auto& shape = c.biasShape;
    const Index zero = io.constant(0);
    const bool biasTransposed = c.seqQ != c.seqK && shape.size() >= 2 &&
                                shape[shape.size() - 2] == c.seqK && shape.back() == c.seqQ;
    auto axis = [&](size_t a, const Index& v) { return shape[a] == 1 ? zero : v; };
    const Index rowCoord = biasTransposed ? key : posRow;
    const Index colCoord = biasTransposed ? posRow : key;
    const Index column = axis(shape.size() - 1, colCoord);
    if (shape.size() == 4) return {axis(0, posBatch), axis(1, posHead), axis(2, rowCoord), column};
    if (shape.size() == 3) return {axis(0, posBatch), axis(1, rowCoord), column};
    if (shape.size() == 2) return {axis(0, rowCoord), column};
    return {column};
  };
  struct KeyAddress {
    Index currentRow;
    Index pastRow;
    Value fromPast;
  };
  const bool split = attentionKeysSplit(c);
  const ExprGraph fromPastGraph = attentionKeyFromPastGraph(c.pastSeq);
  const ExprGraph pickGraph = attentionCacheWriteSelectGraph(c);
  const ExprRawInputs pickRaw{DataType::UNKNOWN, DataType::UNKNOWN, DataType::BOOL};
  auto addressOf = [&](const Index& key) -> KeyAddress {
    if (!split) return KeyAddress{key, key, Value()};
    const Index pastRow = row_dispatch::clampBelow(key, c.pastSeq, io);
    const Index inPast = attentionKeyIndexInPast(io, key, c.pastSeq);
    const Index shifted = io.subtract(key, io.constant(c.pastSeq));
    const Index currentRow = io.select(inPast, io.constant(0), shifted);
    const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
    if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
    const Value fromPast = e.map(fromPastGraph, {LaneIndexBridge<Lane>::value(lane, key)}, {});
    const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
    if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
    return KeyAddress{currentRow, pastRow, fromPast};
  };
  auto keyedRead = [&](int current, int past, LongType features, const KeyAddress& at, const Index& feature) -> Value {
    const std::vector<Index> currentAt =
        c.cacheBhsd ? std::vector<Index>{position.batch, position.kvHead, at.currentRow, feature}
                    : attentionBshdIndices(io, operands.keyRank, c.kvHeads, features, position.batch, at.currentRow,
                                           position.kvHead, feature, c.channelFirst);
    const Value fromCurrent = read(current, currentAt);
    if (!split) return fromCurrent;
    const Value fromPastCache = read(past, {position.batch, position.kvHead, at.pastRow, feature});
    return e.map(pickGraph, {fromPastCache, fromCurrent, at.fromPast}, {}, &pickRaw);
  };
  auto scoreAt = [&](const Index& key, const KeyAddress& address) -> Value {
    const Value dot = attentionFeatureDot(lane, e, io, g, D, [&](const Index& feature) {
      const Value q = read(operands.query,
                           attentionBshdIndices(io, operands.queryRank, c.qHeads, D, position.batch, position.row,
                                                position.head, feature, c.channelFirst));
      const Value k = keyedRead(operands.key, operands.pastKey, D, address, feature);
      return std::pair<Value, Value>{q, k};
    });
    Value logit = e.map(g.scaled, {dot}, {});
    if (operands.bias >= 0) logit = e.map(g.biased, {logit, readBias(biasCoordinates(key))}, {});
    return logit;
  };
  const ReduceOrder order = attentionSplitKOrder(d);
  const auto geometry = kernel_templates::streamedGeometry(std::vector<LongType>{1}, chunk, order);
  const std::vector<LongType> laneShape{1, static_cast<LongType>(order.lanes)};
  Value hoistedQueryRow;
  Value hoistedSplitStart;
  if (splitBounded) {
    const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
    if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
    hoistedQueryRow = e.broadcast(LaneIndexBridge<Lane>::value(lane, posRow), laneShape);
    hoistedSplitStart = e.broadcast(LaneIndexBridge<Lane>::value(lane, splitStart), laneShape);
    const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
    if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
  }
  auto queryRowForShape = [&](const std::vector<LongType>& shape) -> Value {
    if (shape == laneShape) return hoistedQueryRow;
    return e.broadcast(LaneIndexBridge<Lane>::value(lane, posRow), shape);
  };
  auto splitStartForShape = [&](const std::vector<LongType>& shape) -> Value {
    if (shape == laneShape) return hoistedSplitStart;
    return e.broadcast(LaneIndexBridge<Lane>::value(lane, splitStart), shape);
  };
#if !defined(SD_CUDA)
  const bool skipExcluded =
      splitBounded && tables.tensors.mode(TensorOp::WHEN) == TensorTokenMode::EMIT &&
      tables.tensors.predicateRejection(PredicateScope::PER_LANE).empty();
#endif
  auto scoreTile = [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) -> Value {
#if !defined(SD_CUDA)
    if (skipExcluded) {
      const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
      if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
      const Value included =
          e.map(splitIncludedGraph, {queryRowForShape(shape), e.positions(at, shape), splitStartForShape(shape)}, shape);
      const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
      if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
      const Value negInf = e.fill(shape, -std::numeric_limits<double>::infinity());
      return e.when(included, {negInf},
                    [&](const std::vector<Value>&, const Value&) {
                      return std::vector<Value>{e.chunk(at, shape, 0)};
                    },
                    PredicateScope::PER_LANE)
          .front();
    }
#endif
    const Value score = e.chunk(at, shape, 0);
    if (!splitBounded) return score;
    const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
    if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
    const Value excluded =
        e.map(splitExcludedGraph, {queryRowForShape(shape), e.positions(at, shape), splitStartForShape(shape)}, shape);
    const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
    if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
    const ExprRawInputs maskedRaw{DataType::UNKNOWN, DataType::BOOL};
    return e.map(g.masked, {score, excluded}, shape, &maskedRaw);
  };
  lane.bindStream(0, [&](Index at, char) -> Value {
    const Index key = row_dispatch::clampBelow(io.add(splitStart, at), c.seqK, io);
    return scoreAt(key, addressOf(key));
  });
  const kernel_templates::StreamElements<Lane> massSource =
      [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
        return std::vector<Value>{scoreTile(at, shape)};
      };
  const ExprGraph slot0Map = exprGraphOf([](ExprGraph& eg) { return eg.input(0); });
  const ReducePass maxPass =
      reducePass(ReduceMonoid::MAX, -std::numeric_limits<double>::infinity(), slot0Map, slot0Map);
  const Value finalMaxKept =
      kernel_templates::runStreamedPassSlots(e, maxPass, {slot0Map}, geometry, order, T, /*numStreams=*/1, &massSource)
          .front();
  const Value finalMaxLane = e.broadcast(finalMaxKept, geometry.shape);
  for (LongType t = 0; t < DV; ++t) {
    lane.bindStream(static_cast<int>(1 + t), [&, t](Index at, char) -> Value {
      const Index key = row_dispatch::clampBelow(io.add(splitStart, at), c.seqK, io);
      return keyedRead(operands.value, operands.pastValue, DV, addressOf(key), io.constant(t));
    });
  }
  const LongType totalSlots = 1 + DV;
  const kernel_templates::StreamElements<Lane> fusedPvSource =
      [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
#if !defined(SD_CUDA)
        if (skipExcluded) {
          const RouteVerdict toIndex = bindLaneTypes(lane, indexTypes);
          if (!toIndex.empty()) THROW_EXCEPTION(toIndex.c_str());
          const Value included = e.map(
              splitIncludedGraph, {queryRowForShape(shape), e.positions(at, shape), splitStartForShape(shape)}, shape);
          const RouteVerdict toAmbient = bindLaneTypes(lane, ambientTypes);
          if (!toAmbient.empty()) THROW_EXCEPTION(toAmbient.c_str());
          std::vector<Value> zeros(static_cast<size_t>(totalSlots), e.fill(shape, 0.0));
          return e.when(included, std::move(zeros),
                        [&](const std::vector<Value>&, const Value&) {
                          const Value scores = e.chunk(at, shape, 0);
                          const Value weights = e.map(g.weight, {scores, finalMaxLane}, shape);
                          std::vector<Value> terms;
                          terms.reserve(static_cast<size_t>(totalSlots));
                          terms.push_back(weights);
                          for (LongType t = 0; t < DV; ++t) {
                            const Value v = e.chunk(at, shape, static_cast<int>(1 + t));
                            terms.push_back(e.map(g.product, {weights, v}, shape));
                          }
                          return terms;
                        },
                        PredicateScope::PER_LANE);
        }
#endif
        const Value scores = scoreTile(at, shape);
        const Value weights = e.map(g.weight, {scores, finalMaxLane}, shape);
        std::vector<Value> terms;
        terms.reserve(static_cast<size_t>(totalSlots));
        terms.push_back(weights);
        for (LongType t = 0; t < DV; ++t) {
          const Value v = e.chunk(at, shape, static_cast<int>(1 + t));
          terms.push_back(e.map(g.product, {weights, v}, shape));
        }
        return terms;
      };
  ReducePass fusedPass = reducePass(ReduceMonoid::SUM, 0.0, slot0Map, slot0Map);
  std::vector<ExprGraph> fusedFinalizes;
  fusedFinalizes.reserve(static_cast<size_t>(totalSlots));
  fusedFinalizes.push_back(slot0Map);
  for (LongType s = 1; s < totalSlots; ++s) {
    const int32_t streamIdx = static_cast<int32_t>(s);
    const int32_t finishIdx = static_cast<int32_t>(1 + s);
    fusedPass.extras.push_back(ReduceExtra{
        ReduceMonoid::SUM, 0.0, exprGraphOf([streamIdx](ExprGraph& eg) { return eg.input(streamIdx); })});
    fusedFinalizes.push_back(exprGraphOf([finishIdx](ExprGraph& eg) { return eg.input(finishIdx); }));
  }
  const std::vector<Value> results = kernel_templates::runStreamedPassSlots(
      e, fusedPass, fusedFinalizes, geometry, order, T, static_cast<int>(totalSlots), &fusedPvSource);
  const Index base = io.multiply(stageRow, io.constant(DV + 2));
  const int scratchSlot = io.scratchSlot(stage.scratch.at(0));
  io.leader([&]() {
    lane.storeScratch(scratchSlot, base, e.narrow(e.reshape(finalMaxKept, {}), accType));
    lane.storeScratch(scratchSlot, io.add(base, io.constant(1)),
                      e.narrow(e.reshape(results.at(0), {}), accType));
    for (LongType t = 0; t < DV; ++t) {
      lane.storeScratch(scratchSlot, io.add(base, io.constant(2 + t)),
                        e.narrow(e.reshape(results.at(static_cast<size_t>(1 + t)), {}), accType));
    }
  });
  const RouteVerdict restore = bindLaneTypes(lane, ambientTypes);
  if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
}

// Stage B of Split-K low-row device-block attention (kAttentionSplitKCombinePart):
// combines the splitK (partialMax, partialMass, partialPv[0..DV-1]) entries in scratch 0
// into the final attended output row using softmaxWeight(partialMax, globalMax) rescaling.
template <typename Lane>
void emitAttentionSplitKCombineRows(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d,
                                    const KernelStage& stage, DispatchIO<Lane>& io,
                                    const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  using Index = decltype(io.row());
  const AttentionContract& c = d.attention;
  const AttentionHostRowOperands operands = attentionHostRowOperands(d);
  if (!operands.ok()) {
    const std::string message = "RowDispatch: " + operands.reason;
    THROW_EXCEPTION(message.c_str());
  }
  const AttentionHostRowGraphs g = attentionHostRowGraphs(c);
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const LaneTypes ambientTypes = dispatchLaneTypes(d, stage);
  const RouteVerdict bound = bindLaneTypes(lane, ambientTypes);
  if (!bound.empty()) THROW_EXCEPTION(bound.c_str());
  const DataType T = operands.type;
  const DataType accType = ambientTypes.compute;
  const LongType DV = c.valueDim;
  const int splitK = attentionSplitKCount(d, tables.traits);
  const Index origRow = io.row();
  const AttentionQueryPosition<Index> position = attentionQueryPosition(io, origRow, c.qHeads, c.kvHeads, c.seqQ);
  const Index posBatch = position.batch;
  const Index posRow = position.row;
  const Index posHead = position.head;
  const LongType stride = DV + 2;
  const LongType rowStride = static_cast<LongType>(splitK) * stride;
  const Index rowScratchBase = io.multiply(origRow, io.constant(rowStride));
  const int scratchSlot = io.scratchSlot(stage.scratch.at(0));
  const ReduceOrder order = attentionSplitKOrder(d);
  const auto geometry = kernel_templates::streamedGeometry(std::vector<LongType>{1}, splitK, order);
  lane.bindStream(0, [&, rowScratchBase, scratchSlot, stride, splitK, accType](Index at, char) -> Value {
    const Index s = row_dispatch::clampBelow(at, splitK, io);
    const Index off = io.add(rowScratchBase, io.multiply(s, io.constant(stride)));
    return e.widen(lane.loadScratch(scratchSlot, off), accType);
  });
  const ExprGraph slot0Map = exprGraphOf([](ExprGraph& eg) { return eg.input(0); });
  const ReducePass maxPass =
      reducePass(ReduceMonoid::MAX, -std::numeric_limits<double>::infinity(), slot0Map, slot0Map);
  const Value globalMaxKept =
      kernel_templates::runStreamedPassSlots(e, maxPass, {slot0Map}, geometry, order, T, /*numStreams=*/1).front();
  const Value globalMaxLane = e.broadcast(globalMaxKept, geometry.shape);
  const LongType totalSlots = 1 + DV;
  for (LongType k = 0; k < totalSlots; ++k) {
    lane.bindStream(static_cast<int>(1 + k),
                    [&, rowScratchBase, scratchSlot, stride, splitK, accType, k](Index at, char) -> Value {
                      const Index s = row_dispatch::clampBelow(at, splitK, io);
                      const Index off =
                          io.add(io.add(rowScratchBase, io.multiply(s, io.constant(stride))), io.constant(1 + k));
                      return e.widen(lane.loadScratch(scratchSlot, off), accType);
                    });
  }
  const kernel_templates::StreamElements<Lane> combineSource =
      [&](const kernel_templates::Affine<Value>& at, const std::vector<LongType>& shape) {
        const Value pMax = e.chunk(at, shape, 0);
        const Value scale = e.map(g.weight, {pMax, globalMaxLane}, shape);
        std::vector<Value> terms;
        terms.reserve(static_cast<size_t>(totalSlots));
        for (LongType k = 0; k < totalSlots; ++k) {
          const Value v = e.chunk(at, shape, static_cast<int>(1 + k));
          terms.push_back(e.map(g.product, {scale, v}, shape));
        }
        return terms;
      };
  ReducePass fusedPass = reducePass(ReduceMonoid::SUM, 0.0, slot0Map, slot0Map);
  std::vector<ExprGraph> fusedFinalizes;
  fusedFinalizes.reserve(static_cast<size_t>(totalSlots));
  fusedFinalizes.push_back(slot0Map);
  for (LongType s = 1; s < totalSlots; ++s) {
    const int32_t streamIdx = static_cast<int32_t>(s);
    const int32_t finishIdx = static_cast<int32_t>(1 + s);
    fusedPass.extras.push_back(ReduceExtra{
        ReduceMonoid::SUM, 0.0, exprGraphOf([streamIdx](ExprGraph& eg) { return eg.input(streamIdx); })});
    fusedFinalizes.push_back(exprGraphOf([finishIdx](ExprGraph& eg) { return eg.input(finishIdx); }));
  }
  const std::vector<Value> results = kernel_templates::runStreamedPassSlots(
      e, fusedPass, fusedFinalizes, geometry, order, T, static_cast<int>(totalSlots), &combineSource);
  const Value invMassKept = e.map(g.inverseMass, {results.at(0)}, geometry.kept);
  std::vector<Value> normalizedOutputs;
  normalizedOutputs.reserve(static_cast<size_t>(DV));
  for (LongType t = 0; t < DV; ++t) {
    normalizedOutputs.push_back(
        e.map(g.product, {results.at(static_cast<size_t>(1 + t)), invMassKept}, geometry.kept));
  }
  row_dispatch::storeMemberRegion(stage, io, [&]() {
    for (LongType t = 0; t < DV; ++t) {
      io.write(operands.output,
               attentionBshdIndices(io, operands.queryRank, c.qHeads, DV, posBatch, posRow, posHead, io.constant(t),
                                    c.channelFirst),
               e.narrow(e.reshape(normalizedOutputs[static_cast<size_t>(t)], {}), T));
    }
  }, epilogue);
  const RouteVerdict restore = bindLaneTypes(lane, ambientTypes);
  if (!restore.empty()) THROW_EXCEPTION(restore.c_str());
}

}  // namespace attention_family

// The whole-tensor composition of ATTENTION (AttentionWholeTemplates.h, defined after this header's
// namespaces close because it reads every template above): one stage of whole tensors, composed over
// the primitives a whole-space lane tables (PERMUTE / RESHAPE / BROADCAST, the GQA head expansion, a
// CONTRACT for QK^T and P@V, an ordered REDUCE for the row max and the mass, the exclusion mask, the
// softmax graphs), driven by the one AttentionContract. planOf (impl/AttentionStageHooks.cpp) states,
// from the dispatch alone, every operand, extent and layout the composition reads and the exact
// reason a dispatch is outside it; familyStages plans one stage exactly when planOf holds, and
// admit/emit are the one program, so admission is the build.
namespace attention_whole {

struct Plan {
  std::string reason;  // why the dispatch is outside the composition ("": inside)
  bool ok() const { return reason.empty(); }
  // Member-local operand / output ordinals (-1: absent).
  int query = -1, key = -1, value = -1, pastKey = -1, pastValue = -1, bias = -1;
  int queryMask = -1, valueMask = -1;
  int output = -1, presentKey = -1, presentValue = -1, scores = -1, logits = -1;
  int queryRank = 0, keyRank = 0, valueRank = 0, biasRank = 0;
  // The query's storage type: the type native stores the scaled (and biased) logit in.
  DataType type = DataType::UNKNOWN;
  LongType batch = 1, heads = 1, kvHeads = 1, group = 1, seqQ = 1, seqK = 1, pastSeq = 0, curSeq = 0;
  LongType headDim = 1, valueDim = 1;
  bool channelFirst = false;
  bool dual = false;     // keys [0, pastSeq) come from the past buffer, the rest from the current K/V
  bool bounded = false;  // causal and/or sliding window: some key is excluded
  // A projected row (multi_head_dot_product_attention): query / key / value above are the RAW channel-first
  // [B, nIn, S] operands, wq / wk / wv the [H, F, nIn] projection weights and wo the [H * Dv, outputDim] output
  // projection; the extents above are the post-projection geometry the contract derived.
  bool projected = false;
  int wq = -1, wk = -1, wv = -1, wo = -1;
  LongType nInQ = 0, nInK = 0, nInV = 0, outputDim = 0;
  // The bias operand's own column extent. Native applies its first seqK columns, so a wider bias (the non-cache
  // dot_product_attention_v2 input-8 bias) is a column prefix; biasColumns == seqK is the plain read.
  LongType biasColumns = 0;
  // An active in-place KV cache (dot_product_attention_v2's kvInPlaceWrite, AttentionContract::gguf): key / value above
  // are the CACHES [B, seqK, kvH, F] (seqK is the cache's length), curKey / curValue the current window
  // [B, curSeq, kvH, F] (or packed [B, curSeq, kvH * F]) written into them at cache row `position` (a one-element INT64
  // operand, rank 0 or 1) before the row attends over them.
  bool cacheWrite = false;
  int curKey = -1, curValue = -1, position = -1;
  // [B, H, Sq, Sk] logits, [B, H, Sq, 1] row statistics, [B, H, Sq, Dv] attended values, [Sq, Sk] mask,
  // the additive bias as rank 4 (broadcast over the logits; its declared columns), the same with exactly the seqK
  // columns that apply, the output operand's declared shape.
  std::vector<LongType> scoresShape, keptShape, outputShape, maskShape, biasShape, biasSliceShape, declaredOutputShape;
  std::vector<LongType> queryMaskShape, valueMaskShape;
};

Plan planOf(const RowDispatch& dispatch);

template <typename Lane>
RouteVerdict admit(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch, const KernelStage& stage);

template <typename Lane>
void emit(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch, const KernelStage& stage,
          DispatchIO<Lane>& io, const std::function<void()>& epilogue);

}  // namespace attention_whole

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::ATTENTION>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& dispatch, const KernelStages& stages, size_t stage) {
  const std::string laneName = tables.tensors.laneName();
  if constexpr (LaneWholeSpace<Lane>::value) {
    return attention_whole::admit(lane, tables, dispatch, stages.stages.at(stage));
  } else if constexpr (!LaneIndexBridge<Lane>::available) {
    return laneName + " keeps index and data values apart; the attention row program computes its key "
                      "coordinates from its loop rounds";
  } else if (attentionForwardRunsStagedProgram(dispatch.attention)) {
    // A projected or channel-first row is a whole different staged program
    // (dispatchAttentionFwdStages), never a fused row walk: every stage of
    // such a row is admitted/emitted
    // through attention_bp_stage's shared per-step machinery -- the exact
    // same one ATTENTION_BP's own staged program already uses -- so this
    // branch must come before kAttentionScoresLogitsPart/aux-stage checks
    // below, whose `part` sentinels are not this program's numbering.
    return attention_bp_stage::admitStagedProgram(lane, tables, dispatch,
        dispatchAttentionFwdStages(dispatch, tables.traits), stage);
  } else if (stages.stages.at(stage).part == attention_family::kAttentionScoresLogitsPart) {
    // The attentionScores/attentionLogits aux stage (AttentionContract::scoresSlot/logitsSlot):
    // a runtime LOOP over the full key range, admitted by its own graph set
    // (admitAttentionScoresStage), never admitAttentionAuxStage's unrolled-copy check below.
    return attention_family::admitAttentionScoresStage(lane, tables, dispatch, stages.stages.at(stage));
  } else if (stages.stages.at(stage).part == attention_family::kAttentionCacheWriteKeyPart ||
             stages.stages.at(stage).part == attention_family::kAttentionCacheWriteValuePart) {
    // The in-place KV-cache write stage(s) appendAttentionAuxStages inserts before the primary
    // stage when AttentionContract::gguf: admitted by their own graph set + LaneInputWrite gate
    // (admitAttentionCacheWriteStage), never admitAttentionAuxStage's unrolled-copy check below.
    return attention_family::admitAttentionCacheWriteStage(lane, tables, dispatch, stages.stages.at(stage));
  } else if (stages.stages.at(stage).part == attention_family::kAttentionSplitKPart ||
             stages.stages.at(stage).part == attention_family::kAttentionSplitKCombinePart) {
    return attention_family::admitAttentionSplitKStage(lane, tables, dispatch, stages.stages.at(stage));
  } else if (stages.stages.at(stage).part >= 1) {
    // The present-key/present-value stage(s) appendAttentionAuxStages adds beside the primary
    // stage (part == -1 above/below): a plain sequential copy, admitted the same way on every
    // lane regardless of the primary stage's own fold order.
    return attention_family::admitAttentionAuxStage(lane, tables, dispatch, stages.stages.at(stage));
  } else if (tables.traits.foldOrder == LaneFoldOrder::HOST_CHUNKS) {
    RouteVerdict why = kernel_templates::requireTokens(
        tables.tensors, {TensorOp::LOOP, TensorOp::FILL, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::BROADCAST});
    if (!why.empty()) return why;
    const attention_family::AttentionHostRowGraphs g = attention_family::attentionHostRowGraphs(dispatch.attention);
    const std::pair<const char*, std::pair<const ExprGraph*, int>> graphs[] = {
        {"dot step", {&g.dotStep, 3}},         {"dot join", {&g.dotJoin, g.dotLanes}},
        {"scaled dot", {&g.scaled, 1}},        {"bias", {&g.biased, 2}},
        {"row max", {&g.rowMax, 2}},           {"weight", {&g.weight, 2}},
        {"mass", {&g.massStep, 2}},            {"numerator", {&g.numerator, 1}},
        {"inverse mass", {&g.inverseMass, 1}}, {"output scale", {&g.outputScale, 1}},
        {"output", {&g.product, 2}},           {"masked", {&g.masked, 2}}};
    // AttentionContract::gguf's written-prefix cap (attentionKeyExcludedGraph; causal or not, native caps every
    // in-place call, FlashAttentionHelper.cpp:172-175,264-267) needs the SAME g.masked admission
    // emitDeviceBlockRows' own device-cooperative admission already requires for a bounded row; a non-gguf
    // HOST_CHUNKS row never sets gguf_causal, so this never changes what today's non-cache callers admit.
    const bool guardedCache = dispatch.attention.gguf;
    for (const auto& graph : graphs) {
      if (graph.second.first == &g.biased && !dispatch.attention.hasBias) continue;
      if (graph.second.first == &g.masked && !guardedCache) continue;
      why = kernel_templates::admitGraph(lane, tables.exprs, *graph.second.first, graph.second.second);
      if (!why.empty()) return std::string("attention ") + graph.first + ": " + why;
    }
    if (guardedCache) {
      // emitHostRows' logitAt binds the INT64 index region around the exclusion graph (gguf_causal),
      // exactly as the device-block and scores/logits stages do.
      why = attention_family::admitGraphsInIndexRegion(
          lane, tables, dispatchLaneTypes(dispatch, stages.stages.at(stage)),
          {{attention_family::attentionKeyExcludedGraph(dispatch.attention), 2, true}});
      if (!why.empty()) return "attention key exclusion: " + why;
    }
    return "";
  } else {
    // The device-block fold (emitDeviceBlockRows): the SAME dot/join/scale/
    // bias graphs emitHostRows admits (the score never changes lane), plus
    // the one ONLINE_SOFTMAX ReducePass attentionDevicePass(tileWidth, ...) states
    // for one tile's worth of features folded together in a single walk
    // (kernel_templates::runStreamedPassSlots), admitted the same way
    // admitStreamedReduce admits an ordinary streamed REDUCE row (EXPAND-mode
    // REDUCE, a power-of-two order, admitPasses, then the CHUNK/LOOP/tree-
    // primitive token set) plus every finalize graph the tile actually
    // emits, so a device-lane fold rejects exactly the way an ordinary
    // streamed REDUCE row would for the same shortfall, never a bespoke
    // attention-only check.
    if (!tables.exprs.sealed() || !tables.tensors.sealed()) return "the lane tables are not sealed";
    if (tables.tensors.mode(TensorOp::REDUCE) != TensorTokenMode::EXPAND)
      return laneName + " streams attention's key fold only through an expanded REDUCE";
    const DataType computeType = attention_family::attentionHostRowOperands(dispatch).type;
    const ReduceOrder order = attention_family::attentionDeviceFoldOrderFor(dispatch, computeType);
    if (!kernel_templates::powerOfTwo(order.lanes) || !kernel_templates::powerOfTwo(order.group))
      return laneName + " resolves no power-of-two device fold width for this attention shape/dtype";
    if (order.chunks > 1 || order.blocks > 1)
      return laneName + " resolves a chunked or blocked attention fold order, which the one-walk multi-output "
                        "fold (runStreamedPassSlots) does not fold";
    const bool normalized = attentionNormalizeBeforePv(computeType);
    // attentionDevicePvSequential: the SAME declaration emission branches on
    // (attentionDeviceMassPasses' max and mass trees plus the weight/inverse-mass/
    // product graphs the sequential P@V walk maps) instead of
    // attentionDevicePass's per-feature-tile ONLINE_SOFTMAX/mean extras --
    // ADR-0141 requires this admission to accept exactly what emission runs.
    const bool sequential = attention_family::attentionDevicePvSequential(dispatch, computeType);
    const LongType tileWidth =
        std::max<LongType>(1, attention_family::attentionDeviceFeatureTileWidth(dispatch, order, computeType));
    const LongType tileFeatures = std::min<LongType>(tileWidth, dispatch.attention.valueDim);
    RouteVerdict why;
    if (sequential) {
      why = kernel_templates::admitPasses(lane, tables, attention_family::attentionDeviceMassPasses(),
                                          /*numStreams=*/1);
      if (!why.empty()) return why;
    } else {
      const ReducePass pass = attention_family::attentionDevicePass(tileFeatures, normalized);
      why = kernel_templates::admitPasses(lane, tables, {pass}, static_cast<int>(1 + tileFeatures));
      if (!why.empty()) return why;
      for (LongType f = 0; f < tileFeatures; ++f) {
        why = kernel_templates::admitGraph(lane, tables.exprs,
                                           attention_family::attentionDeviceFinalize(f, normalized),
                                           2 + static_cast<int>(pass.extras.size()));
        if (!why.empty()) return std::string("attention finalize[") + std::to_string(f) + "]: " + why;
      }
    }
    why = kernel_templates::requireTokens(
        tables.tensors, {TensorOp::CHUNK, TensorOp::LOOP, TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                         TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::HALVES, TensorOp::SELECT, TensorOp::BELOW,
                         TensorOp::POSITIONS});
    if (!why.empty()) return why;
    const bool bounded = dispatch.attention.causal || dispatch.attention.window > 0 || dispatch.attention.gguf;
    const attention_family::AttentionHostRowGraphs g = attention_family::attentionHostRowGraphs(dispatch.attention);
    const std::pair<const char*, std::pair<const ExprGraph*, int>> graphs[] = {
        {"dot step", {&g.dotStep, 3}}, {"dot join", {&g.dotJoin, g.dotLanes}},
        {"scaled dot", {&g.scaled, 1}}, {"bias", {&g.biased, 2}}, {"masked score", {&g.masked, 2}}};
    for (const auto& graph : graphs) {
      if (graph.second.first == &g.biased && !dispatch.attention.hasBias && dispatch.attention.valueMaskSrc < 0) continue;
      if (graph.second.first == &g.masked && !bounded) continue;
      why = kernel_templates::admitGraph(lane, tables.exprs, *graph.second.first, graph.second.second);
      if (!why.empty()) return std::string("attention ") + graph.first + ": " + why;
    }
    if (dispatch.attention.valueMaskSrc >= 0) {
      why = kernel_templates::admitGraph(lane, tables.exprs, attention_family::attentionValueMaskExclusionGraph(), 1);
      if (!why.empty()) return "attention value mask: " + why;
    }
    if (dispatch.attention.queryMaskSrc >= 0 && !sequential) {
      why = kernel_templates::admitGraph(lane, tables.exprs, g.product, 2);
      if (!why.empty()) return "attention query mask: " + why;
    }
    if (sequential) {
      // The sequential P@V walk's own graphs: weight(score, max), the one
      // shared reciprocal (mass), and the pre-scale multiply -- the exact
      // set emitDeviceBlockRows' phase 2 maps.
      const std::pair<const char*, std::pair<const ExprGraph*, int>> pvGraphs[] = {
          {"weight", {&g.weight, 2}}, {"inverse mass", {&g.inverseMass, 1}}, {"product", {&g.product, 2}}};
      for (const auto& graph : pvGraphs) {
        why = kernel_templates::admitGraph(lane, tables.exprs, *graph.second.first, graph.second.second);
        if (!why.empty()) return std::string("attention ") + graph.first + ": " + why;
      }
      if (dispatch.attention.seqK > kAttentionDeviceDecodeTileKV) {
        const ExprGraph frameGraph = attention_family::attentionOnlineSoftmaxFrameGraph();
        why = kernel_templates::admitGraph(lane, tables.exprs, frameGraph, 3);
        if (!why.empty()) return std::string("attention tile frame: ") + why;
        const ExprGraph blendGraph = attention_family::attentionOnlineSoftmaxTileBlendGraph();
        why = kernel_templates::admitGraph(lane, tables.exprs, blendGraph, 3);
        if (!why.empty()) return std::string("attention tile blend: ") + why;
      }
    }
    if (bounded) {
      // The exclusion and inclusion predicates in the INT64 coordinate region
      // emitDeviceBlockRows evaluates them in -- attention bp's step.predicate admission.
      why = attention_family::admitGraphsInIndexRegion(
          lane, tables, dispatchLaneTypes(dispatch, stages.stages.at(stage)),
          {{attention_family::attentionKeyExcludedGraph(dispatch.attention), 2, true},
           {attention_family::attentionKeyIncludedGraph(dispatch.attention), 2, true}});
      if (!why.empty()) return "attention key exclusion: " + why;
    }
    if (attention_family::attentionKeysSplit(dispatch.attention)) {
      // A split past/current KV buffer's two graphs, asked where emitDeviceBlockRows evaluates
      // them: the segment predicate in the INT64 coordinate region, the per-element pick at the
      // stage's own types (the cache write's bound / select handoff).
      why = attention_family::admitGraphsInIndexRegion(
          lane, tables, dispatchLaneTypes(dispatch, stages.stages.at(stage)),
          {{attention_family::attentionKeyFromPastGraph(dispatch.attention.pastSeq), 1, true}});
      if (!why.empty()) return "attention past / current key source: " + why;
      why = kernel_templates::admitGraph(lane, tables.exprs,
                                         attention_family::attentionCacheWriteSelectGraph(dispatch.attention), 3);
      if (!why.empty()) return "attention past / current pick: " + why;
    }
    return "";
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::ATTENTION>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& dispatch, const KernelStages& stages, size_t stage, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    attention_whole::emit(lane, tables, dispatch, stages.stages.at(stage), io, epilogue);
  } else if constexpr (!LaneIndexBridge<Lane>::available) {
    THROW_EXCEPTION("RowDispatch: the attention row program reached a lane admission declines");
  } else if (attentionForwardRunsStagedProgram(dispatch.attention)) {
    attention_bp_stage::emitStagedProgram(lane, tables, dispatch, dispatchAttentionFwdStages(dispatch, tables.traits),
                                          stage, io, epilogue);
  } else if (stages.stages.at(stage).part == attention_family::kAttentionScoresLogitsPart) {
    attention_family::emitAttentionScoresRows(lane, tables, dispatch, stages.stages.at(stage), io, epilogue);
  } else if (stages.stages.at(stage).part == attention_family::kAttentionCacheWriteKeyPart ||
             stages.stages.at(stage).part == attention_family::kAttentionCacheWriteValuePart) {
    attention_family::emitAttentionCacheWriteRows(lane, tables, dispatch, stages.stages.at(stage), io, epilogue);
  } else if (stages.stages.at(stage).part == attention_family::kAttentionSplitKPart) {
    attention_family::emitAttentionSplitKRows(lane, tables, dispatch, stages.stages.at(stage), io);
  } else if (stages.stages.at(stage).part == attention_family::kAttentionSplitKCombinePart) {
    attention_family::emitAttentionSplitKCombineRows(lane, tables, dispatch, stages.stages.at(stage), io, epilogue);
  } else if (stages.stages.at(stage).part >= 1) {
    attention_family::emitAttentionAuxRows(lane, tables, dispatch, stages.stages.at(stage), io, epilogue);
  } else if (tables.traits.foldOrder == LaneFoldOrder::HOST_CHUNKS) {
    attention_family::emitHostRows(lane, tables, dispatch, stages.stages.at(stage), io, epilogue);
  } else {
    attention_family::emitDeviceBlockRows(lane, tables, dispatch, stages.stages.at(stage), io, epilogue);
  }
}

namespace window_family {

// The type a window value computes in: HALF / BFLOAT16 in FLOAT32 (rounded to
// their storage after every operation), predicates in INT64.
inline DataType representationOf(DataType type) {
  if (type == DataType::BOOL) return DataType::INT64;
  if (type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2) return DataType::FLOAT32;
  return floatAccumulatorOf(type, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
}

// A value rounds to its storage after every operation exactly where representationOf widens it.
inline bool roundsToStorage(DataType type) {
  return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2 ||
         floatAccumulatorOf(type, FloatAccumulatorPolicy::WIDEN_HALF_BF16) != type;
}

// The native pooling kernels of this build (impl/AttentionStageHooks.cpp).
PoolingNative windowPoolingNative();

template <typename V>
struct TypedValue {
  V value{};
  DataType type = DataType::UNKNOWN;
};

// ── the graph uses of one WINDOW stage (windowGraphUses) ──
//
// Every expression graph a window stage's walk asks, in ask order, with the one
// type the lane is bound to when it is asked (compute == storage at every ask of
// this program). windowGraphUses (impl/AttentionStageHooks.cpp) states the list
// by running the SAME window program (emitPoolingStage / emitResizeStage over
// window_program::Ops) on a lane that only types and records; Walk consumes it
// in BOTH instantiations, so admission asks and emission maps exactly what the list
// states. The graphs the walk itself builds (a comparison, a logical, a choice)
// come from the three builders below, which the recording lane calls too.
//   GRAPH       one admitGraph / Emitter::map ask: `graph` over `inputs` INPUTs, in `type`.
//   OFFSET      the stage position's OFFSET ask (admitOffset / Emitter::offset) over
//               `shape` with `scales` and a zero base, in `type` (INT64).
//   LOOP_OPEN / LOOP_CLOSE  bracket the asks of one LOOP body. The body is walked once
//               per admission but a lane may unroll it at emission, so Walk rewinds
//               to the open bracket for each body walk; `closeAt` is the index of the
//               matching LOOP_CLOSE. A consumer that wants only the admission's asks
//               reads the GRAPH and OFFSET entries in order and ignores the brackets.
// The list does not depend on the lane: an ask the walk makes only while no refusal
// is held is cut by the first lane refusal (a token or a type the lane lacks).
enum class WindowUseKind : uint8_t { GRAPH, OFFSET, LOOP_OPEN, LOOP_CLOSE };

struct WindowGraphUse {
  WindowUseKind kind = WindowUseKind::GRAPH;
  ExprGraph graph;
  int inputs = 0;
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
  std::vector<LongType> scales;
  size_t closeAt = 0;
  const char* what = "";
};

// The window program's expression graphs by their root: a logical (stored predicates in, a
// predicate out), a comparison (numbers in, a predicate out) or arithmetic (numbers in and out).
enum class WindowRoot : uint8_t { LOGICAL, COMPARE, ARITHMETIC };

inline ExprOp windowRootOp(const ExprGraph& graph) {
  return graph.nodes().at(static_cast<size_t>(graph.rootIndex())).op;
}

inline WindowRoot windowRootOf(ExprOp op) {
  switch (op) {
    case ExprOp::AND:
    case ExprOp::OR:
    case ExprOp::NOT: return WindowRoot::LOGICAL;
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE: return WindowRoot::COMPARE;
    default: return WindowRoot::ARITHMETIC;
  }
}

// A window choice: (mask, yes, no) -> yes where the stored predicate mask holds, else no. The
// mask is a stored predicate (0 / 1): its truth, not a comparison.
inline ExprGraph windowChoiceGraph() {
  ExprGraph g;
  g.setRoot(sd::kernelspec::select(sd::kernelspec::truthy(g.input(0)), g.input(1), g.input(2)));
  return g;
}

// A window comparison `op`: (a, b) -> 1 where a op b, else 0 (a stored predicate).
inline ExprGraph windowCompareGraph(ExprOp op) {
  ExprGraph g;
  g.setRoot(sd::kernelspec::select(g.binary(op, g.input(0), g.input(1)), g.c(1.0), g.c(0.0)));
  return g;
}

// A window logical `op` (AND / OR over two stored predicates, NOT over one) -> 1 or 0.
inline ExprGraph windowLogicalGraph(ExprOp op) {
  ExprGraph g;
  // Each operand is a stored predicate (0 / 1): read its truth.
  const Expr a = sd::kernelspec::truthy(g.input(0));
  Expr condition;
  if (op == ExprOp::NOT) condition = sd::kernelspec::logicalNot(a);
  else {
    const Expr b = sd::kernelspec::truthy(g.input(1));
    condition = op == ExprOp::AND ? sd::kernelspec::logicalAnd(a, b) : sd::kernelspec::logicalOr(a, b);
  }
  g.setRoot(sd::kernelspec::select(condition, g.c(1.0), g.c(0.0)));
  return g;
}

// The ordered graph uses of one WINDOW stage (impl/AttentionStageHooks.cpp): a function of the
// dispatch and the stage alone, the presentation a lane walks it under included.
std::vector<WindowGraphUse> windowGraphUses(const RowDispatch& dispatch, const KernelStage& stage);

// One walk of a WINDOW stage's program. Without `io` it admits: every token,
// type binding and graph is checked against the lane's tables and the first
// refusal is kept; values are placeholders and nothing is emitted. With `io`
// it emits the identical walk, and a refusal is a lane defect (THROW).
// Admission-only lanes do not provide kernel storage or invocation indices.
// Keep emission expressions out of their template instantiations.
// Both instantiations take every graph ask and the position's OFFSET ask from the stage's
// windowGraphUses, in order (consume): an ask the program makes that the list does not state
// at that point, or states under another graph, input count or bound type, is a defect (THROW).
template <typename Lane, bool Emitting>
class Walk {
 public:
  using LaneValue = typename Lane::Value;
  using Index = typename Lane::Index;
  using Value = TypedValue<LaneValue>;

  Walk(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& dispatch, const KernelStage& stage,
       DispatchIO<Lane>* io)
      : lane_(lane), tables_(tables), dispatch_(dispatch), stage_(stage), io_(io), emitter_{lane, tables},
        shape_{stage.rows}, uses_(windowGraphUses(dispatch, stage)) {}

  const RouteVerdict& refusal() const { return refusal_; }

  void run(const std::function<void()>& epilogue) {
    const WindowInvocation& w = dispatch_.window;
    window_program::Ops<Walk> ops(*this);
    const Value item = position();
    const Value mask = ops.lt(item, ops.integer(stage_.rows));
    const Value result = w.pooling ? emitPoolingStage(*this, w.pool, stage_.part, item, mask, windowPoolingNative())
                                   : emitResizeStage(*this, w.resize, item, mask);
    const bool scratch = w.pooling && stage_.part == 1;
    // Forward MAX_POOL's own argmax stage (part 3, PoolingTemplates.h) is the
    // only window-program stage that targets a real output slot other than
    // 0 -- never the backward-only part-1 scratch above, which stays pinned
    // to INT32 regardless of any row's real output dtype.
    const int realOutput = (w.pooling && stage_.part == 3) ? w.pool.argmaxOutSlot : 0;
    const DataType storage = scratch ? DataType::INT32 : dispatch_.slot.outputs.at(realOutput).type;
    if (result.type != storage)
      refuse("the window program's result is " + DataTypeUtils::asString(result.type) + ", its destination " +
             DataTypeUtils::asString(storage));
    const DataType from = representationOf(result.type);
    bind(from, from);
    const LaneValue stored = narrow(result.value, storage, from);
    if constexpr (Emitting) {
      DispatchIO<Lane>& io = *io_;
      const std::vector<LongType>& outputShape = dispatch_.slot.outputs.at(realOutput).shape;
      row_dispatch::storeMemberRegion(stage_, io, [&]() {
        if (scratch) io.lane.storeScratch(io.scratchSlot(stage_.scratch.at(0)), io.row(), stored);
        else io.write(realOutput, row_dispatch::coordinatesOf(outputShape, io.row(), 'c', io), stored);
      }, epilogue);
    }
    const RouteVerdict restore = bindLaneTypes(lane_, dispatchLaneTypes(dispatch_, stage_));
    if (!restore.empty()) refuse(restore);
  }

  // ── the window_program lane (WindowProgram.h) ──

  Value integer(LongType n) {
    bind(DataType::INT64, DataType::INT64);
    exact(n);
    return {fill(static_cast<double>(n)), DataType::INT64};
  }

  Value constant(double n, DataType type) {
    if (DataTypeUtils::isZ(type) && (n > 9007199254740992.0 || n < -9007199254740992.0))
      refuse("the window constant " + std::to_string(n) + " has no exact " + DataTypeUtils::asString(type) +
             " FILL constant");
    const DataType rep = representationOf(type);
    bind(rep, rep);
    LaneValue value = fill(n);
    if (roundsToStorage(type)) value = round(value, type);
    return {value, type};
  }

  Value convert(const Value& value, DataType type) {
    if (value.type == type) return value;
    const DataType from = representationOf(value.type);
    const DataType to = representationOf(type);
    LaneValue converted = value.value;
    if (roundsToStorage(type)) {
      // One rounding, from the source's own representation to the storage.
      bind(from, from);
      const LaneValue raw = narrow(converted, type, from);
      bind(DataType::FLOAT32, type);
      converted = widen(raw, type);
    } else if (from != to) {
      bind(from, from);
      converted = narrow(converted, to, from);
    }
    return {converted, type};
  }

  Value expression(const ExprGraph& graph, const std::vector<Value>& inputs) {
    const ExprOp op = windowRootOp(graph);
    switch (windowRootOf(op)) {
      case WindowRoot::LOGICAL: return logical(op, inputs);
      case WindowRoot::COMPARE: return compare(op, inputs);
      default: return arithmetic(graph, inputs);
    }
  }

  Value select(const Value& condition, const Value& yes, const Value& no) {
    if (condition.type != DataType::BOOL) refuse("a window choice is conditioned on a non-predicate");
    if (yes.type != no.type) refuse("a window choice joins " + DataTypeUtils::asString(yes.type) + " and " +
                                    DataTypeUtils::asString(no.type));
    const DataType rep = representationOf(yes.type);
    LaneValue mask = condition.value;
    if (rep != DataType::INT64) {
      bind(DataType::INT64, DataType::INT64);
      mask = narrow(mask, rep, DataType::INT64);
    }
    bind(rep, rep);
    const ExprGraph g = windowChoiceGraph();
    return {map(g, {mask, yes.value, no.value}), yes.type};
  }

  template <typename Body>
  std::vector<Value> loop(LongType count, std::vector<Value> carried, Body&& body) {
    token(TensorOp::LOOP);
    bind(DataType::INT64, DataType::INT64);
    // The body's asks are the list entries between the brackets. A lane may walk the body more
    // than once at emission (an unrolled LOOP), so every body walk starts at the open bracket
    // and must end at the matching close; the walk then continues after it.
    const WindowGraphUse& open = consume(WindowUseKind::LOOP_OPEN);
    const size_t bodyBegin = next_;
    const size_t bodyEnd = open.closeAt;
    if (admitting()) {
      next_ = bodyBegin;
      const std::vector<Value> next = body(Value{LaneValue{}, DataType::INT64}, carried);
      leaveLoopBody(bodyEnd);
      sameTypes(carried, next);
      return carried;
    }
    std::vector<LaneValue> initial;
    for (const Value& value : carried) initial.push_back(value.value);
    const std::vector<LaneValue> results = emitter_.loop(
        count, std::move(initial), [&](const std::vector<LaneValue>& state, const LaneValue& round) {
          std::vector<Value> typed;
          for (size_t i = 0; i < state.size(); ++i) typed.push_back({state[i], carried[i].type});
          bind(DataType::INT64, DataType::INT64);
          next_ = bodyBegin;
          const std::vector<Value> next = body(Value{broadcast(round), DataType::INT64}, typed);
          leaveLoopBody(bodyEnd);
          sameTypes(carried, next);
          std::vector<LaneValue> values;
          for (const Value& value : next) values.push_back(value.value);
          bind(DataType::INT64, DataType::INT64);
          return values;
        });
    next_ = bodyEnd + 1;
    std::vector<Value> typed;
    for (size_t i = 0; i < results.size(); ++i) typed.push_back({results[i], carried[i].type});
    return typed;
  }

  Value take(int stream, const Value& position, const Value& mask, DataType type) {
    if (position.type != DataType::INT64 || mask.type != DataType::BOOL)
      refuse("a window TAKE needs an INT64 position and a predicate");
    // A masked-off position reads element 0, which the program never uses.
    const Value safe = select(mask, position, integer(0));
    bind(DataType::INT64, type);
    token(TensorOp::TAKE);
    if (admitting() && refusal_.empty() && !tables_.tensors.coversType(TensorOp::TAKE, type, QuantFormat::NONE))
      refuse(std::string(tables_.tensors.laneName()) + " TAKE does not translate window stream " +
             std::to_string(stream) + "'s storage " + DataTypeUtils::asString(type));
    LaneValue raw{};
    if constexpr (Emitting) {
      bindStream(stream);
      raw = emitter_.take(stream, safe.value, shape_, type);
    }
    const DataType rep = representationOf(type);
    bind(rep, type);
    return {widen(raw, type), type};
  }

 private:
  Lane& lane_;
  const KernelLane<Lane>& tables_;
  const RowDispatch& dispatch_;
  const KernelStage& stage_;
  DispatchIO<Lane>* io_;
  const kernel_templates::Emitter<Lane> emitter_;
  const std::vector<LongType> shape_;
  RouteVerdict refusal_;
  std::vector<int> streams_;
  // The stage's graph uses (windowGraphUses), the cursor of the next one the walk takes, and the
  // types the lane was last bound to (every ask is checked against its use's type).
  const std::vector<WindowGraphUse> uses_;
  size_t next_ = 0;
  DataType boundCompute_ = DataType::UNKNOWN;
  DataType boundStorage_ = DataType::UNKNOWN;

  static constexpr bool admitting() { return !Emitting; }

  // The next use of the stage's list, which must be a `kind` one.
  const WindowGraphUse& consume(WindowUseKind kind) {
    if (next_ >= uses_.size() || uses_[next_].kind != kind) {
      const std::string message = "RowDispatch: the window program of " + row_dispatch::memberName(dispatch_) +
                                  " asked a use at position " + std::to_string(next_) + " of " +
                                  std::to_string(uses_.size()) + " that windowGraphUses does not state there";
      THROW_EXCEPTION(message.c_str());
    }
    return uses_[next_++];
  }

  // A LOOP body walk ends exactly at its close bracket; the walk continues after it.
  void leaveLoopBody(size_t bodyEnd) {
    if (next_ != bodyEnd) {
      const std::string message = "RowDispatch: a window LOOP body of " + row_dispatch::memberName(dispatch_) +
                                  " ended at use " + std::to_string(next_) + ", windowGraphUses closes it at " +
                                  std::to_string(bodyEnd);
      THROW_EXCEPTION(message.c_str());
    }
    next_ = bodyEnd + 1;
  }

  void refuse(const RouteVerdict& why) {
    if constexpr (Emitting) {
      const std::string message = "RowDispatch: the window program of " + row_dispatch::memberName(dispatch_) +
                                  " reached emission unadmitted: " + why.text();
      THROW_EXCEPTION(message.c_str());
    }
    if (refusal_.empty()) refusal_ = why;
  }

  void token(TensorOp op) {
    if (!admitting() || !refusal_.empty()) return;
    const RouteVerdict why = kernel_templates::requireTokens(tables_.tensors, {op});
    if (!why.empty()) refuse(why);
  }

  void exact(LongType n) {
    if (n > (LongType{1} << 53) || n < -(LongType{1} << 53))
      refuse("the window constant " + std::to_string(n) + " has no exact FILL constant");
  }

  void bind(DataType compute, DataType storage) {
    boundCompute_ = compute;
    boundStorage_ = storage;
    if (admitting() && refusal_.empty()) {
      const DeviceProfile& device = row_dispatch::admissionDevice(dispatch_);
      // A hardware limit: on a lane that supplies uncomputable precision the
      // slot runs as a native region (suppliedTokenOf reads this sentinel).
      if (!device.computesIn(compute) && tables_.exprs.suppliesUncomputablePrecision())
        refuse(admissionSuppliesComputeType(tables_.exprs.laneName(), compute));
      else if (!device.computesIn(compute))
        refuse("device " + device.deviceId + " does not compute in " + DataTypeUtils::asString(compute));
      else if (compute == DataType::INT64 && !device.hasOrLegalizes(DeviceCapability::INT64))
        refuse("device " + device.deviceId + " has no 64-bit integer arithmetic for window coordinates");
    }
    LaneTypes types = dispatchLaneTypes(dispatch_, stage_);
    types.row = nullptr;
    types.compute = compute;
    types.storage = storage;
    types.scalars.clear();
    const RouteVerdict why = bindLaneTypes(lane_, types);
    if (!why.empty()) refuse(why);
  }

  void sameTypes(const std::vector<Value>& carried, const std::vector<Value>& next) {
    if (carried.size() != next.size()) {
      refuse("a window LOOP body changes its carried count");
      return;
    }
    for (size_t i = 0; i < carried.size(); ++i)
      if (carried[i].type != next[i].type) refuse("a window LOOP body changes a carried type");
  }

  // ── tokens and graphs, in the bound types ──

  LaneValue fill(double constant) {
    token(TensorOp::FILL);
    if (admitting()) return LaneValue{};
    return emitter_.fill({}, constant);
  }
  LaneValue broadcast(const LaneValue& value) {
    token(TensorOp::BROADCAST);
    if (admitting()) return value;
    return emitter_.broadcast(value, shape_);
  }
  LaneValue widen(const LaneValue& value, DataType storage) {
    token(TensorOp::WIDEN);
    if (admitting()) return value;
    return emitter_.widen(value, storage);
  }
  LaneValue narrow(const LaneValue& value, DataType to, DataType from) {
    token(TensorOp::NARROW);
    if (admitting()) return value;
    return emitter_.narrow(value, to, from);
  }
  LaneValue map(const ExprGraph& graph, const std::vector<LaneValue>& inputs) {
    token(TensorOp::BROADCAST);
    // The ask is the next use of the stage's list: the same graph over the same INPUT count in the
    // type the lane is bound to now. Admission asks, and emission maps, the list's own graph.
    const WindowGraphUse& use = consume(WindowUseKind::GRAPH);
    if (use.inputs != static_cast<int>(inputs.size()) || use.type != boundCompute_ ||
        use.type != boundStorage_ || !row_dispatch::sameGraphStructure(use.graph, graph)) {
      const std::string message = "RowDispatch: the window program of " + row_dispatch::memberName(dispatch_) +
                                  " asked a graph that windowGraphUses states otherwise at use " +
                                  std::to_string(next_ - 1) + " (" + use.what + ")";
      THROW_EXCEPTION(message.c_str());
    }
    if (admitting()) {
      if (refusal_.empty()) {
        const RouteVerdict why = kernel_templates::admitGraph(lane_, tables_.exprs, use.graph, use.inputs);
        if (!why.empty()) refuse(why);
      }
      return LaneValue{};
    }
    return emitter_.map(use.graph, inputs, shape_);
  }

  // A FLOAT32 value rounded to `type`'s storage and widened back.
  LaneValue round(const LaneValue& value, DataType type) {
    bind(DataType::FLOAT32, DataType::FLOAT32);
    const LaneValue raw = narrow(value, type, DataType::FLOAT32);
    bind(DataType::FLOAT32, type);
    return widen(raw, type);
  }

  Value arithmetic(const ExprGraph& graph, const std::vector<Value>& inputs) {
    const DataType type = inputs.empty() ? DataType::UNKNOWN : inputs.front().type;
    for (const Value& input : inputs)
      if (input.type != type || type == DataType::BOOL)
        refuse("a window expression's operands are not one numeric type");
    const DataType rep = representationOf(type);
    bind(rep, rep);
    std::vector<LaneValue> values;
    for (const Value& input : inputs) values.push_back(input.value);
    LaneValue result = map(graph, values);
    if (roundsToStorage(type)) result = round(result, type);
    return {result, type};
  }

  Value compare(ExprOp op, const std::vector<Value>& inputs) {
    if (inputs.size() != 2 || inputs[0].type != inputs[1].type || inputs[0].type == DataType::BOOL)
      refuse("a window comparison's operands are not one numeric type");
    const DataType rep = representationOf(inputs.at(0).type);
    bind(rep, rep);
    const ExprGraph g = windowCompareGraph(op);
    LaneValue result = map(g, {inputs[0].value, inputs[1].value});
    if (rep != DataType::INT64) result = narrow(result, DataType::INT64, rep);
    return {result, DataType::BOOL};
  }

  Value logical(ExprOp op, const std::vector<Value>& inputs) {
    for (const Value& input : inputs)
      if (input.type != DataType::BOOL) refuse("a window logical operand is not a predicate");
    bind(DataType::INT64, DataType::INT64);
    const ExprGraph g = windowLogicalGraph(op);
    std::vector<LaneValue> values;
    for (const Value& input : inputs) values.push_back(input.value);
    return {map(g, values), DataType::BOOL};
  }

  // ── positions and streams ──

  Value position() {
    bind(DataType::INT64, DataType::INT64);
    token(TensorOp::OFFSET);
    // The stage list's OFFSET ask (windowGraphUses): the stage's rows, scales {1}, base 0, INT64.
    const WindowGraphUse& use = consume(WindowUseKind::OFFSET);
    if (use.type != boundCompute_ || use.type != boundStorage_ || use.shape != shape_) {
      const std::string message = "RowDispatch: the window position of " + row_dispatch::memberName(dispatch_) +
                                  " is asked over a space windowGraphUses states otherwise";
      THROW_EXCEPTION(message.c_str());
    }
    // The OFFSET's central admission in the INT64 bound for it, so
    // Emitter::offset's span check is unreachable for an admitted window.
    if (admitting() && refusal_.empty()) {
      const RouteVerdict why = kernel_templates::admitOffset(lane_, tables_, use.shape, use.scales, 0, use.type);
      if (!why.empty()) refuse(why);
    }
    if (admitting()) return {LaneValue{}, DataType::INT64};
    return {emitter_.offset(use.shape, use.scales, 0), DataType::INT64};
  }

  // Stream 0 is the image (pooling x / resize image), stream 1 pooling's
  // gradO, stream 2 the stage's first scratch (the winning taps).
  void bindStream(int stream) {
    for (int bound : streams_)
      if (bound == stream) return;
    streams_.push_back(stream);
    DispatchIO<Lane>* pio = io_;
    if (stream == 2) {
      const int scratchSlot = pio->scratchSlot(stage_.scratch.at(0));
      lane_.bindStream(2, [pio, scratchSlot](Index at, char) -> LaneValue {
        return pio->lane.loadScratch(scratchSlot, at);
      });
      return;
    }
    const std::vector<LongType> shape = dispatch_.slot.inputs.at(static_cast<size_t>(stream)).shape;
    lane_.bindStream(stream, [pio, stream, shape](Index at, char order) -> LaneValue {
      return pio->read(stream, row_dispatch::coordinatesOf(shape, at, order, *pio));
    });
  }
};

}  // namespace window_family

template <typename Lane>
RouteVerdict admitFamilyStage(FamilyTag<RowProgramKind::WINDOW>, Lane& lane, const KernelLane<Lane>& tables,
                             const RowDispatch& dispatch, const KernelStages& stages, size_t stage) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    return std::string(tables.tensors.laneName()) +
           " holds whole tensors; the window program addresses one position per invocation";
  } else {
    window_family::Walk<Lane, false> walk(lane, tables, dispatch, stages.stages.at(stage), nullptr);
    walk.run(std::function<void()>());
    return walk.refusal();
  }
}

template <typename Lane>
void emitFamilyStage(FamilyTag<RowProgramKind::WINDOW>, Lane& lane, const KernelLane<Lane>& tables,
                     const RowDispatch& dispatch, const KernelStages& stages, size_t stage, DispatchIO<Lane>& io,
                     const std::function<void()>& epilogue) {
  if constexpr (LaneWholeSpace<Lane>::value) {
    THROW_EXCEPTION("RowDispatch: the window program reached a whole-tensor lane admission declines");
  } else {
    if (stages.stages.at(stage).rows == 0) return;
    window_family::Walk<Lane, true> walk(lane, tables, dispatch, stages.stages.at(stage), &io);
    walk.run(epilogue);
  }
}

}  // namespace kernelspec
}  // namespace sd

// attention_whole::admit / emit (declared above, before admitFamilyStage names them): the whole-tensor
// composition, defined here at global scope because it reads every template this header defines.
#include <graph/kernelspec/AttentionWholeTemplates.h>

#endif  // LIBND4J_KERNELSPEC_ATTENTION_STAGE_HOOKS_H
