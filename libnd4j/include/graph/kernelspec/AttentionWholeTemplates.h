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

// ATTENTION on a whole-tensor lane: ONE stage of whole tensors composed over the primitives the
// lane's tables declare, driven by the one AttentionContract. A whole-space lane (MLX, StableHLO,
// the reference lane, ...) holds an operand as one tensor, so the per-(batch, head) row walk of
// emitHostRows / emitDeviceBlockRows has nothing to address; the composition below is the same
// computation expressed over whole tensors, and never a vendor fused scaled-dot-product primitive.
//
//   Q, K, V  -> [B, H, S, F]   READ + WIDEN, then RESHAPE / PERMUTE per the contract's layout
//                              (BSHD, packed [B, S, H*F], channel-first [B, (H,) F, S]); a split
//                              past / current KV buffer (ONNX past_key / past_value) is gathered
//                              into the present layout with OFFSET + TAKE
//   GQA                        K and V BROADCAST over the query heads of each KV head (the native
//                              tile), RESHAPE into [B, H, S, F]
//   logits = rounded(scaled(CONTRACT(Q, K)))      the QK^T contraction in the declared TILED_DOT
//                              association, scaled by the contract's scale (attentionScaledDot); where
//                              native's workspace GEMM scales each query element before its product
//                              (attentionWholeScalesQuery) rounded(CONTRACT(scaled(Q), K))
//   + bias                     BROADCAST of the additive bias to the logits, rounded the way native
//                              stores its work buffer (the query's storage type)
//   mask                       the key exclusion (attentionKeyExcludedGraph, causal diagonal and
//                              sliding window) over [Sq, Sk] positions in the INT64 coordinate
//                              region, BROADCAST over (B, H), picked as softmaxMaskedScore (-inf)
//   (max, mass)                the two ordered passes the device lanes already state
//                              (attentionDeviceMassPasses): MAX of the logits, then the SUM of
//                              softmaxWeight(logit, max), ascending key order, through the lane's
//                              own REDUCE (or the central ReduceOrder expansion of it)
//   P@V                        CONTRACT(weight * 2^-e, V) times softmaxInverseMass(mass) * 2^e, the
//                              host row kernel's binary-scaled numerator (attentionHostRowGraphs); where
//                              native takes forward3D's host workspace (attentionWholeForwardRoute)
//                              CONTRACT(probability, V) of the probabilities stored in the query's type
//   outputs                    the attended values back into the output's layout; the optional
//                              present K / V (the BHSD K and V), logits and scores (weight *
//                              inverse mass) of dot_product_attention_v2 / onnx_multi_head_attention
//
// The scalar steps map the host row program's OWN graphs (attentionHostRowGraphs), the mass folds
// in ascending key order exactly as native's cpuMaskedRowSoftmax_ does, and the numerator is
// native's: a softmax weight is never normalized before P@V, except where native's forward3D
// normalizes it (attentionWholeForwardRoute). What differs from native is declared:
// the two contractions run in the lane's TILED_DOT association (the K-order-free relaxation every
// MATMUL on a whole-space lane already carries: a vendor dot chooses its own K order), and the
// exponential carries the central transcendental bound (exprCompositionApproximateUlpBound(EXP)).
// The q . k contraction also states native's own association (TensorTokenArgs::contractLanes, the
// build's attentionDotLanes()), which only a lane that folds the contraction itself honors: the
// reference lane, so the oracle reproduces native's dot bit for bit and agrees with its streamed
// presentation of the same row.
//
// Three rows beyond the plain one are the same composition with a few more central steps:
//   projected                  a multi_head_dot_product_attention row (Wq / Wk / Wv / Wo): the raw channel-first
//                              [B, nIn, S] Q, K and V reach their heads through one batched CONTRACT each, in native's
//                              multiHeadProject order (the input features ascending, the matmul's own association) and
//                              rounded through the storage type native stores them in; the attended values (stored in
//                              the query's type) leave through a fourth CONTRACT against Wo, laid out [B, O, Sq]
//   wider bias                 native applies the first seqK columns of a bias with more: OFFSET coordinate grids over
//                              the part that applies and a TAKE of the operand at the flat positions biasAtGraph
//                              computes (READ takes a dense prefix, never a column prefix)
//   in-place KV cache          dot_product_attention_v2's kvInPlaceWrite: the current window's row r lands in cache
//                              row position + r where that lies inside the cache. Addressed from the destination: cache
//                              row c takes the window's row c - position when it lies in [0, curSeq) (windowAtGraph
//                              TAKE, windowHitGraph), else keeps its own value, through the same select the
//                              per-position write uses; the updated cache is written ONCE into the aliased cache
//                              operand (DispatchIO::writeInput with no coordinates, the lane's in-place-written-input
//                              write) and attended over, its causal / cap exclusion reading the position as a grid
//                              (attentionCacheKeyExcludedGraph)
//
// Declined, with the exact reason planOf / admit state: an operand layout / rank / dtype / bias or aux output
// outside the contract's geometry, a lane without the in-place-written-input write on an active KV cache, and
// whatever the lane's own tables cannot express.
//
// Included only from AttentionStageHooks.h, after its namespaces close.

#ifndef LIBND4J_KERNELSPEC_ATTENTION_WHOLE_TEMPLATES_H
#define LIBND4J_KERNELSPEC_ATTENTION_WHOLE_TEMPLATES_H

#ifndef LIBND4J_KERNELSPEC_ATTENTION_STAGE_HOOKS_H
#error "AttentionWholeTemplates.h is included only from AttentionStageHooks.h"
#endif

#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {
namespace attention_whole {

// The arithmetic the composition maps, built once from the contract: the host row program's graphs
// (attentionHostRowGraphs), the key-exclusion predicate when some key is excluded, and the
// past / current pick when the K/V buffer is split.
struct Graphs {
  attention_family::AttentionHostRowGraphs g;
  // The key exclusion, a predicate: INPUT(0) the query row, INPUT(1) the key; an in-place cache's
  // (attentionCacheKeyExcludedGraph) also takes the cache position as INPUT(2).
  ExprGraph excluded;
  // attentionCacheWriteSelectGraph: INPUT(0) where INPUT(2) holds, else INPUT(1): the past / current pick of a
  // split buffer, the written / existing pick of an in-place cache.
  ExprGraph pick;
  // A projected or channel-first row (attentionForwardRunsStagedProgram) is native's dot_product_attention:
  // matmul(keys, queries, transX), `weights /= sqrt(D)`, the softmax OP, then matmul(values, weights) -- the staged
  // native-mirror program every per-position lane runs (dispatchAttentionFwdStages). Its arithmetic is that
  // program's own steps: SCALE_LOGITS (empty without the normalization iArg), EXPONENTIALS, PROBABILITIES and the
  // two softmax folds below; never the fused rows' scaled dot, binary-scaled numerator and output scale.
  bool staged = false;
  ExprGraph stagedScale;
  ExprGraph stagedExponential;
  ExprGraph stagedProbability;
  // Native's FlashAttentionHelper::cpuAttentionFromLogits_ (FlashAttentionHelper.cpp:546-579, taken on a host build
  // whenever forward4D runs the workspace path, i.e. attentionWholeDotLanes == 1) evaluates unscaled
  // (weight @ V) * inverseMass first so subnormal V terms keep every mantissa bit, and falls back elementwise to the
  // 2^-e binary-scaled numerator only where the unscaled result is non-finite: isfinite(unscaled) ? unscaled : scaled.
  // Empty on every other route (staged, forward3D, cpuDecode4D_).
  ExprGraph finiteFallback;
  // dot_product_attention_v2 value mask exclusion bias: 0 -> -inf, non-zero -> 0 (cpuMaskExclusionBias_).
  ExprGraph valueMaskExclusion;
  // The row max and the mass along the key axis, folded in `order`: attentionDeviceMassPasses in the trivial
  // sequential order cpuMaskedRowSoftmax_ folds; for a staged row its ROW_MAX and ROW_MASS steps
  // (rowSoftmaxMaxCandidate / rowSoftmaxMax, then rowSoftmaxExponential summed and floored) in their declared
  // softmax row block order.
  std::vector<ReducePass> passes;
  ReduceOrder order{1, 1, 1, 0};
};

inline Graphs graphsOf(const RowDispatch& d, const Plan& p) {
  Graphs graphs;
  graphs.g = attention_family::attentionHostRowGraphs(d.attention);
  graphs.passes = attention_family::attentionDeviceMassPasses();
  if (attentionForwardRunsStagedProgram(d.attention)) {
    // planOf declines a row whose staged program does not plan.
    const AttentionBpStages program = dispatchAttentionFwdStages(d, LaneTableTraits{});
    const AttentionBpStep* rowMax = nullptr;
    const AttentionBpStep* rowMass = nullptr;
    for (size_t i = 0; i < program.parts.size() && i < program.steps.size(); ++i) {
      const AttentionBpStep& step = program.steps[i];
      switch (program.parts[i]) {
        case AttentionBpPart::SCALE_LOGITS: graphs.stagedScale = step.math.body; break;
        case AttentionBpPart::ROW_MAX: rowMax = &step; break;
        case AttentionBpPart::EXPONENTIALS: graphs.stagedExponential = step.math.body; break;
        case AttentionBpPart::ROW_MASS: rowMass = &step; break;
        case AttentionBpPart::PROBABILITIES: graphs.stagedProbability = step.math.body; break;
        default: break;
      }
    }
    if (rowMax == nullptr || rowMass == nullptr || graphs.stagedExponential.empty() ||
        graphs.stagedProbability.empty())
      THROW_EXCEPTION("attention_whole::graphsOf: the staged native-mirror program states no softmax");
    graphs.staged = true;
    graphs.passes = {reducePass(ReduceMonoid::MAX, rowMax->math.identity, rowMax->math.body, rowMax->math.finish),
                     reducePass(ReduceMonoid::SUM, rowMass->math.identity, graphs.stagedExponential,
                                rowMass->math.finish)};
    graphs.order = rowMass->order;
  }
  if (p.bounded)
    graphs.excluded = p.cacheWrite ? attention_family::attentionCacheKeyExcludedGraph(d.attention)
                                   : attention_family::attentionKeyExcludedGraph(d.attention);
  if (p.dual || p.cacheWrite) graphs.pick = attention_family::attentionCacheWriteSelectGraph(d.attention);
  if (!graphs.staged && attention_family::attentionWholeForwardRoute(d) == AttentionForwardRoute::FORWARD4D &&
      attention_family::attentionWholeDotLanes(d) == 1) {
    graphs.finiteFallback = exprGraphOf([](ExprGraph& g) {
      const Expr unscaled = g.input(0);
      const Expr scaled = g.input(1);
      return select(eq(unscaled - unscaled, g.c(0.0)), unscaled, scaled);
    });
  }
  if (p.valueMask >= 0) {
    graphs.valueMaskExclusion = exprGraphOf([](ExprGraph& g) {
      return select(eq(g.input(0), g.c(0.0)), g.c(-std::numeric_limits<double>::infinity()), g.c(0.0));
    });
  }
  return graphs;
}

// The flat position, in the past buffer [B, kvH, pastSeq, F], of (batch, kvHead, key row, feature):
// INPUT(0..3). The row is clamped into the buffer, so the position a current-buffer row asks of the
// past buffer is still a valid address (the pick discards that value).
inline ExprGraph pastAtGraph(const Plan& p, LongType features) {
  return exprGraphOf([&](ExprGraph& g) {
    const Expr b = g.input(0);
    const Expr h = g.input(1);
    const Expr s = g.input(2);
    const Expr f = g.input(3);
    const Expr row = min(s, g.c(static_cast<double>(p.pastSeq - 1)));
    return ((b * g.c(static_cast<double>(p.kvHeads)) + h) * g.c(static_cast<double>(p.pastSeq)) + row) *
               g.c(static_cast<double>(features)) +
           f;
  });
}

// The flat position, in the current K/V [B, curSeq, kvH, F] (a packed [B, curSeq, kvH * F] has the same
// order), of the same (batch, kvHead, key row, feature): the row rebased past the past buffer and
// clamped, so a past row's position is still a valid address.
inline ExprGraph curAtGraph(const Plan& p, LongType features) {
  return exprGraphOf([&](ExprGraph& g) {
    const Expr b = g.input(0);
    const Expr h = g.input(1);
    const Expr s = g.input(2);
    const Expr f = g.input(3);
    const Expr row = max(s - g.c(static_cast<double>(p.pastSeq)), g.c(0.0));
    return ((b * g.c(static_cast<double>(p.curSeq)) + row) * g.c(static_cast<double>(p.kvHeads)) + h) *
               g.c(static_cast<double>(features)) +
           f;
  });
}

// Whether key row INPUT(0) comes from the past buffer: a predicate. The ONE declaration of the segment
// predicate: the device-block fold and this composition map the same graph.
inline ExprGraph fromPastGraph(const Plan& p) { return attention_family::attentionKeyFromPastGraph(p.pastSeq); }

// The flat position, in the bias operand (its rank-4 form [bB, bH, bS, biasColumns], leading 1s only added to a
// rank-2 / rank-3 bias), of (batch, head, query row, key column): INPUT(0..3). The coordinates range over the
// part of the bias that applies (Plan::biasSliceShape: its own broadcast extents, the leading seqK columns), so
// the TAKE of this position is the column prefix.
inline ExprGraph biasAtGraph(const Plan& p) {
  const double heads = static_cast<double>(p.biasShape.at(1));
  const double rows = static_cast<double>(p.biasShape.at(2));
  const double columns = static_cast<double>(p.biasColumns);
  return exprGraphOf([heads, rows, columns](ExprGraph& g) {
    const Expr b = g.input(0);
    const Expr h = g.input(1);
    const Expr s = g.input(2);
    const Expr k = g.input(3);
    return ((b * g.c(heads) + h) * g.c(rows) + s) * g.c(columns) + k;
  });
}

// The in-place cache write, addressed from the DESTINATION: cache row INPUT(1) of (batch INPUT(0), kv head
// INPUT(2), feature INPUT(3)) holds the current window's row (cache row - position INPUT(4)). The flat position
// of that window row in the current K/V [B, curSeq, kvH, F] (a packed [B, curSeq, kvH * F] has the same order);
// the row is clamped into the window so a cache row the write does not reach is still a valid address (the
// pick discards that value). Native's kvInPlaceWriteBSHD_ writes window row r to cache row position + r when that
// lies inside the cache, which is this map's inverse.
inline ExprGraph windowAtGraph(const Plan& p, LongType features) {
  const double window = static_cast<double>(p.curSeq);
  const double heads = static_cast<double>(p.kvHeads);
  const double width = static_cast<double>(features);
  return exprGraphOf([window, heads, width](ExprGraph& g) {
    const Expr b = g.input(0);
    const Expr row = g.input(1);
    const Expr h = g.input(2);
    const Expr f = g.input(3);
    const Expr position = g.input(4);
    const Expr inWindow = min(max(row - position, g.c(0.0)), g.c(window - 1.0));
    return ((b * g.c(window) + inWindow) * g.c(heads) + h) * g.c(width) + f;
  });
}

// Whether cache row INPUT(0) is one the window writes: the whole window fits the cache (helpers/kv_window.h
// KvWindow::admits: 0 <= position <= C - curSeq; a refused window writes nothing, as native's kvInPlaceWriteBSHD) and
// position INPUT(1) <= row < position + curSeq. A predicate.
inline ExprGraph windowHitGraph(const Plan& p) {
  const double window = static_cast<double>(p.curSeq);
  const double maxStart = static_cast<double>(p.seqK - p.curSeq);
  return exprGraphOf([window, maxStart](ExprGraph& g) {
    const Expr position = g.input(1);
    const Expr distance = g.input(0) - position;
    const Expr fits = logicalAnd(position >= 0.0, position <= maxStart);
    return logicalAnd(fits, logicalAnd(distance >= g.c(0.0), distance < g.c(window)));
  });
}

// Whether cache position INPUT(0) is a window start the cache refuses (helpers/kv_window.h KvWindow::admits: the
// window fits when 0 <= position <= C - curSeq): the refusal the key cache's write claims the kernel status record for
// (writeCache). A predicate.
inline ExprGraph windowRefusedGraph(const Plan& p) {
  const double maxStart = static_cast<double>(p.seqK - p.curSeq);
  return exprGraphOf([maxStart](ExprGraph& g) {
    const Expr position = g.input(0);
    return logicalOr(position < 0.0, position > maxStart);
  });
}

// Admits `body` in the INT64 coordinate region every attention index computation runs in
// (attentionIndexRegionTypes), restoring `ambient` after: the first decline wins, a failed restore is
// reported only when nothing declined.
template <typename Lane, typename Body>
RouteVerdict inIndexRegion(Lane& lane, const LaneTypes& ambient, Body&& body) {
  RouteVerdict why = bindLaneTypes(lane, attention_family::attentionIndexRegionTypes(ambient));
  if (why.empty()) why = body();
  const RouteVerdict restored = bindLaneTypes(lane, ambient);
  return why.empty() ? restored : why;
}

// The unit-stride scales that make the OFFSET of an N-d shape its coordinate along `axis`.
inline std::vector<LongType> axisScales(size_t rank, size_t axis) {
  std::vector<LongType> scales(rank, 0);
  scales.at(axis) = 1;
  return scales;
}

// The compute type of the composition's one stage. dispatchLaneTypes of a non-projected attention row holds one
// uniform storage / compute (familyLaneTypes returns before it reads the stage's part), so the plan's single stage
// states it for the dispatch.
inline DataType computeOf(const RowDispatch& d) {
  return dispatchLaneTypes(d, KernelStage{-1, -1, 1, 0, {}}).compute;
}

// Whether the lane expands the composition's dense tile product (CONTRACT_EXPANDED_FOR_CALL of a whole attention
// row): its table offers no CONTRACT statement for the (compute, compute, compute) tuple on this device. The one
// predicate admission declines on and the conformance probe's per-call provider reads.
template <typename Lane>
bool contractExpands(const KernelLane<Lane>& tables, const RowDispatch& d, DataType compute) {
  SlotOperand operand;
  operand.type = compute;
  return contractExpandsFor(tables, row_dispatch::admissionDevice(d), MatmulProgramKind::TILED_DOT, {&operand, &operand},
                            compute, ContractGeometry::TILES, {denseContractSignature(compute, compute, compute)});
}

// ── admission ───────────────────────────────────────────────────────────────────────────────────

template <typename Lane>
RouteVerdict admit(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage) {
  const Plan p = planOf(d);
  if (!p.ok()) return p.reason;
  const LaneTypes ambient = dispatchLaneTypes(d, stage);
  RouteVerdict why = bindLaneTypes(lane, ambient);
  if (!why.empty()) return why;
  const DataType compute = ambient.compute;
  const std::string laneName = tables.tensors.laneName();

  // An active in-place KV cache writes its two cache operands: a whole-tensor lane writes each once, as the whole
  // updated cache tensor (DispatchIO::writeInput with no coordinates, KvCacheStageHooks.h's whole-space write), on a
  // lane that declares the in-place-written-input write and the output read-back it pairs with. The same gate
  // admitAttentionCacheWriteStage applies to the per-position presentation.
  if (p.cacheWrite) {
    if constexpr (!LaneInputWrite<Lane>::available) {
      return laneName + ": the in-place KV-cache write has no in-place-written-input write primitive on this lane";
    }
    // A device-memory lane's dispatch claims the kernel status record for a refused window (describeAttentionFamily):
    // the key cache's write claims it (writeCache), on a lane that states the claim (LaneKernelStatus).
    if (d.kernelStatusCode != 0) {
      if constexpr (!LaneKernelStatus<Lane>::available)
        return laneName + ": the whole-tensor in-place KV-cache write cannot claim the kernel status record for a "
                          "refused window on a lane without recordKernelStatus (KERNEL_STATUS_GAP)";
    }
  }

  // Every token the composition emits on every call: the operands' conversions, the layout moves, the
  // GQA expansion, the two contractions and the two ordered folds. A projected row's projections are the same
  // CONTRACT, with the same tokens around it.
  why = kernel_templates::requireTokens(tables.tensors, {TensorOp::WIDEN, TensorOp::NARROW, TensorOp::FILL,
                                                         TensorOp::BROADCAST, TensorOp::RESHAPE, TensorOp::PERMUTE,
                                                         TensorOp::CONTRACT});
  if (!why.empty()) return why;

  // Every storage conversion the emission runs, as the lane's conversion pairs: each operand WIDENed
  // from its own storage into the compute type, each output NARROWed back, and -- where the query's
  // storage is narrower than the compute type -- the logit rounded through that storage.
  for (int input : {p.query, p.key, p.value, p.pastKey, p.pastValue, p.bias, p.queryMask, p.valueMask, p.curKey,
                    p.curValue, p.wq, p.wk, p.wv, p.wo}) {
    if (input < 0) continue;
    why = tables.tensors.conversionRejection(TensorOp::WIDEN, d.slot.inputs.at(static_cast<size_t>(input)).type,
                                             compute);
    if (!why.empty()) return why;
  }
  for (int output : {p.output, p.presentKey, p.presentValue, p.scores, p.logits}) {
    if (output < 0) continue;
    why = tables.tensors.conversionRejection(TensorOp::NARROW, compute,
                                             d.slot.outputs.at(static_cast<size_t>(output)).type);
    if (!why.empty()) return why;
  }
  if (p.type != compute) {
    why = tables.tensors.conversionRejection(TensorOp::NARROW, compute, p.type);
    if (!why.empty()) return why;
  }

  // The two contractions: a dense tile product of compute-typed operands. A whole-space lane has no
  // per-element K recurrence to expand a contraction into, so one whose CONTRACT does not take this
  // tuple on this device declines rather than folding in a different association.
  if (contractExpands(tables, d, compute))
    return laneName + ": its CONTRACT does not take a dense " + DataTypeUtils::asString(compute) +
           " tile product on this device, and a whole-tensor lane has no per-element K recurrence to expand it into";
  why = tables.tensors.contractRejection(denseContractSignature(compute, compute, compute));
  if (!why.empty()) return why;

  // The scalar steps, as the host row program admits them, under the stage's own types.
  const Graphs graphs = graphsOf(d, p);
  struct Ask {
    const char* what;
    const ExprGraph* graph;
    int inputs;
  };
  std::vector<Ask> asks;
  if (graphs.staged) {
    if (!graphs.stagedScale.empty()) asks.push_back({"staged scale", &graphs.stagedScale, 1});
    asks.push_back({"staged exponential", &graphs.stagedExponential, 2});
    asks.push_back({"staged probability", &graphs.stagedProbability, 2});
  } else {
    asks = {{"scaled dot", &graphs.g.scaled, 1},        {"weight", &graphs.g.weight, 2},
            {"inverse mass", &graphs.g.inverseMass, 1}, {"numerator", &graphs.g.numerator, 1},
            {"output scale", &graphs.g.outputScale, 1}, {"output", &graphs.g.product, 2}};
    if (!graphs.finiteFallback.empty()) asks.push_back({"finite fallback", &graphs.finiteFallback, 2});
  }
  if (p.bias >= 0) asks.push_back({"bias", &graphs.g.biased, 2});
  if (p.valueMask >= 0) {
    asks.push_back({"value mask exclusion", &graphs.valueMaskExclusion, 1});
    if (p.bias < 0) asks.push_back({"bias", &graphs.g.biased, 2});
  }
  if (p.queryMask >= 0 && graphs.staged) asks.push_back({"output", &graphs.g.product, 2});
  if (p.bounded) asks.push_back({"masked score", &graphs.g.masked, 2});
  if (p.dual) asks.push_back({"past / current pick", &graphs.pick, 3});
  if (p.cacheWrite) asks.push_back({"cache write pick", &graphs.pick, 3});
  for (const Ask& ask : asks) {
    why = kernel_templates::admitGraph(lane, tables.exprs, *ask.graph, ask.inputs);
    if (!why.empty()) return std::string("attention ") + ask.what + ": " + why.text();
  }

  // The row max and the mass over the last axis (Graphs::passes in Graphs::order): the two passes native's
  // tile reduces (attentionDeviceMassPasses) in the sequential order cpuMaskedRowSoftmax_ folds them, or a
  // staged row's softmax-op folds in their row block order.
  kernel_templates::PassGeometry geometry;
  why = kernel_templates::admitGeometry(lane, tables, graphs.passes, p.scoresShape, {3}, p.seqK, &graphs.order,
                                        geometry);
  if (why.empty()) why = kernel_templates::admitPasses(lane, tables, graphs.passes, 1, false, &graphs.order);
  if (!why.empty()) return why;

  // The coordinates, in the INT64 region every attention index computation runs in: the key exclusion over
  // [Sq, Sk], the past / current gather of a split buffer, the leading columns of a wider bias, and the in-place
  // cache's window gather (the cache position is read once and carried to every coordinate as a broadcast grid).
  const bool biasPrefix = p.bias >= 0 && p.biasColumns > p.seqK;
  if (p.bounded || p.dual || biasPrefix || p.cacheWrite) {
    why = kernel_templates::requireTokens(tables.tensors, {TensorOp::OFFSET});
    if (why.empty() && (p.dual || biasPrefix || p.cacheWrite))
      why = kernel_templates::requireTokens(tables.tensors, {TensorOp::TAKE});
    if (!why.empty()) return why;
    why = inIndexRegion(lane, ambient, [&]() -> RouteVerdict {
      const DataType index = lane.boundCompute();
      RouteVerdict inner;
      if (p.cacheWrite)
        inner = tables.tensors.conversionRejection(TensorOp::WIDEN, d.slot.inputs.at(static_cast<size_t>(p.position)).type,
                                                   index);
      if (inner.empty() && p.bounded) {
        inner = kernel_templates::admitOffset(lane, tables, p.maskShape, axisScales(2, 0), 0, index);
        if (inner.empty()) inner = kernel_templates::admitOffset(lane, tables, p.maskShape, axisScales(2, 1), 0, index);
        if (inner.empty())
          inner = kernel_templates::admitGraph(lane, tables.exprs, graphs.excluded, p.cacheWrite ? 3 : 2, true);
      }
      if (inner.empty() && p.dual) {
        for (LongType features : {p.headDim, p.valueDim}) {
          const std::vector<LongType> shape{p.batch, p.kvHeads, p.seqK, features};
          for (size_t axis = 0; inner.empty() && axis < 4; ++axis)
            inner = kernel_templates::admitOffset(lane, tables, shape, axisScales(4, axis), 0, index);
          if (inner.empty()) inner = kernel_templates::admitGraph(lane, tables.exprs, pastAtGraph(p, features), 4);
          if (inner.empty()) inner = kernel_templates::admitGraph(lane, tables.exprs, curAtGraph(p, features), 4);
          if (!inner.empty()) break;
        }
        if (inner.empty()) inner = kernel_templates::admitGraph(lane, tables.exprs, fromPastGraph(p), 1, true);
      }
      if (inner.empty() && biasPrefix) {
        for (size_t axis = 0; inner.empty() && axis < 4; ++axis)
          inner = kernel_templates::admitOffset(lane, tables, p.biasSliceShape, axisScales(4, axis), 0, index);
        if (inner.empty()) inner = kernel_templates::admitGraph(lane, tables.exprs, biasAtGraph(p), 4);
      }
      if (inner.empty() && p.cacheWrite) {
        for (LongType features : {p.headDim, p.valueDim}) {
          const std::vector<LongType> shape{p.batch, p.seqK, p.kvHeads, features};
          for (size_t axis = 0; inner.empty() && axis < 4; ++axis)
            inner = kernel_templates::admitOffset(lane, tables, shape, axisScales(4, axis), 0, index);
          if (inner.empty()) inner = kernel_templates::admitGraph(lane, tables.exprs, windowAtGraph(p, features), 5);
          if (!inner.empty()) break;
        }
        if (inner.empty()) inner = kernel_templates::admitGraph(lane, tables.exprs, windowHitGraph(p), 2, true);
        if (inner.empty() && d.kernelStatusCode != 0)
          inner = kernel_templates::admitGraph(lane, tables.exprs, windowRefusedGraph(p), 1, true);
      }
      return inner;
    });
    if (!why.empty()) return std::string("attention coordinates: ") + why.text();
  }
  return RouteVerdict::admit();
}

// ── emission ────────────────────────────────────────────────────────────────────────────────────

template <typename Lane>
typename Lane::Value permute(const kernel_templates::Emitter<Lane>& e, const typename Lane::Value& value,
                             const std::vector<int>& axes) {
  TensorTokenArgs<typename Lane::Value> args;
  args.op = TensorOp::PERMUTE;
  args.operands = {value};
  args.axes = axes;
  return e.one(std::move(args));
}

// An operand as [B, heads, seq, features] in the compute type: READ widened from its storage, a packed
// [B, S, H * F] split into its heads, then the layout's own PERMUTE ([B, S, H, F] -> [B, H, S, F], or
// the channel-first [B, H, F, S] -> [B, H, S, F]).
template <typename Lane>
typename Lane::Value toBhsd(const kernel_templates::Emitter<Lane>& e, const typename Lane::Value& stored,
                            DataType storage, int rank, bool channelFirst, LongType batch, LongType heads,
                            LongType seq, LongType features) {
  typename Lane::Value value = e.widen(stored, storage);
  if (channelFirst) {
    if (rank == 3) value = e.reshape(value, {batch, 1, features, seq});
    return permute<Lane>(e, value, {0, 1, 3, 2});
  }
  if (rank == 3) value = e.reshape(value, {batch, seq, heads, features});
  return permute<Lane>(e, value, {0, 2, 1, 3});
}

// [B, kvH, S, F] -> [B, H, S, F]: every KV head repeated for its group of query heads (head h reads KV
// head h / group), the tile native's GQA expansion copies.
template <typename Lane>
typename Lane::Value expandHeads(const kernel_templates::Emitter<Lane>& e, const typename Lane::Value& value,
                                 const Plan& p, LongType features) {
  const typename Lane::Value split = e.reshape(value, {p.batch, p.kvHeads, 1, p.seqK, features});
  const typename Lane::Value tiled = e.broadcast(split, {p.batch, p.kvHeads, p.group, p.seqK, features});
  return e.reshape(tiled, {p.batch, p.heads, p.seqK, features});
}

// The K (or V) of a split buffer as [B, kvH, Sk, F] in the compute type: rows [0, pastSeq) read from the
// past buffer [B, kvH, pastSeq, F], the rest from the current rows [B, curSeq, kvH, F], each a TAKE at a
// flat position the INT64 index graphs compute from the output's own coordinates, picked by row.
template <typename Lane, typename Bind>
typename Lane::Value gatherPastCurrent(Lane& lane, const kernel_templates::Emitter<Lane>& e, DispatchIO<Lane>& io,
                                       const RowDispatch& d, const LaneTypes& ambient, const Plan& p, int pastInput,
                                       int currentInput, LongType features, const Bind& bind) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  const std::vector<LongType> shape{p.batch, p.kvHeads, p.seqK, features};
  DispatchIO<Lane>* pio = &io;
  for (int input : {pastInput, currentInput})
    lane.bindStream(input, [pio, input](Index, char) -> Value { return pio->read(input, {}); });
  bind(attention_family::attentionIndexRegionTypes(ambient));
  std::vector<Value> coordinates;
  for (size_t axis = 0; axis < 4; ++axis) coordinates.push_back(e.offset(shape, axisScales(4, axis), 0));
  const Value pastAt = e.map(pastAtGraph(p, features), coordinates, shape);
  const Value currentAt = e.map(curAtGraph(p, features), coordinates, shape);
  const Value fromPast = e.map(fromPastGraph(p), {coordinates.at(2)}, shape);
  bind(ambient);
  const DataType storage = d.slot.inputs.at(static_cast<size_t>(pastInput)).type;
  const Value past = e.widen(e.take(pastInput, pastAt, shape, storage), storage);
  const Value current = e.widen(e.take(currentInput, currentAt, shape, storage), storage);
  const ExprRawInputs raw{DataType::UNKNOWN, DataType::UNKNOWN, DataType::BOOL};
  return e.map(attention_family::attentionCacheWriteSelectGraph(d.attention), {past, current, fromPast}, shape, &raw);
}

// A raw channel-first operand [B, nIn, S] projected into the heads: native's multiHeadProject
// (AttentionHelper.cpp:36-68, matmul [H * F, nIn] x [nIn, B * S] in the operand's type) as ONE batched CONTRACT over
// the input features in ascending order -- out[b, h, s, f] = sum over n of raw[b, n, s] * weight[h, f, n] -- the
// plain chain P@V's contraction uses, the operand and the weight each broadcast over the axis they do not carry.
// The result is rounded through the storage type native stores it in (`rounded`).
template <typename Lane, typename Round>
typename Lane::Value project(const kernel_templates::Emitter<Lane>& e, const typename Lane::Value& raw,
                             DataType rawStorage, const typename Lane::Value& weight, DataType weightStorage,
                             const Plan& p, LongType inputs, LongType seq, LongType features, DataType compute,
                             const ContractSignature& tuple, const Round& rounded) {
  using Value = typename Lane::Value;
  const Value columns = permute<Lane>(e, e.widen(raw, rawStorage), {0, 2, 1});  // [B, S, nIn]
  const Value left = e.broadcast(e.reshape(columns, {p.batch, 1, seq, inputs}), {p.batch, p.heads, seq, inputs});
  const Value right = e.broadcast(e.reshape(e.widen(weight, weightStorage), {1, p.heads, features, inputs}),
                                  {p.batch, p.heads, features, inputs});
  return rounded(e.contract(left, right, {p.batch, p.heads, seq, features}, -1, compute, tuple));
}

// The part of a bias wider than the key extent that applies, [bB, bH, bS, seqK] in the compute type: the bias's own
// broadcast extents and its leading seqK columns, a TAKE of the operand (flattened in C order) at the flat positions
// biasAtGraph computes from the slice's own coordinates. READ takes only a dense prefix, never a column prefix.
template <typename Lane, typename Bind>
typename Lane::Value takeBiasPrefix(Lane& lane, const kernel_templates::Emitter<Lane>& e, DispatchIO<Lane>& io,
                                    const LaneTypes& ambient, const Plan& p, DataType storage, const Bind& bind) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  DispatchIO<Lane>* pio = &io;
  const int input = p.bias;
  lane.bindStream(input, [pio, input](Index, char) -> Value { return pio->read(input, {}); });
  bind(attention_family::attentionIndexRegionTypes(ambient));
  std::vector<Value> coordinates;
  for (size_t axis = 0; axis < 4; ++axis) coordinates.push_back(e.offset(p.biasSliceShape, axisScales(4, axis), 0));
  const Value at = e.map(biasAtGraph(p), coordinates, p.biasSliceShape);
  bind(ambient);
  return e.widen(e.take(input, at, p.biasSliceShape, storage), storage);
}

// The cache position (a one-element INT64 operand, rank 0 or 1) as a grid of `shape`, in the INT64 index region the
// caller has bound: read once, widened, and broadcast next to the coordinate grids.
template <typename Lane>
typename Lane::Value positionGrid(const kernel_templates::Emitter<Lane>& e, DispatchIO<Lane>& io, const RowDispatch& d,
                                  const Plan& p, const std::vector<LongType>& shape) {
  const DataType storage = d.slot.inputs.at(static_cast<size_t>(p.position)).type;
  const std::vector<LongType> ones(shape.size(), 1);
  return e.broadcast(e.reshape(e.widen(io.read(p.position, {}), storage), ones), shape);
}

// One in-place KV cache after the write, [B, C, kvH, F] (BHSD: [B, kvH, C, F]) in the compute type, written back once into
// its operand.
// Native's kvInPlaceWriteBSHD_ (kv_scatter.cpp:332-379) writes the current window's row r into cache row
// position + r when that lies inside the cache; addressed from the destination, cache row c takes the window's row
// c - position when that lies in [0, curSeq) and keeps its own value otherwise. That is one TAKE of the window at the
// flat positions windowAtGraph computes, one pick (attentionCacheWriteSelectGraph, the same select the per-position
// presentation uses) between the window's value and the cache's own where windowHitGraph holds, and ONE whole-tensor
// write into the aliased cache operand (DispatchIO::writeInput, no coordinates). A dispatch that claims the kernel
// status record (KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD) claims it in the key cache's write: the position read as one
// element, its refusal (windowRefusedGraph) and the largest admissible start C - curSeq. The value cache's write
// refuses the same window, so one claim names the call, as native's kvInPlaceWriteBSHD does.
template <typename Lane, typename Bind>
typename Lane::Value writeCache(Lane& lane, const kernel_templates::Emitter<Lane>& e, DispatchIO<Lane>& io,
                                const RowDispatch& d, const LaneTypes& ambient, const Plan& p, int cacheInput,
                                int windowInput, LongType features, const Bind& bind) {
  using Value = typename Lane::Value;
  using Index = typename Lane::Index;
  // The cache's layout: BSHD [B, C, kvH, F] (dot_product_attention_v2) or BHSD [B, kvH, C, F] (onnx_multi_head_attention's
  // in-place cache, AttentionContract::cacheBhsd): the cache rows are axis 1 of BSHD and axis 2 of BHSD.
  const bool bhsd = d.attention.cacheBhsd;
  const std::vector<LongType> shape = bhsd ? std::vector<LongType>{p.batch, p.kvHeads, p.seqK, features}
                                           : std::vector<LongType>{p.batch, p.seqK, p.kvHeads, features};
  DispatchIO<Lane>* pio = &io;
  lane.bindStream(windowInput, [pio, windowInput](Index, char) -> Value { return pio->read(windowInput, {}); });
  bind(attention_family::attentionIndexRegionTypes(ambient));
  const Value position = positionGrid<Lane>(e, io, d, p, shape);
  std::vector<Value> coordinates;
  for (size_t axis = 0; axis < 4; ++axis) coordinates.push_back(e.offset(shape, axisScales(4, axis), 0));
  // windowAtGraph reads (batch, cache row, kv head, feature): the row is the window's axis 1 of BSHD and axis 2 of BHSD.
  const Value row = coordinates.at(bhsd ? 2 : 1);
  const Value head = coordinates.at(bhsd ? 1 : 2);
  const Value windowAt = e.map(windowAtGraph(p, features), {coordinates.at(0), row, head, coordinates.at(3), position},
                               shape);
  const Value hit = e.map(windowHitGraph(p), {row, position}, shape);
  if (d.kernelStatusCode != 0 && cacheInput == p.key) {
    if constexpr (LaneKernelStatus<Lane>::available) {
      const std::vector<LongType> one{1};
      const Value start = positionGrid<Lane>(e, io, d, p, one);
      const Value refused = e.map(windowRefusedGraph(p), {start}, one);
      const Value maxStart = e.fill(one, static_cast<double>(p.seqK - p.curSeq));
      if (e.enter) e.enter();
      lane.recordKernelStatus(refused, d.kernelStatusCode, start, maxStart);
    } else {
      THROW_EXCEPTION("attention_whole: a lane without recordKernelStatus reached a cache write that claims the kernel "
                      "status record (KERNEL_STATUS_GAP)");
    }
  }
  bind(ambient);
  const DataType windowStorage = d.slot.inputs.at(static_cast<size_t>(windowInput)).type;
  const DataType cacheStorage = d.slot.inputs.at(static_cast<size_t>(cacheInput)).type;
  const Value incoming = e.widen(e.take(windowInput, windowAt, shape, windowStorage), windowStorage);
  const Value existing = e.widen(io.read(cacheInput, {}), cacheStorage);
  const ExprRawInputs raw{DataType::UNKNOWN, DataType::UNKNOWN, DataType::BOOL};
  const Value selected =
      e.map(attention_family::attentionCacheWriteSelectGraph(d.attention), {incoming, existing, hit}, shape, &raw);
  if constexpr (LaneInputWrite<Lane>::available) io.writeInput(cacheInput, {}, e.narrow(selected, cacheStorage, ambient.compute));
  return selected;
}

template <typename Lane>
void emit(Lane& lane, const KernelLane<Lane>& tables, const RowDispatch& d, const KernelStage& stage,
          DispatchIO<Lane>& io, const std::function<void()>& epilogue) {
  using Value = typename Lane::Value;
  const Plan p = planOf(d);
  if (!p.ok()) THROW_EXCEPTION(p.reason.c_str());
  const kernel_templates::Emitter<Lane> e{lane, tables};
  const LaneTypes ambient = dispatchLaneTypes(d, stage);
  const auto bind = [&](const LaneTypes& types) {
    const RouteVerdict why = bindLaneTypes(lane, types);
    if (!why.empty()) THROW_EXCEPTION(why.c_str());
  };
  bind(ambient);
  const DataType compute = ambient.compute;
  const DataType T = p.type;
  const Graphs graphs = graphsOf(d, p);
  const attention_family::AttentionHostRowGraphs& g = graphs.g;
  const auto storageOf = [&](int input) { return d.slot.inputs.at(static_cast<size_t>(input)).type; };
  const auto outputType = [&](int output) { return d.slot.outputs.at(static_cast<size_t>(output)).type; };
  // The value as native holds a logit it stored in the query's storage type (the scaled and the biased
  // logit live in the GEMM's work buffer): rounded through that storage, and the value itself when
  // the storage is the compute type.
  const auto rounded = [&](const Value& value) { return T == compute ? value : e.widen(e.narrow(value, T, compute), T); };

  const ContractSignature tuple = denseContractSignature(compute, compute, compute);
  Value query;
  Value key;
  Value value;
  if (p.projected) {
    // Q, K and V reach their heads through the Wq / Wk / Wv contractions of the raw channel-first operands.
    query = project<Lane>(e, io.read(p.query, {}), T, io.read(p.wq, {}), storageOf(p.wq), p, p.nInQ, p.seqQ, p.headDim,
                          compute, tuple, rounded);
    key = project<Lane>(e, io.read(p.key, {}), storageOf(p.key), io.read(p.wk, {}), storageOf(p.wk), p, p.nInK, p.seqK,
                        p.headDim, compute, tuple, rounded);
    value = project<Lane>(e, io.read(p.value, {}), storageOf(p.value), io.read(p.wv, {}), storageOf(p.wv), p, p.nInV,
                          p.seqK, p.valueDim, compute, tuple, rounded);
  } else {
    query = toBhsd<Lane>(e, io.read(p.query, {}), T, p.queryRank, p.channelFirst, p.batch, p.heads, p.seqQ, p.headDim);
    if (p.dual) {
      key = gatherPastCurrent(lane, e, io, d, ambient, p, p.pastKey, p.key, p.headDim, bind);
      value = gatherPastCurrent(lane, e, io, d, ambient, p, p.pastValue, p.value, p.valueDim, bind);
    } else if (p.cacheWrite) {
      // The caches after the window is written into them: native attends over the caches once kvInPlaceWrite has run
      // (dot_product_attention_v2.cpp:333-341), so the attention reads the updated tensors the write publishes. A BSHD
      // cache [B, C, kvH, F] is permuted to [B, kvH, C, F]; a BHSD cache is already in that layout.
      key = writeCache(lane, e, io, d, ambient, p, p.key, p.curKey, p.headDim, bind);
      if (storageOf(p.key) != T) key = rounded(key);
      value = writeCache(lane, e, io, d, ambient, p, p.value, p.curValue, p.valueDim, bind);
      if (storageOf(p.value) != T) value = rounded(value);
      if (!d.attention.cacheBhsd) {
        key = permute<Lane>(e, key, {0, 2, 1, 3});
        value = permute<Lane>(e, value, {0, 2, 1, 3});
      }
    } else {
      key = toBhsd<Lane>(e, io.read(p.key, {}), storageOf(p.key), p.keyRank, p.channelFirst, p.batch, p.kvHeads, p.seqK,
                         p.headDim);
      if (storageOf(p.key) != T) key = rounded(key);
      value = toBhsd<Lane>(e, io.read(p.value, {}), storageOf(p.value), p.valueRank, p.channelFirst, p.batch, p.kvHeads,
                           p.seqK, p.valueDim);
      if (storageOf(p.value) != T) value = rounded(value);
    }
  }
  // present_key / present_value: the BHSD K and V before the head expansion, copies of values that
  // were stored in the query's type.
  if (p.presentKey >= 0) io.write(p.presentKey, {}, e.narrow(key, outputType(p.presentKey), compute));
  if (p.presentValue >= 0) io.write(p.presentValue, {}, e.narrow(value, outputType(p.presentValue), compute));
  if (p.group > 1) {
    key = expandHeads<Lane>(e, key, p, p.headDim);
    value = expandHeads<Lane>(e, value, p, p.valueDim);
  }

  // logits = rounded(scaled(Q K^T)) [+ bias, rounded again], the excluded keys at softmaxMaskedScore.
  // The q . k contraction states the K association native runs for THIS call (attentionWholeDotLanes: the host
  // row kernel's interleaved partial sums only where native takes that kernel, else one ascending chain, as the
  // workspace GEMM and a device build fold it); P@V is native's plain ascending-t chain. A vendor contraction is
  // free to choose its own order within either (TILED_DOT); the lane that folds the contraction itself
  // reproduces native's. A staged row's logit is matmul(keys, queries, transX) -- one ascending chain stored in
  // the query's storage -- then its SCALE_LOGITS step (`weights /= sqrt(D)`), stored again.
  Value logits = [&]() -> Value {
    if (graphs.staged) {
      const Value dot = rounded(e.contract(query, key, p.scoresShape, -1, compute, tuple, 1));
      return graphs.stagedScale.empty() ? dot : rounded(e.map(graphs.stagedScale, {dot}, p.scoresShape));
    }
    if (attention_family::attentionWholeScalesQuery(d)) {
      // Native's Q K^T is manualBatchedGemm's dense path (helpers/ManualBatchedGemmAlpha.h): each query element is
      // scaled in the query's storage, then the ascending chain of its products with K.
      const Value scaledQuery = rounded(e.map(g.scaled, {query}, {p.batch, p.heads, p.seqQ, p.headDim}));
      return rounded(e.contract(scaledQuery, key, p.scoresShape, -1, compute, tuple,
                                attention_family::attentionWholeDotLanes(d)));
    }
    return rounded(e.map(g.scaled,
                         {e.contract(query, key, p.scoresShape, -1, compute, tuple,
                                     attention_family::attentionWholeDotLanes(d))},
                         p.scoresShape));
  }();
  if (p.bias >= 0) {
    // A bias as wide as the key extent is read whole; a wider one (native applies its leading seqK columns) is the
    // column prefix takeBiasPrefix gathers.
    Value bias;
    if (p.biasColumns > p.seqK) {
      bias = takeBiasPrefix(lane, e, io, ambient, p, storageOf(p.bias), bind);
    } else {
      bias = e.widen(io.read(p.bias, {}), storageOf(p.bias));
      if (p.biasRank != 4) bias = e.reshape(bias, p.biasShape);
    }
    logits = rounded(e.map(g.biased, {logits, e.broadcast(bias, p.scoresShape)}, p.scoresShape));
  }
  if (p.valueMask >= 0) {
    Value vm = e.widen(io.read(p.valueMask, {}), storageOf(p.valueMask));
    if (d.slot.inputs.at(static_cast<size_t>(p.valueMask)).shape != p.valueMaskShape)
      vm = e.reshape(vm, p.valueMaskShape);
    const Value keyBias = e.map(graphs.valueMaskExclusion, {vm}, p.valueMaskShape);
    logits = rounded(e.map(g.biased, {logits, e.broadcast(keyBias, p.scoresShape)}, p.scoresShape));
  }
  if (p.bounded) {
    bind(attention_family::attentionIndexRegionTypes(ambient));
    const Value row = e.offset(p.maskShape, axisScales(2, 0), 0);
    const Value column = e.offset(p.maskShape, axisScales(2, 1), 0);
    std::vector<Value> coordinates{row, column};
    // An in-place cache's exclusion reads the cache position as a third input (attentionCacheKeyExcludedGraph).
    if (p.cacheWrite) coordinates.push_back(positionGrid<Lane>(e, io, d, p, p.maskShape));
    const Value excluded = e.map(graphs.excluded, coordinates, p.maskShape);
    bind(ambient);
    const ExprRawInputs maskedRaw{DataType::UNKNOWN, DataType::BOOL};
    logits = e.map(g.masked, {logits, e.broadcast(excluded, p.scoresShape)}, p.scoresShape, &maskedRaw);
  }
  auto writeScoresOutput = [&](int outIdx, const Value& value) {
    const std::vector<LongType>& targetShape = d.slot.outputs.at(static_cast<size_t>(outIdx)).shape;
    const Value shaped = targetShape != p.scoresShape ? e.reshape(value, targetShape) : value;
    io.write(outIdx, {}, e.narrow(shaped, outputType(outIdx), compute));
  };
  if (p.logits >= 0) writeScoresOutput(p.logits, logits);

  // The row max and the mass (Graphs::passes in Graphs::order).
  kernel_templates::PassGeometry geometry;
  const RouteVerdict shaped = kernel_templates::admitGeometry(tables.tensors, graphs.passes, p.scoresShape, {3},
                                                              p.seqK, &graphs.order, geometry);
  if (!shaped.empty()) THROW_EXCEPTION(shaped.c_str());
  const std::vector<Value> folded =
      kernel_templates::runPasses(e, graphs.passes, geometry, &graphs.order, std::vector<Value>{logits});
  const Value rowMax = e.broadcast(e.reshape(folded.at(0), p.keptShape), p.scoresShape);
  const Value mass = e.reshape(folded.at(1), p.keptShape);

  const Value out = [&]() -> Value {
    if (graphs.staged) {
      // The softmax OP's probability stored in the query's storage (native's softmaxed weights), then
      // matmul(values, weights): one ascending chain over the keys.
      const Value exponential = e.map(graphs.stagedExponential, {logits, rowMax}, p.scoresShape);
      const Value probability = rounded(
          e.map(graphs.stagedProbability, {exponential, e.broadcast(mass, p.scoresShape)}, p.scoresShape));
      if (p.scores >= 0) writeScoresOutput(p.scores, probability);
      return e.contract(probability, value, p.outputShape, -2, compute, tuple);
    }
    const Value weight = e.map(g.weight, {logits, rowMax}, p.scoresShape);
    const Value inverseMass = e.map(g.inverseMass, {mass}, p.keptShape);
    // P@V in the form of the route native takes (attentionWholeForwardRoute; planOf declines every other route).
    const AttentionForwardRoute route = attention_family::attentionWholeForwardRoute(d);
    if (route == AttentionForwardRoute::FORWARD3D_HOST_WORKSPACE) {
      // forward3D's workspace path: each probability weight * inverse mass stored in the query's storage type
      // (cpuMaskedRowSoftmax_ with no weight buffer), the scores assigned from those stored probabilities, and P@V
      // contracting them in one ascending chain (MmulHelper's batchedGemm) into a buffer of the query's type.
      const Value probability =
          rounded(e.map(g.product, {weight, e.broadcast(inverseMass, p.scoresShape)}, p.scoresShape));
      if (p.scores >= 0) writeScoresOutput(p.scores, probability);
      return rounded(e.contract(probability, value, p.outputShape, -2, compute, tuple));
    }
    if (route != AttentionForwardRoute::FORWARD4D)
      THROW_EXCEPTION((std::string("attention_whole: native runs this call as ") + attentionForwardRouteName(route) +
                       ", a P@V form this composition does not compose")
                          .c_str());
    // The shared reciprocal of the mass, and P@V in native's form. On the host workspace route
    // (FlashAttentionHelper::cpuAttentionFromLogits_), evaluate unscaled (weight @ V) * inverseMass first so
    // subnormal V terms keep every mantissa bit, and fall back elementwise to the 2^-e binary-scaled numerator only
    // where the unscaled result is non-finite.
    const Value outputScale = e.map(g.outputScale, {inverseMass}, p.keptShape);
    const Value numerator = e.map(g.numerator, {weight}, p.scoresShape);
    const Value attended = e.contract(numerator, value, p.outputShape, -2, compute, tuple);
    const Value scaledProduct = e.map(g.product, {attended, e.broadcast(outputScale, p.outputShape)}, p.outputShape);
    Value product = scaledProduct;
    if (!graphs.finiteFallback.empty()) {
      const Value unscaledAttended = e.contract(weight, value, p.outputShape, -2, compute, tuple);
      const Value unscaledProduct =
          e.map(g.product, {unscaledAttended, e.broadcast(inverseMass, p.outputShape)}, p.outputShape);
      product = e.map(graphs.finiteFallback, {unscaledProduct, scaledProduct}, p.outputShape);
    }
    if (p.scores >= 0) {
      const Value probability = e.map(g.product, {weight, e.broadcast(inverseMass, p.scoresShape)}, p.scoresShape);
      writeScoresOutput(p.scores, probability);
    }
    return product;
  }();

  Value attendedOut = out;
  if (p.queryMask >= 0) {
    Value qm = e.widen(io.read(p.queryMask, {}), storageOf(p.queryMask));
    if (d.slot.inputs.at(static_cast<size_t>(p.queryMask)).shape != p.queryMaskShape)
      qm = e.reshape(qm, p.queryMaskShape);
    attendedOut = rounded(e.map(g.product, {rounded(attendedOut), e.broadcast(qm, p.outputShape)}, p.outputShape));
  }

  if (p.projected) {
    // The attended values (stored in the query's type, as native's dot_product_attention output is) projected by
    // Wo: out[b, o, q] = sum over (h, v) of attended[b, q, h, v] * Wo[h * Dv + v, o], native's output multiHeadProject
    // step -- ONE batched CONTRACT over the flattened (head, value feature) axis in ascending order, [B, Sq, H * Dv]
    // x [H * Dv, O] -> [B, Sq, O], laid out channel-first as [B, O, Sq].
    const LongType width = p.heads * p.valueDim;
    const Value rows = e.reshape(permute<Lane>(e, rounded(attendedOut), {0, 2, 1, 3}), {p.batch, p.seqQ, width});
    const Value weights = e.broadcast(
        e.reshape(e.widen(io.read(p.wo, {}), storageOf(p.wo)), {1, width, p.outputDim}), {p.batch, width, p.outputDim});
    const Value projected = e.contract(rows, weights, {p.batch, p.seqQ, p.outputDim}, -2, compute, tuple);
    Value laid = permute<Lane>(e, projected, {0, 2, 1});
    if (std::vector<LongType>{p.batch, p.outputDim, p.seqQ} != p.declaredOutputShape)
      laid = e.reshape(laid, p.declaredOutputShape);
    io.write(p.output, {}, e.narrow(laid, outputType(p.output), compute));
    if (epilogue) epilogue();
    return;
  }

  // The output in its own layout: [B, H, Sq, Dv] -> [B, Sq, H, Dv] (packed [B, Sq, H * Dv]) or the
  // channel-first [B, H, Dv, Sq] ([B, Dv, Sq]).
  Value laid =
      permute<Lane>(e, attendedOut, p.channelFirst ? std::vector<int>{0, 1, 3, 2} : std::vector<int>{0, 2, 1, 3});
  const std::vector<LongType> laidShape = p.channelFirst ? std::vector<LongType>{p.batch, p.heads, p.valueDim, p.seqQ}
                                                         : std::vector<LongType>{p.batch, p.seqQ, p.heads, p.valueDim};
  if (laidShape != p.declaredOutputShape) laid = e.reshape(laid, p.declaredOutputShape);
  io.write(p.output, {}, e.narrow(laid, outputType(p.output), compute));
  if (epilogue) epilogue();
}

}  // namespace attention_whole
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ATTENTION_WHOLE_TEMPLATES_H
