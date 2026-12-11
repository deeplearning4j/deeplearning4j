/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * See the NOTICE file distributed with this work for copyright information.
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_ATTENTIONBPTEMPLATES_H
#define LIBND4J_KERNELSPEC_ATTENTIONBPTEMPLATES_H

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ExprGraphLane.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>

#include <limits>

namespace sd {
namespace kernelspec {

// Backward4D materializes each workspace operation in query storage, not
// AccT. These are program parts, not backend recipes. A part's output is
// consumed only by subsequent parts; a launch boundary is the grid barrier.
// In particular the two storage roundings around ROW_DOT cannot be fused.
enum class AttentionBpPart {
  QUERY, KEY, VALUE, MASKED_OUTPUT_GRAD, OUTPUT_GRAD,
  LOGITS, SCALE_LOGITS, BIAS_LOGITS, KEY_MASK_LOGITS, BOUNDED_LOGITS,
  ROW_MAX, EXPONENTIALS, ROW_MASS, PROBABILITIES,
  KEEP_SCALE, DROPPED_PROBABILITIES, PROBABILITY_GRAD, DROPPED_PROBABILITY_GRAD,
  PROBABILITY_PRODUCT, ROW_DOT, CENTERED_PROBABILITY_GRAD, LOGIT_GRAD,
  ZERO_BIAS_GRAD, BIAS_GRAD, SCALED_LOGIT_GRAD,
  QUERY_GRAD_HEADS, KEY_GRAD_HEADS, VALUE_GRAD_HEADS,
  KEY_GRAD_GROUPS, VALUE_GRAD_GROUPS, QUERY_GRAD, KEY_GRAD, VALUE_GRAD,
  // MULTI_HEAD_PROJECTED's own program, in place of QUERY/KEY/VALUE/
  // OUTPUT_GRAD/QUERY_GRAD/KEY_GRAD/VALUE_GRAD (see attentionBpStagesOf's
  // `a.projected` branch): materialize the raw operands a CONTRACT step
  // needs into scratch (every TensorOp::CONTRACT read is a scratch read --
  // AttentionBpStageHooks.h's emitFamilyStage loads both CONTRACT operands
  // through lane.loadScratch unconditionally, unlike its REDUCE path's
  // readAt(), so a caller/raw operand must be copied to scratch before any
  // CONTRACT part may read it), project raw Q/K/V through Wq/Wk/Wv,
  // unproject dO through Wo, recompute the pre-Wo attention output from
  // this step's own softmax probabilities, then produce the four weight
  // gradients and unproject the three operand gradients back to native's
  // raw ABI.
  RAW_Q, RAW_K, RAW_V, RAW_WQ, RAW_WK, RAW_WV, RAW_WO, RAW_GRAD_OUTPUT,
  PROJECT_Q, PROJECT_K, PROJECT_V,
  UNPROJECT_OUTPUT_GRAD, FORWARD_ATTN_OUT,
  WEIGHT_GRAD_WO, WEIGHT_GRAD_WQ, WEIGHT_GRAD_WK, WEIGHT_GRAD_WV,
  UNPROJECT_QUERY_GRAD, UNPROJECT_KEY_GRAD, UNPROJECT_VALUE_GRAD,
  // The forward ATTENTION family's own terminal part (dispatchAttentionFwdStages,
  // AttentionStageHooks.cpp): contracts attnOut[B,Q,H,V] (FORWARD_ATTN_OUT's
  // own output, the same recompute WEIGHT_GRAD_WO folds the other way) against
  // Wo[H,V,O] into the op's real output [B,O,Q] -- native's output projection
  // (multi_head_dot_product_attention.cpp:127-139). Never used by backward.
  PROJECT_OUTPUT,
  // A channel-first forward row's own terminal parts (dot_product_attention.cpp:
  // 80-127, dispatchAttentionFwdStages): ATTENTION_OUTPUT contracts V[B,K,S,V]
  // scratch against the probabilities P[B,H,Q,S] into the op's output
  // [B,(H),V,Q] -- native's matmul(values, weights); ATTENTION_WEIGHTS copies P
  // into output 1 [B,(H),S,Q] when outputWeights demands it. Never used by
  // backward.
  ATTENTION_OUTPUT, ATTENTION_WEIGHTS
};

// Scratch streams use canonical head-major C order. User tensors are never
// assumed contiguous: a lane maps the logical C position through that
// tensor's own shape/strides (already-shifted view base). This index map is
// also used by the final gradient stores, in the inverse direction.
struct AttentionBpIndexMap {
  std::vector<LongType> shape;
  std::vector<LongType> scales;
  std::vector<LongType> divisors;
};

// Q/K/V/dO's logical [B,H,S,D] view of their caller tensor. A rank-3 flash
// tensor has H=1; rank-3 v2 K/V can contain packed heads. Legacy v1 uses
// [B,(H),D,S], whereas Flash/v2 use [B,S,(H),D].
inline AttentionBpIndexMap attentionBpDataMap(const AttentionBpContract& c, int input, bool expandHeads = false) {
  AttentionBpIndexMap map;
  if (!c.supported() || input < 0 || input >= static_cast<int>(c.inputs.size())) return map;
  const auto& a = c.attention;
  const bool kv = input == c.kInput || input == c.vInput;
  const LongType heads = kv ? a.kvHeads : a.qHeads;
  const LongType steps = kv ? a.seqK : a.seqQ;
  const LongType width = input == c.vInput || input == c.gradInput ? c.valueDim : a.headDim;
  const auto& original = c.inputs[static_cast<size_t>(input)].shape;
  map.shape = {a.batch, expandHeads && kv ? a.qHeads : heads, steps, width};
  map.divisors = {1, expandHeads && kv ? a.qHeads / a.kvHeads : 1, 1, 1};
  if (c.legacy)
    map.scales = {heads * width * steps, width * steps, 1, steps};
  else
    map.scales = {steps * heads * width, width, heads * width, 1};
  // Unit batch/head axes cover rank-2 and single-head rank-3 without a
  // physical reshape, including non-C-order caller views.
  if (original.size() == 2) map.scales[0] = 0;
  return map;
}

// Logical [B,H,Sq,Sk] bias reads, including ONNX's last-two-axis flip and
// wider key buffers (only their leading Sk entries participate).
inline AttentionBpIndexMap attentionBpBiasMap(const AttentionBpContract& c) {
  AttentionBpIndexMap map;
  if (!c.supported() || c.biasInput < 0) return map;
  const auto& a = c.attention;
  map.shape = {a.batch, a.qHeads, a.seqQ, a.seqK};
  map.scales.assign(4, 0);
  map.divisors.assign(4, 1);
  const auto& shape = c.inputs[static_cast<size_t>(c.biasInput)].shape;
  std::vector<LongType> strides(shape.size(), 1);
  for (size_t d = shape.size(); d > 1; --d) strides[d - 2] = strides[d - 1] * shape[d - 1];
  std::vector<int> axes;
  if (shape.size() == 4) axes = {0, 1, 2, 3};
  else if (shape.size() == 3) axes = {0, 2, 3};
  else if (shape.size() == 2) axes = {2, 3};
  else if (shape.size() == 1) axes = {3};
  if (c.biasFlipped && axes.size() >= 2) std::swap(axes[axes.size() - 2], axes[axes.size() - 1]);
  for (size_t d = 0; d < axes.size(); ++d)
    if (shape[d] != 1) map.scales[static_cast<size_t>(axes[d])] = strides[d];
  return map;
}

// The associations are supplied as native primitive contracts, never chosen
// by a lane's attention emitter. Softmax's row max/mass are distinct from
// reduceAlongDimension's dP*P row sum, GQA sum and bias broadcast reduction.
// Missing orders fail planning; zero lanes must not silently mean serial.
struct AttentionBpOrders {
  ReduceOrder softmax, rowDot, group, bias;
};

// Primitive math of each part. body maps the reads in their listed order;
// REDUCE folds body with merge from identity and then applies finish. A
// CONTRACT's body is its accumulator epilogue, not a second dot algorithm.
// Every read is converted to its declared storage before widening to compute.
// operandMaps normally run AFTER that conversion. Legacy's mask complement
// runs in the operand's own storage/compute type BEFORE it, as native does.
struct AttentionBpMath {
  TensorOp primitive = TensorOp::READ;
  DataType computeType = DataType::UNKNOWN;
  ExprGraph body, merge, finish;
  std::vector<ExprGraph> operandMaps;
  std::vector<bool> operandMapBeforeCast;
  double identity = 0.0;
};

// CPU uses std::exp, CUDA uses sd_fast_exp for f32 and sd_exp for f64.
// Keep the latter's explicit clamp central; an EXP leaf is otherwise the
// lane's native exponential primitive. A numerical profile is required,
// never guessed from the target currently compiling this host-side header.
enum class AttentionBpNativeMath { HOST, CUDA };
struct AttentionBpSoftmaxExprLane : ExprGraphLane {
  bool clampExp;
  AttentionBpSoftmaxExprLane(ExprGraph& graph, bool clamp) : ExprGraphLane{graph}, clampExp(clamp) {}
  // clampExp (CUDA + DOUBLE accumulator) already selects flashExp<double>'s own
  // clamped exact exp (sdExp) -- unchanged. Otherwise, FAST_EXP exactly when the
  // native build itself uses the fast softmax exponential
  // (kernelspec::softmaxUsesFastExp, OnlineSoftmaxTemplates.h): a CUDA build with
  // a non-DOUBLE accumulator is flashExp<float>'s sd_fast_exp/__expf, which this
  // row previously emitted as plain EXP. A non-CUDA (HOST) build keeps plain EXP
  // (native's std::exp there), matching the comment above.
  Expr softmaxExp(Expr x) const {
    if (clampExp) return sdExp(x);
    return sd::kernelspec::softmaxUsesFastExp() ? sd::kernelspec::fastExp(x) : sd::kernelspec::exp(x);
  }
};

inline AttentionBpMath attentionBpMathOf(const AttentionBpContract& c, AttentionBpPart part,
                                        AttentionBpNativeMath nativeMath) {
  AttentionBpMath math;
  math.computeType = c.accumulatorType;
  math.primitive = TensorOp::READ;
  math.body = exprGraphOf([](ExprGraph& g) { return g.input(0); });
  math.finish = math.body;
  const auto multiply = [] { return exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1); }); };
  switch (part) {
    case AttentionBpPart::QUERY:
    case AttentionBpPart::KEY:
    case AttentionBpPart::VALUE:
    case AttentionBpPart::OUTPUT_GRAD:
    case AttentionBpPart::QUERY_GRAD:
    case AttentionBpPart::KEY_GRAD:
    case AttentionBpPart::VALUE_GRAD:
    case AttentionBpPart::RAW_Q:
    case AttentionBpPart::RAW_K:
    case AttentionBpPart::RAW_V:
    case AttentionBpPart::RAW_WQ:
    case AttentionBpPart::RAW_WK:
    case AttentionBpPart::RAW_WV:
    case AttentionBpPart::RAW_WO:
    case AttentionBpPart::RAW_GRAD_OUTPUT:
    case AttentionBpPart::ATTENTION_WEIGHTS:
      break;
    case AttentionBpPart::MASKED_OUTPUT_GRAD:
      math.computeType = doubleOrFloat32Accumulator(c.inputs.at(static_cast<size_t>(c.gradInput)).type);
      math.body = multiply();
      break;
    case AttentionBpPart::LOGITS:
      if (c.logitsInput < 0) {
        math.primitive = TensorOp::CONTRACT;
        math.body = exprGraphOf([&](ExprGraph& g) {
          return c.legacy ? g.input(0) : g.input(0) * g.c(c.scale);
        });
      }
      break;
    case AttentionBpPart::PROBABILITY_GRAD:
    case AttentionBpPart::QUERY_GRAD_HEADS:
    case AttentionBpPart::KEY_GRAD_HEADS:
    case AttentionBpPart::VALUE_GRAD_HEADS:
    case AttentionBpPart::PROJECT_Q:
    case AttentionBpPart::PROJECT_K:
    case AttentionBpPart::PROJECT_V:
    case AttentionBpPart::UNPROJECT_OUTPUT_GRAD:
    case AttentionBpPart::FORWARD_ATTN_OUT:
    case AttentionBpPart::WEIGHT_GRAD_WO:
    case AttentionBpPart::WEIGHT_GRAD_WQ:
    case AttentionBpPart::WEIGHT_GRAD_WK:
    case AttentionBpPart::WEIGHT_GRAD_WV:
    case AttentionBpPart::UNPROJECT_QUERY_GRAD:
    case AttentionBpPart::UNPROJECT_KEY_GRAD:
    case AttentionBpPart::UNPROJECT_VALUE_GRAD:
    case AttentionBpPart::PROJECT_OUTPUT:
    case AttentionBpPart::ATTENTION_OUTPUT:
      math.primitive = TensorOp::CONTRACT;
      break;
    case AttentionBpPart::SCALE_LOGITS:
    case AttentionBpPart::SCALED_LOGIT_GRAD:
      math.body = exprGraphOf([&](ExprGraph& g) {
        return c.legacy ? g.input(0) / storageRound(g.c(c.normalizationDivisor))
                        : g.input(0) * storageRound(g.c(c.scale));
      });
      break;
    case AttentionBpPart::BIAS_LOGITS:
      math.body = exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
      break;
    case AttentionBpPart::KEY_MASK_LOGITS:
      // Input 1 is assigned to query storage before nonzero->0 / zero->-inf
      // for Flash. Legacy forms (1-mask)*FLT_MAX in the mask's own storage.
      math.operandMaps.resize(2);
      math.operandMapBeforeCast = {false, c.legacy};
      math.operandMaps[1] = exprGraphOf([&](ExprGraph& g) {
        if (c.legacy) {
          const DataType maskType = c.inputs.at(static_cast<size_t>(c.valueMaskInput)).type;
          const double legacyPenalty =
              maskType == DataType::HALF
                  ? 65504.0
                  : (maskType == DataType::BFLOAT16 ? 3.3895313892515355e+38 : static_cast<double>(3.4028235e+38f));
          return storageRound(storageRound(g.c(1.0) - g.input(0)) * storageRound(g.c(legacyPenalty)));
        }
        // A float storage narrower than FLOAT32 (HALF/BFLOAT16) uses the finite native
        // max-pool/max-reduction seed (ReduceContract.h's nativeMaxSeed) instead of true -inf,
        // matching WindowProgram.h's and TokenPrograms.h's derivation of the same
        // value -- avoids inf-inf/NaN in narrow-range storage arithmetic.
        const double sentinel = elementTypeInfo(c.storageType).isNarrowFloat()
            ? nativeMaxSeed(c.storageType) : -std::numeric_limits<double>::infinity();
        // A key is kept where its (storage-assigned) mask is truthy.
        return select(truthy(g.input(0)), g.c(0.0), g.c(sentinel));
      });
      math.body = exprGraphOf([&](ExprGraph& g) {
        return c.legacy ? g.input(0) - g.input(1) : g.input(0) + g.input(1);
      });
      break;
    case AttentionBpPart::BOUNDED_LOGITS:
      // Input 1 is attentionBpBoundsOf's predicate, evaluated in the integral
      // coordinate type, never by rounding positions through f32. A graph
      // input is numeric, so the condition is its truthy() (ExprOp::TRUTH).
      math.body = exprGraphOf([](ExprGraph& g) {
        return select(truthy(g.input(1)), g.c(-std::numeric_limits<double>::infinity()), g.input(0));
      });
      break;
    case AttentionBpPart::ROW_MAX:
      math.primitive = TensorOp::REDUCE;
      math.identity = -std::numeric_limits<double>::infinity();
      if (c.legacy) {
        math.body = exprGraphOf([](ExprGraph& g) { return rowSoftmaxMaxCandidate(ExprGraphLane{g}, g.input(0)); });
        math.finish = exprGraphOf([](ExprGraph& g) { return rowSoftmaxMax(ExprGraphLane{g}, g.input(0)); });
      }
      math.merge = exprGraphOf([](ExprGraph& g) {
        return rowSoftmaxMaxCombine(ExprGraphLane{g}, g.input(0), g.input(1));
      });
      break;
    case AttentionBpPart::EXPONENTIALS:
      math.body = exprGraphOf([&](ExprGraph& g) {
        if (c.legacy) return rowSoftmaxExponential(ExprGraphLane{g}, g.input(0), g.input(1));
        const bool clamp = nativeMath == AttentionBpNativeMath::CUDA && c.accumulatorType == DataType::DOUBLE;
        return softmaxWeight(AttentionBpSoftmaxExprLane{g, clamp}, g.input(0), g.input(1));
      });
      break;
    case AttentionBpPart::ROW_MASS:
      math.primitive = TensorOp::REDUCE;
      math.finish = exprGraphOf([&](ExprGraph& g) {
        if (c.legacy) return rowSoftmaxSumFloor(ExprGraphLane{g}, g.input(0));
        return softmaxInverseMass(ExprGraphLane{g}, g.input(0));
      });
      break;
    case AttentionBpPart::PROBABILITIES:
      math.body = exprGraphOf([&](ExprGraph& g) {
        if (c.legacy) return rowSoftmaxProbability(ExprGraphLane{g}, g.input(0), g.input(1));
        return g.input(0) * g.input(1);
      });
      break;
    case AttentionBpPart::KEEP_SCALE:
      math.body = exprGraphOf([&](ExprGraph& g) { return g.input(0) * storageRound(g.c(c.keepScale)); });
      break;
    case AttentionBpPart::DROPPED_PROBABILITIES:
    case AttentionBpPart::DROPPED_PROBABILITY_GRAD:
      math.body = multiply();
      break;
    case AttentionBpPart::PROBABILITY_PRODUCT:
    case AttentionBpPart::LOGIT_GRAD:
      math.body = exprGraphOf([&](ExprGraph& g) {
        return c.legacy ? g.input(1) * g.input(0) : g.input(0) * g.input(1);
      });
      break;
    case AttentionBpPart::CENTERED_PROBABILITY_GRAD:
      math.body = exprGraphOf([](ExprGraph& g) { return g.input(0) - g.input(1); });
      break;
    case AttentionBpPart::ZERO_BIAS_GRAD:
      math.body = exprGraphOf([](ExprGraph& g) { return g.c(0.0); });
      break;
    case AttentionBpPart::ROW_DOT:
    case AttentionBpPart::BIAS_GRAD:
    case AttentionBpPart::KEY_GRAD_GROUPS:
    case AttentionBpPart::VALUE_GRAD_GROUPS:
      math.primitive = TensorOp::REDUCE;
      break;
  }
  if (math.primitive == TensorOp::REDUCE && math.merge.empty())
    math.merge = exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
  return math;
}

// Integral coordinate predicate for the bounded-logits SELECT. Inputs are
// [query,key]. This is right-aligned when there are more keys than queries.
// An inactive predicate is a constant false, not a lane-side special case.
inline ExprGraph attentionBpBoundsOf(const AttentionBpContract& c) {
  return exprGraphOf([&](ExprGraph& g) {
    const auto& a = c.attention;
    const Expr queryPosition = g.input(0) + g.c(std::max(0, a.seqK - a.seqQ));
    const Expr key = g.input(1);
    Expr excluded = a.causal ? key > queryPosition : ne(g.c(0.0), g.c(0.0));
    if (a.window > 0)
      excluded = logicalOr(excluded, key < queryPosition - g.c(a.window) + g.c(1.0));
    return excluded;
  });
}

// A primitive's iteration space places output coordinates first and fold
// coordinates last. Maps are logical C positions, NOT physical byte offsets:
// a lane's READ/STORE performs the tensor's own stride-aware addressing.
// This describes contraction operands and the GQA head sum without a
// backend deriving any transpose, flattened offset or group association.
struct AttentionBpPrimitiveLayout {
  std::vector<LongType> space;
  std::vector<AttentionBpIndexMap> reads;
  std::vector<int> foldAxes;
  AttentionBpIndexMap output;
};

inline AttentionBpPrimitiveLayout attentionBpContractionLayout(const AttentionBpContract& c, AttentionBpPart part) {
  AttentionBpPrimitiveLayout layout;
  const auto& a = c.attention;
  const LongType B = a.batch, H = a.qHeads, K = a.kvHeads, Q = a.seqQ, S = a.seqK;
  const LongType D = a.headDim, V = c.valueDim, G = H / K;
  auto read = [&](std::vector<LongType> scales, bool grouped) {
    auto divisors = std::vector<LongType>(5, 1);
    if (grouped) divisors[1] = G;
    layout.reads.push_back(AttentionBpIndexMap{layout.space, std::move(scales), std::move(divisors)});
  };
  switch (part) {
    case AttentionBpPart::LOGITS:
      layout.space = {B, H, Q, S, D};
      read({H * Q * D, Q * D, D, 0, 1}, false);
      read({K * S * D, S * D, 0, D, 1}, true);
      break;
    case AttentionBpPart::PROBABILITY_GRAD:
      layout.space = {B, H, Q, S, V};
      read({H * Q * V, Q * V, V, 0, 1}, false);
      read({K * S * V, S * V, 0, V, 1}, true);
      break;
    case AttentionBpPart::QUERY_GRAD_HEADS:
      layout.space = {B, H, Q, D, S};
      read({H * Q * S, Q * S, S, 0, 1}, false);
      read({K * S * D, S * D, 0, 1, D}, true);
      break;
    case AttentionBpPart::KEY_GRAD_HEADS:
      layout.space = {B, H, S, D, Q};
      read({H * Q * S, Q * S, 1, 0, S}, false);
      read({H * Q * D, Q * D, 0, 1, D}, false);
      break;
    case AttentionBpPart::VALUE_GRAD_HEADS:
      layout.space = {B, H, S, V, Q};
      read({H * Q * S, Q * S, 1, 0, S}, false);
      read({H * Q * V, Q * V, 0, 1, V}, false);
      break;
    case AttentionBpPart::KEY_GRAD_GROUPS:
    case AttentionBpPart::VALUE_GRAD_GROUPS: {
      const LongType width = part == AttentionBpPart::KEY_GRAD_GROUPS ? D : V;
      layout.space = {B, K, S, width, G};
      read({H * S * width, G * S * width, width, 1, S * width}, false);
      break;
    }
    // MULTI_HEAD_PROJECTED's own contractions (attentionBpStagesOf's
    // `a.projected` branch). c here is the one already fixed up by
    // AttentionContract.cpp's multiHeadProjected block: B/H/Q/S/D/V are the
    // POST-projection geometry; NQ/NK/NV/O are the raw (pre-projection)
    // feature widths recorded in rawNInQ/rawNInK/rawNInV/outputDim. Every
    // projected scratch this row produces (q/k/v/go/gq/gk/gv) keeps the
    // SAME physical layout the unmodified legacy pipeline above already
    // reads/writes for it: sequence-major [B,H,S,width] for every one of
    // them (QUERY/KEY/VALUE/OUTPUT_GRAD copy through attentionBpDataMap,
    // whose scales address the CALLER's layout while the scratch side is the
    // identity over its [B,H,S,width] shape) -- these index maps address
    // that physical layout directly, never a transpose of it.
    case AttentionBpPart::PROJECT_Q: {
      const LongType NQ = c.rawNInQ;
      layout.space = {B, H, Q, D, NQ};
      read({0, D * NQ, 0, NQ, 1}, false);        // Wq[H,D,NQ]
      read({NQ * Q, 0, 1, 0, Q}, false);         // Q[B,NQ,Q]
      break;
    }
    case AttentionBpPart::PROJECT_K: {
      const LongType NK = c.rawNInK;
      layout.space = {B, H, S, D, NK};
      read({0, D * NK, 0, NK, 1}, false);        // Wk[H,D,NK]
      read({NK * S, 0, 1, 0, S}, false);         // K[B,NK,S]
      break;
    }
    case AttentionBpPart::PROJECT_V: {
      const LongType NV = c.rawNInV;
      layout.space = {B, H, S, V, NV};
      read({0, V * NV, 0, NV, 1}, false);        // Wv[H,V,NV]
      read({NV * S, 0, 1, 0, S}, false);         // V[B,NV,S]
      break;
    }
    case AttentionBpPart::UNPROJECT_OUTPUT_GRAD: {
      const LongType O = c.outputDim;
      layout.space = {B, H, Q, V, O};
      read({O * Q, 0, 1, 0, Q}, false);          // dO[B,O,Q]
      read({0, V * O, 0, O, 1}, false);          // Wo[H,V,O] (== [H*V,O])
      break;
    }
    case AttentionBpPart::FORWARD_ATTN_OUT:
      // Recomputes the pre-Wo attention output attnOut[B,Q,H,V] from this
      // step's own softmax probabilities P[B,H,Q,S] and the projected
      // V[B,H,S,V] -- native's forward `dot_product_attention` call
      // (multi_head_dot_product_attention.cpp:262-266) recomputed in
      // backward, not read back from a cached forward output.
      layout.space = {B, Q, H, V, S};
      read({H * Q * S, S, Q * S, 0, 1}, false);  // probabilities P[B,H,Q,S]
      read({H * S * V, 0, S * V, 1, V}, false);  // projected V[B,H,S,V]
      break;
    case AttentionBpPart::WEIGHT_GRAD_WO: {
      const LongType O = c.outputDim;
      layout.space = {H, V, O, B, Q};
      read({V, 1, 0, Q * H * V, H * V}, false);  // attnOut[B,Q,H,V]
      read({0, 0, Q, O * Q, 1}, false);          // dO[B,O,Q]
      layout.output = AttentionBpIndexMap{{H, V, O}, {V * O, O, 1}, {1, 1, 1}};
      layout.foldAxes = {3, 4};
      break;
    }
    case AttentionBpPart::PROJECT_OUTPUT: {
      // Forward's own final output projection (dispatchAttentionFwdStages,
      // AttentionStageHooks.cpp): the exact mirror of WEIGHT_GRAD_WO's
      // {B,Q,H,V} x {H,V,O} contraction above, just folding the OTHER two
      // axes (H,V instead of B,Q) to produce the real output [B,O,Q]
      // instead of a weight gradient -- native's multiHeadProject output
      // step (multi_head_dot_product_attention.cpp:127-139).
      const LongType O = c.outputDim;
      layout.space = {B, O, Q, H, V};
      read({Q * H * V, 0, H * V, V, 1}, false);  // attnOut[B,Q,H,V]
      read({0, 1, 0, V * O, O}, false);          // Wo[H,V,O] (== [H*V,O])
      layout.output = AttentionBpIndexMap{{B, O, Q}, {O * Q, Q, 1}, {1, 1, 1}};
      layout.foldAxes = {3, 4};
      break;
    }
    case AttentionBpPart::ATTENTION_OUTPUT:
      // A channel-first forward row's output O[b,(h,)v,q] = sum_s V[b,(h,)v,s] * P[b,(h,)s,q]
      // (dot_product_attention.cpp:118, matmul(values, weights)), folding the keys. Listed P
      // first like FORWARD_ATTN_OUT: the legacy reversal below makes it native's (values,
      // weights) operand order. The output is the op's own [B,(H),V,Q] in C order.
      layout.space = {B, H, V, Q, S};
      read({H * Q * S, Q * S, 0, S, 1}, false);  // probabilities P[B,H,Q,S]
      read({K * S * V, S * V, 1, 0, V}, true);   // V[B,K,S,V]
      layout.output = AttentionBpIndexMap{{B, H, V, Q}, {H * V * Q, V * Q, Q, 1}, {1, 1, 1, 1}};
      break;
    case AttentionBpPart::WEIGHT_GRAD_WQ: {
      const LongType NQ = c.rawNInQ;
      layout.space = {H, D, NQ, B, Q};
      read({Q * D, 1, 0, H * Q * D, D}, false);  // dQproj (gq) [B,H,Q,D]
      read({0, 0, Q, NQ * Q, 1}, false);         // Q[B,NQ,Q]
      layout.output = AttentionBpIndexMap{{H, D, NQ}, {D * NQ, NQ, 1}, {1, 1, 1}};
      layout.foldAxes = {3, 4};
      break;
    }
    case AttentionBpPart::WEIGHT_GRAD_WK: {
      const LongType NK = c.rawNInK;
      layout.space = {H, D, NK, B, S};
      read({S * D, 1, 0, H * S * D, D}, false);  // dKproj (gk) [B,H,S,D]
      read({0, 0, S, NK * S, 1}, false);         // K[B,NK,S]
      layout.output = AttentionBpIndexMap{{H, D, NK}, {D * NK, NK, 1}, {1, 1, 1}};
      layout.foldAxes = {3, 4};
      break;
    }
    case AttentionBpPart::WEIGHT_GRAD_WV: {
      const LongType NV = c.rawNInV;
      layout.space = {H, V, NV, B, S};
      read({S * V, 1, 0, H * S * V, V}, false);  // dVproj (gv) [B,H,S,V]
      read({0, 0, S, NV * S, 1}, false);         // V[B,NV,S]
      layout.output = AttentionBpIndexMap{{H, V, NV}, {V * NV, NV, 1}, {1, 1, 1}};
      layout.foldAxes = {3, 4};
      break;
    }
    case AttentionBpPart::UNPROJECT_QUERY_GRAD: {
      const LongType NQ = c.rawNInQ;
      layout.space = {B, NQ, Q, H, D};
      read({H * Q * D, 0, D, Q * D, 1}, false);  // dQproj (gq) [B,H,Q,D]
      read({0, 1, 0, D * NQ, NQ}, false);        // Wq[H,D,NQ]
      layout.output = AttentionBpIndexMap{{B, NQ, Q}, {NQ * Q, Q, 1}, {1, 1, 1}};
      layout.foldAxes = {3, 4};
      break;
    }
    case AttentionBpPart::UNPROJECT_KEY_GRAD: {
      const LongType NK = c.rawNInK;
      layout.space = {B, NK, S, H, D};
      read({H * S * D, 0, D, S * D, 1}, false);  // dKproj (gk) [B,H,S,D]
      read({0, 1, 0, D * NK, NK}, false);        // Wk[H,D,NK]
      layout.output = AttentionBpIndexMap{{B, NK, S}, {NK * S, S, 1}, {1, 1, 1}};
      layout.foldAxes = {3, 4};
      break;
    }
    case AttentionBpPart::UNPROJECT_VALUE_GRAD: {
      const LongType NV = c.rawNInV;
      layout.space = {B, NV, S, H, V};
      read({H * S * V, 0, V, S * V, 1}, false);  // dVproj (gv) [B,H,S,V]
      read({0, 1, 0, V * NV, NV}, false);        // Wv[H,V,NV]
      layout.output = AttentionBpIndexMap{{B, NV, S}, {NV * S, S, 1}, {1, 1, 1}};
      layout.foldAxes = {3, 4};
      break;
    }
    default:
      THROW_EXCEPTION("attention backward part is not a contraction/head reduction");
  }
  if (c.legacy && layout.reads.size() == 2) std::reverse(layout.reads.begin(), layout.reads.end());
  if (layout.foldAxes.empty()) layout.foldAxes = {4};
  return layout;
}

inline AttentionBpIndexMap attentionBpMaskMap(const AttentionBpContract& c, bool query) {
  const auto& a = c.attention;
  const auto& mask = query ? c.queryMaskShape2 : c.valueMaskShape2;
  if (mask.size() != 2) THROW_EXCEPTION("attention backward mask has no normalized shape");
  return AttentionBpIndexMap{
      {a.batch, a.qHeads, a.seqQ, query ? c.valueDim : a.seqK},
      {mask[0] == 1 ? 0 : mask[1], 0, query && mask[1] != 1 ? 1 : 0,
       !query && mask[1] != 1 ? 1 : 0}, {1, 1, 1, 1}};
}

inline AttentionBpPrimitiveLayout attentionBpBiasGradientLayout(const AttentionBpContract& c) {
  AttentionBpPrimitiveLayout layout;
  const auto& a = c.attention;
  const std::vector<LongType> scores = {a.batch, a.qHeads, a.seqQ, a.seqK};
  const std::vector<LongType> scales = {static_cast<LongType>(a.qHeads) * a.seqQ * a.seqK,
                                      static_cast<LongType>(a.seqQ) * a.seqK, a.seqK, 1};
  layout.output = attentionBpBiasMap(c);
  layout.space = c.biasShape4;
  if (layout.space.size() != 4) THROW_EXCEPTION("attention backward bias has no normalized shape");
  if (layout.space[3] != 1) layout.space[3] = a.seqK;
  layout.output.shape = layout.space;
  std::vector<LongType> readScales(4, 0);
  for (size_t d = 0; d < 4; ++d) {
    if (layout.space[d] != 1) readScales[d] = scales[d];
    if (layout.space[d] == 1 && scores[d] != 1) {
      layout.foldAxes.push_back(static_cast<int>(layout.space.size()));
      layout.space.push_back(scores[d]);
      readScales.push_back(scales[d]);
    }
  }
  layout.reads.push_back(AttentionBpIndexMap{layout.space, readScales,
                                           std::vector<LongType>(layout.space.size(), 1)});
  return layout;
}

// This is the OFFSET token's integer program, shared even by scalar lanes.
// The lane supplies only integer constants, add, multiply and divide. User
// tensors are still READ/STORED through their physical layout after this
// returns a logical C position; it never adds a view's already-shifted base.
template <typename Lane>
typename Lane::Value attentionBpIndexOf(const Lane& lane, const AttentionBpIndexMap& map,
                                       const std::vector<typename Lane::Value>& coordinates) {
  if (coordinates.size() != map.shape.size() || map.scales.size() != map.shape.size() ||
      map.divisors.size() != map.shape.size())
    THROW_EXCEPTION("attention backward OFFSET has inconsistent rank");
  auto index = lane.constant(0);
  for (size_t d = 0; d < coordinates.size(); ++d) {
    if (map.divisors[d] <= 0) THROW_EXCEPTION("attention backward OFFSET has non-positive divisor");
    if (map.scales[d] == 0) continue;
    const auto coordinate = map.divisors[d] == 1 ? coordinates[d]
        : lane.divide(coordinates[d], lane.constant(map.divisors[d]));
    index = lane.add(index, lane.multiply(coordinate, lane.constant(map.scales[d])));
  }
  return index;
}

struct AttentionBpRead {
  // true: the original caller input; false: a KernelStages scratch id.
  bool caller = false;
  int stream = -1;
  AttentionBpIndexMap index;
  DataType storage = DataType::UNKNOWN;
};

struct AttentionBpStep {
  AttentionBpMath math;
  AttentionBpPrimitiveLayout layout;
  std::vector<AttentionBpRead> reads;
  // A coordinate-only integer ExprGraph, appended as a boolean input to
  // body. No lane may derive its own causal/window or transpose addressing.
  ExprGraph predicate;
  int output = -1;
  DataType storage = DataType::UNKNOWN;
  ReduceOrder order;
};

struct AttentionBpStages {
  KernelStages schedule;
  // Each stage writes one scratch buffer, or a caller output. -1 means a
  // caller output (QUERY_GRAD/KEY_GRAD/VALUE_GRAD/BIAS_GRAD/ZERO_BIAS_GRAD).
  std::vector<int> destinations;
  std::vector<AttentionBpPart> parts;
  std::vector<AttentionBpStep> steps;
  bool ok() const { return schedule.ok(); }
};

// Appends one stage to `result` for native part `which`, over `n` positions,
// reading scratch `reads` (plus whatever caller/data operands `which` itself
// decides below) and writing either scratch `destination` (>= 0) or an op
// output (`destination` < 0 -- WEIGHT_GRAD_WO/WQ/WK/WV, the UNPROJECT_*_GRAD
// terminal writes, and the forward family's own PROJECT_OUTPUT all go
// through this branch). This is attentionBpStagesOf's own `part` builder,
// factored out so dispatchAttentionFwdStages (AttentionStageHooks.cpp) can
// drive the exact same part kinds for its own, forward-only program: the
// two programs can never diverge on what a shared part actually computes,
// because this is the one place that computes it.
inline void attentionBpAppendPart(AttentionBpStages& result, const AttentionBpContract& c,
                                  AttentionBpNativeMath nativeMath, AttentionBpPart which, LongType n,
                                  int destination, std::vector<int> reads, const ReduceOrder* order = nullptr) {
  auto& plan = result.schedule;
  const auto& a = c.attention;
  const LongType B = a.batch, H = a.qHeads, Sq = a.seqQ, Sk = a.seqK;
  const LongType rows = B * H * Sq;
  const DataType T = c.storageType;
  if (order != nullptr && (order->lanes <= 0 || order->group <= 0 || order->blocks != 1)) {
    plan.rejection = "attention backward requires an explicit single-block native fold order";
    return;
  }
  AttentionBpStep step;
  step.math = attentionBpMathOf(c, which, nativeMath);
  step.storage = destination >= 0 ? plan.scratch.at(static_cast<size_t>(destination)).type : T;
  if (order != nullptr) step.order = *order;
  auto identityMap = [](const std::vector<LongType>& shape) {
    std::vector<LongType> scales(shape.size(), 1);
    for (size_t d = shape.size(); d > 1; --d) scales[d - 2] = scales[d - 1] * shape[d - 1];
    return AttentionBpIndexMap{shape, scales, std::vector<LongType>(shape.size(), 1)};
  };
  step.layout.space = {n};
  step.layout.output = identityMap({n});
  for (int read : reads)
    step.reads.push_back(AttentionBpRead{false, read, identityMap({n}), T});
  auto caller = [&](int input, AttentionBpIndexMap map, DataType storage) {
    step.reads.push_back(AttentionBpRead{true, input, std::move(map), storage});
  };
  auto data = [&](int input, DataType storage) {
    auto map = attentionBpDataMap(c, input);
    step.layout.space = map.shape;
    caller(input, std::move(map), storage);
  };
  switch (which) {
    case AttentionBpPart::QUERY: data(c.qInput, T); break;
    case AttentionBpPart::KEY: data(c.kInput, T); break;
    case AttentionBpPart::VALUE: data(c.vInput, T); break;
    case AttentionBpPart::MASKED_OUTPUT_GRAD:
      data(c.gradInput, c.inputs.at(static_cast<size_t>(c.gradInput)).type);
      caller(c.queryMaskInput, attentionBpMaskMap(c, true), step.storage);
      break;
    case AttentionBpPart::OUTPUT_GRAD:
      if (reads.empty()) data(c.gradInput, T);
      break;
    case AttentionBpPart::LOGITS:
      if (c.logitsInput >= 0) caller(c.logitsInput, identityMap({n}), T);
      break;
    case AttentionBpPart::KEEP_SCALE: caller(c.keepInput, identityMap({n}), T); break;
    case AttentionBpPart::BIAS_LOGITS:
      step.layout.space = {B, H, Sq, Sk};
      step.reads[0].index = identityMap(step.layout.space);
      caller(c.biasInput, attentionBpBiasMap(c), T);
      break;
    case AttentionBpPart::KEY_MASK_LOGITS:
      step.layout.space = {B, H, Sq, Sk};
      step.reads[0].index = identityMap(step.layout.space);
      caller(c.valueMaskInput, attentionBpMaskMap(c, false), c.legacy
          ? c.inputs.at(static_cast<size_t>(c.valueMaskInput)).type : T);
      break;
    case AttentionBpPart::BOUNDED_LOGITS:
      step.layout.space = {B, H, Sq, Sk};
      step.reads[0].index = identityMap(step.layout.space);
      step.predicate = attentionBpBoundsOf(c);
      break;
    case AttentionBpPart::ROW_MAX:
    case AttentionBpPart::ROW_MASS:
    case AttentionBpPart::ROW_DOT:
      step.layout.space = {rows, Sk};
      step.layout.foldAxes = {1};
      step.reads[0].index = identityMap(step.layout.space);
      break;
    case AttentionBpPart::EXPONENTIALS:
    case AttentionBpPart::PROBABILITIES:
    case AttentionBpPart::CENTERED_PROBABILITY_GRAD:
      step.layout.space = {rows, Sk};
      step.reads[0].index = identityMap(step.layout.space);
      step.reads[1].index = AttentionBpIndexMap{step.layout.space, {1, 0}, {1, 1}};
      break;
    case AttentionBpPart::QUERY_GRAD:
    case AttentionBpPart::KEY_GRAD:
    case AttentionBpPart::VALUE_GRAD: {
      const int input = which == AttentionBpPart::QUERY_GRAD ? c.qInput
          : which == AttentionBpPart::KEY_GRAD ? c.kInput : c.vInput;
      step.output = which == AttentionBpPart::QUERY_GRAD ? c.qOutput
          : which == AttentionBpPart::KEY_GRAD ? c.kOutput : c.vOutput;
      step.layout.output = attentionBpDataMap(c, input);
      step.layout.space = step.layout.output.shape;
      step.reads[0].index = identityMap(step.layout.space);
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    }
    case AttentionBpPart::ZERO_BIAS_GRAD:
      step.output = c.biasOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    case AttentionBpPart::BIAS_GRAD:
      step.output = c.biasOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      step.layout = attentionBpBiasGradientLayout(c);
      step.reads[0].index = step.layout.reads[0];
      if (step.layout.foldAxes.empty()) step.math.primitive = TensorOp::READ;
      break;
    // MULTI_HEAD_PROJECTED's own program (attentionBpStagesOf's
    // `a.projected` branch, via attentionProjectedQkvStagesOf below) and the
    // forward family's own projected dispatch (dispatchAttentionFwdStages,
    // AttentionStageHooks.cpp). RAW_* is a one-operand straight copy of a
    // raw caller tensor into scratch (same pattern as QUERY/KEY/VALUE's
    // `data()` above, minus attentionBpDataMap's [B,H,S,D] reinterpretation
    // -- these keep the caller tensor's own logical shape/order exactly,
    // which is what every projected CONTRACT part's index map below
    // assumes). PROJECT_Q/K/V, UNPROJECT_OUTPUT_GRAD, FORWARD_ATTN_OUT and
    // PROJECT_OUTPUT need no case: every one of their CONTRACT operands
    // already arrives as scratch via the generic `reads` loop above. The
    // four weight gradients, the three UNPROJECT_*_GRAD parts and
    // PROJECT_OUTPUT are terminal writes (destination == -1), so only need
    // their `output`/`storage` set here; their operands are likewise both
    // scratch via `reads`. Every index map (and, for these terminal writes,
    // step.layout.output) comes entirely from attentionBpContractionLayout.
    case AttentionBpPart::RAW_Q: caller(c.qInput, identityMap({n}), T); break;
    case AttentionBpPart::RAW_K: caller(c.kInput, identityMap({n}), T); break;
    case AttentionBpPart::RAW_V: caller(c.vInput, identityMap({n}), T); break;
    case AttentionBpPart::RAW_WQ: caller(c.wqInput, identityMap({n}), T); break;
    case AttentionBpPart::RAW_WK: caller(c.wkInput, identityMap({n}), T); break;
    case AttentionBpPart::RAW_WV: caller(c.wvInput, identityMap({n}), T); break;
    case AttentionBpPart::RAW_WO: caller(c.woInput, identityMap({n}), T); break;
    case AttentionBpPart::RAW_GRAD_OUTPUT: caller(c.gradInput, identityMap({n}), T); break;
    case AttentionBpPart::WEIGHT_GRAD_WO:
      step.output = c.dWoOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    case AttentionBpPart::WEIGHT_GRAD_WQ:
      step.output = c.dWqOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    case AttentionBpPart::WEIGHT_GRAD_WK:
      step.output = c.dWkOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    case AttentionBpPart::WEIGHT_GRAD_WV:
      step.output = c.dWvOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    case AttentionBpPart::UNPROJECT_QUERY_GRAD:
      step.output = c.qOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    case AttentionBpPart::UNPROJECT_KEY_GRAD:
      step.output = c.kOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    case AttentionBpPart::UNPROJECT_VALUE_GRAD:
      step.output = c.vOutput;
      step.storage = c.outputs.at(static_cast<size_t>(step.output)).type;
      break;
    case AttentionBpPart::PROJECT_OUTPUT:
      // Forward's only output (dispatchAttentionFwdStages sets
      // c.outputs == {that op's real single output}, index 0).
      step.output = 0;
      step.storage = c.outputs.at(0).type;
      break;
    case AttentionBpPart::ATTENTION_OUTPUT:
      // dot_product_attention's output 0 (dispatchAttentionFwdStages's channel-first branch sets
      // c.outputs to the slot's own outputs); the index maps come from attentionBpContractionLayout.
      step.output = 0;
      step.storage = c.outputs.at(0).type;
      break;
    case AttentionBpPart::ATTENTION_WEIGHTS:
      // P[B,H,Q,S] copied into dot_product_attention's output 1, native's softmaxed weights
      // [B,(H),S,Q] (matmul(keys, queries, transX)'s own layout).
      step.layout.space = {B, H, Sq, Sk};
      step.reads[0].index = identityMap(step.layout.space);
      step.layout.output = AttentionBpIndexMap{{B, H, Sq, Sk}, {H * Sk * Sq, Sk * Sq, 1, Sq}, {1, 1, 1, 1}};
      step.output = 1;
      step.storage = c.outputs.at(1).type;
      break;
    default: break;
  }
  if (step.math.primitive == TensorOp::CONTRACT || which == AttentionBpPart::KEY_GRAD_GROUPS ||
      which == AttentionBpPart::VALUE_GRAD_GROUPS) {
    step.layout = attentionBpContractionLayout(c, which);
    if (c.legacy && step.reads.size() == 2) std::reverse(step.reads.begin(), step.reads.end());
    for (size_t r = 0; r < step.reads.size(); ++r) step.reads[r].index = step.layout.reads.at(r);
  }
  for (auto& read : step.reads)
    if (!read.caller) read.storage = plan.scratch.at(static_cast<size_t>(read.stream)).type;
  if (destination >= 0) {
    std::vector<LongType> shape;
    for (size_t d = 0; d < step.layout.space.size(); ++d)
      if (std::find(step.layout.foldAxes.begin(), step.layout.foldAxes.end(), static_cast<int>(d)) ==
          step.layout.foldAxes.end()) shape.push_back(step.layout.space[d]);
    step.layout.output = identityMap(shape);
  }
  result.steps.push_back(std::move(step));
  if (destination >= 0) reads.push_back(destination);
  const int id = static_cast<int>(result.parts.size());
  result.parts.push_back(which);
  result.destinations.push_back(destination);
  plan.stages.push_back(KernelStage{id, -1, n, order == nullptr ? 0 : order->lanes, std::move(reads)});
}

// RAW_Q/K/V -> RAW_WQ/WK/WV -> PROJECT_Q/K/V: native's multiHeadProject
// (AttentionHelper.cpp:36-68) re-expressed as this row's own contractions,
// writing q/k/v scratch in the same physical layout attentionBpDataMap's
// non-projected QUERY/KEY/VALUE parts already use. Shared verbatim by
// attentionBpStagesOf's `a.projected` branch and the forward ATTENTION
// family's own projected dispatch (dispatchAttentionFwdStages,
// AttentionStageHooks.cpp) through attentionBpAppendPart, so the two
// programs read Wq/Wk/Wv into q/k/v scratch through the exact same
// contraction, never a second copy of it.
struct AttentionProjectedQkv { int q, k, v, rawQ, rawK, rawV, wqS, wkS, wvS; };
inline AttentionProjectedQkv attentionProjectedQkvStagesOf(AttentionBpStages& result, const AttentionBpContract& c,
                                                            AttentionBpNativeMath nativeMath) {
  auto& plan = result.schedule;
  const auto& a = c.attention;
  const LongType B = a.batch, H = a.qHeads, Sq = a.seqQ, Sk = a.seqK, D = a.headDim, Dv = c.valueDim;
  const LongType NQ = c.rawNInQ, NK = c.rawNInK, NV = c.rawNInV;
  const DataType T = c.storageType;
  auto scratch = [&](LongType n, DataType type) {
    const int stream = static_cast<int>(plan.scratch.size());
    plan.scratch.push_back(KernelScratch{n, type});
    return stream;
  };
  auto part = [&](AttentionBpPart which, LongType n, int destination, std::vector<int> reads) {
    attentionBpAppendPart(result, c, nativeMath, which, n, destination, std::move(reads));
  };
  AttentionProjectedQkv s{};
  s.q = scratch(B * H * Sq * D, T);
  s.k = scratch(B * a.kvHeads * Sk * D, T);
  s.v = scratch(B * a.kvHeads * Sk * Dv, T);
  s.rawQ = scratch(B * NQ * Sq, T);
  s.rawK = scratch(B * NK * Sk, T);
  s.rawV = scratch(B * NV * Sk, T);
  s.wqS = scratch(H * D * NQ, T);
  s.wkS = scratch(H * D * NK, T);
  s.wvS = scratch(H * Dv * NV, T);
  part(AttentionBpPart::RAW_Q, B * NQ * Sq, s.rawQ, {});
  part(AttentionBpPart::RAW_K, B * NK * Sk, s.rawK, {});
  part(AttentionBpPart::RAW_V, B * NV * Sk, s.rawV, {});
  part(AttentionBpPart::RAW_WQ, H * D * NQ, s.wqS, {});
  part(AttentionBpPart::RAW_WK, H * D * NK, s.wkS, {});
  part(AttentionBpPart::RAW_WV, H * Dv * NV, s.wvS, {});
  part(AttentionBpPart::PROJECT_Q, B * H * Sq * D, s.q, {s.wqS, s.rawQ});
  part(AttentionBpPart::PROJECT_K, B * a.kvHeads * Sk * D, s.k, {s.wkS, s.rawK});
  part(AttentionBpPart::PROJECT_V, B * a.kvHeads * Sk * Dv, s.v, {s.wvS, s.rawV});
  return s;
}

// LOGITS -> [SCALE/BIAS/MASK/BOUNDED] -> ROW_MAX/EXPONENTIALS/ROW_MASS/
// PROBABILITIES -> [dropout]: native's softmax exactly as backward4D already
// recomputes it. Shared verbatim by attentionBpStagesOf (every kind, not
// only `a.projected`) and dispatchAttentionFwdStages's own projected
// recompute (AttentionStageHooks.cpp) through attentionBpAppendPart.
struct AttentionProbabilities { int logits, p, pd, keep; };
inline AttentionProbabilities attentionProbabilitiesStagesOf(AttentionBpStages& result, const AttentionBpContract& c,
                                                              const AttentionBpOrders& orders,
                                                              AttentionBpNativeMath nativeMath, int q, int k) {
  auto& plan = result.schedule;
  const auto& a = c.attention;
  const LongType B = a.batch, H = a.qHeads, Sq = a.seqQ, Sk = a.seqK;
  const LongType rows = B * H * Sq, scores = rows * Sk;
  const DataType T = c.storageType, AccT = c.accumulatorType;
  auto scratch = [&](LongType n, DataType type) {
    const int stream = static_cast<int>(plan.scratch.size());
    plan.scratch.push_back(KernelScratch{n, type});
    return stream;
  };
  auto part = [&](AttentionBpPart which, LongType n, int destination, std::vector<int> reads,
                  const ReduceOrder* order = nullptr) {
    attentionBpAppendPart(result, c, nativeMath, which, n, destination, std::move(reads), order);
  };
  int logits = scratch(scores, T);
  part(AttentionBpPart::LOGITS, scores, logits, c.logitsInput >= 0 ? std::vector<int>{} : std::vector<int>{q, k});
  if (c.logitsInput < 0) {
    if (c.legacy && c.scale != 1.0) {
      const int scaled = scratch(scores, T);
      part(AttentionBpPart::SCALE_LOGITS, scores, scaled, {logits});
      logits = scaled;
    }
    if (c.biasInput >= 0) {
      const int biased = scratch(scores, T);
      part(AttentionBpPart::BIAS_LOGITS, scores, biased, {logits});
      logits = biased;
    }
    if (c.valueMaskInput >= 0) {
      const int masked = scratch(scores, T);
      part(AttentionBpPart::KEY_MASK_LOGITS, scores, masked, {logits});
      logits = masked;
    }
    if (a.causal || a.window > 0) {
      const int bounded = scratch(scores, T);
      part(AttentionBpPart::BOUNDED_LOGITS, scores, bounded, {logits});
      logits = bounded;
    }
  }
  const int maximum = scratch(rows, AccT), exponents = scratch(scores, AccT), mass = scratch(rows, AccT);
  const int p = scratch(scores, T);
  part(AttentionBpPart::ROW_MAX, rows, maximum, {logits}, &orders.softmax);
  part(AttentionBpPart::EXPONENTIALS, scores, exponents, {logits, maximum});
  part(AttentionBpPart::ROW_MASS, rows, mass, {exponents}, &orders.softmax);
  part(AttentionBpPart::PROBABILITIES, scores, p, {exponents, mass});
  AttentionProbabilities out{logits, p, p, -1};
  if (c.dropout > 0.0) {
    const int keep = scratch(scores, T);
    part(AttentionBpPart::KEEP_SCALE, scores, keep, {});
    const int pd = scratch(scores, T);
    part(AttentionBpPart::DROPPED_PROBABILITIES, scores, pd, {p, keep});
    out.pd = pd;
    out.keep = keep;
  }
  return out;
}

// Central stage list and storage boundaries. The forward's output, weights
// and LSE are intentionally absent: native backward only reuses LOGITS and
// the dropout KEEP mask. Scratch P, dP, dP*P, rowsum, dP-rowsum, dLogits and
// scale*dLogits stay separate so low-precision native's rounding is retained.
inline AttentionBpStages attentionBpStagesOf(const AttentionBpContract& c, const AttentionBpOrders& orders,
                                            AttentionBpNativeMath nativeMath) {
  AttentionBpStages result;
  auto& plan = result.schedule;
  plan.staged = true;
  if (!c.supported()) {
    plan.rejection = c.reason.empty() ? c.attention.reason : c.reason;
    return result;
  }
  const auto& a = c.attention;
  const LongType B = a.batch, H = a.qHeads, G = a.qHeads / a.kvHeads;
  const LongType Sq = a.seqQ, Sk = a.seqK, D = a.headDim, Dv = c.valueDim;
  const LongType rows = B * H * Sq, scores = rows * Sk;
  const DataType T = c.storageType;
  auto scratch = [&](LongType n, DataType type) {
    const int stream = static_cast<int>(plan.scratch.size());
    plan.scratch.push_back(KernelScratch{n, type});
    return stream;
  };
  auto part = [&](AttentionBpPart which, LongType n, int destination, std::vector<int> reads,
                  const ReduceOrder* order = nullptr) {
    attentionBpAppendPart(result, c, nativeMath, which, n, destination, std::move(reads), order);
  };
  int q, k, v;
  // MULTI_HEAD_PROJECTED replaces QUERY/KEY/VALUE's direct caller reads with
  // attentionProjectedQkvStagesOf's own RAW_*/PROJECT_* contractions,
  // writing the SAME q/k/v scratch (same size, same physical layout) the
  // unmodified pipeline below already expects.
  int rawQ = -1, rawK = -1, rawV = -1, wqS = -1, wkS = -1, wvS = -1;
  if (a.projected) {
    const auto qkv = attentionProjectedQkvStagesOf(result, c, nativeMath);
    q = qkv.q; k = qkv.k; v = qkv.v;
    rawQ = qkv.rawQ; rawK = qkv.rawK; rawV = qkv.rawV;
    wqS = qkv.wqS; wkS = qkv.wkS; wvS = qkv.wvS;
  } else {
    q = scratch(B * H * Sq * D, T);
    k = scratch(B * a.kvHeads * Sk * D, T);
    v = scratch(B * a.kvHeads * Sk * Dv, T);
    part(AttentionBpPart::QUERY, B * H * Sq * D, q, {});
    part(AttentionBpPart::KEY, B * a.kvHeads * Sk * D, k, {});
    part(AttentionBpPart::VALUE, B * a.kvHeads * Sk * Dv, v, {});
  }
  std::vector<int> gradReads;
  if (c.queryMaskInput >= 0) {
    // v2 masks eps in eps storage before backward4D assigns it to query storage.
    const int masked = scratch(rows * Dv, c.inputs[static_cast<size_t>(c.gradInput)].type);
    part(AttentionBpPart::MASKED_OUTPUT_GRAD, rows * Dv, masked, {});
    gradReads.push_back(masked);
  }
  const int go = scratch(rows * Dv, T);
  // MULTI_HEAD_PROJECTED replaces OUTPUT_GRAD's direct caller read of dO with
  // UNPROJECT_OUTPUT_GRAD, writing the same go scratch in the same physical
  // layout (attentionBpDataMap's gradInput convention) the pipeline below
  // already expects.
  int rawDO = -1, woS = -1;
  if (a.projected) {
    rawDO = scratch(B * c.outputDim * Sq, T);
    woS = scratch(H * Dv * c.outputDim, T);
    part(AttentionBpPart::RAW_GRAD_OUTPUT, B * c.outputDim * Sq, rawDO, {});
    part(AttentionBpPart::RAW_WO, H * Dv * c.outputDim, woS, {});
    part(AttentionBpPart::UNPROJECT_OUTPUT_GRAD, rows * Dv, go, {rawDO, woS});
  } else {
    part(AttentionBpPart::OUTPUT_GRAD, rows * Dv, go, gradReads);
  }
  const auto probs = attentionProbabilitiesStagesOf(result, c, orders, nativeMath, q, k);
  const int p = probs.p;
  int pd = probs.pd, keep = probs.keep;
  const int gv = scratch(B * H * Sk * Dv, T);
  part(AttentionBpPart::VALUE_GRAD_HEADS, B * H * Sk * Dv, gv, {pd, go});
  int dp = scratch(scores, T);
  part(AttentionBpPart::PROBABILITY_GRAD, scores, dp, {go, v});
  if (keep >= 0) {
    const int dropped = scratch(scores, T);
    part(AttentionBpPart::DROPPED_PROBABILITY_GRAD, scores, dropped, {dp, keep});
    dp = dropped;
  }
  const int product = scratch(scores, T), dot = scratch(rows, T);
  const int centered = scratch(scores, T), dl = scratch(scores, T);
  part(AttentionBpPart::PROBABILITY_PRODUCT, scores, product, {dp, p});
  part(AttentionBpPart::ROW_DOT, rows, dot, {product}, &orders.rowDot);
  part(AttentionBpPart::CENTERED_PROBABILITY_GRAD, scores, centered, {dp, dot});
  part(AttentionBpPart::LOGIT_GRAD, scores, dl, {centered, p});
  if (c.biasOutput >= 0) {
    LongType count = 1;
    for (LongType d : c.outputs[static_cast<size_t>(c.biasOutput)].shape) count *= d;
    part(AttentionBpPart::ZERO_BIAS_GRAD, count, -1, {});
    LongType used = 1;
    for (int d = 0; d < 4; ++d) used *= d == 3 && c.biasShape4[3] != 1 ? Sk : c.biasShape4[d];
    const bool reduceBias = !attentionBpBiasGradientLayout(c).foldAxes.empty();
    part(AttentionBpPart::BIAS_GRAD, used, -1, {dl}, reduceBias ? &orders.bias : nullptr);
  }
  const int ds = scratch(scores, T);
  part(AttentionBpPart::SCALED_LOGIT_GRAD, scores, ds, {dl});
  const int gq = scratch(rows * D, T), gk = scratch(B * H * Sk * D, T);
  part(AttentionBpPart::QUERY_GRAD_HEADS, rows * D, gq, {ds, k});
  part(AttentionBpPart::KEY_GRAD_HEADS, B * H * Sk * D, gk, {ds, q});
  int reducedK = gk, reducedV = gv;
  if (G > 1) {
    reducedK = scratch(B * a.kvHeads * Sk * D, T);
    reducedV = scratch(B * a.kvHeads * Sk * Dv, T);
    // Sum independently rounded per-head GEMM results. A contraction over
    // concatenated (group,query) is NOT native's association.
    part(AttentionBpPart::KEY_GRAD_GROUPS, B * a.kvHeads * Sk * D, reducedK, {gk}, &orders.group);
    part(AttentionBpPart::VALUE_GRAD_GROUPS, B * a.kvHeads * Sk * Dv, reducedV, {gv}, &orders.group);
  }
  if (a.projected) {
    // Recompute the pre-Wo attention output from this step's own softmax
    // probabilities (pd) and the projected V (v), then produce the four
    // weight gradients and unproject dQ/dK/dV back to native's raw ABI --
    // multi_head_dot_product_attention.cpp:268-302's attnContigBp/dLdWo/
    // multiHeadProjectBp sequence, re-expressed as this row's own
    // contractions (see each part's attentionBpContractionLayout case for
    // the exact index algebra, cited against the native line numbers).
    const int attnOut = scratch(B * Sq * H * Dv, T);
    part(AttentionBpPart::FORWARD_ATTN_OUT, B * Sq * H * Dv, attnOut, {pd, v});
    part(AttentionBpPart::WEIGHT_GRAD_WO, H * Dv * c.outputDim, -1, {attnOut, rawDO});
    part(AttentionBpPart::WEIGHT_GRAD_WQ, H * D * c.rawNInQ, -1, {gq, rawQ});
    part(AttentionBpPart::WEIGHT_GRAD_WK, H * D * c.rawNInK, -1, {reducedK, rawK});
    part(AttentionBpPart::WEIGHT_GRAD_WV, H * Dv * c.rawNInV, -1, {reducedV, rawV});
    part(AttentionBpPart::UNPROJECT_QUERY_GRAD, B * c.rawNInQ * Sq, -1, {gq, wqS});
    part(AttentionBpPart::UNPROJECT_KEY_GRAD, B * c.rawNInK * Sk, -1, {reducedK, wkS});
    part(AttentionBpPart::UNPROJECT_VALUE_GRAD, B * c.rawNInV * Sk, -1, {reducedV, wvS});
  } else {
    part(AttentionBpPart::QUERY_GRAD, rows * D, -1, {gq});
    part(AttentionBpPart::KEY_GRAD, B * a.kvHeads * Sk * D, -1, {reducedK});
    part(AttentionBpPart::VALUE_GRAD, B * a.kvHeads * Sk * Dv, -1, {reducedV});
  }
  return result;
}

}  // namespace kernelspec
}  // namespace sd
#endif  // LIBND4J_KERNELSPEC_ATTENTIONBPTEMPLATES_H
