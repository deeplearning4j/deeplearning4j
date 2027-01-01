/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch MO: mixture-of-experts ops, fused LLM blocks and parallel linears that had no row. See
// KernelSpecBatchRows.h.
//
// All sixteen ops were read against their native body and CPU helper (paths below are under
// libnd4j/include/ops/declarable/) and against the machinery the existing rows reach: MatmulContract's fixed-GEMM
// ABI, the KernelExpr body vocabulary, RowGraph composites, and the REDUCTION / NORMALIZATION programs. Four are
// stated EXACTLY and registered below. The other twelve cannot be, and a row whose lanes compute something other
// than native is worse than no row (KernelSpecLaneRowParityTest builds its native baseline from the row's own
// samples, and a production plan would run a lane that disagrees with native), so none of them carries a lane
// program: each note below names its route over primitives (ADR-0184 decision 3) and the exact missing piece instead
// ("no row" in the class headings means no row with a program). Four ops of this file's shard are registered below as
// BODY-LESS rows (the KernelSpecRowsQT.cpp precedent): mixture_of_experts, moe_gate, moe_shared_experts and
// moe_weighted_sum (classes B and C below). A body-less row has no body, composite or variant, so every lane declines
// it with RouteCause::NO_PROGRAM and native runs it. The row states the native contract the catalog checks: FUSED_LLM
// (trait bit 0: none of the four declares a MATMUL or ATTENTION trait), admission through native DECLARE_TYPES
// (effectiveKernelSpecDtypes, so the hand mask narrows nothing), and a sample call native executes.
// per_layer_embedding (KernelSpecRowsAT.cpp's class B note) is a MAP row with an exact body: the select(inRange, h +
// round(INPUT_GATHER(ple, id, j) * scale), h) form that note names, through INPUT_EXTENT for the vocabulary size.
// There is no class D: every op is a kernel.
//
// Class A -- row registered
//   gelu_and_mul (generic/nn/activation_mul_ops.cpp; helpers/cpu/activation_mul.cpp geluAndMulImpl and
//     geluTanhAndMulImpl; helpers/cuda/activation_mul.cu): the GEGLU gate in both forms iArg 0 (useTanhApprox) names,
//     on siluAndMul's contract. Native evaluates the gate value in AggregateType<X> of the gate's type X (FLOAT32 for
//     half-width and float, DOUBLE for double) and rounds it once to X, then multiplies by up at the promoted
//     accumulation type and rounds at the store: each body carries one storageRound around the gate value and the
//     last product rounds at the store.
//       erf form, useTanhApprox = 0 (an omitted iArg reads 0, native's own default):
//       (0.5 * g) * (1 + erf(g * 0.7071067811865476)). This is the registered row, and requiredIArg(0, 0) pins it: a
//       call that reaches the registered row with another value declines to native with a named reason.
//       tanh form, useTanhApprox nonzero (1 is the documented value, but native tests the iArg after it narrows to
//       int, so 2, -1 or INT_MAX take this form too): (0.5 * g) * (1 + tanh(inner)) with inner = kSqrtTwoOverPi * (g +
//       kTanhGeluCubic * g * g * g). The two constants are those of math/KernelMathConstants.h, double literals taken
//       at the compute type as native and the CUDA kernel take them, the products and the sum stand in the order
//       native writes them, and tanh is the raw primitive: native's sd_tanh<AccX, AccX> keeps the compute type, so the
//       body states neither sdTanh (which rounds to the storage type) nor a second storageRound.
//     A body cannot read an iArg (SCALAR_PARAM reads tArgs only; there is no integer-argument scalar leaf), so the
//     tanh form is an iArg variant (IArgVariants.h): the family declared after the row selects every iArg 0 whose int
//     is nonzero and builds the tanh body with no pin (an equality pin cannot state "nonzero"). An omitted or zero iArg
//     resolves to the registered row exactly as before, and a nonzero iArg whose low 32 bits are zero (2^32, LONG_MIN)
//     selects nothing and fails that row's pin, so it declines to native instead of resting on native's narrowing. The
//     variant keeps the row's signatures, alignments and sample.
//     dtype: ActivationMulSignature.h states the one promotion rule silu_and_mul shares, as the PROMOTED value-output
//     signature of PromotedValueOutputSignature.h: every gate X, up Y and output Z of {HALF, BFLOAT16, FLOAT, DOUBLE}
//     -- all 4 x 4 x 4 = 64 tuples native's ALL_FLOATS DECLARE_TYPES admits, none left to the native route. The
//     compute type is the promoted accumulation type of X, Y and Z (FLOAT32, or DOUBLE when any is DOUBLE), each
//     operand widening from its own type at the load and the one narrowing being native's store; the body's
//     storageRound is the round to X, and where X's own accumulation type (FLOAT32 for a HALF, BFLOAT16 or FLOAT
//     gate) is narrower than the compute type -- a DOUBLE up operand or output beside such a gate -- the gate value
//     evaluates scoped to that type and rounds to X before it enters the DOUBLE product (describeMap's
//     promotedValueRoundGraph). Operand placement: native REQUIREs gate->isSameShape(up) and sizes the output
//     from input 0, and its op-local traits state OP_TRAIT_SAME_SHAPE_OPERANDS as silu_and_mul's do (a broadcast
//     native throws on), so the placement is SAME_SHAPE for both operands; the row states it explicitly. Sample
//     [4, 6] x [4, 6].
//   column_parallel_linear, row_parallel_linear (generic/nn/llm_ops.cpp): the two-input form is
//     MmulHelper::mmul(A, B, C) with the defaults alpha = 1, beta = 0 -- one GEMM, MatmulArgSpec::fixedGemm (the
//     quantized_matmul row's ABI; the iArgs tpSize / tpRank / gatherOutput|reduceOutput never reach the product,
//     as in native). The optional third input is the bias add (column: always; row: only tpSize <= 1); it is not
//     stated here, and a three-input slot declines in MatmulContract (the contract takes exactly the two wired
//     operands), so native runs it. dtype: not restated, native DECLARE_TYPES is ALL_FLOATS; the product
//     contracts in gemmAccumulator's rule. Native's domain is [.., K] x [K, N] -> [.., N]: an input of rank >= 1
//     and a rank-2 weight, the shape fns keep every leading dim of the input, MmulHelper batches the weight over
//     them and a vector input gives a vector. Sample [2, 4, 8] x [8, 6], the rank-3 form whose leading dims the
//     batched presentation walks.
//   fused_gemm_swiglu_bp (generic/nn/llm_ops.cpp:962-1048): a RowGraph composite (impl/RowGraph.cpp
//     kFusedGemmSwigluBackwardGraph), ADR-0184 D2's first consumer. gate and up recomputed by two matmul nodes, the
//     shared SwiGLU derivative as ONE multi-result swish_mul_bp node (dGate, dUp: the op's same-shape, same-dtype
//     path calls siluAndMulBackward itself, AccT with one rounding at each store), dW = x^T d by two matmul nodes into
//     the real outputs, dX = dGate Wg^T + dUp Wu^T by two matmul nodes and a T add; a rank > 2 x and gradOut fold
//     their leading dims into M and dX unfolds. dtype: one floating type throughout; a call mixing dtypes is declined
//     by the graph's operand rule with its reason (native rounds gate and up into the widened matmulOutputType join,
//     :996-1002, which a matmul node's result type does not state yet -- the RowGraph node output-type binding is the
//     named follow-up), so native runs it. Sample [4, 8], [8, 5], [8, 5], [4, 5].
//
// Class B -- a named primitive is missing; no row
//   relu_layer (generic/nn/relu_layer.cpp:28-75): xw_plus_b followed by scalar::RELU with threshold tArg 0
//     (default 0). Registered in KernelSpecRowsM1.cpp as a MATMUL composite (xw_plus_b -> relu, the threshold
//     bound by parentTArg): the op now states OP_TRAIT_MATMUL, and a composite needs no epilogue param slot. A
//     direct GEMM-epilogue row would still need one: the bias row's epilogue has exactly one param, the bias
//     (MatmulContract.cpp sets numParams = 1 for it; the xw_plus_b row in KernelSpecOpTable.cpp).
//   mean_square_bp (generic/nn/llm_ops.cpp:1307-1338): dX = (x * T(2.0f / float(n))) * gradOut, n = the last-axis
//     extent of x. Its traits are REDUCTION | FULLY_WRITING | BACKWARD, so the only legal category is a REDUCTION
//     gradient row like reduce_mean_bp (its row in KernelSpecOpTable.cpp), whose scalar is a ratio of two input
//     LENGTHS (scalarLengthRatio). n is an AXIS extent: gradOut.length / x.length equals 1 / n only when gradOut
//     carries one element per retained position, while native uses n whatever gradOut's shape is, and the 2.0f /
//     float(n) is rounded through float before the cast to T. Missing: a scalar leaf for an input's last-axis
//     extent (a shape-derived leaf every lowering lane implements) with native's float-division-then-cast
//     rounding.
//   sparse_mul_mat (generic/nn/llm_norm_moe_ops.cpp:202-254): gather the per-token [H, D] weight matrix by
//     indices[t], broadcast-multiply with x[t, :, None] into a [T, H, D] buffer of the INPUT type (each product
//     rounds to T), then reduce::Sum over H. Not a GEMM (no MatmulExpansion contracts a per-row gathered right
//     operand, and a GEMM accumulates unrounded products in AccT). It is a 1:1 chain of existing rows (the gather
//     and reshape rows of KernelSpecOpTable.cpp, the multiply and reduce_sum rows of KernelSpecPilots.cpp), i.e. a
//     RowGraph, but a RowGraph lives in impl/RowGraph.cpp with an entry in declaredRowGraphs() -- the reference harness
//     replays only declared graphs, and ADR-0156 requires a graph to prove itself faithful before it is
//     registered -- and both are outside this file.
//   moe_expert_ffn (generic/nn/llm_compat_ops.cpp:183-247): despite its name a dense contraction, not an FFN:
//     onehot(expertIndices) -> multiply by routingWeights[..., None] -> reduce_sum axis 1 (gateFull [T, E]) ->
//     multiply by x -> tensormmul over (e, h) with iArgs {2, 1, 2, 2, 0, 1}. Every stage is an existing row
//     (onehot and tensormmul in KernelSpecOpTable.cpp, plus multiply, reduce_sum and reshape), so the exact form is
//     a seven-node RowGraph; same blocker as sparse_mul_mat (the graph and its declaredRowGraphs() entry belong to
//     impl/RowGraph.cpp).
//   moe_weighted_sum (generic/nn/moe_weighted_sum.cpp; helpers/cpu/moe_weighted_sum.cpp; helpers/cuda/
//     moe_weighted_sum.cu): out[t, d] =
//     sum_k w[t, k] * eo[t, k, d] accumulated sequentially in AccT = AggregateType<T> with one store cast (dense,
//     iArg 0 = 0), or a scatter-accumulate through rowIndex[r] = {token, k} (flat, iArg 0 = 1) with a third
//     INT32/INT64 input; a flat row whose token or k lies outside [0, numTokens) x [0, topK) contributes nothing on
//     both backends (CUDA adds into an AccT accumulator with atomics and casts once). The two modes have different
//     arities and operand ranks selected by an iArg, which a
//     body cannot read and requiredIArg cannot split into two rows of one op. Dense mode alone is a batched
//     [1, topK] x [topK, D] GEMM through two reshapes (a RowGraph, same blocker), whose AccT fold order and fma
//     contraction would still need proving against the native loop; flat mode has no indexed-scatter reduction
//     program at all. Route (ADR-0184 decision 3): the iArg-selected arity is an iArg-variant family (IArgVariants.h)
//     over a registered base row, and a variant is an ExprGraph MAP body, which neither mode is today (dense is a
//     RowGraph composite, flat a store at a computed index into an AccT accumulator); no integer-argument scalar leaf
//     exists to read the iArg inside one body, so the row registers nothing until both modes have a MAP-body form.
//   load_balance_loss (generic/nn/llm_norm_moe_ops.cpp:165-198): E * sum_e(mean_b(p[b, e]) * mean_b(m[b, e])).
//     Two reduce::Mean over axis 0, a T product between the two stages, then a full Sum, then the E factor
//     applied in double on the HOST (s->e<double>(0), output->p(0, ...)). No REDUCTION program folds two
//     inputs through an elementwise combine between reduce stages, and E is a shape-derived scalar leaf the body
//     vocabulary lacks. The sum, the E scale and the empty-input zero are array ops on the array's own backend
//     and stream (no host p / e<double> accessor), so the native op is CUDA-graph capturable.
//   fused_rms_norm_swiglu_bp (generic/nn/fused_llm_ops.cpp:635-675; helpers/impl/fused_rms_norm_swiglu.cpp:
//     106-180): a NORMALIZATION | BACKWARD op (no MATMUL trait) whose helper widens every operand to calcType =
//     accumulatorType(join of the five dtypes) (FLOAT32 or DOUBLE) and runs rmsNorm, two mmul(.., 1, 0), the
//     in-place siluAndMulBackward, mmul(up, wuT, dn, 1, 1) -- a GEMM that accumulates into its prior output
//     (beta = 1) -- and rmsNormBackward, which yields dX and dGamma together. A RowGraph GEMM node's tArgs are
//     [alpha] only (RowGraph.h), the multi-result node exists (ADR-0184 D2, fused_gemm_swiglu_bp above), and
//     the whole pipeline runs in a widened scratch type no node expresses. Route (ADR-0184 decision 3): the
//     multi-result node (dX and dGamma come together) and the adjoint table of the forward rms_norm and SwiGLU
//     rows, not a NORMALIZATION-category program (no NormContract arm is added); the composition has to state the
//     beta = 1 accumulating GEMM and the widened scratch type.
//   rms_norm_linear_bp (generic/nn/llm_ops.cpp:1150-1243): NORMALIZATION | BACKWARD, three outputs (dX, dGamma,
//     dW). The recomputation x * Reciprocal(Sqrt(mean(x^2) + eps)) (:1165-1174), two GEMMs, then the rms-norm
//     input gradient as a chain of NDArray ops, each rounding to T. Same route as fused_rms_norm_swiglu_bp: the
//     multi-result node (three results) and the adjoint table, with the embedded GEMM backward composed from GEMM
//     rows, not a NORMALIZATION row. x may be rank >= 2 (as in the forward
//     row, and the dGamma reduction handles batch dims): at rank > 2 the leading dims of `scaled` and gradOut
//     flatten before the weight-gradient GEMM (:1183-1196), so dW stays rank 2 and sums every leading position.
//
// Class C -- a composition over several building blocks, no new contract (ADR-0184 decision 3); no row
//   mixture_of_experts (generic/nn/attention/mixture_of_experts.cpp; helpers/cpu/mixture_of_experts.cpp and
//     helpers/cuda/mixture_of_experts.cu, mixtureOfExpertsSimple): per token a router GEMM, a softmax, a top-K, an
//     optional renormalisation, then topK expert GEMVs gathered by expert index and a weighted accumulate into the
//     output. Every router logit, the softmax, the top-K scores, each expert dot product and the weighted sum
//     accumulate in AccT (double for DOUBLE, float otherwise) on both backends and round to T once, at the store. No
//     existing row routes by data-dependent expert index, and top_k is a two-result row that a RowGraph node
//     cannot be today. Route (ADR-0184 decision 3): TAKE by expert index (INPUT_GATHER reads the expert weights
//     at the data-dependent expert coordinate), the existing top_k and softmax rows, and a multi-result node for
//     top_k's two results; the capacity admission scan below is a scan / keyed fold. No routed-expert dispatch
//     contract.
//     The native contract: outputs in the order of the Java MixtureOfExperts op -- 0 output, 1 router_probs (the
//     softmax over every expert, before the selection and any renormalisation), 2 expert_indices (INT64, descending
//     by probability, the lower expert index first among equal probabilities) -- and, with returnRouterLogits
//     (bArg 1), a fourth output [batch, seq, numExperts] = input @ gatingWeights. A caller that supplies fewer
//     outputs than the shape function lists gets only those computed.
//     Former native defects, now fixed in the op: (a) returnRouterLogits wrote the second output, the slot the Java
//     op's router_probs occupies, and the op never wrote the INT64 expert_indices the Java op declares; (b)
//     useSoftmaxGating = false is rejected (the routing always softmaxes, so the flag was dead); (c) iArg 2 is
//     normalizeProbs, which is what the Java op sends and the body consumes (headers/nn.h documented expertCapacity
//     and declared `(3, 3, false, -2, 3)` -- three outputs, any tArgs -- while the implementation declares
//     `(3, -1, false, 0, 3)`; the header now documents the real outputs and declares what the implementation
//     does); (d) every operand shape (gatingWeights, expertWeights, the bias, the outputs) is validated before the
//     helper indexes raw buffers; (e) expert_dim must equal hidden_dim (a REQUIRE) instead of `std::min` silently
//     dropping every expert column past hidden_dim; (f) the CUDA top-K selected by swapping values in place and
//     reported the position a value was swapped to as its expert id, and neither backend broke ties
//     deterministically: both now select by repeated selection over the untouched probabilities with a taken flag,
//     so an index is always the expert's own and a tie goes to the lower expert index; (g) the router logits, the
//     softmax and every dot product accumulated in T, so HALF/BFLOAT16 lost the tail of a long hidden dimension; (h)
//     tArg 0, capacityFactor, was read from the Java op (default 1.0) and ignored.
//     Per-expert capacity (tArg 0, capacityFactor), now applied exactly as moe_shared_experts below applies it
//     (ADR-0186): absent, or <= 0, is unlimited (the Java default is now 0.0, sent only when positive); a positive
//     factor bounds each expert to ceil(capacityFactor * tokens * topK / numExperts) tokens, tokens = batch * seq_len,
//     limited to `tokens`. The assignments are visited in ascending flat token order and an expert keeps the first
//     `capacity` of them; a dropped assignment contributes nothing for that token and expert (no redistribution, no
//     renormalisation, no bias), and routerProbs / expertIndices / routerLogits report the router's choice before any
//     drop. One capacity formula (helpers/moe_expert_capacity.h) and one CUDA capacity kernel
//     (helpers/cuda/moe_expert_capacity.cuh) serve both ops; the same program shape: a routing pass, an in-order
//     per-expert admission scan and the expert pass (CUDA: three kernels, launched only when a limit binds).
//   moe_shared_experts (generic/nn/moe_shared_experts.cpp; helpers/cpu/moe_shared_experts.cpp and
//     helpers/cuda/moe_shared_experts.cu, moeSharedExperts): mixture_of_experts' routing plus a shared SwiGLU MLP
//     (gate, up, down GEMMs with silu) and three outputs of two dtype classes (output, routerProbs, INT64
//     expertIndices). Same route as mixture_of_experts, the three outputs being one multi-result node.
//     The router logits, the softmax, the
//     top-K scores, the shared and the routed dot products and the weighted sum accumulate in AccT (double for DOUBLE,
//     float otherwise) on both backends and round to T once, at the store; the top-K selects by repeated selection
//     over the untouched probabilities (the lower expert index first among equal probabilities) on both -- the CUDA
//     top-K had swapped values in place and reported the position a value was swapped to as its expert id.
//     The shared expert's intermediate silu(x @ gate) * (x @ up) belongs to the token, so both backends compute it once
//     per token and project it down for every output dimension (O(hidden * intermediate) per token); the CUDA kernel had
//     recomputed both dot products for every output dimension (O(hidden * hidden * intermediate)). It keeps the
//     intermediate in shared memory when it fits beside the routing scratch and in a global scratch row per token when it
//     does not; every value and accumulation order is the one the per-output-dimension kernel used.
//     Per-expert capacity (tArg 0, capacityFactor): absent, or <= 0, is unlimited (the former default of 1.0 was read
//     and ignored); a positive factor bounds each routed expert to ceil(capacityFactor * tokens * topK /
//     numRoutedExperts) tokens, tokens = batch * seq_len, limited to `tokens`. The assignments are visited in
//     ascending flat token order and an expert keeps the first `capacity` of them; a dropped assignment contributes
//     nothing for that token and expert (no redistribution, no renormalization), the shared expert is never limited,
//     and routerProbs / expertIndices report the router's choice before any drop. Deciding capacity across tokens
//     needs every token's routing first, so a routing pass, an in-order per-expert admission scan and the expert pass
//     (CUDA: three kernels, launched only when a limit binds) -- the admission scan is a keyed fold (ADR-0184
//     building block) between the routing pass and the expert pass, not a program shape of its own.
//     expert_hidden must equal hidden_size (a REQUIRE) instead of a `std::min` truncation of the routed columns.
//   moe_gate (generic/nn/moe_gate.cpp:40-115): router GEMM, softmax, topKFunctor, a renormalising divide,
//     onehot, two means, a product and a reduceNumber: three outputs (INT64 expertIndices, weights, a [1] aux
//     loss), the last scaled by coeff * E as an array op (:106). Every stage exists as a row, but top_k is two-result and
//     the outputs mix dtype classes, so it is neither a RowGraph today nor a single program. Route (ADR-0184
//     decision 3): the multi-result node over those rows, the same composition as mixture_of_experts, with no routed
//     dispatch contract. The campaign's "broken in production" note for this op could not
//     be reproduced by reading (every REQUIRE, the topK range and the shape fn agree with the body, and
//     TestMoeGate is green on nd4j-native); the defect found was the host traffic (auxLoss->p,
//     balance->e<double>(0)), which broke CUDA-graph capture and forced a D2H sync, and is now array ops.
//   segment_gemm (generic/nn/segment_gemm_ops.cpp; helpers/cpu/segment_gemm.cpp; helpers/cuda/segment_gemm.cu): per
//     expert e, output[offset_e : offset_e + size_e, :] = input[...] @ weights[e], with offsets and sizes read from two
//     INT32/INT64 tensors. The op carries OP_TRAIT_MATMUL, but no MatmulExpansion contracts rows selected by an
//     index table: matmulArgs.operandLists is a fixed list of pairs, not data-dependent row ranges. Route
//     (ADR-0184 decision 3): a keyed fold over the segment table (the first covering segment wins) and a store at
//     a computed index (the row's destination) around the existing GEMM row; no segmented-GEMM contract. The native
//     contract (both backends): a segment is [offset, offset + size) clipped
//     to [0, totalTokens); the first expert whose segment covers a row wins, so overlapping segments never race;
//     a row no segment covers is zeroed (the op declares FULLY_WRITING); every sum accumulates in
//     AccT = AggregateType<T> over raw buffers addressed by strides, with one store cast.

#include <graph/kernelspec/ActivationMulSignature.h>
#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <math/KernelMathConstants.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <cstdint>
#include <string>

namespace sd {
namespace kernelspec {

#if NOT_EXCLUDED(OP_gelu_and_mul)
namespace {

// geluAndMulImpl / geluTanhAndMulImpl: the gate value rounded once to the gate's storage type, multiplied by up, the
// product rounding at the store. `tanhApproximation` is the form iArg 0 (useTanhApprox) names.
Expr geluAndMulProduct(ExprGraph& g, bool tanhApproximation) {
  auto gate = g.input(0);
  auto up = g.input(1);
  if (tanhApproximation) {
    // static_cast<AccX>(kSqrtTwoOverPi) * (g + static_cast<AccX>(kTanhGeluCubic) * g * g * g): the double constants at
    // the compute type, the products left to right.
    auto cubic = g.c(math::kernel::kTanhGeluCubic);
    auto inner = g.c(math::kernel::kSqrtTwoOverPi) * (gate + cubic * gate * gate * gate);
    // geluTanhGateValue: (0.5 * g) * (1 + sd_tanh<AccX, AccX>(inner)) at the compute type, rounded once to T.
    auto gelu = storageRound((0.5 * gate) * (1.0 + tanh(inner)));
    // outPtr[z] = static_cast<Z>(AccT(gelu) * AccT(up)): the product rounds at the store.
    return gelu * up;
  }
  // static_cast<AccX>(0.7071067811865476): the double literal at the compute type.
  auto invSqrtTwo = g.c(0.7071067811865476);
  // geluGateValue: (0.5 * g) * (1 + erf(g * 0.7071...)) at the compute type, rounded once to T.
  auto gelu = storageRound((0.5 * gate) * (1.0 + erf(gate * invSqrtTwo)));
  // outPtr[z] = static_cast<Z>(AccT(gelu) * AccT(up)): the product rounds at the store.
  return gelu * up;
}

// activation_mul_ops.cpp: `int useTanh = iArgs.size() > 0 ? INT_ARG(0) : 0; if (useTanh) tanh form else erf form`. The
// documented values are 0 (erf) and 1 (tanh approximation), but native tests the iArg after it narrows to int, so every
// value whose int is nonzero -- 2, -1, 7, INT_MIN, INT_MAX, 2^32 + 1 -- is the tanh form, and the family names it for
// all of them (one variant, selector 1). Two calls resolve to the registered row: an omitted or zero iArg, which its
// pin of iArg 0 to 0 states as the erf form, and a nonzero iArg whose low 32 bits are zero (2^32, LONG_MIN), which
// native runs as the erf form only because of that narrowing. The row neither states nor depends on the narrowing, so
// that call selects nothing here, fails the pin, and declines to native.
int64_t selectGeluAndMul(const LongType* iArgs, int numIArgs, int64_t /*rowParam*/) {
  if (iArgs == nullptr || numIArgs <= 0) return -1;
  const int useTanh = static_cast<int>(iArgs[0]);
  return useTanh != 0 ? 1 : -1;
}

// The registered row with the tanh body and its pin of iArg 0 to 0 dropped: the variant is reached only through the
// select above, and an equality pin cannot state "nonzero". The signatures, alignments and sample are the row's own.
void buildGeluAndMul(const KernelSpec& /*base*/, int64_t /*selector*/, int64_t /*rowParam*/, KernelSpec* variant) {
  variant->body = ExprGraph();
  const Expr root = geluAndMulProduct(variant->body, true);
  variant->body.setRoot(root);
  variant->hasBody = true;
  variant->requiredIArgs.clear();
}

}  // namespace
#endif

bool registerMORows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_moe_expert_ffn)
  // moe_expert_ffn (generic/nn/llm_compat_ops.cpp:185-256): a dense expert contraction, not an FFN. Native: gateFull[t,e]
  // = sum_k routingWeights[t,k] * onehot(expertIndices)[t,k,e]; xg[t,e,h] = gateFull[t,e] * input[t,h]; output[t,d] =
  // tensormmul(xg, expertWeights) (iArgs 2,1,2,2,0,1). The composite is kMoeExpertFfnGraph (RowGraph.cpp, declared in
  // declaredRowGraphs()). Analog: lora_matmul attach (OpTable). Admission is native DECLARE_TYPES through
  // effectiveKernelSpecDtypes (the gelu_and_mul note below): value slots ALL_FLOATS, index slot ALL_INTS, output ALL_FLOATS.
  require(KernelSpecBuilder("moe_expert_ffn")
              .category(KernelCategory::MATMUL)
              .traits(kernelCategoryTrait(KernelCategory::MATMUL))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(4)
              .sampleInputShapes({{4, 6}, {3, 6, 5}, {4, 2}, {4, 2}})
              .composite(&kMoeExpertFfnGraph)
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_gelu_and_mul)
  // gelu_and_mul: the erf form of activation_mul_ops.cpp, the gate value evaluated at the compute type and rounded
  // once to the storage type, as geluAndMulImpl does (see the class A note above); the tanh form (every iArg 0 whose int
  // is nonzero) is the variant declared after it. The body is shaped like silu_and_mul's row (Pilots), which shares
  // the two-operand BINARY_ELEMENTWISE ABI and the operand tuples of ActivationMulSignature.h (all 64 (gate, up,
  // output) tuples of the floating types); the additions are the placement native's REQUIRE states and the iArg the
  // body assumed. dtypes() is the float mask that signature describes (the registry's hand mask: the row's admission
  // is native's DECLARE_TYPES through effectiveKernelSpecDtypes).
  require(KernelSpecBuilder("gelu_and_mul")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES)
              .signature(activationMulSignature())
              .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::SAME_SHAPE})
              .requiredIArg(0, 0)
              .sampleInputShapes({{4, 6}, {4, 6}})
              .body([](ExprGraph& g) { return geluAndMulProduct(g, false); })
              .registerSpec(&rowErr));
  require(declareIArgVariants("gelu_and_mul", IArgVariantFamily{&selectGeluAndMul, &buildGeluAndMul}, 0, &rowErr));
#endif

#if NOT_EXCLUDED(OP_column_parallel_linear)
  // column_parallel_linear (llm_ops.cpp): MmulHelper::mmul(input, weightShard, output) with no
  // transpose or scaling argument, plus an optional third bias input added to the stored product
  // (*output += *biasShard). The two-input sample stays the plain rank-3 fixed GEMM.
  require(KernelSpecBuilder("column_parallel_linear")
              .category(KernelCategory::MATMUL)
              .traits(kernelCategoryTrait(KernelCategory::MATMUL))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .matmulExpansion(MatmulExpansion::GEMM)
              .matmulArgs({2, false, false, -1, false, true, 0, true, true})
              .matmulEpilogue([](ExprGraph& g) { return storageRound(g.input(0)) + storageRound(g.input(1)); })
              .sampleInputShapes({{2, 4, 8}, {8, 6}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_row_parallel_linear)
  // row_parallel_linear (llm_ops.cpp): MmulHelper::mmul(inputShard, weightShard, output) with no
  // transpose or scaling argument; its optional third bias input is added only when tpSize <= 1
  // (iArg 0 omitted or <= 1), matching llm_ops.cpp.
  require(KernelSpecBuilder("row_parallel_linear")
              .category(KernelCategory::MATMUL)
              .traits(kernelCategoryTrait(KernelCategory::MATMUL))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .matmulExpansion(MatmulExpansion::GEMM)
              .matmulArgs({2, false, false, -1, false, true, 0, true, true})
              .matmulEpilogue([](ExprGraph& g) { return storageRound(g.input(0)) + storageRound(g.input(1)); })
              .sampleInputShapes({{2, 4, 8}, {8, 6}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_fused_gemm_swiglu_bp)
  // fused_gemm_swiglu_bp (llm_ops.cpp:962-1048): the RowGraph composite of the class A note above
  // (kFusedGemmSwigluBackwardGraph), x [.., K], wGate and wUp [K, N], gradOut [.., N] -> dX, dWGate, dWUp. The
  // op declares OP_TRAIT_MATMUL, so the row is a MATMUL-category row whose program is the graph, as lora_matmul_bp's.
  require(KernelSpecBuilder("fused_gemm_swiglu_bp")
              .category(KernelCategory::MATMUL)
              .traits(kernelCategoryTrait(KernelCategory::MATMUL))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(4)
              .sampleInputShapes({{4, 8}, {8, 5}, {8, 5}, {4, 5}})
              .composite(&kFusedGemmSwigluBackwardGraph)
              .registerSpec(&rowErr));
#endif

// Body-less rows (see the note at the top): no program, so native runs each.
#if NOT_EXCLUDED(OP_mixture_of_experts)
  // mixture_of_experts.cpp:100-278: input [B, S, H], gatingWeights [H, E], expertWeights [E, H, H] (expert_dim must
  // equal hidden_dim; bias, input 3, optional); iArgs numExperts, topK (required), normalizeProbs (omitted/0 or != 0);
  // tArg 0 capacityFactor <= 0 (declines > 0 to native); bArgs softmax gating, no router logits (3 outputs).
  // Outputs: output, routerProbs, INT64 expertIndices. Sample three tokens of H 4 over three experts, top 2.
  {
    extern const RowGraph kMixtureOfExpertsGraph;
    extern const RowGraph kMixtureOfExpertsNormalizeGraph;
    extern const RowGraph kMixtureOfExpertsBiasGraph;
    extern const RowGraph kMixtureOfExpertsBiasNormalizeGraph;
    require(KernelSpecBuilder("mixture_of_experts")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(3)
                .iArgDefault("numExperts", 0, 3)
                .iArgDefault("topK", 1, 2)
                .sampleInputShapes({{1, 3, 4}, {4, 3}, {3, 4, 4}})
                .composite(&kMixtureOfExpertsGraph)
                .compositeAlternatives({&kMixtureOfExpertsNormalizeGraph, &kMixtureOfExpertsBiasGraph,
                                        &kMixtureOfExpertsBiasNormalizeGraph})
                .notes("mixture_of_experts: 3-output RowGraph (router GEMM + decomposed softmax + 2-result top_k + "
                       "gathered expert matmul sum, AccT), 3/4-input x normalizeProbs variants")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_moe_gate)
  // moe_gate.cpp:40-139: hiddenStates [T, H], gateWeight [H, E]; iArgs topK (default 2), numExperts (default E);
  // tArg 0 auxLossCoeff (default 0.01). Outputs INT64 expertIndices [T, topK], gateWeights [T, topK], auxLoss [1].
  // Sample three tokens of H 4 over four experts, top 2.
  {
    extern const RowGraph kMoeGateGraph;
    require(KernelSpecBuilder("moe_gate")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(2)
                .iArgDefault("topK", 0, 2)
                .iArgDefault("numExperts", 1, 4)
                .sampleInputShapes({{3, 4}, {4, 4}})
                .composite(&kMoeGateGraph)
                .notes("moe_gate: 3-output RowGraph (router GEMM + softmax + 2-result top_k + onehot/mean aux loss)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_moe_shared_experts)
  // moe_shared_experts.cpp:48-216: input [B, S, H], routerWeights [H, E], routedExpertWeights [E, H, H], shared gate /
  // up [H, I], shared down [I, H] (routed bias, input 6, optional); iArgs numRoutedExperts, topK, normalizeProbs;
  // tArg 0 capacityFactor <= 0 (declines > 0 to native). Outputs: output, routerProbs, INT64 expertIndices.
  // Sample three tokens of H 4, three routed experts, top 2, shared intermediate 5.
  {
    extern const RowGraph kMoeSharedExpertsGraph;
    extern const RowGraph kMoeSharedExpertsNormalizeGraph;
    extern const RowGraph kMoeSharedExpertsBiasGraph;
    extern const RowGraph kMoeSharedExpertsBiasNormalizeGraph;
    require(KernelSpecBuilder("moe_shared_experts")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(6)
                .iArgDefault("numRoutedExperts", 0, 3)
                .iArgDefault("topK", 1, 2)
                .iArgDefault("normalizeProbs", 2, 0)
                .sampleInputShapes({{1, 3, 4}, {4, 3}, {3, 4, 4}, {4, 5}, {4, 5}, {5, 4}})
                .composite(&kMoeSharedExpertsGraph)
                .compositeAlternatives({&kMoeSharedExpertsNormalizeGraph, &kMoeSharedExpertsBiasGraph,
                                        &kMoeSharedExpertsBiasNormalizeGraph})
                .notes("moe_shared_experts: 3-output RowGraph (routed MoE path + shared SwiGLU MLP in AccT), "
                       "6/7-input x normalizeProbs variants")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_moe_weighted_sum)
  // moe_weighted_sum.cpp:59-155: iArg 0 mode (required). Dense (0): expertOutputs [T, topK, D], weights [T, topK].
  // Flat (1): expertOutputs [rows, D], weights [T, topK], rowIndex [rows, 2] INT32 / INT64 of {token, k}. Sample the
  // dense form, three tokens, top 2, D 4; the flat form is the alternative call, every (token, k) slot once.
  {
    extern const RowGraph kMoeWeightedSumDenseGraph;
    require(KernelSpecBuilder("moe_weighted_sum")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(2)
                .iArgDefault("mode", 0, 0)
                .sampleInputShapes({{3, 2, 4}, {3, 2}})
                .alternativeSampleCall({{6, 4}, {3, 2}, {6, 2}}, {1}, {},
                                       {LiteralIntInputSpec{2, {0, 0, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1}, DataType::INT32,
                                                            {6, 2}}})
                .composite(&kMoeWeightedSumDenseGraph)
                .notes("moe_weighted_sum: RowGraph for dense mode (mode == 0); flat mode declines to native")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_moe_topk_sigmoid)
  // moe_topk_sigmoid (llm_compat_ops.cpp): fused sigmoid top-K MoE router supporting legacy, score-space,
  // and logit-space load-balancing bias. Body-less FUSED_LLM row; native CUDA/CPU kernels own execution.
  require(KernelSpecBuilder("moe_topk_sigmoid")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(1)
              .iArgDefault("topK", 0, 2)
              .iArgDefault("renormalize", 1, 1)
              .iArgDefault("biasMode", 2, 0)
              .sampleInputShapes({{2, 4}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_moe_indexed_ffn)
  // moe_indexed_ffn (llm_compat_ops.cpp): sparse indexed / token-grouped routed MoE FFN supporting both
  // packed MXFP4 (U8 + UE8M0) and dense floating expert weights. Body-less FUSED_LLM row.
  require(KernelSpecBuilder("moe_indexed_ffn")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(5)
              .iArgDefault("actKind", 0, 0)
              .iArgDefault("floatOutput", 1, 0)
              .sampleInputShapes({{2, 4}, {3, 4, 4}, {3, 4, 4}, {2, 2}, {2, 2}})
              .literalIntInput(3, {0, 1, 2, 0}, DataType::INT32, {2, 2})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_clamped_squared_relu)
  require(KernelSpecBuilder("clamped_squared_relu")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(1)
              .sampleTArgs({16.0})
              .sampleInputShapes({{2, 4}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_wide_stream_read_rms_norm)
  require(KernelSpecBuilder("wide_stream_read_rms_norm")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(3)
              .iArgDefault("outDtypeCode", 0, 0)
              .sampleTArgs({1e-5})
              .sampleInputShapes({{1, 2, 3, 4}, {3}, {4}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_wide_stream_mix_write)
  require(KernelSpecBuilder("wide_stream_mix_write")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(4)
              .sampleInputShapes({{1, 2, 3, 4}, {3, 3}, {3}, {1, 2, 4}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_dsa_lightning_indexer)
  require(KernelSpecBuilder("dsa_lightning_indexer")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(6)
              .iArgDefault("topK", 0, 2)
              .sampleTArgs({0.25, -1.0e9})
              .sampleInputShapes({{1, 2, 2, 4}, {1, 2, 4}, {1, 2, 2}, {1, 4, 4}, {1, 1, 2, 4}, {}})
              .literalIntInput(5, {0}, DataType::INT64, {})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_qsa_block_indexer)
  require(KernelSpecBuilder("qsa_block_indexer")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(7)
              .iArgDefault("topKBlocks", 0, 2)
              .iArgDefault("inPlaceCache", 1, 0)
              .iArgDefault("compressRatio", 2, 2)
              .iArgDefault("ropeType", 3, 0)
              .iArgDefault("rotaryDim", 4, 4)
              .iArgDefault("hasKNorm", 5, 1)
              .sampleTArgs({0.5, -1.0e9, 10000.0, 1.0e-6})
              .sampleInputShapes({{1, 2, 2, 4}, {1, 2, 4}, {4}, {1, 4, 4}, {1, 1, 2, 4}, {}, {}})
              .literalIntInput(5, {0}, DataType::INT64, {})
              .literalIntInput(6, {0}, DataType::INT64, {})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_gdp_prepare_inputs)
  require(KernelSpecBuilder("gdp_prepare_inputs")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(5)
              .iArgDefault("H", 0, 2)
              .iArgDefault("Dk", 1, 4)
              .iArgDefault("Dv", 2, 4)
              .iArgDefault("r", 3, 2)
              .sampleTArgs({1e-6, -5.0})
              .sampleInputShapes({{1, 2, 40}, {1, 2, 4}, {1, 2, 2}, {2}, {2}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_gdp_gated_rms_norm)
  require(KernelSpecBuilder("gdp_gated_rms_norm")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(3)
              .iArgDefault("r", 0, 2)
              .iArgDefault("outDtypeCode", 1, 0)
              .sampleTArgs({1e-5})
              .sampleInputShapes({{1, 4, 2, 4}, {1, 2, 8}, {8}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_grouped_rms_norm)
  require(KernelSpecBuilder("grouped_rms_norm")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(2)
              .iArgDefault("hc", 0, 2)
              .iArgDefault("outDtypeCode", 1, 0)
              .sampleTArgs({1e-5})
              .sampleInputShapes({{1, 2, 8}, {8}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_hc_gated_mean)
  require(KernelSpecBuilder("hc_gated_mean")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(2)
              .iArgDefault("hc", 0, 2)
              .iArgDefault("outDtypeCode", 1, 0)
              .sampleInputShapes({{1, 2, 8}, {1, 2, 8}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_hc_combine)
  require(KernelSpecBuilder("hc_combine")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(2)
              .iArgDefault("hc", 0, 2)
              .iArgDefault("outDtypeCode", 1, 0)
              .sampleInputShapes({{1, 2, 8}, {1, 2, 4}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_dflash_grouped_conv)
  require(KernelSpecBuilder("dflash_grouped_conv")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(3)
              .iArgDefault("blockSize", 0, 4)
              .iArgDefault("groupSize", 1, 2)
              .iArgDefault("taps", 2, 2)
              .sampleInputShapes({{1, 4, 4}, {1, 4, 2, 2}, {2, 4}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_dflash_candidate_select)
  require(KernelSpecBuilder("dflash_candidate_select")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(5)
              .iArgDefault("topK", 0, 2)
              .sampleInputShapes({{1, 2, 4}, {1, 2, 2}, {4, 2}, {4, 2}, {1}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_casper_lm_head)
  require(KernelSpecBuilder("casper_lm_head")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_FLOAT_TYPES)
              .inputs(4)
              .iArgDefault("exactQuantType", 0, -1)
              .iArgDefault("V", 1, 8)
              .iArgDefault("K", 2, 64)
              .iArgDefault("groupSize", 3, 64)
              .iArgDefault("capacity", 4, 4)
              .sampleInputShapes({{1, 2, 64}, {8, 64}, {128}, {8, 1, 2}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_per_layer_embedding)
  // per_layer_embedding.cpp:50-111, helpers/cpu/per_layer_embedding.cpp:38-101, helpers/cuda/per_layer_embedding.cu:
  // hiddenStates [B, S, D], pleWeight [V, D] of hidden's dtype, tokenIds [B, S] INT32 / INT64, the output hidden's
  // shape and dtype; tArg 0 scale (default 1), taken as T(scale). In range (0 <= id < V): out = h + T(ple[id, j] *
  // scaleT), each T operation rounding (the float16 / bfloat16 operators round per operation, and the build compiles
  // with -ffp-contract=off / --fmad=false, so FLOAT and DOUBLE round the product too). Out of range: out = h, stored as
  // is (ADR-0128; neither backend reads the table or adds). The op-local traits are DATA_MOVEMENT | FULLY_WRITING,
  // which SHAPE_MAPPED_ELEMENTWISE (trait bit 0) admits, as matrix_diag_part's row does with the same traits. Compute
  // PROMOTED: FLOAT32 for HALF / BFLOAT16 / FLOAT and DOUBLE for DOUBLE, with the product's storageRound rounding to
  // input 0's type T. The ids are an index input gathered at INT64, so every id is compared exactly. Samples: three
  // tokens of D 4 over a vocabulary of 5, the ids {0, 4, 2} (both table edges) and, in the alternative, {-1, 5, 3}
  // (below and at V, out of range, then in range).
  {
    KernelTypeSignature sig;
    sig.inputs = {KDT_FLOAT_TYPES, KDT_FLOAT_TYPES, KDT_I32 | KDT_I64};
    sig.indexInputs = 1u << 2;
    sig.sameInputTypes = false;
    sig.output = KDT_FLOAT_TYPES;
    sig.outputRule = KernelOutputRule::SAME_AS_INPUT0;
    sig.compute = KernelComputeType::PROMOTED;
    sig.bodyDescribes = true;
    sig.note = "hidden and the table of one float type T, INT32 / INT64 token ids";
    require(KernelSpecBuilder("per_layer_embedding")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(3)
                .signature(sig)
                .scalar("scale", 0, 1.0)
                // hidden is read at the output's own position; the table and the ids only through INPUT_GATHER.
                .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::GATHERED,
                             KernelOperandAlignment::GATHERED})
                // per_layer_embedding.cpp:58-84, every REQUIRE native states, plus the one geometry no lane can address:
                // an empty table (V == 0) has no row for the gather leaf, which every lane evaluates beside the select
                // (native copies hidden there), so that call declines to native exactly as resolveFlatGathers declines
                // an operand with no element.
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.size() != 3)
                    return "per_layer_embedding: hidden_states, ple_weight and token_ids must all be wired";
                  const std::vector<LongType>& hidden = call.inputShapes[0];
                  const std::vector<LongType>& table = call.inputShapes[1];
                  const std::vector<LongType>& ids = call.inputShapes[2];
                  if (hidden.size() != 3 || table.size() != 2 || ids.size() != 2)
                    return "per_layer_embedding: hidden_states, ple_weight and token_ids must be rank 3, 2 and 2";
                  if (ids[0] != hidden[0] || ids[1] != hidden[1])
                    return "per_layer_embedding: token_ids must be [batch, seq_len] of hidden_states";
                  if (table[1] != hidden[2])
                    return "per_layer_embedding: ple_weight's hidden_dim must equal hidden_states'";
                  if (call.inputTypes != nullptr) {
                    if (call.inputTypes->size() != 3)
                      return "per_layer_embedding: expected 3 operand dtypes for hidden_states, ple_weight and token_ids";
                    if ((*call.inputTypes)[1] != (*call.inputTypes)[0])
                      return "per_layer_embedding: ple_weight's dtype must equal hidden_states'";
                  }
                  if (call.outputShape != hidden) return "per_layer_embedding: the output must have hidden_states' shape";
                  if (table[0] == 0)
                    return "per_layer_embedding: an empty table leaves the gather leaf no row to address";
                  return "";
                })
                .sampleInputShapes({{1, 3, 4}, {5, 4}, {1, 3}})
                .literalIntInput(2, {0, 4, 2}, DataType::INT32, {1, 3})
                .alternativeSampleCall({{1, 3, 4}, {5, 4}, {1, 3}}, {}, {},
                                       {LiteralIntInputSpec{2, {-1, 5, 3}, DataType::INT32, {1, 3}}})
                .notes("per_layer_embedding: select(0 <= id < V, h + round(INPUT_GATHER(ple, safeId, j) * T(scale)), h), "
                       "the id gathered at INT64 and V the table's INPUT_EXTENT")
                .body([](ExprGraph& g) {
                  const auto index = [&g](Expr node) {
                    g.setNodePolicy(node, DataType::INT64, false);
                    return node;
                  };
                  // The destination [b, s, j] and its token id, read exactly at INT64.
                  const Expr b = index(g.outputCoord(0));
                  const Expr s = index(g.outputCoord(1));
                  const Expr j = index(g.outputCoord(2));
                  const Expr id = index(g.inputGather(2, {b, s}));
                  // tokenRowInRange: 0 <= id < V, V the table's row count.
                  const Expr vocab = index(g.inputExtent(1, 0));
                  const Expr zero = index(g.c(0.0));
                  const Expr nonNegative = index(g.binary(ExprOp::CMP_GE, id, zero));
                  const Expr belowVocab = index(g.binary(ExprOp::CMP_LT, id, vocab));
                  // An address-safe row: the id when in range, else row 0 (V > 0 by the operand rule); the value read
                  // there is discarded by the final select.
                  const Expr row = index(select(nonNegative, index(select(belowVocab, id, zero)), zero));
                  const Expr hidden = g.input(0);
                  // ple[id, j] * T(scale), rounded to T, then the add, rounded at the store.
                  const Expr term = storageRound(g.binary(ExprOp::MUL, g.inputGather(1, {row, j}), g.scalarParam(0)));
                  const Expr sum = g.binary(ExprOp::ADD, hidden, term);
                  return select(nonNegative, select(belowVocab, sum, hidden), hidden);
                })
                .registerSpec(&rowErr));
  }
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
