/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch AT: attention / positional ops that had no row. See
// KernelSpecBatchRows.h.
//
// Each op of this batch was read against its native body and CPU helper (paths
// below are under libnd4j/include/ops/declarable/) and against the machinery the
// existing rows reach: AttentionContract (flash_attention, grouped_query_attention,
// sliding_window_attention, dot_product_attention*, onnx_multi_head_attention),
// the INDIRECT IndexMovement read (gather, embedding_lookup), the ROPE and
// apply_alibi programs, KvCache/PagedKvAppend, and the RowGraph composites.
// None of them can be stated EXACTLY with what exists today, and a row whose
// lanes compute a different equation than native is worse than no row:
// KernelSpecLaneRowParityTest builds its native baseline from the row's own
// samples, and a production plan would run a lane that disagrees with native.
// So every row below is BODY-LESS (the KernelSpecRowsQT.cpp precedent): no body,
// no composite, no attentionArgs and no variant. Every lane declines each
// dispatch with RouteCause::NO_PROGRAM (RowDispatch.cpp admitOnRegisteredLane; a
// FUSED_ATTENTION row without attentionArgs declines in describeAttentionFamily,
// RowDispatchSelect.cpp, "declares neither a forward nor a backward attention
// ABI"), and native runs it. What a row does state is the native contract the
// catalog checks: the category its op-local traits name (FUSED_ATTENTION for an
// op declaring OP_TRAIT_ATTENTION, else FUSED_LLM, whose trait bit is 0), admission
// through native DECLARE_TYPES (effectiveKernelSpecDtypes; the hand mask is the
// body-less KDT_COMMON_TYPES and narrows nothing), and a sample call that native
// executes (iArgs, tArgs, and the INT32 / INT8 table operands as literals), so
// NATIVE_REFUSES_EVERY_SAMPLE stays clear. Each op's lane route is a composition
// over primitives (ADR-0184 decision 3): the primitive it still lacks, or the
// composition itself, is recorded below so its program can be added to its row
// the day that primitive lands. A missing capability is never answered with an
// op-shaped contract field, fold schedule or stage hook. There is no class D
// (every op below is a kernel).
//
// Rowed here beyond the class lists below: fused_rms_norm_swiglu_bp and
// rms_norm_linear_bp (their route is KernelSpecRowsMO.cpp's class B note),
// gated_delta_net_block (conv1d + projections + gated_delta_rule + RMSNorm +
// output GEMM: a multi-result composition whose recurrence is the
// gated_delta_rule row's, with three outputs of one dtype), gated_linear_attn,
// lightning_attention and linear_attention_decode (recurrent linear attention:
// a scan over the sequence with a [Dk, Dv] state per head, which no
// AttentionContract region states), and two_way_cross_attention[_bp] (two
// coupled cross attentions with two / six outputs: two multi-result nodes over
// the whole-tensor attention composition). The rows of per_layer_embedding
// (KernelSpecRowsMO.cpp), timestep_embedding and relative_position_bias
// (KernelSpecRowsVL.cpp) are registered by their own batches; their route
// stays recorded here.
//
// Class B -- one named field, leaf or building block is missing:
//   kv_cache_attention (generic/nn/llm_norm_moe_ops.cpp:259-282) -- the adapter
//     runs grouped_query_attention with bArgs {false} (:271), i.e. ALWAYS
//     non-causal, and reads no bArg. The grouped_query_attention row's ABI
//     decodes causal as bArg 0, default TRUE (AttentionContract.cpp:459, native
//     llm_ops.cpp:430), so a row reusing it computes causal attention on every
//     call that does not carry bArg 0 = false. AttentionArgSpec (KernelSpec.h)
//     needs a fixed-causal declaration (causalBArg = -1, causalDefault = false)
//     read at AttentionContract.cpp:459 -- an argument convention that no op
//     name keys (ADR-0184 decision 3); the row is then
//     {true, 0, 1, 2, false, false, -1} over KDT_FLOAT_TYPES.
//   cascade_attention (generic/nn/cascade_attention_ops.cpp:50-87, helpers/cpu/
//     cascade_attention.cpp:35-137) -- composed, not a new fold schedule or
//     stage hook (ADR-0184 decision 3): (1) a RowGraph LOOP over the
//     chunkSize-key chunks whose body yields per chunk a max, an exp-sum and an
//     unnormalised P.V (one multi-result node), merged into a running triple by
//     the log-sum-exp rescale, then ONE divide by the total exp-sum (the existing
//     online/deferred-reciprocal folds associate and round differently, so the
//     merge is stated step by step rather than borrowed); (2) that loop's
//     accumulators in the STORAGE type T (native has no AccT); (3) a head-first
//     [B,H,S,D] Q/K/V layout, which AttentionContract takeHeads does not decode
//     (BSHD and channelFirst only), so the operands are PERMUTEd to it; (4) the
//     scale read from a present tArg 0 verbatim by SCALAR_PARAM (the contract
//     maps <= 0 to 1/sqrt(D); native :70 does not).
//   per_layer_embedding (generic/nn/per_layer_embedding.cpp:50-112, helpers/cpu/
//     per_layer_embedding.cpp:30-114) -- out = hidden + T(ple[id] * T(scale)),
//     and an id outside [0, V) leaves out == hidden bit for bit (ADR-0128).
//     IndexMovement::zeroFillOutOfRange anticipates this op, but an INDIRECT read
//     has no body (MapTemplates.h:53-56): it TAKEs a slice and stores it as is,
//     so it cannot carry the residual add and the scale, and zero-fill-then-add
//     differs from native for hidden == -0 and for scale = +-inf/NaN. The
//     index-read leaf usable inside a body is INPUT_GATHER (KernelExpr.h
//     ExprOp: a runtime-indexed read whose coordinate child may be a
//     data-dependent subtree, never clamped by the leaf itself), so the row is
//     to be re-evaluated as select(inRange, h + round(INPUT_GATHER(ple, id, j) *
//     scale), h) with the body resolving an address-safe id, and checked
//     against the -0 and +-inf/NaN cases above. A RowGraph (gather, mul_scalar,
//     add) cannot state the in-range predicate (ArgBinding::SHAPE resolves in
//     iArg slots only) and would live in impl/RowGraph.cpp, outside this batch.
//   timestep_embedding (generic/nn/llm_composed_ops.cpp:258-372; its sibling
//     sinusoidal_position_encoding, period fixed at 10000, is rowed in
//     KernelSpecOpTable.cpp through OUTPUT_EXTENT with the DOUBLE frequency
//     block described here) -- freq[j] = float(exp(-ln(period) * j /
//     half)) is formed in double, rounded to FLOAT32, cast to the output type;
//     positions are cast to it and every product, cos and sin rounds in it; an
//     odd dim adds a zero column. period (timestep_embedding iArg 1, default
//     10000) and dim (iArg 0) are iArgs, and a body can read only tArgs
//     (ScalarParamSpec is tArgs-backed, IArgParamSpec is build metadata) or an
//     input operand; OUTPUT_COORD yields a coordinate, not the extent. Needs
//     the ADR-0184 integer-argument scalar leaf (resolveScalarParam in
//     KernelSpec.cpp resolves tArgs only) or an output-extent leaf; the body is
//     then OUTPUT_COORD + INPUT_GATHER of the position with the frequency node
//     forced to DOUBLE (setNodePolicy).
//
// Class C -- a larger composition over the attention and index primitives; no
// new contract (ADR-0184 decision 3):
//   shared_kv_attention (generic/nn/shared_kv_attention.cpp:61-150, helpers/cpu/
//     shared_kv_attention.cpp:46-226) -- [B,H,S,D] Q/K/V, iArg-driven head
//     counts / causal / window, an additive mask whose "masked" values REPLACE
//     the score, a FINITE sentinel (never -inf) so a fully masked row is uniform,
//     left-aligned causal (k > q), a past-only window ((q - k) > W, no causal
//     requirement). AttentionContract is BSHD, right-aligned, causal-only
//     windowed, zeros for a row that sees no key. These are native semantics,
//     not contract flags: attention is a composition (ADR-0184 "ATTENTION on
//     whole-tensor lanes"), so the route is the mask built as ExprOps over the
//     [Sq, Sk] positions (the replace-the-score additive mask, the finite
//     sentinel, the left-aligned causal and past-only window rules), PERMUTE for
//     the head-first binding, and the iArg-driven head counts / causal / window
//     read through the integer-argument scalar leaf. No mask-policy,
//     causal-alignment or window-rule field on AttentionContract.
//   windowed_attention (generic/nn/attention/windowed_attention.cpp:74-185,
//     helpers/cpu/windowed_attention.cpp:50-247) -- a CENTRED window around
//     (q + shift) % S, a [H,W,W] bias indexed by (q % W, k % W), the same
//     sentinel mask, an optional second output (the [B,H,S,S] weights, zero
//     outside the window). The contract has a trailing window, a [.., Sq, Sk]
//     bias and no such second output. Route: the shared_kv_attention
//     composition, with the centred window and the (q % W, k % W) bias index as
//     ExprOps over the [Sq, Sk] positions and the optional weights output a
//     multi-result node (ADR-0184 building block).
//   turbo_quant_attention (generic/nn/turbo_quant_attention.cpp:49-113, helpers/
//     cpu/turbo_quant_attention.cpp:35-156) -- the score is ((q.k_mse) + ||r|| *
//     sqrt(pi/2)/D * sum_d (q.S^T)[d] * sign[d]) * scale + mask: a per-query
//     projection through the QJL matrix and an INT8 sign dot, which the
//     contract's plain-QK region has no slot for. Route (ADR-0184 decision 3):
//     CONTRACT(q, S^T) for the per-query projection, an INT8 sign CONTRACT, and
//     the correction as ExprOps added to the logits before the softmax (the
//     whole-tensor composition already adds a bias there), with T accumulation
//     and float32 exp stated in the body. No AttentionArgSpec operand binding
//     and no score-correction stage in AttentionStageHooks.
//   paged_attention_forward, paged_attention (generic/nn/paged_attention.cpp:
//     48-111, generic/nn/llm_compat_ops.cpp:139-179, helpers/cpu/
//     paged_attention.cpp:37-135) -- K/V are read through pageTables[b, pos /
//     blockSize] and a ragged contextLens (clamped, <= 0 gives a zero row, a
//     negative block is skipped), the softmax denominator is sumExp + 1e-8 and
//     the weights are normalised BEFORE P.V, all in T. IndexMovement/INDIRECT is
//     a single-axis table read stored as is (IndexReadProgram.h), and the
//     block-table decode exists only on the write side (PagedKvAppendContract).
//     Route: TAKE K and V through pageTables (a split KV buffer is already
//     gathered into one with OFFSET and TAKE, and INPUT_GATHER reads the
//     computed block), then the shared attention composition over the gathered
//     tensors. No PagedKvRead contract and no stage hook that consumes it.
//     paged_attention is the same program with iArgs derived from shapes.
//   relative_position_bias (generic/nn/attention/relative_position_bias.cpp:
//     56-153, helpers/cpu/relative_position_bias.cpp:106-221) -- two programs
//     chosen by iArg 2: a clamped table-row gather by a supplied or window-
//     computed id, or ALiBi T(double(slope[h]) * (j - i)) with base 0 and a
//     SIGNED distance (apply_alibi's positionBias program is score +
//     (-slope) * |q - k|). numHeads / windowSize / useAlibi are iArgs a body
//     cannot read, and the two modes accept overlapping operand ranks, so no
//     operand-based selector (compositeAlternatives) separates them. Route:
//     the integer-argument scalar leaf reads numHeads and windowSize (an
//     ADR-0184 building block; SCALAR_PARAM binds tArgs only), and an iArg-
//     variant family (IArgVariants.h) over a registered base row selects the
//     program by iArg 2, each program an ExprGraph MAP body (the table gather,
//     the ALiBi distance). No such row is registered, so nothing declares the
//     family yet.
//   decoder_masked_mha (generic/nn/decoder_masked_mha.cpp:195-348) -- a 3- or
//     5-input decode layer (fused QKV GEMM, RoPE at the past length, a present
//     K/V cache materialised as two more outputs, attention with a saturated
//     triangular bias, output GEMM). AttentionContract writes output 0 only and
//     declines a read auxiliary output, and a RowGraph node must be one central
//     program, which an attention row is not. Route: the present K/V caches are
//     the auxiliary results of one multi-result node (ADR-0184 building block)
//     over the whole-tensor attention composition.
//
// (A native defect found while reading these, outside this file's scope, is
// reported with the batch: see the task report.)

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <system/op_boilerplate.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// A body-less row: the op's category with that category's trait bit, the body-less hand mask (admission is native's
// DECLARE_TYPES through effectiveKernelSpecDtypes), and no program.
[[maybe_unused]] KernelSpecBuilder attentionBodylessRow(const char* name, KernelCategory category) {
  KernelSpecBuilder builder(name);
  builder.category(category).traits(kernelCategoryTrait(category)).dtypes(KDT_COMMON_TYPES);
  return builder;
}

// `count` deterministic sign codes in {-1, +1}, so a QJL sign operand exercises both signs.
[[maybe_unused]] std::vector<int64_t> attentionSampleSigns(int count) {
  std::vector<int64_t> signs;
  for (int i = 0; i < count; ++i) signs.push_back(i % 3 == 0 ? -1 : 1);
  return signs;
}

}  // namespace

bool registerATRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_cascade_attention)
  // cascade_attention_ops.cpp:54-99: q [B, H, Sq, D], k = v [B, H, Skv, D] with q's batch, heads and headDim; iArg 0
  // chunkSize (> 0, default 512); optional tArg 0 scale (absent or 0: 1 / sqrt(D)). Sample chunkSize 2 over Skv 5,
  // so the log-sum-exp merge runs across three chunks, the last one partial.
  {
    extern const RowGraph kCascadeAttentionGraph;
    extern const RowGraph kCascadeAttentionScaledGraph;
    extern const RowGraph kCascadeAttentionExactGraph;
    extern const RowGraph kCascadeAttentionExactScaledGraph;
    require(attentionBodylessRow("cascade_attention", KernelCategory::FUSED_ATTENTION)
                .inputs(3)
                .iArgDefault("chunkSize", 0, 2)
                .sampleInputShapes({{1, 2, 3, 4}, {1, 2, 5, 4}, {1, 2, 5, 4}})
                .composite(&kCascadeAttentionGraph)
                .compositeAlternatives({&kCascadeAttentionScaledGraph, &kCascadeAttentionExactGraph,
                                        &kCascadeAttentionExactScaledGraph})
                .notes("cascade_attention: 4-variant chunked log-sum-exp LOOP RowGraph (padded/exact x auto/explicit scale)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_decoder_masked_mha)
  // decoder_masked_mha.cpp:72-142, :195-259, the 3-input form: q [B, S, nH * hd], k = v [B, Skv, nKV * hd]; iArg 0
  // numHeads (required, > 0); kvHeads and headDim (iArgs 1, 2) omitted, so derived from the widths; iArg 3 causal
  // omitted (0). Outputs [B, S, nH * hd] and the two present caches [B, nKV, Skv, hd]. Sample two query heads of
  // headDim 4 over one KV head (GQA), Skv 3.
  {
    extern const RowGraph kDecoderMaskedMhaGraph;
    extern const RowGraph kDecoderMaskedMhaCausalGraph;
    require(attentionBodylessRow("decoder_masked_mha", KernelCategory::FUSED_ATTENTION)
                .inputs(3)
                .iArgDefault("numHeads", 0, 2)
                .sampleInputShapes({{1, 2, 8}, {1, 3, 4}, {1, 3, 4}})
                .composite(&kDecoderMaskedMhaGraph)
                .compositeAlternatives({&kDecoderMaskedMhaCausalGraph})
                .notes("decoder_masked_mha: 3-output RowGraph family (GQA tile, present K/V caches, non-causal/causal)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_fused_rms_norm_swiglu_bp)
  // fused_llm_ops.cpp:638-695: input [.., hidden] (rank >= 2), gamma [hidden], wGate = wUp [hidden, I], gradOut [.., I]
  // -> gradInput, gradGamma, gradWGate, gradWUp; optional tArg 0 epsilon (default 1e-5). Its op-local traits are
  // NORMALIZATION | FULLY_WRITING | BACKWARD (no MATMUL), so the category is FUSED_LLM.
  {
    extern const RowGraph kFusedRmsNormSwigluBpGraph;
    require(attentionBodylessRow("fused_rms_norm_swiglu_bp", KernelCategory::FUSED_LLM)
                .inputs(5)
                .sampleInputShapes({{2, 4}, {4}, {4, 3}, {4, 3}, {2, 3}})
                .composite(&kFusedRmsNormSwigluBpGraph)
                .notes("fused_rms_norm_swiglu_bp: 4-output RowGraph (recomputed rms_norm + 2-result swish_mul_bp + GEMM/rms_norm adjoints)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_gated_delta_net_block)
  // gated_delta_net_block.cpp:39-97, helpers/cpu/gated_delta_net_block.cpp:33-171: x [B, L, D], Wqkv [D, H * (2 Dk +
  // Dv)], Wbeta = Wgate [D, H], Wout [H * Dv, D], convWeight [D, K] (wFormat 0), convBias [D]; iArgs numHeads, headDimK,
  // headDimV (all required); optional tArg 0 rmsEps. Outputs [B, L, D], the recurrent state [B, H, Dk, Dv] and the
  // conv state [B, D, K - 1]. Its op-local traits are REDUCTION | FULLY_WRITING, so the category is FUSED_LLM. Sample
  // one head, Dk = Dv = 2, D 4, K 2, L 3.
  {
    extern const RowGraph kGatedDeltaNetBlockGraph;
    extern const RowGraph kGatedDeltaNetBlockWithStateGraph;
    extern const RowGraph kGatedDeltaNetBlockDoubleGraph;
    extern const RowGraph kGatedDeltaNetBlockWithStateDoubleGraph;
    require(attentionBodylessRow("gated_delta_net_block", KernelCategory::FUSED_LLM)
                .inputs(7)
                .iArgDefault("numHeads", 0, 1)
                .iArgDefault("headDimK", 1, 2)
                .iArgDefault("headDimV", 2, 2)
                .sampleInputShapes({{1, 3, 4}, {4, 6}, {4, 1}, {4, 1}, {2, 4}, {4, 2}, {4}})
                .composite(&kGatedDeltaNetBlockGraph)
                .compositeAlternatives({&kGatedDeltaNetBlockWithStateGraph, &kGatedDeltaNetBlockDoubleGraph,
                                        &kGatedDeltaNetBlockWithStateDoubleGraph})
                .notes("gated_delta_net_block: 3-output RowGraph (causal conv1d LOOP + QKV/beta/gate GEMMs + "
                       "gated_delta_rule LOOP + RMSNorm + Wout GEMM), 7/8-input x float/double fastExp variants")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_gated_linear_attn)
  // gated_linear_attn_op.cpp:49-118: q = k = v [B, T, H, S] (gate, input 3, optional); optional tArg 0
  // scale (default 1 / sqrt(S)); zero initial [B, H, S, S] state. Sample T 3, two heads of S 4.
  {
    extern const RowGraph kGatedLinearAttnGraph;
    extern const RowGraph kGatedLinearAttnScaledGraph;
    extern const RowGraph kGatedLinearAttnGateGraph;
    extern const RowGraph kGatedLinearAttnGateScaledGraph;
    require(attentionBodylessRow("gated_linear_attn", KernelCategory::FUSED_ATTENTION)
                .inputs(3)
                .sampleInputShapes({{1, 3, 2, 4}, {1, 3, 2, 4}, {1, 3, 2, 4}})
                .composite(&kGatedLinearAttnGraph)
                .compositeAlternatives(
                    {&kGatedLinearAttnScaledGraph, &kGatedLinearAttnGateGraph, &kGatedLinearAttnGateScaledGraph})
                .notes("gated_linear_attn: LOOP + slice STORE_AT RowGraph family (optional gate, default/explicit scale)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_kv_cache_attention)
  // llm_norm_moe_ops.cpp:288-306: q [B, S, Hq, Dh], kCache [B, Skv, Hkv, Dh], vCache [B, Skv, Hkv, Dv] (BSHD),
  // thin adapter over grouped_query_attention with bArgs {false} (always non-causal) and optional tArg 0 scale.
  {
    AttentionArgSpec kvArgs{true, 0, 1, 2, false, false, -1};
    kvArgs.causalBArg = -1;
    kvArgs.causalDefault = false;
    require(attentionBodylessRow("kv_cache_attention", KernelCategory::FUSED_ATTENTION)
                .inputs(3)
                .sampleInputShapes({{1, 2, 2, 4}, {1, 3, 2, 4}, {1, 3, 2, 4}})
                .attentionArgs(kvArgs)
                .notes("kv_cache_attention: non-causal FlashAttentionHelper contract (AttentionArgSpec causalBArg=-1, causalDefault=false)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_lightning_attention)
  // lightning_attention_ops.cpp:47-98: q = k = v [B, S, H, D], decay [H], state [B, H, D, D]; iArg 0 isCausal (default
  // 1). Sample S 3, two heads of D 4.
  require(attentionBodylessRow("lightning_attention", KernelCategory::FUSED_ATTENTION)
              .inputs(5)
              .iArgDefault("isCausal", 0, 1)
              .sampleInputShapes({{1, 3, 2, 4}, {1, 3, 2, 4}, {1, 3, 2, 4}, {2}, {1, 2, 4, 4}})
              .notes("body-less: decayed recurrent linear-attention scan with a per-head [D, D] state")
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_linear_attention_decode)
  // linear_attention_decode.cpp:39-131: q = k [B, 1, H, Dk], v [B, 1, H, Dv], decay [H], state [B, H, Dv, Dk]; output
  // [B, 1, H, Dv]. Sample two heads, Dk 4, Dv 3.
  require(attentionBodylessRow("linear_attention_decode", KernelCategory::FUSED_ATTENTION)
              .inputs(5)
              .sampleInputShapes({{1, 1, 2, 4}, {1, 1, 2, 4}, {1, 1, 2, 3}, {2}, {1, 2, 3, 4}})
              .notes("body-less: one decayed state-update step of recurrent linear attention")
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_paged_attention)
  // llm_compat_ops.cpp:142-177: q [B, 1, H, Dh], kPool = vPool [numBlocks, blockSize, kvH, Dh], pageTables [B, maxBlocks]
  // INT32, contextLens [B] INT32; iArg 0 blockSize omitted (the pool's dim 1); tArg 0 scale omitted (auto); delegated
  // to paged_attention_forward. Sample two blocks of two positions, the table {0, 1}, context length 3 (the second
  // block partly used).
  {
    extern const RowGraph kPagedAttentionGraph;
    extern const RowGraph kPagedAttentionScaledGraph;
    extern const RowGraph kPagedAttentionGqaGraph;
    extern const RowGraph kPagedAttentionGqaScaledGraph;
    require(attentionBodylessRow("paged_attention", KernelCategory::FUSED_ATTENTION)
                .inputs(5)
                .sampleInputShapes({{1, 1, 2, 4}, {2, 2, 2, 4}, {2, 2, 2, 4}, {1, 2}, {1}})
                .literalIntInput(3, {0, 1}, DataType::INT32, {1, 2})
                .literalIntInput(4, {3}, DataType::INT32, {1})
                .composite(&kPagedAttentionGraph)
                .compositeAlternatives({&kPagedAttentionScaledGraph, &kPagedAttentionGqaGraph,
                                        &kPagedAttentionGqaScaledGraph})
                .notes("paged_attention: RowGraph family for MHA/GQA x default/explicit scale")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_paged_attention_forward)
  // paged_attention.cpp:48-126: the same operands; iArgs blockSize, numHeads, numKvHeads, headDim; tArg 0 scale
  // (0 or omitted: auto 1 / sqrt(headDim)). Sample paged_attention's, with the iArgs and scale 0.5.
  {
    extern const RowGraph kPagedAttentionForwardGraph;
    extern const RowGraph kPagedAttentionForwardScaledGraph;
    extern const RowGraph kPagedAttentionForwardGqaGraph;
    extern const RowGraph kPagedAttentionForwardGqaScaledGraph;
    require(attentionBodylessRow("paged_attention_forward", KernelCategory::FUSED_ATTENTION)
                .inputs(5)
                .iArgDefault("blockSize", 0, 2)
                .iArgDefault("numHeads", 1, 2)
                .iArgDefault("numKvHeads", 2, 2)
                .iArgDefault("headDim", 3, 4)
                .sampleInputShapes({{1, 1, 2, 4}, {2, 2, 2, 4}, {2, 2, 2, 4}, {1, 2}, {1}})
                .literalIntInput(3, {0, 1}, DataType::INT32, {1, 2})
                .literalIntInput(4, {3}, DataType::INT32, {1})
                .sampleTArgs({0.5})
                .composite(&kPagedAttentionForwardScaledGraph)
                .compositeAlternatives({&kPagedAttentionForwardGraph, &kPagedAttentionForwardGqaGraph,
                                        &kPagedAttentionForwardGqaScaledGraph})
                .notes("paged_attention_forward: RowGraph family for MHA/GQA x default/explicit scale")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_rms_norm_linear_bp)
  // llm_ops.cpp:1178-1289: x [.., K], gamma [K], w [K, N], gradOut [.., N] -> dX, dGamma, dW; optional tArg 0 epsilon
  // (default 1e-6). Exact 3-output RowGraph over inputFolded(0)/inputFolded(3) for any rank >= 2.
  {
    extern const RowGraph kRmsNormLinearBpGraph;
    require(attentionBodylessRow("rms_norm_linear_bp", KernelCategory::FUSED_LLM)
                .inputs(4)
                .sampleInputShapes({{2, 4}, {4}, {4, 3}, {2, 3}})
                .composite(&kRmsNormLinearBpGraph)
                .notes("rms_norm_linear_bp: 3-output RowGraph (recomputed rms_norm + GEMM/rms_norm adjoints)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_shared_kv_attention)
  // shared_kv_attention.cpp:61-162: q [B, H, Sq, D], k = v [B, Hkv, Skv, D] (mask, input 3, optional and omitted);
  // iArgs numHeads (= q's heads), numKvHeads (= k's heads, divides numHeads), causal, slidingWindowSize; optional tArg 0
  // scale (0: auto). Sample two query heads over one shared KV head, Sq 3, Skv 5, bidirectional, no window.
  {
    extern const RowGraph kSharedKvAttentionGqaGraph;
    extern const RowGraph kSharedKvAttentionGqaScaledGraph;
    extern const RowGraph kSharedKvAttentionMhaGraph;
    extern const RowGraph kSharedKvAttentionMhaScaledGraph;
    require(attentionBodylessRow("shared_kv_attention", KernelCategory::FUSED_ATTENTION)
                .inputs(3)
                .iArgDefault("numHeads", 0, 2)
                .iArgDefault("numKvHeads", 1, 1)
                .iArgDefault("causal", 2, 0)
                .iArgDefault("slidingWindowSize", 3, 0)
                .sampleInputShapes({{1, 2, 2, 4}, {1, 1, 3, 4}, {1, 1, 3, 4}})
                .composite(&kSharedKvAttentionGqaGraph)
                .compositeAlternatives({&kSharedKvAttentionGqaScaledGraph, &kSharedKvAttentionMhaGraph,
                                       &kSharedKvAttentionMhaScaledGraph})
                .notes("shared_kv_attention: head-first GQA/MHA unmasked bidirectional RowGraphs (4 variants); "
                       "causal/windowed/masked calls decline to native")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_turbo_quant_attention)
  // turbo_quant_attention.cpp:49-129: q [B, H, Sq, D], kMse = signs = v [B, H, Sk, D] (signs INT8), residualNorms
  // [B, H, Sk], qjlMatrix [D, D], mask [B|1, 1, 1, Sk|1] or empty; iArgs numHeads, headDim; tArg 0 scale.
  // Sample two heads of D 4, Sq 2, Sk 3, signs in {-1, +1}, scale 0.5.
  {
    extern const RowGraph kTurboQuantAttentionGraph;
    extern const RowGraph kTurboQuantAttentionScaledGraph;
    extern const RowGraph kTurboQuantAttentionNoMaskGraph;
    extern const RowGraph kTurboQuantAttentionNoMaskScaledGraph;
    const std::vector<DataType> tqFloats = {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32,
                                            DataType::DOUBLE, DataType::FLOAT8, DataType::FLOAT8_E5M2};
    require(attentionBodylessRow("turbo_quant_attention", KernelCategory::FUSED_ATTENTION)
                .inputs(7)
                .iArgDefault("numHeads", 0, 2)
                .iArgDefault("headDim", 1, 4)
                .sampleInputShapes({{1, 2, 2, 4}, {1, 2, 3, 4}, {1, 2, 3, 4}, {1, 2, 3}, {4, 4}, {1, 2, 3, 4}, {1, 1, 1, 3}})
                .literalIntInput(2, attentionSampleSigns(24), DataType::INT8, {1, 2, 3, 4})
                // residualNorms (input 3) are non-negative L2 norms and qjlMatrix (input 4) is a finite QJL projection
                // matrix shared across heads; keeping them on their finite domain prevents the 4-way product
                // Q * qjlMatrix * signs * residualNorms from overflowing every head into ADR-0141 case-(3) on FLOAT
                // EDGES iterations while Q/K/V/mask keep full EDGES (including Inf/NaN on head 1).
                .operandEdges(3, {edgeAt(0.0), edgeAt(0.25), edgeAt(0.5), edgeAt(1.0), edgeAt(1.5), edgeAt(2.0)},
                              tqFloats)
                .operandEdges(4, {edgeAt(0.5), edgeAt(-0.5), edgeAt(0.25), edgeAt(-0.25), edgeAt(1.0), edgeAt(-1.0),
                                  edgeAt(0.0), edgeAt(0.75)},
                              tqFloats)
                .sampleTArgs({0.5})
                .composite(&kTurboQuantAttentionScaledGraph)
                .compositeAlternatives({&kTurboQuantAttentionGraph, &kTurboQuantAttentionNoMaskScaledGraph,
                                        &kTurboQuantAttentionNoMaskGraph})
                .notes("turbo_quant_attention: RowGraph family for masked/unmasked x default/explicit scale")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_two_way_cross_attention)
  // two_way_cross_attention.cpp:31-67, helpers/cpu/two_way_cross_attention.cpp: token queries attend over the image
  // keys / values and image queries over the token keys / values; outputs take tokenQuery's and imageQuery's shapes;
  // optional tArg 0 scale (0: 1 / sqrt(E)). Sample the unbatched rank-2 form: 2 tokens and 3 image positions of E 4.
  {
    extern const RowGraph kTwoWayCrossAttentionGraph;
    extern const RowGraph kTwoWayCrossAttentionScaledGraph;
    require(attentionBodylessRow("two_way_cross_attention", KernelCategory::FUSED_ATTENTION)
                .inputs(6)
                .sampleInputShapes({{2, 4}, {2, 4}, {2, 4}, {3, 4}, {3, 4}, {3, 4}})
                .composite(&kTwoWayCrossAttentionGraph)
                .compositeAlternatives({&kTwoWayCrossAttentionScaledGraph})
                .notes("two_way_cross_attention: rank-free (2D/3D) coupled cross-attention RowGraphs (auto & explicit scale)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_two_way_cross_attention_bp)
  // two_way_cross_attention.cpp:88-132: the forward's six operands plus the two output gradients -> six gradients of
  // the six operands' shapes. Sample the forward's, gradients [2, 4] and [3, 4].
  {
    extern const RowGraph kTwoWayCrossAttentionBpGraph;
    extern const RowGraph kTwoWayCrossAttentionBpScaledGraph;
    require(attentionBodylessRow("two_way_cross_attention_bp", KernelCategory::FUSED_ATTENTION)
                .inputs(8)
                .sampleInputShapes({{2, 4}, {2, 4}, {2, 4}, {3, 4}, {3, 4}, {3, 4}, {2, 4}, {3, 4}})
                .composite(&kTwoWayCrossAttentionBpGraph)
                .compositeAlternatives({&kTwoWayCrossAttentionBpScaledGraph})
                .notes("two_way_cross_attention_bp: rank-free (2D/3D) 6-output adjoint RowGraphs (auto & explicit scale)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_windowed_attention)
  // windowed_attention.cpp:74-185: q = k = v [B, S, H, D] (bias and mask, inputs 3 and 4, optional and omitted); iArgs
  // windowSize (> 0), numHeads (= q's heads), shiftSize; tArg 0 scale (required); bArg 0 returnWeights omitted (one
  // output). Sample S 4, two heads of D 4, window 2, no shift, scale 1 / sqrt(4).
  {
    extern const RowGraph kWindowedAttentionGraph;
    extern const RowGraph kWindowedAttentionAutoGraph;
    extern const RowGraph kWindowedAttentionBiasedGraph;
    extern const RowGraph kWindowedAttentionBiasedAutoGraph;
    require(attentionBodylessRow("windowed_attention", KernelCategory::FUSED_ATTENTION)
                .inputs(3)
                .iArgDefault("windowSize", 0, 2)
                .iArgDefault("numHeads", 1, 2)
                .iArgDefault("shiftSize", 2, 0)
                .sampleInputShapes({{1, 4, 2, 4}, {1, 4, 2, 4}, {1, 4, 2, 4}})
                .sampleTArgs({0.5})
                .composite(&kWindowedAttentionGraph)
                .compositeAlternatives({&kWindowedAttentionAutoGraph, &kWindowedAttentionBiasedGraph,
                                       &kWindowedAttentionBiasedAutoGraph})
                .notes("windowed_attention: centred shifted window + optional mod bias RowGraphs (4 variants); "
                       "attentionMask and returnWeights=true decline to native")
                .registerSpec(&rowErr));
  }
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
