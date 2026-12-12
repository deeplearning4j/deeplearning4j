/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch LS (plan LS1/LS2/LS3): losses and their grads. See KernelSpecBatchRows.h.
//
// Body-less rows. Each op below except load_balance_loss (a RowGraph composite, below) registers a body-less row, so
// native still runs it exactly as before on every lane
// (a REDUCTION row whose reduceProgramOf is empty, or a FUSED_LLM row, declares no primitive program, and every lane
// declines it with that reason). They keep a row because consumers require one: every declarable op needs a
// KernelSpec row to be constructed and swept at all (NativeDeclarableDtypeSweepTest's NO_KERNELSPEC_ROW is a
// failure, never a skip). Admission is native's DECLARE_TYPES through effectiveKernelSpecDtypes: the KDT_COMMON_TYPES
// hand mask below never narrows it.
//
// Category. The losses are REDUCTION rows, like every other loss row (KernelSpecOpTable.cpp's mean_sqerr_loss ...
// sigm_cross_entropy_loss): each op-local descriptor declares OP_TRAIT_REDUCTION, and a REDUCTION row with no
// reduction triple needs no reduceBlock (KernelSpecConsistency.cpp rowDispatchNeedsReduceBlockToFold). The row's
// traits are the category trait only, a subset of each descriptor's (TRAIT_DRIFT). center_and_sharpen and its _bp
// declare OP_TRAIT_NORMALIZATION, but every NORMALIZATION row dispatches a NORM fold order and must state a
// reduceBlock (REDUCE_BLOCK_MISSING), which a row without a NormProgram has nothing to state; they are FUSED_LLM rows
// (kernelCategoryTrait 0), as fused_norm_quantize (KernelSpecRowsQT.cpp) and distillation_kl_loss_grad
// (KernelSpecOpTable.cpp) are.
//
// Samples. Every sample satisfies the op's REQUIRE_TRUEs (read against each CUSTOM_OP_IMPL and DECLARE_SHAPE_FN):
// weights of one element pass every weights check of the weighted losses in every reduction mode, and each weighted
// loss also samples reduction mode 1 (a scalar output) as an alternative call.
//
// Routes to a program (ADR-0184 decision 3: a composition over primitives). A RowGraph is DATA in impl/RowGraph.cpp
// listed in declaredRowGraphs() -- the reference harness replays only declared graphs -- so a batch file cannot
// declare one; each entry names the composition and what it still lacks.
//   attention_distillation_loss[_grad] (helpers/cpu/attention_distillation_loss.cpp headAveragedMse_): each student
//     head against the mean of its tHeads / sHeads teacher heads, squared differences summed serially per row in the
//     DOUBLE_OR_FLOAT32 accumulator, the row sums added serially in row order (thread-count independent), and the
//     final division by the element count taken in double. The CUDA helper folds each row and the row sums in block
//     trees instead, so the two natives' fold orders differ; route: once one order is stated for both, a reduce_mean
//     over head groups (reshape [b, sH, ratio, S, C]), subtract, square, reduce_sum per row, reduce_sum of the rows.
//   feature_distillation_loss[_grad] (helpers/{cpu,cuda}/feature_distillation_loss.*): optional projection GEMM, then
//     mean((student - teacher)^2) as reduce::Mean straight into the output. The composites
//     kFeatureDistillationLossGraph / kFeatureDistillationLossGradGraph (RowGraph.cpp) state the no-projection call
//     (two rank-2 inputs of one floating type: subtract, multiply, reduce_mean -- the grad with its 2/N scale in
//     DOUBLE and a mul_scalar(-1)); their extent rules decline a projection or mixed-type call, which runs native.
//   cosine_distance_loss[_grad] (loss/cosineDistance.cpp): E = 1 - sum over iArg 1 of predictions * labels, then the
//     reductionMode finalize over weights. The loss element is itself a partial-axis reduction, which no
//     LossReductionContract element program (LossReductionContract.h) is; route: multiply, reduce_sum along
//     parentIArg(1), rsub 1, then one graph per reductionMode chosen by its extent rule.
//   mean_pairwssqerr_loss[_grad] (loss/meanPairWsSqErr.cpp:84-118): d = p - l, sum(d^2) and sum(d)^2 over every
//     axis but 0, E = (sum(d^2) * n - sum(d)^2) * 2 / (n (n - 1)), n the per-example element count. n and the pair
//     scale are shape-derived doubles applied through applyScalar; a RowGraph tArg resolves only a LITERAL or a
//     PARENT_TARG (RowGraph.h ArgBinding::resolveDouble), so the missing primitive is a shape-sourced scalar tArg.
//   softmax_cross_entropy_loss[_grad] (loss/softmaxCrossEntropy.cpp): kSoftmaxCrossEntropyLossWithLogitsGraph's
//     log_softmax / multiply / reduce_sum, preceded by label smoothing labels * (1 - s) + s / numClasses (a
//     shape-derived scalar: the same missing tArg binding) and followed by the reductionMode finalize.
//   kl_divergence_per_layer (nn/kl_divergence_per_layer.cpp): KL(softmax(ref / T) || softmax(quant / T)) averaged
//     over rows; a row-statistics NormProgram like distillation_kl_loss's DISTILLATION_KL, plus T <= 0 read as 1 (a
//     value-conditional on tArg 0).
//   load_balance_loss (nn/llm_norm_moe_ops.cpp:182-209): reduce_mean axis 0 of each input, multiply, reduce_sum
//     axis 0 keepDims into [1], applyScalar(Multiply, E) with E = sizeAt(1) in the output's type. Every step is an
//     existing row: reduce_mean, reduce_mean, multiply, reduce_sum, size_at(input 0, 1), cast(typeOfOutput(0)),
//     multiply -- the seven-node kLoadBalanceLossGraph (RowGraph.cpp), this row's composite, whose extent rule
//     declines an empty input (native nullifies) and mixed input types (native multiplies the two means in input 0's
//     type). An FP8 call native legalizes to its FLOAT32 carrier (Fp8LegalizationGuard, ADR-0203 section 6: one
//     rounding at the store), which the kLoadBalanceLossFp8Graph alternative states cast for cast (both inputs to
//     FLOAT32, the seven steps at FLOAT32, one cast back into the FP8 output).
//   center_and_sharpen[_bp] (nn/center_and_sharpen.cpp): the KernelSpecRowsVL.cpp note: a row softmax of
//     (x - center[d]) / T needs a [D] parameter and a temperature scalar slot in NormContract, and the _bp's
//     dLdCenter one multi-result node.

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <system/op_boilerplate.h>

#include <string>

namespace sd {
namespace kernelspec {

namespace {

KernelSpecBuilder bodylessRow(const char* name, KernelCategory category, int numInputs) {
  KernelSpecBuilder builder(name);
  builder.category(category).traits(kernelCategoryTrait(category)).dtypes(KDT_COMMON_TYPES).inputs(numInputs);
  return builder;
}

}  // namespace

bool registerLSRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_attention_distillation_loss)
  // CUSTOM_OP_IMPL(attention_distillation_loss, 2, 1, false, 0, 0) and its _grad (2, 2), one TU guard: rank-4
  // [batch, heads, rows, cols] maps agreeing in batch, rows and columns, the teacher with at least as many heads as
  // the student (helpers/cpu/attention_distillation_loss.cpp checkAttentionMaps). ALL_FLOATS in and out; the loss is
  // a scalar of input 0's type, the gradients shaped like the two inputs. Sample: 2 student heads, 4 teacher heads.
  {
    extern const RowGraph kAttentionDistillationLossGraph;
    extern const RowGraph kAttentionDistillationLossGradGraph;
    require(bodylessRow("attention_distillation_loss", KernelCategory::REDUCTION, 2)
                .sampleInputShapes({{2, 2, 3, 3}, {2, 4, 3, 3}})
                .composite(&kAttentionDistillationLossGraph)
                .registerSpec(&rowErr));
    require(bodylessRow("attention_distillation_loss_grad", KernelCategory::REDUCTION, 2)
                .sampleInputShapes({{2, 2, 3, 3}, {2, 4, 3, 3}})
                .composite(&kAttentionDistillationLossGradGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_feature_distillation_loss)
  // CUSTOM_OP_IMPL(feature_distillation_loss, 2, 1, false, 0, 0) and its _grad (2, 2), one TU guard: student
  // [batch, d_s], teacher [batch, d_t], optional projection [d_s, d_t] (absent: d_s == d_t). Any input type (value
  // inputs 0-2 widen to their floating join), ALL_FLOATS out; the loss is a scalar of pickFloatingType(input 0).
  // Composite kFeatureDistillationLossGraph / kFeatureDistillationLossGradGraph (RowGraph.cpp): the no-projection
  // call only (their extent rules decline a projection or mixed-type call, which runs native).
  {
    extern const RowGraph kFeatureDistillationLossGraph;
    extern const RowGraph kFeatureDistillationLossFp8Graph;
    extern const RowGraph kFeatureDistillationLossProjGraph;
    extern const RowGraph kFeatureDistillationLossGradGraph;
    extern const RowGraph kFeatureDistillationLossGradFp8Graph;
    extern const RowGraph kFeatureDistillationLossGradProj2OutGraph;
    extern const RowGraph kFeatureDistillationLossGradProj3OutGraph;
    require(bodylessRow("feature_distillation_loss", KernelCategory::REDUCTION, 2)
                .sampleInputShapes({{4, 6}, {4, 6}})
                .composite(&kFeatureDistillationLossGraph)
                .compositeAlternatives({&kFeatureDistillationLossFp8Graph, &kFeatureDistillationLossProjGraph})
                .registerSpec(&rowErr));
    require(bodylessRow("feature_distillation_loss_grad", KernelCategory::REDUCTION, 2)
                .sampleInputShapes({{4, 6}, {4, 6}})
                .composite(&kFeatureDistillationLossGradGraph)
                .compositeAlternatives({&kFeatureDistillationLossGradFp8Graph,
                                        &kFeatureDistillationLossGradProj2OutGraph,
                                        &kFeatureDistillationLossGradProj3OutGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_cosine_distance_loss)
  // CUSTOM_OP_IMPL(cosine_distance_loss, 3, 1, false, 0, 2) and its _grad (3, 3), one TU guard: predictions,
  // weights, labels (labels shaped like predictions); iArg 0 reductionMode 0-3, iArg 1 the summed axis (< rank).
  // Mode 0 keeps the axis at extent 1 ([4, 1] here), modes 1-3 a scalar. Any input type, ALL_FLOATS out.
  {
    extern const RowGraph kCosineDistanceLossGraph;
    extern const RowGraph kCosineDistanceLossSumGraph;
    extern const RowGraph kCosineDistanceLossMeanScalarWGraph;
    extern const RowGraph kCosineDistanceLossMeanPerExGraph;
    extern const RowGraph kCosineDistanceLossNonZeroScalarWGraph;
    extern const RowGraph kCosineDistanceLossNonZeroPerExGraph;
    extern const RowGraph kCosineDistanceLossGradGraph;
    extern const RowGraph kCosineDistanceLossGradPerExampleWeightsGraph;
    extern const RowGraph kCosineDistanceLossGradMeanScalarWGraph;
    extern const RowGraph kCosineDistanceLossGradMeanPerExGraph;
    extern const RowGraph kCosineDistanceLossGradNonZeroScalarWGraph;
    extern const RowGraph kCosineDistanceLossGradNonZeroPerExGraph;
    require(bodylessRow("cosine_distance_loss", KernelCategory::REDUCTION, 3)
                .iArgDefault("reduction", 0, 0)
                .iArgDefault("dim", 1, 1)
                .sampleInputShapes({{4, 5}, {1}, {4, 5}})
                .alternativeSampleCall({{4, 5}, {1}, {4, 5}}, {1, 1})
                .composite(&kCosineDistanceLossGraph)
                .compositeAlternatives({&kCosineDistanceLossSumGraph,
                                        &kCosineDistanceLossMeanScalarWGraph,
                                        &kCosineDistanceLossMeanPerExGraph,
                                        &kCosineDistanceLossNonZeroScalarWGraph,
                                        &kCosineDistanceLossNonZeroPerExGraph})
                .registerSpec(&rowErr));
    require(bodylessRow("cosine_distance_loss_grad", KernelCategory::REDUCTION, 3)
                .iArgDefault("reduction", 0, 0)
                .iArgDefault("dim", 1, 1)
                .sampleInputShapes({{4, 5}, {1}, {4, 5}})
                .alternativeSampleCall({{4, 5}, {1}, {4, 5}}, {1, 1})
                .composite(&kCosineDistanceLossGradGraph)
                .compositeAlternatives({&kCosineDistanceLossGradPerExampleWeightsGraph,
                                        &kCosineDistanceLossGradMeanScalarWGraph,
                                        &kCosineDistanceLossGradMeanPerExGraph,
                                        &kCosineDistanceLossGradNonZeroScalarWGraph,
                                        &kCosineDistanceLossGradNonZeroPerExGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_mean_pairwssqerr_loss)
  // CUSTOM_OP_IMPL(mean_pairwssqerr_loss, 3, 1, false, 0, 1) and its _grad (3, 3), one TU guard: predictions,
  // weights, labels (same shape as predictions); iArg 0 reductionMode 0-3. Rank-1 / n <= 1 labels write 0 (no pairs).
  // Any input type, ALL_FLOATS out.
  {
    extern const RowGraph kMeanPairwsSqErrLossGraph;
    extern const RowGraph kMeanPairwsSqErrLossSumGraph;
    extern const RowGraph kMeanPairwsSqErrLossPerExampleSumGraph;
    extern const RowGraph kMeanPairwsSqErrLossMeanScalarWGraph;
    extern const RowGraph kMeanPairwsSqErrLossMeanPerExGraph;
    extern const RowGraph kMeanPairwsSqErrLossNonZeroScalarWGraph;
    extern const RowGraph kMeanPairwsSqErrLossNonZeroPerExGraph;
    extern const RowGraph kMeanPairwsSqErrLossZeroScalarGraph;
    extern const RowGraph kMeanPairwsSqErrLossZeroRank1Graph;
    extern const RowGraph kMeanPairwsSqErrLossZeroTensorGraph;
    extern const RowGraph kMeanPairwsSqErrLossGradGraph;
    extern const RowGraph kMeanPairwsSqErrLossGradPerExampleWeightsGraph;
    extern const RowGraph kMeanPairwsSqErrLossGradMeanScalarWGraph;
    extern const RowGraph kMeanPairwsSqErrLossGradMeanPerExGraph;
    extern const RowGraph kMeanPairwsSqErrLossGradNonZeroScalarWGraph;
    extern const RowGraph kMeanPairwsSqErrLossGradNonZeroPerExGraph;
    extern const RowGraph kMeanPairwsSqErrLossGradZeroGraph;
    require(bodylessRow("mean_pairwssqerr_loss", KernelCategory::REDUCTION, 3)
                .iArgDefault("reduction", 0, 0)
                .sampleInputShapes({{4, 5}, {1}, {4, 5}})
                .alternativeSampleCall({{4, 5}, {1}, {4, 5}}, {1})
                .composite(&kMeanPairwsSqErrLossGraph)
                .compositeAlternatives({&kMeanPairwsSqErrLossSumGraph,
                                        &kMeanPairwsSqErrLossPerExampleSumGraph,
                                        &kMeanPairwsSqErrLossMeanScalarWGraph,
                                        &kMeanPairwsSqErrLossMeanPerExGraph,
                                        &kMeanPairwsSqErrLossNonZeroScalarWGraph,
                                        &kMeanPairwsSqErrLossNonZeroPerExGraph,
                                        &kMeanPairwsSqErrLossZeroScalarGraph,
                                        &kMeanPairwsSqErrLossZeroRank1Graph,
                                        &kMeanPairwsSqErrLossZeroTensorGraph})
                .registerSpec(&rowErr));
    require(bodylessRow("mean_pairwssqerr_loss_grad", KernelCategory::REDUCTION, 3)
                .iArgDefault("reduction", 0, 0)
                .sampleInputShapes({{4, 5}, {1}, {4, 5}})
                .alternativeSampleCall({{4, 5}, {1}, {4, 5}}, {1})
                .composite(&kMeanPairwsSqErrLossGradGraph)
                .compositeAlternatives({&kMeanPairwsSqErrLossGradPerExampleWeightsGraph,
                                        &kMeanPairwsSqErrLossGradMeanScalarWGraph,
                                        &kMeanPairwsSqErrLossGradMeanPerExGraph,
                                        &kMeanPairwsSqErrLossGradNonZeroScalarWGraph,
                                        &kMeanPairwsSqErrLossGradNonZeroPerExGraph,
                                        &kMeanPairwsSqErrLossGradZeroGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_softmax_cross_entropy_loss)
  // CUSTOM_OP_IMPL(softmax_cross_entropy_loss, 3, 1, false, 1, 1) and its _grad (3, 3), one TU guard: logits,
  // weights, labels (same shape as logits); iArg 0 reductionMode 0-3; tArg 0 labelsSmoothing, required (rank-1
  // labels only with 0). Mode 0 drops the class axis ([4] here). Any input type, ALL_FLOATS out.
  {
    extern const RowGraph kSoftmaxCrossEntropyLossGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossMode0ReshapedWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossMode0BroadcastWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossMode0Rank1Graph;
    extern const RowGraph kSoftmaxCrossEntropyLossSumGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossSumReshapedWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossSumBroadcastWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossSumRank1Graph;
    extern const RowGraph kSoftmaxCrossEntropyLossMeanScalarWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossMeanReshapedWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossMeanBroadcastWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossMeanRank1Graph;
    extern const RowGraph kSoftmaxCrossEntropyLossNonZeroScalarWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossNonZeroReshapedWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossNonZeroBroadcastWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossNonZeroRank1Graph;
    require(bodylessRow("softmax_cross_entropy_loss", KernelCategory::REDUCTION, 3)
                .iArgDefault("reduction", 0, 0)
                .sampleTArgs({0.0})
                .sampleInputShapes({{4, 5}, {1}, {4, 5}})
                .alternativeSampleCall({{4, 5}, {1}, {4, 5}}, {1})
                .composite(&kSoftmaxCrossEntropyLossGraph)
                .compositeAlternatives({&kSoftmaxCrossEntropyLossMode0ReshapedWGraph,
                                        &kSoftmaxCrossEntropyLossMode0BroadcastWGraph,
                                        &kSoftmaxCrossEntropyLossMode0Rank1Graph,
                                        &kSoftmaxCrossEntropyLossSumGraph,
                                        &kSoftmaxCrossEntropyLossSumReshapedWGraph,
                                        &kSoftmaxCrossEntropyLossSumBroadcastWGraph,
                                        &kSoftmaxCrossEntropyLossSumRank1Graph,
                                        &kSoftmaxCrossEntropyLossMeanScalarWGraph,
                                        &kSoftmaxCrossEntropyLossMeanReshapedWGraph,
                                        &kSoftmaxCrossEntropyLossMeanBroadcastWGraph,
                                        &kSoftmaxCrossEntropyLossMeanRank1Graph,
                                        &kSoftmaxCrossEntropyLossNonZeroScalarWGraph,
                                        &kSoftmaxCrossEntropyLossNonZeroReshapedWGraph,
                                        &kSoftmaxCrossEntropyLossNonZeroBroadcastWGraph,
                                        &kSoftmaxCrossEntropyLossNonZeroRank1Graph})
                .registerSpec(&rowErr));
  }
  {
    extern const RowGraph kSoftmaxCrossEntropyLossGradGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradSumReshapedWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradSumBroadcastWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradSumRank1Graph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradMeanScalarWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradMeanReshapedWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradMeanBroadcastWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradMeanRank1Graph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradNonZeroScalarWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradNonZeroReshapedWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradNonZeroBroadcastWGraph;
    extern const RowGraph kSoftmaxCrossEntropyLossGradNonZeroRank1Graph;
    require(bodylessRow("softmax_cross_entropy_loss_grad", KernelCategory::REDUCTION, 3)
                .iArgDefault("reduction", 0, 0)
                .sampleTArgs({0.0})
                .sampleInputShapes({{4, 5}, {1}, {4, 5}})
                .alternativeSampleCall({{4, 5}, {1}, {4, 5}}, {1})
                .composite(&kSoftmaxCrossEntropyLossGradGraph)
                .compositeAlternatives({&kSoftmaxCrossEntropyLossGradSumReshapedWGraph,
                                        &kSoftmaxCrossEntropyLossGradSumBroadcastWGraph,
                                        &kSoftmaxCrossEntropyLossGradSumRank1Graph,
                                        &kSoftmaxCrossEntropyLossGradMeanScalarWGraph,
                                        &kSoftmaxCrossEntropyLossGradMeanReshapedWGraph,
                                        &kSoftmaxCrossEntropyLossGradMeanBroadcastWGraph,
                                        &kSoftmaxCrossEntropyLossGradMeanRank1Graph,
                                        &kSoftmaxCrossEntropyLossGradNonZeroScalarWGraph,
                                        &kSoftmaxCrossEntropyLossGradNonZeroReshapedWGraph,
                                        &kSoftmaxCrossEntropyLossGradNonZeroBroadcastWGraph,
                                        &kSoftmaxCrossEntropyLossGradNonZeroRank1Graph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_kl_divergence_per_layer)
  // CUSTOM_OP_IMPL(kl_divergence_per_layer, 2, 1, false, -2, 0): reference and quantized logits of one shape, rank
  // >= 2; optional tArg 0 temperature (default 1, <= 0 read as 1). ALL_FLOATS; a scalar loss.
  {
    extern const RowGraph kKlDivergencePerLayerGraph;
    extern const RowGraph kKlDivergencePerLayerDefaultTempGraph;
    require(bodylessRow("kl_divergence_per_layer", KernelCategory::REDUCTION, 2)
                .sampleInputShapes({{4, 6}, {4, 6}})
                .composite(&kKlDivergencePerLayerGraph)
                .compositeAlternatives({&kKlDivergencePerLayerDefaultTempGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_load_balance_loss)
  // CUSTOM_OP_IMPL(load_balance_loss, 2, 1, false, 0, 0): routingProbs and expertMask, both [batch, E] (rank 2,
  // same shape). ALL_FLOATS; output [1] of input 0's type. Composite kLoadBalanceLossGraph (RowGraph.cpp): native's
  // seven steps node for node; its extent rule sends an empty input, mixed input types or an FP8 call (the
  // kLoadBalanceLossFp8Graph alternative states native's legalized FLOAT32-carrier widening, ADR-0203 section 6)
  // to the alternative or to native.
  {
    extern const RowGraph kLoadBalanceLossGraph;
    extern const RowGraph kLoadBalanceLossFp8Graph;
    require(bodylessRow("load_balance_loss", KernelCategory::REDUCTION, 2)
                .sampleInputShapes({{4, 6}, {4, 6}})
                .composite(&kLoadBalanceLossGraph)
                .compositeAlternatives({&kLoadBalanceLossFp8Graph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_center_and_sharpen)
  // CUSTOM_OP_IMPL(center_and_sharpen, 2, 1, false, 0, 0): input [batch, dim], center [dim], one dtype; optional
  // tArg 0 temperature (default 0.07, nonzero). ALL_FLOATS; output shaped like the input.
  {
    extern const RowGraph kCenterAndSharpenGraph;
    extern const RowGraph kCenterAndSharpenRank2CenterGraph;
    require(bodylessRow("center_and_sharpen", KernelCategory::FUSED_LLM, 2)
                .sampleInputShapes({{4, 6}, {6}})
                .composite(&kCenterAndSharpenGraph)
                .compositeAlternatives({&kCenterAndSharpenRank2CenterGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_center_and_sharpen_bp)
  // CUSTOM_OP_IMPL(center_and_sharpen_bp, 3, 2, false, 0, 0): input, center, gradOutput (shaped like the input)
  // -> dLdInput, dLdCenter. ALL_FLOATS.
  {
    extern const RowGraph kCenterAndSharpenBpGraph;
    extern const RowGraph kCenterAndSharpenBpRank2CenterGraph;
    require(bodylessRow("center_and_sharpen_bp", KernelCategory::FUSED_LLM, 3)
                .sampleInputShapes({{3, 4}, {4}, {3, 4}})
                .composite(&kCenterAndSharpenBpGraph)
                .compositeAlternatives({&kCenterAndSharpenBpRank2CenterGraph})
                .registerSpec(&rowErr));
  }
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
