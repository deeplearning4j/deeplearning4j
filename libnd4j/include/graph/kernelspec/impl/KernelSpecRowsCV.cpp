/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch CV: convolution / pooling / resize variants that had no row.
// See KernelSpecBatchRows.h.
//
// Each row is built exactly as KernelSpecOpTable.cpp's categoryRow() builds
// its body-less category rows (category, category trait, the v1 consumer
// mask KDT_COMMON_TYPES, the expansion, the spatial rank, the build
// metadata); the expansion names the shared program every lane composes.

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <string>

namespace sd {
namespace kernelspec {

namespace {

KernelSpecBuilder bodylessRow(const char* name, KernelCategory category) {
  KernelSpecBuilder builder(name);
  builder.category(category).traits(kernelCategoryTrait(category)).dtypes(KDT_COMMON_TYPES);
  return builder;
}

// The resize rows' dtype contract (KernelSpecOpTable.cpp withResizeDtypes):
// a floating image keeps its storage type with HALF/BFLOAT16 widened in the
// computation; an integer image produces FLOAT32.
void resizeSignatures(KernelSpecBuilder& builder, int numInputs) {
  KernelTypeSignature floating;
  floating.inputs.assign(static_cast<size_t>(numInputs), KDT_INTEGER_TYPES);
  floating.inputs[0] = KDT_FLOAT_TYPES;
  floating.sameInputTypes = false;
  floating.output = KDT_FLOAT_TYPES;
  floating.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  floating.compute = KernelComputeType::NATIVE_FLOAT;
  floating.note = "resize preserves floating storage with WIDEN_HALF_BF16 computation";
  KernelTypeSignature integer = floating;
  integer.inputs[0] = KDT_INTEGER_TYPES;
  integer.output = KDT_F32;
  integer.outputRule = KernelOutputRule::ANY_IN_MASK;
  integer.note = "integer resize images produce FLOAT32 with FLOAT32 computation";
  builder.signature(floating).signature(integer);
}

}  // namespace

bool registerCVRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_deconv3d)
  // deconv3d_tf (deconv3d_tf.cpp, guarded by OP_deconv3d): TF's conv3d_transpose
  // run as conv3d's data gradient -- (gradIShape[5], weights, gradO) -> gradI,
  // the gradIShape values naming the conv3d input. deconv2d_tf's
  // CONV_IM2COL_GEMM_BP row at spatial rank 3: operand 0 resolves to
  // ConvolutionBindings::outputShape at any rank. iArgs are conv3d's: kD..dW,
  // isSameMode (12), the inverted layout flag (13: 1 = NDHWC, absent = NCDHW),
  // wFormat (14, absent = 0: [kD, kH, kW, iC, oC]).
  // Sample: an NCDHW [1, 2, 4, 4, 4] input, weights [2, 2, 2, 2, 3] (iC 2, oC 3),
  // VALID, unit stride and dilation: gradO is [1, 3, 3, 3, 3].
  // Dtype contract (proven by platform-tests' Deconv3dTfIntegerLaneParityTest):
  // native contracts the weights with gradO over oC into columns of gradO's
  // type, then col2vol sums the columns that cover each gradI element. Both
  // stages accumulate in AggregateType<T> (INT8/INT16 in INT32, UINT8/UINT16 in
  // UINT32, every other integer in itself, HALF/BFLOAT16 in FLOAT32) and narrow
  // to T once each, so an integer result is wrapped modulo 2^bits (a signed
  // 32/64-bit accumulator overflow is undefined in the C++). The hand mask of
  // bodylessRow is replaced for this row by native's own (effectiveKernelSpecDtypes);
  // the contract binds compute = that accumulator and storage = T, and the
  // convolution schedule narrows after each window's oC run and again after the
  // window sum, native's two narrowings. BOOL joins to FLOAT32 and is declined
  // (native supplies it). INT8 data with INT8 weights classifies as the
  // quantized pair, which the contract declines for a non-forward expansion at
  // spatial rank 3: no lane takes INT8 and native supplies it as well.
  // isSameMode is the row-declared boolean (KernelSpec::convolutionSameModeIsBool):
  // the native op tests `if (isSameMode) calcPadding3D(...)` (deconv3d_tf.cpp:158)
  // -- any nonzero value is SAME -- although the expansion's three-way decode
  // would read value 2 as CAUSAL, which the native op has no mode for.
  require(bodylessRow("deconv3d_tf", KernelCategory::CONVOLUTION)
              .inputs(3)
              // GEMMs and col2vol's window sum in AggregateType's wrapping twin: modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .convolutionExpansion(ConvolutionExpansion::CONV_IM2COL_GEMM_BP)
              .convolutionSameModeIsBool()
              .convolutionSpatialRank(3)
              .iArgDefault("kD", 0, 2)
              .iArgDefault("kH", 1, 2)
              .iArgDefault("kW", 2, 2)
              .iArgDefault("sD", 3, 1)
              .iArgDefault("sH", 4, 1)
              .iArgDefault("sW", 5, 1)
              .iArgDefault("pD", 6, 0)
              .iArgDefault("pH", 7, 0)
              .iArgDefault("pW", 8, 0)
              .iArgDefault("dD", 9, 1)
              .iArgDefault("dH", 10, 1)
              .iArgDefault("dW", 11, 1)
              .iArgDefault("isSameMode", 12, 0)
              .literalIntInput(/*operandIndex*/ 0, {1, 2, 4, 4, 4}, DataType::INT32, {5})
              .sampleInputShapes({{5}, {2, 2, 2, 2, 3}, {1, 3, 3, 3, 3}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_resize_area)
  // resize_area (resize_area.cpp): an NHWC rank-3/4 image, the size from
  // iArgs {height, width} (block.numI() == 2 required) or a 2-element INT32
  // input 1; bArg0 alignCorners (ImageResizerStateT(alignCorners, false): no
  // half-pixel bArg). The AREA window program (ResizeTemplates.h) is the one
  // resize_images / image_resize already select by method. The sample
  // up-scales 4x4 to 6x5 (distinct per-axis scales) with alignCorners set, the
  // scale WindowInvocation now passes for AREA.
  {
    KernelSpecBuilder builder = bodylessRow("resize_area", KernelCategory::DATA_MOVEMENT);
    builder.inputs(1);
    resizeSignatures(builder, 1);
    builder.resizeExpansion(ResizeExpansion::AREA)
        .convolutionSpatialRank(0)
        .iArgDefault("height", 0, 6)
        .iArgDefault("width", 1, 5)
        .sampleInputShapes({{1, 4, 4, 3}})
        .sampleBArgs({true});
    require(builder.registerSpec(&rowErr));
  }
#endif

  // ---------------------------------------------------------------------------
  // Body-less rows of this batch. None of these ops can be stated exactly with
  // today's primitives, and a row whose lanes compute a different equation than
  // native is worse than a row with no program (KernelSpecLaneRowParityTest
  // builds its native baseline from the row's own sample). So each registers a
  // body-less row below -- no expansion, no body -- and native still runs it on
  // every lane: ConvolutionContract declines a CONVOLUTION row without an
  // expansion ("row has no convolution primitive or composition"), and a
  // FUSED_LLM row declares no primitive program. The row exists because every
  // declarable op needs one to be constructed and swept at all
  // (NativeDeclarableDtypeSweepTest's NO_KERNELSPEC_ROW is a failure). Admission
  // is native's DECLARE_TYPES through effectiveKernelSpecDtypes; the
  // KDT_COMMON_TYPES hand mask never narrows it.
  //
  // Category: each op-local descriptor states FULLY_WRITING (the adaptive _bp
  // pair BACKWARD) and no category trait, so the row's category must be one
  // whose kernelCategoryTrait is 0 (CATEGORY_TRAIT_MISSING). The pooling,
  // dilation, patch-gather (TF's im2col) and upsampling ops are CONVOLUTION, the
  // category of every pooling, im2col and transposed-convolution row.
  // draw_bounding_boxes is FUSED_LLM: it copies the image and writes box borders
  // (a data movement, but its descriptor states no OP_TRAIT_DATA_MOVEMENT, so a
  // DATA_MOVEMENT row would fail the gate; stating that trait is an op-local
  // addTraits edit in draw_bounding_boxes.cpp, outside this file).
  //
  // A row is a composition over primitives (ADR-0184 decision 3), so each entry
  // names its route: B = a named missing primitive or building block, C = a
  // larger composition with no new contract. A RowGraph is DATA in
  // impl/RowGraph.cpp listed in declaredRowGraphs(), so a batch file cannot
  // declare one. Each claim below was checked against the native op, its helper
  // and the primitives that would carry it.
  //
  // adaptive_avgpool2d, adaptive_maxpool2d, adaptive_avgpool2d_bp,
  // adaptive_maxpool2d_bp, adaptive_avgpool3d (adaptive_pooling.cpp:53-117,
  // 203-262, 151-187, 296-332, 404-466) -- B. Native derives a VALID window from
  // the runtime extents (stride = in / out, kernel = in - (out - 1) * stride)
  // and calls avgpool2d / maxpool2d / the _bp pair / avgpool3dnew with
  // {kH, kW, sH, sW, 0, 0, 1, 1, 0, 0, layout} (3D: 15 iArgs), except that an
  // all-ones output runs reduce::Mean / reduce::Max instead (:79-94, :229-242,
  // :428-441). ConvolutionContract never derives geometry from extents. The one
  // derivation that exists, WindowInvocation.h:124-190, is welded to
  // KernelSpec::convolutionAdaptivePooling (adaptive_maxpool2d_bp_bp's second
  // operand): that flag forces two operands (:125), a second operand shaped like
  // x (:188-190) and PoolingProgram::secondOperandAtWinningTap, which
  // PoolingTemplates.h:109-110 rejects for backward and non-max programs; the
  // block is rank 4 only (:133). Missing: a geometry-only flag, separate from the
  // second-operand one, that runs the :132-159 derivation for a one-input forward
  // or two-input backward pooling row; a rank-5 variant for adaptive_avgpool3d
  // (both are argument conventions, acceptable while no op name keys them); and
  // native's own fold order for the all-ones reduce shortcut (the reduce::Mean /
  // reduce::Max call), stated once and matched bit for bit by every lane:
  // ADR-0184 decision 5 admits no per-row or per-op divergence.
  //
  // pointwise_conv2d (pointwiseConv2d.cpp:31-91) -- B. conv2d with kernel 1,
  // stride 1, pad 0, dilation 1, isSameMode 1 (:77-78); iArgs {isNHWC, wFormat}
  // (:57-59); optional bias input 2 (:34). Registered in KernelSpecOpTable.cpp as a
  // RowGraph composite over the conv2d row: impl/RowGraph.cpp's pointwiseConv2dNode
  // is one conv2d ROW_CALL with literal geometry and parentIArg(0, 0) /
  // parentIArg(1, 0) for layout / wFormat, with one alternative per bias rank
  // native admits. On streamed lanes the conv2d part is a two-stage staged GEMM
  // (NCHW, batch > 1); RowDispatchStages.cpp's appendPartStages flattens a plain
  // CONVOLUTION part's stages and scratch into the composing row. Integer
  // outputs run through conv2d's one-integer-type signature
  // (conv2dConvolutionSignatures: im2col + usualGemm<T, T, T> in
  // AggregateType<T>'s wrapping twin, narrowed once), native's own
  // ConvolutionUtils::conv2d call in that type.
  //
  // upsampling2d, upsampling3d are NOT in this list: their rows below are
  // RowGraph composites (RowGraph.cpp buildUpsamplingGraph), one graph per
  // layout -- reshape(x, [b, S1, 1, S2, 1(, S3, 1), c]) -> tile(repeats
  // [1, 1, parentIArg(0), 1, parentIArg(1)(, 1, parentIArg(2)), 1]) ->
  // reshape(the output's own dims) -- picked by the graph's extent rule reading
  // the layout flag as native narrows it ((int)INT_ARG(Spatial)). Each node is a
  // copy, so the graph is bit-exact against native's nearest repeat
  // (helpers/cpu/convolutions_upsampling2d.cpp: z[h] = x[h / f]).
  //
  // upsampling2d_bp, upsampling3d_bp are NOT in this list either: KernelSpecOpTable.cpp
  // registers both, each with its channels-last composite and channels-first
  // alternative (RowGraph.cpp buildUpsamplingBpGraph: cast to the
  // DOUBLE_OR_FLOAT32 accumulator, reshape by the EXACT_QUOTIENT factors,
  // reduce_sum over the factor axes, cast to gradI's type).
  //
  // dilation2d (dilation2d.cpp:31-98) -- B. out = max over the in-bounds window
  // of (tap + weights[kh, kw, c]), NaN-first with the empty-window seed (ADR-0182,
  // helpers/max_fold_seed.h); iArgs {isSame, 4 rates, 4 strides} or rates /
  // strides as inputs 2 and 3 (a value-dependent shape); output type = input
  // type; ANY in, {ALL_FLOATS, ALL_INTS, BOOL} out. No ConvolutionExpansion is a
  // max-plus window (the pooling program has no weighted tap). Route (ADR-0184
  // decision 3): a WINDOW gather of the taps, an ADD of the weights[kh, kw, c]
  // operand and a NaN-first max REDUCE with the empty-window seed (ADR-0182); no
  // DILATION expansion with its own contract decode and window template.
  //
  // extract_image_patches (images/extract_image_patches.cpp:28-60) -- B. TF's
  // NHWC patch gather [b, oH, oW, kH * kW * c] with rates, VALID or SAME (iArg
  // 6; SAME pads max(0, (out - 1) * s + kEff - in) / 2 in front); ANY in, same
  // mode out. ConvolutionExpansion::IM2COL is NCHW [b, c, kH, kW, oH, oW] only.
  // Route: im2col over the NHWC operand's permute, then a permute / reshape to
  // [b, oH, oW, kH * kW * c] (a RowGraph of existing rows), once IM2COL's SAME
  // padding is shown to place the leading pad where TF's does.
  //
  // draw_bounding_boxes (images/draw_bounding_boxes.cpp,
  // helpers/cpu/image_draw_bounding_boxes.cpp) -- B. The image copied, then
  // each box's border rows and columns (clamped to the image) overwritten with
  // the box's color (colors input 2, else 1.0): a loop with a data-dependent
  // trip count over boxes and a store at computed positions (ADR-0184 building
  // blocks), plus the KernelSpecRowsVL.cpp axis-extent leaf.
  //
  // deformable_conv2d (deformable_conv2d.cpp:67-170) is no longer in this list:
  // its row is KernelSpecOpTable.cpp's, a SPATIAL_TRANSFORM position program
  // (ADR-0184 decision 3; SpatialTransformerKind::DEFORMABLE_CONV2D). Native
  // (helpers/cpu/deformable_conv.cpp, helpers/cuda/deformable_conv.cu) samples
  // through SpatialSamplingPrimitives.h's sdDeformableBilinearSample, the ZERO-
  // corner form of the four-tap sum grid_sample's bilinear mode shares
  // (sdBilinearTapSum), and SpatialTransformStageHooks.h's deformableConv2dGraph
  // restates it: INPUT_GATHER at the sampled corners inside a BOUNDED_LOOP that
  // is native's own serial kh, kw, ic fold, the position native's double one
  // (DOUBLE, or its exact FLOAT/INT64 emulation for a FLOAT accumulator), the
  // fold in AccT, so the lane is bit-exact against native.
  //
  // causal_conv1d_with_prefix is NOT in this list: it has a row (KernelSpecOpTable.cpp, next to
  // causal_conv1d), composed on the carried-input convolution schedule
  // (ConvolutionSchedule.h ConvolutionCarry, built by temporalConvolutionScheduleOf) with its
  // prefix output (ConvolutionBindings::prefixOutput) and the actualLen mask.
  // ---------------------------------------------------------------------------

  // The adaptive pools (adaptive_pooling.cpp): iArgs 0-1 the output extents (3D: 0-2), then the layout flag, true
  // (channels first) when absent. ALL_FLOATS, same mode. Each samples 4x4 -> 2x2 (stride 2, kernel 2, the
  // adaptive_maxpool2d_bp_bp row's sample) channels first, and channels last as an alternative call.
#if NOT_EXCLUDED(OP_adaptive_avgpool2d)
  // CUSTOM_OP_IMPL(adaptive_avgpool2d, 1, 1, false, 0, 2): a rank-4 input.
  {
    extern const RowGraph kAdaptiveAvgpool2dGraph;
    extern const RowGraph kAdaptiveAvgpool2dNhwcGraph;
    extern const RowGraph kAdaptiveAvgpool2dGlobalNchwGraph;
    extern const RowGraph kAdaptiveAvgpool2dGlobalNhwcGraph;
    require(bodylessRow("adaptive_avgpool2d", KernelCategory::CONVOLUTION)
                .inputs(1)
                .iArgDefault("outputH", 0, 2)
                .iArgDefault("outputW", 1, 2)
                .iArgDefault("isNCHW", 2, 1)
                .sampleInputShapes({{1, 2, 4, 4}})
                .alternativeSampleCall({{1, 4, 4, 2}}, {2, 2, 0})
                .composite(&kAdaptiveAvgpool2dGraph)
                .compositeAlternatives({&kAdaptiveAvgpool2dNhwcGraph, &kAdaptiveAvgpool2dGlobalNchwGraph,
                                        &kAdaptiveAvgpool2dGlobalNhwcGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_adaptive_avgpool2d_bp)
  // CUSTOM_OP_IMPL(adaptive_avgpool2d_bp, 2, 1, false, 0, 2): input, gradOut -> gradIn (avgpool2d_bp).
  {
    extern const RowGraph kAdaptiveAvgpool2dBpGraph;
    extern const RowGraph kAdaptiveAvgpool2dBpNhwcGraph;
    require(bodylessRow("adaptive_avgpool2d_bp", KernelCategory::CONVOLUTION)
                .inputs(2)
                .iArgDefault("outputH", 0, 2)
                .iArgDefault("outputW", 1, 2)
                .iArgDefault("isNCHW", 2, 1)
                .sampleInputShapes({{1, 2, 4, 4}, {1, 2, 2, 2}})
                .alternativeSampleCall({{1, 4, 4, 2}, {1, 2, 2, 2}}, {2, 2, 0})
                .composite(&kAdaptiveAvgpool2dBpGraph)
                .compositeAlternatives({&kAdaptiveAvgpool2dBpNhwcGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_adaptive_maxpool2d)
  // CUSTOM_OP_IMPL(adaptive_maxpool2d, 1, 1, false, 0, 2): a rank-4 input.
  {
    extern const RowGraph kAdaptiveMaxpool2dGraph;
    extern const RowGraph kAdaptiveMaxpool2dNhwcGraph;
    extern const RowGraph kAdaptiveMaxpool2dGlobalNchwGraph;
    extern const RowGraph kAdaptiveMaxpool2dGlobalNhwcGraph;
    require(bodylessRow("adaptive_maxpool2d", KernelCategory::CONVOLUTION)
                .inputs(1)
                .iArgDefault("outputH", 0, 2)
                .iArgDefault("outputW", 1, 2)
                .iArgDefault("isNCHW", 2, 1)
                .sampleInputShapes({{1, 2, 4, 4}})
                .alternativeSampleCall({{1, 4, 4, 2}}, {2, 2, 0})
                .composite(&kAdaptiveMaxpool2dGraph)
                .compositeAlternatives({&kAdaptiveMaxpool2dNhwcGraph, &kAdaptiveMaxpool2dGlobalNchwGraph,
                                        &kAdaptiveMaxpool2dGlobalNhwcGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_adaptive_maxpool2d_bp)
  // CUSTOM_OP_IMPL(adaptive_maxpool2d_bp, 2, 1, false, 0, 2): input, gradOut -> gradIn (maxpool2d_bp).
  {
    extern const RowGraph kAdaptiveMaxpool2dBpGraph;
    extern const RowGraph kAdaptiveMaxpool2dBpNhwcGraph;
    require(bodylessRow("adaptive_maxpool2d_bp", KernelCategory::CONVOLUTION)
                .inputs(2)
                .iArgDefault("outputH", 0, 2)
                .iArgDefault("outputW", 1, 2)
                .iArgDefault("isNCHW", 2, 1)
                .sampleInputShapes({{1, 2, 4, 4}, {1, 2, 2, 2}})
                .alternativeSampleCall({{1, 4, 4, 2}, {1, 2, 2, 2}}, {2, 2, 0})
                .composite(&kAdaptiveMaxpool2dBpGraph)
                .compositeAlternatives({&kAdaptiveMaxpool2dBpNhwcGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_adaptive_avgpool3d)
  // CUSTOM_OP_IMPL(adaptive_avgpool3d, 1, 1, false, 0, 3): a rank-5 input; iArg 3 isNCDHW.
  {
    extern const RowGraph kAdaptiveAvgpool3dGraph;
    extern const RowGraph kAdaptiveAvgpool3dNdhwcGraph;
    extern const RowGraph kAdaptiveAvgpool3dGlobalNcdhwGraph;
    extern const RowGraph kAdaptiveAvgpool3dGlobalNdhwcGraph;
    require(bodylessRow("adaptive_avgpool3d", KernelCategory::CONVOLUTION)
                .inputs(1)
                .iArgDefault("outputD", 0, 2)
                .iArgDefault("outputH", 1, 2)
                .iArgDefault("outputW", 2, 2)
                .iArgDefault("isNCDHW", 3, 1)
                .sampleInputShapes({{1, 2, 4, 4, 4}})
                .alternativeSampleCall({{1, 4, 4, 4, 2}}, {2, 2, 2, 0})
                .composite(&kAdaptiveAvgpool3dGraph)
                .compositeAlternatives({&kAdaptiveAvgpool3dNdhwcGraph, &kAdaptiveAvgpool3dGlobalNcdhwGraph,
                                        &kAdaptiveAvgpool3dGlobalNdhwcGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_dilation2d)
  // CUSTOM_OP_IMPL(dilation2d, 2, 1, false, 0, 1): NHWC input, weights [kH, kW, c] of the input's type; the
  // two-input form reads iArg 0 isSame (== 1) and iArgs 1-4 rates, 5-8 strides (block.numI() >= 9). Any input type;
  // {ALL_FLOATS, ALL_INTS, BOOL} out, the input's type. Sample: VALID 4x4 -> 3x3 under a 2x2 window, and SAME as an
  // alternative call.
  {
    extern const RowGraph kDilation2dValidGraph;
    extern const RowGraph kDilation2dSameGraph;
    extern const RowGraph kDilation2dSameIntegralGraph;
    extern const RowGraph kDilation2dBoolGraph;
    require(bodylessRow("dilation2d", KernelCategory::CONVOLUTION)
                .inputs(2)
                .iArgDefault("isSame", 0, 0)
                .iArgDefault("rate0", 1, 1)
                .iArgDefault("rate1", 2, 1)
                .iArgDefault("rate2", 3, 1)
                .iArgDefault("rate3", 4, 1)
                .iArgDefault("stride0", 5, 1)
                .iArgDefault("stride1", 6, 1)
                .iArgDefault("stride2", 7, 1)
                .iArgDefault("stride3", 8, 1)
                .sampleInputShapes({{1, 4, 4, 2}, {2, 2, 2}})
                .alternativeSampleCall({{1, 4, 4, 2}, {2, 2, 2}}, {1, 1, 1, 1, 1, 1, 1, 1, 1})
                .composite(&kDilation2dValidGraph)
                .compositeAlternatives({&kDilation2dSameGraph, &kDilation2dSameIntegralGraph, &kDilation2dBoolGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_extract_image_patches)
  // CUSTOM_OP_IMPL(extract_image_patches, 1, 1, false, 0, 7): a rank-4 NHWC input [B, H, W, C]; iArgs ksize 0-1,
  // strides 2-3, rates 4-5 (each >= 1), isSame 6. Output [B, oH, oW, kH * kW * C], same dtype (ANY -> SD_COMMON_TYPES).
  // Pure gather-or-zero data movement mirroring helpers/cpu/extract_patches.cpp and helpers/cuda/extract_patches.cu:
  // SAME leading pad is max(0, (oDim - 1) * stride + kEff - inDim) / 2; VALID pad is 0.
  {
    KernelTypeSignature floating;
    floating.inputs.assign(1, KDT_FLOAT_TYPES);
    floating.output = KDT_FLOAT_TYPES;
    floating.bodyDescribes = true;
    KernelTypeSignature integral;
    integral.inputs.assign(1, KDT_INTEGER_TYPES | KDT_BOOL);
    integral.output = KDT_INTEGER_TYPES | KDT_BOOL;
    integral.sameInputTypes = true;
    integral.compute = KernelComputeType::INTEGRAL;
    integral.bodyDescribes = true;
    require(KernelSpecBuilder("extract_image_patches")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .signature(floating)
                .signature(integral)
                .alignments({KernelOperandAlignment::GATHERED})
                .iArgDefault("ksizeRows", 0, 2)
                .iArgDefault("ksizeCols", 1, 2)
                .iArgDefault("strideRows", 2, 1)
                .iArgDefault("strideCols", 3, 1)
                .iArgDefault("rateRows", 4, 1)
                .iArgDefault("rateCols", 5, 1)
                .iArgDefault("isSame", 6, 0)
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.size() != 1)
                    return "extract_image_patches: expected 1 input";
                  const std::vector<LongType>& in = call.inputShapes[0];
                  if (in.size() != 4)
                    return "extract_image_patches: input must be rank 4 NHWC";
                  const LongType b = in[0], h = in[1], w = in[2], c = in[3];
                  if (b <= 0 || h <= 0 || w <= 0 || c <= 0)
                    return "extract_image_patches: input must be non-empty";
                  const LongType kH = call.iArg(0, 2);
                  const LongType kW = call.iArg(1, 2);
                  const LongType sH = call.iArg(2, 1);
                  const LongType sW = call.iArg(3, 1);
                  const LongType rH = call.iArg(4, 1);
                  const LongType rW = call.iArg(5, 1);
                  const bool isSame = call.iArg(6, 0) != 0;
                  if (kH < 1 || kW < 1 || sH < 1 || sW < 1 || rH < 1 || rW < 1)
                    return "extract_image_patches: ksize, strides, and rates must be >= 1";
                  const LongType kEffH = kH + (kH - 1) * (rH - 1);
                  const LongType kEffW = kW + (kW - 1) * (rW - 1);
                  const LongType oH = isSame ? (h + sH - 1) / sH : (h - kEffH + sH) / sH;
                  const LongType oW = isSame ? (w + sW - 1) / sW : (w - kEffW + sW) / sW;
                  if (oH <= 0 || oW <= 0)
                    return "extract_image_patches: output patch grid must be positive";
                  const std::vector<LongType> expected = {b, oH, oW, c * kH * kW};
                  if (call.outputShape != expected)
                    return "extract_image_patches: output shape does not match [B, oH, oW, C*kH*kW]";
                  return "";
                })
                .sampleInputShapes({{1, 4, 4, 2}})
                .alternativeSampleCall({{1, 4, 4, 2}}, {2, 2, 2, 2, 1, 1, 1})
                .notes("extract_image_patches: NHWC patch gather with TF VALID/SAME leading pad and zero fill")
                .body([](ExprGraph& g) {
                  const auto idx = [&g](Expr node) {
                    g.setNodePolicy(node, DataType::INT64, false);
                    return node;
                  };
                  const Expr zeroI = idx(g.c(0.0));
                  const Expr oneI = idx(g.c(1.0));
                  const Expr twoI = idx(g.c(2.0));
                  const Expr b = idx(g.outputCoord(0));
                  const Expr i = idx(g.outputCoord(1));
                  const Expr j = idx(g.outputCoord(2));
                  const Expr pos = idx(g.outputCoord(3));
                  const Expr kH = idx(g.argParam(ExprArgSource::IARG, 0));
                  const Expr kW = idx(g.argParam(ExprArgSource::IARG, 1));
                  const Expr sH = idx(g.argParam(ExprArgSource::IARG, 2));
                  const Expr sW = idx(g.argParam(ExprArgSource::IARG, 3));
                  const Expr rH = idx(g.argParam(ExprArgSource::IARG, 4));
                  const Expr rW = idx(g.argParam(ExprArgSource::IARG, 5));
                  const Expr isSameArg = idx(g.argParam(ExprArgSource::IARG, 6));
                  const Expr h = idx(g.inputExtent(0, 1));
                  const Expr w = idx(g.inputExtent(0, 2));
                  const Expr c = idx(g.inputExtent(0, 3));
                  const Expr oH = idx(g.outputExtent(1));
                  const Expr oW = idx(g.outputExtent(2));
                  // kEff = k + (k - 1) * (r - 1)
                  const Expr kEffH = idx(g.binary(
                      ExprOp::ADD, kH,
                      idx(g.binary(ExprOp::MUL, idx(g.binary(ExprOp::SUB, kH, oneI)),
                                   idx(g.binary(ExprOp::SUB, rH, oneI))))));
                  const Expr kEffW = idx(g.binary(
                      ExprOp::ADD, kW,
                      idx(g.binary(ExprOp::MUL, idx(g.binary(ExprOp::SUB, kW, oneI)),
                                   idx(g.binary(ExprOp::SUB, rW, oneI))))));
                  const Expr isSame = idx(g.binary(ExprOp::CMP_NE, isSameArg, zeroI));
                  const Expr rawPadH = idx(g.binary(
                      ExprOp::SUB,
                      idx(g.binary(ExprOp::ADD,
                                   idx(g.binary(ExprOp::MUL, idx(g.binary(ExprOp::SUB, oH, oneI)), sH)), kEffH)),
                      h));
                  const Expr rawPadW = idx(g.binary(
                      ExprOp::SUB,
                      idx(g.binary(ExprOp::ADD,
                                   idx(g.binary(ExprOp::MUL, idx(g.binary(ExprOp::SUB, oW, oneI)), sW)), kEffW)),
                      w));
                  const Expr posPadH = idx(select(idx(g.binary(ExprOp::CMP_GT, rawPadH, zeroI)), rawPadH, zeroI));
                  const Expr posPadW = idx(select(idx(g.binary(ExprOp::CMP_GT, rawPadW, zeroI)), rawPadW, zeroI));
                  const Expr padTop = idx(select(isSame, idx(g.binary(ExprOp::DIV, posPadH, twoI)), zeroI));
                  const Expr padLeft = idx(select(isSame, idx(g.binary(ExprOp::DIV, posPadW, twoI)), zeroI));
                  // pos = (kr * kW + kc) * C + pixel
                  const Expr rem = idx(g.binary(ExprOp::DIV, pos, c));
                  const Expr pixel = idx(g.binary(ExprOp::SUB, pos, idx(g.binary(ExprOp::MUL, rem, c))));
                  const Expr kr = idx(g.binary(ExprOp::DIV, rem, kW));
                  const Expr kc = idx(g.binary(ExprOp::SUB, rem, idx(g.binary(ExprOp::MUL, kr, kW))));
                  const Expr row = idx(g.binary(
                      ExprOp::ADD, idx(g.binary(ExprOp::SUB, idx(g.binary(ExprOp::MUL, i, sH)), padTop)),
                      idx(g.binary(ExprOp::MUL, kr, rH))));
                  const Expr col = idx(g.binary(
                      ExprOp::ADD, idx(g.binary(ExprOp::SUB, idx(g.binary(ExprOp::MUL, j, sW)), padLeft)),
                      idx(g.binary(ExprOp::MUL, kc, rW))));
                  const Expr rowGe0 = idx(g.binary(ExprOp::CMP_GE, row, zeroI));
                  const Expr rowLtH = idx(g.binary(ExprOp::CMP_LT, row, h));
                  const Expr colGe0 = idx(g.binary(ExprOp::CMP_GE, col, zeroI));
                  const Expr colLtW = idx(g.binary(ExprOp::CMP_LT, col, w));
                  const Expr safeRow = idx(select(rowGe0, idx(select(rowLtH, row, zeroI)), zeroI));
                  const Expr safeCol = idx(select(colGe0, idx(select(colLtW, col, zeroI)), zeroI));
                  const Expr gathered = g.inputGather(0, {b, safeRow, safeCol, pixel});
                  const Expr zeroOut = g.c(0.0);
                  return select(rowGe0,
                                select(rowLtH, select(colGe0, select(colLtW, gathered, zeroOut), zeroOut), zeroOut),
                                zeroOut);
                })
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_draw_bounding_boxes)
  // draw_bounding_boxes: images [b, H, W, 1|3|4], boxes [b, nBoxes, 4], colors [nColors, >= channels] (input 2,
  // optional); the output has the images' type. ALL_FLOATS for every operand. Box coordinates are clamped to the
  // image by the helper, so any sampled values run.
  {
    extern const RowGraph kDrawBoundingBoxesFloatGraph;
    extern const RowGraph kDrawBoundingBoxesDoubleGraph;
    require(bodylessRow("draw_bounding_boxes", KernelCategory::FUSED_LLM)
                .inputs(3)
                .sampleInputShapes({{1, 4, 4, 3}, {1, 2, 4}, {2, 3}})
                .composite(&kDrawBoundingBoxesFloatGraph)
                .compositeAlternatives({&kDrawBoundingBoxesDoubleGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_upsampling2d)
  // CUSTOM_OP_IMPL(upsampling2d, 1, 1, false, 0, 2): a rank-4 input, factors iArgs 0-1, isNCHW iArg 2 (absent = 0,
  // channels last). Any type, same mode. Unequal factors (2, 3) so a swapped axis cannot pass; channels first as an
  // alternative call. Composite kUpsampling2dGraph (channels last, the row's sample) with the channels-first
  // alternative kUpsampling2dChannelsFirstGraph (its own sample and layout flag).
  {
    extern const RowGraph kUpsampling2dGraph;
    extern const RowGraph kUpsampling2dChannelsFirstGraph;
    require(bodylessRow("upsampling2d", KernelCategory::CONVOLUTION)
                .inputs(1)
                .iArgDefault("factorH", 0, 2)
                .iArgDefault("factorW", 1, 3)
                .iArgDefault("isNCHW", 2, 0)
                .sampleInputShapes({{1, 3, 4, 2}})
                .alternativeSampleCall({{1, 2, 3, 4}}, {2, 3, 1})
                .composite(&kUpsampling2dGraph)
                .compositeAlternatives({&kUpsampling2dChannelsFirstGraph})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_upsampling3d)
  // CUSTOM_OP_IMPL(upsampling3d, 1, 1, false, 0, 3): a rank-5 input, factors iArgs 0-2, isNCDHW iArg 3 (absent = 0,
  // channels last). Any type, same mode. Composite kUpsampling3dGraph (channels last) with the channels-first
  // alternative kUpsampling3dChannelsFirstGraph.
  {
    extern const RowGraph kUpsampling3dGraph;
    extern const RowGraph kUpsampling3dChannelsFirstGraph;
    require(bodylessRow("upsampling3d", KernelCategory::CONVOLUTION)
                .inputs(1)
                .iArgDefault("factorD", 0, 2)
                .iArgDefault("factorH", 1, 3)
                .iArgDefault("factorW", 2, 2)
                .iArgDefault("isNCDHW", 3, 0)
                .sampleInputShapes({{1, 2, 3, 2, 2}})
                .alternativeSampleCall({{1, 2, 2, 3, 2}}, {2, 3, 2, 1})
                .composite(&kUpsampling3dGraph)
                .compositeAlternatives({&kUpsampling3dChannelsFirstGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_ismax)
  // ismax (generic/nn/convo/ismax.cpp CUSTOM_OP_IMPL(ismax, 1, 1, true, 0, -2); helpers/cpu/ismax.cpp:35-103): the
  // one-hot of the IndexMax over the call's dims -- every iArg is a dim; none, or exactly {INT_MAX}, is the whole
  // array; a NaN wins first and the earlier of tied elements wins. The rank-free composite kIsMaxGraph (RowGraph.cpp)
  // states it as transpose / reshape / argmax / onehot / reshape / transpose / cast row calls (P5 ruling B), and its
  // operand rule declines a rank-0 or empty input, which native runs. Admission is native's DECLARE_TYPES through
  // effectiveKernelSpecDtypes: any input, {ALL_FLOATS, ALL_INTS, BOOL} out -- the final cast writes an exact 1/0 in
  // every one of them. The traits are the op-local descriptor's (FULLY_WRITING | DATA_DEPENDENT). The sample reduces
  // dims {0, 2} of a rank-3 input.
  require(KernelSpecBuilder("ismax")
              .category(KernelCategory::FUSED_LLM)
              .traits(ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_DATA_DEPENDENT)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .iArgDefault("dim0", 0, 0)
              .iArgDefault("dim1", 1, 2)
              .sampleInputShapes({{2, 3, 4}})
              .composite(&kIsMaxGraph)
              .registerSpec(&rowErr));
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
