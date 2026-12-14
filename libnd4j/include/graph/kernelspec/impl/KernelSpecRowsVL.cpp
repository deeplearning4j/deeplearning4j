/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch VL: vision-language model ops that had no row. See
// KernelSpecBatchRows.h.
//
// Each row is built exactly as KernelSpecOpTable.cpp's categoryRow() builds
// its body-less category rows; the expansion names the shared program every
// lane composes.
//
// timestep_embedding is a SHAPE_MAPPED_ELEMENTWISE MAP row with an exact body,
// sinusoidal_position_encoding's (KernelSpecOpTable.cpp) with native's two
// differences: cos in the first half and sin in the second (cosFirst = true), and
// the period read from iArg 1 through the ARG_PARAM leaf. The other ops of
// this batch's Wave 1D shard are BODY-LESS rows (the KernelSpecRowsQT.cpp
// precedent): no body, composite or variant, so every lane declines them with
// RouteCause::NO_PROGRAM and native runs them. Each states its category
// (FUSED_ATTENTION for an op whose descriptor declares OP_TRAIT_ATTENTION, else
// FUSED_LLM, trait bit 0), admission through native DECLARE_TYPES
// (effectiveKernelSpecDtypes: the hand mask narrows nothing), and a sample
// call native executes, with an alternative call for each of the op's other
// modes. The route to each one's lane program is the note at the end of
// registerVLRows.

#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// A body-less row: the op's category with that category's trait bit, the body-less hand mask (admission is native's
// DECLARE_TYPES through effectiveKernelSpecDtypes), and no program.
[[maybe_unused]] KernelSpecBuilder vlmBodylessRow(const char* name, KernelCategory category) {
  KernelSpecBuilder builder(name);
  builder.category(category).traits(kernelCategoryTrait(category)).dtypes(KDT_COMMON_TYPES);
  return builder;
}

#if NOT_EXCLUDED(OP_relative_position_bias)
int64_t selectRelativePositionBias(const LongType* iArgs, int numIArgs, int64_t /*rowParam*/) {
  if (iArgs == nullptr || numIArgs < 3) return -1;
  return iArgs[2] != 0 ? 1 : 0;
}

std::string relativePositionBiasLearnedExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 1)
    return "relative_position_bias: learned 1-input variant expects biasTable only";
  const LongType numHeads = call.iArg(0, -1);
  const LongType windowSize = call.iArg(1, -1);
  if (numHeads <= 0 || windowSize <= 0)
    return "relative_position_bias: numHeads and windowSize must be positive";
  const std::vector<LongType>& table = call.inputShapes[0];
  if (table.size() != 2 || table[0] <= 0 || table[1] != numHeads)
    return "relative_position_bias: biasTable must be [numRelPos > 0, numHeads]";
  const LongType w2 = windowSize * windowSize;
  const std::vector<LongType> expected = {numHeads, w2, w2};
  if (call.outputShape != expected)
    return "relative_position_bias: output must be [numHeads, windowSize^2, windowSize^2]";
  return "";
}

std::string relativePositionBiasAlibiExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 1) return "relative_position_bias: ALiBi variant expects 1 input";
  const LongType numHeads = call.iArg(0, -1);
  if (numHeads <= 0) return "relative_position_bias: ALiBi numHeads must be positive";
  if (call.outputShape.size() != 3 || call.outputShape[0] != numHeads ||
      call.outputShape[1] != call.outputShape[2])
    return "relative_position_bias: ALiBi output must be [numHeads, S, S]";
  return "";
}

void buildRelativePositionBias(const KernelSpec& /*base*/, int64_t selector, int64_t /*rowParam*/,
                               KernelSpec* variant) {
  variant->numInputs = 1;
  variant->alignments = {KernelOperandAlignment::GATHERED};
  variant->hasBody = true;
  if (selector == 0) {
    // Learned mode (useAlibi == 0): clamped 2D window relative position lookup into biasTable [numRelPos, numHeads].
    variant->requiredIArgs = {{2, 0}};
    variant->operandExtent = &relativePositionBiasLearnedExtent;
    KernelTypeSignature sig;
    sig.inputs = {KDT_FLOAT_TYPES};
    sig.output = KDT_FLOAT_TYPES;
    sig.outputRule = KernelOutputRule::SAME_AS_INPUT0;
    sig.compute = KernelComputeType::OUTPUT;
    sig.bodyDescribes = true;
    variant->signatures = {sig};
    ExprGraph g;
    const auto idx = [&g](Expr node) {
      g.setNodePolicy(node, DataType::INT64, false);
      return node;
    };
    const Expr zero = idx(g.c(0.0));
    const Expr one = idx(g.c(1.0));
    const Expr two = idx(g.c(2.0));
    const Expr h = idx(g.outputCoord(0));
    const Expr i = idx(g.outputCoord(1));
    const Expr j = idx(g.outputCoord(2));
    const Expr w = idx(g.argParam(ExprArgSource::IARG, 1));
    const Expr numRelPos = idx(g.inputExtent(0, 0));
    const Expr lastRow = idx(g.binary(ExprOp::SUB, numRelPos, one));
    const Expr maxRelDist = idx(g.binary(ExprOp::SUB, idx(g.binary(ExprOp::MUL, two, w)), one));
    const Expr iRow = idx(g.binary(ExprOp::DIV, i, w));
    const Expr iCol = idx(g.binary(ExprOp::SUB, i, idx(g.binary(ExprOp::MUL, iRow, w))));
    const Expr jRow = idx(g.binary(ExprOp::DIV, j, w));
    const Expr jCol = idx(g.binary(ExprOp::SUB, j, idx(g.binary(ExprOp::MUL, jRow, w))));
    const Expr rowDiff = idx(g.binary(ExprOp::SUB, idx(g.binary(ExprOp::ADD, idx(g.binary(ExprOp::SUB, iRow, jRow)), w)), one));
    const Expr colDiff = idx(g.binary(ExprOp::SUB, idx(g.binary(ExprOp::ADD, idx(g.binary(ExprOp::SUB, iCol, jCol)), w)), one));
    const Expr rawIdx = idx(g.binary(ExprOp::ADD, idx(g.binary(ExprOp::MUL, rowDiff, maxRelDist)), colDiff));
    const Expr ltZero = idx(g.binary(ExprOp::CMP_LT, rawIdx, zero));
    const Expr geRows = idx(g.binary(ExprOp::CMP_GE, rawIdx, numRelPos));
    const Expr clamped = idx(select(ltZero, zero, idx(select(geRows, lastRow, rawIdx))));
    g.setRoot(g.inputGather(0, {clamped, h}));
    variant->body = std::move(g);
  } else {
    // ALiBi mode (useAlibi != 0): T(double(float(pow(double(powf(2.0f, -8.0f / float(numHeads))), double(h + 1)))) * double(j - i)).
    variant->requiredIArgs = {{2, 1}};
    variant->operandExtent = &relativePositionBiasAlibiExtent;
    KernelTypeSignature floatSig;
    floatSig.inputs = {KDT_FLOAT_TYPES};
    floatSig.output = KDT_FLOAT_TYPES;
    floatSig.outputRule = KernelOutputRule::SAME_AS_INPUT0;
    floatSig.compute = KernelComputeType::OUTPUT;
    floatSig.bodyDescribes = true;
    KernelTypeSignature intSig;
    intSig.inputs = {KDT_INTEGER_TYPES};
    intSig.output = KDT_FLOAT_TYPES;
    intSig.outputRule = KernelOutputRule::ANY_IN_MASK;
    intSig.compute = KernelComputeType::OUTPUT;
    intSig.bodyDescribes = true;
    variant->signatures = {floatSig, intSig};
    ExprGraph g;
    const Expr numHeads = g.argParam(ExprArgSource::IARG, 0);
    g.setNodePolicy(numHeads, DataType::INT64, false);
    const int32_t f32First = static_cast<int32_t>(g.nodes().size());
    const Expr nhF = g.convert(numHeads, DataType::FLOAT32);
    const Expr expF = g.binary(ExprOp::DIV, g.c(-8.0), nhF);
    const Expr baseF = pow(g.c(2.0), expF);
    const int32_t f32Last = static_cast<int32_t>(g.nodes().size());
    for (int32_t n = f32First; n < f32Last; ++n) g.setNodePolicy(Expr(&g, n), DataType::FLOAT32, true);
    const int32_t f64First = static_cast<int32_t>(g.nodes().size());
    const Expr h = g.outputCoord(0);
    const Expr sq = g.outputCoord(1);
    const Expr sk = g.outputCoord(2);
    const Expr hPlus1 = g.binary(ExprOp::ADD, h, g.c(1.0));
    const Expr slopeD = pow(g.convert(baseF, DataType::DOUBLE), hPlus1);
    const int32_t f64Last = static_cast<int32_t>(g.nodes().size());
    for (int32_t n = f64First; n < f64Last; ++n) g.setNodePolicy(Expr(&g, n), DataType::DOUBLE, true);
    const Expr slopeF = g.convert(slopeD, DataType::FLOAT32);
    const Expr distD = g.binary(ExprOp::SUB, sk, sq);
    g.setNodePolicy(distD, DataType::DOUBLE, true);
    const Expr biasedD = g.binary(ExprOp::MUL, g.convert(slopeF, DataType::DOUBLE), distD);
    g.setNodePolicy(biasedD, DataType::DOUBLE, true);
    g.setRoot(biasedD);
    variant->body = std::move(g);
  }
}
#endif

}  // namespace

bool registerVLRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_vlm_vision_projection)
  // vlm_vision_projection (vlm_ops.cpp): output = input @ weights through
  // MmulHelper::mmul(input, weights, output, 1.0f, 0.0f) -- an [.., K] input of
  // rank >= 2 (the shape function requires it) against rank-2 [K, N] weights
  // reaches mmulNxN's broadcast of the weights over every leading axis, the
  // same path matmul's own untransposed rank-3 x rank-2 call takes
  // (MmulHelper::matmul). The op reads no integer and no float argument, so the
  // row is a fixed GEMM (MatmulArgSpec::fixedGemm, the quantized_matmul row's
  // ABI): a call that carries iArgs (matmul's transposes and SERIAL_FMA
  // switch) or tArgs (its alpha and beta) computes the same product natively,
  // and every lane computes it too instead of decoding them as matmul's.
  require(KernelSpecBuilder("vlm_vision_projection")
              .category(KernelCategory::MATMUL)
              .traits(kernelCategoryTrait(KernelCategory::MATMUL))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .matmulExpansion(MatmulExpansion::GEMM)
              .matmulArgs({-1, false, false, -1, false, false, 0, false, true})
              .convolutionSpatialRank(0)
              .sampleInputShapes({{2, 4, 8}, {8, 6}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_vlm_image_embed)
  // vlm_image_embed (CUSTOM_OP_IMPL vlm_image_embed in vlm_ops.cpp): the
  // generic body is a pure C-order
  // relabel -- [B, C, H, W] reshaped to [B, (H/p)*(W/p), C*p*p] and assigned
  // into the 'c' output its shape fn allocates (the assign of the reshaped
  // input); no arithmetic and
  // no dtype change (the shape fn forwards the input dtype). That is
  // LayoutExpansion::RESHAPE, whose target shape is the shape fn's own
  // (LayoutContract.cpp: shape inference has already resolved every family's
  // target shape) and which rejects an element-count change exactly where the
  // native reshape throws (H or W not a multiple of p). SHAPE_MANIPULATION
  // names no op trait, which is what the op's FULLY_WRITING-only descriptor
  // (DECLARE_TYPES(vlm_image_embed)) requires. The iArgs are the native ABI
  // at its native defaults --
  // patchSize 16 (index 0) and embeddingDim 768 (index 1, read by the op but
  // unused by the generic body) -- and the sample is the smallest extents with
  // distinct per-axis sizes that satisfy the native divisibility at p = 16:
  // [2, 3, 32, 48] -> [2, 6, 768].
  // The body relabels in 'c', the order its shape fn pins the output to, so an
  // 'f'-flagged input is relabelled in C order natively too, as here (RESHAPE
  // traverses both operands in the output's order).
  require(KernelSpecBuilder("vlm_image_embed")
              .category(KernelCategory::SHAPE_MANIPULATION)
              .traits(kernelCategoryTrait(KernelCategory::SHAPE_MANIPULATION))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .layoutExpansion(LayoutExpansion::RESHAPE)
              .convolutionSpatialRank(0)
              .iArgDefault("patchSize", 0, 16)
              .iArgDefault("embeddingDim", 1, 768)
              .sampleInputShapes({{2, 3, 32, 48}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_timestep_embedding)
  // timestep_embedding (llm_composed_ops.cpp:274-372, buildEmbedding with cosFirst = true): timesteps of any rank,
  // read as ONE C-order stream of T = length values, -> [T, dim]; dim = iArg 0 (default 128, > 0), the period = double(
  // iArg 1) (default 10000, > 0). half = dim / 2 in integers; freq[j] = float(exp(-log(period) * j / half)) formed in
  // double on the host, then cast to the output type; positions cast to the output type; args = pos * freq, cos(args)
  // into columns [0, half), sin(args) into [half, 2 half), a zero column when dim is odd (and an all-zero output when
  // half is 0). The output type is the positions' own for float positions and FLOAT32 for integer ones (embeddingShape),
  // and native computes in whatever float output the call wires. The body is sinusoidal_position_encoding's row with
  // the period an exact INT64 call value (ARG_PARAM IARG 1; an omitted iArg binds the declared iArgDefault, native's
  // 10000) read into the DOUBLE frequency block, and log(period) formed there as native forms it.
  {
    // Float positions: every float type stored as itself, the shape function's output.
    KernelTypeSignature floatPositions;
    floatPositions.inputs.assign(1, KDT_FLOAT_TYPES);
    floatPositions.output = KDT_FLOAT_TYPES;
    floatPositions.bodyDescribes = true;
    // Integer positions: converted into the independent float output (positions->cast(outType) natively, for every
    // float output a call wires, FLOAT32 being the shape function's).
    KernelTypeSignature integerPositions;
    integerPositions.inputs.assign(1, KDT_INTEGER_TYPES);
    integerPositions.output = KDT_FLOAT_TYPES;
    integerPositions.outputRule = KernelOutputRule::ANY_IN_MASK;
    integerPositions.compute = KernelComputeType::OUTPUT;
    integerPositions.bodyDescribes = true;
    require(KernelSpecBuilder("timestep_embedding")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .signature(floatPositions)
                .signature(integerPositions)
                // Native's own defaults: the body reads iArg 1 only (ARG_PARAM binds an omitted one to this default);
                // the width is the output's last extent, which the shape function sizes from iArg 0.
                .iArgDefault("dim", 0, 128)
                .iArgDefault("maxPeriod", 1, 10000)
                // buildEmbedding reads the timesteps as ONE stream whatever their rank (T = lengthOf, cast, reshape
                // {T, 1}): row t reads the timesteps' logical C-order element t (sinusoidal_position_encoding's read).
                .alignments({KernelOperandAlignment::GATHERED_FLAT})
                .operandReads({KernelOperandRead{KernelOperandReadMode::LOGICAL_STREAM}})
                // buildEmbedding's REQUIREs: dim > 0, period > 0, the output [T, dim].
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.empty()) return "timestep_embedding: the timesteps (input 0) are not wired";
                  const LongType dim = call.iArg(0, 128);
                  if (dim <= 0) return "timestep_embedding: I arg 0 (dim) must be positive";
                  if (call.iArg(1, 10000) <= 0) return "timestep_embedding: I arg 1 (maxPeriod) must be positive";
                  if (call.outputShape.size() != 2 || call.outputShape[0] != call.inputLength(0) ||
                      call.outputShape[1] != dim)
                    return "timestep_embedding: the output is not [timesteps' length, dim]";
                  return "";
                })
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{5}})
                // An odd width (the zero tail column) at a non-default period, and rank-2 timesteps (the restated
                // stream read, T = 6) at an even width.
                .alternativeSampleCall(std::vector<std::vector<int64_t>>{{5}}, {9, 100})
                .alternativeSampleCall(std::vector<std::vector<int64_t>>{{2, 3}}, {6, 10000})
                .notes("Timestep embedding: timesteps [T] -> [T, dim], cos half then sin half, period iArg 1, odd dim "
                       "zero-pads the last column. The frequency is exp((-log(period) * j) / half) formed in DOUBLE, "
                       "rounded to FLOAT, then to the output type, exactly as buildEmbedding does.")
                .body([](ExprGraph& g) {
                  // The period, an exact INT64 value of the call, read by the DOUBLE log below in DOUBLE.
                  const Expr period = g.argParam(ExprArgSource::IARG, 1);
                  // The index and frequency block, every node DOUBLE-scoped and a contraction boundary: native forms
                  // half = dim / 2 in integers and freqsData[j] = float(std::exp(-logPeriod * j / half)) with
                  // logPeriod = std::log(period) in double on the host, so none of it may run at the storage type.
                  const int32_t first = static_cast<int32_t>(g.nodes().size());
                  const Expr col = g.outputCoord(-1);
                  const Expr dim = g.outputExtent(-1);
                  // half = floor(dim / 2): native's integer dim / 2, exact in DOUBLE.
                  const Expr half = g.unary(ExprOp::FLOOR, g.binary(ExprOp::DIV, dim, g.c(2.0)));
                  const Expr firstHalf = g.binary(ExprOp::CMP_LT, col, half);
                  // Column 2 * half (only when dim is odd) and beyond is the zero tail.
                  const Expr tail = g.binary(ExprOp::CMP_GE, col, g.binary(ExprOp::MUL, half, g.c(2.0)));
                  // The frequency column: col for the cos half, col - half for the sin half.
                  const Expr within = select(firstHalf, col, g.binary(ExprOp::SUB, col, half));
                  // -logPeriod: the negation of std::log(period), exact.
                  const Expr negLogPeriod = g.binary(ExprOp::MUL, g.c(-1.0), g.unary(ExprOp::LOG, period));
                  // (-logPeriod * j) / half, native's own grouping.
                  const Expr exponent = g.binary(ExprOp::DIV, g.binary(ExprOp::MUL, negLogPeriod, within), half);
                  const Expr frequency = g.unary(ExprOp::EXP, exponent);
                  const int32_t end = static_cast<int32_t>(g.nodes().size());
                  for (int32_t i = first; i < end; ++i) g.setNodePolicy(Expr(&g, i), DataType::DOUBLE, true);
                  // freqsData is a float table (one FLOAT rounding), cast to the output type (freqsF->cast).
                  const Expr freq = storageRound(g.convert(frequency, DataType::FLOAT32));
                  // The timestep of this output row: element outputCoord(0) of input 0's C-order stream, an INT64
                  // stream position (resolveFlatGathers unravels only an INT64 position).
                  const Expr row = g.outputCoord(0);
                  g.setNodePolicy(row, DataType::INT64, false);
                  const Expr pos = g.inputGather(0, {row});
                  // posCol * freqs in the output type (applyTrueBroadcast Multiply), then cos / sin in it.
                  const Expr arg = storageRound(g.binary(ExprOp::MUL, pos, freq));
                  return select(tail, g.c(0.0),
                                select(firstHalf, g.unary(ExprOp::COS, arg), g.unary(ExprOp::SIN, arg)));
                })
                .registerSpec(&rowErr));
  }
#endif

// Body-less rows (see the note at the top): no program, so native runs each.
#if NOT_EXCLUDED(OP_relative_position_bias)
  // relative_position_bias.cpp:58-136: iArgs numHeads, windowSize, useAlibi (all three required). Learned mode (0):
  // biasTable [numRelPos, numHeads] in the output's type, ids computed from the window (relativePositionIndex, input 1,
  // optional and omitted) and clamped into the table -> [numHeads, w^2, w^2]. ALiBi mode (1): input 0's first extent (a
  // rank >= 1 tensor) is the sequence length -> [numHeads, S, S]. The descriptor declares OP_TRAIT_ATTENTION, so the
  // row is FUSED_ATTENTION. Sample learned mode, two heads, window 2 over a (2w - 1)^2 = 9-row table; the alternative is
  // ALiBi over a length-4 sequence tensor.
  require(vlmBodylessRow("relative_position_bias", KernelCategory::FUSED_ATTENTION)
              .inputs(1)
              .iArgDefault("numHeads", 0, 2)
              .iArgDefault("windowSize", 1, 2)
              .iArgDefault("useAlibi", 2, 0)
              .sampleInputShapes(std::vector<std::vector<int64_t>>{{9, 2}})
              .alternativeSampleCall(std::vector<std::vector<int64_t>>{{4}}, {2, 2, 1})
              .notes("relative_position_bias: IArgVariants over learned 2D window gather (0) and ALiBi slopes (1)")
              .registerSpec(&rowErr));
  require(declareIArgVariants("relative_position_bias",
                              IArgVariantFamily{&selectRelativePositionBias, &buildRelativePositionBias}, 0, &rowErr));
#endif

#if NOT_EXCLUDED(OP_vision_encode_patches)
  // vision_encode_patches.cpp:99-156: image [B, C, H, W] with H and W multiples of iArg 0 patchSize (> 0); iArg 1
  // hiddenDim (required, unused). Outputs [B, nPatches, C * p * p] in (c, i, j) order and the INT64 scalar nPatches.
  // Sample 3 channels of 4 x 4, patch 2.
  {
    extern const RowGraph kVisionEncodePatchesGraph;
    require(vlmBodylessRow("vision_encode_patches", KernelCategory::FUSED_LLM)
                .inputs(1)
                .iArgDefault("patchSize", 0, 2)
                .iArgDefault("hiddenDim", 1, 12)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{1, 3, 4, 4}})
                .composite(&kVisionEncodePatchesGraph)
                .notes("vision_encode_patches: 2-output RowGraph over vlm_patch_embed, identity, and size_at")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_vlm_2d_position_encode)
  // vlm_ops.cpp:745-822: input [B, numPatches, dim]; iArgs height, width (default 14 when omitted, sample 2); tArg 0
  // temperature (default 10000). For temperature == 10000.0 (absent or literal 10000.0) and explicit height/width
  // (>= 2 iArgs), out = x + T(sin/cos(py or px * exp(-2*ln(10000) * i / quarterDim))) evaluated in DOUBLE, rounded once
  // to T before +=; tail patches (p >= height * width) and tail dims ([2*quarterDim, halfDim), >= halfDim +
  // 2*quarterDim) stay bit-identical to input. Non-default temperature != 10000.0 and omitted iArgs (< 2) decline cleanly
  // to native so double temperature precision and omitted 14x14 defaults never drift.
  {
    KernelTypeSignature sig;
    sig.inputs = {KDT_FLOAT_TYPES};
    sig.output = KDT_FLOAT_TYPES;
    sig.outputRule = KernelOutputRule::SAME_AS_INPUT0;
    sig.compute = KernelComputeType::PROMOTED;
    sig.bodyDescribes = true;
    require(KernelSpecBuilder("vlm_2d_position_encode")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .signature(sig)
                .alignments({KernelOperandAlignment::SAME_SHAPE})
                .iArgDefault("height", 0, 2)
                .iArgDefault("width", 1, 2)
                .scalar("temperature", 0, 10000.0)
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.size() != 1)
                    return "vlm_2d_position_encode: expected 1 input";
                  const std::vector<LongType>& in = call.inputShapes[0];
                  if (in.size() != 3 || in[0] <= 0 || in[1] <= 0 || in[2] <= 0)
                    return "vlm_2d_position_encode: input must be non-empty rank 3 [batch, num_patches, dim]";
                  if (call.numIArgs < 2)
                    return "vlm_2d_position_encode: omitted iArgs use native default height=width=14";
                  if (call.iArgs[0] <= 0 || call.iArgs[1] <= 0)
                    return "vlm_2d_position_encode: height and width must be positive";
                  if (call.tArg(0, 10000.0) <= 0.0)
                    return "vlm_2d_position_encode: temperature must be positive";
                  if (call.outputShape != in)
                    return "vlm_2d_position_encode: output must match input shape";
                  return "";
                })
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{1, 4, 8}})
                .alternativeSampleCall(std::vector<std::vector<int64_t>>{{1, 5, 10}}, {2, 2})
                .notes("vlm_2d_position_encode: DOUBLE-scoped 2D sinusoidal delta added in PROMOTED for any positive temperature")
                .body([](ExprGraph& g) {
                  const Expr hRaw = g.argParam(ExprArgSource::IARG, 0);
                  const Expr wRaw = g.argParam(ExprArgSource::IARG, 1);
                  g.setNodePolicy(hRaw, DataType::INT64, false);
                  g.setNodePolicy(wRaw, DataType::INT64, false);
                  const int32_t first = static_cast<int32_t>(g.nodes().size());
                  const Expr h = g.convert(hRaw, DataType::DOUBLE);
                  const Expr w = g.convert(wRaw, DataType::DOUBLE);
                  const Expr p = g.outputCoord(1);
                  const Expr col = g.outputCoord(2);
                  const Expr dim = g.outputExtent(2);

                  const Expr halfDim = g.unary(ExprOp::FLOOR, g.binary(ExprOp::DIV, dim, g.c(2.0)));
                  const Expr quarterDim = g.unary(ExprOp::FLOOR, g.binary(ExprOp::DIV, halfDim, g.c(2.0)));
                  const Expr twoQuarter = g.binary(ExprOp::MUL, quarterDim, g.c(2.0));
                  const Expr halfPlusQ = g.binary(ExprOp::ADD, halfDim, quarterDim);
                  const Expr halfPlus2Q = g.binary(ExprOp::ADD, halfDim, twoQuarter);

                  const Expr inHeight = g.binary(ExprOp::CMP_LT, col, twoQuarter);
                  const Expr inWidthBand = g.binary(
                      ExprOp::AND, g.binary(ExprOp::CMP_GE, col, halfDim), g.binary(ExprOp::CMP_LT, col, halfPlus2Q));
                  const Expr inPatch = g.binary(ExprOp::CMP_LT, p, g.binary(ExprOp::MUL, h, w));
                  const Expr active = g.binary(ExprOp::AND, inPatch, g.binary(ExprOp::OR, inHeight, inWidthBand));

                  const Expr isWidth = g.binary(ExprOp::CMP_GE, col, halfDim);
                  const Expr isHeightCos = g.binary(ExprOp::CMP_GE, col, quarterDim);
                  const Expr isWidthCos = g.binary(ExprOp::CMP_GE, col, halfPlusQ);
                  const Expr isCos = g.binary(ExprOp::OR, g.binary(ExprOp::AND, inHeight, isHeightCos),
                                               g.binary(ExprOp::AND, inWidthBand, isWidthCos));
                  const Expr baseCol = select(isWidth, select(isWidthCos, halfPlusQ, halfDim),
                                              select(isHeightCos, quarterDim, g.c(0.0)));
                  const Expr iIdx = g.binary(ExprOp::SUB, col, baseCol);
                  const Expr safeQ = g.binary(ExprOp::MAX, quarterDim, g.c(1.0));

                  const Expr py = g.unary(ExprOp::FLOOR, g.binary(ExprOp::DIV, p, w));
                  const Expr px = g.binary(ExprOp::SUB, p, g.binary(ExprOp::MUL, py, w));
                  const Expr pos = select(isWidth, px, py);

                  // Native: double freq = 1.0 / std::pow(temperature, (2.0 * i) / quarterDim).
                  const Expr temp = g.scalarParam(0);
                  const Expr expArg = g.binary(ExprOp::DIV, g.binary(ExprOp::MUL, g.c(2.0), iIdx), safeQ);
                  const Expr freq = g.binary(ExprOp::DIV, g.c(1.0), g.binary(ExprOp::POW, temp, expArg));
                  const Expr angle = g.binary(ExprOp::MUL, pos, freq);
                  const Expr rawTrig = select(isCos, g.unary(ExprOp::COS, angle), g.unary(ExprOp::SIN, angle));
                  const int32_t end = static_cast<int32_t>(g.nodes().size());
                  for (int32_t k = first; k < end; ++k) g.setNodePolicy(Expr(&g, k), DataType::DOUBLE, true);

                  const Expr delta = storageRound(rawTrig);
                  const Expr updated = g.binary(ExprOp::ADD, g.input(0), delta);
                  return select(active, updated, g.input(0));
                })
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_vlm_cross_attention)
  // vlm_ops.cpp:331-438: q [B, S, D], k [B, Skv, D], v [B, Skv, Dv]; iArgs numHeads (default 8; divides D and Dv),
  // isCausal (default 0); optional tArg 0 scale. The descriptor declares OP_TRAIT_ATTENTION. Sample two heads, S 2,
  // Skv 3, D = Dv = 8.
  {
    extern const RowGraph kVlmCrossAttentionGraph;
    extern const RowGraph kVlmCrossAttentionCausalGraph;
    extern const RowGraph kVlmCrossAttentionScaledGraph;
    extern const RowGraph kVlmCrossAttentionCausalScaledGraph;
    require(vlmBodylessRow("vlm_cross_attention", KernelCategory::FUSED_ATTENTION)
                .inputs(3)
                .iArgDefault("numHeads", 0, 2)
                .iArgDefault("isCausal", 1, 0)
                .sampleInputShapes({{1, 2, 8}, {1, 3, 8}, {1, 3, 8}})
                .composite(&kVlmCrossAttentionGraph)
                .compositeAlternatives({&kVlmCrossAttentionCausalGraph, &kVlmCrossAttentionScaledGraph,
                                        &kVlmCrossAttentionCausalScaledGraph})
                .notes("vlm_cross_attention: RowGraph family for non-causal/causal x default/explicit scale")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_vlm_image_preprocess)
  // vlm_ops.cpp:641-738: image rank 4, iArg 0 dataFormat (0 NCHW, default; 1 NHWC); tArgs meanR/G/B, stdR/G/B
  // (ImageNet defaults). Three channels: T(T(x - T(mean_c)) / T(std_c)); any other channel count declines cleanly to
  // native (averaged double mean/std branch).
  {
    KernelTypeSignature sig;
    sig.inputs = {KDT_FLOAT_TYPES};
    sig.output = KDT_FLOAT_TYPES;
    sig.outputRule = KernelOutputRule::SAME_AS_INPUT0;
    sig.compute = KernelComputeType::PROMOTED;
    sig.bodyDescribes = true;
    require(KernelSpecBuilder("vlm_image_preprocess")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .signature(sig)
                .alignments({KernelOperandAlignment::SAME_SHAPE})
                .iArgDefault("dataFormat", 0, 0)
                .scalar("meanR", 0, 0.485)
                .scalar("meanG", 1, 0.456)
                .scalar("meanB", 2, 0.406)
                .scalar("stdR", 3, 0.229)
                .scalar("stdG", 4, 0.224)
                .scalar("stdB", 5, 0.225)
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.size() != 1) return "vlm_image_preprocess: expected 1 input";
                  const std::vector<LongType>& in = call.inputShapes[0];
                  if (in.size() != 4) return "vlm_image_preprocess: input must be rank 4";
                  const LongType fmt = call.iArg(0, 0);
                  if (fmt != 0 && fmt != 1) return "vlm_image_preprocess: dataFormat must be 0 (NCHW) or 1 (NHWC)";
                  const LongType channels = fmt == 1 ? in[3] : in[1];
                  if (channels <= 0)
                    return "vlm_image_preprocess: channel extent must be positive";
                  const double sR = call.tArg(3, 0.229);
                  const double sG = call.tArg(4, 0.224);
                  const double sB = call.tArg(5, 0.225);
                  if (channels == 3) {
                    if (sR == 0.0 || sG == 0.0 || sB == 0.0)
                      return "vlm_image_preprocess: standard deviations must be non-zero";
                  } else {
                    const double stdAvg = (sR + sG + sB) / 3.0f;
                    if (stdAvg == 0.0)
                      return "vlm_image_preprocess: mean of standard deviations must be non-zero";
                  }
                  if (call.outputShape != in) return "vlm_image_preprocess: output must match input shape";
                  return "";
                })
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{1, 3, 2, 2}})
                .alternativeSampleCall(std::vector<std::vector<int64_t>>{{1, 2, 2, 3}}, {1})
                .alternativeSampleCall(std::vector<std::vector<int64_t>>{{1, 2, 2, 2}}, {0})
                .notes("vlm_image_preprocess: 3-channel RGB per-channel and non-3-channel averaged (x - mean) / std for NCHW and NHWC")
                .body([](ExprGraph& g) {
                  const auto idx = [&g](Expr node) {
                    g.setNodePolicy(node, DataType::INT64, false);
                    return node;
                  };
                  const Expr zeroI = idx(g.c(0.0));
                  const Expr oneI = idx(g.c(1.0));
                  const Expr threeI = idx(g.c(3.0));
                  const Expr isNhwc = idx(g.binary(ExprOp::CMP_EQ, idx(g.argParam(ExprArgSource::IARG, 0)), oneI));
                  const Expr cExtent = idx(select(isNhwc, idx(g.outputExtent(3)), idx(g.outputExtent(1))));
                  const Expr isRgb = idx(g.binary(ExprOp::CMP_EQ, cExtent, threeI));
                  const Expr c = idx(select(isNhwc, idx(g.outputCoord(3)), idx(g.outputCoord(1))));
                  const Expr isC0 = idx(g.binary(ExprOp::CMP_EQ, c, zeroI));
                  const Expr isC1 = idx(g.binary(ExprOp::CMP_EQ, c, oneI));
                  const Expr mR = g.scalarParam(0);
                  const Expr mG = g.scalarParam(1);
                  const Expr mB = g.scalarParam(2);
                  const Expr sR = g.scalarParam(3);
                  const Expr sG = g.scalarParam(4);
                  const Expr sB = g.scalarParam(5);
                  const Expr meanRgb = select(isC0, mR, select(isC1, mG, mB));
                  const Expr stdRgb = select(isC0, sR, select(isC1, sG, sB));
                  const Expr meanAvg = g.binary(ExprOp::DIV, g.binary(ExprOp::ADD, g.binary(ExprOp::ADD, mR, mG), mB), g.c(3.0));
                  const Expr stdAvg = g.binary(ExprOp::DIV, g.binary(ExprOp::ADD, g.binary(ExprOp::ADD, sR, sG), sB), g.c(3.0));
                  const Expr mean = select(isRgb, meanRgb, meanAvg);
                  const Expr stdv = select(isRgb, stdRgb, stdAvg);
                  const Expr centered = storageRound(g.binary(ExprOp::SUB, g.input(0), mean));
                  return g.binary(ExprOp::DIV, centered, stdv);
                })
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_vlm_multimodal_fusion)
  // vlm_ops.cpp:450-586: iArg 0 fusionType (default 0): 0 concat on axis 1 (both rank 3, batch and width equal), 1
  // broadcast add, 2 broadcast multiply (language broadcasting into vision). Sample the concat; the alternatives are
  // the add (same shapes) and the multiply (a width-broadcast language operand).
  {
    extern const RowGraph kVlmMultimodalConcatGraph;
    extern const RowGraph kVlmMultimodalAddGraph;
    extern const RowGraph kVlmMultimodalMulGraph;
    require(vlmBodylessRow("vlm_multimodal_fusion", KernelCategory::FUSED_LLM)
                .inputs(2)
                .iArgDefault("fusionType", 0, 0)
                .sampleInputShapes({{1, 3, 4}, {1, 2, 4}})
                .alternativeSampleCall({{1, 3, 4}, {1, 3, 4}}, {1})
                .alternativeSampleCall({{1, 3, 4}, {1, 1, 4}}, {2})
                .composite(&kVlmMultimodalConcatGraph)
                .compositeAlternatives({&kVlmMultimodalAddGraph, &kVlmMultimodalMulGraph})
                .notes("vlm_multimodal_fusion: RowGraph family for concat (0), broadcast add (1), and broadcast mul (2)")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_vlm_patch_embed)
  // vlm_ops.cpp:202-320: image [B, C, H, W] with H and W >= iArg 0 patchSize; iArgs stride (default patchSize),
  // includeCls (default 1, a zero CLS row first). Output [B, nPatchesH * nPatchesW + includeCls, C * P * P] in any
  // float dtype. Pure gather-or-zero position program, bit-exact against vlm_patch_embed_impl.
  {
    KernelTypeSignature sig;
    sig.inputs.assign(1, KDT_FLOAT_TYPES);
    sig.output = KDT_FLOAT_TYPES;
    sig.outputRule = KernelOutputRule::ANY_IN_MASK;
    sig.compute = KernelComputeType::OUTPUT;
    sig.bodyDescribes = true;
    require(KernelSpecBuilder("vlm_patch_embed")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .signature(sig)
                .alignments({KernelOperandAlignment::GATHERED})
                .iArgDefault("patchSize", 0, 2)
                .iArgDefault("stride", 1, 2)
                .iArgDefault("includeCls", 2, 1)
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.size() != 1)
                    return "vlm_patch_embed: expected 1 input";
                  const std::vector<LongType>& in = call.inputShapes[0];
                  if (in.size() != 4)
                    return "vlm_patch_embed: input must be rank 4 NCHW";
                  // Native defaults omitted patchSize/stride to 16/patchSize; require explicit stride when a
                  // caller overrides patchSize without naming stride so ARG_PARAM's static default never drifts.
                  if (call.numIArgs == 0)
                    return "vlm_patch_embed: omitted iArgs use native default patchSize=16";
                  if (call.numIArgs == 1 && call.iArg(0, 2) != 2)
                    return "vlm_patch_embed: omitted stride defaults to patchSize, pass explicit stride";
                  const LongType b = in[0], c = in[1], h = in[2], w = in[3];
                  if (b <= 0 || c <= 0 || h <= 0 || w <= 0)
                    return "vlm_patch_embed: input must be non-empty";
                  const LongType p = call.iArg(0, 2);
                  const LongType s = call.iArg(1, 2);
                  const bool incCls = call.iArg(2, 1) != 0;
                  if (p <= 0 || s <= 0 || h < p || w < p)
                    return "vlm_patch_embed: patchSize and stride must be positive and fit image";
                  const LongType nH = (h - p) / s + 1;
                  const LongType nW = (w - p) / s + 1;
                  const LongType nPatches = nH * nW + (incCls ? 1 : 0);
                  const std::vector<LongType> expected = {b, nPatches, c * p * p};
                  if (call.outputShape != expected)
                    return "vlm_patch_embed: output shape does not match [B, nPatches, C*P*P]";
                  return "";
                })
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{1, 3, 4, 4}})
                .alternativeSampleCall(std::vector<std::vector<int64_t>>{{1, 3, 4, 4}}, {2, 2, 0})
                .notes("vlm_patch_embed: strided NCHW patchify with optional zero CLS row")
                .body([](ExprGraph& g) {
                  const auto idx = [&g](Expr node) {
                    g.setNodePolicy(node, DataType::INT64, false);
                    return node;
                  };
                  const Expr zeroI = idx(g.c(0.0));
                  const Expr oneI = idx(g.c(1.0));
                  const Expr b = idx(g.outputCoord(0));
                  const Expr pOut = idx(g.outputCoord(1));
                  const Expr d = idx(g.outputCoord(2));
                  const Expr p = idx(g.argParam(ExprArgSource::IARG, 0));
                  const Expr s = idx(g.argParam(ExprArgSource::IARG, 1));
                  const Expr incClsArg = idx(g.argParam(ExprArgSource::IARG, 2));
                  const Expr w = idx(g.inputExtent(0, 3));
                  const Expr hasCls = idx(g.binary(ExprOp::CMP_NE, incClsArg, zeroI));
                  const Expr isRow0 = idx(g.binary(ExprOp::CMP_EQ, pOut, zeroI));
                  const Expr pLin = idx(select(hasCls, idx(g.binary(ExprOp::SUB, pOut, oneI)), pOut));
                  const Expr safeP = idx(select(hasCls, idx(select(isRow0, zeroI, pLin)), pLin));
                  const Expr numW = idx(g.binary(
                      ExprOp::ADD, idx(g.binary(ExprOp::DIV, idx(g.binary(ExprOp::SUB, w, p)), s)), oneI));
                  const Expr ph = idx(g.binary(ExprOp::DIV, safeP, numW));
                  const Expr pw = idx(g.binary(ExprOp::SUB, safeP, idx(g.binary(ExprOp::MUL, ph, numW))));
                  // d = (c * P + i) * P + j
                  const Expr rem = idx(g.binary(ExprOp::DIV, d, p));
                  const Expr j = idx(g.binary(ExprOp::SUB, d, idx(g.binary(ExprOp::MUL, rem, p))));
                  const Expr c = idx(g.binary(ExprOp::DIV, rem, p));
                  const Expr i = idx(g.binary(ExprOp::SUB, rem, idx(g.binary(ExprOp::MUL, c, p))));
                  const Expr inH = idx(g.binary(ExprOp::ADD, idx(g.binary(ExprOp::MUL, ph, s)), i));
                  const Expr inW = idx(g.binary(ExprOp::ADD, idx(g.binary(ExprOp::MUL, pw, s)), j));
                  const Expr gathered = g.inputGather(0, {b, c, inH, inW});
                  return select(hasCls, select(isRow0, g.c(0.0), gathered), gathered);
                })
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_vlm_vision_encode)
  // vlm_ops.cpp:50-115: last-axis layer norm of any rank >= 1 input, no gain or bias; optional tArg 0 eps (default
  // 1e-5, >= 0). Exact rank-free RowGraph: (x - mean) / sqrt(reduce_variance(biasCorrected=false) + eps).
  {
    extern const RowGraph kVlmVisionEncodeGraph;
    require(vlmBodylessRow("vlm_vision_encode", KernelCategory::FUSED_LLM)
                .inputs(1)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 3, 8}})
                .composite(&kVlmVisionEncodeGraph)
                .notes("vlm_vision_encode: rank-free RowGraph (reduce_mean + population reduce_variance + eps)")
                .registerSpec(&rowErr));
  }
#endif

  // Ops of this batch whose row has NO lane program (the body-less rows above, or no row at all), and the route each
  // takes. Update for the Wave 1D rows: the integer-argument leaf (ARG_PARAM) and the input-extent leaf
  // (INPUT_EXTENT) now exist. vlm_2d_position_encode is rowed above for the default temperature=10000.0 (via DOUBLE
  // constant folding); what still blocks custom non-default temperature (!= 10000.0) and averaged >3-channel
  // vlm_image_preprocess is that native reads their tArgs as unrounded doubles while SCALAR_PARAM rounds each to the
  // storage type first. timestep_embedding is rowed with its exact body above.
  //
  // a composition over primitives (ADR-0184 decision 3), never a new op-shaped
  // kind. A row is registered only when the central programs express the
  // native op exactly: a registerSpec() rejection is fatal (the builtin
  // registration throws, so catalog init fails for every op), hence neither a
  // known-failing nor an approximate row is ever written here.
  //   vlm_vision_encode (CUSTOM_OP_IMPL vlm_vision_encode in vlm_ops.cpp; it
  //     normalizes the LAST axis of any input of rank >= 1 and reads no image
  //     layout): waits on an authored NormProgram
  //     (mean pass, population-variance moments pass, (x - mean) / sqrt(var +
  //     eps), eps = tArg0 default 1e-5, no gain/bias). The op's descriptor
  //     declares OP_TRAIT_NORMALIZATION (with FULLY_WRITING), which a
  //     NORMALIZATION row needs.
  //   center_and_sharpen, center_and_sharpen_bp (nn/center_and_sharpen.cpp):
  //     row softmax of (x[b,d] - center[d]) / temperature (tArg0, default
  //     0.07). NormContract.cpp makes every authored parameter input-shaped,
  //     but center is a [D] vector (param() already has the per-axis kind) and
  //     temperature needs a scalar slot beyond `epsilon`; the _bp also needs a
  //     parameter-gradient output (dLdCenter). Route: a second scalar slot for
  //     the temperature (a scalar leaf, tArg0), and the _bp's gradient and
  //     dLdCenter as one multi-result node (ADR-0184 building block).
  //   two_way_cross_attention, two_way_cross_attention_bp (nn/
  //     two_way_cross_attention.cpp): two single-head SDPAs with the logits
  //     stored in T as T(double(x) * scale), scale = tArg0 else 1/sqrt_double
  //     (D); AttentionContract has only the online-softmax programs and one
  //     output per row. Route (ADR-0184 decision 3): the whole-tensor attention
  //     composition (ADR-0184 "ATTENTION on whole-tensor lanes"), not another
  //     AttentionContract program, with the extra outputs one multi-result node.
  //   vlm_cross_attention (CUSTOM_OP_IMPL vlm_cross_attention in vlm_ops.cpp):
  //     the packedHeads program has
  //     the shape of it but not the semantics -- native masks top-left with an
  //     additive -1e9 (j > i) and takes the scale as given, the contract
  //     right-aligns (the causal-alignment note in AttentionContract.h), excludes
  //     with -inf (attentionKeyExcludedGraph in AttentionStageHooks.cpp) and
  //     float-rounds the scale (the packedHeads / cacheWrite branch that sets
  //     Config::scale in AttentionContract.cpp). These differences are real
  //     semantics, so the op stays native.
  //   vision_encode_patches (nn/vision_encode_patches.cpp), vlm_patch_embed
  //     (vlm_patch_embed_impl in vlm_ops.cpp): NCHW patchify to [B, nPatches, C*p*p] in
  //     (c, i, j) order (+ stride and a zero CLS row; + an INT64 num_patches
  //     output). No layout or convolution expansion produces it (IM2COL is
  //     [B, C, kH, kW, oH, oW], WINDOW is NHWC window_partition) and a RowGraph
  //     im2col -> permute -> reshape cannot derive its reshape target. Route
  //     (ADR-0184 decision 3): the RESHAPE and PERMUTE tokens (the whole-tensor
  //     attention composition already lays out operands with them), the
  //     intermediate reshape targets being the open detail.
  //   extract_image_patches (images/extract_image_patches.cpp): NHWC TF patch
  //     gather with the SAME leading pad max(0, (out - 1) * s + kEff - in) / 2;
  //     IM2COL is NCHW-only.
  //   vlm_image_preprocess (CUSTOM_OP_IMPL vlm_image_preprocess in
  //     vlm_ops.cpp), vlm_2d_position_encode (vlm_2d_position_encode_impl in
  //     vlm_ops.cpp), draw_bounding_boxes (images/draw_bounding_boxes.cpp):
  //     need an axis extent as a KernelExpr leaf (channels == 3 branch, whose
  //     channel axis is axis 1 or 3 by iArg 0, the data format, 0 NCHW / 1
  //     NHWC; numPatches / quarter-dim, image height / width) and, for the position
  //     encoding, the integer-argument scalar leaf (height, width) -- an ADR-0184
  //     building block; draw_bounding_boxes also needs a loop with a
  //     data-dependent trip count over boxes (another building block) and an
  //     optional colors table. The two vlm_* ops also declare no category trait.
  //   vlm_multimodal_fusion (CUSTOM_OP_IMPL vlm_multimodal_fusion in
  //     vlm_ops.cpp): iArg0 selects one of three
  //     programs (concat on axis 1, broadcast add, broadcast multiply) and the
  //     op declares no category trait. Native narrows iArg0 to int before it
  //     checks it is 0..2, so an iArg0 of 2^32 + 1 is the add there. Route: an
  //     iArg-variant family (IArgVariants.h declareIArgVariants) over a
  //     registered row states the add (the row, under requiredIArg(0, 1)) and
  //     the multiply (the variant selected by iArg0 = 2) as ExprGraph MAP
  //     bodies, matching iArg0 at 64 bits so a wrapped value declines; the
  //     concat is a data-movement program, not a MAP body, so iArg0 = 0 stays
  //     native's. The op states no category trait for a MAP row to take, so
  //     its row above is body-less.

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
