/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch QT: quantization ops (ADR-0184). See KernelSpecBatchRows.h.
//
// A quantized block format is a bit layout, so its decode is a COMPOSITION over the raw-bit primitives every lane maps
// (INPUT_GATHER byte reads at computed offsets, BIT_AND / BIT_OR / BIT_XOR, SHL / SHR, CONVERT, BITCAST, SELECT and the
// central FP8 rules), declared once in BlockDecodeCompositions.cpp from GgmlBlockDecodeTemplates.h's single definition
// -- the template native's ggml_dequantize and ggml_qmatmul instantiate over ScalarAccess. The format is an integer
// argument of the call and an integer argument is never a runtime-bound body input (KernelSpec::requiredIArgs), so a
// row cannot hold one static body for all formats: the families below (IArgVariants.h) select, from the call's own
// integer arguments, the one body that format composes, and the central MAP dispatcher walks it like any other row.
// No lane holds a per-format loop and no op name selects a decode.
//
// Rows delivered (each variant bit-exact to native by construction; the native line is the equation it states):
//   ggml_dequantize  (registered in KernelSpecOpTable.cpp; helpers/cpu/ggml_dequantize.cpp:13-55, the template
//     GgmlBlockDecodeTemplates.h ggml::decode): all 23 formats quantType 0..22 (Q4_0 .. IQ4_XS and the K-quants).
//     Element e of the output reads block e / blockElements at byte offset block * blockBytes and decodes in-block
//     index e % blockElements; the FLOAT32 decode narrows once to the output storage, as native's
//     static_cast<T>(static_cast<float>(decode)). Every IQ codebook byte is the ONE table of GgmlCodebooks.h, read
//     through ggml::gridByte when the body is built.
//   fp8_dequantize   (generic/nn/fp8_dequantize.cpp:49-71; helpers/cpu/per_token_quant.cpp perTokenDequantFp8Cpu_ and
//     ptqScaleStride, repeated by helpers/cuda/per_token_quant.cu; helpers/per_token_quant.h dequantizeFp8<float>): iArg 1 =
//     E4M3 / E5M2. decode(code) * scale, one FLOAT32 product (reproducible::multiply<float>), with
//     ConversionCompositions.h's composeFp8BitsToFloat as the decode. Native takes the codes at rank 2 only (a REQUIRE:
//     [numTokens, hiddenDim], SAME_SHAPE with the output) and the scales in BOTH its forms, one placement for each
//     (PER_ROW): one scale per row -- a vector of any layout, whose one axis longer than 1 native reads through its
//     stride, i.e. the scales' C-order element `row` -- or ONE scale for every row ([1], and a rank-0 or all-unit array
//     of one element as well). fp8DequantizeExtent holds what the placement alone does not: T scales that are not a
//     vector (two axes longer than 1) are native's to THROW and decline.
//   kv_cache_dequantize (generic/nn/llm_ops.cpp:1664-1716, traits :1747-1755; helpers/cpu/kv_cache_quantize.cpp kvCacheDequantizeInt8Cpu_
//     :123, kvCacheDequantizeInt4Cpu_ :236, kvCacheDequantizeFp8Cpu_ :343; helpers/kv_cache_quantize.h:183-205
//     kvUnpackInt4 / kvDequantizeInt4): iArg 0 = KVQuantFormat INT8 / FP8_E4M3 / FP8_E5M2 / INT4.
//     AccT(code) * AccT(scale[row]) formed in
//     AccT = AggregateType<T> (KernelComputeType::OUTPUT_AGGREGATE) and narrowed once; INT8 sign-extends the byte as
//     native's int8_t read does, FP8 decodes it through the central rules, INT4 reads the packed nibble pair of the ONE
//     compact layout (ceil(rowLen / 2) bytes per row; element 2j low, 2j + 1 high, each code + 8) through INPUT_GATHER at
//     the byte's position in the codes' C-order stream (GATHERED_FLAT). Every rank >= 1, as native takes it: the rows run
//     along the output's last axis, a row being one C-order enumerated index of every other axis (a rank-1 output is one
//     row), the codes keep the output's rank and leading dimensions (SAME_SHAPE for INT8 / FP8, the packed row width for
//     INT4), and the scale is the C-order element `row` of a scales array of any rank and layout (PER_ROW; native
//     REQUIREs exactly one scale per row, which kvCacheDequantizeExtent holds). The row-inline form (scales == nullptr)
//     is not a row of this op's ABI.
//   quantize_q4_0 / quantize_q8_0 (generic/nn/ggml_quantize_ops.cpp:40-82; helpers/cpu/ggml_quantize.cpp:49-104): the
//     quantize direction, the flat UINT8 block stream native writes (2-byte FLOAT16 scale, then 16 packed nibbles for Q4_0
//     / 32 int8 codes for Q8_0). Each byte is one SELECT over the block offset; the scale folds the block's 32 elements in
//     native's order and with native's comparisons (Q4_0 strict `>` on the signed value, first largest wins, d = max /
//     -8; Q8_0 std::max on |x|, d = amax / 127), the scale reaches its two header bytes through a FLOAT32 -> FLOAT16 CONVERT
//     (round to nearest even, as native's `float16 h = d`) and a 16-bit BITCAST, and the codes are native's rounding and
//     saturation: Q4_0 trunc(x * id + 8.5) clamped to [0, 15], Q8_0 lround (half away from zero, ROUND) clamped to
//     [-128, 127]. Every product / sum is its own separately rounded node, native's own contract (the native build is
//     -ffp-contract=off, CompilerOptimizations.cmake). Input is read as FLOAT32 first (native's cast), one gather
//     coordinate per element: the element's position in the input's logical C-order stream (KernelOperandAlignment::
//     GATHERED_FLAT), and the dispatcher restates each leaf over the input's own axes (RowDispatchSelect.cpp's
//     resolveFlatGathers). Native quantizes that same stream whatever the input's layout or dtype (a non-FLOAT32
//     input is converted straight into a dense C-order FLOAT32 array, and a FLOAT32 input whose buffer is not dense in
//     C order is read through one dense C-order copy), so the row declares the read LOGICAL_STREAM
//     (KernelSpec::operandReads) and every layout is placed. The ggml_qmatmul families' dequantize-into-GEMM graphs
//     live in RowGraph.cpp (kGgmlQmatmul*Graph), not here: they compose registered rows, not a body.
//
// A call outside what a variant states (an unnamed format, an fp8_dequantize output that is not rank 2, scales that are
// neither one value per row nor (fp8_dequantize) one for every row, or not a vector where native reads them as one, a
// UINT8 INT8-format, a packed buffer shorter than the output's blocks, an element count that is not a
// multiple of 32 -- the extent native REQUIREs of a gathered operand, which no placement rule states and the variant
// declares through KernelSpec::operandExtent ...) names no variant or declines in alignKernelExprOperands with a named reason, and native runs it exactly
// as before.
//
// Four ops whose rows declare no program. fp8_quantize, fp8_matmul, smooth_quant and awq_matmul register body-less
// FUSED_LLM rows (no body and no variant), so native runs each exactly as before; why each keeps a row at all is the
// "Body-less rows" paragraph below. Each entry was read against the op's body, its helpers, DECLARE_TYPES and
// DECLARE_SHAPE_FN, and names the ADR-0184 "Building blocks" its program would be a composition of (decision 3: a
// primitive every lowering lane implements, never an op-shaped kind, contract arm or describer) -- the reason the row
// has no program yet. The key lists those blocks of that section that these four ops are checked against (the
// section's other blocks -- the nested compiled plan as a loop body and the LOG10/LOG2 leaves -- are not needed by any
// of them):
//   D1 integer-argument scalar leaf   D2 multi-result node   D3 RowGraph LOOP   D4 store at a computed index
//   D5 loop with a data-dependent trip count   D6 keyed fold   D7 output-extent leaf
// A block an entry does not list is not needed by its program.
//   fp8_quantize -- D1, D2, D6, D7 (generic/nn/fp8_quantize.cpp; helpers/per_token_quant.h perTokenQuantFp8
//     and perTokenGroupQuant). Floating [T, H] in; codes INT8 [T, H] (the FP8 bytes) and scales FLOAT32 [T]
//     (mode 0 and 1 run one program) or [T, ceil(H / groupSize)] (mode 2) out; iArgs mode, groupSize (default
//     128), fp8Format (0 E4M3, 1 E5M2). Per row, or per group in mode 2: absMax is abs_max_fold.h's NaN-first
//     fold (reduce::AMax's order: the first NaN wins with its payload, identity 0; user ruling 2026-11-26); scale = fp8ScaleFromAbsMax (absMax / FP8_MAX, 1 when that quotient is 0); code =
//     sd_saturate to the FP8 type of x / scale (quantizeFp8).
//     D2  two results of different dtype and shape from one fold: KernelOutputSpec states outputs shaped and
//         typed like an input, which neither is, and a RowGraphNode holds one result (resolveRowCallShape
//         declines more).
//     D7  mode 2's per-group fold length is a SHAPE extent (hiddenDim, min(groupSize, hiddenDim - group *
//         groupSize), per_token_quant.cpp) that the fold reads as a value -- the ADR-0184 output-extent leaf,
//         not ADR-0168 §6's data-dependent trip count (that one is runtime loop pivoting, e.g. LA/NMS).
//     D6  mode 2 keys the fold by group = column / groupSize, the last group partial.
//     D1  groupSize is open-ended, so no body per value: the leaf reads it. mode and fp8Format are closed sets
//         that could name a body through IArgVariants, as fp8_dequantize's fp8Format does, once D2's
//         multi-result node is a body a variant can carry (a variant resolves an ExprGraph MAP body only).
//     The FP8 encode is no block: composeFloatToFp8Bits expands in a body as the decode does. Native's
//     sd_saturate is satfinite (+-inf becomes +-FP8_MAX) where that composition maps +-inf as the float8
//     conversion does, so the encode follows a clamp to +-FP8_MAX. NaN encode parity (sign, payload) between
//     the composition and from_float_satfinite is unchecked.
//   fp8_matmul -- none of D1..D6 (generic/nn/fp8_matmul.cpp; helpers/impl/scaled_gemm.cpp scaledGemm). Rank-2 A
//     and B (transposed by the boolean iArgs 0 and 1, which the GEMM node's transpose slots take through
//     ArgBinding::parentIArgAsBool as RowGraph.cpp's matmul family does: the row is a RowGraph, and an
//     IArgVariants body is an ExprGraph MAP body, so there is no body per value) keep their own
//     storage (FP8, a wider float, an integer or bool) and convert into AccT = AggregateType<output> through
//     NDArray::assign; C = (A @ B) * scaleA * scaleB + bias, each step rounded in AccT in that order, then one
//     narrowing. scaleA is one value or one per row (1 or m), scaleB one value or one per column (1 or n), the
//     bias [n]. The output dtype is D_ARG(0) when given, else scaleA's (DECLARE_SHAPE_FN). The limits under the
//     blocks are the row model's: ArgBinding's kinds (LITERAL, PARENT_IARG, PARENT_TARG, PARENT_BARG, SHAPE)
//     and RowGraphNode's iArgs / tArgs / bArgs carry no dtype, so a node takes neither a D-arg nor the output's
//     dtype for AccT; and the bias (input 4) is absent by arity or by an empty array, while a RowGraph has no
//     optional nodes and describeRowGraphNodes admits a slot only when it wires exactly realInputs inputs (a
//     zero bias is not an absent one: -0.0 + 0.0 is +0.0).
//   smooth_quant -- none of D1..D6 (generic/nn/smooth_quant.cpp; helpers/impl/scaled_gemm.cpp smoothActivation
//     and smoothQuantGemm; helpers/symmetric_quant.h symmetricQuantize). One result and no amax: the activation
//     scale is an operand. The program follows the input count. 2 inputs: x / smoothScale over the last axis in
//     AccT = AggregateType<output>, narrowed once. 5 or 6 inputs (x, W, smoothScale, actScale, weightScale,
//     bias): c = smoothScale * actScale; q = snap(clamp(x / c, +-qmax)) on the grid of W's own dtype (qmax =
//     DataTypeUtils::max of it; c == 0 gives 0; an integer W rounds ties-to-even and maps NaN to 0, a floating
//     W rounds in the storage conversion); act = AccT(q) * actScale; then scaledGemm: the contraction in AccT,
//     * weightScale, + bias, one narrowing. transposeWeight (iArg 0) is a boolean the GEMM node's transpose
//     slot takes through ArgBinding::parentIArgAsBool, as fp8_matmul's does (no IArgVariants body: the row is a
//     RowGraph). The limits of fp8_matmul apply under the blocks: the bias (input 5) is optional and the
//     intermediates are AccT.
//   awq_matmul -- D1 (generic/nn/awq_matmul.cpp; helpers/weight_dequant.h awqDequantize, awqIsWordPacked and
//     awqWordNibble). Y = X @ W + bias, W [K, N] dequantized per element as (code - zero) * scale in AccT =
//     AggregateType<output>, so each weight rounds once, then X @ W through scaledGemm with the bias and one
//     narrowing. scales are [ceil(K / groupSize), N]; zeros are floating of the scales' shape (any floating
//     type, converted to the scales' type) or absent, the zero point then the middle of the code range,
//     1 << (numBits - 1). The codes take one of two layouts, chosen by the packed dtype: one-byte codes
//     [ceil(K * numBits / 8), N] packed along K (code j of byte (c, n) is row c * (8 / numBits) + j, in bits
//     [j * numBits, (j + 1) * numBits)), or INT32 / UINT32 AutoAWQ words [K, N / 8] (numBits 4), eight channels
//     to a word in nibble ((j & 1) << 2) | (j >> 1) (awqWordNibble), with zeros then optionally words
//     [groups, N / 8] of the same order.
//     D1  groupSize (iArg 0, default 128) is open-ended, so no body per value: the leaf reads it, with numBits
//         (iArg 1, default 4, a closed set {1, 2, 4, 8} that could instead name a body): group = k / groupSize,
//         slot = k % (8 / numBits), shift = slot * numBits, mask = (1 << numBits) - 1.
//     No D2..D6: each weight is its own gathers at computed coordinates and two operations, and the contraction
//     is the existing matmul row. The limits of fp8_matmul apply under the blocks: the weight is an AccT
//     intermediate, inputs 3 (zeros) and 4 (bias) are absent by arity or by an empty array, and the layout
//     follows operand dtypes (packed, zeros), which IArgVariants cannot select on (it reads iArgs alone).
//
// Body-less rows. The four ops above and fused_norm_quantize, kv_cache_quantize, modelopt_fp8_linear and
// modelopt_nvfp4_linear register a body-less FUSED_LLM row, so native still runs each exactly as before (no program:
// the dispatch says the row declares no primitive program). They keep a row because consumers require one: every
// declarable op needs a KernelSpec row to be constructed and swept at all (NativeDeclarableDtypeSweepTest's
// NO_KERNELSPEC_ROW is a failure, never a skip), and kv_cache_quantize and both modelopt linears are decode-critical
// members (DecodeCriticalOps.cpp), for which NO_ROW is an open gap, never a design choice (DecodeCriticalOps.h).
// FUSED_LLM, not an op-local NORMALIZATION (fused_norm_quantize) or MATMUL (the modelopt linears) category:
// kernelCategoryTrait(FUSED_LLM) is 0, so the row states nothing the descriptor does not, and a NORMALIZATION or
// MATMUL row without its expansion would read as a fusable norm or contraction member (ggml_qmatmul's reason,
// KernelSpecOpTable.cpp). The operands of a fixed type (the codes' FLOAT8 / UINT8 storage, the FLOAT32 and FLOAT8
// scales) take it from the op's descriptor, awq_matmul's one-byte codes are a literal (its descriptor admits every
// integer, and INT32 selects the AutoAWQ word layout), and every scale samples a positive value (modelOptScaleChecked
// traps on any other; a zero smoothing scale divides by zero). The four ops not described above:
//   fused_norm_quantize (generic/nn/fused_norm_quantize.cpp:105-186): input [..., H], gamma [H], optional beta [H];
//     iArg normType 0 RMSNorm / 1 LayerNorm; codes of the input's shape in D_ARG(0)'s type (INT8 default) and
//     per-row scales. Its program is RowGraph.cpp's eight fused_norm_quantize graphs (ADR-0184 Q2 graph 3:
//     normType x beta x integer or floating grid), the row's composite and alternatives; an empty input or beta and
//     a code type whose bound the accumulator does not hold exactly run natively.
//   kv_cache_quantize (generic/nn/llm_ops.cpp:1533-1657): input [..., rowLen], iArg 0 KVQuantFormat, iArg 1 the
//     row-inline layout; INT8 codes and FLOAT32 per-row scales. Its program is RowGraph.cpp's kv_cache_quantize
//     graphs, one per format (INT4 by row-length parity); the row-inline layout is not admitted (ADR-0184 D4).
//   fp8_quantize's per-token modes run RowGraph.cpp's two fp8_quantize graphs (E4M3, E5M2); mode 2 is not admitted
//     (ADR-0184 D6 + D7).
//   modelopt_fp8_linear (generic/nn/modelopt_fp8_linear.cpp:29-60): X [..., K], W [N, K] FLOAT8 E4M3, rank-0
//     FLOAT32 weight and input scales, iArg floatOutput; Y = X_fq @ (W * ws). A program is a dequantize-into-GEMM
//     RowGraph (fp8_matmul's limits apply).
//   modelopt_nvfp4_linear (generic/nn/modelopt_nvfp4_linear.cpp:29-63): X [..., K], W [N, K / 2] UINT8 packed E2M1
//     codes, block scales [N, K / 16] FLOAT8 E4M3, a rank-0 FLOAT32 global scale, iArg floatOutput. A program is a
//     dequantize-into-GEMM RowGraph over the nibble decode (fp8_matmul's limits apply).

#include <graph/kernelspec/BlockDecodeCompositions.h>
#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <ops/declarable/OpDescriptor.h>
#include <ops/declarable/helpers/ggml_dequantize.h>  // GgmlQuantType: the row parameter of the quantize families
#include <system/op_boilerplate.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// The one KernelTypeSignature every dequantizing variant states: integer code bytes (and a FLOAT32 scale where the
// format has one) into an independently typed float output.
KernelTypeSignature dequantizeSignature(std::vector<uint32_t> inputs, KernelComputeType compute, uint32_t indexInputs,
                                        const char* note) {
  KernelTypeSignature signature;
  signature.inputs = std::move(inputs);
  signature.sameInputTypes = signature.inputs.size() == 1;
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = compute;
  signature.indexInputs = indexInputs;
  signature.bodyDescribes = true;
  signature.note = note;
  return signature;
}

// ── ggml_dequantize ────────────────────────────────────────────────────────────────────────────────────────────────

// CUSTOM_OP_IMPL(ggml_dequantize): quantType = iArg 0 in 0..22; its shape function needs at least three integer
// arguments (quantType, outputDtype, 1+ output extents), so a call with fewer is native's to reject.
int64_t selectGgmlDequantize(const LongType* iArgs, int numIArgs, int64_t /*rowParam*/) {
  if (iArgs == nullptr || numIArgs < 3) return -1;
  const LongType format = iArgs[0];
  return format >= 0 && format <= 22 && ggmlBlockDecodeSupported(static_cast<int>(format)) ? format : -1;
}

// The extent native's dequantize REQUIREs of the packed bytes (helpers/cpu/ggml_dequantize.cpp:47-51): a buffer holding
// at least the whole blocks the output's elements need, else "truncated packed block buffer". The body reads the bytes
// at computed offsets and states no such bound, so a call short of them declines and native raises it. The selected
// format is iArg 0 (requiredIArgs, checked first); a buffer longer than the blocks needed is native's too (it reads the
// prefix).
std::string ggmlDequantizeExtent(const OperandExtentCall& call) {
  if (call.inputShapes.empty()) return "ggml_dequantize: the packed bytes (input 0) are not wired";
  const int format = static_cast<int>(call.iArg(0, -1));
  const int64_t elements = call.outputLength();
  const int64_t needed = ggmlDequantizeMinPackedBytes(format, elements);
  if (needed < 0)
    return "ggml_dequantize: no packed length covers " + std::to_string(elements) + " elements of format " +
           std::to_string(format);
  const int64_t held = call.inputLength(0);
  if (held < needed)
    return "ggml_dequantize: the packed buffer holds " + std::to_string(held) + " bytes, native REQUIREs at least " +
           std::to_string(needed) + " (the whole blocks of " + std::to_string(elements) + " elements of format " +
           std::to_string(format) + ")";
  return "";
}

void buildGgmlDequantize(const KernelSpec& /*base*/, int64_t selector, int64_t /*rowParam*/, KernelSpec* variant) {
  variant->body = ggmlDequantizeBody(static_cast<int>(selector));
  variant->hasBody = true;
  variant->numInputs = 1;
  // The packed bytes are read only through the body's INPUT_GATHER leaves at computed byte offsets.
  variant->alignments = {KernelOperandAlignment::GATHERED};
  variant->requiredIArgs = {{0, selector}};
  variant->operandExtent = &ggmlDequantizeExtent;
  variant->signatures = {dequantizeSignature(
      {KDT_I8 | KDT_U8}, KernelComputeType::OUTPUT_AGGREGATE, 0,
      "ggml_dequantize: block decode composed from raw-bit primitives, FLOAT32, narrowed once to the output")};
}

// ── fp8_dequantize ─────────────────────────────────────────────────────────────────────────────────────────────────

// fp8Format = iArg 1 (default E4M3 = 0): 0 E4M3, 1 E5M2; any other value is native's REQUIRE to reject.
int64_t selectFp8Dequantize(const LongType* iArgs, int numIArgs, int64_t /*rowParam*/) {
  const LongType format = iArgs != nullptr && numIArgs > 1 ? iArgs[1] : 0;
  return format == 0 || format == 1 ? format : -1;
}

// The size relations native's fp8_dequantize REQUIREs of its operands (generic/nn/fp8_dequantize.cpp:58-66; the helper
// repeats them in ptqScaleStride, helpers/cpu/per_token_quant.cpp and its CUDA twin):
//   - the codes are rank 2, [numTokens, hiddenDim] -- the only rank native takes;
//   - the scales hold ONE scale for every row (one element, of any rank: [1], [1, 1], a rank-0 scalar) or one per row
//     (numTokens elements); the per-row form is read through the stride of the ONE axis of the scales longer than 1
//     (a [n] vector, or a [n, 1] / [1, n] one, of any order or slicing), so numTokens scales of two such axes are
//     native's to THROW, "the scales must be a vector".
// PER_ROW places both forms, but it would place any array of numTokens elements as well, which is the one call native
// rejects here, so the rule states it.
std::string fp8DequantizeExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() < 2)
    return "fp8_dequantize: the codes (input 0) and the scales (input 1) are not both wired";
  const std::vector<LongType>& codes = call.inputShapes[0];
  if (codes.size() != 2)
    return "fp8_dequantize: the quantized input must be rank 2 [numTokens, hiddenDim], got rank " +
           std::to_string(codes.size());
  const LongType scaleCount = call.inputLength(1);
  if (scaleCount == 1) return "";
  if (scaleCount != codes[0])
    return "fp8_dequantize: the scales hold " + std::to_string(scaleCount) + " values, native REQUIREs one or one per row (" +
           std::to_string(codes[0]) + ")";
  size_t longAxes = 0;
  for (LongType extent : call.inputShapes[1])
    if (extent != 1) ++longAxes;
  if (longAxes != 1)
    return "fp8_dequantize: the scales of " + std::to_string(codes[0]) +
           " rows are not a vector (native reads them through the one axis longer than 1, and this array has " +
           std::to_string(longAxes) + ")";
  return "";
}

void buildFp8Dequantize(const KernelSpec& /*base*/, int64_t selector, int64_t /*rowParam*/, KernelSpec* variant) {
  variant->body = fp8DequantizeBody(selector == 0);
  variant->hasBody = true;
  variant->numInputs = 2;
  // codes [T, H] at the index space; scales one per row (the per-token form) or one value for every row (native's
  // single-scale form), placed by PER_ROW. Native takes rank 2 only (its REQUIRE), so the output's rank is stated.
  variant->alignments = {KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::PER_ROW};
  variant->requiredOutputRank = 2;
  variant->requiredIArgs = {{1, selector}};
  variant->operandExtent = &fp8DequantizeExtent;
  // Input 0 is an integer code, never a float operand the compute type is chosen from: the product is FLOAT32 whatever
  // the output's storage (dequantizeFp8<float>).
  variant->signatures = {dequantizeSignature({KDT_I8, KDT_F32}, KernelComputeType::PROMOTED, 1u << 0,
                                             "fp8_dequantize: decode(code) * scale, one FLOAT32 product")};
}

// ── kv_cache_dequantize ────────────────────────────────────────────────────────────────────────────────────────────

// quantFormat = iArg 0 (KVQuantFormat 0..3); native REQUIREs one of them.
int64_t selectKvCacheDequantize(const LongType* iArgs, int numIArgs, int64_t /*rowParam*/) {
  if (iArgs == nullptr || numIArgs < 1) return -1;
  const LongType format = iArgs[0];
  return format >= 0 && format <= 3 && kvCacheDequantizeFormatSupported(static_cast<int>(format)) ? format : -1;
}

// KVQuantFormat::INT4 (helpers/kv_cache_quantize.h): the one format whose codes are packed two to a byte.
constexpr int64_t kKvQuantFormatInt4 = 3;

// The extent native's kv_cache_dequantize REQUIREs of its operands (generic/nn/llm_ops.cpp CUSTOM_OP_IMPL, and
// helpers::kvValidateDequantizeShapes), for an output of ANY rank. No placement rule states it for an INT4 code stream
// (read at computed positions), and PER_ROW admits a one-value scale operand that native accepts for no row count but one:
//   - an output of rank >= 1 whose rows run along its last axis, the codes of its rank and of its leading dimensions;
//   - a rowLen the caller states (iArg 1) that is the output's own;
//   - codes as wide as the format's row (helpers::kvRowCodeBytes): rowLen bytes for INT8 and both FP8 formats,
//     ceil(rowLen / 2) packed bytes for INT4;
//   - rowLen > 0 whenever a row exists, and exactly one scale per row -- numRows, the product of every extent but the
//     last (one for a rank-1 output) -- in a scales array of any rank and layout, which native reads as its C-order
//     element `row` through its own strides (kvRowScaleOffset).
// An output row of no element is declined as well: the INT4 body divides the flat position by the row length, and native
// returns that empty result untouched.
std::string kvCacheDequantizeExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() < 2)
    return "kv_cache_dequantize: the codes (input 0) and the scales (input 1) are not both wired";
  const std::vector<LongType>& codes = call.inputShapes[0];
  const std::vector<LongType>& output = call.outputShape;
  if (output.empty()) return "kv_cache_dequantize: the output must have rank >= 1";
  if (codes.size() != output.size())
    return "kv_cache_dequantize: the quantized input rank " + std::to_string(codes.size()) +
           " must equal the output rank " + std::to_string(output.size());
  LongType rows = 1;
  for (size_t axis = 0; axis + 1 < output.size(); ++axis) {
    if (codes[axis] != output[axis])
      return "kv_cache_dequantize: quantized input dimension " + std::to_string(axis) + " is " +
             std::to_string(codes[axis]) + ", the output's is " + std::to_string(output[axis]);
    rows *= output[axis];
  }
  const LongType rowLen = output.back();
  const LongType statedRowLen = call.iArg(1, rowLen);
  if (call.numIArgs > 1 && statedRowLen != rowLen)
    return "kv_cache_dequantize: rowLen (iArg 1) is " + std::to_string(statedRowLen) + ", but the output's rows are " +
           std::to_string(rowLen) + " elements";
  const LongType codeBytes = call.iArg(0, -1) == kKvQuantFormatInt4 ? (rowLen + 1) / 2 : rowLen;
  if (codes.back() != codeBytes)
    return "kv_cache_dequantize: quantized rows are " + std::to_string(codes.back()) +
           " bytes wide, but an output row of " + std::to_string(rowLen) + " elements is " + std::to_string(codeBytes) +
           " bytes for this format";
  if (rowLen <= 0)
    return "kv_cache_dequantize: an output row of " + std::to_string(rowLen) + " elements has nothing to decode";
  if (call.inputLength(1) != rows)
    return "kv_cache_dequantize: the scales hold " + std::to_string(call.inputLength(1)) +
           " values, native REQUIREs one per row (" + std::to_string(rows) + ")";
  return "";
}

void buildKvCacheDequantize(const KernelSpec& /*base*/, int64_t selector, int64_t /*rowParam*/, KernelSpec* variant) {
  variant->body = kvCacheDequantizeBody(static_cast<int>(selector));
  variant->hasBody = true;
  variant->numInputs = 2;
  const bool packed = selector == kKvQuantFormatInt4;
  // Rows run along the output's last axis whatever its rank, as native's kvCacheDequantize takes them. INT8 / FP8: one
  // code per output element, read at the element's own position. INT4: two elements per byte, read only through
  // INPUT_GATHER at ONE coordinate, the byte's position in the codes' C-order stream (GATHERED_FLAT: the dispatcher
  // restates it over the codes' own axes). The scale is the C-order element `row` of the scales array, whatever its rank
  // (PER_ROW). The body states no output rank of its own; kvCacheDequantizeExtent holds the size relations native
  // REQUIREs, including the one scale per row that PER_ROW alone would also admit as a single value for every row.
  variant->alignments = {packed ? KernelOperandAlignment::GATHERED_FLAT : KernelOperandAlignment::SAME_SHAPE,
                         KernelOperandAlignment::PER_ROW};
  // Native reads the INT4 codes through their own shape and strides (kvRows' TAD offsets and the row stride), never as a
  // raw buffer: the stream the body names positions in is the codes' logical C-order stream, so every layout qualifies.
  if (packed)
    variant->operandReads = {KernelOperandRead{KernelOperandReadMode::LOGICAL_STREAM}, KernelOperandRead{}};
  variant->requiredIArgs = {{0, selector}};
  variant->operandExtent = &kvCacheDequantizeExtent;
  variant->signatures = {dequantizeSignature({KDT_I8 | KDT_U8, KDT_F32}, KernelComputeType::OUTPUT_AGGREGATE, 0,
                                             "kv_cache_dequantize: AccT(code) * AccT(scale), AccT = AggregateType<output>")};
}

// ── quantize_q4_0 / quantize_q8_0 ──────────────────────────────────────────────────────────────────────────────────────

// ggml_quantize_ops.cpp:60-79: a float tensor (element count a multiple of 32) into the flat UINT8 block stream. The op has
// no integer argument, so there is nothing in a call to select on: the family has no select (its one variant is 0), and
// the GGML quant type helpers::ggmlQuantize takes is the row parameter each row is declared with (GGML_QUANT_Q4_0 on
// quantize_q4_0, GGML_QUANT_Q8_0 on quantize_q8_0), which buildQuantize reads. No function here returns a format for a
// row and nothing branches on a row's name.

// ggml_quantize_ops.cpp:41-43: native REQUIREs the input's element count to be a multiple of the 32-element block and
// raises "element count must be a multiple of 32" otherwise. The body reads each block's 32 elements at computed
// positions and states no such bound, so a call that is not whole blocks declines and native raises it.
std::string quantizeExtent(const OperandExtentCall& call) {
  if (call.inputShapes.empty()) return "quantize: the float input (input 0) is not wired";
  const int64_t count = call.inputLength(0);
  if (count % kGgmlQuantizeBlockElements != 0)
    return "quantize: the element count " + std::to_string(count) + " is not a multiple of " +
           std::to_string(kGgmlQuantizeBlockElements);
  return "";
}

void buildQuantize(const KernelSpec& base, int64_t /*selector*/, int64_t quantType, KernelSpec* variant) {
  variant->body = ggmlQuantizeBody(static_cast<int>(quantType));
  variant->hasBody = true;
  variant->numInputs = 1;
  // The float elements are read only through the body's INPUT_GATHER leaves, 32 per block at computed positions; each
  // gather names ONE coordinate, the element's position in the input's logical C-order stream (GATHERED_FLAT: the
  // dispatcher restates it over the input's own axes). Native quantizes exactly that stream whatever the input's rank,
  // layout or dtype: quantizeImpl converts a non-FLOAT32 input straight into a dense C-order FLOAT32 array
  // (ggml_quantize_ops.cpp), and helpers::ggmlQuantize reads a FLOAT32 input through its own buffer only when that is
  // dense in C order, else through one dense C-order copy (helpers/{cpu,cuda}/ggml_quantize). So the operand read is
  // LOGICAL_STREAM, as kv_cache_dequantize's INT4 codes are, and a stepped, offset, permuted or F-order input is placed.
  // The output needs no rank of its own: the body addresses it by its flat position (POSITION_WORD), and native's shape
  // function always gives the rank-1 byte stream.
  variant->alignments = {KernelOperandAlignment::GATHERED_FLAT};
  variant->operandReads = {KernelOperandRead{KernelOperandReadMode::LOGICAL_STREAM}};
  variant->operandExtent = &quantizeExtent;
  KernelTypeSignature signature;
  signature.inputs = {KDT_FLOAT_TYPES};
  signature.sameInputTypes = true;
  signature.output = KDT_U8;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::NATIVE_FLOAT;
  signature.bodyDescribes = true;
  signature.note = base.name + ": block scale, then the quantized codes, FLOAT32 steps";
  variant->signatures = {signature};
}

// 32 deterministic values on a 1/8 grid in [-4, 4] (every (i * 7 + 5) % 65 is distinct), so a block holds both signs, one
// largest magnitude and quotients that are not integers.
std::vector<double> sampleBlockValues() {
  std::vector<double> values;
  for (int i = 0; i < 32; ++i) values.push_back(static_cast<double>(((i * 7 + 5) % 65) - 32) / 8.0);
  return values;
}

// `count` deterministic code bytes in [-127, 127], so a sample exercises both signs and every nibble value.
std::vector<int64_t> sampleCodes(int count) {
  std::vector<int64_t> codes;
  for (int i = 0; i < count; ++i) codes.push_back(((i * 37 + 11) % 255) - 127);
  return codes;
}

}  // namespace

bool registerQTRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_ggml_dequantize)
  // The row itself is KernelSpecOpTable.cpp's (DATA_MOVEMENT, body-less); only its per-format programs are declared here.
  require(declareIArgVariants("ggml_dequantize", IArgVariantFamily{&selectGgmlDequantize, &buildGgmlDequantize}, 0,
                              &rowErr));
#endif

#if NOT_EXCLUDED(OP_fp8_dequantize)
  // fp8_dequantize.cpp:49-71: codes [T, H] INT8 (the raw FP8 bytes), scales FLOAT32, iArgs outputType(0) = 0 (FLOAT32)
  // / 1 (HALF), fp8Format(1) = 0 E4M3 / 1 E5M2. Body-less FUSED_LLM like the quantized matmul rows (its op-local trait
  // is FULLY_WRITING only: the scales are per ROW, so it is not a same-position map of one input, and a per-element
  // category without a body of its own would read as a fusable member): the program is the variant its fp8Format
  // argument selects. Sample [2, 8] codes x [2] scales.
  require(KernelSpecBuilder("fp8_dequantize")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .iArgDefault("outputType", 0, 0)
              .iArgDefault("fp8Format", 1, 0)
              .sampleInputShapes({{2, 8}, {2}})
              .literalIntInput(0, {8, 48, 56, 64, 72, 85, 106, 119, -120, -80, -72, -64, -56, -43, -22, -16},
                               DataType::INT8, {2, 8})
              .registerSpec(&rowErr));
  require(declareIArgVariants("fp8_dequantize", IArgVariantFamily{&selectFp8Dequantize, &buildFp8Dequantize}, 0,
                              &rowErr));
#endif

#if NOT_EXCLUDED(OP_kv_cache_dequantize)
  // llm_ops.cpp:1664-1716, traits :1747-1755: quantized codes (INT8 / UINT8, the output's shape; INT4: ceil(rowLen / 2) bytes per row),
  // FLOAT32 scales (one per row), iArg 0 =
  // KVQuantFormat. FUSED_LLM body-less for fp8_dequantize's reason (its op-local trait is FULLY_WRITING only: two
  // required inputs, scales per ROW, INT4 codes two to a byte); the program is the variant its format selects.
  // Sample [4, 8] codes x [4] scales, INT8 format.
  require(KernelSpecBuilder("kv_cache_dequantize")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .iArgDefault("quantFormat", 0, 0)
              .sampleInputShapes({{4, 8}, {4}})
              .literalIntInput(0, sampleCodes(32), DataType::INT8, {4, 8})
              .registerSpec(&rowErr));
  require(declareIArgVariants("kv_cache_dequantize",
                              IArgVariantFamily{&selectKvCacheDequantize, &buildKvCacheDequantize}, 0, &rowErr));
#endif

// The header's "Body-less rows": no body and no variant, so native runs each.
#if NOT_EXCLUDED(OP_fused_norm_quantize)
  // CUSTOM_OP_IMPL(fused_norm_quantize, 2, 2, false, 0, 0): input and gamma (beta optional, so not sampled), normType
  // iArg 0 (RMSNorm). Sample [2, 8] input x [8] gamma. The composite is the RMSNorm, beta-less graph the sample call is
  // (INT8 codes, the shape function's default); the other three cells of normType x beta are its alternatives, each
  // sampled at its own shapes and normType (RowGraph::sampleIArgs). Every graph serves both code grids (the codes'
  // type, D_ARG(0), chooses the snap: RowValue::GuardSource::OUTPUT_INTEGRAL), which the census keys as a free
  // output dArg (KernelLaneCoverage.cpp's memoizedOutputDArgKeyed).
  require(KernelSpecBuilder("fused_norm_quantize")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .iArgDefault("normType", 0, 0)
              .sampleInputShapes({{2, 8}, {8}})
              .composite(&kFusedNormQuantizeGraph)
              .compositeAlternatives({&kFusedNormQuantizeBetaGraph, &kFusedNormQuantizeLayerGraph,
                                      &kFusedNormQuantizeLayerBetaGraph})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_kv_cache_quantize)
  // CUSTOM_OP_IMPL(kv_cache_quantize, 1, 2, false, 0, 1): one input, iArg 0 = KVQuantFormat (INT8), separate scales.
  // Sample [4, 8], kv_cache_dequantize's codes shape.
  // The composite is the INT8 graph the sample call is; the FP8 and INT4 formats are its alternatives.
  require(KernelSpecBuilder("kv_cache_quantize")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .iArgDefault("quantFormat", 0, 0)
              .sampleInputShapes({{4, 8}})
              .composite(&kKvCacheQuantizeInt8Graph)
              .compositeAlternatives({&kKvCacheQuantizeFp8E4M3Graph, &kKvCacheQuantizeFp8E5M2Graph,
                                      &kKvCacheQuantizeInt4Graph, &kKvCacheQuantizeInt4OddGraph,
                                      &kKvCacheQuantizeInt8InlineGraph, &kKvCacheQuantizeFp8E4M3InlineGraph,
                                      &kKvCacheQuantizeFp8E5M2InlineGraph, &kKvCacheQuantizeInt4InlineGraph,
                                      &kKvCacheQuantizeInt4OddInlineGraph})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_modelopt_fp8_linear)
  // CUSTOM_OP_IMPL(modelopt_fp8_linear, 4, 1, false, 0, 1): X [2, 16], W [4, 16], rank-0 weight and input scales of
  // 1; floatOutput 0 (Y in X's type). Lowers via SERIAL_FMA matmul (iArgs {0, 1, 0, 1}) matching native
  // math::sd_fma<AccT> bit-for-bit across all 14 admitted numeric dtypes and arbitrary X rank >= 1.
  {
    extern const RowGraph kModelOptFp8LinearGraph;
    require(KernelSpecBuilder("modelopt_fp8_linear")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                .inputs(4)
                .iArgDefault("floatOutput", 0, 0)
                .sampleInputShapes({{2, 16}, {4, 16}, {}, {}})
                .sampleInputValues({{}, {}, {1.0}, {1.0}})
                // FP32 compute, sd_cast store (DECLARE_TYPES(modelopt_fp8_linear)): an integer Y saturates.
                .integerOverflow(IntegerOverflow::SATURATE)
                .composite(&kModelOptFp8LinearGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear)
  // CUSTOM_OP_IMPL(modelopt_nvfp4_linear, 4, 1, false, 0, 1): X [2, 16] (K one 16-element block), W [4, 8] packed
  // E2M1 codes, block scales [4, 1] of 1, rank-0 global scale of 1; floatOutput 0. Lowers via exact algebraic E2M1
  // nibble decode + ModelOptElement<X> rounding + SERIAL_FMA matmul (iArgs {0, 1, 0, 1}) across all 14 numeric dtypes.
  {
    extern const RowGraph kModelOptNvfp4LinearGraph;
    extern const RowGraph kModelOptNvfp4LinearNarrowGraph;
    require(KernelSpecBuilder("modelopt_nvfp4_linear")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                // FP32 compute, sd_cast store (DECLARE_TYPES(modelopt_nvfp4_linear)): an integer Y saturates.
                .integerOverflow(IntegerOverflow::SATURATE)
                .inputs(4)
                .iArgDefault("floatOutput", 0, 0)
                .sampleInputShapes({{2, 16}, {4, 8}, {4, 1}, {}})
                .sampleInputValues({{}, {}, {1.0, 1.0, 1.0, 1.0}, {1.0}})
                .composite(&kModelOptNvfp4LinearGraph)
                .compositeAlternatives({&kModelOptNvfp4LinearNarrowGraph})
                .registerSpec(&rowErr));
  }
  // CUSTOM_OP_IMPL(modelopt_fp8_to_nvfp4, 2, 3, false, 0, 0): FP8 E4M3FN [2, 16] weight + FLOAT32 [1] scale ->
  // UINT8 [2, 8] packed NVFP4, FLOAT8 [2, 1] block scales, FLOAT32 [] global scale. Body-less FUSED_LLM row.
  require(KernelSpecBuilder("modelopt_fp8_to_nvfp4")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .sampleInputShapes({{2, 16}, {1}})
              .sampleInputValues({{}, {1.0}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_fp8_quantize)
  // CUSTOM_OP_IMPL(fp8_quantize, 1, 2, false, 0, 0): input [T, H] (native REQUIREs rank 2), mode iArg 0 = 1 (per
  // token; groupSize and fp8Format keep native's defaults). Sample [2, 8].
  // The composite is the E4M3 per-token graph the sample call is (fp8Format's default); E5M2 is its alternative.
  require(KernelSpecBuilder("fp8_quantize")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .iArgDefault("mode", 0, 1)
              .sampleInputShapes({{2, 8}})
              .composite(&kFp8QuantizeGraph)
              .compositeAlternatives({&kFp8QuantizeE5M2Graph})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_fp8_matmul)
  // CUSTOM_OP_IMPL(fp8_matmul, 4, 1, false, 0, 0): A [2, 4], B [4, 3] (no transposes), scaleA and scaleB one value
  // of 1 each; the bias (input 4) absent by arity in the main graph and present in the bias alternative.
  {
    extern const RowGraph kFp8MatmulGraph;
    extern const RowGraph kFp8MatmulBiasGraph;
    require(KernelSpecBuilder("fp8_matmul")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(4)
                .sampleInputShapes({{2, 4}, {4, 3}, {1}, {1}})
                .sampleInputValues({{}, {}, {1.0}, {1.0}})
                .alternativeSampleCall({{2, 4}, {4, 3}, {1}, {1}, {3}}, {}, {})
                .composite(&kFp8MatmulGraph)
                .compositeAlternatives({&kFp8MatmulBiasGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_smooth_quant)
  // CUSTOM_OP_IMPL(smooth_quant, 2, 1, false, 0, 0): the two-input form (x / smoothScale), plus the 5-input and
  // 6-input SmoothQuant GEMM forms (floating weight codes W; integer W declines natively for GuardSource::INPUT_INTEGRAL).
  {
    extern const RowGraph kSmoothQuantActivationGraph;
    extern const RowGraph kSmoothQuantGemmGraph;
    extern const RowGraph kSmoothQuantGemmBiasGraph;
    require(KernelSpecBuilder("smooth_quant")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(2)
                .sampleInputShapes({{2, 4}, {4}})
                .sampleInputValues({{}, {1.0, 1.0, 1.0, 1.0}})
                .composite(&kSmoothQuantActivationGraph)
                .compositeAlternatives({&kSmoothQuantGemmGraph, &kSmoothQuantGemmBiasGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_awq_matmul)
  // CUSTOM_OP_IMPL(awq_matmul, 3, 1, false, 0, 0): X [2, 8]; one-byte codes [ceil(8 * numBits / 8), 2] UINT8;
  // scales [ceil(8 / groupSize), 2] of 1; optional floating zeros and bias. AutoAWQ INT32 word layout declines natively.
  {
    extern const RowGraph kAwqMatmulGraph;
    extern const RowGraph kAwqMatmulZerosGraph;
    extern const RowGraph kAwqMatmulBiasGraph;
    extern const RowGraph kAwqMatmulBits1Graph;
    extern const RowGraph kAwqMatmulBits2Graph;
    extern const RowGraph kAwqMatmulBits8Graph;
    require(KernelSpecBuilder("awq_matmul")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(3)
                .sampleInputShapes({{2, 8}, {4, 2}, {1, 2}})
                .sampleInputValues({{}, {}, {1.0, 1.0}})
                .literalIntInput(1, {18, 52, 86, 120, 154, 188, 222, 241}, DataType::UINT8, {4, 2})
                .composite(&kAwqMatmulGraph)
                .compositeAlternatives({&kAwqMatmulZerosGraph, &kAwqMatmulBiasGraph, &kAwqMatmulBits1Graph,
                                        &kAwqMatmulBits2Graph, &kAwqMatmulBits8Graph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_quantize_q4_0)
  // ggml_quantize_ops.cpp:63-71: CUSTOM_OP_IMPL(quantize_q4_0, 1, 1): ALL_FLOATS in, a flat UINT8 [numBlocks * 18] out
  // (op-local traits FULLY_WRITING); the bytes are the stream helpers/cpu/ggml_quantize.cpp:49-79 writes. FUSED_LLM
  // body-less like the dequantizing rows (a per-element category without a body of its own would read as a fusable
  // member): the program is the one variant, built for the GGML quant type the row declares. Sample: one 32-element
  // block.
  require(KernelSpecBuilder("quantize_q4_0")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .sampleInputShapes({{32}})
              .sampleInputValues({sampleBlockValues()})
              .registerSpec(&rowErr));
  require(declareIArgVariants("quantize_q4_0", IArgVariantFamily{nullptr, &buildQuantize},
                              ops::helpers::GGML_QUANT_Q4_0, &rowErr));
#endif

#if NOT_EXCLUDED(OP_quantize_q8_0)
  // ggml_quantize_ops.cpp:74-82: as quantize_q4_0 with a [numBlocks * 34] out; helpers/cpu/ggml_quantize.cpp:81-104.
  require(KernelSpecBuilder("quantize_q8_0")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .sampleInputShapes({{32}})
              .sampleInputValues({sampleBlockValues()})
              .registerSpec(&rowErr));
  require(declareIArgVariants("quantize_q8_0", IArgVariantFamily{nullptr, &buildQuantize},
                              ops::helpers::GGML_QUANT_Q8_0, &rowErr));
#endif

  // The four rows below are body-less FUSED_LLM rows (the header's "Body-less rows"): native runs each op exactly as
  // before and every lane declines it for want of a program. Admission is the op's own DECLARE_TYPES
  // (effectiveKernelSpecDtypes), so KDT_COMMON_TYPES narrows nothing. Their programs:
  //   fake_quant_with_min_max_vars[_per_channel] nudge min/max to the integer grid in the storage type T
  //   (helpers/cpu/fake_quantization.cpp: scale, zero point rounded with sd_round, nudged bounds, clamp, then
  //   floor((v - nudgedMin) / scale + 0.5) * scale + nudgedMin, all in T, the per-channel clamp inclusive). A program
  //   is an ExprGraph MAP whose every step is narrowed to T (ComputePolicy::NATIVE_STORAGE), which no row uses yet.
  //   loftq_init alternates quantize-dequantize with a truncated SVD of the residual (helpers loftq): a RowGraph LOOP
  //   over iterations around the svd row (ADR-0184 RowGraph LOOP).
  //   marlin_matmul unpacks two 4-bit codes per byte along N and scales them per group: a dequantize-into-GEMM
  //   RowGraph (awq_matmul's limits apply).
#if NOT_EXCLUDED(OP_fake_quant_with_min_max_vars)
  // CONFIGURABLE_OP_IMPL(fake_quant_with_min_max_vars, 1, 1, true, 0, 0): the three-input form (width 3, so no tArgs
  // are required), x [2, 4] with min -1 and max 1 as one-element tensors; numBits 8 (2..16), narrowRange false.
  // The one-input TArg form (fake_quant_with_min_max_args / tArgs={min,max}) is declared as the alternative graph.
  require(KernelSpecBuilder("fake_quant_with_min_max_vars")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(3)
              .iArgDefault("numBits", 0, 8)
              .sampleBArgs({false})
              .sampleInputShapes({{2, 4}, {1}, {1}})
              .sampleInputValues({{}, {-1.0}, {1.0}})
              .composite(&kFakeQuantWithMinMaxVarsGraph)
              .compositeAlternatives({&kFakeQuantWithMinMaxVarsArgsGraph})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_fake_quant_with_min_max_vars_per_channel)
  // CONFIGURABLE_OP_IMPL(fake_quant_with_min_max_vars_per_channel, 3, 1, true, 0, 0): x [2, 4]; min and max rank 1 of
  // length x.sizeAt(-1) = 4, -1 and 1 per channel; numBits 8, narrowRange false.
  require(KernelSpecBuilder("fake_quant_with_min_max_vars_per_channel")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(3)
              .iArgDefault("numBits", 0, 8)
              .sampleBArgs({false})
              .sampleInputShapes({{2, 4}, {4}, {4}})
              .sampleInputValues({{}, {-1.0, -1.0, -1.0, -1.0}, {1.0, 1.0, 1.0, 1.0}})
              .composite(&kFakeQuantWithMinMaxVarsPerChannelGraph)
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_loftq_init)
  // CUSTOM_OP_IMPL(loftq_init, 1, 2, false, 0, 1): weight [4, 4]; rank (iArg 0, required, in [1, min(out, in)]) 2,
  // one iteration, 4-bit NF4 codes (quantBits 4 | 8, quantType 0 NF4 / 1 FP4), one 16-element block.
  require(KernelSpecBuilder("loftq_init")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .iArgDefault("rank", 0, 2)
              .iArgDefault("numIterations", 1, 1)
              .iArgDefault("quantBits", 2, 4)
              .iArgDefault("blockSize", 3, 16)
              .iArgDefault("quantType", 4, 0)
              .sampleInputShapes({{4, 4}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_marlin_matmul)
  // CUSTOM_OP_IMPL(marlin_matmul, 3, 1, false, 0, 0): X [2, 8] (M 2, K 8); packed [K, N / 2] = [8, 2] one-byte codes,
  // two 4-bit codes to a byte along N (N 4, even); scales [numGroups, N] = [1, 4] of 1 in X's type. Primary handles
  // groupSize == -1; alternative handles positive groupSize via tile + slice.
  {
    extern const RowGraph kMarlinMatmulGraph;
    extern const RowGraph kMarlinMatmulGroupedGraph;
    require(KernelSpecBuilder("marlin_matmul")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(3)
                .iArgDefault("groupSize", 0, -1)
                .sampleInputShapes({{2, 8}, {8, 2}, {1, 4}})
                .sampleInputValues({{}, {}, {1.0, 1.0, 1.0, 1.0}})
                .literalIntInput(1, {18, 52, 86, 120, 154, 188, 222, 241, 1, 35, 69, 103, 137, 171, 205, 239},
                                 DataType::UINT8, {8, 2})
                .composite(&kMarlinMatmulGraph)
                .compositeAlternatives({&kMarlinMatmulGroupedGraph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_dynamic_quantize_linear)
  // CUSTOM_OP_IMPL(dynamic_quantize_linear, 1, 3, false, 0, 0): body-less FUSED_LLM row (ONNX DynamicQuantizeLinear,
  // 3 heterogeneous outputs [UINT8 tensor, scalar FLOAT scale, scalar UINT8 zero_point]).
  require(KernelSpecBuilder("dynamic_quantize_linear")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .sampleInputShapes({{2, 8}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_matmul_integer)
  // CUSTOM_OP_IMPL(matmul_integer, 2, 1, false, 0, 0): body-less FUSED_LLM row (ONNX MatMulInteger u8/s8 -> s32
  // with optional zero-points and optional fused dequantize/bias epilogue).
  require(KernelSpecBuilder("matmul_integer")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .sampleInputShapes({{2, 4}, {4, 3}})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_conv_integer)
  // CUSTOM_OP_IMPL(conv_integer, 2, 1, false, 0, 5): body-less FUSED_LLM row (ONNX ConvInteger 1D/2D u8/s8 -> s32
  // with optional zero-points and optional fused dequantize/bias epilogue).
  require(KernelSpecBuilder("conv_integer")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .iArgDefault("kW", 0, 3)
              .iArgDefault("sW", 1, 1)
              .iArgDefault("pLeft", 2, 1)
              .iArgDefault("pRight", 3, 1)
              .iArgDefault("dW", 4, 1)
              .iArgDefault("group", 5, 1)
              .sampleInputShapes({{1, 2, 4}, {2, 2, 3}})
              .registerSpec(&rowErr));
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
