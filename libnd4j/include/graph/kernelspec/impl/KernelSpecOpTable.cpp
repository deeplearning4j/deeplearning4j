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

#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/IntegralFloatBodySignature.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/RotationContract.h>
#include <graph/kernelspec/OrderContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/ScanContract.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/StagedFloatOutputSignature.h>
#include <graph/kernelspec/WidenedScalarSignature.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <ops/declarable/OpDescriptor.h>
#include <ops/declarable/helpers/dropout.h>  // DROPOUT_ROOT_SEED (ADR-0126)
#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <ops/declarable/helpers/ggml_dequantize.h>  // GgmlDequantOutputType codes of the ggml rows
#include <ops/declarable/helpers/speculative_decoding.h>  // kSpeculativeVerifyRowBase (speculative_verify's native rowBase)
#include <system/op_boilerplate.h>
#include <system/op_enums.h>

#include <cmath>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

// The op table's category rows (ADR-0141 M0). Every op an emitter backend
// admits has one identity-keyed row here or in an expression spec registered
// before it (KernelSpecPilots.cpp, KernelSpecFusedMembers.cpp); backends read
// its category through metaCategory(slot) and never key a lookup by op name.
//
// A category row states identity, category and the category's trait. It has
// no body: the op's lowering stays a backend recipe until a body is authored,
// so a KernelExpr consumer declines it. An expression row (ADR-0141 M1) is a
// row whose kernel is one functor; it carries that functor's equation as its
// body and the typed signatures of the instantiations native runs. A row's
// traits must be ones the op declares through its own addTraits(); a
// disagreement is fixed in the op.
//
// Each canonical row carries the NOT_EXCLUDED guard of the block its op is
// compiled in, so a selective build registers exactly the rows of its ops.
// Legacy rows are the plan-owned wrappers' (family, opNum) tuples, which every
// build compiles.

namespace sd {
namespace kernelspec {

namespace {

struct OpTableRow {
  const char* op;
  KernelCategory category;
  int inputs;  // 0 keeps the category's default
  // MATMUL rows only: the program the row contracts with (ADR-0141 M4). NONE
  // for every other row, and for a MATMUL row whose operands are not one
  // GEMM's.
  MatmulExpansion matmulExpansion = MatmulExpansion::NONE;
  // SHAPE_MANIPULATION or DATA_MOVEMENT rows only: the coordinate remap a row
  // applies (ADR-0141 M5). NONE for every other row.
  LayoutExpansion layoutExpansion = LayoutExpansion::NONE;
  // PAD rows only (layoutExpansion == PAD): the out-of-range boundary rule.
  // CONSTANT for every other row, including plain pad.
  LayoutBoundaryRule layoutBoundary = LayoutBoundaryRule::CONSTANT;
  // CONSTANT_GENERATION rows only: the value-generation family a row applies
  // (ADR-0141 M5). NONE for every other row.
  ConstantGenExpansion constantGenExpansion = ConstantGenExpansion::NONE;
  // DATA_MOVEMENT rows only: AFFINE when this row's own layoutExpansion
  // decodes the source coordinate, INDIRECT when an index operand does (the
  // gather/scatter family). AFFINE for every other row (ADR-0141 M5).
  SourceCoordKind sourceCoordKind = SourceCoordKind::AFFINE;
  // Meaningful only when sourceCoordKind == INDIRECT: which operand carries
  // the index/updates/shape and the direction+monoid+depth of the indexed
  // move (kernelspec/IndexMovement.h, ADR-0141 M5). Default-constructed
  // (GATHER/REPLACE/-1s) for every AFFINE row.
  IndexMovement indexMovement{};
  // CONSTANT_GENERATION IOTA rows only: which affine/metadata family the
  // row computes (range/shape_of/min_max_datatype). Default UNRESOLVED;
  // every IOTA row below sets its own kind explicitly rather than relying on
  // an alias to range's ARITHMETIC_SEQUENCE.
  ConstantGenIotaKind constantGenIotaKind = ConstantGenIotaKind::UNRESOLVED;
  // CONSTANT_GENERATION FILL rows without a body only (create): true when
  // the op resolves its fill value from its own bArg(0) ("init") convention
  // at invocation time -- 0.0 when init is true, no defined value when
  // init is false (create.cpp never reads a tArg). False for every other
  // row, including fill_as (a body-less FILL row with no such convention
  // and no Triton lowering).
  bool constantGenReadsInitBArg0 = false;
  // CONSTANT_GENERATION RNG rows only: which distribution the row draws
  // (ConstantGenRngKind, KernelSpec.h). Default UNIFORM (randomuniform's own
  // kind) for every other row; only the RNG rows below set it.
  ConstantGenRngKind constantGenRngKind = ConstantGenRngKind::UNIFORM;
  // IArg ordinal of this row's seed argument (ADR-0126), or -1 when the row
  // has no seed-IArg convention -- see KernelSpec::randomSeedArgument and
  // RandomGenerationContract.h's describeRandomSeedArgument/
  // applyRandomSeedArgument, the one shared consumer every lane calls instead
  // of an op-name switch. Independent of category/constantGenExpansion
  // (fused_bias_dropout_residual is FUSED_LLM, not CONSTANT_GENERATION/RNG,
  // and sets it too).
  int randomSeedArgument = -1;
  // LOCAL_ROOT_SEED stream override (ADR-0126; KernelSpec.h's
  // randomStreamRootSeed/randomLocalStreamSeedArgument). 0 means no override:
  // the row draws from the CONTEXT stream, KernelSpec.h's own default.
  // Non-zero means this row's RNG stream is
  // LOCAL_ROOT_SEED(randomStreamRootSeed, randomLocalStreamSeedArgument):
  // dropout/alpha_dropout set this to (DROPOUT_ROOT_SEED, 0) below.
  int64_t randomStreamRootSeed = 0;
  int randomLocalStreamSeedArgument = -1;
  // DATA_MOVEMENT rows only: the image-resize window program the row runs
  // (kernelspec/ResizeTemplates.h, KernelSpec::resizeExpansion). NONE for
  // every other row, including every other DATA_MOVEMENT row. Only the two
  // resize rows below set it.
  ResizeExpansion resizeExpansion = ResizeExpansion::NONE;
  // DATA_MOVEMENT rows only: the KV-cache program selected by
  // KernelSpec::kvCacheExpansion (position templates or paged two-sink family).
  // NONE for every other row.
  KvCacheExpansion kvCacheExpansion = KvCacheExpansion::NONE;
  // kv_scatter_dynamic only (KernelSpec::kvScatterDynamic). false for every other row.
  bool kvScatterDynamic = false;
  // vision_embedding_merge only (KernelSpec::visionEmbeddingMerge). false for every other row.
  bool visionEmbeddingMerge = false;
  // CONVOLUTION rows only (coverage-reconcile item R09c, KernelSpec.h's
  // ConvolutionExpansion/ConvolutionContract.h): which structural composition
  // the row's native implementation uses. NONE for every other row. Appended
  // last, same convention as randomStreamRootSeed/randomLocalStreamSeedArgument
  // immediately above -- only the CONVOLUTION rows below set it.
  ConvolutionExpansion convolutionExpansion = ConvolutionExpansion::NONE;
  int convolutionSpatialRank = 0;
  bool convolutionCausal = false;
  // ADR-0141 op-coverage "build" metadata (KernelSpec.h's IArgParamSpec/
  // LiteralIntInputSpec/sampleInputShapes): the construction arguments a
  // generic harness needs to synthesize a valid invocation from this row
  // alone -- an aggregate-init row literal leaves these empty (every field
  // after convolutionCausal defaults), so the with*() helpers immediately
  // below set them on a copy without forcing every positional field in
  // between to be spelled out. categoryRow() wires these into the builder's
  // own iArgDefault()/literalIntInput()/sampleInputShapes() setters.
  std::vector<IArgParamSpec> iArgDefaults{};
  std::vector<LiteralIntInputSpec> literalIntInputs{};
  std::vector<std::vector<int64_t>> sampleInputShapes{};
  // TArg values for a category row with no body (CONSTANT_GENERATION rows:
  // the probe needs TArgs to satisfy RandomGenerationContract's extraArguments
  // gate, but KernelSpec.cpp:1065-1066 rejects .scalar() on a bodyless row --
  // "scalars" are params a BODY reads, which these rows have none of).
  std::vector<double> sampleTArgs{};
  // Typed signatures for a body-less category row (the quantizable
  // convolution rows' float and integer-accumulation families); empty for
  // every other row. categoryRow() hands each to builder.signature().
  std::vector<KernelTypeSignature> signatures{};
  // FUSED_ATTENTION rows only (KernelSpec::attentionArgs): the forward or backward attention ABI
  // this row declares. Default-constructed (present=false, backward=false) for every other row --
  // describeAttentionFamily (RowDispatchSelect.cpp) declines a FUSED_ATTENTION row that leaves both
  // false as having "neither a forward nor a backward attention ABI".
  AttentionArgSpec attentionArgs{};
  // DATA_MOVEMENT rows only: the block-rearrangement / color-space program
  // the row runs (kernelspec/impl/RowDispatchSelect.cpp's dynamic MAP
  // branches, KernelSpec::blockRearrangeExpansion / colorSpaceExpansion).
  // NONE for every other row. Appended last, same convention as
  // convolutionExpansion above.
  BlockRearrangeExpansion blockRearrangeExpansion = BlockRearrangeExpansion::NONE;
  ColorSpaceExpansion colorSpaceExpansion = ColorSpaceExpansion::NONE;
  // identity_n only: a variadic N:N independent passthrough
  // (KernelSpec::variadicPassthrough). False for every other row.
  bool variadicPassthrough = false;
  bool tadSlotMoves = false;
  // crop_and_resize only (KernelSpec::cropAndResize). False for every other row.
  bool cropAndResize = false;
  // resize_images / image_resize only (KernelSpec::resizeMethodIArgIndex).
  // -1 (default, every other row): the static resizeExpansion field applies instead.
  int resizeMethodIArgIndex = -1;
  // With resizeMethodIArgIndex >= 0 only (KernelSpec::resizeArgConvention).
  ResizeArgConvention resizeArgConvention = ResizeArgConvention::RESIZE_IMAGES;
  std::vector<std::vector<double>> sampleInputValues;
  // Rows whose variadic-input arity follows a named convention other than the
  // generic min/max count check (KernelSpec::variadicArityRule, read by
  // DerivedDelegationHelper.cpp's argumentVariadicArity). NONE (default, every
  // other row) falls through to that generic check. Appended last, same
  // convention as blockRearrangeExpansion above.
  VariadicArityRule variadicArityRule = VariadicArityRule::NONE;
  // causal_conv1d_with_prefix only (KernelSpec::convolutionPrefix, with convolutionCausal): the row's output 2 is
  // the per-prefix history snapshot. False for every other row. Appended last, same convention as
  // variadicArityRule above.
  bool convolutionPrefix = false;
  // deconv3d_tf only (KernelSpec::convolutionSameModeIsBool): the row's native op reads the isSameMode iArg as a
  // plain boolean. False for every other row. Appended last, same convention as convolutionPrefix above.
  bool convolutionSameModeIsBool = false;
  // ssm_conv only (KernelSpec::convolutionCausalAdapter, with convolutionCausal): the native op has ONE output, no
  // history output, and fixed activation/wFormat. False for every other row. Appended last, same convention as above.
  bool convolutionCausalAdapter = false;
  // ADR-0194 (KernelSpec::alternativeSampleInputShapes): further sample sets of this row's call, one shape per
  // operand each; section 6e lets a set state a longer call (a convolution's bias). Empty for every other row.
  // Appended last, same convention as above.
  std::vector<std::vector<std::vector<int64_t>>> alternativeSampleShapes;
  // KernelSpec::sampleDTypeArgumentCount: the DArgs the sample binds to the census dtype, for a row whose D_ARG(0)
  // types output 0 while its operand has a fixed type (the generator rows: random_bernoulli, randomuniform, ...).
  // 0 for every other row. Appended last, same convention as above.
  int sampleDTypeArguments = 0;
  // KernelSpec::integerOverflow: how the row's native op stores an out-of-range integral result. UNDECLARED for
  // every other row. Appended last, same convention as above.
  IntegerOverflow integerOverflow = IntegerOverflow::UNDECLARED;
};

// Copy-and-mutate helpers so an OpTableRow built from a positional aggregate
// literal (or from convRow()) can attach op-coverage build metadata without
// spelling out every intervening field. Chainable: withSampleShapes(withIArgs(...)).
OpTableRow withTArgs(OpTableRow row, std::vector<double> tArgs) {
  row.sampleTArgs = std::move(tArgs);
  return row;
}
OpTableRow withSignatures(OpTableRow row, std::vector<KernelTypeSignature> signatures) {
  row.signatures = std::move(signatures);
  return row;
}
OpTableRow withIntegerOverflow(OpTableRow row, IntegerOverflow policy) {
  row.integerOverflow = policy;
  return row;
}
// The forward 2D convolutions with a native integer path (conv2d,
// depthwise_conv2d, sconv2d, deconv2d over (input, weights)), keyed on input 0:
//   floating   input and weights share one float type, output = input 0's type
//              (im2col + GEMM in that type's NATIVE_FLOAT contract);
//   quantized  UINT8|INT8 data x INT8 weights -> FLOAT32: every product summed
//              in one int32 accumulator, converted to FLOAT32 once, bias added
//              (QuantizedConvolutionContract.h owns the term count and bound).
// Native-accepted, body-undescribed: an integer/bool operand 0 beside float
// operands, for ops whose DECLARE_TYPES leaves position 0 ANY and types the
// rest/output ALL_FLOATS (identity_bp, the forward 2D convolutions below).
// The same "native accepts, no lane body proven" record builtinBoolSignature
// and synthesizeNativeIntegralSignatures leave.
KernelTypeSignature nativeIntegralFirstOperandSignature(int numInputs, std::string note) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), KDT_FLOAT_TYPES);
  signature.inputs[0] = KDT_INTEGER_TYPES | KDT_BOOL;
  signature.sameInputTypes = false;
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::NATIVE_FLOAT;
  signature.bodyDescribes = false;
  signature.note = std::move(note);
  return signature;
}
std::vector<KernelTypeSignature> quantizableConvolutionSignatures() {
  KernelTypeSignature floating;
  floating.inputs = {KDT_FLOAT_TYPES, KDT_FLOAT_TYPES};
  floating.sameInputTypes = true;
  floating.output = KDT_FLOAT_TYPES;
  floating.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  floating.compute = KernelComputeType::NATIVE_FLOAT;
  floating.note = "floating convolution: im2col + GEMM in the shared float type";
  KernelTypeSignature quantized;
  quantized.inputs = {KDT_U8 | KDT_I8, KDT_I8};
  quantized.sameInputTypes = false;
  quantized.output = KDT_F32;
  quantized.outputRule = KernelOutputRule::ANY_IN_MASK;
  quantized.compute = KernelComputeType::INTEGRAL_ACCUMULATE;
  quantized.note = "quantized convolution: int32 accumulation, FLOAT32 output (QuantizedConvolutionContract.h)";
  return {floating, quantized,
          nativeIntegralFirstOperandSignature(
              2, "integer/bool data beside float weights (DECLARE_TYPES input 0 ANY): native casts to the float output")};
}
// conv2d (conv2d.cpp DECLARE_TYPES): the quantizable signatures, plus one integer type throughout. That call is
// ConvolutionUtils::conv2d in the integer T (SD_COMMON_TYPES, CPU and CUDA): im2col in T, MmulHelper's usualGemm<T, T,
// T> accumulating in WrappingArithmeticOf<AggregateType<T>> (INT8/INT16 in INT32, UINT8/UINT16 in UINT32, the wider
// integers in themselves) and narrowed to T once, then addBias in T. The quantized pair (UINT8|INT8 x INT8) with an
// integer output is this signature too: native takes the int32 FLOAT32-output contract only for a floating output
// (conv2d.cpp). ConvolutionSchedule.cpp's one-integer-type schedule (foldTypeOf: NATIVE_AGGREGATE) is that contract.
std::vector<KernelTypeSignature> conv2dConvolutionSignatures() {
  std::vector<KernelTypeSignature> signatures = quantizableConvolutionSignatures();
  KernelTypeSignature integral;
  integral.inputs = {KDT_INTEGER_TYPES, KDT_INTEGER_TYPES};
  integral.sameInputTypes = true;
  integral.output = KDT_INTEGER_TYPES;
  integral.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  integral.compute = KernelComputeType::INTEGRAL;
  integral.note = "one integer type: im2col + usualGemm<T, T, T> in AggregateType<T>'s wrapping twin, narrowed once";
  signatures.push_back(integral);
  return signatures;
}
// pointwise_conv2d (pointwiseConv2d.cpp:83-91, 131-136): the output type is matmulOutputType(input, weights), and
// every operand is a value input converted to it before the body runs (ADR-0131). Keyed on that output:
//   floating  any operand types whose join is a float type. kPointwiseConv2dGraph's input casts, then conv2d's
//             float im2col + GEMM in the output type, which is native's own order.
//   integral  an integer join: kPointwiseConv2dGraph's input casts to it, then conv2d's one-integer-type
//             signature (conv2dConvolutionSignatures): im2col + usualGemm<T, T, T> in AggregateType<T>'s wrapping
//             twin, narrowed once, which is native's own ConvolutionUtils::conv2d call in that type.
std::vector<KernelTypeSignature> pointwiseConvolutionSignatures() {
  KernelTypeSignature floating;
  floating.inputs.assign(2, KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL);
  floating.sameInputTypes = false;
  floating.output = KDT_FLOAT_TYPES;
  floating.outputRule = KernelOutputRule::ANY_IN_MASK;
  floating.compute = KernelComputeType::NATIVE_FLOAT;
  floating.note = "value inputs cast to the float join, then conv2d's im2col + GEMM in that type";
  KernelTypeSignature integral;
  integral.inputs.assign(2, KDT_INTEGER_TYPES | KDT_BOOL);
  integral.sameInputTypes = false;
  integral.output = KDT_INTEGER_TYPES;
  integral.outputRule = KernelOutputRule::ANY_IN_MASK;
  integral.compute = KernelComputeType::INTEGRAL;
  integral.note = "value inputs cast to the integer join, then conv2d's one-integer-type im2col + GEMM in that type";
  return {floating, integral};
}
// convRow() never sets row.inputs (categoryRow() then skips builder.inputs()
// and the spec keeps KernelSpecBuilder's own numInputs=1 default,
// KernelSpec.h:1002) -- every convRow-built row whose native op needs more
// than 1 input, or whose declared sampleInputShapes lists more than 1
// operand, must wrap with withInputs() to match.
OpTableRow withInputs(OpTableRow row, int n) {
  row.inputs = n;
  return row;
}
OpTableRow withIArgs(OpTableRow row, std::vector<IArgParamSpec> iargs) {
  row.iArgDefaults = std::move(iargs);
  return row;
}
OpTableRow withAttentionArgs(OpTableRow row, AttentionArgSpec args) {
  row.attentionArgs = args;
  return row;
}
OpTableRow withLiteralInt(OpTableRow row, std::vector<LiteralIntInputSpec> lits) {
  row.literalIntInputs = std::move(lits);
  return row;
}
OpTableRow withSampleShapes(OpTableRow row, std::vector<std::vector<int64_t>> shapes) {
  row.sampleInputShapes = std::move(shapes);
  return row;
}
// One more ADR-0194 sample set (KernelSpec::alternativeSampleInputShapes): the row's call at other extents, or
// (section 6e) a longer call that passes the op's optional operands at native's positions for them.
OpTableRow withAlternativeSampleShapes(OpTableRow row, std::vector<std::vector<int64_t>> shapes) {
  row.alternativeSampleShapes.push_back(std::move(shapes));
  return row;
}
// The sample's first `count` DArgs bind the census dtype (KernelSpec::sampleDTypeArgumentCount): the call a caller
// makes for that output cell, never native's default output type probed in every cell.
OpTableRow withSampleDTypeArguments(OpTableRow row, int count) {
  row.sampleDTypeArguments = count;
  return row;
}
OpTableRow withSampleValues(OpTableRow row, std::vector<std::vector<double>> values) {
  row.sampleInputValues = std::move(values);
  return row;
}
// The floating storage types a row's edges apply at: every one native's float rows admit.
const std::vector<DataType>& everyFloatingStorage() {
  static const std::vector<DataType> types = {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32,
                                              DataType::DOUBLE};
  return types;
}
// `pattern` repeated to `count` values: a declared sample operand's data (sampleInputValues holds one value per
// element) from a short in-domain list.
std::vector<double> cycledSampleValues(const std::vector<double>& pattern, size_t count) {
  std::vector<double> values(count);
  for (size_t i = 0; i < count; ++i) values[i] = pattern[i % pattern.size()];
  return values;
}
// The W2 shared transcendental compositions are swept at FLOAT and DOUBLE.
const std::vector<DataType>& singleAndDoubleStorage() {
  static const std::vector<DataType> types = {DataType::FLOAT32, DataType::DOUBLE};
  return types;
}
// An sd_exp argument past the [-88, 88] clamp on both sides (+-100, +-88.5, +-89), at it (+-88
// and their storage neighbours), and ordinary values (templatemath.h sd_exp).
std::vector<OperandEdge> sdExpClampEdges() {
  return {edgeAt(100.0),       edgeAt(-100.0),       edgeAt(88.5),        edgeAt(-88.5),        edgeAt(88.0),
          edgeAt(-88.0),       edgeAt(89.0),         edgeAt(-89.0),       edgeNextUp(88.0),     edgeNextDown(88.0),
          edgeNextUp(-88.0),   edgeNextDown(-88.0),  edgeAt(0.0),         edgeAt(1.0),          edgeAt(-1.0),
          edgeAt(0.5),         edgeAt(2.0),          edgeAt(10.0)};
}
// Resize widens HALF/BFLOAT16 work to FLOAT32 and preserves DOUBLE computation.
OpTableRow withResizeDtypes(OpTableRow row, uint32_t sizeMask = KDT_INTEGER_TYPES) {
  KernelTypeSignature floating;
  floating.inputs.assign(row.inputs, sizeMask);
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
  row.signatures = {floating, integer};
  return row;
}
// resize_nearest_neighbor copies source values, so an integer image also resizes into any integer storage (its own
// type by default; native SD_INTEGER_TYPES x SD_INTEGER_TYPES). One signature per key dtype: the integer image's
// output is independent over the integer types and FLOAT32.
OpTableRow withNearestResizeDtypes(OpTableRow row) {
  row = withResizeDtypes(std::move(row));
  row.signatures[1].output = KDT_INTEGER_TYPES | KDT_F32;
  row.signatures[1].note = "integer nearest images copy into integer storage or FLOAT32 with FLOAT32 positions";
  return row;
}

// The resize rows only: which window program (kernelspec/ResizeTemplates.h)
// the row runs, the declared identity resizeProgramKind(row) reads back.
OpTableRow withResizeExpansion(OpTableRow row, ResizeExpansion expansion) {
  row.resizeExpansion = expansion;
  return row;
}
// KV-cache movement only: which central family program the row runs, read
// back by RowDispatchSelect::selectProgram from row->kvCacheExpansion.
OpTableRow withKvCacheExpansion(OpTableRow row, KvCacheExpansion expansion) {
  row.kvCacheExpansion = expansion;
  return row;
}
// kv_scatter_dynamic only: the declared identity RowDispatchSelect.cpp's
// describe() reads back from row->kvScatterDynamic.
OpTableRow withKvScatterDynamic(OpTableRow row) {
  row.kvScatterDynamic = true;
  return row;
}
// vision_embedding_merge only: the declared identity RowDispatchSelect.cpp's
// describe() reads back from row->visionEmbeddingMerge.
OpTableRow withVisionEmbeddingMerge(OpTableRow row) {
  row.visionEmbeddingMerge = true;
  return row;
}
// The six block-rearrange rows only: which program (RowDispatchSelect.cpp's
// dynamic block-rearrange MAP branch) the row runs, the declared identity
// selectProgram reads back from row->blockRearrangeExpansion.
OpTableRow withBlockRearrangeExpansion(OpTableRow row, BlockRearrangeExpansion expansion) {
  row.blockRearrangeExpansion = expansion;
  return row;
}
// The color-space conversion rows only: which program (RowDispatchSelect.cpp's
// dynamic color-space MAP branch) the row runs, the declared identity
// selectProgram reads back from row->colorSpaceExpansion.
OpTableRow withColorSpaceExpansion(OpTableRow row, ColorSpaceExpansion expansion) {
  row.colorSpaceExpansion = expansion;
  return row;
}
// identity_n only: the declared identity selectProgram reads back from
// row->variadicPassthrough.
OpTableRow withVariadicPassthrough(OpTableRow row) {
  row.variadicPassthrough = true;
  return row;
}
OpTableRow withTadSlotMoves(OpTableRow row) {
  row.tadSlotMoves = true;
  return row;
}
// crop_and_resize only: the declared identity selectProgram reads back from
// row->cropAndResize.
OpTableRow withCropAndResize(OpTableRow row) {
  row.cropAndResize = true;
  return row;
}
// resize_images / image_resize only: describeWindowInvocation reads this
// back from row->resizeMethodIArgIndex instead of the static resizeExpansion.
OpTableRow withResizeMethodIArgIndex(OpTableRow row, int index) {
  row.resizeMethodIArgIndex = index;
  return row;
}
// A per-call resize method's argument contract (KernelSpec::resizeArgConvention).
OpTableRow withResizeMethodIArgIndex(OpTableRow row, int index, ResizeArgConvention convention) {
  row = withResizeMethodIArgIndex(std::move(row), index);
  row.resizeArgConvention = convention;
  return row;
}
// DerivedDelegationHelper.cpp's argumentVariadicArity reads this back from
// row->variadicArityRule instead of comparing the row name.
OpTableRow withVariadicArityRule(OpTableRow row, VariadicArityRule rule) {
  row.variadicArityRule = rule;
  return row;
}

KernelSpecBuilder categoryRow(const OpTableRow& row) {
  KernelSpecBuilder builder(row.op);
  // dtypes(KDT_COMMON_TYPES) here is the "v1 StableHLO consumer mask" field
  // only (KernelSpec.h's own doc comment) -- admission for a resolvable
  // CANONICAL row always derives from kernelCoverageNativeDtypeMask(row)
  // (effectiveKernelSpecDtypes(), NativeTypePolicy.cpp), never this value.
  builder.category(row.category).traits(kernelCategoryTrait(row.category)).dtypes(KDT_COMMON_TYPES);
  if (row.inputs > 0) builder.inputs(row.inputs);
  for (const KernelTypeSignature& signature : row.signatures) builder.signature(signature);
  // Program declarations for the structural rows in the compact OpTableRow table.
  // This table is metadata only; addressing and math live in CompactionTemplates.h.
  static const std::pair<const char*, KernelSpec::CompactionKind> compactionRows[] = {
      {"where_np", KernelSpec::CompactionKind::WHERE_NP},
      {"unique", KernelSpec::CompactionKind::UNIQUE},
      {"listdiff", KernelSpec::CompactionKind::LIST_DIFF}};
  for (const auto& program : compactionRows)
    if (std::string(row.op) == program.first) builder.compactionProgram(program.second);
  if (row.matmulExpansion != MatmulExpansion::NONE) builder.matmulExpansion(row.matmulExpansion);
  if (row.layoutExpansion != LayoutExpansion::NONE) builder.layoutExpansion(row.layoutExpansion);
  if (row.layoutBoundary != LayoutBoundaryRule::CONSTANT) builder.layoutBoundary(row.layoutBoundary);
  if (row.constantGenExpansion != ConstantGenExpansion::NONE) builder.constantGenExpansion(row.constantGenExpansion);
  if (row.constantGenExpansion == ConstantGenExpansion::IOTA &&
      row.constantGenIotaKind != ConstantGenIotaKind::UNRESOLVED)
    builder.constantGenIotaKind(row.constantGenIotaKind);
  if (row.constantGenExpansion == ConstantGenExpansion::FILL && row.constantGenReadsInitBArg0)
    builder.constantGenReadsInitBArg0(true);
  if (row.constantGenExpansion == ConstantGenExpansion::RNG &&
      row.constantGenRngKind != ConstantGenRngKind::UNIFORM)
    builder.constantGenRngKind(row.constantGenRngKind);
  if (row.sourceCoordKind != SourceCoordKind::AFFINE) {
    builder.sourceCoordKind(row.sourceCoordKind);
    builder.indexMovement(row.indexMovement);
  }
  if (row.randomSeedArgument >= 0) builder.randomSeedArgument(row.randomSeedArgument);
  if (row.randomStreamRootSeed != 0)
    builder.randomLocalRootSeedStream(row.randomStreamRootSeed, row.randomLocalStreamSeedArgument);
  if (row.convolutionExpansion != ConvolutionExpansion::NONE)
    builder.convolutionExpansion(row.convolutionExpansion);
  if (row.resizeExpansion != ResizeExpansion::NONE) builder.resizeExpansion(row.resizeExpansion);
  if (row.kvCacheExpansion != KvCacheExpansion::NONE) builder.kvCacheExpansion(row.kvCacheExpansion);
  if (row.kvScatterDynamic) builder.kvScatterDynamicProgram();
  if (row.visionEmbeddingMerge) builder.visionEmbeddingMergeProgram();
  if (row.blockRearrangeExpansion != BlockRearrangeExpansion::NONE)
    builder.blockRearrangeExpansion(row.blockRearrangeExpansion);
  if (row.colorSpaceExpansion != ColorSpaceExpansion::NONE) builder.colorSpaceExpansion(row.colorSpaceExpansion);
  if (row.variadicPassthrough) builder.variadicPassthrough(true);
  if (row.tadSlotMoves) builder.tadSlotMovesProgram();
  if (row.cropAndResize) builder.cropAndResize(true);
  if (row.resizeMethodIArgIndex >= 0) builder.resizeMethodIArgIndex(row.resizeMethodIArgIndex);
  if (row.resizeArgConvention != ResizeArgConvention::RESIZE_IMAGES)
    builder.resizeArgConvention(row.resizeArgConvention);
  builder.convolutionSpatialRank(row.convolutionSpatialRank);
  if (row.convolutionCausal) builder.convolutionCausal();
  if (row.convolutionSameModeIsBool) builder.convolutionSameModeIsBool();
  if (row.convolutionPrefix) builder.convolutionPrefix();
  if (row.convolutionCausalAdapter) builder.convolutionCausalAdapter();
  for (const auto& ia : row.iArgDefaults)
    builder.iArgDefault(ia.name, ia.iArgIndex, ia.defaultValue, ia.isLayoutArg);
  for (const auto& lit : row.literalIntInputs)
    builder.literalIntInput(lit.operandIndex, lit.values, lit.dtype, lit.shape, lit.atProbeDType);
  if (!row.sampleInputShapes.empty()) builder.sampleInputShapes(row.sampleInputShapes);
  for (const auto& set : row.alternativeSampleShapes) builder.alternativeSampleInputShapes(set);
  if (row.sampleDTypeArguments > 0) builder.sampleDTypeArguments(row.sampleDTypeArguments);
  if (!row.sampleInputValues.empty()) builder.sampleInputValues(row.sampleInputValues);
  if (!row.sampleTArgs.empty()) builder.sampleTArgs(row.sampleTArgs);
  if (row.attentionArgs.present || row.attentionArgs.backward) builder.attentionArgs(row.attentionArgs);
  if (row.variadicArityRule != VariadicArityRule::NONE) builder.variadicArityRule(row.variadicArityRule);
  if (row.integerOverflow != IntegerOverflow::UNDECLARED) builder.integerOverflow(row.integerOverflow);
  return builder;
}

KernelSpecBuilder legacyRow(const char* family, int familyCode, const char* functor, int opNum,
                            KernelCategory category) {
  KernelSpecBuilder builder(std::string(family) + "/" + functor);
  // KernelSpecBuilder::legacy states the family's operand layout (a scalar family's
  // y is read at its first element).
  builder.legacy(familyCode, opNum).category(category).traits(kernelCategoryTrait(category)).dtypes(KDT_COMMON_TYPES);
  return builder;
}

// LEGACY_RANDOM (RANDOM_OPS, loops/legacy_ops.h): one CONSTANT_GENERATION row
// per legacy opNumber, tagged with the RandomGenerationContract kind its
// native functor (ops/random_ops.h, ops/special_random_ops.h) draws from.
// Vulkan's RANDOM_GENERIC dispatch reads this row's kind through
// kernelspec::metaConstantGenRngKind(slot) -- never the opNumber itself
// (ADR-0141). Only Linspace (4) is not RNG: it is an arithmetic sequence
// (CONSTANT_GENERATION/IOTA). Merge and Choice share the same Philox source
// and storage-rounded select/CDF expressions as every other RNG consumer.
KernelSpecBuilder legacyRandomRow(const char* functor, int opNum, ConstantGenRngKind kind) {
  auto builder = legacyRow("random", graph::LEGACY_RANDOM, functor, opNum, KernelCategory::CONSTANT_GENERATION);
  builder.constantGenExpansion(ConstantGenExpansion::RNG);
  if (kind != ConstantGenRngKind::UNIFORM) builder.constantGenRngKind(kind);
  return builder;
}

// A legacy reduction row's value is a shared expansion; its args are its
// wrapper's, so the spec states no arg convention.
ReduceArgSpec expansionArgs(ReduceExpansion expansion) {
  ReduceArgSpec args;
  args.expansion = expansion;
  return args;
}

// SummaryStats over float storage: the moments accumulate in double and the
// variance is cast to the input's type.
KernelTypeSignature summaryStatsSignature() {
  KernelTypeSignature signature;
  signature.inputs = {KDT_FLOAT_TYPES};
  signature.output = KDT_FLOAT_TYPES;
  signature.compute = KernelComputeType::DOUBLE;
  signature.bodyDescribes = true;
  return signature;
}

// SummaryStats over an integer/bool input: SummaryStatsData's n/mean/M2
// accumulator already runs in double for any X (summarystatsreduce.cpp's
// BUILD_DOUBLE_TEMPLATE(..., SD_COMMON_TYPES, SD_FLOAT_TYPES)), so an
// integer/bool X converts to double exactly the way native's own
// static_cast<double> does -- not lossy, just not float storage -- and the
// caller's own chosen float output Z is independent of X.
KernelTypeSignature summaryStatsMixedInputSignature() {
  KernelTypeSignature signature;
  signature.inputs = {KDT_INTEGER_TYPES | KDT_BOOL};
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::DOUBLE;
  signature.bodyDescribes = true;
  return signature;
}

// Short spellings for the row list; a selective build may use only some.
constexpr KernelCategory UNARY = KernelCategory::UNARY_ELEMENTWISE;
constexpr KernelCategory BINARY = KernelCategory::BINARY_ELEMENTWISE;
constexpr KernelCategory TERNARY = KernelCategory::TERNARY_ELEMENTWISE;
constexpr KernelCategory COMPARISON = KernelCategory::COMPARISON;
constexpr KernelCategory LOGICAL = KernelCategory::LOGICAL;
constexpr KernelCategory REDUCTION = KernelCategory::REDUCTION;
constexpr KernelCategory IDENTITY = KernelCategory::IDENTITY;
constexpr KernelCategory MATMUL = KernelCategory::MATMUL;
constexpr KernelCategory NORMALIZATION = KernelCategory::NORMALIZATION;
constexpr KernelCategory CAST = KernelCategory::CAST;
constexpr KernelCategory ATTENTION = KernelCategory::FUSED_ATTENTION;
constexpr KernelCategory SHAPE = KernelCategory::SHAPE_MANIPULATION;
constexpr KernelCategory DATA_MOVEMENT = KernelCategory::DATA_MOVEMENT;
constexpr KernelCategory CONSTANT_GENERATION = KernelCategory::CONSTANT_GENERATION;
constexpr KernelCategory CONVOLUTION = KernelCategory::CONVOLUTION;
constexpr KernelCategory ROPE = KernelCategory::ROPE;
constexpr KernelCategory FUSED_LLM = KernelCategory::FUSED_LLM;
using Align = KernelOperandAlignment;

// CONVOLUTION rows (coverage-reconcile item R09c): built by named-field
// assignment rather than spelling out the category's full positional
// OpTableRow literal (convolutionExpansion is the LAST of 16 fields), so a
// typo cannot silently land on an unrelated field by position. See
// ConvolutionExpansion (KernelSpec.h) and ConvolutionContract.h for what
// each kind decodes; every conv/pool op and its backprop below uses this
// one constructor.
OpTableRow convRow(const char* op, ConvolutionExpansion expansion, int rank = 2, bool causal = false) {
  OpTableRow row{};
  row.op = op;
  row.category = CONVOLUTION;
  row.convolutionExpansion = expansion;
  row.convolutionSpatialRank = rank;
  row.convolutionCausal = causal;
  return row;
}

// The activation == 1 epilogue of causal_conv1d and causal_conv1d_with_prefix: the SiLU the shared helper
// (helpers/cpu/causal_conv1d.cpp) applies to the biased sum in its accumulator,
//   sigmoid = reproducible::divide(1, reproducible::add(1, reproducible::fastExp(-sum))); sum * sigmoid.
// Every step rounds separately (materializedSum states the add's boundary, so no lane fuses it into the exp's
// final multiply), the product is the one rounding the helper's multiply performs, and the activated value is
// narrowed once, at the store, by the schedule -- never here. The shared contract applies this graph exactly when
// the op's own activation iArg is 1, so it reads nothing but the sum.
Expr causalConvActivation(ExprGraph& g, int width) {
  const Expr sum = g.input(0);
  const Expr negative = -sum;
  const Expr sigmoid = g.c(1.0) / materializedSum(g.c(1.0), composeFastExpReproducible(g, negative, negative, width));
  return sum * sigmoid;
}

constexpr uint64_t kUnaryTraits = ops::OP_TRAIT_UNARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING;
constexpr uint64_t kActivationTraits = kUnaryTraits | ops::OP_TRAIT_ACTIVATION;
constexpr uint64_t kBinaryTraits = ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING;

// A broadcastable declarable whose kernel is one PAIRWISE_TRANSFORM functor
// (applyPairwiseTransform, or broadcastApply of the same functor).
KernelSpecBuilder binaryExpressionRow(const char* op) {
  KernelSpecBuilder builder(op);
  builder.category(BINARY).traits(kBinaryTraits).dtypes(KDT_FLOAT_TYPES);
  return builder;
}

// A declarable over ALL_INTS in same mode: every tensor shares one integer
// type, and the body computes in it (INTEGRAL).
KernelSpecBuilder integerExpressionRow(const char* op, KernelCategory category, uint64_t traits, int numInputs) {
  KernelSpecBuilder builder(op);
  builder.category(category)
      .traits(traits)
      .inputs(numInputs)
      .dtypes(KDT_INTEGER_TYPES)
      .signature(builtinIntegerSignature(numInputs));
  return builder;
}

// A declarable whose kernel applies one functor to x: its canonical
// expression row. The caller adds the signatures, which differ per kernel.
KernelSpecBuilder unaryExpressionRow(const char* op, uint64_t traits) {
  KernelSpecBuilder builder(op);
  builder.category(UNARY).traits(traits).dtypes(KDT_FLOAT_TYPES);
  return builder;
}

// applyTransform of a strict functor: x and z share one float type, the only
// instantiation applyTransform admits for a strict op.
KernelSpecBuilder strictExpressionRow(const char* op, uint64_t traits) {
  auto builder = unaryExpressionRow(op, traits);
  builder.signature(builtinNativeFloatSignature(1));
  return builder;
}

// LegacyTransformStrictOp: SD_FLOAT_TYPES in, z == x.
KernelSpecBuilder legacyStrictRow(const char* functor, int opNum) {
  auto builder = legacyRow("transform_strict", graph::LEGACY_TRANSFORM_STRICT, functor, opNum, UNARY);
  builder.dtypes(KDT_FLOAT_TYPES).signature(builtinNativeFloatSignature(1));
  return builder;
}

// LegacyScalarOp: x, the scalar and z share x's type over SD_COMMON_TYPES;
// input 1 is the scalar operand. `integerDescribed` when the body states the
// functor in integer arithmetic too (wrapping +, -, *; truncating /; exact
// compares). A bool or integer x against a scalar tArg it does not hold
// exactly widens the whole computation to the scalar's type (ADR-0140), which
// builtinWidenedScalarSignature states beside the same-type ones.
KernelSpecBuilder legacyScalarRow(const char* functor, int opNum, bool integerDescribed) {
  auto builder = legacyRow("scalar", graph::LEGACY_SCALAR, functor, opNum, BINARY);
  builder.inputs(2).signature(builtinNativeFloatSignature(2));
  if (integerDescribed) {
    builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
        .signature(builtinIntegerSignature(2))
        .signature(builtinBoolSignature(2, kBuiltinBoolFunctor));
  } else {
    builder.dtypes(KDT_FLOAT_TYPES).signature(builtinIntegralSignature(2, kBuiltinIntegralFunctor));
  }
  builder.signature(builtinWidenedScalarSignature());
  return builder;
}

// LegacyPairwiseTransformOp: x and y (both the same storage type) produce z
// of that type over SD_COMMON_TYPES -- the PAIRWISE_TRANSFORM twin of
// legacyScalarRow above, for a (family, opNum) with no modern declarable row
// to alias onto (addLegacyDescriptorAlias requires an existing spec; FMod and
// Remainder's PAIRWISE_TRANSFORM forms have none, so they register directly
// here instead).
// nonFloatCompute is the integer/bool arm's compute type (default INTEGRAL:
// "the same functor in the storage type", correct for a plain same-type
// arithmetic functor). A functor whose ops.h body explicitly promotes
// through BinaryComputeType<X,Y,Z> = AggregateType<promote_type3<X,Y,Z>>::type
// (Axpy, LogPoissonLoss, LogPoissonLossFull) must pass
// KernelComputeType::INTEGRAL_AGGREGATE instead: `compute` resolves
// identically to plain INTEGRAL (both promote through integralPromotedComputeType),
// but a function-boundary call inside the body (EXP; see
// exprIntegralAggregateCompositionAt, KernelExprMath.cpp) narrows straight
// to that promoted width instead of through the row's own narrow storage
// type first -- native's own call passes ComputeT as the primitive's
// explicit output template argument, never the row's actual storage Z, so
// a KernelExpr body like exp(c) must not round through storage at that
// intermediate node, only at the row's own trailing storageRound().
KernelSpecBuilder legacyPairwiseRow(const char* functor, int opNum, bool integerDescribed,
                                    KernelComputeType nonFloatCompute = KernelComputeType::INTEGRAL) {
  auto builder = legacyRow("pairwise", graph::LEGACY_PAIRWISE_TRANSFORM, functor, opNum, BINARY);
  builder.inputs(2).signature(builtinNativeFloatSignature(2));
  if (integerDescribed) {
    builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
        .signature(builtinIntegerSignature(2))
        .signature(builtinBoolSignature(2, kBuiltinBoolFunctor));
  } else {
    const char* note = nonFloatCompute == KernelComputeType::INTEGRAL
                            ? kBuiltinIntegralFunctor
                            : "ops.h BinaryComputeType: the same functor in AggregateType<Z>::type, narrowed to Z once";
    builder.dtypes(KDT_FLOAT_TYPES).signature(builtinNonFloatSignature(2, nonFloatCompute, note));
  }
  return builder;
}

// LegacyBroadcastOp: x (the base array) and y (the broadcast array) produce z
// of x's dtype over SD_COMMON_TYPES -- the BROADCAST twin of legacyScalarRow /
// legacyPairwiseRow above, for a (family, opNum) with no modern declarable
// row to alias onto.
KernelSpecBuilder legacyBroadcastRow(const char* functor, int opNum, bool integerDescribed) {
  auto builder = legacyRow("broadcast", graph::LEGACY_BROADCAST, functor, opNum, BINARY);
  builder.inputs(2).signature(builtinNativeFloatSignature(2));
  if (integerDescribed) {
    builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
        .signature(builtinIntegerSignature(2))
        .signature(builtinBoolSignature(2, kBuiltinBoolFunctor));
  } else {
    builder.dtypes(KDT_FLOAT_TYPES).signature(builtinIntegralSignature(2, kBuiltinIntegralFunctor));
  }
  return builder;
}

constexpr uint64_t kBackpropTraits = kBinaryTraits | ops::OP_TRAIT_ACTIVATION | ops::OP_TRAIT_BACKWARD;

// x (input 0) also admits SD_INTEGER_TYPES|BOOL, the same OUTPUT-compute
// shape integerOperand0IndependentOutputSignature uses for realdiv's integer
// x: every input -- x and dL/dz alike -- converts into the output's own
// float type before the row's comparison/arithmetic body runs
// (KernelExprEmitter.cpp's convertInputsToOutput), so an integer/bool x is
// exact for every magnitude the compute float type represents losslessly
// (the same promoted-float comparison bound every other promoted comparison
// in this file shares; see types-selective-rendering-and-math.md). This does
// not by itself make native compute the row for a non-float x -- each row's
// own native selector must independently accept that storage -- so it is
// only reachable where that selector already does, or has been widened to.
// One signature, registered here, reaches all 15 backpropExpressionRow/
// strictBackpropRow callers (direct and indirect) at once.
//
// dL/dz (input 1) is any numeric or bool type beside that x: native converts
// an integer or bool gradient exactly as it converts a floating one (measured
// on the 15 ops: (I32, I32), (I64, I32), (BOOL, BOOL) and (U64, U64) each
// write the float result), although their DECLARE_TYPES name ALL_FLOATS for
// it. This signature claims every integer/bool x at the row's key input, so
// synthesizeNativeIntegralSignatures adds nothing beside it: what it states
// for input 1 is all the row admits there.
KernelTypeSignature backpropIntegerXSignature() {
  KernelTypeSignature signature;
  signature.inputs = {KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL};
  signature.sameInputTypes = false;
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT;
  signature.bodyDescribes = true;
  return signature;
}

// An activation backprop (x, dL/dz) -> dL/dx. dL/dz reaches the kernel in x's
// type (the declarable casts it or requires it), so the three tensors share
// one float type. The caller adds the float-only signature(s); every row also
// picks up backpropIntegerXSignature() for an integer/bool x.
KernelSpecBuilder backpropExpressionRow(const char* op) {
  KernelSpecBuilder builder(op);
  builder.category(BINARY).traits(kBackpropTraits).dtypes(KDT_FLOAT_TYPES).signature(backpropIntegerXSignature());
  return builder;
}

KernelSpecBuilder strictBackpropRow(const char* op) {
  auto builder = backpropExpressionRow(op);
  builder.signature(builtinNativeFloatSignature(2));
  return builder;
}

// One signature over a subset of the float types, every tensor in one of them.
// It is described when `note` is empty; otherwise the note states the native
// contract the body does not express for those types. `compute` defaults to
// the usual NATIVE_FLOAT rule; pass DOUBLE for a subset whose native kernel
// evaluates the whole body wider than its storage type, e.g. floordiv's
// floor(x / y), computed in double for every float storage type.
KernelTypeSignature floatSubsetSignature(int numInputs, uint32_t types, std::string note = {},
                                        KernelComputeType compute = KernelComputeType::NATIVE_FLOAT) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), types);
  signature.output = types;
  signature.bodyDescribes = note.empty();
  signature.note = std::move(note);
  signature.compute = compute;
  return signature;
}

// A same-mode copy of its one input: the body is the copy in every float and
// integer storage type, and bool storage copies the same way, so the body
// describes bool too.
KernelSpecBuilder forwardingRow(const char* op) {
  KernelSpecBuilder builder(op);
  builder.category(IDENTITY)
      .inputs(1)
      .dtypes(KDT_COMMON_TYPES)
      .signature(builtinNativeFloatSignature(1))
      .signature(builtinIntegerSignature(1))
      .signature(builtinDescribedBoolSignature(1, "identity on bool storage"))
      .body([](ExprGraph& g) { return g.input(0); });
  return builder;
}

// ones_as / zeros_as: z->assign(value) over x's shape; x contributes only its
// shape. The rows state z in x's type; a D_ARG output type differing from x's
// is an invocation no signature admits.
KernelSpecBuilder fillAsRow(const char* op, double value) {
  KernelSpecBuilder builder(op);
  builder.category(CONSTANT_GENERATION)
      .traits(ops::OP_TRAIT_CONSTANT_GENERATION | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(1)
      .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
      .constantGenExpansion(ConstantGenExpansion::FILL)
      .signature(builtinNativeFloatSignature(1))
      .signature(builtinIntegerSignature(1))
      .signature(builtinBoolSignature(1, "the same fill in bool storage"))
      .body([value](ExprGraph& g) { return g.c(value); });
  return builder;
}

// A predicate's signature: its inputs share one storage type in `inputs`, the
// output is BOOL. Over float or bool storage the body reads the inputs in that
// type's NATIVE_FLOAT compute (a bool reads 0 or 1 exactly); over integer
// storage it compares in that type (INTEGRAL), exactly as the functor does.
KernelTypeSignature predicateSignature(int numInputs, uint32_t inputs) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), inputs);
  signature.output = KDT_BOOL;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.bodyDescribes = true;
  // BOOL is independent of the compared value's own dtype -- KernelExprEmitter.cpp's
  // valueStorage resolution reads the value's type, not this signature's output mask.
  signature.independentOutputType = true;
  if ((inputs & KDT_INTEGER_TYPES) != 0) signature.compute = KernelComputeType::INTEGRAL;
  return signature;
}

// predicateSignature's LEGACY_REDUCE_LONG twin: one input tensor, output a
// fixed I64 count (CountNonZero / CountZero / MatchCondition's tally) rather
// than BOOL -- the output dtype never follows the input's own type.
KernelTypeSignature countSignature(int numInputs, uint32_t inputs) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), inputs);
  signature.output = KDT_I64;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.bodyDescribes = true;
  if ((inputs & KDT_INTEGER_TYPES) != 0) signature.compute = KernelComputeType::INTEGRAL;
  return signature;
}

// A count's per-element indicator: the comparison runs in the row's compute
// type (the input's aggregate), the 1 / 0 it contributes is the INT64 position
// carrier (markPositionCarrierConst), so the SUM counts exactly in the INT64
// region (needsReducePosition, ReduceContract.cpp's reduceProgramOf) -- never
// a float count, inexact past 2^24, nor an element truncated to INT64 first.
Expr countIndicator(ExprGraph& g, const Expr& condition) {
  const Expr one = g.c(1.0);
  const Expr zero = g.c(0.0);
  g.markPositionCarrierConst(one);
  g.markPositionCarrierConst(zero);
  return select(condition, one, zero);
}

// An integer predicate signature the body does not state: a classifier whose
// body tests against infinity, a constant no integer type holds.
KernelTypeSignature undescribedIntegerPredicateSignature(int numInputs) {
  KernelTypeSignature signature = predicateSignature(numInputs, KDT_INTEGER_TYPES);
  signature.bodyDescribes = false;
  signature.note = "the same functor in the integer storage type";
  return signature;
}

// REDUCE3's two coequal data streams (x, y) always share one storage type --
// native's BUILD_DOUBLE_SELECTOR(xType, zType, Reduce3, ..., SD_COMMON_TYPES,
// SD_FLOAT_TYPES) cross-multiplies X over every common type against Z over
// every float type independently, but every op_logic/op body in ops.h computes
// the per-element term in X's own arithmetic type and only casts the final
// value to Z (e.g. EuclideanDistance: `static_cast<Y>((d1 - d2) * (d1 - d2))`
// -- the subtraction happens in X, not Y). Over float X that means Z can only
// equal X here (SAME_AS_INPUT0, NATIVE_FLOAT): claiming a wider independent
// cast than the body performs is unsound under ADR-0141. Over integer/bool X,
// reduce3AggregateSignature below claims the independent-Z half of that same
// native cross product, matching OUTPUT_AGGREGATE's own documented contract.
KernelTypeSignature reduce3FloatSignature(uint32_t floatMask) {
  KernelTypeSignature signature;
  signature.inputs.assign(2, floatMask);
  signature.output = floatMask;
  signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  signature.compute = KernelComputeType::NATIVE_FLOAT;
  signature.sameInputTypes = true;
  signature.bodyDescribes = true;
  return signature;
}

// reduce3FloatSignature's integer/bool twin: x and y share one integer or
// bool storage type (bool groups here, not with the float signature above,
// because native's Z range is always SD_FLOAT_TYPES -- there is no bool-in/
// bool-out reduce3 instantiation for SAME_AS_INPUT0 to claim); the body
// computes in that shared type and the output is an independently chosen
// float type, exactly OUTPUT_AGGREGATE's AggregateType<Z> contract
// (reduce_float.hpp's InterType) that validateSignature enforces.
KernelTypeSignature reduce3AggregateSignature(uint32_t integerOrBoolMask, uint32_t outputFloatMask) {
  KernelTypeSignature signature;
  signature.inputs.assign(2, integerOrBoolMask);
  signature.output = outputFloatMask;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT_AGGREGATE;
  signature.sameInputTypes = true;
  signature.bodyDescribes = true;
  return signature;
}

// A broadcastable BroadcastBoolOpsTuple op: one functor of (x, y) to BOOL over
// operands of one type, which is all these signatures state. Native converts
// operands of two types to one first, by a rule that reads their shapes;
// dispatch states that call as cast nodes and this row over one type
// (RowDispatchSelect.cpp describeMixedTypePredicateCall).
KernelSpecBuilder binaryPredicateRow(const char* op, KernelCategory category, uint64_t traits) {
  KernelSpecBuilder builder(op);
  builder.category(category)
      .traits(traits)
      .inputs(2)
      .dtypes(KDT_COMMON_TYPES)
      .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
      .signature(predicateSignature(2, KDT_INTEGER_TYPES));
  return builder;
}

constexpr uint64_t kComparisonTraits = kBinaryTraits | ops::OP_TRAIT_COMPARISON;
constexpr uint64_t kLogicalTraits = kBinaryTraits | ops::OP_TRAIT_LOGICAL;

// LegacyScalarBoolOp: DECLARE_COMPARISON_OP's d1 OP d2 to BOOL, with x and the
// scalar (input 1) converted to scalarBoolOpComputeType first; a scalar whose
// type differs from x's widens the comparison, which
// builtinWidenedScalarBoolSignature states (a bool or integer x against a
// DOUBLE scalar compares in DOUBLE).
KernelSpecBuilder legacyComparisonRow(const char* functor, int opNum) {
  auto builder = legacyRow("scalar_bool", graph::LEGACY_SCALAR_BOOL, functor, opNum, COMPARISON);
  builder.inputs(2)
      .traits(kComparisonTraits)
      .dtypes(KDT_COMMON_TYPES)
      .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
      .signature(predicateSignature(2, KDT_INTEGER_TYPES))
      .signature(builtinWidenedScalarBoolSignature());
  return builder;
}

// LegacyTransformBoolOp: TransformBool<X, bool> of one functor of x, X over
// SD_COMMON_TYPES. A bool reads 0 or 1, which every classifier below states
// exactly. `integerDescribed` when the body also states the integer functor:
// an integer is never NaN or infinite.
KernelSpecBuilder legacyClassifierRow(const char* functor, int opNum, bool integerDescribed) {
  auto builder = legacyRow("transform_bool", graph::LEGACY_TRANSFORM_BOOL, functor, opNum, UNARY);
  builder.dtypes(integerDescribed ? KDT_COMMON_TYPES : KDT_FLOAT_TYPES | KDT_BOOL)
      .signature(predicateSignature(1, KDT_FLOAT_TYPES | KDT_BOOL))
      .signature(integerDescribed ? predicateSignature(1, KDT_INTEGER_TYPES)
                                  : undescribedIntegerPredicateSignature(1));
  return builder;
}

// |x| < +inf: false for NaN (an unordered compare) and for either infinity.
// Written without a literal infinity constant: no integer type holds +inf,
// and KernelSpec::validate's constant-validity check only runs for
// bodyDescribes signatures, so a backend compiling this body under INTEGRAL
// compute (the undescribed integer signature every MatchCondition-family op
// below declares) would materialize that constant with no representable
// value. x - x is NaN exactly when x is either infinity (inf - inf and
// -inf - -inf both are) and exactly 0 for every finite value or integer
// (the identity holds exactly under any fixed-width wraparound); ne(v, v) is
// this file's existing NaN test (see conditionModeTable's mode 9 and
// NormContract.cpp's `above`). That makes isFinite unconditionally true for
// every integer, matching the documented integer-storage semantics on
// IsFinite below.
Expr isFinite(Expr x) {
  Expr selfDifference = x - x;
  return logicalNot(logicalOr(ne(selfDifference, selfDifference), ne(x, x)));
}

// The And / Or / Xor functors with no params read static_cast<bool>(d): x != 0,
// so NaN is true, both zeros are false and a subnormal is true -- KernelExpr.h's
// truthy(), one ExprOp::TRUTH node every lane implements, instead of a CMP_NE
// whose operand may be an unwidened predicate.

// A selection signature: z is x or y, and x, y and z share the one float type
// `value`; the condition may be any type in `condition`.
KernelTypeSignature selectionSignature(uint32_t condition, uint32_t value) {
  KernelTypeSignature signature;
  signature.inputs = {condition, value, value};
  signature.sameInputTypes = false;
  signature.output = value;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.bodyDescribes = true;
  // Input 0 (the condition) is a predicate -- see
  // KernelTypeSignature::predicateInputs (KernelSpec.h).
  signature.predicateInputs = 1u << 0;
  return signature;
}

// A selection whose x, y and z share the one integer or bool type `value`,
// and whose condition may be any common type. The condition is a declared
// predicate (selectionSignature's predicateInputs), so every lane reads it
// unwidened in its own type C and truthy() resolves `cond != (C)0` there -- a
// wide integer or float condition is never forced through a lossy
// truncation/cast into `value`.
KernelTypeSignature integralSelectionSignature(uint32_t value) {
  KernelTypeSignature signature = selectionSignature(KDT_COMMON_TYPES, value);
  signature.compute = KernelComputeType::INTEGRAL;
  return signature;
}

// The signatures of z = truth(c) ? x : y where x, y and z share one type and
// the condition is a predicate of its own type: select and the three-input
// Where. Both ops declare input 0 ANY (select.cpp, where.cpp) and both call
// the one _whereElementWise helper, whose BUILD_DOUBLE_SELECTOR(
// condition.dataType(), x.dataType(), ...) resolves any condition storage type
// on CPU and CUDA alike, so there is one list and the two rows cannot state
// different condition types. select's row used to admit only BOOL or the
// value type: a select over FLOAT32 values with an INT32 or DOUBLE condition
// had no program on any lane ("MAP: select declares no signature for (I32,
// F32, F32) -> F32") while the same call of Where compiled.
//
// A DOUBLE condition beside a narrower float value type is among them: the
// condition is tested in DOUBLE, never read in the values' compute type, so a
// condition below FLOAT32's range (1e-300) is true on every lane as in native.
std::vector<KernelTypeSignature> truthSelectionSignatures() {
  std::vector<KernelTypeSignature> signatures;
  for (uint32_t value : {KDT_F16, KDT_BF16, KDT_F32, KDT_F64})
    signatures.push_back(selectionSignature(KDT_COMMON_TYPES, value));
  // x, y and z integer or BOOL: z copies x's or y's storage unchanged through
  // the INTEGRAL compute/value path. KernelSpec::validate's boolean-root rule is
  // one-directional (a predicate body requires a BOOL output; a BOOL output
  // does not require a predicate body), so the value-routed BOOL output is not
  // misread as a predicate claim.
  for (uint32_t value : {KDT_I8, KDT_I16, KDT_I32, KDT_I64, KDT_U8, KDT_U16, KDT_U32, KDT_U64, KDT_BOOL})
    signatures.push_back(integralSelectionSignature(value));
  return signatures;
}

// `inputs` float inputs of independent types, each widened to FLOAT32, or to
// DOUBLE when any is double (AggregateType<promote_type<...>> in the native
// helpers), and the result stored in input 0's type.
KernelTypeSignature promotedSignature(int inputs) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(inputs), KDT_FLOAT_TYPES);
  signature.sameInputTypes = false;
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  signature.compute = KernelComputeType::PROMOTED;
  signature.bodyDescribes = true;
  return signature;
}

// paged_kv_append has four independently typed floating payload tensors and
// two INT32 runtime address tensors. Output 0 is exactly the key pool type.
// The row's aggregate dtypes mask describes the native data/output type axis
// (input 0 / output 0); indexInputs below keeps the INT32 metadata contract
// attached to operands 4 and 5 without advertising INT32 payload support.
KernelTypeSignature pagedKvAppendSignature() {
  KernelTypeSignature signature;
  signature.inputs = {KDT_FLOAT_TYPES, KDT_FLOAT_TYPES, KDT_FLOAT_TYPES, KDT_FLOAT_TYPES, KDT_I32, KDT_I32};
  signature.indexInputs = (1u << 4) | (1u << 5);
  signature.sameInputTypes = false;
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  signature.compute = KernelComputeType::PROMOTED;
  signature.note = "independent pool/entry float types with INT32 live page and context indices";
  return signature;
}

// Input 0 and the output share the one float type `x`; input 1 may be any
// float type and converts to x's (static_cast<X>) before the arithmetic,
// which runs in x's type.
KernelTypeSignature convertedOperandSignature(uint32_t x) {
  KernelTypeSignature signature;
  signature.inputs = {x, KDT_FLOAT_TYPES};
  signature.sameInputTypes = false;
  signature.output = x;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT;
  signature.bodyDescribes = true;
  return signature;
}

// A reduction gradient's x (input 0) and gradI share the one float type `x`;
// gradO (input 1) may be any type and converts to x's before the arithmetic,
// as reduce_sum_bp/reduce_mean_bp/reduce_norm1_bp convert it before their
// broadcast (reduce_sum.cpp).
KernelTypeSignature convertedGradientSignature(uint32_t x) {
  KernelTypeSignature signature = convertedOperandSignature(x);
  signature.inputs[1] = KDT_COMMON_TYPES;
  return signature;
}

// One integer-storage input converts to the output's independent float type
// (OUTPUT compute: the NATIVE_FLOAT contract of that type), the unary analog
// of convertedOperandSignature's binary cast -- a transform_float-style
// idiom: a one-argument float functor is authored once and an integer
// operand widens into the output's float type before it runs, rather than
// needing its own body. Never overlaps a same-row builtinNativeFloatSignature
// variant (input 0's mask there is SD_FLOAT_TYPES; here it is
// SD_INTEGER_TYPES).
KernelTypeSignature integerInputFloatOutputSignature(int numInputs) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), KDT_INTEGER_TYPES);
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT;
  signature.bodyDescribes = true;
  return signature;
}

// Input 0 is one SD_INTEGER_TYPES storage type; input 1 is `input1Mask`,
// independent of input 0's. Both convert to the output's type before the
// body's arithmetic runs. The output MUST be a pure SD_FLOAT_TYPES mask:
// KernelSpec::validate()'s bodyDescribes contract (KernelSpec.cpp, the
// "claims the body for a non-float output" check) rejects any OUTPUT-compute
// signature whose output mixes in an integer bit, because OUTPUT compute's
// whole semantic is "convert every input, regardless of its own storage
// type, into the float type the output already is, then run the body" --
// there is no legal way for that body to also hand back an integer-typed
// result. realdiv's I32-x slot is the motivating case: an integer input 0
// paired with an independently-typed input 1 (SD_INTEGER_TYPES or
// SD_FLOAT_TYPES) both widen into the division and the quotient is stored
// to the output's own float type (realdiv's native contract is ANY/ANY
// input -> ALL_FLOATS output only). This helper must never be reused for an
// op whose native DECLARE_TYPES/kernel instantiation rejects integer input
// outright (biasadd does -- see the removed call at its row below; its
// BUILD_DOUBLE_SELECTOR kernel instantiation is SD_FLOAT_TYPES x
// SD_FLOAT_TYPES only, so an integer x is a request native itself rejects,
// not one it "generalizes to").
KernelTypeSignature integerOperand0IndependentOutputSignature(uint32_t input1Mask) {
  KernelTypeSignature signature;
  signature.inputs = {KDT_INTEGER_TYPES, input1Mask};
  signature.sameInputTypes = false;
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.compute = KernelComputeType::OUTPUT;
  signature.bodyDescribes = true;
  return signature;
}

constexpr uint32_t kNonFloat32Types = KDT_F16 | KDT_BF16 | KDT_F64;

// fusedGELU_ / fusedGELUBackward_: sigmoid(1.702 * x) in AggregateType<T>, the
// KernelExpr compute type, with the double literal 1.702.
Expr fusedGeluSigmoid(Expr x) { return 1.0 / (1.0 + sdExp(-math::kernel::kFastGeluScale * x)); }

// LegacyTransformSameOp: SD_COMMON_TYPES in, z == x. The body states the float
// and integer instantiations; `boolNote` states what the functor does in bool
// storage.
KernelSpecBuilder legacySameRow(const char* functor, int opNum, const char* boolNote) {
  auto builder = legacyRow("transform_same", graph::LEGACY_TRANSFORM_SAME, functor, opNum, UNARY);
  builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
      .signature(builtinNativeFloatSignature(1))
      .signature(builtinIntegerSignature(1))
      .signature(builtinBoolSignature(1, boolNote));
  return builder;
}

// Legacy TransformSame bit-exact copy rows (Identity, Copy): category IDENTITY so a same-length call routes to
// describeCast's storage-only copy (preserving NaN payloads/sign bits at HALF/BF16 without widening to F32).
KernelSpecBuilder legacyCopyRow(const char* functor, int opNum, const char* boolNote) {
  auto builder = legacyRow("transform_same", graph::LEGACY_TRANSFORM_SAME, functor, opNum, KernelCategory::IDENTITY);
  builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
      .signature(builtinNativeFloatSignature(1))
      .signature(builtinIntegerSignature(1))
      .signature(builtinBoolSignature(1, boolNote));
  return builder;
}

constexpr const char* kBoolIdentity = "identity on bool storage";
constexpr double kNativeE = 2.71828182845904523536;  // M_E, rounded to T where native does

// Each derivative equation below is the T-rounded functor value, every
// T-typed operation rounded to storage left to right as native evaluates it,
// so a legacy row and a backprop row that multiplies it by dL/dz bind one
// statement of the math.

// sd_softsignderivative<T, T>: y = (T)1 + |x|; (T)1 / (y * y).
Expr softSignDerivativeEquation(Expr x) {
  auto y = storageRound(1.0 + abs(x));
  return storageRound(1.0 / storageRound(y * y));
}

// HardSigmoidDerivative: -2.5 <= x <= 2.5 ? (T)0.2f : 0.
Expr hardSigmoidDerivativeEquation(Expr x) {
  auto* g = x.graph();
  return select(logicalAnd(x >= -2.5, x <= 2.5), storageRound(g->c(static_cast<double>(0.2f))), g->c(0.0));
}

// HardTanhDerivative: -1 <= x <= 1 ? 1 : 0.
Expr hardTanhDerivativeEquation(Expr x) {
  auto* g = x.graph();
  return select(logicalAnd(x >= -1.0, x <= 1.0), g->c(1.0), g->c(0.0));
}

// RectifiedTanhDerivative: x > 0 ? sd_tanhderivative<T, T>(x) : 0.
Expr rectifiedTanhDerivativeEquation(Expr x) {
  return select(x > 0.0, tanhDerivativeEquation(x), x.graph()->c(0.0));
}

// Cube: x * x * x. Integer storage wraps at each product as the truncating
// store does, so the INTEGRAL body is exact too.
Expr cubeEquation(Expr x) { return storageRound(storageRound(x * x) * x); }

// CubeDerivative / cube_bp's lambda: (T)3 * x * x.
Expr cubeDerivativeEquation(Expr x) { return storageRound(storageRound(3.0 * x) * x); }

// TimesOneMinus / SpecialDerivative: x * ((T)1 - x).
Expr timesOneMinusEquation(Expr x) { return storageRound(x * storageRound(1.0 - x)); }

// RationalTanh's argument: ((T)2 / (T)3) * x.
Expr rationalTanhArgument(Expr x) { return storageRound(storageRound(2.0 / x.graph()->c(3.0)) * x); }

// RationalTanh's denominator: (T)1 + |dis| + dis * dis + (T)1.41645f * sd_pow(dis, 4). A square
// in the derivative functors is one product (ops.h): pow(v, 2) is folded to it by GCC and LLVM,
// and powf is not correctly rounded.
Expr rationalTanhDenominator(Expr dis) {
  auto k = storageRound(dis.graph()->c(static_cast<double>(1.41645f)));
  auto low = storageRound(storageRound(1.0 + abs(dis)) + storageRound(dis * dis));
  return storageRound(low + storageRound(k * storageRound(pow(dis, 4.0))));
}

// RationalTanh: (T)1.7159f * (sd_sgn(dis) * ((T)1 - (T)1 / denominator)).
Expr rationalTanhEquation(Expr x) {
  auto* g = x.graph();
  auto dis = rationalTanhArgument(x);
  auto magnitude = storageRound(1.0 - storageRound(1.0 / rationalTanhDenominator(dis)));
  auto scale = storageRound(g->c(static_cast<double>(1.7159f)));
  return storageRound(scale * storageRound(sgnEquation(dis) * magnitude));
}

// RationalTanhDerivative: a = denominator;
// tDeriv = ((T)1 + sd_sign(dis) * ((T)2 * dis + (T)4 * (T)1.41645f * sd_pow(dis, 3))) / (a * a);
// (T)1.7159f * ((T)2 / (T)3) * tDeriv.
Expr rationalTanhDerivativeEquation(Expr x) {
  auto* g = x.graph();
  auto dis = rationalTanhArgument(x);
  auto a = rationalTanhDenominator(dis);
  auto k = storageRound(g->c(static_cast<double>(1.41645f)));
  auto cubic = storageRound(storageRound(4.0 * k) * storageRound(pow(dis, 3.0)));
  auto slope = storageRound(materializedSum(storageRound(2.0 * dis), cubic));
  auto numerator = storageRound(1.0 + storageRound(sgnEquation(dis) * slope));
  auto tDeriv = storageRound(numerator / storageRound(a * a));
  auto scale = storageRound(storageRound(g->c(static_cast<double>(1.7159f))) * storageRound(2.0 / g->c(3.0)));
  return storageRound(scale * tDeriv);
}

// One signature over a subset of the integer types, every tensor in one of
// them, computed in that type (INTEGRAL). Described when `note` is empty, as
// floatSubsetSignature.
KernelTypeSignature integerSubsetSignature(int numInputs, uint32_t types, std::string note = {}) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), types);
  signature.output = types;
  signature.compute = KernelComputeType::INTEGRAL;
  signature.bodyDescribes = note.empty();
  signature.note = std::move(note);
  return signature;
}

// A predicate signature over `inputs` that the body does not state.
KernelTypeSignature undescribedPredicateSignature(int numInputs, uint32_t inputs, std::string note) {
  KernelTypeSignature signature = predicateSignature(numInputs, inputs);
  signature.bodyDescribes = false;
  signature.note = std::move(note);
  return signature;
}

// predicateSignature's STORAGE-compute twin: the same predicate shape
// (independent BOOL output, ANY_IN_MASK), but the body is proven to
// evaluate entirely in the operand's own declared storage type, with no
// NATIVE_FLOAT promotion step first (KernelSpec.h's STORAGE doc comment;
// Family 5's native evidence is ops.h's Epsilon::op_logic / MatchCondition,
// whose comparison -- including the comparison constant -- runs in X, the
// storage type itself, never promoted). `inputs` must not intersect
// KDT_INTEGER_TYPES: predicateSignature would otherwise set compute =
// INTEGRAL first, which this then overwrites, silently discarding that
// claim -- STORAGE is for the F16/BF16/BOOL (and other non-promoted)
// shapes Family 5 actually needs, never the integer placeholder (which
// predicateSignature(numInputs, KDT_INTEGER_TYPES) describes as INTEGRAL
// on its own, no STORAGE override needed).
KernelTypeSignature predicateSignatureWithCompute(int numInputs, uint32_t inputs, KernelComputeType compute) {
  KernelTypeSignature signature = predicateSignature(numInputs, inputs);
  signature.compute = compute;
  signature.bodyDescribes = true;
  return signature;
}

// The all-T float signature computed in DOUBLE: the functor widens every
// operand to double, or to int, which double holds.
KernelTypeSignature doubleFloatSignature(int numInputs) {
  KernelTypeSignature signature = builtinNativeFloatSignature(numInputs);
  signature.compute = KernelComputeType::DOUBLE;
  return signature;
}

// The storage types static_cast<int> holds every value of, and those whose
// every bit survives the round trip through int.
constexpr uint32_t kIntHeldTypes = KDT_I8 | KDT_I16 | KDT_I32 | KDT_U8 | KDT_U16;
constexpr uint32_t kIntBitTypes = kIntHeldTypes | KDT_U32;
constexpr const char* kIntConverted = "the functor on operands converted to int, which does not hold the storage type";

// truncatediv / truncatemod / reversemod (ops.h truncateDivide / truncateRemainder), whether a
// legacy SCALAR tuple, a broadcastable declarable, or a PAIRWISE_TRANSFORM row runs them. Over
// float storage the functor truncates each operand and computes in DOUBLE, whose quotient of two
// ints truncates to C's, and which is defined at the zero divisors and out-of-int operands where
// the int form traps. Over every integer storage type -- including U32/I64/U64/BOOL, which int32
// cannot hold -- the body (truncateDivEquation / truncateModEquation, both built from
// ExprOp::TRUNC) runs at the operand's own integral compute width: TRUNC is the identity under
// INTEGRAL compute (KernelExpr.h's contract), so the resulting DIV/FMOD-style composition is
// exact at full storage width, matching native's sd_quotient<calc_type>/p_fmod<calc_type> (no
// int32 narrowing on either side).
KernelSpecBuilder withTruncatingIntegralSignatures(KernelSpecBuilder builder) {
  builder.dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
      .signature(doubleFloatSignature(2))
      .signature(integerSubsetSignature(2, KDT_INTEGER_TYPES | KDT_BOOL));
  return builder;
}

// The LEGACY_SCALAR form also takes a bool or integer x against a scalar tArg x
// does not hold, widened to DOUBLE (ADR-0140, builtinWidenedScalarSignature); the
// shared helper above serves the pairwise and broadcastable rows, which have no
// scalar operand, so the signature is attached here.
KernelSpecBuilder legacyTruncatingIntegralRow(const char* functor, int opNum) {
  auto builder = legacyRow("scalar", graph::LEGACY_SCALAR, functor, opNum, BINARY);
  builder.inputs(2);
  return withTruncatingIntegralSignatures(builder).signature(builtinWidenedScalarSignature());
}

// LogicalAnd / LogicalOr / LogicalXor of the scalar, pairwise and broadcast
// families -- the same-type (non-bool-output) forms, distinct from the
// *_BOOL families' And/Or/Xor, which return BOOL: (Z)(x OP y), an integer or
// bool operand at its own width (ops.h bitwiseOperand) and a float operand
// converted to a saturated int. Over integer and bool storage the body is the
// bitwise op in the storage type: explicitly for the types below, and for
// INT64 / UINT64 / BOOL wherever the registry computes that the body describes
// them (resolveComputedIntegralDescription). Over float storage the same body
// is that saturated-int form under NATIVE_FLOAT compute
// (composeFloatBitwiseOperandGraph, which describeMap applies). The
// LEGACY_SCALAR form also takes a bool or integer x against a scalar tArg x
// does not hold (ADR-0140, builtinWidenedScalarSignature): native runs the
// functor at T = DOUBLE there (LegacyScalarOp.cpp execScalarInType), where
// bitwiseOperand saturates both double operands to int -- the same composed
// body at DOUBLE storage.
KernelSpecBuilder legacyIntBitwiseRow(const char* family, int familyCode, const char* functor, int opNum) {
  auto builder = legacyRow(family, familyCode, functor, opNum, BINARY);
  builder.inputs(2).dtypes(kIntBitTypes | KDT_FLOAT_TYPES)
      .signature(integerSubsetSignature(2, kIntBitTypes))
      .signature(integerSubsetSignature(2, KDT_I64 | KDT_U64 | KDT_BOOL, kIntConverted))
      .signature(floatSubsetSignature(2, KDT_FLOAT_TYPES));
  if (familyCode == graph::LEGACY_SCALAR) builder.signature(builtinWidenedScalarSignature());
  return builder;
}

// LegacyScalarBoolOp computed in x's type, exact at every storage the body
// actually proves: FLOAT32/DOUBLE under NATIVE_FLOAT (both equal their own
// storage there, so this body's claim is unconditional); F16/BF16/BOOL
// under STORAGE (Family 5: the comparison, including its own constant,
// evaluates entirely in the operand's own storage type -- ops.h's
// Epsilon::op_logic / MatchCondition both do this -- never promoted to
// FLOAT32 first, KernelSpec.h's STORAGE doc comment); the integer storage
// types only when `integerDescribed` (true exactly when the shared body
// embeds no non-integer constant -- matchConditionEquation's constants are
// all small integers, proven already by MatchConditionBool's own identical
// body; Epsilon's epsilonEquation embeds the literal 1e-5, which no
// integer type holds, so Epsilon's own call always passes false here).
KernelSpecBuilder legacyWideComparisonRow(const char* functor, int opNum, bool integerDescribed) {
  auto builder = legacyRow("scalar_bool", graph::LEGACY_SCALAR_BOOL, functor, opNum, COMPARISON);
  builder.inputs(2)
      .traits(kComparisonTraits)
      .dtypes(KDT_F32 | KDT_F64 | KDT_F16 | KDT_BF16 | KDT_BOOL |
              (integerDescribed ? static_cast<uint32_t>(KDT_INTEGER_TYPES) : 0u))
      .signature(predicateSignature(2, KDT_F32 | KDT_F64))
      .signature(predicateSignatureWithCompute(2, KDT_F16 | KDT_BF16 | KDT_BOOL, KernelComputeType::STORAGE))
      .signature(integerDescribed ? predicateSignature(2, KDT_INTEGER_TYPES)
                                   : undescribedIntegerPredicateSignature(2))
      .signature(builtinWidenedScalarBoolSignature());
  return builder;
}

// LegacyBroadcastBoolOp / LegacyPairwiseBoolOp: x and y (two arrays, not a
// scalar) produce a BOOL over SD_COMMON_TYPES -- the two-array twin of
// legacyComparisonRow above, for a (family, opNum) with no array-only
// canonical predicate row to alias onto (Epsilon, MatchCondition and Not all
// need a shape no existing "equals"/"greater"/... row states).
KernelSpecBuilder legacyArrayBoolRow(const char* family, int familyCode, const char* functor, int opNum) {
  auto builder = legacyRow(family, familyCode, functor, opNum, COMPARISON);
  builder.inputs(2)
      .traits(kComparisonTraits)
      .dtypes(KDT_COMMON_TYPES)
      .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
      .signature(predicateSignature(2, KDT_INTEGER_TYPES));
  return builder;
}

// legacyArrayBoolRow's Epsilon / MatchCondition twin: the array-pair shape
// of legacyWideComparisonRow above, same per-storage description (`integerDescribed`
// has the identical meaning and the identical Epsilon/MatchCondition split).
KernelSpecBuilder legacyArrayWideBoolRow(const char* family, int familyCode, const char* functor, int opNum,
                                         bool integerDescribed) {
  auto builder = legacyRow(family, familyCode, functor, opNum, COMPARISON);
  builder.inputs(2)
      .traits(kComparisonTraits)
      .dtypes(KDT_F32 | KDT_F64 | KDT_F16 | KDT_BF16 | KDT_BOOL |
              (integerDescribed ? static_cast<uint32_t>(KDT_INTEGER_TYPES) : 0u))
      .signature(predicateSignature(2, KDT_F32 | KDT_F64))
      .signature(predicateSignatureWithCompute(2, KDT_F16 | KDT_BF16 | KDT_BOOL, KernelComputeType::STORAGE))
      .signature(integerDescribed ? predicateSignature(2, KDT_INTEGER_TYPES)
                                   : undescribedIntegerPredicateSignature(2));
  return builder;
}

Expr truncated(Expr x) { return x.graph()->unary(ExprOp::TRUNC, x); }

// pairwise / scalar FloorMod: m = sd_fmod(x, y); (x < 0) == (y < 0) ? m : sd_fmod((T)(m + y), y).
// fmod is exact, so only the sum rounds.
Expr floorModEquation(Expr x, Expr y) {
  auto* g = x.graph();
  auto m = g->binary(ExprOp::FMOD, x, y);
  auto xNegative = x < 0.0;
  auto yNegative = y < 0.0;
  auto sameSign =
      logicalOr(logicalAnd(xNegative, yNegative), logicalAnd(logicalNot(xNegative), logicalNot(yNegative)));
  return select(sameSign, m, g->binary(ExprOp::FMOD, storageRound(m + y), y));
}

// TruncateDiv: (int)x / (int)y, truncated toward zero. int has no -0, so the
// sum with +0 turns a negative-zero quotient positive.
Expr truncateDivEquation(Expr x, Expr y) { return truncated(truncated(x) / truncated(y)) + 0.0; }

// TruncateMod / ReverseMod: (int)a % (int)b, the remainder taking a's sign. A
// zero remainder is a difference of equal values, +0 as int's.
Expr truncateModEquation(Expr a, Expr b) {
  auto ta = truncated(a);
  auto tb = truncated(b);
  return ta - truncated(ta / tb) * tb;
}

// PowDerivative: y * sd_pow<T, T, T>(x, y - (T)1), the power a T.
Expr powDerivativeEquation(Expr x, Expr y) { return y * storageRound(pow(x, storageRound(y - 1.0))); }

// ReplaceNans: a NaN x becomes y.
Expr replaceNansEquation(Expr x, Expr y) { return select(ne(x, x), y, x); }

// Epsilon: |x - y| as a T, at most eps or (T)1e-5.
Expr epsilonEquation(Expr x, Expr y, Expr eps) {
  auto absDiff = abs(x - y);
  return logicalOr(absDiff <= eps, absDiff <= x.graph()->c(1e-5));
}

// Legacy LogicalNot: !((int)x && (int)y) as 1 or 0, a float operand truncated
// as a float (ops.h truncatesNonZero), so NaN and the infinities are nonzero.
Expr legacyLogicalNotEquation(Expr x, Expr y) {
  auto zero = x.graph()->c(0.0);
  auto both = logicalAnd(ne(truncated(x), zero), ne(truncated(y), zero));
  return select(both, zero, x.graph()->c(1.0));
}

// SafeDivide / DivideNoNan (y == 0) and Xdivy (x == 0): 0 where `zero`
// holds, else x / y. The select evaluates both arms, so the divisor is 1
// where `zero` holds: no lane divides by the zero the functor never divides by.
Expr guardedDivideEquation(Expr zero, Expr x, Expr y) {
  auto* g = x.graph();
  return select(zero, g->c(0.0), x / select(zero, g->c(1.0), y));
}

Expr divideNoNanEquation(Expr x, Expr y) { return guardedDivideEquation(eq(y, y.graph()->c(0.0)), x, y); }

Expr xdivyEquation(Expr x, Expr y) { return guardedDivideEquation(eq(x, x.graph()->c(0.0)), x, y); }

// Xlogy / Xlog1py: x == 0 ? 0 : x * sd_log(y) / x * sd_log1p(y), the log a T.
Expr xlogyEquation(Expr x, Expr y) {
  auto* g = x.graph();
  return select(eq(x, g->c(0.0)), g->c(0.0), x * storageRound(logEquation(y)));
}

Expr xlog1pyEquation(Expr x, Expr y) {
  auto* g = x.graph();
  return select(eq(x, g->c(0.0)), g->c(0.0), x * storageRound(sdLog1p(y)));
}

// Step / RELUDerivative: x > y ? 1 : 0.
Expr stepEquation(Expr x, Expr y) {
  auto* g = x.graph();
  return select(x > y, g->c(1.0), g->c(0.0));
}

// sd_isinf: either infinity. Written without a literal infinity constant for
// the same reason as isFinite above (no integer type holds it, and the
// INTEGRAL compute path for the undescribed integer signature never gets
// KernelSpec::validate's constant-validity check): x - x is NaN for either
// infinity and 0 for everything else, so excluding x itself being NaN
// (NaN - NaN is also NaN) leaves exactly the two infinities. Unconditionally
// false for every integer, matching the documented integer-storage semantics
// on IsInf below.
Expr isInfinite(Expr x) {
  Expr selfDifference = x - x;
  return logicalAnd(ne(selfDifference, selfDifference), logicalNot(ne(x, x)));
}

// static_cast<int> of a T-typed mode parameter (scalar params reach the body
// already rounded to their storage type).
Expr conditionMode(Expr param) { return truncated(param); }

// Integer storage decides the tolerance and magnitude modes exactly, as native's
// conditionHolds does (ops.h integerWithinTolerance / integerMagnitudeOrder,
// ADR-0174). Under INTEGRAL compute ABS is sd_abs<T, T>, so |MIN| narrows back to
// MIN, and v - compare wraps at the compute width (INT8 127 vs -1 computes 128,
// which the ABS call boundary narrows to -128): a lane reading either directly
// said |MIN| < 5 and "MAX is within 0 of -1". The graph carries no dtype, so the
// compute type's class is read from its own arithmetic: integer division
// truncates 1 / 2 to 0, and 0 - 1 is negative unless the type is unsigned. A
// float compute type keeps the IEEE formulas unchanged (NaN included).
Expr integralCompute(ExprGraph* g) { return ne((g->c(1.0) / g->c(2.0)) * g->c(2.0), g->c(1.0)); }
Expr signedCompute(ExprGraph* g) { return (g->c(0.0) - g->c(1.0)) < g->c(0.0); }

// `exact` under a signed integral compute type (INT8 / INT16 / UINT8 / UINT16 / BOOL
// promote to INT32 there), `plain` otherwise: a float type, and an unsigned type at
// its own width, where |v| is v and the plain magnitude formulas are already exact.
Expr signedIntegralOr(ExprGraph* g, Expr exact, Expr plain) {
  const Expr exactClass = logicalAnd(integralCompute(g), signedCompute(g));
  return logicalOr(logicalAnd(exactClass, exact), logicalAnd(logicalNot(exactClass), plain));
}

// The magnitude tests |v| OP compare. For a signed integer -|v| is exact over
// [MIN, 0] (v itself when negative, -v otherwise), so |v| < compare is
// -|v| > -compare once compare >= 0; a negative compare decides each test
// outright, as integerMagnitudeOrder does.
enum class MagnitudeTest { LESS, GREATER, LESS_EQUAL, GREATER_EQUAL, EQUAL };
Expr magnitudeHolds(Expr v, Expr compare, MagnitudeTest test) {
  auto* g = v.graph();
  const Expr zero = g->c(0.0);
  const Expr negMagnitude = select(v < zero, v, -v);
  const Expr negCompare = -compare;
  const Expr compareNonNegative = compare >= zero;
  const Expr magnitude = abs(v);
  switch (test) {
    case MagnitudeTest::LESS:
      return signedIntegralOr(g, logicalAnd(compareNonNegative, negMagnitude > negCompare), magnitude < compare);
    case MagnitudeTest::GREATER:
      return signedIntegralOr(g, logicalOr(logicalNot(compareNonNegative), negMagnitude < negCompare),
                              magnitude > compare);
    case MagnitudeTest::LESS_EQUAL:
      return signedIntegralOr(g, logicalAnd(compareNonNegative, negMagnitude >= negCompare), magnitude <= compare);
    case MagnitudeTest::GREATER_EQUAL:
      return signedIntegralOr(g, logicalOr(logicalNot(compareNonNegative), negMagnitude <= negCompare),
                              magnitude >= compare);
    case MagnitudeTest::EQUAL:
    default:
      return signedIntegralOr(g, logicalAnd(compareNonNegative, eq(negMagnitude, negCompare)), eq(magnitude, compare));
  }
}

// A key that descends as |x| grows and never overflows: -|x| (x itself when
// negative, -x otherwise) over [MIN, 0] for a signed integer and every float
// (NaN stays NaN), and UMAX - x for an unsigned compute type, which has no
// negative (0 - 1 wraps to UMAX there). AMax / AMin order magnitudes through it:
// under INTEGRAL compute ABS is sd_abs<T, T>, so |MIN| narrows back to MIN and
// abs ordered the largest magnitude as the smallest (ADR-0174).
Expr magnitudeKey(Expr x) {
  auto* g = x.graph();
  const Expr zero = g->c(0.0);
  const Expr allOnes = zero - g->c(1.0);
  return select(x < zero, x, select(signedCompute(g), -x, allOnes - x));
}

// The magnitude a magnitudeKey stands for, kept in its type as native's
// storedMagnitude keeps it: a float's |key|, an unsigned type's UMAX - key, and a
// signed integer's -key, where -MIN stays MIN's own bit pattern. The negation never
// sees MIN, so no lane overflows; the compute type's lowest value is c(-inf), as
// reduce_max's identity. The unsigned arm is chosen by signedness alone, the
// same test magnitudeKey makes: BOOL compute is unsigned but its arithmetic class
// probe does not read as integral, and its key is 1 - x there (allOnes - x under
// bool narrowing), so its inverse must be allOnes - key too, never |key|.
Expr magnitudeOfKey(Expr key) {
  auto* g = key.graph();
  const Expr zero = g->c(0.0);
  const Expr allOnes = zero - g->c(1.0);
  const Expr isLowest = eq(key, g->c(-std::numeric_limits<double>::infinity()));
  const Expr signedMagnitude = select(isLowest, key, zero - select(isLowest, zero, key));
  return select(signedCompute(g), select(integralCompute(g), signedMagnitude, abs(key)), allOnes - key);
}

// AMaxPairwise / AMinPairwise: the operand of larger / smaller magnitude, y on a
// tie, as native's magnitudeGreater orders them. A signed integral compute type
// compares -|x| exactly; a float and an unsigned type compare |x| as before.
Expr absMaxEquation(Expr x, Expr y) {
  auto* g = x.graph();
  const Expr zero = g->c(0.0);
  const Expr negX = select(x < zero, x, -x);
  const Expr negY = select(y < zero, y, -y);
  return select(signedIntegralOr(g, negX < negY, abs(x) > abs(y)), x, y);
}

Expr absMinEquation(Expr x, Expr y) {
  auto* g = x.graph();
  const Expr zero = g->c(0.0);
  const Expr negX = select(x < zero, x, -x);
  const Expr negY = select(y < zero, y, -y);
  return select(signedIntegralOr(g, negX > negY, abs(x) < abs(y)), x, y);
}

// |v - compare| <= eps without leaving the compute type. With a >= b: a negative
// a has b <= a < 0, so a - b cannot overflow; a non-negative a has a - eps >= -MAX,
// and a - eps <= b is a - b <= eps. A negative eps holds nothing. An unsigned type
// subtracts the smaller from the larger. A float type keeps |difference| <= eps
// (`difference` is v - compare as the caller rounds it).
Expr toleranceHolds(Expr v, Expr compare, Expr eps, Expr difference) {
  auto* g = v.graph();
  const Expr zero = g->c(0.0);
  auto aboveWithin = [&](Expr a, Expr b) {
    return logicalOr(logicalAnd(a < zero, a - b <= eps), logicalAnd(a >= zero, a - eps <= b));
  };
  const Expr signedWithin =
      logicalAnd(eps >= zero, logicalOr(logicalAnd(v >= compare, aboveWithin(v, compare)),
                                        logicalAnd(v < compare, aboveWithin(compare, v))));
  const Expr unsignedWithin =
      logicalOr(logicalAnd(v >= compare, v - compare <= eps), logicalAnd(v < compare, compare - v <= eps));
  const Expr integral = integralCompute(g);
  const Expr isSigned = signedCompute(g);
  const Expr integralWithin =
      logicalOr(logicalAnd(isSigned, signedWithin), logicalAnd(logicalNot(isSigned), unsignedWithin));
  return logicalOr(logicalAnd(integral, integralWithin), logicalAnd(logicalNot(integral), abs(difference) <= eps));
}

// The complement of toleranceHolds; a float type keeps |difference| > eps (false
// for a NaN difference, as native's sd_abs(value - compare) > eps is).
Expr toleranceFails(Expr v, Expr compare, Expr eps, Expr difference) {
  auto* g = v.graph();
  const Expr integral = integralCompute(g);
  return logicalOr(logicalAnd(integral, logicalNot(toleranceHolds(v, compare, eps, difference))),
                   logicalAnd(logicalNot(integral), abs(difference) > eps));
}

// Modes 0-11 of the condition table CompareAndSet, CompareAndSetTransform,
// MatchCondition and MatchConditionBool share (ops.h), testing v against
// compare and eps, each a T: 0 |v - compare| <= eps, 1 |v - compare| > eps,
// 2 v < compare, 3 >, 4 <=, 5 >=, 6 |v| < compare, 7 |v| > compare,
// 8 v infinite, 9 v NaN, 10 v == compare, 11 v != compare. `difference` is
// v - compare as a T. Every other mode tests `otherModes`, where each op
// states the rest of its table.
Expr conditionModeTable(Expr v, Expr difference, Expr compare, Expr eps, Expr mode, Expr otherModes) {
  auto* g = v.graph();
  const Expr conditions[] = {toleranceHolds(v, compare, eps, difference),
                             toleranceFails(v, compare, eps, difference),
                             v < compare,
                             v > compare,
                             v <= compare,
                             v >= compare,
                             magnitudeHolds(v, compare, MagnitudeTest::LESS),
                             magnitudeHolds(v, compare, MagnitudeTest::GREATER),
                             isInfinite(v),
                             ne(v, v),
                             eq(v, compare),
                             ne(v, compare)};
  Expr condition = otherModes;
  for (int m = 11; m >= 0; --m) condition = select(eq(mode, g->c(m)), conditions[m], condition);
  return condition;
}

// Modes 12-16 of the same table (ops.h simdOps::conditionHolds), every
// functor alike: 12 |v| >= compare, 13 |v| <= compare, 14 v finite (IEEE:
// NaN is not), 15 v not finite, 16 |v| == compare; any other mode holds
// nowhere. The functors used to state these modes each their own way
// (CompareAndSet read x at 12-14, 15 meant "infinite", CompareAndSetTransform's
// 14 returned the comparand, MatchCondition's unknown mode was bool(x)).
Expr conditionModeTail(Expr v, Expr compare, Expr mode) {
  auto* g = v.graph();
  auto finite = isFinite(v);
  return select(eq(mode, g->c(12.0)), magnitudeHolds(v, compare, MagnitudeTest::GREATER_EQUAL),
                select(eq(mode, g->c(13.0)), magnitudeHolds(v, compare, MagnitudeTest::LESS_EQUAL),
                       select(eq(mode, g->c(14.0)), finite,
                              select(eq(mode, g->c(15.0)), logicalNot(finite),
                                     logicalAnd(eq(mode, g->c(16.0)),
                                                magnitudeHolds(v, compare, MagnitudeTest::EQUAL))))));
}

}  // namespace

// MatchCondition / MatchConditionBool: the shared table over x. The body is a
// predicate: its output is BOOL, so STORAGE_ROUND has no op storage to target
// (KernelSpec::validate) and the difference stays in compute precision.
// CompareAndSet's numeric bodies keep their T round of it.
Expr matchConditionEquation(Expr x, Expr compare, Expr eps, Expr mode) {
  return conditionModeTable(x, x - compare, compare, eps, mode, conditionModeTail(x, compare, mode));
}

namespace {

// matchConditionEquation over scalar params [first, first + 3) (compare, eps,
// mode), false unless the invocation bound that tArg group: param first + 3
// is its scalarTArgGroupBound presence, native's null-extraParams no-match.
Expr matchConditionWhenBound(ExprGraph& g, Expr x, int first) {
  auto matched = matchConditionEquation(x, g.scalarParam(first), g.scalarParam(first + 1),
                                        conditionMode(g.scalarParam(first + 2)));
  // The presence flag (0 / 1) is read for its truth.
  return logicalAnd(truthy(g.scalarParam(first + 3)), matched);
}

}  // namespace

void registerOpTableKernelSpecs() {
  // Every registration below is attempted before registration fails, so one
  // run names each row that does not validate, not only the first.
  std::string err;
  std::string failures;
  auto require = [&err, &failures](bool ok) {
    if (!ok) failures += (failures.empty() ? "" : "; ") + err;
  };
  // dropout_bp: the forward mask is an INPUT (dropout.cpp:157), not regenerated, so this is a
  // 3-input elementwise gradient map. Input 0 names the output shape only (never read); inputs 1
  // (mask) and 2 (gradOut) are read. Native guards the whole file under OP_dropout (dropout.cpp:35).
  // helpers/cpu/dropout.cpp:159-171 dispatches dropoutGrad_<T> on gradIn's (the output's) type, so the product runs in
  // the output's float type with each operand converted into it: OUTPUT compute over an independent float output.
  auto dropoutBpSignature = []() {
    KernelTypeSignature s;
    s.inputs = {KDT_FLOAT_TYPES | KDT_INTEGER_TYPES, KDT_FLOAT_TYPES, KDT_FLOAT_TYPES};
    s.sameInputTypes = false;
    s.output = KDT_FLOAT_TYPES;
    s.outputRule = KernelOutputRule::ANY_IN_MASK;
    s.compute = KernelComputeType::OUTPUT;
    s.bodyDescribes = true;
    return s;
  };
#if NOT_EXCLUDED(OP_dropout)
  require(KernelSpecBuilder("dropout_bp")
      .category(BINARY)
      .inputs(3)
      .traits(ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_BACKWARD)
      // The v1 consumer mask names homogeneous all-T cells only (Log1p convention); an integer input 0 stays admitted
      // through the signature's own input mask.
      .dtypes(KDT_FLOAT_TYPES)
      .signature(dropoutBpSignature())
      .scalar("keepProb", 0, 0.5, true)
      // CONFIGURABLE_OP_IMPL(dropout_bp, 3, 1, false, 1, 1) declares one IArg (the forward's seed). The bp replays
      // the given mask and never reads it, but validateArguments rejects a call without it (Status::VALIDATION).
      .iArgDefault("seed", 0, 0)
      .indexSpaceInput(0)
      .sampleInputShapes({{4, 6}, {4, 6}, {4, 6}})
      .notes("out = gradOut * mask (dropout.cpp:155-176, dropOutFunctorBP scale 1.0). mask is input 1, not RNG-regenerated. Residual: native skips the mask when keepProb>=1 (needs B_ARG inverted, unreachable from a body); exact for forward-produced masks.")
      .body([](ExprGraph& g) { return g.input(2) * g.input(1); })
      .registerSpec(&err));
#endif

  // alpha_dropout_bp: the forward mask is an INPUT (dropout.cpp:225), not regenerated, so this is a
  // 3-input elementwise gradient map. Input 0 names the output shape only (never read). T_ARG(0) is keepProb,
  // T_ARG(1) is alpha. Native guards the whole file under OP_dropout (dropout.cpp:35).
  // dropoutGrad_<T> on gradIn's type (helpers/cpu/dropout.cpp:166-171), as dropout_bp above: OUTPUT compute.
  auto alphaDropoutBpSignature = []() {
    KernelTypeSignature s;
    s.inputs = {KDT_FLOAT_TYPES | KDT_INTEGER_TYPES, KDT_FLOAT_TYPES, KDT_FLOAT_TYPES};
    s.sameInputTypes = false;
    s.output = KDT_FLOAT_TYPES;
    s.outputRule = KernelOutputRule::ANY_IN_MASK;
    s.compute = KernelComputeType::OUTPUT;
    s.bodyDescribes = true;
    return s;
  };
#if NOT_EXCLUDED(OP_dropout)
  require(KernelSpecBuilder("alpha_dropout_bp")
      .category(BINARY)
      .inputs(3)
      .traits(ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_ACTIVATION | ops::OP_TRAIT_BACKWARD)
      // Homogeneous all-T cells only (Log1p convention); an integer input 0 stays admitted through the signature.
      .dtypes(KDT_FLOAT_TYPES)
      .signature(alphaDropoutBpSignature())
      .scalar("keepProb", 0, 0.5, true)
      .scalar("alpha", 1, 1.0, true)
      // Native CONFIGURABLE_OP_IMPL(alpha_dropout_bp, 3, 1, false, 4, 1) declares four TArgs and one IArg. The bp
      // reads only T_ARG(0..1) (dropout.cpp:230-231), but validateArguments rejects a call with fewer than four
      // TArgs or no IArg (Status::VALIDATION), so alphaPrime (2) and beta (3) are required like keepProb and alpha
      // (their sample values 0.0, 1.0 are never read), and the forward's seed IArg is supplied.
      .scalar("alphaPrime", 2, 0.0, true)
      .scalar("beta", 3, 1.0, true)
      .iArgDefault("seed", 0, 0)
      .indexSpaceInput(0)
      .sampleInputShapes({{4, 6}, {4, 6}, {4, 6}})
      .notes("out = alpha * gradOut * mask; keepProb>=1 drops the mask (dropout.cpp:242 nullptr). mask is input 1, not RNG-regenerated. inverted is false here.")
      .body([](ExprGraph& g) {
        // OUTPUT compute: every operation already runs in the output's type T, as dropoutGrad_<T> does.
        auto scaled = g.scalarParam(1) * g.input(2);
        return select(g.scalarParam(0) >= 1.0, scaled, scaled * g.input(1));
      })
      .registerSpec(&err));
#endif

  // prelu, biasadd, swish_mul_bp, select and Where have expression rows below.
  const std::vector<OpTableRow> rows = {
  // ── IDENTITY: the output is the input's value. assign, identity and
  // stop_gradient have their own rows below. broadcast_to's second input is
  // the target shape, not a value it reads: its forward of input 0 is the
  // BROADCAST layout program of that input (layoutDataInput 0), the one
  // shared program a layout lane runs instead of a per-op copy. ──
#if NOT_EXCLUDED(OP_broadcast_to)
      // broadcast_to.cpp:31-56: 2 real inputs (data, 1-D target shape vector);
      // shape rank<=1, length>=input rank. A literal shape equal to the
      // default {4,64} operand-0 sample keeps the broadcast trivially valid.
      withLiteralInt({"broadcast_to", IDENTITY, 2, MatmulExpansion::NONE, LayoutExpansion::BROADCAST},
                      {{1, {4, 64}, DataType::INT32, {2}}}),
#endif

  // Every UNARY_ELEMENTWISE / BINARY_ELEMENTWISE row carries a body
  // (ADR-0141's per-element-row validate() rule), so none is registered
  // body-less from this table. cross (a length-3 stencil along the last axis)
  // is a BINARY_ELEMENTWISE builder row next to mergeadd/mergemax whose body
  // reads through g.inputShifted (ExprOp::INPUT_SHIFTED, OP_TRAIT_OFFSET_READ).
  // lgamma/digamma/polygamma/igamma/igammac are builder rows after this
  // table's loop (their ALL_FLOATS mask needs the builder), with bodies from
  // the LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC intrinsics; IGAMMA/IGAMMAC's
  // data-dependent loops are ExprOp::BOUNDED_LOOP, which a lane maps or
  // rejects.

  // ── CAST -- float->integer destinations must implement the one shared saturating rule;
  //    see the KernelCategory::CAST doc comment in KernelSpec.h and types/saturating_cast.h ──
  // cast is not registered in this table: castTargetType()
  // (generic/datatypes/cast.cpp) unconditionally requires exactly one target
  // dtype in IArgs or DArgs -- see the block following
  // `for (const auto& row : rows) ...` below, same convention as the
  // DATA_MOVEMENT/SHAPE rows moved there earlier in this file.

  // ── MATMUL: each row states its op's arity (left, params, rights), which
  // describeMatmulContract requires of the slot. Slots built from the row --
  // matmul_bp's CONTRACT stages (describeMatmulBackwardSlots) and coverage
  // probes -- wire exactly this many inputs. ──
  // matmul itself is registered below (after this bulk array) and carries no
  // hand .dtypes() override: effectiveKernelSpecDtypes() derives its admitted
  // mask straight from matmul.cpp's DECLARE_TYPES ({ALL_FLOATS, ALL_INTS} on
  // both operands, no BOOL). This array's categoryRow() still sets
  // .dtypes(KDT_COMMON_TYPES) as the row's default, but that value is the
  // unrelated "v1 StableHLO consumer mask" field (KernelSpec.h) -- it plays no
  // part in admission for a resolvable CANONICAL row, so the aggregate-
  // initializer form used here needing no per-entry .dtypes() override is
  // not a gap.
  // rms_norm_linear is registered below (after this bulk array) with an
  // explicit .reduceBlock() call: its RMS_NORM_LINEAR expansion's leftPrologue
  // reads a SUM reduce pass (rmsNormLinearProgram, ContractTemplates.cpp), and
  // every lane's dispatchFoldOrder(RowProgramKind::MATMUL) unconditionally
  // calls kernel_templates::nativeOrderOf(*d.row, ...) when the matmul program
  // has passes -- see the identical "every normalization row needs a
  // reduceBlock" note a few hundred lines above (softmax_bp) -- which declines
  // with "states no reduction block to fold in" when row.reduceBlock.tiers is
  // empty. The aggregate-initializer rows in this array have no field to
  // carry it, so this row cannot stay here.
#if NOT_EXCLUDED(OP_fused_gemm_swiglu)
      // llm_ops.cpp:946-950 DECLARE_TYPES(fused_gemm_swiglu): setAllowedInputTypes({ALL_FLOATS})
      // only -- same KDT_COMMON_TYPES-vs-ALL_FLOATS mismatch as rms_norm_linear above.
      // llm_ops.cpp:853-860: x [..., K] rank >= 2, wGate and wUp both [K, N] rank 2, sharing one N
      // (silu(x @ wGate) * (x @ wUp)). The generic MATMUL default sample (categoryRow's own
      // [M,K]/[K,N]/[1,N] convention for a 3rd operand) gives wUp a bias-row shape [1, N], which
      // MatmulContract's multi-right check (every right operand [K, N] of one N) declines before
      // any vendor sees it -- an explicit [K, N] sample for wUp matches the row's real ABI.
      withSampleShapes({"fused_gemm_swiglu", MATMUL, 3, MatmulExpansion::FUSED_GEMM_SWIGLU},
                                   {{4, 8}, {8, 5}, {8, 5}}),
#endif

  // ── REDUCTION: every reduction row states its math (a triple or an
  // expansion) in KernelSpecPilots.cpp. ──

  // ── NORMALIZATION: softmax, log_softmax, layer_norm, fused_layer_norm,
  // rms_norm, skip_rms_norm, layer_norm_bp, fused_layer_norm_bp, l2_normalize
  // and lrn (ADR-0159: LOCAL_RESPONSE) state their math (a norm
  // expansion) in KernelSpecPilots.cpp. lrn used to be registered here as a
  // bare category row (NORMALIZATION, no expansion, before it had any
  // central program) -- moved out, not duplicated: the unconditional
  // `for (const auto& row : rows) ...` loop below has no skip-if-already-
  // registered check, so leaving both would double-register "lrn". ──

  // ── FUSED_ATTENTION ──
#if NOT_EXCLUDED(OP_dot_product_attention)
      // dot_product_attention.cpp:35-77: 3 inputs [batch,features,timesteps];
      // q/k/v share rank (3 or 4); queries/keys share features (dim -2); keys/
      // values share timesteps (dim -1). iArgs: normalization(0), outputWeights(1).
      // dot_product_attention.cpp:126-127: DECLARE_TYPES accepts only
      // ALL_FLOATS at input 0/output 0; narrowed from categoryRow()'s
      // KDT_COMMON_TYPES default.
      withVariadicArityRule(
          withAttentionArgs(
              // ADR-0194 6e: the call with its [batch, keys] key mask at input 3 (dot_product_attention.cpp:40).
              withAlternativeSampleShapes(
                  withSampleShapes(withIArgs({"dot_product_attention", ATTENTION, 3},
                                              {{"normalization", 0, 1}, {"outputWeights", 1, 0}}),
                                    {{1, 4, 3}, {1, 4, 5}, {1, 4, 5}}),
                  {{1, 4, 3}, {1, 4, 5}, {1, 4, 5}, {1, 5}}),
              // queries@0, keys@1, values@2 (dot_product_attention.cpp:36-38) -- AttentionArgSpec's
              // own defaults, spelled out so the row declares a forward ABI at all (describeAttentionFamily
              // declines a FUSED_ATTENTION row with neither attentionArgs.present nor .backward set).
              // channelFirst=true: this op's own [batch,features,timesteps] layout (comment above),
              // not the BSHD/BSD convention AttentionContract.cpp's takeHeads() otherwise assumes.
              // valueMaskInput=3 / maxInputs=4: native's optional [batch, keys] key mask
              // (dot_product_attention.cpp:40, :86-111), AttentionContract::keyMaskSrc.
              {true, 0, 1, 2, false, false, -1, -1, -1, -1, -1, -1, 3, -1, -1, 4, false,
               AttentionBpKind::FLASH, true}),
          // argumentVariadicArity (DerivedDelegationHelper.cpp) reads iArgs[1] (outputWeights)
          // to decide 1 vs 2 outputs for this op specifically.
          VariadicArityRule::DOT_PRODUCT_ATTENTION),
      // dot_product_attention_bp (same file:150-187): 4 inputs, eps is the
      // forward output's gradient, shape [batch,featuresV,timestepsQ].
      // DECLARE_TYPES (same file:272-273) is the same ALL_FLOATS contract.
      withAttentionArgs(
          // ADR-0194 6e: the call with its key mask at input 4 (dot_product_attention.cpp:159).
          withAlternativeSampleShapes(
              withSampleShapes(withIArgs({"dot_product_attention_bp", ATTENTION, 4}, {{"normalization", 0, 1}}),
                                {{1, 4, 3}, {1, 4, 5}, {1, 4, 5}, {1, 4, 3}}),
              {{1, 4, 3}, {1, 4, 5}, {1, 4, 5}, {1, 4, 3}, {1, 5}}),
          // queries@0, keys@1, values@2, eps(grad)@3 (dot_product_attention.cpp:151-154) --
          // AttentionBpKind::DOT_PRODUCT's own legacy branch (AttentionContract.cpp) reads
          // AttentionBpContract's q/k/v/gradInput defaults (0,1,2,3) unchanged, so only backward
          // and backwardKind need setting; present stays false (the forward ABI above does not
          // apply to a backward row).
          {false, 0, 1, 2, false, false, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, true,
           AttentionBpKind::DOT_PRODUCT}),
#endif
#if NOT_EXCLUDED(OP_dot_product_attention_v2)
      // dot_product_attention_v2.cpp:724-775: INPUT_VARIABLE(6) is read
      // unconditionally, so width must be >= 7: queries,values,keys,fwd_output,
      // fwd_weights,logits,eps (optional masks/bias at 7-10 omitted). qRank
      // must be 2-4; rank2 [tq,dim]/[tv,dim] with scores/logits [tq,tv].
      // dot_product_attention_v2.cpp:919: DECLARE_TYPES(dot_product_attention_v2_bp)
      // accepts only ALL_FLOATS at input 0/output 0; narrowed from
      // categoryRow()'s KDT_COMMON_TYPES default.
      withAttentionArgs(
          withSampleShapes({"dot_product_attention_v2_bp", ATTENTION, 7},
                            {{3, 4}, {5, 4}, {5, 4}, {3, 4}, {3, 5}, {3, 5}, {3, 4}}),
          // AttentionBpKind::DOT_PRODUCT_V2's own v2 branch (AttentionContract.cpp) sets
          // kInput/vInput/gradInput (2,1,6) and the logits/mask/bias optional slots itself from
          // this kind alone; only backward and backwardKind need setting here.
          {false, 0, 1, 2, false, false, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, true,
           AttentionBpKind::DOT_PRODUCT_V2}),
#endif
#if NOT_EXCLUDED(OP_flash_attention)
      // llm_ops.cpp:542-564: 4 inputs [B,S,H,D]; numHeads/numKvHeads default
      // from query/key sizeAt(2), so rank must be >= 3; gradOutput shares the
      // forward output's shape: query rows/heads and V's feature extent.
      // DECLARE_TYPES(flash_attention_bp) (llm_ops.cpp:589-590) accepts only
      // ALL_FLOATS at input 0/output 0.
      withAttentionArgs(
          withSampleShapes({"flash_attention_bp", ATTENTION, 4},
                            {{1, 3, 2, 4}, {1, 5, 2, 4}, {1, 5, 2, 4}, {1, 3, 2, 4}}),
          // query@0, key@1, value@2, gradOutput@3 (llm_ops.cpp:544-547) -- AttentionBpContract's
          // own q/k/v/gradInput defaults, unchanged by AttentionBpKind::FLASH's branch.
          {false, 0, 1, 2, false, false, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, true,
           AttentionBpKind::FLASH}),
#endif
#if NOT_EXCLUDED(OP_grouped_query_attention)
      // llm_ops.cpp:458-476: identical ABI to flash_attention_bp.
      // DECLARE_TYPES(grouped_query_attention_bp) (llm_ops.cpp:501-502)
      // accepts only ALL_FLOATS at input 0/output 0.
      withAttentionArgs(
          withSampleShapes({"grouped_query_attention_bp", ATTENTION, 4},
                            {{1, 3, 2, 4}, {1, 5, 2, 4}, {1, 5, 2, 4}, {1, 3, 2, 4}}),
          // query@0, key@1, value@2, gradOutput@3 (llm_ops.cpp:460-463) -- same defaults as
          // flash_attention_bp above, AttentionBpKind::GROUPED_QUERY's own branch reads them
          // unchanged.
          {false, 0, 1, 2, false, false, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, true,
           AttentionBpKind::GROUPED_QUERY}),
#endif
#if NOT_EXCLUDED(OP_multi_head_dot_product_attention)
      // multi_head_dot_product_attention.cpp:35-53: 7 inputs; queries/keys/
      // values [batch,nIn,timesteps] (queries' own timesteps independent of
      // keys/values'); Wq/Wk/Wv [nHeads,headSize,nIn]; Wo [nHeads*headSize,
      // nOut]. iArgs normalization(0), weights(1, second-output flag).
      // multi_head_dot_product_attention.cpp:147-148: DECLARE_TYPES accepts
      // only ALL_FLOATS at input 0/output 0; narrowed from categoryRow()'s
      // KDT_COMMON_TYPES default.
      // projectionInput=3 declares Wq/Wk/Wv/Wo. The contract validates their independent
      // input/feature widths and the post-Wo output shape; execution uses the declared
      // composition, whose inner attention sees the projected channel-first Q/K/V.
      withAttentionArgs(
          // ADR-0194 6e: the call with its key mask at input 7 (multi_head_dot_product_attention.cpp:60).
          withAlternativeSampleShapes(
              withSampleShapes(withIArgs({"multi_head_dot_product_attention", ATTENTION, 7},
                                          {{"normalization", 0, 1}, {"weights", 1, 0}}),
                                {{1, 4, 3}, {1, 4, 5}, {1, 4, 5}, {2, 4, 4}, {2, 4, 4}, {2, 4, 4}, {8, 6}}),
              {{1, 4, 3}, {1, 4, 5}, {1, 4, 5}, {2, 4, 4}, {2, 4, 4}, {2, 4, 4}, {8, 6}, {1, 5}}),
          {true, 0, 1, 2, false, false, -1, -1, -1, -1, -1, -1, 7, -1, -1, 8, false,
           AttentionBpKind::FLASH, true, 3}),
      // multi_head_dot_product_attention_bp (same file:177-196): 8 inputs;
      // eps is the forward output's gradient, shape [batch,nOut,timestepsQ].
      // DECLARE_TYPES (same file:304-305) is the same ALL_FLOATS contract.
      // AttentionBpKind::MULTI_HEAD_PROJECTED's own branch (AttentionContract.cpp) reads
      // q/k/v defaults (0,1,2) and sets gradInput=7 itself (Wq/Wk/Wv/Wo sit between V and eps);
      // it also exempts this ABI alone from the pure-attention "grad shares V's own feature
      // dim" check, since eps here is the gradient of the *final*, post-Wo output.
      withAttentionArgs(
          // ADR-0194 6e: the call with its key mask at input 8 (multi_head_dot_product_attention.cpp:205).
          withAlternativeSampleShapes(
              withSampleShapes(withIArgs({"multi_head_dot_product_attention_bp", ATTENTION, 8},
                                          {{"normalization", 0, 1}}),
                                {{1, 4, 3}, {1, 4, 5}, {1, 4, 5}, {2, 4, 4}, {2, 4, 4}, {2, 4, 4}, {8, 6}, {1, 6, 3}}),
              {{1, 4, 3}, {1, 4, 5}, {1, 4, 5}, {2, 4, 4}, {2, 4, 4}, {2, 4, 4}, {8, 6}, {1, 6, 3}, {1, 5}}),
          {false, 0, 1, 2, false, false, -1, -1, -1, -1, -1, -1, 8, -1, -1, 9, true,
           AttentionBpKind::MULTI_HEAD_PROJECTED}),
#endif

  // ── SHAPE_MANIPULATION ──
  // reshape/flatten/squeeze/expand_dims/reshape_no_copy/reshapeas/linear_copy/
  // bitcast: a C-order relabel into the row's own output shape (ADR-0141 M5,
  // LayoutExpansion::RESHAPE). permute/transpose keep their own expansions.
      // reshape/expand_dims/flatten are not registered in this table:
      // each needs a structural IArg default
      // (IArgParamSpec, KernelSpec.h) to be generically buildable -- see
      // the block following `for (const auto& row : rows) ...` below, same
      // convention as the DATA_MOVEMENT rows moved there earlier in this
      // file.
#if NOT_EXCLUDED(OP_permute)
      {"permute", SHAPE, 0, MatmulExpansion::NONE, LayoutExpansion::PERMUTE},
#endif
#if NOT_EXCLUDED(OP_transpose)
      {"transpose", SHAPE, 0, MatmulExpansion::NONE, LayoutExpansion::TRANSPOSE},
#endif
#if NOT_EXCLUDED(OP_squeeze)
      {"squeeze", SHAPE, 0, MatmulExpansion::NONE, LayoutExpansion::RESHAPE},
#endif
  // flatten_2d/reshape_no_copy are not registered in this table:
  // flatten_2d.cpp reads INT_ARG(0) (axis) unconditionally with no
  // numI() guard; reshape_no_copy.cpp throws "No shape arguments provided"
  // when IArgs is empty (it needs the target dims plus a trailing order
  // marker). See the block following `for (const auto& row : rows) ...`
  // below, same convention as the other SHAPE rows moved there earlier.
  // reshapeas is registered with reshape/reshape_no_copy after this table's
  // loop: it declares its traversal-order source (LayoutOrderSource), which
  // OpTableRow's positional aggregate-init cannot express.

  // ── DATA_MOVEMENT ──
  // triu(+_bp)/matrix_band_part: keep elements whose (row - col) lies in
  // [kLower, kUpper], else a fill value (ADR-0141 M5, LayoutExpansion::
  // BAND_MASK). fill: z->assign over a shape read from input 0, the same
  // structural write as broadcast_to (BROADCAST). gather/gather_nd/
  // scatter_nd(_update) are the INDIRECT-coordinate family: sourceCoordKind
  // == INDIRECT routes them through IndexMovement (kernelspec/
  // IndexMovement.h) instead of layoutExpansion. STACK/SPLIT_V/UNSTACK/
  // REPEAT are their own LayoutExpansion values rather than sharing
  // CONCAT/SPLIT/TILE with concat/split/tile: TritonIRBuilder_sections.cpp's
  // section emitters are one-op-per-section, so a shared value would make
  // stack/split_v/unstack/repeat's compiled-section admission (currently
  // none, except stack/split_v) indistinguishable from concat/split/tile's
  // by row alone (ADR-0141 M5).
      // triu_bp/gather/gather_nd/concat/split/split_v/stack/strided_slice/
      // slice/tile/repeat/pad/mirror_pad/scatter_nd_update/scatter_nd/
      // unstack/reverse/roll/matrix_band_part are registered right after this
      // table's loop, via categoryRow() + chained
      // .iArgDefault()/.literalIntInput()/.inputs() calls: each needs
      // row-level structural-argument metadata (IArgParamSpec/
      // LiteralIntInputSpec, KernelSpec.h) or an input count that OpTableRow's
      // positional aggregate-init cannot express.
      // fill is not registered in this table: fill.cpp's
      // shape fn (generic/tensor/fill.cpp) reads input 0's own ELEMENT COUNT
      // as the requested output RANK (one IArg-free, shape-tensor-only
      // contract -- shape::length(inputShape->at(0)) becomes newShape[0]), so
      // a generic non-shape sweep tensor overflows SD_MAX_RANK. See the block
      // following `for (const auto& row : rows) ...` below, same convention
      // as the DATA_MOVEMENT rows moved there earlier in this file.
#if NOT_EXCLUDED(OP_win_part)
      // llm_composed_ops.cpp:172-180: 1 input rank4 [N,H,W,C]; iArg(0)
      // windowSize must evenly divide H and W. DECLARE_TYPES(win_part) allows
      // ALL_FLOATS only, which categoryRow()'s KDT_COMMON_TYPES fallback
      // would widen to INT/BOOL: narrow it like rms_norm_linear above.
      withSampleShapes(withIArgs({"win_part", DATA_MOVEMENT, 1, MatmulExpansion::NONE,
                                             LayoutExpansion::WINDOW},
                                            {{"windowSize", 0, 2}}),
                                  {{1, 4, 4, 3}}),
                 #endif
#if NOT_EXCLUDED(OP_embedding_lookup)
      // Native requires partition_mode; the public PartitionMode API assigns MOD ordinal 0.
      withIArgs({"embedding_lookup", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::NONE,
                 LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                 IndexMovement{IndexDirection::GATHER, IndexMonoid::REPLACE, 1, 0, -1, -1, 0, 0, true, false, true}},
                {{"partition_mode", 0, 0}}),
#endif
#if NOT_EXCLUDED(OP_unique)
      // unique.cpp:36: REQUIRE_TRUE(x->dataType() == values->dataType()) forces output 0 to
      // mirror input 0's dtype, and DECLARE_TYPES(unique) restricts output 0 to
      // {ALL_INTS, ALL_FLOATS} (no BOOL) -- a BOOL input 0 sample was rejected as "output[0]
      // BOOL rejected". categoryRow()'s KDT_COMMON_TYPES default let the harness sweep input 0
      // as BOOL; DECLARE_TYPES(unique)'s own setAllowedInputTypes(ANY) over-admitted it (the
      // input is narrowed to {ALL_INTS, ALL_FLOATS} below, unique.cpp, to match what output 0
      // can actually hold).
      {"unique", DATA_MOVEMENT, 0},
#endif
      // Independent variadic copies, coordinate compaction, and paired TAD
      // slot moves have distinct shared programs. Slot moves preserve extent;
      // listdiff's compaction publishes its result count. unique_with_counts
      // is registered separately with its explicit DATA_MOVEMENT trait.
      //
      // legacy_pull_rows (legacy_indexing.cpp) is the single-axis index read
      // (IndexReadProgram.h): out[.., i, ..] = source TAD ids[i] along
      // iArg(1), the leading count = iArg(0) ids of the INT64 input 1 (which
      // may hold more), each id clamped into [0, TADs - 1] by its native copy
      // loops.
#if NOT_EXCLUDED(OP_identity_n)
      // identity_n.cpp:30-41: a variadic N:N independent passthrough
      // (output i = Identity(input i), each pair's own dtype/shape --
      // setAllowedInputTypes(ANY)/setAllowedOutputTypes(ANY)).
      withVariadicPassthrough({"identity_n", DATA_MOVEMENT, 0}),
#endif
#if NOT_EXCLUDED(OP_expose)
      // expose.cpp:27-54: N:N tensor passthrough, out_k = Assign(in_k) per pair
      // (expose.cpp:33,40), output shape = input shape (expose.cpp:62-71).
      // Same describeVariadicPassthrough CAST as identity_n. The ARRAY_LIST
      // branch (expose.cpp:41-47) forwards a list variable and is not a tensor
      // row.
      withVariadicPassthrough({"expose", DATA_MOVEMENT, 0}),
#endif
#if NOT_EXCLUDED(OP_listdiff)
      // listdiff.cpp:38-41: both inputs must be rank 1; DECLARE_TYPES admits
      // ALL_INTS and ALL_FLOATS only.
      withSampleValues(withSampleShapes({"listdiff", DATA_MOVEMENT, 2}, {{4}, {2}}),
                                  {{1, 2, 1, 3}, {2, 4}}),
#endif
#if NOT_EXCLUDED(OP_legacy_pull_rows)
      // legacy_indexing.cpp:324-345,408-425: 2 inputs; iArg(0)=count (0 <=
      // count <= indexes length), iArg(1)=dimension (in [0, source rank));
      // source rank must be 1 or 2, destination rank matches, indexes use
      // INT64 storage.
      // legacy_indexing.cpp's DECLARE_TYPES(legacy_pull_rows) restricts operand 0 (source) to
      // {ALL_INTS, ALL_FLOATS} (no BOOL); categoryRow()'s KDT_COMMON_TYPES default let the
      // harness sweep operand 0 as BOOL, which the native op rejects -- over-admission, not a
      // construction gap (operand 1 is already pinned INT64 by the literalIntInput below,
      // independent of this mask).
      withLiteralInt(withSampleShapes(
                          withIArgs({"legacy_pull_rows", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::NONE,
                                     LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                                     IndexMovement{IndexDirection::GATHER, IndexMonoid::REPLACE, /*indexOperand*/ 1,
                                                   /*dataOperand*/ 0,
                                                   /*shapeOperand*/ -1, /*updatesOperand*/ -1, /*axis*/ -1,
                                                   /*indexDepth*/ 0,
                     /*zeroFillOutOfRange*/ false, /*tadIArgs*/ false, /*stackedDataInputs*/ false,
                     /*clampOutOfRange*/ true, /*tadDimensionIArg*/ 1, /*countIArg*/ 0}},
                                 {{"count", 0, 2}, {"dimension", 1, 0}}),
                      {{4, 2}, {2}}),
                      {{1, {0, 1}, DataType::INT64, {2}}}),
                 #endif
#if NOT_EXCLUDED(OP_legacy_shuffle)
      // legacy_indexing.cpp:441-459,569-592: iArgs [arrayCount, dimCount,
      // dims...] = [1, 1, 0]; inputs = 3*arrayCount (x, z, INT32 slot moves,
      // even length).
      withTadSlotMoves(withLiteralInt(withSampleShapes(withIArgs({"legacy_shuffle", DATA_MOVEMENT, 3},
                                                 {{"arrayCount", 0, 1}, {"dimCount", 1, 1}, {"dim0", 2, 0}}),
                                       {{4}, {4}, {4}}),
                      {{2, {0, 4, 4, 0}, DataType::INT32, {4}}})),
#endif
#if NOT_EXCLUDED(OP_resize_bilinear)
      // resize_linear.cpp:32,66-70 and its DECLARE_SHAPE_FN:95-111: with a
      // single input, block.numI() >= 2 is required and height=INT_ARG(0),
      // width=INT_ARG(1). Every resize sample up-scales a 4x4 image to 6x5 (scales
      // 1.5 and 1.25, distinct per axis): an identity-size sample is a copy and
      // proves no lane's interpolation, tap bounds or axis order.
      // The row's own ResizeExpansion states its window program; lanes read it
      // through resizeProgramKind(row), never an op-name switch.
      withResizeExpansion(
          withResizeDtypes(withSampleShapes(
              withIArgs({"resize_bilinear", DATA_MOVEMENT, 1}, {{"height", 0, 6}, {"width", 1, 5}}), {{1, 4, 4, 3}})),
          ResizeExpansion::BILINEAR),
#endif
#if NOT_EXCLUDED(OP_resize_nearest_neighbor)
      // resize_neighbor.cpp:33,49-52 and DECLARE_SHAPE_FN: same single-input,
      // numI()>=2, height=INT_ARG(0)/width=INT_ARG(1) convention.
      // Floating images keep their storage; integer images keep theirs by default (an exact copy).
      withNearestResizeDtypes(withResizeExpansion(
          withSampleShapes(
              withIArgs({"resize_nearest_neighbor", DATA_MOVEMENT, 1}, {{"height", 0, 6}, {"width", 1, 5}}),
              {{1, 4, 4, 3}}),
          ResizeExpansion::NEAREST)),
#endif
#if NOT_EXCLUDED(OP_resize_bicubic)
      // resize_bicubic.cpp:33-55: mandatory 2nd input size[2] (INT), with
      // width=size->e<int>(1) and height=size->e<int>(0) both REQUIREd > 0 --
      // literalIntInput supplies the actual values the shape fn/body read.
      // Floating image dtype is preserved; integer images produce FLOAT32.
      withResizeExpansion(
          withResizeDtypes(withLiteralInt(withSampleShapes({"resize_bicubic", DATA_MOVEMENT, 2}, {{1, 4, 4, 3}, {2}}),
                          {{1, {6, 5}, DataType::INT32, {2}}}), KDT_I32),
          ResizeExpansion::BICUBIC),
#endif
#if NOT_EXCLUDED(OP_resize_images)
      // resize_images.cpp:31,38-63 and DECLARE_SHAPE_FN:104-119: with a single
      // input, block.numI() must be > 1 and < 4 (2 or 3 iArgs); 2 iArgs
      // (height, width) is enough since method then keeps its kResizeBilinear
      // default.
      // Floating image dtype is preserved; integer images produce FLOAT32.
      // method is iArgs[2] (resize_images.cpp:59); describeWindowInvocation
      // resolves ResizeProgram::kind from it per call (resizeMethodIArgIndex),
      // defaulting to kResizeBilinear when the sample's 2 iArgs never reach index 2.
      withResizeMethodIArgIndex(
          withResizeDtypes(withSampleShapes(withIArgs({"resize_images", DATA_MOVEMENT, 1}, {{"height", 0, 6}, {"width", 1, 5}}),
                            {{1, 4, 4, 3}})),
          2),
#endif
#if NOT_EXCLUDED(OP_crop_and_resize)
      // crop_and_resize.cpp:35-48,59-62: 4 inputs -- image (rank4 numeric),
      // boxes (rank2 [numBoxes,4] float), boxIndexes (int, length>=numBoxes),
      // cropSize (int, length 2, both entries positive). The image takes
      // ALL_INTS and ALL_FLOATS (DECLARE_TYPES), never BOOL.
      withCropAndResize(
          withLiteralInt(withSampleShapes({"crop_and_resize", DATA_MOVEMENT, 4}, {{1, 4, 4, 3}, {1, 4}}),
                        {{2, {0}, DataType::INT32, {1}}, {3, {2, 2}, DataType::INT32, {2}}})),
#endif
#if NOT_EXCLUDED(OP_image_resize)
      // image_resize.cpp:30,39-42: mandatory 2nd input size[2] (INT), with
      // width=size->e<int>(1), height=size->e<int>(0) -- literalIntInput
      // supplies the values both the shape fn and body read. method defaults
      // to kResizeBilinear (0) when no iArgs are declared, within the
      // DECLARE_TYPES method-range REQUIRE_TRUE.
      // Floating image dtype is preserved; integer images produce FLOAT32.
      // method is iArgs[0] (image_resize.cpp:58); describeWindowInvocation
      // resolves ResizeProgram::kind from it per call (resizeMethodIArgIndex),
      // under image_resize's own argument contract and resizeFunctor routing
      // (ResizeArgConvention::IMAGE_RESIZE), not resize_images'.
      withResizeMethodIArgIndex(
          withResizeDtypes(withLiteralInt(withSampleShapes({"image_resize", DATA_MOVEMENT, 2}, {{1, 4, 4, 3}, {2}}),
                          {{1, {6, 5}, DataType::INT32, {2}}})),
          0, ResizeArgConvention::IMAGE_RESIZE),
#endif
      // adjust_contrast / adjust_contrast_v2 state their math (a REDUCE-then-epilogue
      // NormExpansion) in KernelSpecPilots.cpp, same convention as lrn above -- moved out, not
      // duplicated: KernelSpecRegistry::add rejects a duplicate name, so a bare row here as well
      // would fail registerOpTableKernelSpecs()'s "kernelspec builtin registration failed" throw
      // for both rows every time the registry initializes.
#if NOT_EXCLUDED(OP_adjust_hue)
      // An integer image computes in a float ComputeT and stores through sd::sd_cast (helpers/cpu/adjust_hue.cpp).
      withIntegerOverflow(withColorSpaceExpansion(withTArgs(
          withSampleShapes({"adjust_hue", DATA_MOVEMENT, 1}, {{2, 4, 3}}), {0.25}),
          ColorSpaceExpansion::ADJUST_HUE), IntegerOverflow::SATURATE),
#endif
#if NOT_EXCLUDED(OP_adjust_saturation)
      // An integer image computes in a float ComputeT and stores through sd::sd_cast (helpers/cpu/adjust_saturation.cpp).
      withIntegerOverflow(withColorSpaceExpansion(withTArgs(
          withSampleShapes({"adjust_saturation", DATA_MOVEMENT, 1}, {{2, 4, 3}}), {1.5}),
          ColorSpaceExpansion::ADJUST_SATURATION), IntegerOverflow::SATURATE),
#endif
#if NOT_EXCLUDED(OP_hsv_to_rgb)
      withColorSpaceExpansion(withSampleShapes({"hsv_to_rgb", DATA_MOVEMENT, 1}, {{2, 4, 3}}),
          ColorSpaceExpansion::HSV_TO_RGB),
#endif
#if NOT_EXCLUDED(OP_rgb_to_grs)
      // rgbToGrs.cpp:37,68-69: last dim must be 3 (R,G,B channels).
      withColorSpaceExpansion(withSampleShapes({"rgb_to_grs", DATA_MOVEMENT, 1}, {{4, 3}}),
                               ColorSpaceExpansion::RGB_TO_GRS),
#endif
#if NOT_EXCLUDED(OP_rgb_to_hsv)
      withColorSpaceExpansion(withSampleShapes({"rgb_to_hsv", DATA_MOVEMENT, 1}, {{2, 4, 3}}),
          ColorSpaceExpansion::RGB_TO_HSV),
#endif
#if NOT_EXCLUDED(OP_rgb_to_yiq)
      withColorSpaceExpansion(withSampleShapes({"rgb_to_yiq", DATA_MOVEMENT, 1}, {{2, 4, 3}}),
          ColorSpaceExpansion::RGB_TO_YIQ),
#endif
#if NOT_EXCLUDED(OP_rgb_to_yuv)
      withColorSpaceExpansion(withSampleShapes({"rgb_to_yuv", DATA_MOVEMENT, 1}, {{2, 4, 3}}),
          ColorSpaceExpansion::RGB_TO_YUV),
#endif
#if NOT_EXCLUDED(OP_yiq_to_rgb)
      withColorSpaceExpansion(withSampleShapes({"yiq_to_rgb", DATA_MOVEMENT, 1}, {{2, 4, 3}}),
          ColorSpaceExpansion::YIQ_TO_RGB),
#endif
#if NOT_EXCLUDED(OP_yuv_to_rgb)
      withColorSpaceExpansion(withSampleShapes({"yuv_to_rgb", DATA_MOVEMENT, 1}, {{2, 4, 3}}),
          ColorSpaceExpansion::YUV_TO_RGB),
#endif
#if NOT_EXCLUDED(OP_kv_cache_update)
      // llm_ops.cpp:597-617: 4 inputs -- keyCache/valueCache [bS,cacheSeqLen,
      // numHeads,headDim], newKeys/newValues [bS,newSeqLen,numHeads,headDim]
      // with newSeqLen<=cacheSeqLen (startPos defaults to 0).
      // llm_ops.cpp:653-654: DECLARE_TYPES(kv_cache_update) accepts only
      // ALL_FLOATS at input 0/output 0; narrowed from categoryRow()'s
      // KDT_COMMON_TYPES default.
      withKvCacheExpansion(
          withSampleShapes({"kv_cache_update", DATA_MOVEMENT, 4},
                            {{1, 8, 2, 4}, {1, 8, 2, 4}, {1, 2, 2, 4}, {1, 2, 2, 4}}),
          KvCacheExpansion::CACHE_UPDATE),
#endif
#if NOT_EXCLUDED(OP_kv_scatter)
      // kv_scatter.cpp:37-60 (2-input/single-pair mode): present and output
      // (output shares input 0's buffer, kv_scatter.cpp:110-120 ARRAY_COPY_OFFSET_INPUT_0)
      // must both be rank 4, share batch/heads/dim, and IArg(0) cachePos must satisfy
      // 0 <= cachePos < output->sizeAt(2).
      withKvCacheExpansion(
          withIArgs(withSampleShapes({"kv_scatter", DATA_MOVEMENT, 2},
                                               {{1, 2, 5, 4}, {1, 2, 3, 4}}),
                    {{"cachePos", 0, 0}}),
          KvCacheExpansion::SCATTER),
#endif
      // Both rows are the only description of their ops: every lane reaches them
      // through the central dispatcher (RowDispatch.h dispatchSlot); no backend
      // carries its own emitter for them.
#if NOT_EXCLUDED(OP_kv_scatter_dynamic)
      // kv_scatter.cpp:146-176: needs (static, present, position) groups of 3,
      // numInputs % 3 == 0. mode = IArg(0). mode == 0 (scatter) is the row's own
      // KvCacheStageHooks.h program (runKvScatterDynamicGroup + the BITCAST-coded
      // status word, runKvScatterDynamicStatus) -- the functionally meaningful
      // path, so it is the probe, not the advance shortcut. seqLen 4 with
      // position 2 (strictly inside [0, 4), not 0) is deliberate: position comes
      // from the position TENSOR (operand 2, read at runtime via INPUT_GATHER),
      // never a baked iArg, so a position of exactly 0 could not distinguish a
      // correct runtime read from an accidentally-hardcoded one. literalIntInput
      // supplies position's INT64 content and dtype; kv_scatter.cpp's own
      // present->sizeAt(2) >= 1 is the only native shape bound on seqLen.
      withKvScatterDynamic(
          withLiteralInt(withSampleShapes(withIArgs({"kv_scatter_dynamic", DATA_MOVEMENT, 3},
                                                     {{"mode", 0, 0}}),
                                           {{1, 1, 4, 1}, {1, 1, 4, 1}, {1}}),
                         {{2, {2}, DataType::INT64, {1}}})),
#endif
#if NOT_EXCLUDED(OP_paged_kv_append)
      // paged_attention.cpp:143-220: one returned key-pool view plus the
      // independently marked value-pool input write (input 1). Inputs 0-3 are
      // independently floating; native op descriptor supplies INT32 for the
      // two live page/context metadata inputs. The family contract validates
      // each pool/source/output type and shape tuple; no homogeneous tuple or
      // second synthetic output is encoded in this row. Duplicate physical
      // destinations retain native's conflicting-write race semantics; no
      // winner order is imposed by this central program.
          withKvCacheExpansion(
          withIArgs(withSignatures(
                       withSampleShapes({"paged_kv_append", DATA_MOVEMENT, 6},
                                                   {{4, 4, 2, 4}, {4, 4, 2, 4}, {2, 3, 2, 4},
                                                    {2, 3, 2, 4}, {2, 2}, {2}}),
                       {pagedKvAppendSignature()}),
                    {{"blockSize", 0, 4}}),
          KvCacheExpansion::PAGED_APPEND),
#endif
#if NOT_EXCLUDED(OP_vision_embedding_merge)
      // fused_llm_ops.cpp:691-707: textEmbeddings [batch,seqLen,hidden] rank 3,
      // visionEmbeddings [batch,visionTokens,hidden] rank 3 with matching hidden
      // dim, tokenIds [batch,seqLen] rank 2 (INT). IArg(0) is targetTokenId.
      // fused_llm_ops.cpp:723-726: DECLARE_TYPES(vision_embedding_merge)
      // accepts only ALL_FLOATS at input 0/output 0 (input 2's tokenIds are
      // ALL_INTS, index 2, not checked here); narrowed from categoryRow()'s
      // KDT_COMMON_TYPES default.
      // tokenIds pinned to {7,3,7,7} against target 7 (visionTokens == 2) so one
      // sample carries every count(s) regime VisionEmbeddingMergeStageHooks.h's
      // BOUNDED_LOOP must get right: s=0 matches at count(s)==0 (vision row 0,
      // the first vision token); s=1 does not match at all (text, independent
      // of any other position's count); s=2 matches at count(s)==1 (vision row
      // 1, the last vision token); s=3 matches but count(s)==2 == visionTokens,
      // so native's own in-bounds fallback applies (text, not an error) -- the
      // row's own VISION_EMBEDDING_MERGE program must reproduce that fallback,
      // not just the two in-range matches.
      withVisionEmbeddingMerge(
          withLiteralInt(withIArgs(withSampleShapes({"vision_embedding_merge", DATA_MOVEMENT, 3},
                                      {{1, 4, 8}, {1, 2, 8}, {1, 4}}),
                    {{"targetTokenId", 0, 7}}),
                    {{2, {7, 3, 7, 7}, DataType::INT32, {1, 4}}})),
#endif
#if NOT_EXCLUDED(OP_batch_to_space)
      // batch_to_space.cpp:47,57-67,123: 2 inputs; iArg blockSize>=2, input
      // rank4 with dim0 % blockSize^2 == 0, crop tensor shape must be {2,2}.
      withBlockRearrangeExpansion(
          withLiteralInt(withSampleShapes(withIArgs({"batch_to_space", DATA_MOVEMENT, 2}, {{"blockSize", 0, 2}}),
                                           {{4, 2, 2, 3}, {2, 2}}),
                          {{1, {0, 0, 0, 0}, DataType::INT32, {2, 2}}}),
          BlockRearrangeExpansion::BATCH_TO_SPACE),
#endif
#if NOT_EXCLUDED(OP_batch_to_space_nd)
      // batch_to_space_nd.cpp:47,58-76: 3 inputs; blockShape rank1
      // [numSpatialDims], crop shape [numSpatialDims,2], input dim0 %
      // product(blockShape) == 0.
      withBlockRearrangeExpansion(
          withLiteralInt(withSampleShapes({"batch_to_space_nd", DATA_MOVEMENT, 3}, {{4, 2, 2, 3}, {2}, {2, 2}}),
                          {{1, {2, 2}, DataType::INT32, {2}}, {2, {0, 0, 0, 0}, DataType::INT32, {2, 2}}}),
          BlockRearrangeExpansion::BATCH_TO_SPACE),
#endif
#if NOT_EXCLUDED(OP_space_to_batch)
      // space_to_batch.cpp:35,44-46: 2 inputs; iArg blockSize>=2, input
      // rank4 with (iH+padTop+padBottom)/blockSize integral; padding shape
      // {2,2}, zero padding keeps iH=4 divisible by blockSize=2.
      withBlockRearrangeExpansion(
          withLiteralInt(withSampleShapes(withIArgs({"space_to_batch", DATA_MOVEMENT, 2}, {{"blockSize", 0, 2}}),
                                           {{1, 4, 4, 3}, {2, 2}}),
                          {{1, {0, 0, 0, 0}, DataType::INT32, {2, 2}}}),
          BlockRearrangeExpansion::SPACE_TO_BATCH),
#endif
#if NOT_EXCLUDED(OP_space_to_batch_nd)
      // space_to_batch_nd.cpp:45-49 (mirrors batch_to_space_nd): 3 inputs;
      // blockShape rank1 [numSpatialDims], padding shape [numSpatialDims,2].
      withBlockRearrangeExpansion(
          withLiteralInt(withSampleShapes({"space_to_batch_nd", DATA_MOVEMENT, 3}, {{1, 4, 4, 3}, {2}, {2, 2}}),
                          {{1, {2, 2}, DataType::INT32, {2}}, {2, {0, 0, 0, 0}, DataType::INT32, {2, 2}}}),
          BlockRearrangeExpansion::SPACE_TO_BATCH),
#endif
#if NOT_EXCLUDED(OP_depth_to_space)
      // depth_to_space.cpp:34-49: 1 input rank4; iArgs block_size, isNHWC(1);
      // channel dim must be divisible by block_size^2.
      withBlockRearrangeExpansion(
          withSampleShapes(withIArgs({"depth_to_space", DATA_MOVEMENT, 1},
                                      {{"block_size", 0, 2}, {"isNHWC", 1, 1, true}}),
                            {{1, 2, 2, 4}}),
          BlockRearrangeExpansion::DEPTH_TO_SPACE),
#endif
#if NOT_EXCLUDED(OP_space_to_depth)
      // space_to_depth.cpp:43-59: 1 input rank4; iArgs block_size, isNHWC(1);
      // H and W dims must be divisible by block_size.
      withBlockRearrangeExpansion(
          withSampleShapes(withIArgs({"space_to_depth", DATA_MOVEMENT, 1},
                                      {{"block_size", 0, 2}, {"isNHWC", 1, 1, true}}),
                            {{1, 4, 4, 3}}),
          BlockRearrangeExpansion::SPACE_TO_DEPTH),
#endif

  // ── CONSTANT_GENERATION ──
  // shape_of/size/size_at/rank/min_max_datatype: pure shape metadata; range/
  // lin_space: an affine function of the destination coordinate; onehot/eye/
  // sequence_mask: a comparison function of the destination coordinate. All
  // group under ConstantGenExpansion::IOTA (ADR-0141 M5). create/fill_as
  // group under FILL (a constant broadcast to a shape); the random_* family
  // groups under RNG (Philox counter-based, ADR-0126/ADR-0130).
  // broadcast_dynamic_shape: shape-as-data like shape_of, with two shape
  // vectors read as data. Each output coordinate is select(x == 1, y, x)
  // over the right-aligned operands (ConstantGenerationContract.h's
  // BroadcastShapeContract, broadcastShapeExtent/broadcastShapeVector), so
  // the row is an IOTA of kind BROADCAST_SHAPE and every lane lowers the
  // shared template rather than its own transcription.
#if NOT_EXCLUDED(OP_broadcast_dynamic_shape)
      // broadcast_dynamic_shape.cpp:88: DECLARE_TYPES accepts only ALL_INTS at
      // input 0/output 0; narrowed from categoryRow()'s KDT_COMMON_TYPES
      // default, which also swept BOOL/floats the op rejects.
      // BroadcastShapeContract reads both operands' host values at admission
      // time (needsWideCarrier/valuesFitInt32); constantSourceAdmissionReason
      // refuses a plain variable/placeholder operand for that, which is what
      // the coverage probe wires without a declared literal -- "input 0 is
      // not a frozen-constant slot's output" on every lane. withLiteralInt
      // fixes both operands as frozen constants, mirroring
      // evaluate_reduction_shape's identical precedent below. {3,1,4}/{1,5,4}
      // exercise all three broadcast cases (x==y, x==1, y==1) and trivially
      // fit INT32, so valuesFitInt32 is true once admitted. The controls keep
      // their declared swept dtype; they are not all silently pinned to INT64.
      withLiteralInt(
          {"broadcast_dynamic_shape", CONSTANT_GENERATION, 2, MatmulExpansion::NONE, LayoutExpansion::NONE,
           LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE, IndexMovement{},
           ConstantGenIotaKind::BROADCAST_SHAPE},
          {{0, {3, 1, 4}, DataType::INT64, {3}, true}, {1, {1, 5, 4}, DataType::INT64, {3}, true}}),
#endif
#if NOT_EXCLUDED(OP_evaluate_reduction_shape)
      // evaluate_reduction_shape.cpp:55-57: DECLARE_TYPES accepts only
      // ALL_INTS at input 0/1 and fixes output 0 to INT64; the row's dtypes
      // derive from that list (effectiveKernelSpecDtypes). Sibling of broadcast_dynamic_shape
      // (two shape/axis vectors read as data), not shape_of: the row is an
      // IOTA of kind REDUCTION_SHAPE and every lane lowers the shared
      // ReductionShapeContract/table rather than its own transcription of
      // ShapeUtils::evalReduceShapeInfo.
      // Sample instance: the op's shape function sizes its output as
      // length(shape vector) - length(axis vector) (keepDims=false), and
      // ReductionShapeContract requires both operands to be plan constants.
      // Without declared literals the probe built both operands at the
      // default [4, 64] index space, so 256 - 256 = 0 and every sample output
      // was empty (SAMPLE_INVALID on every dtype). Shape {2, 3, 4} reduced
      // over axis {1} resolves to the non-empty {2, 4}.
      // The shape vector (input 0) is the dtype cell: its values stay {2, 3, 4}
      // while the probe sweeps DECLARE_TYPES' ALL_INTS, so the row's dtypes
      // are the op's own list (the output is a fixed INT64).
      withLiteralInt(
          {"evaluate_reduction_shape", CONSTANT_GENERATION, 2, MatmulExpansion::NONE,
           LayoutExpansion::NONE, LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA,
           SourceCoordKind::AFFINE, IndexMovement{}, ConstantGenIotaKind::REDUCTION_SHAPE},
          {{0, {2, 3, 4}, DataType::INT64, {}, /*atProbeDType*/ true}, {1, {1}, DataType::INT64, {}}}),
#endif
#if NOT_EXCLUDED(OP_shape_of)
      {"shape_of", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
       LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE, IndexMovement{},
       ConstantGenIotaKind::SHAPE_OF},
#endif
#if NOT_EXCLUDED(OP_create)
      // create.cpp:32,42-43: 1 input -- the target shape vector (its VALUES,
      // not shape, per literalIntInput); iArgs order ('c'=99) and dtype
      // (DataTypeUtils::fromInt code, FLOAT32=5, DataType.h:34).
      withLiteralInt(withIArgs({"create", CONSTANT_GENERATION, 1, MatmulExpansion::NONE, LayoutExpansion::NONE,
                                 LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::FILL, SourceCoordKind::AFFINE,
                                 IndexMovement{}, ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: FILL, not IOTA */,
                                 /*constantGenReadsInitBArg0*/ true},
                                {{"order", 0, 99}, {"dtype", 1, 5}}),
                      {{0, {4, 64}, DataType::INT32, {2}}}),
#endif
      // range is not registered in this table: range.cpp
      // takes zero tensor inputs (nIn=-2) and runs purely off TArgs/IArgs;
      // with both empty it has nothing to generate from. See the block
      // following `for (const auto& row : rows) ...` below, same convention
      // as the other CONSTANT_GENERATION rows moved there earlier.
#if NOT_EXCLUDED(OP_min_max_datatype)
      // min_max_datatype.cpp:31-35: 0 real inputs (nIn=-2); iArgs dataType
      // (DataTypeUtils::fromInt code, FLOAT32=5) and minOrMax (0=min).
      withIArgs({"min_max_datatype", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                 LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE, IndexMovement{},
                 ConstantGenIotaKind::DTYPE_LIMIT},
                {{"dataType", 0, 5}, {"minOrMax", 1, 0}}),
#endif
      // onehot is not registered in this table:
      // onehot.cpp requires depth = INT_ARG(1) > 0 (REQUIRE_TRUE in both the
      // impl and the shape fn); with no IArgs it defaults to 0 and throws.
      // See the block following `for (const auto& row : rows) ...` below,
      // same convention as the other CONSTANT_GENERATION rows registered
      // there instead.
      // eye/lin_space are not registered in this table either:
      // eye.cpp's shape fn (block.width()==0 path) reads numRows/numCols
      // straight from IArgs[0]/[1] (auto-prepending a -99 'c' order marker
      // when the first entry isn't already -99/-102); lin_space.cpp reads
      // start=T_ARG(0), a step/stop value=T_ARG(1), num=I_ARG(0). Both throw
      // ("Size is not provided for eye op." / numT()==2 && numI()>0 gate)
      // with empty TArgs/IArgs. See the block following
      // `for (const auto& row : rows) ...` below, same convention as the
      // other CONSTANT_GENERATION rows moved there earlier.
#if NOT_EXCLUDED(OP_size_at)
      // size_at.cpp:36: dim = INT_ARG(0), normalized against the source
      // tensor's rank. A coverage probe wires its slot's iArgs from this
      // row's own iArgDefaults (KernelLaneCoverage.cpp), never from a real
      // call site, so without a declared default the probe leaves
      // slot.args.iArgs null and ConstantGenerationContract.cpp's
      // shapeMetadataRowAdmissionReason declines every dtype with "size_at
      // has no iArgs[0] (dim) to read". dim=0 is valid for every probe shape
      // this family uses (shape_of/rank/size's own default rank is >= 1).
      withIArgs({"size_at", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                 LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE, IndexMovement{},
                 ConstantGenIotaKind::SIZE_AT_OF},
                {{"dim", 0, 0}}),
#endif
#if NOT_EXCLUDED(OP_size)
      {"size", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
       LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE, IndexMovement{},
       ConstantGenIotaKind::SIZE_OF},
#endif
#if NOT_EXCLUDED(OP_rank)
      {"rank", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
       LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE, IndexMovement{},
       ConstantGenIotaKind::RANK_OF},
#endif
      // sequence_mask is not registered in this table:
      // sequence_mask.cpp's shape fn derives maxlen from the ACTUAL MAXIMUM
      // VALUE held in the lengths tensor itself (input->argMax() then
      // input->e<LongType>(argMaxInd)), not from an IArg default -- a
      // generic non-shape sweep tensor's garbage content becomes a
      // shape-corrupting maxlen. Needs a small literal lengths tensor, not
      // an IArg/scalar default. See the block following
      // `for (const auto& row : rows) ...` below, same convention as the
      // other CONSTANT_GENERATION rows moved there earlier.
#if NOT_EXCLUDED(OP_fill_as)
      {"fill_as", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
       LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::FILL},
#endif
#if NOT_EXCLUDED(OP_random_shuffle)
      // random_shuffle needs at least 2 rows along its leading dim to have
      // anything to permute ("random_shuffle with fewer than 2 rows has
      // nothing to permute").
      withSampleShapes({"random_shuffle", CONSTANT_GENERATION, 1, MatmulExpansion::NONE, LayoutExpansion::NONE,
                         LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::RNG, SourceCoordKind::AFFINE,
                         IndexMovement{}, ConstantGenIotaKind::ARITHMETIC_SEQUENCE, false,
                         ConstantGenRngKind::PERMUTATION},
                        {{2, 3}}),
#endif
#if NOT_EXCLUDED(OP_randomuniform)
      // IArg 1 is the seed, only when numIArgs > 1 (uniform.cpp:62; ADR-0126).
      // RandomGenerationContract.cpp:176 (UniformDistribution) sets
      // extraArguments=2 (min, max); 0 declared TArgs previously failed
      // RandomGenerationContract.cpp:747-749's "random schedule scalar
      // argument missing" gate.
      // uniform.cpp:95-98: DECLARE_TYPES(randomuniform) accepts ALL_INTS at
      // input 0 and ALL_FLOATS/ALL_INTS at output 0 -- no BOOL; narrowed from
      // categoryRow()'s KDT_COMMON_TYPES default.
      // uniform.cpp:78-80 (DECLARE_SHAPE_FN): input 0's entire value vector is the output
      // shape (in->asVectorT<LongType>()). Without a declared sample, the coverage probe's
      // generic AFFINE default fills operand 0 with the row's own uniform [4, 64] sample
      // shape (256 elements), which the native shape fn then reads as a 256-dimensional
      // output request ("Rank is too high: 256"). literalIntInput fixes operand 0's content
      // at the small shape vector [4, 64] instead.
      // uniform.cpp:81: D_ARG(0) types output 0 (FLOAT32 without it), so the sample binds the census dtype there.
      withSampleDTypeArguments(
          withLiteralInt(withTArgs({"randomuniform", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                 LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::RNG, SourceCoordKind::AFFINE, IndexMovement{},
                 ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: RNG, not IOTA */,
                 /*constantGenReadsInitBArg0*/ false, ConstantGenRngKind::UNIFORM, /*randomSeedArgument*/ 1},
                {0.0, 1.0}),
                {{0, {4, 64}, DataType::INT32, {2}}}),
          1),
#endif
#if NOT_EXCLUDED(OP_random_normal)
      // Modern random_normal routes through the same SpecialRandomOp middle-pairing
      // path as the legacy GaussianDistribution opNumber (special_random_ops.h) --
      // RandomGenerationContract's GAUSSIAN kind, not a standalone per-element draw.
      // RandomGenerationContract.cpp:183-187 sets extraArguments=2 (mean, stddev)
      // for GAUSSIAN; GAUSSIAN is also one of the kinds whose handler reads
      // stddev unconditionally regardless of tensor coverage
      // (RandomGenerationContract.cpp:742), so a declared scalar is required.
      // normal.cpp:40-42 (DECLARE_SHAPE_FN): input 0's entire value vector is the output
      // shape, same construction as randomuniform above. literalIntInput fixes operand 0's
      // content at [4, 64] so the probe builds a valid 2-D sample instead of misreading the
      // generic 256-element default fill as a 256-dimensional shape request.
      // normal.cpp:45: D_ARG(0) types output 0 (FLOAT32 without it), so the sample binds the census dtype there.
      withSampleDTypeArguments(
          withLiteralInt(withTArgs({"random_normal", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                 LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::RNG, SourceCoordKind::AFFINE, IndexMovement{},
                 ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: RNG, not IOTA */,
                 /*constantGenReadsInitBArg0*/ false, ConstantGenRngKind::GAUSSIAN},
                {0.0, 1.0}),
                {{0, {4, 64}, DataType::INT32, {2}}}),
          1),
#endif
#if NOT_EXCLUDED(OP_random_bernoulli)
      // RandomGenerationContract.cpp:179 (BernoulliDistribution) sets
      // extraArguments=1 (probability).
      // bernoulli.cpp:41-43 (DECLARE_SHAPE_FN): input 0's entire value vector is the output
      // shape, same construction as randomuniform above. literalIntInput fixes operand 0's
      // content at [4, 64] so the probe builds a valid 2-D sample instead of misreading the
      // generic 256-element default fill as a 256-dimensional shape request.
      // bernoulli.cpp:46: D_ARG(0) types output 0 (FLOAT32 without it), so the sample binds the census dtype there.
      withSampleDTypeArguments(
          withLiteralInt(withTArgs({"random_bernoulli", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                 LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::RNG, SourceCoordKind::AFFINE, IndexMovement{},
                 ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: RNG, not IOTA */,
                 /*constantGenReadsInitBArg0*/ false, ConstantGenRngKind::BERNOULLI},
                {0.5}),
                {{0, {4, 64}, DataType::INT32, {2}}}),
          1),
#endif
#if NOT_EXCLUDED(OP_random_exponential)
      // RandomGenerationContract.cpp:189-190 (ExponentialDistribution) sets
      // extraArguments=1 (lambda).
      // exponential.cpp:42-44 (DECLARE_SHAPE_FN): input 0's entire value vector is the output
      // shape, same construction as randomuniform above. literalIntInput fixes operand 0's
      // content at [4, 64] so the probe builds a valid 2-D sample instead of misreading the
      // generic 256-element default fill as a 256-dimensional shape request.
      // exponential.cpp:47: D_ARG(0) types output 0 (FLOAT32 without it), so the sample binds the census dtype there.
      withSampleDTypeArguments(
          withLiteralInt(withTArgs({"random_exponential", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                 LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::RNG, SourceCoordKind::AFFINE, IndexMovement{},
                 ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: RNG, not IOTA */,
                 /*constantGenReadsInitBArg0*/ false, ConstantGenRngKind::EXPONENTIAL},
                {1.0}),
                {{0, {4, 64}, DataType::INT32, {2}}}),
          1),
#endif
#if NOT_EXCLUDED(OP_random_poisson)
      // helpers::samplePoisson's bounded attempt loop (ADR 0130): Knuth's
      // multiplication method below lambda 10, Hormann's PTRS from 10 on --
      // RandomGenerationContract's POISSON kind, the same sampler *algorithm*
      // legacy opNum 15 (PoissonDistribution) uses. The draw stream differs:
      // this modern row cycles parameters via remainder and draws through
      // modernDraw(position*65536 + draw); legacy draws through the
      // CounterSampling position+draw*length stream with forced float32 and
      // open-interval epsilon. Same kind, two distinct streams.
      // IArg 0 is the seed (poisson.cpp:37; ADR-0126). poisson.cpp:31-53:
      // input 0 is an INT "shape" tensor whose VALUES are the leading output
      // dims (in->asVectorT<LongType>()), input 1 is the FLOAT lambda tensor
      // whose own shape becomes the trailing output dims -- literalIntInput
      // supplies input 0's content (and forces its dtype to INT32, matching
      // DECLARE_TYPES(random_poisson)'s setAllowedInputTypes(0, {ALL_INTS})).
      // poisson.cpp's DECLARE_TYPES(random_poisson) sets setAllowedInputTypes(1, {ALL_FLOATS})
      // for the lambda operand, but this row's literalIntInput only fixes operand 0 (the
      // INT32 shape tensor); operand 1 was still swept across categoryRow()'s KDT_COMMON_TYPES
      // default (BOOL/INTEGER included), which the native op rejects outright ("Expected data
      // types: HALF,FLOAT,DOUBLE,BFLOAT16") -- over-admission, not a construction gap.
      withLiteralInt(withSampleShapes({"random_poisson", CONSTANT_GENERATION, 2, MatmulExpansion::NONE,
                                        LayoutExpansion::NONE, LayoutBoundaryRule::CONSTANT,
                                        ConstantGenExpansion::RNG, SourceCoordKind::AFFINE, IndexMovement{},
                                        ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: RNG, not IOTA */,
                                        /*constantGenReadsInitBArg0*/ false, ConstantGenRngKind::POISSON,
                                        /*randomSeedArgument*/ 0},
                                       {{2}, {4}}),
                      {{0, {2, 3}, DataType::INT32, {2}}}),
#endif
#if NOT_EXCLUDED(OP_random_gamma)
      // helpers::sampleGamma's bounded attempt loop (ADR 0130): Marsaglia and
      // Tsang's method, shape < 1 boosted through Gamma(alpha + 1) U^(1/alpha)
      // -- RandomGenerationContract's GAMMA kind, the same sampler *algorithm*
      // legacy opNum 16 (GammaDistribution) uses. The draw stream differs:
      // this modern row cycles parameters via remainder and draws through
      // modernDraw(position*65536 + draw); legacy draws through the
      // CounterSampling position+draw*length stream with forced float32 and
      // open-interval epsilon. Same kind, two distinct streams.
      // IArg 0 is the seed (gamma.cpp:45; ADR-0126). gamma.cpp:31-50: input 0
      // is an INT "shape" tensor whose VALUES are the leading output dims
      // (in->asVectorT<LongType>()), input 1 is the FLOAT alpha tensor whose
      // own shape becomes the trailing output dims (the optional 3rd beta
      // input is left unwired; block.width()==2 skips it). literalIntInput
      // supplies input 0's content and forces its dtype to INT32, matching
      // DECLARE_TYPES(random_gamma)'s setAllowedInputTypes(0, {ALL_INTS}).
      // The dtype cell is alpha (input 1, the first unpinned operand), so the
      // row's dtypes derive from DECLARE_TYPES(random_gamma)'s ALL_FLOATS.
      withLiteralInt(withSampleShapes({"random_gamma", CONSTANT_GENERATION, 2, MatmulExpansion::NONE,
                                        LayoutExpansion::NONE, LayoutBoundaryRule::CONSTANT,
                                        ConstantGenExpansion::RNG, SourceCoordKind::AFFINE, IndexMovement{},
                                        ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: RNG, not IOTA */,
                                        /*constantGenReadsInitBArg0*/ false, ConstantGenRngKind::GAMMA,
                                        /*randomSeedArgument*/ 0},
                                       {{2}, {4}}),
                     {{0, {2, 3}, DataType::INT32, {2}}}),
#endif
#if NOT_EXCLUDED(OP_dropout)
      // helpers/dropout.h's per-element keep mask -- RandomGenerationContract's
      // DROPOUT kind (a single bounded base draw, kernelspec/KernelSpec.h).
      // IArg 0 is a seed, but it is deliberately OUT of the shared seed-argument
      // contract (RandomGenerationContract.h): helpers/cpu/dropout.cpp's
      // dropoutStream(seed, rng) builds a LOCAL RandomGenerator(DROPOUT_ROOT_SEED, seed)
      // for a nonzero seed and never reads or mutates the persistent context generator
      // (rng.rewindH only runs in the seed == 0 branch) -- the complete opposite of
      // applySeedArgument's rng.setStates(seed, seed ^ 0xdeadbeef) on that same
      // persistent generator. Routing this row through applyRandomSeedArgument would
      // corrupt the context generator for every op downstream of dropout in the same
      // plan, something native never does. Leave randomSeedArgument at the -1 default.
      // The seed override itself is described by the SEPARATE
      // randomStreamRootSeed/randomLocalStreamSeedArgument fields (KernelSpec.h) --
      // LOCAL_ROOT_SEED(DROPOUT_ROOT_SEED, IArg 0) -- consumed only through
      // kernelspec::describeRandomStreamSource(), never a per-lane op-name check.
      // dropout.cpp:116: CUSTOM_OP_IMPL(dropout, 1, 2, true, 1, 1) needs 1
      // input, T_ARG(0) a keep probability in (0,1], and IArg(0) a seed.
      // RandomGenerationContract.cpp:178 (DropOut) sets extraArguments=1 --
      // RandomGenerationContract.cpp:747-749's "random schedule scalar
      // argument missing" fires whenever a row's declared TArgs are fewer
      // than that, which this row's 0 TArgs previously was.
      // dropout.cpp:139-141: DECLARE_TYPES(dropout) accepts only ALL_FLOATS at
      // input 0 and output 0; narrowed from categoryRow()'s KDT_COMMON_TYPES
      // default, which also swept BOOL/ints that the op rejects.
      withSampleShapes(withTArgs(withIArgs({"dropout", CONSTANT_GENERATION, 1, MatmulExpansion::NONE,
                                             LayoutExpansion::NONE, LayoutBoundaryRule::CONSTANT,
                                             ConstantGenExpansion::RNG, SourceCoordKind::AFFINE, IndexMovement{},
                                             ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: RNG, not IOTA */,
                                             /*constantGenReadsInitBArg0*/ false, ConstantGenRngKind::DROPOUT,
                                             /*randomSeedArgument*/ -1,
                                             /*randomStreamRootSeed*/ sd::ops::helpers::DROPOUT_ROOT_SEED,
                                             /*randomLocalStreamSeedArgument*/ 0},
                                            {{"seed", 0, 0}}),
                                 {0.5}),
                        {{4, 6}}),
      // alpha_dropout shares dropout's own NOT_EXCLUDED(OP_dropout) guard
      // (parity_ops.h) -- its keep mask is the same draw, ALPHA_DROPOUT only
      // changes the affine map applied after the draw. IArg 0 is a seed with the
      // exact same dropoutStream() local-generator convention as "dropout" above
      // (alphaDropOutFunctor calls the same dropoutStream() helper) -- out of the
      // shared seed-argument contract for the same reason; leave at the -1 default.
      // Same stream-source override as "dropout" above. dropout.cpp:181:
      // CUSTOM_OP_IMPL(alpha_dropout, 1, 2, true, 4, 1) reads T_ARG(0..3) as
      // keepProb, alpha, alphaPrime, beta -- RandomGenerationContract.cpp:188
      // (AlphaDropOut) sets extraArguments=4, matching the same "scalar
      // argument missing" gate dropout above hits with 0 TArgs declared.
      // dropout.cpp:203-205: DECLARE_TYPES(alpha_dropout) accepts only
      // ALL_FLOATS at input 0 and output 0 (input 1's noise is index 1, not
      // checked here); narrowed from categoryRow()'s KDT_COMMON_TYPES default.
      withSampleShapes(withTArgs(withIArgs({"alpha_dropout", CONSTANT_GENERATION, 1, MatmulExpansion::NONE,
                                             LayoutExpansion::NONE, LayoutBoundaryRule::CONSTANT,
                                             ConstantGenExpansion::RNG, SourceCoordKind::AFFINE, IndexMovement{},
                                             ConstantGenIotaKind::ARITHMETIC_SEQUENCE /* unused: RNG, not IOTA */,
                                             /*constantGenReadsInitBArg0*/ false,
                                             ConstantGenRngKind::ALPHA_DROPOUT, /*randomSeedArgument*/ -1,
                                             /*randomStreamRootSeed*/ sd::ops::helpers::DROPOUT_ROOT_SEED,
                                             /*randomLocalStreamSeedArgument*/ 0},
                                            {{"seed", 0, 0}}),
                                 {0.5, 1.0, 0.0, 1.0}),
                        {{4, 6}}),
#endif

  // ── CONVOLUTION (pooling included) ──
  // Every row below names its structural composition (ConvolutionExpansion,
  // KernelSpec.h; decode in ConvolutionContract.h), and every forward op's
  // backprop has its own row (ADR-0141: no backend-catalog-only identity).
  // conv and its backprop share one NOT_EXCLUDED(OP_<fwd>) guard because that is
  // the selective-render guard native itself compiles them under (e.g.
  // conv2d.cpp wraps both conv2d and conv2d_bp in one #if NOT_EXCLUDED(OP_
  // conv2d) block). im2col / col2im name the IM2COL / COL2IM expansions -- the
  // shared gather/scatter conv/deconv compose -- and causal_conv1d names
  // DEPTHWISE_IM2COL_GEMM.
      // conv1d iArgs (conv1d.cpp:41-45,125-130): kW,sW,pW,dW,paddingMode;
      // isNCW defaults to NWC [bS,iW,iC] when the 6th iArg is absent.
      // weights [kW,iC,oC] (wFormat 0 default). kernel=2,stride=1,pad=0,
      // dilation=1 gives oW=iW-kW+1=3 for the _bp row's gradO sample.
#if NOT_EXCLUDED(OP_conv1d)
      // conv1d.cpp:186-189 / 422-426: DECLARE_TYPES accepts ALL_FLOATS/ALL_INTS
      // (plus QINT8/QINT16, not a KDT_* bit) at input 0 and ALL_FLOATS at
      // output 0 -- no BOOL; narrowed from categoryRow()'s KDT_COMMON_TYPES
      // default via convRow().
      // ADR-0194 6e: every forward convolution row below also states its bias call ([oC] at input 2), and every _bp
      // row its bias call (bias at input 2, gradO moved to input 3: conv1d.cpp:213-215 and its siblings), so the
      // census judges the call a lane receives when a graph passes a bias.
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("conv1d", ConvolutionExpansion::CONV_IM2COL_GEMM, 1),
                                      {{"kW", 0, 2}, {"sW", 1, 1}, {"pW", 2, 0}, {"dW", 3, 1}, {"paddingMode", 4, 0}}),
                            {{1, 4, 2}, {2, 2, 3}}), 2),
          {{1, 4, 2}, {2, 2, 3}, {3}}),
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("conv1d_bp", ConvolutionExpansion::CONV_IM2COL_GEMM_BP, 1),
                                      {{"kW", 0, 2}, {"sW", 1, 1}, {"pW", 2, 0}, {"dW", 3, 1}, {"paddingMode", 4, 0}}),
                            {{1, 4, 2}, {2, 2, 3}, {1, 3, 3}}), 3),
          {{1, 4, 2}, {2, 2, 3}, {3}, {1, 3, 3}}),
#endif
      // conv2d iArgs (conv2d.cpp:46-56): kH,kW,sH,sW,pH,pW,dH,dW,isSameMode;
      // isNCHW defaults NCHW [bS,iC,iH,iW] when the 10th iArg is absent,
      // weights [kH,kW,iC,oC] (wFormat 0). kernel=2,stride=1,pad=0 gives
      // oH=oW=3 for the _bp row's gradO sample.
#if NOT_EXCLUDED(OP_conv2d)
      // Float, quantized (UINT8|INT8 x INT8 -> FLOAT32, int32-accumulated) and one-integer-type signatures.
      // An integer conv2d is im2col (a copy), a GEMM in AggregateType's wrapping twin and a wrapping bias add:
      // ring arithmetic modulo 2^bits (MODULAR), as every integer convolution row below.
      withAlternativeSampleShapes(
          withIntegerOverflow(withSignatures(withInputs(withSampleShapes(withIArgs(convRow("conv2d", ConvolutionExpansion::CONV_IM2COL_GEMM),
                                      {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                       {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                            {{1, 2, 4, 4}, {2, 2, 2, 3}}), 2), conv2dConvolutionSignatures()), IntegerOverflow::MODULAR),
          {{1, 2, 4, 4}, {2, 2, 2, 3}, {3}}),
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("conv2d_bp", ConvolutionExpansion::CONV_IM2COL_GEMM_BP),
                                      {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                       {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                            {{1, 2, 4, 4}, {2, 2, 2, 3}, {1, 3, 3, 3}}), 3),
          {{1, 2, 4, 4}, {2, 2, 2, 3}, {3}, {1, 3, 3, 3}}),
      // conv2d_input_bp (conv2d.cpp:330-392): (gradIShape[4], weights, gradO)
      // -> gradI, conv2dBP's data gradient over a scratch input whose shape is
      // gradIShape's VALUES. Same iArg layout as conv2d_bp; the rank-1 operand
      // 0 resolves to ConvolutionBindings::outputShape, not data.
      withLiteralInt(withInputs(withSampleShapes(withIArgs(convRow("conv2d_input_bp", ConvolutionExpansion::CONV_IM2COL_GEMM_BP),
                                  {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                        {{4}, {2, 2, 2, 3}, {1, 3, 3, 3}}), 3),
                     {{0, {1, 2, 4, 4}, DataType::INT32, {4}}}),
#endif
      // conv3dnew iArgs (conv3d.cpp:47-59): kD,kH,kW,sD,sH,sW,pD,pH,pW,dD,dH,
      // dW,paddingMode; isNCDHW defaults NCDHW when the 14th iArg is absent,
      // weights [kD,kH,kW,iC,oC] (wFormat 0). kernel=2,stride=1,pad=0 gives
      // oD=oH=oW=3 for the _bp row's gradO sample.
#if NOT_EXCLUDED(OP_conv3dnew)
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("conv3dnew", ConvolutionExpansion::CONV_IM2COL_GEMM, 3),
                                      {{"kD", 0, 2}, {"kH", 1, 2}, {"kW", 2, 2}, {"sD", 3, 1}, {"sH", 4, 1},
                                       {"sW", 5, 1}, {"pD", 6, 0}, {"pH", 7, 0}, {"pW", 8, 0}, {"dD", 9, 1},
                                       {"dH", 10, 1}, {"dW", 11, 1}, {"paddingMode", 12, 0}}),
                            {{1, 2, 4, 4, 4}, {2, 2, 2, 2, 3}}), 2),
          {{1, 2, 4, 4, 4}, {2, 2, 2, 2, 3}, {3}}),
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("conv3dnew_bp", ConvolutionExpansion::CONV_IM2COL_GEMM_BP, 3),
                                      {{"kD", 0, 2}, {"kH", 1, 2}, {"kW", 2, 2}, {"sD", 3, 1}, {"sH", 4, 1},
                                       {"sW", 5, 1}, {"pD", 6, 0}, {"pH", 7, 0}, {"pW", 8, 0}, {"dD", 9, 1},
                                       {"dH", 10, 1}, {"dW", 11, 1}, {"paddingMode", 12, 0}}),
                            {{1, 2, 4, 4, 4}, {2, 2, 2, 2, 3}, {1, 3, 3, 3, 3}}), 3),
          {{1, 2, 4, 4, 4}, {2, 2, 2, 2, 3}, {3}, {1, 3, 3, 3, 3}}),
#endif
      // depthwise_conv2d iArgs (depthwiseConv2d.cpp:47-?): same kH..isSameMode
      // layout as conv2d; weights [kH,kW,iC,mC] (wFormat 0), output channels
      // iC*mC. kernel=2,stride=1,pad=0 gives oH=oW=3, gradO channels=iC*mC=6.
#if NOT_EXCLUDED(OP_depthwise_conv2d)
      // Bias [oC] = [iC * mC] = [6] (depthwiseConv2d.cpp:42, :221).
      withAlternativeSampleShapes(
          withIntegerOverflow(withSignatures(withInputs(withSampleShapes(withIArgs(convRow("depthwise_conv2d", ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM),
                                      {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                       {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                            {{1, 2, 4, 4}, {2, 2, 2, 3}}), 2), quantizableConvolutionSignatures()), IntegerOverflow::MODULAR),
          {{1, 2, 4, 4}, {2, 2, 2, 3}, {6}}),
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("depthwise_conv2d_bp", ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP),
                                      {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                       {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                            {{1, 2, 4, 4}, {2, 2, 2, 3}, {1, 6, 3, 3}}), 3),
          {{1, 2, 4, 4}, {2, 2, 2, 3}, {6}, {1, 6, 3, 3}}),
#endif
      // sconv2d iArgs: same kH..isSameMode layout as depthwise_conv2d; its
      // own forward row omits weightsPoint/bias (block.width()==2), so
      // oC = iC*mC = 6. sconv2d_bp.cpp:236-238 orders inputs
      // (input, gradO, weightsDepth), not (input, weights, gradO).
#if NOT_EXCLUDED(OP_sconv2d)
      // ADR-0194 6e: sconv2d's longer calls (sconv2d.cpp:50-58): alt0 pointwise weights [1, 1, iC*mC=6, oC=4] and
      // bias [4]; alt1 pointwise only; alt2 bias only ([iC*mC] = [6]; native tells the two 3-operand calls apart by
      // operand 2's rank, and so does KernelSpecContract#censusCellOfCall). sconv2d_bp (sconv2d.cpp:287-308) states
      // the same three calls after (input, gradO, weightsDepth), gradO at the call's own oC.
      withAlternativeSampleShapes(withAlternativeSampleShapes(withAlternativeSampleShapes(
          withIntegerOverflow(withSignatures(withInputs(withSampleShapes(withIArgs(convRow("sconv2d", ConvolutionExpansion::SEPARABLE_IM2COL_GEMM),
                                      {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                       {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                            {{1, 2, 4, 4}, {2, 2, 2, 3}}), 2), quantizableConvolutionSignatures()), IntegerOverflow::MODULAR),
          {{1, 2, 4, 4}, {2, 2, 2, 3}, {1, 1, 6, 4}, {4}}),
          {{1, 2, 4, 4}, {2, 2, 2, 3}, {1, 1, 6, 4}}),
          {{1, 2, 4, 4}, {2, 2, 2, 3}, {6}}),
      withAlternativeSampleShapes(withAlternativeSampleShapes(withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("sconv2d_bp", ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP),
                                      {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                       {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                            {{1, 2, 4, 4}, {1, 6, 3, 3}, {2, 2, 2, 3}}), 3),
          {{1, 2, 4, 4}, {1, 4, 3, 3}, {2, 2, 2, 3}, {1, 1, 6, 4}, {4}}),
          {{1, 2, 4, 4}, {1, 4, 3, 3}, {2, 2, 2, 3}, {1, 1, 6, 4}}),
          {{1, 2, 4, 4}, {1, 6, 3, 3}, {2, 2, 2, 3}, {6}}),
#endif
      // deconv2d iArgs (deconv2d.cpp:50-58): same kH..isSameMode layout;
      // weights [kH,kW,oC,iC] (wFormat 0, note oC/iC reversed from conv2d).
      // convolutions.h:344-345 calcOutDimDeconv VALID: out = s*(in-1) +
      // dilatedKernel - 2p = 1*3 + 2 - 0 = 5, so the _bp row's gradO sample
      // is [1,oC,5,5].
#if NOT_EXCLUDED(OP_deconv2d)
      withAlternativeSampleShapes(
          withIntegerOverflow(withSignatures(withInputs(withSampleShapes(withIArgs(convRow("deconv2d", ConvolutionExpansion::DECONV_GEMM_COL2IM),
                                      {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                       {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                            {{1, 2, 4, 4}, {2, 2, 3, 2}}), 2), quantizableConvolutionSignatures()), IntegerOverflow::MODULAR),
          {{1, 2, 4, 4}, {2, 2, 3, 2}, {3}}),
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("deconv2d_bp", ConvolutionExpansion::DECONV_GEMM_COL2IM_BP),
                                      {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                       {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                            {{1, 2, 4, 4}, {2, 2, 3, 2}, {1, 3, 5, 5}}), 3),
          {{1, 2, 4, 4}, {2, 2, 3, 2}, {3}, {1, 3, 5, 5}}),
      // deconv2d_tf (deconv2d_tf.cpp:34-97, guarded by OP_deconv2d): TF's
      // conv2d_transpose run as conv2d_input_bp -- (gradIShape[4], weights
      // [kH,kW,iC,oC], gradO) -> gradI via conv2dBP's data gradient, so it is a
      // CONV_IM2COL_GEMM_BP row (conv2d's weight roles and padding), not a
      // deconv one. Operand 0 resolves to ConvolutionBindings::outputShape.
      withIntegerOverflow(withLiteralInt(withInputs(withSampleShapes(withIArgs(convRow("deconv2d_tf", ConvolutionExpansion::CONV_IM2COL_GEMM_BP),
                                  {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                        {{4}, {2, 2, 2, 3}, {1, 3, 3, 3}}), 3),
                     {{0, {1, 2, 4, 4}, DataType::INT32, {4}}}), IntegerOverflow::MODULAR),
#endif
      // deconv3d iArgs (deconv3d.cpp:47-?): kD,kH,kW,sD,sH,sW,pD,pH,pW,dD,dH,
      // dW,isSameMode; weights [kD,kH,kW,oC,iC] (wFormat 0).
#if NOT_EXCLUDED(OP_deconv3d)
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("deconv3d", ConvolutionExpansion::DECONV_GEMM_COL2IM, 3),
                                      {{"kD", 0, 2}, {"kH", 1, 2}, {"kW", 2, 2}, {"sD", 3, 1}, {"sH", 4, 1},
                                       {"sW", 5, 1}, {"pD", 6, 0}, {"pH", 7, 0}, {"pW", 8, 0}, {"dD", 9, 1},
                                       {"dH", 10, 1}, {"dW", 11, 1}, {"isSameMode", 12, 0}}),
                            {{1, 2, 4, 4, 4}, {2, 2, 2, 3, 2}}), 2),
          {{1, 2, 4, 4, 4}, {2, 2, 2, 3, 2}, {3}}),
      // deconv3d_bp (deconv3d.cpp:208-214): input, weights, [bias], gradO --
      // deconv2d_bp's operand order at rank 3. VALID out = 1*(4-1) + 2 - 0 = 5,
      // so the gradO sample is [1,oC,5,5,5].
      withAlternativeSampleShapes(
          withInputs(withSampleShapes(withIArgs(convRow("deconv3d_bp", ConvolutionExpansion::DECONV_GEMM_COL2IM_BP, 3),
                                      {{"kD", 0, 2}, {"kH", 1, 2}, {"kW", 2, 2}, {"sD", 3, 1}, {"sH", 4, 1},
                                       {"sW", 5, 1}, {"pD", 6, 0}, {"pH", 7, 0}, {"pW", 8, 0}, {"dD", 9, 1},
                                       {"dH", 10, 1}, {"dW", 11, 1}, {"isSameMode", 12, 0}}),
                            {{1, 2, 4, 4, 4}, {2, 2, 2, 3, 2}, {1, 3, 5, 5, 5}}), 3),
          {{1, 2, 4, 4, 4}, {2, 2, 2, 3, 2}, {3}, {1, 3, 5, 5, 5}}),
#endif
      // im2col iArgs (im2col.cpp:41-49): kernelHeight,kernelWidth,strideY,
      // strideX,padHeight,padWidth,dY,dX,isSameMode; input rank4 required
      // (im2col.cpp:38), output rank6 is shape-fn computed.
#if NOT_EXCLUDED(OP_im2col)
      withInputs(withSampleShapes(withIArgs(convRow("im2col", ConvolutionExpansion::IM2COL),
                                  {{"kernelHeight", 0, 2}, {"kernelWidth", 1, 2}, {"strideY", 2, 1},
                                   {"strideX", 3, 1}, {"padHeight", 4, 0}, {"padWidth", 5, 0}, {"dY", 6, 1},
                                   {"dX", 7, 1}, {"isSameMode", 8, 0}}),
                        {{1, 2, 4, 4}}), 1),
#endif
      // 2D pool iArgs (maxpool2d.cpp:37-49, avgpool2d.cpp:40-50): kH,kW,sH,sW,
      // pH,pW,dH,dW,isSameMode[,extraParam0]; kernel=stride=1,pad=0,dilation=1
      // keeps oH=oW=iH=iW so the bp row's gradO sample needs no separate
      // output-shape arithmetic. isNCHW defaults true (no 11th iArg), so the
      // sample is NCHW [bS,iC,iH,iW].
#if NOT_EXCLUDED(OP_maxpool2d)
      withInputs(withSampleShapes(withIArgs(convRow("maxpool2d", ConvolutionExpansion::MAX_POOL),
                                  {{"kH", 0, 1}, {"kW", 1, 1}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                        {{1, 4, 4, 4}}), 1),
      withInputs(withSampleShapes(withIArgs(convRow("maxpool2d_bp", ConvolutionExpansion::MAX_POOL_BP),
                                  {{"kH", 0, 1}, {"kW", 1, 1}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                        {{1, 4, 4, 4}, {1, 4, 4, 4}}), 2),
#endif
      // max_pool_with_argmax (maxpool_with_argmax.cpp:33-78): same kH..isSameMode
      // layout and NCHW-default sample as maxpool2d above, reusing the same
      // ConvolutionExpansion::MAX_POOL -- the row only describes
      // inputs/iArgs/sample shapes for lowering, so its second (argmax
      // indices) output needs no accommodation here. That output is
      // produced by PoolingTemplates.h's own forward part-3 stage
      // (poolingStagesOf/emitPoolingStage) once WindowInvocation.h's
      // describeWindowInvocation sees this row's exact
      // ConvolutionExpansion::MAX_POOL with a real 2nd output and sets
      // PoolingProgram::argmaxOutSlot -- the MAX_POOL expansion could not
      // previously emit that output at all (its forward stage only ever
      // returned the pooled value, discarding the same scan's own argmax
      // tap), so admitting this row without that extension would have
      // silently dropped the indices output on every lane that admitted it.
#if NOT_EXCLUDED(OP_max_pool_with_argmax)
      withInputs(withSampleShapes(withIArgs(convRow("max_pool_with_argmax", ConvolutionExpansion::MAX_POOL),
                                  {{"kH", 0, 1}, {"kW", 1, 1}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0}}),
                        {{1, 4, 4, 4}}), 1),
#endif
#if NOT_EXCLUDED(OP_avgpool2d)
      // A 2x2 window (stride 1, no padding: 4x4 -> 3x3), like pnormpool2d's
      // probe below: a single-tap window has nothing to accumulate, so only a
      // multi-tap one exercises the window sum's accumulator type (native's
      // AggregateType AccT; PoolingProgram::sumType) and the valid-count
      // division (extraParam0 0).
      // An integer image sums its window in AggregateType<T> (ADR-0166: int32 for INT32/UINT32), native and every
      // lane alike (RowDispatch.cpp's pooling sum type), so the sum is integral arithmetic in a fixed width: WRAP.
      withIntegerOverflow(withInputs(withSampleShapes(withIArgs(convRow("avgpool2d", ConvolutionExpansion::AVG_POOL),
                                  {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0},
                                   {"extraParam0", 9, 0}}),
                        {{1, 4, 4, 4}}), 1), IntegerOverflow::WRAP),
      withInputs(withSampleShapes(withIArgs(convRow("avgpool2d_bp", ConvolutionExpansion::AVG_POOL_BP),
                                  {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0},
                                   {"extraParam0", 9, 0}}),
                        {{1, 4, 4, 4}, {1, 4, 3, 3}}), 2),
#endif
#if NOT_EXCLUDED(OP_pnormpool2d)
      withInputs(withSampleShapes(withIArgs(convRow("pnormpool2d", ConvolutionExpansion::PNORM_POOL),
                                  {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0},
                                   {"pnorm", 9, 2}}),
                        {{1, 2, 4, 4}}), 1),
      withTArgs(withInputs(withSampleShapes(withIArgs(convRow("pnormpool2d_bp", ConvolutionExpansion::PNORM_POOL_BP),
                                  {{"kH", 0, 2}, {"kW", 1, 2}, {"sH", 2, 1}, {"sW", 3, 1}, {"pH", 4, 0},
                                   {"pW", 5, 0}, {"dH", 6, 1}, {"dW", 7, 1}, {"isSameMode", 8, 0},
                                   {"pnorm", 9, 2}}),
                        {{1, 2, 4, 4}, {1, 2, 3, 3}}), 2), {1e-8}),
#endif
      // "pooling3d" (coverage-reconcile item R09c): maxpool3dnew/avgpool3dnew
      // (generic/nn/pooling/{maxpool3d,avgpool3d}.cpp) are the same
      // sliding-window reduce as their 2D counterparts, just rank 5
      // (NDHWC/NCDHW) instead of rank 4 -- same MAX_POOL/AVG_POOL expansion.
      // iArgs (maxpool3d.cpp:37-51, avgpool3d.cpp:37-51): kD,kH,kW,sD,sH,sW,
      // pD,pH,pW,dD,dH,dW,isSameMode,extraParam0; isNCDHW defaults true (no
      // 15th iArg). maxpool3dnew's kernel=stride=1 keeps oD=oH=oW=iD=iH=iW;
      // avgpool3dnew takes a 2x2x2 window (3^3 -> 2^3) so its window sum has
      // more than one tap to accumulate, as avgpool2d's probe above.
#if NOT_EXCLUDED(OP_maxpool3dnew)
      withInputs(withSampleShapes(withIArgs(convRow("maxpool3dnew", ConvolutionExpansion::MAX_POOL, 3),
                                  {{"kD", 0, 1}, {"kH", 1, 1}, {"kW", 2, 1}, {"sD", 3, 1}, {"sH", 4, 1},
                                   {"sW", 5, 1}, {"pD", 6, 0}, {"pH", 7, 0}, {"pW", 8, 0}, {"dD", 9, 1},
                                   {"dH", 10, 1}, {"dW", 11, 1}, {"isSameMode", 12, 0}, {"extraParam0", 13, 0}}),
                        {{1, 2, 3, 3, 3}}), 1),
      withInputs(withSampleShapes(withIArgs(convRow("maxpool3dnew_bp", ConvolutionExpansion::MAX_POOL_BP, 3),
                                  {{"kD", 0, 1}, {"kH", 1, 1}, {"kW", 2, 1}, {"sD", 3, 1}, {"sH", 4, 1},
                                   {"sW", 5, 1}, {"pD", 6, 0}, {"pH", 7, 0}, {"pW", 8, 0}, {"dD", 9, 1},
                                   {"dH", 10, 1}, {"dW", 11, 1}, {"isSameMode", 12, 0}, {"extraParam0", 13, 0}}),
                        {{1, 2, 3, 3, 3}, {1, 2, 3, 3, 3}}), 2),
#endif
#if NOT_EXCLUDED(OP_avgpool3dnew)
      // The window sum accumulates in AggregateType<T> as avgpool2d's above (ADR-0166): WRAP.
      withIntegerOverflow(withInputs(withSampleShapes(withIArgs(convRow("avgpool3dnew", ConvolutionExpansion::AVG_POOL, 3),
                                  {{"kD", 0, 2}, {"kH", 1, 2}, {"kW", 2, 2}, {"sD", 3, 1}, {"sH", 4, 1},
                                   {"sW", 5, 1}, {"pD", 6, 0}, {"pH", 7, 0}, {"pW", 8, 0}, {"dD", 9, 1},
                                   {"dH", 10, 1}, {"dW", 11, 1}, {"isSameMode", 12, 0}, {"extraParam0", 13, 0}}),
                        {{1, 2, 3, 3, 3}}), 1), IntegerOverflow::WRAP),
      withInputs(withSampleShapes(withIArgs(convRow("avgpool3dnew_bp", ConvolutionExpansion::AVG_POOL_BP, 3),
                                  {{"kD", 0, 2}, {"kH", 1, 2}, {"kW", 2, 2}, {"sD", 3, 1}, {"sH", 4, 1},
                                   {"sW", 5, 1}, {"pD", 6, 0}, {"pH", 7, 0}, {"pW", 8, 0}, {"dD", 9, 1},
                                   {"dH", 10, 1}, {"dW", 11, 1}, {"isSameMode", 12, 0}, {"extraParam0", 13, 0}}),
                        {{1, 2, 3, 3, 3}, {1, 2, 2, 2, 2}}), 2),
#endif

  // ── ROPE ──

  // ── FUSED_LLM ──
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
      // The row has no body: each instance's per-element program is composed
      // from its bound member specs by describeFusedElementwiseChain, so it is
      // not a per-element category row (ADR-0141 Sec.7 places it in FUSED_LLM).
      // fused_elementwise_chain.cpp:96,97: DECLARE_TYPES accepts only
      // ALL_FLOATS at input/output; narrowed from categoryRow()'s
      // KDT_COMMON_TYPES default.
      // A real chain ABI: one unary member and two binary members, whose
      // secondary operands follow the running value in member order.
      withIArgs({"fused_elementwise_chain", FUSED_LLM, 3},
                           {{"member0", 0, ops::helpers::FUSED_RELU},
                            {"member1", 1, ops::helpers::FUSED_MUL},
                            {"member2", 2, ops::helpers::FUSED_ADD}}),
#endif
  };
  for (const auto& row : rows) require(categoryRow(row).registerSpec(&err));

#if NOT_EXCLUDED(OP_pointwise_conv2d) && NOT_EXCLUDED(OP_conv2d)
  // pointwise_conv2d (pointwiseConv2d.cpp:31-91) is conv2d with a 1x1 kernel, stride 1, pad 0, dilation 1 and
  // isSameMode 1, with iArgs {isNHWC, wFormat} and an optional bias. A direct conv row cannot decode those iArgs,
  // because convolutionLayoutIArg is positional (ConvolutionContract.cpp). So the row is a RowGraph composite
  // (ADR-0156) over the existing conv2d row:
  // - Graphs (impl/RowGraph.cpp): kPointwiseConv2dGraph, the bias-less call at this row's samples, then one
  //   alternative per bias rank native admits (kPointwiseConv2dBiasGraph [oC], kPointwiseConv2dBiasRank2Graph
  //   [1, oC] / [oC, 1], kPointwiseConv2dBiasScalarGraph for oC == 1), each at its own samples. describeRowGraph
  //   declines a graph whose real input count or input ranks differ from the slot's, so selectCompositeGraph reaches
  //   the matching alternative with no separate predicate. Every graph states its dtype domain
  //   (pointwiseConv2dDomain: a call with an output dtype, float or integer; conv2d's own signatures carry both).
  // - Staging: on a streamed lane the conv2d part is the staged GEMM's CONTRACT and epilogue (NCHW, batch > 1).
  //   RowDispatchStages.cpp's appendPartStages flattens it into this row's stages and scratch pool.
  // - Types: see pointwiseConvolutionSignatures.
  require(categoryRow(withSignatures({"pointwise_conv2d", CONVOLUTION, 2}, pointwiseConvolutionSignatures()))
              .sampleInputShapes({{2, 2, 4, 4}, {1, 1, 2, 3}})
              // conv2d's GEMM and a wrapping bias add over an integer pair: ring arithmetic modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .composite(&kPointwiseConv2dGraph)
              .compositeAlternatives(
                  {&kPointwiseConv2dBiasGraph, &kPointwiseConv2dBiasRank2Graph, &kPointwiseConv2dBiasScalarGraph})
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_matmul)
  // matmul.cpp's DECLARE_TYPES allows only {ALL_FLOATS, ALL_INTS} on both
  // operands -- narrowed off categoryRow()'s KDT_COMMON_TYPES default (which
  // includes KDT_BOOL) the same way the other rows in this file that cannot
  // take BOOL are narrowed. Without this, a harness sweep at BOOL hits
  // "Expected data types:[ HALF,FLOAT,DOUBLE,... ]" on both inputs: the
  // catalog claimed a dtype the real op rejects outright, not a construction
  // gap (ADR-0141: admission must equal what the op can actually build/run).
  {
    // matmul.cpp emptyContraction: an empty x or y beside a non-empty z (only K is zero) writes z.
    MatmulArgSpec matmulArgs;
    matmulArgs.emptyContractionFills = true;
    require(categoryRow({"matmul", MATMUL, 2, MatmulExpansion::GEMM})
                .matmulArgs(matmulArgs)
                // An integer GEMM sums in AggregateType's wrapping twin (MmulHelper usualGemm): modulo 2^bits.
                .integerOverflow(IntegerOverflow::MODULAR)
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_rms_norm_linear)
  // llm_ops.cpp:1078-1081: x [...,K] rank>=2, gamma [K], w [K,N] rank2.
  // llm_ops.cpp:1170-1174 DECLARE_TYPES(rms_norm_linear): setAllowedInputTypes({ALL_FLOATS})
  // only -- narrow off categoryRow()'s KDT_COMMON_TYPES default, same mask as
  // fused_rms_norm_swiglu below. reduceBlock(rmsNormRowBlock()): this row's
  // leftPrologue reads a SUM pass (rmsNormLinearProgram), and every lane's
  // dispatchFoldOrder(MATMUL) calls kernel_templates::nativeOrderOf(*row, ...)
  // whenever matmulProgram.passes is non-empty -- see the "every normalization
  // row needs a reduceBlock" note on softmax_bp above, the identical gap.
  // rmsNormRowBlock(), reused (not invented): the same named block forward
  // rms_norm's own fused kernel folds its sumSq pass through.
  require(categoryRow({"rms_norm_linear", MATMUL, 3, MatmulExpansion::RMS_NORM_LINEAR})
              .sampleInputShapes({{4, 16}, {16}, {16, 6}})
              .reduceBlock(rmsNormRowBlock())
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
  // fused_llm_ops.cpp:447-456: x [..., hidden] rank>=2; gamma [hidden] rank1;
  // wGate/wUp [hidden, intermediate] rank2, sharing the intermediate dim.
  // reduceBlock(rmsNormRowBlock()): matmulArgs' rmsNormContractions=true below
  // reuses rmsNormLinearProgram()'s own SUM pass (ContractTemplates.cpp), so
  // this row needs the identical reduceBlock rms_norm_linear above needs, for
  // the identical reason -- see that row's comment.
  require(categoryRow({"fused_rms_norm_swiglu", MATMUL, 4, MatmulExpansion::FUSED_GEMM_SWIGLU})
              .matmulArgs({-1, false, false, -1, true})
              .sampleInputShapes({{4, 8}, {8}, {8, 6}, {8, 6}})
              .reduceBlock(rmsNormRowBlock())
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fused_bias_dropout_residual)
  // helpers/cpu/fused_llm_ops.cpp's fusedBiasDropoutResidual_ sums x + bias + residual in Acc
  // with no intermediate narrowing, and draws its mask from the same LOCAL stream as dropout:
  // RandomGenerator(DROPOUT_ROOT_SEED, seed != 0 ? seed : context node). It never resets the
  // context generator from the seed, so the row states the local stream, not randomSeedArgument.
  // The sum stages T densely and is assigned into an output of any float type (Z(T(acc))).
  require(KernelSpecBuilder("fused_bias_dropout_residual")
              .category(TERNARY).inputs(3).dtypes(KDT_FLOAT_TYPES)
              .traits(ops::OP_TRAIT_TERNARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_STATEFUL)
              .signature(builtinStagedFloatOutputSignature(3))
              // input [..., H], bias [H] (TRAILING broadcast), residual the input shape: the
              // only geometry native accepts, so the probe and every harness build it.
              .sampleInputShapes({{4, 64}, {64}, {4, 64}})
              .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                if (call.inputShapes.size() < 3) return "fused_bias_dropout_residual: requires 3 inputs";
                const std::vector<LongType>& x = call.inputShapes[0];
                const std::vector<LongType>& bias = call.inputShapes[1];
                const std::vector<LongType>& residual = call.inputShapes[2];
                if (x.empty()) return "fused_bias_dropout_residual: input must have rank >= 1";
                if (bias.size() != 1 || bias[0] != x.back())
                  return "fused_bias_dropout_residual: bias must be a 1D vector matching input's last dimension";
                if (residual != x) return "fused_bias_dropout_residual: residual shape must equal input shape";
                if (call.outputShape != x) return "fused_bias_dropout_residual: output shape must equal input shape";
                return "";
              })
              .randomLocalRootSeedStream(sd::ops::helpers::DROPOUT_ROOT_SEED, 0)
              .stochasticBiasSum([](ExprGraph& g) { return g.input(0) + g.input(1) + g.input(2); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_swiglu) || NOT_EXCLUDED(OP_geglu) || NOT_EXCLUDED(OP_reglu)
  // llm_composed_ops.cpp gluImpl: the gate half's activation lands in an input-typed scratch,
  // then multiplies the up half in that type, so the activation is storage-rounded before the
  // product. The activations are the legacy functors gluImpl applies: transform::Swish
  // (silu), transform::PreciseGELU and scalar::RELU with threshold 0.
  const auto gluRow = [](const char* op, Expr (*activation)(ExprGraph&, Expr)) {
    KernelSpecBuilder builder(op);
    builder.category(FUSED_LLM)
        .traits(kernelCategoryTrait(FUSED_LLM))
        .inputs(1)
        .dtypes(KDT_FLOAT_TYPES)
        .signature(builtinNativeFloatSignature(1))
        // gluImpl requires an even last extent; the probe binds a [2, 4] input -> [2, 2].
        .sampleInputShapes({{2, 4}})
        .lastAxisHalves([activation](ExprGraph& g) {
          return storageRound(activation(g, g.input(0))) * g.input(1);
        });
    return builder;
  };
#endif
#if NOT_EXCLUDED(OP_swiglu)
  require(gluRow("swiglu", [](ExprGraph&, Expr gate) { return silu(gate); }).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_geglu)
  require(gluRow("geglu", [](ExprGraph&, Expr gate) { return preciseGeluEquation(gate); }).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reglu)
  require(gluRow("reglu", [](ExprGraph& g, Expr gate) { return reluEquation(gate, g.c(0.0)); })
              .registerSpec(&err));
#endif

  // The rotation helpers take [batch, seq, heads, head_dim] data with an even
  // head_dim; the probe binds that layout (the _bp rows' data is input 1, the
  // gradient, beside the forward input).
#if NOT_EXCLUDED(OP_rope)
  require(makeRotationSpec("rope", {0, false, -1, -1}).sampleInputShapes({{1, 4, 2, 8}}).registerSpec(&err));
  require(makeRotationSpec("rope_bp", {1, true, -1, -1})
              .sampleInputShapes({{1, 4, 2, 8}, {1, 4, 2, 8}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fused_rope)
  require(makeRotationSpec("fused_rope", {0, false, 1, 1}).sampleInputShapes({{1, 4, 2, 8}}).registerSpec(&err));
  require(makeRotationSpec("fused_rope_bp", {1, true, -1, -1})
              .sampleInputShapes({{1, 4, 2, 8}, {1, 4, 2, 8}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fused_mrope)
  // fused_llm_ops.cpp fused_mrope: the default sections 24 + 20 + 20 count
  // rotation pairs and must sum to head_dim / 2 (Qwen3-VL's head_dim 128), and
  // each position tensor holds batch * seq elements.
  require(makeRotationSpec("fused_mrope", {0, false, 1, -1, true})
              .sampleInputShapes({{1, 2, 1, 128}, {1, 2}, {1, 2}, {1, 2}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_dual_rope)
  // generic/nn/dual_rope.cpp: [batch, seq, heads, head_dim] data with an even
  // head_dim, interleaved pairs; iArg0 attentionType selects the local or global
  // (base, scale) tArgs, iArg1 the static offset, an optional rank-0 input 1 the
  // dynamic position. Its angle is grouped as native groups it.
  require(makeRotationSpec("dual_rope", {0, false, 1, -1, false, true}, selectedFrequencyRotationAngle())
              .sampleInputShapes({{1, 4, 2, 8}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fused_qk_norm_rope)
  // generic/nn/fused_llm_ops.cpp fused_qk_norm_rope: query/key [batch, seq,
  // heads, head_dim] with an even head_dim and head_dim gammas; each output is
  // fused_rope(rms_norm(heads, gamma)), so its program is those row calls
  // (impl/RowGraph.cpp kFusedQkNormRopeGraph, ADR-0156) -- no emitter of its
  // own. The alternative takes the start position as a scalar real input 4.
  require(categoryRow({"fused_qk_norm_rope", FUSED_LLM, 4})
              .sampleInputShapes({{1, 4, 2, 8}, {1, 4, 2, 8}, {8}, {8}})
              .composite(&kFusedQkNormRopeGraph)
              .compositeAlternatives({&kFusedQkNormRopePositionGraph})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_apply_alibi)
  // llm_ops.cpp CUSTOM_OP_IMPL(apply_alibi, 1, 1, ...) needs scores
  // [batch,numHeads,seqLen,kvLen] rank 4; IArg(0) numHeads defaults to
  // scores->sizeAt(1) when absent, so the explicit default
  // below keeps it in sync with the sample shape's own dim 1.
  require(categoryRow({"apply_alibi", ATTENTION, 1})
              .iArgDefault("numHeads", 0, 4)
              .sampleInputShapes({{1, 4, 6, 6}})
              .positionBias(positionBiasProgram())
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_sinusoidal_position_encoding)
  // llm_composed_ops.cpp:374-395: CUSTOM_OP_IMPL (:375), DECLARE_TYPES (:386), DECLARE_SHAPE_FN (:390). Input 0 is the
  // positions [T] (ALL_INTS or ALL_FLOATS); I arg 0 (embedDim) is REQUIRED and positive; output [T, embedDim] ALL_FLOATS.
  // buildEmbedding (llm_composed_ops.cpp:278-331) with period 10000 and cosFirst=false: half = floor(dim/2);
  // column j < half is sin(pos * f_j); half <= j < 2*half is cos(pos * f_(j-half)); f_j = exp(-ln(10000) * j / half);
  // an odd dim leaves its final column zero. Bit-exact by construction: the body states buildEmbedding's own steps.
  // half, the column arithmetic and f_j are formed in DOUBLE ((-ln(10000) * j) / half, native's grouping, :298), f_j
  // rounds to FLOAT (the float freqsData table) and then to the output type (freqsF->cast(outType), :301); positions,
  // the product and sin/cos run in the output type, as native's cast, broadcast Multiply and transforms do. A lane
  // that cannot compute the DOUBLE block declines the row with that reason.
  {
    // embeddingShape (llm_composed_ops.cpp:346-354): float positions keep their own type, integer positions write a
    // FLOAT32 embedding. Two signatures state exactly that: the float one stores input 0's type, the integer one
    // converts the position into the independent FLOAT32 output (integerInputFloatOutputSignature).
    KernelTypeSignature sig;
    sig.inputs.assign(1, KDT_FLOAT_TYPES);
    sig.output = KDT_FLOAT_TYPES;
    sig.bodyDescribes = true;
    KernelTypeSignature integerPositions = integerInputFloatOutputSignature(1);
    integerPositions.output = KDT_F32;
    require(KernelSpecBuilder("sinusoidal_position_encoding")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_FULLY_WRITING)
                // The homogeneous all-T cells the float signature describes (every float type).
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(1)
                .signature(sig)
                .signature(integerPositions)
                .iArgDefault("embedDim", 0, 8)
                // buildEmbedding reads the positions as ONE stream whatever their rank (llm_composed_ops.cpp:282,
                // :303-305: T = lengthOf, cast, then reshape('c', {T, 1})): row t of the output reads the positions'
                // logical C-order element t. GATHERED_FLAT names that stream; the dispatcher restates the leaf over a
                // rank > 1 operand's own axes (RowDispatchSelect.cpp's resolveFlatGathers).
                .alignments({KernelOperandAlignment::GATHERED_FLAT})
                .operandReads({KernelOperandRead{KernelOperandReadMode::LOGICAL_STREAM}})
                // :380-381 REQUIRE I arg 0, :285 REQUIREs it positive, :289-291 REQUIRE the output [T, embedDim].
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.empty())
                    return "sinusoidal_position_encoding: the positions (input 0) are not wired";
                  const LongType dim = call.iArg(0, 0);
                  if (dim <= 0) return "sinusoidal_position_encoding: I arg 0 (embedDim) must be passed and positive";
                  if (call.outputShape.size() != 2 || call.outputShape[0] != call.inputLength(0) ||
                      call.outputShape[1] != dim)
                    return "sinusoidal_position_encoding: the output is not [positions' length, embedDim]";
                  return "";
                })
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{5}})
                // ADR-0194: rank-2 positions, the restated stream read (native's T = 6).
                .alternativeSampleInputShapes(std::vector<std::vector<int64_t>>{{2, 3}})
                .notes("Sinusoidal position encoding: positions [T] -> [T, embedDim], sin half then cos half, base 10000, "
                       "odd embedDim zero-pads the last column. The body reads each position at the output row "
                       "(inputGather at outputCoord(0)); the frequency is exp((-ln(10000) * j) / half) per column, "
                       "formed in DOUBLE, rounded to FLOAT, then to the output type, exactly as buildEmbedding does.")
                .body([](ExprGraph& g) {
                  // The index and frequency block, every node DOUBLE-scoped and a contraction boundary: native
                  // forms half = dim / 2 in integers and freqsData[j] = float(std::exp(-logPeriod * j / half)) in
                  // double on the host (llm_composed_ops.cpp:292-298), so none of it may run at the storage type.
                  const int32_t first = static_cast<int32_t>(g.nodes().size());
                  // col: the output's own column; dim: the embedding width (the output's last extent).
                  const Expr col = g.outputCoord(-1);
                  const Expr dim = g.outputExtent(-1);
                  // half = floor(dim / 2): native's integer dim / 2, exact in DOUBLE.
                  const Expr half = g.unary(ExprOp::FLOOR, g.binary(ExprOp::DIV, dim, g.c(2.0)));
                  const Expr firstHalf = g.binary(ExprOp::CMP_LT, col, half);
                  // Column 2*half (only when dim is odd) and beyond is the zero tail.
                  const Expr tail = g.binary(ExprOp::CMP_GE, col, g.binary(ExprOp::MUL, half, g.c(2.0)));
                  // The frequency column: col for the sin half, col - half for the cos half.
                  const Expr within = select(firstHalf, col, g.binary(ExprOp::SUB, col, half));
                  // (-ln(10000) * j) / half, native's own grouping; -9.210340371976184 is -std::log(10000.0).
                  const Expr exponent = g.binary(ExprOp::DIV, g.binary(ExprOp::MUL, g.c(-9.210340371976184), within),
                                                 half);
                  const Expr frequency = g.unary(ExprOp::EXP, exponent);
                  const int32_t end = static_cast<int32_t>(g.nodes().size());
                  for (int32_t i = first; i < end; ++i) g.setNodePolicy(Expr(&g, i), DataType::DOUBLE, true);
                  // freqsData is a float table (one FLOAT rounding), cast to the output type (freqsF->cast).
                  const Expr freq = storageRound(g.convert(frequency, DataType::FLOAT32));
                  // The position of this output row: element outputCoord(0) of input 0's C-order stream. The stream
                  // position is an INT64 value (resolveFlatGathers unravels only an INT64 position).
                  const Expr row = g.outputCoord(0);
                  g.setNodePolicy(row, DataType::INT64, false);
                  const Expr pos = g.inputGather(0, {row});
                  const Expr arg = storageRound(g.binary(ExprOp::MUL, pos, freq));
                  return select(tail, g.c(0.0),
                                select(firstHalf, g.unary(ExprOp::SIN, arg), g.unary(ExprOp::COS, arg)));
                })
                .registerSpec(&err));
  }
#endif

#if NOT_EXCLUDED(OP_ggml_qmatmul)
  // ggml_qmatmul.cpp:60-84: iArgs quantType(0)=4 (Q8_0, bpb=34 epb=32,
  // ggml_qmatmul.h:44-45), N(1), K(2), outputDtype(3)=GGML_DEQUANT_F32 (a
  // GgmlDequantOutputType code decoded by helpers::ggmlOutputDataType, not a
  // DataType ordinal). With
  // K=32 (one block) and N=1, packedWeights needs exactly
  // N*(K/epb)*bpb=34 INT8 bytes; activations rank2 [M,K]=[1,32].
  // ggml_qmatmul.cpp: DECLARE_TYPES accepts ALL_FLOATS at input 0/output 0
  // (input 1's packed weight bytes are INT8, index 1, not checked here). The
  // output is written at the storage the outputDtype code names, so this
  // sample covers the FLOAT32 storage its code selects.
  // FUSED_LLM, not MATMUL: this is dequantize-then-contract (ADR-0123/0127), not
  // one GEMM. packedWeights' raw GGML blocks are not a plain typed GEMM operand,
  // so the row has no MATMUL program and matmulProgramOf correctly reports "its
  // operands are not one GEMM's" for a MATMUL-category row. No vendor row serves
  // it either: no vendor op dequantizes GGML block formats and contracts in one
  // call. MATMUL would instead make every vendor serving genuine MATMUL rows
  // report this row as an unresolved sample. Same reasoning as
  // multi_lora_matmul / dora_matmul_bp above.
  // The program of this row and its three siblings below is a RowGraph (impl/RowGraph.cpp, kGgmlQmatmulGraph ...): a
  // ggml_dequantize node -- the central block-decode program of BlockDecodeCompositions.cpp, which the quantType iArg
  // selects -- feeding the central matmul, so no lane holds a per-format loop. Parity is ADR-0184 decision 5's. The
  // decode is bit-exact on every lane. Native folds each output element as one serial ascending-K chain from zero
  // (helpers/cpu/ggml_qmatmul.cpp, `acc += av * w`; the CPU helper), the association native's own matmul keeps
  // (usualGemm), so a lane that folds the contraction itself -- the reference lanes, held bit for bit to native's
  // output and to a native replay of this graph (REFERENCE_CELL, REFERENCE_GRAPH) -- reproduces it exactly. The CUDA
  // kernel reduces through warpReduceSum/blockReduceSum (helpers/cuda/ggml_qmatmul.cu), an association contractLanes
  // cannot state, so on that artifact a chain-folding lane is held bit for bit and RED until the tree is stated
  // (ADR-0184 §5), never enveloped. A lane whose contraction is a
  // vendor primitive (tl.dot, MLX and StableHLO dot_general, OpenVINO MatMul) chooses its own K order and owes native
  // only that lane's declared contraction bound, MatmulContractionBound, never a bound of this row's own. The row is
  // FUSED_LLM, not MATMUL, so the harness reads the contraction off the graph (rowIsVendorOrderedContraction,
  // ReferenceLaneHarness.cpp: a node that names a MATMUL row). The sample weights below are zero bytes, so this row's
  // harness cells carry no evidence of the association: BlockDecodeKernelSpecLaneParityTest holds random weights.
  require(categoryRow({"ggml_qmatmul", FUSED_LLM, 2})
              .matmulArgs({-1, false, false, 0})
              // The native CUDA kernel's K association (ADR-0184 decision 5, unit contractlanes-tree):
              // Q8_0 folds one warp's butterfly over 32 chains (elemsPerBlock 32), Q4_K/Q6_K
              // blockReduceSum's two-level tree over the blockDim chains of each 256-element block,
              // blockDim read at plan time from the SAME LaunchDims key the kernel itself reads
              // ("ggml_qmatmul", validated % 32 == 0). One descriptor: the decode switches the
              // elemsPerBlock per the call's own quant format (32 vs 256) -- never a row per format.
              .contractAssociation(32, /*tree=*/2 /*BLOCK_TREE*/, "ggml_qmatmul", /*blockDim=*/0, /*elemsPerBlock=*/32)
              .iArgDefault("quantType", 0, 4).iArgDefault("N", 1, 1).iArgDefault("K", 2, 32)
              .iArgDefault("outputDtype", 3, sd::ops::helpers::GGML_DEQUANT_F32)
              .iArgOutputTypeCodec(&sd::ops::helpers::ggmlOutputDataType, &sd::ops::helpers::ggmlOutputDtypeCode)
              .sampleInputShapes({{1, 32}, {34}})
              .literalIntInput(1, std::vector<int64_t>(34, 0), DataType::INT8, {34})
              .composite(&kGgmlQmatmulGraph)
              .compositeAlternatives({&kGgmlQmatmulRank3Graph})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_ggml_qmatmul_bp)
  // ggml_qmatmul.cpp CUSTOM_OP_IMPL(ggml_qmatmul_bp, 3, 1, false, 0, 3): inputs
  // activations [M,K], packedWeights (INT8 GGML blocks), gradOut [M,N] of the
  // activations' rank; iArgs quantType(0), N(1), K(2) (no outputDtype iArg: the
  // shape function types the gradient FLOAT32, DOUBLE when activations or
  // gradOut are DOUBLE). The sample is the same Q8_0,
  // K=32 (one block), N=1 geometry as the "ggml_qmatmul" row: 34 packed bytes,
  // activations [1,32], gradOut [1,1]. DECLARE_TYPES accepts ALL_FLOATS on
  // inputs 0 and 2 and on the output, INT8 on input 1; the row's dtype cells
  // derive from it. FUSED_LLM for the reason "ggml_qmatmul" is.
  require(categoryRow({"ggml_qmatmul_bp", FUSED_LLM, 3})
              .matmulArgs({-1, false, false, 0})
              // The same native CUDA K association "ggml_qmatmul" states (the backward kernels
              // reduce through the same warp/block trees).
              .contractAssociation(32, /*tree=*/2 /*BLOCK_TREE*/, "ggml_qmatmul", /*blockDim=*/0, /*elemsPerBlock=*/32)
              .iArgDefault("quantType", 0, 4).iArgDefault("N", 1, 1).iArgDefault("K", 2, 32)
              .sampleInputShapes({{1, 32}, {34}, {1, 1}})
              .literalIntInput(1, std::vector<int64_t>(34, 0), DataType::INT8, {34})
              .composite(&kGgmlQmatmulBackwardGraph)
              .compositeAlternatives({&kGgmlQmatmulBackwardRank3Graph})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_ggml_qmatmul_lora)
  // ggml_qmatmul_lora.cpp CUSTOM_OP_IMPL(ggml_qmatmul_lora, 4, 1, false, 1, 4):
  // inputs activations [M,K], packedWeights (INT8 GGML blocks), loraA [rank,K],
  // loraB [N,rank]; tArg scaling(0); iArgs quantType(0), N(1), K(2),
  // outputDtype(3) -- a GgmlDequantOutputType code, as in "ggml_qmatmul". The
  // sample is that row's Q8_0, K=32, N=1 geometry with rank 2: activations
  // [1,32], packedWeights [34], loraA [2,32], loraB [1,2]. DECLARE_TYPES accepts
  // ALL_FLOATS on inputs 0, 2, 3 and on the output, INT8 on input 1.
  // A category row has no body to read a scalar param (KernelSpec::validate), so the required
  // scaling tArg is supplied to the sample call the way every other category row's tArg is.
  require(categoryRow({"ggml_qmatmul_lora", FUSED_LLM, 4})
              .matmulArgs({-1, false, false, 0})
              // The same native CUDA K association "ggml_qmatmul" states: the lora GEMM contracts
              // the decoded weights through the same kernel family's warp/block trees.
              .contractAssociation(32, /*tree=*/2 /*BLOCK_TREE*/, "ggml_qmatmul", /*blockDim=*/0, /*elemsPerBlock=*/32)
              .sampleTArgs({1.0})
              .iArgDefault("quantType", 0, 4).iArgDefault("N", 1, 1).iArgDefault("K", 2, 32)
              .iArgDefault("outputDtype", 3, sd::ops::helpers::GGML_DEQUANT_F32)
              .sampleInputShapes({{1, 32}, {34}, {2, 32}, {1, 2}})
              .literalIntInput(1, std::vector<int64_t>(34, 0), DataType::INT8, {34})
              .composite(&kGgmlQmatmulLoraGraph)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_ggml_qmatmul_lora_bp)
  // ggml_qmatmul_lora.cpp CUSTOM_OP_IMPL(ggml_qmatmul_lora_bp, 5, 3, false, 1, 3):
  // the forward row's four inputs plus gradOut [M,N]; tArg scaling(0); iArgs
  // quantType(0), N(1), K(2) (no outputDtype iArg). Outputs dA, dLoraA, dLoraB
  // take the shapes of inputs 0, 2 and 3. The sample is the forward row's
  // geometry with gradOut [1,1]. DECLARE_TYPES accepts ALL_FLOATS on inputs
  // 0, 2, 3, 4 and on the outputs, INT8 on input 1.
  require(categoryRow({"ggml_qmatmul_lora_bp", FUSED_LLM, 5})
              .matmulArgs({-1, false, false, 0})
              // The same native CUDA K association "ggml_qmatmul" states.
              .contractAssociation(32, /*tree=*/2 /*BLOCK_TREE*/, "ggml_qmatmul", /*blockDim=*/0, /*elemsPerBlock=*/32)
              .sampleTArgs({1.0})
              .iArgDefault("quantType", 0, 4).iArgDefault("N", 1, 1).iArgDefault("K", 2, 32)
              .sampleInputShapes({{1, 32}, {34}, {2, 32}, {1, 2}, {1, 1}})
              .literalIntInput(1, std::vector<int64_t>(34, 0), DataType::INT8, {34})
              .composite(&kGgmlQmatmulLoraBackwardGraph)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_ggml_dequantize)
  // llm_ops.cpp:1608-1649: dequantizes raw GGML-packed bytes (iArgs[0]=quantType)
  // into a dense float tensor whose shape is given explicitly by iArgs[2..] -- the
  // packed byte count and the unpacked element count relate only through
  // quantType's own block geometry (ggml_qmatmul.h's bpb/epb), which this row's
  // own shape fn does not recompute, so the sample below pins the same Q8_0,
  // K=32 (one block), N=1 geometry as the "ggml_qmatmul" row above (34 packed
  // bytes -> a [1,32] FLOAT32 tensor). DATA_MOVEMENT with no LayoutExpansion:
  // this is a bit-unpacking format conversion, not a coordinate remap, so none
  // of DATA_MOVEMENT's AFFINE/INDIRECT source-coordinate machinery applies --
  // with no expansion, dispatchProgramMetadata's DATA_MOVEMENT case correctly
  // declines a central API projection rather than claim a composable region
  // this row does not have. The row exists so KernelSpecCatalogConsistencyTest
  // resolves it by name and a delegation query for it declines at the real,
  // precise point (no central projection) instead of an earlier "unknown op"
  // error. DECLARE_TYPES accepts {INT8, UINT8} on input 0 (the raw packed
  // bytes) and ALL_FLOATS on the output; the sample pins input 0 to INT8 like
  // the packedWeights operand of "ggml_qmatmul" above, and its outputDtype code
  // (GGML_DEQUANT_F32, a GgmlDequantOutputType code) selects a FLOAT32 output.
  require(categoryRow({"ggml_dequantize", DATA_MOVEMENT, 1})
              .iArgDefault("quantType", 0, 4).iArgDefault("outputDtype", 1, sd::ops::helpers::GGML_DEQUANT_F32)
              .iArgOutputTypeCodec(&sd::ops::helpers::ggmlOutputDataType, &sd::ops::helpers::ggmlOutputDtypeCode)
              .iArgDefault("outShapeDim0", 2, 1).iArgDefault("outShapeDim1", 3, 32)
              .sampleInputShapes({{34}})
              .literalIntInput(0, std::vector<int64_t>(34, 0), DataType::INT8, {34})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_quantized_matmul)
  // llm_ops.cpp's quantized_matmul is MmulHelper::mmul(A, B, C, 1, 0): one GEMM
  // with no transpose/scaling arguments whose operands contract in their own
  // storage (gemmAccumulator), B possibly integer. C takes A's type and must be
  // float, so the swept all-T cells are the float types. Packed weight formats
  // are the weight-only rows' storage ABI, not this row's.
  require(categoryRow({"quantized_matmul", MATMUL, 2, MatmulExpansion::GEMM})
              .matmulArgs({-1, false, false, -1, false, false, 0, false, true})
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_im2col)
  // im2col.cpp:109-117 / headers/convo.h:207: CUSTOM_OP_IMPL(im2col_bp, 2, 1,
  // false, 0, 9) needs input 0 rank 4 [bS,iC,iH,iW], input 1 (gradAtOutput)
  // rank 6, output rank 4; 9 iArgs in the same kernelHeight..isSameMode order
  // as the "im2col" row above.
  require(categoryRow(convRow("im2col_bp", ConvolutionExpansion::COL2IM))
              .inputs(2)
              // col2im's window sum in AggregateType's wrapping twin (helpers col2im): modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .iArgDefault("kH", 0, 3).iArgDefault("kW", 1, 3)
              .iArgDefault("sH", 2, 1).iArgDefault("sW", 3, 1)
              .iArgDefault("pH", 4, 0).iArgDefault("pW", 5, 0)
              .iArgDefault("dH", 6, 1).iArgDefault("dW", 7, 1)
              .iArgDefault("isSameMode", 8, 0)
              .sampleInputShapes({{1, 2, 5, 5}, {1, 2, 3, 3, 3, 3}})
              .convolutionColumns(1, false).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_col2im)
  // col2im iArgs (col2im.cpp:38-46): strideY,strideX,padHeight,padWidth,
  // imgHeight,imgWidth,dY,dX,isSameMode; input rank6 required
  // (col2im.cpp:35), output shape [bS,iD,imgHeight,imgWidth] is derived
  // directly from the iArgs with no cross-check against input kH/kW/oH/oW.
  require(categoryRow(convRow("col2im", ConvolutionExpansion::COL2IM))
              // The window sum runs in AggregateType's wrapping twin (helpers col2im): modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .iArgDefault("strideY", 0, 1).iArgDefault("strideX", 1, 1)
              .iArgDefault("padHeight", 2, 0).iArgDefault("padWidth", 3, 0)
              .iArgDefault("imgHeight", 4, 4).iArgDefault("imgWidth", 5, 4)
              .iArgDefault("dY", 6, 1).iArgDefault("dX", 7, 1).iArgDefault("isSameMode", 8, 0)
              .sampleInputShapes({{1, 2, 2, 2, 3, 3}})
              .convolutionColumns(0, true).registerSpec(&err));
  // col2im_bp (col2im.cpp:97-134): col2im's adjoint, run via helpers::im2col
  // with kH/kW read from input 0 (columns)'s own shape (sizeAt(2)/(3)) --
  // same reason col2im's own row above sets kernelFromColumns (col2im_bp
  // reuses col2im's own strideY/strideX/padHeight/padWidth/dY/dX/isSameMode
  // iArg layout verbatim; its own comment confirms INT_ARG(4)/INT_ARG(5) --
  // col2im's imgHeight/imgWidth slots -- are unused here, since gradAtImage
  // already carries that exact shape). ConvolutionExpansion::IM2COL, not
  // COL2IM: the data direction is image->columns (gradAtImage -> dL/
  // dcolumns), the same direction plain im2col runs, just with kernel size
  // sourced from columns' shape instead of an iArg. convolutionColumns(1,
  // true) points describeConvolutionContract's "image" operand at input 1
  // (gradAtImage, rank 4) rather than input 0 (columns, rank 6, wired only
  // so its shape can supply kH/kW; dL/dcolumns, the real output, already has
  // that same rank-6 shape by construction -- DECLARE_SHAPE_FN(col2im_bp)
  // returns inputShape->at(0) unchanged).
  require(categoryRow(convRow("col2im_bp", ConvolutionExpansion::IM2COL))
              .inputs(2)
              .iArgDefault("strideY", 0, 1).iArgDefault("strideX", 1, 1)
              .iArgDefault("padHeight", 2, 0).iArgDefault("padWidth", 3, 0)
              .iArgDefault("imgHeightUnused", 4, 4).iArgDefault("imgWidthUnused", 5, 4)
              .iArgDefault("dY", 6, 1).iArgDefault("dX", 7, 1).iArgDefault("isSameMode", 8, 0)
              .sampleInputShapes({{1, 2, 2, 2, 3, 3}, {1, 2, 4, 4}})
              .convolutionColumns(1, true).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_adaptive_maxpool2d_bp_bp)
  // adaptive_maxpool2d_bp_bp (adaptive_pooling.cpp:352-369, helpers/cpu/
  // adaptive_pooling2d_bp_bp.cpp): second-order gradient of
  // adaptive_maxpool2d_bp w.r.t. its own gradOut input. x (input 0) and u
  // (input 1, the second-order upstream gradient) share one [bS,iC,iH,iW]
  // (NCHW default) shape; iArgs are only (outputH, outputW, isNCHW?) --
  // never a static kernel/stride/pad/dilation/isSameMode layout -- because
  // the helper derives kernel/stride once from x's own runtime H/W, exactly
  // mirroring adaptive_maxpool2d_bp's own formula (strideH = inputH /
  // outputH; kernelH = inputH - (outputH - 1) * strideH). 4x4 -> 2x2 gives a
  // clean, non-degenerate 2x2 kernel/stride. convolutionAdaptivePooling()
  // tells WindowInvocation.h's describeWindowInvocation to resolve that
  // pair itself and feed describeConvolutionContract a synthesized static
  // kernel/stride (pad 0, dilation 1, VALID) instead of reading one from
  // this row's own iArgs. PoolingTemplates.h's own part-4 stage sums u
  // (stream 1) over every tap tied with x's window max -- the exact
  // value-equality convention adaptiveMaxPool2dBpBp_'s own two-pass loop
  // applies, never the single-winner attribution part 2 (maxpool2d_bp's own
  // first-order gradient gather) uses.
  require(categoryRow(convRow("adaptive_maxpool2d_bp_bp", ConvolutionExpansion::MAX_POOL))
              .inputs(2)
              .iArgDefault("outputH", 0, 2).iArgDefault("outputW", 1, 2).iArgDefault("isNCHW", 2, 1)
              .sampleInputShapes({{1, 2, 4, 4}, {1, 2, 4, 4}})
              .convolutionAdaptivePooling().registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_causal_conv1d)
  // causal_conv1d.h:53-56: numInputs in [2,5]; x rank3 [B,L,D], weight rank2
  // [D,K] (wFormat 0) or [K,D] (wFormat 1). The optional iArgs are
  // activation (0: none, 1: SiLU) and wFormat (CUSTOM_OP_IMPL's own nIArgs is 0).
  // causal_conv1d.cpp DECLARE_TYPES accepts ALL_FLOATS/ALL_INTS at input 0 and
  // ALL_FLOATS at output 0 -- no BOOL; narrowed from categoryRow()'s
  // KDT_COMMON_TYPES default via convRow(). The op body casts an integer x,
  // bias, weight and stateIn to the default floating type (the shape fn's
  // output/state type); the shared convolution contract states the same
  // compute types, so an integer operand is widened in the lowering, never
  // declined.
  //
  // The row is the carried-input convolution schedule (ConvolutionSchedule.h,
  // ConvolutionCarry): the leading window of each output reads the carried
  // stateIn history, the second output is the updated history, and the SiLU
  // epilogue is applied to the biased sum exactly when activation == 1 -- one
  // declaration composed over the central primitives, no per-lane math.
  // The recorded sample asks the SiLU epilogue (activation == 1), so the graph the census registers is the one that
  // carries the activation's primitives; activation 0 is the identity epilogue the same row also states.
  // ADR-0194 6e/6f: the calls with the optional operands, in the call's order (native resolves bias / stateIn /
  // actualLen by rank, causal_conv1d.h resolveCausalConv1dInputRoles): bias [D], stateIn [B, D, K-1] and the INT64
  // actualLen scalar the op REQUIREs to be INT64 (causal_conv1d.cpp:60), a literal at the set's own position.
  require(categoryRow(convRow("causal_conv1d", ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM, 1, true))
              .inputs(2).sampleInputShapes({{1, 4, 3}, {3, 2}}).iArgDefault("activation", 0, 1)
              .alternativeSampleCall({{1, 4, 3}, {3, 2}, {3}, {1, 3, 1}, {}}, {}, {},
                                     {LiteralIntInputSpec{4, {4}, DataType::INT64}})
              .alternativeSampleCall({{1, 4, 3}, {3, 2}, {1, 3, 1}, {}}, {}, {},
                                     {LiteralIntInputSpec{3, {4}, DataType::INT64}})
              .alternativeSampleCall({{1, 4, 3}, {3, 2}, {3}, {}}, {}, {},
                                     {LiteralIntInputSpec{3, {4}, DataType::INT64}})
              .convolutionEpilogue(causalConvActivation)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_ssm_conv)
  // ssm_compat_ops.cpp CUSTOM_OP_IMPL(ssm_conv, 2, 1, false, 0, 0): causal_conv1d({x, w}, iArgs {0, 0}) with its state
  // output discarded. Operands x [B,L,D] and w [D,K]; ONE output [B,L,D]. The row composes the causal_conv1d carried-input
  // schedule and its epilogue; convolutionCausalAdapter states the output set (no history output) and the fixed
  // activation/wFormat. Native takes no iArgs, so none is declared. Admitted storage types derive from the op's own
  // DECLARE_TYPES (ALL_FLOATS), not from this row.
  {
    OpTableRow ssmRow = convRow("ssm_conv", ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM, 1, true);
    ssmRow.convolutionCausalAdapter = true;
    require(categoryRow(ssmRow)
                .inputs(2).sampleInputShapes({{1, 4, 3}, {3, 2}})
                .convolutionEpilogue(causalConvActivation)
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_causal_conv1d_with_prefix)
  // causal_conv1d.cpp CUSTOM_OP_IMPL(causal_conv1d_with_prefix, 2, 3, ...):
  // causal_conv1d plus a third output, prefixOut [W,B,D,K-1], the history
  // after each consumed prefix of the input (helpers/causal_conv1d.h). It
  // REQUIREs a rank-0 INT64 actualLen operand (a rank!=0 third input is
  // classified as stateIn by resolveCausalConv1dInputRoles, leaving actualLen
  // null and failing the "an INT64 actualLen scalar input is required"
  // REQUIRE_TRUE). The literal carries no shape of its own, so it takes its
  // rank-0 sample shape: the INT64 actualLen 4, the full sample sequence.
  // The prefix output composes on the same carried-input schedule as
  // causal_conv1d (ConvolutionCarry::PREFIX): slot (m-1) holds the history
  // after m consumed positions for m in [1, min(actualLen, L)], every other
  // slot is left untouched (DECLARE_TYPES omits OP_TRAIT_FULLY_WRITING, so the
  // caller's pre-zeroed output keeps its contents there). PRECONDITION: the
  // caller pre-zeroes prefixOut (the generated Java wrapper allocates zeroed
  // outputs); a caller that reuses a non-zero buffer gets the untouched slots it
  // passed, exactly as native leaves them.
  {
    OpTableRow prefixRow = convRow("causal_conv1d_with_prefix", ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM, 1, true);
    prefixRow.convolutionPrefix = true;
    require(categoryRow(prefixRow)
                .inputs(3).sampleInputShapes({{1, 4, 3}, {3, 2}, {}})
                .iArgDefault("activation", 0, 1)
                .literalIntInput(2, {4}, DataType::INT64)
                // ADR-0194 6e/6f: the calls with bias [D] and / or stateIn [B, D, K-1] before actualLen, in the
                // call's order; the INT64 actualLen literal moves to the set's last operand.
                .alternativeSampleCall({{1, 4, 3}, {3, 2}, {3}, {1, 3, 1}, {}}, {}, {},
                                       {LiteralIntInputSpec{4, {4}, DataType::INT64}})
                .alternativeSampleCall({{1, 4, 3}, {3, 2}, {1, 3, 1}, {}}, {}, {},
                                       {LiteralIntInputSpec{3, {4}, DataType::INT64}})
                .alternativeSampleCall({{1, 4, 3}, {3, 2}, {3}, {}}, {}, {},
                                       {LiteralIntInputSpec{3, {4}, DataType::INT64}})
                .convolutionEpilogue(causalConvActivation)
                .registerSpec(&err));
  }
#endif

#if NOT_EXCLUDED(OP_linear_copy)
  // linear_copy.cpp's shape fn reads INPUT_VARIABLE(1)->getBufferAsVector<LongType>()
  // directly as the output shape's dims (setShapeValueInputs({1})); with no
  // override here the harness's generic (ROWS, COLS) = (4, 64), 256-element
  // default probe for operand 1 is read as a 256-dimensional shape request and
  // ShapeBuilders::createShapeInfo throws "Rank is too high: 256". {4, 64}
  // makes operand 1's own VALUES the identity shape matching operand 0's
  // (likewise unoverridden, same 256-element default) sample shape.
  require(categoryRow({"linear_copy", SHAPE, 2, MatmulExpansion::NONE, LayoutExpansion::RESHAPE})
              .layoutRawBytes()
              .literalIntInput(1, {4, 64}, DataType::INT32, {2})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_bitcast)
  // bitcast.cpp:35,42-44: iArg(0) is the target dtype (DataTypeUtils::fromInt
  // code). INT8=7 (DataType.h:36) is the smallest common storage size, so
  // inputSize>=outputSize for every lane dtype and the rank-matching
  // REQUIRE_TRUE (only reachable when inputSize<outputSize) never triggers.
  require(categoryRow({"bitcast", SHAPE, 1, MatmulExpansion::NONE, LayoutExpansion::RESHAPE})
              .iArgDefault("newType", 0, 7)
              .layoutRawBytes(true).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_triu)
  require(categoryRow({"triu", DATA_MOVEMENT, 1, MatmulExpansion::NONE, LayoutExpansion::BAND_MASK})
              .layoutUpperTriangle().registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_matrix_diag)
  // matrix_diag (linalg/matrix_diag.cpp:31-41): diagonal [..., K] -> [..., K, K] (DECLARE_SHAPE_FN :43-62).
  // matrixSetDiag(..., zeroPad=true) zeroes every off-diagonal element and copies diagonal[..., r] to (..., r, r).
  // DECLARE_TYPES (:64-67): ANY, setSameMode(true): output dtype = input dtype over the whole common mask.
  // Body: a pure selection (no arithmetic on values), so bit-exact. The output's ROWS (every axis but the last) are
  // (..., r) in C order, which is exactly the diagonal's own logical C-order stream (b*K + r): PER_ROW places the
  // diagonal's element k at row k (KernelSpec.h PER_ROW), whatever its rank or layout. The off-diagonal predicate
  // r == c is exact. No integer-only position word is needed, so one body serves the float signature (NATIVE_FLOAT
  // storage, a selection) and the integer/bool one (INTEGRAL, the same selection in the storage type).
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
    require(KernelSpecBuilder("matrix_diag")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .signature(floating)
                .signature(integral)
                .alignments({KernelOperandAlignment::PER_ROW})
                .notes("matrix_diag: [..., K] -> [..., K, K], diagonal on the main diagonal, zeros elsewhere")
                .body([](ExprGraph& g) {
                  const Expr onDiag = g.binary(ExprOp::CMP_EQ, g.outputCoord(-2), g.outputCoord(-1));
                  return select(onDiag, g.input(0), g.c(0.0));
                })
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_matrix_diag_part)
  // matrix_diag_part (linalg/matrixDiagPart.cpp:30-70): input [..., M, N] (rank >= 2, a REQUIRE) -> output [..., K],
  // K = min(M, N), the input's leading extents kept (DECLARE_SHAPE_FN :41-65). helpers/cpu/matrix_diag_part.cpp:35-54
  // pairs the output's TAD i (its last axis) with the input's TAD i (its last two axes) and writes
  // out_i[j] = in_i[j, j]: both TAD lists enumerate the leading axes in C order, so output element p = b * K + j reads
  // the input's logical C-order element b * M * N + j * (N + 1). DECLARE_TYPES (:67-70): ANY, setSameMode(true).
  // The body is that read and nothing else, so it is bit-exact. M and N are the INPUT's extents, read through
  // INPUT_EXTENT (KernelExpr.h, restated per call into SCALAR_INTEGRAL by RowDispatchSelect.cpp's resolveCallScalars),
  // the carrier of that leaf. b is the destination's flat position (POSITION_WORD's two halves joined at INT64, the
  // BlockDecodeCompositions.cpp idiom) over K, which holds for every rank, as native's TADs do. Every coordinate is
  // INT64-scoped: never rounded through the float compute, never narrowed to an integral storage type (validate's
  // integer-only rule asks each node's typed type). The input is GATHERED_FLAT and read as its logical C-order stream
  // (native reads e<T>(j, j) through each TAD's own strides), so every layout is placed; the dispatcher restates the
  // gather over the input's own axes (resolveFlatGathers). One body serves the float signature and the integer/bool
  // (INTEGRAL) one. The extent rule states native's REQUIRE and shape function, so a call native rejects is declined.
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
    require(KernelSpecBuilder("matrix_diag_part")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .signature(floating)
                .signature(integral)
                .alignments({KernelOperandAlignment::GATHERED_FLAT})
                .operandReads({KernelOperandRead{KernelOperandReadMode::LOGICAL_STREAM}})
                // matrixDiagPart.cpp:35,46: rank >= 2; :48-63: the output is the leading extents and min(M, N).
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.empty()) return "matrix_diag_part: the input (input 0) is not wired";
                  const std::vector<LongType>& x = call.inputShapes[0];
                  if (x.size() < 2)
                    return "matrix_diag_part: the input must have rank >= 2, got " + std::to_string(x.size());
                  std::vector<LongType> expected(x.begin(), x.end() - 2);
                  expected.push_back(x[x.size() - 2] < x.back() ? x[x.size() - 2] : x.back());
                  if (call.outputShape != expected)
                    return "matrix_diag_part: the output's shape is not the input's leading extents and min(M, N)";
                  return "";
                })
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 3, 4}})
                // ADR-0194: a rank-2 input with M > N, the other side of min(M, N) and native's vector output.
                .alternativeSampleInputShapes(std::vector<std::vector<int64_t>>{{4, 3}})
                .notes("matrix_diag_part: the main diagonal of [..., M, N], read at b * M * N + j * (N + 1) with M and N "
                       "the input's own extents (INPUT_EXTENT)")
                .body([](ExprGraph& g) {
                  const auto index = [&g](Expr node) {
                    g.setNodePolicy(node, DataType::INT64, false);
                    return node;
                  };
                  // The destination's flat C-order position: both 32-bit halves joined at INT64.
                  const Expr low = index(g.positionWord(0));
                  const Expr high = index(g.positionWord(1));
                  const Expr p =
                      index(g.binary(ExprOp::BIT_OR, low, index(g.binary(ExprOp::SHL, high, index(g.c(32.0))))));
                  // p = b * K + j: b is the leading-axes (TAD) ordinal, j the diagonal index.
                  const Expr k = index(g.outputExtent(-1));
                  const Expr j = index(g.outputCoord(-1));
                  const Expr b = index(g.binary(ExprOp::DIV, p, k));
                  // The input's own last two extents.
                  const Expr m = index(g.inputExtent(0, -2));
                  const Expr n = index(g.inputExtent(0, -1));
                  const Expr matrix = index(g.binary(ExprOp::MUL, b, index(g.binary(ExprOp::MUL, m, n))));
                  const Expr diagonal =
                      index(g.binary(ExprOp::MUL, j, index(g.binary(ExprOp::ADD, n, index(g.c(1.0))))));
                  return g.inputGather(0, {index(g.binary(ExprOp::ADD, matrix, diagonal))});
                })
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_trace)
  // trace (linalg/trace.cpp:32-68): input [..., M, N] (rank >= 2, a REQUIRE) -> the input's leading dims; each output
  // element is its matrix's main diagonal summed in DOUBLE and stored once in the output's type (any float output beside
  // any float input). Composite RowGraph kTraceGraph (RowGraph.cpp): matrix_diag_part -> cast DOUBLE -> reduce_sum over
  // the last axis -> cast to the output's type. A RowGraph of existing rows, not a REDUCE row: a REDUCE row reads its
  // data over the reduced axes' TAD (no diagonal stream; ReduceArgSpec::indexMap is a value key) and folds in native
  // reduce_sum's InterType, FLOAT32 for every float below DOUBLE, where trace folds in DOUBLE.
  {
    extern const RowGraph kTraceGraph;
    require(KernelSpecBuilder("trace")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .inputs(1)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 3, 4}})
                // ADR-0194: rank 2 with M > N, the other side of min(M, N) and native's scalar output.
                .alternativeSampleInputShapes(std::vector<std::vector<int64_t>>{{5, 3}})
                .notes("trace: sum of each matrix's main diagonal in DOUBLE, stored once in the output's type")
                .composite(&kTraceGraph)
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_matrix_set_diag)
  // matrix_set_diag (linalg/matrixSetDiag.cpp:32-57): input [..., M, N], diagonal [..., K], K = min(M, N); output shape
  // = input shape. matrixSetDiag(..., zeroPad=false) keeps every off-diagonal element of the input and replaces the
  // diagonal (cpu/matrixSetDiag.cpp:31-70 addresses both operands through coords and strides: LOGICAL_STREAM).
  // DECLARE_TYPES (:61-64): ANY, setSameMode(true); both operands share the input dtype (bufferAsT<T> on each).
  // Native writes diag[b, c] at every (b, r, c) with r == c (both helpers address the diagonal by its leading batch
  // coordinates and the column). The body states exactly that for every M and N: the diagonal is read through
  // INPUT_LAST_AXIS_AT at its own leading (batch) axes and at f = min(c, K - 1). On the main diagonal f == c < K, the
  // element native writes; off it the clamp keeps the read inside the diagonal when N > M, and the select discards it.
  // The diagonal is GATHERED (read only through that node, through its own shape and strides, so every layout is
  // placed). Every coordinate is INT64-scoped: never rounded through the float compute and never narrowed to an
  // integral storage type. The two mins are CMP_LT/SELECT pairs, not ExprOp::MIN, which under INTEGRAL compute is a
  // function-boundary node that narrows its operands to the storage type (KernelExpr.h), so a coordinate would wrap
  // through INT8. The extent rule states native's REQUIREs, so a call native rejects is declined and native raises.
  // One body serves the float signature and the integer/bool (INTEGRAL) one.
  {
    KernelTypeSignature floating;
    floating.inputs = {KDT_FLOAT_TYPES, KDT_FLOAT_TYPES};
    floating.output = KDT_FLOAT_TYPES;
    floating.sameInputTypes = true;
    floating.bodyDescribes = true;
    KernelTypeSignature integral;
    integral.inputs = {KDT_INTEGER_TYPES | KDT_BOOL, KDT_INTEGER_TYPES | KDT_BOOL};
    integral.output = KDT_INTEGER_TYPES | KDT_BOOL;
    integral.sameInputTypes = true;
    integral.compute = KernelComputeType::INTEGRAL;
    integral.bodyDescribes = true;
    require(KernelSpecBuilder("matrix_set_diag")
                .category(KernelCategory::SHAPE_MAPPED_ELEMENTWISE)
                .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_COMMON_TYPES)
                .inputs(2)
                .signature(floating)
                .signature(integral)
                .alignments({KernelOperandAlignment::TRAILING, KernelOperandAlignment::GATHERED})
                // matrixSetDiag.cpp:38-52: diagonal rank = input rank - 1, equal leading extents, last extent
                // min(M, N); the output is the input's shape.
                .operandExtent(+[](const OperandExtentCall& call) -> std::string {
                  if (call.inputShapes.size() < 2)
                    return "matrix_set_diag: the input (input 0) and the diagonal (input 1) are not both wired";
                  const std::vector<LongType>& x = call.inputShapes[0];
                  const std::vector<LongType>& diagonal = call.inputShapes[1];
                  if (x.size() < 2)
                    return "matrix_set_diag: the input must have rank >= 2, got " + std::to_string(x.size());
                  if (call.outputShape != x) return "matrix_set_diag: the output's shape is not the input's";
                  if (diagonal.size() + 1 != x.size())
                    return "matrix_set_diag: the diagonal's rank " + std::to_string(diagonal.size()) +
                           " is not the input's rank minus one (" + std::to_string(x.size() - 1) + ")";
                  for (size_t axis = 0; axis + 1 < diagonal.size(); ++axis)
                    if (diagonal[axis] != x[axis])
                      return "matrix_set_diag: the diagonal's extent " + std::to_string(diagonal[axis]) + " on axis " +
                             std::to_string(axis) + " is not the input's " + std::to_string(x[axis]);
                  const LongType k = x[x.size() - 2] < x.back() ? x[x.size() - 2] : x.back();
                  if (diagonal.back() != k)
                    return "matrix_set_diag: the diagonal's last extent " + std::to_string(diagonal.back()) +
                           " is not min(M, N) = " + std::to_string(k);
                  return "";
                })
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 4}, {3}})
                .notes("matrix_set_diag: replaces the main diagonal of [..., M, N] with diagonal [..., min(M, N)], read "
                       "at (batch..., min(c, K - 1)) for every M and N")
                .body([](ExprGraph& g) {
                  // Every coordinate is an INT64 value (INPUT_LAST_AXIS_AT's rule; creluIndex in KernelSpecRowsM2.cpp).
                  const auto index = [&g](Expr node) {
                    g.setNodePolicy(node, DataType::INT64, false);
                    return node;
                  };
                  const Expr row = index(g.outputCoord(-2));
                  const Expr col = index(g.outputCoord(-1));
                  const Expr onDiag = index(g.binary(ExprOp::CMP_EQ, row, col));
                  // K - 1 = min(M, N) - 1, the diagonal's last coordinate.
                  const Expr m = index(g.outputExtent(-2));
                  const Expr n = index(g.outputExtent(-1));
                  const Expr k = index(select(index(g.binary(ExprOp::CMP_LT, m, n)), m, n));
                  const Expr last = index(g.binary(ExprOp::SUB, k, index(g.c(1.0))));
                  // f = min(c, K - 1): c itself on the main diagonal (c == r < K), inside the diagonal everywhere else.
                  const Expr f = index(select(index(g.binary(ExprOp::CMP_LT, col, last)), col, last));
                  return select(onDiag, g.inputLastAxisAt(1, f), g.input(0));
                })
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_win_unpart)
  // llm_composed_ops.cpp win_unpart: rank-4 [numWin, w, w, C] windows and the
  // iArgs w, H, W, with numWin a multiple of (H / w) * (W / w): four 2x2
  // windows rebuild one 4x4 image. DECLARE_TYPES(win_unpart) allows
  // ALL_FLOATS only.
  require(categoryRow({"win_unpart", DATA_MOVEMENT, 1, MatmulExpansion::NONE, LayoutExpansion::WINDOW})
              .iArgDefault("windowSize", 0, 2)
              .iArgDefault("H", 1, 4)
              .iArgDefault("W", 2, 4)
              .sampleInputShapes({{4, 2, 2, 3}})
              .layoutWindowUnpartition().registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_tensormmul)
  // matmulArgs' axesFromIArgs=true means the [axe0_size, axes_0..., axe1_size, axes_1...]
  // integer arguments are REQUIRED (tensormmul.cpp's own op body and shape fn both decode
  // them via INT_ARG), not optional defaults -- a row that omitted them left every generic
  // probe/harness building this row with zero iArgs, which crashed the native shape fn
  // reading INT_ARG(0) out of an empty vector. One axis per side, contracting A's axis 1
  // with B's axis 0, matches this row's own fixed GEMM shape convention (A (M,K), B (K,N)).
  // tensormmul.cpp's DECLARE_TYPES(tensormmul) narrows both operands to
  // {FLOAT32, DOUBLE, HALF} only (no BFLOAT16, no integer/bool) -- categoryRow()'s
  // KDT_COMMON_TYPES default let the harness sweep operand 0 as an integer, which the
  // native op rejects ("Expected data types: FLOAT,DOUBLE,HALF"). KDT_FLOAT_TYPES would
  // still over-admit BFLOAT16 (not in the native allow-list), so this uses the exact
  // {F32,F16,F64} mask instead of widening the native op to accept BF16.
  {
    MatmulArgSpec tmmulArgs{-1, true, false};
    tmmulArgs.emptyContractionFills = true;
    require(categoryRow({"tensormmul", MATMUL, 2, MatmulExpansion::GEMM})
                .matmulArgs(tmmulArgs)
                .iArgDefault("axe0_size", 0, 1).iArgDefault("axis0_0", 1, 1)
                .iArgDefault("axe1_size", 2, 1).iArgDefault("axis1_0", 3, 0)
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_batched_gemm)
  // batched_gemm.cpp:33,36-37,55-56: operand list [alpha, beta, A..., B...];
  // iArgs(0,1)=transA/transB; A,B rank2. With 4 inputs batchSize=1, so
  // operands are alpha(0),beta(1),A(2)=[8,16],B(3)=[16,6] -- overriding the
  // generic MATMUL (8,16)/(16,6)/(1,6) fallback, which assumes a 2-operand
  // left/right layout this row's own operand-list convention does not share.
  // batched_gemm.cpp:206-207: DECLARE_TYPES accepts only ALL_FLOATS at input/
  // output; narrowed from categoryRow()'s KDT_COMMON_TYPES default.
  require(categoryRow({"batched_gemm", MATMUL, 4, MatmulExpansion::GEMM})
              .matmulArgs({-1, false, true})
              .iArgDefault("transA", 0, 0).iArgDefault("transB", 1, 0)
              .sampleInputShapes({{1}, {1}, {8, 16}, {16, 6}})
              .sampleInputValues({{1.0}, {0.0}, {}, {}})
              .matmulEpilogue([](ExprGraph& g) {
                auto scaled = g.scalarParam(0) * g.input(0);
                return select(eq(g.scalarParam(1), g.c(0.0)), scaled,
                              scaled + g.scalarParam(1) * g.input(1));
              }).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_xw_plus_b)
  // xw_plus_b.cpp stores the product into z (ops::matmul), then adds the bias
  // row vector to z (addiRowVector): the product rounds to z's storage before
  // the add, which rounds again at the store.
  require(categoryRow({"xw_plus_b", MATMUL, 3, MatmulExpansion::GEMM})
              .matmulArgs({2, false, false})
              .matmulEpilogue([](ExprGraph& g) { return storageRound(g.input(0)) + storageRound(g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_xw_plus_b)
  // xw_plus_b_bp [x, w, b, gradOut] -> [dLdx, dLdw, dLdb]: iArg0 transposes
  // x, iArg1 the weights (matmulBiasTransposes, MatmulContract.h/cpp) --
  // generic/nn/xw_plus_b.cpp's own CUSTOM_OP_IMPL(xw_plus_b_bp) REQUIRE_TRUEs
  // x, w and gradOut to rank 2 after those views. Its three gradients are a
  // fixed, ordered sequence of regions (two CONTRACT/1 GEMMs for dLdx/dLdw,
  // one REDUCE/1 SUM for dLdb) rather than one region a single vendor
  // primitive executes directly, so this row has no MatmulExpansion/
  // matmulArgs (matmulExpansion stays NONE) and no vendor row.
  // matmulComposedReducePair (central-noprogram-multigemm-r3) gives every
  // lowering lane its own consumer of the sequence: kernelspec::
  // describeXwPlusBBackward (RowDispatchSelect.cpp) dispatches each of the
  // three parts through the lane's own ordinary forward-matmul / reduce_sum
  // admission (RowDispatch::matmulParts), the same mechanism matmul_bp's
  // matmulBackwardPair already proves lane-agnostic. dLdb = REDUCE SUM of
  // gradOut over axis 0 (native's plain reduceAlongDimension(Sum), no
  // transform) -- open: native always reduces axis 0 regardless of b's own
  // rank, which only agrees with b's declared shape when b is rank 1
  // (forward's row-vector bias case); a non-row-vector bias has no correct
  // backward counterpart in native itself, and this row reproduces that
  // native assumption rather than silently working around it.
  require(categoryRow({"xw_plus_b_bp", MATMUL, 4})
              .matmulComposedReducePair()
              .sampleInputShapes({{4, 8}, {8, 6}, {6}, {4, 6}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fused_attention_projection)
  // fused_llm_ops: attn [B, S, ...] flattened to [B*S, hidden] times Wo through
  // MmulHelper's mixed GEMM into the output, then the bias -- cast to the
  // output's type -- added to the stored product (biasAdd_). Without the bias
  // the stored product is the result.
  // fused_llm_ops.cpp:592-594: x (attnShape) needs rank >= 3, Wo rank 2 [hidden, out],
  // bias rank 1 [out]. leftRowDims=2 above states x's first 2 dims are rows and the rest,
  // flattened, are K (hidden) -- the generic MATMUL default sample (categoryRow's own
  // [matmulM, matmulK] rank-2 probe for operand 0) gives x rank 2, which MatmulContract's
  // leftRowDims branch declines (leftRank <= leftRowDims) before any vendor sees it. An
  // explicit rank-3 sample matches the row's own real ABI.
  require(categoryRow({"fused_attention_projection", MATMUL, 3, MatmulExpansion::GEMM})
              .matmulArgs({2, false, false, -1, false, true, 2, true})
              .sampleInputShapes({{2, 3, 4}, {4, 5}, {5}})
              .matmulEpilogue([](ExprGraph& g) { return storageRound(g.input(0)) + storageRound(g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_where_np)
  // where_np.cpp:43-46: with 1 input, the condition operand must be BOOL.
  // literalIntInput's own dtype field (not just content) sets the probe's
  // operand dtype (KernelLaneCoverage.cpp's buildKernelCoverageProbeSlot).
  require(categoryRow({"where_np", DATA_MOVEMENT, 1})
              .literalIntInput(0, {1, 0, 1, 0}, DataType::BOOL, {4})
              .coordinateCompaction().registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_batchnorm)
  // The registration sample carries the op's full construction arguments:
  // NormArgConvention::SUPPLIED_MOMENTS rejects a call without its epsilon
  // TArg, and the moments must be rank-1 along the feature axis (the default
  // last axis with two iArgs) -- the probe's generic [1, C] parameter shape is
  // not one. Without them the sample reached no NORM/1 program and the row
  // never registered on any vendor (DELEGATION_ROW_SAMPLE_UNRESOLVED).
  // reduceBlock(batchNormRowBlock()): this row's NormProgram is epilogue-only
  // (SUPPLIED_MOMENTS -- mean/variance arrive as input operands, never
  // reduced here), but every lane's dispatchFoldOrder(NORM) unconditionally
  // calls kernel_templates::nativeOrderOf(*row, ...) at stage.part <= 0
  // (KernelTemplates.h's normStagesOf resolves the row's order before it
  // ever inspects the program's passes) -- see the "every normalization row
  // needs a reduceBlock" note on softmax_bp above, the identical gap. Not a
  // reused tree spec: native batchnormCuda2 (helpers/cuda/batchnorm.cu) is a
  // plain grid-stride elementwise kernel with no fold at all, so
  // batchNormRowBlock() states its real (fixed, length-independent) launch
  // width instead of inventing a merge tree that does not exist.
  require(categoryRow({"batchnorm", NORMALIZATION, 3})
              .iArgDefault("applyScale", 0, 0).iArgDefault("applyOffset", 1, 0)
              .sampleTArgs({1e-5})
              .sampleInputShapes({{4, 8}, {8}, {8}})
              // ADR-0194 6f: the call with gamma and beta, which native reads only under applyScale / applyOffset
              // (batchnorm.cpp:49-50).
              .alternativeSampleCall({{4, 8}, {8}, {8}, {8}, {8}}, {1, 1})
              .normAuthored({0, 2, [](int n) {
                NormProgram p;
                p.epilogue = exprGraphOf([n](ExprGraph& g) {
                  auto centered = storageRound(g.input(0) - g.input(1));
                  auto variance = storageRound(g.input(2) + g.scalarParam(0));
                  auto inverse = storageRound(g.c(1.0) / storageRound(sqrt(variance)));
                  auto scaled = n > 2 ? select(truthy(g.scalarParam(1)), storageRound(inverse * g.input(3)), inverse) : inverse;
                  auto bias = n > 2 ? select(truthy(g.scalarParam(2)), g.input(n), g.c(0.0)) : g.c(0.0);
                  auto value = storageRound(centered * scaled);
                  return n > 2 ? select(truthy(g.scalarParam(2)), value + bias, value) : value;
                });
                return p;
              }, true})
              .normArgConvention(NormArgConvention::SUPPLIED_MOMENTS)
              .reduceBlock(batchNormRowBlock())
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_batchnorm)
  // batchnorm_bp [x, mean, variance, gamma?, beta?, gradOut] -> [dLdx,
  // dLdMean, dLdVariance, dLdGamma?, dLdBeta?]: SUPPLIED_MOMENTS, same
  // applyScale/applyOffset/feature-axes iArgs and epsilon tArg as forward
  // batchnorm above, plus gradOut always wired last
  // (suppliedMomentsExtraParams = 1) and storesParamGradients so its 2-4
  // outputs after dLdx reconcile against batchnormBpProgram's paramOutputs.
  // generic/nn/batchnorm.cpp's own CUSTOM_OP_IMPL(batchnorm_bp) is a single
  // op body of plain NDArray broadcast/reduce calls shared verbatim by CPU
  // and CUDA -- no backend disagreement to report. dLdMean and dLdVariance
  // are always the constant 0 (native zeros them at the end; they are
  // scratch storage during the computation, never real gradients). See
  // batchnormBpProgram's own comment (NormContract.cpp) for the full
  // derivation, including a reported native forward/backward asymmetry
  // (stdInv's reciprocal-then-sqrt order here vs forward's sqrt-then-
  // reciprocal) and a reported float32-Ninv precision quirk, neither of
  // which this row silently "fixes" into agreement.
  // Sample arguments: the same epsilon TArg and rank-1 feature-axis moments as
  // forward batchnorm above, plus gradOut in x's shape.
  require(categoryRow({"batchnorm_bp", NORMALIZATION, 4})
              .iArgDefault("applyScale", 0, 0).iArgDefault("applyOffset", 1, 0)
              .sampleTArgs({1e-5})
              .sampleInputShapes({{4, 8}, {8}, {8}, {4, 8}})
              // ADR-0194 6f: the call with gamma and beta before gradOut (batchnorm.cpp:133, :146-153).
              .alternativeSampleCall({{4, 8}, {8}, {8}, {8}, {8}, {4, 8}}, {1, 1})
              .normAuthored({0, 3, &batchnormBpProgram, true, 0, false, 0.0, 1, true})
              .normArgConvention(NormArgConvention::SUPPLIED_MOMENTS)
              .variadicArityRule(VariadicArityRule::SUPPLIED_MOMENTS_BP)
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_onnx_multi_head_attention)
  // onnx_multi_head_attention.cpp:70-95: 3 inputs [batch,seq,hidden] (query's
  // own seqQ independent of key/value's seqKV); iArgs numHeads(0) (hidden
  // divisible by it), useCausalMask(1).
  // onnx_multi_head_attention.cpp:447,454: DECLARE_TYPES accepts only
  // ALL_FLOATS at input 0/output 0; narrowed from categoryRow()'s
  // KDT_COMMON_TYPES default.
  require(categoryRow({"onnx_multi_head_attention", ATTENTION, 3})
              .iArgDefault("numHeads", 0, 2).iArgDefault("useCausalMask", 1, 0)
              .sampleInputShapes({{1, 3, 4}, {1, 5, 4}, {1, 5, 4}})
              .attentionArgs({true, 0, 1, 2, false, true, -1, 3, 4, 5, 6, -1, -1, -1, -1, 7}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_dot_product_attention_v2)
  // dot_product_attention_v2.cpp:44: CUSTOM_OP_IMPL(dot_product_attention_v2,
  // -2, -1, ...) needs at least 2 inputs; this row's own declared 3 (Q/K/V,
  // BSHD) already satisfies that minimum.
  // dot_product_attention_v2.cpp:626,637: DECLARE_TYPES accepts only
  // ALL_FLOATS at input 0/output 0; narrowed from categoryRow()'s
  // KDT_COMMON_TYPES default.
  // The rank-3 single-head call [batch, seq, headDim] (ADR-0194 alternative extent set): the shape the native op
  // runs through FlashAttentionHelper::forward3D, which normalizes P before its GEMM, beside the rank-4 BSHD sample
  // forward4D runs.
  require(categoryRow({"dot_product_attention_v2", ATTENTION, 3})
              .sampleInputShapes({{1, 4, 2, 8}, {1, 4, 2, 8}, {1, 4, 2, 8}})
              .alternativeSampleInputShapes({{1, 4, 8}, {1, 4, 8}, {1, 4, 8}})
              .attentionArgs({true, 0, 2, 1, true, false, -1, 8, 5, 6, 7, 3, 4, 9, 10, 11})
              .variadicArityRule(VariadicArityRule::DOT_PRODUCT_ATTENTION_V2)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_flash_attention)
  // llm_ops.cpp:509-529: CUSTOM_OP_IMPL(flash_attention, 3, 1, ...) needs
  // Q/K/V, each [batch,seq,heads,headDim] (BSHD); numHeads/numKvHeads default
  // from query/key sizeAt(2) when the optional iArgs are absent.
  // DECLARE_TYPES (llm_ops.cpp:538,539) accepts only ALL_FLOATS at input 0/
  // output 0; narrowed from categoryRow()'s KDT_COMMON_TYPES default.
  require(categoryRow({"flash_attention", ATTENTION, 3})
              .sampleInputShapes({{1, 4, 2, 8}, {1, 4, 2, 8}, {1, 4, 2, 8}})
              .attentionArgs({true, 0, 1, 2, false, false, -1}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_grouped_query_attention)
  // llm_ops.cpp:422-442: same 3-input BSHD Q/K/V contract as flash_attention
  // above (FlashAttentionHelper handles GQA from the same operand shapes).
  // DECLARE_TYPES (llm_ops.cpp:451,452) accepts only ALL_FLOATS at input 0/
  // output 0; narrowed from categoryRow()'s KDT_COMMON_TYPES default.
  require(categoryRow({"grouped_query_attention", ATTENTION, 3})
              .sampleInputShapes({{1, 4, 2, 8}, {1, 4, 2, 8}, {1, 4, 2, 8}})
              .attentionArgs({true, 0, 1, 2, false, false, -1}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_sliding_window_attention)
  // llm_ops.cpp:727-745: same 3-input BSHD Q/K/V contract; windowSize/numHeads/
  // numKvHeads all default from iArgs-absent fallbacks (windowSize=4096,
  // numHeads=query->sizeAt(2)).
  // DECLARE_TYPES (llm_ops.cpp:734,735) accepts only ALL_FLOATS at input 0/
  // output 0; narrowed from categoryRow()'s KDT_COMMON_TYPES default.
  require(categoryRow({"sliding_window_attention", ATTENTION, 3})
              .sampleInputShapes({{1, 4, 2, 8}, {1, 4, 2, 8}, {1, 4, 2, 8}})
              .attentionArgs({true, 0, 1, 2, false, false, 0}).registerSpec(&err));
#endif

  // lgamma/digamma/polygamma/igamma/igammac: every row below
  // carries a real ExprGraph body, built from the LGAMMA/DIGAMMA/
  // POLYGAMMA/IGAMMA/IGAMMAC intrinsics (KernelExpr.h), each a faithful
  // port of its exact native algorithm (templatemath.h sd_lgamma/sd_igamma/
  // sd_igammac, gammaMathFunc.h diGammaScalar/polyGamma's zeta formula --
  // see KernelExprMath.cpp's composeLgamma/composeDigamma/composePolygamma
  // doc comments for the full derivation and bounded-iteration proofs),
  // satisfying ADR-0141's per-element-row validate() rule (KernelSpec.cpp:
  // every UNARY_ELEMENTWISE/BINARY_ELEMENTWISE row other than IDENTITY/CAST
  // must carry a body). Built from strictExpressionRow/binaryExpressionRow
  // (not the plain categoryRow() table above) so the dtype mask is
  // KDT_FLOAT_TYPES, matching each op's own native DECLARE_TYPES exactly
  // (lgamma.cpp/polygamma.cpp/igamma.cpp/igammac.cpp/digamma.cpp all
  // declare ALL_FLOATS in, ALL_FLOATS out -- the set their helpers'
  // BUILD_SINGLE_SELECTORs instantiate).
  // igamma/igammac are also the alias target for the legacy
  // broadcast/IGamma and broadcast/IGammac rows (opNum 32/33) further down
  // in this file -- legacyAlias requires an existing spec of the same name
  // and category trait, which these rows (now with bodies) still satisfy.
  // Compositions are registered for LGAMMA/DIGAMMA/POLYGAMMA on
  // Vulkan/Triton/NVRTC/PTX/CPU-MLIR (bounded recursion/iteration depth).
  // IGAMMA/IGAMMAC compose there too: their
  // series/continued-fraction loops (templatemath.h igamma_detail::series/
  // continuedFraction) are genuinely data-dependent up to a 2000-iteration
  // cap, so composeIgamma/composeIgammac (KernelExprMath.cpp) build them
  // from the shared ExprOp::BOUNDED_LOOP construct (KernelExpr.h) instead
  // of a fixed unroll -- a masked loop where each element freezes on its
  // own convergence test, identical to native's break, and a lane's real
  // loop exits once every element's "still open" flag clears or the cap is
  // reached. A lane composes IGAMMA/IGAMMAC exactly when it maps (or
  // honestly rejects) BOUNDED_LOOP; PTX rejects BOUNDED_LOOP (no
  // label/branch/phi primitive in its register-text model) and so declines
  // IGAMMA/IGAMMAC by construction. Native computes igamma/igammac
  // unconditionally in double regardless of storage dtype (templatemath.h:
  // `static_cast<double>(a)`/`static_cast<double>(x)` into
  // igamma_detail::lower/upper) -- the two rows below force that with
  // setNodePolicy(result, DataType::DOUBLE, false) on the composed root, the same
  // forced-width idiom KernelSpecConsistency.cpp's probe and
  // ContractTemplates.cpp's epilogue policy use. These composed bodies are
  // the only IGAMMA/IGAMMAC/LGAMMA/DIGAMMA/POLYGAMMA programs: every lane
  // runs them through the central dispatcher and its ExprLaneTable, and a
  // lane that cannot translate a primitive they reach runs the op native.
#if NOT_EXCLUDED(OP_betainc)
  // betainc.cpp:32-68 (ALL_FLOATS in/out, same mode; CONFIGURABLE_OP 3 in, 1 out, no iArgs/tArgs). Native body:
  // helpers/cpu/betaInc.cpp (modified Lentz continued fraction + betaIncCore), evaluated in double whatever the
  // storage and narrowed once (helpers/cuda/betaInc.cu: the same contract). maxIter = SD_MAX_NUM_THREADS
  // (helpers/betaInc.h:33-34). Native domain REQUIREs and the empty-x NaN fill are host validation, not body.
  // Analog: select row :5564-5568 (TERNARY, inputs(3)); composeIgammaSeries KernelExprMath.cpp:875-920 (masked
  // BOUNDED_LOOP, carried slots, trailing boolean continue flag); a_weighting (KernelSpecRowsAU.cpp) for the DOUBLE
  // compute signature.
  {
  KernelTypeSignature betaincDoubleCompute;
  betaincDoubleCompute.inputs.assign(3, KDT_FLOAT_TYPES);
  betaincDoubleCompute.output = KDT_FLOAT_TYPES;
  betaincDoubleCompute.compute = KernelComputeType::DOUBLE;
  betaincDoubleCompute.bodyDescribes = true;
  require(KernelSpecBuilder("betainc")
              .category(TERNARY)
              .traits(kernelCategoryTrait(TERNARY) | ops::OP_TRAIT_FULLY_WRITING)
              .inputs(3)
              .dtypes(KDT_FLOAT_TYPES)
              .signature(betaincDoubleCompute)
              .sampleInputShapes({{4, 64}, {4, 64}, {4, 64}})
              // The parity sweep must stay inside native's REQUIREd domain (betaInc.cpp:60-62: a > 0, b > 0,
              // 0 <= x <= 1), declared per operand. The VALUES sample holds the declared interior values, the
              // EDGES sample the declared edges over them; validate() holds both inside each operand's domain in
              // every storage. Dyadic, so exact in every float storage.
              .sampleInputValues({cycledSampleValues({0.25, 0.75, 1.25, 1.75, 2.5, 3.5}, 256),
                                  cycledSampleValues({0.375, 1.0, 1.625, 2.25, 4.0}, 256),
                                  cycledSampleValues({0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375},
                                                     256)})
              .operandDomain(0, 0.0, std::numeric_limits<double>::infinity(), false, false)
              .operandDomain(1, 0.0, std::numeric_limits<double>::infinity(), false, false)
              .operandDomain(2, 0.0, 1.0, true, true)
              .operandEdges(0, {edgeAt(0.5), edgeAt(1.0), edgeAt(2.0), edgeAt(3.0), edgeAt(4.5)}, everyFloatingStorage())
              .operandEdges(1, {edgeAt(1.0), edgeAt(2.0), edgeAt(3.0), edgeAt(0.75), edgeAt(5.0), edgeAt(1.5)},
                            everyFloatingStorage())
              .operandEdges(2, {edgeAt(0.0), edgeAt(0.125), edgeAt(0.25), edgeAt(0.5), edgeAt(0.75), edgeAt(0.875),
                                edgeAt(1.0)},
                            everyFloatingStorage())
              .body([](ExprGraph& g) -> Expr {
                // betaIncForArray widens every storage type to double and runs betaIncCore<double>: every step
                // below is a DOUBLE operation (the signature's compute), and the store narrows once to T.
                // native constants (betaInc.cpp continuedFraction<double>): DataTypeUtils::eps<double>() = 2^-52 and
                // min<double>() / eps<double>() = 2^-1022 / 2^-52 = 2^-970.
                const double epsDouble = std::ldexp(1.0, -52);
                const double tinyDouble = std::ldexp(1.0, -970);
                // betaInc.cpp continuedFraction: if (|t| < min) t = min;
                auto guard = [](const Expr& v, const Expr& tiny) -> Expr { return select(abs(v) < tiny, tiny, v); };
                // betaInc.cpp continuedFraction: t = 1 / t
                auto inverse = [](ExprGraph& h, const Expr& v) -> Expr { return h.c(1.0) / v; };
                // native continuedFraction<double>(a, b, x). Carried slots: 0 result, 1 t1, 2 t2, 3 i (1-based),
                // 4 a, 5 b, 6 x (passthrough), 7 done (0/1). Converged -> result; else infinityOrMax<double>, inf.
                auto continuedFraction = [&](ExprGraph& h, Expr a, Expr b, Expr x) -> Expr {
                  // aPlusb = a + b; t1 = 1 - aPlusb * x / (a + 1)
                  const Expr t1Init = inverse(h, guard(h.c(1.0) - ((a + b) * x) / (a + 1.0), h.c(tinyDouble)));
                  ExprGraph body;
                  const Expr eps = body.c(epsDouble);
                  const Expr tiny = body.c(tinyDouble);
                  const Expr res = body.loopCarried(0);
                  const Expr t1 = body.loopCarried(1);
                  const Expr t2 = body.loopCarried(2);
                  const Expr i = body.loopCarried(3);
                  const Expr A = body.loopCarried(4);
                  const Expr B = body.loopCarried(5);
                  const Expr X = body.loopCarried(6);
                  const Expr done = body.loopCarried(7);
                  const Expr open = eq(done, body.c(0.0));
                  // aPlus2i = a + static_cast<double>(2 * i) (exact)
                  const Expr aPlus2i = A + i * 2.0;
                  // val = i * (b - i) * x / ((aPlus2i - 1) * aPlus2i)
                  const Expr v1 = ((i * (B - i)) * X) / ((aPlus2i - 1.0) * aPlus2i);
                  const Expr t1a = inverse(body, guard(body.c(1.0) + v1 * t1, tiny));
                  const Expr t2a = guard(body.c(1.0) + v1 / t2, tiny);
                  // result *= t2 * t1
                  const Expr res1 = res * (t2a * t1a);
                  // val = -(a + i) * (aPlusb + i) * x / ((aPlus2i + 1) * aPlus2i)
                  const Expr v2 = ((-(A + i) * ((A + B) + i)) * X) / ((aPlus2i + 1.0) * aPlus2i);
                  const Expr t1b = inverse(body, guard(body.c(1.0) + v2 * t1a, tiny));
                  const Expr t2b = guard(body.c(1.0) + v2 / t2a, tiny);
                  const Expr val3 = t2b * t1b;
                  const Expr res2 = res1 * val3;
                  // if (|val - 1| <= eps<double>) return result;
                  const Expr converged = abs(val3 - 1.0) <= eps;
                  // masked step: every carried slot freezes once its element stops (composeIgammaSeries idiom)
                  body.setRoot(select(open, res2, res));
                  body.addOutput(select(open, t1b, t1));
                  body.addOutput(select(open, t2b, t2));
                  body.addOutput(select(open, i + 1.0, i));
                  body.addOutput(A);
                  body.addOutput(B);
                  body.addOutput(X);
                  body.addOutput(select(open, select(converged, body.c(1.0), done), done));
                  body.addOutput(logicalAnd(open, logicalNot(converged)));  // trailing boolean continue flag
                  const Expr loop = h.boundedLoop(static_cast<int64_t>(SD_MAX_NUM_THREADS),
                                                  {t1Init, t1Init, h.c(1.0), h.c(1.0), a, b, x, h.c(0.0)},
                                                  std::move(body));
                  const Expr doneFinal = h.loopResult(loop, 7);
                  return select(eq(doneFinal, h.c(1.0)), h.loopResult(loop, 0),
                                h.c(std::numeric_limits<double>::infinity()));
                };
                // betaIncCore<double>, every step in double
                const Expr A = g.input(0);
                const Expr B = g.input(1);
                const Expr X = g.input(2);
                // (a + 1) / (a + b + 2)
                const Expr pivot = (A + 1.0) / ((A + B) + 2.0);
                // sd_lgamma<double, double>(a) + sd_lgamma(b) - sd_lgamma(a + b)
                const Expr gammaPart = g.unary(ExprOp::LGAMMA, A) + g.unary(ExprOp::LGAMMA, B) -
                                       g.unary(ExprOp::LGAMMA, A + B);
                // sd_exp<double, double>(sd_log<double, double>(x) * a + sd_log<double, double>(1 - x) * b - gammaPart)
                const Expr oneMinusX = g.c(1.0) - X;
                const Expr front = sdExp((logEquation(X, LogEvaluation::COMPUTE) * A +
                                          logEquation(oneMinusX, LogEvaluation::COMPUTE) * B) -
                                         gammaPart);
                // front * continuedFraction(a, b, x) / a; symmetry: 1 - front * continuedFraction(b, a, 1 - x) / b
                const Expr lower = (front * continuedFraction(g, A, B, X)) / A;
                const Expr upper = g.c(1.0) - (front * continuedFraction(g, B, A, oneMinusX)) / B;
                const Expr core = select(X <= pivot, lower, upper);
                const Expr endpoints = select(logicalOr(eq(X, g.c(0.0)), eq(X, g.c(1.0))), X, core);
                return select(logicalAnd(eq(A, B), eq(X, g.c(0.5))), g.c(0.5), endpoints);
              })
              .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_lgamma)
  require(strictExpressionRow("lgamma", kUnaryTraits)
              .body([](ExprGraph& g) { return g.unary(ExprOp::LGAMMA, g.input(0)); })
              .sampleInputShapes({{4, 64}})
              // Every lane cell must exercise each part of sd_lgamma (templatemath.h), not only the positive core:
              // fdlibm's ranges on x > 0 (the three bodies below 2, the [2, 8) recurrence, the asymptotic series),
              // the reflection on (-2, 0), and the negative pieces (KernelMathConstants.h): k = 2 and 3 through
              // their zeros and mid pieces, then two points in each zero's piece for k = 4..19, next to the pole on
              // either side. The last points are 1 ulp_FLOAT from the poles -18 and -2 (the k >= 17 pieces that
              // centre on the integer, and the pole term's exact x - p branch) and two reflection points below -22.
              // Dyadic or float-exact; a HALF/BFLOAT16 storage that rounds one onto a pole holds +infinity on every
              // side. lgamma's domain is the whole line, so no operandDomain.
              .sampleInputValues({cycledSampleValues(
                  {0.00390625, 0.125, 0.5, 1.0, 1.5, 2.0, 2.5, 3.25, 7.75, 12.5,
                   -0.25, -0.5, -0.75, -1.25, -1.5, -1.75,
                   -2.21875, -2.28125, -2.375, -2.4375, -2.5, -2.625, -2.6875, -2.75, -2.78125, -2.8125, -2.875,
                   -2.9375, -2.96875,
                   -3.046875, -3.0625, -3.125, -3.140625, -3.25, -3.3125, -3.875, -3.9375, -3.96875,
                   -4.96875, -4.9375, -4.03125, -4.0625,
                   -5.9921875, -5.015625, -6.99609375, -6.0078125, -7.99609375, -7.0078125, -8.984375, -8.03125,
                   -9.9921875, -9.0078125, -10.998046875, -10.001953125, -11.9921875, -11.0078125, -12.998046875,
                   -12.0078125, -13.998046875, -13.001953125, -14.998046875, -14.001953125, -15.99609375,
                   -15.001953125, -16.998046875, -16.001953125, -17.9921875, -17.001953125, -18.998046875,
                   -18.0078125, -19.998046875, -19.001953125,
                   -17.9999980926513671875, -2.0000002384185791015625, -25.5, -100.5},
                  256)})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_Log10)
  {
    // Log10 (generic/transforms/log10.cpp; base10Logarithm_ in helpers/{cpu,cuda}/log10.*): every element's
    // sd_log10_raw in DOUBLE, narrowed once to the float type x and z share. DOUBLE compute, as a_weighting's: the
    // binary32 leaf rounded again to HALF is a true double rounding on five HALF codes (KernelExpr.h, LOG10), which
    // the sample below holds.
    KernelTypeSignature doubleSignature;
    doubleSignature.inputs.assign(1, KDT_FLOAT_TYPES);
    doubleSignature.output = KDT_FLOAT_TYPES;
    doubleSignature.compute = KernelComputeType::DOUBLE;
    doubleSignature.bodyDescribes = true;
    require(unaryExpressionRow("Log10", kUnaryTraits)
                .signature(doubleSignature)
                .body([](ExprGraph& g) { return g.unary(ExprOp::LOG10, g.input(0)); })
                .sampleInputShapes({{4, 64}})
                // 0 (-inf), the five HALF codes whose binary32 log10 is a HALF midpoint, powers of ten, values on
                // either side of 1 and a subnormal-range value of every float storage.
                .sampleInputValues({cycledSampleValues({0.0, 0.2362060546875, 0.2490234375, 126.0625, 2976.0, 11496.0,
                                                        1.0, 10.0, 100.0, 0.001, 0.5, 2.0, 3.0, 7.75, 1e-30, 6e-08,
                                                        65504.0, 1e20},
                                                       256)})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_digamma)
  require(strictExpressionRow("digamma", kUnaryTraits)
              .body([](ExprGraph& g) {
                Expr result = g.unary(ExprOp::DIGAMMA, g.input(0));
                g.setNodePolicy(result, DataType::DOUBLE, false);
                return result;
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_polygamma)
  require(binaryExpressionRow("polygamma")
              .inputs(2)
              .signature(builtinNativeFloatSignature(2))
              // Native requires n >= 0 and x > 0, at every swept storage dtype.
              .sampleInputShapes({{4, 64}, {4, 64}})
              .sampleInputValues({std::vector<double>(256, 1.0), std::vector<double>(256, 1.0)})
              .body([](ExprGraph& g) { return g.binary(ExprOp::POLYGAMMA, g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_igamma)
  require(binaryExpressionRow("igamma")
              .inputs(2)
              .signature(builtinNativeFloatSignature(2))
              .body([](ExprGraph& g) {
                Expr result = g.binary(ExprOp::IGAMMA, g.input(0), g.input(1));
                g.setNodePolicy(result, DataType::DOUBLE, false);
                return result;
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_igammac)
  require(binaryExpressionRow("igammac")
              .inputs(2)
              .signature(builtinNativeFloatSignature(2))
              .body([](ExprGraph& g) {
                Expr result = g.binary(ExprOp::IGAMMAC, g.input(0), g.input(1));
                g.setNodePolicy(result, DataType::DOUBLE, false);
                return result;
              })
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_zeta)
  // zeta: native generic/linalg/zeta.cpp:31-50 -> helpers/cpu/zeta.cpp:57-71 -> zetaScalar<T>(x, q) (helpers/zeta.h:40-81),
  // computed in the storage type T. Euler-Maclaurin: a 9-term direct sum that returns early when |b/s| < machep, then the
  // tail seed s += b*(w/(x-1) - 0.5), then a 12-term correction that returns early the same way. Each early return is a
  // per-element still-open flag that freezes s by SELECT. Mirrors KernelExprMath.cpp composeZeta:745-789 (anonymous
  // namespace there, so it is restated here). Trip counts are fixed by the domain (x > 1, q > 0), so no BOUNDED_LOOP:
  // nine direct terms, plus native's `|| a <= T(9)` tenth when q rounds away in T (a = q + 9 <= 9 after nine).
  // Every operation and constant is a T, as zetaScalar<T>: machep = T(kZetaMachep) is 0 at HALF (HALF never
  // returns early) and zetaCoefficients<T>() is +-inf at HALF from -1209600 up.
  require(binaryExpressionRow("zeta")
              .inputs(2)
              .alignments({Align::SAME_SHAPE, Align::SAME_SHAPE})
              .signature(builtinNativeFloatSignature(2))
              // Native REQUIRE_TRUE: same shape, x > 1, q > 0 at every swept storage dtype.
              .sampleInputShapes({{4, 64}, {4, 64}})
              // The parity sweep must stay inside native's REQUIREd domain (zeta.cpp:43-44: x > 1, q > 0), declared
              // per operand. The VALUES sample holds the declared interior values, the EDGES sample the declared
              // edges over them: x's include the pole side nextUp(1) of each storage type, resolved in that
              // storage, so inside the open bound (see betainc above).
              .sampleInputValues({cycledSampleValues({1.25, 1.75, 2.5, 3.0, 5.0, 6.5}, 256),
                                  cycledSampleValues({0.375, 0.75, 1.25, 2.5, 4.0}, 256)})
              .operandDomain(0, 1.0, std::numeric_limits<double>::infinity(), false, false)
              .operandDomain(1, 0.0, std::numeric_limits<double>::infinity(), false, false)
              .operandEdges(0, {edgeNextUp(1.0), edgeAt(1.5), edgeAt(2.0), edgeAt(3.0), edgeAt(4.5), edgeAt(8.0)},
                            everyFloatingStorage())
              .operandEdges(1, {edgeAt(0.25), edgeAt(0.5), edgeAt(1.0), edgeAt(2.0), edgeAt(3.5)}, everyFloatingStorage())
              .body([](ExprGraph& g) {
                const Expr x = g.input(0);
                const Expr q = g.input(1);
                constexpr auto coeffZeta = math::kernel::kZetaCoefficients;
                const auto R = [](const Expr& e) -> Expr { return storageRound(e); };
                // zeta.h:41 T(kZetaMachep)
                const Expr machep = R(g.c(math::kernel::kZetaMachep));
                Expr s = R(g.binary(ExprOp::POW, q, -x));
                Expr a = q;
                Expr stillOpen = eq(g.c(0.0), g.c(0.0));
                Expr lastB = Expr();
                Expr lastA = Expr();
                for (int i = 1; i <= 9; ++i) {
                  a = R(a + 1.0);
                  const Expr b = R(g.binary(ExprOp::POW, a, -x));
                  const Expr tentative = R(s + b);
                  const Expr convergeNow = abs(R(b / tentative)) < machep;
                  s = select(stillOpen, tentative, s);
                  stillOpen = logicalAnd(stillOpen, logicalNot(convergeNow));
                  lastB = b;
                  lastA = a;
                }
                {
                  // zeta.h:52 `while (i < 9 || a <= T(9.0))`: after nine terms a = q + 9 in T, which is <= 9 only
                  // when q rounds away; then a tenth term runs, after which a >= 10.
                  const Expr more = a <= g.c(9.0);
                  const Expr aNext = R(a + 1.0);
                  const Expr b = R(g.binary(ExprOp::POW, aNext, -x));
                  const Expr tentative = R(s + b);
                  const Expr convergeNow = abs(R(b / tentative)) < machep;
                  s = select(logicalAnd(stillOpen, more), tentative, s);
                  stillOpen = logicalAnd(stillOpen, logicalNot(logicalAnd(more, convergeNow)));
                  lastB = select(more, b, lastB);
                  lastA = select(more, aNext, lastA);
                }
                // zeta.h:61 s += b * (w / (x - 1) - 0.5)
                const Expr tailSeed = R(lastB * R(R(lastA / R(x - 1.0)) - 0.5));
                s = select(stillOpen, R(s + tailSeed), s);
                Expr aAcc = g.c(1.0);
                Expr bAcc = lastB;
                Expr k = g.c(0.0);
                const Expr w = lastA;
                for (int i = 0; i < 12; ++i) {
                  aAcc = R(aAcc * R(x + k));
                  bAcc = R(bAcc / w);
                  // zeta.h:68 t = a * b / coeffZeta[i], the coefficient a T (zetaCoefficients<T>)
                  const Expr t = R(R(aAcc * bAcc) / R(g.c(coeffZeta[i])));
                  const Expr tentative = R(s + t);
                  const Expr convergeNow = abs(R(t / tentative)) < machep;
                  s = select(stillOpen, tentative, s);
                  stillOpen = logicalAnd(stillOpen, logicalNot(convergeNow));
                  k = k + 1.0;
                  aAcc = R(aAcc * R(x + k));
                  bAcc = R(bAcc / w);
                  k = k + 1.0;
                }
                return s;
              })
              .registerSpec(&err));
#endif
  // ORDER is a shared structural program, not a backend-local data-movement recipe.
  // Native sort/top_k storage masks are SD_COMMON_TYPES (BOOL included); in_top_k
  // declares floating predictions with an independently typed integer target.
  auto orderRow = [](const char* name, OrderKind kind, int inputs, int keyInput = 0) {
    auto builder = categoryRow({name, KernelCategory::ORDER, inputs});
    builder.orderArgs({kind, keyInput});
    KernelTypeSignature signature;
    signature.inputs.assign(inputs, KDT_COMMON_TYPES);
    signature.sameInputTypes = false;
    signature.output = KDT_COMMON_TYPES;
    signature.note = "ORDER storage permutation; comparison/association owned by OrderContract";
    if (kind == OrderKind::IN_TOP_K) {
      signature.inputs = {KDT_FLOAT_TYPES, KDT_INTEGER_TYPES};
      signature.output = KDT_BOOL;
      signature.outputRule = KernelOutputRule::ANY_IN_MASK;
    }
    builder.signature(std::move(signature));
    return builder;
  };
#if NOT_EXCLUDED(OP_legacy_sort)
  require(orderRow("legacy_sort", OrderKind::FULL_SORT, 1).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_legacy_sort_tad)
  require(orderRow("legacy_sort_tad", OrderKind::TAD_SORT, 1).iArgDefault("axis", 0, 1).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_legacy_sort_by_key)
  require(orderRow("legacy_sort_by_key", OrderKind::PAIR_SORT, 2).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_legacy_sort_by_value)
  require(orderRow("legacy_sort_by_value", OrderKind::PAIR_SORT, 2, 1).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_legacy_sort_tad_by_key)
  require(orderRow("legacy_sort_tad_by_key", OrderKind::PAIR_TAD_SORT, 2)
              .iArgDefault("axis", 0, 1).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_legacy_sort_tad_by_value)
  require(orderRow("legacy_sort_tad_by_value", OrderKind::PAIR_TAD_SORT, 2, 1)
              .iArgDefault("axis", 0, 1).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_top_k)
  require(orderRow("top_k", OrderKind::TOP_K, 1).iArgDefault("k", 0, 1).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_in_top_k)
  // in_top_k.cpp:64,66: DECLARE_TYPES accepts ALL_FLOATS at input 0 and BOOL
  // at output 0 -- narrowed from orderRow()'s shared KDT_COMMON_TYPES default
  // (valid for the other ORDER rows, but not this one).
  require(orderRow("in_top_k", OrderKind::IN_TOP_K, 2).iArgDefault("k", 0, 1)
              .dtypes(KDT_FLOAT_TYPES | KDT_BOOL)
              .compactionProgram(KernelSpec::CompactionKind::IN_TOP_K)
              .literalIntInput(1, {0, 1, 2, 3}, DataType::INT64, {4}).registerSpec(&err));
#endif

  // ── DATA_MOVEMENT structural rows needing more than categoryRow()'s plain
  // positional fields (ADR-0141 op-coverage build-honesty) ──
  // Each of these needs a harness-constructible numInputs fix, fixed default
  // IArgs (IArgParamSpec), and/or a fixed-content literal integer-vector
  // operand (LiteralIntInputSpec) to be generically buildable at all -- all
  // derived from each op's own real, read CUSTOM_OP_IMPL/DECLARE_SHAPE_FN
  // contract, never guessed from its name. Registered explicitly rather than
  // through the `rows` table above because OpTableRow's positional
  // aggregate-init would otherwise force every intermediate field to be
  // re-listed for these rows alone (see the comment left in the table above,
  // just after "triu").
#if NOT_EXCLUDED(OP_triu_bp)
  // triu_bp.cpp: CUSTOM_OP_IMPL(triu_bp, 2, 1, false, 0, 0) -- 2 real inputs
  // (x, gradO); the table's "0 keeps default" would have left numInputs at 1.
  require(categoryRow({"triu_bp", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::BAND_MASK})
              .layoutUpperTriangle().layoutDataInput(1)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gather)
  // gather.cpp defaults axis to 0 when no IArgs are given, but then requires
  // indices to be a real input (its own REQUIRE_TRUE rejects the
  // 1-input/0-IArg form) -- numInputs fixed from the table's default-1 to 2
  // so a harness builds the real (data, indices) pair.
  require(categoryRow({"gather", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                        IndexMovement{IndexDirection::GATHER, IndexMonoid::REPLACE, /*indexOperand*/ 1,
                                      /*dataOperand*/ 0}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gather_nd)
  // gather_nd.cpp: same (data, indices) pair as gather, but indices addresses
  // a full leading-coordinate tuple per row rather than one axis.
  require(categoryRow({"gather_nd", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                        IndexMovement{IndexDirection::GATHER, IndexMonoid::REPLACE, /*indexOperand*/ 1,
                                      /*dataOperand*/ 0, /*shapeOperand*/ -1, /*updatesOperand*/ -1,
                                      /*axis*/ -1, /*indexDepth*/ 1}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_csr_edge_gather)
  // csr_edge_gather.cpp:47-84 (DECLARE_TYPES operand0 ALL_INTS, operand1 ALL_FLOATS, output = X dtype; shape
  // [nnz, F] at :67-77). edgeFeat[e,f] = X[colIdx[e], f] for colIdx[e] in [0, n), else the whole row is zero
  // (ADR 0128; helpers/cpu/sparse_edge_gather.cpp:57-95). That is GATHER along axis 0 with zeroFillOutOfRange
  // (IndexReadProgram.h:111, IndexReadRegionMapping.h:44). No iArgs: the axis is fixed at 0 (gather default).
  // Sample: colIdx = {2,0,3,1} over X[3,2] puts id 3 out of range, so the zero-fill branch runs.
  require(categoryRow(withSampleValues(
                          withSampleShapes({"csr_edge_gather", DATA_MOVEMENT, 2, MatmulExpansion::NONE,
                                            LayoutExpansion::NONE, LayoutBoundaryRule::CONSTANT,
                                            ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                                            IndexMovement{IndexDirection::GATHER, IndexMonoid::REPLACE,
                                                          /*indexOperand*/ 0, /*dataOperand*/ 1,
                                                          /*shapeOperand*/ -1, /*updatesOperand*/ -1,
                                                          /*axis*/ -1, /*indexDepth*/ 0,
                                                          /*zeroFillOutOfRange*/ true}},
                                           {{4}, {3, 2}}),
                          {{2, 0, 3, 1}, {0.5, -1.0, 2.0, 3.0, 4.0, 5.0}}))
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_concat)
  // concat.cpp reads INT_ARG(0) unconditionally when axis is not wired
  // through the last input (B_ARG(0)); 0 declared IArgs means the framework
  // does not floor-check it, so an under-supplied call reached a raw
  // std::vector::at() exception instead of a named error (fixed below,
  // concat.cpp's own REQUIRE_TRUE). numInputs fixed from the table's
  // default-1 to 2 so a harness concatenates two real arrays, not one.
  require(categoryRow({"concat", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::CONCAT})
              .iArgDefault("axis", 0, 0)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_split)
  // split.cpp: IArg(0) = num_splits is framework-floored (declared IArgs=1,
  // positive) and must divide the axis-0 extent (split.cpp's own REQUIRE_TRUE;
  // the shape function answers extent 0 otherwise). The row therefore fixes
  // its sample: [12, 37] splits into four [3, 37] outputs, neither extent a
  // power of two. A harness that derived its own extents (1, 3) built
  // instances num_splits = 4 does not divide.
  require(categoryRow({"split", DATA_MOVEMENT, 0, MatmulExpansion::NONE, LayoutExpansion::SPLIT})
              .sampleInputShapes({{12, 37}})
              .iArgDefault("num_splits", 0, 4)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_split_v)
  // split_v.cpp: CUSTOM_OP_IMPL(split_v, 2, -1, false, 0, -2) -- sizes is a
  // real tensor input (operand 1, int), not an IArg; must sum to the axis-0
  // extent, now enforced by split_v.cpp's own new REQUIRE_TRUE (fixed below).
  require(categoryRow({"split_v", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::SPLIT_V})
              .literalIntInput(/*operandIndex*/ 1, {1, 1, 1, 1})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_stack)
  // stack.cpp needs a real input to be meaningful; the table's "0 keeps
  // default" would have left numInputs at 1.
  require(categoryRow({"stack", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::STACK})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_parallel_stack)
  // parallelStack.cpp:32: helpers::stack over all inputs on dim 0 (new leading axis).
  // Inputs must be shape::equalsSoft (parallelStack.cpp:37-39). Pure data movement,
  // BIT-EXACT; same LayoutExpansion::STACK recipe as the stack row above. Dtypes
  // derive from the live DECLARE_TYPES (ANY in, same out), never narrowed here.
  require(categoryRow({"parallel_stack", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::STACK})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_strided_slice)
  // strided_slice.cpp: CUSTOM_OP_IMPL(strided_slice, 1, 1, false, 0, 5) -- 5
  // masks are a framework-floored hard minimum (begin_mask, ellipsis_mask,
  // end_mask, new_axis_mask, shrink_axis_mask, in that exact order), plus a
  // trailing rank*3 begin/end/stride triple read once IArgs.size() > 5. The
  // recipe below is an identity slice over every rank-2 probe extent;
  // end_mask selects the dimension bounds instead of fixing them to [4,64].
  require(categoryRow({"strided_slice", DATA_MOVEMENT, 0, MatmulExpansion::NONE, LayoutExpansion::SLICE})
              .layoutSliceArgs(LayoutSliceArgs::MASKED_BEGIN_END_STRIDE)
              .iArgDefault("begin_mask", 0, 0)
              .iArgDefault("ellipsis_mask", 1, 0)
              .iArgDefault("end_mask", 2, 3)
              .iArgDefault("new_axis_mask", 3, 0)
              .iArgDefault("shrink_axis_mask", 4, 0)
              .iArgDefault("begin0", 5, 0)
              .iArgDefault("begin1", 6, 0)
              .iArgDefault("end0", 7, 4)
              .iArgDefault("end1", 8, 64)
              .iArgDefault("stride0", 9, 1)
              .iArgDefault("stride1", 10, 1)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_strided_slice_bp)
  // strided_slice.cpp:847 CUSTOM_OP_IMPL(strided_slice_bp, 2, 1, false, 0, 5): inputs (x, gradO), one output shaped
  // like x. IArgs 0..4 are the begin/ellipsis/end/new_axis/shrink masks, IArgs 5.. are rank-length begin,
  // end, stride triples. Native: output->nullify(), then gradO is assigned into the signed-stride window that
  // _preprocess_strided_slice selects (strided_slice.cpp resolveStridedSliceBpWindow). Pure placement: BIT-EXACT.
  // Described as the slice-window MAP (sliceWindowScatter, RowDispatchSelect.cpp restateSliceWindow): the window's
  // begin/stride/count are SCALAR_INTEGRAL runtime slots resolved by that same native function each execution.
  // Gradient dtypes: DECLARE_TYPES(strided_slice_bp) inputs ANY. The output is operandGradientType(x, dL/dz)
  // (operand_gradient_type.h): x's type for a floating x, else the join. So the output is any type in the mask,
  // never pinned to input 0's.
  // Analog: forward strided_slice row (below) with the same mask/begin/end/stride IArg layout.
  {
    KernelTypeSignature stridedSliceBpSignature;
    stridedSliceBpSignature.inputs = {KDT_COMMON_TYPES, KDT_COMMON_TYPES};
    stridedSliceBpSignature.sameInputTypes = false;
    stridedSliceBpSignature.output = KDT_COMMON_TYPES;
    stridedSliceBpSignature.outputRule = KernelOutputRule::ANY_IN_MASK;
    require(categoryRow({"strided_slice_bp", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::SLICE})
                .sliceWindowScatter(LayoutSliceArgs::MASKED_BEGIN_END_STRIDE)
                .layoutDataInput(1)
                .signature(stridedSliceBpSignature)
                .iArgDefault("begin_mask", 0, 0)
                .iArgDefault("ellipsis_mask", 1, 0)
                .iArgDefault("end_mask", 2, 3)
                .iArgDefault("new_axis_mask", 3, 0)
                .iArgDefault("shrink_axis_mask", 4, 0)
                .iArgDefault("begin0", 5, 0)
                .iArgDefault("begin1", 6, 0)
                .iArgDefault("end0", 7, 4)
                .iArgDefault("end1", 8, 64)
                .iArgDefault("stride0", 9, 1)
                .iArgDefault("stride1", 10, 1)
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_slice)
  // slice.cpp is self-validated (declared IArgs=-2); begin/size are read as a
  // trailing rank*2 IArg pair when no extra tensors are given. Size -1
  // selects the remaining dimension for every rank-2 probe extent.
  require(categoryRow({"slice", DATA_MOVEMENT, 0, MatmulExpansion::NONE, LayoutExpansion::SLICE})
              .iArgDefault("begin0", 0, 0)
              .iArgDefault("begin1", 1, 0)
              .iArgDefault("size0", 2, -1)
              .iArgDefault("size1", 3, -1)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_slice_bp)
  // slice.cpp:221 CUSTOM_OP_IMPL(slice_bp, 2, 1, false, 0, -2): inputs (x, gradO), one output shaped like x.
  // Native: output->assign(0), then the begin/size window (rank begin IArgs, then rank size IArgs,
  // size -1 = remaining extent) receives gradO by assign (slice.cpp sliceWindow). Pure placement: BIT-EXACT.
  // Described as the slice-window MAP (sliceWindowScatter, RowDispatchSelect.cpp restateSliceWindow).
  // Gradient dtypes: DECLARE_TYPES(slice_bp) inputs ANY, outputs ANY. The shape function's output is
  // operandGradientType(x, dL/dz) (operand_gradient_type.h): x's type for a floating x, else the join, integer and
  // boolean included. The former ALL_FLOATS-only declaration narrowed what native runs.
  // Analog: forward slice row (below) with the same IArg layout; layoutDataInput(1) as in triu_bp (OpTable:3719).
  {
    KernelTypeSignature sliceBpSignature;
    sliceBpSignature.inputs = {KDT_COMMON_TYPES, KDT_COMMON_TYPES};
    sliceBpSignature.sameInputTypes = false;  // epsNext's type is independent of input 0's
    sliceBpSignature.output = KDT_COMMON_TYPES;
    sliceBpSignature.outputRule = KernelOutputRule::ANY_IN_MASK;
    require(categoryRow({"slice_bp", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::SLICE})
                .sliceWindowScatter(LayoutSliceArgs::BEGIN_SIZE)
                .layoutDataInput(1)
                .signature(sliceBpSignature)
                .iArgDefault("begin0", 0, 0)
                .iArgDefault("begin1", 1, 0)
                .iArgDefault("size0", 2, -1)
                .iArgDefault("size1", 3, -1)
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_tile)
  // tile.cpp is self-validated (declared IArgs=-2); reps are read as a
  // trailing rank-length IArg vector when its length equals the input rank.
  require(categoryRow({"tile", DATA_MOVEMENT, 0, MatmulExpansion::NONE, LayoutExpansion::TILE})
              .iArgDefault("reps0", 0, 1)
              .iArgDefault("reps1", 1, 1)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_tile_to_shape)
  // tile_to_shape.cpp:30: out = tileToShape(iArgs) -- output extents are the
  // iArgs themselves (rank = iArg count); each input extent tiles to
  // target/input (trailing-aligned). Bit-exact copy of the source value at
  // in[c mod extent]. Same TILE layout contract as tile above; the rank of
  // the input must equal the iArg count (LayoutContract.cpp:669). Native's
  // out-of-place path is NDArray::tile(target), which requires the input to
  // broadcast to the target (NDArray.cpp:420-421: each input extent 1 or equal),
  // so the sample tiles a unit axis: {1, 64} -> {8, 64}.
  require(categoryRow({"tile_to_shape", DATA_MOVEMENT, 1, MatmulExpansion::NONE, LayoutExpansion::TILE})
              .iArgDefault("extent0", 0, 8)
              .iArgDefault("extent1", 1, 64)
              .sampleInputShapes({{1, 64}})
              .notes("tile_to_shape: out shape = iArgs (full target shape); each input extent tiles to target/input, bit-exact.")
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_repeat)
  // One input takes counts followed by axis in iArgs; two inputs take integer
  // scalar/vector counts from input 1 and a single axis iArg. The shared layout
  // contract bakes the declared shape-value source for every lane. The sample
  // exercises nonuniform counts, including an empty per-position range.
  require(categoryRow({"repeat", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::REPEAT})
              .literalIntInput(1, {2, 0, 1, 1})
              .iArgDefault("axis", 0, 0)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_pad)
  // pad.cpp: CUSTOM_OP_IMPL(pad, 2, 1, false, 0, 1) -- paddings is a real
  // tensor input (operand 1, rank*2 shape), not an IArg; mode is a
  // framework-floored IArg(0) (CONSTANT=0). numInputs fixed from the table's
  // default-1 to 2; pad.cpp's own unconditional read of operand 1 before
  // validating its presence is fixed below.
  require(categoryRow({"pad", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::PAD})
              .literalIntInput(/*operandIndex*/ 1, {0, 0, 0, 0}, DataType::INT32, {2, 2})
              .iArgDefault("mode", 0, 0)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_mirror_pad)
  // mirrorPad.cpp: CUSTOM_OP_IMPL(mirror_pad, 2, 1, false, 0, 1) -- same
  // paddings/mode contract as pad above, but REFLECT needs paddings strictly
  // less than each dim (mirrorPad.cpp's boundary math), so {1,1,1,1} rather
  // than pad's {0,0,0,0} against the harness's default sample shape.
  require(categoryRow({"mirror_pad", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::PAD,
                        LayoutBoundaryRule::REFLECT})
              .literalIntInput(/*operandIndex*/ 1, {1, 1, 1, 1}, DataType::INT32, {2, 2})
              .iArgDefault("mode", 0, 0)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_scatter_nd_update)
  // scatter_nd_update.cpp: indices (operand 1) + updates (operand 2) write
  // into a copy of the base data operand (0) -- 3 real inputs; the table's
  // "0 keeps default" would have left numInputs at 1.
  // scatter_nd_update.cpp's DECLARE_TYPES allows {ALL_INTS, ALL_FLOATS} on
  // operands 0/2 and {ALL_INTS} on the indices (operand 1) -- no BOOL
  // anywhere. Narrowed off categoryRow()'s KDT_COMMON_TYPES default (same
  // reason as matmul above): BOOL is otherwise admitted by the catalog but
  // rejected by the real op's own OpDescriptor on every operand.
  require(categoryRow({"scatter_nd_update", DATA_MOVEMENT, 3, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                        IndexMovement{IndexDirection::SCATTER, IndexMonoid::REPLACE, /*indexOperand*/ 1,
                                      /*dataOperand*/ 0, /*shapeOperand*/ -1, /*updatesOperand*/ 2,
                                      /*axis*/ -1, /*indexDepth*/ 1}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_scatter_nd)
  // scatter_nd.cpp builds a fresh zero-initialized output (no base data
  // operand) shaped by operand 2, then folds duplicate indices with
  // pairwise::Add -- ADD, not REPLACE, unlike scatter_nd_update above.
  // indices (operand 0) + updates (operand 1) + output shape (operand 2) --
  // 3 real inputs; the table's "0 keeps default" would have left numInputs
  // at 1.
  // scatter_nd.cpp's DECLARE_TYPES allows {ALL_INTS} on the indices (operand
  // 0) and the output-shape operand (operand 2), {ALL_INTS, ALL_FLOATS} on
  // updates (operand 1) -- no BOOL anywhere, same narrowing reason as
  // scatter_nd_update above.
  require(categoryRow({"scatter_nd", DATA_MOVEMENT, 3, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                        IndexMovement{IndexDirection::SCATTER, IndexMonoid::ADD, /*indexOperand*/ 0,
                                      /*dataOperand*/ -1, /*shapeOperand*/ 2, /*updatesOperand*/ 1,
                                      /*axis*/ -1, /*indexDepth*/ 1}})
              // scatter_nd's indices are operand 0 -- unlike scatter_nd_update (indices at
              // operand 1, data at operand 0), the row's own primary/dtype-swept operand IS
              // the indices operand here, so the coverage harness's F32 sweep landed on
              // indices too and ScatterIndexTemplates.h's DataTypeUtils::isZ(o.indicesType)
              // check correctly declined the resulting float sample on every lane. Pin it to
              // a real integer sample, independent of the row's float sweep, the same way
              // legacy_pull_rows pins its own indices operand below.
              .literalIntInput(/*operandIndex*/ 0, {0}, DataType::INT32, {1, 1})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_unstack)
  // unstack.cpp reads dim as IArg(0) with no internal default -- required.
  require(categoryRow({"unstack", DATA_MOVEMENT, 0, MatmulExpansion::NONE, LayoutExpansion::UNSTACK})
              .iArgDefault("dim", 0, 0)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reverse)
  // reverse.cpp treats an empty axis list as an explicit no-op copy; IArg(0)
  // = 0 instead exercises the real reverse-along-an-axis logic.
  require(categoryRow({"reverse", DATA_MOVEMENT, 0, MatmulExpansion::NONE, LayoutExpansion::REVERSE})
              .iArgDefault("axis0", 0, 0)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_roll)
  // roll.cpp's legacy IArg form requires a non-empty IArgs list
  // (REQUIRE_TRUE(!getIArguments()->empty())); shift=1 with no further axis
  // IArgs rolls the flattened array by 1 (rollFunctorLinear). roll.cpp's
  // read of input(0) before validating inputCount is reordered below.
  require(categoryRow({"roll", DATA_MOVEMENT, 0, MatmulExpansion::NONE, LayoutExpansion::ROLL})
              .iArgDefault("shift", 0, 1)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_matrix_band_part)
  // matrix_band_part.cpp reads numLower/numUpper as IArg(0)/IArg(1); -1 on
  // both sides means "keep everything" (an identity band).
  require(categoryRow({"matrix_band_part", DATA_MOVEMENT, 0, MatmulExpansion::NONE, LayoutExpansion::BAND_MASK})
              .iArgDefault("numLower", 0, -1)
              .iArgDefault("numUpper", 1, -1)
              .registerSpec(&err));
#endif

  // ── SHAPE structural rows needing a structural IArg default ──
#if NOT_EXCLUDED(OP_reshape)
  // reshape.cpp's shape fn (DECLARE_SHAPE_FN) reads block.getIArguments()
  // verbatim when block.width() == 1 (no second shape-tensor input). The
  // target is declared input-relative: a single -1 dim, which reshape.cpp
  // resolves against the input's own length (handleOptionalOrder :104-122
  // passes -1 through as the dynamic-shape flag, processReshapeArgs marks
  // pos=0, computeUnknownDimension :266-267 resolves shapeNew[0] = xLen).
  // A static {4, 64} target matched only the harness's default (ROWS, COLS)
  // sample by construction -- at the odd extents ([3, 37]) the length check
  // at reshape.cpp:400 rejected the row's own sample (111 vs 256), declining
  // the row at every dtype. With -1 the probe is a genuine non-trivial
  // flatten at every extent ([4,64]->[256], [3,37]->[111]); positive values
  // are never misread as the optional negative order sentinel
  // (handleOptionalOrder only inspects reshapeArgs[0] < 0), so no order
  // prefix is needed.
  require(categoryRow({"reshape", SHAPE, 0, MatmulExpansion::NONE, LayoutExpansion::RESHAPE})
              .iArgDefault("newShape", 0, -1)
              .layoutOrderSource(LayoutOrderSource::RESHAPE_ARGUMENTS)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_expand_dims)
  // expand_dims.cpp reads axis from IArg(0) when block.numI() > 0, else
  // unconditionally from INPUT_VARIABLE(1) (fixed below, a genuine shape-fn
  // UB finding independent of this recipe: with the table's 1-input default
  // and no IArgs, the old row read input(1) out of range). axis=0 inserts a
  // new leading dim, valid for any input rank.
  require(categoryRow({"expand_dims", SHAPE, 0, MatmulExpansion::NONE, LayoutExpansion::RESHAPE})
              .iArgDefault("axis", 0, 0)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_flatten)
  // flatten.cpp: CUSTOM_OP_IMPL(flatten, -1, 1, false, 0, 1) -- IArg(0) is a
  // framework-floored hard minimum (the 'c'/'f' order char, cast from int);
  // 99 = 'c'. Every input is concatenated in that order (layoutFlattenOrder).
  require(categoryRow({"flatten", SHAPE, 0, MatmulExpansion::NONE, LayoutExpansion::RESHAPE})
              .layoutFlattenOrder()
              .iArgDefault("order", 0, 99)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_flatten_2d)
  // flatten_2d.cpp: DECLARE_SHAPE_FN reads axis = INT_ARG(0) unconditionally,
  // with no numI() guard -- empty IArgs is an out-of-bounds vector read.
  // axis=1 on the harness's default rank-2 (ROWS, COLS) sample splits
  // exactly at the existing rank boundary (firstDim=ROWS, lastDim=COLS).
  require(categoryRow({"flatten_2d", SHAPE, 0, MatmulExpansion::NONE, LayoutExpansion::RESHAPE})
              .iArgDefault("axis", 0, 1)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reshape_no_copy)
  // reshape_no_copy.cpp (1-input form): with numI()==0 it throws "No shape
  // arguments provided" outright. All but the last IArg are target
  // dimensions; the last is a hard order marker, RESHAPE_NO_COPY_C_ORDER_
  // MARKER (-99) or _F_ORDER_MARKER (-102) -- NOT flatten's positive 99.
  // Like reshape above, the target is declared input-relative -- a single -1
  // dim (resolved against the input's length by the -1 inference path) --
  // with the order marker still LAST (the marker is read from the final
  // IArg, reshape_no_copy.cpp:102-118). A static {4, 64} target matched
  // only the default (ROWS, COLS) sample by construction and rejected the
  // row's own odd-extents sample (111 vs 256) at reshape's length check.
  require(categoryRow({"reshape_no_copy", SHAPE, 0, MatmulExpansion::NONE, LayoutExpansion::RESHAPE})
              .iArgDefault("newShape", 0, -1)
              .iArgDefault("order", 1, -99)
              .layoutOrderSource(LayoutOrderSource::RESHAPE_NO_COPY_MARKER)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reshapeas)
  // reshape_as.cpp:35-43: 2 real inputs (x, y); only requires
  // x->lengthOf()==y->lengthOf(), satisfied by the default extent-1
  // sample on both operands. The body traverses in y's own order
  // (writeReshapedElements(x, z, y->ordering())).
  require(categoryRow({"reshapeas", SHAPE, 2, MatmulExpansion::NONE, LayoutExpansion::RESHAPE})
              .layoutOrderSource(LayoutOrderSource::TEMPLATE_INPUT_ORDER)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_cast)
  // cast.cpp: castTargetType() REQUIRE_TRUEs exactly one target dtype across
  // IArgs/DArgs combined; with both empty it throws "expected one target
  // dtype in IArgs or DArgs". FLOAT32 (DataTypeUtils::fromInt ordinal 5,
  // array/DataType.h) is a valid cast target from every numeric/BOOL source
  // dtype isCastStorageType() allows, unlike bitcast's same-bit-width-coupled
  // target (see the bitcast comment below).
  require(categoryRow({"cast", CAST, 0})
              .iArgDefault("dtype", 0, 5)
              .registerSpec(&err));
#endif
  // generic/datatypes/to_<type>.cpp: output->assign(input) into the shape function's fixed output type, with
  // DECLARE_TYPES ANY -> that type and cast.cpp's own traits (UNARY_ELEMENTWISE | FULLY_WRITING | CAST). Each is
  // the cast row's program with the target taken from the output, so no dtype iArg is declared; admission is each
  // op's own DECLARE_TYPES (CANONICAL).
#if NOT_EXCLUDED(OP_to_double)
  require(categoryRow({"to_double", CAST, 0}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_to_float16)
  require(categoryRow({"to_float16", CAST, 0}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_to_float32)
  require(categoryRow({"to_float32", CAST, 0}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_to_int32)
  require(categoryRow({"to_int32", CAST, 0}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_to_int64)
  require(categoryRow({"to_int64", CAST, 0}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_to_uint32)
  require(categoryRow({"to_uint32", CAST, 0}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_to_uint64)
  require(categoryRow({"to_uint64", CAST, 0}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fill)
  // fill.cpp's shape fn reads shape::length(inputShape->at(0)) (input 0's
  // own ELEMENT COUNT) as the requested output RANK; a generic non-shape
  // sweep tensor overflows SD_MAX_RANK ("Rank is too high"). {4, 64} is a
  // real 2-element shape-descriptor tensor matching the harness's own
  // (ROWS, COLS) sample shape. Its BROADCAST data operand is the optional
  // value tensor at input 1; without it the value is tArg 0, iArg 0 or bArg 0.
  // fill.cpp:48,56-57,141: with no tArg/iArg/bArg scalar, block.width() must
  // be > 1 so INPUT_VARIABLE(1) supplies the fill value; inputs corrected
  // from 0 (category default 1) to 2 so layoutDataInput(1)'s operand exists.
  require(categoryRow({"fill", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::BROADCAST})
              .layoutDataInput(1)
              .literalIntInput(/*operandIndex*/ 0, {4, 64}, DataType::INT32, {2})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_range)
  // range.cpp's shape fn/impl check numInArrs = block.width() FIRST, before
  // IArgs/TArgs -- the harness always wires at least one real tensor operand
  // (KernelSpecLaneRowParityTest#runSupplyCase floors numInputs to 1), so a
  // TArg-only recipe is unreachable dead code: with numInArrs==1 the native
  // op reads INPUT_VARIABLE(0) as "limit" directly (start=0, delta=1
  // implied), ignoring any TArgs this row declares. Three literal-int
  // operands (start=0, limit=10, delta=1) drive the real 3-tensor-input path
  // instead, producing a well-formed 10-element [0..9] sequence.
  require(categoryRow({"range", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE,
                        IndexMovement{}, ConstantGenIotaKind::ARITHMETIC_SEQUENCE})
              .inputs(3)
              .literalIntInput(/*operandIndex*/ 0, {0}, DataType::INT32, {1})
              .literalIntInput(/*operandIndex*/ 1, {10}, DataType::INT32, {1})
              .literalIntInput(/*operandIndex*/ 2, {1}, DataType::INT32, {1})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_onehot)
  // onehot.cpp: depth = INT_ARG(1), REQUIRE_TRUE(depth > 0, ...) in both the
  // impl and the shape fn; with no IArgs it defaults to 0 and throws "depth
  // must be positive value". axis=-1 (default/innermost), depth=8.
  require(categoryRow({"onehot", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE,
                        IndexMovement{}, ConstantGenIotaKind::ONE_HOT})
              .iArgDefault("axis", 0, -1)
              .iArgDefault("depth", 1, 8)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_eye)
  // eye.cpp's shape fn branches on block.width(): width()==0 reads the IArgs as
  // the size params, width()>=1 reads EVERY element of EVERY wired 1D operand
  // (REQUIRE_TRUE(input->rankOf() == 1, ...)). Both calls resolve to this one
  // EYE row: describeEyeContract reads slot.iArgs when the call wires no
  // tensor (a SameDiff Eye(sd, rows, cols, dtype, batch) call), and the
  // operands' values otherwise; TriEyeZeroInputLaneParityTest holds the
  // zero-input call on the reference lane and every admitting lane. The
  // coverage sample is the operand form: a single literal 1D {4, 4} operand
  // (numRows, numCols), params={4,4}, no order marker so -99 is
  // auto-prepended, a well-formed square 4x4 identity.
  require(categoryRow({"eye", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE,
                        IndexMovement{}, ConstantGenIotaKind::EYE})
              .literalIntInput(/*operandIndex*/ 0, {4, 4}, DataType::INT32, {2})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_tri)
  {
    // tri.cpp: a [rows, cols] output (INT_ARG(0), INT_ARG(1) defaulting to rows) of type D_ARG(0) (default FLOAT32),
    // and no tensor input. The op nullifies its output, then fillAsTriangular(1., k, k, out, 'l') with includeEdges
    // writes T(1) wherever row + k >= col (k = INT_ARG(2), default 0; CPU NDArray.cpp and CUDA NDArray_triangular.cu
    // compare in LongType). So out[r][c] = c <= r + k ? T(1) : T(0).
    // A zero-input row: output 0's dtype keys each variant (signaturesOverlap) and is the body's value storage
    // (admitKernelExpr). The coordinates and k compare in INT64 (setNodePolicy), so a k past int32 is exact; 1 and 0
    // are exact in every type DECLARE_TYPES(tri) admits (ALL_FLOATS, ALL_INTS), each one covered below.
    KernelTypeSignature floating;
    floating.output = KDT_FLOAT_TYPES;
    floating.outputRule = KernelOutputRule::ANY_IN_MASK;
    floating.compute = KernelComputeType::NATIVE_FLOAT;
    floating.bodyDescribes = true;
    KernelTypeSignature integral;
    integral.output = KDT_INTEGER_TYPES;
    integral.outputRule = KernelOutputRule::ANY_IN_MASK;
    integral.compute = KernelComputeType::INTEGRAL;
    integral.bodyDescribes = true;
    require(KernelSpecBuilder("tri")
                .category(CONSTANT_GENERATION)
                // DECLARE_TYPES(tri)'s addTraits() includes both.
                .traits(ops::OP_TRAIT_CONSTANT_GENERATION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                .inputs(0)
                .signature(floating)
                .signature(integral)
                // The sample's size and diagonal; native has no default rows, cols defaults to rows, k to 0.
                .iArgDefault("rows", 0, 4)
                .iArgDefault("cols", 1, 5)
                .iArgDefault("diag", 2, 0)
                // D_ARG(0) is the output type, so the sample binds the census dtype there.
                .sampleDTypeArguments(1)
                .notes("tri: ones at and below diagonal k of a [rows, cols] matrix, zeros elsewhere")
                .body([](ExprGraph& g) {
                  const auto int64 = [&g](Expr e) {
                    g.setNodePolicy(e, DataType::INT64, false);
                    return e;
                  };
                  const Expr row = int64(g.outputCoord(-2));
                  const Expr col = int64(g.outputCoord(-1));
                  const Expr k = int64(g.argParam(ExprArgSource::IARG, 2));
                  const Expr filled = int64(g.binary(ExprOp::CMP_LE, col, int64(g.binary(ExprOp::ADD, row, k))));
                  return select(filled, g.c(1.0), g.c(0.0));
                })
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_lin_space)
  // lin_space.cpp checks nInputs = block.width() FIRST in both its bInputs
  // gate and its start/step/num reads -- the harness's forced floor of at
  // least one real tensor operand makes a TArg/IArg-only recipe unreachable:
  // with nInputs==1 the shape fn's "steps = INPUT_VARIABLE(2)->e<LongType>(0)"
  // read is out of bounds (only operand 0 would exist). Three literal-int
  // operands (start=0, end=9, num=10) drive the real 3-tensor-input path
  // instead; nInputs>=2 makes endSpecified true, so operand 1 is read as the
  // end value (not a raw step), giving step=(9-0)/(10-1)=1 and a well-formed
  // [0..9] sequence.
  // lin_space.cpp:78,81: DECLARE_TYPES accepts ALL_FLOATS/ALL_INTS at input 0
  // and output 0 -- no BOOL; narrowed from categoryRow()'s KDT_COMMON_TYPES
  // default.
  require(categoryRow({"lin_space", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE,
                        IndexMovement{}, ConstantGenIotaKind::LINSPACE_LERP})
              .inputs(3)
              .literalIntInput(/*operandIndex*/ 0, {0}, DataType::INT32, {1})
              .literalIntInput(/*operandIndex*/ 1, {9}, DataType::INT32, {1})
              .literalIntInput(/*operandIndex*/ 2, {10}, DataType::INT32, {1})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_sequence_mask)
  // With no explicit maximum, the native shape function infers width from
  // the lengths. Frozen lengths provide width four; DArg(0) binds the swept
  // output dtype instead of probing the native BOOL default in every cell.
  require(categoryRow({"sequence_mask", CONSTANT_GENERATION, 0, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::IOTA, SourceCoordKind::AFFINE,
                        IndexMovement{}, ConstantGenIotaKind::SEQUENCE_MASK})
              .literalIntInput(/*operandIndex*/ 0, {1, 2, 3, 4}, DataType::INT32, {4})
              .sampleDTypeArguments(1)
              .registerSpec(&err));
#endif
  // bitcast is registered with the SHAPE rows above (OP_bitcast): its
  // iArgDefault newType=INT8 is safe for every swept source dtype, because
  // bitcast.cpp's last-dimension REQUIRE_TRUE (:42, :87) only applies when
  // inputSize < outputSize, and no lane dtype is narrower than one byte.

  // mamba2_ssm and gated_delta_rule: FUSED_LLM rows whose math is a shared
  // sequential per-(batch,head) state recurrence (RecurrentScanContract.h),
  // not a per-op row entry in the table above -- their RecurrentScanExpansion
  // is the only thing distinguishing them, decoded once by
  // recurrentScanProgramOf, never by an op-name check in a lane.
#if NOT_EXCLUDED(OP_mamba2_ssm)
  // CUSTOM_OP_IMPL(mamba2_ssm, 5, 2, true, 0, 3) (generic/nn/mamba2_ssm.cpp)
  // needs 5 inputs x[B,L,H*P], A[H], B[B,L,N], C[B,L,N], dt[B,L,H], plus 3
  // iArgs H,P,N (A->sizeAt(0)==H and x->sizeAt(2)==H*P are enforced by the
  // "A[0] must equal num_heads" and "x[2] must equal H*P" REQUIRE_TRUEs of
  // that CUSTOM_OP_IMPL). H=2,P=3,N=4 below keeps D=H*P=6 consistent.
  // helpers/cpu/mamba2_ssm.cpp dispatches SD_FLOAT_TYPES; DECLARE_TYPES(mamba2_ssm)
  // reaches it from FP8 through WIDEN_COMPUTE (ADR-0166), so the derived mask
  // (kernelCoverageNativeDtypeMask) holds the floats plus FP8.
  require(KernelSpecBuilder("mamba2_ssm")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(5)
              .iArgDefault("numHeads", 0, 2)
              .iArgDefault("headDim", 1, 3)
              .iArgDefault("stateDim", 2, 4)
              .sampleInputShapes({{1, 2, 6}, {2}, {1, 2, 4}, {1, 2, 4}, {1, 2, 2}})
              // The decay exp(A * dt) is sd_exp, clamped to [-88, 88] (helpers/cpu/mamba2_ssm.cpp):
              // A = {88.5, -100} against dt = {1, 2, 0.5, 1.5} puts A * dt at 88.5 (past +88), 44.25,
              // -200 and -150 (past -88) in the one reference sample.
              .operandEdges(1, {edgeAt(88.5), edgeAt(-100.0), edgeAt(1.0), edgeAt(-1.0), edgeAt(0.25), edgeAt(50.0)},
                            everyFloatingStorage())
              .operandEdges(4, {edgeAt(1.0), edgeAt(2.0), edgeAt(0.5), edgeAt(1.5)}, everyFloatingStorage())
              .recurrentScanExpansion(RecurrentScanExpansion::MAMBA2_SSM)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gated_delta_rule)
  // CUSTOM_OP_IMPL(gated_delta_rule, 5, 2, ...) (generic/nn/gated_delta_rule.cpp)
  // needs the 5 mandatory inputs Q[B,L,H_qk,D_k], K (isSameShape(Q)),
  // V[B,L,H_v,D_v] (H_v % H_qk == 0), beta/gate[B,L,H_v]. stateIn/actualLen/
  // commitFlag are optional (classified by rank in that op's loop over the
  // inputs after the 5 mandatory ones: a rank-0 input is actualLen, any other
  // rank is stateIn, and iArg 0 == 1 makes the LAST input the commit flag);
  // the base sample omits them. H_qk=H_v=2 below keeps the head-grouping
  // REQUIRE_TRUE ("V [B,L,H_v,D_v] needs H_v % H_qk == 0") satisfied with the
  // simplest 1:1 grouping.
  // ADR-0194 6f: the calls with the optional operands, in the call's order (native resolves them by rank, as
  // causal_conv1d's below): the INT64 actualLen scalar alone (1, shorter than L = 2, so the gate holds the second
  // step), and stateIn [B, H_v, D_k, D_v] with actualLen 2 (the decode call's shape). actualLen is what adds the
  // RECURRENT_SCAN gate graphs (ScanTemplates.h recurrentScanGraphUses: live, advance), computed in INT64
  // (CarriedStageHooks.h positionDomain); without these sets the census never asked a lane for them.
  // The data tensors dispatch SD_FLOAT_TYPES (helpers/{cpu,cuda}/
  // gated_delta_rule.*) and outputs are ALL_FLOATS; FP8 operands reach them
  // through DECLARE_TYPES' WIDEN_COMPUTE legalization (ADR-0166), so the
  // derived mask (kernelCoverageNativeDtypeMask) holds the floats plus FP8.
  require(KernelSpecBuilder("gated_delta_rule")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(5)
              .sampleInputShapes({{1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 4}, {1, 2, 2}, {1, 2, 2}})
              .alternativeSampleCall({{1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 4}, {1, 2, 2}, {1, 2, 2}, {}}, {}, {},
                                     {LiteralIntInputSpec{5, {1}, DataType::INT64}})
              .alternativeSampleCall({{1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 4}, {1, 2, 2}, {1, 2, 2}, {1, 2, 3, 4}, {}},
                                     {}, {}, {LiteralIntInputSpec{6, {2}, DataType::INT64}})
              .recurrentScanExpansion(RecurrentScanExpansion::GATED_DELTA_RULE)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gated_delta_rule_with_prefix)
  // CUSTOM_OP_IMPL(gated_delta_rule_with_prefix, 5, 3, ...) (generic/nn/
  // gated_delta_rule.cpp) shares gated_delta_rule's 5 mandatory inputs but
  // additionally REQUIREs a 6th input that is a rank-0 INT64 actualLen scalar
  // (its input loop classifies by rank exactly as gated_delta_rule's does: a
  // rank!=0 6th input is classified as stateIn instead, leaving actualLen null
  // and failing the "an INT64 actualLen scalar input is required"
  // REQUIRE_TRUE). The literal
  // carries no shape of its own, so it takes its rank-0 sample shape: the
  // INT64 actualLen 2, the full sample sequence.
  require(KernelSpecBuilder("gated_delta_rule_with_prefix")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(6)
              .sampleInputShapes({{1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 4}, {1, 2, 2}, {1, 2, 2}, {}})
              .literalIntInput(5, {2}, DataType::INT64)
              .recurrentScanExpansion(RecurrentScanExpansion::GATED_DELTA_RULE_WITH_PREFIX)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rwkv_wkv6)
  // Native (helpers/cpu/rwkv_wkv.cpp, helpers/cuda/rwkv_wkv.cu) dispatches
  // via BUILD_SINGLE_SELECTOR(..., SD_FLOAT_TYPES) -- no int/bool storage; the
  // row's dtypes are derived from native (kernelCoverageNativeDtypeMask).
  // CUSTOM_OP_IMPL(rwkv_wkv6, 6, 2, ...) (generic/nn/rwkv_ops.cpp) needs
  // k[B,T,H,S] plus v/r/td matching k's shape (isSameShape), tf[H,S], and
  // state[B,H,S,S].
  require(KernelSpecBuilder("rwkv_wkv6")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(6)
              .sampleInputShapes({{1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 3}, {2, 3}, {1, 2, 2, 3}, {1, 2, 3, 3}})
              .recurrentScanExpansion(RecurrentScanExpansion::RWKV_WKV6)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rwkv_wkv7)
  // CUSTOM_OP_IMPL(rwkv_wkv7, 7, 2, ...) (generic/nn/rwkv_ops.cpp) needs
  // r[B,T,H,S] plus w/k/v/a/b all matching r's shape (isSameShape) and
  // state[B,H,S,S].
  require(KernelSpecBuilder("rwkv_wkv7")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(7)
              .sampleInputShapes({{1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 3}, {1, 2, 2, 3},
                                  {1, 2, 2, 3}, {1, 2, 3, 3}})
              .recurrentScanExpansion(RecurrentScanExpansion::RWKV_WKV7)
              .registerSpec(&err));
#endif

  // gru/lstmLayer/sru (ADR-0148): FUSED_LLM rows whose per-step update is a
  // GEMM against a dense recurrent weight matrix, not the linear/outer-
  // product RecurrentScanContract update above -- DenseRecurrenceContract.h
  // is the sibling contract for this shape of recurrence. DenseRecurrenceExpansion
  // is the only thing distinguishing the three, decoded once by
  // describeDenseRecurrenceContract, never by an op-name check in a lane.
  // All three admit any input dtype and produce a floating output (their
  // DECLARE_TYPES: setAllowedInputTypes(ANY), setAllowedOutputTypes({ALL_FLOATS}))
  // and run the recurrence in one floating type -- helpers::valueInputJoinType in gru.cpp,
  // helpers::ValueInputStage in sru.cpp, the OpDescriptor value-input
  // conversion (lstmLayerValueInputs) in lstmLayer.cpp -- hence
  // KDT_FLOAT_TYPES, matching every recurrent-scan row above.
#if NOT_EXCLUDED(OP_lstmLayer)
  // CUSTOM_OP_IMPL(lstmLayer, 3, 1, false, 1, 5) (generic/nn/recurrent/
  // lstmLayer.cpp) reads dataFormat/directionMode/gateAct/cellAct/outAct as
  // INT_ARG(0..4) and cellClip as T_ARG(0) first -- those 5 iArgs and 1 tArg
  // ARE expressible via iArgDefault/scalar and are declared below (gateAct=2
  // sigmoid, cellAct=outAct=0 tanh keeps gateActHasAlpha/Beta etc. all false,
  // so that op body's legacyNumT stays 1 and no extra TArgs are needed).
  // It then REQUIREs block.numB() >= 8 and reads hasBiases, hasSeqLen,
  // hasInitH, hasInitC, hasPH, retFullSeq, retLastH, retLastC as B_ARG(0..7):
  // the sample's x, Wx and Wr
  // alone (no bias, sequence lengths, initial states or peepholes) return
  // the full output sequence.
  require(KernelSpecBuilder("lstmLayer")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(3)
              .iArgDefault("dataFormat", 0, 0)
              .iArgDefault("directionMode", 1, 0)
              .iArgDefault("gateAct", 2, 2)
              .iArgDefault("cellAct", 3, 0)
              .iArgDefault("outAct", 4, 0)
              .sampleTArgs({0.0})
              .sampleBArgs({false, false, false, false, false, true, false, false})
              .sampleInputShapes({{3, 2, 4}, {4, 20}, {5, 20}})
              // ADR-0194 6f: the calls with biases [4*nOut], and with biases and the initial states hI / cI [bS, nOut],
              // each operand present only under its BArg (CUSTOM_OP_IMPL(lstmLayer) in generic/nn/recurrent/lstmLayer.cpp).
              .alternativeSampleCall({{3, 2, 4}, {4, 20}, {5, 20}, {20}}, {},
                                     {true, false, false, false, false, true, false, false})
              .alternativeSampleCall({{3, 2, 4}, {4, 20}, {5, 20}, {20}, {2, 5}, {2, 5}}, {},
                                     {true, false, true, true, false, true, false, false})
              .denseRecurrenceExpansion(DenseRecurrenceExpansion::LSTM_LAYER)
              .variadicArityRule(VariadicArityRule::LSTM_LAYER)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gru)
  // CUSTOM_OP_IMPL(gru, 5, 1, false, 0, 0) (generic/nn/recurrent/gru.cpp)
  // needs x[time,bS,nIn] rank 3, hI[bS,nOut] rank 2, Wx[nIn,3*nOut],
  // Wh[nOut,3*nOut], b[3*nOut]. validGruParameters(block) (same file) returns
  // true when numI()==0 && numT()==0, so leaving iArgs/tArgs undeclared (the
  // builder default) is itself valid -- no iArgDefault/scalar needed.
  require(KernelSpecBuilder("gru")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(5)
              .sampleInputShapes({{3, 2, 4}, {2, 5}, {4, 15}, {5, 15}, {15}})
              // ADR-0194 6e: the call with its recurrent cell bias bRc [nOut] at input 5 (CUSTOM_OP_IMPL(gru) in generic/nn/recurrent/gru.cpp).
              .alternativeSampleInputShapes({{3, 2, 4}, {2, 5}, {4, 15}, {5, 15}, {15}, {5}})
              .denseRecurrenceExpansion(DenseRecurrenceExpansion::GRU)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gruCell)
  // CUSTOM_OP_IMPL(gruCell, 6, 4, false, 0, 0) (generic/nn/recurrent/gruCell.cpp):
  // one time step, no iArgs/tArgs/bArgs. DenseRecurrenceExpansion::GRU is the
  // time-looped rank-3 expansion, so the single-step cell states its math as the
  // D2 composite kGruCellGraph (RowGraph.cpp) with four real outputs r, u, c, h.
  require(categoryRow({"gruCell", KernelCategory::FUSED_LLM, 6})
              .sampleInputShapes({{2, 4}, {2, 5}, {9, 10}, {9, 5}, {10}, {5}})
              .composite(&kGruCellGraph)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_sruCell)
  // CUSTOM_OP_IMPL(sruCell, 4, 2, false, 0, 0) (generic/nn/recurrent/sruCell.cpp):
  // one time step, no iArgs/tArgs/bArgs. The single-step cell states its math as
  // the composite kSruCellGraph (RowGraph.cpp); DenseRecurrenceExpansion::SRU is
  // the time-looped sru row below.
  require(categoryRow({"sruCell", KernelCategory::FUSED_LLM, 4})
              .sampleInputShapes({{2, 4}, {2, 4}, {4, 12}, {8}})
              .composite(&kSruCellGraph)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_sru)
  // CUSTOM_OP_IMPL(sru, 4, 2, false, 0, 0) (generic/nn/recurrent/sru.cpp)
  // needs x[bS,inSize,time], w[3*inSize,inSize], b[2*inSize], c0[bS,inSize].
  require(KernelSpecBuilder("sru")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(4)
              .sampleInputShapes({{2, 4, 3}, {12, 4}, {8}, {2, 4}})
              .denseRecurrenceExpansion(DenseRecurrenceExpansion::SRU)
              .registerSpec(&err));
#endif
  // Elman rnn (ADR-0159 Section 3b, Elman RNN scope): static_rnn / dynamic_rnn, one tanh cell
  // h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]) (helpers/impl/rnn.cpp), decoded by
  // DenseRecurrenceContract.cpp's describeElmanRnn through RecurrentLayerContract.h's
  // decodeElmanRnnContract. Optional h0[bS,nU] / maxTimeStep[bS] follow b; the samples bind
  // neither. Two outputs: h (whole sequence) and hFinal.
#if NOT_EXCLUDED(OP_static_rnn)
  // CUSTOM_OP_IMPL(static_rnn, 4, 2, false, 0, 0) (generic/nn/recurrent/staticRNN.cpp):
  // x[time,bS,nIn] rank 3, Wx[nIn,nU], Wh[nU,nU], b[2*nU].
  require(KernelSpecBuilder("static_rnn")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(4)
              .sampleInputShapes({{3, 2, 4}, {4, 5}, {5, 5}, {10}})
              .denseRecurrenceExpansion(DenseRecurrenceExpansion::ELMAN_RNN)
              .elmanRnnKind(ElmanRnnKind::STATIC_RNN)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_dynamic_rnn)
  // CUSTOM_OP_IMPL(dynamic_rnn, 4, 2, false, 0, 0) (generic/nn/recurrent/dynamicRNN.cpp):
  // IArg 0 timeMajor (absent or 0: x[bS,time,nIn]; nonzero: x[time,bS,nIn]), Wx[nIn,nU],
  // Wh[nU,nU], b[2*nU].
  require(KernelSpecBuilder("dynamic_rnn")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .inputs(4)
              .iArgDefault("timeMajor", 0, 0)
              .sampleInputShapes({{2, 3, 4}, {4, 5}, {5, 5}, {10}})
              .denseRecurrenceExpansion(DenseRecurrenceExpansion::ELMAN_RNN)
              .elmanRnnKind(ElmanRnnKind::DYNAMIC_RNN)
              .registerSpec(&err));
#endif

  // token_sample: a DATA_MOVEMENT row whose math (temperature + top-k + top-p
  // multinomial sampling, or a greedy argmax) is control flow, not a per-op
  // row entry in the table above -- its TokenSamplerExpansion is the only
  // thing distinguishing it, decoded once by TokenSamplerContract.cpp, never
  // by an op-name check in a lane.
#if NOT_EXCLUDED(OP_token_sample)
  // DECLARE_TYPES(token_sample) (generic/nn/token_sample.cpp): input 0 (logits)
  // is ALL_FLOATS, input 1 (mask) is INT32, output is INT64 -- KDT_FLOAT_TYPES
  // is this row's own storage dtype set, not KDT_COMMON_TYPES (which would wrongly
  // admit integer/bool storage this op never instantiates).
  require(KernelSpecBuilder("token_sample")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
              .tokenSamplerExpansion(TokenSamplerExpansion::TOKEN_SAMPLE)
              .registerSpec(&err));
#endif

  // token_sample_probabilities (ADR-0188): the same DATA_MOVEMENT sampler family, its
  // TokenSamplerExpansion the only distinguishing bit. The row's program is
  // emitTokenSampleProbabilitiesProgram (the token_sample phases, extracted once, ending in a
  // per-column store of kept * weight / mass into the [rows, vocab] FLOAT32 output); the op
  // declares OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING and NO STATEFUL (no draw, no
  // generator read).
#if NOT_EXCLUDED(OP_token_sample_probabilities)
  // DECLARE_TYPES(token_sample_probabilities): input 0 (logits) ALL_FLOATS, input 1 (mask)
  // INT32, output FLOAT32 -- KDT_FLOAT_TYPES storage, like token_sample's row.
  require(KernelSpecBuilder("token_sample_probabilities")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
              .tokenSamplerExpansion(TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES)
              .registerSpec(&err));
#endif
  // probability_row_sample + speculative_verify (ADR-0188 decision 3): the two
  // stored-rows readers. Their programs are emitProbabilityRowSampleProgram /
  // emitSpeculativeVerifyProgram over the caller's STORED probability rows --
  // no temperature, no top-k, no nucleus, no stage, no policy tail; the
  // uniforms come from the ROOT_SEED IArg the dispatcher wires as the live
  // STEP_SEED operand (never a generator lease). The ops declare
  // OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING and NO STATEFUL.
#if NOT_EXCLUDED(OP_probability_row_sample)
  // DECLARE_TYPES(probability_row_sample): input 0 (the stored rows)
  // ALL_FLOATS, output [rows] INT64 -- KernelSpecBuilder's 1-input default is
  // the row's own arity. IArgs [rootSeed, firstRow] (probability_row_sample.cpp
  // REQUIREs both: rootSeed > 0, firstRow >= 0): the coverage probe builds its
  // slot's IArgs only from iArgDefaults (buildKernelCoverageProbeSlot), so without
  // them every lane's probe call was one native and the contract both reject. The
  // seed is the project's documented sampler-stage seed (xtc_filter's row).
  require(KernelSpecBuilder("probability_row_sample")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
              .tokenSamplerExpansion(TokenSamplerExpansion::PROBABILITY_ROW_SAMPLE)
              .iArgDefault("rootSeed", 0, 123)
              .iArgDefault("firstRow", 1, 0)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_speculative_verify)
  // DECLARE_TYPES(speculative_verify): input 0 float rows, input 1 float rows
  // (three-input form) or the integer draft ids (two-input form; any type
  // speculativeDraftIdsTypeAdmitted admits, sampled here at INT64), input 2 the
  // three-input form's ids; outputs [1, K+1] INT64 tokens + [1] INT64 accepted. The deterministic
  // two-input form's ids ride input 1 -- INT64, never ALL_FLOATS, so it gets
  // its own literal sample (the sampling_penalties ids precedent). The
  // stochastic three-input form is a real call shape the coverage probe does
  // not sample; the contract decode validates it per call. The sample is K = 1:
  // targetProbs [1, K+1, vocab] = [1, 2, 10] (the shape function REQUIREs rank 3)
  // holding two normalized rows, so the accept test and the bonus draw run on
  // real mass, and the one draft id the literal above holds. Its ADR-0194
  // extent set (section 6h) is K = 4 over vocab 4: the same twenty values as
  // [1, 5, 4] with four draft ids of its own, so every lane's K = 4 cell rides
  // the census beside the K = 1 one and the whole-space program's structure is
  // compared across both (WHOLE_PROGRAM_STRUCTURE). IArgs [rootSeed,
  // rowBase]: native REQUIREs rootSeed > 0 (the documented sampler-stage seed,
  // as xtc_filter's row) and rowBase is native's own default.
  LiteralIntInputSpec speculativeVerifyK4Ids;
  speculativeVerifyK4Ids.operandIndex = 1;
  speculativeVerifyK4Ids.values = {0, 3, 2, 1};
  speculativeVerifyK4Ids.dtype = DataType::INT64;
  speculativeVerifyK4Ids.shape = {4};
  require(KernelSpecBuilder("speculative_verify")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
              .inputs(2)
              .sampleInputShapes({{1, 2, 10}})
              .sampleInputValues({{0.25, 0.05, 0.1, 0.2, 0.1, 0.05, 0.05, 0.1, 0.05, 0.05,
                                   0.3, 0.05, 0.15, 0.1, 0.05, 0.05, 0.1, 0.05, 0.1, 0.05}})
              .literalIntInput(1, {0}, DataType::INT64, {1})
              .alternativeSampleCall({{1, 5, 4}, {4}}, {}, {}, {speculativeVerifyK4Ids})
              .iArgDefault("rootSeed", 0, 123)
              .iArgDefault("rowBase", 1, sd::ops::helpers::kSpeculativeVerifyRowBase)
              .tokenSamplerExpansion(TokenSamplerExpansion::SPECULATIVE_VERIFY)
              .registerSpec(&err));
#endif
  // The token-filter rows (TokenFilterContract.h): row programs over the last
  // sequence position (history counts, row max/entropy, a gate draw) that every
  // lane emits from the one emitTokenFilterProgram. Input 0 and the output are
  // ALL_FLOATS (generic/nn/sampling_penalties.cpp's DECLARE_TYPES); ids and the
  // mask are operands, not storage.
#if NOT_EXCLUDED(OP_sampling_penalties)
  require(KernelSpecBuilder("sampling_penalties")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
              // sampling_penalties.cpp: 2 required inputs (logits, ids), + one
              // optional tokenMask. KernelSpecBuilder's own default (1 input,
              // matching every other token-sampler row below) under-counts
              // this row by one, so describeTokenFilterContractFromShapes's
              // "numInputs != required(2) && numInputs != required+1(3)" ABI
              // check declined the coverage probe's 1-input sample on every
              // lane (TokenSamplerContract.cpp) -- the probe was invalid, not
              // the contract. ids is INT32/INT64 (TokenSamplerContract.cpp's
              // historyType check), never ALL_FLOATS, so it needs its own
              // literal sample independent of this row's float dtype sweep.
              .inputs(2)
              .literalIntInput(1, {0}, DataType::INT32, {1})
              .tokenSamplerExpansion(TokenSamplerExpansion::PENALTIES)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_typical_p_filter)
  // typical_p_filter declares 1 TArg (generic/nn/sampling_penalties.cpp:165's
  // CUSTOM_OP_IMPL(..., 1, 0) and its own doc comment: "Float args: 0: typicalP
  // (1.0 = off)"), which tokenSamplerExpansion() alone never supplies to
  // classifyKernelBuildCoverage()'s suppliedTArgs count -- sampleTArgs() is the
  // general mechanism KernelSpecBuilder already carries for this. 0.95 is not
  // invented: it is the project's own documented sampler-stage example value
  // (tools/mobile/README.md:107, sampler.1.typicalP=0.95), and it sits inside
  // the op's own documented enabling range (0,1), unlike the op's 1.0 (=no-op)
  // fallback default.
  require(KernelSpecBuilder("typical_p_filter")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
              .tokenSamplerExpansion(TokenSamplerExpansion::TYPICAL_P)
              .sampleTArgs({0.95})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_xtc_filter)
  // xtc_filter declares 2 TArgs and 1 IArg (generic/nn/sampling_penalties.cpp:206's
  // CUSTOM_OP_IMPL(..., 2, 1) and its own doc comment: "Float args: 0:
  // xtcProbability (0.0 = off), 1: xtcThreshold (must be < 0.5); Int args: 0:
  // seed"). Same gap as typical_p_filter: tokenSamplerExpansion() alone never
  // feeds classifyKernelBuildCoverage()'s suppliedTArgs/suppliedIArgs counts.
  // All three values are the project's own documented sampler-stage example
  // (tools/mobile/README.md:108-110: sampler.1.xtcProbability=0.5,
  // sampler.1.xtcThreshold=0.1, sampler.1.seed=123), not invented; xtcThreshold
  // also matches the op's own T_ARG(1) fallback default exactly (0.1).
  require(KernelSpecBuilder("xtc_filter")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT))
              .tokenSamplerExpansion(TokenSamplerExpansion::XTC)
              .sampleTArgs({0.5, 0.1})
              .iArgDefault("seed", 0, 123)
              .registerSpec(&err));
#endif

  // ── LEGACY_RANDOM (RANDOM_OPS, loops/legacy_ops.h) ──
  // Every legacy random opNumber whose native functor draws from a
  // RandomGenerationContract builder family gets a row here, keyed by
  // (LEGACY_RANDOM, opNum) so Vulkan's RANDOM_GENERIC dispatch reads the kind
  // through kernelspec::metaConstantGenRngKind(slot) instead of switching on
  // the opNumber itself (ADR-0141). Linspace (opNum 4), RANDOM_OPS' one
  // non-RNG member, registers separately below with its own CONSTANT_GENERATION/
  // IOTA row instead of this function's RNG wiring.
  // RandomGenerationContract.cpp:176 (UniformDistribution): requiredInputs=0,
  // readsX=false, readsY=false, so the ABI check at :732-733 requires count ==
  // 0 tensor operands exactly -- legacyRow() (KernelSpecOpTable.cpp) never calls
  // .inputs(), so the row kept KernelSpecBuilder's own numInputs=1 default and
  // failed "random schedule operand ABI mismatch". extraArguments=2 (min, max)
  // with parametersMayComeFromTensors unset (false) also requires 2 declared
  // TArgs (:747-749) -- sampleTArgs, not .scalar(), since this category row
  // has no body (KernelSpec.cpp:1065-1066).
  require(legacyRandomRow("UniformDistribution", random::UniformDistribution, ConstantGenRngKind::UNIFORM)
              .inputs(0)
              .sampleTArgs({0.0, 1.0})
              .registerSpec(&err));
  // RandomGenerationContract.cpp:177-178 (DropOut) sets extraArguments=1
  // (keepProb); 0 declared TArgs fails the "random schedule scalar argument
  // missing" gate (RandomGenerationContract.cpp:747-749).
  require(legacyRandomRow("DropOut", random::DropOut, ConstantGenRngKind::DROPOUT)
              .sampleTArgs({0.5})
              .registerSpec(&err));
  // RandomGenerationContract.cpp:180 (ProbablisticMerge): requiredInputs=2,
  // readsX=true, readsY=true (same ABI shape as Choice -- count must be exactly
  // 2), plus extraArguments=1 with parametersMayComeFromTensors unset (false),
  // so it independently needs .inputs(2) for the ABI check at :732-733 AND one
  // declared TArg for the scalar-missing check at :747-749 -- as a
  // category row with no body, this is sampleTArgs (KernelSpec.cpp:1065-1066
  // rejects .scalar() on a bodyless row), not .scalar().
  require(legacyRandomRow("ProbablisticMerge", random::ProbablisticMerge,
                          ConstantGenRngKind::PROBABLISTIC_MERGE)
              .inputs(2)
              .sampleTArgs({0.5})
              .registerSpec(&err));
  // RandomGenerationContract.cpp:182 (Choice): requiredInputs=2, readsX=true,
  // readsY=true, so the ABI check at :732-733 requires count == exactly 2
  // tensor operands -- the row's unset .inputs() (builder default 1) failed
  // "random schedule operand ABI mismatch". extraArguments=0, so no scalar is
  // needed once the operand count is correct.
  require(legacyRandomRow("Choice", random::Choice, ConstantGenRngKind::CHOICE)
              .inputs(2)
              .registerSpec(&err));
  // DropOutInverted scales by 1/keepProb after the same keep-mask draw as
  // DropOut; it shares DROPOUT because ConstantGenRngKind has no separate
  // "inverted" value -- the inversion is native post-processing, not a
  // different Contract builder family.
  // Same extraArguments=1 keepProb gate as DropOut above (both map to
  // ConstantGenRngKind::DROPOUT, RandomGenerationContract.cpp:177-178).
  require(legacyRandomRow("DropOutInverted", random::DropOutInverted, ConstantGenRngKind::DROPOUT)
              .sampleTArgs({0.5})
              .registerSpec(&err));
  // RandomGenerationContract.cpp:183-187 sets extraArguments=2 (mean,
  // stddev) for GAUSSIAN; GAUSSIAN's stddev is also read unconditionally
  // regardless of tensor coverage (RandomGenerationContract.cpp:742).
  // GaussianDistribution's single operand is a pure shape vector
  // (LegacyRandomOp.cpp's validateAndExecute_ REQUIREs input == nullptr ||
  // input->isVector(), never real mean/stddev data), the same as
  // UniformDistribution above -- .inputs(0) stops the coverage probe's
  // default numInputs=1 from wiring it as the paired "mean" tensor
  // describeRandomGenerationSchedule's count>0 branch expects, which produced
  // "random mean extent differs from output" for every probed dtype.
  require(legacyRandomRow("GaussianDistribution", random::GaussianDistribution, ConstantGenRngKind::GAUSSIAN)
              .inputs(0)
              .sampleTArgs({0.0, 1.0})
              .registerSpec(&err));
  // Non-floating storage is drawn in a floating compute type and converted
  // on store (RandomStageHooks.cpp's randomFamilyComputeType), matching
  // native's execRandom (NativeOpExecutioner_random.cpp), which only ever
  // instantiates SD_FLOAT_TYPES -- so legacyRow()'s KDT_COMMON_TYPES default
  // is correct here now; no narrowing to KDT_FLOAT_TYPES is needed. Same
  // single-shape-vector-operand arity issue as GaussianDistribution above:
  // .inputs(0) stops the probe from misreading operand 0 as Bernoulli's
  // probability data tensor (describeRandomGenerationMap's dataInputs
  // branch). With dataInputs forced to 0, BERNOULLI's MAP case
  // (RandomGenerationContract.cpp's describeRandomGenerationMap switch) reads
  // the no-x overload and always calls argument(0) -- random_ops.h's
  // BernoulliDistribution::op(idx, length, helper, extraParams): "extraParams[0]
  // >= helper->relativeT<T>(idx)". Without a declared TArg here, scalarArguments
  // is 0 and that argument(0) call indexes past it ("random scalar argument
  // missing"); sampleTArgs supplies the probability the no-x overload actually
  // reads, the same way GaussianDistribution/LogNormalDistribution/
  // TruncatedNormalDistribution/ExponentialDistribution above declare theirs.
  require(legacyRandomRow("BernoulliDistribution", random::BernoulliDistribution, ConstantGenRngKind::BERNOULLI)
              .inputs(0)
              .sampleTArgs({0.5})
              .registerSpec(&err));
  // RandomGenerationContract.cpp:186-187 sets extraArguments=2 (trials,
  // probability) for BINOMIAL; probability is read unconditionally when
  // !probabilityPerElement (RandomGenerationContract.cpp:742).
  // Same single-shape-vector-operand arity issue as GaussianDistribution
  // above: LegacyRandomOp.cpp's validateAndExecute_ REQUIREs input 0 absent
  // or a pure shape vector and draws with the scalar (trials, prob) only
  // (RandomLauncher::fillBinomial), and its shape function reads a floating
  // input 0's own shape and an integer one's VALUES as the shape. The default
  // numInputs=1 wired a [4,64] data tensor there: "the legacy op's shape
  // function sizes output 0 at 256 elements, the row sample at 1" (floating)
  // and "Rank is too high: 256" (integer).
  require(legacyRandomRow("BinomialDistribution", random::BinomialDistribution, ConstantGenRngKind::BINOMIAL)
              .inputs(0)
              .sampleTArgs({10.0, 0.5})
              .registerSpec(&err));
  require(legacyRandomRow("BinomialDistributionEx", random::BinomialDistributionEx, ConstantGenRngKind::BINOMIAL)
              .inputs(0)
              .sampleTArgs({10.0, 0.5})
              .registerSpec(&err));
  // Same extraArguments=2 (mean, stddev) gate as GaussianDistribution above
  // (RandomGenerationContract.cpp:183-187 groups LOG_NORMAL with GAUSSIAN).
  // Same single-shape-vector-operand arity issue as GaussianDistribution
  // above (shares its GAUSSIAN-grouped paired schedule) -- .inputs(0) stops
  // the probe from misreading operand 0 as the paired "mean" tensor.
  require(legacyRandomRow("LogNormalDistribution", random::LogNormalDistribution, ConstantGenRngKind::LOG_NORMAL)
              .inputs(0)
              .sampleTArgs({0.0, 1.0})
              .registerSpec(&err));
  // Same single-shape-vector-operand arity issue as GaussianDistribution/
  // LogNormalDistribution above (LegacyRandomOp.cpp:251 requires input 0 to
  // be nullptr or a pure shape vector, never real mean/stdev data)
  // -- .inputs(0) stops the probe from misreading operand 0 as a data tensor.
  require(legacyRandomRow("TruncatedNormalDistribution", random::TruncatedNormalDistribution,
                           ConstantGenRngKind::TRUNCATED_NORMAL)
              .inputs(0)
              .sampleTArgs({0.0, 1.0})
              .registerSpec(&err));
  // dropout.cpp:181's alpha_dropout T_ARG(0..3) convention (keepProb, alpha,
  // alphaPrime, beta); RandomGenerationContract.cpp:188 sets
  // extraArguments=4 for ALPHA_DROPOUT.
  require(legacyRandomRow("AlphaDropOut", random::AlphaDropOut, ConstantGenRngKind::ALPHA_DROPOUT)
              .sampleTArgs({0.5, 1.0, 0.0, 1.0})
              .registerSpec(&err));
  // RandomGenerationContract.cpp:189-190 sets extraArguments=1 (lambda) for
  // EXPONENTIAL.
  // Same single-shape-vector-operand arity issue as GaussianDistribution/
  // BernoulliDistribution above -- .inputs(0) stops the probe from
  // misreading operand 0 as Exponential's lambda data tensor.
  require(legacyRandomRow("ExponentialDistribution", random::ExponentialDistribution, ConstantGenRngKind::EXPONENTIAL)
              .inputs(0)
              .sampleTArgs({1.0})
              .registerSpec(&err));
  // ExponentialDistributionInv draws the same base exponential and inverts
  // it; no separate ConstantGenRngKind value exists for the inverse variant,
  // for the same reason DropOutInverted shares DropOut's kind above.
  // Same extraArguments=1 (lambda) gate and .inputs(0) arity fix as
  // ExponentialDistribution above.
  require(legacyRandomRow("ExponentialDistributionInv", random::ExponentialDistributionInv,
                           ConstantGenRngKind::EXPONENTIAL)
              .inputs(0)
              .sampleTArgs({1.0})
              .registerSpec(&err));
  // PoissonDistribution/GammaDistribution (opNum 15/16) sample via the same
  // helpers::samplePoisson/sampleGamma algorithm family as the modern
  // random_poisson/random_gamma custom ops above (ADR 0130) -- same
  // ConstantGenRngKind, but NOT the same draw stream: legacy keeps
  // CounterSampling's position+draw*length stream (forced float32,
  // open-interval epsilon); modern uses its own element*65536+draw stream
  // with remainder-cycled broadcast parameters (RandomScheduleBuilder::
  // modernDraw). Two dispatch keys (legacy opNumber here, op-name row above)
  // sharing an algorithm, not a stream.
  // Same floating-storage gate as BernoulliDistribution above
  // (RandomGenerationContract.cpp:725-727) -- narrow off legacyRow()'s
  // KDT_COMMON_TYPES default the same way.
  // The legacy ops take their parameters as scalars (LegacyRandomOp.cpp's
  // validateAndExecute_: one TArg or a scalar second input for Poisson's
  // lambda, two for Gamma's alpha/beta; ADR 0130) and input 0 only as a pure
  // shape vector, like every other generator above. With the default
  // numInputs=1 and no declared TArg the sample was a call native refuses
  // ("Poisson requires either 1 TArg or 2 arguments to be present") and the
  // schedule declined ("random schedule scalar argument missing" / "sampler
  // parameter extent differs from output"), so neither row had one measured
  // reference cell. lambda 4 samples the multiplication method (below 10).
  require(legacyRandomRow("PoissonDistribution", random::PoissonDistribution, ConstantGenRngKind::POISSON)
              .inputs(0)
              .dtypes(KDT_FLOAT_TYPES)
              .sampleTArgs({4.0})
              .registerSpec(&err));
  require(legacyRandomRow("GammaDistribution", random::GammaDistribution, ConstantGenRngKind::GAMMA)
              .inputs(0)
              .sampleTArgs({2.0, 1.0})
              .registerSpec(&err));
  // Legacy Linspace consumes {from, to, step} in output storage and uses
  // the output length, not a numElements IArg. Its constant-generation
  // contract preserves native's storage-rounded interpolation expression.
  require(legacyRow("random", graph::LEGACY_RANDOM, "Linspace", random::Linspace,
                    KernelCategory::CONSTANT_GENERATION)
              .constantGenExpansion(ConstantGenExpansion::IOTA)
              .constantGenIotaKind(ConstantGenIotaKind::LINSPACE_LERP)
              .inputs(0)
              .dtypes(KDT_FLOAT_TYPES)
              .sampleTArgs({0.0, 1.0, 0.0})
              .registerSpec(&err));

  // Backward MAPs share the forward broadcast domain (gradO), not gradX's
  // possibly smaller domain. Each output owns its broadcast-axis reduction.
  // Wide homogeneous variants below are exact; promoted/mixed native variants
  // must not be mistaken for all-T storage arithmetic.
  auto binaryGradient = [](const char* name, KernelCategory category, bool allFloat) {
    const uint32_t types = allFloat ? KDT_FLOAT_TYPES : (KDT_F32 | KDT_F64);
    auto builder = KernelSpecBuilder(name).category(category).inputs(3).dtypes(types).indexSpaceInput(2);
    if (allFloat) {
      auto signature = builtinNativeFloatSignature(3);
      signature.inputs.assign(3, types);
      signature.output = types;
      builder.signature(signature);
    } else {
      // add_bp/subtract_bp/multiply_bp/mod_bp (maximum_bp/minimum_bp/biasadd_bp
      // pass allFloat=true above and never promote). Native promotes all three
      // inputs to the widened floating gradient type (FLOAT32 for any
      // combination of HALF/BFLOAT16/FLOAT32, DOUBLE when any operand is DOUBLE)
      // and stores BOTH gradients in that type (addBpGradientType et al. in
      // add.cpp/subtract.cpp/multiply.cpp/mod.cpp). Disjoint output masks
      // (KDT_F32 vs KDT_F64) keep these two signatures non-overlapping while
      // covering uniform (F32,F32,F32)->F32, (F64,F64,F64)->F64, promoted
      // (F16/BF16)->F32, and mixed-float tuples like (F32,F64,F64)->F64.
      KernelTypeSignature promotedF32;
      promotedF32.inputs.assign(3, KDT_F16 | KDT_BF16 | KDT_F32);
      promotedF32.sameInputTypes = false;
      promotedF32.output = KDT_F32;
      promotedF32.outputRule = KernelOutputRule::ANY_IN_MASK;
      promotedF32.compute = KernelComputeType::OUTPUT;
      promotedF32.bodyDescribes = true;
      builder.signature(promotedF32);

      KernelTypeSignature promotedF64;
      promotedF64.inputs.assign(3, KDT_F16 | KDT_BF16 | KDT_F32 | KDT_F64);
      promotedF64.sameInputTypes = false;
      promotedF64.output = KDT_F64;
      promotedF64.outputRule = KernelOutputRule::ANY_IN_MASK;
      promotedF64.compute = KernelComputeType::OUTPUT;
      promotedF64.bodyDescribes = true;
      builder.signature(promotedF64);
    }
    return builder;
  };
// assign_bp (broadcastable/assign.cpp:126-156): gradX = zeros of x's shape;
// gradY = epsNext summed over y's broadcast axes (scalar y: all axes; same
// shape: no axes, identity). Multi-output gradient map in the add_bp pattern.
#if NOT_EXCLUDED(OP_assign_bp)
  require(KernelSpecBuilder("assign_bp")
              .category(BINARY)
              .inputs(3)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(3))
              .signature(builtinIntegerSignature(3))
              .indexSpaceInput(2)
              .bodyOutputs([](ExprGraph& g) { return std::vector<Expr>{g.c(0.0), g.input(2)}; },
                           {{0, false}, {1, true}})
              .notes("assign_bp: gradX = zeros(x), gradY = epsNext reduced over y's broadcast axes")
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_add)
  require(binaryGradient("add_bp", BINARY, false)
      .bodyOutputs([](ExprGraph& g) { return std::vector<Expr>{g.input(2), g.input(2)}; },
                   {{0, true}, {1, true}}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_subtract)
  {
    KernelOutputSpec gradY{1, true};
    gradY.epilogue.setRoot(-gradY.epilogue.input(0));
    require(binaryGradient("subtract_bp", BINARY, false)
        .bodyOutputs([](ExprGraph& g) { return std::vector<Expr>{g.input(2), g.input(2)}; },
                     {{0, true}, gradY}).registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_multiply)
  require(binaryGradient("multiply_bp", BINARY, false)
      .bodyOutputs([](ExprGraph& g) {
        return std::vector<Expr>{storageRound(g.input(2) * g.input(1)),
                                 storageRound(g.input(2) * g.input(0))};
      }, {{0, true}, {1, true}}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reversemod_bp)
  // reverse_mod.cpp:63-76: the native kernel never reads eps; gradY and gradX are assigned +0 (:71-73).
  // Shape fn :78-88: gradX takes x's shape and dtype, gradY takes y's (same-type, no FLOAT32 promotion).
  // Each zero is reduced over its own input's broadcast axes, which gives exact +0 of the input shape.
  {
    KernelTypeSignature floating;
    floating.inputs.assign(3, KDT_FLOAT_TYPES);
    floating.output = KDT_FLOAT_TYPES;
    floating.bodyDescribes = true;
    require(KernelSpecBuilder("reversemod_bp")
                .category(BINARY)
                .inputs(3)
                .dtypes(KDT_FLOAT_TYPES)
                .signature(floating)
                .indexSpaceInput(2)
                .notes("reversemod_bp (z = Mod(y, x)): gradX and gradY are +0 of their input shapes and dtypes; eps is not read")
                .bodyOutputs([](ExprGraph& g) { return std::vector<Expr>{g.c(0.0), g.c(0.0)}; },
                             {{0, true}, {1, true}})
                .registerSpec(&err));
  }
#endif
  // helpers/impl/minimax.cpp shares equality equally, including signed zero;
  // unordered (NaN) comparisons contribute zero, exactly like native's masks.
  auto extremaGradient = [](ExprGraph& g, bool maximum) {
    auto x = g.input(0), y = g.input(1), eps = g.input(2);
    auto tied = eq(x, y);
    auto sx = select(maximum ? x > y : x < y, g.c(1.0), select(tied, g.c(0.5), g.c(0.0)));
    auto sy = select(maximum ? y > x : y < x, g.c(1.0), select(tied, g.c(0.5), g.c(0.0)));
    return std::vector<Expr>{storageRound(sx * eps), storageRound(sy * eps)};
  };
  // A gradient signature whose inputs all convert to one float type F before the body runs (OUTPUT compute: sd_cast,
  // the conversion native applies to a non-floating operand before it computes), with both gradients stored in F
  // (ANY_IN_MASK with OUTPUT, the shared independent multi-output type). The output mask is F alone, so a caller
  // output of another float type matches no such signature and native runs the call.
  auto convertedToGradientTypeSignature = [](std::vector<uint32_t> inputs, uint32_t gradientType) {
    KernelTypeSignature signature;
    signature.inputs = std::move(inputs);
    signature.sameInputTypes = false;
    signature.output = gradientType;
    signature.outputRule = KernelOutputRule::ANY_IN_MASK;
    signature.compute = KernelComputeType::OUTPUT;
    signature.bodyDescribes = true;
    return signature;
  };
  // maximum_bp / minimum_bp with an integer or bool operand (maximum.cpp/minimum.cpp: inputs ANY, outputs ALL_FLOATS).
  // helpers/impl/minimax.cpp compares x and y in their pairwise join (broadcastableOperandType) and computes each
  // share, its product with dL/dz and the sum in resultType(gradient, dL/dz); an integer or bool operand's gradient
  // takes the joined floating type of x, y and dL/dz (widenedOperandGradientShapes). Each signature fixes dL/dz and
  // every floating operand to one type F, so every join is F and both gradients are F:
  //  - an integer or bool operand beside an F operand: native converts it to F to compare (the join of a non-float
  //    type and F is F, DataTypeJoin.h kindRank), which OUTPUT's conversion restates for every integer type;
  //  - two non-float operands: native compares them exactly in their integer join, which a comparison in F restates
  //    only for types whose every value is an F value (the conversion is then injective and keeps order): BOOL, INT8
  //    and UINT8 in HALF and BFLOAT16 (|v| <= 256), INT16 and UINT16 as well in FLOAT32 (24-bit significand), INT32
  //    and UINT32 as well in DOUBLE (53-bit significand).
  // A dL/dz of another type than the floating operand, an integer or bool dL/dz (whose join is the environment's
  // default float type) and two non-float operands outside those types match none of these; native runs them.
  auto extremaNonFloatSignatures = [&]() {
    const uint32_t nonFloat = KDT_INTEGER_TYPES | KDT_BOOL;
    const uint32_t gradientTypes[] = {KDT_F16, KDT_BF16, KDT_F32, KDT_F64};
    const uint32_t exactlyHeld[] = {KDT_BOOL | KDT_I8 | KDT_U8, KDT_BOOL | KDT_I8 | KDT_U8,
                                    KDT_BOOL | KDT_I8 | KDT_U8 | KDT_I16 | KDT_U16,
                                    KDT_BOOL | KDT_I8 | KDT_U8 | KDT_I16 | KDT_U16 | KDT_I32 | KDT_U32};
    std::vector<KernelTypeSignature> signatures;
    for (size_t t = 0; t < 4; ++t) {
      const uint32_t f = gradientTypes[t];
      signatures.push_back(convertedToGradientTypeSignature({nonFloat, f, f}, f));
      signatures.push_back(convertedToGradientTypeSignature({f, nonFloat, f}, f));
      signatures.push_back(convertedToGradientTypeSignature({exactlyHeld[t], exactlyHeld[t], f}, f));
    }
    return signatures;
  };
#if NOT_EXCLUDED(OP_mod_bp)
  // mod.cpp:67-115. Forward z = x - trunc(x / y) * y (ops.h Mod::op_logic). gradX = eps reduced over x's
  // broadcast axes (:94-102). gradY = -(trunc(q) * eps) reduced over y's broadcast axes (:84-109), q = x / y at
  // the gradient type; trunc(q) is built as sign(q) * floor(abs(q)) exactly as native does, and sgnEquation is
  // +0 for both zeros like transform::Sign, so signed zeros match.
  require(binaryGradient("mod_bp", BINARY, false)
              .notes("mod_bp (z = x - trunc(x / y) * y): gradX = eps reduced over x's broadcast axes; gradY = "
                     "-(trunc(x / y) * eps) reduced over y's broadcast axes; gradient type FLOAT32 for HALF/BFLOAT16")
              .bodyOutputs(
                  [](ExprGraph& g) {
                    const Expr x = g.input(0);
                    const Expr y = g.input(1);
                    const Expr eps = g.input(2);
                    const Expr quotient = storageRound(x / y);
                    const Expr magnitude = floor(abs(quotient));
                    const Expr truncQuotient = storageRound(sgnEquation(quotient) * magnitude);
                    const Expr gradY = -storageRound(storageRound(truncQuotient) * eps);
                    return std::vector<Expr>{eps, gradY};
                  },
                  {{0, true}, {1, true}})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_maximum)
  {
    auto builder = binaryGradient("maximum_bp", REDUCTION, true);
    for (const KernelTypeSignature& signature : extremaNonFloatSignatures()) builder.signature(signature);
    require(builder.bodyOutputs([&](ExprGraph& g) { return extremaGradient(g, true); }, {{0, true}, {1, true}})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_minimum)
  {
    auto builder = binaryGradient("minimum_bp", REDUCTION, true);
    for (const KernelTypeSignature& signature : extremaNonFloatSignatures()) builder.signature(signature);
    require(builder.bodyOutputs([&](ExprGraph& g) { return extremaGradient(g, false); }, {{0, true}, {1, true}})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_Pow_bp)
  // Pow_bp(x, y, dLdz) -> (dLdx, dLdy), pow.cpp:70-119. dLdx = PowDerivative(x, y) * dLdz
  // (pow.cpp:106-107); dLdy = x^y * ReplaceNans(log x, 0) * dLdz (pow.cpp:90-94), so a NaN
  // log (x < 0) contributes 0. Each gradient is summed over the axes its own operand broadcasts
  // along (pow.cpp:96-116) and takes that operand's storage type: one signature per float (x, y)
  // pair, dLdz any float.
  {
    auto builder = KernelSpecBuilder("Pow_bp").category(REDUCTION).inputs(3).dtypes(KDT_FLOAT_TYPES)
                       .indexSpaceInput(2);
    const uint32_t floatTypes[] = {KDT_F16, KDT_BF16, KDT_F32, KDT_F64};
    for (const uint32_t xType : floatTypes) {
      for (const uint32_t yType : floatTypes) {
        KernelTypeSignature signature;
        signature.inputs = {xType, yType, KDT_FLOAT_TYPES};
        signature.sameInputTypes = false;
        // The gradients are stored in their own operands' types (pow.cpp:122-126 CONSTANT(x), CONSTANT(y)): under
        // SAME_AS_INPUT0 each output of a multi-output body takes its likeInput's type ({0, true} -> x, {1, true} -> y),
        // the only multi-output rule KernelSpec.cpp admits besides one shared OUTPUT type.
        signature.output = xType;
        signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
        signature.compute = KernelComputeType::PROMOTED;
        signature.bodyDescribes = true;
        builder.signature(signature);
      }
    }
    // An integer x or y (pow.cpp:71-80, WidenedGradientOperands): native converts each non-floating operand to the
    // joined floating type of x, y and dL/dz and computes there; that operand's gradient takes the joined type and a
    // floating operand's keeps its own (widenedOperandGradientShapes). With dL/dz and every floating operand of one
    // type F the join is F, both gradients are F and the call computes exactly the all-F call above on the converted
    // values, which OUTPUT's conversion of every input to F restates for any integer type. A dL/dz of another type
    // than a floating operand, and an integer dL/dz (whose join is the environment's default float type), match
    // none of these; native runs them.
    for (const uint32_t gradientType : floatTypes) {
      builder.signature(convertedToGradientTypeSignature({KDT_INTEGER_TYPES, gradientType, gradientType}, gradientType));
      builder.signature(convertedToGradientTypeSignature({gradientType, KDT_INTEGER_TYPES, gradientType}, gradientType));
      builder.signature(
          convertedToGradientTypeSignature({KDT_INTEGER_TYPES, KDT_INTEGER_TYPES, gradientType}, gradientType));
    }
    require(builder.bodyOutputs([](ExprGraph& g) {
                     auto x = g.input(0);
                     auto y = g.input(1);
                     auto dLdz = g.input(2);
                     // pow.cpp:106-107: PowDerivative is stored into temp (a T), then multiplied by dLdz.
                     auto dLdx = storageRound(storageRound(powDerivativeEquation(x, y)) * dLdz);
                     // pow.cpp:92-93: transform::Log is sd_log (p_log substitutes SD_EPSILON for a zero, so
                     // log(+-0) is finite and x^y * log(x) is +-0, not NaN), stored into dLdx's T.
                     auto logX = storageRound(replaceNansEquation(logEquation(x), g.c(0.0)));
                     auto dLdy = storageRound(storageRound(storageRound(pow(x, y)) * logX) * dLdz);
                     return std::vector<Expr>{dLdx, dLdy};
                   },
                   {{0, true}, {1, true}})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_biasadd)
  // bias_add.cpp:83-119: gradI = assign(gradO) and gradB = reduce Sum(gradO) over every axis but the channel, typed
  // from input and bias (CONSTANT(input), CONSTANT(bias)); the outputs admit every integer type. Over one shared
  // integer type T both are the integral identity and its sum in T, stated as assign_bp states its integer gradients:
  // the sum truncated to T's width is the same whatever wider accumulator a lane sums in (two's-complement addition
  // modulo 2^n). Mixed operand types are not described; native runs them.
  require(binaryGradient("biasadd_bp", REDUCTION, true)
      .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
      // gradB is reduce::Sum in AggregateType's wrapping twin: modulo 2^bits.
      .integerOverflow(IntegerOverflow::MODULAR)
      .signature(builtinIntegerSignature(3))
      .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::CHANNEL,
                   KernelOperandAlignment::SAME_SHAPE})
      .bodyOutputs([](ExprGraph& g) { return std::vector<Expr>{g.input(2), g.input(2)}; },
                   {{0, false}, {1, true}}).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_identity)
  require(KernelSpecBuilder("identity_bp").category(IDENTITY).inputs(2)
      .dtypes(KDT_FLOAT_TYPES).signature(builtinNativeFloatSignature(2))
      .signature(nativeIntegralFirstOperandSignature(2, "integer/bool x beside float gradO: identity_bp returns gradO"))
      .body([](ExprGraph& g) { return g.input(1); }).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reverse_bp)
  require(categoryRow({"reverse_bp", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::REVERSE})
      .layoutDataInput(-1)
      .iArgDefault("axis0", 0, 0).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reduce_sum)
  require(categoryRow({"reduce_sum_bp", REDUCTION, 2})
      .notes("Broadcast gradO over input0's reduced axes; input2 overrides iArgs; keepDims=bArg0 else tArg0")
      // Explicit-domain gradient MAP (ADR-0141 gradientMap, KernelSpec.cpp):
      // the index space is input0's (== the output's) full shape, and the
      // body reads gradO (input1) placed by REDUCED_AXES -- native's own
      // reshape of a squeezed gradO to the keepDims shape, so every lane
      // aligns an interior reduced axis by construction, never by a
      // coincidence of trailing extents.
      // Narrowed off categoryRow()'s KDT_COMMON_TYPES default: native
      // (reduce_sum.cpp DECLARE_TYPES(reduce_sum_bp)) allows ANY input dtype
      // but restricts its output to ALL_FLOATS, and this row's single body
      // assigns/broadcasts gradO straight into that float-only output with no
      // separate integer/bool signature -- KernelSpec.cpp's REDUCTION
      // integral-admission check (1062-1066) requires one for any int/bool
      // bit left in the mask, so the mask itself must stay float-only. gradO
      // of any other type converts to x's first (convertedGradientSignature).
      .dtypes(KDT_FLOAT_TYPES)
      .signature(convertedGradientSignature(KDT_F16))
      .signature(convertedGradientSignature(KDT_BF16))
      .signature(convertedGradientSignature(KDT_F32))
      .signature(convertedGradientSignature(KDT_F64))
      .indexSpaceInput(0)
      .alignments({KernelOperandAlignment::TRAILING, KernelOperandAlignment::REDUCED_AXES})
      // A single implicit output (KernelSpec.cpp isGradientMap: a REDUCTION
      // body with an index-space input is a gradient MAP whatever its output
      // count; one-output bodies declare no output specs).
      .body([](ExprGraph& g) { return g.input(1); })
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reduce_mean)
  require(categoryRow({"reduce_mean_bp", REDUCTION, 2})
      .notes("reduce_sum_bp expansion times gradO.length/input0.length (== 1/reduced extent); axes input2 overrides iArgs")
      // Same explicit-domain gradient MAP as reduce_sum_bp above: the index
      // space is input0's (== the output's) full shape, and the body reads
      // gradO (input1) broadcast into it, scaled by the mean's own 1/N. N is
      // always the product of the reduced axes' extents regardless of which
      // axes those are or whether the reduction is full or partial, because
      // gradO already carries one element per *retained* position -- so
      // gradO.length/input0.length collapses to exactly 1/N in every case
      // (full reduce: gradO.length==1, N==input0.length; partial reduce over
      // axis of length d: gradO.length==input0.length/d). scalarLengthRatio
      // resolves this once real shapes are known (KernelExprEmitter.cpp's
      // planKernelExprMap, after admitKernelExpr's shape-free pass), the same
      // override point every lane in scope (CPU-MLIR, Triton, NVRTC/PTX,
      // Vulkan) already funnels through to build this row.
      // Narrowed off categoryRow()'s KDT_COMMON_TYPES default for the same
      // reason as reduce_sum_bp above: native (reduceMean.cpp DECLARE_TYPES)
      // restricts this op's output to ALL_FLOATS and the body has no separate
      // integer/bool signature, so KernelSpec.cpp's REDUCTION
      // integral-admission check requires the mask itself to stay float-only.
      .dtypes(KDT_FLOAT_TYPES)
      .signature(convertedGradientSignature(KDT_F16))
      .signature(convertedGradientSignature(KDT_BF16))
      .signature(convertedGradientSignature(KDT_F32))
      .signature(convertedGradientSignature(KDT_F64))
      .indexSpaceInput(0)
      .alignments({KernelOperandAlignment::TRAILING, KernelOperandAlignment::REDUCED_AXES})
      // Rounded to gradI's storage, then multiplied by gradO: native's one
      // formula for every gradO, a one-element gradO included (reduceMean.cpp).
      .scalarLengthRatio("meanInvScale", /*numeratorInput=*/1, /*denominatorInput=*/0)
      // Single implicit output, as reduce_sum_bp above.
      .body([](ExprGraph& g) { return g.input(1) * g.scalarParam(0); })
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_mean_square_bp)
  // mean_square_bp [x, gradOut] -> gradIn (generic/nn/llm_ops.cpp:1349-1390). The forward mean_square is mean over the
  // LAST axis n, so native's gradient is gradIn = (x * T(2/n)) * gradOut: the factor 2.0 / n is computed as a float and
  // rounded to the storage type (native's 2.0 / static_cast<double>(n) into an NDArray of T), then the product with x is
  // rounded to T, then multiplied by the broadcast gradOut. gradOut is native's keepDims-shaped gradient (keepDims=iArg0,
  // default true; for keepDims false native reshapes it with 'c' to [..., 1]). Both shapes hold one value per ROW of x
  // (every axis but the last, the reduced one) in the same C order, which is exactly PER_ROW's placement (KernelSpec.h
  // PER_ROW): gradOut's logical C-order element k is row k's value, whatever its rank or layout. No axes or keepDims
  // iArg is read by the placement, and no integer-only position word enters the float body (KernelSpec.cpp's
  // integral-only-op rule).
  // Narrowed to KDT_FLOAT_TYPES like reduce_mean_bp: native DECLARE_TYPES is ALL_FLOATS for input and output.
  require(categoryRow({"mean_square_bp", REDUCTION, 2})
      .notes("x * storageRound(2/n) * gradO, n = input0's last-axis extent (outputExtent(-1)); gradO placed PER_ROW (one value per row of x's leading axes, its logical C order); keepDims=iArg0 does not change the placement")
      .dtypes(KDT_FLOAT_TYPES)
      .signature(convertedGradientSignature(KDT_F16))
      .signature(convertedGradientSignature(KDT_BF16))
      .signature(convertedGradientSignature(KDT_F32))
      .signature(convertedGradientSignature(KDT_F64))
      .indexSpaceInput(0)
      .alignments({KernelOperandAlignment::TRAILING, KernelOperandAlignment::PER_ROW})
      // gradOut is the forward's output: keepDims (the default) gives x's leading extents and a trailing 1 (mean_square's
      // shape fn, llm_ops.cpp:1314-1328), never x's own shape.
      .sampleInputShapes(std::vector<std::vector<int64_t>>{{4, 64}, {4, 1}})
      // PER_ROW is native's read only where native's own read pairs gradOut's C-order element k with row k:
      //  - keepDims false at rank > 1 (:1363-1380): native REQUIREs n > 0 and one element per row, then reshapes it 'c'
      //    to [..., 1] -- exactly PER_ROW, whose one-value form native rejects there;
      //  - otherwise native broadcasts gradOut as it is against x (:1383). That is per-row only for one element, or for
      //    x's leading extents and a trailing 1 with leading axes left out only where they are 1; any other
      //    broadcastable gradOut (x [4, 4], gradOut [4]: element j for column j) is not, and declines.
      .operandExtent(+[](const OperandExtentCall& call) -> std::string {
        if (call.inputShapes.size() < 2) return "mean_square_bp: x and gradOut are not both wired";
        const std::vector<LongType>& x = call.inputShapes[0];
        const std::vector<LongType>& gradOut = call.inputShapes[1];
        if (x.empty()) return "mean_square_bp: x has no last axis to reduce";
        const LongType n = x.back();
        const LongType rows = n > 0 ? call.inputLength(0) / n : 0;
        const bool keepDims = call.iArg(0, 1) != 0;
        if (!keepDims && x.size() > 1) {
          if (n <= 0 || call.inputLength(1) != rows)
            return "mean_square_bp: without keepDims gradOut must hold one element per reduced row";
          return "";
        }
        if (gradOut.size() > x.size()) return "mean_square_bp: gradOut's broadcast against x is not x's shape";
        if (call.inputLength(1) == 1) return "";
        std::vector<LongType> kept(x.begin(), x.end() - 1);
        kept.push_back(1);
        const size_t omitted = kept.size() - gradOut.size();
        for (size_t a = 0; a < kept.size(); ++a) {
          const LongType extent = a < omitted ? 1 : gradOut[a - omitted];
          if (extent != kept[a])
            return "mean_square_bp: gradOut broadcast against x is not one value per row (x's leading extents and 1)";
        }
        return "";
      })
      // Single implicit output (gradient MAP, as reduce_mean_bp). OUTPUT_EXTENT(-1) is the last-axis extent of the
      // output, which equals input0's last extent because the index space is input0's shape (KernelExpr.h:537-560, :834).
      .body([](ExprGraph& g) {
        Expr scale = storageRound(g.c(2.0) / g.outputExtent(-1));
        return storageRound(g.input(0) * scale) * g.input(1);
      })
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reduce_norm1_bp)
  require(categoryRow({"reduce_norm1_bp", REDUCTION, 2})
      .notes("Storage-rounded Sign(input0) times expanded gradO; Sign(0)=0; axes input2 overrides iArgs")
      // Same explicit-domain gradient MAP as reduce_sum_bp above, with a
      // Sign(input0) epilogue built from existing Expr primitives (no SIGN
      // ExprOp exists): select(x>0,1,select(x<0,-1,0)), matching native's
      // Sign(0)=0 convention, storage-rounded before multiplying by the
      // broadcast-read gradO so the sign itself is computed in the array's
      // storage dtype the way native's own Sign(input0) is.
      // Narrowed off categoryRow()'s KDT_COMMON_TYPES default for the same
      // reason as reduce_sum_bp above: native restricts this op's output to
      // ALL_FLOATS and the body has no separate integer/bool signature, so
      // KernelSpec.cpp's REDUCTION integral-admission check (1062-1066)
      // requires the mask itself to stay float-only.
      .dtypes(KDT_FLOAT_TYPES)
      .signature(convertedGradientSignature(KDT_F16))
      .signature(convertedGradientSignature(KDT_BF16))
      .signature(convertedGradientSignature(KDT_F32))
      .signature(convertedGradientSignature(KDT_F64))
      .indexSpaceInput(0)
      .alignments({KernelOperandAlignment::TRAILING, KernelOperandAlignment::REDUCED_AXES})
      // Single implicit output, as reduce_sum_bp above.
      .body([](ExprGraph& g) {
        Expr x = g.input(0);
        return storageRound(sgnEquation(x)) * g.input(1);
      })
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reduce_sqnorm_bp)
  require(categoryRow({"reduce_sqnorm_bp", REDUCTION, 2})
      .notes("Storage-rounded 2*input0 times expanded gradO; axes input2 overrides iArgs; native reduce_sqnorm.cpp:112")
      // Gradient MAP for d/dx sum(x*x) = 2x, the same explicit-domain shape as
      // reduce_norm1_bp above with the Sign(input0) epilogue replaced by 2*input0.
      // Native's temp1 = input*2 lives in the input's storage dtype, so the
      // product is storage-rounded before the gradO multiply (F16/BF16 overflow
      // to inf matches native).
      .dtypes(KDT_FLOAT_TYPES)
      .signature(convertedGradientSignature(KDT_F16))
      .signature(convertedGradientSignature(KDT_BF16))
      .signature(convertedGradientSignature(KDT_F32))
      .signature(convertedGradientSignature(KDT_F64))
      .indexSpaceInput(0)
      .alignments({KernelOperandAlignment::TRAILING, KernelOperandAlignment::REDUCED_AXES})
      // Single implicit output, as reduce_sum_bp above.
      .body([](ExprGraph& g) {
        Expr x = g.input(0);
        return storageRound(x * g.c(2.0)) * g.input(1);
      })
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reduce_prod)
  // reduce_prod_bp (generic/reduce/reduce_prod.cpp CUSTOM_OP_IMPL(reduce_prod_bp, -1, 1, false, 0, 0), declared under
  // OP_reduce_prod): gradI = (exclusive forward cumprod * exclusive reverse cumprod over each TAD of the dims) * gradO,
  // in gradI's type -- never a division, so a zero is exact. The rank-free composite kReduceProdBpGraph (RowGraph.cpp,
  // ADR-0184 frontier P10) states it as cast / transpose / reshape / cumprod x2 / multiply / cast / reshape / multiply /
  // reshape / transpose row calls over the P5-B axis set; its operand rule declines the calls it does not state (rank
  // 0, empty, repeated dims, an axes input, a one-element gradO over a partial reduction, an F-order gradO factored
  // unlike the kept extents).
  // Admission is native's DECLARE_TYPES: any input, a float gradI. The sample reduces dims {0, 2} of a rank-3 input,
  // so its squeezed gradO is rank 1.
  {
    extern const RowGraph kReduceProdBpAxesInputGraph;
    require(categoryRow({"reduce_prod_bp", REDUCTION, 2})
        .iArgDefault("dim0", 0, 0)
        .iArgDefault("dim1", 1, 2)
        .sampleInputShapes({{2, 3, 4}, {3}})
        .composite(&kReduceProdBpGraph)
        .compositeAlternatives({&kReduceProdBpAxesInputGraph})
        .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_reduce_dot_bp)
  {
    // reduce_dot.cpp:33-113: L = SUM(x*y) over the axes, so gradX = y * expand(gradO)
    // and gradY = x * expand(gradO), both full-shape (no broadcast-axis sum). Axes:
    // input 3 when wired (:60), else iArgs. x and y share one shape (REQUIRE at :44).
    // The product converts to x's storage type; gradO converts like reduce_norm1_bp.
    auto dotGradientSignature = [](uint32_t x) {
      KernelTypeSignature signature = convertedGradientSignature(x);
      signature.inputs = {x, KDT_COMMON_TYPES, KDT_COMMON_TYPES};
      return signature;
    };
    require(categoryRow({"reduce_dot_bp", REDUCTION, 3})
        .notes("gradX=storageRound(y*expand(gradO)), gradY=storageRound(x*expand(gradO)); axes input3 overrides iArgs; native reduce_dot.cpp:33")
        .dtypes(KDT_FLOAT_TYPES)
        .signature(dotGradientSignature(KDT_F16))
        .signature(dotGradientSignature(KDT_BF16))
        .signature(dotGradientSignature(KDT_F32))
        .signature(dotGradientSignature(KDT_F64))
        .indexSpaceInput(0)
        .alignments({KernelOperandAlignment::TRAILING, KernelOperandAlignment::SAME_SHAPE,
                     KernelOperandAlignment::REDUCED_AXES})
        // Two full-shape outputs, gradX then gradY, each stored in its own input's type.
        .bodyOutputs([](ExprGraph& g) {
          return std::vector<Expr>{storageRound(g.input(1) * g.input(2)), storageRound(g.input(0) * g.input(2))};
        }, {{0, false}, {1, false}})
        .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_softmax)
  require(categoryRow({"softmax_bp", NORMALIZATION, 3})
      .notes("s=input2; s*(gradO-sum_axis(storageRound(s*gradO))); axis iArg0 defaults last")
      .dtypes(KDT_FLOAT_TYPES)
      // softmax.cpp's CONFIGURABLE_OP_IMPL(softmax_bp) requires gradO (input 1)
      // and s (input 2) to both match input 0's shape exactly (the same
      // elementwise-param contract param()/kNormElementwiseParam enforces
      // above in describeNormContractCore: "input 1/2 does not have the
      // input's shape"). NORMALIZATION's generic sample gives operand 0
      // [ROWS,COLS]=[4,64] but every operand>0 only [1,COLS]=[1,64] (an
      // axis-reduced-param default), so gradO/s never matched input's shape.
      // All three operands must share one shape -- the identical fix
      // log_softmax_bp's row below already applies for its own sibling
      // 3-input [input, gradOut, softmaxOut] contract.
      .sampleInputShapes({{2, 8}, {2, 8}, {2, 8}})
      // input0 (shape-only `input`) is the program's data operand -- its
      // value is never read (no prologue/epilogue graph references INPUT(0)
      // when a prologue exists), only its shape; gradO (input1) and s
      // (input2) are the program's two parameters, in that order, so raw
      // gradO stays reachable past the prologue (the reassociated one-
      // parameter encoding this replaced could not keep it reachable and
      // was not bit-exact with native -- see softmaxBpProgram's comment).
      // NormAuthoredSpec::dataInput generalizes every NormContract consumer
      // lane (CPU-MLIR, Triton, NVRTC/PTX, Vulkan) past the implicit
      // dataInput==0 every closed NormExpansion still assumes.
      // nativeRowKernel = true (the 10th positional field): native CPU's
      // helper (helpers/cpu/softmax_bp.cpp) is now a dedicated per-row
      // kernel that folds sum_axis(s * gradO) through
      // kernelspec::resolveReduceBlock(softmaxRowBlock(), rowLen) via
      // RowBlockFold.h, the identical row-length fold forward softmax's own
      // SoftmaxNumerics.h already uses -- not the generic per-TAD
      // reduceAlongDimension this row's native CPU math used before.
      .normAuthored({0, 2, &softmaxBpProgram, false, 0, false, 0.0, 0, false, true})
      .normArgConvention(NormArgConvention::SOFTMAX_AXIS)
      // Every normalization row needs a reduceBlock: nativeNormOrder
      // (KernelTemplates.h) calls kernel_templates::nativeOrderOf(*contract.row,
      // ...) unconditionally at emission (TritonKernelExprLane.cpp's
      // emitKernelExprNorm), which throws "states no reduction block to fold
      // in" when row.reduceBlock.tiers is empty -- this row had no
      // .reduceBlock(...) call, so every dtype failed before reaching any
      // lane-specific logic.
      //
      // softmaxRowBlock(), reused (not invented): softmax_bp's one row
      // reduction (sum_axis(s * gradO)) folds the identical row length
      // forward softmax's fused kernel folds its own sum-of-exp pass over.
      // Native CPU (helpers/cpu/softmax_bp.cpp) and native CUDA
      // (helpers/cuda/softmax_bp.cu) both resolve this same named spec --
      // CPU via RowBlockFold.h, CUDA via device_primitives.cuh's
      // blockAllReduceSum launched with getSoftmaxDims(numRows, rowLen), the
      // identical grid/block family forward softmax's softMaxCuda uses --
      // so nativeNormOrder's (device-lane) claim for this row matches both
      // native artifacts.
      .reduceBlock(softmaxRowBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rms_norm)
  // rms_norm_bp [input, gradOut] -> gradIn: the last axis whatever the iArgs,
  // epsilon tArg 0 (default 1e-5). The gamma form [input, gradOut, gamma] ->
  // [gradIn, gradGamma] sums dy * x * r across rows into gradGamma, a fold the
  // NormProgram has no output for, so the contract declines its third operand.
  require(categoryRow({"rms_norm_bp", NORMALIZATION, 2})
      // llm_ops.cpp:124: REQUIRE_TRUE(gradOut->isSameShape(input), ...) -- NORMALIZATION's
      // generic sample gives operand 0 [ROWS,COLS]=[4,64] but operand 1 (gradOut, operand>0)
      // only [1,COLS]=[1,64], so gradOut never matched input's shape ("gradOut must match the
      // input shape"). Both operands must share one shape.
      .sampleInputShapes({{4, 8}, {4, 8}})
      // {dataInput, numParams, build, suppliedMoments, axisIArg, readsEpsilon,
      //  epsilonDefault, suppliedMomentsExtraParams, storesParamGradients, nativeRowKernel}
      // nativeRowKernel = true: native CPU's helper
      // (helpers/cpu/rms_norm_backward.cpp) is now a dedicated per-row kernel
      // that folds sumSq = sum(x^2) and dot = sum(a*x) through
      // kernelspec::resolveReduceBlock(rmsNormRowBlock(), rowLen) via
      // RowBlockFold.h's rowBlockFoldPair -- the identical tree forward
      // rms_norm's own helpers/cpu/rms_norm.cpp already folds its sumSq pass
      // through -- not the generic per-TAD reduceAlongDimension
      // (helpers/impl/rms_norm_backward.cpp, now relocated to
      // helpers/cuda/rms_norm_backward.cu unchanged) this row's native CPU
      // math used before.
      .normAuthored({0, 1, &rmsNormBpProgram, false, -1, true, 1e-5, 0, true, true})
      // suppliedMoments=false: this row's math is rms_norm_bp's own
      // meanSquared/dot fold, not a supplied-moments variant.
      //
      // rmsNormRowBlock(), reused (not invented): rms_norm_bp's two row
      // reductions fold the identical row length forward rms_norm's fused
      // kernel folds its own sumSq pass over. Native CPU
      // (helpers/cpu/rms_norm_backward.cpp) and native CUDA
      // (helpers/cuda/rms_norm_backward.cu) both resolve this same named
      // spec -- CPU via RowBlockFold.h's rowBlockFoldPair, CUDA via
      // device_primitives.cuh's blockAllReduceSum launched with the
      // "rms_norm_linear" launch family forward rms_norm.cu uses -- so
      // nativeNormOrder's (device-lane) claim for this row matches both
      // native artifacts. rmsNormBpProgram's epilogue (NormContract.cpp)
      // states its own two-product dx materialization boundary separately.
      .reduceBlock(rmsNormRowBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_log_softmax)
  // log_softmax_bp [input, gradOut, softmaxOut] -> gradIn: axis iArg0,
  // default last (SOFTMAX_AXIS, same convention as softmax/softmax_bp).
  // Unlike softmax_bp, dataInput 0 (`input`) IS read -- this op recomputes
  // s = softmax(x) itself via helpers::softmax (the identical fused kernel
  // forward softmax/log_softmax use) and never reads the wired-but-dead
  // third operand ("softmaxOut"): native's own gradI->assign(softmaxOut) is
  // unconditionally overwritten before anything reads it. gradI :=
  // gradO - storageRound(s * sum_axis(gradO)). See logSoftmaxBpProgram's
  // own comment (NormContract.cpp) for the full derivation.
  //
  // Row-block tree: native CPU (helpers/cpu/log_softmax_bp.cpp) and native
  // CUDA (helpers/cuda/log_softmax_bp.cu) both fold this op's third pass
  // (sum_axis(gradO)) through the SAME softmaxRowBlock() tree the first two
  // passes already use (via the reused helpers::softmax call) -- CPU via
  // RowBlockFold.h, CUDA via device_primitives.cuh's blockAllReduceSum
  // launched with getSoftmaxDims(numRows, rowLen). Every row-level fold this
  // op performs, on either backend, resolves the one declared block.
  require(categoryRow({"log_softmax_bp", NORMALIZATION, 3})
      // logSoftmax.cpp:62-78: gradI := softmaxOut (gradI->assign(softmaxOut)) before anything
      // else runs -- NORMALIZATION's generic sample gives operand 0 [ROWS,COLS]=[4,64] but
      // operands>0 only [1,COLS]=[1,64], so gradI (shaped like input, 256 elements) was
      // assigned from a 64-element softmaxOut and NDArray::assign's reshape rejected the
      // length mismatch ("reshapeShapeInfo: bad length of new shape!"). All three operands
      // (input, gradOut, softmaxOut) must share one shape; {2,8} keeps the default-last-axis
      // (dim=rank-1) reduction non-degenerate.
      .sampleInputShapes({{2, 8}, {2, 8}, {2, 8}})
      // nativeRowKernel = true (the 10th positional field): both native CPU
      // (helpers/cpu/log_softmax_bp.cpp, via RowBlockFold.h) and native CUDA
      // (helpers/cuda/log_softmax_bp.cu, via device_primitives.cuh's
      // blockAllReduceSum) fold this row's third pass (sum_axis(gradO))
      // through kernelspec::resolveReduceBlock(softmaxRowBlock(), rowLen) --
      // the SAME resolved block the first two passes already use. All three
      // of this row's row-level folds resolve the identical declared block
      // on both backends, so nativeNormOrder's single ReduceBlockSpec is
      // exact, not an approximation of two different native associations.
      .normAuthored({0, 2, &logSoftmaxBpProgram, false, 0, false, 0.0, 0, false, true})
      .normArgConvention(NormArgConvention::SOFTMAX_AXIS)
      .reduceBlock(softmaxRowBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_matmul)
  // matmul.cpp:451-455: DECLARE_TYPES(matmul_bp) accepts only ALL_FLOATS at
  // input/output; narrowed from categoryRow()'s KDT_COMMON_TYPES default.
  require(categoryRow({"matmul_bp", MATMUL, 3})
      .matmulBackwardPair()
      // x [M,K], y [K,N], gradOut [M,N]: the default MATMUL probe's [1,N]
      // third operand is no matmul_bp gradient.
      .sampleInputShapes({{8, 16}, {16, 6}, {8, 6}})
      .notes("Two CONTRACTs via kernelspec::describeMatmulBackwardProgram, each part the forward matmul "
             "dispatch native runs for it (RowDispatch::matmulParts): dLdx=G*B^T, dLdy=A^T*G; transpose "
             "tX/tY/tZ iArgs; alpha tArg0; SERIAL_FMA rejected; eps-scalar and rank-2-vs-batched "
             "broadcast-reduce (matmul.cpp batchSummedGradient) decline in describeMatmulBackwardProgram")
      .registerSpec(&err));
  // matmul.cpp:400-527: second-order gradient of matmul_bp. No MatmulExpansion
  // and no vendor row (it is four GEMMs plus an alpha-scaled combine, not one
  // vendor call); the general/equal-rank branch (eps not scalar, x/y/eps all
  // rank-2) and the eps-scalar branch's x/y-both-vector case (matmul.cpp:
  // 482-527) lower through the RowGraphs below. The eps-scalar
  // row/column-broadcast case stays declined: matmul.cpp's own comment there
  // says it is unreachable through the forward/backward contract, so there is
  // no live caller to compose against. DECLARE_TYPES(matmul_bp_bp) accepts
  // only ALL_FLOATS, matching matmul_bp's own narrowing above.
  // The lowering-lane path (ADR-0156) is kMatmulBpBpGraph (impl/RowGraph.cpp):
  // the four matmul calls native's two matmul_bp calls make, each node's
  // trans flags and alpha resolved from this row's own iArgs/tArgs, then the
  // alpha-scaled outputs -- materialized through describeRowGraph.
  // compositeAlternatives (ADR-0156 Decision 1) adds kMatmulBpBpEpsScalarVectorGraph
  // for this SAME row's eps->isScalar()&&x/y->isVector() branch
  // (matmul.cpp:501-527): rank-1 x/y/gradDldx/gradDldy, rank-0 eps -- a shape
  // combination kMatmulBpBpGraph's own rank-2 admission never matches, so
  // selectCompositeGraph's rank-based fallthrough (RowDispatchSelect.cpp)
  // reaches the alternative with no separate predicate needed.
  // kMatmulBpBpEpsScalarVectorGraph (impl/RowGraph.cpp) carries its OWN
  // sampleInputShapes (rank-1/rank-0, this row's own sampleInputShapes above
  // being rank-2): KernelSpecConsistency.cpp's crossCheckRowGraphs and the
  // reference harness's REFERENCE_GRAPH probe both dynamically check every
  // declared graph at its own sample, this alternative included, never only
  // the primary.
  require(categoryRow({"matmul_bp_bp", MATMUL, 5})
      .sampleInputShapes({{8, 16}, {16, 6}, {8, 6}, {8, 16}, {16, 6}})
      .composite(&kMatmulBpBpGraph)
      .compositeAlternatives({&kMatmulBpBpEpsScalarVectorGraph})
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_contrastive_loss)
  // generic/loss/contrastive_loss.cpp:31-53 (forward; ALL_FLOATS). Composite kContrastiveLossGraph (RowGraph.cpp).
  require(categoryRow({"contrastive_loss", REDUCTION, 2})
      .dtypes(KDT_FLOAT_TYPES)
      .sampleInputShapes({{8, 16}, {8, 16}})
      .composite(&kContrastiveLossGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_contrastive_loss_grad)
  // generic/loss/contrastive_loss.cpp:57-79 (ALL_FLOATS; 2 outputs dLdImage, dLdText). Composite kContrastiveLossGradGraph.
  require(categoryRow({"contrastive_loss_grad", REDUCTION, 2})
      .dtypes(KDT_FLOAT_TYPES)
      .sampleInputShapes({{8, 16}, {8, 16}})
      .composite(&kContrastiveLossGradGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_lora_matmul)
  // lora_matmul.cpp:37-345: forward is base=input@weight^T(or weight) plus
  // scaling*(input@loraA^T@loraB^T); backward mirrors it exactly (dLdInput
  // base term plus scaling*lora term, dLdWeight independent of the LoRA
  // branch, dLdLoraA/dLdLoraB each scaled). The lowering-lane path below
  // (ADR-0156 composite-row-program, v3) walks a RowGraph of named row calls
  // (impl/RowGraph.cpp, kLoraMatmulGraph/kLoraMatmulBackwardGraph) through
  // describeRowGraph (RowDispatchSelect.cpp); no vendor row serves the op (it
  // is several GEMMs, not one vendor call). DECLARE_TYPES accepts only
  // ALL_FLOATS; weight/loraA/loraB stay rank-2 only (the native op itself
  // REQUIRE_TRUEs this), but input (and dLdOut/dLdInput on the backward row)
  // may be rank-2 or rank-3 [B,S,in] -- lora_matmul.cpp's own native op folds
  // the leading [B,S] dims via a free reshape view
  // (shape::strideDescendingCAscendingF proves C-contiguity first) and runs
  // the same 2D GEMM sequence underneath. kLoraMatmulGraph declares rank=2
  // (RowGraph::rank, impl/RowGraph.cpp): a rank-3 lora_matmul input declines
  // the lowering lane exactly like any other inadmissible lane and still
  // runs correctly on the ordinary NATIVE fallback. A rank-polymorphic
  // RowGraph using ArgBinding::Kind::SHAPE bindings would need a reshape row
  // call plus its own parent-relative addressing rebase, neither of which
  // exists.
  require(categoryRow({"lora_matmul", MATMUL, 4})
      .sampleInputShapes({{4, 3}, {5, 3}, {2, 3}, {5, 2}})
      .composite(&kLoraMatmulGraph)
      .registerSpec(&err));
  require(categoryRow({"lora_matmul_bp", MATMUL, 5})
      .sampleInputShapes({{4, 3}, {5, 3}, {2, 3}, {5, 2}, {4, 5}})
      .composite(&kLoraMatmulBackwardGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_loha_matmul)
  // loha_matmul.cpp:37-290: forward is base plus scaling*(input@((B1@A1)
  // Hadamard (B2@A2))^T); backward differentiates through both Hadamard
  // factors (gradProd1/gradProd2 cross terms) back to A1/B1/A2/B2. Same
  // single-RowGraph pattern as lora_matmul above: kLohaMatmulGraph/
  // kLohaMatmulBackwardGraph (impl/RowGraph.cpp), the ADR-0156 RowGraph of
  // named row calls for this row, drives the lowering lane
  // (describeRowGraph). DECLARE_TYPES accepts only
  // ALL_FLOATS; rank-2 input only (both the native op and kLohaMatmulGraph
  // agree -- no rank gap to carry forward here, unlike lora_matmul above).
  require(categoryRow({"loha_matmul", MATMUL, 6})
      .sampleInputShapes({{4, 3}, {5, 3}, {2, 3}, {5, 2}, {2, 3}, {5, 2}})
      .composite(&kLohaMatmulGraph)
      .registerSpec(&err));
  require(categoryRow({"loha_matmul_bp", MATMUL, 7})
      .sampleInputShapes({{4, 3}, {5, 3}, {2, 3}, {5, 2}, {2, 3}, {5, 2}, {4, 5}})
      .composite(&kLohaMatmulBackwardGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_lokr_matmul)
  // lokr_matmul.cpp:37-333: forward is base plus scaling*(input@lokrDelta^T),
  // lokrDelta = kron(lokrC, lokrB@lokrA) reshaped to [outFeatures,inFeatures].
  // kLokrMatmulGraph/kLokrMatmulBackwardGraph (impl/RowGraph.cpp) reassociate
  // the Kronecker product to avoid the native op's own permute-then-reshape
  // of computed data (unsafe to replay); the backward's two Kronecker-
  // gradient folds use reduceSumStep's multi-axis contract instead of a
  // second permute. The lowering lane (describeRowGraph) walks this
  // RowGraph. DECLARE_TYPES accepts only ALL_FLOATS; rank-2 input
  // only. Sample: factor1=2, factor2=3 iArgs; lokrC [f1,f2], lokrB [d1=3,dim=2]
  // @ lokrA [dim=2,d2=1], so weight is [f1*d1, f2*d2] = [6,3].
  require(categoryRow({"lokr_matmul", MATMUL, 5})
      .iArgDefault("factor1", 0, 2).iArgDefault("factor2", 1, 3)
      .sampleInputShapes({{4, 3}, {6, 3}, {2, 3}, {2, 1}, {3, 2}})
      .composite(&kLokrMatmulGraph)
      .registerSpec(&err));
  require(categoryRow({"lokr_matmul_bp", MATMUL, 6})
      .iArgDefault("factor1", 0, 2).iArgDefault("factor2", 1, 3)
      .sampleInputShapes({{4, 3}, {6, 3}, {2, 3}, {2, 1}, {3, 2}, {4, 6}})
      .composite(&kLokrMatmulBackwardGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_dora_matmul)
  // dora_matmul.cpp:38-270: row-wise weight-normalization reparameterization
  // -- wEff = weight + scaling*(loraB@loraA), direction = wEff/||wEff||_row,
  // finalWeight = magnitude*direction, output = input@finalWeight^T. Backward
  // dWeight = (m/n)(G - dir*rowsum(G Hadamard dir)), G = dLdOut^T@input; the
  // backward RowGraph (kDoraMatmulBackwardGraph) computes rowsum(G.dir) once
  // and reuses it for both dLdMagnitude and the dWeight projection term,
  // rather than native's own two separate reduceAlongDimension calls.
  // The lowering-lane path below (ADR-0156 composite-row-program, v3) walks
  // the forward RowGraph of named row calls (impl/RowGraph.cpp's
  // kDoraMatmulGraph) through describeRowGraph (RowDispatchSelect.cpp); the
  // backward row just below is kDoraMatmulBackwardGraph, native's own backward
  // call sequence, through the same path. DECLARE_TYPES accepts only ALL_FLOATS; rank-2
  // input only; magnitude is rank 1 or rank 2 (native's own
  // [out_features]/[out_features,1] contract) -- kDoraMatmulGraph's own
  // rank-2 convention does not narrow that: RowValue::inputLifted
  // (RowGraph.h) admits the rank-1 sample below by presenting it at rank 2,
  // never by requiring this row's sample to change.
  require(categoryRow({"dora_matmul", MATMUL, 5})
      .sampleInputShapes({{4, 3}, {5, 3}, {2, 3}, {5, 2}, {5}})
      .composite(&kDoraMatmulGraph)
      .registerSpec(&err));
  // MATMUL: kDoraMatmulBackwardGraph (impl/RowGraph.cpp) is dora_matmul.cpp's
  // own backward sequence as row calls -- the forward recompute, the three
  // GEMMs, the two REDUCE_SUMs and the projection/tangent chain -- lowered by
  // describeRowGraph. magnitude is admitted at rank 1 or rank 2 the same way
  // the forward row admits it (RowValue::inputLifted), and dLdMagnitude takes
  // its own declared shape (ArgBinding::dimsOfOutput).
  require(categoryRow({"dora_matmul_bp", MATMUL, 6})
      .sampleInputShapes({{4, 3}, {5, 3}, {2, 3}, {5, 2}, {5, 1}, {4, 5}})
      .composite(&kDoraMatmulBackwardGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_multi_lora_matmul)
  // multi_lora_matmul.cpp:41-139: per-row dynamic adapter selection via
  // `adapterIds` (a runtime INT32/INT64 tensor, not a static iArg) -- no
  // MatmulExpansion; kMultiLoraMatmulGraph (impl/RowGraph.cpp, ADR-0156 4a)
  // replaces the native op's own per-row C++ loop with gather (select each
  // row's adapter A/B slice), broadcast-multiply + reduceSumStep (the
  // per-row small matmuls, since each row's gathered weight differs), and a
  // 0/1 validity mask (native's own per-row out-of-range `continue`), driving
  // the lowering lane (describeRowGraph).
  // DECLARE_TYPES sets ALL_FLOATS on operands 0-3 and the output, {INT64,INT32}
  // on operand 4 (adapterIds): the row's dtype policy is float, and adapterIds
  // is pinned to real in-range ids (2 adapters) as scatter_nd pins its indices.
  // FUSED_LLM, not MATMUL: the op gathers a per-row adapter, forms each row's
  // small GEMM by broadcast-multiply + reduce, and applies a validity mask. No
  // single-stream MATMUL program describes that, so a MATMUL-category row would
  // make matmulProgramOf report "its operands are not one GEMM's" for a family
  // whose real math is kMultiLoraMatmulGraph. MATMUL promises a GEMM
  // contract these PEFT ops do not have -- same reasoning as
  // distillation_kl_loss_grad (FUSED_LLM, below) and dora_matmul_bp above.
  require(categoryRow({"multi_lora_matmul", FUSED_LLM, 5})
      .sampleInputShapes({{4, 3}, {3, 5}, {2, 3, 2}, {2, 2, 5}, {4}})
      .literalIntInput(/*operandIndex*/ 4, {0, 1, 0, 1}, DataType::INT32, {4})
      .composite(&kMultiLoraMatmulGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_multi_lora_matmul_bp)
  // multi_lora_matmul.cpp:161-358: backward of the above. dLoraAWeights/
  // dLoraBWeights are scatter_add accumulations (kMultiLoraMatmulBackwardGraph,
  // ADR-0156 4b, impl/RowGraph.cpp) -- colliding adapter ids across rows
  // correctly sum via scatter_add's own ADD monoid, matching native's own
  // per-row += into the same adapter slice. No gradient operand for
  // baseWeight or adapterIds (frozen / discrete), matching the op's own
  // 3-output contract. The lowering lane (describeRowGraph) walks this
  // RowGraph: batched GEMMs over gathered slices, each adapter gradient
  // a scatter_add part over a zeros_as seed.
  // FUSED_LLM, not MATMUL: dLoraAWeights/dLoraBWeights are scatter_add
  // accumulations and the base GEMM is only one term of the composition, so no
  // single-stream MATMUL program describes the op (same reasoning as
  // multi_lora_matmul forward above).
  require(categoryRow({"multi_lora_matmul_bp", FUSED_LLM, 6})
      .sampleInputShapes({{4, 3}, {3, 5}, {2, 3, 2}, {2, 2, 5}, {4}, {4, 5}})
      .literalIntInput(/*operandIndex*/ 4, {0, 1, 0, 1}, DataType::INT32, {4})
      .composite(&kMultiLoraMatmulBackwardGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_get_rows_bp)
  // get_rows_bp.cpp: input0 (gradOutput rows) scatter-ADDs into a
  // zero-initialized gradInput table at input1's (indices) row positions --
  // the same axis-0 single-coordinate addressing as scatter_add, just with
  // no real base/data operand (dataOperand == -1, the zero-seed exception
  // scatter_nd's own ADD monoid already uses at ND depth). direction is
  // SCATTER (it writes updatesOperand's values into the output at
  // indexOperand's positions), not GATHER, even though this op is itself
  // the backward pass of a GATHER-direction op (gather/embedding_lookup).
  // llm_compat_ops.cpp:120,122: DECLARE_TYPES(get_rows_bp) accepts only
  // ALL_FLOATS at input 0/output 0 (input 1's indices are ALL_INTS, index 1,
  // not checked here); narrowed from categoryRow()'s KDT_COMMON_TYPES default.
  require(categoryRow({"get_rows_bp", DATA_MOVEMENT, 2, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                        IndexMovement{IndexDirection::SCATTER, IndexMonoid::ADD, /*indexOperand*/ 1,
                                      /*dataOperand*/ -1, /*shapeOperand*/ -1, /*updatesOperand*/ 0,
                                      /*axis*/ 0, /*indexDepth*/ 0}})
      .alias("embedding_lookup_bp").iArgDefault("num_rows", 0, 4)
      .notes("Zero table then locked scatter ADD of input0 gradient rows by input1 indices; stable duplicate order")
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gather_bp)
  // gather_bp.cpp:49 CUSTOM_OP_IMPL(gather_bp,3,1,...,-2). Inputs: 0 = forward input's shape
  // (ALL_INTS values, output shape via DECLARE_SHAPE_FN gather_bp.cpp:93), 1 = indices (ALL_INTS),
  // 2 = gradOut (ALL_FLOATS), optional 3 = axis tensor, else iArg 0 (REQUIRE gather_bp.cpp:58).
  // Helper cpu/gather_bp.cpp:74-126: dInput[.., d, ..] = sum over index positions k with
  // indices[k]==d, in ascending k, of gradOut[.., k.., ..]; out-of-range index contributes nothing (ADR 0128).
  // That is a zero-seeded single-axis ADD scatter: updatesOperand 2, indexOperand 1, dataOperand -1,
  // shapeOperand 0 (the value-dependent output shape). Dtypes derive from the live DECLARE_TYPES.
  // The native axis is the call's, so the row axis is -1: dispatchScatterIndexProgram
  // (IndexedWriteStageHooks.cpp) resolves it per call from the axis tensor's held value or iArg 0 and the
  // single-axis scatter program addresses that output axis (ScatterIndexOperands::axis). A call whose axis tensor
  // the plan produces declines: its value is not the dispatch's to hold. The ADD fold accumulates HALF/BFLOAT16 in
  // FLOAT32 and rounds once, as gather_bp.cpp stages a narrow floating gradient into its accumulator type.
  require(categoryRow({"gather_bp", DATA_MOVEMENT, 3, MatmulExpansion::NONE, LayoutExpansion::NONE,
                        LayoutBoundaryRule::CONSTANT, ConstantGenExpansion::NONE, SourceCoordKind::INDIRECT,
                        IndexMovement{IndexDirection::SCATTER, IndexMonoid::ADD, /*indexOperand*/ 1,
                                      /*dataOperand*/ -1, /*shapeOperand*/ 0, /*updatesOperand*/ 2,
                                      /*axis*/ -1, /*indexDepth*/ 0}})
      // gather_bp REQUIRE_TRUEs an axis (IArg 0, or input 3; gather_bp.cpp): a sample call without one is refused
      // before any kernel runs. The sample gathers along axis 0; the row's IndexMovement axis stays -1 (the call's).
      .iArgDefault("axis", 0, 0)
      .notes("Zero-seeded ascending ADD scatter of input2 rows by input1 indices along the call's gather axis")
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_cumsum)
  {
    // Plain ADD scan of input0 (ScanArgSpec's own defaults: monoid ADD,
    // dataOperandIndex 0, expansion NONE), matching cumsum.cpp exactly.
    // cumsum.cpp's DECLARE_TYPES allows {ALL_FLOATS, ALL_INTS} on input0 and
    // output independently (helpers::prefix converts each input element into
    // the output's accumulator with sd_cast and scans in the output type) --
    // no BOOL, unlike categoryRow()'s KDT_COMMON_TYPES default, which this
    // overrides.
    ScanArgSpec scan;
    // prefix_ scans in AggregateType's wrapping twin (helpers/cpu/prefix.cpp, cuda/prefix.cu): modulo 2^bits.
    require(categoryRow({"cumsum", KernelCategory::SCAN, 1}).scanArgs(scan)
        .integerOverflow(IntegerOverflow::MODULAR)
        .iArgDefault("exclusive", 0, 0).iArgDefault("reverse", 1, 0)
        .notes("ADD scan of input0; axes input1 or iArgs[2:]; no axis input and no trailing iArgs scans the whole flattened array")
        .registerSpec(&err));
  }
  {
    // cumsum_bp's own dataOperandIndex=-1 means the row's inputType/outputType
    // bind to gradOut/output, not the original x -- and cumsum.cpp:111-118
    // restricts gradOut (input slot 2) and the output to {ALL_FLOATS} only;
    // the {ALL_FLOATS, ALL_INTS} allowance on inputs 0/1 covers the original
    // x (shape only, never re-scanned) and the axes, not the scanned payload.
    // So this row is float-only, overriding categoryRow()'s KDT_COMMON_TYPES
    // default: there is no integer scan payload here to add.
    ScanArgSpec scan;
    scan.negateReverse = true;
    scan.dataOperandIndex = -1;  // last input: gradO follows optional axes
    require(categoryRow({"cumsum_bp", KernelCategory::SCAN, 2}).scanArgs(scan)
        .integerOverflow(IntegerOverflow::MODULAR)
        .iArgDefault("exclusive", 0, 0).iArgDefault("reverse", 1, 0)
        .notes("ADD scan of last input, same exclusive and inverted reverse; axes input1 or iArgs[2:]")
        .variadicArityRule(VariadicArityRule::WIDTH3_SPLIT_2_1)
        .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_cumprod)
  {
    // cumprod.cpp:67-78: input0 is DataType::ANY at the descriptor level, and
    // setSameMode(true) + the output list {ALL_FLOATS, ALL_INTS} + the op's own
    // REQUIRE_TRUE(input==output dtype) admit every float and integer storage,
    // as cumsum -- no BOOL. Admission derives from the native dtype mask
    // (kernelCoverageNativeDtypeMask), not categoryRow()'s KDT_COMMON_TYPES
    // default. An integer MUL scan wraps modulo 2^w (helpers/prefix.h).
    ScanArgSpec scan;
    scan.monoid = ScanMonoid::MUL;
    require(categoryRow({"cumprod", KernelCategory::SCAN, 1}).scanArgs(scan)
        .iArgDefault("exclusive", 0, 0).iArgDefault("reverse", 1, 0)
        .notes("MUL scan of input0; axes input1 or iArgs[2:]; no axis input and no trailing iArgs scans the whole flattened array")
        .registerSpec(&err));
  }
  {
    // cumprod_bp (cumprod.cpp) is not a single fold: P = exclusive cumprod(x)
    // (an ordinary exclusive MUL scan, same direction as the row's own
    // `reverse`), then S = the affine fold of (x, gradOut -- the last input,
    // broadcast when it is a scalar) in the opposite accumulation direction
    // with the same exclusivity, and the output is P*S -- never a division
    // by x, so a zero anywhere in x is exact (ScanExpansion::CUMPROD_BP,
    // ScanContract.h, states this composite; ScanStageHooks.h's
    // scan_stage::AFFINE_FOLD is its fold step; `monoid` is unused for it,
    // the expansion names both passes directly). cumprod.cpp's descriptor
    // admits {ALL_FLOATS, ALL_INTS} for the gradient and the output (and,
    // transitively, this row's scanned payload): the division-free P*S is exact
    // in any ring, so an integer gradient wraps modulo 2^w. Admission derives
    // from the native dtype mask, not categoryRow()'s KDT_COMMON_TYPES default.
    ScanArgSpec scan;
    scan.dataOperandIndex = 0;   // x: the forward MUL rescan's data operand
    scan.gradOperandIndex = -1;  // last input: gradOut follows optional axes
    scan.expansion = ScanExpansion::CUMPROD_BP;
    // The division-free P*S runs in AggregateType's wrapping twin (prefix.cpp cumprodBpScan): modulo 2^bits.
    require(categoryRow({"cumprod_bp", KernelCategory::SCAN, 2}).scanArgs(scan)
        .integerOverflow(IntegerOverflow::MODULAR)
        .iArgDefault("exclusive", 0, 0).iArgDefault("reverse", 1, 0)
        .notes("P=exclusive cumprod(x); S=affine fold of (x,gradO) opposite direction, same exclusive (gradO broadcast if scalar); output P*S, never a division; axes input1 or iArgs[2:]")
        .variadicArityRule(VariadicArityRule::WIDTH3_SPLIT_2_1)
        .registerSpec(&err));
  }
  {
    // cumprod_bp_scan (cumprod.cpp:195-230) is the raw S term of cumprod_bp's
    // own P*S factoring WITHOUT the multiply by P: exactly helpers/prefix.h's
    // cumprodBpScan and no other computation. One scan_stage::AFFINE_FOLD of
    // (x, gradOut -- the last input, broadcast when it is a scalar) in the
    // opposite accumulation direction with the same exclusivity, storing S
    // itself; no prefix-product stage and no scratch (ScanExpansion::
    // CUMPROD_BP_SCAN, ScanContract.h). Same input convention as cumprod_bp
    // and the same {ALL_FLOATS, ALL_INTS} gradient/output list (cumprod.cpp's
    // cumprod_bp_scan descriptor); admission derives from the native dtype mask,
    // not categoryRow()'s KDT_COMMON_TYPES default.
    ScanArgSpec scan;
    scan.dataOperandIndex = 0;   // x: the recurrence's a-component operand
    scan.gradOperandIndex = -1;  // last input: gradOut follows optional axes
    scan.expansion = ScanExpansion::CUMPROD_BP_SCAN;
    require(categoryRow({"cumprod_bp_scan", KernelCategory::SCAN, 2}).scanArgs(scan)
        .integerOverflow(IntegerOverflow::MODULAR)
        .iArgDefault("exclusive", 0, 0).iArgDefault("reverse", 1, 0)
        .notes("raw S of cumprod_bp's P*S factoring: affine fold of (x,gradO) opposite direction, same exclusive (gradO broadcast if scalar), stored without multiplying by P; axes input1 or iArgs[2:]")
        .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_simpo_loss)
  {
    // simpo_loss.cpp:47-79. Inputs {chosenLP, rejectedLP} [batch]; output scalar; T_ARG(0)=beta, T_ARG(1)=gamma.
    // loss = (1/N) * sum_i softplus(-diff_i), diff_i = beta*((chosen_i - rejected_i) - gamma), N = batch.
    // softplus(z) = max(z,0) + log1p(exp(-|z|)) with z = -diff matches native's two-branch form exactly.
    require(KernelSpecBuilder("simpo_loss")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(2)
                .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
                .scalar("beta", 0, 0.5, true)
                .scalar("gamma", 1, 0.25, true)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{4}, {4}})
                // A loss over every element (simpo_loss.cpp:56-77, a rank-0 output, :89-93): no axes operand or
                // argument. Input 1 is rejectedLP, a data operand, never an axes list (INPUT_THEN_IARGS would read it
                // as one). The op declares no bArgs, so BARG keeps dims false: native's rank-0 scalar.
                .reduceArgs({ReduceAxesArg::ALL_AXES, ReduceKeepDimsArg::BARG})
                .reduction3([](ExprGraph& g) { return g.c(0.0); },
                            [](ExprGraph& g) {
                              const Expr beta = g.scalarParam(0);
                              const Expr gamma = g.scalarParam(1);
                              const Expr diff = beta * ((g.input(1) - g.input(2)) - gamma);
                              const Expr z = g.unary(ExprOp::NEG, diff);
                              const Expr softplusZ =
                                  sdMax(z, g.c(0.0)) +
                                  g.unary(ExprOp::LOG1P, g.unary(ExprOp::EXP, g.unary(ExprOp::NEG, abs(z))));
                              return g.input(0) + softplusZ;
                            },
                            [](ExprGraph& g) { return g.input(0) / g.input(1); })
                .reduceBlock(reduceKernelBlock())
                .registerSpec(&err));
  }
#endif  // NOT_EXCLUDED(OP_simpo_loss)
#if NOT_EXCLUDED(OP_simpo_loss_bp)
  {
    // simpo_loss.cpp:98-134. Inputs {chosenLP, rejectedLP, gradOut}; outputs {dChosenLP, dRejectedLP}.
    KernelTypeSignature floating;
    floating.inputs.assign(3, KDT_FLOAT_TYPES);
    floating.sameInputTypes = false;  // native DECLARE_TYPES admits each input's own ALL_FLOATS
    floating.output = KDT_FLOAT_TYPES;
    // helpers/simpo_loss.h: every operand widens from its own float type to the PROMOTED compute type (DOUBLE when
    // any input is DOUBLE, FLOAT32 otherwise); each output is stored in its likeInput's type (the shape fn).
    floating.compute = KernelComputeType::PROMOTED;
    floating.bodyDescribes = true;
    require(KernelSpecBuilder("simpo_loss_bp")
                .category(KernelCategory::TERNARY_ELEMENTWISE)
                .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_BACKWARD)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(3)
                // gradOut is one value: helpers/cpu/simpo_loss.cpp:43 reads its element 0 whatever its length (:93
                // THROWs an empty one), never a value per position.
                .alignments({KernelOperandAlignment::SAME_SHAPE, KernelOperandAlignment::SAME_SHAPE,
                             KernelOperandAlignment::FIRST_ELEMENT})
                .indexSpaceInput(0)
                .scalar("beta", 0, 0.5, true)
                .scalar("gamma", 1, 0.25, true)
                // N = chosenLP.length (:39), whatever gradOut holds: a unit denominator (-1), rounded to output 0's
                // storage X as native's static_cast<X>(double(length)) (HALF 2049 is 2048).
                .scalarLengthRatio("batch", /*numeratorInput=*/0, /*denominatorInput=*/-1)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{4}, {4}, {1}})
                .signature(floating)
                .bodyOutputs(
                    [](ExprGraph& g) {
                      const Expr beta = g.scalarParam(0);
                      const Expr gamma = g.scalarParam(1);
                      const Expr n = g.scalarParam(2);
                      const Expr diff = g.binary(ExprOp::MUL, beta,
                          g.binary(ExprOp::SUB, g.binary(ExprOp::SUB, g.input(0), g.input(1)), gamma));
                      const Expr scale = g.binary(ExprOp::DIV, g.binary(ExprOp::MUL, g.input(2), beta), n);
                      // diff >= 0: e = exp(-diff), sigmoid(-diff) = e / (1 + e); else 1 / (1 + exp(diff)).
                      const Expr eNeg = g.unary(ExprOp::EXP, g.unary(ExprOp::NEG, diff));
                      const Expr sigPos = g.binary(ExprOp::DIV, eNeg, g.binary(ExprOp::ADD, g.c(1.0), eNeg));
                      const Expr ePos = g.unary(ExprOp::EXP, diff);
                      const Expr sigNeg = select(g.binary(ExprOp::CMP_GE, diff, g.c(0.0)), sigPos,
                                                 g.binary(ExprOp::DIV, g.c(1.0), g.binary(ExprOp::ADD, g.c(1.0), ePos)));
                      const Expr dChosen = g.binary(ExprOp::MUL, scale, sigNeg);
                      return std::vector<Expr>{dChosen, g.unary(ExprOp::NEG, dChosen)};
                    },
                    {KernelOutputSpec{/*likeInput=*/0}, KernelOutputSpec{/*likeInput=*/1}})
                .registerSpec(&err));
  }
#endif  // NOT_EXCLUDED(OP_simpo_loss_bp)
#if NOT_EXCLUDED(OP_softmax_cross_entropy_loss_with_logits)
  // softmaxCrossEntropyWithLogits.cpp:32-89: -labels * log_softmax(logits) summed over classesDim (iArg 0, default
  // -1). Composite of log_softmax, neg, multiply and reduce_sum (kSoftmaxCrossEntropyLossWithLogitsGraph, RowGraph.cpp).
  // Admitted at rank 2 only (RowGraph::rank); the native op accepts any rank.
  require(categoryRow({"softmax_cross_entropy_loss_with_logits", REDUCTION, 2})
      .iArgDefault("classesDim", 0, -1)
      .sampleInputShapes({{4, 5}, {4, 5}})
      .composite(&kSoftmaxCrossEntropyLossWithLogitsGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_softmax_cross_entropy_loss_with_logits_grad)
  // softmaxCrossEntropyWithLogits.cpp:119-186: dLdp = softmax*sum(labels, classesDim) - labels; dLdl = -log_softmax.
  // Two outputs (dLdp, dLdl) from kSoftmaxCrossEntropyLossWithLogitsGradGraph (RowGraph.cpp). Rank 2 only (RowGraph::rank).
  require(categoryRow({"softmax_cross_entropy_loss_with_logits_grad", REDUCTION, 2})
      .iArgDefault("classesDim", 0, -1)
      .sampleInputShapes({{4, 5}, {4, 5}})
      .composite(&kSoftmaxCrossEntropyLossWithLogitsGradGraph)
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_mean_sqerr_loss)
  require(categoryRow({"mean_sqerr_loss", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .notes("E=storageRound((p-label)^2) (ONE round, over the EXACT difference -- SquaredSubtract fuses sub+square into one native op); EWeighted=storageRound(E*weights); modes NONE/SUM/MEAN_BY_WEIGHT/MEAN_BY_NONZERO_WEIGHT_COUNT; scalar or same-rank broadcast weights; divideNoNan")
      .lossReductionAuthored({0, 1, 2, &meanSqErrLossProgram})
      // Loss always folds every element of its data operand to a scalar (never a partial-axis
      // reduce), the same shape native's generic reduce kernels fold in -- reduceKernelBlock() is
      // the same block LEGACY_REDUCE_SAME rows (reduce_sum etc.) already register. Required by
      // kernel_templates::nativeLossOrder (KernelTemplates.h) for any lane that resolves a
      // GRID/block order rather than hardcoding a single-block assumption.
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
  require(categoryRow({"mean_sqerr_loss_grad", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      // meanSqErr.cpp:219-224: diff is allocated on predictions->shapeInfo() (so it inherits
      // predictions' storage dtype), then diff.applyScalar(..., dLdp) writes into dLdp, whose
      // dtype is pinned to ALL_FLOATS by the op's own DECLARE_TYPES output restriction. An
      // integer predictions/labels sample made diff integer-typed and dLdp float-typed, and
      // NDArray::applyScalarArr's target-type check threw "wrong type of target array !" --
      // over-admission from categoryRow()'s KDT_COMMON_TYPES default, not a construction gap.
      // Narrowed to KDT_FLOAT_TYPES to match what this op actually executes (DECLARE_TYPES for
      // predictions/labels inputs 0/2 narrowed to ALL_FLOATS to match, meanSqErr.cpp).
      .notes("Three outputs dp,dw,dl=-dp; dp=storageRound(p-label)*2 (diff rounds ONCE, direct wide store); dw's own E=storageRound(storageRound(p-label)^2) (diff rounds AGAIN before being squared -- NOT the forward row's single storageRound((p-label)^2) over the exact difference, since this op's diff is its own separately stored array reused for both dp and dw, where forward's SquaredSubtract never materializes diff alone); mode0 uses mode1 gradient; dw reduces broadcast axes; mean scalar-weight dw=0")
      .lossReductionAuthored({0, 1, 2, &meanSqErrLossProgram, 3})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_absolute_difference_loss)
  require(categoryRow({"absolute_difference_loss", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .notes("|p-label|*weights; modes NONE/SUM/MEAN_BY_WEIGHT/MEAN_BY_NONZERO_WEIGHT_COUNT; scalar or same-rank broadcast weights; divideNoNan; same LossReductionContract as mean_sqerr_loss, element program swapped to |diff|/sign(diff)")
      .lossReductionAuthored({0, 1, 2, &absoluteDifferenceLossProgram})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
  require(categoryRow({"absolute_difference_loss_grad", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      // absoluteDifference.cpp:240-244: E is allocated on predictions->shapeInfo() (inherits
      // predictions' storage dtype), then E.applyTransform(Sign, dLdp) writes into dLdp, pinned
      // to ALL_FLOATS by this op's own DECLARE_TYPES output restriction. An INT32
      // predictions/FLOAT output sample made E integer-typed, and
      // NDArray::applyTransform's SameOps target-type check threw "target array must have the
      // same data type as original array" -- over-admission from categoryRow()'s
      // KDT_COMMON_TYPES default. Narrowed to KDT_FLOAT_TYPES (DECLARE_TYPES for predictions/
      // labels inputs 0/2 narrowed to ALL_FLOATS to match, absoluteDifference.cpp).
      .notes("Three outputs dp,dw,dl=-dp; mode0 uses mode1 gradient; dp uses sign(p-label); dw reduces broadcast axes; mean scalar-weight dw=0")
      .lossReductionAuthored({0, 1, 2, &absoluteDifferenceLossProgram, 3})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_hinge_loss)
  require(categoryRow({"hinge_loss", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .notes("relu(1-z*p)*weights where z=2*label-1; modes NONE/SUM/MEAN_BY_WEIGHT/MEAN_BY_NONZERO_WEIGHT_COUNT; scalar or same-rank broadcast weights; divideNoNan; dE/dl asymmetric (not -dE/dp), element program supplies its own dElementDLabels")
      .lossReductionAuthored({0, 1, 2, &hingeLossProgram})
      // Same reasoning as mean_sqerr_loss above: required by
      // kernel_templates::nativeLossOrder for any lane (Triton/Vulkan/CPU-MLIR)
      // that resolves a block order instead of hardcoding one. Missing this
      // call made every streamed-loss-reduction lane fail post-admission with
      // "states no reduction block to fold in" (ADR-0141 admission/build
      // mismatch) for every dtype/reduction-mode/weights-shape combination.
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
  require(categoryRow({"hinge_loss_grad", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      // hingeLoss.cpp:236-259: negZ (labels' dtype) * gradientMask (logits'/predictions' dtype)
      // writes into dLdp, pinned to ALL_FLOATS by this op's own DECLARE_TYPES output
      // restriction. An INT32 logits/labels sample made negZ and gradientMask both
      // integer-typed, and execPairwiseTransform's matching-dtype check threw "X type: INT32 Y
      // type: INT32 Z type: FLOAT" -- over-admission from categoryRow()'s KDT_COMMON_TYPES
      // default. Narrowed to KDT_FLOAT_TYPES (DECLARE_TYPES for predictions/labels inputs 0/2
      // narrowed to ALL_FLOATS to match, hingeLoss.cpp).
      .notes("Three outputs dp,dw,dl; dp=-z*mask, dl=-2*p*mask where mask=step(E>0); dp and dl share the identical weighting epilogue; dw reduces broadcast axes; mean scalar-weight dw=0")
      .lossReductionAuthored({0, 1, 2, &hingeLossProgram, 3})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_huber_loss)
  // The probe seeds the required tArg0 (delta) the loss program reads.
  require(categoryRow({"huber_loss", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .sampleTArgs({1.0})
      .notes("delta is tArg0 (no default; row requires it); q=min(|p-label|,delta); E=0.5*q^2+(|diff|-q)*delta, weights as in mean_sqerr_loss; modes NONE/SUM/MEAN_BY_WEIGHT/MEAN_BY_NONZERO_WEIGHT_COUNT; divideNoNan")
      .lossReductionAuthored({0, 1, 2, &huberLossProgram})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
  require(categoryRow({"huber_loss_grad", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      // huberLoss.cpp: diff is allocated on predictions->shapeInfo() and predictions - labels runs through
      // execPairwiseTransform's matching-dtype check, so an integer predictions/labels sample cannot run
      // -- the same over-admission the mean_sqerr/absolute_difference/hinge grad rows narrowed away.
      // Narrowed to KDT_FLOAT_TYPES (DECLARE_TYPES for inputs 0/2 narrowed to ALL_FLOATS to match).
      .sampleTArgs({1.0})
      .notes("Three outputs dp,dw,dl=-dp; dp=q*sign(p-label); delta is tArg0; dw reduces broadcast axes; mean scalar-weight dw=0")
      .lossReductionAuthored({0, 1, 2, &huberLossProgram, 3})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_log_poisson_loss_grad)
  // compute_full_loss (iArg 1) must be 0; a nonzero value fails closed (LossReductionContract.cpp reject).
  require(categoryRow({"log_poisson_loss_grad", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .iArgDefault("compute_full_loss", 1, 0)
      // Native DECLARE_TYPES admits ANY inputs; an integer/bool input is widened once to the gradients' float
      // type (log_poisson_loss.cpp, after validation), so every native input type has a program here.
      .notes("Three outputs dp,dw,dl: dp=storageRound(exp(c))-z, dl=-c (dE/dz); c=log_predictions (input 0), z=labels (input 2); compute_full_loss=0 only; mode0 uses mode1 gradient; dw reduces broadcast axes; mean scalar-weight dw=0")
      .lossReductionAuthored({0, 1, 2, &logPoissonLossProgram, 3})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_log_loss)
  // The probe seeds the required tArg0 (epsilon) the loss program reads.
  require(categoryRow({"log_loss", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .sampleTArgs({1e-7})
      .notes("epsilon is tArg0 (no default; row requires it); E=-label*log(p+eps)-(1-label)*log1p(eps-p), weights as in mean_sqerr_loss; modes NONE/SUM/MEAN_BY_WEIGHT/MEAN_BY_NONZERO_WEIGHT_COUNT; divideNoNan; dE/dl asymmetric (not -dE/dp), element program supplies its own dElementDLabels")
      .lossReductionAuthored({0, 1, 2, &logLossProgram})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
  require(categoryRow({"log_loss_grad", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      // logLoss.cpp: every intermediate is allocated on predictions->shapeInfo() and labels meets them in
      // same-dtype pairwise kernels, so an integer predictions/labels sample cannot run -- the same
      // over-admission the mean_sqerr/absolute_difference/hinge grad rows narrowed away. Narrowed to
      // KDT_FLOAT_TYPES (DECLARE_TYPES for inputs 0/2 narrowed to ALL_FLOATS to match).
      .sampleTArgs({1e-7})
      .notes("Three outputs dp,dw,dl; dp=(1-label)/(1+eps-p)-label/(p+eps), dl=log((1+2*eps)/(p+eps)-1); epsilon is tArg0; dp and dl share the identical weighting epilogue; dw reduces broadcast axes; mean scalar-weight dw=0")
      .lossReductionAuthored({0, 1, 2, &logLossProgram, 3})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_log_poisson_loss)
  // compute_full_loss (iArg 1) must be 0; a nonzero value fails closed (LossReductionContract.cpp reject).
  require(categoryRow({"log_poisson_loss", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .iArgDefault("compute_full_loss", 1, 0)
      .notes("E=storageRound(exp(c)-z*c), c=log_predictions (input 0), z=labels (input 1), exp clamped to [-88,88] (sdExp); compute_full_loss=0 only; modes NONE/SUM/MEAN_BY_WEIGHT/MEAN_BY_NONZERO_WEIGHT_COUNT; scalar or same-rank broadcast weights; divideNoNan")
      .lossReductionAuthored({0, 1, 2, &logPoissonLossProgram})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_sigm_cross_entropy_loss)
  // sigmCrossEntropy.cpp: INPUT(0) logits, INPUT(1) weights, INPUT(2) labels -> the {0,1,2} triple.
  // tArg0 is labelSmoothing (0 = off).
  require(categoryRow({"sigm_cross_entropy_loss", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .sampleTArgs({0.0})
      .notes("labelSmoothing is tArg0 (0 = off); E = max(x,0) - x*y + log1p(exp(-|x|)) with y the smoothed labels labels*(1-ls)+0.5*ls; modes NONE/SUM/MEAN_BY_WEIGHT/MEAN_BY_NONZERO_WEIGHT_COUNT; dE/dl = -x*(1-ls) is asymmetric (not -dE/dp), element program supplies its own dElementDLabels")
      .lossReductionAuthored({0, 1, 2, &sigmCrossEntropyLossProgram})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
  require(categoryRow({"sigm_cross_entropy_loss_grad", REDUCTION, 3}).iArgDefault("reduction", 0, 0)
      .sampleTArgs({0.0})
      .notes("Three outputs dp,dw,dl; dp = sigmoid(x) - smoothed labels, dl = x*(ls-1), dw reduces broadcast axes; reduction mode 0 promoted to weighted_sum upstream; labelSmoothing is tArg0")
      .lossReductionAuthored({0, 1, 2, &sigmCrossEntropyLossProgram, 3})
      .reduceBlock(reduceKernelBlock())
      .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_distillation_kl_loss)
  // distillation_kl_loss.cpp:27-50: studentLogits/teacherLogits must be rank 2
  // [N,V] or rank 3 [B,S,V] with equal length; temperature/alpha are read via
  // block.getTArguments()->size() > N guards that already default to 4.0/0.5
  // (distillation_kl_loss.cpp:32-33), so no .scalar() is required -- only real
  // (non-degenerate) sample shapes, so the probe exercises the actual rank-2
  // contract rather than the row-default extent-1 fallback.
  // distillation_kl_loss.cpp:56-59: DECLARE_TYPES accepts only ALL_FLOATS at
  // input 0/output 0 (input 2's hard labels allow ALL_INTS too, index 2, not
  // checked here); narrowed from categoryRow()'s KDT_COMMON_TYPES default.
  // Input 1 is teacherLogits, a second DATA operand -- never an axes list, so
  // ALL_AXES (no axes operand at all) is the correct mode, not LAST_AXIS (which
  // this row used previously only to stop input 1 being misread as an axes
  // list -- see ReduceAxesArg's INPUT_THEN_IARGS default). LAST_AXIS also made
  // describeReduceContractCore compute decodedLength from the last axis alone,
  // which happened to equal outputLength=1 only by the keepDims-length
  // coincidence documented on ReduceAxesArg::ALL_AXES; it diverges the moment
  // the sample shape's last axis isn't itself length 1, which is exactly the
  // DELEGATION_ROW_SAMPLE_UNRESOLVED "the output holds 1 elements, the
  // reduction yields 4" the catalog gate reported for the {4,6} sample below.
  // BARG reads bArg0, deterministically false for this row (it declares zero
  // bArgs) -- never the temperature tArg LAST_AXIS's keepDims default could
  // accidentally read. With ALL_AXES+BARG, decodedLength is always 1, matching
  // native's true scalar output (distillation_kl_loss.cpp's DECLARE_SHAPE_FN
  // always returns ConstantShapeHelper::scalarShapeInfo, independent of rank).
  // The central program is NormExpansion::DISTILLATION_KL (NormContract.cpp's distillationProgram,
  // a ROW-STATISTICS normalization): each row's statistics fold through ordinary NormProgram
  // passes over the two data operands, and the rows fold (NormProgram::rowFolds) is the scalar
  // loss. Folding two independent data operands through temperature-scaled log-softmax is not a
  // single-stream REDUCE/1 monoid, which is why the row states a norm expansion, not a reduction
  // triple; it stays a REDUCTION row (a loss folded to a scalar; the op declares
  // OP_TRAIT_REDUCTION), and KernelSpec::validate admits this one norm expansion on that category.
  // reduceBlock(distillationRowBlock()) is kdRowStatsKernel's block, native CPU folds through the
  // same declared tree (helpers/cpu/distillation_kl_loss.cpp via RowBlockFold.h), and the rows
  // fold's tree is distillationLossBlock() (nativeNormRowsOrder). reduceArgs stays: it is how the
  // row's sample decodes its axes and keepDims for the REDUCE-side consumers that read every
  // REDUCTION row (the catalog's axes gate), never a second program. No vendor normalization
  // primitive writes a scalar from per-row statistics, so the vendors decline (NormRegion.cpp's
  // classifyNormRegionKind) and the whole-space lanes decline with the primitive they lack (admitNorm).
  require(categoryRow({"distillation_kl_loss", REDUCTION, 2})
      .reduceArgs({ReduceAxesArg::ALL_AXES, ReduceKeepDimsArg::BARG})
      .normExpansion(NormExpansion::DISTILLATION_KL)
      .reduceBlock(distillationRowBlock())
      .notes("rank2/3 row log-softmaxes at tArg0 temperature(default4), alpha=tArg1(default0.5); optional hard labels; math = DistillationKlTemplates.h; per-row statistics through distillationRowBlock's tree, rows through distillationLossBlock's, on every backend; accumulates in DOUBLE for double logits else FLOAT32")
      .sampleInputShapes({{4, 6}, {4, 6}})
      .registerSpec(&err));
  // distillation_kl_loss_grad.cpp:66-86: same rank/length contract as the
  // forward op, plus gradient outputs sized to the logits length (framework-
  // allocated from DECLARE_SHAPE_FN, not a declared input). DECLARE_TYPES
  // (same file:100-103) is the same ALL_FLOATS-at-input0/output0 contract.
  // FUSED_LLM, not REDUCTION, unlike the forward row just above: DECLARE_SHAPE_FN
  // (same file:105-107) returns CONSTANT(inputShape->at(0))/at(1) -- two FULL-shape
  // outputs (dS, dT), each the shape of a logits operand, not a value reduced down
  // an axis the way the forward row's scalar loss is. ReduceContract.h's
  // ReducePass/ReduceProgram vocabulary (and reduceOutputCount/reduceOutputRows,
  // ReduceContract.cpp) describes only the latter shape; a REDUCTION-category row
  // here would enter reduceAxesAdmissionReason/describeReduceContractFor with no
  // reduction triple or expansion AND the wrong output count ("a reduction has a
  // data input and 1 output(s)") for a row that never had one to declare. The
  // central program is NormExpansion::DISTILLATION_KL_BP (NormContract.cpp's
  // distillationBackwardProgram, the forward's ROW-STATISTICS normalization read back
  // per element): the SAME per-row passes as the forward (distillationRowPasses), then the
  // student's gradient as the epilogue (output 0) and the teacher's as the one parameter
  // gradient (output 1), each stored as the program computes it. It is an ordinary
  // single-stage row kernel -- no rows fold -- so the row keeps its FUSED_LLM category and
  // KernelSpec::validate admits the norm expansion on it (normExpansionIsRowStatistics).
  // reduceBlock(distillationRowBlock()) is kdRowStatsKernel's block, the forward row's own,
  // and native CPU folds through the same declared tree. No vendor normalization primitive
  // writes a gradient from per-row statistics of two operands (NormRegion.cpp's
  // classifyNormRegionKind), and the whole-space lanes decline with the primitive they lack
  // (admitNorm).
  // kernelCategoryTrait(FUSED_LLM) is 0 (categoryRow below), so this needs no
  // change to the op's own addTraits() (OP_TRAIT_REDUCTION there stays accurate
  // to the op's real semantics; the category trait check is one-directional, the
  // same reasoning LINEAR_SOLVE's own doc comment gives for OP_TRAIT_FULLY_WRITING).
  require(categoryRow({"distillation_kl_loss_grad", FUSED_LLM, 2})
      .normExpansion(NormExpansion::DISTILLATION_KL_BP)
      .reduceBlock(distillationRowBlock())
      .notes("Student and teacher gradient outputs; same temperature/alpha/hard-label contract and accumulator as forward; math = DistillationKlTemplates.h; the forward's per-row statistics (distillationRowBlock's tree) read back at every element")
      .sampleInputShapes({{4, 6}, {4, 6}})
      .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_assign)
  // assign(x, y) broadcasts y into x's shape (broadcastApply of the Assign
  // functor, d2), so the output is input 1. A one-input assign copies x; it
  // binds fewer tensors than the row reads, and a backend declines it.
  // DECLARE_TYPES(assign) (assign.cpp) allows ALL_INTS/ALL_FLOATS/BOOL/
  // ALL_STRINGS on both operands, and the native helpers (helpers/cpu/cuda
  // assign.cpp, assignImpl_/assignCudaLauncher) dispatch BUILD_DOUBLE_SELECTOR
  // over SD_COMMON_TYPES (bool+int+float; FP8 and strings go through their own
  // assignFp8_/string-array paths, neither reachable through this row's plain
  // g.input(1) body). KDT_COMMON_TYPES is the exact KDT mirror of
  // SD_COMMON_TYPES. The body is a pure copy of input 1, so it describes bool
  // storage exactly as it describes every float and integer type, and the
  // bool signature is body-described. Every lane keeps its own
  // independent dtype-admission gate on top of this row-level mask (e.g.
  // AclMetadataLane::bindTypes declines anything outside
  // {FLOAT32,INT32,BOOL,HALF,BFLOAT16} with its own reason string), so
  // widening here only changes what gets a chance to run, not what any lane
  // actually accepts.
  require(KernelSpecBuilder("assign")
              .category(IDENTITY)
              .inputs(2)
              .dtypes(KDT_COMMON_TYPES)
              .signature(builtinNativeFloatSignature(2))
              .signature(builtinIntegerSignature(2))
              .signature(builtinDescribedBoolSignature(2, "assign on bool storage"))
              .signature([] {
                // assign.cpp:162-168 lists FLOAT8 / FLOAT8_E5M2 on both inputs and the output: an FP8 output is a
                // storage copy over UINT8 views of the same bytes (assign.cpp:89-94), so every code (e5m2 NaN
                // payloads, -0) is copied bit for bit. The body is a value read, which a lane runs through a FLOAT32
                // compute and back; that round trip does not keep every e5m2 NaN payload, so the copy is declared
                // here and not described until a storage-word program states it.
                KernelTypeSignature fp8Copy;
                fp8Copy.inputs = {KDT_FP8_TYPES, KDT_FP8_TYPES};
                fp8Copy.sameInputTypes = true;
                fp8Copy.output = KDT_FP8_TYPES;
                fp8Copy.outputRule = KernelOutputRule::SAME_AS_INPUT0;
                fp8Copy.compute = KernelComputeType::NATIVE_FLOAT;
                fp8Copy.bodyDescribes = false;
                fp8Copy.note = "FP8 storage copy over UINT8 views (assign.cpp:89-94): bit-exact, not a value round trip";
                return fp8Copy;
              }())
              .body([](ExprGraph& g) { return g.input(1); })
              .registerSpec(&err));
#endif
  // identity and stop_gradient copy x in its own storage type (z->assign(x),
  // same mode); an in-place invocation writes nothing.
#if NOT_EXCLUDED(OP_identity)
  require(forwardingRow("identity").registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_stop_gradient)
  require(forwardingRow("stop_gradient").registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_ones_as)
  require(fillAsRow("ones_as", 1.0).registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_zeros_as)
  require(fillAsRow("zeros_as", 0.0).registerSpec(&err));
#endif

  // ── Predicates: comparisons and logical ops, BOOL out ──
  // DECLARE_COMPARISON_OP: Z(d1 OP d2) in x's type. A 16-bit float compares
  // through float, which holds it exactly; not_equals is unordered (NaN != x).
#if NOT_EXCLUDED(OP_greater)
  require(binaryPredicateRow("greater", COMPARISON, kComparisonTraits)
              .body([](ExprGraph& g) { return g.input(0) > g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_greater_equal)
  require(binaryPredicateRow("greater_equal", COMPARISON, kComparisonTraits)
              .body([](ExprGraph& g) { return g.input(0) >= g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_less)
  require(binaryPredicateRow("less", COMPARISON, kComparisonTraits)
              .body([](ExprGraph& g) { return g.input(0) < g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_less_equal)
  require(binaryPredicateRow("less_equal", COMPARISON, kComparisonTraits)
              .body([](ExprGraph& g) { return g.input(0) <= g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_equals)
  require(binaryPredicateRow("equals", COMPARISON, kComparisonTraits)
              .body([](ExprGraph& g) { return eq(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_not_equals)
  require(binaryPredicateRow("not_equals", COMPARISON, kComparisonTraits)
              .body([](ExprGraph& g) { return ne(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
  // ── BOOLEAN_OP scalar compares (eq/neq/gt/gte/lt/lte_scalar): element 0 of each operand, scalar BOOL out ──
  // BooleanOp::execute writes 1.0 for EQ_TRUE else 0.0 into a rank-0 BOOL output (BooleanOp.cpp:121-124).
  // Each comparison node carries the native read's type as its computeType scope (setNodePolicy): an unscoped CMP_*
  // orders in the walk's compute (KernelExprEmitter.h:2910), which under the INTEGRAL signature is an integer order
  // over the FLOAT32/DOUBLE converts -- native compares the float reads, so the comparison itself is float-scoped.
#if NOT_EXCLUDED(OP_eq_scalar)
  // eq_scalar.cpp:34: x->e<double>(0) == y->e<double>(0). Every storage type; each operand converts to DOUBLE first
  // (native reads double), stated the way neq_scalar below states its FLOAT32 read: a float/bool predicate signature
  // and an integer one (a BOOL-output predicate takes NATIVE_FLOAT or INTEGRAL compute, KernelSpec.cpp:966-978).
  require(KernelSpecBuilder("eq_scalar")
              .category(COMPARISON)
              .traits(kComparisonTraits)
              .inputs(2)
              .dtypes(KDT_COMMON_TYPES)
              .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(predicateSignature(2, KDT_INTEGER_TYPES))
              .alignments({KernelOperandAlignment::FIRST_ELEMENT, KernelOperandAlignment::FIRST_ELEMENT})
              .requiredOutputRank(0)
              .body([](ExprGraph& g) {
                Expr cmp = eq(g.convert(g.input(0), DataType::DOUBLE), g.convert(g.input(1), DataType::DOUBLE));
                g.setNodePolicy(cmp, DataType::DOUBLE, false);
                return cmp;
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_neq_scalar)
  // neq_scalar.cpp:34: x->e<float>(0) != y->e<float>(0). Each operand converts to FLOAT32 first; unordered (NaN != x).
  require(KernelSpecBuilder("neq_scalar")
              .category(COMPARISON)
              .traits(kComparisonTraits)
              .inputs(2)
              .dtypes(KDT_COMMON_TYPES)
              .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(predicateSignature(2, KDT_INTEGER_TYPES))
              .alignments({KernelOperandAlignment::FIRST_ELEMENT, KernelOperandAlignment::FIRST_ELEMENT})
              .requiredOutputRank(0)
              .body([](ExprGraph& g) {
                Expr cmp = ne(g.convert(g.input(0), DataType::FLOAT32), g.convert(g.input(1), DataType::FLOAT32));
                g.setNodePolicy(cmp, DataType::FLOAT32, false);
                return cmp;
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gt_scalar)
  // gt_scalar.cpp:34: x->e<float>(0) > y->e<float>(0).
  require(KernelSpecBuilder("gt_scalar")
              .category(COMPARISON)
              .traits(kComparisonTraits)
              .inputs(2)
              .dtypes(KDT_COMMON_TYPES)
              .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(predicateSignature(2, KDT_INTEGER_TYPES))
              .alignments({KernelOperandAlignment::FIRST_ELEMENT, KernelOperandAlignment::FIRST_ELEMENT})
              .requiredOutputRank(0)
              .body([](ExprGraph& g) {
                Expr cmp = g.convert(g.input(0), DataType::FLOAT32) > g.convert(g.input(1), DataType::FLOAT32);
                g.setNodePolicy(cmp, DataType::FLOAT32, false);
                return cmp;
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_gte_scalar)
  // gte_scalar.cpp:34: x->e<float>(0) >= y->e<float>(0).
  require(KernelSpecBuilder("gte_scalar")
              .category(COMPARISON)
              .traits(kComparisonTraits)
              .inputs(2)
              .dtypes(KDT_COMMON_TYPES)
              .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(predicateSignature(2, KDT_INTEGER_TYPES))
              .alignments({KernelOperandAlignment::FIRST_ELEMENT, KernelOperandAlignment::FIRST_ELEMENT})
              .requiredOutputRank(0)
              .body([](ExprGraph& g) {
                Expr cmp = g.convert(g.input(0), DataType::FLOAT32) >= g.convert(g.input(1), DataType::FLOAT32);
                g.setNodePolicy(cmp, DataType::FLOAT32, false);
                return cmp;
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_lt_scalar)
  // lt_scalar.cpp:34: x->e<float>(0) < y->e<float>(0).
  require(KernelSpecBuilder("lt_scalar")
              .category(COMPARISON)
              .traits(kComparisonTraits)
              .inputs(2)
              .dtypes(KDT_COMMON_TYPES)
              .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(predicateSignature(2, KDT_INTEGER_TYPES))
              .alignments({KernelOperandAlignment::FIRST_ELEMENT, KernelOperandAlignment::FIRST_ELEMENT})
              .requiredOutputRank(0)
              .body([](ExprGraph& g) {
                Expr cmp = g.convert(g.input(0), DataType::FLOAT32) < g.convert(g.input(1), DataType::FLOAT32);
                g.setNodePolicy(cmp, DataType::FLOAT32, false);
                return cmp;
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_lte_scalar)
  // lte_scalar.cpp:34: x->e<float>(0) <= y->e<float>(0).
  require(KernelSpecBuilder("lte_scalar")
              .category(COMPARISON)
              .traits(kComparisonTraits)
              .inputs(2)
              .dtypes(KDT_COMMON_TYPES)
              .signature(predicateSignature(2, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(predicateSignature(2, KDT_INTEGER_TYPES))
              .alignments({KernelOperandAlignment::FIRST_ELEMENT, KernelOperandAlignment::FIRST_ELEMENT})
              .requiredOutputRank(0)
              .body([](ExprGraph& g) {
                Expr cmp = g.convert(g.input(0), DataType::FLOAT32) <= g.convert(g.input(1), DataType::FLOAT32);
                g.setNodePolicy(cmp, DataType::FLOAT32, false);
                return cmp;
              })
              .registerSpec(&err));
#endif
  // pairwise / broadcast And, Or, Xor without params.
#if NOT_EXCLUDED(OP_boolean_and)
  require(binaryPredicateRow("boolean_and", LOGICAL, kLogicalTraits)
              .body([](ExprGraph& g) { return logicalAnd(truthy(g.input(0)), truthy(g.input(1))); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_boolean_or)
  require(binaryPredicateRow("boolean_or", LOGICAL, kLogicalTraits)
              .body([](ExprGraph& g) { return logicalOr(truthy(g.input(0)), truthy(g.input(1))); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_boolean_xor)
  require(binaryPredicateRow("boolean_xor", LOGICAL, kLogicalTraits)
              .body([](ExprGraph& g) {
                auto a = truthy(g.input(0));
                auto b = truthy(g.input(1));
                return logicalOr(logicalAnd(logicalNot(a), b), logicalAnd(a, logicalNot(b)));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_boolean_not)
  // applyTransform(BoolOps::Not) over BOOL x: !static_cast<bool>(x).
  require(KernelSpecBuilder("boolean_not")
              .category(LOGICAL)
              .traits(kUnaryTraits | ops::OP_TRAIT_LOGICAL)
              .inputs(1)
              .dtypes(KDT_BOOL)
              .signature(predicateSignature(1, KDT_BOOL))
              .body([](ExprGraph& g) { return logicalNot(truthy(g.input(0))); })
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_Where)
  // The three-input Where: z = cond != (C)0 ? x : y, copying x or y
  // unchanged. Operands that broadcast into z run _whereElementWise; a rank-1
  // condition that does not, one flag per dim-0 slice of x, runs the TAD form.
  // The one-input form returns coordinates and binds too few inputs.
  {
    KernelSpecBuilder where("Where");
    where.compactionProgram(KernelSpec::CompactionKind::WHERE_COORDINATES)
        .category(TERNARY)
        .traits(kernelCategoryTrait(TERNARY) | ops::OP_TRAIT_FULLY_WRITING)
        .inputs(3)
        // Every value type the body-described signatures below cover, as for
        // select: `dtypes` is the coverage registry's swept set, so a
        // float-only mask hid the integer and BOOL Where cells every lane
        // really compiles from it.
        .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL);
    for (const KernelTypeSignature& signature : truthSelectionSignatures()) where.signature(signature);
    require(where.alignments({Align::TRAILING_ELSE_LEADING, Align::TRAILING, Align::TRAILING})
                .body([](ExprGraph& g) { return select(truthy(g.input(0)), g.input(1), g.input(2)); })
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_select)
  // select(cond, x, y): z = cond != (C)0 ? x : y, copying x or y unchanged.
  // The condition, of any type, has x's shape or holds one flag per dim-0
  // slice, read in its own C order; x, y and z share one shape and one type.
  {
    KernelSpecBuilder selection("select");
    selection.category(TERNARY)
        .traits(kernelCategoryTrait(TERNARY) | ops::OP_TRAIT_FULLY_WRITING)
        .inputs(3)
        // Every value type the body-described signatures below cover -- the v1
        // consumer mask tracks this row's described set exactly (KernelSpec.cpp's
        // dtype-mask/described-types validate() check). `dtypes` also drives
        // the ADR-0141 per-lane coverage sweep (KernelLaneCoverage.h), which
        // reports every (lane, row, dtype) cell as EMIT, SUPPLY or DECLINE with
        // its cause (KernelLaneCoverageTest). CPU-MLIR, Vulkan, MLX, Triton,
        // OpenVINO, NVRTC and PTX EMIT every cell of this row; ACL, oneDNN
        // Graph, NNAPI and StableHLO DECLINE its integer and BOOL cells.
        .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL);
    // The condition types are Where's (truthSelectionSignatures): the two rows
    // are one selection and differ only in how the condition aligns.
    for (const KernelTypeSignature& signature : truthSelectionSignatures()) selection.signature(signature);
    require(selection.alignments({Align::LEADING, Align::SAME_SHAPE, Align::SAME_SHAPE})
                .body([](ExprGraph& g) { return select(truthy(g.input(0)), g.input(1), g.input(2)); })
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_prelu)
  // helpers::prelu: z = x < 0 ? x * alpha : x, compared and multiplied in
  // AggregateType<promote_type<X, A>>, rounded once into x's type. alpha is
  // reshaped over the shared axes in iArgs (helpers::preluAlphaShape), then
  // broadcast from the right.
  require(KernelSpecBuilder("prelu")
              .category(BINARY)
              .traits(kBinaryTraits | ops::OP_TRAIT_ACTIVATION)
              .inputs(2)
              .dtypes(KDT_FLOAT_TYPES)
              .signature(promotedSignature(2))
              .alignments({Align::TRAILING, Align::SHARED_AXES})
              .body([](ExprGraph& g) { return leakyReluEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_prelu_bp)
  // prelu_bp(x, alpha, dLdO) -> (dLdI, dLdA), prelu.cpp:102-176. Per element (AccT = promote(X, A)):
  // x < 0 gives dLdI = X(dLdO * alpha) and contributes dLdO * x to dLdA; otherwise dLdI = dLdO and
  // nothing accumulates (a NaN x takes this branch). dLdA is summed over the axes alpha shares
  // (preluAlphaShape from the iArgs), in alpha's type. dLdO and dLdI take x's type (:122-125).
  {
    auto builder = KernelSpecBuilder("prelu_bp").category(REDUCTION).inputs(3).dtypes(KDT_FLOAT_TYPES)
                       .alignments({KernelOperandAlignment::TRAILING, KernelOperandAlignment::SHARED_AXES,
                                    KernelOperandAlignment::SCALAR_OR_SAME_SHAPE})
                       .indexSpaceInput(0);
    const uint32_t floatTypes[] = {KDT_F16, KDT_BF16, KDT_F32, KDT_F64};
    for (const uint32_t xType : floatTypes) {
      // x and dLdO share one float type; alpha is any float type.
      KernelTypeSignature signature;
      signature.inputs = {xType, KDT_FLOAT_TYPES, xType};
      signature.sameInputTypes = false;
      // dLdI takes x's type and dLdA alpha's (prelu.cpp:122-125): under SAME_AS_INPUT0 each output of the multi-output
      // body takes its likeInput's type ({0, false} -> x, {1, true} -> alpha).
      signature.output = xType;
      signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
      signature.compute = KernelComputeType::PROMOTED;
      signature.bodyDescribes = true;
      builder.signature(signature);
    }
    require(builder.bodyOutputs([](ExprGraph& g) {
                     auto x = g.input(0);
                     auto alpha = g.input(1);
                     auto dLdO = g.input(2);
                     auto negative = x < 0.0;
                     // dLdA folds from native's +0 AccT seed (activations.cpp:199): + 0.0 turns a -0 term into +0
                     // and leaves every other term, and every sum of terms, unchanged.
                     return std::vector<Expr>{select(negative, storageRound(dLdO * alpha), dLdO),
                                              select(negative, dLdO * x, g.c(0.0)) + 0.0};
                   },
                   {{0, false}, {1, true}})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_biasadd)
  // helpers::addBias: z = x + static_cast<X>(b), in x's type -- a float X is
  // pinned to x's own storage via convertedOperandSignature below. biasadd's
  // DECLARE_TYPES (bias_add.cpp) admits {ALL_FLOATS, ALL_INTS} for both
  // inputs and the output, and addBias_ is instantiated over SD_NUMERIC_TYPES
  // x SD_NUMERIC_TYPES on CPU and CUDA (an integer conv2d/deconv2d takes its
  // bias through it). One shared integer type is described by
  // builtinIntegerSignature; its add is sd_wrapping_add, so it wraps modulo
  // 2^bits (MODULAR). Mixed integer pairs are not described; native runs
  // them. The rank-1 bias runs along the channel dimension: 1 when bArg 0
  // (NCHW) is set, else the last.
  require(KernelSpecBuilder("biasadd")
              .category(BINARY)
              .traits(kBinaryTraits)
              .inputs(2)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(convertedOperandSignature(KDT_F16))
              .signature(convertedOperandSignature(KDT_BF16))
              .signature(convertedOperandSignature(KDT_F32))
              .signature(convertedOperandSignature(KDT_F64))
              .signature(builtinIntegerSignature(2))
              .integerOverflow(IntegerOverflow::MODULAR)
              .alignments({Align::TRAILING, Align::CHANNEL})
              .body([](ExprGraph& g) { return g.input(0) + g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_swish_mul)
  // swish_mul_bp(x, y, dL/dz) -> (dL/dx, dL/dy) for z = silu(x) * y, y
  // broadcast into x's shape (siluAndMulBackwardElement): with s = sigmoid(x),
  // dL/dx = dL/dz * y * s * (1 + x * (1 - s)) and dL/dy = dL/dz * x * s, summed
  // over the axes y broadcasts along. Each gradient has its input's type;
  // dL/dz has x's shape.
  require(KernelSpecBuilder("swish_mul_bp")
              .category(BINARY)
              .traits(kBinaryTraits | ops::OP_TRAIT_BACKWARD)
              .inputs(3)
              .dtypes(KDT_FLOAT_TYPES)
              .signature(promotedSignature(3))
              .alignments({Align::TRAILING, Align::TRAILING, Align::SAME_SHAPE})
              .bodyOutputs(
                  [](ExprGraph& g) {
                    auto x = g.input(0);
                    auto y = g.input(1);
                    auto gradOut = g.input(2);
                    auto s = sigmoid(x);
                    return std::vector<Expr>{gradOut * y * s * (1.0 + x * (1.0 - s)), gradOut * x * s};
                  },
                  {{0, false}, {1, true}})
              .registerSpec(&err));
#endif

  // ── Expression rows: declarables whose kernel is one functor ──
  // Each binds the functor's equation (KernelSpecBuiltinRegistration.h or a
  // KernelExpr helper), the same one the functor's legacy row binds, so the
  // math is stated once whichever identity a slot carries.
#if NOT_EXCLUDED(OP_square)
  // applyScalar(scalar::Pow, 2): sd_pow with the exponent as a T.
  require(unaryExpressionRow("square", kUnaryTraits)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegralSignature(1, kBuiltinIntegralFunctor))
              // Integer T: p_pow<T>'s declared saturation contract (platformmath.h), max(T) beyond the range.
              .integerOverflow(IntegerOverflow::SATURATE)
              .body([](ExprGraph& g) { return pow(g.input(0), g.c(2.0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_Log1p)
  // sdLog1p(x) under the NATIVE_FLOAT contract. An integer-storage x is the
  // transform_float idiom every one-argument float functor accepts
  // natively: it converts to the output's independent float type (OUTPUT
  // compute) before the same body runs, rather than needing its own
  // integer-storage equation. Admission for that int-input case is matched
  // directly against integerInputFloatOutputSignature's own input mask
  // (KernelExprEmitter.cpp's signatureCovers) and never consults .dtypes(),
  // so .dtypes() itself stays SD_FLOAT_TYPES only: it is the "v1 consumer"
  // mask (KernelSpec::validate's describedUniformTypes check), which must
  // name only storage types with a homogeneous all-T signature. Log1p has
  // no int-in/int-out equation -- every int input converts to a float
  // output -- so int bits do not belong in .dtypes() even though the
  // signature admits an int input (contrast Floor just below, which keeps
  // int in .dtypes() because builtinIntegerSignature gives it a genuine
  // int-in/int-out identity).
  require(strictExpressionRow("Log1p", kUnaryTraits)
              .signature(integerInputFloatOutputSignature(1))
              // INC-b676396d13bd: at x == -1 a HALF/BF16 Log1p takes p_log's epsilon substitute for its zero
              // argument, round_T(log(round_T(1e-5))), which a wider run rounded down does not reproduce.
              .ladderDivergence(0, -1.0, KDT_F16 | KDT_BF16, "INC-b676396d13bd")
              .body([](ExprGraph& g) { return sdLog1p(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_Floor)
  // p_floor is the identity on integer storage, as FLOOR is under INTEGRAL.
  require(unaryExpressionRow("Floor", kUnaryTraits)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinBoolSignature(1, "identity on bool storage"))
              .body([](ExprGraph& g) { return floor(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_selu)
  require(strictExpressionRow("selu", kActivationTraits)
              .body([](ExprGraph& g) { return seluEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_softplus)
  require(strictExpressionRow("softplus", kActivationTraits)
              .body([](ExprGraph& g) { return softplus(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_softsign)
  require(strictExpressionRow("softsign", kActivationTraits)
              .body([](ExprGraph& g) { return softSignEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_hardtanh)
  require(strictExpressionRow("hardtanh", kActivationTraits)
              .body([](ExprGraph& g) { return hardTanhEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_relu6)
  // applyScalar(scalar::RELU6, tArg 0): the required threshold as a T.
  // An integer threshold truncates to T, as roundToStorage does under INTEGRAL.
  require(unaryExpressionRow("relu6", kActivationTraits)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinBoolSignature(1, kBuiltinBoolFunctor))
              .scalar("threshold", 0, 0.0, true)
              .body([](ExprGraph& g) { return relu6Equation(g.input(0), storageRound(g.scalarParam(0))); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_ema_update)
  {
    // ema_update (generic/nn/ema_update.cpp:30-40; helpers/{cpu,cuda}/ema_update):
    // output[i] = decay * shadow[i] + (1 - decay) * model[i], decay = T_ARG(0) (default 0.999), evaluated in
    // the PROMOTED type of model and shadow and narrowed once to the output type. Input 0 = model, input 1 =
    // shadow. Same shape, no broadcast.
    KernelTypeSignature emaCompute;
    emaCompute.inputs.assign(2, KDT_FLOAT_TYPES);
    emaCompute.output = KDT_FLOAT_TYPES;
    // ALL_FLOATS per input, so the inputs need not share one dtype: each widens from its own type.
    emaCompute.sameInputTypes = false;
    emaCompute.compute = KernelComputeType::PROMOTED;
    emaCompute.bodyDescribes = true;
    require(KernelSpecBuilder("ema_update")
                .category(KernelCategory::BINARY_ELEMENTWISE)
                // DECLARE_TYPES(ema_update)'s own addTraits(): a same-position blend of two same-shape operands
                // (BINARY_ELEMENTWISE, which does not promise broadcasting; native does not broadcast).
                .traits(ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(2)
                .signature(emaCompute)
                .scalar("decay", 0, 0.999)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 17}, {3, 17}})
                .notes("Exponential moving average blend: decay * shadow + (1 - decay) * model, evaluated in the "
                       "PROMOTED type and narrowed once to the output type. decay is T_ARG(0), default 0.999.")
                .body([](ExprGraph& g) {
                  const Expr decay = g.scalarParam(0);
                  return decay * g.input(1) + (g.c(1.0) - decay) * g.input(0);
                })
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_ema_update_bp)
  {
    // ema_update_bp (generic/nn/ema_update.cpp:54-65; helpers/cpu/ema_update.cpp:45-60): inputs 0 model,
    // 1 shadow, 2 gradOutput. dLdModel = (1 - decay) * g, dLdShadow = decay * g. Neither output reads the
    // model or shadow values. Each output keeps the storage type and shape of its matching input.
    KernelTypeSignature emaGradCompute;
    emaGradCompute.inputs.assign(3, KDT_FLOAT_TYPES);
    emaGradCompute.output = KDT_FLOAT_TYPES;
    // ALL_FLOATS per input, so the inputs need not share one dtype: each widens from its own type to the
    // PROMOTED type over model, shadow and gradOutput (helpers/{cpu,cuda} emaUpdateBp).
    emaGradCompute.sameInputTypes = false;
    emaGradCompute.compute = KernelComputeType::PROMOTED;
    emaGradCompute.bodyDescribes = true;
    require(KernelSpecBuilder("ema_update_bp")
                .category(KernelCategory::BINARY_ELEMENTWISE)
                // DECLARE_TYPES(ema_update_bp)'s own addTraits(): no BINARY_ELEMENTWISE, because native does not broadcast.
                .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_BACKWARD)
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(3)
                .signature(emaGradCompute)
                .indexSpaceInput(2)
                .scalar("decay", 0, 0.999)
                .sampleInputShapes(std::vector<std::vector<int64_t>>{{3, 17}, {3, 17}, {3, 17}})
                .notes("EMA gradient map: dLdModel = (1 - decay) * gradOutput, dLdShadow = decay * gradOutput, "
                       "evaluated in the PROMOTED type and narrowed once per output. decay is T_ARG(0), default 0.999.")
                .bodyOutputs([](ExprGraph& g) {
                               const Expr decay = g.scalarParam(0);
                               const Expr grad = g.input(2);
                               return std::vector<Expr>{(g.c(1.0) - decay) * grad, decay * grad};
                             },
                             {{0, false}, {1, false}})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_scale)
  // llm_compat_ops.cpp: applyScalar(scalar::Multiply, tArg 0) over ALL_FLOATS
  // with the optional factor (default 1.0) converted to T before the multiply.
  // That default is the op's no-tArg meaning, a plain copy, so the sample
  // passes its own factor (sampleTArgs), exact in every float type.
  require(unaryExpressionRow("scale", kUnaryTraits)
              .signature(builtinNativeFloatSignature(1))
              .scalar("scale", 0, 1.0)
              .sampleTArgs({2.5})
              .body([](ExprGraph& g) { return g.input(0) * storageRound(g.scalarParam(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_cast_and_scale)
  // transforms/cast_and_scale.cpp:36-69 (CUSTOM_OP_IMPL), DECLARE_TYPES :84-91 (numeric + BOOL in and out, no strings).
  // T_ARG(0) = scale (required). Target dtype = INT_ARG(0) via DECLARE_SHAPE_FN :71-82; the output array's dtype selects the
  // signature (ANY_IN_MASK). Native: input converted to the output type Z, then multiplied by scale converted to Z.
  // Partial row: integer/bool-output cross-type combinations are a proved gap (see draft note), not written here.
  KernelTypeSignature floatOutput;
  floatOutput.inputs = {KDT_FLOAT_TYPES};
  floatOutput.output = KDT_FLOAT_TYPES;
  floatOutput.outputRule = KernelOutputRule::ANY_IN_MASK;
  floatOutput.compute = KernelComputeType::OUTPUT;
  floatOutput.bodyDescribes = true;
  floatOutput.note = "cast to the float output type, then scale in that type's NATIVE_FLOAT contract";
  // .dtypes() is the v1 consumer mask of homogeneous all-T signatures (see Log1p above): only the float types have
  // one here. Integer and bool inputs stay admitted through their own signatures (signatureCovers matches those
  // masks directly and never consults .dtypes()), so no admitted input type is dropped.
  require(unaryExpressionRow("cast_and_scale", kUnaryTraits)
              .dtypes(KDT_FLOAT_TYPES)
              .signature(floatOutput)
              .signature(integerInputFloatOutputSignature(1))
              .signature(builtinBoolSignature(1, kBuiltinBoolFunctor))
              // cast_and_scale.cpp:88-89 lists FLOAT8 / FLOAT8_E5M2 on its input and its output (its own FP8 path,
              // not a legalization). Native converts with assign (float8's own rounding conversion, assign.cpp:89-94)
              // and scales with applyScalar(Multiply) in the output's type (cast_and_scale.cpp:58, :65-66); for an
              // FP8 output that multiply runs on FP8 storage, an equation no body here describes yet, so both
              // directions are declared, not described.
              .signature([] {
                KernelTypeSignature fp8Input;
                fp8Input.inputs = {KDT_FP8_TYPES};
                fp8Input.output = KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL | KDT_FP8_TYPES;
                fp8Input.outputRule = KernelOutputRule::ANY_IN_MASK;
                fp8Input.compute = KernelComputeType::OUTPUT;
                fp8Input.bodyDescribes = false;
                fp8Input.note = "FP8 input: assign into the output's type, then the output-type scalar multiply";
                return fp8Input;
              }())
              .signature([] {
                KernelTypeSignature fp8Output;
                fp8Output.inputs = {KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL};
                fp8Output.output = KDT_FP8_TYPES;
                fp8Output.outputRule = KernelOutputRule::ANY_IN_MASK;
                // float8_e4m3 / float8_e5m2 assign(double) round once through floatRoundedToOdd (float8.h:487, :666)
                // and every other input is exact in FLOAT32 over the FP8 range, so the cast is the exact input value
                // rounded once into FP8; the FP8 x FP8 scale product is exact in FLOAT32 and DOUBLE alike. DOUBLE
                // states that without narrowing a DOUBLE input to the FP8 output's FLOAT32 compute.
                fp8Output.compute = KernelComputeType::DOUBLE;
                fp8Output.bodyDescribes = false;
                fp8Output.note = "FP8 output: float8 rounding conversion, then applyScalar(Multiply) on FP8 storage";
                return fp8Output;
              }())
              // DECLARE_SHAPE_FN reads the required target dtype INT_ARG(0) (cast_and_scale.cpp:75); FLOAT32
              // (DataTypeUtils::fromInt ordinal 5), the same sample target the cast row declares.
              .iArgDefault("dtype", 0, 5)
              // The required scale's default is only the sample's tArg: scale 1 is a plain cast.
              .scalar("scale", 0, 1.5, true)
              .body([](ExprGraph& g) { return g.input(0) * storageRound(g.scalarParam(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_lrelu)
  // applyScalar(scalar::LeakyRELU, alpha) with alpha read as a double (tArg 0,
  // default 0.01) and converted to T directly (ops.h's LeakyRELU: `auto alpha =
  // static_cast<Z>(d2)`; lrelu.cpp's `double alpha = ... : 0.01`): no float
  // intermediate, so the plain scalar (storage-rounded) states that for every
  // float storage type, including DOUBLE, which must keep the un-rounded double.
  require(unaryExpressionRow("lrelu", kActivationTraits)
              .signature(floatSubsetSignature(1, KDT_F32 | kNonFloat32Types))
              .scalar("alpha", 0, 0.01)
              .body([](ExprGraph& g) { return leakyReluEquation(g.input(0), storageRound(g.scalarParam(0))); })
              .registerSpec(&err));
#endif
  // ── Integer ops: IntAnd / IntOr / IntXor (d2 op d1), ShiftLeft (d1 << d2),
  // ShiftRight (d1 >> d2) and toggle_bits' ~x, each in the shared integer type.
  // The shift count is unsigned at T's width (ops.h sdShiftLeft / sdShiftRight),
  // so a negative count is a count of bits(T) or more, which saturates to
  // SHL / SHR's 0 or sign fill. ──
#if NOT_EXCLUDED(OP_bitwise_and)
  require(integerExpressionRow("bitwise_and", BINARY, kBinaryTraits, 2)
              .body([](ExprGraph& g) { return bitAnd(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_bitwise_or)
  require(integerExpressionRow("bitwise_or", BINARY, kBinaryTraits, 2)
              .body([](ExprGraph& g) { return bitOr(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_bitwise_xor)
  require(integerExpressionRow("bitwise_xor", BINARY, kBinaryTraits, 2)
              .body([](ExprGraph& g) { return bitXor(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_shift_bits)
  require(integerExpressionRow("shift_bits", BINARY, kBinaryTraits, 2)
              // sdShiftLeft: x * 2^n modulo 2^bits, a count >= bits(T) gives 0 -- its low bits at any wider T too.
              .integerOverflow(IntegerOverflow::MODULAR)
              .body([](ExprGraph& g) { return shiftLeft(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rshift_bits)
  require(integerExpressionRow("rshift_bits", BINARY, kBinaryTraits, 2)
              .body([](ExprGraph& g) { return shiftRight(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
  // cyclic_shift_bits / cyclic_rshift_bits: bit-exact against platformmath.h's
  // sdRotateBits<T> (count read as an unsigned T, masked to the type's own
  // width -- a count of 0 is the identity). ROTL/ROTR are integral-only
  // (exprOpIsIntegralOnly). Most lanes need no statement of their own:
  // CPU-MLIR/NVRTC/PTX/Triton/Vulkan/OpenVINO/MLX all MAP (not supply)
  // SHL/SHR/BIT_AND/BIT_OR/BIT_NOT/SUB, so the unconditional INTEGRAL
  // composition (KernelExprMath.cpp's composeRotl/composeRotr) reaches those
  // mapped primitives directly. oneDNN Graph/ACL/NNAPI SUPPLY those same
  // primitives instead of mapping them, and ExprLaneTable::legality treats a
  // supplied op as illegal wherever it is reached -- composed sub-node
  // included, not only as a slot's sole top-level op -- so on those three
  // lanes the composition's expanded BIT_AND/SHL/SHR sub-nodes would fail
  // admission; each explicitly supplies ROTL and ROTR instead, which runs the
  // whole slot as a NativeSlotRegion over this op's own declarable, the same
  // fallback their neighboring BIT_AND/SHL/SHR/MUL_HI already use. StableHLO
  // has no integral-compute lowering and rejects BIT_AND/SHL/SHR outright, so
  // it explicitly rejects ROTL/ROTR too rather than failing one level deeper
  // during composition expansion.
#if NOT_EXCLUDED(OP_cyclic_shift_bits)
  require(integerExpressionRow("cyclic_shift_bits", BINARY, kBinaryTraits, 2)
              // A rotation is defined by T's own width (ROTL modulo bits(T)): WRAP.
              .integerOverflow(IntegerOverflow::WRAP)
              .body([](ExprGraph& g) { return g.binary(ExprOp::ROTL, g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_cyclic_rshift_bits)
  require(integerExpressionRow("cyclic_rshift_bits", BINARY, kBinaryTraits, 2)
              // A rotation is defined by T's own width (ROTR modulo bits(T)): WRAP.
              .integerOverflow(IntegerOverflow::WRAP)
              .body([](ExprGraph& g) { return g.binary(ExprOp::ROTR, g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_toggle_bits)
  // toggle_bits maps each input to its own output; the row is one such pair.
  require(integerExpressionRow("toggle_bits", UNARY, kUnaryTraits, 1)
              // ~x = -x - 1 modulo 2^bits: a bitwise complement commutes with truncation to T.
              .integerOverflow(IntegerOverflow::MODULAR)
              .body([](ExprGraph& g) { return bitNot(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_realdiv)
  // pairwise / scalar / broadcast Divide, the divide pilot's functor.
  // realdiv's own DECLARE_TYPES (realdiv.cpp) allows ANY/ANY input but
  // ALL_FLOATS-only output, so an integer x paired with a float (or
  // integer) y must widen into the division and store the quotient to the
  // output's own float type -- that is OUTPUT compute with a pure-float
  // output mask (integerOperand0IndependentOutputSignature), not PROMOTED:
  // PROMOTED's structural contract (KernelSpec::validate) requires every
  // input to already be within SD_FLOAT_TYPES, which a bare integer input
  // 0 is not. Admission for that int-x case matches directly against this
  // signature's own input mask (KernelExprEmitter.cpp's signatureCovers)
  // and never consults .dtypes(), so .dtypes() stays SD_FLOAT_TYPES only:
  // realdiv has no int-in/int-out equation, so int bits do not belong in
  // the "v1 consumer" mask (KernelSpec::validate's describedUniformTypes
  // check), even though the signature itself admits an int input 0.
  require(binaryExpressionRow("realdiv")
              .signature(builtinNativeFloatSignature(2))
              .signature(integerOperand0IndependentOutputSignature(KDT_INTEGER_TYPES | KDT_FLOAT_TYPES))
              .body([](ExprGraph& g) { return g.input(0) / g.input(1); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_floormod)
  // Over integer storage sd_fmod is exact in the storage type (platformmath.h p_fmod) and FMOD's
  // integer meaning is the same remainder, so the body states it.
  require(binaryExpressionRow("floormod")
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(2))
              .signature(builtinIntegerSignature(2))
              .signature(builtinBoolSignature(2, kBuiltinBoolFunctor))
              .body([](ExprGraph& g) { return floorModEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
  // ── Broadcastable declarables whose kernel is one pairwise functor over the
  // broadcast operands (applyPairwiseTransform / BroadcastHelper). The legacy
  // SCALAR tuple of the same functor binds the same equation. ──
#if NOT_EXCLUDED(OP_truncatediv)
  require(withTruncatingIntegralSignatures(binaryExpressionRow("truncatediv"))
              .body([](ExprGraph& g) { return truncateDivEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reversemod)
  require(withTruncatingIntegralSignatures(binaryExpressionRow("reversemod"))
              .body([](ExprGraph& g) { return truncateModEquation(g.input(1), g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_divide_no_nan)
  // The op rejects a bool divisor, so bool storage has no signature.
  require(binaryExpressionRow("divide_no_nan")
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(2))
              .signature(builtinIntegerSignature(2))
              .body([](ExprGraph& g) { return divideNoNanEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_xdivy)
  require(binaryExpressionRow("xdivy")
              .signature(builtinNativeFloatSignature(2))
              .body([](ExprGraph& g) { return xdivyEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_xlogy)
  require(binaryExpressionRow("xlogy")
              .signature(builtinNativeFloatSignature(2))
              .body([](ExprGraph& g) { return xlogyEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_xlog1py)
  require(binaryExpressionRow("xlog1py")
              .signature(builtinNativeFloatSignature(2))
              .body([](ExprGraph& g) { return xlog1pyEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_thresholdedrelu)
  // thresholdRelu_: x > (T)threshold ? x : 0, the threshold from tArg 0 (default 0).
  require(strictExpressionRow("thresholdedrelu", kActivationTraits)
              .scalar("threshold", 0, 0.0)
              .body([](ExprGraph& g) { return thresholdedReluEquation(g.input(0), g.scalarParam(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_squared_relu)
  // squaredRelu_: r = x > 0 ? x : 0; r * r. NaN and -0 give +0.
  require(strictExpressionRow("squared_relu", kActivationTraits)
              .body([](ExprGraph& g) {
                auto r = thresholdedReluEquation(g.input(0), g.c(0.0));
                return r * r;
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fused_gelu)
  // fusedGELU_: x * sigmoid(1.702 * x), rounded to T once; fusedGELU stages T
  // densely and assigns it into an output of any float type (Z(T(acc))).
  require(unaryExpressionRow("fused_gelu", kActivationTraits)
              .signature(builtinStagedFloatOutputSignature(1))
              .body([](ExprGraph& g) { return g.input(0) * fusedGeluSigmoid(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_cube)
  // applyTransform(transform::Cube) in same mode over any storage type.
  require(unaryExpressionRow("cube", kUnaryTraits)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              // Cube is sd_wrapping_mul twice (ops.h): an integer cube wraps modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinBoolSignature(1, kBoolIdentity))
              .body([](ExprGraph& g) { return cubeEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rint)
  // applyTransform(transform::Rint): p_rint, round half to even.
  require(strictExpressionRow("rint", kUnaryTraits)
              .body([](ExprGraph& g) { return g.unary(ExprOp::RINT, g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rationaltanh)
  require(strictExpressionRow("rationaltanh", kActivationTraits)
              .alias("rational_tanh")
              .body([](ExprGraph& g) { return rationalTanhEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rectifiedtanh)
  // RectifiedTanh: sd_max((T)0, sd_tanh<T, T>(x)), so NaN and -0 pass through.
  require(strictExpressionRow("rectifiedtanh", kActivationTraits)
              .alias("rectified_tanh")
              .body([](ExprGraph& g) { return sdMax(g.c(0.0), sdTanh(g.input(0))); })
              .registerSpec(&err));
#endif

  // ── Activation backprops: (x, dL/dz) -> dL/dx. Each body is the expression
  // the op's helper computes (legacy_helper.cpp, activations.cpp,
  // squared_relu.cpp, fused_llm_ops.cpp; sigmoid_bp, softplus_bp, elu_bp,
  // selu_bp and fused_gelu_bp through activation_gradients.h, silu_bp through
  // helpers::siluDerivative); the result rounds to T at the store. Select arms
  // pass dL/dz through bit-exact (hardtanh_bp included), while hardsigmoid_bp
  // multiplies dL/dz by its 0 / slope. ──
#if NOT_EXCLUDED(OP_relu)
  // relu_bp: x > cutoff ? dL/dz : 0 (relu.cpp, thresholdReluDerivative), with relu's optional cutoff tArg
  // (default 0, reluDerivative's x > 0). Native compares in double against the un-rounded cutoff, so the
  // cutoff resolves exactly as thresholdedrelu_bp's theta does (exactCompare, below).
  require(strictBackpropRow("relu_bp")
              .scalar("threshold", 0, 0.0, /*required=*/false, /*exactCompare=*/true)
              .body([](ExprGraph& g) { return select(g.input(0) > g.scalarParam(0), g.input(1), g.c(0.0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_relu6)
  // relu6Derivative: 0 < x < 6 ? dL/dz : 0.
  require(strictBackpropRow("relu6_bp")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                return select(logicalAnd(x > 0.0, x < 6.0), g.input(1), g.c(0.0));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_thresholdedrelu)
  // thresholdReluDerivative_: x > theta ? dL/dz : 0. Native compares in
  // double for every storage type (activations.cpp's CPU LAMBDA_TT casts _x
  // to double before the compare; relu.cu's CUDA GateGrad<T, double> casts x
  // to B = double the same way) -- before that fix, HALF/BFLOAT16 silently
  // narrowed both sides to float through their own operator> overloads
  // first, which is why this row used to need a HALF/BFLOAT16-vs-FLOAT32
  // signature split with the FLOAT32 half forced to DOUBLE compute. One
  // signature now covers every float storage type. theta's resolution is
  // exactCompare (ScalarParamSpec::exactCompare): it rounds
  // theta directly onto input(0)'s own storage grid, directed (floor, since
  // the body reads "x > theta") so the stored comparison agrees with
  // native's un-rounded double compare for every representable x, at any
  // lane's own compute width.
  require(backpropExpressionRow("thresholdedrelu_bp")
              .signature(floatSubsetSignature(2, KDT_F32 | kNonFloat32Types))
              .scalar("threshold", 0, 0.0, /*required=*/false, /*exactCompare=*/true)
              .body([](ExprGraph& g) { return select(g.input(0) > g.scalarParam(0), g.input(1), g.c(0.0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_sigmoid)
  // sigmoidDerivative: dL/dz * sd_sigmoidderivative<T, T>(x), restated as the
  // single bounded division dL/dz / (2 + exp(x) + exp(-x)) -- the identity
  // s*(1-s) == 1/(2+e^x+e^-x) -- instead of dL/dz * (s*(1-s)). On a device
  // that flushes subnormal arithmetic/transcendental results (e.g. Apple
  // Metal/MLX), s*(1-s) can itself round to a subnormal for large |x| and get
  // zeroed before the multiply, turning an infinite dL/dz into NaN instead of
  // the correctly-signed infinity native produces. sdExp's own [-88, 88]
  // clamp keeps each exp term inside (0, ~1.65e38], and at most one of
  // exp(x)/exp(-x) can be near that bound for any single x (they are
  // reciprocals), so the sum is always inside [4, ~1.65e38] -- never zero,
  // subnormal, or overflowing to infinity -- and dividing dL/dz by it
  // reproduces native's inf-gradient propagation exactly (IEEE's
  // inf / finite-nonzero == inf, one atomic result, never a rounded
  // standalone "1/denom" reciprocal first). EpilogueDescriptor.cpp's
  // matchSigmoidDerivativeDiv recognises this exact shape.
  // Native computes this expression: helpers::activation_gradient::sigmoid
  // (ops/declarable/helpers/activation_gradients.h), called by the CPU lambda
  // and the CUDA functor, in AggregateType<T> and rounded to T once.
  require(strictBackpropRow("sigmoid_bp")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                return g.input(1) / (g.c(2.0) + sdExp(x) + sdExp(-x));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_tanh)
  require(strictBackpropRow("tanh_bp")
              .body([](ExprGraph& g) { return g.input(1) * tanhDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rectifiedtanh)
  // rectifiedTanhDerivative: x > 0 ? dL/dz * sd_tanhderivative<T, T>(x) : 0.
  require(strictBackpropRow("rectifiedtanh_bp")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                return select(x > 0.0, g.input(1) * tanhDerivativeEquation(x), g.c(0.0));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_elu)
  // eluDerivative: alpha (tArg 0, default 1) is a double end to end
  // (elu.cpp's `const auto alpha = ... : 1.f` widens to double against
  // T_ARG(0); legacy_helper.cpp's eluDerivative_ takes `const double alpha`
  // and does `static_cast<T>(alpha)` directly, no float intermediate), so the
  // plain scalar (storage-rounded) states that for every float type,
  // including DOUBLE, which must keep the un-rounded double.
  // The x < 0 branch is (dL/dz / exp(-x)) * alpha, not dL/dz times
  // alpha*exp(x): that factor can round to a subnormal, which a device
  // flushing subnormal arithmetic results zeroes before the multiply, turning
  // an infinite dL/dz into NaN. dL/dz is divided before the multiply, so the
  // quotient is no larger than dL/dz and the only overflow is the gradient's
  // own ((dL/dz * alpha) / exp(-x) overflowed wherever |dL/dz * alpha| passed
  // the accumulator's largest value). exp's argument here is -x, positive throughout
  // the branch, so sdExp's [-88, 88] clamp keeps the divisor inside the
  // normal, non-overflowing [1, ~1.65e38] range and an infinite dL/dz stays an
  // infinity of the right sign. The divisor is the accumulator's exp, never
  // rounded to storage on its own: e^88 is finite in float, so HALF needs no
  // overflow cap here (expEquation's cap would hold the divisor at 65504 for
  // every x below about -11.09). EpilogueDescriptor.cpp's
  // matchDividedExpGradientBranch recognises this exact shape.
  // Native computes this expression: helpers::activation_gradient::elu
  // (ops/declarable/helpers/activation_gradients.h), called by the CPU lambda
  // and the CUDA functor, in AggregateType<T> and
  // rounded to T once.
  require(backpropExpressionRow("elu_bp")
              .signature(floatSubsetSignature(2, KDT_F32 | kNonFloat32Types))
              .scalar("alpha", 0, 1.0)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto gradO = g.input(1);
                auto alpha = storageRound(g.scalarParam(0));
                return select(x >= 0.0, gradO, storageRound((gradO / sdExp(-x)) * alpha));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_selu)
  // The x <= 0 branch divides first for the reasons elu_bp's does above
  // (alpha * lambda is 1.7581, so the product first overflowed for |dL/dz|
  // past FLT_MAX / 1.7581): (dL/dz / exp(-x)) * (alpha * lambda), exp's argument -x non-negative
  // throughout the branch, the divisor the accumulator's exp with no HALF
  // overflow cap. lambda, alpha and their product are each a T, as in
  // SELUDerivative. EpilogueDescriptor.cpp's matchDividedExpGradientBranch
  // recognises this exact shape; the x > 0 branch (dL/dz * lambda) is the
  // plain scale*gradO shape gradientBranch recognises.
  // Native computes this expression: helpers::activation_gradient::selu
  // (ops/declarable/helpers/activation_gradients.h), called by the CPU lambda
  // and the CUDA functor, in AggregateType<T> and
  // rounded to T once.
  require(strictBackpropRow("selu_bp")
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto gradO = g.input(1);
                auto lambda = storageRound(g.c(SELU_LAMBDA));
                auto alphaLambda = storageRound(storageRound(g.c(SELU_ALPHA)) * lambda);
                return select(x > 0.0, gradO * lambda, storageRound((gradO / sdExp(-x)) * alphaLambda));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_lrelu)
  // leakyReluDerivative: alpha (tArg 0, default 0.01) is a double end to end
  // (legacy_helper.cpp's leakyReluDerivative_ takes `const double alpha` and
  // does `static_cast<T>(alpha)` directly, no float intermediate), so the
  // plain scalar (storage-rounded) states that for every float type,
  // including DOUBLE, which must keep the un-rounded double; x < 0 ? alpha *
  // dL/dz : dL/dz.
  require(backpropExpressionRow("lrelu_bp")
              .signature(floatSubsetSignature(2, KDT_F32 | kNonFloat32Types))
              .scalar("alpha", 0, 0.01)
              .body([](ExprGraph& g) {
                auto y = g.input(1);
                return select(g.input(0) < 0.0, storageRound(g.scalarParam(0)) * y, y);
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_softplus)
  // softplusDerivative: dL/dz * sd_sigmoid<T, T>(x), restated as the single
  // bounded division dL/dz / (1 + exp(-x)) instead of dL/dz * sigmoid(x). On
  // a device that flushes subnormal arithmetic/transcendental results (e.g.
  // Apple Metal/MLX), sigmoid(x) can itself round to a subnormal for very
  // negative x and get zeroed before the multiply, turning an infinite
  // dL/dz into NaN instead of the correctly-signed infinity native produces.
  // sdExp's own [-88, 88] clamp keeps 1 + exp(-x) always inside the normal,
  // non-subnormal, non-overflowing [1, ~1.65e38] range (the "+1" floor alone
  // already rules out zero/subnormal; the clamp rules out overflow), so
  // dividing dL/dz by it reproduces native's inf-gradient propagation exactly
  // (IEEE's inf / finite-nonzero == inf, one atomic result, never a rounded
  // standalone "1/denom" reciprocal first). Deliberately built with sdExp
  // directly (the same un-rounded "1.0 + sdExp(-x)" denominator sigmoid()
  // itself already builds), not expEquation's HALF-overflow-cap wrapper, and
  // with no storageRound on the sum: EpilogueDescriptor.cpp's
  // EpilogueWalk::logisticArgument (reused here through the new
  // DIV-canonicalizing case in classifyActivationGradient, via
  // EpilogueWalk::reciprocalOf) matches the sum directly under the DIV it
  // synthesizes, and would not see through either an extra wrapper or an
  // extra rounding boundary at that exact node.
  // Native computes this expression: helpers::activation_gradient::softPlus
  // (ops/declarable/helpers/activation_gradients.h), called by the CPU lambda
  // and the CUDA functor, in AggregateType<T> and rounded to T once.
  require(strictBackpropRow("softplus_bp")
              .body([](ExprGraph& g) { return g.input(1) / (g.c(1.0) + sdExp(-g.input(0))); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_softsign)
  require(strictBackpropRow("softsign_bp")
              .body([](ExprGraph& g) { return g.input(1) * softSignDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_hardsigmoid)
  require(strictBackpropRow("hardsigmoid_bp")
              .body([](ExprGraph& g) { return g.input(1) * hardSigmoidDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_hardtanh)
  // hardTanhDerivative: -1 <= x <= 1 ? dL/dz : 0 -- a select, so an out-of-range
  // x gives +0 whatever dL/dz's sign (the closed-interval form the oneDNN helper
  // and both legacy helpers state).
  require(strictBackpropRow("hardtanh_bp")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                return select(logicalAnd(x >= -1.0, x <= 1.0), g.input(1), g.c(0.0));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_cube)
  // cubeDerivative_: dL/dz * ((T)3 * x * x). cube_bp reads dL/dz in x's type
  // and the helper selects over SD_FLOAT_TYPES.
  require(strictBackpropRow("cube_bp")
              .body([](ExprGraph& g) { return g.input(1) * cubeDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_rationaltanh)
  // rationalTanhDerivative_: dL/dz * RationalTanhDerivative(x).
  require(strictBackpropRow("rationaltanh_bp")
              .body([](ExprGraph& g) { return g.input(1) * rationalTanhDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_silu)
  // silu_bp, FTZ-safe: dL/dz * (s + x/(2 + e^x + e^-x)), s = sigmoid(x).
  //
  // The mathematically equivalent x * (s * (1 - s)) (silu_bp's own NDArray
  // chain) materializes s*(1-s) as its own standalone value before the
  // multiply by x rescales it; near sdExp's own [-88, 88] clamp boundary
  // that standalone value rounds to a float32 subnormal, which a device
  // that flushes subnormal arithmetic results zeroes BEFORE the multiply by
  // x (and, through it, an infinite upstream gradient) ever sees it --
  // native, which does not flush, keeps the true subnormal and the
  // multiply-by-x rescales it back to a representable normal magnitude, so
  // the two sides diverge NaN-vs-finite instead of merely by magnitude.
  // x * s * (1 - s) == x / (2 + e^x + e^-x) is sigmoid_bp's own identity
  // (s*(1-s) == 1/(2+e^x+e^-x), see sigmoid_bp's row and
  // EpilogueDescriptor.cpp's matchSigmoidDerivativeDiv) multiplied through
  // by x INSIDE the division instead of after it: the division's own
  // denominator is bounded in [4, ~1.65e38] (never zero, subnormal, or
  // overflowing -- same proof as sigmoid_bp's row) and x is an ordinary
  // finite float, so x/denom is computed as one atomic IEEE division with
  // nothing left to flush. This is helpers::siluDerivative's own expression
  // (fused_llm_ops: s + x / ((2 + e^x) + e^-x) in AggregateType<T>, rounded
  // to T once, then the array product with dL/dz); whenever s itself
  // is subnormal (x very negative), x/(2+e^x+e^-x) is already many orders
  // of magnitude larger and dominates the sum on every device, so an FTZ
  // flush of s alone changes the sum by an already-admitted
  // subnormal-magnitude amount and never crosses zero. Full proof:
  // /tmp/ftz-silu-gelu-and-epilogue-unify.md Section 2. Unlike the OLD x *
  // (s*(1-s)) product this replaces, there is no MUL feeding the outer ADD
  // for FmaSumContraction.cpp's walkFmaSumProduct to contract into an FMA
  // (it looks for ExprOp::MUL specifically), so no noContraction policy is
  // needed on the new division term.
  require(strictBackpropRow("silu_bp")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto xOverDenom = x / (g.c(2.0) + sdExp(x) + sdExp(-x));
                return g.input(1) * storageRound(sigmoid(x) + xOverDenom);
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_squared_relu)
  // squaredReluBp_: x > 0 ? dL/dz * 2 * x : 0, the product taken left to right.
  require(strictBackpropRow("squared_relu_bp")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                return select(x > 0.0, storageRound(g.input(1) * 2.0) * x, g.c(0.0));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_fused_gelu)
  // fusedGELUBackward_, FTZ-safe: dL/dz * (sig + y/(2 + e^y + e^-y)), y =
  // k*x, k = kFastGeluScale, sig = fusedGeluSigmoid(x) = sigmoid(k*x).
  // Same identity and same divergence this replaces as silu_bp's own row
  // just above (x*k*sig*(1-sig) == (k*x)*sig*(1-sig) == (k*x)/(2+e^(k*x)+
  // e^-(k*x)), sig*(1-sig) == 1/(2+e^Y+e^-Y) for Y=k*x exactly as for Y=x),
  // with the scale folded into y BEFORE the division instead of as a
  // separate multiply of a materialized sig*(1-sig) reciprocal that can
  // round to a subnormal near the sdExp clamp boundary and flush to 0 on a
  // device that flushes subnormal arithmetic results, before the multiply
  // by y (and, through it, an infinite upstream gradient) ever sees it.
  // Full proof: /tmp/ftz-silu-gelu-and-epilogue-unify.md Section 2.
  // Native computes this expression: helpers::activation_gradient::fastGelu
  // (ops/declarable/helpers/activation_gradients.h), called by
  // fusedGELUBackward_ and fusedGELUBackwardKernel in AggregateType<T> and
  // rounded to T once; fusedGELUBackward stages T densely and assigns it into a
  // gradient of any float type (Z(T(acc))).
  require(backpropExpressionRow("fused_gelu_bp")
              .signature(builtinStagedFloatOutputSignature(2))
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto sig = fusedGeluSigmoid(x);
                auto y = x * math::kernel::kFastGeluScale;
                return g.input(1) * (sig + y / (g.c(2.0) + sdExp(y) + sdExp(-y)));
              })
              .registerSpec(&err));
#endif

  // ── Legacy SCALAR: (x, scalar) with the scalar from tArg 0 when the slot
  // binds one tensor. LegacyScalarOp is op-locally BINARY_ELEMENTWISE. The
  // alias is the Java opName of the op the slot wraps; RELU's ("relu") is the
  // relu declarable, so it has none. Each functor is DECLARE_BINARY_MATH_OP /
  // DECLARE_REVERSE_BINARY_MATH_OP / DECLARE_POWER_OP over one T (ops.h).
  // sd_divide over an integer T is C's /, INTEGRAL DIV. Integer sd_pow is
  // powf on float-converted operands, which no INTEGRAL token states, so Pow
  // leaves integer storage undescribed. ──
  require(legacyScalarRow("Add", scalar::Add, true)
              .alias("add_scalar")
              .body([](ExprGraph& g) { return g.input(0) + g.input(1); })
              .registerSpec(&err));
  require(legacyScalarRow("Subtract", scalar::Subtract, true)
              .alias("sub_scalar")
              .body([](ExprGraph& g) { return g.input(0) - g.input(1); })
              .registerSpec(&err));
  require(legacyScalarRow("Multiply", scalar::Multiply, true)
              .alias("mul_scalar")
              .body([](ExprGraph& g) { return g.input(0) * g.input(1); })
              .registerSpec(&err));
  require(legacyScalarRow("Divide", scalar::Divide, true)
              .alias("div_scalar")
              .body([](ExprGraph& g) { return g.input(0) / g.input(1); })
              .registerSpec(&err));
  require(legacyScalarRow("ReverseDivide", scalar::ReverseDivide, true)
              .alias("rdiv_scalar")
              .body([](ExprGraph& g) { return g.input(1) / g.input(0); })
              .registerSpec(&err));
  require(legacyScalarRow("ReverseSubtract", scalar::ReverseSubtract, true)
              .alias("rsub_scalar")
              .body([](ExprGraph& g) { return g.input(1) - g.input(0); })
              .registerSpec(&err));
  require(legacyScalarRow("Pow", scalar::Pow, false)
              .alias("pow")
              .body([](ExprGraph& g) { return pow(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("RELU", scalar::RELU, true)
              .body([](ExprGraph& g) { return reluEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // CopyPws (ops.h): static_cast<Z>(d2), the scalar operand itself.
  require(legacyScalarRow("CopyPws", scalar::CopyPws, true)
              .alias("set_scalar")
              .body([](ExprGraph& g) { return g.input(1); })
              .registerSpec(&err));
  // MaxPairwise / MinPairwise: sd_max / sd_min, the ordered-compare selects.
  require(legacyScalarRow("MaxPairwise", scalar::MaxPairwise, true)
              .body([](ExprGraph& g) { return sdMax(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("MinPairwise", scalar::MinPairwise, true)
              .body([](ExprGraph& g) { return sdMin(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("AMaxPairwise", scalar::AMaxPairwise, true)
              .body([](ExprGraph& g) { return absMaxEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("AMinPairwise", scalar::AMinPairwise, true)
              .body([](ExprGraph& g) { return absMinEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("Mod", scalar::Mod, true)
              .body([](ExprGraph& g) { return modEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("FloorMod", scalar::FloorMod, true)
              .body([](ExprGraph& g) { return floorModEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // FMod: sd_fmod, the dividend-sign remainder; exact over integer storage.
  require(legacyScalarRow("FMod", scalar::FMod, true)
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .body([](ExprGraph& g) { return g.binary(ExprOp::FMOD, g.input(0), g.input(1)); })
              .registerSpec(&err));
  // Remainder: sd_remainder -- IEEE-754 remainder over float storage
  // (ExprOp::REMAINDER's float meaning), DIV-based ties-away-from-zero over
  // integer storage (ExprOp::REMAINDER's integral meaning); both exact.
  require(legacyScalarRow("Remainder", scalar::Remainder, true)
              .body([](ExprGraph& g) { return g.binary(ExprOp::REMAINDER, g.input(0), g.input(1)); })
              .registerSpec(&err));
  // FloorDiv: sd_floor of the double quotient, saturated into the storage type.
  // y == 0 is defined (see the "floordiv" broadcastable row's own note in
  // KernelSpecFusedMembers.cpp: the generic NARROW step resolves DOUBLE ->
  // integer storage as ConversionRule::SATURATING_FLOAT_TO_INT, matching
  // native's sd::sd_cast<double, Z>). Over integer and bool storage that is
  // the same body at DOUBLE compute: sd_divide<X, Y, double> promotes both
  // operands to double (IntegralFloatBodySignature.h).
  require(legacyRow("scalar", graph::LEGACY_SCALAR, "FloorDiv", scalar::FloorDiv, BINARY)
              .dtypes(KDT_FLOAT_TYPES | kBuiltinNonFloatTypes)
              .signature(doubleFloatSignature(2))
              .signature(integralFloatBodySignature(kBuiltinNonFloatTypes, 2, KernelComputeType::DOUBLE))
              .signature(builtinWidenedScalarSignature())
              .body([](ExprGraph& g) { return floor(g.input(0) / g.input(1)); })
              .registerSpec(&err));
  require(legacyTruncatingIntegralRow("TruncateDiv", scalar::TruncateDiv)
              .body([](ExprGraph& g) { return truncateDivEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyTruncatingIntegralRow("TruncateMod", scalar::TruncateMod)
              .body([](ExprGraph& g) { return truncateModEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyTruncatingIntegralRow("ReverseMod", scalar::ReverseMod)
              .body([](ExprGraph& g) { return truncateModEquation(g.input(1), g.input(0)); })
              .registerSpec(&err));
  require(legacyScalarRow("SquaredSubtract", scalar::SquaredSubtract, true)
              .body([](ExprGraph& g) { return squaredDifferenceEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("SquaredReverseSubtract", scalar::SquaredReverseSubtract, true)
              .body([](ExprGraph& g) { return squaredDifferenceEquation(g.input(1), g.input(0)); })
              .registerSpec(&err));
  require(legacyScalarRow("SafeDivide", scalar::SafeDivide, true)
              .body([](ExprGraph& g) { return divideNoNanEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("DivideNoNan", scalar::DivideNoNan, true)
              .body([](ExprGraph& g) { return divideNoNanEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("Xdivy", scalar::Xdivy, true)
              .body([](ExprGraph& g) { return xdivyEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("Atan2", scalar::Atan2, false)
              .body([](ExprGraph& g) { return g.binary(ExprOp::ATAN2, g.input(0), g.input(1)); })
              .registerSpec(&err));
  // ReversePow: sd_pow(y, x).
  require(legacyScalarRow("ReversePow", scalar::ReversePow, false)
              .body([](ExprGraph& g) { return pow(g.input(1), g.input(0)); })
              .registerSpec(&err));
  require(legacyScalarRow("PowDerivative", scalar::PowDerivative, false)
              .body([](ExprGraph& g) { return powDerivativeEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // LogX: sd_log(x) / sd_log(y).
  require(legacyScalarRow("LogX", scalar::LogX, false)
              .body([](ExprGraph& g) {
                // ops.h LogX: both logarithms (sd_log<X, BinaryComputeType>, so a zero's
                // SD_EPSILON is substituted in that type too) and the quotient in
                // BinaryComputeType, narrowed once.
                return storageRound(logEquation(g.input(0), LogEvaluation::COMPUTE) /
                                    logEquation(g.input(1), LogEvaluation::COMPUTE));
              })
              .registerSpec(&err));
  require(legacyScalarRow("Xlogy", scalar::Xlogy, false)
              .body([](ExprGraph& g) { return xlogyEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("Xlog1py", scalar::Xlog1py, false)
              .body([](ExprGraph& g) { return xlog1pyEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("Step", scalar::Step, true)
              .body([](ExprGraph& g) { return stepEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("RELUDerivative", scalar::RELUDerivative, true)
              .body([](ExprGraph& g) { return stepEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // LeakyRELUDerivative: x >= 0 ? 1 : alpha, alpha the scalar operand.
  require(legacyScalarRow("LeakyRELUDerivative", scalar::LeakyRELUDerivative, true)
              .body([](ExprGraph& g) { return select(g.input(0) >= 0.0, g.c(1.0), g.input(1)); })
              .registerSpec(&err));
  // LstmClip: x clipped to [-y, y]; NaN passes through.
  require(legacyScalarRow("LstmClip", scalar::LstmClip, false)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                return select(x > y, y, select(x < -y, -y, x));
              })
              .registerSpec(&err));
  require(legacyScalarRow("ReplaceNans", scalar::ReplaceNans, true)
              .body([](ExprGraph& g) { return replaceNansEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // SXELogitsSmoother: x * ((T)1 - y) + (T)0.5 * y, each product and the difference a T.
  // (T)0.5 is the storage-typed constant (ops.h static_cast<X>(0.5f)): exact at
  // every float storage, 0 at an integer one (foldStorageCastConstants).
  require(legacyScalarRow("SXELogitsSmoother", scalar::SXELogitsSmoother, false)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                return materializedSum(storageRound(x * storageRound(1.0 - y)), storageRound(storageRound(g.c(0.5)) * y));
              })
              .registerSpec(&err));
  require(legacyScalarRow("ELU", scalar::ELU, false)
              .body([](ExprGraph& g) { return eluEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyScalarRow("ELUDerivative", scalar::ELUDerivative, false)
              .body([](ExprGraph& g) { return eluDerivativeEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyIntBitwiseRow("scalar", graph::LEGACY_SCALAR, "LogicalOr", scalar::LogicalOr)
              .body([](ExprGraph& g) { return bitOr(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyIntBitwiseRow("scalar", graph::LEGACY_SCALAR, "LogicalXor", scalar::LogicalXor)
              .body([](ExprGraph& g) { return bitXor(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyIntBitwiseRow("scalar", graph::LEGACY_SCALAR, "LogicalAnd", scalar::LogicalAnd)
              .body([](ExprGraph& g) { return bitAnd(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyRow("scalar", graph::LEGACY_SCALAR, "LogicalNot", scalar::LogicalNot, BINARY)
              .dtypes(KDT_FLOAT_TYPES | kIntBitTypes)
              .signature(builtinNativeFloatSignature(2))
              .signature(integerSubsetSignature(2, kIntBitTypes))
              .signature(integerSubsetSignature(2, KDT_I64 | KDT_U64 | KDT_BOOL, kIntConverted))
              .signature(builtinWidenedScalarSignature())
              .body([](ExprGraph& g) { return legacyLogicalNotEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // CompareAndSet: y where the condition table holds for y, else x, for every
  // mode. compare, eps and mode are T params 0, 2 and 3. The condition reads
  // the scalar y alone, so one call is all y or all x; the two alternative
  // calls test y finite (mode 14) and not finite (15), exact complements, so
  // one of them returns y and the other x whatever y holds.
  require(legacyScalarRow("CompareAndSet", scalar::CompareAndSet, false)
              .scalar("compare", 0, 0.0, true)
              .scalar("eps", 2, 0.0, true)
              .scalar("mode", 3, 0.0, true)
              .alternativeSampleTArgs({1.0, 0.0, 0.0, 14.0})
              .alternativeSampleTArgs({1.0, 0.0, 0.0, 15.0})
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                auto compare = storageRound(g.scalarParam(0));
                auto eps = storageRound(g.scalarParam(1));
                auto mode = conditionMode(g.scalarParam(2));
                return select(conditionModeTable(y, storageRound(y - compare), compare, eps, mode,
                                                 conditionModeTail(y, compare, mode)),
                              y, x);
              })
              .registerSpec(&err));

  // ── Legacy SCALAR_BOOL: (x, scalar) -> bool, the scalar from tArg 0 when the
  // slot binds one tensor ──
  require(legacyComparisonRow("EqualTo", scalar::EqualTo)
              .alias("equals_scalar")
              .body([](ExprGraph& g) { return eq(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyComparisonRow("GreaterThan", scalar::GreaterThan)
              .alias("greaterthan_scalar")
              .body([](ExprGraph& g) { return g.input(0) > g.input(1); })
              .registerSpec(&err));
  require(legacyComparisonRow("LessThan", scalar::LessThan)
              .alias("lessthan_scalar")
              .body([](ExprGraph& g) { return g.input(0) < g.input(1); })
              .registerSpec(&err));
  require(legacyComparisonRow("GreaterThanOrEqual", scalar::GreaterThanOrEqual)
              .alias("greaterthanorequal_scalar")
              .body([](ExprGraph& g) { return g.input(0) >= g.input(1); })
              .registerSpec(&err));
  require(legacyComparisonRow("NotEqualTo", scalar::NotEqualTo)
              .alias("notequals_scalar")
              .body([](ExprGraph& g) { return ne(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyComparisonRow("LessThanOrEqual", scalar::LessThanOrEqual)
              .alias("lessthanorequal_scalar")
              .body([](ExprGraph& g) { return g.input(0) <= g.input(1); })
              .registerSpec(&err));
  // And / Or / Xor: each operand tested against the T param comp, which with
  // no params is bool(d): d != 0. The param reaches the body as a T.
  require(legacyComparisonRow("And", scalar::And)
              .scalar("comp", 0, 0.0)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                return logicalAnd(ne(g.input(0), comp), ne(g.input(1), comp));
              })
              .registerSpec(&err));
  require(legacyComparisonRow("Or", scalar::Or)
              .scalar("comp", 0, 0.0)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                return logicalOr(ne(g.input(0), comp), ne(g.input(1), comp));
              })
              .registerSpec(&err));
  require(legacyComparisonRow("Xor", scalar::Xor)
              .scalar("comp", 0, 0.0)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                auto a = ne(g.input(0), comp);
                auto b = ne(g.input(1), comp);
                return logicalOr(logicalAnd(logicalNot(a), b), logicalAnd(a, logicalNot(b)));
              })
              .registerSpec(&err));
  // Not over (x, scalar): x != scalar.
  require(legacyComparisonRow("Not", scalar::Not)
              .body([](ExprGraph& g) { return ne(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // Epsilon: |x - y| as a T, at most the T param eps or (T)1e-5; with no
  // params only the 1e-5 bound applies, so eps defaults to -inf. Every
  // described storage (F32/F64 NATIVE_FLOAT, F16/BF16/BOOL STORAGE) computes
  // the difference and the 1e-5 constant in T itself, so this body is exact
  // at all of them -- but 1e-5 is not an integer, so the shared integer
  // signature stays undescribed (integerDescribed=false): no fold or
  // STORAGE-compute rule makes a non-integer literal fit an integer type.
  // An x drawn apart from y never equals it, so the sample's output would be
  // one constant: every third element of x is y's (scalar) value, and the
  // next one lies 5e-6 from it, inside the 1e-5 bound.
  require(legacyWideComparisonRow("Epsilon", scalar::Epsilon, /*integerDescribed=*/false)
              .scalar("eps", 0, -std::numeric_limits<double>::infinity())
              .sampleOperandRelation({0, 1, 3, 0, 0.0, false})
              .sampleOperandRelation({0, 1, 3, 1, 5e-6, false})
              .body([](ExprGraph& g) { return epsilonEquation(g.input(0), g.input(1), g.scalarParam(0)); })
              .registerSpec(&err));
  // MatchCondition over (x, compare): eps and mode are T params 0 and 1, both
  // 0 with no params. matchConditionEquation embeds no non-integer constant
  // (conditionModeTable's mode literals are 0..15, isFinite avoids a literal
  // infinity) -- the same body MatchConditionBool already describes over
  // KDT_INTEGER_TYPES below, so integerDescribed=true here too.
  // Mode 0 at eps 0 holds only where x equals y: every third element of x is
  // y's value, and the next one lies 5e-6 from it (not equal in a float type).
  require(legacyWideComparisonRow("MatchCondition", scalar::MatchCondition, /*integerDescribed=*/true)
              .scalar("eps", 0, 0.0)
              .scalar("mode", 1, 0.0)
              .sampleOperandRelation({0, 1, 3, 0, 0.0, false})
              .sampleOperandRelation({0, 1, 3, 1, 5e-6, false})
              .body([](ExprGraph& g) {
                return matchConditionEquation(g.input(0), g.input(1), g.scalarParam(0),
                                              conditionMode(g.scalarParam(1)));
              })
              .registerSpec(&err));

  // ── Legacy transforms with no declarable of their own ──
  // LogSigmoid: -sd_log1p(sd_exp(-x)) in AggregateType<T>, the compute type.
  // The clamped exp is positive, so sd_log1p never takes its x == -1 pole.
  require(legacyStrictRow("LogSigmoid", transform::LogSigmoid)
              .alias("logsigmoid")
              .body([](ExprGraph& g) { return -log1p(sdExp(-g.input(0))); })
              .registerSpec(&err));
  // Expm1: sd_expm1<X, X>, x clamped to [-88, 88] like sd_exp; HALF caps at 65504.
  require(legacyStrictRow("Expm1", transform::Expm1)
              .alias("expm1")
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .body([](ExprGraph& g) { return expm1Equation(g.input(0)); })
              .registerSpec(&err));
  // Sinh / Cosh: p_sinh / p_cosh on the T operand.
  require(legacyStrictRow("Sinh", transform::Sinh)
              .alias("sinh")
              .body([](ExprGraph& g) { return g.unary(ExprOp::SINH, g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("Cosh", transform::Cosh)
              .alias("cosh")
              .body([](ExprGraph& g) { return g.unary(ExprOp::COSH, g.input(0)); })
              .registerSpec(&err));
  // Tan: p_tan on the T operand, tanf for float / half / bfloat16 and tan for double.
  require(legacyStrictRow("Tan", transform::Tan)
              .alias("tan")
              .body([](ExprGraph& g) { return g.unary(ExprOp::TAN, g.input(0)); })
              .registerSpec(&err));
  // ACos / ASin / ATan: sd_acos / sd_asin / sd_atan on the T operand, acosf /
  // asinf / atanf for float / half / bfloat16 and acos / asin / atan for double.
  require(legacyStrictRow("ACos", transform::ACos)
              .alias("acos")
              .body([](ExprGraph& g) { return g.unary(ExprOp::ACOS, g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("ASin", transform::ASin)
              .alias("asin")
              .body([](ExprGraph& g) { return g.unary(ExprOp::ASIN, g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("ATan", transform::ATan)
              .alias("atan")
              .body([](ExprGraph& g) { return g.unary(ExprOp::ATAN, g.input(0)); })
              .registerSpec(&err));
  // PreciseGELU, every operation a T: sp = sd_sqrt((T)2 / (T)M_PI);
  // xp = x + (T)0.044715 * sd_pow(x, (T)3); (x / 2) * (1 + sd_tanh(sp * xp)).
  require(legacyStrictRow("PreciseGELU", transform::PreciseGELU)
              .alias("precise_gelu")
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .body([](ExprGraph& g) { return preciseGeluEquation(g.input(0)); })
              .registerSpec(&err));
  // ACosh / ASinh / ATanh: sd_acosh / sd_asinh / sd_atanh on the T operand,
  // the float libm function for float / half / bfloat16 and the double one for double.
  require(legacyStrictRow("ACosh", transform::ACosh)
              .alias("acosh")
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .body([](ExprGraph& g) { return g.unary(ExprOp::ACOSH, g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("ASinh", transform::ASinh)
              .alias("asinh")
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .body([](ExprGraph& g) { return g.unary(ExprOp::ASINH, g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("ATanh", transform::ATanh)
              .alias("atanh")
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .body([](ExprGraph& g) { return g.unary(ExprOp::ATANH, g.input(0)); })
              .registerSpec(&err));

  // ── Legacy TRANSFORM_STRICT derivatives: each functor's T-rounded value, the
  // equation the matching backprop row multiplies by dL/dz ──
  require(legacyStrictRow("TanhDerivative", transform::TanhDerivative)
              .alias("_tanhderivative")
              .body([](ExprGraph& g) { return tanhDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("HardTanhDerivative", transform::HardTanhDerivative)
              .alias("hardtanhderivative")
              .body([](ExprGraph& g) { return hardTanhDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("SigmoidDerivative", transform::SigmoidDerivative)
              .alias("_sigmoidderivative")
              .body([](ExprGraph& g) { return sigmoidDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("SoftSignDerivative", transform::SoftSignDerivative)
              .alias("softsignderivative")
              .body([](ExprGraph& g) { return softSignDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  // TanDerivative: c = sd_cos<T, T>(x); (T)1 / (c * c).
  require(legacyStrictRow("TanDerivative", transform::TanDerivative)
              .alias("tanderivative")
              .body([](ExprGraph& g) {
                auto c = storageRound(cos(g.input(0)));
                return 1.0 / storageRound(c * c);
              })
              .registerSpec(&err));
  require(legacyStrictRow("SELUDerivative", transform::SELUDerivative)
              .alias("seluderivative")
              .body([](ExprGraph& g) { return seluDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("HardSigmoidDerivative", transform::HardSigmoidDerivative)
              .alias("hard_sigmoidderivative")
              .body([](ExprGraph& g) { return hardSigmoidDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("RationalTanhDerivative", transform::RationalTanhDerivative)
              .alias("rational_tanh_derivative")
              .body([](ExprGraph& g) { return rationalTanhDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("RectifiedTanhDerivative", transform::RectifiedTanhDerivative)
              .alias("rectified_tanh_derivative")
              .body([](ExprGraph& g) { return rectifiedTanhDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  // SwishDerivative: ex = sd_pow((T)M_E, x); e1 = ex + 1; (ex * (x + ex + 1)) / (e1 * e1).
  // The power is unclamped, so a large x overflows ex to inf and the quotient to NaN.
  require(legacyStrictRow("SwishDerivative", transform::SwishDerivative)
              .alias("_swishderivative")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto ex = storageRound(pow(storageRound(g.c(kNativeE)), x));
                auto numerator = storageRound(ex * storageRound(storageRound(x + ex) + 1.0));
                auto exPlusOne = storageRound(ex + 1.0);
                return numerator / storageRound(exPlusOne * exPlusOne);
              })
              .registerSpec(&err));
  // ACoshDerivative: (T)1 / (sd_sqrt(x - 1) * sd_sqrt(x + 1)).
  require(legacyStrictRow("ACoshDerivative", transform::ACoshDerivative)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto below = storageRound(sqrt(storageRound(x - 1.0)));
                auto above = storageRound(sqrt(storageRound(x + 1.0)));
                return 1.0 / storageRound(below * above);
              })
              .registerSpec(&err));
  // ASinhDerivative: (T)1 / sd_sqrt(x * x + 1).
  require(legacyStrictRow("ASinhDerivative", transform::ASinhDerivative)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                return 1.0 / storageRound(sqrt(storageRound(storageRound(x * x) + 1.0)));
              })
              .registerSpec(&err));
  // SinhDerivative: sd_cosh<T, T>.
  require(legacyStrictRow("SinhDerivative", transform::SinhDerivative)
              .body([](ExprGraph& g) { return g.unary(ExprOp::COSH, g.input(0)); })
              .registerSpec(&err));
  // LogSigmoidDerivative: (T)1 / (sd_exp<T, T>(x) + 1).
  require(legacyStrictRow("LogSigmoidDerivative", transform::LogSigmoidDerivative)
              .body([](ExprGraph& g) { return 1.0 / storageRound(expEquation(g.input(0)) + 1.0); })
              .registerSpec(&err));
  require(legacyStrictRow("SpecialDerivative", transform::SpecialDerivative)
              .body([](ExprGraph& g) { return timesOneMinusEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacyStrictRow("CubeDerivative", transform::CubeDerivative)
              .alias("cubederivative")
              .body([](ExprGraph& g) { return cubeDerivativeEquation(g.input(0)); })
              .registerSpec(&err));
  // GELUDerivative: x17 = (T)1.702f * x; ep = sd_exp<T, T>(x17); o = 1 + ep;
  // (ep * (o + x17)) / (o * o).
  require(legacyStrictRow("GELUDerivative", transform::GELUDerivative)
              .alias("_geluderivative")
              .body([](ExprGraph& g) {
                auto x17 = storageRound(storageRound(g.c(static_cast<double>(math::kernel::kFastGeluScaleF32))) * g.input(0));
                auto ep = expEquation(x17);
                auto o = storageRound(1.0 + ep);
                return storageRound(ep * storageRound(o + x17)) / storageRound(o * o);
              })
              .registerSpec(&err));
  // PreciseGELUDerivative, every operation a T taken left to right:
  // u = x79 + x03; 0.5 + (x39 + x05) * (sech(u) * sech(u)) + 0.5 * sd_tanh(u),
  // with sd_sech = (T)1 / sd_cosh.
  require(legacyStrictRow("PreciseGELUDerivative", transform::PreciseGELUDerivative)
              .alias("_precise_geluderivative")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto linear = [&](double k) { return storageRound(storageRound(g.c(k)) * x); };
                auto cubic = [&](double k) { return storageRound(storageRound(linear(k) * x) * x); };
                auto u = storageRound(materializedSum(linear(0.797885), cubic(0.0356774)));
                auto sech = storageRound(1.0 / storageRound(g.unary(ExprOp::COSH, u)));
                auto slope = storageRound(storageRound(materializedSum(linear(0.398942), cubic(0.0535161))) * storageRound(sech * sech));
                return storageRound(0.5 + slope) + storageRound(0.5 * sdTanh(u));
              })
              .registerSpec(&err));
  // MishDerivative: ex = sd_exp<T, T>(x); e2x = ex * ex; e3x = e2x * ex;
  // base = 2 * ex + e2x + 2; (ex * (4 * (x + 1) + 4 * e2x + e3x + ex * (4 * x + 6))) / (base * base).
  require(legacyStrictRow("MishDerivative", transform::MishDerivative)
              .alias("_mishderivative")
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto ex = expEquation(x);
                auto e2x = storageRound(ex * ex);
                auto e3x = storageRound(e2x * ex);
                auto sum = storageRound(materializedSum(storageRound(4.0 * storageRound(x + 1.0)), storageRound(4.0 * e2x)));
                sum = storageRound(sum + e3x);
                sum = storageRound(sum + storageRound(ex * storageRound(storageRound(4.0 * x) + 6.0)));
                auto base = storageRound(storageRound(materializedSum(storageRound(2.0 * ex), e2x)) + 2.0);
                return storageRound(ex * sum) / storageRound(base * base);
              })
              .registerSpec(&err));
  // The functors below dereference their T params (the tArgs as T), so every
  // param they read is required, and each default is only the sample's tArg:
  // it is chosen so the sample output is neither one constant nor x.
  // ScaledTanh: params[0] * sd_tanh<T, T>(params[1] * x), the product a T.
  // alpha = beta = 0 makes every output 0.
  require(legacyStrictRow("ScaledTanh", transform::ScaledTanh)
              .scalar("alpha", 0, 1.5, true)
              .scalar("beta", 1, 0.5, true)
              .body([](ExprGraph& g) { return scaledTanhEquation(g.input(0), g.scalarParam(0), g.scalarParam(1)); })
              .registerSpec(&err));
  // Affine: params[0] * x + params[1], the product a T. A zero scale and shift
  // make every output 0.
  require(legacyStrictRow("Affine", transform::Affine)
              .scalar("scale", 0, 1.5, true)
              .scalar("shift", 1, -0.5, true)
              .body([](ExprGraph& g) { return affineEquation(g.input(0), g.scalarParam(0), g.scalarParam(1)); })
              .registerSpec(&err));
  // Stabilize: x * k as a T beyond (T)SD_MAX_CUTFOFF / (T)SD_MIN_CUTFOFF is
  // replaced by that cutoff / k; NaN passes through. With k = 0 no x * k
  // leaves the cutoff band, so the output is x; k = 2.5 puts every |x| above
  // about 1.52 past the band and keeps the smaller values inside it.
  require(legacyStrictRow("Stabilize", transform::Stabilize)
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .scalar("k", 0, 2.5, true)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto k = storageRound(g.scalarParam(0));
                auto kx = storageRound(x * k);
                auto cutoff = storageRound(g.c(static_cast<double>(SD_MAX_CUTFOFF)));
                return select(kx > cutoff, cutoff / k, select(kx < -cutoff, -cutoff / k, x));
              })
              .registerSpec(&err));
  // StabilizeFP16: x <= 0 ? (T)DataTypeUtils::min<float16>() : x, the smallest
  // normal half 2^-14, which every float type holds.
  require(legacyStrictRow("StabilizeFP16", transform::StabilizeFP16)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                return select(x <= 0.0, g.c(6.103515625e-05), x);
              })
              .registerSpec(&err));
  // SetRange: x in [min, max] passes; otherwise sd_floor(v * (max - min)) + min
  // with v the T sigmoid of x when [min, max] is [0, 1] and x itself otherwise.
  // min = max = 0 maps every nonzero element to floor(x * 0) = 0. [-1, 2]
  // passes the values inside it and maps the rest through the general arm,
  // floor(x * 3) - 1; [0, 1] is the bounds' one sigmoid case.
  require(legacyStrictRow("SetRange", transform::SetRange)
              .scalar("min", 0, -1.0, true)
              .scalar("max", 1, 2.0, true)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto lo = storageRound(g.scalarParam(0));
                auto hi = storageRound(g.scalarParam(1));
                auto width = storageRound(hi - lo);
                auto unit = logicalAnd(eq(lo, g.c(0.0)), eq(hi, g.c(1.0)));
                auto sig = storageRound(1.0 / storageRound(1.0 + expEquation(-x)));
                auto scaled = select(unit, sig, x);
                return select(logicalAnd(x >= lo, x <= hi), x, floor(storageRound(scaled * width)) + lo);
              })
              .registerSpec(&err));

  // ── Legacy TRANSFORM_SAME functors over SD_COMMON_TYPES. DECLARE_UNARY_SIMPLE_OP
  // and DECLARE_UNARY_IDENTITY_OP return x for bool storage. ──
  require(legacySameRow("Ones", transform::Ones, kBoolIdentity)
              .body([](ExprGraph& g) { return g.c(1.0); })
              .registerSpec(&err));
  require(legacySameRow("TimesOneMinus", transform::TimesOneMinus, kBoolIdentity)
              .alias("timesoneminus")
              .body([](ExprGraph& g) { return timesOneMinusEquation(g.input(0)); })
              .registerSpec(&err));
  require(legacySameRow("OneMinus", transform::OneMinus, kBoolIdentity)
              .alias("oneminus")
              .body([](ExprGraph& g) { return 1.0 - g.input(0); })
              .registerSpec(&err));
  require(legacyCopyRow("Identity", transform::Identity, kBoolIdentity)
              .body([](ExprGraph& g) { return g.input(0); })
              .registerSpec(&err));
  require(legacyCopyRow("Copy", transform::Copy, kBoolIdentity)
              .body([](ExprGraph& g) { return g.input(0); })
              .registerSpec(&err));
  // "ClipByValue" is the clipbyvalue declarable's DECLARE_SYN, so no alias.
  // The bounds are extraParams 0 and 1 (the tArgs as T); the functor
  // dereferences them, so both are required. argumentsAsT converts each bound
  // to T once (float16(double) / bfloat16(double) round once, through the
  // float rounded to odd) and the functor compares and returns in T, so the
  // body reads each bound as a T (storageRound), as relu, elu, lrelu and relu6
  // read theirs; under INTEGRAL roundToStorage truncates as argumentsAsT does.
  // A bare SCALAR_PARAM bound would round twice at HALF / BFLOAT16 (the
  // FLOAT32 walk, then the store): 1 + 2^-11 + 2^-40 is 1.0009765625 natively
  // and 1.0 after the FLOAT32 tie. A required param's default is only the
  // sample's tArg: equal bounds clamp every element to one constant. 1 and 3
  // are whole numbers, so every integer type, unsigned included, holds them
  // untruncated, and every numeric sample has values below 1, inside [1, 3]
  // and above 3: the sample clips on both sides and passes values through.
  // BOOL holds both bounds as true, so any bounds give it x or a constant.
  require(legacySameRow("ClipByValue", transform::ClipByValue, kBuiltinBoolFunctor)
              .scalar("clipValueMin", 0, 1.0, true)
              .scalar("clipValueMax", 1, 3.0, true)
              .body([](ExprGraph& g) {
                return clamp(g.input(0), storageRound(g.scalarParam(0)), storageRound(g.scalarParam(1)));
              })
              .registerSpec(&err));
  // CompareAndSetTransform: set where the condition table holds for x, else x.
  // compare, set, eps and mode are T params 0-3, all required, so the defaults
  // are only the sample's tArgs. Mode 0 with compare and set 0 replaces the
  // zeros with zero: the output is x. Mode 5 (x >= compare) with compare 1
  // selects part of every numeric sample, signed and unsigned, and set 3
  // differs from every selected value but 3. BOOL has two values, so any
  // selection and set give it x or a constant.
  require(legacyRow("transform_same", graph::LEGACY_TRANSFORM_SAME, "CompareAndSetTransform",
                    transform::CompareAndSetTransform, UNARY)
              .dtypes(KDT_FLOAT_TYPES)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegralSignature(1, kBuiltinIntegralFunctor))
              .scalar("compare", 0, 1.0, true)
              .scalar("set", 1, 3.0, true)
              .scalar("eps", 2, 0.0, true)
              .scalar("mode", 3, 5.0, true)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto compare = storageRound(g.scalarParam(0));
                auto set = storageRound(g.scalarParam(1));
                auto eps = storageRound(g.scalarParam(2));
                auto mode = conditionMode(g.scalarParam(3));
                return select(conditionModeTable(x, storageRound(x - compare), compare, eps, mode,
                                                 conditionModeTail(x, compare, mode)),
                              set, x);
              })
              .registerSpec(&err));

  // ── Legacy TRANSFORM_BOOL classifiers: x -> bool ──
  // IsNan: sd_isnan, true only for the value unequal to itself.
  require(legacyClassifierRow("IsNan", transform::IsNan, true)
              .alias("isnan")
              .body([](ExprGraph& g) { return ne(g.input(0), g.input(0)); })
              .registerSpec(&err));
  // IsInf / IsFinite / IsInfOrNan test against infinity, which no integer type
  // holds; over integer storage they are constant (false / true / false).
  // IsInf: sd_isinf, either infinity. isInfinite's body is written without a
  // literal infinity constant specifically so it is integer-meaningful (see
  // isInfinite's own comment above: "Unconditionally false for every
  // integer, matching the documented integer-storage semantics on IsInf
  // below") -- integerDescribed=true makes the registration match the body
  // that was already designed for it, the same fix as MatchConditionBool
  // above.
  require(legacyClassifierRow("IsInf", transform::IsInf, true)
              .alias("isinf")
              .body([](ExprGraph& g) { return isInfinite(g.input(0)); })
              .registerSpec(&err));
  // IsFinite / IsInfOrNan: sd_isfin (neither NaN nor infinite) and its
  // negation. isFinite's body is likewise written without a literal
  // infinity constant so it is integer-meaningful (see isFinite's own
  // comment above: "unconditionally true for every integer, matching the
  // documented integer-storage semantics on IsFinite below").
  require(legacyClassifierRow("IsFinite", transform::IsFinite, true)
              .alias("isfinite")
              .body([](ExprGraph& g) { return isFinite(g.input(0)); })
              .registerSpec(&err));
  require(legacyClassifierRow("IsInfOrNan", transform::IsInfOrNan, true)
              .body([](ExprGraph& g) { return logicalNot(isFinite(g.input(0))); })
              .registerSpec(&err));
  // IsPositive / IsNegative: d1 > (X)0 / d1 < (X)0, so NaN and both zeros are neither.
  require(legacyClassifierRow("IsPositive", transform::IsPositive, true)
              .body([](ExprGraph& g) { return g.input(0) > 0.0; })
              .registerSpec(&err));
  require(legacyClassifierRow("IsNegative", transform::IsNegative, true)
              .body([](ExprGraph& g) { return g.input(0) < 0.0; })
              .registerSpec(&err));
  // MatchConditionBool: compare, eps and mode are T params 0-2; with no params
  // (null extraParams) the functor is false, so the body gates on the group's
  // presence (scalarTArgGroupBound) rather than requiring it. Its body (matchConditionEquation,
  // conditionModeTable, isFinite) is written without a literal infinity constant
  // specifically so INTEGRAL compute holds exactly (see isFinite / isInfinite
  // above): every op the body reaches has an integer meaning (ABS, SUB, CMP_*,
  // SELECT, AND/OR/NOT) and every embedded constant (0..15) is integer-exact, so
  // the integer signature is body-described, not the undescribed placeholder
  // (matching legacyClassifierRow's integerDescribed=true path for the same body).
  require(legacyRow("transform_bool", graph::LEGACY_TRANSFORM_BOOL, "MatchConditionBool",
                    transform::MatchConditionBool, UNARY)
              .dtypes(KDT_F32 | KDT_F64 | KDT_F16 | KDT_BF16 | KDT_BOOL | KDT_INTEGER_TYPES)
              .signature(predicateSignature(1, KDT_F32 | KDT_F64))
              // F16/BF16/BOOL: Family 5's STORAGE compute -- the same body,
              // evaluated in the operand's own storage type with no
              // NATIVE_FLOAT promotion first, matching matchConditionEquation's
              // own comparison constants (0..15), which are exact at every
              // one of these storages regardless of promotion.
              .signature(predicateSignatureWithCompute(1, KDT_F16 | KDT_BF16 | KDT_BOOL, KernelComputeType::STORAGE))
              .signature(predicateSignature(1, KDT_INTEGER_TYPES))
              .scalar("compare", 0, 0.0)
              .scalar("eps", 1, 0.0)
              .scalar("mode", 2, 0.0)
              .scalarTArgGroupBound("conditionBound", 0, 3)
              .body([](ExprGraph& g) {
                return matchConditionWhenBound(g, g.input(0), 0);
              })
              .registerSpec(&err));

  // ── Legacy STATS: rows of their own, not aliases of reduce_variance and
  // reduce_stdev. LegacyStatsOp reads biasCorrected from iArg 0 and its
  // dimensions from the iArgs after it, while those ops read every iArg as a
  // dimension. The value is the same shared expansion; the contract decodes a
  // STATS slot's args the wrapper's way. The dtype mask covers two signatures:
  // the row's uniform float storage set (summaryStatsSignature, Z == X) and
  // native's integer/bool input admission (summaryStatsMixedInputSignature,
  // X integer/bool, Z an independently chosen float -- summarystatsreduce.cpp's
  // BUILD_DOUBLE_TEMPLATE(..., SD_COMMON_TYPES, SD_FLOAT_TYPES)). ──
  require(legacyRow("summarystats", graph::LEGACY_STATS, "SummaryStatsVariance", variance::SummaryStatsVariance,
                    REDUCTION)
              .alias("var")
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(summaryStatsSignature())
              .signature(summaryStatsMixedInputSignature())
              .reduceArgs(expansionArgs(ReduceExpansion::VARIANCE))
              .reduceBlock(summaryStatsKernelBlock())
              .registerSpec(&err));
  require(legacyRow("summarystats", graph::LEGACY_STATS, "SummaryStatsStandardDeviation",
                    variance::SummaryStatsStandardDeviation, REDUCTION)
              .alias("std")
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(summaryStatsSignature())
              .signature(summaryStatsMixedInputSignature())
              .reduceArgs(expansionArgs(ReduceExpansion::STANDARD_DEVIATION))
              .reduceBlock(summaryStatsKernelBlock())
              .registerSpec(&err));

  // ── Legacy tuples that run a declarable's kernel resolve to its row ──
  auto legacyAlias = [&err](int family, int opNum, const char* specName) {
    return addLegacyDescriptorAlias(family, opNum, specName, &err);
  };
#if NOT_EXCLUDED(OP_boolean_not)
  require(legacyAlias(graph::LEGACY_TRANSFORM_BOOL, transform::Not, "boolean_not"));
#endif
#if NOT_EXCLUDED(OP_identity)
  // transform::Assign (ops.h: DECLARE_TRANSFORM_ANY_OP(Assign, d1) -> z = x) is
  // the one-input same-mode copy every LEGACY_TRANSFORM_ANY opNum resolves to.
  // "identity" (forwardingRow above, body g.input(0)) is that exact semantic.
  // The two-input declarable "assign" row (body g.input(1), broadcast
  // assign(x, y)) is a different arity and is not the right alias target.
  require(legacyAlias(graph::LEGACY_TRANSFORM_ANY, transform::Assign, "identity"));
#endif
#if NOT_EXCLUDED(OP_assign)
  // CopyPws (ops.h: DECLARE_BINARY_COPY_OP(CopyPws, d2, d2, d1) -> always
  // returns d2, the second operand) and Copy2 (the same macro, same d2/d2/d1/d1
  // argument choice -- CopyPws and Copy2 are the identical functor under two
  // opNumbers) both resolve to "assign"'s body(g.input(1)), the same two-input
  // broadcast assign(x, y) semantics broadcast::CopyPws already aliases onto.
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::CopyPws, "assign"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Copy2, "assign"));
#endif
#if NOT_EXCLUDED(OP_floormod)
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::FloorMod, "floormod"));
#endif
#if NOT_EXCLUDED(OP_truncatediv)
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::TruncateDiv, "truncatediv"));
#endif
#if NOT_EXCLUDED(OP_reversemod)
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::ReverseMod, "reversemod"));
#endif
#if NOT_EXCLUDED(OP_divide_no_nan)
  // SafeDivide is DivideNoNan's functor: y == 0 ? 0 : x / y.
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::DivideNoNan, "divide_no_nan"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::SafeDivide, "divide_no_nan"));
#endif
#if NOT_EXCLUDED(OP_xdivy)
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Xdivy, "xdivy"));
#endif
#if NOT_EXCLUDED(OP_xlogy)
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Xlogy, "xlogy"));
#endif
#if NOT_EXCLUDED(OP_xlog1py)
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::Xlog1py, "xlog1py"));
#endif
  // PAIRWISE_TRANSFORM FMod / Remainder: no modern declarable row exists to
  // alias onto (unlike every other PAIRWISE_TRANSFORM entry above), so these
  // register directly through legacyPairwiseRow, the PAIRWISE_TRANSFORM twin
  // of the scalar/FMod and scalar/Remainder rows above. Not gated by
  // NOT_EXCLUDED: like every other LEGACY_SCALAR/LEGACY_PAIRWISE_TRANSFORM
  // row in this function, legacy op-number tuples are not selective-rendering
  // declarables and are always registered.
  require(legacyPairwiseRow("FMod", pairwise::FMod, true)
              .operandEdges(-1, transcendentalCompositionEdges(), singleAndDoubleStorage())
              .body([](ExprGraph& g) { return g.binary(ExprOp::FMOD, g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyPairwiseRow("Remainder", pairwise::Remainder, true)
              .body([](ExprGraph& g) { return g.binary(ExprOp::REMAINDER, g.input(0), g.input(1)); })
              .registerSpec(&err));
  // Pow: array-vs-array power, the PAIRWISE_TRANSFORM twin of scalar::Pow and
  // broadcast::Pow above/below -- same simdOps::Pow functor (ops.h,
  // DECLARE_POWER_OP(Pow, d1, d2): base d1, exponent d2), no modern
  // array-vs-array declarable row to alias onto, so it registers directly
  // through legacyPairwiseRow exactly as broadcast::Pow does.
  require(legacyPairwiseRow("Pow", pairwise::Pow, false)
              .body([](ExprGraph& g) { return pow(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // TruncateMod: a % b, the remainder taking a's sign (ops.h's
  // DECLARE_BINARY_MATH_OP_WITH_STARTING(TruncateMod, d1, d2) truncateRemainder, computed at the
  // operands' own promoted integral width over every integer storage, per
  // withTruncatingIntegralSignatures) -- the PAIRWISE_TRANSFORM twin of
  // scalar::TruncateMod's legacyTruncatingIntegralRow above, reusing the same
  // truncateModEquation the scalar row's body states (never a second copy of
  // the formula).
  require(withTruncatingIntegralSignatures(
              legacyRow("pairwise", graph::LEGACY_PAIRWISE_TRANSFORM, "TruncateMod", pairwise::TruncateMod, BINARY))
              .body([](ExprGraph& g) { return truncateModEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // AMaxPairwise / AMinPairwise / PowDerivative / ReplaceNans / LogicalNot:
  // PAIRWISE_TRANSFORM twins of the LEGACY_SCALAR rows above -- the same
  // ops.h functor whether the second operand is a broadcast scalar or a
  // same-shape array, and no modern declarable row to alias onto, so each
  // registers through legacyPairwiseRow with its scalar twin's equation.
  require(legacyPairwiseRow("AMaxPairwise", pairwise::AMaxPairwise, true)
              .body([](ExprGraph& g) { return absMaxEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyPairwiseRow("AMinPairwise", pairwise::AMinPairwise, true)
              .body([](ExprGraph& g) { return absMinEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyPairwiseRow("PowDerivative", pairwise::PowDerivative, false)
              .body([](ExprGraph& g) { return powDerivativeEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyPairwiseRow("ReplaceNans", pairwise::ReplaceNans, true)
              .body([](ExprGraph& g) { return replaceNansEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // LogicalOr / LogicalXor / LogicalAnd: legacyIntBitwiseRow's shape, reusing
  // bitOr/bitXor/bitAnd, never the bool-family's truthy()-wrapped
  // logicalOr/logicalAnd.
  require(legacyIntBitwiseRow("pairwise", graph::LEGACY_PAIRWISE_TRANSFORM, "LogicalOr", pairwise::LogicalOr)
              .body([](ExprGraph& g) { return bitOr(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyIntBitwiseRow("pairwise", graph::LEGACY_PAIRWISE_TRANSFORM, "LogicalXor", pairwise::LogicalXor)
              .body([](ExprGraph& g) { return bitXor(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyIntBitwiseRow("pairwise", graph::LEGACY_PAIRWISE_TRANSFORM, "LogicalAnd", pairwise::LogicalAnd)
              .body([](ExprGraph& g) { return bitAnd(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyRow("pairwise", graph::LEGACY_PAIRWISE_TRANSFORM, "LogicalNot", pairwise::LogicalNot, BINARY)
              .dtypes(KDT_FLOAT_TYPES | kIntBitTypes)
              .signature(builtinNativeFloatSignature(2))
              .signature(integerSubsetSignature(2, kIntBitTypes))
              .signature(integerSubsetSignature(2, KDT_I64 | KDT_U64 | KDT_BOOL, kIntConverted))
              .body([](ExprGraph& g) { return legacyLogicalNotEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // RelativeError: sd_re(x, y) -- the pairwise-only functor (the native op's
  // scalar-form overload is a stub "return 0", so only this two-array form
  // is live).
  // sd_re (templatemath.h): both-zero is 0, else |x - y| / (|x| + |y|).
  require(legacyPairwiseRow("RelativeError", pairwise::RelativeError, false)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                auto bothZero = logicalAnd(eq(x, g.c(0.0)), eq(y, g.c(0.0)));
                return select(bothZero, g.c(0.0),
                              storageRound(abs(x - y)) / storageRound(abs(x) + abs(y)));
              })
              .registerSpec(&err));
  // BinaryRelativeError: sd_re(x, y) > threshold ? 1 : 0, threshold a T param
  // (ops.h BinaryRelativeError::op_logic(X, Y, Z*), params[0]). The required
  // threshold's default is only the sample's tArg: sd_re lies in [0, 1], and
  // threshold 0 gives 1 wherever x != y, nearly every sample pair; 0.5 splits
  // the pairs. An integer threshold truncates to 0, where the integer sd_re (0
  // or 1) still splits them.
  require(legacyPairwiseRow("BinaryRelativeError", pairwise::BinaryRelativeError, false)
              .scalar("threshold", 0, 0.5, true)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                auto threshold = storageRound(g.scalarParam(0));
                auto bothZero = logicalAnd(eq(x, g.c(0.0)), eq(y, g.c(0.0)));
                auto re = select(bothZero, g.c(0.0),
                                  storageRound(abs(x - y)) / storageRound(abs(x) + abs(y)));
                return select(re > threshold, g.c(1.0), g.c(0.0));
              })
              .registerSpec(&err));
  // BinaryMinimumAbsoluteRelativeError: sd_re(x, y) > thresholdRelative ?
  // (|x - y| < thresholdAbsolute ? 0 : 1) : 0, both thresholds T params
  // (ops.h BinaryMinimumAbsoluteRelativeError::op_logic(X, Y, Z*), the
  // two-array overload at params[0]/params[1]; the one-array overload with a
  // third param is the SCALAR form, which has no row for this opNum).
  // Both thresholds 0 give 1 wherever x != y; the sample's (0.5, 1) gates on
  // the relative and the absolute test each.
  require(legacyPairwiseRow("BinaryMinimumAbsoluteRelativeError",
                            pairwise::BinaryMinimumAbsoluteRelativeError, false)
              .scalar("thresholdRelative", 0, 0.5, true)
              .scalar("thresholdAbsolute", 1, 1.0, true)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                auto thresholdRelative = storageRound(g.scalarParam(0));
                auto thresholdAbsolute = storageRound(g.scalarParam(1));
                auto bothZero = logicalAnd(eq(x, g.c(0.0)), eq(y, g.c(0.0)));
                auto re = select(bothZero, g.c(0.0),
                                  storageRound(abs(x - y)) / storageRound(abs(x) + abs(y)));
                return select(re > thresholdRelative,
                              select(abs(x - y) < thresholdAbsolute, g.c(0.0), g.c(1.0)),
                              g.c(0.0));
              })
              .registerSpec(&err));
  // CompareAndSet (pairwise): y where the condition table holds for y, else
  // x, for every mode. compare, eps and mode are T params 0, 2 and 3 (param 1
  // unused, matching the scalar CompareAndSet row above and ops.h's
  // {compare, _, eps, mode} layout). The required params' defaults are only
  // the sample's tArgs: mode 0 with compare 0 selects only y == 0, so the
  // output is x almost everywhere. Mode 5 (y >= compare) with compare 1
  // selects part of every sample, unsigned and BOOL (true) included.
  require(legacyPairwiseRow("CompareAndSet", pairwise::CompareAndSet, false)
              .scalar("compare", 0, 1.0, true)
              .scalar("eps", 2, 0.0, true)
              .scalar("mode", 3, 5.0, true)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                auto compare = storageRound(g.scalarParam(0));
                auto eps = storageRound(g.scalarParam(1));
                auto mode = conditionMode(g.scalarParam(2));
                return select(conditionModeTable(y, storageRound(y - compare), compare, eps, mode,
                                                 conditionModeTail(y, compare, mode)),
                              y, x);
              })
              .registerSpec(&err));
  // CompareAndReplace: y where the condition table (always tested on x, never
  // y) holds, else x. compare, eps and mode are T params 0, 2 and 3 (param 1
  // unused -- CompareAndReplace has no separate "set" value, y fills that
  // role). The sample's tArgs are CompareAndSet's above, for the same reason:
  // x >= 1 selects part of every sample, where x == 0 selects almost none.
  require(legacyPairwiseRow("CompareAndReplace", pairwise::CompareAndReplace, false)
              .scalar("compare", 0, 1.0, true)
              .scalar("eps", 2, 0.0, true)
              .scalar("mode", 3, 5.0, true)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                auto compare = storageRound(g.scalarParam(0));
                auto eps = storageRound(g.scalarParam(1));
                auto mode = conditionMode(g.scalarParam(2));
                return select(conditionModeTable(x, storageRound(x - compare), compare, eps, mode,
                                                 conditionModeTail(x, compare, mode)),
                              y, x);
              })
              .registerSpec(&err));
  // Axpy: alpha * d1 + d2, alpha a T param (ops.h Axpy's BINARY_PARAM_OP arm,
  // params[0], via DECLARE_BINARY_COPY_OP); no T-Arg defaults alpha to 1 (the
  // no-params arm collapses to d1 + d2).
  require(legacyPairwiseRow("Axpy", pairwise::Axpy, false, KernelComputeType::INTEGRAL_AGGREGATE)
              .scalar("alpha", 0, 1.0, false)
              .body([](ExprGraph& g) {
                auto x = g.input(0);
                auto y = g.input(1);
                // alpha is held in Z (params are Z*); alpha * x + y runs in
                // BinaryComputeType and narrows once (ops.h Axpy's BINARY_PARAM_OP).
                auto alpha = storageRound(g.scalarParam(0));
                return storageRound(alpha * x + y);
              })
              .registerSpec(&err));
  // LogPoissonLoss: exp(c) - z * c, z = input(0) (targets), c = input(1)
  // (log_input); ops.h DECLARE_BINARY_COPY_OP's two-array arm.
  require(legacyPairwiseRow("LogPoissonLoss", pairwise::LogPoissonLoss, false, KernelComputeType::INTEGRAL_AGGREGATE)
              .operandEdges(1, sdExpClampEdges(), everyFloatingStorage())
              .body([](ExprGraph& g) {
                auto z = g.input(0);
                auto c = g.input(1);
                // ops.h LogPoissonLoss: the whole chain in BinaryComputeType, narrowed once. Its exp is
                // sd_exp, which clamps c to [-88, 88] (templatemath.h sd_exp): sdExp, never the raw exp.
                return storageRound(sdExp(c) - z * c);
              })
              .registerSpec(&err));
  // LogPoissonLossFull: LogPoissonLoss plus the Stirling term z*log(z) - z +
  // 0.5*log(2*pi*z) for z > 1 and 0 for z <= 1 (ops.h LogPoissonLossFull::stirling,
  // a manually written class, not the DECLARE_BINARY_COPY_OP macro; TensorFlow's
  // compute_full_loss semantics). logEquation is the shared zero-guarded log
  // primitive (KernelSpecBuiltinRegistration.h) that already backs
  // xlogyEquation/ReduceContract's logSumExpProgram; 2*pi below is
  // 2.0 * kPiF64 (KernelExprMath.h), the constant native builds in ComputeT from
  // sd::math::kernel::kPi -- never through X storage (SD_DOUBLE_PI_X rounded 2*pi
  // to HALF/BFLOAT16 first). Native evaluates the whole chain -- exp, both products,
  // both logs and the Stirling sum -- in AggregateType(promote_type3(X,Y,Z))
  // (ops.h LogPoissonLossFull's ComputeT, FLOAT32 for HALF/BFLOAT16) and
  // narrows to storage once at op_logic's return, so the only storage
  // boundary is the final one. legacyPairwiseRow's builtinNativeFloatSignature
  // (NATIVE_FLOAT compute) is that ComputeT: FLOAT32 for HALF/BFLOAT16/FLOAT32,
  // DOUBLE for DOUBLE.
  require(legacyPairwiseRow("LogPoissonLossFull", pairwise::LogPoissonLossFull, false,
                             KernelComputeType::INTEGRAL_AGGREGATE)
              .operandEdges(1, sdExpClampEdges(), everyFloatingStorage())
              .body([](ExprGraph& g) {
                auto z = g.input(0);
                auto c = g.input(1);
                auto stirling = z * logEquation(z, LogEvaluation::COMPUTE) - z +
                                0.5 * logEquation(g.c(2.0 * kPiF64) * z, LogEvaluation::COMPUTE);
                // ops.h LogPoissonLossFull::op_logic: sd_exp<ComputeT, ComputeT>(c), clamped to [-88, 88].
                return storageRound(sdExp(c) - z * c + select(z > 1.0, stirling, g.c(0.0)));
              })
              .registerSpec(&err));
#if NOT_EXCLUDED(OP_cube)
  require(legacyAlias(graph::LEGACY_TRANSFORM_SAME, transform::Cube, "cube"));
#endif
#if NOT_EXCLUDED(OP_rationaltanh)
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::RationalTanh, "rationaltanh"));
#endif
#if NOT_EXCLUDED(OP_rectifiedtanh)
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::RectifiedTanh, "rectifiedtanh"));
#endif
#if NOT_EXCLUDED(OP_rint)
  require(legacyAlias(graph::LEGACY_TRANSFORM_STRICT, transform::Rint, "rint"));
#endif
#if NOT_EXCLUDED(OP_reduce_sum)
  require(legacyAlias(graph::LEGACY_REDUCE_SAME, reduce::Sum, "reduce_sum"));
#endif
#if NOT_EXCLUDED(OP_reduce_max)
  require(legacyAlias(graph::LEGACY_REDUCE_SAME, reduce::Max, "reduce_max"));
#endif
#if NOT_EXCLUDED(OP_reduce_min)
  require(legacyAlias(graph::LEGACY_REDUCE_SAME, reduce::Min, "reduce_min"));
#endif
#if NOT_EXCLUDED(OP_reduce_max)
  // reduce_max_bp (generic/reduce/reduce_max.cpp CUSTOM_OP_IMPL(reduce_max_bp, -1, 1, false, 0, 0), declared under
  // OP_reduce_max): gradO copied onto the IndexMax of each tensor along the dims (none = every axis), +0 elsewhere,
  // in gradI's type. The rank-free composite kReduceMaxBpGraph (RowGraph.cpp, P5 ruling B) states it as a Where over
  // the one-hot of an argmax; its operand rule declines the calls it does not state (rank 0, empty, an axes input,
  // dims native rejects, a gradO length other than the tensor count). Admission is native's DECLARE_TYPES: any input,
  // a float gradI. The sample reduces dims {0, 2} of a rank-3 input, so its squeezed gradO is rank 1.
  {
    extern const RowGraph kReduceMaxBpAxesInputGraph;
    require(categoryRow({"reduce_max_bp", REDUCTION, 2})
                .iArgDefault("dim0", 0, 0)
                .iArgDefault("dim1", 1, 2)
                .sampleInputShapes({{2, 3, 4}, {3}})
                .composite(&kReduceMaxBpGraph)
                .compositeAlternatives({&kReduceMaxBpAxesInputGraph})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_reduce_min)
  // reduce_min_bp (generic/reduce/reduce_min.cpp CUSTOM_OP_IMPL(reduce_min_bp, -1, 1, false, 0, 0)): as reduce_max_bp
  // with IndexMin, through kReduceMinBpGraph's argmin.
  {
    extern const RowGraph kReduceMinBpAxesInputGraph;
    require(categoryRow({"reduce_min_bp", REDUCTION, 2})
                .iArgDefault("dim0", 0, 0)
                .iArgDefault("dim1", 1, 2)
                .sampleInputShapes({{2, 3, 4}, {3}})
                .composite(&kReduceMinBpGraph)
                .compositeAlternatives({&kReduceMinBpAxesInputGraph})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_clipbynorm)
  // clipbynorm / clipbynorm_bp (generic/transforms/clip_by_norm.cpp; helpers/cpu/clip.cpp, helpers/cuda/clip.cu):
  // every tensor along the iArg dims (none = every axis) scaled by clip / |x| where |x| > clip, the scale and its
  // product in the DOUBLE_OR_FLOAT32 accumulator, rounded to the output's type once. The rank-free composites
  // (RowGraph.cpp) state native's steps as cast / reduce_norm2 / set_scalar / divide / multiply / greater / Where row
  // calls; each primary reads the floating-point clip (native's choice whenever one is given), its ClipOperand
  // alternative the clip operand. Their operand rules decline what they do not state (an empty input, a clip operand
  // of more than one element, the axes-operand form, and for the backprop mixed operand types and a gradO shaped
  // unlike x). Admission is native's DECLARE_TYPES. The traits are the op-local descriptors'. The sample's norm of
  // each row of a [4, 8] Gaussian exceeds the clip, so every tensor is clipped.
  require(KernelSpecBuilder("clipbynorm")
              .category(KernelCategory::FUSED_LLM)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .iArgDefault("dim0", 0, 1)
              .sampleInputShapes({{4, 8}})
              .sampleTArgs({0.5})
              .composite(&kClipByNormGraph)
              .compositeAlternatives({&kClipByNormClipOperandGraph})
              .registerSpec(&err));
  require(KernelSpecBuilder("clipbynorm_bp")
              .category(KernelCategory::FUSED_LLM)
              .traits(ops::OP_TRAIT_BACKWARD)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .iArgDefault("dim0", 0, 1)
              .sampleInputShapes({{4, 8}, {4, 8}})
              .sampleTArgs({0.5})
              .composite(&kClipByNormBpGraph)
              .compositeAlternatives({&kClipByNormBpClipOperandGraph})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_clipbyavgnorm)
  // clipbyavgnorm / clipbyavgnorm_bp (generic/transforms/clip_by_averaged_norm.cpp): clipbynorm's program with the
  // average norm |x| / n, through the same composites with an element-count reduce_sum. Native reads the clip operand
  // whenever it is wired (input 1 forward, input 2 backward), else the floating-point clip; the axes are the iArgs
  // only. The sample clip 0.1 is below the rows' average norm, so every tensor is clipped.
  require(KernelSpecBuilder("clipbyavgnorm")
              .category(KernelCategory::FUSED_LLM)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .iArgDefault("dim0", 0, 1)
              .sampleInputShapes({{4, 8}})
              .sampleTArgs({0.1})
              .composite(&kClipByAvgNormGraph)
              .compositeAlternatives({&kClipByAvgNormClipOperandGraph})
              .registerSpec(&err));
  require(KernelSpecBuilder("clipbyavgnorm_bp")
              .category(KernelCategory::FUSED_LLM)
              .traits(ops::OP_TRAIT_BACKWARD)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .iArgDefault("dim0", 0, 1)
              .sampleInputShapes({{4, 8}, {4, 8}})
              .sampleTArgs({0.1})
              .composite(&kClipByAvgNormBpGraph)
              .compositeAlternatives({&kClipByAvgNormBpClipOperandGraph})
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_reduce_prod)
  require(legacyAlias(graph::LEGACY_REDUCE_SAME, reduce::Prod, "reduce_prod"));
#endif
#if NOT_EXCLUDED(OP_reduce_mean)
  require(legacyAlias(graph::LEGACY_REDUCE_FLOAT, reduce::Mean, "reduce_mean"));
#endif
#if NOT_EXCLUDED(OP_reduce_norm1)
  require(legacyAlias(graph::LEGACY_REDUCE_FLOAT, reduce::Norm1, "reduce_norm1"));
#endif
#if NOT_EXCLUDED(OP_reduce_norm2)
  require(legacyAlias(graph::LEGACY_REDUCE_FLOAT, reduce::Norm2, "reduce_norm2"));
#endif
#if NOT_EXCLUDED(OP_reduce_norm_max)
  require(legacyAlias(graph::LEGACY_REDUCE_FLOAT, reduce::NormMax, "reduce_norm_max"));
#endif
#if NOT_EXCLUDED(OP_reduce_sqnorm)
  require(legacyAlias(graph::LEGACY_REDUCE_FLOAT, reduce::SquaredNorm, "reduce_sqnorm"));
#endif

  // ── Legacy REDUCE_FLOAT Entropy family (opNums 8-10): Entropy / LogEntropy /
  // ShannonEntropy have no canonical declarable wrapper (no OP_reduce_entropy
  // exists), so -- like CountNonZero/CountZero/MatchCondition's reduce_long
  // rows above -- each gets its own unguarded standalone legacyRow rather than
  // a legacyAlias onto a declarable. All three share the REDUCE_FLOAT family's
  // DECLARE_ACCUMULATION_SIMD_SAFE_OP macro and InterType contract with
  // Mean/Norm1/Norm2/NormMax/SquaredNorm above, so the same two-signature pair
  // (builtinNativeFloatSignature + reduceFloatFamilyMixedInputSignature)
  // applies. Formulas restated bit-exact from ops.h:
  //   Entropy(x)        = -sum(x * sd_log(x))
  //   LogEntropy(x)      = sd_log(-sum(x * sd_log(x)))
  //   ShannonEntropy(x) = -sum(x * sd_log2(x))
  // sd_log/sd_log2 (platformmath.h p_log/p_log2) both substitute SD_EPSILON
  // for an exact-zero element before taking the logarithm -- logEquation /
  // log2Equation state that contract once; sd_log2's logarithm is the
  // project's LOG2 leaf (ADR-0196), never log(x) / ln(2).
  // The finalize step applies Entropy/ShannonEntropy's negation and
  // LogEntropy's outer log on every lane (ADR-0141: single-source op math).
  // Every map term, the sum and the finalize stay in InterType -- each log is
  // sd_log<X, InterType> or sd_log<InterType, InterType>, so it is evaluated
  // (LogEvaluation::COMPUTE) in InterType -- and the reduction macro's
  // postProcess_logic (op_macros_reduce.h) narrows the result once.
  require(legacyRow("reduce_float", graph::LEGACY_REDUCE_FLOAT, "Entropy", reduce::Entropy, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) {
                           auto x = g.input(1);
                           return g.input(0) + x * logEquation(x, LogEvaluation::COMPUTE);
                         },
                         [](ExprGraph& g) { return -g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce_float", graph::LEGACY_REDUCE_FLOAT, "LogEntropy", reduce::LogEntropy, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) {
                           auto x = g.input(1);
                           return g.input(0) + x * logEquation(x, LogEvaluation::COMPUTE);
                         },
                         [](ExprGraph& g) { return logEquation(-g.input(0), LogEvaluation::COMPUTE); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce_float", graph::LEGACY_REDUCE_FLOAT, "ShannonEntropy", reduce::ShannonEntropy, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) {
                           auto x = g.input(1);
                           return g.input(0) + x * log2Equation(x, LogEvaluation::COMPUTE);
                         },
                         [](ExprGraph& g) { return -g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));

  // ── Legacy absolute-value reductions and p-norms: ASum/AMax/AMin
  // (REDUCE_SAME) and AMean/NormFrobenius/NormP (REDUCE_FLOAT) have no
  // canonical declarable wrapper, so each is a standalone legacyRow like the
  // Entropy family above. Formulas restated from ops.h:
  //   ASum(x)          = |sum |x||, start 0   (update |opOutput| + |old|)
  //   AMax(x)          = |max |x||, start 0   (sd_max skips a NaN element)
  //   AMin(x)          = |min |x||, start MIN for a signed integer, else infinityOrMax<X>
  // AMax / AMin fold magnitudeKey, MIN for AMax and MAX for AMin, each from
  // its monoid's own identity, and finalize through magnitudeOfKey: native
  // keeps |MIN| as MIN's bit pattern and orders it as the largest magnitude.
  // AMax's start (+inf) is above every signed and float key and is |0| as an
  // unsigned key, so an empty slice finalizes to native's 0; AMin's (-inf) is
  // native's own start (MIN, UMAX, +inf) as a key.
  //   AMean(x)         = sum |x| / n           (|x| after the InterType cast)
  //   NormFrobenius(x) = sqrt(sum |x|^2)
  //   NormP(x, p)      = (sum |x|^p)^(1/p)     (p = extraParams[0])
  // A float accumulator only ever holds |x| terms, so ops.h's |old| on the
  // running value is the value itself. An integer ASum's equation is the same
  // until a partial sum overflows, where native re-takes |wrapped partial| at
  // an order its thread/TAD partitioning picks -- no single value to restate.
  require(legacyRow("reduce_same", graph::LEGACY_REDUCE_SAME, "ASum", reduce::ASum, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinBoolSignature(1, "native SD_COMMON_TYPES bool instantiation; body not proven (undescribed)"))
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + abs(g.input(1)); },
                         [](ExprGraph& g) { return abs(g.input(0)); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce_same", graph::LEGACY_REDUCE_SAME, "AMax", reduce::AMax, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinBoolSignature(1, "native SD_COMMON_TYPES bool instantiation; body not proven (undescribed)"))
              .reduction([](ExprGraph& g) { return g.c(std::numeric_limits<double>::infinity()); },
                         [](ExprGraph& g) { return sdMin(magnitudeKey(g.input(1)), g.input(0)); },
                         [](ExprGraph& g) {
                           const Expr acc = g.input(0);
                           const Expr zero = g.c(0.0);
                           return select(logicalAnd(signedCompute(&g), acc > zero), zero, magnitudeOfKey(acc));
                         })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce_same", graph::LEGACY_REDUCE_SAME, "AMin", reduce::AMin, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinBoolSignature(1, "native SD_COMMON_TYPES bool instantiation; body not proven (undescribed)"))
              .reduction([](ExprGraph& g) { return g.c(-std::numeric_limits<double>::infinity()); },
                         [](ExprGraph& g) { return sdMax(magnitudeKey(g.input(1)), g.input(0)); },
                         [](ExprGraph& g) { return magnitudeOfKey(g.input(0)); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce_float", graph::LEGACY_REDUCE_FLOAT, "AMean", reduce::AMean, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(1))
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + abs(g.input(1)); },
                         [](ExprGraph& g) { return g.input(0) / g.input(1); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  // NormFrobenius and NormP over a float X: every float Z (reduceFloatFamilyFloatInputSignature; execReduceFloat's
  // SD_COMMON_TYPES x SD_FLOAT_TYPES selector, X converted straight to AggregateType<Z>).
  require(legacyRow("reduce_float", graph::LEGACY_REDUCE_FLOAT, "NormFrobenius", reduce::NormFrobenius, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(reduceFloatFamilyFloatInputSignature())
              .signature(reduceFloatFamilyMixedInputSignature())
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) {
                           auto v = abs(g.input(1));
                           return g.input(0) + v * v;
                         },
                         [](ExprGraph& g) { return sqrt(g.input(0)); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  // NormP's InterType is double for an integral X (bool included), else
  // AggregateType<Z>: the integer/bool variant is summaryStatsMixedInputSignature's
  // shape -- X widened to a DOUBLE accumulator, float Z independent of X. p is
  // required: with no tArgs native reads extraParams[0] through a null pointer.
  // It is held in Z (LegacyReduceFloatOp's extras.argumentsAsT(z->dataType())).
  // Its default is only the sample's tArg: p = 0 sums |x|^0 = 1 per element and
  // takes pow(n, 1/0) = inf, one constant; 2.5 is neither Norm1 nor Norm2.
  require(legacyRow("reduce_float", graph::LEGACY_REDUCE_FLOAT, "NormP", reduce::NormP, REDUCTION)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(reduceFloatFamilyFloatInputSignature())
              .signature(summaryStatsMixedInputSignature())
              .scalar("p", 0, 2.5, /*required=*/true)
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) { return g.input(0) + pow(abs(g.input(1)), g.scalarParam(0)); },
                         [](ExprGraph& g) { return pow(g.input(0), g.c(1.0) / g.scalarParam(0)); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
#if NOT_EXCLUDED(OP_norm) && NOT_EXCLUDED(OP_reduce_norm1) && NOT_EXCLUDED(OP_reduce_norm2) && \
    NOT_EXCLUDED(OP_reduce_norm_max)
  // norm (generic/reduce/norm.cpp): one legacy reduction per mode, (int)T_ARG(0) -- NormFrobenius, Norm2, Norm1,
  // NormMax, or NormP with p = T_ARG(1) -- over the iArg axes or real input 1's values. The rank-free composites
  // (RowGraph.cpp, kNorm*Graph) are each ONE call of that reduction's own single-monoid row; each graph's rule decodes
  // the mode through native's switch and admits only the calls it sends to its fold, so selectedRowGraphFor picks the
  // graph and no combine is chosen at run time. A NaN or out-of-int mode (native's (int) cast is undefined there), a
  // mode-0 call outside its matrix domain and a p-norm without T_ARG(1) decline with native's reason. Admission is
  // native's DECLARE_TYPES: any input, a float output; each called row admits integer and bool x into every float z,
  // and float x into every float z (reduce_norm_max reads a DOUBLE x into HALF/BFLOAT16 through z, as native narrows it).
  require(categoryRow({"norm", REDUCTION, 1})
              .sampleInputShapes({{4, 8}})
              .sampleTArgs({0.0})
              .composite(&kNormFrobeniusGraph)
              .compositeAlternatives({&kNormNorm2Graph, &kNormNorm1Graph, &kNormNormMaxGraph, &kNormNormPGraph,
                                      &kNormFrobeniusAxesInputGraph, &kNormNorm2AxesInputGraph,
                                      &kNormNorm1AxesInputGraph, &kNormNormMaxAxesInputGraph,
                                      &kNormNormPAxesInputGraph})
              .registerSpec(&err));
#endif

  // ── Legacy BROADCAST (coverage-reconcile R10): the 31-entry typed-legacy
  // broadcast family, keyed by (family, opNum) through metaOpRow; these rows
  // are the only admission source for it on every lane. Each
  // broadcast functor is identical to its scalar sibling above; this block
  // states the array-vs-array shape once per op, aliasing onto an existing
  // two-array declarable where one runs the same kernel and registering a
  // dedicated row (the already-verified scalar body, restated through
  // legacyBroadcastRow for two arrays) everywhere no such declarable exists.
#if NOT_EXCLUDED(OP_add)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::Add, "add"));
#endif
#if NOT_EXCLUDED(OP_subtract)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::Subtract, "subtract"));
#endif
#if NOT_EXCLUDED(OP_multiply)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::Multiply, "multiply"));
#endif
#if NOT_EXCLUDED(OP_divide)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::Divide, "divide"));
#endif
#if NOT_EXCLUDED(OP_assign)
  // CopyPws (ops.h): static_cast<Z>(d2), the broadcast operand itself.
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::CopyPws, "assign"));
#endif
#if NOT_EXCLUDED(OP_maximum)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::MaxPairwise, "maximum"));
#endif
#if NOT_EXCLUDED(OP_minimum)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::MinPairwise, "minimum"));
#endif
#if NOT_EXCLUDED(OP_floormod)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::FloorMod, "floormod"));
#endif
#if NOT_EXCLUDED(OP_truncatediv)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::TruncateDiv, "truncatediv"));
#endif
#if NOT_EXCLUDED(OP_reversemod)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::ReverseMod, "reversemod"));
#endif
#if NOT_EXCLUDED(OP_divide_no_nan)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::DivideNoNan, "divide_no_nan"));
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::SafeDivide, "divide_no_nan"));
#endif
#if NOT_EXCLUDED(OP_xdivy)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::Xdivy, "xdivy"));
#endif
#if NOT_EXCLUDED(OP_xlogy)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::Xlogy, "xlogy"));
#endif
#if NOT_EXCLUDED(OP_xlog1py)
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::Xlog1py, "xlog1py"));
#endif
  // ReverseDivide / ReverseSubtract / Pow / AMaxPairwise / AMinPairwise / Mod
  // / SquaredSubtract / Atan2 / PowDerivative: no array-vs-array declarable
  // runs these kernels, so each registers directly through legacyBroadcastRow
  // with its scalar twin's equation.
  require(legacyBroadcastRow("ReverseDivide", broadcast::ReverseDivide, true)
              .body([](ExprGraph& g) { return g.input(1) / g.input(0); })
              .registerSpec(&err));
  require(legacyBroadcastRow("ReverseSubtract", broadcast::ReverseSubtract, true)
              .body([](ExprGraph& g) { return g.input(1) - g.input(0); })
              .registerSpec(&err));
  require(legacyBroadcastRow("Pow", broadcast::Pow, false)
              .body([](ExprGraph& g) { return pow(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyBroadcastRow("AMaxPairwise", broadcast::AMaxPairwise, true)
              .body([](ExprGraph& g) { return absMaxEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyBroadcastRow("AMinPairwise", broadcast::AMinPairwise, true)
              .body([](ExprGraph& g) { return absMinEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyBroadcastRow("SquaredSubtract", broadcast::SquaredSubtract, true)
              .body([](ExprGraph& g) { return squaredDifferenceEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyBroadcastRow("Mod", broadcast::Mod, true)
              .body([](ExprGraph& g) { return modEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyBroadcastRow("Atan2", broadcast::Atan2, false)
              .body([](ExprGraph& g) { return g.binary(ExprOp::ATAN2, g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyBroadcastRow("PowDerivative", broadcast::PowDerivative, false)
              .body([](ExprGraph& g) { return powDerivativeEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // LogicalOr / LogicalXor / LogicalAnd: legacyIntBitwiseRow's shape.
  require(legacyIntBitwiseRow("broadcast", graph::LEGACY_BROADCAST, "LogicalOr", broadcast::LogicalOr)
              .body([](ExprGraph& g) { return bitOr(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyIntBitwiseRow("broadcast", graph::LEGACY_BROADCAST, "LogicalXor", broadcast::LogicalXor)
              .body([](ExprGraph& g) { return bitXor(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyIntBitwiseRow("broadcast", graph::LEGACY_BROADCAST, "LogicalAnd", broadcast::LogicalAnd)
              .body([](ExprGraph& g) { return bitAnd(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyRow("broadcast", graph::LEGACY_BROADCAST, "LogicalNot", broadcast::LogicalNot, BINARY)
              .dtypes(KDT_FLOAT_TYPES | kIntBitTypes)
              .signature(builtinNativeFloatSignature(2))
              .signature(integerSubsetSignature(2, kIntBitTypes))
              .signature(integerSubsetSignature(2, KDT_I64 | KDT_U64 | KDT_BOOL, kIntConverted))
              .body([](ExprGraph& g) { return legacyLogicalNotEquation(g.input(0), g.input(1)); })
              .registerSpec(&err));
  // FloorDiv: sd_floor of the double quotient, saturated into the storage type.
  // y == 0 is defined (see the "floordiv" broadcastable row's own note in
  // KernelSpecFusedMembers.cpp: the generic NARROW step resolves DOUBLE ->
  // integer storage as ConversionRule::SATURATING_FLOAT_TO_INT, matching
  // native's sd::sd_cast<double, Z>). Over integer and bool storage that is
  // the same body at DOUBLE compute (IntegralFloatBodySignature.h).
  require(legacyRow("broadcast", graph::LEGACY_BROADCAST, "FloorDiv", broadcast::FloorDiv, BINARY)
              .dtypes(KDT_FLOAT_TYPES | kBuiltinNonFloatTypes)
              .signature(doubleFloatSignature(2))
              .signature(integralFloatBodySignature(kBuiltinNonFloatTypes, 2, KernelComputeType::DOUBLE))
              .body([](ExprGraph& g) { return floor(g.input(0) / g.input(1)); })
              .registerSpec(&err));
  // IGamma / IGammac: broadcast::IGamma/IGammac (BROADCAST_OPS_PART3,
  // loops/legacy_ops.h opNum 32/33) run the exact same functor the
  // declarable igamma/igammac ops dispatch to -- BROADCASTABLE_OP_IMPL(
  // igamma,...)/(igammac,...) (generic/broadcastable/igamma(c).cpp) call
  // BroadcastHelper::broadcastApply(BroadcastOpsTuple::IGamma(c)(), x, y, z)
  // with x=INPUT_VARIABLE(0), y=INPUT_VARIABLE(1) -- the same (a, x)
  // argument order sd_igamma/sd_igammac(a, x) (templatemath.h) read, so this
  // is a genuine alias, not a different op. "igamma"/"igammac" are
  // registered above with real ExprGraph bodies using the IGAMMA/IGAMMAC
  // intrinsics (KernelExpr.h), composed on every lane that maps
  // ExprOp::BOUNDED_LOOP (see KernelExpr.h's doc comment). legacyAlias
  // requires an existing spec of the same name and category trait, which
  // these rows satisfy regardless of lane admission.
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::IGamma, "igamma"));
  require(legacyAlias(graph::LEGACY_BROADCAST, broadcast::IGammac, "igammac"));
  // SCALAR (47/48) and PAIRWISE_TRANSFORM (39/40) IGamma/IGammac: the same
  // simdOps::IGamma/IGammac functor (DECLARE_BINARY_MATH_OP, ops.h) BROADCAST
  // dispatches to above -- the op body is instantiated once per element type
  // and shared across every legacy family that names it (SCALAR_OPS,
  // PAIRWISE_TRANSFORM_OPS and BROADCAST_OPS all list opNumbers that resolve
  // to this one template), so d1=a (the shape parameter), d2=x (the
  // evaluation point) for all three families identically -- confirmed
  // against sd_igamma(X a, Y x)/sd_igammac (templatemath.h) and the "igamma"/
  // "igammac" canonical rows' own body(IGAMMA(input(0)=a, input(1)=x)) above:
  // LegacyScalarOp and LegacyPairwiseTransformOp both wire operand 0 = the
  // array (x()), operand 1 = the second operand (scalar()/y()), the exact
  // same positional convention BROADCAST's own working alias already relies
  // on, so none of the three families swaps a and x.
  // SCALAR (47/48) IGamma/IGammac take 1 tensor (a) + 1 scalar tArg (x), so they register as
  // dedicated legacyScalarRow rows (carrying legacyFamily=LEGACY_SCALAR so kernelExprTArgInputCount
  // and bindKernelExprTArgInputs bind tArg 0 as input 1), rather than aliasing the 2-tensor canonical
  // "igamma"/"igammac" rows.
  require(legacyScalarRow("IGamma", scalar::IGamma, false)
              .body([](ExprGraph& g) {
                Expr result = g.binary(ExprOp::IGAMMA, g.input(0), g.input(1));
                g.setNodePolicy(result, DataType::DOUBLE, false);
                return result;
              })
              .registerSpec(&err));
  require(legacyScalarRow("IGammac", scalar::IGammac, false)
              .body([](ExprGraph& g) {
                Expr result = g.binary(ExprOp::IGAMMAC, g.input(0), g.input(1));
                g.setNodePolicy(result, DataType::DOUBLE, false);
                return result;
              })
              .registerSpec(&err));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::IGamma, "igamma"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_TRANSFORM, pairwise::IGammac, "igammac"));

  // ── Legacy BROADCAST_BOOL / PAIRWISE_BOOL (coverage-reconcile R10): the
  // 12-entry typed-legacy bool families, keyed by (family, opNum) through
  // metaOpRow and admitted on every lane from these rows alone; nine of each
  // run the same two-array kernel
  // as an existing predicate/logical declarable above and alias onto it
  // (SCALAR_BOOL's own ops compare an array against a scalar tArg instead,
  // which is why that family above uses dedicated legacyComparisonRow rows
  // rather than aliases -- these two are genuinely two-array). The remaining
  // three (Epsilon, MatchCondition, Not) have no two-array declarable to
  // alias onto and register directly through legacyArrayBoolRow /
  // legacyArrayWideBoolRow, the two-array shape of legacyComparisonRow /
  // legacyWideComparisonRow's own Epsilon/MatchCondition/Not rows above.
#if NOT_EXCLUDED(OP_equals)
  require(legacyAlias(graph::LEGACY_BROADCAST_BOOL, broadcast::EqualTo, "equals"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_BOOL, pairwise::EqualTo, "equals"));
#endif
#if NOT_EXCLUDED(OP_greater)
  require(legacyAlias(graph::LEGACY_BROADCAST_BOOL, broadcast::GreaterThan, "greater"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_BOOL, pairwise::GreaterThan, "greater"));
#endif
#if NOT_EXCLUDED(OP_less)
  require(legacyAlias(graph::LEGACY_BROADCAST_BOOL, broadcast::LessThan, "less"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_BOOL, pairwise::LessThan, "less"));
#endif
#if NOT_EXCLUDED(OP_greater_equal)
  require(legacyAlias(graph::LEGACY_BROADCAST_BOOL, broadcast::GreaterThanOrEqual, "greater_equal"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_BOOL, pairwise::GreaterThanOrEqual, "greater_equal"));
#endif
#if NOT_EXCLUDED(OP_not_equals)
  require(legacyAlias(graph::LEGACY_BROADCAST_BOOL, broadcast::NotEqualTo, "not_equals"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_BOOL, pairwise::NotEqualTo, "not_equals"));
#endif
#if NOT_EXCLUDED(OP_less_equal)
  require(legacyAlias(graph::LEGACY_BROADCAST_BOOL, broadcast::LessThanOrEqual, "less_equal"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_BOOL, pairwise::LessThanOrEqual, "less_equal"));
#endif
  // Legacy broadcast/pairwise And, Or, Xor honour extraArgs[0] (comparable, default 0):
  // simdOps::And/Or/Xor compare d1 != comp and d2 != comp (ops.h:1132, 2085, 2100).
  // When comparable == 0 (no extraArgs), d != 0 matches static_cast<bool>(d) across all
  // common dtypes. Keep LOGICAL category and kLogicalTraits matching Legacy*BoolOp.
  auto legacyLogicalBoolRow = [&](const char* family, int familyCode, const char* functor, int opNum) {
    auto builder = legacyRow(family, familyCode, functor, opNum, LOGICAL);
    builder.inputs(2)
        .traits(kLogicalTraits)
        .dtypes(KDT_COMMON_TYPES)
        .signature(predicateSignature(2, KDT_F32 | KDT_F64))
        .signature(predicateSignatureWithCompute(2, KDT_F16 | KDT_BF16 | KDT_BOOL, KernelComputeType::STORAGE))
        .signature(predicateSignature(2, KDT_INTEGER_TYPES))
        .scalar("comparable", 0, 0.0);
    return builder;
  };
#if NOT_EXCLUDED(OP_boolean_and)
  require(legacyLogicalBoolRow("broadcast_bool", graph::LEGACY_BROADCAST_BOOL, "And", broadcast::And)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                return logicalAnd(ne(g.input(0), comp), ne(g.input(1), comp));
              })
              .registerSpec(&err));
  require(legacyLogicalBoolRow("pairwise_bool", graph::LEGACY_PAIRWISE_BOOL, "And", pairwise::And)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                return logicalAnd(ne(g.input(0), comp), ne(g.input(1), comp));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_boolean_or)
  require(legacyLogicalBoolRow("broadcast_bool", graph::LEGACY_BROADCAST_BOOL, "Or", broadcast::Or)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                return logicalOr(ne(g.input(0), comp), ne(g.input(1), comp));
              })
              .registerSpec(&err));
  require(legacyLogicalBoolRow("pairwise_bool", graph::LEGACY_PAIRWISE_BOOL, "Or", pairwise::Or)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                return logicalOr(ne(g.input(0), comp), ne(g.input(1), comp));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_boolean_xor)
  require(legacyLogicalBoolRow("broadcast_bool", graph::LEGACY_BROADCAST_BOOL, "Xor", broadcast::Xor)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                auto a = ne(g.input(0), comp);
                auto b = ne(g.input(1), comp);
                return logicalOr(logicalAnd(logicalNot(a), b), logicalAnd(a, logicalNot(b)));
              })
              .registerSpec(&err));
  require(legacyLogicalBoolRow("pairwise_bool", graph::LEGACY_PAIRWISE_BOOL, "Xor", pairwise::Xor)
              .body([](ExprGraph& g) {
                auto comp = g.scalarParam(0);
                auto a = ne(g.input(0), comp);
                auto b = ne(g.input(1), comp);
                return logicalOr(logicalAnd(logicalNot(a), b), logicalAnd(a, logicalNot(b)));
              })
              .registerSpec(&err));
#endif
  // Epsilon over (x, y): |x - y| as a T, at most eps (tArg 0) or (T)1e-5; the
  // array-pair shape of legacyWideComparisonRow's own Epsilon row above --
  // same integerDescribed=false reason (epsilonEquation's 1e-5 constant).
  // As there, independently drawn operands never meet: every third row of x
  // is y's (y's own row, or the whole broadcast y), the next 5e-6 from it; a
  // pairwise y takes every third element of x and the next 5e-6 from it.
  require(
      legacyArrayWideBoolRow("broadcast_bool", graph::LEGACY_BROADCAST_BOOL, "Epsilon", broadcast::Epsilon,
                              /*integerDescribed=*/false)
          .scalar("eps", 0, -std::numeric_limits<double>::infinity())
          .sampleOperandRelation({0, 1, 3, 0, 0.0, true})
          .sampleOperandRelation({0, 1, 3, 1, 5e-6, true})
          .body([](ExprGraph& g) { return epsilonEquation(g.input(0), g.input(1), g.scalarParam(0)); })
          .registerSpec(&err));
  require(
      legacyArrayWideBoolRow("pairwise_bool", graph::LEGACY_PAIRWISE_BOOL, "Epsilon", pairwise::Epsilon,
                              /*integerDescribed=*/false)
          .scalar("eps", 0, -std::numeric_limits<double>::infinity())
          .sampleOperandRelation({1, 0, 3, 0, 0.0, false})
          .sampleOperandRelation({1, 0, 3, 1, 5e-6, false})
          .body([](ExprGraph& g) { return epsilonEquation(g.input(0), g.input(1), g.scalarParam(0)); })
          .registerSpec(&err));
  // MatchCondition over (x, y): eps and mode are T params 0 and 1 -- same
  // integerDescribed=true reason as legacyWideComparisonRow's MatchCondition
  // row above (matchConditionEquation embeds no non-integer constant).
  require(
      legacyArrayWideBoolRow("broadcast_bool", graph::LEGACY_BROADCAST_BOOL, "MatchCondition",
                              broadcast::MatchCondition, /*integerDescribed=*/true)
          .scalar("eps", 0, 0.0)
          .scalar("mode", 1, 0.0)
          .sampleOperandRelation({0, 1, 3, 0, 0.0, true})
          .sampleOperandRelation({0, 1, 3, 1, 5e-6, true})
          .body([](ExprGraph& g) {
            return matchConditionEquation(g.input(0), g.input(1), g.scalarParam(0), conditionMode(g.scalarParam(1)));
          })
          .registerSpec(&err));
  require(
      legacyArrayWideBoolRow("pairwise_bool", graph::LEGACY_PAIRWISE_BOOL, "MatchCondition",
                              pairwise::MatchCondition, /*integerDescribed=*/true)
          .scalar("eps", 0, 0.0)
          .scalar("mode", 1, 0.0)
          .sampleOperandRelation({1, 0, 3, 0, 0.0, false})
          .sampleOperandRelation({1, 0, 3, 1, 5e-6, false})
          .body([](ExprGraph& g) {
            return matchConditionEquation(g.input(0), g.input(1), g.scalarParam(0), conditionMode(g.scalarParam(1)));
          })
          .registerSpec(&err));
  // Not over (x, y): x != y.
  require(legacyArrayBoolRow("broadcast_bool", graph::LEGACY_BROADCAST_BOOL, "Not", broadcast::Not)
              .body([](ExprGraph& g) { return ne(g.input(0), g.input(1)); })
              .registerSpec(&err));
  require(legacyArrayBoolRow("pairwise_bool", graph::LEGACY_PAIRWISE_BOOL, "Not", pairwise::Not)
              .body([](ExprGraph& g) { return ne(g.input(0), g.input(1)); })
              .registerSpec(&err));

  // ── Legacy SCALAR_INT / PAIRWISE_INT / BROADCAST_INT (coverage-reconcile
  // R10): three negative family codes (LegacyOpTypeCodes.h) the legacy
  // eager int-ops entry points use -- the Java DSP wire protocol allocates no
  // separate family code for them, so these rows are what metaOpRow resolves
  // them to on every lane. All three reuse the same seven (opNum, functor) pairs as the
  // canonical bitwise_and / bitwise_or / bitwise_xor / shift_bits /
  // rshift_bits / cyclic_shift_bits / cyclic_rshift_bits rows, so each
  // aliases onto its own declarable rather than restating the body.
#if NOT_EXCLUDED(OP_bitwise_and)
  require(legacyAlias(graph::LEGACY_SCALAR_INT, scalar::IntAnd, "bitwise_and"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_INT, pairwise::IntAnd, "bitwise_and"));
  require(legacyAlias(graph::LEGACY_BROADCAST_INT, broadcast::IntAnd, "bitwise_and"));
#endif
#if NOT_EXCLUDED(OP_bitwise_or)
  require(legacyAlias(graph::LEGACY_SCALAR_INT, scalar::IntOr, "bitwise_or"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_INT, pairwise::IntOr, "bitwise_or"));
  require(legacyAlias(graph::LEGACY_BROADCAST_INT, broadcast::IntOr, "bitwise_or"));
#endif
#if NOT_EXCLUDED(OP_bitwise_xor)
  require(legacyAlias(graph::LEGACY_SCALAR_INT, scalar::IntXor, "bitwise_xor"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_INT, pairwise::IntXor, "bitwise_xor"));
  require(legacyAlias(graph::LEGACY_BROADCAST_INT, broadcast::IntXor, "bitwise_xor"));
#endif
#if NOT_EXCLUDED(OP_shift_bits)
  require(legacyAlias(graph::LEGACY_SCALAR_INT, scalar::ShiftLeft, "shift_bits"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_INT, pairwise::ShiftLeft, "shift_bits"));
  require(legacyAlias(graph::LEGACY_BROADCAST_INT, broadcast::ShiftLeft, "shift_bits"));
#endif
#if NOT_EXCLUDED(OP_rshift_bits)
  require(legacyAlias(graph::LEGACY_SCALAR_INT, scalar::ShiftRight, "rshift_bits"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_INT, pairwise::ShiftRight, "rshift_bits"));
  require(legacyAlias(graph::LEGACY_BROADCAST_INT, broadcast::ShiftRight, "rshift_bits"));
#endif
#if NOT_EXCLUDED(OP_cyclic_shift_bits)
  require(legacyAlias(graph::LEGACY_SCALAR_INT, scalar::CyclicShiftLeft, "cyclic_shift_bits"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_INT, pairwise::CyclicShiftLeft, "cyclic_shift_bits"));
  require(legacyAlias(graph::LEGACY_BROADCAST_INT, broadcast::CyclicShiftLeft, "cyclic_shift_bits"));
#endif
#if NOT_EXCLUDED(OP_cyclic_rshift_bits)
  require(legacyAlias(graph::LEGACY_SCALAR_INT, scalar::CyclicShiftRight, "cyclic_rshift_bits"));
  require(legacyAlias(graph::LEGACY_PAIRWISE_INT, pairwise::CyclicShiftRight, "cyclic_rshift_bits"));
  require(legacyAlias(graph::LEGACY_BROADCAST_INT, broadcast::CyclicShiftRight, "cyclic_rshift_bits"));
#endif

  // Native REDUCE_BOOL converts each mapped value to BOOL before its fold.
  // A zero/one map and MIN/MAX express AND/OR in the input's numeric carrier,
  // preserving the predicate domain and the exact native empty identities.
  auto predicateFold = [](const char* name, int number, bool all, auto predicate) {
    return legacyRow("reduce_bool", graph::LEGACY_REDUCE_BOOL, name, number, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .signature(predicateSignature(1, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(predicateSignature(1, KDT_INTEGER_TYPES))
              .reduction([all](ExprGraph& g) { return g.c(all ? 1.0 : 0.0); },
                         [all, predicate](ExprGraph& g) {
                           const Expr mapped = select(predicate(g.input(1)), g.c(1.0), g.c(0.0));
                           return all ? min(g.input(0), mapped) : max(g.input(0), mapped);
                         },
                         [](ExprGraph& g) { return truthy(g.input(0)); })
              .reduceBlock(reduceKernelBlock());
  };
  require(predicateFold("Any", reduce::Any, false, [](Expr x) { return truthy(x); }).registerSpec(&err));
  require(predicateFold("All", reduce::All, true, [](Expr x) { return truthy(x); }).registerSpec(&err));
  require(predicateFold("IsFinite", reduce::IsFinite, false, [](Expr x) { return isFinite(x); }).registerSpec(&err));
  require(predicateFold("IsInfOrNan", reduce::IsInfOrNan, false,
                        [](Expr x) { return logicalOr(isInfinite(x), ne(x, x)); }).registerSpec(&err));
  require(predicateFold("IsNan", reduce::IsNan, false, [](Expr x) { return ne(x, x); }).registerSpec(&err));
  require(predicateFold("IsInf", reduce::IsInf, false, [](Expr x) { return isInfinite(x); }).registerSpec(&err));
  require(predicateFold("IsPositive", reduce::IsPositive, false,
                        [](Expr x) { return x > x.graph()->c(0.0); }).registerSpec(&err));
  require(predicateFold("IsNegative", reduce::IsNegative, false,
                        [](Expr x) { return x < x.graph()->c(0.0); }).registerSpec(&err));

  // ── Legacy REDUCE_LONG (coverage-reconcile R10): the 3-entry typed-legacy
  // long-reduction family, keyed by (family, opNum) through metaOpRow.
  // CountNonZero / CountZero sum a per-element 0/1 indicator and cast the raw
  // SUM to I64 (a literal count, not a BOOL cast; ops.h
  // DECLARE_SIMPLE_REDUCTION_OP); MatchCondition sums the per-element
  // matchConditionEquation indicator the same way (the REDUCE_LONG
  // MatchCondition class in ops.h, sharing the same op_logic switch table as
  // scalar::MatchCondition / the _BOOL families' MatchCondition above).
  require(legacyRow("reduce_long", graph::LEGACY_REDUCE_LONG, "CountNonZero", reduce::CountNonZero, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .signature(countSignature(1, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(countSignature(1, KDT_INTEGER_TYPES))
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) {
                           return g.input(0) + countIndicator(g, ne(g.input(1), g.c(0.0)));
                         },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce_long", graph::LEGACY_REDUCE_LONG, "CountZero", reduce::CountZero, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .signature(countSignature(1, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(countSignature(1, KDT_INTEGER_TYPES))
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) {
                           return g.input(0) + countIndicator(g, eq(g.input(1), g.c(0.0)));
                         },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  // MatchCondition over (x, compare, eps, mode): tArgs 0/1/2, held in X
  // (LegacyReduceLongOp's extras.argumentsAsT(x->dataType())). With no tArgs
  // native's extraParams is null and op() counts nothing, a call the
  // (0, 0, EQ) defaults would answer differently, so the indicator gates on
  // the group's presence; fewer than three reads past the extraParams it was
  // given and is rejected (resolveScalarParam).
  require(legacyRow("reduce_long", graph::LEGACY_REDUCE_LONG, "MatchCondition", reduce::MatchCondition, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .signature(countSignature(1, KDT_FLOAT_TYPES | KDT_BOOL))
              .signature(countSignature(1, KDT_INTEGER_TYPES))
              .scalar("compare", 0, 0.0)
              .scalar("eps", 1, 0.0)
              .scalar("mode", 2, 0.0)
              .scalarTArgGroupBound("conditionBound", 0, 3)
              .reduction([](ExprGraph& g) { return g.c(0.0); },
                         [](ExprGraph& g) {
                           return g.input(0) + countIndicator(g, matchConditionWhenBound(g, g.input(1), 0));
                         },
                         [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));

  // ── Legacy INDEX_REDUCE FirstIndex / LastIndex: the smallest / largest
  // position whose element satisfies MatchConditionBool(x, compare, eps, mode)
  // in the C order of the reduced axes, -1 when none does (an empty slice
  // included). compare, eps and mode are tArgs 0-2 held in X; with none
  // (null extraParams) the functor matches nothing, so the predicate gates on
  // the group's presence, as on MatchConditionBool. The index map is that
  // predicate as 1 / 0, the FIRST_MATCH / LAST_MATCH fold ReduceContract.h
  // states. The shared predicate explicitly rounds x - compare to X,
  // including 16-bit storage. Bool's native arithmetic is distinct from the
  // integer signatures. ──
  auto matchIndexArgs = [](ReduceExpansion expansion) {
    ReduceArgSpec args = expansionArgs(expansion);
    args.indexMap = exprGraphOf([](ExprGraph& g) {
      return select(matchConditionWhenBound(g, g.input(0), 0), g.c(1.0), g.c(0.0));
    });
    return args;
  };
  const struct {
    const char* functor;
    int opNum;
    ReduceExpansion expansion;
  } matchIndexRows[] = {{"FirstIndex", indexreduce::FirstIndex, ReduceExpansion::FIRST_MATCH},
                        {"LastIndex", indexreduce::LastIndex, ReduceExpansion::LAST_MATCH}};
  for (const auto& row : matchIndexRows)
    require(legacyRow("indexreduce", graph::LEGACY_INDEX_REDUCE, row.functor, row.opNum, REDUCTION)
                .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
                .signature(reduceIndexFloatSignature(KDT_FLOAT_TYPES))
                .signature(undescribedReduceIndexSignature(KDT_BOOL, "the same functor in bool storage"))
                .signature(reduceIndexIntegerSignature())
                .scalar("compare", 0, 0.0)
                .scalar("eps", 1, 0.0)
                .scalar("mode", 2, 0.0)
                .scalarTArgGroupBound("conditionBound", 0, 3)
                .reduceArgs(matchIndexArgs(row.expansion))
                .reduceBlock(reduceKernelBlock())
                .registerSpec(&err));

  // ── Legacy REDUCE3 (reduce3Pair, ADR-0141 extension): the 8-entry
  // typed-legacy two-array reduction family. Each op_logic in ops.h computes
  // its per-element term in x/y's own shared storage type and only casts the
  // final value to the independently typed output Z
  // (BUILD_DOUBLE_SELECTOR(xType, zType, Reduce3, ..., SD_COMMON_TYPES,
  // SD_FLOAT_TYPES) in NativeOpExecutioner_reduce.cpp); reduce3FloatSignature/
  // reduce3AggregateSignature above claim exactly that native contract, never
  // a wider cast the body does not perform. Native semantics (verified
  // against ops.h / op_macros_reduce.h / op_macros_special.h):
  //   ManhattanDistance:    SUM  of |x - y|,                        start 0
  //   EuclideanDistance:    SUM  of (x - y)^2,         finalize sqrt(acc)
  //   Dot:                  SUM  of x * y,                          start 0
  //   SimpleHammingDistance:SUM  of (x == y ? 0 : 1),  finalize acc / n
  //   EqualsWithEps:        PROD of (|x - y| <= eps ? 1 : 0),        start 1
  //                         (AND-over-{0,1} via Nd4j's tArg[2] eps convention
  //                         -- EqualsWithEps.java's configureEpsilon() packs
  //                         extraArgs = {0.0, 0.0, eps}, so eps is always
  //                         tArg index 2; default Nd4j.EPS_THRESHOLD = 1e-5)
  //   CosineSimilarity:     SUM of x*y, extras SUM(x*x)/SUM(y*y),
  //                         finalize acc / (sqrt(extra0) * sqrt(extra1))
  //   CosineDistance:       same accumulation as CosineSimilarity,
  //                         finalize 1 - acc / (sqrt(extra0) * sqrt(extra1))
  //   JaccardDistance:      main accumulator unused (native op_logic always
  //                         returns 0), extras SUM(min(x,y))/SUM(max(x,y))
  //                         (AND/OR over bool collapse to min/max over {0,1}),
  //                         finalize 1 - extra0 / extra1
  // Every row below was walked through both KernelSpec::validate() and
  // validateSignature(): dataStreams == 2 from .reduction3() satisfies the
  // dataStreams-sized expectedInputs check (KernelSpec.cpp validateSignature,
  // ~line 503) and the combine's own inputArity() == 1 + dataStreams
  // structural check (KernelSpec.cpp's row validate(), reduceContract's
  // reduction.combine gate); reduce3FloatSignature's SAME_AS_INPUT0/
  // NATIVE_FLOAT pair and reduce3AggregateSignature's ANY_IN_MASK/
  // OUTPUT_AGGREGATE pair each supply sameInputTypes with both stream masks
  // identical (x, y always share one storage type), so the generic "shares
  // one input dtype across different masks" and OUTPUT_AGGREGATE-specific
  // checks both pass; every combine/extra root is ADD or MUL over an
  // INPUT(0) accumulator leaf exactly as decodeCombineMonoid requires, with
  // the mapped subtree never reading the accumulator back; every init is a
  // bare CONST_F leaf. JaccardDistance's main combine folds the literal 0.0
  // native's op_logic returns through a select(eq(x, y), 0.0, 0.0) rather
  // than a bare "+ c(0.0)": the structural combine.inputArity() check
  // requires every row's primary combine to syntactically reference every
  // bound stream, which a combine that never reads INPUT(2) at all does not
  // -- the select's two branches keep the value exactly 0.0 (NaN/Inf-safe,
  // unlike multiplying x or y by 0.0) while its condition reads both x and
  // y. CosineSimilarity/CosineDistance/JaccardDistance's finalize reaching
  // INPUT(2)/INPUT(3) (each extra's own accumulator) is admitted by the
  // finalize arity bound widening to 2 + extras.size() for a row with
  // extras, not the extras-less row's fixed bound of 2.
  require(legacyRow("reduce3", graph::LEGACY_REDUCE3, "ManhattanDistance", reduce3::ManhattanDistance, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
              .signature(reduce3AggregateSignature(KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES))
              .reduction3([](ExprGraph& g) { return g.c(0.0); },
                          [](ExprGraph& g) { return g.input(0) + abs(g.input(1) - g.input(2)); },
                          [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce3", graph::LEGACY_REDUCE3, "EuclideanDistance", reduce3::EuclideanDistance, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
              .signature(reduce3AggregateSignature(KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES))
              .reduction3([](ExprGraph& g) { return g.c(0.0); },
                          [](ExprGraph& g) {
                            auto diff = g.input(1) - g.input(2);
                            return g.input(0) + diff * diff;
                          },
                          [](ExprGraph& g) { return sqrt(g.input(0)); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce3", graph::LEGACY_REDUCE3, "CosineSimilarity", reduce3::CosineSimilarity, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
              .signature(reduce3AggregateSignature(KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES))
              .reduction3([](ExprGraph& g) { return g.c(0.0); },
                          [](ExprGraph& g) { return g.input(0) + g.input(1) * g.input(2); },
                          [](ExprGraph& g) { return g.input(0) / (sqrt(g.input(2)) * sqrt(g.input(3))); })
              .reductionExtra([](ExprGraph& g) { return g.c(0.0); },
                              [](ExprGraph& g) { return g.input(0) + g.input(1) * g.input(1); })
              .reductionExtra([](ExprGraph& g) { return g.c(0.0); },
                              [](ExprGraph& g) { return g.input(0) + g.input(2) * g.input(2); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce3", graph::LEGACY_REDUCE3, "Dot", reduce3::Dot, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
              .signature(reduce3AggregateSignature(KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES))
              .reduction3([](ExprGraph& g) { return g.c(0.0); },
                          [](ExprGraph& g) { return g.input(0) + g.input(1) * g.input(2); },
                          [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce3", graph::LEGACY_REDUCE3, "EqualsWithEps", reduce3::EqualsWithEps, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
              .signature(reduce3AggregateSignature(KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES))
              .scalar("eps", 2, 1e-5)
              // Every third row of y is x's and the next lies 5e-6 from it (inside eps), so the per-row results are
              // not all the independently drawn rows' one count.
              .sampleOperandRelation({1, 0, 3, 0, 0.0, true})
              .sampleOperandRelation({1, 0, 3, 1, 5e-6, true})
              .reduction3([](ExprGraph& g) { return g.c(1.0); },
                          [](ExprGraph& g) {
                            auto within = abs(g.input(1) - g.input(2)) <= g.scalarParam(0);
                            return g.input(0) * select(within, g.c(1.0), g.c(0.0));
                          },
                          [](ExprGraph& g) { return g.input(0); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce3", graph::LEGACY_REDUCE3, "CosineDistance", reduce3::CosineDistance, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
              .signature(reduce3AggregateSignature(KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES))
              .reduction3([](ExprGraph& g) { return g.c(0.0); },
                          [](ExprGraph& g) { return g.input(0) + g.input(1) * g.input(2); },
                          [](ExprGraph& g) {
                            return g.c(1.0) - g.input(0) / (sqrt(g.input(2)) * sqrt(g.input(3)));
                          })
              .reductionExtra([](ExprGraph& g) { return g.c(0.0); },
                              [](ExprGraph& g) { return g.input(0) + g.input(1) * g.input(1); })
              .reductionExtra([](ExprGraph& g) { return g.c(0.0); },
                              [](ExprGraph& g) { return g.input(0) + g.input(2) * g.input(2); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce3", graph::LEGACY_REDUCE3, "JaccardDistance", reduce3::JaccardDistance, REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
              .signature(reduce3AggregateSignature(KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES))
              .reduction3(
                  [](ExprGraph& g) { return g.c(0.0); },
                  [](ExprGraph& g) {
                    // Native's op_logic always returns 0 for the main term --
                    // the real work is entirely in the two extras below. The
                    // combine still must reference INPUT(1) and INPUT(2)
                    // (reduction.combine.inputArity() == 1 + dataStreams,
                    // KernelSpec.cpp's structural check), so this folds in a
                    // select whose condition touches both streams but whose
                    // branches are both the literal 0.0 the real op returns --
                    // NaN/Inf-safe, since a comparison never itself produces
                    // NaN the way `0.0 * x` would for a NaN/Inf x.
                    return g.input(0) + select(eq(g.input(1), g.input(2)), g.c(0.0), g.c(0.0));
                  },
                  [](ExprGraph& g) { return g.c(1.0) - g.input(2) / g.input(3); })
              .reductionExtra([](ExprGraph& g) { return g.c(0.0); },
                              [](ExprGraph& g) { return g.input(0) + min(g.input(1), g.input(2)); })
              .reductionExtra([](ExprGraph& g) { return g.c(0.0); },
                              [](ExprGraph& g) { return g.input(0) + max(g.input(1), g.input(2)); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));
  require(legacyRow("reduce3", graph::LEGACY_REDUCE3, "SimpleHammingDistance", reduce3::SimpleHammingDistance,
                     REDUCTION)
              .dtypes(KDT_COMMON_TYPES)
              .inputs(2)
              .signature(reduce3FloatSignature(KDT_FLOAT_TYPES))
              .signature(reduce3AggregateSignature(KDT_INTEGER_TYPES | KDT_BOOL, KDT_FLOAT_TYPES))
              .reduction3([](ExprGraph& g) { return g.c(0.0); },
                          [](ExprGraph& g) {
                            return g.input(0) + select(eq(g.input(1), g.input(2)), g.c(0.0), g.c(1.0));
                          },
                          [](ExprGraph& g) { return g.input(0) / g.input(1); })
              .reduceBlock(reduceKernelBlock())
              .registerSpec(&err));

  // ── Remaining coverage-reconcile R09d rows (centralMiscMath): each needs
  // real traits categoryRow()'s forced single-bit default cannot express, so
  // each is built directly rather than through the `rows` table. ──
#if NOT_EXCLUDED(OP_mergemax)
  // merge_max.cpp: OP_IMPL(mergemax, -1, 1, false) -- helpers::mergeMax picks
  // the elementwise max across an arbitrary-width (N>=2) variadic input list,
  // one output (helpers/cpu/merge.cpp's mergeMax_ / helpers/cuda/merge.cu's
  // mergeMaxCudaLauncher: a fold seeded with input 0, NOT a sentinel -- see
  // those functions' own comments for why a `-DataTypeUtils::max<T>()` seed
  // was a native bug, not an identity: it wraps to 1 for an unsigned T and
  // stands in as a finite "fake max" when every operand is NaN).
  // variadicFold (KernelSpec.h/.cpp, ADR-0141 Sec.1): admitKernelExpr
  // (KernelExprEmitter.cpp) resolves a body at the call's wired arity via
  // templateSpec->variadicBody(g, arity, computeType).
  //   - the dtype mask below (KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
  //     now matches the native eager helpers' dtype set exactly
  //     (helpers/cpu/merge.cpp mergeMax_ / helpers/cuda/merge.cu mergeMax_,
  //     both SD_COMMON_TYPES = FLOAT union INTEGER union BOOL) and
  //     merge_max.cpp's DECLARE_TYPES(mergemax) = {ALL_FLOATS, ALL_INTS, BOOL}
  //     -- one dtype set across descriptor, both native helpers and this row. BOOL is
  //     admitted through the same mechanism legacyScalarRow/legacyPairwiseRow/
  //     legacyBroadcastRow/floormod already use to add a bool instantiation
  //     beside a described integer one (builtinIntegerSignature +
  //     builtinBoolSignature's own doc comment), except the fold body below is
  //     genuinely, not just assumed, correct over bool storage: `operand > acc`,
  //     `ne(acc, acc)` and `ne(operand, operand)` are the same reflexive-equality/
  //     ordering primitives already proven for the INTEGER signature above (ints
  //     are never NaN, so both `ne` terms are always false there too and the
  //     fold is the strict `operand > acc`), and bool-as-{0,1} storage
  //     has no NaN value either, so the identical expression is a true
  //     description of native's SD_COMMON_TYPES bool instantiation of
  //     mergeMax_ (max(false,true)==true is exactly `operand > acc`'s winner
  //     rule), not an undescribed native-only stand-in. That is why this uses
  //     builtinDescribedBoolSignature (bodyDescribes=true) rather than the
  //     plain builtinBoolSignature those legacy rows use: admitKernelExpr
  //     (KernelExprEmitter.cpp) rejects any matched signature whose
  //     bodyDescribes is false, so an undescribed signature would keep BOOL
  //     mergemax native-eager-only exactly as before -- bodyDescribes=true is
  //     what actually gives Vulkan/Triton/every other lane a BOOL plan.
  // mergemax is a per-element N-ary fold (OP_TRAIT_BINARY_ELEMENTWISE, the
  // same arity-independent precedent as KernelSpecPilots.cpp's clip row) over
  // a variadic list (OP_TRAIT_VARIADIC_ELEMENTWISE), never an axis reduction;
  // merge_max.cpp's addTraits() states exactly these.
  require(KernelSpecBuilder("mergemax")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_VARIADIC_ELEMENTWISE |
                      ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .variadicFold(1, [](ExprGraph& g, int32_t arity, DataType /*computeType*/) {
                if (arity == 1) return g.input(0);
                // Native's exact fold (helpers/cpu/merge.cpp mergeMax_ /
                // helpers/cuda/merge.cu mergeMaxCudaLauncher): acc seeds with
                // input 0 (no sentinel), then each subsequent operand displaces
                // the running winner by ADR-0182's NaN-first rule, the DSL form
                // of math::sd_mergeMaxWins<T> (== sd_nanFirstMaxReplaces(acc,
                // operand)): a NaN `acc` is never displaced (the first NaN wins
                // and keeps its exact bits), a NaN operand displaces any
                // non-NaN `acc`, otherwise the operand must be strictly
                // greater, so a tie keeps the earlier operand. `ne(x, x)` is
                // this DSL's existing NaN predicate (the same idiom the IsNan
                // classifier row above uses: a value compares unequal to
                // itself only when it is NaN); it is false for every integral
                // and BOOL value, so those signatures fold exactly as the
                // strict `operand > acc` they always did.
                Expr acc = g.input(0);
                for (int32_t i = 1; i < arity; ++i) {
                  Expr operand = g.input(i);
                  acc = select(logicalAnd(logicalNot(ne(acc, acc)),
                                          logicalOr(ne(operand, operand), operand > acc)),
                               operand, acc);
                }
                return acc;
              })
              .variadicSignature(builtinNativeFloatSignature)
              .variadicSignature(builtinIntegerSignature)
              .variadicSignature([](int32_t numInputs) -> KernelTypeSignature {
                return builtinDescribedBoolSignature(
                    numInputs, "mergeMax_'s SD_COMMON_TYPES bool instantiation: max(false,true)==true, the "
                               "same operand>acc winner rule the fold body above already states for INTEGER");
              })
              .registerSpec(&err));
  // mergeadd.cpp: OP_IMPL(mergeadd, -1, 1, false) -- helpers::mergeAdd sums
  // an arbitrary-width (N>=2) variadic input list elementwise
  // (helpers/cpu/merge.cpp mergeAdd_: plain T accumulation from zero, no AccT
  // widening, so no compute-type ambiguity the way mergeavg has).
  // variadicFold replaces the old N=2-only body the same way mergemax's row
  // above does: a 3+-input mergeadd call now admits at its actual wired
  // arity instead of declining by construction. The fold seeds with
  // g.c(0.0) -- exactly representable as a double for every numeric type
  // this row admits, including int64, so the seed never loses precision --
  // and accumulates input(0..arity-1) via IEEE `+` left-to-right, bit-exact
  // to native's own `T sum = 0; sum += v...` order. Unlike mergemax (whose
  // native helpers are SD_COMMON_TYPES and whose row above now admits BOOL
  // via builtinDescribedBoolSignature), mergeAdd_ (helpers/cpu/merge.cpp,
  // helpers/cuda/merge.cu, and its BUILD_SINGLE_TEMPLATE) is
  // SD_NUMERIC_TYPES-only on both backends -- no BOOL kernel exists at all --
  // and merge_add.cpp's DECLARE_TYPES(mergeadd) is
  // {ALL_FLOATS, ALL_INTS} to match, so BOOL stays excluded from
  // this row's dtype mask too: there is no native instantiation, described or
  // undescribed, for this row to admit. traits are stated
  // truthfully the same way mergemax's are: OP_TRAIT_BINARY_ELEMENTWISE |
  // OP_TRAIT_VARIADIC_ELEMENTWISE, never OP_TRAIT_REDUCTION (dropped from
  // merge_add.cpp, structuralStencilVariadic), closing the same
  // CATEGORY_TRAIT_MISSING gate failure.
#if NOT_EXCLUDED(OP_mergeadd)
  require(KernelSpecBuilder("mergeadd")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              // mergeAdd_ sums an integer T in AggregateType's wrapping twin (helpers/cpu/merge.cpp): modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .traits(ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_VARIADIC_ELEMENTWISE |
                      ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .variadicFold(1, [](ExprGraph& g, int32_t arity, DataType /*computeType*/) {
                if (arity == 1) return g.input(0);
                Expr acc = g.c(0.0);
                for (int32_t i = 0; i < arity; ++i) acc = acc + g.input(i);
                return acc;
              })
              .variadicSignature(builtinNativeFloatSignature)
              .variadicSignature(builtinIntegerSignature)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_mergeavg)
  // merge_avg.cpp: OP_IMPL(mergeavg, -1, 1, false) -- helpers::mergeAvg folds
  // an arbitrary-width (N>=2) variadic input list elementwise into
  // simdOps::AggregateType<T>::type (op_types.h: T itself for every type
  // except HALF/BFLOAT16, which promote to FLOAT -- helpers/cpu/merge.cpp
  // mergeAvg_: `AccT sum = static_cast<AccT>(0); for (...) sum +=
  // static_cast<AccT>(v); out = static_cast<T>(sum / static_cast<AccT>(
  // numArgs));`, a plain division, never a reciprocal multiply -- see that
  // function's own comment on why). The fold reuses mergeadd's row verbatim
  // (same g.c(0.0) seed, same left-to-right IEEE `+`) plus one trailing
  // Expr/double divide by the resolved arity -- no new primitive:
  // operator/(Expr, double) (KernelExpr.h) already has real codegen on
  // every lane, the same primitive e.g. FloorDiv's quotient reuses under
  // KernelComputeType::DOUBLE. merge_avg.cpp's DECLARE_TYPES(mergeavg)
  // restricts both input and output to ALL_FLOATS only (unlike mergeadd's
  // {ALL_FLOATS, ALL_INTS} or mergemax's {ALL_FLOATS, ALL_INTS, BOOL}) -- a real, narrower native
  // contract, not an oversight this row should paper over -- so its dtype
  // mask and its one variadicSignature stay float-only: no
  // builtinIntegerSignature/KDT_INTEGER_TYPES admission to mirror here.
  // builtinNativeFloatSignature's existing NATIVE_FLOAT compute contract
  // (FLOAT32 for HALF/BFLOAT16/FLOAT32 storage, DOUBLE for DOUBLE storage) is
  // bit-for-bit the same mapping AggregateType<T>::type states for every
  // admitted float T, so the HALF/BFLOAT16 AccT promotion native performs
  // falls out of the engine's existing per-signature compute-type resolution
  // with no row-body special-casing -- resolveVariadicComputeType/
  // admitKernelExpr (KernelExprEmitter.cpp) already resolve compute from
  // `match->compute` per signature, not re-derived here. BOOL stays excluded
  // for the same reason as mergeadd above (mergeAvg_ itself is
  // SD_FLOAT_TYPES-only on both CPU and CUDA, and merge_avg.cpp's
  // ALL_FLOATS excludes it regardless). Unlike mergemax,
  // there is no native bool instantiation of mergeAvg_ for any signature to
  // describe.
  // traits are stated truthfully the same way mergemax's/mergeadd's are:
  // OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE |
  // OP_TRAIT_FULLY_WRITING, never OP_TRAIT_REDUCTION, closing the same
  // CATEGORY_TRAIT_MISSING gate failure mergemax/mergeadd close.
  require(KernelSpecBuilder("mergeavg")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_VARIADIC_ELEMENTWISE |
                      ops::OP_TRAIT_FULLY_WRITING)
              .dtypes(KDT_FLOAT_TYPES)
              .variadicFold(1, [](ExprGraph& g, int32_t arity, DataType /*computeType*/) {
                if (arity == 1) return g.input(0);
                Expr acc = g.c(0.0);
                for (int32_t i = 0; i < arity; ++i) acc = acc + g.input(i);
                return acc / static_cast<double>(arity);
              })
              .variadicSignature(builtinNativeFloatSignature)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_mergemaxindex)
  // merge_max_idx.cpp: CUSTOM_OP_IMPL(mergemaxindex, -1, 1, false, 0, 0) --
  // helpers::mergeMaxIndex folds an arbitrary-width (N>=2) variadic input
  // list elementwise into the index (0..N-1) of the winning element at that
  // position (helpers/cpu/merge.cpp mergeMaxIndex_ / helpers/cuda/merge.cu's
  // mergeMaxIndexCudaLauncher: `X max = <input 0>; Z idx = 0; for (i=1..) if
  // (sd_mergeMaxWins(v, max)) { max = v; idx = i; }` -- no sentinel seed; see
  // those functions' own comments for why `-DataTypeUtils::max<X>()` was a
  // native bug). The fold below is mergemax's input-0-seeded NaN-first fold
  // above (ADR-0182), verbatim, carrying a second accumulator for the winning
  // index instead of discarding it: both accumulators update off the one
  // reused "is winner" condition per step (an ordinary DAG node -- the same
  // reused-Expr pattern conditionModeTable's `distance` uses above), so idx
  // only advances exactly when the value accumulator does. A NaN `value` is
  // never displaced, so once the first NaN operand is reached idx is final;
  // a NaN operand displaces any non-NaN `value`, so idx is the index of the
  // FIRST NaN operand when any operand is NaN. Otherwise idx is the first
  // strictly-greater operand, and a tie never displaces, so the first operand
  // to set a value keeps its index, same as native's left-to-right order.
  // When every operand is NaN, idx stays at the first operand's index (0):
  // this REPLACES the previous "all-NaN settles on the LAST operand" result.
  //
  // DECLARE_TYPES(mergemaxindex) admits {ALL_INTS, ALL_FLOATS} for input but
  // an INDEPENDENT {ALL_INDICES} output (type_boilerplate.h: INT32, INT64 --
  // int32 by default, or whatever dtype an IArg selects,
  // DECLARE_SHAPE_FN(mergemaxindex), OP_TRAIT_DATA_DEPENDENT): the compared
  // value's type and the stored index's type are genuinely independent, the
  // same relationship a predicate's BOOL output has to its compared value's
  // own type. KernelTypeSignature::independentOutputType (KernelSpec.h) is
  // the one general mechanism both read -- predicateSignature above sets it
  // for every comparison row; the two signatures below set it here -- so
  // KernelExprEmitter.cpp's valueStorage resolution (resolveVariadicKernelSpec
  // and admitKernelExpr) reads the compared value's own type for this fold's
  // GT/select chain and casts only the final idx root to the declared
  // {INT32, INT64} output at the store. No per-op special case, and no
  // fabricated body: this is the same general rule a predicate's BOOL
  // output already uses, not a second one.
  require(KernelSpecBuilder("mergemaxindex")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_VARIADIC_ELEMENTWISE |
                      ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_DATA_DEPENDENT)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .variadicFold(2, [](ExprGraph& g, int32_t arity, DataType /*computeType*/) {
                Expr value = g.input(0);
                Expr index = g.c(0.0);
                for (int32_t i = 1; i < arity; ++i) {
                  Expr operand = g.input(i);
                  Expr isWinner = logicalAnd(logicalNot(ne(value, value)),
                                             logicalOr(ne(operand, operand), operand > value));
                  value = select(isWinner, operand, value);
                  index = select(isWinner, g.c(static_cast<double>(i)), index);
                }
                return index;
              })
              .variadicSignature([](int32_t numInputs) -> KernelTypeSignature {
                KernelTypeSignature signature;
                signature.inputs.assign(static_cast<size_t>(numInputs), KDT_FLOAT_TYPES);
                signature.output = KDT_I32 | KDT_I64;
                signature.outputRule = KernelOutputRule::ANY_IN_MASK;
                signature.compute = KernelComputeType::NATIVE_FLOAT;
                signature.independentOutputType = true;
                signature.bodyDescribes = true;
                return signature;
              })
              .variadicSignature([](int32_t numInputs) -> KernelTypeSignature {
                KernelTypeSignature signature;
                signature.inputs.assign(static_cast<size_t>(numInputs), KDT_INTEGER_TYPES);
                signature.output = KDT_I32 | KDT_I64;
                signature.outputRule = KernelOutputRule::ANY_IN_MASK;
                signature.compute = KernelComputeType::INTEGRAL;
                signature.independentOutputType = true;
                signature.bodyDescribes = true;
                return signature;
              })
              .registerSpec(&err));
#endif
#endif
#if NOT_EXCLUDED(OP_cross)
  // cross.cpp: OP_IMPL(cross, 2, 1, false) -- helpers::cross/crossBatched read
  // a length-3 stencil along the last axis of each operand per output
  // element: c_k = a_{k+1}*b_{k+2} - a_{k+2}*b_{k+1} (indices mod 3). This is
  // a true per-element MAP (one output element per output coordinate), just
  // one whose body reads a coordinate other than the output's own position --
  // exactly the case the axis-offset read g.inputShifted(i, offset)
  // (KernelExpr.h ExprOp::INPUT_SHIFTED, ADR-0141 Sec.1) exists for, so cross
  // is a BINARY_ELEMENTWISE row with a body. usesOffsetRead(true) keeps it out
  // of same-position chain fusion (FusionPass.cpp's isElementwiseSlot,
  // KernelSpecFusedMembers.cpp's hasKernelExprMapProgram) without touching
  // admission: one gate decides whether a lane may generate the row, the
  // other whether a generated row may join a same-position chain.
  // Every lane composes the shifted read from shared templates:
  //   - CPU-MLIR and Vulkan (scalar-index MLIR) through
  //     kspecReadShiftedPosition, Triton through its tensor-valued
  //     foldShiftedPosition, both instantiations of
  //     kernelspec::kspecFoldShiftedPosition (KernelExprMlirEmitter.h);
  //   - NVRTC and PTX through kernelspec::shiftedAxisCoordinate
  //     (LayoutIndexTemplates.h). Both cache one shape-agnostic kernel text
  //     per segment signature and address operands through the runtime
  //     layout table JitGraphBackendCommon.cu's jitBuildLaunchLayout builds;
  //     its protected-axis guard never merges a usesOffsetRead segment's
  //     stencil axis into a neighbor, so (c + offset) mod 3 wraps at the
  //     stencil extent. NVRTC defers the shifted load into the generated C
  //     expression; PTX issues it at pre-population into registers.
  // traits mirror cross.cpp's own addTraits()
  // (OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
  // OP_TRAIT_OFFSET_READ).
  //
  // ONE stated contract, shared by both native artifacts and by every lane:
  //   integer T: a1*b2 - a2*b1, exact two's-complement arithmetic (built-in
  //     operator* / operator-, no rounding boundary to state).
  //   float T (FLOAT32/DOUBLE/HALF/BFLOAT16): both products AND their
  //     difference compute in DOUBLE, then round to storage T exactly once.
  // helpers/cross.h's crossComponent<T> is the one definition of a component
  // for both artifacts: the CPU path (crossVector) and helpers/cuda/cross.cu's
  // crossCuda<T> each call it, with the accumulator type CrossAccT<T> (T for
  // an integer storage, double for every float storage), and round to the
  // storage T once, at the store. This row's DOUBLE-compute float signature
  // states that contract for every lane.
  // a1*b2 - a2*b1 is a sum of two independent products
  // (FmaSumContraction.cpp's walkFmaSumProduct resolves BOTH node.a and
  // node.b to a raw MUL here). Every artifact's native arithmetic is SEPARATE
  // (nvcc --fmad=false, host -ffp-contract=off) and no lane declares
  // CONTRACT_ONE_PRODUCT, so nothing here contracts; a CONTRACT_ONE_PRODUCT
  // lane would hit admitFmaSum's explicit "two-product sum
  // lacks an explicit native arithmetic/materialization boundary" decline
  // (FmaSumContraction.cpp:64-65). Both
  // native artifacts state the boundary explicitly through
  // math::sd_add_materialized (at DOUBLE for float T) in crossComponent<T>,
  // so materializedSum states the separately rounded order explicitly, which
  // every artifact uses anyway: no product is fused into the subtract, the same
  // boundary silu_bp/GELU/mish use for their own materialized sums elsewhere
  // in this table.
  //
  // The float signature forces KernelComputeType::DOUBLE (not the
  // builtinNativeFloatSignature default of NATIVE_FLOAT, which would compute
  // HALF/BFLOAT16/FLOAT32 at FLOAT32) so every lane evaluates a1*b2/a2*b1/the
  // subtract at F64 for every float storage type, exactly matching both
  // native artifacts above -- the same DOUBLE-compute override floordiv and
  // summaryStats already use (KernelSpecFusedMembers.cpp's floorDivFloat;
  // KernelSpecOpTable.cpp's summaryStatsSignature). A lane whose target has no
  // float64 (a Vulkan/MLX device without fp64 support) must decline this row
  // at admission through its own existing DOUBLE-compute capability check --
  // the same check floordiv/summaryStats already rely on -- never silently
  // substitute F32.
  auto crossFloatSignature = builtinNativeFloatSignature(2);
  crossFloatSignature.compute = KernelComputeType::DOUBLE;
  require(KernelSpecBuilder("cross")
              .category(KernelCategory::BINARY_ELEMENTWISE)
              .traits(ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_OFFSET_READ)
              .usesOffsetRead(true)
              .dtypes(KDT_INTEGER_TYPES | KDT_FLOAT_TYPES)
              // crossComponent's integer arm is sd_wrapping_mul / sd_wrapping_sub (helpers/cross.h): modulo 2^bits.
              .integerOverflow(IntegerOverflow::MODULAR)
              .inputs(2)
              // cross.cpp:55-59: REQUIRE_TRUEs are A/B same length, rank >= 1, A/B same
              // shape, and sizeAt(-1) == 3 -- the generic (ROWS,COLS)=(4,64) default
              // fails the last-dim-3 check. {4,3}/{4,3} keeps both A and B rank 2, equal
              // shape, with the required outer dimension of 3.
              .sampleInputShapes({{4, 3}, {4, 3}})
              .signature(crossFloatSignature)
              .signature(builtinIntegerSignature(2))
              .body([](ExprGraph& g) {
                Expr a1 = g.inputShifted(0, 1);
                Expr a2 = g.inputShifted(0, 2);
                Expr b1 = g.inputShifted(1, 1);
                Expr b2 = g.inputShifted(1, 2);
                // Evaluated at DOUBLE for the float signature (crossFloatSignature
                // above) and at INTEGRAL (builtinIntegerSignature) for the integer
                // one -- one body, two compute types, matching both native
                // artifacts' single stated contract exactly. materializedSum keeps
                // states the separately rounded order explicitly (every artifact
                // and lane uses it anyway), so no product is absorbed into the
                // subtract.
                return materializedSum(a1 * b2, -(a2 * b1));
              })
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_einsum)
  // einsum.cpp: CUSTOM_OP_IMPL(einsum, -2, 1, false, 0, 0) -- a variadic
  // generalized tensor contraction over a user equation string (sArgs), not one
  // fixed matmul shape and not the matmul/mmul two-operand GEMM argument ABI
  // (transA/transB/transZ in iArgs, alpha/beta in tArgs -- MatmulContract.h's
  // MatmulExpansion doc comment). MATMUL still names the right grouping category
  // (CATEGORY_TRAIT_MISSING requires the op-local descriptor to state the
  // category's trait, not the ABI): einsum.cpp's DECLARE_TYPES now calls
  // addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_MATMUL)
  // (structuralMatmulFamily task, ADR-0141 Sec 1), so the row's traits include it
  // too rather than leaving it an op-local-only bit. einsum has no matmulExpansion
  // (MatmulExpansion::NONE, the default) -- it is a bare, no-body row: no lane may
  // synthesize a GEMM-style body for it, and (structuralMatmulFamily) no DSP
  // consumer may treat "OP_TRAIT_MATMUL + 2 inputs" as license to run it through
  // the dense matmul/mmul GEMM ABI either (NativeDynamicShapePlan_batchgemm.cu's
  // batched-GEMM grouping now gates on row->matmulExpansion ==
  // MatmulExpansion::GEMM, which this row does not set, precisely so this bare
  // MATMUL row is never swept into that path by trait + arity alone).
  // einsum.cpp DECLARE_TYPES admits {ALL_FLOATS, ALL_INTS}: an integer einsum is reduce::Sum and MmulHelper's GEMM,
  // both in AggregateType's wrapping twin, so it wraps modulo 2^bits.
  require(KernelSpecBuilder("einsum")
              .category(KernelCategory::MATMUL)
              .traits(ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_DATA_DEPENDENT | ops::OP_TRAIT_MATMUL)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES)
              .integerOverflow(IntegerOverflow::MODULAR)
              .inputs(2)
              // ADR-0141 Sec 1: marks this row for
              // describeMatmulContract's per-slot einsum decode (see
              // KernelSpec::einsumContraction's doc, EinsumContract.h). Still
              // a bare row (matmulExpansion stays NONE) -- einsum has no
              // ROW-fixed GEMM shape, only a per-slot one decoded from its
              // equation argument.
              .einsumContraction()
              // EinsumContract.h einsumContraction(): the two-operand,
              // no-permute GEMM case it admits is equation "ij,jk->ik" against
              // operands shaped [8,16] and [16,6] -- KernelSpec::sampleStringArgs
              // seeds the coverage probe's SArgs (KernelLaneCoverage.cpp:1311-1316,
              // NativeSlotRegion.cpp:104-107 copies SArgs into the Context), the
              // only way this row can supply the equation string the native
              // DECLARE_SHAPE_FN/op parses out of block.getSArguments().
              .sampleStringArgs({"ij,jk->ik"})
              .sampleInputShapes({{8, 16}, {16, 6}})
              // ADR-0194 6e/6f: the three-operand chain, with the equation of its own arity.
              .alternativeSampleCall({{8, 16}, {16, 6}, {6, 5}}, {}, {}, {}, {"ij,jk,kl->il"})
              .registerSpec(&err));
#endif
  // The value domain of a square LINEAR_SOLVE operand: a {2, 4, 4} batch of invertible matrices, row-major, batch 0
  // first. Batch 0 is symmetric and strictly diagonally dominant (condition number about 3, a non-integral inverse), so
  // a floating LUP rounds for real; batch 1 is the unimodular L*U of a unit lower and a unit upper triangle of ones
  // (determinant 1, an integral inverse), so an integer cell's DOUBLE inverse stores non-zero values. A generic sample
  // (an arithmetic ramp) is singular, which no inverse, factorization or solve is defined on. Either triangle of
  // either batch has a non-zero diagonal (4, 5, 6, 7 and 1, 2, 2, 3), so a triangular solve over it is defined too.
  const std::vector<double> kLinalgInvertibleSample = {4, 1, 0, 1, 1, 5, 2, 0, 0, 2, 6, 1, 1, 0, 1, 7,
                                                        1, 1, 0, 1, 1, 2, 1, 1, 0, 1, 2, 1, 1, 1, 1, 3};
  // The value domain of a tall LINEAR_SOLVE operand: a {2, 5, 3} batch of full-column-rank matrices. Batch 0's columns
  // are orthogonal (3, 2 and 1 times (1,1,1,1,0), (1,-1,1,-1,0), (1,1,-1,-1,0)): singular values exactly 6, 4, 2, well
  // separated. Batch 1 is a general full-rank matrix (A^T A = [[6,5,2],[5,12,7],[2,7,18]], determinant 644), so its
  // reflections and rotations round for real. The generic sample ramp holds 3e38 beside 1e-40: numerically rank
  // deficient at every float width, where any factorization's error bound is vacuous.
  const std::vector<double> kLinalgFullRankTallSample = {3, 2, 1, 3, -2, 1, 3, 2, -1, 3, -2, -1, 0, 0, 0,
                                                          2, 1, 0, 1, 3, 1, 0, 1, 4, 1, 0, 1, 0, 1, 0};
#if NOT_EXCLUDED(OP_triangular_solve)
  // triangular_solve.cpp: CUSTOM_OP_IMPL(triangular_solve, 2, 1, false, 0, 0)
  // -- solves a triangular linear system via BLAS trsm
  // (helpers::triangularSolveFunctor), ALL_FLOATS only, traits
  // OP_TRAIT_FULLY_WRITING. This is a triangular linear solve, not a tensor
  // contraction, so MATMUL was never the truthful category for it (ADR-0141 Sec 1 /
  // structuralMatmulFamily): borrowing MATMUL only because its bare row "admits
  // nowhere" is exactly the dodge-the-predicate pattern this check exists to catch.
  // KernelCategory::LINEAR_SOLVE (KernelSpec.h) is the truthful category instead --
  // like CONVOLUTION/ROPE, kernelCategoryTrait(LINEAR_SOLVE) returns 0, so no new
  // op-local trait bit is required; OP_TRAIT_FULLY_WRITING alone remains correct.
  // Bare row only: no lane may synthesize a GEMM-style or blocked-TRSM body for
  // this yet -- a GPU emitter that cannot match cuBLAS trsm's performance for a
  // given shape must decline admission for that shape with an explicit reason
  // (ADR-0141), never silently fall back to the native/cuBLAS path after claiming
  // the row. No body is registered here so every lane's hasBody gate declines by
  // construction until a real trsm-parity contract exists; that is the explicit
  // decline, not an accident of omission.
  require(KernelSpecBuilder("triangular_solve")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(2)
              // triangular_solve.cpp:48-58: a and b must each be rank >= 2 (the
              // row-default extent-1 probe shapes are rank 1), a's last two dims
              // must be equal (square), and a->sizeAt(-1) == b->sizeAt(-2). A
              // leading batch dim (rank 3, not just the minimal rank-2 case)
              // exercises the batched trsm path too.
              .sampleInputShapes({{2, 4, 4}, {2, 4, 3}})
              // A is the invertible batch above (its selected triangle is non-singular); b keeps the generic sample.
              .sampleInputValues({kLinalgInvertibleSample, {}})
              .registerSpec(&err));
#endif

  // ADR-0159 Section 3p: the dense linear-algebra ops as LINEAR_SOLVE rows stating their LINALG op. Each call
  // is described once (describeLinalgContract) and runs two ways: lu, cholesky, qr, solve, matrix_determinant and
  // log_matrix_determinant as central carried programs over the shared primitives (LinalgTemplates.h, ADR-0187),
  // and, for a delegation vendor (cuSOLVER / LAPACK through Accelerate), as the LINALG/1 region
  // (decodeLinalgRegion). matrix_inverse's central program (LinalgTemplates.h inverse) is admitted on a descriptor
  // artifact only: its two products are native's GEMM wherever a native kernel exists (carried::linalgReason), so
  // elsewhere only the delegation route runs it. svd has no central program, because no central primitive states
  // its native arithmetic (carried::linalgReason names it), so only the delegation route runs it.
  // kernelCategoryTrait(LINEAR_SOLVE) is 0; every op declares OP_TRAIT_FULLY_WRITING.
  // Every sample carries a leading batch axis so the batched paths are what the registration proves.
  // lu's DECLARE_TYPES (lup.cpp) admits ALL_FLOATS; its permutation output defaults to INT32.
#if NOT_EXCLUDED(OP_matrix_inverse)
  require(KernelSpecBuilder("lu")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(1)
              .sampleInputShapes({{2, 4, 4}})
              .sampleInputValues({kLinalgInvertibleSample})
              .linalgProgram(LinalgOpKind::LU)
              .registerSpec(&err));
  // matrix_inverse.cpp: OP_IMPL(matrix_inverse, 1, 1, true), same-type output. A floating cell runs LUP in its own
  // type; an integer or BOOL cell inverts in DOUBLE and converts once at the store.
  require(KernelSpecBuilder("matrix_inverse")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(1)
              .sampleInputShapes({{2, 4, 4}})
              .sampleInputValues({kLinalgInvertibleSample})
              .linalgProgram(LinalgOpKind::INVERSE)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_cholesky)
  // cholesky.cpp: OP_IMPL(cholesky, 1, 1, true); the sample is shape-only (admission never reads values).
  require(KernelSpecBuilder("cholesky")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(1)
              .sampleInputShapes({{2, 4, 4}})
              .linalgProgram(LinalgOpKind::CHOLESKY)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_qr)
  // qr.cpp: CUSTOM_OP_IMPL(qr, 1, 2, false, 0, 0); B_ARG(0) fullMatrices is optional (false). A tall
  // reduced sample: the shape class every vendor reproduces (LinalgContract.h's QR reasons).
  require(KernelSpecBuilder("qr")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(1)
              .sampleInputShapes({{2, 5, 3}})
              .sampleInputValues({kLinalgFullRankTallSample})
              .linalgProgram(LinalgOpKind::QR)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_svd)
  // svd.cpp: CUSTOM_OP_IMPL(svd, 1, -1, false, 0, 3) requires INT_ARG(0..2) {fullUV, calcUV, switchNum};
  // DECLARE_TYPES admits FLOAT32, DOUBLE and HALF only (no BFLOAT16).
  require(KernelSpecBuilder("svd")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(1)
              .iArgDefault("fullUV", 0, 0)
              .iArgDefault("calcUV", 1, 1)
              .iArgDefault("switchNum", 2, 16)
              .sampleInputShapes({{2, 5, 3}})
              .sampleInputValues({kLinalgFullRankTallSample})
              .linalgProgram(LinalgOpKind::SVD)
              .variadicArityRule(VariadicArityRule::SVD)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_solve)
  // solve.cpp: CUSTOM_OP_IMPL(solve, 2, 1, false, 0, 0); B_ARG(0) adjoint is optional (false).
  require(KernelSpecBuilder("solve")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(2)
              .sampleInputShapes({{2, 4, 4}, {2, 4, 3}})
              // A is the invertible batch above; b keeps the generic sample.
              .sampleInputValues({kLinalgInvertibleSample, {}})
              .linalgProgram(LinalgOpKind::SOLVE)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_matrix_determinant)
  // matrix_determinant.cpp: CUSTOM_OP_IMPL(matrix_determinant, 1, 1, false, 0, 0), ALL_FLOATS output.
  require(KernelSpecBuilder("matrix_determinant")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(1)
              .sampleInputShapes({{2, 4, 4}})
              .sampleInputValues({kLinalgInvertibleSample})
              .linalgProgram(LinalgOpKind::DETERMINANT)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_log_matrix_determinant)
  require(KernelSpecBuilder("log_matrix_determinant")
              .category(KernelCategory::LINEAR_SOLVE)
              .traits(ops::OP_TRAIT_FULLY_WRITING)
              .inputs(1)
              .sampleInputShapes({{2, 4, 4}})
              .linalgProgram(LinalgOpKind::LOG_ABS_DETERMINANT)
              .registerSpec(&err));
#endif

  // ADR-0159 Section 3p / ADR-0184 decision 3: ctc_loss / ctc_loss_grad as REDUCTION rows stating their CTC op
  // (both op-local descriptors declare OP_TRAIT_REDUCTION). Body-less, and no longer delegation-only: the rows state
  // the op (describeCtcContract) and the forward-backward lattice is the one central carried-region composition of
  // CtcLatticeTemplates.h (CtcStageHooks.h), run by every lane that carries a region; a vendor's CTC/1 mapping stays
  // an op-list entry beside it. ctcLoss.cpp: CUSTOM_OP_IMPL(ctc_loss[_grad], 4, 1, false, 0, 1) -- INT_ARG(0) is
  // the blank index. Operands: labels [b, S] (index type), logits [b, T, C] (the row dtype), labelLengths
  // [b], logitLengths [b]; the three index operands are literals with in-range values. ctc_loss's third
  // sample has label length 0: an empty sample's loss is native's -infinity, which every lane's cell checks
  // (the forward-loss composite once wrote log(SD_EPSILON) there).
#if NOT_EXCLUDED(OP_sparse_softmax_cross_entropy_loss_with_logits)
  // sparseSoftmaxCrossEntropyWithLogits.cpp:35-93: labels INT (input 0), logits float (input 1), loss per row (labels shape).
  // Composite RowGraph kSparseSoftmaxCrossEntropyGraph (RowGraph.cpp; declared in RowGraph.h).
  require(KernelSpecBuilder("sparse_softmax_cross_entropy_loss_with_logits")
              .category(KernelCategory::REDUCTION)
              .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING)
              .inputs(2)
              .sampleInputShapes({{4}, {4, 6}})
              .literalIntInput(0, {1, 3, 0, 5}, DataType::INT32, {4})
              .composite(&kSparseSoftmaxCrossEntropyGraph)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_sparse_softmax_cross_entropy_loss_with_logits_grad)
  // sparseSoftmaxCrossEntropyWithLogits.cpp:135-193: labels INT (input 0), logits float (input 1), dLdp = logits shape.
  // Composite RowGraph kSparseSoftmaxCrossEntropyGradGraph (RowGraph.cpp; declared in RowGraph.h). FUSED_LLM: full-shape
  // gradient, not a reduction.
  require(KernelSpecBuilder("sparse_softmax_cross_entropy_loss_with_logits_grad")
              .category(KernelCategory::FUSED_LLM)
              .traits(ops::OP_TRAIT_REDUCTION | ops::OP_TRAIT_FULLY_WRITING | ops::OP_TRAIT_BACKWARD)
              .inputs(2)
              .sampleInputShapes({{4}, {4, 6}})
              .literalIntInput(0, {1, 3, 0, 5}, DataType::INT32, {4})
              .composite(&kSparseSoftmaxCrossEntropyGradGraph)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_ctc_loss)
  require(KernelSpecBuilder("ctc_loss")
              .category(KernelCategory::REDUCTION)
              .traits(ops::OP_TRAIT_REDUCTION)
              .inputs(4)
              .iArgDefault("blankIndex", 0, 0)
              .sampleInputShapes({{3, 3}, {3, 5, 4}})
              .literalIntInput(0, {1, 2, 3, 3, 1, 2, 2, 1, 3}, DataType::INT32, {3, 3})
              .literalIntInput(2, {3, 2, 0}, DataType::INT32)
              .literalIntInput(3, {5, 4, 5}, DataType::INT32)
              .ctcProgram(CtcOpKind::LOSS)
              // U7 rowgraph-loop: the forward-loss composite (the ADR-0184
              // decision-3 CTC exception migration's first consumer). Its LOOP
              // lowers through the generic stage-loop materializer
              // (RowDispatchSelect.cpp's RowGraphMaterializer, U7b) on every
              // lane whose traits run stage loops; the reference harness
              // replays the graph bit-exact vs native.
              .composite(&kCtcLossGraph)
              .registerSpec(&err));
  require(KernelSpecBuilder("ctc_loss_grad")
              .category(KernelCategory::REDUCTION)
              .traits(ops::OP_TRAIT_REDUCTION)
              .inputs(4)
              .iArgDefault("blankIndex", 0, 0)
              .sampleInputShapes({{2, 3}, {2, 5, 4}})
              .literalIntInput(0, {1, 2, 3, 3, 1, 2}, DataType::INT32, {2, 3})
              .literalIntInput(2, {3, 2}, DataType::INT32)
              .literalIntInput(3, {5, 4}, DataType::INT32)
              .ctcProgram(CtcOpKind::LOSS_GRAD)
              .registerSpec(&err));
#endif

#if NOT_EXCLUDED(OP_csr_spmv)
  {
    // csr_spmv: the composite is y = A * x (transposeA = 0), the alternative y = A^T * x (any nonzero transposeA),
    // each chosen by its extent rule (RowGraph.cpp, buildCsrSpmvGraph).
    extern const RowGraph kCsrSpmvGraph;
    extern const RowGraph kCsrSpmvTransposeGraph;
    require(KernelSpecBuilder("csr_spmv")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_REDUCTION)
                .inputs(4)
                .iArgDefault("rows", 0, 3)
                .iArgDefault("cols", 1, 3)
                .iArgDefault("transposeA", 2, 0)
                .sampleInputShapes({{4}, {4}, {4}, {3}})
                .literalIntInput(1, {0, 2, 1, 2}, DataType::INT32, {4})
                .literalIntInput(2, {0, 2, 2, 4}, DataType::INT32, {4})
                .composite(&kCsrSpmvGraph)
                .compositeAlternatives({&kCsrSpmvTransposeGraph})
                .registerSpec(&err));
  }
#endif

  // upsampling2d_bp / upsampling3d_bp (generic/nn/convo/upsampling{2,3}d.cpp): gradI = the factor-window sum of gradO,
  // folded in AggregateType<T> and stored once. Composite RowGraphs (RowGraph.cpp, buildUpsamplingBpGraph): gradO cast
  // to the DOUBLE_OR_FLOAT32 accumulator, reshaped to [b, (S, f)..., c] with each factor gradO's extent over the input's
  // (EXACT_QUOTIENT), reduce_sum over the factor axes, cast to gradI's type. The primary is native's default layout
  // (iArg 0 absent or 0, channels last); the alternative is channels first (iArg 0 != 0), each chosen by its extent rule.
#if NOT_EXCLUDED(OP_upsampling2d_bp)
  {
    extern const RowGraph kUpsampling2dBpGraph;
    extern const RowGraph kUpsampling2dBpChannelsFirstGraph;
    require(KernelSpecBuilder("upsampling2d_bp")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_BACKWARD | ops::OP_TRAIT_FULLY_WRITING)
                .inputs(2)
                .sampleInputShapes({{2, 3, 4, 3}, {2, 6, 12, 3}})
                .notes("upsampling2d_bp: gradO's factor windows summed in DOUBLE_OR_FLOAT32, stored once in gradI's type")
                .composite(&kUpsampling2dBpGraph)
                .compositeAlternatives({&kUpsampling2dBpChannelsFirstGraph})
                .registerSpec(&err));
  }
#endif
#if NOT_EXCLUDED(OP_upsampling3d_bp)
  {
    extern const RowGraph kUpsampling3dBpGraph;
    extern const RowGraph kUpsampling3dBpChannelsFirstGraph;
    require(KernelSpecBuilder("upsampling3d_bp")
                .category(KernelCategory::REDUCTION)
                .traits(ops::OP_TRAIT_BACKWARD | ops::OP_TRAIT_FULLY_WRITING)
                .inputs(2)
                .sampleInputShapes({{2, 2, 3, 2, 2}, {2, 4, 9, 4, 2}})
                .notes("upsampling3d_bp: gradO's factor windows summed in DOUBLE_OR_FLOAT32, stored once in gradI's type")
                .composite(&kUpsampling3dBpGraph)
                .compositeAlternatives({&kUpsampling3dBpChannelsFirstGraph})
                .registerSpec(&err));
  }
#endif

  // ADR-0159 / ADR-0134: affine_grid / grid_sample as DATA_MOVEMENT rows stating their spatial-transform op
  // (SpatialTransformerKind, decoded into a SpatialTransformerContract by RowDispatchSelect.cpp before the
  // category switch, so a row naming one never reaches describeMap). Two independent consumers read that same
  // contract: cuDNN's own SPATIAL_TRANSFORM/1 delegation rows (cudnnSpatialTransformPrimitives.h, via
  // DelegationBackend.h) run on the CUDA vendor path regardless of what follows here, and
  // SpatialTransformStageHooks.h's FamilyTag<RowProgramKind::SPATIAL_TRANSFORM> hooks give the CPU-MLIR/Vulkan/
  // Triton/NVRTC/PTX compiled lanes a real ExprGraph body (OUTPUT_COORD + INPUT_GATHER), built fresh per call from
  // the resolved rank/mode/paddingMode/alignCorners rather than from a single static KernelSpec::body -- neither
  // consumer needs this row to declare a body or iArg defaults beyond the ones below, which exist only to build a
  // valid, admitted sample call for the registration self-test. affine_grid.cpp: CUSTOM_OP_IMPL(affine_grid, 2, 1,
  // false, 0, -2) -- theta [N, 2, 3], size [N, C, H, W] (a value the shape function reads), IArg 0 alignCorners;
  // its shape function now follows theta's dtype (PyTorch/ONNX contract), matching grid_sample below, so the
  // row admits the same float dtype set and theta/grid always agree by construction.
  // grid_sample.cpp: CUSTOM_OP_IMPL(grid_sample, 2, 1, false, 0, -2) -- input [N, C, H, W], grid [N, Ho, Wo, 2],
  // IArgs mode / paddingMode / alignCorners. The samples state alignCorners = 1 (bilinear, zero padding for
  // grid_sample), one configuration among the several every one of the hooks above actually supports.
#if NOT_EXCLUDED(OP_affine_grid)
  require(KernelSpecBuilder("affine_grid")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
              .inputs(2)
              .iArgDefault("alignCorners", 0, 1)
              .sampleInputShapes({{2, 2, 3}})
              .literalIntInput(1, {2, 1, 4, 5}, DataType::INT32)
              .spatialTransformProgram(SpatialTransformerKind::AFFINE_GRID)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_grid_sample)
  require(KernelSpecBuilder("grid_sample")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
              .inputs(2)
              .iArgDefault("mode", 0, 0)
              .iArgDefault("paddingMode", 1, 0)
              .iArgDefault("alignCorners", 2, 1)
              .sampleInputShapes({{2, 3, 4, 5}, {2, 3, 4, 2}})
              // ADR-0194: an input height of 2^24 - 3, past the FLOAT32 compute's integers for every padding mode
              // (zeros/border: H + 4 > 2^24; reflection: 2H + 2 > 2^24), so the tap-index domain is INT64
              // (SpatialTransformStageHooks.h gridSampleAxisFitsFloat) at every storage but DOUBLE. The census cell
              // grid_sample@alt0 is GridSampleWideIndexDomainLaneParityTest's admission verdict.
              .alternativeSampleInputShapes({{1, 1, 16777213, 2}, {1, 1, 1, 2}})
              .spatialTransformProgram(SpatialTransformerKind::GRID_SAMPLE)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_deformable_conv2d)
  // deformable_conv2d.cpp: CUSTOM_OP_IMPL(deformable_conv2d, 3, 1, false, 0, 11) -- input [B, C, H, W] (NCHW) or
  // [B, H, W, C], weights [oC, C / groups, kH, kW], offsets [B, 2 * kH * kW * offsetGroups, oH, oW], optional bias
  // (input 3, empty = absent) and modulation mask (input 4, [B, kH * kW * offsetGroups, oH, oW]); IArgs kH, kW, sH,
  // sW, pH, pW, dH, dW, groups, offsetGroups, isNCHW; ALL_FLOATS value inputs, the output in the input's type. The
  // program is SpatialTransformStageHooks.h's deformableConv2dGraph: native's serial kh, kw, ic fold as a BOUNDED_LOOP
  // whose body gathers the offsets, the input's four bilinear corners, the mask and the weights at INT64 coordinates,
  // with the sample position native's double one (DOUBLE-scoped, or for a FLOAT accumulator its exact FLOAT/INT64
  // emulation, deformablePositionsEmulated) and the fold in native's AccT, so the lane is bit-exact against native. The
  // samples are one 2x2 kernel over a [1, 2, 3, 3] input (oH = oW = 2), no bias, no mask.
  require(KernelSpecBuilder("deformable_conv2d")
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_FULLY_WRITING)
              .inputs(3)
              .iArgDefault("kH", 0, 2)
              .iArgDefault("kW", 1, 2)
              .iArgDefault("sH", 2, 1)
              .iArgDefault("sW", 3, 1)
              .iArgDefault("pH", 4, 0)
              .iArgDefault("pW", 5, 0)
              .iArgDefault("dH", 6, 1)
              .iArgDefault("dW", 7, 1)
              .iArgDefault("groups", 8, 1)
              .iArgDefault("offsetGroups", 9, 1)
              .iArgDefault("isNCHW", 10, 1)
              .sampleInputShapes({{1, 2, 3, 3}, {2, 2, 2, 2}, {1, 8, 2, 2}})
              .spatialTransformProgram(SpatialTransformerKind::DEFORMABLE_CONV2D)
              .registerSpec(&err));
#endif
#if NOT_EXCLUDED(OP_unique_with_counts)
  // unique.cpp: CUSTOM_OP_IMPL(unique_with_counts, 1, 3, false, 0, 0) --
  // dynamic-extent output (values/indices/counts all sized by the number of
  // distinct elements found at runtime). DECLARE_TYPES(unique_with_counts)
  // states the DATA_MOVEMENT category itself, exactly as "unique" does
  // (ADR-0141 §1), beside OP_TRAIT_DATA_DEPENDENT |
  // OP_TRAIT_DYNAMIC_OUTPUT_SIZE.
  require(KernelSpecBuilder("unique_with_counts")
              .compactionProgram(KernelSpec::CompactionKind::UNIQUE_COUNTS)
              .category(KernelCategory::DATA_MOVEMENT)
              .traits(ops::OP_TRAIT_DATA_MOVEMENT | ops::OP_TRAIT_DATA_DEPENDENT | ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE)
              .inputs(1)
              .registerSpec(&err));
#endif

  // ADR-0169: the per-batch row files (impl/KernelSpecRows<Batch>.cpp), after
  // every row above so a batch row may depend on one but never re-register it.
  {
    std::string batchFailures;
    if (!registerBatchKernelSpecRows(&batchFailures))
      failures += (failures.empty() ? "" : "; ") + batchFailures;
  }

  if (!failures.empty()) {
    const std::string message = "kernelspec builtin registration failed: " + failures;
    THROW_EXCEPTION(message.c_str());
  }
}

}  // namespace kernelspec
}  // namespace sd
