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

#ifndef LIBND4J_KERNELSPEC_KERNELSPEC_H
#define LIBND4J_KERNELSPEC_KERNELSPEC_H

#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/CtcOpKind.h>
#include <graph/kernelspec/ElmanRnnKind.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/LinalgOpKind.h>
#include <graph/kernelspec/NormArgConvention.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/OptimizerUpdaterKind.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/SpatialTransformerKind.h>
#include <system/common.h>

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// Single-source kernel specification (ADR-0116, ADR-0141). The registry is the
// one op table every emitter backend reads: each row names an op identity and
// its category, and an expression row also carries the op's math as a
// KernelExpr body or reduction triple. Emitters resolve rows by canonical
// descriptor hash or legacy (family, opNum) through MetaOpTable.h; names and
// aliases are authoring/diagnostic metadata only.

namespace sd {
namespace kernelspec {

// Forward-declared only (defined in RowGraph.h, included by rows' .cpp
// registration sites, never by this header) so KernelSpec::composite below
// never forces every KernelSpec.h includer to pull in the row-call graph
// data types.
struct RowGraph;

// The one op-category vocabulary every emitter backend shares (ADR-0141). The
// per-element categories, REDUCTION and SCAN carry a KernelExpr body, a
// reduction triple, or a scan program (map/combine); the structural
// categories (MATMUL onward, including ORDER) are body-less op-table rows
// whose lowering stays a backend recipe until it is authored here. CONTROL,
// LIST and HOST_EFFECT (ADR-0169) are body-less plan-level categories whose
// execution is a DSP plan mechanism, not a kernel. UNSUPPORTED is what a lookup
// reports for an op without a row; no spec carries it. Keep UNSUPPORTED last:
// kKernelCategoryCount and rowCategory() read its ordinal.
enum class KernelCategory : uint8_t {
  UNARY_ELEMENTWISE = 0,
  BINARY_ELEMENTWISE,
  TERNARY_ELEMENTWISE,
  COMPARISON,
  LOGICAL,
  REDUCTION,
  // cumsum/cumprod/cumsum_bp (ADR-0141 M5 SCAN): a prefix fold, not a
  // reduction to one value -- shape-preserving, decoded by
  // kernelspec/ScanContract.h. Carries a real map/combine program the way
  // REDUCTION carries a triple, so it sits beside it, not with the
  // body-less structural categories below.
  SCAN,
  IDENTITY,
  MATMUL,
  NORMALIZATION,
  // Body-less like the other structural categories: every emitter backend (CPU-MLIR, CUDA,
  // Vulkan, OpenVINO, StableHLO/TPU, Triton, ...) authors its own CAST lowering, but for a
  // floating-point source into an integer destination every backend MUST implement the one
  // shared saturating rule declared in types/saturating_cast.h (sd::sd_cast / sd::IsRuleIntDestination
  // / sd::SaturatingIntBounds): NaN -> 0; otherwise truncate toward zero and clamp to
  // [min(Z), max(Z)]; +-inf saturate; -0 -> 0. HALF/BFLOAT16 sources widen to float first (exact)
  // and apply the same rule. Every other CAST pair is unchanged from the backend's native
  // conversion (BOOL is x != 0 with NaN -> true; int -> int narrowing wraps; int -> float is RNE;
  // float -> float narrowing is RNE with overflow to inf). No backend may re-derive its own
  // bounds constants or its own per-target saturation idiom for the covered pairs: every rule is
  // classified by kernelspec/ConversionCompositions.h's conversionRuleOf and composed once there
  // (composeSaturatingFloatToInt, composeNarrowFloat with round-to-odd and canonical NaN,
  // composeIntegerToFloat), each lane supplying only primitive ops (ADR-0154).
  CAST,
  FUSED_ATTENTION,
  SHAPE_MANIPULATION,
  DATA_MOVEMENT,
  // legacy_sort[_tad], legacy_sort_by_key/by_value[_tad], top_k, in_top_k
  // (ADR-0141 M5 ORDER composite): a permutation-producer, decoded by
  // kernelspec/OrderContract.h. Body-less like DATA_MOVEMENT -- a lane
  // reproduces its native compare-exchange schedule (BitonicNetwork.h),
  // not an expression graph.
  ORDER,
  CONSTANT_GENERATION,
  CONVOLUTION,
  ROPE,
  // triangular_solve (ADR-0141 Sec 1 / structuralMatmulFamily): a triangular linear
  // solve via blocked TRSM (diagonal-block substitution + GEMM updates expressed
  // through the shared MATMUL contract), not itself a tensor contraction -- it must
  // not borrow MATMUL just to admit nowhere (that is a category chosen to dodge the
  // CATEGORY_TRAIT_MISMATCH predicate, which the predicate itself must never be
  // dodged this way). Body-less like CONVOLUTION/ROPE: kernelCategoryTrait() returns
  // 0 for it (no OP_TRAIT_LINEAR_SOLVE bit exists, nor is one needed -- the op's own
  // OP_TRAIT_FULLY_WRITING is sufficient), so no op-local descriptor trait is required
  // to carry this category.
  LINEAR_SOLVE,
  FUSED_LLM,
  // ADR-0169 plan-level categories. An op in one of these is not a kernel: its
  // execution is a DSP plan mechanism, so a row states only the op's identity
  // -- arity, operand roles, dtypes (ADR-0161 signature) -- and NEVER carries a
  // body, reduction, expansion or any other program (KernelSpec::validate
  // rejects one that does). Every lane reports such a row NATIVE_DEFERRED
  // (KernelLaneCoverage.h): the lane neither lowers nor declines it, the plan
  // runs it. None names an OP_TRAIT_* bit (kernelCategoryTrait returns 0, like
  // LINEAR_SOLVE/FUSED_LLM), so no op-local descriptor edit is required.
  //
  // CONTROL: a branch/merge op the plan executes as ADR-0153 control slots
  // (CF_SWITCH / CF_MERGE branch regions).
  CONTROL,
  // LIST: a TensorArray / list op the plan executes on ADR-0152 list slots
  // (isListOp / listSlots_ / executeListSlot); the list handle is an operand.
  LIST,
  // HOST_EFFECT: an op whose result is a host-side effect (assert, print,
  // seed state, cross-device checkpoint copy, executor callback), not a tensor
  // transform.
  HOST_EFFECT,
  // SHAPE_MAPPED_ELEMENTWISE: one output element per output position, each computed from input elements the BODY
  // addresses (INPUT_GATHER, INPUT_LAST_AXIS_AT, OUTPUT_COORD / OUTPUT_EXTENT arithmetic), and the output shape MAY
  // differ from input 0's (crelu doubles the last extent; crelu_bp reads the gradient at j and j + C). It carries a
  // KernelExpr body like the per-element categories and is NOT one of them: isPerElementCategory is "the output
  // element at a position is a function of the inputs' elements at that same position (after broadcast)", which is
  // what FusionPass's isElementwiseSlot, NativePlanCompiler's in-place alias and every chain consumer read from
  // OP_TRAIT_UNARY_ELEMENTWISE / BINARY_ELEMENTWISE, so a row of this category is never a same-position chain
  // member, never aliased in place, never merged into fused_elementwise_chain, and never in the default Triton
  // compile scope. Every operand the body reads is declared GATHERED (read only through its gather leaf), and the
  // row's operandExtent states the relation between the operand extents and the output's that keeps each read
  // inside its operand. kernelCategoryTrait returns 0, like FUSED_LLM and LINEAR_SOLVE: no OP_TRAIT_* bit names it,
  // so the op states the traits it truthfully has (FULLY_WRITING | ACTIVATION [| BACKWARD]) and no descriptor edit
  // borrows a same-position one.
  SHAPE_MAPPED_ELEMENTWISE,
  // SPECTRAL: a transform between a signal and its spectrum or a spectral feature (dft, stft, the mel / MFCC
  // spectrograms, Griffin-Lim, resampling). Body-less like CONVOLUTION: its rows state the op's identity, and its
  // programs are the ADR-0184 compositions the batch file names (a trig basis from OUTPUT_COORD, a CONTRACT with
  // native's per-term fold, an unfold, a RowGraph LOOP), never a transform kind. kernelCategoryTrait returns
  // OP_TRAIT_SPECTRAL, which each such op's DECLARE_TYPES states.
  SPECTRAL,
  UNSUPPORTED
};

constexpr int kKernelCategoryCount = static_cast<int>(KernelCategory::UNSUPPORTED) + 1;

const char* kernelCategoryName(KernelCategory c);

// The OP_TRAIT_* bit an op of this category must declare in its op-local
// descriptor; zero for categories no trait names (IDENTITY, whose trait
// OP_TRAIT_IDENTITY means output-aliases-input and is narrower than the
// category; SHAPE_MANIPULATION, CONVOLUTION, ROPE, FUSED_LLM, CONTROL, LIST,
// HOST_EFFECT, UNSUPPORTED).
uint64_t kernelCategoryTrait(KernelCategory c);

// CONTROL, LIST or HOST_EFFECT (ADR-0169): the body-less plan-level categories.
// The one predicate validate() (no program allowed) and the coverage census
// (every lane's verdict is NATIVE_DEFERRED) both read.
bool isNativeDeferredCategory(KernelCategory c);

// One output element per output position, computed from the inputs' elements at
// that position (after broadcast): the categories a KernelExpr body describes,
// plus CAST.
bool isPerElementCategory(KernelCategory c);

// Backend-neutral dtype capability mask; mapped to sd::DataType and to
// per-backend capability gates (e.g. Vulkan fp16/storage16 caps) at wiring.
enum KernelDTypeMask : uint32_t {
  KDT_F32 = 1u << 0,
  KDT_F16 = 1u << 1,
  KDT_BF16 = 1u << 2,
  KDT_F64 = 1u << 3,
  KDT_I32 = 1u << 4,
  KDT_I64 = 1u << 5,
  KDT_I8 = 1u << 6,
  KDT_BOOL = 1u << 7,
  // Appended by ADR-0135 I3 so typed signatures can name every SD_COMMON_TYPES
  // member; the bits above keep their values.
  KDT_I16 = 1u << 8,
  KDT_U8 = 1u << 9,
  KDT_U16 = 1u << 10,
  KDT_U32 = 1u << 11,
  KDT_U64 = 1u << 12,
  // The two FP8 storages (FLOAT8 is E4M3, FLOAT8_E5M2 is E5M2), appended so a row mask and the census can name
  // them; the bits above keep their values. Outside KDT_COMMON_TYPES, as SD_FP8_TYPES_L is outside SD_COMMON_TYPES:
  // a row admits FP8 by naming these bits.
  KDT_F8 = 1u << 13,
  KDT_F8_E5M2 = 1u << 14,
  // The types.h lists of the same names (before HAS_* selection).
  KDT_FLOAT_TYPES = KDT_F16 | KDT_BF16 | KDT_F32 | KDT_F64,
  KDT_INTEGER_TYPES = KDT_I8 | KDT_I16 | KDT_I32 | KDT_I64 | KDT_U8 | KDT_U16 | KDT_U32 | KDT_U64,
  KDT_COMMON_TYPES = KDT_BOOL | KDT_FLOAT_TYPES | KDT_INTEGER_TYPES,
  KDT_FP8_TYPES = KDT_F8 | KDT_F8_E5M2,
  // Every named bit: the dtypes a row mask can state.
  KDT_ALL_TYPES = KDT_COMMON_TYPES | KDT_FP8_TYPES
};

// "F16|BF16|F32|F64" style rendering in a fixed order; "0" for an empty mask.
std::string kernelDTypeMaskName(uint32_t mask);

// Who owns a spec's identity (ADR-0135 I3). CANONICAL resolves a registered
// declarable op's descriptor hash; LEGACY is one real (family, opNum) tuple;
// NATIVE_FUSED is a fused_elementwise_chain member whose step is neither a
// declarable op nor a legacy tuple, named by its native source authority. Only
// CANONICAL specs occupy descriptor-hash rows.
enum class KernelIdentityKind : uint8_t { CANONICAL = 0, LEGACY, NATIVE_FUSED };

const char* kernelIdentityKindName(KernelIdentityKind k);

// How a signature's output dtype follows from its inputs.
enum class KernelOutputRule : uint8_t {
  SAME_AS_INPUT0 = 0,  // z has input 0's dtype
  ANY_IN_MASK          // z is templated independently over the output mask
};

const char* kernelOutputRuleName(KernelOutputRule r);

// The arithmetic a signature's native kernel evaluates in. A body-described
// signature's body is evaluated in this type, then stored to the output dtype.
enum class KernelComputeType : uint8_t {
  // The KernelExpr contract: FLOAT32 for HALF/BFLOAT16/FLOAT32 storage and
  // DOUBLE for DOUBLE storage, with STORAGE_ROUND marking each native T rounding.
  NATIVE_FLOAT = 0,
  DOUBLE,    // DOUBLE for every storage type (e.g. FloorDiv's quotient)
  // Integer / bool arithmetic, computed at native C++'s own integral
  // promotion of the storage type (KernelExprEmitter.cpp's
  // integralPromotedCompute): INT32/UINT32/INT64/UINT64 are their own
  // storage type unchanged, but INT8/UINT8/INT16/UINT16/BOOL -- every
  // storage type a raw C++ operator promotes to signed `int` -- compute at
  // INT32. RowDispatchSelect.cpp's describeMap rewrites the body for that
  // promotion (composeIntegralPromotionGraph, KernelExprMath.h) so every
  // lane still renders a function-boundary (ABS/MIN/MAX/DIV/FMOD/REMAINDER)
  // or width-defined (ROTL/ROTR/MUL_HI) node at the right width; see
  // KernelExpr.h's own INTEGRAL contract comment for the full narrowing
  // classification.
  INTEGRAL,
  // Every input first converts to the independent output type (sd_cast, native's
  // Assign), then the body runs under that type's own contract: NATIVE_FLOAT for
  // a float output (e.g. sd_sqrt<X, Z>), INTEGRAL for an integer or bool output
  // (KernelSpec.cpp isIntegralOutputSignature; the broadcastable arithmetic rows'
  // x->cast(z->dataType())).
  OUTPUT,
  // Every input widens from its own storage type to one shared compute type:
  // DOUBLE when any input is DOUBLE, FLOAT32 otherwise. Inputs may differ in
  // float type; each output rounds once to its own storage, and STORAGE_ROUND
  // rounds to output 0's (prelu's AccT).
  PROMOTED,
  // Every input (integer, bool or float storage; a float X with Z == X is the
  // NATIVE_FLOAT instantiation) converts directly to AggregateType<Z>::type for the independently
  // typed output Z -- FLOAT32 for a HALF/BFLOAT16/FLOAT32 Z, DOUBLE for a
  // DOUBLE Z -- bypassing any intermediate rounding through Z's own storage.
  // This differs from OUTPUT (sd_sqrt<X, Z>: X rounds through Z's storage
  // first, which overflows an integer X above Z's representable range for a
  // narrow Z) by computing at the wider aggregate precision native's own
  // reduce_float.hpp InterType uses (e.g. reduceMean.cpp's Mean functor:
  // static_cast<InterType>(d1) where InterType = AggregateType<Z>::type).
  // The body runs under that aggregate type's NATIVE_FLOAT contract and
  // narrows to Z's storage once, same as every other compute type.
  OUTPUT_AGGREGATE,
  // A contraction over 8-bit integer operands (UINT8/INT8 data x INT8
  // weights) accumulates every product exactly in one int32 accumulator, which
  // converts to the float output ONCE (then any float bias is added). Never a
  // KernelExpr body's compute: only CONVOLUTION rows declare it, through the
  // integer-accumulation contract (kernelspec/QuantizedConvolutionContract.h)
  // that owns the term count and the INT32_MAX bound.
  INTEGRAL_ACCUMULATE,
  // Appended after INTEGRAL_ACCUMULATE so every ordinal above stays stable
  // (Family 5, /tmp/no-program-rows-classification.md). Every value computes
  // in its own declared storage type verbatim -- zero promotion, not even
  // NATIVE_FLOAT's HALF/BFLOAT16 -> FLOAT32 step. Native's own body (e.g.
  // ops.h's Epsilon::op_logic: `X diff = d1 - d2; ... absDiff <=
  // static_cast<X>(params[0])`) evaluates entirely in the template parameter
  // X, the storage type itself, including the comparison constant -- a
  // promoted FLOAT32 evaluation disagrees with it exactly where a HALF/
  // BFLOAT16 constant rounds differently than a FLOAT32-promoted one would
  // (e.g. 1e-5 is below HALF's smallest normal). No .cpp-only alternative
  // exists: NATIVE_FLOAT's own resolution (nativeFloatCompute,
  // KernelExprEmitter.cpp) is unconditional -- every non-DOUBLE storage type
  // promotes to FLOAT32 -- so there is no way to request "this storage type,
  // unpromoted" without a distinct compute type the central switch (same
  // file, admitKernelExpr) can dispatch on. DOUBLE storage needs no new
  // value (NATIVE_FLOAT already keeps DOUBLE at DOUBLE); this value only
  // ever changes behaviour for HALF/BFLOAT16/BOOL/integer storage.
  STORAGE,
  // Appended after STORAGE so every ordinal above stays stable. Same DataType
  // resolution as INTEGRAL (integralPromotedCompute: INT32/UINT32/INT64/UINT64
  // unchanged, every other integer/BOOL storage at INT32) -- the two compute
  // types never disagree about `compute`. They disagree about the
  // function-boundary family (EXP/LOG/POW/ATAN2/...) alone: INTEGRAL's native
  // C++ promotion has no analog for a primitive call, so composeIntegralPromotionGraph
  // clamps it through the row's own literal storage first (ops.h's generic
  // platformmath.h fallback, e.g. p_pow<T>, which really does narrow through
  // storage); INTEGRAL_AGGREGATE narrows the SAME float32-scoped call straight
  // to the promoted compute width instead, matching ops.h's
  // BinaryComputeType<X,Y,Z> = AggregateType<promote_type3<X,Y,Z>>::type rows
  // (Axpy, LogPoissonLoss, LogPoissonLossFull), which call sd_exp/sd_log with
  // that wide type as the explicit output template argument, never through Z.
  // See KernelExprMath.cpp's composeIntegralAggregatePromotionGraph.
  INTEGRAL_AGGREGATE
};

const char* kernelComputeTypeName(KernelComputeType c);

// How one input's elements line up with the index space, which is output 0's
// shape. Every lane places operands by these rules through
// kernelspec::alignKernelExprOperands (KernelExprEmitter.h).
enum class KernelOperandAlignment : uint8_t {
  TRAILING = 0,  // numpy: dimensions match from the right, size-1 dimensions broadcast
  // The input has the index-space shape, or holds one value per dim-0 slice
  // read in its own C order (select's condition).
  LEADING,
  // TRAILING when the input broadcasts into the index space, else a rank-1
  // input of one value per dim-0 slice (Where).
  TRAILING_ELSE_LEADING,
  // A rank-1 input along dimension (bArg0 ? 1 : rank - 1) (biasadd's bias).
  CHANNEL,
  // Reshaped by helpers::preluAlphaShape(input 0's shape, iArgs), then TRAILING
  // (prelu's alpha).
  SHARED_AXES,
  // Exactly the index-space shape, never broadcast (select's x and y).
  SAME_SHAPE,
  // A reduction's gradient over the index space (reduce_sum_bp's gradO): with
  // keepDims (bArg0, else tArg0) or one element, TRAILING; otherwise reshaped
  // in its own ordering to the index space with every reduced axis (iArgs,
  // none = all) set to 1, the keepDims shape native reshapes gradO to.
  REDUCED_AXES,
  // Read only through the body's INPUT_GATHER leaves at body-computed
  // coordinates (batch_to_space's data, depth_to_space's input, rgb_to_grs's
  // image, crop_and_resize's image/boxes/boxIndices): the placement is the
  // gather arithmetic itself, so the operand's own shape is never reshaped
  // over the index space and never broadcasts. alignKernelExprOperands keeps
  // the operand's own shape/order and skips the broadcast placement check;
  // kernelExprRead yields the all-zero-scale read (every axis broadcast) the
  // INPUT leaves never take, so no lane reads this stream positionally.
  GATHERED,
  // One value: native reads the operand's element 0 whatever its shape
  // (LegacyScalarOp's y, the scalar execScalar takes). Never read
  // positionally. scalarBoundInputs rows read their bounds the same way and
  // add their own tArg-binding convention on top.
  FIRST_ELEMENT,
  // A rank-0 scalar (native's isScalar), read everywhere, or exactly the
  // index-space shape (LegacyPairwiseTransformOp's y: isSameShape || isScalar).
  SCALAR_OR_SAME_SHAPE,
  // A rank-0 scalar, read everywhere, or of the index space's length, read at
  // the output's own C-order position whatever its own shape -- the forwarding
  // read kernelExprCopyRead gives (NDArray::applyPairwiseLambda's `other`:
  // isScalar || equal length).
  SCALAR_OR_LENGTH,
  // One value per element of the index space's TAD over the iArg dimensions:
  // the operand, of that TAD's length whatever its own shape, is read in C
  // order over the sorted dimensions and repeated along every other axis
  // (LegacyBroadcastOp's y over block.getAxis()).
  AXIS_TAD,
  // GATHERED for an operand a native op reads as ONE stream of lengthOf() elements, whatever its rank (ggml
  // quantize's float input: helpers/{cpu,cuda}/ggml_quantize quantize its logical C-order stream 32 elements at a
  // time). The body reads it only through INPUT_GATHER leaves that each name a SINGLE coordinate, the element's
  // position in the operand's own C-order stream, so one body serves every rank; the arity it states is one, and
  // alignKernelExprOperands presents the operand as that stream (aligned shape {length}). Which stream native reads,
  // the row declares per operand (KernelOperandRead, KernelSpec::operandReads): the operand's own buffer, whose real
  // strides must then be dense in C order -- the C strides of its shape, an axis of extent 1 stating none -- because
  // only then is it linearly the C-order stream the leaf names (a strided, F-order or otherwise non-dense operand
  // declines, and native runs it); or an operand native addresses through its own shape and strides, whose logical
  // C-order stream every layout is. A call that supplies no strides declines an own-buffer read. A lane
  // addresses a gather through the operand's real shape and strides (one coordinate per axis of its own rank), so
  // the dispatcher restates each leaf over the operand's own axes before any lane sees it (RowDispatchSelect.cpp's
  // resolveFlatGathers): no lane reads a flat gather.
  GATHERED_FLAT,
  // One value per ROW of the index space: the rows are the C-order enumeration of every axis but the last (a rank-1 or
  // rank-0 index space is one row), and the operand, of that many elements whatever its own rank and layout, is read at
  // its logical C-order element `row` and repeated along the last axis -- LEADING's "one value per dim-0 slice" at every
  // rank (at rank 2 the two place an operand identically). An operand of exactly one element is one value for EVERY row
  // (a shared scale); a row whose native op takes one scale per row and no shared one states the row count it REQUIREs as
  // an operand extent (KernelSpec::operandExtent), which is checked first. Like LEADING and AXIS_TAD the operand is
  // reshaped over the index space in its own C order, so no layout declines.
  PER_ROW
};

const char* kernelOperandAlignmentName(KernelOperandAlignment a);

// What a native op reads for an operand it takes as ONE flat stream (KernelOperandAlignment::GATHERED_FLAT). The
// stream a body names positions in must be the one native reads, so how native reads the operand decides which
// layouts qualify. The placement sees an operand's shape and strides; the row states the one fact it cannot see.
enum class KernelOperandReadMode : uint8_t {
  // The operand's own buffer from its base, whatever its dtype and layout: a kernel that takes the pointer of the
  // input itself. Only a layout dense in C order has that buffer as its C-order stream. The default of every
  // operand a row does not declare otherwise.
  OWN_BUFFER = 0,
  // The native op addresses the operand through its own shape and strides (an element read by coordinates, a TAD
  // offset, or one dense C-order copy of a layout that is not dense), whatever its layout, order char or dtype, so
  // the stream it reads IS the operand's logical C-order stream and every layout qualifies. The row states it so
  // that GATHERED_FLAT, which presents the operand as that stream, does not demand a dense buffer of an operand
  // native never reads as its raw buffer.
  LOGICAL_STREAM
};

// How one GATHERED_FLAT operand is read (KernelSpec::operandReads).
struct KernelOperandRead {
  KernelOperandReadMode mode = KernelOperandReadMode::OWN_BUFFER;
};

// One output of a multi-output body. Output k has input likeInput's shape and
// storage type; with sumsBroadcastAxes its per-element values are summed over
// the index-space axes that input broadcasts along (a parameter gradient).
struct KernelOutputSpec {
  int likeInput = 0;
  bool sumsBroadcastAxes = false;
  // Optional scalar MAP after the broadcast-axis sum, before the output
  // store. INPUT(0) is the reduced value. In particular subtract_bp negates
  // *after* summing: moving the negation into the contribution changes -0.
  ExprGraph epilogue;
};

// One dtype variant of a spec's native contract. Variants never overlap on
// input 0's dtype, so each native instantiation has exactly one description.
struct KernelTypeSignature {
  std::vector<uint32_t> inputs;  // one KDT mask per input, in input order
  bool sameInputTypes = true;    // every input carries one shared dtype
  uint32_t output = 0;
  KernelOutputRule outputRule = KernelOutputRule::SAME_AS_INPUT0;
  KernelComputeType compute = KernelComputeType::NATIVE_FLOAT;
  // True when the authored body (or reduction triple), evaluated in `compute`,
  // is this variant's exact equation. Only described variants may be admitted
  // from the spec; an undescribed one still records that native accepts the
  // dtype (kernelCoverageNativeDtypeMask, KernelLaneCoverage.cpp, derives
  // admission independently from native's own DataType support) instead of
  // omitting it, for a variant no primitive-level proof covers yet.
  //
  // A row never hand-sets this true for an undescribed `compute ==
  // KernelComputeType::INTEGRAL` variant (builtinNonFloatSignature /
  // builtinBoolSignature / builtinIntegralSignature's default,
  // KernelSpecBuiltinRegistration.h): KernelSpecRegistry::add
  // (resolveComputedIntegralDescription, KernelSpec.cpp) computes it instead,
  // from the row's own body, before validate() ever reads it -- true exactly
  // when every node the body reaches already has a proven INTEGRAL meaning
  // (nodeHasIntegralMeaning, KernelSpec.cpp: direct via
  // exprOpHasIntegralMeaning, KernelExpr.cpp, or composed via
  // exprIntegralComposition, KernelExprMath.cpp, for a primitive whose
  // non-float storage contract promotes through a different compute class
  // than this signature's own `compute` -- e.g. Pow/Atan2/LogPoissonLoss's
  // native platformmath.h generic p_pow/p_atan2/p_exp<T> fallback, FLOAT32
  // rather than INTEGRAL, composed as that same node tagged to compute at
  // that width) and every constant it reaches fits this variant's own input
  // type (integerTypesHold). A row's shared body is never rewritten per
  // dtype, so this is never "a different, possibly-divergent equation for
  // this variant" -- it is always the same equation this signature's
  // described siblings already use, now proven, or left correctly
  // undescribed, for one more compute domain.
  bool bodyDescribes = false;
  std::string note;
  // Bit i set: input i is a predicate -- the body reads it in its own
  // storage type and consumes it only through truthy() (ExprOp::TRUTH), never
  // WIDENed to the compute type, compared or computed on numerically. Set
  // once, in selectionSignature (KernelSpecOpTable.cpp), for every selection
  // signature's condition (always input 0 -- see variantKeyInput).
  // validateSignature (KernelSpec.cpp) enforces that a declared predicate's
  // only body consumers are TRUTH nodes. planKernelExprMap
  // (KernelExprEmitter.cpp) copies this bit into
  // KernelExprMapInput::rawTruthiness; MapTemplates.h's emitKernelExprMap
  // skips WIDEN for it.
  uint32_t predicateInputs = 0;
  // Bit i set: input i is an index -- an integer tensor the body only ever
  // feeds to inputGather()/outputCoord() arithmetic as a coordinate, never an
  // operand the compute-type decision should see. Declared alongside a
  // PROMOTED variant whose *other* inputs are float (crop_and_resize's boxes)
  // or SAME_AS_INPUT0 float (its image): the index position still WIDENs to
  // the resolved compute type like any other tensor input (MapTemplates.h's
  // generic step 1 has no predicateInputs-style carve-out for it, and does
  // not need one -- a box/batch index is always exactly representable there),
  // so this bit only relaxes validateSignature's "every PROMOTED input is a
  // float mask" and "sameInputTypes" checks for the flagged position; it
  // changes no runtime emission path. Never set together with a
  // predicateInputs bit on the same position (a predicate is read raw, in
  // its own storage, and never WIDENed at all -- a different contract).
  uint32_t indexInputs = 0;
  // True when this variant pins `output` independently of the value type the
  // body actually computes/compares in: the body's working storage comes
  // from the (first non-predicate) input, and the final root is cast to
  // `output` only at the store. A predicate's BOOL result (output == BOOL
  // regardless of the compared value's dtype, predicateSignature in
  // KernelSpecOpTable.cpp) is one instance; an index-producing fold whose
  // output is an index dtype unrelated to the compared value's dtype
  // (mergemaxindex's mergeMaxIndexFloatSignature/mergeMaxIndexIntegerSignature,
  // KernelSpecOpTable.cpp -- the same declared-independent-output-type family
  // reduceIndexFloatSignature/reduceIndexIntegerSignature/
  // reduceIndexBoolSignature use for argmax/argmin, KernelSpecPilots.cpp)
  // is another. KernelExprEmitter.cpp's valueStorage resolution
  // (resolveVariadicKernelSpec and admitKernelExpr) reads this one flag,
  // never a per-op output-mask special case, to decide whether the body's
  // working type comes from `output` or from the inputs.
  bool independentOutputType = false;
};

// A tArgs-backed scalar parameter (e.g. elu alpha = tArgs[0]).
struct ScalarParamSpec {
  std::string name;
  int tArgIndex = 0;
  double defaultValue = 0.0;
  bool required = false;  // false retains the existing missing-tArg default policy
  // True: native compares this scalar against a tensor operand in double,
  // un-rounded, regardless of that operand's storage type (e.g.
  // thresholdedrelu_bp's theta: activations.cpp's CPU LAMBDA_TT casts _x to
  // double before comparing; relu.cu's CUDA GateGrad<T, double> casts x to
  // B = double the same way -- neither rounds theta itself first). Rounding
  // this scalar to one width with ordinary round-to-nearest
  // (admitKernelExpr::roundToStorage) can flip the comparison's result for
  // an operand value the rounding stepped past. admitKernelExpr instead
  // resolves it with resolveExactCompareDirection + floorToStorage/
  // ceilToStorage: it finds every CMP_LT/LE/GT/GE in the row's body that
  // reads scalarParam(this scalar's index) against a plain input, requires
  // every such use to agree on one (operand storage type, direction), and
  // rounds toward whichever of floor/ceil keeps that comparison's boolean
  // result the same for every value representable in that storage type --
  // see KernelExprEmitter.cpp's doc comments on those functions for the
  // proof. CMP_EQ/CMP_NE on an exactCompare scalar have no such sound
  // rounding and are rejected. False (default): native rounds this scalar
  // down to the body's storage type before using it
  // (admitKernelExpr::roundToStorage), today's behavior for every other
  // scalar.
  bool exactCompare = false;
  // numeratorInput >= 0: this scalar is not tArgs-backed at all. Its runtime
  // value is numeratorInput's real shape element count divided by
  // denominatorInput's -- or by 1 when denominatorInput is -1, the length of
  // numeratorInput itself (simpo_loss_bp's batch = chosenLP.length, whatever
  // its one-value gradOut holds) -- computed once real tensor shapes are known
  // (KernelExprEmitter.cpp::planKernelExprMap, after admitKernelExpr's
  // shape-free tArg resolution) and substituted in place of the tArgIndex/
  // defaultValue resolution above. tArgIndex is unused and must stay the
  // KernelSpecBuilder::scalarLengthRatio default (0) for these scalars --
  // validate() does not special-case it, so a row must not declare both this
  // and a real tArgIndex binding for the same ScalarParamSpec. Exists for
  // rows whose native scalar is a pure function of input/output lengths
  // (e.g. reduce_mean_bp's 1/dimLength) rather than of any tArg: shape-free
  // admission (ACL/NNAPI/OneDNN-Graph's checkExprLane path) never resolves
  // such a row's scalar and must not admit it without real shapes; every
  // lane (CPU-MLIR, Triton, NVRTC/PTX, Vulkan) resolves
  // its plan through planKernelExprMap, which does carry real shapes.
  int lengthRatioNumeratorInput = -1;
  int lengthRatioDenominatorInput = -1;
  // > 0: this scalar is not a tArg value either, but whether the invocation
  // carries the native extraParams group tArgs[tArgIndex, tArgIndex +
  // boundGroupSize): 1 when every tArg of the group is bound, 0 when none is
  // (the functor's null-extraParams branch, e.g. MatchConditionBool matching
  // nothing). A partially bound group is rejected: native reads the whole
  // group from the extraParams it was given. The group's own value scalars
  // stay optional; the row's body gates on this one.
  int boundGroupSize = 0;
};

// True when `scalar` takes its value from one tArg (or its default): neither a
// length ratio nor a tArg-group presence. Every consumer that maps scalars to
// tArg slots (validation, coverage probes, generic op builders) reads this.
bool scalarReadsTArg(const ScalarParamSpec& scalar);

// The one binding of a row's scalar to an invocation's tArgs, shared by every
// admission path (admitKernelExpr, describeReduceContractFor): the bound tArg
// or the declared default, the tArg-group presence (0/1), or the default of a
// length-ratio scalar (resolved later from real shapes). False with `reason`
// set when the invocation cannot bind it: a required scalar left unbound, or
// a partially bound group.
bool resolveScalarParam(const ScalarParamSpec& scalar, const double* tArgs, int numTArgs, double& value,
                        std::string& reason);

// ADR-0141 op-coverage "build" metadata: an iArgs-backed
// structural parameter (e.g. unstack's dim = iArgs[0], split's num_splits =
// iArgs[0]) -- the IArg-side counterpart to ScalarParamSpec above. A
// generic harness calls addIArgument(defaultValue) per entry, in `iArgIndex`
// order, exactly as `scalars` drives addTArgument. Distinct from
// ScalarParamSpec: no row's IArgs are read through a tArgIndex-like runtime
// override today, so there is no `required`/`exactCompare` pair here -- the
// one fixed default is always what a generic construction supplies.
struct IArgParamSpec {
  std::string name;
  int iArgIndex = 0;      // position within the op's IArgs this value supplies
  int64_t defaultValue = 0;
  // True for the one iArg (of a BlockRearrangeContract row: depth_to_space /
  // space_to_depth) that selects NHWC (1) vs NCHW (0) layout -- the role
  // describeBlockRearrangeContract (EagerMovementContracts.cpp) selects by,
  // instead of comparing this entry's own diagnostic `name` string.
  bool isLayoutArg = false;
  // The type codec of an iArg that selects output 0's type through the op's own code space rather
  // than a DataType ordinal (ggml_dequantize / ggml_qmatmul's outputDtype: GgmlDequantOutputType).
  // `typeOfCode` decodes the value into the type it names (UNKNOWN for a code outside the space),
  // `codeOfType` encodes a type (-1 for a type with no code); both null for an iArg whose value is
  // not an output-type selector or is a DataType ordinal.
  DataType (*typeOfCode)(LongType) = nullptr;
  LongType (*codeOfType)(DataType) = nullptr;
  bool hasTypeCodec() const { return typeOfCode != nullptr && codeOfType != nullptr; }
};

// This row's own fixed-content literal integer-vector operand: a non-data
// input a generic harness must supply at a specific operand ordinal to
// construct this row at all -- e.g. split_v's per-output `sizes` tensor,
// pad's/mirror_pad's `paddings` tensor. Distinct from IndexMovement
// (DATA_MOVEMENT rows with sourceCoordKind == INDIRECT only: runtime-
// resolved index/updates/shape *roles*, decoded per invocation, never a
// literal value list): this is any row's own fixed default CONTENT for one
// non-data operand, independent of sourceCoordKind, named so a harness
// never guesses a shape/sizes tensor's content from the op's name.
struct LiteralIntInputSpec {
  int operandIndex = 0;
  std::vector<int64_t> values;
  DataType dtype = DataType::INT32;
  // The operand's own shape (row-major), e.g. pad's paddings is (rank,2).
  // Empty means a flat 1-D vector of values.size() elements (the common
  // case); non-empty must have the same element count as values.size().
  std::vector<int64_t> shape;
  // Keep the values constant while sweeping this operand's declared dtype.
  // dtype remains the fixed binding when this is false.
  bool atProbeDType = false;
};

// IMPLICIT records the existing typed backend policy; it does not select a
// concrete computation/storage type or change any interpreter's arithmetic.
enum class KernelAccType : uint8_t { IMPLICIT = 0 };

// One extra accumulator folded in the same sweep as a row's primary triple
// (reduce3Pair, ADR-0141 extension): CosineSimilarity/CosineDistance need
// sum(x*x) and sum(y*y) beside the primary sum(x*y); JaccardDistance needs
// max(x,y) beside the primary min(x,y). Same INPUT convention as combine:
// INPUT(0) = this extra's own accumulator, INPUT(1..dataStreams) = one
// element per bound data stream. No finalize of its own -- only the primary
// triple's finalize reads an extra's folded accumulator (see ReduceExtra in
// ReduceContract.h for the decoded INPUT convention).
struct ReductionExtraTripleSpec {
  ExprGraph init;
  ExprGraph combine;
  bool present = false;
};

// Reduction as an (init, combine, finalize) triple.
// Conventions the validator enforces and interpreters rely on:
//   init:     no INPUT leaves (constants / scalar params only)
//   combine:  INPUT(0) = accumulator, INPUT(1..dataStreams) = one element per
//             bound data stream (dataStreams == 1 for every row but REDUCE3,
//             whose two coequal streams are x and y)
//   finalize: INPUT(0) = accumulator, INPUT(1) = element count (optional
//             use), INPUT(2 + e) = extras[e]'s folded accumulator
struct ReductionTripleSpec {
  ExprGraph init;
  ExprGraph combine;
  ExprGraph finalize;
  bool present = false;
  KernelAccType accType = KernelAccType::IMPLICIT;
  // Number of coequal data streams combine's INPUT(1..dataStreams) reads: 1
  // for every row today, 2 for REDUCE3 (x, y). Never touched by a
  // single-stream row, so every existing registration keeps dataStreams == 1
  // and is byte-identical.
  int dataStreams = 1;
  // Extra accumulators folded in the same pass as combine; empty for every
  // row but REDUCE3's CosineSimilarity/CosineDistance/JaccardDistance.
  std::vector<ReductionExtraTripleSpec> extras;
};

// How a REDUCTION row's declarable op reads its axes and flags (the REDUCE
// token, ADR-0141 §3). A legacy wrapper's invocation of the row reads them the
// way its wrapper family does instead (kernelspec/ReduceContract.h).
enum class ReduceAxesArg : uint8_t {
  INPUT_THEN_IARGS = 0,  // a wired input 1 replaces the iArgs (reduce_*)
  IARGS_THEN_INPUT,      // the iArgs; input 1 only without them (argmax, argmin)
  LAST_AXIS,             // the last axis (mean_square)
  ALL_AXES               // no axes operand at all; input 1+ are extra data operands, never axes (distillation_kl_loss)
};
enum class ReduceKeepDimsArg : uint8_t {
  BARG_THEN_TARG = 0,  // bArg 0, else tArg 0 != 0
  TARG,                // tArg 0 != 0 (reduce_logsumexp)
  BARG,                // bArg 0 (argmax, argmin)
  IARG_DEFAULT_TRUE    // iArg 0 != 0, true without one (mean_square)
};
// The shared expansion of a row whose value is not one (init, combine,
// finalize) triple; kernelspec::reduceProgramOf builds its passes. ARGMAX,
// ARGMIN, FIRST_MATCH and LAST_MATCH fold a position (ReduceContract.h's index
// monoids of the same names) over the row's indexMap.
enum class ReduceExpansion : uint8_t {
  NONE = 0,
  VARIANCE,
  STANDARD_DEVIATION,
  LOG_SUM_EXP,
  ARGMAX,
  ARGMIN,
  FIRST_MATCH,
  LAST_MATCH
};

const char* reduceExpansionName(ReduceExpansion e);
// True for an expansion that folds a position.
bool reduceExpansionIsIndex(ReduceExpansion e);

struct ReduceArgSpec {
  ReduceAxesArg axes = ReduceAxesArg::INPUT_THEN_IARGS;
  ReduceKeepDimsArg keepDims = ReduceKeepDimsArg::BARG_THEN_TARG;
  // A wired axes input with no values returns the input unchanged
  // (reduce_mean, reduce_logsumexp); otherwise it reduces every axis.
  bool emptyAxesIsIdentity = false;
  // Any bArgs decide biasCorrected: bArg 1 with two bArgs, else false, and the
  // tArgs are not read. With no bArgs it is tArg 1 != 0 with two tArgs, else
  // false (reduce_variance, reduce_stdev).
  bool biasCorrectedArg = false;
  ReduceExpansion expansion = ReduceExpansion::NONE;
  // An index expansion only: the value the position fold compares, INPUT(0)
  // the element and the row's scalar params (argamax's |x|, FirstIndex's
  // condition as 1 / 0). Empty: the element itself.
  ExprGraph indexMap;
};

// Opaque-enum-declarations (fixed uint8_t underlying type, so each is a
// complete type here): the full enumerator lists live in ScanContract.h /
// OrderContract.h, which already include this header for `KernelSpec`
// itself. Declaring them here instead of including those headers avoids the
// include cycle; ScanArgSpec/OrderArgSpec only need the type, never an
// enumerator name.
enum class ScanMonoid : uint8_t;
enum class ScanExpansion : uint8_t;
enum class OrderKind : uint8_t;

// SCAN rows only (ADR-0141 M5 INDEX, SCAN and ORDER): the row-level
// convention cumsum/cumprod/cumsum_bp/cumprod_bp fold by, mirroring
// ReduceArgSpec's row/slot split -- the resolved axes, `exclusive` and
// `reverse` are decoded per slot by kernelspec/ScanContract.h, never stored
// here.
struct ScanArgSpec {
  // Ignored when expansion != NONE (the expansion states both monoids
  // the composite runs directly -- see ScanContract.h's ScanExpansion).
  ScanMonoid monoid{};  // ScanMonoid::ADD; cumprod rows set MUL
  // cumsum_bp only: the op's own `reverse` iArg is negated for the scan it
  // actually runs (ScanContract.h's `reverse` doc comment states why).
  bool negateReverse = false;
  // Which input the native op folds: 0 for cumsum/cumprod (and cumprod_bp's
  // forward MUL rescan of the original input); cumsum_bp's gradOut operand
  // (the last input: 1 when width == 2, 2 when width == 3). -1 means "the
  // last input" (cumsum_bp's own convention), resolved against the slot's
  // actual wired width by kernelspec/ScanContract.h.
  int dataOperandIndex = 0;
  // ScanExpansion::CUMPROD_BP only: NONE (its zero value, like monoid's
  // default above) for every other row (the plain fold scanProgramOfMonoid
  // states completely). Decoded structurally by kernelspec/ScanContract.h,
  // never switched on by op name. Value-initialized rather than naming the
  // enumerator: ScanExpansion is only forward-declared above, so this field
  // (like ScanMonoid's) must not reference a name from its full definition.
  ScanExpansion expansion{};
  // Meaningful only when expansion != NONE: which operand is the upstream
  // gradient (cumprod_bp's gradOut). Same -1 "last input" convention as
  // dataOperandIndex. -1 (its default) when expansion == NONE is simply
  // unused.
  int gradOperandIndex = -1;
};

// ORDER rows only (ADR-0141 M5 INDEX, SCAN and ORDER): the structural shape
// of this row's arguments and outputs, mirroring ReduceAxesArg's taxonomy of
// shapes rather than a per-op-name tag. The per-invocation descending/
// sorted/k and the dims sorted along are decoded per slot by
// kernelspec/OrderContract.h.
struct OrderArgSpec {
  OrderKind kind{};  // OrderKind::FULL_SORT
  // Paired sorts preserve operand/output order but may rank operand 1 (by_value).
  int keyInput = 0;
};

// The shared expansion of a NORMALIZATION row: REDUCE passes over the
// normalized axes, then an elementwise epilogue over every element
// (kernelspec/NormContract.h). Each names how its op reads its axes,
// parameters and epsilon. The _BP expansions decode their forward's axes and
// parameters plus the upstream gradient, and add the parameter gradients
// (NormProgram::paramOutputs).
enum class NormExpansion : uint8_t {
  NONE = 0,
  SOFTMAX,
  LOG_SOFTMAX,
  LAYER_NORM,
  FUSED_LAYER_NORM,
  RMS_NORM,
  SKIP_RMS_NORM,
  LAYER_NORM_BP,
  FUSED_LAYER_NORM_BP,
  // Forward only (no backward counterpart added here): output = x / sqrt(sum(x^2)
  // over the normalized axes + eps). Unlike RMS_NORM/LAYER_NORM there is no
  // count-divide anywhere in the program (NormContract.cpp's l2NormalizeProgram),
  // so NormRegion.cpp gives it its own epsilon_placement policy
  // (kNormEpsilonInsideSqrtNoMeanPolicy) instead of the mean-square one every
  // other variance-bearing kind shares.
  L2_NORMALIZE,
  // Forward only (lrn's backward is LRN_BP below). A WINDOWED normalization
  // (NormProgram::windowed, lrnProgram() in NormContract.cpp): ReducePass models
  // a full-axis collapse (NormStageTemplates.h's normFoldCoordinates), so the
  // program states the sliding window as its own primitive -- every position
  // folds its own clipped window of the last axis in ascending order, the
  // streamed lanes running it as two window stages (normStagesOf,
  // emitNormWindowStage). The window parameters (depthBefore/depthAfter/
  // bias/alpha/beta) are decoded once in NormContract.cpp onto
  // NormContract::args (NormArgConvention::LRN_WINDOW; windowBefore() /
  // windowAfter() / scalars), read by the windowed stages and, as pass-through
  // attributes of the resolved NORM/1 call, by vendor DELEGATE primitives
  // (oneDNN lrn_forward, cuDNN cudnnLRNCrossChannelForward).
  // classifyNormRegionKind maps it to NormRegionKind::LOCAL_RESPONSE, whose
  // projection branches before projectNormRegion's kind-independent tail
  // (hasVariancePass bucketing, resolveReduceBlock's full-axis extent) -- see
  // NormRegion.h's LOCAL_RESPONSE doc.
  LRN,
  // lrn's backward (lrn_bp: x, gradO -> gradI), ADR-0159. The same
  // window decode as LRN (NormArgConvention::LRN_WINDOW on c.args) plus the
  // upstream gradient as the one elementwise parameter; NormRegionKind::
  // LOCAL_RESPONSE_BP projects both operands through projectLocalResponseRegion.
  // Its windowed program (lrnBpProgram()) adds a staged term folded over the
  // mirrored window (NormProgram::stagedTerm / stagedPass).
  LRN_BP,
  // Forward only. adjust_contrast.cpp: mean = reduce(Mean) over every axis but
  // the last (NormArgConvention::ADJUST_CONTRAST_AXES), then the epilogue
  // (x - mean) * factor + mean (NormContract.cpp's adjustContrastProgram),
  // factor the one elementwise/scalar parameter (kNormScalarParam when wired
  // from T_ARG(0), kNormElementwiseParam when wired from input(2)). Despite
  // folding a row like LAYER_NORM/RMS_NORM, it has no variance/mean-square
  // pass at all -- NormRegion.cpp's hasVariancePass explicitly excludes both
  // ADJUST_CONTRAST kinds alongside the softmax family for that reason.
  ADJUST_CONTRAST,
  // adjust_contrast_v2's own axes convention (NormArgConvention::
  // ADJUST_CONTRAST_V2_AXES: {rank-3, rank-2}, equivalent to native's
  // reshape-to-[batch,H*W,channels] then reduce axis 1, without an actual
  // reshape op) and its mean always accumulated in DOUBLE regardless of
  // storage dtype (adjust_contrast.cpp's adjust_contrast_v2 branch) --
  // NormContract.cpp overrides accumulatorType to DOUBLE for this kind
  // unconditionally, the same way RMS_NORM/SKIP_RMS_NORM force DOUBLE for
  // gamma, but here for the mean pass itself.
  ADJUST_CONTRAST_V2,
  // distillation_kl_loss (student, teacher [, labels] -> the scalar loss): the one
  // ROW-STATISTICS normalization. Each row of the logits (the leading dims
  // flattened, the last axis the classes) folds its statistics through the
  // ordinary NormProgram passes over TWO streams -- the student's and the
  // teacher's tempered max and log partition, the row's KL, and (alpha < 1 with
  // labels) the hard-label distribution and its cross-entropy term -- and the
  // program stores no element: its result is the rows fold
  // (NormProgram::rowFolds / rowsEpilogue), the per-row terms summed across rows in
  // the declared order (nativeNormRowsOrder) and combined by the loss formula
  // (DistillationKlTemplates.h's distillationLossOf). Not a NORMALIZATION-category
  // row: the row stays a REDUCTION (a loss to a scalar), and this is the one
  // normalization expansion a REDUCTION row states (KernelSpec::validate).
  // NormContract::distillation() names it; NormContract.cpp's distillationProgram()
  // is the program, DistillationKlTemplates.h the arithmetic, declared once.
  DISTILLATION_KL,
  // distillation_kl_loss_grad (student, teacher [, labels] -> the student's gradient, the teacher's
  // gradient): the same ROW-STATISTICS normalization read back per element. Each row folds the SAME
  // statistics as DISTILLATION_KL (distillationRowPasses, NormContract.cpp), and the program then stores an
  // element at every position -- the student's gradient as the epilogue (output 0), the teacher's as the one
  // parameter gradient (NormProgram::paramOutputs, stored as it is: NormParamOutput::direct) -- instead of
  // folding the rows' statistics, so it has no rows fold and is the ordinary single-stage row kernel. The
  // hard-label term names its target by the element's class, so the program reads the position along the
  // normalized axis as its last epilogue input (NormProgram::positionInput). A FUSED_LLM row, not a REDUCTION
  // one: the op stores two full-shape outputs (its shape function), not a scalar.
  DISTILLATION_KL_BP
};

// The ROW-STATISTICS normalizations: distillation_kl_loss (the loss: a fold of every row's statistics) and its
// gradient (the same statistics read back at every element). NormContract::distillation() names them on a
// contract; KernelSpec::validate admits one on a REDUCTION row (the loss) or a FUSED_LLM row (the gradient),
// the only rows outside NORMALIZATION that state a norm expansion.
inline bool normExpansionIsRowStatistics(NormExpansion e) {
  return e == NormExpansion::DISTILLATION_KL || e == NormExpansion::DISTILLATION_KL_BP;
}

const char* normExpansionName(NormExpansion e);

// Forward-declared only: NormProgram's full definition (prologue ExprGraph,
// ReducePass vector, epilogue ExprGraph) lives in NormContract.h, which
// includes this header, not the other way around. NormAuthoredSpec::build
// only needs the pointed-to type to be known, not complete.
struct NormProgram;

// A NORMALIZATION row's own authored program (ADR-0141 extension), for a
// backward/variant op whose math is not one of the closed NormExpansion
// kinds above and should not become a new enumerator (softmax_bp now;
// log_softmax_bp/layer_norm_bp/rms_norm_bp later). dataInput is the
// op-input index supplying the program's data stream (every input before
// it is unwired bookkeeping the program never reads, not even for shape);
// numParams operands immediately follow it. dataInput's own value need not
// be read either -- softmax_bp's is a shape-only `input` placeholder, so
// both operands it actually computes with, gradO and the softmaxed output
// `s`, are its two parameters (numParams: 2), in wiring order; build
// resolves the row's NormProgram given numParams, mirroring normProgramOf's
// closed-expansion switch (NormContract.cpp) but authored by the row itself
// instead of dispatched from a NormExpansion tag. A row sets at most one of
// normExpansion (NONE here) or normAuthored (build != nullptr); mutually exclusive.
struct NormAuthoredSpec {
  int dataInput = 0;
  int numParams = 0;
  NormProgram (*build)(int numParams) = nullptr;
  // Supplied mean/variance followed by optional gain/offset, enabled by
  // iArgs 0/1; feature axes follow at iArg 2 (default last). numParams is
  // the minimum (mean, variance), rather than an exact operand count.
  bool suppliedMoments = false;
  // The normalized axis is iArg axisIArg (negative counts from the end) when
  // the op passes it, else the last axis; -1 always normalizes the last axis
  // (rms_norm_bp reads no iArgs).
  int axisIArg = 0;
  // tArg 0 is the op's epsilon, every graph's SCALAR(0), defaulting to
  // epsilonDefault when absent.
  bool readsEpsilon = false;
  double epsilonDefault = 0.0;
  // suppliedMoments only: trailing elementwise (input-shaped) parameters
  // wired after the moments/gain/offset group -- batchnorm_bp's gradOut (1).
  // 0 (its default) reproduces forward batchnorm's own exact-count gate
  // unchanged. describeNormContractCore pushes these through param(k,
  // kNormElementwiseParam, true), the same convention layer_norm_bp's own
  // trailing gradOut parameter already uses.
  int suppliedMomentsExtraParams = 0;
  // Whether this authored row's further outputs (beyond output 0) are
  // parameter gradients -- the authored-row counterpart of
  // normExpansionStoresGradients(), which only recognizes the closed
  // LAYER_NORM_BP/FUSED_LAYER_NORM_BP expansions. batchnorm_bp sets this so
  // its variable 2-4 extra outputs (dLdMean, dLdVariance, optional dLdGamma,
  // optional dLdBeta) reconcile against NormProgram::paramOutputs the same
  // way a closed backward expansion's do.
  bool storesParamGradients = false;
  // False (default): this authored row's native CPU helper still composes its
  // row reduction from the generic NDArray::reduceAlongDimension engine (the
  // same path a plain REDUCE row's nativeCpuReduceOrder describes), so
  // KernelTemplates.h's nativeCpuNormOrder must not resolve this row's
  // reduceBlock into a per-row tree for host lanes -- there is no dedicated
  // per-row kernel yet for the tree to describe. True: the native CPU helper
  // (helpers/cpu/<name>.cpp) has been migrated onto a dedicated per-row
  // kernel that itself folds through kernelspec::resolveReduceBlock(this
  // row's declared reduceBlock()) via RowBlockFold.h -- rms_norm_bp,
  // softmax_bp and log_softmax_bp set this once their CPU helper matched that
  // contract (ADR-0141). Native CUDA is unaffected either way: it keeps
  // running whatever it already ran (its own dedicated kernel, or the
  // generic composite) -- this flag only gates nativeCpuNormOrder, never
  // nativeNormOrder.
  bool nativeRowKernel = false;
  bool present() const { return build != nullptr; }
};

// Forward-declared only: LossElementProgram's full definition (the per-
// element raw loss term and its predictions/labels derivatives) lives in
// LossReductionContract.h, which includes this header, not the other way
// around -- same split as NormProgram/NormAuthoredSpec above.
struct LossElementProgram;

// A REDUCTION row's own authored per-element loss program (ADR-0141
// extension): the native ops/declarable/generic/loss/
// family's shared reductionMode (0 none/elementwise, 1 weighted_sum, 2
// weighted_mean, 3 weighted_sum_by_nonzero_weights) and weights-broadcast
// rules are NOT authored per row -- kernelspec::lossReductionProgramOf
// (LossReductionContract.h) supplies that generic reduction/finalize/output-
// shape machinery from the row's static iArg0 the same way every native loss
// op's own CUSTOM_OP_IMPL switches on it. predictionsInput/weightsInput/
// labelsInput are the op-input indices of the three data operands (0/1/2 for
// every native loss op this covers); build supplies only the row's own
// per-element equation and its predictions-derivative (and, for the rare op
// whose dE/dlabels is not simply -dE/dpredictions, its labels-derivative --
// see LossElementProgram's own doc). A row sets lossReductionAuthored only
// when category == REDUCTION; mutually exclusive with reduction/reduceArgs.expansion
// and normExpansion/normAuthored (those describe different KernelSpec rows).
struct LossReductionAuthoredSpec {
  int predictionsInput = 0;
  int weightsInput = 1;
  int labelsInput = 2;
  LossElementProgram (*build)() = nullptr;
  // How many outputs THIS row wires, row-derived (never the op name's
  // "_grad" suffix): 1 for a forward row (its one LossReductionOutput, kind
  // E). 3 for the paired _grad row, in the fixed order
  // LossReductionProgram::outputs pushes them -- dLdp, dLdw, dLdl -- which
  // reduceOutputCount(KernelSpec&) (ReduceContract.h) reads directly so the
  // same forward/grad row pair that shares one `build` function pointer
  // (e.g. mean_sqerr_loss / mean_sqerr_loss_grad both point at
  // meanSqErrLossProgram) still declares its own correct arity.
  int outputCount = 1;
  bool present() const { return build != nullptr; }
};

// The shared program of a MATMUL row (ADR-0141 M4), decoded from the row,
// never from the op's name string: GEMM is one plain two-operand contraction;
// rms_norm_linear norm-prologues the left operand before the GEMM;
// fused_gemm_swiglu runs a second GEMM and gates it into the first's result
// (SwiGLU). NONE states no program: the row's operands are not one GEMM's
// (tensormmul's axes, batched_gemm's operand lists, xw_plus_b's bias, the
// quantized matmuls' packed weights).
enum class MatmulExpansion : uint8_t { NONE = 0, GEMM, RMS_NORM_LINEAR, FUSED_GEMM_SWIGLU };

// Argument conventions, not operation identities. Decoded by MatmulContract.
struct MatmulArgSpec {
  int biasInput = -1;
  bool axesFromIArgs = false;
  bool operandLists = false;  // [alpha, beta, A..., B...], one output per pair
  int packedWeightFormatIArg = -1;  // -1: not packed; otherwise format iArg ordinal
  bool rmsNormContractions = false;
  // A bias row whose bias input may be absent: without it the row is the bare product.
  bool optionalBias = false;
  // A bias row whose left operand's first leftRowDims dims are the rows and the rest,
  // flattened, are K (fused_attention_projection's [B, S, H, D]); such a row takes no
  // transpose flags. 0: every dim but the last is a row (xw_plus_b).
  int leftRowDims = 0;
  // A bias row that contracts each operand in its own storage (MmulHelper's mixed GEMM)
  // and casts the bias to the output type, instead of casting mismatched operands and
  // the bias to their pairwise type first (xw_plus_b.cpp, tensormmul.cpp).
  bool mixedStorage = false;
  // Native mmul(A, B, C, 1, 0): no transpose/scaling argument ABI.
  bool fixedGemm = false;
  // The K-fold association native's own kernel keeps for this row's contraction when it is
  // not the plain ascending chain (ADR-0184 decision 5; the plain-int spellings of
  // TensorTokenArgs::AssociationTree -- 0 NONE, 1 WARP_BUTTERFLY, 2 BLOCK_TREE -- so this
  // header needs no KernelLaneTables.h dependency; MatmulProgram carries the same spellings).
  // contractLanes > 1 with tree 0 is the interleaved-partial form joined by the fixed
  // attention tree; the CUDA ggml_qmatmul family states 32 / WARP_BUTTERFLY (Q8_0) and
  // blockDim / BLOCK_TREE (Q4_K / Q6_K), the block dim read at plan time from the LaunchDims
  // key associationKey ("" when fixed -- associationBlockDim states it then).
  // associationElementsPerBlock 0 keeps the pure k % lanes chain mapping, 256 the
  // blocked-mod one. Plain defaults leave every existing row unchanged.
  int contractLanes = 1;
  int associationTree = 0;
  const char* associationKey = nullptr;
  int associationBlockDim = 0;
  int associationElementsPerBlock = 0;
  // The row's native op writes a non-empty output whose contraction is empty (an empty operand, K == 0): z =
  // +0 for beta == 0, else z *= beta (generic/blas/matmul.cpp emptyContraction). describeMatmul states it as a FILL
  // over a framework-allocated output. false: native leaves such an output unwritten (xw_plus_b), and the call is declined.
  bool emptyContractionFills = false;
};

// Backward attention's ABI family (describeAttentionBpContract). v2 takes
// Q,V,K,...,dO and returns dQ,dV,dK; the other three return dQ,dK,dV.
// MULTI_HEAD_PROJECTED takes Q,K,V,Wq,Wk,Wv,Wo,dO (dO is the *final*,
// post-output-projection gradient, not a pure-attention-output gradient) and
// returns dQ,dK,dV,dWq,dWk,dWv,dWo.
enum class AttentionBpKind { FLASH, GROUPED_QUERY, DOT_PRODUCT, DOT_PRODUCT_V2, MULTI_HEAD_PROJECTED };

// Attention operand/argument ABI. Layout and cache policies are independent
// of the row identity and are shared by every lane.
struct AttentionArgSpec {
  bool present = false;
  int queryInput = 0, keyInput = 1, valueInput = 2;
  bool cacheWrite = false;
  bool packedHeads = false;
  int windowIArg = -1;
  int biasInput = -1, keyCacheInput = -1, valueCacheInput = -1, positionInput = -1;
  int queryMaskInput = -1, valueMaskInput = -1, keyScaleInput = -1, valueScaleInput = -1;
  int maxInputs = 3;
  // A backward row (present stays false: the forward ABI above does not
  // apply): the gradient ABI family the central dispatcher describes it by.
  bool backward = false;
  AttentionBpKind backwardKind = AttentionBpKind::FLASH;
  // Q/K/V are [B, ..., features, seq] (features before seq -- dot_product_attention.cpp's and
  // multi_head_dot_product_attention.cpp's own native layout) rather than the [B, seq, ..., features]
  // convention the rest of this ABI (v2, onnx_multi_head_attention, FlashAttentionHelper) decodes.
  bool channelFirst = false;
  // First of four consecutive Wq/Wk/Wv/Wo inputs, or -1 for unprojected attention.
  int projectionInput = -1;
  // Causal flag ABI: bArg index to read when >= 0 (defaulting to causalDefault when absent);
  // when < 0 the op ignores bArgs and takes causalDefault directly (e.g. kv_cache_attention).
  int causalBArg = 0;
  bool causalDefault = true;
};

struct RotaryArgSpec {
  int dataInput = -1;
  bool backward = false;
  int positionInput = -1, cachedInputsStart = -1;
  // M-RoPE: three per-(batch, seq) position tensors at positionInput..+2, each
  // pair's frequency taken within its temporal/height/width section.
  bool sectioned = false;
  // Selected-frequency rotation (dual_rope, helpers/{cpu,cuda}/dual_rope.*):
  // iArg0 selects one of two (base, scale) pairs from tArgs {firstBase,
  // secondBase, firstScale, secondScale}, iArg1 is the static position offset,
  // pairs are always interleaved (2i, 2i + 1), no iArg names a rotary width,
  // and the angle and pair arithmetic run EXACT_DOUBLE_OR_FLOAT32 over the
  // data and the position storage (INT64 for the iArg offset).
  bool selectedFrequencies = false;
};

const char* matmulExpansionName(MatmulExpansion e);

// The shared composition of a CONVOLUTION-category row (coverage-reconcile
// item R09c), decoded from the row's own field, never from the op's name
// string: conv1d/conv2d/conv3dnew compose im2col's gather with one GEMM
// contraction (helpers/cpu/cuda/convolutions_conv2d.*: im2col -> MmulHelper
// -> addBias); depthwise_conv2d runs the same im2col+GEMM per channel group
// (iC groups, mC filters per group); sconv2d chains that depthwise stage into
// a second 1x1 pointwise GEMM whenever its weightsPoint operand is present
// (generic/nn/convo/sconv2d.cpp); deconv2d (transposed convolution) runs the
// GEMM first and col2im-scatters the result into the larger output
// (generic/nn/convo/deconv2d.cpp, helpers/{cpu,cuda}/col2im.*); maxpool2d and
// avgpool2d are a sliding-window REDUCE with no GEMM at all
// (helpers/cpu/cuda/convolutions_pooling2d.*). Each _BP row's expansion names
// the reverse composition its forward kind belongs to (col2im-scatter plus a
// second GEMM for conv/depthwise/sconv's input and weight grads; a GEMM pair
// for deconv; a window scatter-add back to the forward pass's winning or
// uniformly-weighted positions for the pooling pair). NONE for every row
// outside this category. See kernelspec/ConvolutionContract.h for the exact
// per-kind decode every lane shares instead of re-deriving padding/dilation/
// format from the op's iArgs itself.
enum class ConvolutionExpansion : uint8_t {
  NONE = 0,
  CONV_IM2COL_GEMM,
  CONV_IM2COL_GEMM_BP,
  DEPTHWISE_IM2COL_GEMM,
  DEPTHWISE_IM2COL_GEMM_BP,
  SEPARABLE_IM2COL_GEMM,
  SEPARABLE_IM2COL_GEMM_BP,
  DECONV_GEMM_COL2IM,
  DECONV_GEMM_COL2IM_BP,
  MAX_POOL,
  MAX_POOL_BP,
  AVG_POOL,
  AVG_POOL_BP,
  IM2COL,
  COL2IM,
  PNORM_POOL,
  PNORM_POOL_BP
};

const char* convolutionExpansionName(ConvolutionExpansion e);

// A FUSED_LLM row's sequential per-(batch,head) state recurrence, decoded
// once into RecurrentScanContract.h's RecurrentScanProgram (ADR-0141 FUSED_LLM
// extension). NONE states no program: the row is not one of the
// recurrences below (every other FUSED_LLM row -- fused_rope*, *glu, fused
// attention projections, ... -- keeps NONE and is untouched by this field).
enum class RecurrentScanExpansion : uint8_t {
  NONE = 0,
  MAMBA2_SSM,
  GATED_DELTA_RULE,
  GATED_DELTA_RULE_WITH_PREFIX,
  RWKV_WKV6,
  RWKV_WKV7
};

const char* recurrentScanExpansionName(RecurrentScanExpansion e);

// Which rule argumentVariadicArity (DerivedDelegationHelper.cpp) uses to
// resolve a row's actual output count from a given eager call, for the
// handful of rows whose declared output count is not the real one. NONE
// (every other row): the declared count is always correct.
enum class VariadicArityRule : uint8_t {
  NONE = 0,
  // dot_product_attention: iArg 1 (outputWeights) != 0 ? 2 : 1.
  DOT_PRODUCT_ATTENTION,
  // cumsum_bp / cumprod_bp: block width == 3 ? 2 : 1.
  WIDTH3_SPLIT_2_1,
  // layer_norm_bp: block width == 4 ? 3 : 2.
  LAYER_NORM_BP,
  // lstmLayer: describeEagerLstmLayerContract(...).numOutputs.
  LSTM_LAYER,
  // svd: describeEagerSvdArguments(...).calcUV ? 3 : 1.
  SVD,
  // dot_product_attention_v2: describeEagerAttentionArguments(...).dropout > 0 ? 4 : 3.
  DOT_PRODUCT_ATTENTION_V2,
  // batchnorm_bp: 3 + describeEagerNormArguments(...).applyScale + .applyOffset.
  SUPPLIED_MOMENTS_BP,
};

// How a row's native op stores an integral result beyond its integer output type's range. A harness
// that rounds a wider re-run down to the narrow output (NativeDeclarableDtypeSweepTest's ladder) reads
// it from COVERAGE_BUILD_INT_OVERFLOW; nothing else derives it, so an undeclared row fails closed there.
enum class IntegerOverflow : uint8_t {
  UNDECLARED = 0,
  // Clamped to [min(T), max(T)]: sd::sd_cast's float->int rule, or an integer contract that
  // saturates by declaration (p_pow<T>, platformmath.h).
  SATURATE,
  // Integral arithmetic in a fixed width, modulo 2^bits: an integer op that computes in T with no saturation
  // declared (crelu's Neg), accumulates in T (ADR-0166 AggregateType<int32> = int32: avgpool's window sum), or is
  // defined by T's width (a rotation). Its value can differ from a wider run even where the result is in range, so
  // no widened re-run models it: the ladder judges the row's integral cells by determinism (CONTRACT_ONLY).
  WRAP,
  // Integral ring arithmetic that wraps modulo 2^bits as two's complement does: an integer +, -, * (sd_wrapping_*,
  // math/MaterializedArithmetic.h), a left shift or bitwise complement, or a sum/product fold in AggregateType's
  // wrapping twin (math/WrappingArithmetic.h) narrowed to T once. Z -> Z/2^n is a ring homomorphism, so the narrow
  // result is the wide run's low bits(T) in two's complement whether or not either run wrapped: the ladder compares
  // the row's integral cells exactly against that residue. A division, average or comparison is no ring map: WRAP.
  MODULAR,
};

const char* integerOverflowName(IntegerOverflow policy);

// A divergence from the wider-dtype ladder that the row's native contract declares by ruling: at an element of
// input `input` equal to `pole`, for a narrow output dtype in `dtypes` (KernelDTypeMask bits), native's value is the
// ruled one (INC-b676396d13bd: log's zero argument becomes round_T(log(round_T(1e-5))) in HALF/BF16), which a wider
// run rounded down does not reproduce. COVERAGE_BUILD_LADDER_DIVERGENCE states it; the harness excludes exactly
// those elements from the ladder comparison and holds them to determinism. `ruling` names the ruling, one token.
struct LadderDivergence {
  int input = 0;
  double pole = 0.0;
  uint32_t dtypes = 0;
  std::string ruling;
};

// A FUSED_LLM row's dense per-step recurrence (ADR-0148 extension), decoded
// once into DenseRecurrenceContract.h's DenseRecurrenceContract/Program. This
// is the sibling of RecurrentScanExpansion above for recurrences whose
// per-step state update needs its own GEMM against a dense recurrent weight
// matrix (lstmLayer, gru, sru, static_rnn / dynamic_rnn) rather than a
// linear/outer-product update -- RecurrentScanContract's DSL has no GEMM
// operator and cannot express this.
// NONE states no program: the row is not one of the recurrences below (every
// other FUSED_LLM row keeps NONE and is untouched by this field).
// ELMAN_RNN is static_rnn and dynamic_rnn (one tanh cell, h_t =
// tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]), helpers/impl/rnn.cpp);
// the two ops differ only in operand layout, which RecurrentLayerContract.h's
// decodeElmanRnnContract states (ADR-0159 Section 3b, Elman RNN scope).
enum class DenseRecurrenceExpansion : uint8_t {
  NONE = 0,
  LSTM_LAYER,
  GRU,
  SRU,
  ELMAN_RNN
};

const char* denseRecurrenceExpansionName(DenseRecurrenceExpansion e);

// A FUSED_LLM row's optimizer-updater transition (OptimizerUpdaterContract.h),
// decoded directly from the row's updaterKind -- never from the op's name
// string. NONE states no transition: the row is not an updater (every other
// FUSED_LLM row keeps NONE and is untouched by this field).
const char* optimizerUpdaterKindName(OptimizerUpdaterKind k);

// A DATA_MOVEMENT decode row's shared program (ADR-0141 extension). TOKEN_SAMPLE
// decodes into TokenSamplerContract.h (emitTokenSampleProgram); PENALTIES
// (repetition/frequency/presence + min-p), TYPICAL_P and XTC decode into
// TokenFilterContract.h (emitTokenFilterProgram). TOKEN_SAMPLE_PROBABILITIES
// (ADR-0188) decodes into TokenSamplerContract.h's distribution fields and runs
// emitTokenSampleProbabilitiesProgram: the token_sample pipeline's phases
// (extracted once with the draw) ending in a per-column store of
// kept * weight / mass. PROBABILITY_ROW_SAMPLE and SPECULATIVE_VERIFY
// (ADR-0188 decision 3) read the family's STORED probability rows instead of
// logits — no temperature/topK/topP, no mask, no policy tail: the draw is the
// index-order inverse CDF over caller weights, and the verification is the
// accept test + residual/bonus draw over the stored target and draft rows,
// with the Philox uniforms at rows base + r / base + K drawn from the step
// root. NONE states no program (every other DATA_MOVEMENT row keeps NONE and
// is untouched by this field).
enum class TokenSamplerExpansion : uint8_t {
  NONE = 0,
  TOKEN_SAMPLE,
  PENALTIES,
  TYPICAL_P,
  XTC,
  TOKEN_SAMPLE_PROBABILITIES,
  PROBABILITY_ROW_SAMPLE,
  SPECULATIVE_VERIFY
};

const char* tokenSamplerExpansionName(TokenSamplerExpansion e);

// DATA_MOVEMENT rows only: the KV-cache position program the row contracts
// with (KvCachePositionTemplates.h: admitKvCacheUpdate for CACHE_UPDATE,
// admitKvScatter for SCATTER), dispatched through RowProgramKind::
// KV_CACHE_UPDATE / KV_SCATTER's family hooks (KvCacheStageHooks.h). NONE
// for every other row. kv_scatter_dynamic has its own discriminator
// (kvScatterDynamic below, not this enum) because it writes a
// setInPlaceWrittenInputs-marked input rather than the declared output;
// paged_kv_append's row advertises its two independent sinks through this
// shared descriptor while retaining one returned key-pool output.
enum class KvCacheExpansion : uint8_t { NONE = 0, CACHE_UPDATE, SCATTER, PAGED_APPEND };

const char* kvCacheExpansionName(KvCacheExpansion e);

// DATA_MOVEMENT rows only: the image-resize window program the row runs
// (kernelspec/ResizeTemplates.h: bilinear's separately-rounded cascade,
// nearest's round-prefer-ceil pick, bicubic's Keys-cubic separable two-pass
// cascade, or area's box-average window, ADR-0134). NONE states no program:
// the row is not one of the resizes below (every other DATA_MOVEMENT row
// keeps NONE and is untouched by this field).
enum class ResizeExpansion : uint8_t { NONE = 0, BILINEAR, NEAREST, BICUBIC, AREA };

const char* resizeExpansionName(ResizeExpansion e);

// DATA_MOVEMENT rows with a per-call resize method (resizeMethodIArgIndex >=
// 0) only: which op's argument contract and method routing the call follows.
// RESIZE_IMAGES (resize_images.cpp -> resizeImagesFunctor): bArgs[0] =
// alignCorners, bArgs[1] = halfPixelCenters, bilinear is the 4-tap lerp with a
// same-shape copy. IMAGE_RESIZE (image_resize.cpp -> resizeFunctor): bArgs[0]
// = preserveAspectRatio (shape only), bArgs[1] = antialias, bArgs[2] =
// exclude_outside, iArgs[1] = coordinate mode, iArgs[2] = nearest mode,
// tArgs[0] = bicubic coefficient, and bilinear/Gaussian/Lanczos/Mitchell (and
// antialiased bicubic) are the separable span gather of image_resize_v2.
enum class ResizeArgConvention : uint8_t { RESIZE_IMAGES = 0, IMAGE_RESIZE };

// DATA_MOVEMENT rows only: the block-rearrangement program the row runs
// (kernelspec/impl/RowDispatchSelect.cpp's dynamic block-rearrange MAP
// branch; arg decode shared with EagerMovementContracts.h::
// describeBlockRearrangeContract so eager and compiled read one ABI). NONE
// for every other row.
enum class BlockRearrangeExpansion : uint8_t { NONE = 0, BATCH_TO_SPACE, SPACE_TO_BATCH, DEPTH_TO_SPACE, SPACE_TO_DEPTH };

const char* blockRearrangeExpansionName(BlockRearrangeExpansion e);

// DATA_MOVEMENT rows only: the color-space conversion program the row runs
// (kernelspec/impl/RowDispatchSelect.cpp's dynamic color-space MAP branch:
// native branch formulas from imagesHelpers.cpp / adjust_hue.h, bit-for-bit).
// NONE for every other row.
enum class ColorSpaceExpansion : uint8_t {
  NONE = 0,
  RGB_TO_YUV,
  YUV_TO_RGB,
  RGB_TO_YIQ,
  YIQ_TO_RGB,
  RGB_TO_GRS,
  RGB_TO_HSV,
  HSV_TO_RGB,
  ADJUST_HUE,
  ADJUST_SATURATION
};

const char* colorSpaceExpansionName(ColorSpaceExpansion e);

// The shared coordinate-remap or multi-operand-selection a SHAPE_MANIPULATION
// or DATA_MOVEMENT row applies (ADR-0141 M5). The row states only which
// convention applies; the actual axis order, offsets and bounds are the
// invocation's own iArgs/tArgs/extra input, read through the one shared LAYOUT
// decode at lowering time (TritonIRBuilder's getPermutationForSlot and its
// generalisations), never a per-op switch in a lane:
//   PERMUTE     explicit axis order in iArgs.
//   TRANSPOSE   the same iArgs convention, defaulting to the full-reverse
//               permutation when none are given.
//   RESHAPE     reshape/flatten/squeeze/expand_dims/linear_copy/bitcast: a
//               C-order relabel into the row's own output shape.
//   BROADCAST   broadcast_to: numpy-broadcast into a larger shape.
//   SLICE       slice/strided_slice: a per-axis begin+stride window.
//   REVERSE     reverse(+_bp): stride -1 on the axes iArgs names.
//   ROLL        roll: a per-axis modular offset.
//   TILE        tile/repeat: a modular wrap into an integer multiple of the
//               source extent.
//   PAD         pad/mirror_pad: a per-axis before/after window with an
//               out-of-range boundary rule (layoutBoundary).
//   CONCAT      concat: the destination coordinate's axis component selects a
//               source operand (by cumulative size) and the local coordinate
//               within it.
//   STACK       stack/parallel_stack: CONCAT after each operand is
//               RESHAPE-expanded with a leading unit axis. A distinct value
//               from CONCAT (not a shared one) because the section emitters
//               are one-op-per-section (TritonIRBuilder_sections.cpp); see
//               ADR-0141 M5.
//   SPLIT       split: an offset slice of input 0 along one axis.
//   SPLIT_V     split_v: SPLIT with per-output variable-length axis extents
//               instead of a uniform division. A distinct value from SPLIT
//               for the same one-op-per-section reason as STACK/CONCAT.
//   UNSTACK     unstack: SPLIT that additionally squeezes the split axis
//               away. Distinct from SPLIT because the squeeze changes output
//               rank; see ADR-0141 M5.
//   REPEAT      repeat: the same modular-wrap contract as TILE (both wrap a
//               modular index into an integer multiple of the source
//               extent), kept as its own value because TILE's compiled
//               section emitter has only ever decoded tile's own multiples
//               argument; repeat's reps/axis argument encoding is a separate
//               per-op decode this round did not verify (ADR-0141 M5; see
//               TritonIRBuilder_sections.cpp dataMovementSectionType).
//   BAND_MASK   triu(+_bp)/matrix_band_part: keep elements whose
//               (row - col) lies in [kLower, kUpper], else a fill value.
//   WINDOW      window_partition/win_part/win_unpart: RESHAPE, PERMUTE,
//               RESHAPE composed; the window size is data.
enum class LayoutExpansion : uint8_t {
  NONE = 0,
  PERMUTE,
  TRANSPOSE,
  RESHAPE,
  BROADCAST,
  SLICE,
  REVERSE,
  ROLL,
  TILE,
  PAD,
  CONCAT,
  SPLIT,
  BAND_MASK,
  WINDOW,
  STACK,
  SPLIT_V,
  UNSTACK,
  REPEAT
};

const char* layoutExpansionName(LayoutExpansion e);

// PAD/MIRROR_PAD rows only (layoutExpansion == PAD): how an out-of-range
// source coordinate (inside the padded border) resolves.
enum class LayoutBoundaryRule : uint8_t { CONSTANT = 0, REFLECT, SYMMETRIC };

enum class LayoutSliceArgs : uint8_t { BEGIN_SIZE = 0, MASKED_BEGIN_END_STRIDE };

const char* layoutBoundaryRuleName(LayoutBoundaryRule r);

// DATA_MOVEMENT rows only: whether this row's own layoutExpansion decodes the
// source coordinate (AFFINE, mine) or an index operand does (INDIRECT, the
// gather/scatter family; see kernelspec/IndexMovement.h, ADR-0141 M5). Decoded
// from the row, never from the op's name string.
enum class SourceCoordKind : uint8_t { AFFINE = 0, INDIRECT };

const char* sourceCoordKindName(SourceCoordKind k);

// The structural value-generation family a CONSTANT_GENERATION row applies
// (ADR-0141 M5). The constant, the affine start/step, and the Philox
// seed/counter and distribution are the invocation's own tArgs/inputs, never
// stored on the row:
//   FILL  fill/fill_as/zeros_as/ones_as/create: a constant broadcast to a
//         shape.
//   IOTA  onehot/eye/lin_space/range/sequence_mask/shape_of/rank/size/
//         size_at/min_max_datatype: an affine or comparison function of the
//         destination coordinate, or pure shape metadata.
//   RNG   random_uniform/normal/exponential/bernoulli: a Philox counter-based
//         stream (ADR-0126, ADR-0130).
enum class ConstantGenExpansion : uint8_t { NONE = 0, FILL, IOTA, RNG };

const char* constantGenExpansionName(ConstantGenExpansion e);

// CONSTANT_GENERATION IOTA rows only: which affine/metadata family the row
// computes, decoded from the row rather than the op's name (ADR-0141
// Sec.1). range's sequence, shape_of's shape-as-data and
// min_max_datatype's dtype limit are structurally distinct value sources
// (not a classification a single generic flag can express), so each gets
// its own tag instead of reusing ConstantGenExpansion::IOTA alone.
enum class ConstantGenIotaKind : uint8_t {
  ARITHMETIC_SEQUENCE = 0,  // range: value = start + step * destination coordinate
  SHAPE_OF,                 // shape_of: value = the source tensor's shape, read as data
  DTYPE_LIMIT,               // min_max_datatype: value = the declared dtype's numeric limit
  // Linspace (legacy random opNum 4, ops/random_ops.h -- deterministic
  // despite living in the LEGACY_RANDOM family and taking a RandomGenerator*
  // argument; the native op() never reads it). value = from + idx*step when
  // step != 0, else the host-matching lerp from + s*(to-from), s = idx /
  // (length-1), computed with the same host-exact rounding (FMA residual
  // correction) the Vulkan lane already applies. A MAP-over-POSITION row,
  // never RNG: no Philox draw, no ConstantGenRngKind value.
  //
  // Reused (per ADR-0141, OpenVINO constant-generation parity) for the
  // modern lin_space CUSTOM_OP (ops/declarable/generic/tensor/lin_space.cpp),
  // a structurally distinct entity from the legacy RandomOp this tag was
  // first written for. Modern lin_space's own exact per-element formula is
  // NDArray::linspace(start, step)'s: value = static_cast<T>(start +
  // step * e), start/step/the multiply/the add all done in double, cast to
  // storage type T once at the end -- no FMA-blocking, no lerp-with-residual-
  // correction. ConstantGenerationContract.h's LinspaceContract documents
  // this formula for its own consumers; this tag's comment keeps describing
  // the legacy op it was named for, since both are still "evaluate a
  // destination-coordinate-indexed affine/lerp sequence" and the per-kind
  // math lives in each contract, never in this shared tag.
  LINSPACE_LERP,
  // onehot: value = onValue if the destination's depth-axis coordinate
  // equals the source index read at the same position (every other
  // coordinate held fixed), else offValue. A per-element comparison against
  // a resolved index source -- never a pure affine sequence of the
  // destination coordinate alone, unlike ARITHMETIC_SEQUENCE.
  ONE_HOT,
  // eye: value = 1 if the destination's last two coordinates (row, col) are
  // equal, else 0, broadcast identically across any leading batch
  // coordinates. Output storage is any float, integer or BOOL type (native's
  // own DECLARE_TYPES); see EyeContract for the row/col/batch-dim resolution.
  EYE,
  // sequence_mask: value = (the destination's last-axis coordinate) compared
  // against (the resolved length read at every other coordinate), signed or
  // unsigned per the lengths operand's own signedness -- never both operands
  // promoted to a single wider comparison type. See SequenceMaskContract for
  // why the comparison must stay inside a 32-bit carrier.
  SEQUENCE_MASK,
  // rank: value = the source tensor's rank. A single scalar, not indexed by
  // any destination coordinate -- shape metadata, not a per-element map.
  RANK_OF,
  // size: value = the source tensor's total element count. A single scalar.
  SIZE_OF,
  // size_at: value = the source tensor's extent along one resolved
  // dimension (native resolves a negative dim via dim += rank first). A
  // single scalar.
  SIZE_AT_OF,
  // broadcast_dynamic_shape: value = the broadcast of two shape vectors read
  // as data -- select(x == 1, y, x) over x and y right-aligned to the output
  // with every missing leading extent read as 1. See BroadcastShapeContract
  // for the value-level admission native's own broadcast check imposes.
  BROADCAST_SHAPE,
  // evaluate_reduction_shape: value = the resolved reduce-shape vector for a
  // source shape read as data (input 0) reduced along an axis vector also
  // read as data (input 1), per keepDims/oldFormat. Sibling of
  // BROADCAST_SHAPE (two value-level operands, not a single tensor's own
  // shape like SHAPE_OF): the row is admitted only when both operands are
  // plan constants, the same HOST_READBACK requirement BROADCAST_SHAPE
  // imposes. See ReductionShapeContract -- the describer resolves the value
  // once via ShapeUtils::evalReduceShapeInfo, never a reimplementation of
  // that algorithm at the lane level.
  REDUCTION_SHAPE,
  // Sentinel returned by metaConstantGenIotaKind() when a slot resolves to no
  // KernelSpec row, or to a row whose constantGenExpansion isn't IOTA. Never a
  // real family: every caller MUST decline-to-native (let the op's own native
  // kernel run) rather than silently treat this as ARITHMETIC_SEQUENCE.
  UNRESOLVED
};

const char* constantGenIotaKindName(ConstantGenIotaKind k);

// CONSTANT_GENERATION RNG rows only: which distribution a row draws, decoded
// from the row rather than the op's name (ADR-0126, ADR-0141 RNG contract) --
// the same opName-gating problem ConstantGenIotaKind already solves for IOTA.
// Every kind here is a position-keyed draw built from the single
// kernelspec::RandomGenerationContract (RandomGenerationContract.h, which also
// now holds the Philox4x32-10 mixing network itself -- the formerly
// separate RngPhiloxBuilder.h/.cpp split was folded into this one file;
// there is no second RNG abstraction). Phase A (INTEGRAL compute) builds the row's Philox
// word(s) from ExprOp::POSITION_WORD (buildPhiloxBlockAtOwnPosition) or a
// runtime-computed Word64 offset (buildOffsetDraw, for every paired/redraw/
// trial/attempt counter -- these are lane-computed runtime values, never
// C++ host constants); the lane bridges the raw word to FLOAT/DOUBLE with its
// own native value-converting integer->float cast (never a bitcast -- see
// RandomGenerationContract.h's relativeT bit-trick-vs-composition note), then
// Phase B (FLOAT/DOUBLE compute) finishes the distribution's own math via the
// matching buildXxxFromRelative/buildXxxPair/buildXxxAttempt helper. UNIFORM /
// BERNOULLI / EXPONENTIAL / DROPOUT / ALPHA_DROPOUT / BINOMIAL are a single
// base draw (BINOMIAL's trial loop reduces many single draws, one per trial);
// GAUSSIAN / LOG_NORMAL pair two elements (e, e+middle) per native's
// SpecialRandomOp middle convention; TRUNCATED_NORMAL additionally
// bounded-redraws (native's kMaxRedraws == 32, special_random_ops.h) when the
// paired draw lands outside mean +/- 2*stddev; POISSON / GAMMA are bounded
// attempt loops (random_ops.h's CounterSampling, kPoissonKnuthDraws == 64,
// kPoissonPtrsAttempts == 32, kGammaAttempts == 16). Every bounded loop's
// CONTROL FLOW (the loop itself, its exit test, its carried state) is driven
// by the calling lane's own native loop construct, never by the Contract --
// ExprGraph has no loop/branch primitive, so only each iteration's counter
// arithmetic and value/accept-test expression are shared here.
enum class ConstantGenRngKind : uint8_t {
  UNIFORM = 0,
  GAUSSIAN,
  BERNOULLI,
  EXPONENTIAL,
  LOG_NORMAL,
  BINOMIAL,
  TRUNCATED_NORMAL,
  POISSON,
  GAMMA,
  ALPHA_DROPOUT,
  DROPOUT,
  // ProbablisticMerge (legacy random opNum 3, ops/random_ops.h): a per-element
  // select between x and y driven by one relativeT<T>(idx) draw compared
  // against a threshold tArg. One base draw, no pairing/attempt loop, same
  // counter convention as UNIFORM/BERNOULLI.
  PROBABLISTIC_MERGE,
  // Choice (legacy random opNum 5, ops/special_random_ops.h): a CDF search
  // over a probability array y, selecting the first element of x whose
  // cumulative probability reaches one relativeT<T>(e) draw (or the last
  // element, unconditionally). The search loop itself is native-loop
  // scaffolding the calling lane owns; only the per-iteration accept test is
  // a Contract builder (buildChoiceAccept).
  CHOICE,
  // Shared index permutation program, PermutationTemplates.h (ADR-0126).
  PERMUTATION,
  // Sentinel returned by metaConstantGenRngKind() when a slot resolves to no
  // KernelSpec row, or to a row whose constantGenExpansion isn't RNG. Never a
  // real distribution: every caller MUST decline-to-native (let the op's own
  // native kernel run) rather than silently treat this as UNIFORM.
  UNRESOLVED
};

const char* constantGenRngKindName(ConstantGenRngKind k);

// ADR-0141 sample data: a value a row's reference and parity samples must hold in a floating
// operand so the row's math is evaluated across a clamp, a pole or a rounding boundary it has
// (sd_exp's [-88, 88] clamp, a subnormal arm, a domain end), instead of left to a draw that never
// reaches it. A value that depends on the storage lattice is named rather than spelled, so one
// declaration serves every dtype it lists:
//   VALUE               `value` itself, NaN and the infinities included; exact in the storage type.
//   SMALLEST_SUBNORMAL  the storage type's smallest subnormal, signed as `value` (+1 or -1).
//   SMALLEST_NORMAL     the storage type's smallest normal, signed as `value` (+1 or -1).
//   NEXT_UP / NEXT_DOWN the storage neighbour above / below `value`, a finite value exact in the
//                       storage type.
enum class OperandEdgeKind : uint8_t { VALUE = 0, SMALLEST_SUBNORMAL, SMALLEST_NORMAL, NEXT_UP, NEXT_DOWN };

struct OperandEdge {
  OperandEdgeKind kind = OperandEdgeKind::VALUE;
  double value = 0.0;
};

inline OperandEdge edgeAt(double value) { return {OperandEdgeKind::VALUE, value}; }
inline OperandEdge edgeNextUp(double value) { return {OperandEdgeKind::NEXT_UP, value}; }
inline OperandEdge edgeNextDown(double value) { return {OperandEdgeKind::NEXT_DOWN, value}; }
inline OperandEdge edgeSmallestSubnormal(double sign) { return {OperandEdgeKind::SMALLEST_SUBNORMAL, sign}; }
inline OperandEdge edgeSmallestNormal(double sign) { return {OperandEdgeKind::SMALLEST_NORMAL, sign}; }

// One declared edge list. `operand` is an input ordinal, or -1 for every floating runtime operand
// of the row that holds no declared sampleInputValues (an explicit ordinal's list wins over the -1
// list at that operand, and is the only list that overlays declared values). `dtypes` are the
// operand storage types the list applies at, every one floating. Element j of an operand holds
// values[(j + phase) % values.size()], where phase is 11 * ordinal for a -1 list (so two operands
// sharing one list do not pair the same edges) and 0 for an explicit ordinal; a harness that sweeps
// several iterations adds 7 * iteration.
struct OperandEdges {
  int operand = -1;
  std::vector<DataType> dtypes;
  std::vector<OperandEdge> values;
};

// The values input `operand` may be sampled at: native's own domain REQUIRE for it (betainc's
// 0 <= x <= 1, zeta's x > 1). An operand whose declared sampleInputValues an explicit edge list
// overlays must declare one, and validate() holds every declared value and every edge inside it,
// each compared in every storage type the operand takes (bounds and values rounded to that storage):
// a value outside fails registration by name and is never clamped. An infinite bound is unbounded.
struct OperandDomain {
  int operand = -1;
  double lower = 0.0;
  double upper = 0.0;
  bool lowerInclusive = true;
  bool upperInclusive = true;
};

// Part of input `operand`'s sample equal to input `of`'s: unit u of `operand` with u % period == phase takes `of`'s
// value plus `offset`, stored at `operand`'s own type (a cast, as every sample fill), after every other fill of the
// sample, at every storage type the row is swept at. A unit is one element, or with `wholeSlices` one slice along axis
// 0. Element k of a unit reads: element 0 of `of` when `of` is FIRST_ELEMENT-aligned (the one value its kernel
// reads); else the same element of `of` when it holds as many elements as `operand`; else, for a whole-slice
// relation, element k of `of` when it holds one slice's elements. Any other length is refused by name, never
// broadcast or wrapped. A comparison's sample drawn independently for x and y holds no equal pair, so its output is
// one constant; this is the declared pair that reaches the equal branch (offset 0) and the near-equal one.
struct SampleOperandRelation {
  int operand = -1;
  int of = -1;
  int period = 0;
  int phase = 0;
  double offset = 0.0;
  bool wholeSlices = false;
};

// `edge` at `storage`, a value exact in that type. Throws std::invalid_argument when `storage` is not
// floating, a VALUE or NEXT_* anchor is not exact in it, or a NEXT_UP / NEXT_DOWN passes the largest
// finite value of a type without infinity.
double resolveOperandEdge(const OperandEdge& edge, DataType storage);

// The edges a shared transcendental composition is swept over (Vulkan W2): both zeros, the smallest
// subnormals and normals, +-1 and +-88 with their storage neighbours, both sides of the sd_exp /
// sd_expm1 clamp, the infinities, NaN, +-0.5, +-2 and +-2^28, +-2^-28.
const std::vector<OperandEdge>& transcendentalCompositionEdges();

// RESHAPE rows (LayoutExpansion::RESHAPE without layoutFlattenOrder or layoutRawBytes) only: where the op's own body
// reads the order it traverses both operands in (helpers::writeReshapedElements), decoded by the op's own argument
// parse (helpers/ReshapeOrder.h). The op's fixed calling convention, declared once on its row like
// resizeMethodIArgIndex -- LayoutContract never infers it from op traits or by scanning argument values (ADR-0200
// Phase 0).
//   C_ORDER                 logical C whatever the arguments (squeeze, expand_dims, flatten_2d, vlm_image_embed).
//   RESHAPE_ARGUMENTS       reshape.cpp: a leading -99/-102 among the integer arguments; with a shape input, the
//                           negated first integer argument, or else the shape input's leading value when it holds
//                           one value more than the output's rank (helpers::reshapeTraversalOrder).
//   RESHAPE_NO_COPY_MARKER  reshape_no_copy.cpp: the last integer argument, or the only one beside a shape input;
//                           C without one (helpers::reshapeNoCopyTraversalOrder).
//   TEMPLATE_INPUT_ORDER    reshape_as.cpp: the shape template's (input 1's) own order.
enum class LayoutOrderSource : uint8_t { C_ORDER = 0, RESHAPE_ARGUMENTS, RESHAPE_NO_COPY_MARKER, TEMPLATE_INPUT_ORDER };

struct KernelSpec {
  std::string name;
  // Spellings a slot or eager caller can carry: a DECLARE_SYN of a canonical
  // op (ClipByValue), or the Java opName of a legacy op the row covers (gelu).
  // add() rejects an alias that names a different registered operation.
  std::vector<std::string> aliases;
  KernelIdentityKind identity = KernelIdentityKind::CANONICAL;
  // Native source of a NATIVE_FUSED spec's equation (required there); optional
  // provenance for the other identities.
  std::string sourceAuthority;
  LongType descriptorHash = 0;       // canonical registered op only; zero for explicit legacy specs
  int legacyFamily = graph::LEGACY_NOT_SET;  // LegacyOpTypeCodes.h, NOT generated OpType
  int legacyOpNum = -1;
  KernelCategory category = KernelCategory::UNARY_ELEMENTWISE;
  uint64_t traits = 0;  // expected OP_TRAIT_* subset; op-local descriptor is authoritative
  // v1 consumer mask (StableHLO admission). Unchanged by the typed signatures,
  // which must describe every dtype in it once any signature is declared.
  uint32_t dtypes = KDT_F32;
  std::vector<KernelTypeSignature> signatures;
  int numInputs = 1;
  std::vector<ScalarParamSpec> scalars;
  ExprGraph body;  // elementwise/comparison/ternary/identity body
  bool hasBody = false;
  // One rule per input; empty means every input is TRAILING.
  std::vector<KernelOperandAlignment> alignments;
  // How the native op reads each GATHERED_FLAT operand (KernelOperandRead): its own buffer, or its logical C-order
  // stream. One entry per input, a non-flat input's left at the default; empty means every operand's own buffer.
  // alignKernelExprOperands holds the operand's layout to the read this names, so a row whose native op addresses an
  // operand through its strides declares that here instead of the placement rule naming an op.
  std::vector<KernelOperandRead> operandReads;
  // One entry per body output, output 0 first; empty means the body has one
  // output over the index space.
  std::vector<KernelOutputSpec> outputs;
  // -1: output 0 is the MAP domain (the original contract). Otherwise the
  // specified tensor input supplies the domain; every output, including 0,
  // may reduce it to its likeInput's shape. Broadcast backprops use gradO.
  int indexSpaceInput = -1;
  ReductionTripleSpec reduction;
  // REDUCTION rows only: the arg convention, and the expansion of a row with
  // no triple.
  ReduceArgSpec reduceArgs;
  // REDUCTION rows only, multi-output case: names of the member REDUCTION
  // rows that produce each output, in output order (e.g. moments ->
  // {"reduce_mean", "reduce_variance"}). Members resolve lazily by name
  // through the registry. A row with this set has no triple/expansion/body
  // of its own; this row's OWN reduceArgs governs axes/keepDims decode for
  // every output, while each output's value/program/accumulator/dtype comes
  // from its own member row. See kernelspec/ReduceContract.h
  // (describeReduceOutputContract, reduceOutputCount).
  std::vector<std::string> reduceOutputRows;
  // REDUCTION rows only, alternative to the plain triple/reduceArgs.expansion
  // above: a row-authored per-element loss program (LossReductionAuthoredSpec,
  // LossReductionContract.h) for the native ops/declarable/generic/loss/
  // family (mean_sqerr_loss/_grad and the rest of the loss-reduction
  // survey). present() == false for every other REDUCTION row.
  LossReductionAuthoredSpec lossReductionAuthored;
  // SCAN rows only: the monoid this row folds and which operand it folds.
  // The resolved axes/exclusive/reverse are decoded per slot by
  // kernelspec/ScanContract.h.
  ScanArgSpec scanArgs;
  // NORMALIZATION rows only: the expansion that states the op's math.
  NormExpansion normExpansion = NormExpansion::NONE;
  // NORMALIZATION rows only, alternative to normExpansion above: a row-
  // authored NormProgram (NormAuthoredSpec, NormContract.h) for a
  // backward/variant op that is not one of the closed NormExpansion kinds.
  // present() == false for every row described by normExpansion instead.
  NormAuthoredSpec normAuthored;
  // NORMALIZATION rows only: how the op's own native code (not the plan-
  // compile NormExpansion/NormAuthoredSpec decode above) reads its axes,
  // parameters and epsilon -- the eager/vendor-helper convention
  // describeEagerNormArguments resolves per call (NormArgConvention.h's own
  // comments name every op each value covers). NONE for every other row.
  NormArgConvention normArgConvention = NormArgConvention::NONE;
  // The rule argumentVariadicArity (DerivedDelegationHelper.cpp) uses to
  // resolve this row's real output count from a given eager call, for rows
  // whose declared output count is input-dependent. NONE (every other row):
  // the declared count is always correct.
  VariadicArityRule variadicArityRule = VariadicArityRule::NONE;
  // REDUCTION and NORMALIZATION rows: the block the op's reductions fold in,
  // shared with its native kernels (ReduceBlock.h).
  ReduceBlockSpec reduceBlock;
  // MATMUL rows only: the program the row contracts with (a plain GEMM,
  // rms_norm_linear, fused_gemm_swiglu); NONE when it states none.
  MatmulExpansion matmulExpansion = MatmulExpansion::NONE;
  MatmulArgSpec matmulArgs;
  bool stochasticBiasSum = false;
  ExprGraph argumentBody;  // available only after the shared argument contract resolves
  // FUSED_LLM rows only (swiglu/geglu/reglu, llm_composed_ops.cpp gluImpl): the
  // row reads its one tensor input as the two halves of its last axis. Over the
  // output's index space (the input's shape with that extent halved), INPUT(0)
  // is the input at the output's own coordinate and INPUT(1) the input at that
  // coordinate shifted by the half extent along the last axis; the graph's
  // value is stored there. Empty for every other row.
  ExprGraph lastAxisHalves;
  ExprGraph matmulEpilogue;  // INPUT(0): contraction, INPUT(1): bias
  AttentionArgSpec attentionArgs;
  RotaryArgSpec rotaryArgs;
  ExprGraph rotationElement, rotationAngle;
  // ATTENTION rows only (apply_alibi, llm_ops.cpp): the value stored at every
  // element of the row's one score tensor (positionBiasProgram,
  // RotationContract.h). INPUT(0) is the score there, INPUT(1) the head whose
  // slope applies, INPUT(2) |query - key| and SCALAR(0) the head count. Empty
  // for every other row.
  ExprGraph positionBias;
  // MATMUL rows only (ADR-0141 Sec 1): true for einsum only.
  // Unlike every matmulExpansion value, einsum has no ROW-fixed GEMM shape --
  // helpers::einsum's three branches (1-operand trace/diagonal/reduce,
  // 2-operand contraction, N>2 pairwise chain) differ per the equation each
  // SLOT carries, decoded by kernelspec::describeEinsumContract
  // (EinsumContract.h) from the slot's own sArgs[0], the same source
  // helpers/impl/einsum.cpp reads. describeMatmulContract consults this flag
  // before matmulProgramOf's ordinary matmulExpansion switch (which would
  // otherwise unconditionally decline a NONE-expansion row): only the exact
  // two-operand, no-physical-permute case (einsumTwoInputs' own
  // identityA/identityB check) reduces to the one-GEMM shape this contract
  // models and is admitted; every other arity/equation shape keeps declining
  // through the contract's own per-slot reason, never silently as "NONE".
  bool einsumContraction = false;
  // MATMUL rows only (matmulBpScatterUpdate, ADR-0141 M4): true for
  // matmul_bp only. Unlike every matmulExpansion value, matmul_bp's row
  // contracts with TWO independent forward GEMMs (dLdx, dLdy), not one
  // MatmulProgram -- so it is NOT expressed through matmulExpansion/
  // matmulProgramOf at all (matmulExpansion stays NONE, and
  // KernelTemplates.h's generic MATMUL consumer keeps declining this row
  // exactly as before this flag existed: it must never be made to believe
  // a 3-input/2-output row is one emittable GEMM). kernelspec::
  // describeMatmulBackwardSlots (MatmulContract.h) consults this flag
  // before binding the two synthetic forward-GEMM slots matmul_bp's own
  // iArgs/tArgs ABI decodes to -- the shared, row-derived gate every lane's
  // admission must use instead of matching matmul_bp by name or arity.
  bool matmulBackwardPair = false;
  // MATMUL rows only (xw_plus_b_bp, ADR-0159 Sec 3c / central-noprogram-multigemm-r3):
  // true for xw_plus_b_bp only. Its three gradients are two independent
  // forward GEMMs (dLdx, dLdw) plus one REDUCE_SUM (dLdb), not one
  // MatmulProgram -- so, exactly like matmulBackwardPair above, it is NOT
  // expressed through matmulExpansion/matmulProgramOf (matmulExpansion stays
  // NONE). kernelspec::describeMatmulComposedReduceProgram (MatmulContract.h)
  // consults this flag before binding the two synthetic forward-GEMM slots
  // and the one synthetic reduce_sum slot xw_plus_b_bp's own iArgs ABI
  // decodes to. RowDispatch::matmulParts then holds two MATMUL-kind parts
  // and one REDUCE-kind part, each admitted/emitted through the lane's own
  // ordinary single-GEMM / single-REDUCE consumer exactly as matmul_bp's
  // parts already are -- RowDispatchTemplates.h's matmulPartOf and
  // RowDispatchStages.cpp's matmulParts loop are kind-agnostic per part, so
  // no lane-specific code is needed. A lowering lane compiles this
  // CONTRACT/1 + REDUCE/1 decomposition once into a frozen plan (ADR-0139)
  // and replays it; vendor delegation has no row for it (xw_plus_b_bp is
  // two GEMMs and a reduction, not one vendor op).
  bool matmulComposedReducePair = false;
  // MATMUL rows only (ADR-0156 composite-row-program, v3): non-null for a
  // row whose staged lowering is a declarative RowGraph of named ROW CALLS
  // instead of a hand-written RowDispatchSelect.cpp `describe*` function --
  // lora_matmul, lora_matmul_bp, loha_matmul, loha_matmul_bp as of this
  // round (impl/RowGraph.cpp). RowDispatchSelect.cpp's dispatch calls
  // kernelspec::describeRowGraph(d, plan.slot().args, row, *row->composite)
  // for any row with this set, before any name-matched `describe*` branch --
  // the ONE generic materializer every RowGraph row shares, never a
  // per-row describer. NULL (default) for every row still on its own
  // `describe*` function, exactly like matmulBackwardPair/
  // matmulComposedReducePair above gate their own distinct mechanisms.
  const RowGraph* composite = nullptr;
  // ADR-0156 Decision 1 (predicate-selected composite): additional RowGraphs
  // for a branch of this row's own native op that `composite` above cannot
  // describe at all -- matmul_bp_bp's eps->isScalar()&&x/y->isVector()
  // branch is rank-1/rank-0 (x/y/gradDldx/gradDldy vectors, eps a true
  // scalar) while kMatmulBpBpGraph is rank-2 uniform, so the two graphs'
  // own `rank`/`inputRanks` are already mutually exclusive for every real
  // shape combination the row ever admits -- no separate predicate
  // function is needed: describeRowGraph's own rank-admission check (ADR-
  // 0156 v3, extended for foldLeadingRank) is every candidate's own
  // predicate. RowDispatchSelect.cpp's selectCompositeGraph tries
  // `composite` first, then each of these in declared order, keeping the
  // first that does not decline. Empty (default) for every row with at
  // most one composite RowGraph. Every entry must carry its own
  // RowGraph::sampleInputShapes (KernelSpec::validate() enforces this): it
  // is admitted at a DIFFERENT real-input rank/shape than this row's own
  // sampleInputShapes (which drive `composite`), so it needs its own sample
  // geometry for KernelSpecConsistency.cpp's crossCheckRowGraphs and the
  // reference harness's REFERENCE_GRAPH probe to dynamically check it at
  // all (rowGraphCandidates/rowGraphSampleRow, RowGraph.h).
  std::vector<const RowGraph*> compositeAlternatives;
  // FUSED_LLM rows only: the sequential recurrent-scan program the row
  // contracts with (mamba2_ssm, gated_delta_rule); NONE for every other
  // FUSED_LLM row.
  RecurrentScanExpansion recurrentScanExpansion = RecurrentScanExpansion::NONE;
  // FUSED_LLM rows only: the dense per-step GEMM recurrence the row contracts
  // with (lstmLayer, gru, sru, static_rnn / dynamic_rnn --
  // DenseRecurrenceContract.h); NONE for every other FUSED_LLM row, including
  // every RecurrentScanExpansion row above.
  DenseRecurrenceExpansion denseRecurrenceExpansion = DenseRecurrenceExpansion::NONE;
  // LINEAR_SOLVE rows only: the dense linear-algebra op the row states (lu, cholesky, qr, svd,
  // solve, matrix_inverse, matrix_determinant, log_matrix_determinant), decoded per slot by
  // describeLinalgContract (LinalgContract.h) into the LINALG/1 delegation region (ADR-0159
  // Section 3p); NONE for every other row, triangular_solve included. No central lane emits it.
  LinalgOpKind linalgOp = LinalgOpKind::NONE;
  // REDUCTION rows only: the CTC op the row states (ctc_loss, ctc_loss_grad), decoded per slot by
  // describeCtcContract (CtcContract.h) into the one CtcContract that both the central forward-backward lattice
  // program (CtcLatticeTemplates.h, run by every lane that carries a region) and a vendor's CTC/1 mapping read; NONE
  // for every other row.
  CtcOpKind ctcOp = CtcOpKind::NONE;
  // DATA_MOVEMENT rows only: the spatial-transformer op the row states (affine_grid, grid_sample), decoded per slot
  // by describeSpatialTransformerContract (RecurrentLayerContract.h) into the SPATIAL_TRANSFORM/1 delegation region
  // (ADR-0159); NONE for every other row. No central lane emits it.
  SpatialTransformerKind spatialTransformOp = SpatialTransformerKind::NONE;
  // static_rnn / dynamic_rnn rows only: which Elman-cell op the row states,
  // decoded by decodeElmanRnnContract/describeElmanRnn (RecurrentLayerContract.h
  // / DenseRecurrenceContract.cpp) instead of comparing the row's own name.
  // STATIC_RNN (its default) for every other row.
  ElmanRnnKind elmanRnnKind = ElmanRnnKind::STATIC_RNN;
  // FUSED_LLM rows only: the optimizer-updater transition the row contracts
  // with (OptimizerUpdaterContract.h: arity, scalar hyperparameter count,
  // iteration flag, role-matched aliasing); NONE for every other row,
  // including every other FUSED_LLM row.
  OptimizerUpdaterKind updaterKind = OptimizerUpdaterKind::NONE;
  // DATA_MOVEMENT rows only: the token-sampler program the row contracts
  // with (TokenSamplerContract.h); NONE for every other DATA_MOVEMENT row.
  TokenSamplerExpansion tokenSamplerExpansion = TokenSamplerExpansion::NONE;
  // DATA_MOVEMENT rows only: the KV-cache family program the row contracts
  // with (position templates or the paged append family); NONE otherwise.
  KvCacheExpansion kvCacheExpansion = KvCacheExpansion::NONE;
  // kv_scatter_dynamic only: this row runs KvCacheStageHooks.h's
  // RowProgramKind::KV_SCATTER_DYNAMIC family (admitKvScatterDynamic);
  // false for every other row.
  bool kvScatterDynamic = false;
  // vision_embedding_merge only: this row runs
  // VisionEmbeddingMergeStageHooks.h's RowProgramKind::VISION_EMBEDDING_MERGE
  // family; false for every other row.
  bool visionEmbeddingMerge = false;
  // DATA_MOVEMENT rows only: the image-resize window program the row runs
  // (ResizeTemplates.h); NONE for every other DATA_MOVEMENT row.
  ResizeExpansion resizeExpansion = ResizeExpansion::NONE;
  // DATA_MOVEMENT rows only: the block-rearrangement program the row runs
  // (RowDispatchSelect.cpp); NONE for every other DATA_MOVEMENT row.
  BlockRearrangeExpansion blockRearrangeExpansion = BlockRearrangeExpansion::NONE;
  // DATA_MOVEMENT rows only: the color-space conversion program the row runs
  // (RowDispatchSelect.cpp); NONE for every other DATA_MOVEMENT row.
  ColorSpaceExpansion colorSpaceExpansion = ColorSpaceExpansion::NONE;
  // DATA_MOVEMENT rows only: a variadic N:N independent passthrough
  // (identity_n: output k = input k unchanged, each pair's own dtype/shape,
  // never a shared fold result -- KernelSpec::variadicFold's combine(acc,
  // input(i)) is single-output and does not fit this). RowDispatchSelect.cpp
  // resolves the real call's wired arity into a dynamic per-call N-input/
  // N-output body the same way it resolves blockRearrangeExpansion/
  // colorSpaceExpansion. False for every other row.
  bool variadicPassthrough = false;
  // Paired payloads and an encoded TAD-slot move plan; snapshots precede all writes.
  bool tadSlotMoves = false;
  // DATA_MOVEMENT rows only: crop_and_resize's data-dependent box-coordinate
  // gather (box/box-index operands read through INPUT_GATHER, never baked --
  // only the crop size, a VALUE_DEPENDENT_SHAPE tensor like the block-
  // rearrange family's block_shape/crop, is baked). False for every other
  // row.
  bool cropAndResize = false;
  // DATA_MOVEMENT rows only: >= 0 names the iArg ordinal resize_images /
  // image_resize read their ImageResizeMethods value from at describe time
  // (resize_images.cpp:59 reads I_ARG(2); image_resize.cpp:58 reads
  // INT_ARG(0) -- each op's own fixed calling convention, declared once here
  // exactly like ScalarParamSpec::tArgIndex, never switched on by row name).
  // describeWindowInvocation (WindowInvocation.h) reads this field to pick
  // ResizeProgram::kind per call instead of the static resizeExpansion every
  // other resize row uses; a method this doesn't map to BILINEAR/NEAREST/
  // BICUBIC (native's AREA, GAUSSIAN, LANCZOS3/5, MITCHELLCUBIC) resolves to
  // ResizeProgramKind::NONE, which already declines through
  // ResizeProgram::rejection()'s "row has no resize program". -1 (default):
  // use the static resizeExpansion field instead. Mutually exclusive with
  // resizeExpansion != NONE (validate()); never set on resize_bilinear/
  // resize_nearest/resize_bicubic, whose method is fixed by the op itself.
  int resizeMethodIArgIndex = -1;
  // With resizeMethodIArgIndex >= 0 only: the op's argument contract and
  // method routing (ResizeArgConvention); RESIZE_IMAGES by default.
  ResizeArgConvention resizeArgConvention = ResizeArgConvention::RESIZE_IMAGES;
  // SHAPE_MANIPULATION and DATA_MOVEMENT rows only: the coordinate remap or
  // multi-operand selection a row applies.
  LayoutExpansion layoutExpansion = LayoutExpansion::NONE;
  LayoutSliceArgs layoutSliceArgs = LayoutSliceArgs::BEGIN_SIZE;
  // A slice gradient (slice_bp, strided_slice_bp): the row zeroes an x-shaped output and places its data input
  // (dL/dz, input 1) into the window its layoutSliceArgs controls select. It is described as the slice-window MAP
  // (RowDispatchSelect.cpp restateSliceWindow), whose window values are SCALAR_INTEGRAL runtime slots resolved through
  // the native op's own resolution (resolveSliceWindowCall), never as the LAYOUT forward gather.
  bool sliceWindowScatter = false;
  bool layoutRawBytes = false, layoutReinterpret = false;
  int layoutDataInput = 0;
  bool layoutUpperTriangle = false, layoutWindowUnpartition = false;
  // RESHAPE rows only: every input is a data operand, concatenated in input
  // order into the output vector, each traversed in IArg 0's order ('f' =
  // Fortran, anything else C) -- flatten.cpp / helpers::flatten.
  bool layoutFlattenOrder = false;
  // A single condition produces one compacted coordinate vector per axis.
  bool coordinateCompaction = false;
  // Stable data-dependent programs; lanes consume the contract, never an op-name recipe.
  enum class CompactionKind : uint8_t {
    NONE,
    WHERE_COORDINATES,
    WHERE_NP,
    UNIQUE,
    UNIQUE_COUNTS,
    LIST_DIFF,
    IN_TOP_K,
    NON_MAX_SUPPRESSION
  };
  CompactionKind compactionKind = CompactionKind::NONE;
  // PAD/MIRROR_PAD rows only (layoutExpansion == PAD): the boundary rule for
  // an out-of-range source coordinate.
  LayoutBoundaryRule layoutBoundary = LayoutBoundaryRule::CONSTANT;
  // DATA_MOVEMENT rows only: AFFINE when this row's own layoutExpansion
  // decodes the source coordinate, INDIRECT when an index operand does (the
  // gather/scatter family owns its own recipe struct; see
  // kernelspec/IndexMovement.h).
  SourceCoordKind sourceCoordKind = SourceCoordKind::AFFINE;
  // DATA_MOVEMENT rows whose sourceCoordKind == INDIRECT only: the fixed
  // per-op structural facts an index operand's row needs (which operand is
  // which, one-axis vs full-coordinate-tuple addressing, duplicate-index
  // fold monoid). kernelspec/IndexMovement.h.
  IndexMovement indexMovement;
  // ORDER rows only: the structural shape of this row's arguments/outputs.
  // kernelspec/OrderContract.h decodes the per-invocation descending/sorted/
  // k and the dims sorted along.
  OrderArgSpec orderArgs;
  // CONSTANT_GENERATION rows only: which value-generation family (fill,
  // affine/compare position, or Philox random stream) the row applies.
  ConstantGenExpansion constantGenExpansion = ConstantGenExpansion::NONE;
  // CONSTANT_GENERATION rows with constantGenExpansion == IOTA only: which
  // affine/metadata family the row computes (range/shape_of/
  // min_max_datatype today). Meaningless otherwise.
  ConstantGenIotaKind constantGenIotaKind = ConstantGenIotaKind::UNRESOLVED;
  // CONSTANT_GENERATION rows with constantGenExpansion == RNG only: which
  // distribution this row draws (randomuniform/random_normal/random_bernoulli/
  // random_exponential today). Meaningless otherwise. See ConstantGenRngKind's
  // own comment for the RandomGenerationContract this is keyed against.
  ConstantGenRngKind constantGenRngKind = ConstantGenRngKind::UNIFORM;
  // CONSTANT_GENERATION rows with constantGenExpansion == FILL and no body
  // (create today) only: true when the declarable op resolves its fill
  // value from its own bArg(0) ("init") convention at invocation time --
  // 0.0 (native nullify()) when init is true, no defined value when init is
  // false, per create.cpp's own IMPL. create never reads a tArg; the one
  // shared kernelspec::describeFillContract every lane reads resolves the
  // value this way. False when the row has no such convention
  // (fill_as: a body-less FILL row with neither this convention nor a
  // lowering recipe -- distinct from create even though both lack a fixed
  // CONST_F body). A FILL row that does carry a body (ones_as, zeros_as)
  // ignores this field; its fixed value lives in the body instead.
  bool constantGenReadsInitBArg0 = false;
  // Input ordinals this row reads as a single element-0 scalar rather than a
  // per-lane broadcast operand (clipbyvalue's dynamic bounds, inputs 1 and 2,
  // when they arrive wired as tensors instead of tArgs). Empty for every row
  // without this convention.
  std::vector<int> scalarBoundInputs;
  // Parallel to scalarBoundInputs: the value a call that binds neither the
  // tensor input nor its tArg takes (axpy's alpha = 1.0, generic/blas/axpy.cpp).
  // NaN = required: the bound must come from a tensor or a tArg (clipbyvalue).
  std::vector<double> scalarBoundInputDefaults;
  // With scalarBoundInputs: an invocation that binds them from tArgs requires
  // those tArgs strictly ascending (clip_by_value.cpp's REQUIRE_TRUE(left <
  // right) in its tArg-bound branch). The tensor-bound form has no such check.
  bool tArgBoundsAscending = false;
  // Parallel to scalarBoundInputs: the body INPUT ordinal (numInputs + k, past
  // the wired arity) holding bound k's COMPARE word, when the body compares
  // against a different value than it returns (clipbyvalue: x > c_hi ? v_hi
  // : x < c_lo ? v_lo : x, clip_bound_words.h). No call wires these: a plan
  // appends them after its wired and tArg-bound inputs -- the bound tensor
  // itself in the tensor form (compare = value), the bound's compare word
  // (a BOUND_WORDS runtime operand) in the tArg form. Empty for every other row.
  std::vector<int> scalarBoundCompareInputs;
  std::string notes;
  // IArg ordinal of this row's seed argument (ADR-0126), or -1 when the
  // row has no seed-IArg convention. native's ops/declarable/helpers/random.h::
  // applySeedArgument is the ONE oracle this field feeds -- see
  // kernelspec::describeRandomSeedArgument / applyRandomSeedArgument
  // (RandomGenerationContract.h), the ONE shared consumer every lane (CPU-MLIR,
  // Triton, Vulkan) calls instead of an op-name switch. Independent of
  // category/constantGenExpansion: fused_bias_dropout_residual (FUSED_LLM) sets
  // this field too, exactly like every CONSTANT_GENERATION/RNG row that takes a
  // seed. token_sample also takes a seed IArg (IArg 1, nn/token_sample.cpp) but
  // is deliberately excluded: its gate is `seed <= 0` (not != 0) and its state
  // comes from tokenSampleContextRoot/resolveTokenSampleSeed
  // (token_sample_semantics.h, already shared correctly across CPU/CUDA/Vulkan),
  // never native's applySeedArgument this field's contract wraps -- leave its
  // row's randomSeedArgument at the -1 default. dropout/alpha_dropout also take a
  // seed IArg (IArg 0, dropout.cpp/alpha_dropout.cpp) but are deliberately
  // excluded too: helpers/cpu/dropout.cpp's dropoutStream() builds a LOCAL
  // RandomGenerator(DROPOUT_ROOT_SEED, seed) for a nonzero seed and never reads
  // or mutates the persistent context generator passed in, the opposite of
  // applySeedArgument's rng.setStates() on that same persistent generator --
  // leave their rows' randomSeedArgument at the -1 default too
  // (RandomGenerationContract.h has the full note).
  int16_t randomSeedArgument = -1;

  // Local-root-seed stream selection. Appended at the END of the struct so every
  // existing row's positional aggregate-init list stays valid (trailing members not listed take
  // these defaults). When randomStreamRootSeed == 0 (default) the row draws from the CONTEXT
  // stream as before. When non-zero, the row's RNG stream is
  // LOCAL_ROOT_SEED(randomStreamRootSeed, randomLocalStreamSeedArgument): for a non-zero seed
  // IArg, every lane must construct a throwaway RandomGenerator(randomStreamRootSeed, seedValue)
  // and leave the persistent context generator fully untouched; for seed == 0 the persistent
  // generator is still read/advanced exactly like the CONTEXT stream. This is deliberately a
  // SEPARATE pair of fields from randomSeedArgument above: randomSeedArgument drives
  // applyRandomSeedArgument's CONTEXT-mutating rng.setStates() oracle, and reusing it for
  // LOCAL_ROOT_SEED rows would reintroduce the exact persistent-generator corruption bug fixed
  // for dropout/alpha_dropout. dropout/alpha_dropout set randomStreamRootSeed to
  // ops::helpers::DROPOUT_ROOT_SEED (3019, dropout.h) and randomLocalStreamSeedArgument to 0
  // (their seed IArg ordinal) -- see RandomGenerationContract.h's describeRandomStreamSource()
  // for the full contract. The central dispatcher resolves it once
  // (RowDispatch::randomStreamSource / randomStateSource); no lane reads these fields.
  int64_t randomStreamRootSeed = 0;
  int16_t randomLocalStreamSeedArgument = -1;

  // ADR-0141 op-coverage "build" metadata. Appended at the END
  // of the struct, same convention as randomStreamRootSeed/
  // randomLocalStreamSeedArgument immediately above, so every existing
  // row's positional aggregate-init list stays valid. Empty for every row
  // that needs neither: this row's own fixed default IArg values (see
  // IArgParamSpec) and fixed-content literal integer-vector input operands
  // (see LiteralIntInputSpec) a harness needs to construct it generically,
  // derived once here instead of re-guessed per caller.
  std::vector<IArgParamSpec> iArgDefaults;
  std::vector<LiteralIntInputSpec> literalIntInputs;

  // CONVOLUTION rows only (coverage-reconcile item R09c): which structural
  // composition the row's native implementation uses, decoded once by
  // kernelspec/ConvolutionContract.h and read by every lane instead of a
  // per-op name switch. NONE for every row outside this category. Appended
  // at the END of the struct, same convention as iArgDefaults/
  // literalIntInputs immediately above, so every existing row's positional
  // aggregate-init list stays valid.
  ConvolutionExpansion convolutionExpansion = ConvolutionExpansion::NONE;
  int convolutionSpatialRank = 0;  // 0: resolve from the tensor rank
  bool convolutionCausal = false;
  int convolutionDataInput = 0;
  bool convolutionKernelFromColumns = false;
  // INPUT(0): the biased sum, in the schedule's accumulator type. The graph is the
  // activation itself: the shared contract applies it exactly when the op's own
  // activation iArg selects it (native: `activation == 1`), so no scalar selects it
  // at run time. The compute width is bound once by the shared contract, so
  // float/double use their native shared math.
  std::function<ExprGraph(int)> convolutionEpilogue;
  // causal_conv1d_with_prefix (convolutionCausal rows only): the row's output 2 is
  // the [W,B,D,K-1] history snapshot after each consumed prefix of the input
  // (helpers/causal_conv1d.h), written only for the slots the actualLen operand
  // covers; its INT64 actualLen operand is required. Decoded once by
  // ConvolutionContract.h (ConvolutionBindings::prefixOutput).
  bool convolutionPrefix = false;
  // ssm_conv (convolutionCausal rows only): native ssm_conv delegates to causal_conv1d with iArgs {0, 0} and discards
  // the carried state, so the row has ONE output (the convolution output, no history output) and its activation and
  // wFormat are fixed at 0 whatever the call carries. Decoded by ConvolutionContract.cpp (ConvolutionBindings::historyOutput).
  bool convolutionCausalAdapter = false;

  // ── Variadic same-position fold (ADR-0141 Sec.1 / structuralStencilVariadic) ──
  // True for a row that folds a variadic (N >= minVariadicInputs) list of
  // same-position inputs into one output via combine(acc, input(i)) with a
  // seed/finish, evaluated in native's order at the call's wired arity (e.g.
  // mergeadd/mergemax/mergeavg/mergemaxindex). numInputs/body/signatures stay
  // at their fixed-arity defaults on the TEMPLATE row; admitKernelExpr resolves
  // (and caches, keyed by (template spec pointer, wired arity, resolved compute
  // DataType)) a concrete fixed-arity KernelSpec from variadicBody/
  // variadicSignatures the first time a given arity is seen, then every
  // downstream consumer (signature matching, alignKernelExprOperands,
  // planKernelExprMap, every lane) sees an ordinary fixed-arity spec with zero
  // further changes. Appended at the END of the struct, same convention as
  // convolutionExpansion/iArgDefaults above, so every existing row's positional
  // aggregate-init list stays valid.
  bool variadicFold = false;
  int32_t minVariadicInputs = 0;
  // One entry per declared signature family (e.g. builtinNativeFloatSignature,
  // builtinIntegerSignature); each is re-invoked at the resolved arity to build
  // that arity's KernelTypeSignature.
  std::vector<std::function<KernelTypeSignature(int32_t)>> variadicSignatures;
  // Builds the fold body for a concrete (arity, computeType): must read exactly
  // `arity` same-position inputs via g.input(0..arity-1) and combine them in
  // native's left-to-right order (see KernelSpecBuilder::variadicFold doc).
  std::function<Expr(ExprGraph&, int32_t, DataType)> variadicBody;

  // ── Axis-offset read marker (ADR-0141 Sec.1 / structuralStencilVariadic) ──
  // True when the body reads at least one input at a coordinate that differs
  // from the output's own position along an axis (ExprGraph::inputShifted,
  // e.g. cross's neighbor-index read). Such a row is still a true per-element
  // MAP (one output element per output coordinate, no axis reduction), but it
  // must NEVER be treated as a same-position chain/in-place-alias member:
  // KernelSpecFusedMembers.cpp's hasKernelExprMapProgram and any other
  // KernelSpec-level consumer must veto on this field independently of
  // category/traits (mirrors OpDescriptor's OP_TRAIT_OFFSET_READ, which is the
  // corresponding veto for consumers — FusionPass.cpp, NativePlanCompiler.cpp —
  // that only hold a NativeSlot/op-local trait mask, never a KernelSpec*).
  bool usesOffsetRead = false;

  // Which logical axis a usesOffsetRead row's ExprGraph::inputShifted calls
  // address, as a possibly-negative axis index resolved the same way numpy
  // and shape::checkDimensions resolve one (-1 == last axis). Every current
  // lane (CPU-MLIR's kspecReadShiftedPosition, Triton's foldShiftedPosition,
  // Vulkan via the same kspecReadShiftedPosition) hardcodes "last axis", so
  // -1 is both the default and, today, the only value any row sets. This
  // field exists so a JIT (NVRTC/PTX) launch-layout builder that coalesces
  // axes generically (JitGraphBackendCommon.cu's jitBuildLaunchLayout) can
  // learn which merged axis to protect from a row, never from an op-name
  // table. Resolve negative values against the row's own output rank before
  // use (axis = rank + offsetReadAxis when offsetReadAxis < 0).
  int32_t offsetReadAxis = -1;

  // -1 (default, every existing row): the body admits a call of any output
  // rank. A non-negative value states the ONE output rank this row's
  // ExprGraph body was authored for -- needed only by a row whose native op
  // is genuinely rank-polymorphic in a way that changes the BODY'S STRUCTURE
  // (not just loop extents): affine_grid's 2D ([N,H,W,2]) and 3D
  // ([N,D,H,W,3]) forms sum a different number of theta terms per output
  // element, so one static ExprGraph cannot describe both. alignKernelExprOperands
  // checks this against the call's real output shape before any input
  // alignment, so a call whose rank the body was not authored for declines
  // with a named reason (falling back to this row's native/delegated path,
  // exactly as before the body existed) instead of silently applying the
  // wrong-rank body. Never set by a row whose body is valid at every rank it
  // can be called at (true of every row before this field was added).
  int32_t requiredOutputRank = -1;

  // Empty (default, every existing row): the body admits any IArg values.
  // Non-empty: each (ordinal, value) pair this row's body assumed fixed
  // because IArgs are never bound into the body as a runtime SCALAR_PARAM
  // (IArgParamSpec's own doc comment: "no row's IArgs are read through a
  // tArgIndex-like runtime override today") -- a structural parameter
  // (grid_sample's interpolation mode changes which weighted-tap formula the
  // body computes; a different padding mode or align_corners changes the
  // index-resolution formula) can only be baked into one fixed body per row,
  // never selected at runtime the way a tensor-bound ScalarParamSpec can be.
  // alignKernelExprOperands checks every pair against the call's real IArgs
  // before any input alignment, so a call with a different value declines
  // with a named reason (falling back to this row's native/delegated path)
  // instead of silently running the wrong formula.
  std::vector<std::pair<int32_t, int64_t>> requiredIArgs;

  // Null (default, every existing row): the row states no extent its operands must hold. Non-null: the extent
  // the row's NATIVE op REQUIREs of an operand, or reads, that no placement rule states because the operand is
  // GATHERED -- read only through INPUT_GATHER at coordinates the body computes, so it may hold any number of
  // elements and a lane reads wherever the body points (ggml_dequantize THROWs a packed buffer shorter than its
  // output's blocks, the quantizers REQUIRE a multiple of 32 elements). The function returns "" when the call's
  // operands satisfy it, otherwise the reason they do not (OperandExtent.h). alignKernelExprOperands evaluates it
  // after requiredOutputRank / requiredIArgs and before any input alignment, so a call that does not satisfy it
  // declines with that reason and native runs it and raises its own error, instead of the lane computing where
  // native raises. A rule mirrors what native REQUIREs or reads, never more: a call native accepts is not declined.
  OperandExtentCheck operandExtent = nullptr;

  // ADR-0141 op-coverage "build" metadata, alongside iArgDefaults/
  // literalIntInputs: the shape of each input operand, by ordinal, that a
  // generic construction of this row uses, for a row whose native contract
  // fixes operand ranks (a convolution's image and kernel, attention's
  // query/key/value). Empty means the generic sample. A literalIntInputs
  // operand keeps its own declared shape.
  std::vector<std::vector<int64_t>> sampleInputShapes;
  // Deterministic runtime-data initializers at the swept operand dtype. These
  // do not mark an input constant or change its production argument contract.
  std::vector<std::vector<double>> sampleInputValues;
  // DArgs bound to the census dtype, rather than silently probing the native
  // default output type when the data operand itself has a fixed dtype.
  int sampleDTypeArgumentCount = 0;
  // The SArgs, by ordinal, that a generic construction of this row passes,
  // for a row whose native contract reads a string argument (einsum's
  // equation, matching its sampleInputShapes). Empty means none.
  std::vector<std::string> sampleStringArgs;
  // The TArgs, by ordinal, that a generic construction of this row passes (a
  // random distribution's bounds, dropout's keep probability). A row with
  // `scalars` seeds its TArgs from their defaults unless it declares these:
  // then the list replaces those defaults, binds every tArg-reading scalar and
  // needs an optional one, whose default is the op's own no-tArg meaning
  // (scale's factor 1; KernelSpec::validate).
  std::vector<double> sampleTArgs;
  // The BArgs, by ordinal, that a generic construction of this row passes,
  // for a row whose native contract reads boolean arguments (lstmLayer's
  // hasBiases..retLastC). Empty means none.
  std::vector<bool> sampleBArgs;
  // The row's integer-overflow contract for an integral output (IntegerOverflow). UNDECLARED for a row
  // that states none; only a row admitting an integer dtype may declare one.
  IntegerOverflow integerOverflow = IntegerOverflow::UNDECLARED;
  // The row's declared ladder divergences (LadderDivergence). Empty for every other row.
  std::vector<LadderDivergence> ladderDivergences;

  // ADR-0141 reference-lane oracle: non-empty only when this row's
  // native helper is KNOWN to disagree with the central program's reference-
  // lane result in its last bit(s), and that disagreement is accepted (the
  // native helper is kept as the SUPPLY/fallback routine regardless, per the
  // user decision that fundamentally-correct native helpers stay even where
  // their last-bit rounding differs from the spec). Must name the concrete
  // cause (e.g. "GCC -ffp-contract=fast FMA in helpers/cpu/x.cpp; spec states
  // unfused"), never a bare "known difference". graph/reference/
  // ReferenceLaneHarness.cpp downgrades this row's REFERENCE_CELL MISMATCH
  // (native vs reference lane) to DIVERGENT_DECLARED and carries the reason
  // into a REFERENCE_CELL_DETAIL line instead of failing
  // KernelSpecCatalogConsistencyTest#referenceLaneAgreesWithNative; an
  // undeclared MISMATCH on this row still fails that test. Empty means the
  // row's native helper is expected bit-exact against the reference lane.
  std::string nativeDivergenceReason;

  // CONVOLUTION/MAX_POOL only (adaptive_maxpool2d_bp_bp): this row carries
  // no static kernel/stride/pad/dilation/isSameMode iArg layout at all --
  // only (outputH, outputW, isNCHW?), per ops/declarable/generic/nn/pooling/
  // adaptive_pooling.cpp. WindowInvocation.h's describeWindowInvocation
  // resolves kernel/stride itself from those plus the data operand's actual
  // runtime H/W (mirroring adaptive_maxpool2d_bp's own formula) before
  // calling describeConvolutionContract, and accepts a second, equally
  // input-shaped operand (the second-order upstream gradient) on this
  // otherwise one-input forward-cardinality expansion. Set via
  // KernelSpecBuilder::convolutionAdaptivePooling(), appended here (not
  // beside convolutionKernelFromColumns above) per this struct's own
  // append-at-the-end convention for positional aggregate-init safety.
  bool convolutionAdaptivePooling = false;

  // CONVOLUTION rows only: the row's NATIVE op reads the isSameMode iArg as a
  // plain boolean (any nonzero value selects SAME: `if (isSameMode)
  // calcPadding...(...)`), and has no CAUSAL mode, so the contract decodes any
  // nonzero value as SAME for it. Every pooling and DECONV_GEMM_COL2IM(_BP) row
  // is boolean natively (ConvolutionContract.cpp's samePaddingFlagIsBool states
  // that by expansion); this field states the same fact for a row the three-way
  // GEMM expansion would otherwise decode VALID/SAME/CAUSAL: deconv3d_tf
  // (deconv3d_tf.cpp:158 tests `if (isSameMode) calcPadding3D(...)`), whose
  // expansion sibling deconv2d_tf is NOT boolean (its native op forwards
  // isSameMode to ConvolutionUtils::conv2dBP, which decodes 1 = SAME and
  // 2 = CAUSAL, convolutions_conv2dBP.cpp:86-98). Appended at the END of the
  // struct, same convention as convolutionAdaptivePooling above, so every
  // existing row's positional aggregate-init list stays valid.
  bool convolutionSameModeIsBool = false;

  // The edge values this row's reference and parity samples hold (OperandEdges above): written
  // over the reference fill as the "<variant>/edges" cell of the reference report and the EDGES
  // value class of the delegation sweep, and reported as COVERAGE_BUILD_SAMPLE_EDGES so a lane
  // parity harness builds the same operand. Empty means the row's samples use the generic data
  // only. Appended at the END of the struct, as convolutionSameModeIsBool above, so every existing
  // positional aggregate-init list stays valid.
  std::vector<OperandEdges> operandEdges;

  // A row with NO declarable op behind it whose outputs no shape function can size: a transient RowGraph
  // composition row (KernelPrimitiveLaneProbe.cpp's ROWGRAPH family, TransientElementwiseRow.h adoptTransientRow).
  // One shape per real output, output 0 first; the sample builder allocates each at the probe dtype
  // (buildNativeSampleCall's no-op branch, buildRowGraphProbeInstance's rule) and rejects the field on a row with a
  // declarable op, whose shape function sizes its outputs. Empty for every registered row. Appended at the END of
  // the struct, as operandEdges above, so every existing positional aggregate-init list stays valid.
  std::vector<std::vector<int64_t>> sampleOutputShapes;
  // The storage type of each sampleOutputShapes entry, by position; an entry beyond the list, or UNKNOWN, is the
  // probe dtype. A transient composition row whose outputs are not at its inputs' dtype (a quantizer's INT8 codes and
  // FLOAT32 scales) states them here. Empty for every registered row, as sampleOutputShapes is.
  std::vector<DataType> sampleOutputTypes;

  // ADR-0194: further extent sets of this row's own call, each one shape per operand ordinal as sampleInputShapes
  // states them -- the same arity, at any rank native's shape function accepts (dot_product_attention_v2's rank-3
  // single-head [B, S, D] beside its rank-4 BSHD sample, the call FlashAttentionHelper::forward3D runs). Each is its
  // own reference cell ("alt<i>", built from alternativeSampleRow below) under the same verdict rules as the row's own
  // sample, and registration (KernelSpecConsistency.cpp's crossCheckAlternativeSamples) names one native's shape
  // function refuses. A second extent set swept on every lane is the witness that a lane's artifact is
  // extent-independent and that its cache identity excludes extents. Empty for a row with one sample. Appended at the
  // END of the struct, as sampleOutputTypes above, so every existing positional aggregate-init list stays valid.
  std::vector<std::vector<std::vector<int64_t>>> alternativeSampleInputShapes;

  // The declared value domain of each operand whose declared sampleInputValues an explicit edge list
  // overlays (OperandDomain above): the VALUES sample holds the declared values, the EDGES sample
  // the edges, and both stay inside it. Appended at the END of the struct, as alternativeSampleInputShapes
  // above, so every existing positional aggregate-init list stays valid.
  std::vector<OperandDomain> operandDomains;

  // ADR-0194 6f: the call arguments of alternativeSampleInputShapes set i, for a set whose optional operands native
  // reads only under an argument (batchnorm's gamma/beta under applyScale/applyOffset, lstmLayer's under its BArgs).
  // alternativeSampleIArgs[i][k] overrides the declared iArgDefaults entry of ordinal k; alternativeSampleBArgs[i]
  // replaces sampleBArgs. A missing or empty entry keeps the row's own. Appended at the END of the struct, as
  // operandDomains above, so every existing positional aggregate-init list stays valid.
  std::vector<std::vector<int64_t>> alternativeSampleIArgs;
  std::vector<std::vector<bool>> alternativeSampleBArgs;

  // RESHAPE rows only: where the op's body reads its traversal order (LayoutOrderSource above). Appended at the END
  // of the struct, as alternativeSampleBArgs above, so every existing positional aggregate-init list stays valid.
  LayoutOrderSource layoutOrderSource = LayoutOrderSource::C_ORDER;

  // ADR-0194 6f: the literal operands and SArgs of alternativeSampleInputShapes set i, for a set whose call moves a
  // literal operand (causal_conv1d's INT64 actualLen follows the optional bias / stateIn the set passes) or whose
  // arguments name its operand count (einsum's equation). A non-empty entry replaces literalIntInputs /
  // sampleStringArgs for that set; a missing or empty entry keeps the row's own. Appended at the END of the struct, as
  // layoutOrderSource above, so every existing positional aggregate-init list stays valid.
  std::vector<std::vector<LiteralIntInputSpec>> alternativeSampleLiterals;
  std::vector<std::vector<std::string>> alternativeSampleSArgs;

  // The declared equal parts of this row's sample operands (SampleOperandRelation above), applied by the native
  // sample builder (buildNativeSampleCall) and, from COVERAGE_BUILD_SAMPLE_RELATION, by every Java builder of the
  // row's sample. Empty for a row whose independently drawn operands already reach every branch. Appended at the END
  // of the struct, as alternativeSampleSArgs above, so every existing positional aggregate-init list stays valid.
  std::vector<SampleOperandRelation> sampleOperandRelations;
  // The TArgs of alternativeSampleInputShapes set i, replacing the row's sample TArgs for that set: a set with no
  // shapes of its own is the row's own call under these TArgs, a second call for a row whose one sample call cannot
  // reach every branch (scalar CompareAndSet selects x or y by y alone). A missing or empty entry keeps the row's own.
  // Appended at the END of the struct, as sampleOperandRelations above.
  std::vector<std::vector<double>> alternativeSampleTArgs;

  // Empty string when valid, otherwise the first problem found.
  std::string validate() const;
};

// `row` at its alternative extent set `alternative` (KernelSpec::alternativeSampleInputShapes): sampleInputShapes
// replaced by that set and no further alternatives, every other field unchanged. The row-keyed sample builders
// (describeRowSample, reference::buildReferenceSampleInstance) then build that call, as rowGraphSampleRow lets them
// build a RowGraph's own sample.
KernelSpec alternativeSampleRow(const KernelSpec& row, size_t alternative);

// The edge values `row` declares for input `operand` at storage `storage`, each resolved
// (resolveOperandEdge), and that list's phase; empty when the row declares none there. An operand
// holding declared sampleInputValues takes only an explicit list of its own, never a -1 list.
std::vector<double> kernelSpecOperandEdgeValues(const KernelSpec& row, int operand, DataType storage, int& phase);

// Where a fused_elementwise_chain member takes one target operand from.
enum class FusedOperandRole : uint8_t {
  CHAIN_VALUE = 0,  // the running chain value, always the member functor's first operand
  SECONDARY,        // the member's secondary input: chain dtype, broadcast into the output
  CLIP_MIN,         // the chain's clipMin bound, rounded to the chain dtype
  CLIP_MAX,         // the chain's clipMax bound, rounded to the chain dtype
  FIXED             // a constant the member fixes; the sign of zero is part of the value
};

const char* fusedOperandRoleName(FusedOperandRole r);

struct FusedOperandBinding {
  FusedOperandRole role = FusedOperandRole::CHAIN_VALUE;
  double value = 0.0;  // FIXED only
};

// One native FUSED code bound to the spec that states its math (ADR-0135 I3).
// The profile records how the chain invokes the target; it is separate from
// the target's own invocation (e.g. RELU6's scalar wrapper takes a real scalar
// input, the FUSED member fixes it to +0).
struct FusedBindingProfile {
  int code = -1;               // FusedElemOp value (fusedElementwiseChain.h)
  std::string member;          // its enumerator, e.g. "FUSED_RELU6"
  std::string target;          // target spec; normalized to the primary name when bound
  std::vector<FusedOperandBinding> inputs;   // one per target input, in input order
  std::vector<FusedOperandBinding> scalars;  // one per target scalar param, in order
  uint32_t storage = 0;        // chain storage dtypes the member runs in
  std::string authority;       // native source of the member's step
  // Other specs whose body is declared equivalent to target's (ADR-0141 Sec.1):
  // a modern declarable row with the same math as a legacy wrapper row, so a
  // name-keyed caller resolving either row's name reaches this same code
  // without a string comparison in the caller. Each entry passes the same
  // structural validateFusedProfile() check as target (with
  // exactInputScalarSplit=false: an extraTarget is never wired by the native
  // fused executor, so its own numInputs/scalars split need not match
  // profile.inputs/profile.scalars -- only the combined operand count) and is
  // normalized to its own primary name when bound. The caller declaring these
  // is responsible for having verified the bodies are actually equivalent --
  // this only checks shape.
  std::vector<std::string> extraTargets;
};

class KernelSpecRegistry {
 public:
  static KernelSpecRegistry& getInstance();

  // Validates and inserts. Returns false (and fills *error when given) on
  // validation failure or duplicate name/alias/hash/legacy key. Explicit legacy
  // specs are checked against their wrapper descriptor, not a diagnostic name.
  // One op has one row: a legacy tuple whose identity hash already resolves
  // through a descriptor alias is rejected, as is an alias that names a
  // different registered operation.
  bool add(const KernelSpec& spec, std::string* error = nullptr);

  // Maps a non-canonical descriptor hash (a plan-owned legacy wrapper's
  // legacyOpIdentityHash) to a registered spec whose op runs the same legacy
  // kernel. Returns false on an unknown spec, an already-mapped hash, or the
  // identity hash of a legacy tuple that already has its own row.
  bool addDescriptorAlias(LongType descriptorHash, const std::string& specName,
                          std::string* error = nullptr);

  // Maps a legacy (family, opNum) tuple that has no row of its own to a
  // registered canonical spec whose op runs the same legacy kernel -- the
  // tuple's sole identity, read back by findLegacy() exactly like an
  // explicit legacy row. Every resolveKernelSpec() caller (eager admission,
  // MLIR-side reconstruction, every backend's lane) reaches a legacy tuple
  // through that one findLegacy() call, so an alias registered here can
  // never resolve differently depending on which caller asks. Returns false
  // on an unknown or non-canonical target spec, or an already-registered
  // tuple (an explicit legacy row and an alias can never share a tuple).
  bool addLegacyAlias(int legacyFamily, int legacyOpNum, const std::string& specName,
                      std::string* error = nullptr);

  // Lookup by primary name or alias; nullptr when absent.
  const KernelSpec* find(const std::string& nameOrAlias) const;
  // Canonical lookup used by runtime emitters. Names are diagnostic/authoring only.
  const KernelSpec* find(LongType descriptorHash) const;
  // Resolves a legacy tuple's own explicit row or its registered alias to a
  // canonical spec (addLegacyAlias) -- the tuple's one identity either way.
  const KernelSpec* findLegacy(int legacyFamily, int legacyOpNum) const;
  // The specific reason findLegacy(legacyFamily, legacyOpNum) returned null:
  // distinguishes an unrecognized family, a family-known-but-opNum-unknown
  // tuple, and a known tuple that simply has no KernelSpec row or alias yet
  // registered. Every admission decline for a legacy slot (StableHLO, and any
  // other lane that wants a precise reason instead of the generic "no row")
  // reads this one function so the wording can never drift lane-to-lane.
  // Empty when legacyFamily == LEGACY_NOT_SET (the slot is not legacy at all)
  // or when findLegacy(legacyFamily, legacyOpNum) actually resolved a row.
  std::string findLegacyRejectionReason(int legacyFamily, int legacyOpNum) const;
  const KernelSpec* findFused(int code) const;
  // Nonnegative codes are opaque keys, not a presumed contiguous enumeration.
  // Resolves the target's primary name or exact alias and checks the operand
  // roles and storage dtypes against it before insertion; never replaces a binding.
  bool bindFusedCode(const FusedBindingProfile& profile, std::string* error = nullptr);
  // Declares another spec whose body is the same math as an already-bound
  // FUSED code's target (ADR-0141 Sec.1) -- e.g. a modern declarable row that
  // registers after the code's legacy-wrapper target was bound, so it could
  // not have been listed in that FusedBindingProfile's extraTargets yet. Runs
  // the same structural check as bindFusedCode and the same name-collision
  // check across every bound code. No-op (returns true) if extraName already
  // is the code's target or a previously declared extraTarget.
  bool bindFusedExtraTarget(int code, const std::string& extraName, std::string* error = nullptr);
  // Code-ordered copies of every bound profile.
  std::vector<FusedBindingProfile> fusedBindings() const;

  std::vector<const KernelSpec*> all() const;
  size_t size() const;
  // Canonical spec descriptors only, excluding addDescriptorAlias entries.
  size_t hashIndexedSize() const;
  // Internal catalog-report suffix: a mutex-consistent index/lookup snapshot.
  // When supplied, specCount receives the expression-row count (rows with a
  // body or reduction triple) from that same snapshot; body-less op rows are
  // reported separately as opRow lines.
  std::string indexReport(size_t* specCount = nullptr) const;

 private:
  KernelSpecRegistry() = default;
  struct Impl;
  Impl& impl() const;
};

// Fluent authoring surface.
//
//   KernelSpecBuilder("elu")
//       .alias("Elu")
//       .category(KernelCategory::UNARY_ELEMENTWISE)
//       .traits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING)
//       .dtypes(KDT_F32 | KDT_F16)
//       .scalar("alpha", 0, 1.0)
//       .body([](ExprGraph& g) {
//         auto x = g.input(0);
//         auto alpha = storageRound(g.scalarParam(0));
//         return select(x >= 0.0, x, alpha * storageRound(sdExpm1(x)));
//       })
//       .registerSpec();
class KernelSpecBuilder {
 public:
  explicit KernelSpecBuilder(std::string name);

  KernelSpecBuilder& alias(std::string a);
  // Explicit LEGACY identity: one real LegacyOpTypeCodes family and op number.
  KernelSpecBuilder& legacy(int family, int opNum);
  // NATIVE_FUSED identity, named by the native source that implements the step.
  KernelSpecBuilder& nativeFused(std::string authority);
  KernelSpecBuilder& authority(std::string source);
  // See KernelSpec::nativeDivergenceReason. `reason` must name the concrete
  // cause, never a bare acknowledgement; this is an auditable ledger entry,
  // not a tolerance knob.
  KernelSpecBuilder& nativeDivergence(std::string reason);
  KernelSpecBuilder& category(KernelCategory c);
  KernelSpecBuilder& traits(uint64_t traitMask);
  KernelSpecBuilder& dtypes(uint32_t dtypeMask);
  // See KernelSpec::composite (ADR-0156 composite-row-program, v3).
  KernelSpecBuilder& composite(const RowGraph* graph);
  // See KernelSpec::compositeAlternatives (ADR-0156 Decision 1).
  KernelSpecBuilder& compositeAlternatives(std::vector<const RowGraph*> graphs);
  KernelSpecBuilder& signature(KernelTypeSignature s);
  KernelSpecBuilder& inputs(int n);
  KernelSpecBuilder& scalar(std::string name, int tArgIndex, double defaultValue);
  KernelSpecBuilder& scalar(std::string name, int tArgIndex, double defaultValue, bool required);
  // exactCompare: see ScalarParamSpec::exactCompare. Defaults to false (storage-rounded,
  // today's behavior) through the two shorter overloads above.
  KernelSpecBuilder& scalar(std::string name, int tArgIndex, double defaultValue, bool required,
                            bool exactCompare);
  // A scalar with no tArg binding at all: its value is
  // tensorShapes[numeratorInput].length() / tensorShapes[denominatorInput].length()
  // (both clamped to >= 1; denominatorInput -1 divides by 1), resolved once
  // real shapes are known and rounded to output 0's storage type. See
  // ScalarParamSpec::lengthRatioNumeratorInput/lengthRatioDenominatorInput.
  KernelSpecBuilder& scalarLengthRatio(std::string name, int numeratorInput, int denominatorInput);
  // A scalar that is 1 when the invocation binds all of tArgs [firstTArg,
  // firstTArg + count) and 0 when it binds none. See
  // ScalarParamSpec::boundGroupSize.
  KernelSpecBuilder& scalarTArgGroupBound(std::string name, int firstTArg, int count);
  KernelSpecBuilder& body(const std::function<Expr(ExprGraph&)>& build);
  // A body of several outputs, output 0 first; each output's KernelOutputSpec
  // follows in the same order.
  KernelSpecBuilder& bodyOutputs(const std::function<std::vector<Expr>(ExprGraph&)>& build,
                                 std::vector<KernelOutputSpec> outputs);
  KernelSpecBuilder& alignments(std::vector<KernelOperandAlignment> rules);
  // Declares how the native op reads each GATHERED_FLAT operand (KernelSpec::operandReads), one entry per input.
  KernelSpecBuilder& operandReads(std::vector<KernelOperandRead> reads);
  KernelSpecBuilder& indexSpaceInput(int input);
  KernelSpecBuilder& reduction(const std::function<Expr(ExprGraph&)>& init,
                               const std::function<Expr(ExprGraph&)>& combine,
                               const std::function<Expr(ExprGraph&)>& finalize);
  // A two-stream reduction triple (REDUCE3): combine's INPUT(1) is the x
  // element, INPUT(2) is the y element. Sets reduction.dataStreams = 2;
  // every other row keeps the single-stream reduction() above and
  // dataStreams == 1.
  KernelSpecBuilder& reduction3(const std::function<Expr(ExprGraph&)>& init,
                                const std::function<Expr(ExprGraph&)>& combine,
                                const std::function<Expr(ExprGraph&)>& finalize);
  // One extra accumulator folded in the same pass as reduction()/reduction3()'s
  // primary triple; combine's INPUT(1..dataStreams) follows the same stream
  // convention as the primary combine. May be called more than once (each
  // call appends one more extras[] entry, read back in finalize as
  // INPUT(2 + e)).
  KernelSpecBuilder& reductionExtra(const std::function<Expr(ExprGraph&)>& init,
                                    const std::function<Expr(ExprGraph&)>& combine);
  KernelSpecBuilder& reduceArgs(ReduceArgSpec args);
  // Marks this row as a multi-output REDUCTION row: each name in order
  // resolves to a member REDUCTION row that produces that output. See
  // KernelSpec::reduceOutputRows.
  KernelSpecBuilder& reduceOutputs(std::vector<std::string> members);
  // Sets lossReductionAuthored to a row-authored per-element loss program;
  // see LossReductionAuthoredSpec's own doc. REDUCTION rows only.
  KernelSpecBuilder& lossReductionAuthored(LossReductionAuthoredSpec spec);
  KernelSpecBuilder& scanArgs(ScanArgSpec args);
  KernelSpecBuilder& normExpansion(NormExpansion e);
  // Sets normAuthored to a row-authored NormProgram builder; mutually
  // exclusive with normExpansion() above (see NormAuthoredSpec).
  KernelSpecBuilder& normAuthored(NormAuthoredSpec spec);
  // The convention the op's own native code reads its axes/parameters/
  // epsilon by (NormArgConvention.h); read by describeEagerNormArguments.
  KernelSpecBuilder& normArgConvention(NormArgConvention convention);
  // The rule argumentVariadicArity (DerivedDelegationHelper.cpp) resolves
  // this row's real output count by.
  KernelSpecBuilder& variadicArityRule(VariadicArityRule rule);
  KernelSpecBuilder& reduceBlock(const ReduceBlockSpec& block);
  KernelSpecBuilder& matmulExpansion(MatmulExpansion e);
  KernelSpecBuilder& matmulArgs(MatmulArgSpec args) { spec_.matmulArgs = args; return *this; }
  // The K-fold association native's own kernel keeps for this row's contraction (MatmulArgSpec's
  // association fields; MatmulContract's decode copies them into the program, and the lane that
  // folds the contraction itself honors them): lanes the count of interleaved partial chains,
  // tree the plain-int spellings of TensorTokenArgs::AssociationTree, key the LaunchDims key the
  // native kernel's block dim comes from ("" when fixed), blockDim 0 = read the key at plan
  // time, elemsPerBlock 0 = the pure k % lanes chain mapping, 256 = the blocked-mod one.
  KernelSpecBuilder& contractAssociation(int lanes, int tree, const char* key, int blockDim,
                                         int elemsPerBlock) {
    spec_.matmulArgs.contractLanes = lanes;
    spec_.matmulArgs.associationTree = tree;
    spec_.matmulArgs.associationKey = key;
    spec_.matmulArgs.associationBlockDim = blockDim;
    spec_.matmulArgs.associationElementsPerBlock = elemsPerBlock;
    return *this;
  }
  KernelSpecBuilder& stochasticBiasSum(const std::function<Expr(ExprGraph&)>& build) {
    spec_.stochasticBiasSum = true;
    spec_.argumentBody.setRoot(build(spec_.argumentBody));
    return *this;
  }
  KernelSpecBuilder& lastAxisHalves(const std::function<Expr(ExprGraph&)>& build) {
    spec_.lastAxisHalves.setRoot(build(spec_.lastAxisHalves));
    return *this;
  }
  KernelSpecBuilder& matmulEpilogue(const std::function<Expr(ExprGraph&)>& build) {
    spec_.matmulEpilogue.setRoot(build(spec_.matmulEpilogue));
    return *this;
  }
  KernelSpecBuilder& attentionArgs(AttentionArgSpec args) { spec_.attentionArgs = args; return *this; }
  KernelSpecBuilder& rotaryArgs(RotaryArgSpec args) { spec_.rotaryArgs = args; return *this; }
  KernelSpecBuilder& rotationPrograms(ExprGraph element, ExprGraph angle) {
    spec_.rotationElement = std::move(element); spec_.rotationAngle = std::move(angle); return *this;
  }
  KernelSpecBuilder& positionBias(ExprGraph program) { spec_.positionBias = std::move(program); return *this; }
  KernelSpecBuilder& layoutSliceArgs(LayoutSliceArgs args) { spec_.layoutSliceArgs = args; return *this; }
  KernelSpecBuilder& sliceWindowScatter(LayoutSliceArgs form) {
    spec_.layoutSliceArgs = form;
    spec_.sliceWindowScatter = true;
    return *this;
  }
  KernelSpecBuilder& layoutRawBytes(bool reinterpret = false) {
    spec_.layoutRawBytes = true; spec_.layoutReinterpret = reinterpret; return *this;
  }
  KernelSpecBuilder& layoutDataInput(int input) { spec_.layoutDataInput = input; return *this; }
  KernelSpecBuilder& layoutUpperTriangle() { spec_.layoutUpperTriangle = true; return *this; }
  KernelSpecBuilder& layoutWindowUnpartition() { spec_.layoutWindowUnpartition = true; return *this; }
  KernelSpecBuilder& layoutFlattenOrder() { spec_.layoutFlattenOrder = true; return *this; }
  KernelSpecBuilder& layoutOrderSource(LayoutOrderSource source) { spec_.layoutOrderSource = source; return *this; }
  KernelSpecBuilder& coordinateCompaction() { spec_.coordinateCompaction = true; return *this; }
  KernelSpecBuilder& compactionProgram(KernelSpec::CompactionKind kind) { spec_.compactionKind = kind; return *this; }
  KernelSpecBuilder& convolutionSpatialRank(int rank) { spec_.convolutionSpatialRank = rank; return *this; }
  KernelSpecBuilder& convolutionCausal() { spec_.convolutionCausal = true; return *this; }
  // causal_conv1d_with_prefix: see KernelSpec::convolutionPrefix.
  KernelSpecBuilder& convolutionPrefix() { spec_.convolutionPrefix = true; return *this; }
  // ssm_conv: see KernelSpec::convolutionCausalAdapter.
  KernelSpecBuilder& convolutionCausalAdapter() { spec_.convolutionCausalAdapter = true; return *this; }
  KernelSpecBuilder& convolutionColumns(int dataInput, bool kernelFromColumns) {
    spec_.convolutionDataInput = dataInput;
    spec_.convolutionKernelFromColumns = kernelFromColumns;
    return *this;
  }
  // adaptive_maxpool2d_bp_bp only: tells WindowInvocation.h's
  // describeWindowInvocation to derive this row's kernel/stride itself
  // (from its own outputH/outputW iArgs plus the data operand's actual
  // runtime H/W, the same formula adaptive_maxpool2d_bp applies) instead of
  // reading a static kernel/stride/pad/dilation/isSameMode layout from
  // iArgs, and to accept a second input-shaped operand on a forward
  // (pooled-output) cardinality row. See KernelSpec::convolutionAdaptivePooling.
  KernelSpecBuilder& convolutionAdaptivePooling() {
    spec_.convolutionAdaptivePooling = true;
    return *this;
  }
  // deconv3d_tf only (see KernelSpec::convolutionSameModeIsBool): the row's
  // native op reads the isSameMode iArg as a plain boolean.
  KernelSpecBuilder& convolutionSameModeIsBool() {
    spec_.convolutionSameModeIsBool = true;
    return *this;
  }
  KernelSpecBuilder& convolutionEpilogue(const std::function<Expr(ExprGraph&, int)>& build) {
    spec_.convolutionEpilogue = [build](int width) {
      ExprGraph graph;
      graph.setRoot(build(graph, width));
      return graph;
    };
    return *this;
  }
  // einsum only: see KernelSpec::einsumContraction's doc.
  KernelSpecBuilder& einsumContraction();
  // matmul_bp only: see KernelSpec::matmulBackwardPair's doc.
  KernelSpecBuilder& matmulBackwardPair();
  // xw_plus_b_bp only: see KernelSpec::matmulComposedReducePair's doc.
  KernelSpecBuilder& matmulComposedReducePair();
  KernelSpecBuilder& convolutionExpansion(ConvolutionExpansion e);
  // Declares this row a variadic same-position fold (KernelSpec::variadicFold).
  // `build` receives the resolved (arity, computeType) and must assemble the
  // whole combine(acc, input(i)) chain with seed/finish for exactly that
  // arity, in native's order. Also sets hasBody=true so isKexprCoveredRow
  // (and similar per-element-category admission checks) see a body-bearing
  // row even though the fixed-arity `body`/`signatures` fields stay empty on
  // the template row itself.
  KernelSpecBuilder& variadicFold(int32_t minInputs,
                                   const std::function<Expr(ExprGraph&, int32_t, DataType)>& build);
  // One signature family per call (e.g. builtinNativeFloatSignature); each is
  // re-invoked at the resolved arity. At least one call is required for a
  // variadicFold row (mirrors signature()'s requirement for fixed-arity rows).
  KernelSpecBuilder& variadicSignature(const std::function<KernelTypeSignature(int32_t)>& sig);
  // Marks the row's body as reading at least one input off the output's own
  // position (KernelSpec::usesOffsetRead). See that field's doc comment.
  KernelSpecBuilder& usesOffsetRead(bool v);
  // Declares which axis usesOffsetRead's INPUT_SHIFTED calls address (see
  // KernelSpec::offsetReadAxis). Optional: every row today wants the
  // default (-1, last axis); call this only to document/override it.
  KernelSpecBuilder& offsetReadAxis(int32_t axis);
  // States the one output rank this row's body was authored for (see
  // KernelSpec::requiredOutputRank). Optional: the default (-1) means every
  // rank the native op can be called at.
  KernelSpecBuilder& requiredOutputRank(int32_t rank);
  // Appends one (ordinal, value) pair to KernelSpec::requiredIArgs. See that
  // field's doc comment. Call once per fixed IArg the body assumed.
  KernelSpecBuilder& requiredIArg(int32_t ordinal, int64_t value);
  // Declares the extent rule of this row's operands (KernelSpec::operandExtent). See that field's doc comment.
  KernelSpecBuilder& operandExtent(OperandExtentCheck check);
  KernelSpecBuilder& recurrentScanExpansion(RecurrentScanExpansion e);
  KernelSpecBuilder& denseRecurrenceExpansion(DenseRecurrenceExpansion e);
  // See KernelSpec::linalgOp / KernelSpec::ctcOp / KernelSpec::spatialTransformOp.
  KernelSpecBuilder& linalgProgram(LinalgOpKind op);
  KernelSpecBuilder& ctcProgram(CtcOpKind op);
  KernelSpecBuilder& spatialTransformProgram(SpatialTransformerKind op);
  // Declares which Elman-cell op (static_rnn / dynamic_rnn) this row is.
  KernelSpecBuilder& elmanRnnKind(ElmanRnnKind kind);
  KernelSpecBuilder& tokenSamplerExpansion(TokenSamplerExpansion e);
  // Declares which KV-cache position program this DATA_MOVEMENT row runs
  // (see KernelSpec::kvCacheExpansion). Optional: every row without one
  // keeps NONE and states no KV-cache position program.
  KernelSpecBuilder& kvCacheExpansion(KvCacheExpansion e);
  // Declares that this row is kv_scatter_dynamic (see KernelSpec::kvScatterDynamic).
  KernelSpecBuilder& kvScatterDynamicProgram();
  // Declares that this row is vision_embedding_merge (see KernelSpec::visionEmbeddingMerge).
  KernelSpecBuilder& visionEmbeddingMergeProgram();
  // Declares which image-resize window program this DATA_MOVEMENT row runs
  // (see KernelSpec::resizeExpansion). Optional: every row without one keeps
  // NONE and states no resize program.
  KernelSpecBuilder& resizeExpansion(ResizeExpansion e);
  // Declares which block-rearrangement program this DATA_MOVEMENT row runs
  // (see KernelSpec::blockRearrangeExpansion). Optional: every row without
  // one keeps NONE.
  KernelSpecBuilder& blockRearrangeExpansion(BlockRearrangeExpansion e);
  // Declares which color-space conversion program this DATA_MOVEMENT row
  // runs (see KernelSpec::colorSpaceExpansion). Optional: every row without
  // one keeps NONE.
  KernelSpecBuilder& colorSpaceExpansion(ColorSpaceExpansion e);
  // Declares this row a variadic N:N independent passthrough (see
  // KernelSpec::variadicPassthrough). Optional: every row without one keeps
  // false.
  KernelSpecBuilder& variadicPassthrough(bool v);
  KernelSpecBuilder& tadSlotMovesProgram() {
    spec_.tadSlotMoves = true;
    return *this;
  }
  // Declares this row crop_and_resize's data-dependent box-coordinate gather
  // (see KernelSpec::cropAndResize). Optional: every row without one keeps
  // false.
  KernelSpecBuilder& cropAndResize(bool v);
  // Declares this row's ImageResizeMethods value is read from iArgs[index]
  // at describe time rather than fixed by resizeExpansion (see
  // KernelSpec::resizeMethodIArgIndex). Optional: every row without one
  // keeps -1.
  KernelSpecBuilder& resizeMethodIArgIndex(int index);
  // Declares which op's argument contract a per-call resize method follows
  // (see KernelSpec::resizeArgConvention). Optional: RESIZE_IMAGES by default.
  KernelSpecBuilder& resizeArgConvention(ResizeArgConvention c);
  KernelSpecBuilder& layoutExpansion(LayoutExpansion e);
  KernelSpecBuilder& layoutBoundary(LayoutBoundaryRule r);
  KernelSpecBuilder& sourceCoordKind(SourceCoordKind k);
  KernelSpecBuilder& indexMovement(IndexMovement m);
  KernelSpecBuilder& orderArgs(OrderArgSpec args);
  KernelSpecBuilder& constantGenExpansion(ConstantGenExpansion e);
  KernelSpecBuilder& constantGenIotaKind(ConstantGenIotaKind k);
  KernelSpecBuilder& constantGenRngKind(ConstantGenRngKind k);
  KernelSpecBuilder& constantGenReadsInitBArg0(bool v);
  KernelSpecBuilder& scalarBoundInput(int inputIndex);
  // A scalar-bound input with a default for calls that bind neither the tensor nor its tArg.
  KernelSpecBuilder& scalarBoundInput(int inputIndex, double defaultValue);
  KernelSpecBuilder& tArgBoundsAscending();
  // The next scalar bound's compare word, read as body INPUT `inputIndex` (KernelSpec::scalarBoundCompareInputs).
  KernelSpecBuilder& scalarBoundCompare(int inputIndex);
  KernelSpecBuilder& notes(std::string text);
  KernelSpecBuilder& randomSeedArgument(int ordinal);
  // Opt a row into the LOCAL_ROOT_SEED stream (see KernelSpec::randomStreamRootSeed
  // above and RandomGenerationContract.h's describeRandomStreamSource()). rootSeed must be
  // non-zero; seedArgOrdinal is the row's seed IArg ordinal.
  KernelSpecBuilder& randomLocalRootSeedStream(int64_t rootSeed, int seedArgOrdinal);

  // ADR-0141 op-coverage "build" metadata: see IArgParamSpec/
  // LiteralIntInputSpec above. Appended last, same convention as
  // randomLocalRootSeedStream immediately above.
  KernelSpecBuilder& iArgDefault(std::string name, int iArgIndex, int64_t defaultValue, bool isLayoutArg = false);
  // Declares the output-type codec (IArgParamSpec::typeOfCode / codeOfType) of the iArg the
  // immediately preceding iArgDefault added.
  KernelSpecBuilder& iArgOutputTypeCodec(DataType (*typeOfCode)(LongType), LongType (*codeOfType)(DataType));
  KernelSpecBuilder& literalIntInput(int operandIndex, std::vector<int64_t> values,
                                      DataType dtype = DataType::INT32,
                                      std::vector<int64_t> shape = {}, bool atProbeDType = false);
  // One shape per input operand ordinal (see KernelSpec::sampleInputShapes).
  KernelSpecBuilder& sampleInputShapes(std::vector<std::vector<int64_t>> shapes);
  // Appends one KernelSpec::alternativeSampleInputShapes set: one shape per input operand ordinal.
  KernelSpecBuilder& alternativeSampleInputShapes(std::vector<std::vector<int64_t>> shapes);
  // Appends one alternativeSampleInputShapes set with the call arguments that call passes (ADR-0194 6f): iArgs by
  // ordinal over the row's declared iArgDefaults, bArgs in place of sampleBArgs (empty keeps the row's own).
  KernelSpecBuilder& alternativeSampleCall(std::vector<std::vector<int64_t>> shapes, std::vector<int64_t> iArgs,
                                           std::vector<bool> bArgs = {});
  // The same, with the set's own literal operands and SArgs (ADR-0194 6f): each non-empty list replaces the row's
  // literalIntInputs / sampleStringArgs for that set.
  KernelSpecBuilder& alternativeSampleCall(std::vector<std::vector<int64_t>> shapes, std::vector<int64_t> iArgs,
                                           std::vector<bool> bArgs, std::vector<LiteralIntInputSpec> literals,
                                           std::vector<std::string> sArgs = {});
  KernelSpecBuilder& sampleInputValues(std::vector<std::vector<double>> values);
  KernelSpecBuilder& sampleDTypeArguments(int count);
  // One string per SArg ordinal (see KernelSpec::sampleStringArgs).
  KernelSpecBuilder& sampleStringArgs(std::vector<std::string> args);
  // One value per TArg ordinal (see KernelSpec::sampleTArgs).
  KernelSpecBuilder& sampleTArgs(std::vector<double> args);
  // One value per BArg ordinal (see KernelSpec::sampleBArgs).
  KernelSpecBuilder& sampleBArgs(std::vector<bool> args);
  // The row's integer-overflow contract (see KernelSpec::integerOverflow).
  KernelSpecBuilder& integerOverflow(IntegerOverflow policy);
  // One declared ladder divergence (see KernelSpec::ladderDivergences); `dtypes` is a KernelDTypeMask.
  KernelSpecBuilder& ladderDivergence(int input, double pole, uint32_t dtypes, std::string ruling);
  // Appends one KernelSpec::operandEdges list: `values` at input `operand` (-1: every floating
  // runtime operand) for the operand storage types `dtypes`.
  KernelSpecBuilder& operandEdges(int operand, std::vector<OperandEdge> values, std::vector<DataType> dtypes);
  // Appends one KernelSpec::operandDomains entry: input `operand`'s declared value domain.
  KernelSpecBuilder& operandDomain(int operand, double lower, double upper, bool lowerInclusive, bool upperInclusive);
  // Appends one KernelSpec::sampleOperandRelations entry.
  KernelSpecBuilder& sampleOperandRelation(SampleOperandRelation relation);
  // Appends one alternativeSampleInputShapes set at the row's own shapes (an empty set) whose call passes `tArgs`
  // (KernelSpec::alternativeSampleTArgs).
  KernelSpecBuilder& alternativeSampleTArgs(std::vector<double> tArgs);

  // Validate + insert into the global registry.
  bool registerSpec(std::string* error = nullptr);
  // Validate + return the spec without registering (for tests / generators).
  KernelSpec build() const;

 private:
  KernelSpec spec_;
};

}  // namespace kernelspec
}  // namespace sd

// Registers the production op table: the expression specs and the body-less op
// rows. Explicit, idempotent, and called by emitter backends after the normal
// op registry has initialized.
namespace sd { namespace kernelspec { void registerBuiltinKernelSpecs(); } }

#endif  // LIBND4J_KERNELSPEC_KERNELSPEC_H
