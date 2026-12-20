/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

// Created by Abdelrauf 2020

#ifndef DEV_TESTSARMCOMPUTEUTILS_H
#define DEV_TESTSARMCOMPUTEUTILS_H

#include <arm_compute/core/Helpers.h>
#include <arm_compute/core/ITensor.h>
#include <arm_compute/core/Strides.h>
#include <arm_compute/core/TensorInfo.h>
#include <arm_compute/core/TensorShape.h>
#include <arm_compute/core/Types.h>
#include <arm_compute/core/Validate.h>
#include <arm_compute/core/Window.h>
#include <arm_compute/runtime/NEON/NEFunctions.h>
#include <arm_compute/runtime/Scheduler.h>
#include <arm_compute/runtime/Tensor.h>
#include <graph/kernelspec/VendorLayoutMap.h>
#include <arm_compute/runtime/TensorAllocator.h>
#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/VendorActivationMap.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <graph/kernelspec/WindowInvocation.h>
#include <legacy/NativeOps.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/Environment.h>
#include <system/platform_boilerplate.h>
#include "ArmComputeVersionProvider.h"
static sd::ops::platforms::VersionProviderRegistrar legacyArmVersion(
    sd::ops::platforms::HelperNames::ARM_COMPUTE,
    sd::ops::platforms::armcompute::ArmComputeVersionProvider::getInfo);

#include <initializer_list>
#include <iostream>
#include <string>
#include <vector>

// Forward declared only: armDerivedEagerHelpers.cpp's skipped- and excluded-row
// reports (aclDerivedEagerSkippedRows and aclDerivedEagerExcludedRows, declared
// below) return these by value. A caller that reads their fields includes the
// real <graph/kernelspec/EagerDispatch.h> itself; this header stays free of
// EagerDispatch.h's own include weight, matching the header-discipline rule
// against pulling a large central header into every ARM compute TU for one
// declaration's return type.
namespace sd {
namespace kernelspec {
struct EagerLaneRow;
}  // namespace kernelspec
}  // namespace sd

using namespace samediff;

#if 0
#define internal_printf(FORMAT, ...) sd_printf(FORMAT, __VA_ARGS__)
#define internal_print_arm_array(a, b) print_tensor(a, b)
#define internal_print_nd_array(a, b) ((a).printIndexedBuffer(b))
#define internal_print_nd_shape(a, b) ((a).printShapeInfo(b))
#else
#define internal_printf(FORMAT, ...)
#define internal_print_arm_array(a, b)
#define internal_print_nd_array(a, b)
#define internal_print_nd_shape(a, b)
#endif

#include <system/BackendNamespace.h>

namespace sd {
namespace detail {
void parkCpuSpinPoolForExternalPool();
size_t cpuConv1dTileColBytes();
}  // namespace detail
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

using Arm_DataType = arm_compute::DataType;
using Arm_Tensor = arm_compute::Tensor;
using Arm_ITensor = arm_compute::ITensor;
using Arm_TensorInfo = arm_compute::TensorInfo;
using Arm_TensorShape = arm_compute::TensorShape;
using Arm_Strides = arm_compute::Strides;
using Arm_WeightsInfo = arm_compute::WeightsInfo;
using Arm_PermutationVector = arm_compute::PermutationVector;
using Arm_DataLayout = arm_compute::DataLayout;

// Op macros open SD_NS themselves (platform_boilerplate.h) — the DECLARE list
// must sit outside the file-level wrap or SD_NS nests inside itself.
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

/**
 * No hand-written ENGINE_ARM helper remains: this directory defines no PLATFORM_IMPL / PLATFORM_CHECK /
 * PLATFORM_TRANSFORM_*_IMPL, so this header (which compiles only on ACL builds) declares no DECLARE_PLATFORM class --
 * a declared class with no definition and no registration is an orphan. Every eager ACL helper is one of two things
 * (ADR-0159, ADR-0184):
 *  - an acl.* VendorPrimitive row (aclOps.cpp over aclPrimitives.cpp, aclLayoutPrimitives.cpp and
 *    aclResamplePrimitives.cpp): one declarable op is one vendor operation, registered as an eager helper through
 *    registerDelegationBackendProvider; or
 *  - a call the sealed ACL KernelExpr lane translates, one ExprOp to one listed vendor op (AclLaneMetadata.h),
 *    registered per admitted row by registerDerivedAclHelpers (armDerivedEagerHelpers.cpp) and run through
 *    runArmKernelExpr (armcomputeUtils.cpp).
 * An op for which ACL has no single vendor operation has no row and runs the native op.
 */

// Activation functions
// relu / relu6 / lrelu / tanh / clipbyvalue / hardtanh are acl.activation rows (aclOps.cpp, AclActivationPrimitive;
// tanh is an approximate-transcendental row). hardsigmoid and prelu have no hand-written helper either. hardsigmoid
// has no ACL row: the pinned ACL release has no single HARD_SIGMOID ActivationFunction enumerator, so it would be two
// chained NEActivationLayer calls. prelu with an identically shaped alpha is the acl_prelu IDIOM row (aclOps.cpp);
// only a per-channel (broadcast) alpha still needs the sealed lane's Context to resolve alignment.

// Fully connected / Linear: xw_plus_b is the acl.contract CONTRACT_EPILOGUE/1 BIAS row (AclGemmPrimitive:
// NEGEMM, or NEFullyConnectedLayer for a transposed weight); it has no hand-written PLATFORM_IMPL.

// Concatenation / Transpose / Permute: the acl.layout rows acl_concat and acl_transpose (aclLayoutPrimitives.cpp).

// Typed legacy transforms: no hand-written TRANSFORM_STRICT helper remains (the Exp / Log declarations had lost
// their PLATFORM_TRANSFORM_STRICT_IMPL; registerDerivedAclHelpers decides those tuples like every other one). The
// profitability rule below still governs every legacy transform row. A typed legacy transform is a compute-bound
// NEON kernel that runs at the vendor's accuracy. No legacy helper exists for Abs, Neg, Sqrt, RSqrt, Floor, Rint or
// Reciprocal (one memory-bound pass that the native loop already runs at bandwidth) or for Expm1, Log1p and
// LogSigmoid (two ACL passes against one native pass).
// Swish (generic, runtime beta): acl_activation_swish, AclActivationPrimitive::run's own
// SWISH case (EpilogueActivation::SWISH, aclPrimitives.cpp) -- the central
// activation table now carries a parameterized SWISH row, so the generic op is no longer a
// native-only fallback. SILU and GELU_SIGMOID keep their own independent SWISH(a=1)/
// SWISH(a=1.702) cases and classification (distinct EpilogueActivation ordinals; see
// EpilogueDescriptor.h) -- neither routes through the generic SWISH row. GELU admits onto
// AclActivationPrimitive's GELU_SIGMOID case the same way it always did.

// Argmax/Argmin: AclIndexReducePrimitive's REDUCE/1 rows (aclOps.cpp), no hand helper.

// Pad, split, tile, stack, reverse, squeeze, flatten, reshape, expand_dims, broadcast_to and unstack are acl.layout
// rows (aclLayoutPrimitives.cpp; aclOps.cpp registers them as acl_pad, acl_split, acl_tile, acl_stack, acl_reverse,
// acl_squeeze, acl_flatten, acl_reshape, acl_expand_dims, acl_broadcast_to and acl_unstack). gather and
// embedding_lookup are the acl.index_read row acl_gather (AclIndexReadPrimitive, NEGather).

// Reductions: reduce_sum / reduce_mean / reduce_prod / reduce_max / reduce_min are acl.reduce rows
// (AclReductionPrimitive, aclOps.cpp). NEReductionOperation documents no NaN rule for MAX / MIN; aclOps.cpp's header
// records the judgment call.

// Shape operations
// slice has no hand-written PLATFORM_IMPL: it runs through the acl.layout
// SLICE row (aclLayoutPrimitives.cpp, registered as "acl_slice").

// Clip operation: clipbyvalue is the acl.activation CLAMP row (EpilogueActivation::CLAMP, aclOps.cpp).

// Trigonometric operations: no Sin / Cosine helper. ACL's SIN (NESinLayer) is a degree-9 Taylor
// polynomial after a float-pi range reduction: ~3.6e-6 relative error near pi/2, unbounded relative
// error next to every multiple of pi, and sin(+0) = -0; ACL has no COS (the former helper computed
// sin(x + pi/2), adding the rounding of the shift: 3.6e-6 relative error already at x = 0). The
// exact domain is |x| < 1.2 for Sin and empty in practice for Cosine, so a domain admission would
// decline most typical inputs, and the calls it admitted would not repay the scan over the native
// transform alone.
//
// Other legacy transforms without an ARM helper (a usable helper always preempts the native op, so
// it must be exact AND faster):
//   Ceiling (SAME): ACL has no ceil. The former body was ceil(x) = -floor(-x) as NENeg -> NEFloor
//     -> NENeg, plus the Floor domain scan: four full passes over a memory-bound op the
//     native transform does in one (sd_ceil -> ceilf, a single vectorized frintp).
//   Sign (SAME), Mish (STRICT): ACL has neither kernel; the former bodies were host scalar loops
//     identical to the native functor, i.e. no vendor kernel to restore.
// The former leaky_relu/mean/dense/gemm bodies are the lrelu (LEAKY_RELU, the row's "alpha" scalar,
// default 0.01f), reduce_mean (NEReduceMean, axes + keepDims), xw_plus_b (now the CONTRACT_EPILOGUE/1 row; NEFullyConnectedLayer for bT)
// and matmul (NEGEMM, transposes/beta rejected) helpers below; a second registration would collide
// on the same descriptor hash. gemm is DECLARE_SYN(gemm, matmul), linear is
// DECLARE_SYN(linear, identity) (one input -- an FC body would read a missing weight), dequantize
// is DECLARE_SYN(dequantize, ggml_dequantize) (GGML block decode, not per-tensor affine uint8).
// No declarable op exists under any spelling of deconv1d, maxpool1d/avgpool1d, quantize, scaleadd,
// shuffle (random_shuffle is a row permutation), hard_swish or instance_norm (group_norm has no
// affine and computes a two-pass variance; NEInstanceNormalizationLayer is one-pass).

// Normalization: l2_normalize has no ACL row (no hand-written PLATFORM_IMPL either): NEL2NormalizeLayer
// computes x / sqrt(max(sum(x^2), eps)) where native computes x / sqrt(sum(x^2) + eps).

// assign (copy is a native alias of it), identity and stop_gradient are the CAST/1 same-storage-type row
// acl_cast_identity (aclCastPrimitive(), NECopy, aclOps.cpp); the helpers register the canonical descriptor.

// Modern activations
// No silu helper here: SILU admits through AclActivationPrimitive's SWISH(a=1) case
// (aclPrimitives.cpp), the same way SIGMOID/ELU/SOFTPLUS admit off the sealed KernelExpr lane.

// Resize: nearest only, admitted per axis where NEScale reads the op's source index (ADR 0134).
// No resize_bilinear helper: the op interpolates in DOUBLE and NEScale in f32. No crop_and_resize
// helper: NECropKernel rounds each box corner to a whole pixel and NEScale then rescales that crop,
// where the op samples the box's continuous positions with separately rounded arithmetic, and a box
// index past the batch is clamped to the batch size (a read past the image) instead of extrapolated.
// resize_nearest_neighbor is the acl.resample RESAMPLE/1 row (aclResamplePrimitives.cpp); it has
// no hand-written PLATFORM_IMPL.

// Logical operations: boolean_not is the acl.unary_math row acl_not (AclUnaryMathPrimitive, NELogicalNot).

// Depth/Space operations: depth_to_space, space_to_depth, batch_to_space and space_to_batch bake their geometry into
// an INPUT_GATHER body, so the sealed lane translates them to NEGather (armDerivedEagerHelpers.cpp registers them).

// Shape operations
// strided_slice has no hand-written PLATFORM_IMPL: it runs through the
// acl.layout SLICE row (aclLayoutPrimitives.cpp, registered as
// "acl_strided_slice").

// Statistical operations: moments has no ACL row (several vendor calls would stand in for one op: aclOps.cpp's header
// states the reason), so native computes it.
// No top_k helper: ARM Compute Library has no top-k-values kernel (NETopKV is the in_top_k
// predicate), so top_k always runs the generic helper with the shared topKRanksBefore contract.

// More activations
// No selu helper: native is L * (A * sd_expm1(x)) with the true expm1. ACL has no SELU; the former
// body was ELU(A) into a temporary, a host loop filling a full-size scale tensor and
// NEPixelWiseMultiplication -- three passes plus a scale buffer against one native pass -- and its
// naive exp(x) - 1 cancels near 0 (1.9e-6 relative at x = -1/16), so matching native would add a
// fourth (domain scan) pass. It could neither match nor beat native and was removed.
// thresholdedrelu has no ACL row (no hand-written PLATFORM_IMPL either): ACL has no
// THRESHOLDED_RELU ActivationFunction enumerator, so it would be a comparison and a select.

// Data operations
// onehot has no ACL row: ARM Compute has no vendor primitive for it (aclOps.cpp's header records why), so native
// computes it.
// select ("where") is acl_select (AclSelectPrimitive, aclPrimitives.cpp): the
// ternary select's condition/value alignment resolves centrally through
// TernarySelectRegion.h's FULL/FULL/FULL mapping, which needs no graph::Context, so the op
// was never architecturally bound to the sealed ACL KernelExpr lane -- only unconverted.

// Additional activations: hardtanh is the acl.activation CLAMP row (EpilogueActivation::CLAMP, aclOps.cpp).

// bias_add ("biasadd") is acl_biasadd (binaryElementwiseMapping over the existing
// AclArithmeticPrimitive ADD instance, FULL/BROADCAST placements, aclOps.cpp):
// bias-channel alignment is exactly what ElementwiseBinaryRegion.h's BROADCAST placement
// already resolves Context-free, so the op was never architecturally bound to the sealed ACL
// KernelExpr lane -- only unconverted.

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// utils
Arm_DataType getArmType(const sd::DataType& dType);

// Sync ACL's global CPPScheduler thread budget with nd4j's maxMasterThreads before
// dispatching any ACL primitive. Shared across aclPrimitives.cpp, aclLayoutPrimitives.cpp,
// and aclResamplePrimitives.cpp so eager/slot-by-slot calls scale cleanly across
// -Dnd4j.environment.maxMasterThreads=N and never oversubscribe against libnd4j's pool.
inline void syncAclPrimitiveThreads() {
  sd::detail::parkCpuSpinPoolForExternalPool();
  const int budget = sd::Environment::getInstance().maxMasterThreads();
  if (budget > 0) {
    auto& scheduler = arm_compute::Scheduler::get();
    if (static_cast<int>(scheduler.num_threads()) != budget) {
      scheduler.set_num_threads(static_cast<unsigned int>(budget));
    }
  }
}

// ADR-0159 B6 item 5: THE one ACL data-layout tag (rank-independent --
// pooling/arithmetic/convolution/norm callers each carry spatial rank
// through the TensorShape they build, not through this tag), built on
// kernelspec::vendorBinaryLayoutTag (VendorLayoutMap.h). Replaces the
// `channelsFirst ? Arm_DataLayout::NCHW : Arm_DataLayout::NHWC` ternary
// repeated across aclPrimitives.cpp's pooling/convolution call sites. NOT
// used by the batchnorm `axis == 1` derivation (aclPrimitives.cpp
// runBatchnorm), which is mid-fix under the NormContract SUPPLIED_MOMENTS
// channel-axis campaign.
inline Arm_DataLayout armDataLayoutTag(bool channelsFirst) {
  return sd::kernelspec::vendorBinaryLayoutTag(Arm_DataLayout::NCHW, Arm_DataLayout::NHWC, channelsFirst);
}

Arm_TensorInfo getArmTensorInfo(int rank, sd::LongType* bases, sd::DataType ndArrayType,
                                Arm_DataLayout layout = Arm_DataLayout::UNKNOWN);

// The view's ACL description from the central VendorTensorLayout: reversed
// dims, vendorStrides in bytes, first-element offset relative to
// armImportBase(arr), and the covered extent as total size. A view ACL
// cannot represent (armOperandRejection) is described with
// DataType::UNKNOWN, which every ACL validate() / configure() declines.
Arm_TensorInfo getArmTensorInfo(NDArray& arr, Arm_DataLayout layout = Arm_DataLayout::UNKNOWN);

// The pointer an ACL tensor described by getArmTensorInfo(arr) imports: the
// allocation base for a padded buffer (the info carries the view offset),
// NDArray::buffer() -- already view-offset adjusted -- otherwise.
void* armImportBase(NDArray& arr);

// Throws (naming `consumer`) when armOperandRejection declines `arr`: the
// invocation-time invariant for a view the PLATFORM_CHECK should have declined.
void requireArmRepresentable(NDArray& arr, const char* consumer);

Arm_Tensor getArmTensor(NDArray& arr, Arm_DataLayout layout = Arm_DataLayout::UNKNOWN);

// The central ACL byte transporter (graph::copyAclTensorBytes) in each
// direction: any NDArray view on one side, the tensor's own strides /
// padding / first-element offset on the other.
void copyFromTensor(const Arm_Tensor& inTensor, NDArray& output);
void copyToTensor(NDArray& input, Arm_Tensor& outTensor);
void print_tensor(Arm_ITensor& tensor, const char* msg);
bool isArmcomputeFriendly(NDArray& arr);

// The central ACL operand admission (kernelspec::aclOperandRule +
// vendorOperandRejection): "" when every operand is non-null, non-empty,
// storage-mapped, of one dtype (in `computeTypes` when given), rank <=
// MAX_DIMS, no zero / negative stride and uint32-representable dims / byte
// strides; otherwise the first reason. `layout` defaults to
// aclOperandRule()'s own UNIT_INNER_C (a unit innermost stride -- ACL's X
// dimension is contiguous in every NEON kernel). Pass
// kernelspec::VendorLayoutRule::DENSE_C for a helper that does not stage
// through an ACL tensor at all and instead walks the raw buffer linearly
// with flat index arithmetic: UNIT_INNER_C alone would admit a view with
// gaps between outer rows that such flat arithmetic reads/writes
// incorrectly. (No current ARM Compute helper in this directory needs
// DENSE_C -- the former scatter_*/gather_nd raw-buffer helpers that would
// have used it were removed as never calling into ARM Compute at all; the
// parameter is retained as general-purpose admission plumbing for any
// future raw-buffer helper.)
std::string armOperandRejection(std::initializer_list<NDArray*> operands,
                                std::initializer_list<DataType> computeTypes = {},
                                kernelspec::VendorLayoutRule layout = kernelspec::VendorLayoutRule::UNIT_INNER_C);

// ACL's ONE eager-helper storage table. kernelspec/AclElements.h (aclStorageElements) says which DataTypes ACL can
// STORE; this says which of them each class of eager helper COMPUTES in. Every row registration (aclOps.cpp) and every
// capability CHECK (armOperandRejection(operands, AclStorageClass), the epilogue profiles, the operand adapters of
// aclPrimitives.h) reads its storage set from aclStorage, so a row and the CHECK that gates it cannot disagree. A type
// joins a class only with a proof that ACL's kernel agrees with native; the exclusions are stated once, here:
//  * FLOAT is FLOAT32 only. HALF and BFLOAT16 are storage widths the sealed ACL lane serves by converting to FLOAT32
//    compute (graph/kernelspec/impl/AclLaneMetadata.cpp, aclLaneComputes); native computes both in FLOAT32
//    (kernelspec::floatAccumulatorOf, WIDEN_HALF_BF16) and no eager row proves that ACL's half-precision kernels
//    agree with it. DOUBLE and the remaining integer types are not proven for any function these rows call.
//  * BOOLEAN is BOOL: NELogicalNot / NELogicalAnd / NELogicalOr, the comparison result and the select condition.
//  * INTEGER is INT32: NEReductionOperation (MAX, MIN) and NEArgMinMaxLayer compare S32 directly.
//  * MOVEMENT is the set the functions that copy elements without arithmetic are admitted for: reshape, expand_dims,
//    the identity copy and the gather table. The other layout rows (concat, split, unstack, transpose, tile,
//    broadcast_to, stack, pad, reverse, slice) read FLOAT: NEConcatenateLayer.h documents QASYMM8, QASYMM8_SIGNED, F16
//    and F32 only, and none of those functions is proven for the BOOL, INT32 and INT64 storage.
enum class AclStorageClass : int { FLOAT = 0, BOOLEAN, INTEGER, MOVEMENT, COUNT };

// The storage types `storageClass` computes, in row-registration order.
const std::vector<DataType>& aclStorage(AclStorageClass storageClass);

// The union of the classes' storage types, first occurrence first: a reduction reads FLOAT and INTEGER, the device
// profile reads every class.
std::vector<DataType> aclStorageUnion(std::initializer_list<AclStorageClass> classes);

// armOperandRejection with the storage set of `storageClass` as the admitted compute types.
std::string armOperandRejection(std::initializer_list<NDArray*> operands, AclStorageClass storageClass,
                                kernelspec::VendorLayoutRule layout = kernelspec::VendorLayoutRule::UNIT_INNER_C);

// The one reversed-axis (ACL innermost-first) TensorShape builder for every
// ACL consumer: AclGraphBackend::getTensorInfo (NDArray-backed slot tensors),
// AclKernelExprLane's toArmShape (expression operand/scratch shapes) and
// this file's own armExprTensor (eager kernel-expr operands) each built this
// identical reversed loop independently; this is now the one place it is
// derived. A vendor-transport utility, not op logic: rank 0 maps to one
// physical element (ACL has no empty-rank physical tensor descriptor).
inline Arm_TensorShape armReversedTensorShape(const std::vector<LongType>& shape) {
  Arm_TensorShape out;
  const size_t rank = shape.size();
  if (rank > arm_compute::MAX_DIMS) {
    std::string msg = "armReversedTensorShape: tensor rank " + std::to_string(rank) +
                      " exceeds arm_compute::MAX_DIMS (" + std::to_string(arm_compute::MAX_DIMS) + ") for shape [";
    for (size_t d = 0; d < rank; ++d) {
      if (d > 0) msg += ", ";
      msg += std::to_string(shape[d]);
    }
    msg += "]";
    THROW_EXCEPTION(msg.c_str());
  }
  if (rank == 0) {
    out.set(0, 1);
    return out;
  }
  for (size_t d = 0; d < rank; ++d) out.set(rank - 1 - d, static_cast<uint32_t>(shape[d]));
  return out;
}

// The activation families an ACL ActivationLayerInfo carries for this
// codebase, named by what they compute rather than by the op that asks:
//   CLAMP(lower, upper): min(max(x, lower), upper) -- ACL LU_BOUNDED_RELU
//     (min(a, max(x, b)), a = upper, b = lower). relu's cutoff is
//     CLAMP(cutoff, FLT_MAX), relu6 CLAMP(cutoff, 6), clip_by_value
//     CLAMP(left, right), hardtanh CLAMP(-1, 1).
//   LEAKY_RELU(alpha): x > 0 ? x : alpha * x -- ACL LEAKY_RELU(a = alpha).
//   TANH: tanh(x) -- ACL TANH(a = 1, b = 1).
enum class ArmActivation { CLAMP, LEAKY_RELU, TANH, LOGISTIC };

// The one activation-kind + parameters -> ActivationLayerInfo mapping for
// every ACL consumer (the eager activation helpers, and fused conv/GEMM
// epilogues). Parameters are already decoded and narrowed to f32 by the
// caller (row scalars via kernelspec::describeEagerScalars, an epilogue's
// central contract); the f32 value is the parameter the vendor computes with.
// `first`/`second` are CLAMP's lower/upper and LEAKY_RELU's alpha (second
// unused); TANH and LOGISTIC take none.
arm_compute::ActivationLayerInfo armActivationLayerInfo(ArmActivation kind, float first = 0.f, float second = 0.f);

// The one GEMMInfo every ACL consumer starts from (the KernelExpr lane's
// NEGEMM/NEGEMMLowpMatrixMultiplyCore calls and the eager NEGEMM
// primitive): fast_math is set to FALSE explicitly, not left to the
// constructor's default, so the translation's strictness (ADR-0184 decision
// 5's numerics list: the ACL translation sets fast_math=false) is part of the
// call's construction instead of an omission a later edit could drop. Callers
// add their own output stage or fused activation on the returned object.
arm_compute::GEMMInfo aclStrictGemmInfo();

// The ONE ACL fused-epilogue activation-coverage table: the `.activations` bitmask of
// armGemmEpilogueProfile (aclPrimitives.cpp) reads its fusibleAsEpilogue column instead of a
// hand-listed `epilogueActivationBit(...) | ...` literal. Narrower in scope than
// kOnednnActivationTable (mkldnnUtils.cpp): this table does NOT drive ACL's own enum/parameter
// dispatch switches (AclActivationPrimitive::run() and AclGemmPrimitive each still switch on
// EpilogueActivation directly to build an ActivationLayerInfo).
using AclActivationRow = kernelspec::VendorActivationRow<ArmActivation>;

// Scoped enum aliases match mkldnnUtils.cpp's/cudnnPrimitives.cu's/miopenUtils.h's: a stray
// true/false/0/1 literal cannot silently land in the wrong column.
using EF = kernelspec::EpilogueFusible;

inline constexpr AclActivationRow kAclActivationTable[] = {
    // RELU and CLAMP both resolve to ArmActivation::CLAMP/LU_BOUNDED_RELU -- RELU is CLAMP(cutoff,
    // FLT_MAX) under the central EpilogueDescriptor's own decode (this file's own ArmActivation
    // doc comment above). NEON FMAX(+0,-0) returns +0 where native's select keeps -0; both the standalone
    // activation and the GEMM epilogue (which runs it after the GEMM, never fused into GEMMInfo) recompute that
    // and every other non-normal edge natively through aclActivationFixup.
    {kernelspec::EpilogueActivation::RELU, ArmActivation::CLAMP, kernelspec::VendorActivationParamRule::CLAMP, 0.0,
     0.0, /*fusibleAsEpilogue=*/EF::YES, 0, 0},
    // CLAMP: NEGEMM's GEMMInfo carries it as its fused LU_BOUNDED_RELU activation.
    {kernelspec::EpilogueActivation::CLAMP, ArmActivation::CLAMP, kernelspec::VendorActivationParamRule::CLAMP, 0.0,
     0.0, /*fusibleAsEpilogue=*/EF::YES, 0, 0},
    // LEAKY_RELU: NEGEMM's GEMMInfo carries it as its fused LEAKY_RELU activation.
    {kernelspec::EpilogueActivation::LEAKY_RELU, ArmActivation::LEAKY_RELU,
     kernelspec::VendorActivationParamRule::ALPHA, 0.0, 0.0, /*fusibleAsEpilogue=*/EF::YES, 0, 0},
    // TANH / SIGMOID: NEActivationLayer TANH(1, 1) / LOGISTIC, run after the GEMM in the epilogue. Delegated to
    // ACL NEON by user ruling 2026-11-25. Accuracy is UNTESTED on the dev host (no ARM runner) and no NEON
    // evaluator bound is declared in TranscendentalUlpBounds.h (TranscendentalEvaluator::ACL_NEON).
    {kernelspec::EpilogueActivation::TANH, ArmActivation::TANH, kernelspec::VendorActivationParamRule::FIXED, 0.0,
     0.0, /*fusibleAsEpilogue=*/EF::YES, 0, 0},
    {kernelspec::EpilogueActivation::SIGMOID, ArmActivation::LOGISTIC, kernelspec::VendorActivationParamRule::FIXED,
     0.0, 0.0, /*fusibleAsEpilogue=*/EF::YES, 0, 0},
};
inline constexpr size_t kAclActivationTableCount = sizeof(kAclActivationTable) / sizeof(kAclActivationTable[0]);

// armGemmEpilogueProfile's mask (RELU | CLAMP | LEAKY_RELU | TANH | SIGMOID): one table read.
inline constexpr uint32_t aclGemmFusibleActivationMask() {
  return kernelspec::vendorFusibleActivationMask(kAclActivationTable, kAclActivationTableCount);
}

// Eager helpers bind all Context outputs/current arguments through RowDispatch
// and use the same sealed lane as DSP. `output` is the caller's first output;
// additional Context outputs are preserved.
bool armKernelExprUsable(graph::Context& block, LongType opHash, NDArray* output,
                         int legacyFamily = graph::LEGACY_NOT_SET, int legacyOpNum = -1);
Status runArmKernelExpr(graph::Context& block, LongType opHash, NDArray* output,
                        int legacyFamily = graph::LEGACY_NOT_SET, int legacyOpNum = -1);
// Index reductions (argmax/argmin) have no eager helper here any more: they
// are AclIndexReducePrimitive's REDUCE/1 rows (aclOps.cpp, ADR-0159 G16).

// The convolution, window (pooling/resize), layout and index-movement rows are acl.* VendorPrimitive rows that read
// their call through the central decodes (ConvolutionContract.h, WindowInvocation.h, LayoutContract.h,
// IndexMovement.h); this directory has no eager decode helper of its own for any of them.

// ADR-0155 Section 4 "Lane-backed vendors": the canonical rows / legacy
// tuples registerDerivedAclHelpers (armDerivedEagerHelpers.cpp) found already
// registered by an earlier (acl.* VendorPrimitive) helper, so it registered no derived helper
// for them -- OpRegistrator::registerHelper / registerHelperLegacy throws on
// a duplicate (hash, engine) / (family, opNum, engine) otherwise.
// Populated once, the first time the derived provider runs (empty before
// that); never cleared. Declared here rather than in a kernelspec:: header
// because it is this vendor's own registration bookkeeping, not a
// central fact every lane shares.
std::vector<kernelspec::EagerLaneRow> aclDerivedEagerSkippedRows();

// Rows/tuples registerDerivedAclHelpers (armDerivedEagerHelpers.cpp) declined
// to cover because ACL cannot beat native on them at any size: a body that
// reaches a primitive the ACL lane lists no vendor op for, or a body over a
// single tensor (the one-pass case this header's "Typed legacy transforms"
// comment records for Abs, Neg, Sqrt, RSqrt, Floor, Rint and Reciprocal),
// plus any canonical row declaring more
// than one output. Decided once, at provider registration, from the row's
// KernelSpec body and the lane's translation answers -- never by name.
// Unlike aclDerivedEagerSkippedRows, no earlier helper claims a row here.
std::vector<kernelspec::EagerLaneRow> aclDerivedEagerExcludedRows();

template <typename F>
class ArmFunction {
 public:
  template <typename... Args>
  void configure(NDArray* input, NDArray* output, Arm_DataLayout layout, Args&&... args) {
    requireArmRepresentable(*input, "ArmFunction input");
    requireArmRepresentable(*output, "ArmFunction output");
    bool inputHasPaddedBuffer = input->hasPaddedBuffer();
    bool outputHasPaddedBuffer = output->hasPaddedBuffer();
    if (inputHasPaddedBuffer) {
      in = getArmTensor(*input, layout);
      internal_printf("input is a padded buffer %d\n", 0);
    } else {
      auto inInfo = getArmTensorInfo(*input, layout);
      in.allocator()->init(inInfo);
    }
    if (outputHasPaddedBuffer) {
      out = getArmTensor(*output, layout);
      internal_printf("output is a padded buffer %d\n", 0);
    } else {
      auto outInfo = getArmTensorInfo(*output, layout);
      out.allocator()->init(outInfo);
    }
    armFunction.configure(&in, &out, std::forward<Args>(args)...);
    if (!inputHasPaddedBuffer) {
      if (in.info()->has_padding()) {
        // allocate and copy
        in.allocator()->allocate();
        inputNd = input;
      } else {
        // The info carries the view's own (unit-innermost) strides with
        // first-element offset 0, so it imports the already-shifted buffer.
        in.allocator()->import_memory(armImportBase(*input));
        internal_printf("input import %d\n", 0);
      }
    }
    if (!outputHasPaddedBuffer) {
      if (out.info()->has_padding()) {
        // store pointer to our array to copy after run
        out.allocator()->allocate();
        outNd = output;
      } else {
        // Same import contract as the input above.
        out.allocator()->import_memory(armImportBase(*output));
      }
    }
  }
  void run() {
    if (inputNd) {
      // copy
      copyToTensor(*inputNd, in);
    }
    armFunction.run();
    if (outNd) {
      copyFromTensor(out, *outNd);
      internal_printf("output copy %d\n", 0);
      internal_print_arm_array(out, "out");
    }
  }

 private:
  Arm_Tensor in;
  Arm_Tensor out;
  NDArray* inputNd = nullptr;
  NDArray* outNd = nullptr;
  F armFunction{};
};

template <typename F>
class ArmFunctionWeighted {
 public:
  template <typename... Args>
  void configure(NDArray* input, NDArray* weights, NDArray* biases, NDArray* output, Arm_DataLayout layout,
                 arm_compute::PermutationVector permuteVector, Args&&... args) {
    requireArmRepresentable(*input, "ArmFunctionWeighted input");
    requireArmRepresentable(*weights, "ArmFunctionWeighted weights");
    if (biases) requireArmRepresentable(*biases, "ArmFunctionWeighted biases");
    requireArmRepresentable(*output, "ArmFunctionWeighted output");
    bool inputHasPaddedBuffer = input->hasPaddedBuffer();
    bool weightsHasPaddedBuffer = weights->hasPaddedBuffer();
    bool outputHasPaddedBuffer = output->hasPaddedBuffer();
    bool biasesHasPaddedBuffer = false;
    if (inputHasPaddedBuffer) {
      in = getArmTensor(*input, layout);
    } else {
      in.allocator()->init(getArmTensorInfo(*input, layout));
    }
    if (weightsHasPaddedBuffer) {
      w = getArmTensor(*weights, layout);
    } else {
      w.allocator()->init(getArmTensorInfo(*weights, layout));
    }
    if (outputHasPaddedBuffer) {
      out = getArmTensor(*output, layout);
    } else {
      out.allocator()->init(getArmTensorInfo(*output, layout));
    }
    Arm_Tensor* bias_ptr = nullptr;
    if (biases) {
      biasesHasPaddedBuffer = biases->hasPaddedBuffer();
      if (biasesHasPaddedBuffer) {
        b = getArmTensor(*biases, layout);
      } else {
        b.allocator()->init(getArmTensorInfo(*biases, layout));
      }
      bias_ptr = &b;
    }
    if (permuteVector.num_dimensions() == 0) {
      armFunction.configure(&in, &w, bias_ptr, &out, std::forward<Args>(args)...);
    } else {
      // configure with permute kernel
      Arm_TensorShape shape;
      int rank = permuteVector.num_dimensions();
      shape.set_num_dimensions(rank);
      auto wInfoPtr = w.info();
      for (int i = 0; i < rank; i++) {
        shape[i] = wInfoPtr->dimension(permuteVector[i]);
      }
      for (int i = rank; i < arm_compute::MAX_DIMS; i++) {
        shape[i] = 1;
      }
      Arm_TensorInfo wPermInfo(shape, 1, wInfoPtr->data_type(), layout);
      wPerm.allocator()->init(wPermInfo);
      permuter.configure(&w, &wPerm, permuteVector);
      armFunction.configure(&in, &wPerm, bias_ptr, &out, std::forward<Args>(args)...);
      wPerm.allocator()->allocate();
      runPerm = true;
    }
    // import buffer
    if (!inputHasPaddedBuffer) {
      if (in.info()->has_padding()) {
        // allocate and copy
        in.allocator()->allocate();
        inputNd = input;
      } else {
        // import buffer (getArmTensorInfo's import contract)
        in.allocator()->import_memory(armImportBase(*input));
      }
    }
    if (!weightsHasPaddedBuffer) {
      if (w.info()->has_padding()) {
        // store pointer to our array to copy after run
        w.allocator()->allocate();
        wNd = weights;
      } else {
        // import
        w.allocator()->import_memory(armImportBase(*weights));
      }
    }
    if (biases && !biasesHasPaddedBuffer) {
      if (b.info()->has_padding()) {
        // store pointer to our array to copy after run
        b.allocator()->allocate();
        bNd = biases;
      } else {
        // import
        b.allocator()->import_memory(armImportBase(*biases));
      }
    }
    if (!outputHasPaddedBuffer) {
      if (out.info()->has_padding()) {
        // store pointer to our array to copy after run
        out.allocator()->allocate();
        outNd = output;
      } else {
        // import
        out.allocator()->import_memory(armImportBase(*output));
      }
    }
  }
  void run() {
    if (inputNd) {
      // copy
      copyToTensor(*inputNd, in);
    }
    if (bNd) {
      // copy
      copyToTensor(*bNd, b);
    }
    if (wNd) {
      // copy
      copyToTensor(*wNd, w);
    }
    if (runPerm) {
      permuter.run();
    }
    armFunction.run();
    if (outNd) {
      copyFromTensor(out, *outNd);
    }
  }

 private:
  bool runPerm = false;
  Arm_Tensor in;
  Arm_Tensor b;
  Arm_Tensor w;
  Arm_Tensor wPerm;
  Arm_Tensor out;
  NDArray* inputNd = nullptr;
  NDArray* wNd = nullptr;
  NDArray* bNd = nullptr;
  NDArray* outNd = nullptr;
  arm_compute::NEPermute permuter;
  F armFunction{};
};

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // DEV_TESTSARMCOMPUTEUTILS_H
